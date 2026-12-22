//! Stage 1: SIMD search for candidate anchors in a lowercased copy (RED-10 to RED-12).
//!
//! Every occurrence of every anchor is reported, whatever the block layout, so stage 2 sees the
//! same candidates for any chunking.

use std::sync::LazyLock;

use aho_corasick::packed;
use memchr::memmem;

use crate::bytes::visit;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Pem,
    Authorization,
    Cookie,
    Bearer,
    Basic,
    Aws4,
    Pass,
    Pwd,
    Secret,
    Token,
    Api,
    /// A word that names a secret only when `key` follows.
    KeyOf(u8),
    Credential,
    /// Case-sensitive prefix and minimum total length.
    Vendor(&'static [u8], u8),
    AwsId(&'static [u8]),
    Jwt(&'static [u8]),
    Url,
}

/// All have at least 4 bytes (RED-11), and none is a prefix of another. The first
/// [`COMMON`] occur in ordinary text; the rest hardly ever do.
const PACKED: &[(&[u8], Anchor)] = &[
    (b"-----begin", Anchor::Pem),
    (b"authorization", Anchor::Authorization),
    (b"cookie", Anchor::Cookie),
    (b"bearer", Anchor::Bearer),
    (b"basic", Anchor::Basic),
    (b"aws4-hmac", Anchor::Aws4),
    (b"pass", Anchor::Pass),
    (b"secret", Anchor::Secret),
    (b"token", Anchor::Token),
    (b"apik", Anchor::Api),
    (b"api_", Anchor::Api),
    (b"api-", Anchor::Api),
    (b"api.", Anchor::Api),
    (b"private", Anchor::KeyOf(7)),
    (b"access", Anchor::KeyOf(6)),
    (b"signing", Anchor::KeyOf(7)),
    (b"subscription", Anchor::KeyOf(12)),
    (b"credential", Anchor::Credential),
    (b"ghp_", Anchor::Vendor(b"ghp_", 20)),
    (b"gho_", Anchor::Vendor(b"gho_", 20)),
    (b"ghs_", Anchor::Vendor(b"ghs_", 20)),
    (b"ghu_", Anchor::Vendor(b"ghu_", 20)),
    (b"ghr_", Anchor::Vendor(b"ghr_", 20)),
    (b"github_pat_", Anchor::Vendor(b"github_pat_", 20)),
    (b"glpat-", Anchor::Vendor(b"glpat-", 16)),
    (b"xoxa-", Anchor::Vendor(b"xoxa-", 12)),
    (b"xoxb-", Anchor::Vendor(b"xoxb-", 12)),
    (b"xoxp-", Anchor::Vendor(b"xoxp-", 12)),
    (b"xoxr-", Anchor::Vendor(b"xoxr-", 12)),
    (b"xoxs-", Anchor::Vendor(b"xoxs-", 12)),
    (b"akia", Anchor::AwsId(b"AKIA")),
    (b"asia", Anchor::AwsId(b"ASIA")),
    (b"eyai", Anchor::Jwt(b"eyAi")),
    (b"ewog", Anchor::Jwt(b"ewog")),
    (b"ewoj", Anchor::Jwt(b"ewoJ")),
    (b"ew0k", Anchor::Jwt(b"ew0K")),
];

/// 3-byte anchors, one `memmem` searcher each (RED-12).
const SHORT: [(&[u8], Anchor); 5] = [
    (b"://", Anchor::Url),
    (b"eyj", Anchor::Jwt(b"eyJ")),
    (b"pwd", Anchor::Pwd),
    (b"sk-", Anchor::Vendor(b"sk-", 20)),
    (b"hf_", Anchor::Vendor(b"hf_", 20)),
];

/// Teddy sorts its literals into 8 buckets, and with all of these in one searcher most bytes are
/// false candidates. On an M3 Pro one searcher ran at 2.2 GB/s, these two together at 4.3 GB/s.
const COMMON: usize = 18;
const GROUPS: [std::ops::Range<usize>; 2] = [0..COMMON, COMMON..PACKED.len()];

const LANES: usize = SHORT.len() + GROUPS.len();

/// Longest anchor minus one: the bytes that must be visible behind a candidate position.
pub const OVERLAP: usize = 12;
/// RED-10.
const BLOCK: usize = 32 * 1024;
const NONE: usize = usize::MAX;

struct Group {
    patterns: &'static [(&'static [u8], Anchor)],
    /// `None` on a CPU without the vector instructions Teddy needs.
    searcher: Option<packed::Searcher>,
    /// Bytes that can be skipped after a match without missing an overlapping anchor.
    skip: Vec<usize>,
}

struct Searchers {
    groups: [Group; GROUPS.len()],
    short: [memmem::Finder<'static>; SHORT.len()],
}

static SEARCHERS: LazyLock<Searchers> = LazyLock::new(|| Searchers {
    groups: GROUPS.map(|range| {
        let patterns = &PACKED[range];
        Group {
            patterns,
            searcher: packed::Config::new()
                .heuristic_pattern_limits(false)
                .builder()
                .extend(patterns.iter().map(|(text, _)| text))
                .build(),
            skip: patterns
                .iter()
                .map(|(text, _)| safe_skip(text, patterns))
                .collect(),
        }
    }),
    short: SHORT.map(|(text, _)| memmem::Finder::new(text)),
});

/// The smallest shift at which another of `patterns` could start inside `text`.
fn safe_skip(text: &[u8], patterns: &[(&[u8], Anchor)]) -> usize {
    (1..text.len())
        .find(|shift| {
            let rest = &text[*shift..];
            patterns.iter().any(|(other, _)| {
                let n = rest.len().min(other.len());
                rest[..n] == other[..n]
            })
        })
        .unwrap_or(text.len())
}

impl Group {
    /// Position and pattern index of the first match.
    fn find(&self, haystack: &[u8]) -> Option<(usize, usize)> {
        match &self.searcher {
            Some(searcher) => searcher
                .find(haystack)
                .map(|found| (found.start(), found.pattern().as_usize())),
            None => self.find_scalar(haystack),
        }
    }

    fn find_scalar(&self, haystack: &[u8]) -> Option<(usize, usize)> {
        (0..haystack.len()).find_map(|i| {
            let id = self
                .patterns
                .iter()
                .position(|(text, _)| haystack[i..].starts_with(text))?;
            Some((i, id))
        })
    }
}

/// Reports anchors in ascending order over one window.
pub struct Cursor<'s> {
    searchers: &'static Searchers,
    /// Scratch. Only the first `len` bytes belong to the loaded block.
    lower: &'s mut Vec<u8>,
    len: usize,
    /// The loaded block covers candidate positions `start..end`.
    start: usize,
    end: usize,
    /// Next match per lane, or [`NONE`] when the block has no more.
    next: [usize; LANES],
    /// Pattern of the pending match, and where the search resumes, per group.
    pattern: [usize; GROUPS.len()],
    resume: [usize; GROUPS.len()],
}

impl<'s> Cursor<'s> {
    pub fn new(lower: &'s mut Vec<u8>) -> Self {
        Self {
            searchers: &SEARCHERS,
            lower,
            len: 0,
            start: 0,
            end: 0,
            next: [NONE; LANES],
            pattern: [0; GROUPS.len()],
            resume: [0; GROUPS.len()],
        }
    }

    /// The first anchor that starts in `from..limit`. `from` never decreases between calls.
    pub fn next(&mut self, buf: &[u8], mut from: usize, limit: usize) -> Option<(usize, Anchor)> {
        loop {
            if from < self.end {
                for lane in 0..LANES {
                    if self.next[lane] < from {
                        self.search(lane, from);
                    }
                }
                let (lane, at) = self.first();
                if at != NONE {
                    let Some(group) = lane.checked_sub(SHORT.len()) else {
                        return Some((at, SHORT[lane].1));
                    };
                    let pattern = self.pattern[group];
                    let found = &self.searchers.groups[group];
                    self.resume[group] = at + found.skip[pattern];
                    return Some((at, found.patterns[pattern].1));
                }
                from = self.end;
            }
            if from >= limit {
                return None;
            }
            self.load(buf, from, limit);
        }
    }

    fn first(&self) -> (usize, usize) {
        let mut best = (0, self.next[0]);
        for lane in 1..LANES {
            if self.next[lane] < best.1 {
                best = (lane, self.next[lane]);
            }
        }
        best
    }

    fn load(&mut self, buf: &[u8], from: usize, limit: usize) {
        self.start = from;
        self.end = limit.min(from + BLOCK);
        let source = &buf[from..buf.len().min(self.end + OVERLAP)];
        if self.lower.len() < source.len() {
            self.lower.resize(source.len(), 0);
        }
        self.len = source.len();
        visit(source.len());
        for (to, b) in self.lower.iter_mut().zip(source) {
            *to = b | (u8::from(b.wrapping_sub(b'A') < 26) << 5);
        }
        self.resume = [from; GROUPS.len()];
        for lane in 0..LANES {
            self.search(lane, from);
        }
    }

    fn search(&mut self, lane: usize, from: usize) {
        let group = lane.checked_sub(SHORT.len());
        let from = group.map_or(from, |group| from.max(self.resume[group]));
        let haystack = self
            .lower
            .get(from - self.start..self.len)
            .unwrap_or_default();
        let found = match group {
            None => self.searchers.short[lane].find(haystack),
            Some(group) => {
                let found = self.searchers.groups[group].find(haystack);
                found.map(|(at, pattern)| {
                    self.pattern[group] = pattern;
                    at
                })
            }
        };
        visit(found.map_or(haystack.len(), |at| at + 1));
        self.next[lane] = match found {
            Some(at) if from + at < self.end => from + at,
            _ => NONE,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_11_packed_anchors_have_four_bytes_and_no_shared_prefix() {
        for (i, (text, _)) in PACKED.iter().enumerate() {
            assert!((4..=OVERLAP + 1).contains(&text.len()));
            assert_eq!(text.to_ascii_lowercase(), *text);
            for (other, _) in &PACKED[i + 1..] {
                assert!(!text.starts_with(other) && !other.starts_with(text));
            }
        }
        for group in &SEARCHERS.groups {
            assert!(group.searcher.is_some(), "no SIMD searcher on this CPU");
        }
    }

    /// Anchors that overlap, such as `secretoken`, must all be found, in order.
    #[test]
    fn red_10_every_occurrence_is_found_across_blocks() {
        let mut text = Vec::new();
        let all = PACKED.iter().chain(&SHORT);
        for (a, _) in all.clone() {
            for (b, _) in all.clone() {
                for cut in 0..a.len().min(b.len()) {
                    text.extend_from_slice(a);
                    text.extend_from_slice(&b[cut..]);
                    text.push(b' ');
                }
            }
        }
        let mut expected = vec![];
        for i in 0..text.len() {
            for (anchor, kind) in all.clone() {
                if text[i..].starts_with(anchor) {
                    expected.push((i, *kind));
                }
            }
        }
        assert!(text.len() > 2 * BLOCK);
        for lead in [0, 1, 7, BLOCK - 5, BLOCK - 1] {
            let mut buf = vec![b' '; lead];
            buf.extend_from_slice(&text);
            let mut lower = Vec::new();
            let mut cursor = Cursor::new(&mut lower);
            let mut found = vec![];
            let mut from = 0;
            while let Some((at, kind)) = cursor.next(&buf, from, buf.len()) {
                found.push((at - lead, kind));
                from = at + 1;
            }
            assert!(found == expected, "lead {lead}");
        }
    }

    #[test]
    fn scalar_search_agrees_with_the_packed_one() {
        let text = b"x secretoken api-----begin cookieyai akiaccess".as_slice();
        for group in &SEARCHERS.groups {
            for i in 0..text.len() {
                assert_eq!(group.find_scalar(&text[i..]), group.find(&text[i..]));
            }
        }
    }
}
