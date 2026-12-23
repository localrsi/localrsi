//! Stage 1: SIMD search for candidate anchors in a lowercased copy (RED-10 to RED-12).
//!
//! Every occurrence of every anchor is reported, whatever the block layout, so stage 2 sees the
//! same candidates for any chunking.

use std::sync::LazyLock;

use aho_corasick::packed;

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
    /// The member name `value`, whose secret is named by another member.
    Value,
}

impl Anchor {
    /// Whether this starts a word of the lexicon.
    fn names_a_secret(self) -> bool {
        matches!(
            self,
            Self::Pass
                | Self::Pwd
                | Self::Secret
                | Self::Token
                | Self::Api
                | Self::KeyOf(_)
                | Self::Credential
        )
    }
}

type Literal = (&'static [u8], Anchor);

/// Anchors that occur in ordinary text.
const COMMON: &[Literal] = &[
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
];

/// Anchors that hardly ever occur there.
const RARE: &[Literal] = &[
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
    (b"encryption", Anchor::KeyOf(10)),
    // `account` alone is too common in business data to stop at.
    (b"accountk", Anchor::KeyOf(7)),
    (b"account_k", Anchor::KeyOf(7)),
    (b"account-k", Anchor::KeyOf(7)),
    (b"account.k", Anchor::KeyOf(7)),
    // Only as a quoted member name, so prose about values costs nothing.
    (b"value\"", Anchor::Value),
    (b"value'", Anchor::Value),
    (b"value\\", Anchor::Value),
];

/// The 3-byte anchors. A short literal has many false candidates, so they share no searcher with
/// the longer ones (RED-12).
const SHORT: &[Literal] = &[
    (b"://", Anchor::Url),
    (b"eyj", Anchor::Jwt(b"eyJ")),
    (b"pwd", Anchor::Pwd),
    (b"sk-", Anchor::Vendor(b"sk-", 20)),
    (b"hf_", Anchor::Vendor(b"hf_", 20)),
];

/// One searcher each. Teddy sorts its literals into 8 buckets, and with all of these in one
/// searcher most bytes are false candidates. No literal is a prefix of another one.
const GROUPS: [&[Literal]; 3] = [COMMON, RARE, SHORT];

/// The anchor of a lexicon word at the start of `text`.
pub fn lexicon_word(text: &[u8]) -> Option<Anchor> {
    // Most bytes of a name start no word.
    let first = text.first()?.to_ascii_lowercase();
    GROUPS.iter().copied().flatten().find_map(|(word, anchor)| {
        let found = word[0] == first
            && anchor.names_a_secret()
            && text
                .get(..word.len())
                .is_some_and(|text| text.eq_ignore_ascii_case(word));
        found.then_some(*anchor)
    })
}

/// Longest anchor minus one: the bytes that must be visible behind a candidate position.
pub const OVERLAP: usize = 12;
/// RED-10.
const BLOCK: usize = 32 * 1024;
const NONE: usize = usize::MAX;

struct Group {
    patterns: &'static [Literal],
    /// `None` on a CPU without the vector instructions Teddy needs.
    searcher: Option<packed::Searcher>,
    /// Bytes that can be skipped after a match without missing an overlapping anchor.
    skip: Vec<usize>,
}

static SEARCHERS: LazyLock<[Group; GROUPS.len()]> = LazyLock::new(|| {
    GROUPS.map(|patterns| Group {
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
    })
});

/// The smallest shift at which another of `patterns` could start inside `text`.
fn safe_skip(text: &[u8], patterns: &[Literal]) -> usize {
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

/// Copies `source` to `to`, which has the same length, with ASCII letters lowercased.
///
/// Eight bytes at a time in one integer, not a byte loop left to the vectorizer: the release
/// binary is linked with `opt-level = "z"` and fat LTO, and that link step does not vectorize
/// loops, whatever level this crate has.
fn lowercase(source: &[u8], to: &mut [u8]) {
    const LOW: u64 = u64::from_ne_bytes([0x7f; 8]);
    const HIGH: u64 = !LOW;
    const FROM_A: u64 = u64::from_ne_bytes([0x80 - b'A'; 8]);
    const AFTER_Z: u64 = u64::from_ne_bytes([0x80 - b'Z' - 1; 8]);
    let (words, rest) = source.as_chunks::<8>();
    let (to_words, to_rest) = to.as_chunks_mut::<8>();
    for (to, from) in to_words.iter_mut().zip(words) {
        let word = u64::from_ne_bytes(*from);
        let low = word & LOW;
        // The high bit of each byte in `A..=Z`. No sum carries into the next byte.
        let upper = (low + FROM_A) & !(low + AFTER_Z) & !word & HIGH;
        *to = (word | upper >> 2).to_ne_bytes();
    }
    for (to, from) in to_rest.iter_mut().zip(rest) {
        *to = from.to_ascii_lowercase();
    }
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
    groups: &'static [Group; GROUPS.len()],
    /// Scratch. Only the first `len` bytes belong to the loaded block.
    lower: &'s mut Vec<u8>,
    len: usize,
    /// The loaded block covers candidate positions `start..end`.
    start: usize,
    end: usize,
    /// Per group: the next match, or [`NONE`] when the block has no more, its pattern, and where
    /// the search resumes after it.
    next: [usize; GROUPS.len()],
    pattern: [usize; GROUPS.len()],
    resume: [usize; GROUPS.len()],
}

impl<'s> Cursor<'s> {
    pub fn new(lower: &'s mut Vec<u8>) -> Self {
        Self {
            groups: &SEARCHERS,
            lower,
            len: 0,
            start: 0,
            end: 0,
            next: [NONE; GROUPS.len()],
            pattern: [0; GROUPS.len()],
            resume: [0; GROUPS.len()],
        }
    }

    /// The first anchor that starts in `from..limit`. `from` never decreases between calls.
    pub fn next(&mut self, buf: &[u8], mut from: usize, limit: usize) -> Option<(usize, Anchor)> {
        loop {
            if from < self.end {
                let mut first = (0, NONE);
                for group in 0..GROUPS.len() {
                    if self.next[group] < from {
                        self.search(group, from);
                    }
                    if self.next[group] < first.1 {
                        first = (group, self.next[group]);
                    }
                }
                let (group, at) = first;
                if at != NONE {
                    let pattern = self.pattern[group];
                    let found = &self.groups[group];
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

    fn load(&mut self, buf: &[u8], from: usize, limit: usize) {
        self.start = from;
        self.end = limit.min(from + BLOCK);
        let source = &buf[from..buf.len().min(self.end + OVERLAP)];
        self.len = source.len();
        if self.lower.len() < self.len {
            self.lower.resize(self.len, 0);
        }
        visit(self.len);
        lowercase(source, &mut self.lower[..self.len]);
        self.resume = [from; GROUPS.len()];
        for group in 0..GROUPS.len() {
            self.search(group, from);
        }
    }

    fn search(&mut self, group: usize, from: usize) {
        let from = from.max(self.resume[group]);
        let haystack = self
            .lower
            .get(from - self.start..self.len)
            .unwrap_or_default();
        let found = self.groups[group].find(haystack);
        visit(found.map_or(haystack.len(), |(at, _)| at + 1));
        self.next[group] = match found {
            Some((at, pattern)) if from + at < self.end => {
                self.pattern[group] = pattern;
                from + at
            }
            _ => NONE,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_11_anchors_fit_their_searcher_and_share_no_prefix() {
        for (group, patterns) in GROUPS.iter().enumerate() {
            let least = if group == 2 { 3 } else { 4 };
            for (text, _) in *patterns {
                assert!((least..=OVERLAP + 1).contains(&text.len()));
                assert_eq!(text.to_ascii_lowercase(), *text);
            }
            assert!(
                SEARCHERS[group].searcher.is_some(),
                "no SIMD searcher on this CPU"
            );
        }
        let all: Vec<_> = GROUPS.iter().copied().flatten().collect();
        for (i, (text, _)) in all.iter().enumerate() {
            for (other, _) in &all[i + 1..] {
                assert!(!text.starts_with(other) && !other.starts_with(text));
            }
        }
    }

    #[test]
    fn red_10_lowercase_changes_ascii_capitals_only() {
        let every: Vec<u8> = (0..=255).chain(0..=255).collect();
        for start in 0..9 {
            let mut lower = vec![0; every.len() - start];
            lowercase(&every[start..], &mut lower);
            assert_eq!(lower, every[start..].to_ascii_lowercase());
        }
    }

    /// Anchors that overlap, such as `secretoken`, must all be found, in order.
    #[test]
    fn red_10_every_occurrence_is_found_across_blocks() {
        let mut text = Vec::new();
        let all = GROUPS.iter().copied().flatten();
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
        let text = b"x secretoken api-----begin cookieyai akiaccess sk-://".as_slice();
        for group in SEARCHERS.iter() {
            for i in 0..text.len() {
                assert_eq!(group.find_scalar(&text[i..]), group.find(&text[i..]));
            }
        }
    }
}
