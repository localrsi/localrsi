//! The scanner shared by whole-buffer and streaming redaction.
//!
//! [`Engine::run`] never decides on a chunk boundary: a recognizer that would read past the
//! window reports [`NeedMore`](crate::bytes::NeedMore) and is asked again from the same anchor.
//! Chunk invariance (RED-01) follows, because both modes run the same decisions on the same bytes.

use std::{cell::RefCell, ops::Range};

use localrsi_types::{
    redact::{RedactionHit, RedactionReport, SecretClass},
    schema,
};

use crate::{
    anchors::{Cursor, OVERLAP},
    bytes::{View, is_blank, visit},
    discard::{Discard, Progress},
    recognize::{self, Region, Verdict, Wait},
};

/// Undecided input held at most, counted from the anchor (RED-03).
pub const HOLD_MAX: usize = 64 * 1024;
/// Raw bytes kept before the current position for key, quote, scheme and member look-behind.
pub const HISTORY: usize = 256;

/// In marker and report order.
pub const CLASSES: [SecretClass; 8] = [
    SecretClass::Pem,
    SecretClass::Auth,
    SecretClass::Cookie,
    SecretClass::Kv,
    SecretClass::Url,
    SecretClass::Jwt,
    SecretClass::Vendor,
    SecretClass::Overflow,
];

pub const fn marker(class: SecretClass) -> &'static str {
    match class {
        SecretClass::Pem => "[REDACTED:pem]",
        SecretClass::Auth => "[REDACTED:auth]",
        SecretClass::Cookie => "[REDACTED:cookie]",
        SecretClass::Kv => "[REDACTED:kv]",
        SecretClass::Url => "[REDACTED:url]",
        SecretClass::Jwt => "[REDACTED:jwt]",
        SecretClass::Vendor => "[REDACTED:vendor]",
        SecretClass::Overflow => "[REDACTED:overflow]",
    }
}

/// Replacements per class.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hits([u64; CLASSES.len()]);

impl Hits {
    pub fn add(&mut self, class: SecretClass) {
        self.0[class as usize] += 1;
    }

    pub fn merge(&mut self, other: Self) {
        for (to, n) in self.0.iter_mut().zip(other.0) {
            *to += n;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|n| *n == 0)
    }

    pub fn report(&self, bytes_scanned: u64) -> RedactionReport {
        RedactionReport {
            schema_version: schema::REDACTION_REPORT,
            bytes_scanned,
            hits: CLASSES
                .into_iter()
                .zip(self.0)
                .filter(|(_, count)| *count > 0)
                .map(|(class, count)| RedactionHit { class, count })
                .collect(),
        }
    }
}

thread_local! {
    /// Lowercase scratch, at most one block per thread.
    static LOWER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Takes the output: clean parts of the input, and markers.
pub trait Sink {
    fn copy(&mut self, buf: &[u8], range: Range<usize>);
    fn push(&mut self, text: &str);
}

impl Sink for Vec<u8> {
    fn copy(&mut self, buf: &[u8], range: Range<usize>) {
        self.extend_from_slice(&buf[range]);
    }

    fn push(&mut self, text: &str) {
        self.extend_from_slice(text.as_bytes());
    }
}

/// Builds the output of a whole `&str` from parts of it, so nobody has to check again that it is
/// UTF-8. The window must be all of `input`.
pub struct TextSink<'a> {
    pub input: &'a str,
    pub out: String,
}

impl Sink for TextSink<'_> {
    fn copy(&mut self, buf: &[u8], range: Range<usize>) {
        if self.out.capacity() == 0 {
            self.out.reserve(self.input.len() + 64);
        }
        match self.input.get(range.clone()) {
            Some(text) => self.out.push_str(text),
            // Cuts are next to ASCII bytes (RED-06), so this is never needed.
            None => self.out.push_str(&String::from_utf8_lossy(&buf[range])),
        }
    }

    fn push(&mut self, text: &str) {
        self.out.push_str(text);
    }
}

pub struct Pass {
    /// Everything before this index is decided.
    pub consumed: usize,
    /// `flushed..consumed` passed through unchanged and is not in `out` yet.
    pub flushed: usize,
    /// Stopped at an undecided byte rather than at the end of the window.
    pub waiting: bool,
}

#[derive(Default)]
pub struct Engine {
    /// Set while the bytes of a secret are being dropped. The marker is already out.
    discard: Option<Discard>,
    /// Set while blanks before an undecided value pass through.
    wait: Option<Wait>,
    pub hits: Hits,
    floor: usize,
    region: Option<Region>,
}

impl Engine {
    /// Scans `buf[pos..]`. `buf[..pos]` is history. Replacements go to `out`, together with the
    /// clean bytes before them; the caller copies the clean tail.
    pub fn run(&mut self, buf: &[u8], pos: usize, at_end: bool, out: &mut dyn Sink) -> Pass {
        LOWER.with(|lower| match lower.try_borrow_mut() {
            Ok(mut lower) => self.scan(buf, pos, at_end, out, &mut lower),
            Err(_) => self.scan(buf, pos, at_end, out, &mut Vec::new()),
        })
    }

    fn scan(
        &mut self,
        buf: &[u8],
        mut pos: usize,
        at_end: bool,
        out: &mut dyn Sink,
        lower: &mut Vec<u8>,
    ) -> Pass {
        let mut flushed = pos;
        let limit = if at_end {
            buf.len()
        } else {
            buf.len().saturating_sub(OVERLAP)
        };
        let mut cursor = Cursor::new(lower);
        loop {
            if let Some(discard) = &mut self.discard {
                let view = View {
                    buf,
                    at_end,
                    floor: self.floor,
                };
                let (progress, at) = discard.advance(&view, pos);
                pos = at;
                flushed = at;
                match progress {
                    Progress::Done { escapes, quote } => {
                        for _ in 0..escapes {
                            out.push("\\");
                        }
                        match quote {
                            Some(b'"') => out.push("\""),
                            Some(b'\'') => out.push("'"),
                            Some(_) => out.push("`"),
                            None => {}
                        }
                        // The backslashes that went out again are the last bytes before `at`, and
                        // the next recognizer must see them: `\n--password x`.
                        self.floor = if quote.is_none() { at - escapes } else { at };
                        self.discard = None;
                    }
                    Progress::More | Progress::Undecided => {
                        return Pass {
                            consumed: at,
                            flushed,
                            waiting: matches!(progress, Progress::Undecided),
                        };
                    }
                }
            }
            let view = View {
                buf,
                at_end,
                floor: self.floor,
            };
            let (at, verdict) = if let Some(wait) = self.wait {
                let blanks = buf[pos..].iter().take_while(|b| is_blank(**b)).count();
                visit(blanks);
                pos += blanks;
                if pos == buf.len() && !at_end {
                    return Pass {
                        consumed: pos,
                        flushed,
                        waiting: false,
                    };
                }
                (pos, recognize::resume(&view, pos, wait))
            } else {
                let Some((at, anchor)) = cursor.next(buf, pos, limit) else {
                    return Pass {
                        consumed: limit.max(pos),
                        flushed,
                        waiting: false,
                    };
                };
                let verdict = recognize::recognize(&view, at, anchor, &mut self.region);
                (at, verdict)
            };
            let Ok(verdict) = verdict else {
                return Pass {
                    consumed: at,
                    flushed,
                    waiting: true,
                };
            };
            let waited = self.wait.take().is_some();
            match verdict {
                // The byte after the blanks may itself start an anchor.
                Verdict::Clean => pos = at + usize::from(!waited),
                Verdict::Wait { resume, wait } => {
                    pos = resume;
                    self.wait = Some(wait);
                }
                Verdict::Secret {
                    class,
                    from,
                    resume,
                    discard,
                } => {
                    out.copy(buf, flushed..from);
                    out.push(marker(class));
                    self.hits.add(class);
                    pos = resume;
                    flushed = resume;
                    self.floor = resume;
                    self.discard = discard;
                }
            }
        }
    }

    /// The caller removed `n` bytes from the front of its buffer.
    pub fn shift(&mut self, n: usize) {
        self.floor = self.floor.saturating_sub(n);
        self.region = self.region.and_then(|region| region.shift(n));
    }
}
