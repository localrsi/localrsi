//! The scanner shared by whole-buffer and streaming redaction.
//!
//! [`Engine::run`] never decides on a chunk boundary: a recognizer that would read past the
//! window reports [`NeedMore`](crate::bytes::NeedMore) and is asked again from the same anchor.
//! Chunk invariance (RED-01) follows, because both modes run the same decisions on the same bytes.

use std::cell::RefCell;

use localrsi_types::{
    redact::{RedactionHit, RedactionReport, SecretClass},
    schema,
};

use crate::{
    anchors::{Cursor, OVERLAP},
    bytes::View,
    discard::{Discard, Progress},
    recognize::{self, Region, Verdict},
};

/// Undecided input held at most, counted from the anchor (RED-03).
pub const HOLD_MAX: usize = 64 * 1024;
/// Raw bytes kept before the current position for key, quote and scheme look-behind.
pub const HISTORY: usize = 128;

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
    pub hits: Hits,
    floor: usize,
    region: Option<Region>,
}

impl Engine {
    /// Scans `buf[pos..]`. `buf[..pos]` is history. Replacements go to `out`, together with the
    /// clean bytes before them; the caller copies the clean tail.
    pub fn run(&mut self, buf: &[u8], pos: usize, at_end: bool, out: &mut Vec<u8>) -> Pass {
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
        out: &mut Vec<u8>,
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
                    Progress::Done { escapes } => {
                        out.extend(std::iter::repeat_n(b'\\', escapes));
                        self.floor = at;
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
            let Some((at, anchor)) = cursor.next(buf, pos, limit) else {
                return Pass {
                    consumed: limit.max(pos),
                    flushed,
                    waiting: false,
                };
            };
            let view = View {
                buf,
                at_end,
                floor: self.floor,
            };
            match recognize::recognize(&view, at, anchor, &mut self.region) {
                Err(_) => {
                    return Pass {
                        consumed: at,
                        flushed,
                        waiting: true,
                    };
                }
                Ok(Verdict::Clean) => pos = at + 1,
                Ok(Verdict::Secret {
                    class,
                    from,
                    resume,
                    discard,
                }) => {
                    if out.capacity() == 0 {
                        out.reserve(buf.len() + 64);
                    }
                    out.extend_from_slice(&buf[flushed..from]);
                    out.extend_from_slice(marker(class).as_bytes());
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
