//! Streaming redaction: the same engine over a sliding window.

use localrsi_types::{
    error::RedactError,
    redact::{RedactionReport, RedactionStream},
};

use crate::engine::{Engine, HISTORY, HOLD_MAX};

/// Input taken into the window at a time.
const PIECE: usize = 32 * 1024;
/// Capacity an idle stream may keep.
const IDLE_CAPACITY: usize = 1024;

#[derive(Default)]
pub struct Stream {
    engine: Engine,
    /// Up to [`HISTORY`] bytes of history, then the bytes from `start` that are undecided.
    window: Vec<u8>,
    start: usize,
    /// Undecided length at which another attempt is worthwhile. Doubling it keeps the work of
    /// repeated attempts linear, even with chunks of one byte (RED-02).
    retry_at: usize,
    bytes: u64,
}

impl Stream {
    fn pump(&mut self, at_end: bool, out: &mut Vec<u8>) {
        let pass = self.engine.run(&self.window, self.start, at_end, out);
        out.extend_from_slice(&self.window[pass.flushed..pass.consumed]);
        self.start = pass.consumed;
        let held = self.window.len() - self.start;
        self.retry_at = if pass.waiting {
            (2 * held).min(HOLD_MAX).max(held + 1)
        } else {
            0
        };
        let old = self.start.saturating_sub(HISTORY);
        if old > 0 {
            self.window.drain(..old);
            self.start -= old;
            self.engine.shift(old);
        }
    }

    #[cfg(test)]
    pub fn held(&self) -> usize {
        self.window.len() - self.start
    }
}

impl RedactionStream for Stream {
    fn push(&mut self, chunk: &[u8], out: &mut Vec<u8>) -> Result<(), RedactError> {
        self.bytes = self.bytes.saturating_add(chunk.len() as u64);
        for piece in chunk.chunks(PIECE) {
            self.window.extend_from_slice(piece);
            if self.window.len() - self.start >= self.retry_at {
                self.pump(false, out);
            }
        }
        if self.window.len() <= IDLE_CAPACITY / 2 && self.window.capacity() > 2 * IDLE_CAPACITY {
            self.window.shrink_to(IDLE_CAPACITY);
        }
        Ok(())
    }

    fn finish(mut self: Box<Self>, out: &mut Vec<u8>) -> RedactionReport {
        self.pump(true, out);
        self.engine.hits.report(self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RED-03: no input makes a stream hold more than the limit between calls.
    #[test]
    fn red_03_undecided_input_is_bounded() {
        let unbroken = "a".repeat(3 * HOLD_MAX);
        for lead in ["eyJ", "postgres://", "http://u:x/", "basic ", "password=\""] {
            for chunk in [1000, 4096, PIECE, 5 * PIECE] {
                let mut stream = Box::new(Stream::default());
                let mut out = vec![];
                for part in format!("{lead}{unbroken} tail").as_bytes().chunks(chunk) {
                    stream.push(part, &mut out).unwrap();
                    assert!(stream.held() <= HOLD_MAX, "{lead} {}", stream.held());
                    assert!(stream.start <= HISTORY);
                }
                assert!(stream.window.capacity() <= 2 * IDLE_CAPACITY);
                stream.finish(&mut out);
                assert!(out.ends_with(b" tail") || lead.contains('"'));
            }
        }
    }
}
