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
        // Every recognizer decides within the limit. Beyond it each push would be another attempt.
        debug_assert!(held <= HOLD_MAX || !pass.waiting, "{held} bytes undecided");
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

    /// `11f`, RED-02: any number of markers in a row is neither held nor read again. What follows
    /// them is still part of the value, wherever the chunks end.
    #[test]
    fn red_02_a_run_of_markers_needs_no_memory() {
        let run = |markers: usize, tail: &str, chunk: usize| {
            let known = ["[REDACTED:kv]", "[REDACTED:overflow]", "[REDACTED:pem]"];
            let mut input = "password=".to_owned();
            input.extend((0..markers).map(|n| known[n % known.len()]));
            input.push_str(tail);
            let mut stream = Box::new(Stream::default());
            let (mut out, mut most) = (vec![], 0);
            crate::bytes::visits::take();
            for part in input.as_bytes().chunks(chunk) {
                stream.push(part, &mut out).unwrap();
                most = most.max(stream.held());
            }
            stream.finish(&mut out);
            let visits = crate::bytes::visits::take() as f64 / input.len() as f64;
            (input, String::from_utf8(out).unwrap(), most, visits)
        };
        for chunk in [1, 3, 7, 64, 1000] {
            // More than `HOLD_MAX` of them.
            let [small, large] = [5_000, 10_000].map(|markers| {
                let (input, out, most, visits) = run(markers, " tail", chunk);
                assert!(input.len() > HOLD_MAX);
                assert!(out == input, "markers stay as they are");
                assert!(most <= 512, "{most} bytes held at chunks of {chunk}");
                visits
            });
            assert!(large <= 150.0 && large <= 1.1 * small, "{small} {large}");
        }
        for markers in [1, 7, 8, 9, 16, 17, 40, 5_000] {
            let whole = run(markers, "hunter2-tail end", usize::MAX).1;
            assert!(whole.ends_with("[REDACTED:kv] end") && !whole.contains("hunter2"));
            for chunk in [1, 5, 13] {
                let (_, out, most, _) = run(markers, "hunter2-tail end", chunk);
                assert!(out == whole, "{markers} markers, chunks of {chunk}");
                assert!(most <= HOLD_MAX);
            }
            // RED-04.
            let mut again = vec![];
            let mut stream = Box::new(Stream::default());
            stream.push(whole.as_bytes(), &mut again).unwrap();
            stream.finish(&mut again);
            assert!(
                again == whole.as_bytes(),
                "{markers} markers are idempotent"
            );
        }
    }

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
