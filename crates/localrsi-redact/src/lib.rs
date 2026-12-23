//! Streaming secret scanner, plus address classification.
//!
//! Text goes through two stages (spec `04` §6.2): a SIMD search for anchors, then a small
//! deterministic recognizer at each one. Every byte is visited a bounded number of times, for any
//! input, and no regular expression is involved.
//!
//! | Module | Content |
//! | :--- | :--- |
//! | `anchors` | Stage 1 |
//! | `recognize` | Stage 2: what is a secret, and where it starts |
//! | `name` | Which names are secret |
//! | `value` | From a secret name to its value |
//! | `pair` | A name and a value in two members of a JSON object |
//! | `discard` | Where a secret ends |
//! | `engine`, `stream` | One scanner for whole buffers and chunks |
//! | `json` | Token-level JSON rewrite |
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::borrow::Cow;

use localrsi_types::{error::RedactError, redact::*};

mod anchors;
mod bytes;
mod discard;
mod engine;
mod json;
mod name;
pub mod net;
mod pair;
mod recognize;
mod stream;
mod value;

// Lets unit tests share the corpora of the integration tests.
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;
#[cfg(test)]
extern crate self as localrsi_redact;

use engine::{Engine, Hits, Sink, TextSink};

/// Stateless; one instance is shared by the whole process. Implements [`Redactor`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteRedactor;

/// Borrows when nothing was replaced.
fn redact_text<'a>(input: &'a str, hits: &mut Hits) -> Cow<'a, str> {
    let mut engine = Engine::default();
    let mut sink = TextSink {
        input,
        out: String::new(),
    };
    let pass = engine.run(input.as_bytes(), 0, true, &mut sink);
    if engine.hits.is_empty() {
        return Cow::Borrowed(input);
    }
    hits.merge(engine.hits);
    sink.copy(input.as_bytes(), pass.flushed..pass.consumed);
    Cow::Owned(sink.out)
}

impl Redactor for ByteRedactor {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        let mut hits = Hits::default();
        let text = redact_text(input, &mut hits);
        (text, hits.report(input.len() as u64))
    }

    fn redact_json(&self, raw: &str) -> Result<(String, RedactionReport), RedactError> {
        let (text, hits) = json::redact(raw)?;
        Ok((text, hits.report(raw.len() as u64)))
    }

    fn stream(&self) -> Box<dyn RedactionStream> {
        Box::new(stream::Stream::default())
    }
}

#[cfg(test)]
mod tests {
    use crate::{bytes::visits, common};

    /// RED-02, NFR-016: visits per input byte stay below `limit` and do not grow with the input.
    /// `chunk` is `None` for a whole buffer.
    fn check_visits(chunk: Option<usize>, limit: f64) {
        // Longer than the hold limit, so overflowing runs are covered as well.
        let sizes = [70_000, 140_000];
        let [small, large] = sizes.map(|bytes| {
            let mut families = common::adversarial(bytes);
            families.push(("dense", common::dense(bytes)));
            families.push(("transcript", common::transcript(bytes)));
            families
        });
        for ((name, small), (_, large)) in small.iter().zip(&large) {
            let cost = |text: &str| {
                visits::take();
                match chunk {
                    None => drop(common::whole(text)),
                    Some(chunk) => drop(common::stream(text.as_bytes().chunks(chunk))),
                }
                visits::take() as f64 / text.len() as f64
            };
            let (small, large) = (cost(small), cost(large));
            println!("{name:<22} {small:>6.1} {large:>6.1}");
            assert!(small <= limit && large <= limit, "{name}: {small} {large}");
            // Twice the input is at most 2.2 times the work, as NFR-016 asks of time.
            assert!(large <= 1.1 * small, "{name}: {small} {large}");
        }
    }

    #[test]
    fn red_02_nfr_016_visits_are_linear_for_whole_buffers() {
        check_visits(None, 20.0);
    }

    #[test]
    fn red_02_nfr_016_visits_are_linear_for_chunks() {
        check_visits(Some(4096), 30.0);
    }

    /// Every push searches the 12 held bytes again, once per lane.
    #[test]
    fn red_02_nfr_016_visits_are_linear_for_single_bytes() {
        check_visits(Some(1), 150.0);
    }
}
