//! Finds decode loops: a small model that repeats one unit until `max_tokens`.
//!
//! For every period `p` up to [`PERIOD_MAX`] it counts how long the text has equalled itself `p`
//! bytes earlier. That is exact, independent of chunk borders, and 512 comparisons per byte.
//! Tables and arrays differ from row to row, so their counts restart.

use crate::config::LoopPolicy;

const PERIOD_MAX: usize = 512;
/// Units up to this length occur in normal text: `-`, ` `, `| --- `, `0, `.
const SHORT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLoop {
    /// Length of the repeated unit in bytes.
    pub period: u32,
    pub repeats: u32,
}

/// About 4 KB, allocated on the first byte.
pub(crate) struct LoopGuard {
    policy: LoopPolicy,
    /// Ends with the newest byte. At least the last [`PERIOD_MAX`] bytes, at most four times that.
    history: Vec<u8>,
    /// Bytes in a row that equal the byte `p` places before, at index `PERIOD_MAX - p`. In this
    /// order it lines up with the end of `history`, so the compiler can use SIMD.
    runs: Vec<u32>,
    seen: usize,
}

impl LoopGuard {
    pub fn new(policy: LoopPolicy) -> Self {
        Self {
            policy,
            history: Vec::new(),
            runs: Vec::new(),
            seen: 0,
        }
    }

    pub fn reset(&mut self) {
        self.runs.fill(0);
        self.seen = 0;
    }

    pub fn push(&mut self, text: &str) -> Option<DecodeLoop> {
        if !self.policy.enabled {
            return None;
        }
        if self.runs.is_empty() {
            self.history.reserve_exact(4 * PERIOD_MAX);
            self.runs = vec![0; PERIOD_MAX];
        }
        text.bytes().find_map(|byte| self.byte(byte))
    }

    fn byte(&mut self, byte: u8) -> Option<DecodeLoop> {
        let known = self.seen.min(PERIOD_MAX);
        let before = &self.history[self.history.len() - known..];
        let mut longest = 0;
        for (run, &earlier) in self.runs[PERIOD_MAX - known..].iter_mut().zip(before) {
            *run = (*run + 1) * u32::from(earlier == byte);
            longest = longest.max(*run);
        }
        if self.history.len() == 4 * PERIOD_MAX {
            self.history.drain(..3 * PERIOD_MAX);
        }
        self.history.push(byte);
        self.seen += 1;

        let least = self.policy.min_bytes.min(self.policy.min_bytes_short) as usize;
        if longest as usize + PERIOD_MAX < least {
            return None;
        }
        let span = |period: usize| self.runs[PERIOD_MAX - period] as usize + period;
        let candidate = (1..=known).find(|period| span(*period) >= least)?;
        // A unit of 3 bytes also repeats every 9. The unit is the shortest period of this tail,
        // and its length decides which limit applies.
        let covered = span(candidate).saturating_sub(candidate);
        let period = (1..=candidate).find(|period| span(*period) >= covered)?;
        let least = if period <= SHORT {
            self.policy.min_bytes_short
        } else {
            self.policy.min_bytes
        };
        let repeats = span(period) / period;
        (span(period) >= least as usize && repeats >= self.policy.min_repeats as usize).then_some(
            DecodeLoop {
                period: period as u32,
                repeats: repeats as u32,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    fn run(text: &str) -> Option<(DecodeLoop, usize)> {
        let mut guard = LoopGuard::new(LoopPolicy::default());
        text.char_indices().find_map(|(at, c)| {
            let mut buffer = [0; 4];
            guard
                .push(c.encode_utf8(&mut buffer))
                .map(|found| (found, at))
        })
    }

    #[test]
    fn repeated_units_of_every_size_are_caught_early() {
        for (unit, period) in [
            ("the ", 4),
            ("I will check the table again. ", 30),
            ("SELECT count(*) FROM orders;\n", 29),
            ("日本語を", 12),
            ("0", 1),
        ] {
            let prefix = "Let me look at the data first.\n";
            let text = format!("{prefix}{}", unit.repeat(4096));
            let (found, at) = run(&text).unwrap_or_else(|| panic!("{unit:?} was missed"));
            assert_eq!(found.period, period, "{unit:?}");
            assert!(at < 2200 + prefix.len(), "{unit:?} at {at}");
        }
        let paragraph: String = (0..60).fold(String::new(), |mut text, i| {
            write!(text, "step{i} ").unwrap();
            text
        });
        let (found, at) = run(&paragraph.repeat(40)).unwrap();
        assert_eq!(found.period as usize, paragraph.len());
        assert!(at <= 8 * paragraph.len());
    }

    #[test]
    fn normal_repetitive_text_passes() {
        let mut table =
            "| region | month | orders | revenue |\n| --- | --- | --- | --- |\n".to_owned();
        for i in 0..400 {
            writeln!(
                table,
                "| north | 2026-{:02} | {} | 0.00 |",
                i % 12 + 1,
                1000 + i
            )
            .unwrap();
        }
        let wide = format!("|{}\n|{}\n", " a |".repeat(120), " --- |".repeat(120));
        let array: Vec<String> = (0..2000).map(|i| (i * 7919 % 1000).to_string()).collect();
        let zeros = format!("[{}0]", "0, ".repeat(400));
        let objects: Vec<String> = (0..300)
            .map(|i| format!(r#"{{"id": {i}, "ok": true, "value": null}}"#))
            .collect();
        let rule = format!(
            "{}\n{}\n{}",
            "-".repeat(200),
            "=".repeat(200),
            " ".repeat(400)
        );
        let same_rows = "| 0 | 0 | 0 | 0 | 0 |\n".repeat(20);
        for text in [
            table,
            wide,
            format!("[{}]", array.join(", ")),
            zeros,
            format!("[{}]", objects.join(",\n ")),
            rule,
            same_rows,
        ] {
            assert_eq!(run(&text), None, "{}", &text[..60]);
        }
    }

    #[test]
    fn chunks_and_reset_do_not_change_the_result() {
        let text = format!("start {}", "again and again, ".repeat(100));
        let mut whole = LoopGuard::new(LoopPolicy::default());
        let expected = whole.push(&text).unwrap();
        assert_eq!(run(&text).unwrap().0, expected);
        whole.reset();
        assert_eq!(whole.push("again and again, "), None);
        let mut off = LoopGuard::new(LoopPolicy {
            enabled: false,
            ..LoopPolicy::default()
        });
        assert_eq!(off.push(&text), None);
    }
}
