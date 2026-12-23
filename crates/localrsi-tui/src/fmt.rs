//! Text and number formatting. Every string from a store or an event passes through [`clean`].

use std::{borrow::Cow, fmt::Debug, fmt::Display};

use localrsi_types::{num::PValue, time::UnixMillis};
use ratatui::text::Span;

/// Longest text kept for one row. A line of a 240-column terminal fits, twice.
const MAX_CHARS: usize = 480;

/// Identifiers and statements come from the data source, so they may hold escape sequences,
/// bidirectional controls or characters without a glyph that would forge or hide what the operator
/// reads.
#[must_use]
pub fn clean(raw: &str) -> String {
    raw.chars()
        .take(MAX_CHARS)
        .map(|c| match c {
            '\u{00ad}'
            | '\u{061c}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}' => '\u{fffd}',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect()
}

/// At most `width` columns, with `…` in the last one when something was cut.
#[must_use]
pub fn clip(text: &str, width: usize) -> Cow<'_, str> {
    if text.is_ascii() && text.len() <= width || Span::raw(text).width() <= width {
        return Cow::Borrowed(text);
    }
    if width == 0 {
        return Cow::Borrowed("");
    }
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        let columns = if c.is_ascii() {
            1
        } else {
            Span::raw(c.to_string()).width()
        };
        if used + columns + 1 > width {
            break;
        }
        used += columns;
        out.push(c);
    }
    out.push('…');
    Cow::Owned(out)
}

/// [`clip`], then spaces up to exactly `width` columns.
#[must_use]
pub fn cell(text: &str, width: usize) -> String {
    let text = clip(text, width);
    let pad = width.saturating_sub(Span::raw(text.as_ref()).width());
    format!("{text}{:pad$}", "")
}

/// Right-aligned [`cell`].
#[must_use]
pub fn right(text: &str, width: usize) -> String {
    let text = clip(text, width);
    let pad = width.saturating_sub(Span::raw(text.as_ref()).width());
    format!("{:pad$}{text}", "")
}

/// Word wrap to at most `lines` lines. The last one ends with `…` if text is left over.
#[must_use]
pub fn wrap(text: &str, width: usize, lines: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    if width == 0 || lines == 0 {
        return out;
    }
    let mut words = text.split_whitespace().peekable();
    while let Some(word) = words.next() {
        let joined = if current.is_empty() {
            word.to_owned()
        } else {
            format!("{current} {word}")
        };
        if Span::raw(joined.as_str()).width() <= width {
            current = joined;
        } else {
            if out.len() + 1 == lines {
                let rest: Vec<&str> = words.collect();
                current = clip(&format!("{joined} {}", rest.join(" ")), width).into_owned();
                break;
            }
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            current = clip(word, width).into_owned();
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Below this, `PValue::p` is floored and only the logarithm is exact.
const LOG10_FLOOR: f64 = -307.0;

fn from_log10(log10: f64, digits: usize) -> String {
    let exponent = log10.floor();
    let mantissa = format!("{:.digits$}", 10f64.powf(log10 - exponent));
    if mantissa.starts_with("10") {
        format!("{:.digits$}e{}", 1.0, exponent + 1.0)
    } else {
        format!("{mantissa}e{exponent}")
    }
}

/// Three significant digits: `0.0312`, `3.75e-7`, `1.00e-400`. Never `0.0`.
#[must_use]
pub fn p_value(p: PValue) -> String {
    if p.log10_p() < LOG10_FLOOR {
        from_log10(p.log10_p(), 2)
    } else if p.p() < 1e-3 {
        format!("{:.2e}", p.p())
    } else {
        format!("{:.4}", p.p())
    }
}

/// The stored value with every digit it has.
#[must_use]
pub fn p_exact(p: PValue) -> String {
    if p.log10_p() < LOG10_FLOOR {
        from_log10(p.log10_p(), 6)
    } else if p.p() < 1e-3 {
        format!("{:e}", p.p())
    } else {
        p.p().to_string()
    }
}

/// A significance level such as `0.025` or `4.77e-8`.
#[must_use]
pub fn level(value: f64) -> String {
    if value != 0.0 && value.abs() < 1e-3 {
        format!("{value:.2e}")
    } else {
        let text = format!("{value:.6}");
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Signed effect or metric with four significant digits at most.
#[must_use]
pub fn signed(value: f64) -> String {
    let size = value.abs();
    if size != 0.0 && !(1e-3..1e5).contains(&size) {
        format!("{value:+.2e}")
    } else {
        format!("{value:+.3}")
    }
}

/// `12,345`, then `1.23M`.
#[must_use]
pub fn count(value: u64) -> String {
    const UNITS: [(f64, char); 3] = [(1e12, 'T'), (1e9, 'G'), (1e6, 'M')];
    for (size, unit) in UNITS {
        if value as f64 >= size {
            return format!("{:.2}{unit}", value as f64 / size);
        }
    }
    if value >= 1_000 {
        format!("{},{:03}", value / 1_000, value % 1_000)
    } else {
        value.to_string()
    }
}

/// Decimal units, as in the memory budget of `08`, section 7.3.
#[must_use]
pub fn bytes(value: u64) -> String {
    const UNITS: [(f64, &str); 3] = [(1e9, "GB"), (1e6, "MB"), (1e3, "kB")];
    for (size, unit) in UNITS {
        if value as f64 >= size {
            return format!("{:.1} {unit}", value as f64 / size);
        }
    }
    format!("{value} B")
}

/// Thousandths as a percentage.
#[must_use]
pub fn percent(milli: u32) -> String {
    format!("{}.{}%", milli / 10, milli % 10)
}

/// `HH:MM:SS`, UTC.
#[must_use]
pub fn clock(at: UnixMillis) -> String {
    let seconds = at.0.div_euclid(1_000).rem_euclid(86_400);
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3_600,
        seconds / 60 % 60,
        seconds % 60
    )
}

/// First eight hex digits.
#[must_use]
pub fn short(id: &impl Display) -> String {
    let mut text = id.to_string();
    text.truncate(8);
    text
}

/// `HalfOpen` becomes `half open`. For field-less enum variants.
#[must_use]
pub fn words(value: &impl Debug) -> String {
    let mut out = String::new();
    for c in format!("{value:?}").chars() {
        if c.is_ascii_uppercase() && !out.is_empty() {
            out.push(' ');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// One of `▁▂▃▄▅▆▇█` per value, newest on the right.
#[must_use]
pub fn spark(values: &[f64], width: usize) -> String {
    const STEPS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let tail = &values[values.len().saturating_sub(width)..];
    let low = tail.iter().copied().fold(f64::INFINITY, f64::min);
    let high = tail.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    tail.iter()
        .map(|value| {
            let share = (value - low) / (high - low);
            // A flat series has share NaN and is drawn in the middle.
            let step = if share.is_finite() {
                (share * 7.0).round() as usize
            } else {
                3
            };
            STEPS[step.min(7)]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p_values_keep_their_magnitude() {
        let p = |v| p_value(PValue::new(v).unwrap());
        assert_eq!(p(3.75e-7), "3.75e-7");
        assert_eq!(p(1e-12), "1.00e-12");
        assert_eq!(p(0.0312), "0.0312");
        assert_eq!(p(1.0), "1.0000");
        let deep = |v| PValue::from_log10(v).unwrap();
        assert_eq!(p_value(deep(-400.0)), "1.00e-400");
        assert_eq!(p_value(deep(-399.0001)), "1.00e-399");
        assert_eq!(p_value(deep(-5_000.5)), "3.16e-5001");
        assert_eq!(
            p_exact(PValue::new(3.751_234_5e-7).unwrap()),
            "3.7512345e-7"
        );
        for exponent in 1..=6_000 {
            let text = p_value(deep(-f64::from(exponent) / 3.0));
            assert!(
                text.chars().any(|c| ('1'..='9').contains(&c)),
                "{exponent}: {text}"
            );
            assert!(!text.starts_with("0.0000"), "{exponent}: {text}");
        }
    }

    #[test]
    fn levels_and_counts() {
        assert_eq!(level(0.025), "0.025");
        assert_eq!(level(0.05 / 2f64.powi(20)), "4.77e-8");
        assert_eq!(count(999), "999");
        assert_eq!(count(77_012), "77,012");
        assert_eq!(count(9_200_000), "9.20M");
        assert_eq!(bytes(7_200_000), "7.2 MB");
        assert_eq!(percent(1_000), "100.0%");
        assert_eq!(clock(UnixMillis(-1)), "23:59:59");
        assert_eq!(signed(0.0), "+0.000");
        assert_eq!(signed(1e-15), "+1.00e-15");
        assert_eq!(signed(1e308), "+1.00e308");
    }

    #[test]
    fn clipping_counts_columns_not_bytes() {
        assert_eq!(clip("abcdef", 4), "abc…");
        assert_eq!(clip("abcd", 4), "abcd");
        assert_eq!(clip("日本語", 4), "日…");
        assert_eq!(clip("日本語", 0), "");
        assert_eq!(cell("日本語", 5), "日本…");
        assert_eq!(right("7", 3), "  7");
        assert_eq!(wrap("one two three four", 9, 2), ["one two", "three fo…"]);
        assert_eq!(wrap("one two", 9, 0), Vec::<String>::new());
    }

    #[test]
    fn terminal_escapes_are_removed() {
        let text = clean("a\u{1b}[2Jb\u{202e}c\nd");
        assert!(!text.chars().any(char::is_control));
        assert!(!text.contains('\u{202e}'));
        assert_eq!(clean(&"x".repeat(10_000)).len(), MAX_CHARS);
    }

    #[test]
    fn p2_l20_invisible_characters_are_made_visible() {
        for hidden in ['\u{61c}', '\u{ad}', '\u{e0000}', '\u{e0041}', '\u{e007f}'] {
            assert_eq!(
                clean(&format!("a{hidden}b")),
                "a\u{fffd}b",
                "{:x}",
                u32::from(hidden)
            );
        }
        // Their neighbors are text.
        for shown in ['\u{ac}', '\u{ae}', '\u{61b}', '\u{61d}', '\u{e0100}'] {
            assert_eq!(clean(&shown.to_string()), shown.to_string());
        }
    }

    #[test]
    fn sparklines_accept_any_series() {
        assert_eq!(spark(&[], 5), "");
        assert_eq!(spark(&[2.0, 2.0], 5), "▄▄");
        assert_eq!(spark(&[9.0, 0.0, 1.0], 2), "▁█");
        assert_eq!(spark(&[-1e308, 1e308], 5).chars().count(), 2);
    }
}
