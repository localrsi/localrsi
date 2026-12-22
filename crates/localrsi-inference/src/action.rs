//! Typed values out of model text (FR-034).

use std::fmt;

use localrsi_types::redact::{Redacted, Redactor};
use serde::de::{DeserializeOwned, IgnoredAny};

/// Longest text that is searched for an action.
const TEXT_MAX: usize = 256 * 1024;

/// Recorded as `invalid_action`. Holds no model text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidAction {
    pub reason: &'static str,
}

impl fmt::Display for InvalidAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid_action: {}", self.reason)
    }
}

impl std::error::Error for InvalidAction {}

/// Parses `text` as one JSON value of type `T`, with at most two repairs:
///
/// 1. take the first JSON object or array out of prose or a code fence;
/// 2. drop commas before a closing bracket, and add closing brackets that are missing.
///
/// A repair never changes a value. Output that ends inside a string or a number stays invalid:
/// `WHERE x = 1` may have been going to be `WHERE x = 10`.
pub fn parse_action<T: DeserializeOwned>(text: &str) -> Result<T, InvalidAction> {
    if text.len() > TEXT_MAX {
        return Err(InvalidAction {
            reason: "the output is too long",
        });
    }
    if let Ok(action) = serde_json::from_str(text) {
        return Ok(action);
    }
    let Some(start) = text.find(['{', '[']) else {
        return Err(InvalidAction {
            reason: "the output has no JSON object",
        });
    };
    let (end, _) = scan(&text[start..]);
    let found = &text[start..start + end];
    if let Ok(action) = serde_json::from_str(found) {
        return Ok(action);
    }
    serde_json::from_str(&scan(found).1).map_err(|_| InvalidAction {
        reason: "the JSON does not match the action grammar",
    })
}

/// Walks one value that starts with a bracket. Returns its length, and a copy without trailing
/// commas and with its open brackets closed, if the text ends after a complete value.
fn scan(text: &str) -> (usize, String) {
    let mut fixed = String::with_capacity(text.len() + 8);
    let mut open = Vec::new();
    let (mut in_string, mut escaped) = (false, false);
    for (at, c) in text.char_indices() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            fixed.push(c);
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' => {
                drop_comma(&mut fixed);
                // A wrong bracket is kept: the parser then reports it.
                if open.last() == Some(&c) {
                    open.pop();
                }
            }
            _ => {}
        }
        fixed.push(c);
        if open.is_empty() {
            return (at + c.len_utf8(), fixed);
        }
    }
    // A string, a bracket, `true`, `false` or `null` is complete. A number may go on.
    let complete = |c: char| matches!(c, '"' | '}' | ']' | ',' | 'e' | 'l');
    if !in_string && fixed.trim_end().ends_with(complete) {
        drop_comma(&mut fixed);
        fixed.extend(open.iter().rev());
    }
    (text.len(), fixed)
}

fn drop_comma(text: &mut String) {
    let kept = text.trim_end();
    if let Some(kept) = kept.strip_suffix(',') {
        text.truncate(kept.len());
    }
}

/// Arguments of a tool call. Valid JSON if the model's text was, or could be repaired. Otherwise
/// the text as it came, which the caller's parser then records as `invalid_action`.
pub(crate) fn arguments(raw: &str, redactor: &dyn Redactor) -> Redacted<String> {
    if raw.trim().is_empty() {
        return Redacted::literal("{}");
    }
    let is_json = |text: &str| serde_json::from_str::<IgnoredAny>(text).is_ok();
    let repaired;
    let text = if is_json(raw) {
        raw
    } else {
        repaired = scan(raw.trim_start()).1;
        if is_json(&repaired) { &repaired } else { raw }
    };
    Redacted::json(redactor, text).unwrap_or_else(|_| Redacted::text(redactor, raw))
}

#[cfg(test)]
mod tests {
    use localrsi_redact::ByteRedactor;
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, PartialEq, Deserialize)]
    #[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
    enum Action {
        Sql { query: String },
        Finish { tags: Vec<String> },
    }

    fn sql(query: &str) -> Result<Action, InvalidAction> {
        Ok(Action::Sql {
            query: query.to_owned(),
        })
    }

    #[test]
    fn fr_034_valid_and_repairable_output_parses() {
        for (text, expected) in [
            (r#"{"action":"sql","query":"SELECT 1"}"#, sql("SELECT 1")),
            (
                "I will look.\n```json\n{\"action\":\"sql\",\"query\":\"SELECT '}' \\\"x\\\"\"}\n```\nDone {",
                sql("SELECT '}' \"x\""),
            ),
            (r#"{"action":"sql","query":"SELECT 1",}"#, sql("SELECT 1")),
            (r#"{"action":"sql","query":"SELECT 1""#, sql("SELECT 1")),
            (
                r#"{"action":"finish","tags":["a","b", ], "#,
                Ok(Action::Finish {
                    tags: vec!["a".into(), "b".into()],
                }),
            ),
        ] {
            assert_eq!(parse_action::<Action>(text), expected, "{text}");
        }
    }

    #[test]
    fn fr_034_invalid_action_never_panics() {
        let deep = "[".repeat(100_000);
        let long = "x".repeat(TEXT_MAX + 1);
        for text in [
            "",
            "no json",
            "{",
            "}{",
            "{]",
            r#"{"action":"drop"}"#,
            r#"{"action":"sql","query":"a","extra":1}"#,
            r#"{"action":"sql","query":"\"#,
            // Cut inside a value.
            r#"{"action":"sql","query":"SELECT a FROM t WHERE x = 1"#,
            "{\"\\",
            "\u{0}{\u{1f600}",
            &deep,
            &long,
        ] {
            assert!(parse_action::<Action>(text).is_err(), "{:.40}", text);
        }
        // Every cut of a valid text ends in a value or an error.
        let text = "é```{\"action\":\"finish\",\"tags\":[\"日本\\n\",\"b\"]}```";
        for (at, _) in text.char_indices() {
            let _ = parse_action::<Action>(&text[..at]);
        }
    }

    #[test]
    fn arguments_are_redacted_and_repaired() {
        let read = |raw| arguments(raw, &ByteRedactor).into_inner();
        assert_eq!(read(r#"{"a":1}"#), r#"{"a":1}"#);
        assert_eq!(read(r#"{"a":["x","y","#), r#"{"a":["x","y"]}"#);
        assert_eq!(read(r#"{"a":[1,2"#), r#"{"a":[1,2"#, "the 2 may go on");
        assert_eq!(read(""), "{}");
        assert_eq!(read("not json"), "not json");
        for raw in [
            r#"{"password":"hunter2hunter2"}"#,
            "password=hunter2hunter2 (",
        ] {
            assert!(!read(raw).contains("hunter2"), "{raw}");
        }
    }
}
