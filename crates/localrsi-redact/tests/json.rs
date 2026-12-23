//! FR-029 and RED-40 to RED-44.
#![allow(clippy::unwrap_used)]

mod common;
mod reference;

use common::{github, jwt, pem};
use localrsi_redact::ByteRedactor;
use localrsi_types::{error::RedactError, redact::Redactor};
use proptest::prelude::*;
use reference::{Value, parse};

fn redact(raw: &str) -> String {
    let (text, _) = ByteRedactor.redact_json(raw).unwrap();
    let (again, second) = ByteRedactor.redact_json(&text).unwrap();
    assert_eq!(again, text, "not idempotent");
    assert!(second.is_clean(), "{text}: {second:?}");
    text
}

fn check(raw: &str, expected: &str) {
    assert_eq!(redact(raw), expected);
}

#[test]
fn fr_029_deep_nesting_does_not_overflow_the_stack() {
    for (open, close) in [("[", "]"), ("{\"a\":", "}")] {
        for depth in [10_000, 100_000] {
            let raw = format!(
                "{}\"password=SECRET\"{}",
                open.repeat(depth),
                close.repeat(depth)
            );
            let (text, report) = ByteRedactor.redact_json(&raw).unwrap();
            assert_eq!(text, raw.replace("SECRET", "[REDACTED:kv]"));
            assert_eq!(report.hits[0].count, 1);
        }
    }
    let secret = format!(
        "{{\"token\":{}7{}}}",
        "[".repeat(100_000),
        "]".repeat(100_000)
    );
    let text = ByteRedactor.redact_json(&secret).unwrap().0;
    assert!(text.contains("[\"[REDACTED:kv]\"]"));
}

#[test]
fn red_42_escapes_do_not_hide_a_secret() {
    check(
        r#"{"\u0070assword": "SECRET"}"#,
        r#"{"\u0070assword": "[REDACTED:kv]"}"#,
    );
    check(
        r#"["pass\u0077ord=SECRET\u0020x"]"#,
        r#"["password=[REDACTED:kv] x"]"#,
    );
    let key = pem("\n").replace('\n', "\\n");
    check(
        &format!(r#"{{"note":"a {key} b"}}"#),
        r#"{"note":"a [REDACTED:pem] b"}"#,
    );
}

#[test]
fn red_43_everything_beneath_a_secret_key_goes() {
    check(
        r#"{"credentials": {"id": 7, "list": ["SECRET", -1.5e3, {"x": "SECRET"}], "on": true, "n": null, "e": ""}, "after": 8}"#,
        r#"{"credentials": {"id": "[REDACTED:kv]", "list": ["[REDACTED:kv]", "[REDACTED:kv]", {"x": "[REDACTED:kv]"}], "on": true, "n": null, "e": ""}, "after": 8}"#,
    );
    check(
        r#"{"Authorization": "Basic SECRET", "Set-Cookie": ["a=SECRET"], "max_tokens": 5}"#,
        r#"{"Authorization": "[REDACTED:auth]", "Set-Cookie": ["[REDACTED:cookie]"], "max_tokens": 5}"#,
    );
    check(
        r#"[{"token": 5}, {"ok": 5}, 5]"#,
        r#"[{"token": "[REDACTED:kv]"}, {"ok": 5}, 5]"#,
    );
}

#[test]
fn red_44_embedded_json_is_opened() {
    let mut raw = r#"{"password":12345,"note":"keep"}"#.to_owned();
    for _ in 0..4 {
        raw = Value::Object(vec![("body".to_owned(), Value::Text(raw))]).to_string();
    }
    let text = redact(&raw);
    assert!(!text.contains("12345") && text.contains("keep"));
    // Deeper levels are plain text, which still finds the key.
    for _ in 0..3 {
        raw = Value::Array(vec![Value::Text(raw)]).to_string();
    }
    let text = redact(&raw);
    assert!(!text.contains("12345") && text.contains("keep"));
    // Text that only looks like JSON.
    check(r#"["{password=SECRET"]"#, r#"["{password=[REDACTED:kv]"]"#);
}

#[test]
fn fr_029_keys_can_hold_secrets_too() {
    let raw = format!(r#"{{"{}x1": {{"{}": 1}}}}"#, github(), jwt());
    check(&raw, r#"{"[REDACTED:vendor]": {"[REDACTED:jwt]": 1}}"#);
}

#[test]
fn fr_029_untouched_tokens_keep_their_spelling() {
    for raw in [
        "0",
        " [ 1.0 , 1e400, 12345678901234567890123, -0 ] \n",
        r#"{"a":"\u00e9\/\ud800 \ud83d\ude00","b":[],"c":{},"a":1}"#,
        "\"\"",
        "null",
    ] {
        check(raw, raw);
    }
}

#[test]
fn fr_029_invalid_json_is_an_error_with_its_offset() {
    for (raw, at) in [
        ("", 0),
        ("  ", 2),
        ("{", 1),
        ("[1,]", 3),
        ("{\"a\" 1}", 5),
        ("{\"a\":1,}", 7),
        ("[1 2]", 3),
        ("[1}", 2),
        ("1 2", 2),
        ("]", 0),
        ("01", 1),
        ("1.", 2),
        ("-", 1),
        ("tru", 0),
        ("\"a", 2),
        ("\"\n\"", 1),
        ("\"\\x\"", 1),
        ("\"\\u12g4\"", 1),
        ("{1:2}", 1),
    ] {
        let result = ByteRedactor.redact_json(raw);
        assert!(
            matches!(result, Err(RedactError::InvalidJson { offset }) if offset == at),
            "{raw:?}: {result:?}"
        );
    }
}

fn document() -> impl Strategy<Value = Value> {
    let text = prop_oneof![
        "\\PC{0,12}",
        Just("password=SECRET\"x\\ y".to_owned()),
        Just("{\"token\":\"SECRET\"}".to_owned()),
        Just("[1, \"a".to_owned()),
        Just("null".to_owned()),
    ];
    let leaf = prop_oneof![
        prop::sample::select(vec!["null", "true", "false", "-0.5e-3"])
            .prop_map(|raw| Value::Raw(raw.to_owned())),
        any::<i64>().prop_map(|n| Value::Raw(n.to_string())),
        text.prop_map(Value::Text),
    ];
    leaf.prop_recursive(5, 60, 6, |inner| {
        let key = prop_oneof!["[a-z]{1,4}", Just("api_key".to_owned())];
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..6).prop_map(Value::Array),
            prop::collection::vec((key, inner), 0..6).prop_map(Value::Object),
        ]
    })
}

/// A name of whole words in one of the usual spellings.
fn name() -> impl Strategy<Value = String> {
    let word = |list: &[&str]| {
        prop::sample::select(list.iter().map(|w| w.to_string()).collect::<Vec<_>>())
    };
    let before = word(&["", "db", "forward", "x", "max"]);
    let core = word(&[
        "password",
        "passwords",
        "secret",
        "token",
        "api key",
        "api keys",
        "account key",
        "encryption key",
        "access key",
        "pass",
        "primary key",
        "tokens",
        "cookie",
        "authorization",
        "note",
        "monkey",
        "pwd",
    ]);
    let after = word(&["", "prod", "base", "count", "name", "id", "1"]);
    (before, core, after, 0..4).prop_map(|(before, core, after, style)| {
        let joined = format!("{before} {core} {after}");
        let words: Vec<_> = joined.split_whitespace().collect();
        match style {
            0 => words.join("_"),
            1 => words.join("-").to_uppercase(),
            2 => words.join(" "),
            _ => words
                .iter()
                .enumerate()
                .fold(String::new(), |name, (i, word)| {
                    let (first, rest) = word.split_at(usize::from(i > 0));
                    name + &first.to_uppercase() + rest
                }),
        }
    })
}

/// Documents about names. Their strings hold no secret by themselves.
fn named() -> impl Strategy<Value = Value> {
    let leaf = prop_oneof![
        prop::sample::select(vec!["null", "true", "7", "-0.5"])
            .prop_map(|raw| Value::Raw(raw.to_owned())),
        prop::sample::select(vec!["", "null", "leaf", "a \"b\" c"])
            .prop_map(|text| Value::Text(text.to_owned())),
        name().prop_map(Value::Text),
    ];
    leaf.prop_recursive(4, 40, 4, |inner| {
        let fixed = prop::sample::select(vec!["name", "Value", "value", "key", "Name", "type"]);
        let key = prop_oneof![3 => fixed.prop_map(str::to_owned), 1 => name()];
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..4).prop_map(Value::Array),
            prop::collection::vec((key, inner), 0..5).prop_map(Value::Object),
        ]
    })
}

/// Same containers and keys. Leaves may only turn into redacted strings.
fn same_shape(before: &Value, after: &Value) -> bool {
    match (before, after) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_shape(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((k, a), (l, b))| k == l && same_shape(a, b))
        }
        (a, b) => a == b || matches!(b, Value::Text(text) if text.contains("[REDACTED:")),
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1000, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn fr_029_output_is_valid_json_of_the_same_shape(value in document()) {
        let raw = value.to_string();
        let text = redact(&raw);
        let parsed = parse(&text).unwrap();
        prop_assert!(same_shape(&value, &parsed), "{} -> {}", raw, text);
        prop_assert!(!text.contains("SECRET"));
    }

    /// P2-M16: names, name and value members in either order, and header tuples.
    #[test]
    fn p2_m16_the_json_walker_equals_the_reference(value in named()) {
        let raw = value.to_string();
        let expected = reference::redact(&value, None);
        prop_assert_eq!(parse(&redact(&raw)).unwrap(), expected, "{}", raw);
    }

    #[test]
    fn fr_029_arbitrary_text_never_panics(text in "[\\[\\]{}\",:\\\\0-9a-u. -]{0,80}") {
        let accepted = ByteRedactor.redact_json(&text).is_ok();
        prop_assert_eq!(accepted, parse(&text).is_some(), "{:?}", text);
    }
}
