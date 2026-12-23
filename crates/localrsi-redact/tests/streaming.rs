//! FR-028, NFR-016 and RED-01 to RED-07 on long, hostile and random input.
#![allow(clippy::unwrap_used)]

mod common;

use common::{Rng, adversarial, extra, stream, transcript, vectors, whole};
use localrsi_redact::ByteRedactor;
use localrsi_types::redact::Redactor;
use proptest::prelude::*;

const HOLD_MAX: usize = 64 * 1024;

fn random_chunks<'a>(bytes: &'a [u8], rng: &mut Rng, largest: usize) -> Vec<&'a [u8]> {
    let mut rest = bytes;
    let mut chunks = vec![];
    while !rest.is_empty() {
        let (head, tail) = rest.split_at(rest.len().min(1 + rng.below(largest)));
        chunks.push(head);
        rest = tail;
    }
    chunks
}

#[test]
fn red_01_long_transcripts_do_not_depend_on_chunks() {
    let text = transcript(300_000);
    let expected = whole(&text);
    let mut rng = Rng(3);
    for largest in [1, 7, 100, 5000, 200_000] {
        let (output, report) = stream(random_chunks(text.as_bytes(), &mut rng, largest));
        assert!(output == expected.0.as_bytes(), "chunks up to {largest}");
        assert_eq!(report, expected.1);
    }
}

#[test]
fn red_01_hostile_input_does_not_depend_on_chunks() {
    let mut rng = Rng(5);
    for (name, text) in adversarial(150_000) {
        let expected = whole(&text);
        for largest in [40, 3000, 100_000] {
            let (output, report) = stream(random_chunks(text.as_bytes(), &mut rng, largest));
            assert!(output == expected.0.as_bytes(), "{name}, chunks {largest}");
            assert_eq!(report, expected.1, "{name}");
        }
    }
}

/// The hold limit counts from the anchor, so both modes overflow at the same byte (RED-07).
#[test]
fn red_07_undecided_at_the_limit_is_redacted_in_every_mode() {
    for lead in [
        "eyJ",
        "x eyJa.",
        "postgres://",
        "http://",
        "basic ",
        "http://u:p/",
    ] {
        for extra in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 5000] {
            let text = format!("{lead}{}@h b", "a".repeat(HOLD_MAX - 12 + extra));
            let expected = whole(&text);
            let mut rng = Rng(extra as u64);
            for largest in [97, 40_000] {
                let (output, report) = stream(random_chunks(text.as_bytes(), &mut rng, largest));
                assert!(output == expected.0.as_bytes(), "{lead} {extra}");
                assert_eq!(report, expected.1);
            }
        }
        let long = format!("{lead}{} b", "a".repeat(2 * HOLD_MAX));
        let output = whole(&long).0;
        assert!(output.ends_with("[REDACTED:overflow] b"), "{lead}");
        assert_eq!(whole(&output).0, output);
    }
}

#[test]
fn red_03_long_secrets_need_no_buffer() {
    let mut stream = ByteRedactor.stream();
    let mut out = vec![];
    stream.push(b"password=\"", &mut out).unwrap();
    for _ in 0..100 {
        stream.push(&[b'x'; 50_000], &mut out).unwrap();
    }
    stream.push(b"\" done", &mut out).unwrap();
    let report = stream.finish(&mut out);
    assert_eq!(out, b"password=\"[REDACTED:kv]\" done");
    assert_eq!(report.bytes_scanned, 5_000_016);
}

fn cases() -> Vec<(String, String)> {
    let vectors = vectors().into_iter();
    vectors
        .map(|(_, input, output)| (input, output))
        .chain(extra())
        .collect()
}

/// Every pair of cases, one per line, so no recognizer breaks the next one.
#[test]
fn red_04_neighbours_do_not_interfere() {
    let cases: Vec<(String, String)> = cases()
        .into_iter()
        // These legitimately run to the end of the line or input.
        .filter(|(input, _)| {
            let lower = input.to_lowercase();
            !lower.contains("begin")
                && !lower.contains("authorization")
                && !lower.contains("cookie")
        })
        .collect();
    for (left, left_out) in &cases {
        for (right, right_out) in &cases {
            let (output, _) = whole(&format!("{left}\n{right}"));
            assert_eq!(output, format!("{left_out}\n{right_out}"));
        }
    }
}

fn fragment() -> impl Strategy<Value = String> {
    let mut parts: Vec<String> = [
        "password",
        "=",
        ":",
        ": ",
        "'",
        "\"",
        "\\",
        "\\\"",
        "''",
        " ",
        "\n",
        "\\n",
        ",",
        ";",
        "&",
        "a",
        "b=",
        "@",
        "/",
        "?",
        "#",
        "://",
        "postgres://",
        "http://",
        "eyJ",
        ".",
        "=",
        "bearer ",
        "basic ",
        "token",
        "secret",
        "_",
        "-",
        "key",
        "api_",
        "authorization",
        "cookie",
        "-----",
        "END",
        "{",
        "}",
        "[",
        "]",
        "null",
        "[REDACTED:kv]",
        "[REDACTED:",
        "é",
        "AKIA",
        "sk-",
        "PASSWORD 'x'",
        "aws4-hmac-sha256 Credential=",
        "8080",
        "ABCDEFGHIJKLMNOPQRST",
        "<",
        ">",
        // The shapes of P2-M13 to P2-M16.
        ")",
        "|",
        "                 ",
        "--password ",
        "<password>",
        "</password>",
        "<",
        "password: |\n  ",
        "password: >-\\n  ",
        "\n  ",
        "\\n  ",
        "\"name\":\"DB_PASS\"",
        "\"value\":\"",
        "\"value\":1",
        "\\\"value\\\":\\\"",
        "'name': 'Cookie'",
        "'value': '",
        "\"type\":\"env\"",
        "[\"cookie\",",
        "(\"x-api-key\", \"",
        "\"api_keys\": [\"",
        "QUJDREVGR0hJSktMTU5PUA",
        "\n> ",
        "\\n\" +\n\"",
        "s",
        "_PROD",
        "Base",
        "1",
    ]
    .map(str::to_owned)
    .to_vec();
    parts.push(["-----BEGIN ", "PRIVATE KEY-----"].concat());
    prop::sample::select(parts)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 3000, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn red_01_fragment_soup_does_not_depend_on_chunks(
        parts in prop::collection::vec(fragment(), 0..40),
        seed in any::<u64>(),
        largest in 1usize..30,
    ) {
        let text = parts.concat();
        let expected = whole(&text);
        let chunks = random_chunks(text.as_bytes(), &mut Rng(seed), largest);
        let (output, report) = stream(chunks);
        prop_assert_eq!(String::from_utf8(output).unwrap(), expected.0);
        prop_assert_eq!(report, expected.1);
    }

    /// On whole documents. Garbage is another matter: a secret without an end can swallow the very
    /// bytes that made something else no secret.
    #[test]
    fn red_04_documents_are_idempotent(
        parts in prop::collection::vec((0usize..1000, 0usize..3), 1..8),
    ) {
        let mut cases = cases();
        cases.retain(|(input, output)| {
            // Negative cases that spell the word, and keys without an end.
            !output.contains("SECRET") && input.contains("BEGIN") == input.contains("END ")
        });
        let mut text = String::new();
        for (case, join) in parts {
            text.push_str(&cases[case % cases.len()].0);
            text.push_str(["\n", "\n\n", "\n> "][join]);
        }
        let once = whole(&text).0;
        prop_assert!(!once.contains("SECRET"), "{}", once);
        let (twice, second) = whole(&once);
        prop_assert_eq!(&twice, &once);
        prop_assert!(second.is_clean(), "{:?}: {:?}", once, second);
    }

    /// RED-06 and freedom from panics, on bytes that need not be UTF-8.
    #[test]
    fn red_06_arbitrary_bytes_pass_through_every_chunking(
        bytes in prop::collection::vec(any::<u8>(), 0..600),
        seed in any::<u64>(),
    ) {
        let (once, report) = stream([bytes.as_slice()]);
        let (cut, cut_report) = stream(random_chunks(&bytes, &mut Rng(seed), 9));
        prop_assert_eq!(&once, &cut);
        prop_assert_eq!(&report, &cut_report);
        if report.is_clean() {
            prop_assert_eq!(once, bytes);
        }
    }

    #[test]
    fn red_06_arbitrary_text_stays_utf_8(text in "\\PC{0,200}", secret in "[A-Za-z0-9]{8,40}") {
        whole(&text);
        // The value ends at the first separator, so `text` starts with one.
        let (output, _) = whole(&format!("{text}\npassword={secret}\u{a0}{secret} {text}"));
        prop_assert!(!output.contains(&secret) || text.contains(&secret));
    }

    #[test]
    fn nfr_016_generated_secrets_never_survive(
        secret in "SECRET[A-Za-z0-9+/_.!$%^*-]{4,60}",
        form in 0usize..12,
    ) {
        let text = match form {
            0 => format!("password={secret} x"),
            1 => format!("{{\"api_key\":\"{secret}\"}}"),
            2 => format!("Authorization: Bearer {secret}\n"),
            3 => format!("postgres://u:{secret}@h/db"),
            4 => format!("redis://:{secret}@h"),
            5 => format!("Cookie: a={secret}; b={secret}\n"),
            6 => format!("PASSWORD '{secret}''{secret}'"),
            7 => format!("{{\\\"client_secret\\\":\\\"{secret}\\\"}}"),
            8 => format!("https://u:{secret}@h/p"),
            9 => format!("X-Api-Key: {secret}"),
            10 => format!("https://h/?token={secret}&a=b"),
            _ => format!("db-passwd: '{secret}'"),
        };
        let (output, report) = whole(&text);
        prop_assert!(!output.contains("SECRET"), "{} -> {}", text, output);
        prop_assert!(!report.is_clean());
        let (again, second) = whole(&output);
        prop_assert_eq!(again, output);
        prop_assert!(second.is_clean());
    }
}
