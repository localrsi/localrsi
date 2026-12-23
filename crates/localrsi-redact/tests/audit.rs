//! Regression tests for `11b`, P2-M13 to P2-M16: every example of the audit, the neighbours of
//! each one, and what must stay readable. The vectors S47 to S72 hold the short forms.
#![allow(clippy::unwrap_used)]

mod common;

use common::{pem, pem_block, pem_cut, pem_lines, stream, whole};
use localrsi_redact::ByteRedactor;
use localrsi_types::redact::Redactor;
use proptest::prelude::*;

/// `input` becomes `expected` in one pass, in chunks, and stays as it is in a second pass.
#[track_caller]
fn check(input: &str, expected: &str) {
    let (output, report) = whole(input);
    assert_eq!(output, expected, "input {input:?}");
    assert_eq!(report.is_clean(), input == expected, "input {input:?}");
    for size in [1, 2, 3, 7, 64] {
        let chunks = input.as_bytes().chunks(size);
        assert_eq!(
            stream(chunks),
            (expected.as_bytes().to_vec(), report.clone())
        );
    }
    let (again, second) = whole(&output);
    assert_eq!(again, output);
    assert!(second.is_clean(), "second pass over {output:?}");
}

#[track_caller]
fn stays(input: &str) {
    check(input, input);
}

#[track_caller]
fn check_json(input: &str, expected: &str) {
    let (output, _) = ByteRedactor.redact_json(input).unwrap();
    assert_eq!(output, expected, "input {input:?}");
    let (again, second) = ByteRedactor.redact_json(&output).unwrap();
    assert_eq!(again, output);
    assert!(second.is_clean());
}

// --- P2-M13 ------------------------------------------------------------------------------------

#[test]
fn p2_m13_a_secret_may_start_with_a_closing_bracket() {
    for closer in ["<", ">", ")", "}", "]"] {
        for secret in [
            closer.to_owned(),
            format!("{closer}x9SECRET"),
            format!("{closer}{closer}SECRET"),
        ] {
            check(
                &format!("password= {secret} z"),
                "password= [REDACTED:kv] z",
            );
        }
    }
}

#[test]
fn p2_m13_a_closing_bracket_inside_a_secret_does_not_end_it() {
    for closer in ["<", ">", ")", "}", "]", ")}", "]]]"] {
        check(
            &format!("password=ab{closer}SECRET z"),
            "password=[REDACTED:kv] z",
        );
        for after in [" z", ",z", "\"z", "\nz", "\\nz", "\\\"z", ""] {
            check(
                &format!("password=ab{closer}{after}"),
                &format!("password=[REDACTED:kv]{closer}{after}"),
            );
        }
    }
    check(
        r#"[{"a":{"token":1}},{"token":2}]"#,
        r#"[{"a":{"token":[REDACTED:kv]}},{"token":[REDACTED:kv]}]"#,
    );
    // Without a value there is nothing to redact.
    for text in [
        "password=",
        "password=\n}",
        "password=, x",
        r#"{"password":[],"secret":{}}"#,
    ] {
        stays(text);
    }
}

// --- P2-M14 ------------------------------------------------------------------------------------

/// Text before the blanks, after them, and the output for the part after them.
const ALIGNED: [(&str, &str, &str); 14] = [
    ("password:", "SECRET z", "[REDACTED:kv] z"),
    ("password =", "'SEC RET' z", "'[REDACTED:kv]' z"),
    ("password", "= SECRET z", "= [REDACTED:kv] z"),
    ("password:", "", ""),
    ("password:", "\nnext: 1", "\nnext: 1"),
    ("password:", "null z", "null z"),
    ("password:", "[REDACTED:kv] z", "[REDACTED:kv] z"),
    ("{\"password\":", "\"SECRET\"}", "\"[REDACTED:kv]\"}"),
    ("ALTER ROLE u PASSWORD", " 'SECRET'", " '[REDACTED:kv]'"),
    ("tool --password", " SECRET z", " [REDACTED:kv] z"),
    (
        "Authorization:",
        "Digest SECRET, SECRET\nz",
        "[REDACTED:auth]\nz",
    ),
    (
        "curl -H 'Cookie:",
        "a=SECRET; b=SECRET' z",
        "[REDACTED:cookie]' z",
    ),
    ("bearer", " SECRETabcdef z", " [REDACTED:auth] z"),
    ("basic", " U0VDUkVUOng= z", " [REDACTED:auth] z"),
];

#[test]
fn p2_m14_any_number_of_blanks_before_a_value() {
    for (before, after, expected) in ALIGNED {
        for n in 0..=200 {
            for blank in [" ", "\t"] {
                let blanks = blank.repeat(n);
                let (output, _) = whole(&format!("{before}{blanks}{after}"));
                assert_eq!(output, format!("{before}{blanks}{expected}"), "{n} blanks");
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 2000, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn p2_m14_blanks_across_chunk_borders(
        case in 0..ALIGNED.len(),
        blanks in "[ \t]{0,200}",
        cuts in prop::collection::vec(0usize..260, 0..5),
    ) {
        let (before, after, expected) = ALIGNED[case];
        let input = format!("{before}{blanks}{after}");
        let mut cuts: Vec<_> = cuts.into_iter().map(|cut| cut.min(input.len())).collect();
        cuts.extend([0, input.len()]);
        cuts.sort_unstable();
        let chunks = cuts.windows(2).map(|cut| &input.as_bytes()[cut[0]..cut[1]]);
        let (output, _) = stream(chunks);
        prop_assert_eq!(String::from_utf8(output).unwrap(), format!("{before}{blanks}{expected}"));
    }
}

/// Blanks go out as they come in: nothing is held back but the overlap of the anchors.
#[test]
fn p2_m14_blanks_need_no_memory() {
    let mut stream = ByteRedactor.stream();
    let mut out = vec![];
    stream.push(b"password:", &mut out).unwrap();
    for n in 1..=100 {
        stream.push(&[b' '; 40_000], &mut out).unwrap();
        assert_eq!(out.len(), "password:".len() + n * 40_000);
    }
    stream.push(b"SECRET z", &mut out).unwrap();
    stream.finish(&mut out);
    assert!(out.ends_with(b"  [REDACTED:kv] z"));
}

// --- P2-M15 ------------------------------------------------------------------------------------

#[test]
fn p2_m15_a_private_key_with_a_prefix_on_each_line() {
    for prefix in [
        "> ",
        "> > ",
        "| ",
        "# ",
        "// ",
        " * ",
        "    ",
        "app-1  | ",
        "2026-01-02T03:04:05.123456789Z stdout F ",
    ] {
        check(
            &format!("{}\n{prefix}bye", pem_lines(prefix, "")),
            &format!("{prefix}[REDACTED:pem]\n{prefix}bye"),
        );
    }
    // Text before the first line of the armor is no key.
    let armor = pem_block("PGP PRIVATE KEY BLOCK", "\n").replacen(
        '\n',
        "\nVersion: GnuPG v2\nComment: none\n\n",
        1,
    );
    check(&format!("{armor}\nbye"), "[REDACTED:pem]\nbye");
}

#[test]
fn p2_m15_a_private_key_in_joined_string_literals() {
    for (before, after) in [
        ("\"", "\\n\""),
        ("  \"", "\\n\" +"),
        ("'", "\\n' \\"),
        ("  '", "',"),
        ("  # \"", "\\n\","),
    ] {
        let (output, _) = whole(&format!("{}\nx = 1", pem_lines(before, after)));
        assert_eq!(output, format!("{before}[REDACTED:pem]{after}\nx = 1"));
    }
    let list = pem("\", \"");
    check(
        &format!("[\"{list}\"].join('\\n');"),
        "[\"[REDACTED:pem]\"].join('\\n');",
    );
    // The same source code inside a JSON string.
    let code = pem_lines("  \\\"", "\\\\n\\\"").replace('\n', "\\n");
    check(
        &format!(r#"{{"code":"k =\n{code}\nx = 1","n":1}}"#),
        r#"{"code":"k =\n  \"[REDACTED:pem]\\n\"\nx = 1","n":1}"#,
    );
}

#[test]
fn p2_m15_a_cut_key_ends_after_three_other_lines() {
    let key = pem_cut();
    check(
        &format!("{key}\n\n\none\n\ntwo\nthree\nfour\nfive"),
        "[REDACTED:pem]\nfour\nfive",
    );
    // A line of the key starts the count again.
    check(
        &format!("{key}\none\ntwo\nU0VDUkVUU0VDUkVU\none\ntwo\nthree\nfour"),
        "[REDACTED:pem]\nfour",
    );
    // The JSON around a cut key stays whole, and what follows is still scanned.
    let key = key.replace('\n', "\\n");
    check(
        &format!("{{\"key\":\"{key}\",\"n\":1}}\n{{\"password\":\"SECRET\"}}"),
        "{\"key\":\"[REDACTED:pem]\",\"n\":1}\n{\"password\":\"[REDACTED:kv]\"}",
    );
    check(
        &format!("{{\n  \"key\": \"{key}\",\n  \"n\": 1\n}}"),
        "{\n  \"key\": \"[REDACTED:pem]\",\n  \"n\": 1\n}",
    );
}

/// The name of a secret can be on a line that goes with a cut key. Then its value goes as well.
#[test]
fn p2_m15_a_cut_key_exposes_no_later_secret() {
    for line in [
        r#"{"password": "SECRET", "user": "bob"}"#,
        "{'password': b'SECRET', 'n': 1}",
        "password=SECRET",
        "db: {password: \"SECRET\"}",
    ] {
        for lines in 0..5 {
            let other = "other\n".repeat(lines);
            let (output, _) = whole(&format!("{}\n{other}{line}\nz", pem_cut()));
            assert!(!output.contains("SECRET"), "{output}");
        }
    }
}

// --- P2-M16 ------------------------------------------------------------------------------------

#[test]
fn p2_m16_names_with_a_secret_word_anywhere() {
    for name in [
        "SECRET_KEY_BASE",
        "DB_PASSWORD_PROD",
        "DB_PASS",
        "PASSWORD1",
        "AccountKey",
        "encryption_key",
        "passwords",
        "api_keys",
        "db.password.prod",
        "db-password-prod",
        "dbPasswordProd",
        "GITHUB_TOKEN_CI",
        "accessTokens",
        "password_hash",
    ] {
        for (before, after) in [("", "="), ("", ": "), ("export ", "="), ("- ", " := ")] {
            check(
                &format!("{before}{name}{after}SECRET z"),
                &format!("{before}{name}{after}[REDACTED:kv] z"),
            );
        }
        let (raw, clean) = (
            format!(r#"{{"{name}":"SECRET"}}"#),
            format!(r#"{{"{name}":"[REDACTED:kv]"}}"#),
        );
        check(&raw, &clean);
        check_json(&raw, &clean);
    }
    // These two words have a recognizer that takes the whole line.
    check(
        "token_authorization: Digest a, SECRET",
        "token_authorization: [REDACTED:auth]",
    );
}

#[test]
fn p2_m16_lists_below_a_plural_name() {
    check(
        "api_keys = [ 'SECRET', \"SE'CRET\", ['SECRET'], 7 ] z",
        "api_keys = [ '[REDACTED:kv]'] z",
    );
    check(
        r#"{\"passwords\":[\"\",\"SECRET]\"],\"n\":[1]}"#,
        r#"{\"passwords\":[\"[REDACTED:kv]\"],\"n\":[1]}"#,
    );
    stays(r#"{"passwords":[""],"secrets":[]}"#);
}

#[test]
fn p2_m16_command_line_flags() {
    for flag in [
        "--password",
        "--db-password",
        "--api-key",
        "-password",
        "--pass",
        "--token",
    ] {
        check(
            &format!("tool {flag} SECRET --user u"),
            &format!("tool {flag} [REDACTED:kv] --user u"),
        );
        check(
            &format!("tool {flag} 'SEC RET' u"),
            &format!("tool {flag} '[REDACTED:kv]' u"),
        );
        check(
            &format!(r#"["tool", "{flag}", "SECRET", "-u"]"#),
            &format!(r#"["tool", "{flag}", "[REDACTED:kv]", "-u"]"#),
        );
        check_json(
            &format!(r#"["tool","{flag}","SECRET","-u"]"#),
            &format!(r#"["tool","{flag}","[REDACTED:kv]","-u"]"#),
        );
    }
    for text in [
        "docker login --password-stdin registry.example.com",
        "tool --password --user u",
        "tool --password -u u",
        "tool --password",
        "psql --no-password db",
        "tool --max-tokens 5",
        r#"add_argument("--password", "-p", help="x")"#,
    ] {
        stays(text);
    }
}

#[test]
fn p2_m16_xml_elements() {
    check(
        "<c><user>u</user><db:password>SEC RET</db:password></c>",
        "<c><user>u</user><db:password>[REDACTED:kv]</db:password></c>",
    );
    check(
        "<Password>\n  SECRET\n</Password>",
        "<Password>\n  [REDACTED:kv]\n</Password>",
    );
    check(
        r#"{"x":"<api_key>SECRET<\/api_key>"}"#,
        r#"{"x":"<api_key>[REDACTED:kv]<\/api_key>"}"#,
    );
    check("<password>SECRET", "<password>[REDACTED:kv]");
    for text in [
        "<password></password><token>\n</token>",
        "tool -p<password> -h <host>",
        "Send `Bearer <token>` with <b>every</b> request.",
        "<max_tokens>5</max_tokens>",
    ] {
        stays(text);
    }
}

#[test]
fn p2_m16_a_name_and_a_value_in_two_members() {
    for (raw, clean) in [
        (
            r#"{"name":"DB_PASSWORD","value":"SECRET"}"#,
            r#"{"name":"DB_PASSWORD","value":"[REDACTED:kv]"}"#,
        ),
        (
            r#"{"value":"SECRET","name":"DB_PASSWORD"}"#,
            r#"{"value":"[REDACTED:kv]","name":"DB_PASSWORD"}"#,
        ),
        (
            r#"{"Name":"/prod/db/password","Type":"SecureString","Value":"SECRET","Version":3}"#,
            r#"{"Name":"/prod/db/password","Type":"SecureString","Value":"[REDACTED:kv]","Version":3}"#,
        ),
        (
            r#"{"value":"SECRET","type":"text","enabled":true,"key":"apiKey"}"#,
            r#"{"value":"[REDACTED:kv]","type":"text","enabled":true,"key":"apiKey"}"#,
        ),
        (
            r#"{"name":"Authorization","value":"Bearer SECRET"}"#,
            r#"{"name":"Authorization","value":"[REDACTED:auth]"}"#,
        ),
        (
            r#"{"value":"a=SECRET","name":"Set-Cookie"}"#,
            r#"{"value":"[REDACTED:cookie]","name":"Set-Cookie"}"#,
        ),
        (
            r#"{"ParameterKey":"DBPassword","ParameterValue":"SECRET"}"#,
            r#"{"ParameterKey":"DBPassword","ParameterValue":"[REDACTED:kv]"}"#,
        ),
        (
            "{\n  \"value\" : \"SECRET\",\n  \"name\" : \"DB_PASSWORD\"\n}",
            "{\n  \"value\" : \"[REDACTED:kv]\",\n  \"name\" : \"DB_PASSWORD\"\n}",
        ),
    ] {
        check(raw, clean);
        check_json(raw, clean);
        // The same inside a JSON string.
        let escape = |text: &str| text.replace('"', "\\\"").replace('\n', "\\n");
        let nested = |text: &str| format!(r#"{{"body":"{}"}}"#, escape(text));
        check(&nested(raw), &nested(clean));
        check_json(&nested(raw), &nested(clean));
    }
    check(
        "{'name': 'DB_PASSWORD', 'value': 'SECRET'}",
        "{'name': 'DB_PASSWORD', 'value': '[REDACTED:kv]'}",
    );
    check(
        r#"{"value":12345,"name":"PIN_TOKEN"}"#,
        r#"{"value":[REDACTED:kv],"name":"PIN_TOKEN"}"#,
    );
    // Only the JSON walker sees whole objects.
    check_json(
        r#"{"value":{"a":["SECRET",7]},"x":{"y":[1]},"name":"DB_PASSWORD"}"#,
        r#"{"value":{"a":["[REDACTED:kv]","[REDACTED:kv]"]},"x":{"y":[1]},"name":"DB_PASSWORD"}"#,
    );
    for text in [
        r#"{"name":"max_tokens","value":4096}"#,
        r#"{"value":"north","name":"region"}"#,
        r#"[{"name":"DB_PASSWORD"},{"value":"north"}]"#,
        r#"[{"value":"north"},{"name":"DB_PASSWORD"}]"#,
        r#"{"type":"token","value":"the"}"#,
        r#"{"name":"DB_PASSWORD","p_value":0.03}"#,
        r#"{"name":"DB_PASSWORD","value":null}"#,
    ] {
        stays(text);
        check_json(text, text);
    }
}

/// A value that comes before its name is held until the string ends, but never beyond the limit.
#[test]
fn p2_m16_a_long_value_before_its_name() {
    let member = |n: usize| format!(r#"{{"value":"{}","name":"#, "x".repeat(n));
    for n in [1000, 30_000, 60_000] {
        check(
            &format!(r#"{}"DB_PASSWORD"}}"#, member(n)),
            r#"{"value":"[REDACTED:kv]","name":"DB_PASSWORD"}"#,
        );
        stays(&format!(r#"{}"note"}}"#, member(n)));
    }
    // RED-07: undecided at the limit is redacted.
    check(
        &format!(r#"{}"DB_PASSWORD"}}"#, member(70_000)),
        r#"{"value":"[REDACTED:overflow]","name":"DB_PASSWORD"}"#,
    );
}

#[test]
fn p2_m16_header_tuples() {
    for (raw, clean) in [
        (
            r#"{"headers":[["Authorization","Bearer SECRET"],["Accept","a"]]}"#,
            r#"{"headers":[["Authorization","[REDACTED:auth]"],["Accept","a"]]}"#,
        ),
        (
            r#"[["Cookie","a=SECRET"],["X-Api-Key","SECRET"]]"#,
            r#"[["Cookie","[REDACTED:cookie]"],["X-Api-Key","[REDACTED:kv]"]]"#,
        ),
    ] {
        check(raw, clean);
        check_json(raw, clean);
    }
    check(
        "[('x-api-key', b'SECRET'), ('a', 'b')]",
        "[('x-api-key', b'[REDACTED:kv]'), ('a', 'b')]",
    );
    // Lists of names, not of a name and its value.
    for text in [
        r#"{"allow":["Authorization","Content-Type","X-Api-Key"]}"#,
        r#"{"columns":["password","email"]}"#,
    ] {
        stays(text);
        check_json(text, text);
    }
}

#[test]
fn p2_m16_yaml_block_scalars() {
    for header in ["|", ">", "|-", ">+", "|2", ">-2", "|  ", "| # note"] {
        check(
            &format!(
                "db:\n  password: {header}\n\n    SECRET\n      SECRET: x\n\n   SECRET\n  port: 1"
            ),
            &format!("db:\n  password: {header}\n\n    [REDACTED:kv]\n  port: 1"),
        );
        // A block without lines.
        stays(&format!("db:\n  password: {header}\n  port: 1"));
    }
    check(
        "- password: |\n    SECRET\n  user: u\n- password: |\n    SECRET",
        "- password: |\n    [REDACTED:kv]\n  user: u\n- password: |\n    [REDACTED:kv]",
    );
    check(
        "password: |\r\n  SECRET\r\n  SECRET\r\nport: 1",
        "password: |\r\n  [REDACTED:kv]\r\nport: 1",
    );
    check(
        "password: |\n  [REDACTED:kv]\n  SECRET\nport: 1",
        "password: |\n  [REDACTED:kv]\nport: 1",
    );
    // Inside a JSON string, whose end is the end of the block.
    check(
        r#"{"yaml":"password: |\n  it's \"SECRET\"\n  SECRET\nport: 1","n":1}"#,
        r#"{"yaml":"password: |\n  [REDACTED:kv]\nport: 1","n":1}"#,
    );
    check(
        r#"{"yaml":"password: |\n  SECRET\n  SECRET","n":1}"#,
        r#"{"yaml":"password: |\n  [REDACTED:kv]","n":1}"#,
    );
}

/// What the wider rules must not touch.
#[test]
fn p2_m16_ordinary_text_stays_readable() {
    for text in [
        r#"{"max_tokens":4096,"total_tokens":12,"tokenizer":"bpe","access":"private","pass":true}"#,
        r#"{"token":null,"token_count":7,"token_logprobs":[-0.1],"first_token_ms":12}"#,
        "secretary: Ann, primary_key: id, foreign_key: order_id, keyboard: qwerty, monkey: 1",
        "SELECT customer_key, max(p_value) AS value FROM t GROUP BY customer_key",
        "--- PASS: TestLogin (0.01s)\npass: 12, first_pass: 3, pass_rate: 0.95",
        "src/token.rs:12:5: error, api_key_env: OPENAI, password_reset_url: /reset",
        "account_id: 7, accounts: 3, accounting: on, encryption: aes, private: yes",
        r#"df["value"] = 1; {"value": 5, "unit": "ms"}, "value": "x""#,
        "PasswordHasher::new(8), TokenKind::Word",
    ] {
        stays(text);
    }
}
