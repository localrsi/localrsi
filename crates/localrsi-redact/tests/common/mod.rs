//! Secret-shaped tokens and corpora, assembled at run time so none is stored in the repository.
#![allow(dead_code)]

use std::fmt::Write as _;

use localrsi_redact::ByteRedactor;
use localrsi_types::redact::{RedactionReport, Redactor};

pub fn pem(join: &str) -> String {
    [
        concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
        "Proc-Type: 4,ENCRYPTED",
        "U0VDUkVUU0VDUkVUU0VDUkVU",
        "U0VDUkVUU0VDUkVU/+==",
        "-----END RSA PRIVATE KEY-----",
    ]
    .join(join)
}

pub fn pem_block(label: &str, join: &str) -> String {
    [
        &format!("-----BEGIN {label}-----"),
        "U0VDUkVUU0VDUkVUU0VDUkVU",
        &format!("-----END {label}-----"),
    ]
    .join(join)
}

pub fn pem_cut() -> String {
    [
        concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
        "U0VDUkVUU0VDUkVU",
    ]
    .join("\n")
}

/// The lines of an encrypted key, each one in `before` and `after`.
pub fn pem_lines(before: &str, after: &str) -> String {
    pem("\n")
        .lines()
        .map(|line| format!("{before}{line}{after}"))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn certificate() -> String {
    pem_block("CERTIFICATE", "\n")
}

pub fn jwt() -> String {
    [
        "eyJhbGciOiJIUzI1NiJ9",
        "eyJzdWIiOiJTRUNSRVQifQ",
        "U0VDUkVU_-x",
    ]
    .join(".")
}

pub fn jwt_none() -> String {
    ["eyJhbGciOiJub25lIn0", "eyJzdWIiOiJTRUNSRVQifQ", ""].join(".")
}

pub fn jwt_padded() -> String {
    [
        "eyJhbGciOiJub25lIn0=",
        "eyJzdWIiOiJTRUNSRVQifQ==",
        "U0VDUkVU=",
    ]
    .join(".")
}

pub fn github() -> String {
    ["gh", "p_", &"SECRET".repeat(4)].concat()
}

pub fn aws_id() -> String {
    ["AK", "IA", "IOSFODNN7", "EXAMPLE"].concat()
}

/// The vectors of spec `04` §6.7: ID, input, output.
pub fn vectors() -> Vec<(&'static str, String, String)> {
    let same = |id, text: &str| (id, text.to_owned(), text.to_owned());
    let pair = |id, input: &str, output: &str| (id, input.to_owned(), output.to_owned());
    vec![
        (
            "S01",
            format!("a {} b", pem("\n")),
            "a [REDACTED:pem] b".into(),
        ),
        (
            "S02",
            format!(r#"{{"k":"{}"}}"#, pem("\\n")),
            r#"{"k":"[REDACTED:pem]"}"#.into(),
        ),
        (
            "S03",
            format!(r#"{{\"k\":\"{}\"}}"#, pem("\\\\n")),
            r#"{\"k\":\"[REDACTED:pem]\"}"#.into(),
        ),
        same("S04", &certificate()),
        ("S05", format!("x {}", pem_cut()), "x [REDACTED:pem]".into()),
        pair(
            "S06",
            "Authorization: Bearer SECRETabc.def",
            "Authorization: [REDACTED:auth]",
        ),
        pair(
            "S07",
            r#"{"Authorization":"Basic U0VDUkVUOng="}"#,
            r#"{"Authorization":"[REDACTED:auth]"}"#,
        ),
        pair(
            "S08",
            "authorization: Digest username=\"u\", response=\"SECRET\"\r\nHost: h",
            "authorization: [REDACTED:auth]\r\nHost: h",
        ),
        pair(
            "S09",
            "curl -H 'Authorization: Token SECRET' http://h",
            "curl -H 'Authorization: [REDACTED:auth]' http://h",
        ),
        pair(
            "S10",
            r#"{"h":"Authorization: ApiKey SECRET","z":1}"#,
            r#"{"h":"Authorization: [REDACTED:auth]","z":1}"#,
        ),
        pair(
            "S11",
            "Authorization: AWS4-HMAC-SHA256 Credential=SECRET/2026, Signature=SECRET\n",
            "Authorization: [REDACTED:auth]\n",
        ),
        pair(
            "S12",
            "sent bearer SECRETabcdef ok",
            "sent bearer [REDACTED:auth] ok",
        ),
        same("S13", "Basic training starts"),
        pair(
            "S14",
            r#"{\"Authorization\":\"Bearer SECRETabc\",\"a\":1}"#,
            r#"{\"Authorization\":\"[REDACTED:auth]\",\"a\":1}"#,
        ),
        pair(
            "S15",
            "Cookie: sid=SECRET; b=SECRET\nX: 1",
            "Cookie: [REDACTED:cookie]\nX: 1",
        ),
        pair(
            "S16",
            r#"{"set-cookie":"sid=SECRET; Path=/"}"#,
            r#"{"set-cookie":"[REDACTED:cookie]"}"#,
        ),
        pair("S17", "password=SECRET&x=1", "password=[REDACTED:kv]&x=1"),
        pair(
            "S18",
            r#"{"db_password": "SE\"CRET", "a": 1}"#,
            r#"{"db_password": "[REDACTED:kv]", "a": 1}"#,
        ),
        pair(
            "S19",
            "host=h password='SE''CR''ET' port=1",
            "host=h password='[REDACTED:kv]' port=1",
        ),
        pair(
            "S20",
            r"host=h password='SE\'CRET' port=1",
            "host=h password='[REDACTED:kv]' port=1",
        ),
        pair(
            "S21",
            "ALTER ROLE u PASSWORD 'SECRET''x'",
            "ALTER ROLE u PASSWORD '[REDACTED:kv]'",
        ),
        same("S22", "password='' user=x"),
        same("S23", "max_tokens=4096 tokenizer: bpe total_tokens: 12"),
        pair(
            "S24",
            "AWS_SECRET_ACCESS_KEY=SECRET/x+y",
            "AWS_SECRET_ACCESS_KEY=[REDACTED:kv]",
        ),
        pair(
            "S25",
            "private-key: SECRET, next: 1",
            "private-key: [REDACTED:kv], next: 1",
        ),
        pair(
            "S26",
            "signing_key => \"SECRET\"",
            "signing_key => \"[REDACTED:kv]\"",
        ),
        pair("S27", "PaSsWoRd := SECRET", "PaSsWoRd := [REDACTED:kv]"),
        pair(
            "S28",
            "password=SEC,RET;x user=a",
            "password=[REDACTED:kv] user=a",
        ),
        same("S29", r#""token": null, "secret": true"#),
        pair(
            "S30",
            "postgres://u:SECRET@h/db",
            "postgres://[REDACTED:url]@h/db",
        ),
        pair(
            "S31",
            "redis://:SECRET@h:6379/0",
            "redis://[REDACTED:url]@h:6379/0",
        ),
        pair(
            "S32",
            "postgres://u:SE@CR@ET@h/db",
            "postgres://[REDACTED:url]@h/db",
        ),
        pair(
            "S33",
            "postgres://u:SE/CR?ET#@h/db",
            "postgres://[REDACTED:url]@h/db",
        ),
        pair(
            "S34",
            "https://SECRETtok@github.com/a",
            "https://[REDACTED:url]@github.com/a",
        ),
        same("S35", "http://h:80/users/@me"),
        pair(
            "S36",
            "https://h/p?access_token=SECRET&b=2",
            "https://h/p?access_token=[REDACTED:kv]&b=2",
        ),
        same("S37", "https://h/a@b"),
        ("S38", format!("t={} z", jwt()), "t=[REDACTED:jwt] z".into()),
        (
            "S39",
            format!("x {} z", jwt_none()),
            "x [REDACTED:jwt] z".into(),
        ),
        (
            "S40",
            format!("x {} z", jwt_padded()),
            "x [REDACTED:jwt] z".into(),
        ),
        same("S41", "eyJust a word"),
        (
            "S42",
            format!("k {} z", github()),
            "k [REDACTED:vendor] z".into(),
        ),
        ("S43", aws_id(), "[REDACTED:vendor]".into()),
        same("S44", "task-force risk-averse disk-usage-reporting-tool-x"),
        same("S45", "password=[REDACTED:kv]"),
        pair(
            "S46",
            r#"{"password":"a\\","b":"keep"}"#,
            r#"{"password":"[REDACTED:kv]","b":"keep"}"#,
        ),
        // P2-M13
        pair("S47", "password=}x9SECRET z", "password=[REDACTED:kv] z"),
        pair("S48", "password=SEC)RET z", "password=[REDACTED:kv] z"),
        pair(
            "S49",
            r#"f(password=SECRET) {"a":{"token":12345}}"#,
            r#"f(password=[REDACTED:kv]) {"a":{"token":[REDACTED:kv]}}"#,
        ),
        // P2-M14
        (
            "S50",
            format!("password:{}SECRET z", " ".repeat(17)),
            format!("password:{}[REDACTED:kv] z", " ".repeat(17)),
        ),
        (
            "S51",
            format!("db_password{} = SECRET", " ".repeat(17)),
            format!("db_password{} = [REDACTED:kv]", " ".repeat(17)),
        ),
        // P2-M15
        (
            "S52",
            format!("{}\n\nBye", pem_lines("> ", "")),
            "> [REDACTED:pem]\n\nBye".into(),
        ),
        (
            "S53",
            format!("{}\nready", pem_lines("app-1  | ", "")),
            "app-1  | [REDACTED:pem]\nready".into(),
        ),
        (
            "S54",
            format!("{}\nport: 1", pem_lines("# ", "")),
            "# [REDACTED:pem]\nport: 1".into(),
        ),
        (
            "S55",
            format!("key = ({})", pem_lines("    \"", "\\n\"")),
            "key = (    \"[REDACTED:pem]\\n\")".into(),
        ),
        (
            "S56",
            format!("{}\none\ntwo\nthree\nfour", pem_cut()),
            "[REDACTED:pem]\nfour".into(),
        ),
        // P2-M16: names.
        pair(
            "S57",
            "SECRET_KEY_BASE=SECRET",
            "SECRET_KEY_BASE=[REDACTED:kv]",
        ),
        pair(
            "S58",
            "DB_PASSWORD_PROD=SECRET",
            "DB_PASSWORD_PROD=[REDACTED:kv]",
        ),
        pair("S59", "DB_PASS=SECRET", "DB_PASS=[REDACTED:kv]"),
        pair("S60", "PASSWORD1=SECRET", "PASSWORD1=[REDACTED:kv]"),
        pair(
            "S61",
            "AccountName=a;AccountKey=SECRET==; x",
            "AccountName=a;AccountKey=[REDACTED:kv]; x",
        ),
        pair(
            "S62",
            "encryption_key: SECRET",
            "encryption_key: [REDACTED:kv]",
        ),
        pair(
            "S63",
            r#"{"passwords":["SECRET","SECRET"],"api_keys":"SECRET"}"#,
            r#"{"passwords":["[REDACTED:kv]"],"api_keys":"[REDACTED:kv]"}"#,
        ),
        // P2-M16: shapes.
        pair(
            "S64",
            "mysql --password SECRET -h db",
            "mysql --password [REDACTED:kv] -h db",
        ),
        pair(
            "S65",
            "<password>SECRET</password>",
            "<password>[REDACTED:kv]</password>",
        ),
        pair(
            "S66",
            r#"{"name": "DB_PASSWORD", "value": "SECRET"}"#,
            r#"{"name": "DB_PASSWORD", "value": "[REDACTED:kv]"}"#,
        ),
        pair(
            "S67",
            r#"{"value": "SECRET", "name": "DB_PASSWORD"}"#,
            r#"{"value": "[REDACTED:kv]", "name": "DB_PASSWORD"}"#,
        ),
        pair(
            "S68",
            r#"[("Authorization", "Bearer SECRET"), ("Accept", "a")]"#,
            r#"[("Authorization", "[REDACTED:auth]"), ("Accept", "a")]"#,
        ),
        pair(
            "S69",
            "db:\n  password: |\n    SECRET\n\n    SECRET\n  port: 1",
            "db:\n  password: |\n    [REDACTED:kv]\n  port: 1",
        ),
        pair(
            "S70",
            "password: >-\n  SECRET\n  SECRET\nport: 1",
            "password: >-\n  [REDACTED:kv]\nport: 1",
        ),
        same(
            "S71",
            r#"{"max_tokens":9,"token_count":5,"token":null,"pass":true,"access":"private"}"#,
        ),
        same(
            "S72",
            "SELECT customer_key, primary_key = 1 FROM t GROUP BY customer_key",
        ),
    ]
}

/// Cases beyond §6.7: input, output.
pub fn extra() -> Vec<(String, String)> {
    let pair = |input: &str, output: &str| (input.to_owned(), output.to_owned());
    let same = |text: &str| (text.to_owned(), text.to_owned());
    let vendor = |parts: &[&str]| (parts.concat(), "[REDACTED:vendor]".to_owned());
    let mut cases = vec![
        // PEM labels.
        (pem_block("PRIVATE KEY", "\r\n"), "[REDACTED:pem]".into()),
        (pem_block("EC PRIVATE KEY", "\n"), "[REDACTED:pem]".into()),
        (
            pem_block("ENCRYPTED PRIVATE KEY", "\n"),
            "[REDACTED:pem]".into(),
        ),
        (
            pem_block("OPENSSH PRIVATE KEY", "\\n"),
            "[REDACTED:pem]".into(),
        ),
        (
            pem_block("PGP PRIVATE KEY BLOCK", "\n"),
            "[REDACTED:pem]".into(),
        ),
        // A cut key keeps the quote of the JSON around it, whatever the depth.
        (
            format!(
                r#"{{\"k\":\"{}\",\"z\":1}}"#,
                pem_cut().replace('\n', "\\\\n")
            ),
            r#"{\"k\":\"[REDACTED:pem]\",\"z\":1}"#.into(),
        ),
        // The dash of one anchor is the start of the next.
        (format!("api{}", pem("\n")), "api[REDACTED:pem]".into()),
        // Headers.
        pair(
            "Proxy-Authorization: Negotiate SECRET==\nA: b",
            "Proxy-Authorization: [REDACTED:auth]\nA: b",
        ),
        pair(
            r#"curl -H "Proxy-Authorization: Digest username=\"u\", x=\"SECRET\"" h"#,
            r#"curl -H "Proxy-Authorization: [REDACTED:auth]" h"#,
        ),
        pair(
            r#"AWS4-HMAC-SHA256 Credential=SECRET/2026, Signature=SECRET" x"#,
            r#"AWS4-HMAC-SHA256 [REDACTED:auth]" x"#,
        ),
        pair(
            r#"\"AWS4-HMAC-SHA256 Credential=SECRET\" x"#,
            r#"\"AWS4-HMAC-SHA256 [REDACTED:auth]\" x"#,
        ),
        pair("basic U0VDUkVUOng= ok", "basic [REDACTED:auth] ok"),
        pair("X-API-Key: SECRET\nA: b", "X-API-Key: [REDACTED:kv]\nA: b"),
        pair(
            "api-subscription-key: SECRET\n",
            "api-subscription-key: [REDACTED:kv]\n",
        ),
        pair(
            "Set-Cookie: a=SECRET; HttpOnly",
            "Set-Cookie: [REDACTED:cookie]",
        ),
        same(r#"{"authorization": null, "cookie": null, "a": 1}"#),
        same("Authorization: \ncookies: 3, authorization_code"),
        // Key-value forms.
        pair("passwd: SECRET", "passwd: [REDACTED:kv]"),
        pair("api_key='SECRET'", "api_key='[REDACTED:kv]'"),
        pair("client_secret=SECRET; x", "client_secret=[REDACTED:kv]; x"),
        pair("PASSPHRASE = `SECRET`", "PASSPHRASE = `[REDACTED:kv]`"),
        pair("if token == \"SECRET\":", "if token == \"[REDACTED:kv]\":"),
        pair(
            "auth_token: Bearer SECRETabc x",
            "auth_token: [REDACTED:kv] x",
        ),
        pair(
            r#"{"token":12345,"a":1}"#,
            r#"{"token":[REDACTED:kv],"a":1}"#,
        ),
        pair(
            r#"{\"token\":12345,\"a\":1}"#,
            r#"{\"token\":[REDACTED:kv],\"a\":1}"#,
        ),
        pair(
            r#""x password=SECRET\nnext""#,
            r#""x password=[REDACTED:kv]\nnext""#,
        ),
        pair(r"password=SECRET\\\\x\\\\\y z", "password=[REDACTED:kv] z"),
        pair("password=[REDACTED:kv]SECRET z", "password=[REDACTED:kv] z"),
        same(r#"{"token":null,"secret":{"a":"b"},"token":"","password":[]}"#),
        same("secretary: x, tokens: 3, bypass: 1, secret_name: y"),
        pair(
            "пароль password=SECRETщщ ы",
            "пароль password=[REDACTED:kv] ы",
        ),
        // An unquoted PEM value belongs to the PEM recognizer, body included.
        (
            format!("private_key: {}\nport: 1", pem("\n")),
            "private_key: [REDACTED:pem]\nport: 1".into(),
        ),
        (
            format!("password=x{} z", pem("\\n")),
            "password=[REDACTED:kv][REDACTED:pem] z".into(),
        ),
        // String literals with a prefix, as in Python and Postgres.
        pair(
            "{'password': b'SECRET', 'n': 1}",
            "{'password': b'[REDACTED:kv]', 'n': 1}",
        ),
        pair("token = rb\"SECRET\"", "token = rb\"[REDACTED:kv]\""),
        pair("PASSWORD E'SE\\'CRET'", "PASSWORD E'[REDACTED:kv]'"),
        same("password=b'' x"),
        // URLs.
        pair(
            "jdbc:postgresql+psycopg2://u:SECRET@h",
            "jdbc:postgresql+psycopg2://[REDACTED:url]@h",
        ),
        pair(
            "mongodb+srv://u:SE@CRET@h/db?x=1",
            "mongodb+srv://[REDACTED:url]@h/db?x=1",
        ),
        pair("https://u:SEC/RET@h/p", "https://[REDACTED:url]@h/p"),
        same("http://[::1]:8080/@me http://[fe80::1]/@me"),
        same("https://[REDACTED:url]@h/p postgres://[REDACTED:url]@h"),
        // JWE has five segments.
        (format!("{}.x.y z", jwt()), "[REDACTED:jwt] z".into()),
        same("xeyJa.eyJb-c.d a.eyJ"),
        // Vendor prefixes at their minimum length.
        vendor(&["gh", "o_", "SECRETSECRETSECR"]),
        vendor(&["gh", "s_", "SECRETSECRETSECR"]),
        vendor(&["github", "_pat_", "SECRETSEC"]),
        vendor(&["s", "k-", "SECRETSECRETSECRE"]),
        vendor(&["h", "f_", "SECRETSECRETSECRE"]),
        vendor(&["gl", "pat-", "SECRETSECR"]),
        vendor(&["AS", "IA", "SECRETSECRETSECR"]),
    ];
    for kind in ["a", "b", "p", "r", "s"] {
        cases.push(vendor(&["xo", "x", kind, "-", "SECRET7"]));
    }
    // One byte short, wrong case, or one byte too long.
    for near in [
        ["gh", "p_", "SECRETSECRETSEC"],
        ["GH", "P_", "SECRETSECRETSECRET"],
        ["AK", "IA", "SECRETSECRETSECRE"],
        ["ak", "ia", "SECRETSECRETSECR"],
    ] {
        cases.push(same(&near.concat()));
    }
    cases
}

pub fn whole(input: &str) -> (String, RedactionReport) {
    let (text, report) = ByteRedactor.redact_str(input);
    (text.into_owned(), report)
}

pub fn stream<'a>(chunks: impl IntoIterator<Item = &'a [u8]>) -> (Vec<u8>, RedactionReport) {
    let mut stream = ByteRedactor.stream();
    let mut out = Vec::new();
    for chunk in chunks {
        stream.push(chunk, &mut out).unwrap();
    }
    let report = stream.finish(&mut out);
    (out, report)
}

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Synthetic stand-in for the `transcript` corpus of `06` §5.3: agent turns, SQL, tool results
/// and code, with one secret per 64 KiB that cycles through every class.
pub fn transcript(bytes: usize) -> String {
    let secrets: Vec<String> = vectors()
        .into_iter()
        .filter(|(_, input, output)| input != output)
        .map(|(_, input, _)| input)
        .collect();
    let lines = [
        "I will compare weekly revenue per region before looking at the discount change.\n",
        "The effect disappears once we condition on customer segment, so it is likely a mix shift.\n",
        "Let me check whether the partition for the third week of March was loaded completely.\n",
        "SELECT region, date_trunc('week', ordered_at) AS week, sum(amount) FROM orders GROUP BY 1, 2 ORDER BY 2 LIMIT 200\n",
        "SELECT count(*) FILTER (WHERE refunded) * 1.0 / count(*) AS refund_rate FROM orders WHERE region = 'north'\n",
        "{\"role\":\"tool\",\"columns\":[\"region\",\"week\",\"sum\"],\"rows\":[[\"north\",\"2026-03-02\",18234.50],[\"south\",\"2026-03-02\",17011.25]]}\n",
        "{\"role\":\"assistant\",\"step\":14,\"content\":\"The refund rate doubled in the north region.\",\"usage\":{\"prompt_tokens\":1822,\"completion_tokens\":96}}\n",
        "def refund_rate(frame):\n    grouped = frame.groupby(['region', 'week'])\n    return grouped['refunded'].mean().reset_index()\n",
        "Permutation test with 10000 resamples gives p = 3.1e-07 for a difference of 4.2 percentage points.\n",
        "See https://docs.example.com/guide/metrics#refund-rate for the definition used by finance.\n",
        "warning: 312 of 90211 rows have a null shipping date, all of them created after 2026-03-09.\n",
        "Der Umsatz ist im März gefallen, während die Zahl der Bestellungen gleich geblieben ist.\n",
    ];
    let mut rng = Rng(7);
    let mut text = String::with_capacity(bytes + 1024);
    let mut placed = 0;
    while text.len() < bytes {
        text.push_str(lines[rng.below(lines.len())]);
        if text.len() / 65_536 > placed {
            text.push_str(&secrets[placed % secrets.len()]);
            text.push('\n');
            placed += 1;
        }
    }
    text
}

/// Clean prose without anchors.
pub fn clean(bytes: usize) -> String {
    "The quick brown fox jumps over the lazy dog while 42 engineers measure throughput.\n"
        .repeat(bytes / 83 + 1)
}

/// The `dense` corpus of `06` §5.3: JSON logs with 32 to 40 anchors per KiB.
pub fn dense(bytes: usize) -> String {
    let mut rng = Rng(11);
    let mut text = String::with_capacity(bytes + 1024);
    while text.len() < bytes {
        let n = rng.next();
        let _ = writeln!(
            text,
            "{{\"ts\":{},\"max_tokens\":4096,\"total_tokens\":{},\"tokenizer\":\"bpe\",\"url\":\"https://api.example.com/v1/{}\",\"access\":\"private\",\"pass\":true,\"cookies\":3,\"msg\":\"basic secretary access\",\"password\":\"x{:x}\",\"api_version\":2,\"token\":null,\"level\":\"info\",\"region\":\"eu-central-1\",\"duration_ms\":{},\"note\":\"request finished after one retry, the upstream model returned a complete answer and the row count matched the plan\",\"rows\":[1042,1187,993,1204,1311]}}",
            1_760_000_000 + n % 100_000,
            n % 9000,
            n % 977,
            n >> 40,
            n % 811,
        );
    }
    text
}

const ANCHORS: [&str; 22] = [
    "-----begin",
    "authorization",
    "cookie",
    "bearer",
    "basic",
    "aws4-hmac",
    "pass",
    "secret",
    "token",
    "apik",
    "api_",
    "api-",
    "api.",
    "private",
    "access",
    "signing",
    "credential",
    "://",
    "eyj",
    "pwd",
    "sk-",
    "hf_",
];

pub fn anchors_per_kib(text: &str) -> f64 {
    let sample: String = text.chars().take(1 << 20).collect();
    let lower = sample.to_ascii_lowercase();
    let count: usize = ANCHORS.iter().map(|a| lower.matches(a).count()).sum();
    count as f64 * 1024.0 / lower.len() as f64
}

/// Inputs of `06` §5.3 A1 to A5 and others built to make a careless scanner quadratic.
pub fn adversarial(bytes: usize) -> Vec<(&'static str, String)> {
    let repeat = |unit: &str| unit.repeat(bytes / unit.len() + 1);
    vec![
        (
            "A1 unclosed PEM",
            repeat(concat!("-----BEGIN ", "PRIVATE KEY-----")),
        ),
        ("A2 password=", repeat("password=")),
        ("A2 password= lines", repeat("password=\n")),
        ("A3 unbroken base64url", format!("eyJ{}", repeat("a"))),
        ("A3 repeated eyJ", repeat("eyJ")),
        ("A3 two segments", repeat("eyJa.eyJb ")),
        ("A4 backslashes", format!("password=\"{}\"", repeat("\\"))),
        ("A4 backslash words", format!("password={}", repeat("\\"))),
        ("A5 redis@", repeat("redis://a@")),
        ("A5 no user", repeat("postgres://a/")),
        ("A5 http colon", repeat("http://a:b/")),
        // Just below the hold limit, so every anchor in the run is decided on its own.
        (
            "A5 long regions",
            repeat(&format!("{} ", "http://a:b/".repeat(5_900))),
        ),
        (
            "A3 long segments",
            repeat(&format!("eyJ{} ", "a.eyJ=".repeat(10_000))),
        ),
        (
            "long basic tokens",
            repeat(&format!("basic {} ", "basicbas".repeat(8_000))),
        ),
        ("dashes", repeat("-")),
        (
            "pem dashes",
            format!(
                "{}{}",
                concat!("-----BEGIN ", "PRIVATE KEY-----"),
                repeat("-")
            ),
        ),
        ("pass_", repeat("pass_")),
        // Long names, and every form whose end has to be looked for.
        ("pwd_", repeat("pwd_")),
        ("tokens", repeat("accesstokens")),
        ("value members", repeat("\"value\":1,")),
        ("value strings", repeat("\"value\":\"a\",\"b\":\"c\",")),
        ("name members", repeat("\"name\":\"token\",")),
        (
            "nested values",
            repeat(&format!(
                "{}{} ",
                r#""value":"'value':'\"value\":\"\'value\':\'\\\"value\\\":\\\""#,
                "a".repeat(60_000)
            )),
        ),
        ("header lists", repeat("[\"cookie\",\"a\",")),
        ("elements", repeat("<password>a\n")),
        ("elements on a line", repeat("<password>a ")),
        ("flags", repeat("--password ")),
        ("blanks", repeat(&format!("password:{}", " ".repeat(40)))),
        ("only blanks", format!("password:{}", repeat(" "))),
        ("yaml blocks", repeat("password: |\n  a\n")),
        ("yaml lines", format!("password: |\n{}", repeat("\n    a"))),
        ("yaml blank lines", repeat("password: |\n\n\n\n\n")),
        ("closers", format!("password=a{}", repeat("}"))),
        ("closers in text", format!("password=a{}", repeat(")a"))),
        (
            "pem quotes",
            format!(
                "{}{}",
                concat!("-----BEGIN ", "PRIVATE KEY-----"),
                repeat("\", \"aaaaaaaaaaaaaaaa")
            ),
        ),
        ("secret___", repeat("secret_____________")),
        ("commas", format!("password={}", repeat(",a"))),
        (
            "ampersands",
            format!("password={}", repeat("&aaaaaaaaaaaaaaa")),
        ),
        ("basic tokens", repeat("basic ")),
        ("sk-", repeat("sk-")),
        ("quotes", format!("password='{}", repeat("''"))),
        ("authorization", repeat("authorization")),
        ("brackets", repeat("secret: {[")),
    ]
}
