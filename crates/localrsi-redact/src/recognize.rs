//! Stage 2: one small deterministic recognizer per anchor (spec `04` §6.4).
//!
//! A recognizer reads a bounded distance around its anchor. The three that need the end of a
//! token first (JWT, URL, `basic`) stop at [`HOLD_MAX`] and redact (RED-07).

use localrsi_types::redact::SecretClass;

use crate::{
    anchors::Anchor,
    bytes::{B64U, JWT, KEY, MAX_ESCAPES, NeedMore, QUOTE, T68, URL_END, View, is},
    discard::{Discard, PEM_BEGIN, PEM_LABEL_MAX, closes, word_ends},
    engine::HOLD_MAX,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Clean,
    Secret {
        class: SecretClass,
        /// First replaced byte.
        from: usize,
        /// First byte that is not covered by this verdict; `discard` continues there.
        resume: usize,
        discard: Option<Discard>,
    },
}

impl Verdict {
    fn drop_from(class: SecretClass, from: usize, discard: Discard) -> Self {
        Self::Secret {
            class,
            from,
            resume: from,
            discard: Some(discard),
        }
    }
}

type Outcome = Result<Verdict, NeedMore>;

pub fn recognize(v: &View, at: usize, anchor: Anchor, region: &mut Option<Region>) -> Outcome {
    match anchor {
        Anchor::Pem => pem(v, at),
        Anchor::Authorization => header(v, at, "authorization".len(), SecretClass::Auth),
        Anchor::Cookie => header(v, at, "cookie".len(), SecretClass::Cookie),
        Anchor::Bearer => bearer(v, at + "bearer".len()),
        Anchor::Basic => basic(v, at),
        Anchor::Aws4 => aws4(v, at),
        Anchor::Vendor(prefix, min) => vendor(v, at, prefix, usize::from(min)),
        Anchor::AwsId(prefix) => aws_id(v, at, prefix),
        Anchor::Jwt(prefix) => jwt(v, at, prefix),
        Anchor::Url => url(v, at, region),
        Anchor::Pass
        | Anchor::Pwd
        | Anchor::Secret
        | Anchor::Token
        | Anchor::Api
        | Anchor::KeyOf(_)
        | Anchor::Credential => key_value(v, at, anchor),
    }
}

// --- PEM ---------------------------------------------------------------------------------------

fn pem(v: &View, at: usize) -> Outcome {
    let label = at + PEM_BEGIN.len();
    let mut end = label;
    loop {
        match v.at(end)? {
            Some(b'-') if v.literal(end, b"-----")? => break,
            Some(b) if b.is_ascii_graphic() || b == b' ' => end += 1,
            _ => return Ok(Verdict::Clean),
        }
        if end - label > PEM_LABEL_MAX {
            return Ok(Verdict::Clean);
        }
    }
    let name = &v.buf[label..end];
    if !name
        .windows(b"PRIVATE KEY".len())
        .any(|part| part.eq_ignore_ascii_case(b"PRIVATE KEY"))
    {
        return Ok(Verdict::Clean);
    }
    Ok(Verdict::Secret {
        class: SecretClass::Pem,
        from: at,
        resume: end + 5,
        discard: Some(Discard::PemBody { run: 0 }),
    })
}

// --- Keys, separators and values ---------------------------------------------------------------

/// Longest run of `_`, `-` and `.` between the words of a key.
const MAX_JOIN: usize = 64;

/// Skips `_`, `-` and `.`, which key matching ignores.
fn skip_join(v: &View, mut i: usize) -> Result<usize, NeedMore> {
    let limit = i + MAX_JOIN;
    while i < limit && matches!(v.at(i)?, Some(b'_' | b'-' | b'.')) {
        i += 1;
    }
    Ok(i)
}

/// The end of `word` after an optional joint, if it is there.
fn word_after(v: &View, i: usize, word: &[u8]) -> Result<Option<usize>, NeedMore> {
    let i = skip_join(v, i)?;
    Ok(v.literal(i, word)?.then_some(i + word.len()))
}

const TAILS: [&[u8]; 4] = [b"hash", b"value", b"base64", b"b64"];

/// The end of the key when it ends with a lexicon entry. Only the end matters, so nothing
/// before the anchor is read.
fn secret_key_end(v: &View, at: usize, anchor: Anchor) -> Result<Option<usize>, NeedMore> {
    let term = match anchor {
        Anchor::Pass => {
            let mut end = None;
            for word in [b"word".as_slice(), b"wd", b"phrase"] {
                if end.is_none() {
                    end = word_after(v, at + 4, word)?;
                }
            }
            end
        }
        Anchor::Pwd => Some(at + 3),
        Anchor::Token => Some(at + 5),
        Anchor::Secret => Some(word_after(v, at + 6, b"key")?.unwrap_or(at + 6)),
        Anchor::Api => match word_after(v, at + 3, b"key")? {
            Some(end) => Some(end),
            None => match word_after(v, at + 3, b"subscription")? {
                Some(end) => word_after(v, end, b"key")?,
                None => None,
            },
        },
        Anchor::KeyOf(len) => word_after(v, at + usize::from(len), b"key")?,
        Anchor::Credential => {
            let end = at + 10;
            let plural = matches!(v.at(end)?, Some(b's' | b'S'));
            Some(end + usize::from(plural))
        }
        Anchor::Pem
        | Anchor::Authorization
        | Anchor::Cookie
        | Anchor::Bearer
        | Anchor::Basic
        | Anchor::Aws4
        | Anchor::Vendor(..)
        | Anchor::AwsId(_)
        | Anchor::Jwt(_)
        | Anchor::Url => None,
    };
    let Some(term) = term else {
        return Ok(None);
    };
    // The usual case, and the constant-time exit for `tokens` and `secretary` (RED-13).
    match v.at(term)? {
        Some(b) if is(b, KEY) => {}
        _ => return Ok(Some(term)),
    }
    let mut end = skip_join(v, term)?;
    for tail in TAILS {
        if v.literal(end, tail)? {
            end = skip_join(v, end + tail.len())?;
            break;
        }
    }
    Ok(match v.at(end)? {
        Some(b) if is(b, KEY) => None,
        _ => Some(end),
    })
}

struct Separated {
    value: usize,
    /// The key was closed by a quote, as in JSON.
    key_quoted: bool,
}

/// `KeyEnd` and `Sep` of spec §6.4.
fn separator(v: &View, end: usize) -> Result<Option<Separated>, NeedMore> {
    let mut i = end;
    let mut key_quoted = false;
    if v.at(i)?.is_some_and(|b| b == b'\\' || is(b, QUOTE)) {
        match v.escapes(i)? {
            Some((n, Some(b))) if is(b, QUOTE) => i += n + 1,
            _ => return Ok(None),
        }
        key_quoted = true;
    }
    i = v.skip_blanks(i)?;
    match v.at(i)? {
        Some(b':') => {
            i += 1;
            if v.at(i)? == Some(b'=') {
                i += 1;
            }
        }
        Some(b'=') => {
            i += 1;
            if v.at(i)? == Some(b'>') {
                i += 1;
            } else {
                // `==` and `===` in code.
                for _ in 0..2 {
                    if v.at(i)? == Some(b'=') {
                        i += 1;
                    }
                }
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(Separated {
        value: v.skip_blanks(i)?,
        key_quoted,
    }))
}

/// Whether a value opened at `depth` with `quote` closes at `i`.
fn closing_quote(v: &View, i: usize, quote: u8, depth: usize) -> Result<bool, NeedMore> {
    let Some((run, Some(b))) = v.escapes(i)? else {
        return Ok(false);
    };
    if b != quote || run > depth || !closes(run, depth) {
        return Ok(false);
    }
    let doubled = quote == b'\'' && depth == 0 && v.at(i + 1)? == Some(b'\'');
    Ok(!doubled)
}

enum Opening {
    /// The value starts with a quote and is empty, a constant or a marker.
    Harmless,
    Quoted {
        body: usize,
        quote: u8,
        depth: usize,
    },
    Unquoted,
}

fn opening(v: &View, value: usize) -> Result<Opening, NeedMore> {
    let Some((depth, Some(quote))) = v.escapes(value)? else {
        return Ok(Opening::Unquoted);
    };
    if !is(quote, QUOTE) {
        return Ok(Opening::Unquoted);
    }
    let body = value + depth + 1;
    if closing_quote(v, body, quote, depth)? {
        return Ok(Opening::Harmless);
    }
    let known = match v.marker(body)? {
        Some(n) => Some(n),
        None => v.constant(body)?,
    };
    if let Some(n) = known
        && closing_quote(v, body + n, quote, depth)?
    {
        return Ok(Opening::Harmless);
    }
    Ok(Opening::Quoted { body, quote, depth })
}

fn quoted(class: SecretClass, body: usize, quote: u8, depth: usize, line: bool) -> Verdict {
    Verdict::drop_from(
        class,
        body,
        Discard::Quoted {
            quote,
            depth,
            run: 0,
            line,
        },
    )
}

/// Skips the prefix of a string literal such as `b'..'`, `rb".."` or `E'..'`. Without a quote
/// after it, returns `value`.
fn literal_quote(v: &View, value: usize) -> Result<usize, NeedMore> {
    for i in value..=value + 2 {
        match v.at(i)? {
            Some(b) if is(b, QUOTE) => return Ok(i),
            Some(b'\\') => {
                let quoted = v.escapes(i)?.and_then(|(_, next)| next);
                let found = quoted.is_some_and(|b| is(b, QUOTE));
                return Ok(if found { i } else { value });
            }
            Some(b) if b"bBrRuUfFeEnN@$".contains(&b) => {}
            _ => break,
        }
    }
    Ok(value)
}

// --- Key-value secrets -------------------------------------------------------------------------

fn key_value(v: &View, at: usize, anchor: Anchor) -> Outcome {
    let Some(end) = secret_key_end(v, at, anchor)? else {
        return Ok(Verdict::Clean);
    };
    let value = match separator(v, end)? {
        Some(found) => found.value,
        None => {
            // `ALTER ROLE u PASSWORD 'x'`
            let value = v.skip_blanks(end)?;
            if value == end || v.at(literal_quote(v, value)?)? != Some(b'\'') {
                return Ok(Verdict::Clean);
            }
            value
        }
    };
    match opening(v, literal_quote(v, value)?)? {
        Opening::Harmless => Ok(Verdict::Clean),
        Opening::Quoted { body, quote, depth } => {
            Ok(quoted(SecretClass::Kv, body, quote, depth, false))
        }
        Opening::Unquoted => word_value(v, value),
    }
}

/// Words that name an authorization scheme. The secret is the word after them.
const SCHEMES: [&[u8]; 7] = [
    b"bearer",
    b"basic",
    b"token",
    b"apikey",
    b"digest",
    b"negotiate",
    b"aws4-hmac-sha256",
];

fn word_value(v: &View, value: usize) -> Outcome {
    let discard = Discard::Word { run: 0 };
    let secret = |resume| {
        Ok(Verdict::Secret {
            class: SecretClass::Kv,
            from: value,
            resume,
            discard: Some(discard),
        })
    };
    if word_ends(v, value)? {
        return Ok(Verdict::Clean);
    }
    let mut known = value;
    while let Some(n) = v.marker(known)? {
        known += n;
    }
    if known > value {
        if word_ends(v, known)? {
            return Ok(Verdict::Clean);
        }
        // Text glued to a marker is part of the value.
        return secret(known);
    }
    if let Some(n) = v.constant(value)?
        && word_ends(v, value + n)?
    {
        return Ok(Verdict::Clean);
    }
    // `"secret": {"a": 1}` in plain text: the brackets are not the secret.
    let mut inner = value;
    while inner < value + MAX_ESCAPES && matches!(v.at(inner)?, Some(b'{' | b'[')) {
        inner += 1;
    }
    if inner > value && word_ends(v, inner)? {
        return Ok(Verdict::Clean);
    }
    for scheme in SCHEMES {
        if v.literal(value, scheme)? {
            let end = value + scheme.len();
            let next = v.skip_blanks(end)?;
            if next > end && !word_ends(v, next)? {
                let glued = v.marker(next)?.unwrap_or(0);
                return secret(next + glued);
            }
        }
    }
    secret(value)
}

/// The class of a whole decoded JSON key. Spaces also count as joints here.
pub fn classify_key(key: &str) -> Option<SecretClass> {
    let mut tail = [0; 64];
    let mut n = tail.len();
    for b in key.bytes().rev() {
        if matches!(b, b'_' | b'-' | b'.' | b' ') {
            continue;
        }
        n -= 1;
        tail[n] = b.to_ascii_lowercase();
        if n == 0 {
            break;
        }
    }
    let key = &tail[n..];
    if key.ends_with(b"authorization") {
        return Some(SecretClass::Auth);
    }
    if key.ends_with(b"cookie") {
        return Some(SecretClass::Cookie);
    }
    let stem = TAILS
        .iter()
        .find_map(|tail| key.strip_suffix(*tail))
        .unwrap_or(key);
    const LEXICON: [&[u8]; 14] = [
        b"password",
        b"passphrase",
        b"passwd",
        b"pwd",
        b"secret",
        b"token",
        b"apikey",
        b"privatekey",
        b"accesskey",
        b"signingkey",
        b"secretkey",
        b"subscriptionkey",
        b"credential",
        b"credentials",
    ];
    LEXICON
        .iter()
        .any(|word| stem.ends_with(word))
        .then_some(SecretClass::Kv)
}

/// Whether a JSON string beneath a secret key can stay.
pub fn is_harmless(value: &str) -> bool {
    let v = View {
        buf: value.as_bytes(),
        at_end: true,
        floor: 0,
    };
    let whole = |found: Result<Option<usize>, NeedMore>| found == Ok(Some(value.len()));
    value.is_empty() || whole(v.marker(0)) || whole(v.constant(0))
}

// --- Authorization and cookies -----------------------------------------------------------------

/// The quote right before the key that contains `at`, and its escape depth.
fn quote_before_key(v: &View, at: usize) -> Option<(u8, usize)> {
    let mut i = at;
    for _ in 0..HISTORY_KEY {
        match v.before(i) {
            Some(b) if is(b, KEY) => i -= 1,
            _ => break,
        }
    }
    let quote = v.before(i).filter(|b| is(*b, QUOTE))?;
    i -= 1;
    let mut depth = 0;
    while depth < MAX_ESCAPES && v.before(i) == Some(b'\\') {
        depth += 1;
        i -= 1;
    }
    Some((quote, depth))
}

/// Key bytes looked at before an anchor. With the quote and its escapes this is
/// [`HISTORY`](crate::engine::HISTORY).
const HISTORY_KEY: usize = 64;

fn header(v: &View, at: usize, len: usize, class: SecretClass) -> Outcome {
    let Some(Separated { value, key_quoted }) = separator(v, at + len)? else {
        return Ok(Verdict::Clean);
    };
    match opening(v, value)? {
        Opening::Harmless => return Ok(Verdict::Clean),
        Opening::Quoted { body, quote, depth } => {
            return Ok(quoted(class, body, quote, depth, false));
        }
        Opening::Unquoted => {}
    }
    let context = if key_quoted {
        None
    } else {
        quote_before_key(v, at)
    };
    let ends = |i| -> Result<bool, NeedMore> {
        match v.at(i)? {
            None | Some(b'\n' | b'\r') => Ok(true),
            Some(_) => match context {
                Some((quote, depth)) => closing_quote(v, i, quote, depth),
                None => Ok(false),
            },
        }
    };
    if ends(value)? {
        return Ok(Verdict::Clean);
    }
    if let Some(n) = v.marker(value)?
        && ends(value + n)?
    {
        return Ok(Verdict::Clean);
    }
    if key_quoted && let Some(n) = v.constant(value)? {
        let next = v.skip_blanks(value + n)?;
        if matches!(v.at(next)?, None | Some(b',' | b'}' | b']' | b'\n' | b'\r')) {
            return Ok(Verdict::Clean);
        }
    }
    Ok(match context {
        Some((quote, depth)) => quoted(class, value, quote, depth, true),
        None => Verdict::drop_from(
            class,
            value,
            Discard::Line {
                quotes: false,
                run: 0,
            },
        ),
    })
}

/// Shortest token after a bare `bearer`.
const BEARER_MIN: usize = 8;

fn bearer(v: &View, end: usize) -> Outcome {
    let token = v.skip_blanks(end)?;
    if token == end {
        return Ok(Verdict::Clean);
    }
    for i in token..token + BEARER_MIN {
        if !v.at(i)?.is_some_and(|b| is(b, T68)) {
            return Ok(Verdict::Clean);
        }
    }
    Ok(Verdict::drop_from(
        SecretClass::Auth,
        token,
        Discard::Run(T68),
    ))
}

fn basic(v: &View, at: usize) -> Outcome {
    let end = at + "basic".len();
    let token = v.skip_blanks(end)?;
    if token == end {
        return Ok(Verdict::Clean);
    }
    let mut decoder = Base64::default();
    let mut i = token;
    loop {
        if i - at >= HOLD_MAX {
            return Ok(Verdict::drop_from(
                SecretClass::Overflow,
                token,
                Discard::Run(T68),
            ));
        }
        match v.at(i)? {
            Some(b) if is(b, T68) => {
                if !decoder.push(b) {
                    return Ok(Verdict::Clean);
                }
            }
            _ => break,
        }
        i += 1;
    }
    if !decoder.is_user_and_password() {
        return Ok(Verdict::Clean);
    }
    Ok(Verdict::Secret {
        class: SecretClass::Auth,
        from: token,
        resume: i,
        discard: None,
    })
}

/// Decodes Base64 without storing it, to look for the `:` of `user:password`.
#[derive(Default)]
struct Base64 {
    symbols: usize,
    padding: usize,
    bits: u32,
    colon: bool,
}

impl Base64 {
    /// `false` when the byte cannot continue a Base64 text.
    fn push(&mut self, b: u8) -> bool {
        let value = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                self.padding += 1;
                return self.padding <= 2;
            }
            _ => return false,
        };
        if self.padding > 0 {
            return false;
        }
        self.bits = self.bits << 6 | u32::from(value);
        self.symbols += 1;
        // Symbols 2, 3 and 4 of a group each complete one byte.
        let spare = match self.symbols % 4 {
            2 => 4,
            3 => 2,
            0 => 0,
            _ => return true,
        };
        self.colon |= (self.bits >> spare) as u8 == b':';
        true
    }

    fn is_user_and_password(&self) -> bool {
        self.colon && self.symbols % 4 != 1
    }
}

fn aws4(v: &View, at: usize) -> Outcome {
    let scheme = b"aws4-hmac-sha256";
    if !v.literal(at, scheme)? {
        return Ok(Verdict::Clean);
    }
    let value = v.skip_blanks(at + scheme.len())?;
    if !v.literal(value, b"Credential=")? {
        return Ok(Verdict::Clean);
    }
    Ok(Verdict::drop_from(
        SecretClass::Auth,
        value,
        Discard::Line {
            quotes: true,
            run: 0,
        },
    ))
}

// --- Vendor keys -------------------------------------------------------------------------------

fn vendor(v: &View, at: usize, prefix: &[u8], min: usize) -> Outcome {
    if v.before(at).is_some_and(|b| is(b, B64U)) || !v.buf[at..].starts_with(prefix) {
        return Ok(Verdict::Clean);
    }
    for i in at + prefix.len()..at + min {
        if !v.at(i)?.is_some_and(|b| is(b, B64U)) {
            return Ok(Verdict::Clean);
        }
    }
    Ok(Verdict::drop_from(
        SecretClass::Vendor,
        at,
        Discard::Run(B64U),
    ))
}

/// Length of an AWS access key ID.
const AWS_ID_LEN: usize = 20;

fn aws_id(v: &View, at: usize, prefix: &[u8]) -> Outcome {
    let boundary = !v.before(at).is_some_and(|b| b.is_ascii_alphanumeric());
    if !boundary || !v.buf[at..].starts_with(prefix) {
        return Ok(Verdict::Clean);
    }
    let end = at + AWS_ID_LEN;
    for i in at + prefix.len()..end {
        if !v
            .at(i)?
            .is_some_and(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return Ok(Verdict::Clean);
        }
    }
    if v.at(end)?.is_some_and(|b| b.is_ascii_alphanumeric()) {
        return Ok(Verdict::Clean);
    }
    Ok(Verdict::Secret {
        class: SecretClass::Vendor,
        from: at,
        resume: end,
        discard: None,
    })
}

// --- JWT ---------------------------------------------------------------------------------------

fn jwt(v: &View, at: usize, prefix: &[u8]) -> Outcome {
    if v.before(at).is_some_and(|b| is(b, B64U)) || !v.buf[at..].starts_with(prefix) {
        return Ok(Verdict::Clean);
    }
    let mut i = at;
    // Header and payload. The third segment may be empty, so its dot decides.
    for _ in 0..2 {
        let mut padding = 0;
        loop {
            if i - at >= HOLD_MAX {
                return Ok(Verdict::drop_from(
                    SecretClass::Overflow,
                    at,
                    Discard::Run(JWT),
                ));
            }
            let b = v.at(i)?;
            i += 1;
            match b {
                Some(b'.') => break,
                Some(b'=') if padding < 2 => padding += 1,
                Some(b) if padding == 0 && is(b, B64U) => {}
                _ => return Ok(Verdict::Clean),
            }
        }
    }
    Ok(Verdict::Secret {
        class: SecretClass::Jwt,
        from: at,
        resume: i,
        discard: Some(Discard::Jwt {
            padding: 0,
            segments_left: 2,
        }),
    })
}

// --- URLs --------------------------------------------------------------------------------------

/// The last URL region that was scanned to its end, so many `://` in one region cost one scan.
#[derive(Debug, Clone, Copy)]
pub struct Region {
    start: usize,
    end: usize,
    last_at: Option<usize>,
}

impl Region {
    pub fn shift(self, n: usize) -> Option<Self> {
        Some(Self {
            start: self.start.saturating_sub(n),
            end: self.end.checked_sub(n)?,
            last_at: self.last_at.and_then(|at| at.checked_sub(n)),
        })
    }
}

const DATABASE_SCHEMES: [&[u8]; 12] = [
    b"postgres",
    b"postgresql",
    b"mysql",
    b"mariadb",
    b"redis",
    b"rediss",
    b"mongodb",
    b"amqp",
    b"amqps",
    b"mssql",
    b"clickhouse",
    b"snowflake",
];

/// `mongodb+srv` and `postgresql+psycopg2` count as their part before the `+`.
fn is_database_scheme(v: &View, at: usize) -> bool {
    let mut start = at;
    while at - start < 32
        && v.before(start)
            .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        start -= 1;
    }
    let scheme = &v.buf[start..at];
    let name = scheme.split(|b| *b == b'+').next().unwrap_or_default();
    DATABASE_SCHEMES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(name))
}

fn is_port(text: &[u8]) -> bool {
    (1..=5).contains(&text.len()) && text.iter().all(u8::is_ascii_digit)
}

fn url(v: &View, at: usize, cache: &mut Option<Region>) -> Outcome {
    let start = at + 3;
    let overflow = Verdict::drop_from(SecretClass::Overflow, start, Discard::Region);
    let mut user_end = None;
    if !is_database_scheme(v, at) {
        // Bracketed IPv6 hosts have colons of their own.
        let mut bracket = false;
        let mut colon = None;
        let mut i = start;
        let authority_end = loop {
            if i - at >= HOLD_MAX {
                return Ok(overflow);
            }
            match v.at(i)? {
                Some(b'/' | b'?' | b'#') | None => break i,
                Some(b) if is(b, URL_END) => break i,
                Some(b'@') => user_end = Some(i),
                Some(b'[') if i == start => bracket = true,
                Some(b']') if bracket => {
                    bracket = false;
                    colon = None;
                }
                Some(b':') if colon.is_none() => colon = Some(i),
                Some(_) => {}
            }
            i += 1;
        };
        if user_end.is_none() {
            match colon {
                Some(colon) if !is_port(&v.buf[colon + 1..authority_end]) => {}
                _ => return Ok(Verdict::Clean),
            }
        }
    }
    if user_end.is_none() {
        let region = match cache {
            Some(region) if (region.start..=region.end).contains(&start) => *region,
            _ => {
                let mut last_at = None;
                let mut end = start;
                loop {
                    if end - at >= HOLD_MAX {
                        return Ok(overflow);
                    }
                    match v.at(end)? {
                        Some(b) if !is(b, URL_END) => {
                            if b == b'@' {
                                last_at = Some(end);
                            }
                        }
                        _ => break,
                    }
                    end += 1;
                }
                let region = Region {
                    start,
                    end,
                    last_at,
                };
                *cache = Some(region);
                region
            }
        };
        user_end = region.last_at.filter(|last| *last >= start);
    }
    let Some(user_end) = user_end else {
        return Ok(Verdict::Clean);
    };
    if user_end == start || v.marker(start)? == Some(user_end - start) {
        return Ok(Verdict::Clean);
    }
    Ok(Verdict::Secret {
        class: SecretClass::Url,
        from: start,
        resume: user_end,
        discard: None,
    })
}

/// The retained history covers everything [`quote_before_key`] can read.
const _: () = assert!(HISTORY_KEY + 1 + MAX_ESCAPES == crate::engine::HISTORY);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_finds_the_colon_of_user_and_password() {
        let check = |text: &str| {
            let mut decoder = Base64::default();
            text.bytes().all(|b| decoder.push(b)) && decoder.is_user_and_password()
        };
        for good in ["YTpi", "dXNlcjpwYXNz", "YWI6Yw==", "YWI6Yw", "Og=="] {
            assert!(check(good), "{good}");
        }
        for bad in ["training", "", "YWJj", "YTpi=x", "YTp~", "YTpi===", "YTpiY"] {
            assert!(!check(bad), "{bad}");
        }
    }

    #[test]
    fn keys_are_matched_by_their_end() {
        for key in [
            "password",
            "DB_PASSWORD",
            "AWS_SECRET_ACCESS_KEY",
            "x-api-key",
            "Api Key",
            "api-subscription-key",
            "clientSecret",
            "password_hash",
            "token_b64",
            "credentials",
        ] {
            assert_eq!(classify_key(key), Some(SecretClass::Kv), "{key}");
        }
        assert_eq!(classify_key("Set-Cookie"), Some(SecretClass::Cookie));
        assert_eq!(classify_key("Proxy-Authorization"), Some(SecretClass::Auth));
        for key in ["max_tokens", "tokenizer", "secret_name", "key", "", "hash"] {
            assert_eq!(classify_key(key), None, "{key}");
        }
    }
}
