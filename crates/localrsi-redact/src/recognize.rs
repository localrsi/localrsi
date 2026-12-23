//! Stage 2: one small deterministic recognizer per anchor (spec `04` §6.4).
//!
//! A recognizer reads a bounded distance around its anchor. The three that need the end of a
//! token first (JWT, URL, `basic`) stop at [`HOLD_MAX`] and redact (RED-07).

use localrsi_types::redact::SecretClass;

use crate::{
    anchors::Anchor,
    bytes::{B64U, JWT, NeedMore, T68, URL_END, View, is},
    discard::{Discard, PEM_BEGIN, PEM_LABEL_MAX, PemBody},
    engine::HOLD_MAX,
    name::secret_name_end,
    pair::member_value,
    value::{Key, after_name, at_separator, at_value},
};

/// What a recognizer looks for behind a long run of blanks. Blanks hold no anchor and no secret,
/// so the engine lets them through, whatever their number, and then calls [`resume`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wait {
    Separator(Key),
    Value(Key),
    Bearer,
    Basic,
    Aws4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Clean,
    /// Decide at the first byte from `resume` on that is no blank.
    Wait {
        resume: usize,
        wait: Wait,
    },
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
    pub fn drop_from(class: SecretClass, from: usize, discard: Discard) -> Self {
        Self::Secret {
            class,
            from,
            resume: from,
            discard: Some(discard),
        }
    }
}

pub type Outcome = Result<Verdict, NeedMore>;

pub fn recognize(v: &View, at: usize, anchor: Anchor, region: &mut Option<Region>) -> Outcome {
    match anchor {
        Anchor::Pem => pem(v, at),
        Anchor::Authorization => after_name(v, at, at + "authorization".len(), SecretClass::Auth),
        Anchor::Cookie => after_name(v, at, at + "cookie".len(), SecretClass::Cookie),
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
        | Anchor::Credential => match secret_name_end(v, at, anchor)? {
            Some(end) => after_name(v, at, end, SecretClass::Kv),
            None => Ok(Verdict::Clean),
        },
        Anchor::Value => member_value(v, at),
    }
}

/// Goes on at `at`, the first byte after the blanks of a [`Verdict::Wait`].
pub fn resume(v: &View, at: usize, wait: Wait) -> Outcome {
    match wait {
        Wait::Separator(key) => at_separator(v, at, key),
        Wait::Value(key) => at_value(v, at, key),
        Wait::Bearer => bearer_token(v, at),
        Wait::Basic => basic_token(v, at, at),
        Wait::Aws4 => aws4_fields(v, at),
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
        discard: Some(Discard::PemBody(PemBody::default())),
    })
}

// --- Bare authorization schemes ----------------------------------------------------------------

/// Skips the blanks after a scheme that ends at `end`, then goes on with `token` or waits.
fn after_scheme(v: &View, end: usize, wait: Wait, token: impl FnOnce(usize) -> Outcome) -> Outcome {
    let (next, more) = v.blanks(end)?;
    if more {
        Ok(Verdict::Wait { resume: next, wait })
    } else if next == end {
        Ok(Verdict::Clean)
    } else {
        token(next)
    }
}

/// Shortest token after a bare `bearer`.
const BEARER_MIN: usize = 8;

fn bearer(v: &View, end: usize) -> Outcome {
    after_scheme(v, end, Wait::Bearer, |token| bearer_token(v, token))
}

fn bearer_token(v: &View, token: usize) -> Outcome {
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
    after_scheme(v, at + "basic".len(), Wait::Basic, |token| {
        basic_token(v, at, token)
    })
}

/// `at` is the first undecided byte.
fn basic_token(v: &View, at: usize, token: usize) -> Outcome {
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
    after_scheme(v, at + scheme.len(), Wait::Aws4, |value| {
        aws4_fields(v, value)
    })
}

fn aws4_fields(v: &View, value: usize) -> Outcome {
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
}
