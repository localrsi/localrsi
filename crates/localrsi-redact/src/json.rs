//! Token-level JSON rewrite with an explicit stack (spec `04` §6.6).
//!
//! Untouched tokens are copied as they are, so numbers keep their digits and the layout stays.

use std::borrow::Cow;

use localrsi_types::{error::RedactError, redact::SecretClass};

use crate::{
    engine::{Hits, marker},
    recognize::{classify_key, is_harmless},
    redact_text,
};

/// Strings that contain JSON are opened this many levels deep, then treated as text (RED-44).
const MAX_EMBEDDED: u8 = 4;

#[derive(Clone, Copy)]
struct Frame {
    object: bool,
    /// Set beneath a secret key (RED-43).
    class: Option<SecretClass>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Expect {
    Value,
    /// After `[`.
    ValueOrEnd,
    /// After `{`.
    KeyOrEnd,
    Key,
    CommaOrEnd,
    Nothing,
}

struct Invalid(usize);

pub fn redact(raw: &str) -> Result<(String, Hits), RedactError> {
    let mut hits = Hits::default();
    match rewrite(raw, 0, &mut hits) {
        Ok(text) => Ok((text.into_owned(), hits)),
        Err(Invalid(offset)) => Err(RedactError::InvalidJson {
            offset: offset as u64,
        }),
    }
}

fn rewrite<'a>(raw: &'a str, level: u8, hits: &mut Hits) -> Result<Cow<'a, str>, Invalid> {
    let bytes = raw.as_bytes();
    let mut out = String::new();
    // `raw[flushed..i]` is unchanged and not in `out` yet.
    let mut flushed = 0;
    let mut stack: Vec<Frame> = Vec::new();
    // Class of the member whose value comes next.
    let mut class = None;
    let mut expect = Expect::Value;
    let mut i = 0;
    loop {
        i = skip_space(bytes, i);
        let Some(b) = bytes.get(i).copied() else {
            break;
        };
        let after_value = if stack.is_empty() {
            Expect::Nothing
        } else {
            Expect::CommaOrEnd
        };
        match (expect, b) {
            (Expect::Value | Expect::ValueOrEnd, b'{' | b'[') => {
                let object = b == b'{';
                stack.push(Frame { object, class });
                expect = if object {
                    Expect::KeyOrEnd
                } else {
                    Expect::ValueOrEnd
                };
                i += 1;
            }
            (Expect::ValueOrEnd | Expect::KeyOrEnd | Expect::CommaOrEnd, b'}' | b']') => {
                let closed = stack.pop().ok_or(Invalid(i))?;
                if closed.object != (b == b'}') {
                    return Err(Invalid(i));
                }
                class = stack.last().and_then(|frame| frame.class);
                expect = if stack.is_empty() {
                    Expect::Nothing
                } else {
                    Expect::CommaOrEnd
                };
                i += 1;
            }
            (Expect::CommaOrEnd, b',') => {
                let frame = stack.last().copied().ok_or(Invalid(i))?;
                class = frame.class;
                expect = if frame.object {
                    Expect::Key
                } else {
                    Expect::Value
                };
                i += 1;
            }
            (Expect::KeyOrEnd | Expect::Key, b'"') => {
                let (end, key) = string(raw, i)?;
                let inherited = stack.last().and_then(|frame| frame.class);
                class = inherited.or_else(|| classify_key(&key));
                if let Cow::Owned(clean) = redact_text(&key, hits) {
                    replace(raw, &mut out, &mut flushed, i, end, &clean);
                }
                i = skip_space(bytes, end);
                if bytes.get(i) != Some(&b':') {
                    return Err(Invalid(i));
                }
                i += 1;
                expect = Expect::Value;
            }
            (Expect::Value | Expect::ValueOrEnd, b'"') => {
                let (end, value) = string(raw, i)?;
                let clean = match class {
                    Some(_) if is_harmless(&value) => None,
                    Some(class) => {
                        hits.add(class);
                        Some(Cow::Borrowed(marker(class)))
                    }
                    None => changed(redact_string(&value, level, hits)),
                };
                if let Some(clean) = clean {
                    replace(raw, &mut out, &mut flushed, i, end, &clean);
                }
                i = end;
                expect = after_value;
            }
            (Expect::Value | Expect::ValueOrEnd, b'-' | b'0'..=b'9') => {
                let end = number(bytes, i)?;
                if let Some(class) = class {
                    hits.add(class);
                    replace(raw, &mut out, &mut flushed, i, end, marker(class));
                }
                i = end;
                expect = after_value;
            }
            (Expect::Value | Expect::ValueOrEnd, b't' | b'f' | b'n') => {
                let word = [b"true".as_slice(), b"false", b"null"]
                    .into_iter()
                    .find(|word| bytes[i..].starts_with(word))
                    .ok_or(Invalid(i))?;
                i += word.len();
                expect = after_value;
            }
            _ => return Err(Invalid(i)),
        }
    }
    if expect != Expect::Nothing {
        return Err(Invalid(i));
    }
    if flushed == 0 {
        return Ok(Cow::Borrowed(raw));
    }
    out.push_str(&raw[flushed..]);
    Ok(Cow::Owned(out))
}

fn changed(text: Cow<'_, str>) -> Option<Cow<'static, str>> {
    match text {
        Cow::Owned(text) => Some(Cow::Owned(text)),
        Cow::Borrowed(_) => None,
    }
}

/// Recursion ends at [`MAX_EMBEDDED`], whatever the input.
fn redact_string<'a>(value: &'a str, level: u8, hits: &mut Hits) -> Cow<'a, str> {
    let nested = matches!(
        value.as_bytes().get(skip_space(value.as_bytes(), 0)),
        Some(b'{' | b'[')
    );
    if nested && level < MAX_EMBEDDED {
        let mut inner = Hits::default();
        if let Ok(clean) = rewrite(value, level + 1, &mut inner) {
            hits.merge(inner);
            return clean;
        }
    }
    redact_text(value, hits)
}

fn replace(raw: &str, out: &mut String, flushed: &mut usize, from: usize, end: usize, clean: &str) {
    out.push_str(&raw[*flushed..from]);
    encode(clean, out);
    *flushed = end;
}

fn encode(text: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    let mut flushed = 0;
    for (i, b) in text.bytes().enumerate() {
        if b >= 0x20 && b != b'"' && b != b'\\' {
            continue;
        }
        out.push_str(&text[flushed..i]);
        flushed = i + 1;
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                out.push_str("\\u00");
                out.push(char::from(HEX[usize::from(b >> 4)]));
                out.push(char::from(HEX[usize::from(b & 15)]));
            }
        }
    }
    out.push_str(&text[flushed..]);
    out.push('"');
}

fn skip_space(bytes: &[u8], mut i: usize) -> usize {
    while matches!(bytes.get(i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        i += 1;
    }
    i
}

/// Decodes the string whose opening quote is at `start`. Returns the index after the closing one.
fn string(raw: &str, start: usize) -> Result<(usize, Cow<'_, str>), Invalid> {
    let bytes = raw.as_bytes();
    let mut decoded = String::new();
    let mut flushed = start + 1;
    let mut i = flushed;
    loop {
        match bytes.get(i) {
            Some(b'"') => break,
            Some(b'\\') => {
                decoded.push_str(&raw[flushed..i]);
                let (c, end) = escape(bytes, i)?;
                decoded.push(c);
                i = end;
                flushed = end;
            }
            Some(0x20..) => i += 1,
            Some(_) | None => return Err(Invalid(i)),
        }
    }
    let rest = &raw[flushed..i];
    let text = if flushed == start + 1 {
        Cow::Borrowed(rest)
    } else {
        decoded.push_str(rest);
        Cow::Owned(decoded)
    };
    Ok((i + 1, text))
}

/// Decodes the escape at `i`. A lone surrogate becomes U+FFFD for scanning; the raw token is
/// kept unless something in it is redacted.
fn escape(bytes: &[u8], i: usize) -> Result<(char, usize), Invalid> {
    let c = match bytes.get(i + 1) {
        Some(b'"') => '"',
        Some(b'\\') => '\\',
        Some(b'/') => '/',
        Some(b'b') => '\u{8}',
        Some(b'f') => '\u{c}',
        Some(b'n') => '\n',
        Some(b'r') => '\r',
        Some(b't') => '\t',
        Some(b'u') => {
            let first = hex4(bytes, i + 2).ok_or(Invalid(i))?;
            if (0xd800..0xdc00).contains(&first)
                && bytes.get(i + 6..i + 8) == Some(b"\\u")
                && let Some(second @ 0xdc00..=0xdfff) = hex4(bytes, i + 8)
            {
                let code = 0x1_0000 + ((first - 0xd800) << 10) + (second - 0xdc00);
                return Ok((char::from_u32(code).unwrap_or('\u{fffd}'), i + 12));
            }
            return Ok((char::from_u32(first).unwrap_or('\u{fffd}'), i + 6));
        }
        _ => return Err(Invalid(i)),
    };
    Ok((c, i + 2))
}

fn hex4(bytes: &[u8], i: usize) -> Option<u32> {
    bytes
        .get(i..i + 4)?
        .iter()
        .try_fold(0, |code, b| Some(code << 4 | char::from(*b).to_digit(16)?))
}

/// Checks the number at `start` against the JSON grammar. Returns its end.
fn number(bytes: &[u8], start: usize) -> Result<usize, Invalid> {
    let digits = |mut i: usize| {
        let from = i;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == from { Err(Invalid(i)) } else { Ok(i) }
    };
    let mut i = start + usize::from(bytes[start] == b'-');
    i = if bytes.get(i) == Some(&b'0') {
        i + 1
    } else {
        digits(i)?
    };
    if bytes.get(i) == Some(&b'.') {
        i = digits(i + 1)?;
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        i = digits(i)?;
    }
    Ok(i)
}
