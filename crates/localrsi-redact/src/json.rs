//! Token-level JSON rewrite with an explicit stack (spec `04` §6.6).
//!
//! Untouched tokens are copied as they are, so numbers keep their digits and the layout stays.
//!
//! The document is read twice. The first pass finds objects in which one member names the secret
//! that another one holds, because the name may come last. The second pass rewrites.

use std::borrow::Cow;

use localrsi_types::{error::RedactError, redact::SecretClass};

use crate::{
    bytes::View,
    engine::{Hits, marker},
    name::classify,
    pair::{is_name_key, is_value_key},
    redact_text,
    value::{is_flag, is_secret_flag},
};

/// Strings that contain JSON are opened this many levels deep, then treated as text (RED-44).
const MAX_EMBEDDED: u8 = 4;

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

/// A token at `from..end` of the document that is neither a key nor a bracket.
enum Scalar<'t> {
    Text(&'t str),
    Number,
    Constant,
}

/// Sees the tokens of a document in order. The brackets it is told about are balanced.
trait Visitor {
    fn open(&mut self, object: bool);
    fn close(&mut self);
    fn key(&mut self, from: usize, end: usize, key: &str);
    fn scalar(&mut self, from: usize, end: usize, value: Scalar);
}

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
    let mut pairs = Pairs::default();
    walk(raw, &mut pairs)?;
    let mut writer = Writer {
        raw,
        level,
        hits,
        pairs: pairs.found.into_iter(),
        stack: Vec::new(),
        member: None,
        out: String::new(),
        flushed: 0,
    };
    walk(raw, &mut writer)?;
    if writer.flushed == 0 {
        return Ok(Cow::Borrowed(raw));
    }
    writer.out.push_str(&raw[writer.flushed..]);
    Ok(Cow::Owned(writer.out))
}

/// Checks the grammar and reports every token.
fn walk(raw: &str, visitor: &mut dyn Visitor) -> Result<(), Invalid> {
    let bytes = raw.as_bytes();
    // Whether each open container is an object.
    let mut stack: Vec<bool> = Vec::new();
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
                visitor.open(object);
                stack.push(object);
                expect = if object {
                    Expect::KeyOrEnd
                } else {
                    Expect::ValueOrEnd
                };
                i += 1;
            }
            (Expect::ValueOrEnd | Expect::KeyOrEnd | Expect::CommaOrEnd, b'}' | b']') => {
                if stack.pop() != Some(b == b'}') {
                    return Err(Invalid(i));
                }
                visitor.close();
                expect = if stack.is_empty() {
                    Expect::Nothing
                } else {
                    Expect::CommaOrEnd
                };
                i += 1;
            }
            (Expect::CommaOrEnd, b',') => {
                expect = if stack.last() == Some(&true) {
                    Expect::Key
                } else {
                    Expect::Value
                };
                i += 1;
            }
            (Expect::KeyOrEnd | Expect::Key, b'"') => {
                let (end, key) = string(raw, i)?;
                visitor.key(i, end, &key);
                i = skip_space(bytes, end);
                if bytes.get(i) != Some(&b':') {
                    return Err(Invalid(i));
                }
                i += 1;
                expect = Expect::Value;
            }
            (Expect::Value | Expect::ValueOrEnd, b'"') => {
                let (end, value) = string(raw, i)?;
                visitor.scalar(i, end, Scalar::Text(&value));
                i = end;
                expect = after_value;
            }
            (Expect::Value | Expect::ValueOrEnd, b'-' | b'0'..=b'9') => {
                let end = number(bytes, i)?;
                visitor.scalar(i, end, Scalar::Number);
                i = end;
                expect = after_value;
            }
            (Expect::Value | Expect::ValueOrEnd, b't' | b'f' | b'n') => {
                let word = [b"true".as_slice(), b"false", b"null"]
                    .into_iter()
                    .find(|word| bytes[i..].starts_with(word))
                    .ok_or(Invalid(i))?;
                visitor.scalar(i, i + word.len(), Scalar::Constant);
                i += word.len();
                expect = after_value;
            }
            _ => return Err(Invalid(i)),
        }
    }
    if expect == Expect::Nothing {
        Ok(())
    } else {
        Err(Invalid(i))
    }
}

/// Finds containers with a secret that another member or element names: objects such as
/// `{"name": "DB_PASSWORD", "value": ..}`, and header tuples such as `["Authorization", ".."]`.
#[derive(Default)]
struct Pairs {
    stack: Vec<PairFrame>,
    /// One entry per container in the order in which they open, which is the order of the second
    /// pass: the class of the secret in it, once it is closed. So nothing has to be sorted.
    found: Vec<Option<SecretClass>>,
}

struct PairFrame {
    /// Its entry in `found`.
    place: usize,
    object: bool,
    /// The next value of this object is a name.
    names: bool,
    /// Elements of an array. A third one, or one that is no string, makes it no tuple.
    elements: u8,
    class: Option<SecretClass>,
}

/// Elements of an array that is no tuple.
const NO_TUPLE: u8 = 3;

impl Visitor for Pairs {
    fn open(&mut self, object: bool) {
        if let Some(frame) = self.stack.last_mut() {
            frame.elements = NO_TUPLE;
        }
        self.stack.push(PairFrame {
            place: self.found.len(),
            object,
            names: false,
            elements: 0,
            class: None,
        });
        self.found.push(None);
    }

    fn close(&mut self) {
        let Some(frame) = self.stack.pop() else {
            return;
        };
        if (frame.object || frame.elements == 2)
            && let Some(found) = self.found.get_mut(frame.place)
        {
            *found = frame.class;
        }
    }

    fn key(&mut self, _: usize, _: usize, key: &str) {
        if let Some(frame) = self.stack.last_mut() {
            frame.names = is_name_key(key.as_bytes());
        }
    }

    fn scalar(&mut self, _: usize, _: usize, value: Scalar) {
        let Some(frame) = self.stack.last_mut() else {
            return;
        };
        let Scalar::Text(text) = value else {
            frame.elements = NO_TUPLE;
            return;
        };
        if frame.object {
            if frame.names && frame.class.is_none() {
                frame.class = classify(text.as_bytes());
            }
            return;
        }
        if frame.elements == 0 {
            frame.class = classify(text.as_bytes())
                .filter(|class| *class != SecretClass::Kv || text.contains('-'));
        }
        frame.elements = NO_TUPLE.min(frame.elements + 1);
    }
}

/// Copies the document and replaces secrets.
struct Writer<'a, 'h> {
    raw: &'a str,
    level: u8,
    hits: &'h mut Hits,
    /// From [`Pairs`], one per container in the order of the document.
    pairs: std::vec::IntoIter<Option<SecretClass>>,
    stack: Vec<Frame>,
    /// Class of the member whose value comes next.
    member: Option<SecretClass>,
    out: String,
    /// `raw[flushed..]` is not in `out` yet.
    flushed: usize,
}

#[derive(Clone, Copy)]
struct Frame {
    object: bool,
    /// Set beneath a secret key (RED-43).
    class: Option<SecretClass>,
    /// The class of the secret that a member or the first element names.
    pair: Option<SecretClass>,
    /// Whether an array has an element already.
    started: bool,
    /// The last element of an array was a flag such as `--password`.
    flag: bool,
}

impl Writer<'_, '_> {
    /// The class of the value that starts here.
    fn class(&mut self) -> Option<SecretClass> {
        let frame = self.stack.last_mut()?;
        if frame.object {
            return self.member;
        }
        let second = std::mem::replace(&mut frame.started, true);
        frame.class.or(frame.pair.filter(|_| second))
    }

    fn replace(&mut self, from: usize, end: usize, clean: &str) {
        self.out.push_str(&self.raw[self.flushed..from]);
        encode(clean, &mut self.out);
        self.flushed = end;
    }

    fn replace_secret(&mut self, from: usize, end: usize, class: SecretClass) {
        self.hits.add(class);
        self.replace(from, end, marker(class));
    }
}

impl Visitor for Writer<'_, '_> {
    fn open(&mut self, object: bool) {
        let class = self.class();
        self.stack.push(Frame {
            object,
            class,
            pair: self.pairs.next().flatten(),
            started: false,
            flag: false,
        });
    }

    fn close(&mut self) {
        self.stack.pop();
    }

    fn key(&mut self, from: usize, end: usize, key: &str) {
        let frame = self.stack.last().copied();
        let named = frame
            .and_then(|frame| frame.pair)
            .filter(|_| is_value_key(key.as_bytes()));
        self.member = frame
            .and_then(|frame| frame.class)
            .or_else(|| classify(key.as_bytes()))
            .or(named);
        if let Cow::Owned(clean) = redact_text(key, self.hits) {
            self.replace(from, end, &clean);
        }
    }

    fn scalar(&mut self, from: usize, end: usize, value: Scalar) {
        let mut class = self.class();
        if let Some(frame) = self.stack.last_mut().filter(|frame| !frame.object) {
            let text = match value {
                Scalar::Text(text) => text.as_bytes(),
                _ => b"",
            };
            let after_flag = std::mem::replace(&mut frame.flag, is_secret_flag(text));
            if after_flag && !is_flag(&whole(text), 0).unwrap_or(false) {
                class = class.or(Some(SecretClass::Kv));
            }
        }
        match (value, class) {
            (Scalar::Text(text), Some(class)) if !is_harmless(text) => {
                self.replace_secret(from, end, class);
            }
            (Scalar::Number, Some(class)) => self.replace_secret(from, end, class),
            (Scalar::Text(text), None) => {
                if let Cow::Owned(clean) = redact_string(text, self.level, self.hits) {
                    self.replace(from, end, &clean);
                }
            }
            _ => {}
        }
    }
}

fn whole(text: &[u8]) -> View<'_> {
    View {
        buf: text,
        at_end: true,
        floor: 0,
    }
}

/// Whether a JSON string beneath a secret key can stay.
fn is_harmless(value: &str) -> bool {
    let v = whole(value.as_bytes());
    let all = |found| found == Ok(Some(value.len()));
    value.is_empty() || all(v.marker(0)) || all(v.constant(0))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A document of `count` containers, its clean form, and which containers hold a secret that
    /// another member or element names. They are nested `depth` deep, and the name comes last, so
    /// they close in the opposite order of their opening.
    fn document(count: usize, depth: usize) -> (String, String, Vec<bool>) {
        let (mut raw, mut clean) = (String::from("["), String::from("["));
        let mut named = vec![false];
        for tower in 0..count.div_ceil(depth) {
            let mut ends = Vec::new();
            for level in 0..depth {
                let (head, hidden, tail, secret) = match (tower + level) % 4 {
                    0 => ("{\"value\":\"", "S3CRET", "\",\"child\":", Some("password")),
                    1 => ("{\"value\":\"", "blue", "\",\"child\":", Some("colour")),
                    2 => ("{\"value\":\"", "S3CRET", "\",\"child\":", Some("db_token")),
                    _ => ("[\"", "Authorization", "\",", None),
                };
                named.push(hidden == "S3CRET");
                raw.extend([head, hidden, tail]);
                clean.extend([head, &hidden.replace("S3CRET", "[REDACTED:kv]"), tail]);
                ends.push(secret.map_or("]".to_owned(), |name| format!(",\"name\":\"{name}\"}}")));
            }
            // The innermost value, and a tuple beside the tower.
            raw.push_str("[\"X-Api-Key\",\"S3CRET\"]");
            clean.push_str("[\"X-Api-Key\",\"[REDACTED:kv]\"]");
            named.push(true);
            for end in ends.iter().rev() {
                raw.push_str(end);
                clean.push_str(end);
            }
            raw.push(',');
            clean.push(',');
        }
        raw.push_str("0]");
        clean.push_str("0]");
        (raw, clean, named)
    }

    /// Counts what the first pass is told, and passes it on.
    #[derive(Default)]
    struct Counted {
        pairs: Pairs,
        tokens: usize,
        most_open: usize,
    }

    impl Visitor for Counted {
        fn open(&mut self, object: bool) {
            self.tokens += 1;
            self.pairs.open(object);
            self.most_open = self.most_open.max(self.pairs.stack.len());
        }

        fn close(&mut self) {
            self.tokens += 1;
            self.pairs.close();
        }

        fn key(&mut self, from: usize, end: usize, key: &str) {
            self.tokens += 1;
            self.pairs.key(from, end, key);
        }

        fn scalar(&mut self, from: usize, end: usize, value: Scalar) {
            self.tokens += 1;
            self.pairs.scalar(from, end, value);
        }
    }

    /// `11f`, RED-02: the containers used to be found in the order in which they close and then
    /// sorted. Now each has its entry from the moment it opens, whatever closes first, and both
    /// passes see every token once.
    #[test]
    fn red_02_containers_are_found_in_the_order_in_which_they_open() {
        for (count, depth) in [(12, 3), (4_000, 1), (4_000, 40), (40_000, 40_000)] {
            let (raw, clean, named) = document(count, depth);
            let mut seen = Counted::default();
            assert!(walk(&raw, &mut seen).is_ok());
            let found: Vec<bool> = seen.pairs.found.iter().map(Option::is_some).collect();
            assert!(found == named, "{count} containers, {depth} deep");
            assert_eq!(seen.most_open, depth + 2);
            let (text, hits) = redact(&raw).unwrap();
            assert!(text == clean, "{count} containers, {depth} deep");
            let secrets = named.iter().filter(|named| **named).count() as u64;
            assert_eq!(hits.report(0).hits[0].count, secrets);
            // Twice the towers are twice the tokens and twice the entries, to the last one.
            let (twice, _, _) = document(2 * count, depth);
            let mut more = Counted::default();
            assert!(walk(&twice, &mut more).is_ok());
            let work = |of: &Counted| (of.tokens - 3, of.pairs.found.len() - 1);
            let (tokens, entries) = work(&seen);
            assert_eq!(work(&more), (2 * tokens, 2 * entries));
        }
    }
}
