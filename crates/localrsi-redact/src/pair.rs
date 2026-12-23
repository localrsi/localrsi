//! A secret that one member of a JSON object names and another one holds (spec `04` §6.4):
//! `{"name": "DB_PASSWORD", "value": "x"}`, in either order.

use std::ops::Range;

use localrsi_types::redact::SecretClass;

use crate::{
    bytes::{KEY, NeedMore, View, is},
    discard::closes,
    engine::HISTORY,
    name::classify,
    recognize::{Outcome, Verdict},
    value::{
        Key, MAX_SPACE, Opening, StringEnd, after_key, opening, quoted, space_before, string_end,
    },
};

/// Farthest the name may be from the anchor before it or from the end of the value after it.
/// Other members between the two are skipped if they are short scalars.
const PAIR_MAX: usize = HISTORY;
/// Longest number or constant.
const MAX_SCALAR: usize = 64;

/// Whether the value of this member names what another member holds.
pub fn is_name_key(key: &[u8]) -> bool {
    [
        b"name".as_slice(),
        b"key",
        b"header",
        b"variable",
        b"parameterkey",
    ]
    .iter()
    .any(|known| known.eq_ignore_ascii_case(key))
}

/// Whether another member can name what this one holds.
pub fn is_value_key(key: &[u8]) -> bool {
    [b"value".as_slice(), b"parametervalue"]
        .iter()
        .any(|known| known.eq_ignore_ascii_case(key))
}

fn is_member_quote(b: u8) -> bool {
    b == b'"' || b == b'\''
}

/// Whether a secret was replaced in `text`. That changes the length of it, so nothing that depends
/// on the length may be decided, or a second pass could find what the first did not (RED-04).
pub fn has_marker(text: &[u8]) -> bool {
    let start = b"[REDACTED:";
    text.windows(start.len()).any(|part| part == start)
}

/// Decides about the member whose name ends with the word `value` at `at`.
pub fn member_value(v: &View, at: usize) -> Outcome {
    let end = at + "value".len();
    let Some((depth, Some(quote))) = v.escapes(end)? else {
        return Ok(Verdict::Clean);
    };
    let mut start = at;
    while at - start <= "parameter".len()
        && v.before(start).is_some_and(|b| b.is_ascii_alphanumeric())
    {
        start -= 1;
    }
    let is_name = is_member_quote(quote)
        && is_value_key(&v.buf[start..end])
        && v.before(start) == Some(quote)
        && (0..depth).all(|n| v.before(start - 1 - n) == Some(b'\\'));
    if !is_name {
        return Ok(Verdict::Clean);
    }
    let i = end + depth + 1;
    if let Some(class) = name_before(v, at, start - 1 - depth, depth) {
        return after_key(v, i, Key::member(class));
    }
    let i = v.space(i, i + MAX_SPACE)?;
    if v.at(i)? != Some(b':') {
        return Ok(Verdict::Clean);
    }
    let value = v.space(i + 1, i + MAX_SPACE)?;
    let open = opening(v, value)?;
    let end = match open {
        Opening::Harmless => return Ok(Verdict::Clean),
        Opening::Quoted { body, quote, depth } => match string_end(v, at, body, quote, depth)? {
            StringEnd::Closed(end) => end,
            StringEnd::Cut => return Ok(Verdict::Clean),
            StringEnd::TooLong => {
                return Ok(quoted(SecretClass::Overflow, body, quote, depth, false));
            }
        },
        Opening::Unquoted => scalar_end(v, value)?,
    };
    let Some(class) = name_after(v, end, depth)? else {
        return Ok(Verdict::Clean);
    };
    Ok(match open {
        Opening::Quoted { body, quote, depth } => quoted(class, body, quote, depth, false),
        _ if v.constant(value)? == Some(end - value) => Verdict::Clean,
        _ => Verdict::Secret {
            class,
            from: value,
            resume: end,
            discard: None,
        },
    })
}

/// The class that the first name member after the value ending at `i` gives it.
fn name_after(v: &View, mut i: usize, depth: usize) -> Result<Option<SecretClass>, NeedMore> {
    let limit = i + PAIR_MAX;
    loop {
        i = v.space(i, limit)?;
        if v.at(i)? != Some(b',') {
            return Ok(None);
        }
        i = v.space(i + 1, limit)?;
        let Some((key, end)) = short_string(v, i, depth, limit)? else {
            return Ok(None);
        };
        i = v.space(end, limit)?;
        if v.at(i)? != Some(b':') {
            return Ok(None);
        }
        i = v.space(i + 1, limit)?;
        let text = short_string(v, i, depth, limit)?;
        let key = &v.buf[key];
        if is_name_key(key) {
            return Ok(text.and_then(|(text, _)| classify(&v.buf[text])));
        }
        let end = match text {
            Some((text, _)) if has_marker(&v.buf[text.clone()]) => i,
            Some((_, end)) => end,
            None => scalar_end(v, i)?,
        };
        // One value member per name keeps the work linear.
        if end == i || is_value_key(key) {
            return Ok(None);
        }
        i = end;
    }
}

/// The end of a number or constant at `i`, or `i`.
fn scalar_end(v: &View, i: usize) -> Result<usize, NeedMore> {
    let mut end = i;
    while end - i < MAX_SCALAR && v.at(end)?.is_some_and(|b| is(b, KEY) || b == b'+') {
        end += 1;
    }
    Ok(end)
}

/// The text of the string at `i`, and the first byte after it, if it ends before `limit`.
fn short_string(
    v: &View,
    i: usize,
    depth: usize,
    limit: usize,
) -> Result<Option<(Range<usize>, usize)>, NeedMore> {
    let quote = match v.escapes(i)? {
        Some((n, Some(b))) if n == depth && is_member_quote(b) => b,
        _ => return Ok(None),
    };
    let start = i + depth + 1;
    let mut run = 0;
    for end in start..limit {
        match v.at(end)? {
            None => break,
            Some(b'\\') => run += 1,
            Some(b) if b == quote && closes(run, depth) => {
                return Ok((run >= depth).then_some((start..end - depth, end + 1)));
            }
            Some(_) => run = 0,
        }
    }
    Ok(None)
}

/// The class that the last name member before the member starting at `i` gives it.
fn name_before(v: &View, at: usize, mut i: usize, depth: usize) -> Option<SecretClass> {
    let v = Back {
        v,
        low: at.saturating_sub(PAIR_MAX),
    };
    loop {
        i = v.step(i, b',')?;
        let text = v.string(i, depth);
        i = match &text {
            Some((_, open)) => *open,
            None => v.scalar(i)?,
        };
        i = v.step(i, b':')?;
        let (key, open) = v.string(i, depth)?;
        let key = &v.v.buf[key];
        if is_name_key(key) {
            return classify(&v.v.buf[text?.0]);
        }
        if is_value_key(key) || text.is_some_and(|(text, _)| has_marker(&v.v.buf[text])) {
            return None;
        }
        i = open;
    }
}

/// Reads backwards, but not beyond `low`.
struct Back<'v, 'a> {
    v: &'v View<'a>,
    low: usize,
}

impl Back<'_, '_> {
    fn before(&self, i: usize) -> Option<u8> {
        (i > self.low).then(|| self.v.before(i)).flatten()
    }

    /// Where `sign` and the white space around it start, seen from `i`.
    fn step(&self, i: usize, sign: u8) -> Option<usize> {
        let i = space_before(self.v, i, self.low);
        (self.before(i)? == sign).then(|| space_before(self.v, i - 1, self.low))
    }

    fn scalar(&self, i: usize) -> Option<usize> {
        let mut start = i;
        while self.before(start).is_some_and(|b| is(b, KEY) || b == b'+') {
            start -= 1;
        }
        (start < i).then_some(start)
    }

    /// The text of the string that ends at `i`, and where its opening quote starts.
    fn string(&self, i: usize, depth: usize) -> Option<(Range<usize>, usize)> {
        let quote = self.before(i).filter(|b| is_member_quote(*b))?;
        let mut end = i - 1;
        for _ in 0..depth {
            if self.before(end)? != b'\\' {
                return None;
            }
            end -= 1;
        }
        let mut start = end;
        loop {
            if self.before(start)? != quote {
                start -= 1;
                continue;
            }
            let mut open = start - 1;
            while self.before(open) == Some(b'\\') {
                open -= 1;
            }
            if start - 1 - open == depth {
                return Some((start..end, open));
            }
            start = open;
        }
    }
}
