//! From a secret name to its value (spec `04` §6.4): separators, quotes, words, header lines,
//! command-line flags, XML elements, YAML blocks and header tuples.

use localrsi_types::redact::SecretClass;

use crate::{
    bytes::{CLOSER, KEY, MAX_ESCAPES, NeedMore, QUOTE, View, is, is_blank},
    discard::{Discard, Line, closes, is_line_text, next_line, word_ends},
    engine::HOLD_MAX,
    name::classify,
    pair::has_marker,
    recognize::{Outcome, Verdict, Wait},
};

/// Bytes of a name looked at before its anchor.
const NAME_BACK: usize = 64;
/// Deepest indentation of a YAML key that is told apart.
const MAX_COLUMN: usize = 64;
/// White space skipped between the parts of a list or an object, and before the first line of a
/// YAML block.
pub const MAX_SPACE: usize = 256;
/// Undecided bytes after which a recognizer that waits for the end of a string gives up. What it
/// looks up behind that point still fits into [`HOLD_MAX`].
pub const HOLD_LOOK: usize = HOLD_MAX - 2048;

/// What is known about a name while its value is looked for. It must not refer to the window: the
/// engine keeps it over any number of blanks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub class: SecretClass,
    /// Closed by a quote, as in JSON.
    quoted: bool,
    /// Followed by blanks.
    spaced: bool,
    /// `--password`: its value may follow without a separator.
    flag: bool,
    /// The first element of a list or tuple, and the name of a header.
    first: bool,
    /// The quote and depth of a string that opens right before the name and goes on after it.
    around: Option<(u8, usize)>,
    /// Indentation of the name. A YAML block below it is deeper.
    column: usize,
}

impl Key {
    /// A member of a JSON object.
    pub fn member(class: SecretClass) -> Self {
        Self {
            class,
            quoted: true,
            spaced: false,
            flag: false,
            first: false,
            around: None,
            column: 0,
        }
    }
}

/// The start of the white space that ends at `i`, but at least `low`.
pub fn space_before(v: &View, mut i: usize, low: usize) -> usize {
    while i > low {
        match v.before(i) {
            Some(b' ' | b'\t' | b'\n' | b'\r') => i -= 1,
            Some(b'n' | b'r' | b't') if v.before(i - 1) == Some(b'\\') => {
                i -= 1;
                while i > low && v.before(i) == Some(b'\\') {
                    i -= 1;
                }
            }
            _ => break,
        }
    }
    i
}

/// Reads what stands before the name `..end` that contains `at`. Also returns where the name
/// starts.
fn look_behind(v: &View, at: usize, end: usize, class: SecretClass) -> (usize, Key) {
    let mut start = at;
    while at - start < NAME_BACK && v.before(start).is_some_and(|b| is(b, KEY)) {
        start -= 1;
    }
    // `\npassword`: the letter belongs to the escape.
    if start < at && v.before(start) == Some(b'\\') && matches!(v.buf[start], b'n' | b'r' | b't') {
        start += 1;
    }
    let name = &v.buf[start..end];
    let mut outer = start;
    let around = v.before(start).filter(|b| is(*b, QUOTE)).map(|quote| {
        outer -= 1;
        let mut depth = 0;
        while depth < MAX_ESCAPES && v.before(outer) == Some(b'\\') {
            depth += 1;
            outer -= 1;
        }
        (quote, depth)
    });
    let header = class != SecretClass::Kv || name.iter().skip(1).any(|b| *b == b'-');
    let first = around.is_some() && header && {
        let i = space_before(v, outer, outer.saturating_sub(MAX_ESCAPES));
        matches!(v.before(i), Some(b'[' | b'('))
    };
    let mut column = 0;
    while column < MAX_COLUMN && matches!(v.before(outer - column), Some(b' ' | b'\t' | b'-')) {
        column += 1;
    }
    let key = Key {
        class,
        quoted: false,
        spaced: false,
        flag: takes_value(name),
        first,
        around,
        column,
    };
    (start, key)
}

/// Decides about a secret name that ends at `end` and contains the anchor `at`.
pub fn after_name(v: &View, at: usize, end: usize, class: SecretClass) -> Outcome {
    let quoted = match v.at(end)? {
        Some(b':' | b'=' | b' ' | b'\t' | b'>') => false,
        Some(b) if b == b'\\' || is(b, QUOTE) => true,
        _ => return Ok(Verdict::Clean),
    };
    let (start, mut key) = look_behind(v, at, end, class);
    let mut i = end;
    if quoted {
        match v.escapes(i)? {
            Some((n, Some(b))) if is(b, QUOTE) => i += n + 1,
            _ => return Ok(Verdict::Clean),
        }
        key.quoted = true;
        key.around = None;
    } else if v.at(i)? == Some(b'>') {
        return element(v, at, start, end, class);
    }
    after_key(v, i, key)
}

/// `KeyEnd` of spec §6.4, after a closing quote.
pub fn after_key(v: &View, i: usize, mut key: Key) -> Outcome {
    let (next, more) = v.blanks(i)?;
    key.spaced = next > i;
    if more {
        return Ok(Verdict::Wait {
            resume: next,
            wait: Wait::Separator(key),
        });
    }
    at_separator(v, next, key)
}

/// `Sep` of spec §6.4, at the first byte after the name that is no blank.
pub fn at_separator(v: &View, i: usize, key: Key) -> Outcome {
    let mut value = i + 1;
    match v.at(i)? {
        Some(b':') => value += usize::from(v.at(value)? == Some(b'=')),
        Some(b'=') if v.at(value)? == Some(b'>') => value += 1,
        Some(b'=') => {
            // `==` and `===` in code.
            for _ in 0..2 {
                value += usize::from(v.at(value)? == Some(b'='));
            }
        }
        Some(b',') if key.quoted && (key.flag || key.first) => return listed(v, i, key),
        Some(_) if key.spaced && !key.quoted && key.class == SecretClass::Kv => {
            // `ALTER ROLE u PASSWORD 'x'`, or `--password x`.
            let literal = v.at(literal_quote(v, i)?)? == Some(b'\'');
            return if literal || key.flag && !is_flag(v, i)? {
                at_value(v, i, key)
            } else {
                Ok(Verdict::Clean)
            };
        }
        _ => return Ok(Verdict::Clean),
    }
    let (value, more) = v.blanks(value)?;
    if more {
        return Ok(Verdict::Wait {
            resume: value,
            wait: Wait::Value(key),
        });
    }
    at_value(v, value, key)
}

/// `Value` of spec §6.4, at its first byte.
pub fn at_value(v: &View, value: usize, key: Key) -> Outcome {
    if key.class != SecretClass::Kv {
        return header(v, value, key);
    }
    match opening(v, literal_quote(v, value)?)? {
        Opening::Harmless => Ok(Verdict::Clean),
        Opening::Quoted { body, quote, depth } => Ok(quoted(key.class, body, quote, depth, false)),
        Opening::Unquoted => {
            if let Some(verdict) = block(v, value, key)? {
                return Ok(verdict);
            }
            if let Some(verdict) = list(v, value)? {
                return Ok(verdict);
            }
            word(v, value, key)
        }
    }
}

/// Whether `name` is a command-line flag, but none that switches something off.
fn takes_value(name: &[u8]) -> bool {
    name.starts_with(b"-") && !name.starts_with(b"--no-")
}

/// Whether a whole string is a flag such as `--password`.
pub fn is_secret_flag(text: &[u8]) -> bool {
    takes_value(text) && text.iter().all(|b| is(*b, KEY)) && classify(text) == Some(SecretClass::Kv)
}

/// Another flag, or the `-` that stands for standard input, rather than a value.
pub fn is_flag(v: &View, i: usize) -> Result<bool, NeedMore> {
    if v.at(i)? != Some(b'-') {
        return Ok(false);
    }
    Ok(match v.at(i + 1)? {
        None | Some(b'-') => true,
        Some(b) if is_blank(b) || is(b, QUOTE) => true,
        Some(b) => b.is_ascii_alphabetic() && !v.at(i + 2)?.is_some_and(|b| is(b, KEY)),
    })
}

// --- Quoted values -----------------------------------------------------------------------------

/// Whether a value opened at `depth` with `quote` ends at `i`, or the input does.
fn closing_quote(v: &View, i: usize, quote: u8, depth: usize) -> Result<bool, NeedMore> {
    let (run, b) = match v.escapes(i)? {
        Some((run, Some(b))) => (run, b),
        Some((0, None)) => return Ok(true),
        _ => return Ok(false),
    };
    if b != quote || run > depth || !closes(run, depth) {
        return Ok(false);
    }
    let doubled = quote == b'\'' && depth == 0 && v.at(i + 1)? == Some(b'\'');
    Ok(!doubled)
}

pub enum Opening {
    /// The value starts with a quote and is empty, a constant or a marker.
    Harmless,
    Quoted {
        body: usize,
        quote: u8,
        depth: usize,
    },
    Unquoted,
}

pub fn opening(v: &View, value: usize) -> Result<Opening, NeedMore> {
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

pub fn quoted(class: SecretClass, body: usize, quote: u8, depth: usize, line: bool) -> Verdict {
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

pub enum StringEnd {
    /// The first byte after the closing quote.
    Closed(usize),
    /// The input or an enclosing string ends first.
    Cut,
    /// Not within [`HOLD_LOOK`] bytes.
    TooLong,
}

/// Finds the end of a string whose text starts at `body`. `from` is the first undecided byte.
pub fn string_end(
    v: &View,
    from: usize,
    body: usize,
    quote: u8,
    depth: usize,
) -> Result<StringEnd, NeedMore> {
    let mut run = 0;
    let mut i = body;
    while i - from < HOLD_LOOK {
        match v.at(i)? {
            None => return Ok(StringEnd::Cut),
            Some(b'\\') => run += 1,
            Some(b) if b == quote && closes(run, depth) => {
                if b == b'\'' && depth == 0 && run == 0 && v.at(i + 1)? == Some(b'\'') {
                    i += 1;
                } else if run < depth {
                    return Ok(StringEnd::Cut);
                } else {
                    return Ok(StringEnd::Closed(i + 1));
                }
            }
            Some(_) => run = 0,
        }
        i += 1;
    }
    Ok(StringEnd::TooLong)
}

/// `["--password", "x"]`, and header tuples such as `("Authorization", "Bearer x")`. A tuple has
/// exactly two elements, so a list of column or header names stays readable.
fn listed(v: &View, comma: usize, key: Key) -> Outcome {
    let i = v.space(comma + 1, comma + MAX_SPACE)?;
    let Opening::Quoted { body, quote, depth } = opening(v, literal_quote(v, i)?)? else {
        return Ok(Verdict::Clean);
    };
    let secret = quoted(key.class, body, quote, depth, false);
    if key.flag {
        return Ok(if is_flag(v, body)? {
            Verdict::Clean
        } else {
            secret
        });
    }
    match string_end(v, comma, body, quote, depth)? {
        StringEnd::Closed(end) => {
            let i = v.space(end, end + MAX_SPACE)?;
            let pair = matches!(v.at(i)?, Some(b']' | b')'));
            Ok(if pair { secret } else { Verdict::Clean })
        }
        StringEnd::Cut => Ok(Verdict::Clean),
        StringEnd::TooLong => Ok(quoted(SecretClass::Overflow, body, quote, depth, false)),
    }
}

/// `"api_keys": ["x", "y"]` in plain text: everything from the first string to the end of the list
/// becomes one string. `None` when `value` starts no list of strings.
fn list(v: &View, value: usize) -> Result<Option<Verdict>, NeedMore> {
    if v.at(value)? != Some(b'[') {
        return Ok(None);
    }
    let i = v.space(value + 1, value + MAX_SPACE)?;
    let Some((depth, Some(first))) = v
        .escapes(i)?
        .filter(|(_, b)| b.is_some_and(|b| is(b, QUOTE)))
    else {
        return Ok(None);
    };
    let body = i + depth + 1;
    if let Opening::Harmless = opening(v, i)? {
        let known = match v.marker(body)? {
            Some(n) => Some(n),
            None => v.constant(body)?,
        };
        let end = body + known.unwrap_or(0);
        let next = v.space(end + depth + 1, end + MAX_SPACE)?;
        let cut = !matches!(v.escapes(end)?, Some((run, Some(_))) if run == depth);
        if cut || matches!(v.at(next)?, None | Some(b']')) {
            return Ok(Some(Verdict::Clean));
        }
    }
    let discard = Discard::List {
        first,
        depth,
        run: 0,
        inside: Some(first),
        level: 0,
    };
    Ok(Some(Verdict::drop_from(SecretClass::Kv, body, discard)))
}

// --- Unquoted values ---------------------------------------------------------------------------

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

/// Markers in a row that are looked at together. After them the engine lets them through and asks
/// again, so a run of any length needs no memory and no byte of it is read twice (RED-02, RED-03).
const MARKERS: usize = 8;

fn word(v: &View, value: usize, key: Key) -> Outcome {
    let secret = |resume| {
        Ok(Verdict::Secret {
            class: SecretClass::Kv,
            from: value,
            resume,
            discard: Some(Discard::Word { run: 0 }),
        })
    };
    // A closing bracket at the very start belongs to the value.
    if v.at(value)?.is_some_and(|b| is(b, CLOSER)) {
        return secret(value + 1);
    }
    if word_ends(v, value)? {
        return Ok(Verdict::Clean);
    }
    let mut known = value;
    let mut markers = 0;
    while let Some(n) = v.marker(known)? {
        if markers == MARKERS {
            return Ok(Verdict::Wait {
                resume: known,
                wait: Wait::Value(key),
            });
        }
        known += n;
        markers += 1;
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
            let (next, more) = v.blanks(end)?;
            if more {
                return Ok(Verdict::Wait {
                    resume: next,
                    wait: Wait::Value(key),
                });
            }
            if next > end && !word_ends(v, next)? {
                let glued = v.marker(next)?.unwrap_or(0);
                return secret(next + glued);
            }
        }
    }
    secret(value)
}

/// `password: |` and the deeper lines below it. `None` when `value` starts no block.
fn block(v: &View, value: usize, key: Key) -> Result<Option<Verdict>, NeedMore> {
    if !matches!(v.at(value)?, Some(b'|' | b'>')) {
        return Ok(None);
    }
    // At most a digit and a sign, then a comment.
    let mut i = value + 1;
    for _ in 0..2 {
        i += usize::from(matches!(v.at(i)?, Some(b'+' | b'-' | b'0'..=b'9')));
    }
    let limit = value + MAX_SPACE;
    while i < limit && v.at(i)?.is_some_and(is_blank) {
        i += 1;
    }
    if v.at(i)? == Some(b'#') {
        while i < limit && v.at(i)?.is_some() && v.line_break(i)?.is_none() {
            i += 1;
        }
    }
    let Some((mut skip, escapes)) = v.line_break(i)? else {
        return Ok(None);
    };
    // The first line that is not empty.
    let limit = i + MAX_SPACE;
    let mut indent;
    loop {
        i += skip;
        indent = 0;
        while i < limit && v.at(i)?.is_some_and(is_blank) {
            i += 1;
            indent += 1;
        }
        match v.line_break(i)? {
            Some((n, _)) if i < limit => skip = n,
            _ => break,
        }
    }
    if i < limit && (indent <= key.column || !is_line_text(v, i, escapes)?) {
        return Ok(Some(Verdict::Clean));
    }
    if let Some(n) = v.marker(i)?
        && !goes_on(v, i + n, key.column, escapes)?
    {
        return Ok(Some(Verdict::Clean));
    }
    Ok(Some(Verdict::drop_from(
        key.class,
        i,
        Discard::Block {
            column: key.column,
            escapes,
        },
    )))
}

/// Whether a block has more text after the marker that ends at `i`.
fn goes_on(v: &View, mut i: usize, column: usize, escapes: usize) -> Result<bool, NeedMore> {
    for _ in 0..MAX_SPACE {
        if !is_line_text(v, i, escapes)? {
            return Ok(false);
        }
        let Some((n, _)) = v.line_break(i)? else {
            return Ok(true);
        };
        match next_line(v, i + n, column)? {
            Line::Text(_) => return Ok(true),
            Line::Empty(blanks) => i += n + blanks,
            Line::Outside => return Ok(false),
        }
    }
    Ok(true)
}

/// Line breaks after which `<token>` counts as a placeholder in prose.
const MAX_ELEMENT_BREAKS: usize = 4;

/// `<password>x</password>`, for the name `start..end`. Only an element with its closing tag
/// counts, because `<token>` is also how help texts write a placeholder.
fn element(v: &View, at: usize, start: usize, end: usize, class: SecretClass) -> Outcome {
    let mut tag = start;
    // `<ns:password>`
    if v.before(tag) == Some(b':') {
        tag -= 1;
        while start - tag < NAME_BACK && v.before(tag).is_some_and(|b| is(b, KEY)) {
            tag -= 1;
        }
    }
    if v.before(tag) != Some(b'<') {
        return Ok(Verdict::Clean);
    }
    let (mut from, mut to) = (end + 1, end + 1);
    let mut breaks = 0;
    let mut i = end + 1;
    loop {
        if i - at >= HOLD_LOOK {
            let discard = Discard::Line {
                quotes: false,
                run: 0,
            };
            return Ok(Verdict::drop_from(SecretClass::Overflow, from, discard));
        }
        if let Some((n, _)) = v.line_break(i)? {
            breaks += 1;
            if breaks > MAX_ELEMENT_BREAKS {
                return Ok(Verdict::Clean);
            }
            i += n;
            continue;
        }
        match v.at(i)? {
            // Cut off inside the value. `<token>` followed by prose is not that, and neither is
            // what an earlier pass left (RED-04).
            None if breaks == 0
                && !v.buf[end + 1..].iter().any(|b| is_blank(*b))
                && !has_marker(&v.buf[end + 1..]) =>
            {
                break;
            }
            None => return Ok(Verdict::Clean),
            Some(b'<') => {
                // JSON may escape the slash.
                let mut close = i + 1;
                while close < i + MAX_ESCAPES && v.at(close)? == Some(b'\\') {
                    close += 1;
                }
                if v.at(close)? != Some(b'/') || !v.literal(close + 1, &v.buf[tag..end])? {
                    return Ok(Verdict::Clean);
                }
                break;
            }
            Some(b) if is_blank(b) => {}
            Some(_) => {
                if from == to {
                    from = i;
                }
                to = i + 1;
            }
        }
        i += 1;
    }
    let known = match v.marker(from)? {
        Some(n) => Some(n),
        None => v.constant(from)?,
    };
    if from == to || known == Some(to - from) {
        return Ok(Verdict::Clean);
    }
    Ok(Verdict::Secret {
        class,
        from,
        resume: to,
        discard: None,
    })
}

// --- Header lines ------------------------------------------------------------------------------

/// The value of `Authorization` or a cookie: to its closing quote, or to the end of the line.
fn header(v: &View, value: usize, key: Key) -> Outcome {
    match opening(v, value)? {
        Opening::Harmless => return Ok(Verdict::Clean),
        Opening::Quoted { body, quote, depth } => {
            return Ok(quoted(key.class, body, quote, depth, false));
        }
        Opening::Unquoted => {}
    }
    let ends = |i| -> Result<bool, NeedMore> {
        match v.at(i)? {
            None | Some(b'\n' | b'\r') => Ok(true),
            Some(_) => match key.around {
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
    if key.quoted
        && let Some(n) = v.constant(value)?
    {
        let (next, _) = v.blanks(value + n)?;
        if matches!(v.at(next)?, None | Some(b',' | b'}' | b']' | b'\n' | b'\r')) {
            return Ok(Verdict::Clean);
        }
    }
    Ok(match key.around {
        Some((quote, depth)) => quoted(key.class, value, quote, depth, true),
        None => Verdict::drop_from(
            key.class,
            value,
            Discard::Line {
                quotes: false,
                run: 0,
            },
        ),
    })
}

/// The retained history covers everything [`look_behind`] can read: a name, a quote with its
/// escapes, and the indentation or the bracket before it.
const _: () = assert!(NAME_BACK + 1 + MAX_ESCAPES + MAX_COLUMN + 2 <= crate::engine::HISTORY);
