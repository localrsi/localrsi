//! Constant-memory states that drop the rest of a secret once its marker is out (spec `04` §6.5).

use memchr::memchr2;

use crate::bytes::{
    B64U, CLOSER, KEY, MAX_ESCAPES, NeedMore, QUOTE, STOP, View, is, is_blank, visit,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    /// The secret ended. `escapes` backslashes that were already dropped belong to the closing
    /// quote and go back out.
    Done {
        escapes: usize,
        /// Goes out after them, to close a string whose own closing quote was dropped.
        quote: Option<u8>,
    },
    More,
    Undecided,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Discard {
    /// A run of one byte class.
    Run(u8),
    /// To the end of a URL region.
    Region,
    /// From the third segment on.
    Jwt {
        padding: u8,
        segments_left: u8,
    },
    /// To the quote `quote` escaped by `depth` backslashes.
    Quoted {
        quote: u8,
        depth: usize,
        run: usize,
        /// Also stop at the end of the line.
        line: bool,
    },
    /// A list of strings, from inside its first one, which `first` opened. All of them become one.
    List {
        first: u8,
        depth: usize,
        run: usize,
        /// The quote of the string that is open.
        inside: Option<u8>,
        /// Lists open inside this one.
        level: usize,
    },
    /// An unquoted key-value secret.
    Word {
        run: usize,
    },
    /// To the end of the line, or to any quote if `quotes`.
    Line {
        quotes: bool,
        run: usize,
    },
    /// The rest of a YAML block: every line that is empty or deeper than `column`.
    Block {
        column: usize,
        /// Backslashes before the `n` of a line break, 0 for real ones.
        escapes: usize,
    },
    PemBody(PemBody),
    PemTail {
        left: u8,
    },
}

/// What the lines of a private key looked like so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PemBody {
    /// Backslashes right before the next byte.
    run: usize,
    /// Base64 characters right before the next byte, up to [`KEY_RUN`].
    base64: usize,
    /// The current line has letters or digits, or a run of [`KEY_RUN`].
    text: bool,
    key: bool,
    /// Lines with text but no such run since the last one that had it.
    other_lines: u8,
}

/// Base64 characters in a row that mark a line of a key.
const KEY_RUN: usize = 16;
/// Lines without them after which a key without an `END` line is over.
const OTHER_LINES: u8 = 3;
/// Bytes read behind a quote to tell a joined string literal from the end of the text.
const MAX_GLUE: usize = 64;

pub const PEM_BEGIN: &[u8] = b"-----BEGIN";
const PEM_END: &[u8] = b"-----END";
const DASHES: &[u8] = b"-----";
/// Longest accepted PEM label.
pub const PEM_LABEL_MAX: usize = 80;
/// How far a `key=` may be from the delimiter before it.
const NEXT_KEY_MAX: usize = 64;
/// Closing brackets looked at together.
const MAX_CLOSERS: usize = 32;

/// Spec §6.3: does a `quote` preceded by `run` backslashes close a value opened at `depth`?
pub fn closes(run: usize, depth: usize) -> bool {
    run < depth || run % (2 * (depth + 1)) == depth
}

fn is_escaped_end(b: u8) -> bool {
    is(b, QUOTE) || b == b'n' || b == b'r'
}

/// Whether `key=` or `key:` starts at `i`.
fn key_follows(view: &View, i: usize) -> Result<bool, NeedMore> {
    for n in 0..=NEXT_KEY_MAX {
        match view.at(i + n)? {
            Some(b'=' | b':') => return Ok(n > 0),
            Some(b) if is(b, KEY) => {}
            _ => return Ok(false),
        }
    }
    Ok(false)
}

/// Counts the closing brackets at `i`, and says whether an unquoted value ends before them: only
/// if a blank, a line break, a comma, a quote or the end of the input follows. So `ab)rest` is one
/// value, while the brackets of `{"a":{"token":1}}` stay.
fn closers(view: &View, i: usize) -> Result<(usize, bool), NeedMore> {
    for n in 0..MAX_CLOSERS {
        match view.at(i + n)? {
            Some(b) if is(b, CLOSER) => {}
            None | Some(b',') => return Ok((n, true)),
            Some(b'\\') => return Ok((n, escaped_end(view, i + n)?)),
            Some(b) => return Ok((n, is(b, STOP))),
        }
    }
    Ok((MAX_CLOSERS, false))
}

/// An escaped quote or line break at `i`.
fn escaped_end(view: &View, i: usize) -> Result<bool, NeedMore> {
    Ok(view
        .escapes(i)?
        .is_some_and(|(_, next)| next.is_some_and(is_escaped_end)))
}

/// Whether an unquoted value ends at `i`.
pub fn word_ends(view: &View, i: usize) -> Result<bool, NeedMore> {
    let Some(b) = view.at(i)? else {
        return Ok(true);
    };
    match b {
        b'\\' => escaped_end(view, i),
        b'&' => key_follows(view, i + 1),
        // A PEM block has spaces and newlines, so it is not part of the word. Its own recognizer
        // takes all of it.
        b'-' => view.literal(i, PEM_BEGIN),
        b',' | b';' => match view.at(i + 1)? {
            None => Ok(false),
            Some(next) if is(next, STOP) => Ok(true),
            Some(next) if is(next, CLOSER) => Ok(closers(view, i + 1)?.1),
            Some(b'\\') => escaped_end(view, i + 1),
            Some(_) => key_follows(view, i + 1),
        },
        _ if is(b, CLOSER) => Ok(closers(view, i)?.1),
        _ => Ok(is(b, STOP)),
    }
}

/// A line of a YAML block, seen from its start.
pub enum Line {
    /// Deeper than the key. That many blanks prove it.
    Text(usize),
    /// Nothing but that many blanks.
    Empty(usize),
    /// The block is over.
    Outside,
}

pub fn next_line(view: &View, i: usize, column: usize) -> Result<Line, NeedMore> {
    let mut blanks = 0;
    while blanks <= column {
        match view.at(i + blanks)? {
            Some(b) if is_blank(b) => blanks += 1,
            None => return Ok(Line::Outside),
            Some(_) => {
                return Ok(match view.line_break(i + blanks)? {
                    Some(_) => Line::Empty(blanks),
                    None => Line::Outside,
                });
            }
        }
    }
    Ok(Line::Text(blanks))
}

/// Whether the text of a YAML block goes on at `i`. With escaped line breaks the block is inside a
/// string and cannot outlive its closing quote.
pub fn is_line_text(view: &View, i: usize, escapes: usize) -> Result<bool, NeedMore> {
    let Some((run, next)) = view.escapes(i)? else {
        return Ok(true);
    };
    Ok(match next {
        None => run > 0,
        Some(b) if escapes > 0 && is(b, QUOTE) && closes(run, escapes - 1) => {
            // An apostrophe in the text is followed by a letter.
            !view.at(i + run + 1)?.is_none_or(|b| {
                is(b, STOP) || matches!(b, b',' | b';' | b':' | b'}' | b']' | b')' | b'\\')
            })
        }
        Some(b'\n' | b'\r') if escapes > 0 => run > 0,
        Some(_) => true,
    })
}

/// Whether the quote before `i` ends the text around a private key. It does not when the lines of
/// the key are string literals that a program joins.
fn text_ends(view: &View, i: usize) -> Result<bool, NeedMore> {
    let limit = i + MAX_GLUE;
    let mut i = i;
    while i < limit && view.at(i)?.is_some_and(is_blank) {
        i += 1;
    }
    match view.at(i)? {
        // Not at `:`. That quote closes a name whose value is still to come.
        None | Some(b'}' | b']' | b')' | b';') => return Ok(true),
        Some(b',') => {}
        _ => return Ok(false),
    }
    // The next element of a list goes on with the key. The next member of an object does not.
    let limit = i + MAX_GLUE;
    loop {
        i = view.space(i + 1, limit)?;
        // Comment and quotation prefixes.
        if i >= limit || !matches!(view.at(i)?, Some(b'#' | b'>' | b'|' | b'*' | b'/')) {
            break;
        }
    }
    let Some((n, Some(quote))) = view.escapes(i)? else {
        return Ok(true);
    };
    if !is(quote, QUOTE) {
        return Ok(true);
    }
    let start = i + n + 1;
    for end in start..start + MAX_GLUE {
        match view.at(end)? {
            None | Some(b'\n' | b'\r') => return Ok(false),
            Some(b) if b == quote => {
                let after = view.space(end + 1, end + MAX_GLUE)?;
                return Ok(view.at(after)? == Some(b':'));
            }
            Some(_) => {}
        }
    }
    Ok(false)
}

impl Discard {
    /// Drops bytes from `i` on. Returns the first byte that was not dropped.
    pub fn advance(&mut self, view: &View, mut i: usize) -> (Progress, usize) {
        while i < view.buf.len() {
            match self.step(view, i) {
                Ok(Step::Drop(n)) => {
                    visit(n);
                    i += n;
                }
                Ok(Step::Done(n, escapes)) => {
                    visit(n + 1);
                    return (
                        Progress::Done {
                            escapes,
                            quote: None,
                        },
                        i + n,
                    );
                }
                Ok(Step::Close(escapes, quote)) => {
                    let quote = Some(quote);
                    return (Progress::Done { escapes, quote }, i);
                }
                Err(NeedMore) => return (Progress::Undecided, i),
            }
        }
        if view.at_end {
            let done = Progress::Done {
                escapes: 0,
                quote: None,
            };
            (done, i)
        } else {
            (Progress::More, i)
        }
    }

    fn step(&mut self, view: &View, i: usize) -> Result<Step, NeedMore> {
        let b = view.buf[i];
        match self {
            Self::Run(class) => {
                let rest = &view.buf[i..];
                let n = rest.iter().take_while(|b| is(**b, *class)).count();
                Ok(if n == rest.len() {
                    Step::Drop(n)
                } else {
                    Step::Done(n, 0)
                })
            }
            Self::Region => {
                let rest = &view.buf[i..];
                let end = rest.iter().position(|b| is(*b, crate::bytes::URL_END));
                Ok(end.map_or(Step::Drop(rest.len()), |n| Step::Done(n, 0)))
            }
            Self::Jwt {
                padding,
                segments_left,
            } => Ok(match b {
                b'=' if *padding < 2 => {
                    *padding += 1;
                    Step::Drop(1)
                }
                b'.' if *segments_left > 0 => {
                    *segments_left -= 1;
                    *padding = 0;
                    Step::Drop(1)
                }
                _ if *padding == 0 && is(b, B64U) => Step::Drop(1),
                _ => Step::Done(0, 0),
            }),
            Self::Quoted {
                quote,
                depth,
                run,
                line,
            } => {
                if b == b'\\' {
                    *run += 1;
                    return Ok(Step::Drop(1));
                }
                if *line && (b == b'\n' || b == b'\r') {
                    return Ok(Step::Done(0, 0));
                }
                if b == *quote && closes(*run, *depth) {
                    // libpq and SQL double a single quote to escape it.
                    if b == b'\'' && *depth == 0 && *run == 0 && view.at(i + 1)? == Some(b'\'') {
                        return Ok(Step::Drop(2));
                    }
                    return Ok(Step::Done(0, (*run).min(*depth)));
                }
                *run = 0;
                Ok(Step::Drop(1))
            }
            Self::List {
                first,
                depth,
                run,
                inside,
                level,
            } => {
                if b == b'\\' {
                    *run += 1;
                    return Ok(Step::Drop(1));
                }
                match *inside {
                    // The string around the list ends.
                    _ if b == *first && *run < *depth => return Ok(Step::Done(0, *run)),
                    Some(quote) if b == quote && closes(*run, *depth) => *inside = None,
                    Some(_) => {}
                    None if b == b']' && *level == 0 => return Ok(Step::Close(*depth, *first)),
                    None if b == b']' => *level -= 1,
                    None if b == b'[' => *level += 1,
                    None if is(b, QUOTE) => *inside = Some(b),
                    None => {}
                }
                *run = 0;
                Ok(Step::Drop(1))
            }
            Self::Word { run } => {
                if b == b'\\' {
                    *run += 1;
                    return Ok(Step::Drop(1));
                }
                if *run > 0 && is_escaped_end(b) {
                    return Ok(Step::Done(0, *run));
                }
                if is(b, CLOSER) {
                    // All of them share what follows, so they go together.
                    let (n, end) = closers(view, i)?;
                    *run = 0;
                    return Ok(if end { Step::Done(0, 0) } else { Step::Drop(n) });
                }
                if word_ends(view, i)? {
                    return Ok(Step::Done(0, 0));
                }
                *run = 0;
                Ok(Step::Drop(1))
            }
            Self::Line { quotes: false, .. } => {
                let rest = &view.buf[i..];
                Ok(
                    memchr2(b'\n', b'\r', rest)
                        .map_or(Step::Drop(rest.len()), |n| Step::Done(n, 0)),
                )
            }
            Self::Line { run, .. } => {
                if b == b'\\' {
                    *run += 1;
                    return Ok(Step::Drop(1));
                }
                if is(b, QUOTE) {
                    return Ok(Step::Done(0, *run));
                }
                *run = 0;
                Ok(if b == b'\n' || b == b'\r' {
                    Step::Done(0, 0)
                } else {
                    Step::Drop(1)
                })
            }
            Self::Block { column, escapes } => {
                let rest = &view.buf[i..];
                let special = |b: &u8| matches!(b, b'\n' | b'\r' | b'\\') || is(*b, QUOTE);
                match rest.iter().position(special) {
                    None => return Ok(Step::Drop(rest.len())),
                    Some(0) => {}
                    Some(n) => return Ok(Step::Drop(n)),
                }
                if !is_line_text(view, i, *escapes)? {
                    return Ok(Step::Done(0, 0));
                }
                let (run, next) = view.escapes(i)?.unwrap_or((MAX_ESCAPES, None));
                if next.is_some_and(|b| is(b, QUOTE)) {
                    return Ok(Step::Drop(run + 1));
                }
                if run > 0 {
                    // A line break of the enclosing string has `escapes` backslashes. More of them
                    // before it are text, and so is `\n` when the lines are real.
                    let breaks = *escapes > 0
                        && matches!(next, Some(b'n' | b'r'))
                        && run % (2 * *escapes) == *escapes;
                    if !breaks || run > *escapes {
                        return Ok(Step::Drop(if breaks { run - *escapes } else { run }));
                    }
                }
                let Some((n, _)) = view.line_break(i)? else {
                    return Ok(Step::Drop(1));
                };
                Ok(match next_line(view, i + n, *column)? {
                    Line::Text(blanks) | Line::Empty(blanks) => Step::Drop(n + blanks),
                    Line::Outside => Step::Done(0, 0),
                })
            }
            Self::PemBody(body) => {
                if b == b'\\' {
                    body.run += 1;
                    return Ok(Step::Drop(1));
                }
                if b == b'-' && view.literal(i, PEM_END)? {
                    *self = Self::PemTail {
                        left: PEM_LABEL_MAX as u8,
                    };
                    return Ok(Step::Drop(PEM_END.len()));
                }
                let run = body.run;
                // Before any change: it may ask for more input and be called again.
                if is(b, QUOTE) && text_ends(view, i + 1)? {
                    return Ok(Step::Done(0, run));
                }
                body.run = 0;
                if matches!(b, b'\n' | b'\r') || run > 0 && matches!(b, b'n' | b'r') {
                    if body.text && !body.key {
                        body.other_lines += 1;
                        if body.other_lines == OTHER_LINES {
                            return Ok(Step::Done(0, run));
                        }
                    }
                    (body.base64, body.text, body.key) = (0, false, false);
                } else if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=') {
                    body.text |= b.is_ascii_alphanumeric();
                    body.base64 += 1;
                    if body.base64 >= KEY_RUN {
                        (body.key, body.other_lines) = (true, 0);
                    }
                } else {
                    body.base64 = 0;
                }
                Ok(Step::Drop(1))
            }
            Self::PemTail { left } => {
                if b == b'-' {
                    let closed = view.literal(i, DASHES)?;
                    return Ok(Step::Done(if closed { DASHES.len() } else { 0 }, 0));
                }
                if *left > 0 && (b == b' ' || b.is_ascii_alphanumeric()) {
                    *left -= 1;
                    return Ok(Step::Drop(1));
                }
                Ok(Step::Done(0, 0))
            }
        }
    }
}

enum Step {
    Drop(usize),
    /// Drop this many more bytes, give back this many backslashes, and stop.
    Done(usize, usize),
    /// Stop, and close the string with this many backslashes and this quote.
    Close(usize, u8),
}
