//! Constant-memory states that drop the rest of a secret once its marker is out (spec `04` §6.5).

use memchr::memchr2;

use crate::bytes::{B64U, NeedMore, PEMB, QUOTE, STOP, View, is, visit};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    /// The secret ended. `escapes` backslashes that were already dropped belong to the closing
    /// quote and go back out.
    Done {
        escapes: usize,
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
    /// An unquoted key-value secret.
    Word {
        run: usize,
    },
    /// To the end of the line, or to any quote if `quotes`.
    Line {
        quotes: bool,
        run: usize,
    },
    PemBody {
        run: usize,
    },
    PemTail {
        left: u8,
    },
}

pub const PEM_BEGIN: &[u8] = b"-----BEGIN";
const PEM_END: &[u8] = b"-----END";
const DASHES: &[u8] = b"-----";
/// Longest accepted PEM label.
pub const PEM_LABEL_MAX: usize = 80;
/// How far a `key=` may be from the delimiter before it.
const NEXT_KEY_MAX: usize = 64;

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
            Some(b) if is(b, crate::bytes::KEY) => {}
            _ => return Ok(false),
        }
    }
    Ok(false)
}

/// Whether an unquoted value ends at `i`.
pub fn word_ends(view: &View, i: usize) -> Result<bool, NeedMore> {
    let Some(b) = view.at(i)? else {
        return Ok(true);
    };
    match b {
        b'\\' => Ok(view
            .escapes(i)?
            .is_some_and(|(_, next)| next.is_some_and(is_escaped_end))),
        b'&' => key_follows(view, i + 1),
        // A PEM block has spaces and newlines, so it is not part of the word. Its own recognizer
        // takes all of it.
        b'-' => view.literal(i, PEM_BEGIN),
        b',' | b';' => match view.at(i + 1)? {
            None => Ok(false),
            Some(next) if is(next, STOP) => Ok(true),
            Some(b'\\') => word_ends(view, i + 1),
            Some(_) => key_follows(view, i + 1),
        },
        _ => Ok(is(b, STOP)),
    }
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
                    return (Progress::Done { escapes }, i + n);
                }
                Err(NeedMore) => return (Progress::Undecided, i),
            }
        }
        if view.at_end {
            (Progress::Done { escapes: 0 }, i)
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
            Self::Word { run } => {
                if b == b'\\' {
                    *run += 1;
                    return Ok(Step::Drop(1));
                }
                if *run > 0 && is_escaped_end(b) {
                    return Ok(Step::Done(0, *run));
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
            Self::PemBody { run } => {
                if b == b'\\' {
                    *run += 1;
                    return Ok(Step::Drop(1));
                }
                if b == b'-' && view.literal(i, PEM_END)? {
                    *self = Self::PemTail {
                        left: PEM_LABEL_MAX as u8,
                    };
                    return Ok(Step::Drop(PEM_END.len()));
                }
                if !is(b, PEMB) {
                    let escapes = if is(b, QUOTE) { *run } else { 0 };
                    return Ok(Step::Done(0, escapes));
                }
                *run = 0;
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
}
