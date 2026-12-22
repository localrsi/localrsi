//! Byte classes (spec `04` §6.3) and the bounded look-ahead every recognizer reads through.

/// Bytes a key may contain.
pub const KEY: u8 = 1;
/// Base64url.
pub const B64U: u8 = 1 << 1;
/// RFC 6750 `token68`.
pub const T68: u8 = 1 << 2;
/// Everything between the lines of a PEM block, escaped or not.
pub const PEMB: u8 = 1 << 3;
/// Base64url plus the `.` and `=` of a compact JWT.
pub const JWT: u8 = 1 << 4;
/// `"`, `'` and the backtick.
pub const QUOTE: u8 = 1 << 5;
/// Ends an unquoted value.
pub const STOP: u8 = 1 << 6;
/// Ends the region a URL can occupy.
pub const URL_END: u8 = 1 << 7;

const fn classes(b: u8) -> u8 {
    let alnum = b.is_ascii_alphanumeric();
    let space = matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let quote = matches!(b, b'"' | b'\'' | b'`');
    let mut set = 0;
    if alnum || matches!(b, b'_' | b'-' | b'.') {
        set |= KEY;
    }
    if alnum || matches!(b, b'-' | b'_') {
        set |= B64U;
    }
    if alnum || matches!(b, b'-' | b'.' | b'_' | b'~' | b'+' | b'/' | b'=') {
        set |= T68;
    }
    if alnum
        || space
        || matches!(
            b,
            b'+' | b'/' | b'=' | b'\\' | b':' | b',' | b'.' | b'-' | b'_' | b'(' | b')'
        )
    {
        set |= PEMB;
    }
    if alnum || matches!(b, b'-' | b'_' | b'.' | b'=') {
        set |= JWT;
    }
    if quote {
        set |= QUOTE;
    }
    if space || quote || matches!(b, b'<' | b'>' | b')' | b'}' | b']') {
        set |= STOP;
    }
    if space || quote || matches!(b, b'<' | b'>' | b'\\') {
        set |= URL_END;
    }
    set
}

static TABLE: [u8; 256] = {
    let mut table = [0; 256];
    let mut b = 0;
    while b < 256 {
        table[b] = classes(b as u8);
        b += 1;
    }
    table
};

#[inline]
pub fn is(b: u8, class: u8) -> bool {
    TABLE[b as usize] & class != 0
}

pub fn is_blank(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

/// The bytes that would decide are not here yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeedMore;

/// Longest accepted backslash run before a quote: JSON nested six levels deep.
pub const MAX_ESCAPES: usize = 63;
/// Longest accepted run of spaces and tabs around a separator.
const MAX_BLANKS: usize = 16;

/// A window of the input. Reading past the end is "no byte" at the end of the input and
/// [`NeedMore`] anywhere else, so no recognizer can decide on a chunk boundary.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub buf: &'a [u8],
    pub at_end: bool,
    /// Start of the bytes that follow the last replacement. Look-behind stops here.
    pub floor: usize,
}

/// Records `n` byte visits in tests. Nothing in other builds.
#[inline(always)]
pub fn visit(_n: usize) {
    #[cfg(test)]
    visits::add(_n);
}

impl View<'_> {
    #[inline]
    pub fn at(&self, i: usize) -> Result<Option<u8>, NeedMore> {
        visit(1);
        match self.buf.get(i) {
            Some(b) => Ok(Some(*b)),
            None if self.at_end => Ok(None),
            None => Err(NeedMore),
        }
    }

    /// The byte before `i`, unless a replacement ends there.
    pub fn before(&self, i: usize) -> Option<u8> {
        visit(1);
        if i > self.floor {
            self.buf.get(i - 1).copied()
        } else {
            None
        }
    }

    /// Case-insensitive literal at `i`. Decides on the first difference.
    pub fn literal(&self, i: usize, text: &[u8]) -> Result<bool, NeedMore> {
        let have = self.buf.get(i..).unwrap_or_default();
        let n = have.len().min(text.len());
        visit(n);
        if !have[..n].eq_ignore_ascii_case(&text[..n]) {
            return Ok(false);
        }
        if n == text.len() {
            return Ok(true);
        }
        if self.at_end {
            Ok(false)
        } else {
            Err(NeedMore)
        }
    }

    pub fn skip_blanks(&self, mut i: usize) -> Result<usize, NeedMore> {
        let limit = i + MAX_BLANKS;
        while i < limit && self.at(i)?.is_some_and(is_blank) {
            i += 1;
        }
        Ok(i)
    }

    /// Backslashes at `i`, and the byte after them. `None` when there are too many to be quoting.
    pub fn escapes(&self, i: usize) -> Result<Option<(usize, Option<u8>)>, NeedMore> {
        for n in 0..=MAX_ESCAPES {
            let b = self.at(i + n)?;
            if b != Some(b'\\') {
                return Ok(Some((n, b)));
            }
        }
        Ok(None)
    }

    /// Length of an existing `[REDACTED:<class>]` marker at `i`.
    pub fn marker(&self, i: usize) -> Result<Option<usize>, NeedMore> {
        // Decide on the first byte: this runs for every candidate value.
        if self.at(i)? != Some(b'[') {
            return Ok(None);
        }
        for class in crate::engine::CLASSES {
            let text = crate::engine::marker(class).as_bytes();
            let have = self.buf.get(i..).unwrap_or_default();
            let n = have.len().min(text.len());
            visit(n);
            if have[..n] == text[..n] {
                if n == text.len() {
                    return Ok(Some(n));
                }
                if !self.at_end {
                    return Err(NeedMore);
                }
            }
        }
        Ok(None)
    }

    /// Length of `null`, `true`, `false` or `none` at `i`. The caller checks what follows.
    pub fn constant(&self, i: usize) -> Result<Option<usize>, NeedMore> {
        for text in [b"null".as_slice(), b"true", b"false", b"none"] {
            if self.literal(i, text)? {
                return Ok(Some(text.len()));
            }
        }
        Ok(None)
    }
}

/// Work done on this thread, so tests can prove RED-02 without a clock.
#[cfg(test)]
pub mod visits {
    use std::cell::Cell;

    thread_local!(static COUNT: Cell<u64> = const { Cell::new(0) });

    pub fn add(n: usize) {
        COUNT.with(|count| count.set(count.get() + n as u64));
    }

    pub fn take() -> u64 {
        COUNT.with(Cell::take)
    }
}
