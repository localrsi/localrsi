//! Finds the numbers of a text (`05` section 8.1). One pass over the bytes, no regular expression.

use std::collections::BTreeSet;

use localrsi_types::verify::NumberUnit;

/// Half-open byte range.
pub(super) type Span = (usize, usize);

/// `mantissa * 10^exponent`. The last digit of the mantissa is the last printed digit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Value {
    pub(super) mantissa: i128,
    pub(super) exponent: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Bound {
    Below { strict: bool },
    Above { strict: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    Value(Value),
    /// `a of b`.
    Pair(Value, Value),
    /// Epoch milliseconds, half open.
    Date {
        from: i64,
        until: i64,
    },
    /// Ambiguous or not finite. Never grounded.
    Unparsed,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Number {
    pub(super) span: Span,
    pub(super) clause: Span,
    pub(super) form: Form,
    pub(super) unit: NumberUnit,
    pub(super) bound: Option<Bound>,
    /// `rose` is `true`, `fell` is `false`.
    pub(super) direction: Option<bool>,
    /// `3.2x`, `doubled`, `half`.
    pub(super) multiple: bool,
    /// Milliseconds of the year, for a plain number like `2023`.
    pub(super) year: Option<(i64, i64)>,
    /// Power of ten of a suffix such as `million`.
    scale: i32,
    /// Digits only: no sign, fraction, exponent, scale or unit.
    count: bool,
}

const SCALES: [(&str, i32); 13] = [
    ("k", 3),
    ("K", 3),
    ("thousand", 3),
    ("M", 6),
    ("MM", 6),
    ("mn", 6),
    ("million", 6),
    ("B", 9),
    ("bn", 9),
    ("billion", 9),
    ("T", 12),
    ("tn", 12),
    ("trillion", 12),
];

const SYMBOLS: [(&str, &str); 6] = [
    ("US$", "USD"),
    ("$", "USD"),
    ("€", "EUR"),
    ("£", "GBP"),
    ("¥", "JPY"),
    ("₹", "INR"),
];

const CODES: [&str; 9] = [
    "USD", "EUR", "GBP", "JPY", "INR", "CNY", "AUD", "CAD", "CHF",
];

const CURRENCY_WORDS: [(&str, &str); 6] = [
    ("dollars", "USD"),
    ("dollar", "USD"),
    ("euros", "EUR"),
    ("euro", "EUR"),
    ("rupees", "INR"),
    ("rupee", "INR"),
];

const WORDS: [&str; 19] = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

/// `twenty` to `ninety`, alone or joined to a unit by a hyphen: `thirty-five` (P2-M6).
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

/// After `a`: `a dozen`, `a hundred`, `a million`. Mantissa and power of ten.
const ALONE: [(&str, i128, i32); 5] = [
    ("dozen", 12, 0),
    ("hundred", 1, 2),
    ("thousand", 1, 3),
    ("million", 1, 6),
    ("billion", 1, 9),
];

/// A number without a value. Never grounded, so a sentence with one is never printed as such.
const VAGUE: [&str; 6] = [
    "dozens",
    "hundreds",
    "thousands",
    "millions",
    "billions",
    "trillions",
];

/// Thousandths, and the direction the word itself implies.
const MULTIPLES: [(&str, i128, Option<bool>); 14] = [
    ("doubled", 2000, Some(true)),
    ("twice", 2000, None),
    ("tripled", 3000, Some(true)),
    ("quadrupled", 4000, Some(true)),
    ("halved", 500, Some(false)),
    ("half", 500, None),
    ("a third", 333, None),
    ("one third", 333, None),
    ("one-third", 333, None),
    ("two thirds", 667, None),
    ("two-thirds", 667, None),
    ("a quarter of", 250, None),
    ("one quarter of", 250, None),
    ("three quarters of", 750, None),
];

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

const UP: [&str; 14] = [
    "rose",
    "rise",
    "rises",
    "grew",
    "growth",
    "increased",
    "increase",
    "increases",
    "higher",
    "up",
    "gained",
    "gain",
    "climbed",
    "more",
];
const DOWN: [&str; 17] = [
    "fell",
    "fall",
    "falls",
    "dropped",
    "drop",
    "drops",
    "declined",
    "decline",
    "declines",
    "decreased",
    "decrease",
    "decreases",
    "lower",
    "down",
    "lost",
    "shrank",
    "less",
];
/// May stand between a verb and its number. `to` may not: "rose to 45%" gives a level.
const FILLERS: [&str; 16] = [
    "by",
    "about",
    "around",
    "roughly",
    "nearly",
    "approximately",
    "almost",
    "some",
    "of",
    "an",
    "a",
    "another",
    "over",
    "at",
    "least",
    "just",
];

/// Phrases before a bound.
const BOUNDS: [(&str, Bound); 21] = [
    ("<=", Bound::Below { strict: false }),
    ("≤", Bound::Below { strict: false }),
    ("<", Bound::Below { strict: true }),
    (">=", Bound::Above { strict: false }),
    ("≥", Bound::Above { strict: false }),
    (">", Bound::Above { strict: true }),
    ("less than", Bound::Below { strict: true }),
    ("fewer than", Bound::Below { strict: true }),
    ("lower than", Bound::Below { strict: true }),
    ("below", Bound::Below { strict: true }),
    ("under", Bound::Below { strict: true }),
    ("at most", Bound::Below { strict: false }),
    ("up to", Bound::Below { strict: false }),
    ("no more than", Bound::Below { strict: false }),
    ("more than", Bound::Above { strict: true }),
    ("greater than", Bound::Above { strict: true }),
    ("higher than", Bound::Above { strict: true }),
    ("above", Bound::Above { strict: true }),
    ("over", Bound::Above { strict: true }),
    ("exceeds", Bound::Above { strict: true }),
    ("at least", Bound::Above { strict: false }),
];

/// Larger powers of ten are no measurement.
const MAX_EXPONENT: i32 = 400;
const DAY_MS: i64 = 86_400_000;

/// Milliseconds of midnight UTC. `None` for a day that does not exist.
fn midnight(year: i64, month: i64, day: i64) -> Option<i64> {
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let length = match month {
        2 => 28 + i64::from(leap),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    if !(1..=length).contains(&day) {
        return None;
    }
    // Days from civil: years start in March, so that the leap day is last.
    let y = if month <= 2 { year - 1 } else { year };
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let days = 365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + day_of_year;
    Some((days - 719_468) * DAY_MS)
}

fn starts_with_word(text: &str, word: &str) -> bool {
    text.get(..word.len())
        .is_some_and(|start| start.eq_ignore_ascii_case(word))
        && !text[word.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
}

fn ends_with_word(text: &str, word: &str) -> bool {
    text.len()
        .checked_sub(word.len())
        .and_then(|at| text.get(at..).map(|end| (at, end)))
        .is_some_and(|(at, end)| {
            end.eq_ignore_ascii_case(word)
                && !text[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_')
        })
}

/// The parts of the names of a schema, in lower case: `public.orders` gives `public` and `orders`.
fn parts(names: &[String]) -> BTreeSet<String> {
    let parts = names.iter().flat_map(|name| name.split('.'));
    parts.map(str::to_lowercase).collect()
}

/// `name`, `schema.table` or `t.column_2`: what a code span may hold and stay exempt (GR-09).
/// Looking like a name is not enough, because `fifty` does: every part is a name that the visible
/// schema has (P2-M6).
fn is_known(text: &str, known: &BTreeSet<String>) -> bool {
    !text.is_empty()
        && text
            .split('.')
            .all(|part| known.contains(&part.to_lowercase()))
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\u{a0}' | '\u{202f}')
}

struct Lexer<'a> {
    text: &'a str,
    bytes: &'a [u8],
    /// Code spans, list markers and heading numbers (GR-09), ascending.
    exempt: Vec<Span>,
}

/// What follows the digits.
struct Suffix {
    end: usize,
    unit: NumberUnit,
    scale: i32,
    multiple: bool,
    ambiguous: bool,
}

impl<'a> Lexer<'a> {
    fn new(text: &'a str, names: &[String]) -> Self {
        let known = parts(names);
        let bytes = text.as_bytes();
        let mut exempt = Vec::new();
        let mut i = 0;
        let ticks = |from: usize| bytes[from..].iter().take_while(|b| **b == b'`').count();
        // Starts of runs of each length, so that an unmatched run costs no rescan.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        while i < bytes.len() {
            if bytes[i] == b'`' {
                let length = ticks(i);
                runs.push((i, length));
                i += length;
            } else {
                i += 1;
            }
        }
        let mut next_of = std::collections::BTreeMap::new();
        let mut closing = vec![None; runs.len()];
        for (index, (_, length)) in runs.iter().enumerate().rev() {
            closing[index] = next_of.insert(*length, index);
        }
        let mut index = 0;
        while index < runs.len() {
            if let Some(end) = closing[index] {
                // P2-M6: only a column or table of the schema is exempt, never `50%` or `fifty`.
                let inside = text
                    .get(runs[index].0 + runs[index].1..runs[end].0)
                    .unwrap_or_default();
                if is_known(inside.trim_matches(' '), &known) {
                    exempt.push((runs[index].0, runs[end].0 + runs[end].1));
                }
                index = end + 1;
            } else {
                index += 1;
            }
        }
        let mut start = 0;
        for line in text.split_inclusive('\n') {
            let body = line.trim_start_matches([' ', '\t', '>']);
            let mut at = start + line.len() - body.len();
            let heading = body.trim_start_matches('#');
            let is_heading = heading.len() < body.len() && heading.starts_with(' ');
            let marker = if is_heading {
                heading.trim_start()
            } else {
                body
            };
            at += body.len() - marker.len();
            let digits = marker
                .bytes()
                .take_while(|b| b.is_ascii_digit() || is_heading && *b == b'.')
                .count();
            let rest = &marker[digits..];
            let list = digits <= 3 && (rest.starts_with(". ") || rest.starts_with(") "));
            if digits > 0 && (list || is_heading && rest.starts_with([' ', ':', ')'])) {
                exempt.push((at, at + digits));
            }
            start += line.len();
        }
        exempt.sort_unstable();
        Self {
            text,
            bytes,
            exempt,
        }
    }

    fn after(&self, i: usize) -> &'a str {
        self.text.get(i..).unwrap_or("")
    }

    fn before(&self, i: usize) -> &'a str {
        self.text.get(..i).unwrap_or("")
    }

    fn is_digit(&self, i: usize) -> bool {
        self.bytes.get(i).is_some_and(u8::is_ascii_digit)
    }

    /// End of the spaces from `i`, at most two.
    fn skip_spaces(&self, i: usize) -> usize {
        self.after(i)
            .chars()
            .take(2)
            .take_while(|c| is_space(*c))
            .fold(i, |i, c| i + c.len_utf8())
    }

    /// `-`, `−` or `+` at `i`: the sign and the next position.
    fn sign_at(&self, i: usize) -> (i128, usize) {
        match self.after(i).chars().next() {
            Some(c @ ('-' | '−')) => (-1, i + c.len_utf8()),
            Some('+') => (1, i + 1),
            _ => (1, i),
        }
    }

    fn small_integer(&self, i: usize) -> Option<(i64, usize)> {
        let end = (i..self.bytes.len())
            .find(|j| !self.is_digit(*j))
            .unwrap_or(self.bytes.len());
        if end == i || end - i > 5 {
            return None;
        }
        Some((self.text[i..end].parse().ok()?, end))
    }

    /// `e-7`, `× 10^-7`, `×10⁻⁷`.
    fn exponent_at(&self, i: usize) -> Option<(i32, usize)> {
        if matches!(self.bytes.get(i), Some(b'e' | b'E')) {
            let (sign, at) = self.sign_at(i + 1);
            let (value, end) = self.small_integer(at)?;
            let attached = self.after(end).starts_with(|c: char| c.is_alphanumeric());
            return (!attached).then_some((sign as i32 * value as i32, end));
        }
        let at = self.skip_spaces(i);
        let times = ["×", "x", "*", "·", "⋅"];
        let sign = times.iter().find(|s| self.after(at).starts_with(**s))?;
        let at = self.skip_spaces(at + sign.len());
        let power = self.after(at).strip_prefix("10")?;
        let at = at + 2;
        if let Some(rest) = power.strip_prefix('^') {
            let brace = rest.starts_with(['{', '(']);
            let (sign, at) = self.sign_at(at + 1 + usize::from(brace));
            let (value, end) = self.small_integer(at)?;
            return Some((sign as i32 * value as i32, end + usize::from(brace)));
        }
        let (mut value, mut negative, mut end, mut digits) = (0i32, false, at, 0);
        for c in power.chars() {
            let digit = "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().position(|d| d == c);
            match digit {
                Some(digit) if digits < 5 => {
                    value = value * 10 + digit as i32;
                    digits += 1;
                }
                None if digits == 0 && matches!(c, '⁻' | '⁺') => negative = c == '⁻',
                _ => break,
            }
            end += c.len_utf8();
        }
        (digits > 0).then_some((if negative { -value } else { value }, end))
    }

    fn suffix(&self, i: usize) -> Suffix {
        let mut suffix = Suffix {
            end: i,
            unit: NumberUnit::Plain,
            scale: 0,
            multiple: false,
            ambiguous: false,
        };
        let spaced = self.skip_spaces(i);
        let attached = self.after(i);
        if let Some((word, scale)) = SCALES.iter().find(|(word, _)| {
            let case = attached.starts_with(word) || self.after(spaced).starts_with(word);
            let at = if word.len() == 1 || attached.starts_with(word) {
                attached
            } else {
                self.after(spaced)
            };
            case && starts_with_word(at, word)
        }) {
            let from = if starts_with_word(attached, word) {
                i
            } else {
                spaced
            };
            suffix.scale = *scale;
            suffix.end = from + word.len();
        } else if self.after(spaced).starts_with('m') && starts_with_word(self.after(spaced), "m") {
            // Million, metre or minute.
            suffix.ambiguous = true;
            suffix.end = spaced + 1;
            return suffix;
        }
        let at = self.skip_spaces(suffix.end);
        let rest = self.after(at);
        if rest.starts_with('%') {
            suffix.unit = NumberUnit::Percent;
            suffix.end = at + 1;
            return suffix;
        }
        for (word, unit, scale) in [
            ("percentage points", NumberUnit::PercentPoint, 0),
            ("percentage point", NumberUnit::PercentPoint, 0),
            ("percent", NumberUnit::Percent, 0),
            ("per cent", NumberUnit::Percent, 0),
            ("pp", NumberUnit::PercentPoint, 0),
            ("bps", NumberUnit::PercentPoint, -2),
            ("bp", NumberUnit::PercentPoint, -2),
            ("basis points", NumberUnit::PercentPoint, -2),
            ("basis point", NumberUnit::PercentPoint, -2),
        ] {
            if starts_with_word(rest, word) {
                suffix.unit = unit;
                suffix.scale += scale;
                suffix.end = at + word.len();
                return suffix;
            }
        }
        let currency = CODES
            .iter()
            .find(|code| rest.starts_with(**code) && starts_with_word(rest, code))
            .map(|code| (*code, *code))
            .or_else(|| {
                CURRENCY_WORDS
                    .iter()
                    .copied()
                    .find(|(word, _)| starts_with_word(rest, word))
            });
        if let Some((word, code)) = currency {
            suffix.unit = NumberUnit::Currency {
                code: code.to_owned(),
            };
            suffix.end = at + word.len();
            return suffix;
        }
        if suffix.scale == 0 {
            let rest = self.after(i);
            let sign = ["×", "x"]
                .into_iter()
                .find(|s| rest.starts_with(s) && starts_with_word(rest, s));
            if let Some(sign) = sign {
                suffix.multiple = true;
                suffix.end = i + sign.len();
            }
        }
        suffix
    }

    /// An ISO date, with a time or without.
    fn iso_date(&self, i: usize) -> Option<(Form, usize)> {
        let field = |at: usize, length: usize, separator: Option<u8>| {
            let at = match separator {
                Some(byte) if self.bytes.get(at) == Some(&byte) => at + 1,
                Some(_) => return None,
                None => at,
            };
            let (value, end) = self.small_integer(at)?;
            (end - at == length).then_some((value, end))
        };
        let (year, end) = field(i, 4, None)?;
        let (month, end) = field(end, 2, Some(b'-'))?;
        let (day, mut end) = field(end, 2, Some(b'-'))?;
        let Some(mut from) = midnight(year, month, day) else {
            return Some((Form::Unparsed, end));
        };
        let mut width = DAY_MS;
        let separator = self
            .bytes
            .get(end)
            .copied()
            .filter(|b| matches!(b, b'T' | b' '));
        if let Some((hour, at)) = field(end, 2, separator).filter(|_| separator.is_some())
            && let Some((minute, at)) = field(at, 2, Some(b':'))
        {
            from += (hour * 60 + minute) * 60_000;
            (width, end) = (60_000, at);
            if let Some((second, at)) = field(end, 2, Some(b':')) {
                from += second * 1000;
                (width, end) = (1000, at);
            }
            end += usize::from(self.bytes.get(end) == Some(&b'Z'));
        }
        Some((
            Form::Date {
                from,
                until: from + width,
            },
            end,
        ))
    }

    fn month_at(&self, i: usize) -> Option<(i64, usize)> {
        let rest = self.after(i);
        let length = rest.bytes().take_while(u8::is_ascii_alphabetic).count();
        let word = rest[..length].to_ascii_lowercase();
        // The verb "may" and the word "march" are no months.
        if length < 3 || !rest.starts_with(|c: char| c.is_ascii_uppercase()) {
            return None;
        }
        let month = MONTHS.iter().position(|m| {
            *m == word || length == 3 && m.starts_with(&word) || word == "sept" && *m == "september"
        })?;
        let dot = usize::from(length < 5 && rest[length..].starts_with(". "));
        Some((month as i64 + 1, i + length + dot))
    }

    fn year_at(&self, i: usize) -> Option<(i64, usize)> {
        let comma = usize::from(self.bytes.get(i) == Some(&b','));
        let at = self.skip_spaces(i + comma);
        let (year, end) = self.small_integer(at)?;
        ((1900..2100).contains(&year) && at > i).then_some((year, end))
    }

    /// `5 January 2024`, `January 5, 2024` and `January 2024`.
    fn written_date(&self, i: usize) -> Option<(Form, usize)> {
        let day = |form: Option<i64>, end| {
            let form = form.map_or(Form::Unparsed, |from| Form::Date {
                from,
                until: from + DAY_MS,
            });
            Some((form, end))
        };
        if self.is_digit(i) {
            let (number, end) = self.small_integer(i)?;
            let (month, end) = self.month_at(self.skip_spaces(end))?;
            let (year, end) = self.year_at(end)?;
            return day(midnight(year, month, number), end);
        }
        let (month, end) = self.month_at(i)?;
        if let Some((year, end)) = self.year_at(end) {
            let from = midnight(year, month, 1)?;
            let until = midnight(year + month / 12, month % 12 + 1, 1)?;
            return Some((Form::Date { from, until }, end));
        }
        let (number, end) = self.small_integer(self.skip_spaces(end))?;
        match self.year_at(end) {
            Some((year, end)) => day(midnight(year, month, number), end),
            // Without a year it names no day.
            None if number <= 31 => Some((Form::Unparsed, end)),
            None => None,
        }
    }

    /// Digits, separators, fraction and exponent from the digit at `i`.
    fn body(&self, i: usize) -> (Option<Value>, usize) {
        let mut end = i;
        while self.is_digit(end)
            || matches!(self.bytes.get(end), Some(b'.' | b',')) && self.is_digit(end + 1)
        {
            end += 1;
        }
        let run = &self.text[i..end];
        let (whole, fraction) = run.split_once('.').unwrap_or((run, ""));
        let mut groups = whole.split(',');
        let first = groups.next().unwrap_or("").len();
        let grouped = whole.contains(',');
        let regular = !fraction.contains(['.', ','])
            && (!grouped || (1..=3).contains(&first) && groups.all(|g| g.len() == 3));
        let digits: String = whole
            .chars()
            .chain(fraction.chars())
            .filter(|c| *c != ',')
            .collect();
        let mantissa: Option<i128> = digits.parse().ok().filter(|_| regular);
        let mut exponent = -(fraction.len() as i32);
        if let Some((power, after)) = self.exponent_at(end) {
            exponent += power;
            end = after;
        }
        let value = mantissa
            .filter(|_| exponent.abs() <= MAX_EXPONENT)
            .map(|mantissa| Value { mantissa, exponent });
        (value, end)
    }

    fn clause(&self, i: usize, clauses: &[Span]) -> Span {
        let index = clauses.partition_point(|clause| clause.1 <= i);
        clauses.get(index).copied().unwrap_or((i, self.text.len()))
    }

    /// GR-11: ends at `.`, `;`, `:` or a newline outside a number, or before a conjunction.
    fn clauses(&self) -> Vec<Span> {
        let mut clauses = Vec::new();
        let mut start = 0;
        for (i, byte) in self.bytes.iter().enumerate() {
            let inside = matches!(byte, b'.' | b':')
                && i > 0
                && self.is_digit(i - 1)
                && self.is_digit(i + 1);
            let ends = matches!(byte, b'.' | b';' | b':' | b'\n' | b'|' | b'?' | b'!') && !inside
                || *byte == b','
                    && [" while", " whereas", " but", " and"]
                        .iter()
                        .any(|word| starts_with_word(self.after(i + 1), word));
            if ends {
                clauses.push((start, i + 1));
                start = i + 1;
            }
        }
        clauses.push((start, self.text.len()));
        clauses
    }

    /// A sign that ends at `i` and belongs to what follows, not to a range or a name.
    fn sign_before(&self, i: usize) -> Option<(usize, char)> {
        let before = self.before(i);
        let c = before.chars().next_back()?;
        let at = i - c.len_utf8();
        let free =
            !before[..at].ends_with(|c: char| c.is_alphanumeric() || matches!(c, ')' | '%' | '_'));
        (free && matches!(c, '-' | '−' | '+' | '–')).then_some((at, c))
    }

    /// The number whose first digit is at `i`, and where the scan goes on. `None` if the digits
    /// belong to a name.
    fn number(&self, i: usize, clauses: &[Span]) -> (Option<Number>, usize) {
        let mut start = i;
        let mut negative = false;
        let mut signed = false;
        let mut ambiguous = false;
        let mut unit = NumberUnit::Plain;
        if let Some((at, sign)) = self.sign_before(start) {
            (start, signed, negative) = (at, true, sign != '+');
            // A dash or a minus.
            ambiguous = sign == '–';
        }
        let open = self.before(start).ends_with('(');
        let before = self.before(start - usize::from(open));
        let trimmed = before.trim_end_matches(is_space);
        let symbol = SYMBOLS.iter().find(|(symbol, _)| trimmed.ends_with(symbol));
        let mut accounting = false;
        if let Some((symbol, code)) = symbol {
            // `$(1,234)`.
            accounting = open;
            start = trimmed.len() - symbol.len();
            unit = NumberUnit::Currency {
                code: (*code).to_owned(),
            };
            // `C$` and `A$` are other dollars.
            ambiguous |= self.before(start).ends_with(char::is_alphabetic);
            if !signed && let Some((at, sign)) = self.sign_before(start) {
                (start, signed, negative) = (at, true, sign != '+');
                ambiguous |= sign == '–';
            }
        } else if !open
            && let Some(code) = CODES
                .iter()
                .find(|code| trimmed.ends_with(**code) && ends_with_word(trimmed, code))
        {
            start = trimmed.len() - code.len();
            unit = NumberUnit::Currency {
                code: (*code).to_owned(),
            };
        }
        if unit == NumberUnit::Plain {
            let before = self.before(i);
            // Names: `x1`, `Q3`, `F-0001`, `COVID-19`, and "section 5".
            let dashed = before.strip_suffix('-').unwrap_or(before);
            let name = if dashed.len() < before.len() {
                dashed.ends_with(|c: char| c.is_ascii_uppercase())
            } else {
                before.ends_with(|c: char| c.is_alphabetic() || c == '_')
            };
            let section = ends_with_word(before.trim_end_matches(is_space), "section")
                || before.trim_end_matches(is_space).ends_with('§');
            if name || section {
                let end = self
                    .after(i)
                    .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))
                    .map_or(self.text.len(), |length| i + length);
                return (None, end);
            }
            if let Some((form, end)) = self.iso_date(i).or_else(|| self.written_date(i)) {
                return (
                    Some(self.simple((i, end), form, NumberUnit::Date, clauses)),
                    end,
                );
            }
        }
        let (value, body_end) = self.body(i);
        let suffix = self.suffix(body_end);
        let mut end = suffix.end;
        if suffix.unit != NumberUnit::Plain {
            if unit == NumberUnit::Plain {
                unit = suffix.unit;
            } else if unit != suffix.unit {
                ambiguous = true;
            }
        }
        // A numeric table cell in parentheses is negative.
        let cell = |from: usize, until: usize| {
            self.before(from).trim_end_matches(is_space).ends_with('|')
                && self
                    .after(until)
                    .trim_start_matches(is_space)
                    .starts_with('|')
        };
        let wrapped = self.before(start).ends_with('(') && self.after(end).starts_with(')');
        if wrapped && cell(start - 1, end + 1) {
            accounting = true;
            start -= 1;
        }
        if accounting {
            if self.after(end).starts_with(')') {
                end += 1;
            } else {
                ambiguous = true;
            }
        }
        let form = match value {
            Some(value) if !ambiguous && !suffix.ambiguous => Form::Value(Value {
                mantissa: if negative || accounting {
                    -value.mantissa
                } else {
                    value.mantissa
                },
                exponent: value.exponent + suffix.scale,
            }),
            _ => Form::Unparsed,
        };
        let mut number = self.simple((start, end), form, unit, clauses);
        number.multiple = suffix.multiple;
        number.scale = suffix.scale;
        let digits = self.text[i..body_end]
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b',');
        number.count = digits
            && !signed
            && !accounting
            && suffix.scale == 0
            && !suffix.multiple
            && number.unit == NumberUnit::Plain;
        if number.count
            && body_end - i == 4
            && let Form::Value(value) = form
            && let Ok(year) = i64::try_from(value.mantissa)
            && (1900..2100).contains(&year)
        {
            number.year = midnight(year, 1, 1).zip(midnight(year + 1, 1, 1));
        }
        (Some(number), end)
    }

    fn simple(&self, span: Span, form: Form, unit: NumberUnit, clauses: &[Span]) -> Number {
        Number {
            span,
            clause: self.clause(span.0, clauses),
            form,
            unit,
            bound: None,
            direction: None,
            multiple: false,
            year: None,
            scale: 0,
            count: false,
        }
    }

    /// Number words, multiples and names of non-finite values at the word starting at `i`.
    fn word(&self, i: usize, end: usize, clauses: &[Span]) -> Option<Number> {
        let rest = self.after(i);
        let word = &self.text[i..end];
        let before = self.before(i).trim_end_matches(is_space);
        if ["nan", "inf", "infinity"]
            .iter()
            .any(|name| word.eq_ignore_ascii_case(name))
        {
            return Some(self.simple((i, end), Form::Unparsed, NumberUnit::Plain, clauses));
        }
        if let Some((form, end)) = self.written_date(i) {
            return Some(self.simple((i, end), form, NumberUnit::Date, clauses));
        }
        if let Some((phrase, thousandths, direction)) = MULTIPLES
            .iter()
            .find(|(phrase, _, _)| starts_with_word(rest, phrase))
        {
            // "the first half of the year"
            let period = ["first", "second", "last", "latter"]
                .iter()
                .any(|word| ends_with_word(before, word));
            if !period {
                // Half a unit of the first decimal, whatever the fraction.
                let value = Value {
                    mantissa: thousandths / 100 + i128::from(thousandths % 100 >= 50),
                    exponent: -1,
                };
                let mut number = self.simple(
                    (i, i + phrase.len()),
                    Form::Value(value),
                    NumberUnit::Plain,
                    clauses,
                );
                number.multiple = true;
                number.direction = *direction;
                return Some(number);
            }
        }
        if VAGUE.iter().any(|w| word.eq_ignore_ascii_case(w)) {
            return Some(self.simple((i, end), Form::Unparsed, NumberUnit::Plain, clauses));
        }
        let (value, last) = self.written(i, end, before)?;
        // "two-sided test", "no one", "this one", "one another".
        let compound = ["-sided", "-tailed", "-stage", "-sample", "-way"]
            .iter()
            .any(|tail| starts_with_word(self.after(last), tail));
        let pronoun = value
            == (Value {
                mantissa: 1,
                exponent: 0,
            })
            && last == end
            && (["no", "any", "this", "that", "each", "every", "which"]
                .iter()
                .any(|word| ends_with_word(before, word))
                || starts_with_word(self.after(end), " another"));
        // "non-zero effect", "a zero-inflated count", "a zero-sum game".
        let zero = value.mantissa == 0
            && (ends_with_word(self.before(i), "non-")
                || ["-inflated", "-sum"]
                    .iter()
                    .any(|tail| starts_with_word(self.after(last), tail)));
        if compound || pronoun || zero {
            return None;
        }
        let suffix = self.suffix(last);
        let form = if suffix.ambiguous {
            Form::Unparsed
        } else {
            Form::Value(Value {
                exponent: value.exponent + suffix.scale,
                ..value
            })
        };
        let mut number = self.simple((i, suffix.end), form, suffix.unit, clauses);
        number.scale = suffix.scale;
        number.count = suffix.end == last && value.exponent == 0;
        Some(number)
    }

    /// End of the word that starts at `i`.
    fn word_end(&self, i: usize) -> usize {
        self.after(i)
            .find(|c: char| !(c.is_alphabetic() || c == '_'))
            .map_or(self.text.len(), |length| i + length)
    }

    /// `0` to `99` at `i`: `zero`, `seven`, `forty`, `thirty-five`.
    fn below_hundred(&self, i: usize) -> Option<(i128, usize)> {
        let end = self.word_end(i);
        let word = self.text.get(i..end)?;
        let position = |list: &[&str], word: &str| {
            list.iter()
                .position(|w| word.eq_ignore_ascii_case(w))
                .map(|p| p as i128)
        };
        if word.eq_ignore_ascii_case("zero") {
            return Some((0, end));
        }
        if let Some(unit) = position(&WORDS, word) {
            return Some((unit + 1, end));
        }
        let tens = 20 + 10 * position(&TENS, word)?;
        if self.after(end).starts_with('-') {
            let unit_end = self.word_end(end + 1);
            let unit = self.text.get(end + 1..unit_end).unwrap_or_default();
            if let Some(unit) = position(&WORDS[..9], unit) {
                return Some((tens + unit + 1, unit_end));
            }
        }
        Some((tens, end))
    }

    /// A number written in words at `i`, whose first word ends at `end`, and where it ends:
    /// `forty`, `thirty-five`, `two dozen`, `five hundred and twenty`, `a hundred` (P2-M6). A
    /// round hundred keeps the precision it was written with, like `five thousand`.
    fn written(&self, i: usize, end: usize, before: &str) -> Option<(Value, usize)> {
        let word = &self.text[i..end];
        let Some((first, mut last)) = self.below_hundred(i) else {
            if !ends_with_word(before, "a") {
                return None;
            }
            let (_, mantissa, exponent) = ALONE.iter().find(|w| word.eq_ignore_ascii_case(w.0))?;
            return Some((
                Value {
                    mantissa: *mantissa,
                    exponent: *exponent,
                },
                end,
            ));
        };
        let mut value = Value {
            mantissa: first,
            exponent: 0,
        };
        if self.after(last).starts_with(' ') {
            let next = last + 1;
            let next_end = self.word_end(next);
            let following = self.text.get(next..next_end).unwrap_or_default();
            if following.eq_ignore_ascii_case("dozen") {
                value.mantissa = first * 12;
                last = next_end;
            } else if following.eq_ignore_ascii_case("hundred") && first < 100 {
                value.exponent = 2;
                last = next_end;
                let rest = self.after(last);
                let gap = if rest.starts_with(" and ") {
                    " and ".len()
                } else {
                    usize::from(rest.starts_with(' '))
                };
                if gap > 0
                    && let Some((low, low_end)) = self.below_hundred(last + gap)
                {
                    value = Value {
                        mantissa: first * 100 + low,
                        exponent: 0,
                    };
                    last = low_end;
                }
            }
        }
        Some((value, last))
    }

    fn scan(&self) -> Vec<Number> {
        let clauses = self.clauses();
        let mut numbers: Vec<Number> = Vec::new();
        let mut exempt = self.exempt.iter().peekable();
        let mut i = 0;
        while i < self.bytes.len() {
            while exempt.next_if(|span| span.1 <= i).is_some() {}
            if let Some(span) = exempt.peek()
                && span.0 <= i
            {
                i = span.1;
                continue;
            }
            let Some(c) = self.after(i).chars().next() else {
                break;
            };
            let next = i + c.len_utf8();
            if c.is_ascii_digit() {
                let (number, end) = self.number(i, &clauses);
                // ".5" has no digit before the point.
                let bare = self.before(i).ends_with('.')
                    && !self
                        .before(i.saturating_sub(1))
                        .ends_with(|c: char| c.is_alphanumeric());
                numbers.extend(number.map(|number| Number {
                    form: if bare { Form::Unparsed } else { number.form },
                    ..number
                }));
                i = end.max(next);
            } else if c.is_alphabetic() || c == '_' {
                let end = self
                    .after(i)
                    .find(|c: char| !(c.is_alphabetic() || c == '_'))
                    .map_or(self.text.len(), |length| i + length);
                if let Some(number) = self.word(i, end, &clauses) {
                    i = number.span.1;
                    numbers.push(number);
                } else {
                    i = end;
                }
            } else {
                // Other scripts' digits, `½` and `∞`. `R²` is a name.
                let attached = self.before(i).ends_with(char::is_alphanumeric);
                if c == '∞' || c.is_numeric() && !attached {
                    let form = Form::Unparsed;
                    numbers.push(self.simple((i, next), form, NumberUnit::Plain, &clauses));
                }
                i = next;
            }
        }
        numbers
    }

    /// Joins `9 of 23`, and lets the ends of a range share their unit.
    fn join(&self, numbers: Vec<Number>) -> Vec<Number> {
        let mut joined: Vec<Number> = Vec::with_capacity(numbers.len());
        for mut number in numbers {
            let Some(last) = joined.last_mut() else {
                joined.push(number);
                continue;
            };
            let between = &self.text[last.span.1..number.span.0];
            let slash = between.trim_matches(is_space) == "/";
            if slash && matches!(last.form, Form::Pair(..)) {
                // `1/2/2024`.
                last.form = Form::Unparsed;
                last.span.1 = number.span.1;
                continue;
            }
            let of = [" of ", " out of ", " of the ", " out of the "].contains(&between);
            if (slash || of)
                && last.count
                && number.count
                && let (Form::Value(a), Form::Value(b)) = (last.form, number.form)
            {
                last.form = Form::Pair(a, b);
                last.span.1 = number.span.1;
                last.count = false;
                last.year = None;
                continue;
            }
            let dash = matches!(between.trim_matches(is_space), "-" | "–" | "—");
            let and = between == " and "
                && ends_with_word(
                    self.before(last.span.0).trim_end_matches(is_space),
                    "between",
                );
            if dash || and || between == " to " {
                if last.unit == NumberUnit::Plain && number.unit != NumberUnit::Date {
                    last.unit = number.unit.clone();
                    last.count &= number.unit == NumberUnit::Plain;
                }
                if number.unit == NumberUnit::Plain
                    && matches!(last.unit, NumberUnit::Currency { .. })
                {
                    number.unit = last.unit.clone();
                }
                // "$1-2 million". In "from 900 to 1.2 million" the first number is complete.
                if (dash || and)
                    && last.scale == 0
                    && number.scale != 0
                    && let Form::Value(value) = &mut last.form
                {
                    value.exponent += number.scale;
                    last.scale = number.scale;
                }
            }
            joined.push(number);
        }
        joined
    }

    /// Words that change the meaning: `p =`, `at least`, `fell`.
    fn context(&self, number: &mut Number) {
        let clause = &self.text[number.clause.0.min(number.span.0)..number.span.0];
        let mut before = clause.trim_end_matches(is_space);
        for (phrase, bound) in BOUNDS {
            let symbol = !phrase.starts_with(|c: char| c.is_ascii_alphabetic());
            if symbol && before.ends_with(phrase) || !symbol && ends_with_word(before, phrase) {
                number.bound = Some(bound);
                before = before[..before.len() - phrase.len()].trim_end_matches(is_space);
                break;
            }
        }
        let rest = self.after(number.span.1);
        if number.bound.is_none() {
            let after = |phrases: &[&str]| phrases.iter().any(|p| starts_with_word(rest, p));
            if rest.starts_with('+') || after(&[" or more", " or higher"]) {
                number.bound = Some(Bound::Above { strict: false });
            } else if after(&[" or less", " or fewer", " or lower"]) {
                number.bound = Some(Bound::Below { strict: false });
            }
        }
        if number.unit == NumberUnit::Plain && !number.multiple {
            let mut name = before;
            loop {
                let shorter = name.trim_end_matches(|c: char| is_space(c) || "=:~≈(".contains(c));
                let shorter = ["of", "is", "was", "values", "value"]
                    .iter()
                    .find(|word| ends_with_word(shorter, word))
                    .map_or(shorter, |word| {
                        shorter[..shorter.len() - word.len()].trim_end_matches('-')
                    });
                if shorter.len() == name.len() {
                    break;
                }
                name = shorter;
            }
            // A name directly before the number, not "group p 5".
            if name.len() < before.len() || number.bound.is_some() {
                let p = ["p", "q", "p_adj", "p_adjusted", "pvalue", "p_value"];
                if p.iter().any(|word| ends_with_word(name, word)) {
                    number.unit = NumberUnit::PValue;
                }
            }
        }
        if number.direction.is_some() || number.unit == NumberUnit::PValue {
            return;
        }
        let verb = |word: &str| {
            let word = word.to_lowercase();
            if UP.contains(&word.as_str()) {
                Some(true)
            } else if DOWN.contains(&word.as_str()) {
                Some(false)
            } else {
                None
            }
        };
        let words = before
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|word| !word.is_empty());
        number.direction = words
            .rev()
            .find(|word| !FILLERS.contains(&word.to_lowercase().as_str()))
            .and_then(verb);
        if number.direction.is_none() {
            let after = rest.trim_start_matches(|c: char| is_space(c) || c == '-');
            let length = after
                .find(|c: char| !c.is_alphabetic())
                .unwrap_or(after.len());
            // "3 more regions" counts, "5% more" compares.
            if number.unit != NumberUnit::Plain || number.multiple {
                number.direction = verb(&after[..length]);
            }
        }
    }
}

/// Every number of `text`, in order.
///
/// `names` are the tables and columns of the visible schema.
pub(super) fn numbers(text: &str, names: &[String]) -> Vec<Number> {
    let lexer = Lexer::new(text, names);
    let mut numbers = lexer.join(lexer.scan());
    for number in &mut numbers {
        lexer.context(number);
    }
    numbers
}
