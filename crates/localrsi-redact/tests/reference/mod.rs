//! A naive recursive JSON parser and printer, written without looking at the crate's own.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A number or a constant, as written.
    Raw(String),
    Text(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Raw(raw) => f.write_str(raw),
            Self::Text(text) => f.write_str(&quote(text)),
            Self::Array(items) => {
                let items: Vec<_> = items.iter().map(Value::to_string).collect();
                write!(f, "[{}]", items.join(" , "))
            }
            Self::Object(members) => {
                let members: Vec<_> = members
                    .iter()
                    .map(|(key, value)| format!("{}: {value}", quote(key)))
                    .collect();
                write!(f, "{{{}}}", members.join(",\n"))
            }
        }
    }
}

type Input<'a> = std::iter::Peekable<std::str::Chars<'a>>;

pub fn parse(text: &str) -> Option<Value> {
    let mut input = text.chars().peekable();
    let result = value(&mut input)?;
    space(&mut input);
    input.next().is_none().then_some(result)
}

fn space(input: &mut Input) {
    while input.next_if(|c| " \t\r\n".contains(*c)).is_some() {}
}

fn list<T>(input: &mut Input, close: char, item: fn(&mut Input) -> Option<T>) -> Option<Vec<T>> {
    input.next();
    let mut items = vec![];
    space(input);
    if input.next_if_eq(&close).is_some() {
        return Some(items);
    }
    loop {
        items.push(item(input)?);
        space(input);
        match input.next()? {
            ',' => {}
            c if c == close => return Some(items),
            _ => return None,
        }
    }
}

fn member(input: &mut Input) -> Option<(String, Value)> {
    space(input);
    let key = string(input)?;
    space(input);
    input.next_if_eq(&':')?;
    Some((key, value(input)?))
}

fn value(input: &mut Input) -> Option<Value> {
    space(input);
    match input.peek()? {
        '[' => list(input, ']', value).map(Value::Array),
        '{' => list(input, '}', member).map(Value::Object),
        '"' => string(input).map(Value::Text),
        _ => {
            let mut raw = String::new();
            while let Some(c) = input.next_if(|c| c.is_ascii_alphanumeric() || "+-.".contains(*c)) {
                raw.push(c);
            }
            (["null", "true", "false"].contains(&raw.as_str()) || is_number(&raw))
                .then_some(Value::Raw(raw))
        }
    }
}

fn is_number(raw: &str) -> bool {
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let raw = raw.strip_prefix('-').unwrap_or(raw);
    let (mantissa, exponent) = match raw.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, Some(exponent)),
        None => (raw, None),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (mantissa, None),
    };
    digits(whole)
        && (whole == "0" || !whole.starts_with('0'))
        && fraction.is_none_or(digits)
        && exponent.is_none_or(|text| digits(text.strip_prefix(['+', '-']).unwrap_or(text)))
}

fn string(input: &mut Input) -> Option<String> {
    input.next_if_eq(&'"')?;
    let mut units: Vec<u16> = vec![];
    loop {
        let c = match input.next()? {
            '"' => return Some(String::from_utf16_lossy(&units)),
            '\\' => match input.next()? {
                'u' => {
                    let hex: String = input.by_ref().take(4).collect();
                    let valid = hex.len() == 4 && hex.bytes().all(|b| b.is_ascii_hexdigit());
                    units.push(u16::from_str_radix(&hex, 16).ok().filter(|_| valid)?);
                    continue;
                }
                'b' => '\u{8}',
                'f' => '\u{c}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                c @ ('"' | '\\' | '/') => c,
                _ => return None,
            },
            c if (c as u32) < 0x20 => return None,
            c => c,
        };
        units.extend(c.encode_utf16(&mut [0; 2]).iter());
    }
}
