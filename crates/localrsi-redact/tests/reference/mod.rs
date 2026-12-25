//! A naive recursive JSON parser and printer, and the rules of `04` §6.6 on top of them, written
//! without looking at the crate's own.
#![allow(dead_code)]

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

/// The words of a name: split at `_`, `-`, `.`, spaces, digits and small-to-capital changes.
fn words(name: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    let mut previous = ' ';
    for c in name.chars() {
        if !c.is_ascii_alphabetic() || c.is_ascii_uppercase() && previous.is_ascii_lowercase() {
            words.push(String::new());
        }
        if c.is_ascii_alphabetic() {
            words.last_mut().unwrap().push(c.to_ascii_lowercase());
        }
        previous = c;
    }
    words.retain(|word| !word.is_empty());
    words
}

/// `04` §6.4, "Secret names", for names made of whole words.
pub fn class_of(name: &str) -> Option<&'static str> {
    for (word, class) in [("authorization", "auth"), ("cookie", "cookie")] {
        if name.to_lowercase().ends_with(word) {
            return Some(class);
        }
    }
    let words = words(name);
    if ["count", "name", "type", "id", "path", "env"].contains(&words.last()?.as_str()) {
        return None;
    }
    let single = [
        "password",
        "passwords",
        "passphrase",
        "passwd",
        "pwd",
        "secret",
        "token",
        "credentials",
    ];
    let before_key = [
        "api",
        "private",
        "access",
        "signing",
        "account",
        "encryption",
    ];
    let secret = words.iter().any(|word| single.contains(&word.as_str()))
        || words.windows(2).any(|pair| {
            before_key.contains(&pair[0].as_str()) && ["key", "keys"].contains(&pair[1].as_str())
        })
        || words
            .windows(2)
            .any(|pair| pair[1] == "pass" && !["forward", "max"].contains(&pair[0].as_str()));
    secret.then_some("kv")
}

/// What `redact_json` must make of a document whose strings hold no secret by themselves.
pub fn redact(value: &Value, class: Option<&'static str>) -> Value {
    let marker = |class| Value::Text(format!("[REDACTED:{class}]"));
    match value {
        Value::Raw(raw) => match class {
            Some(class) if is_number(raw) => marker(class),
            _ => value.clone(),
        },
        Value::Text(text) => match class {
            Some(class) if !["", "null", "true", "false", "none"].contains(&text.as_str()) => {
                marker(class)
            }
            _ => value.clone(),
        },
        Value::Array(items) => {
            // `["Authorization", "Bearer x"]`
            let second = match items.as_slice() {
                [Value::Text(name), Value::Text(_)] => {
                    class_of(name).filter(|class| *class != "kv" || name.contains('-'))
                }
                _ => None,
            };
            let item = |(i, item)| redact(item, class.or(second.filter(|_| i == 1)));
            Value::Array(items.iter().enumerate().map(item).collect())
        }
        Value::Object(members) => {
            let named = members.iter().find_map(|(key, value)| match value {
                Value::Text(name) if ["name", "key"].contains(&key.to_lowercase().as_str()) => {
                    class_of(name)
                }
                _ => None,
            });
            let member = |(key, value): &(String, Value)| {
                let named = named.filter(|_| key.eq_ignore_ascii_case("value"));
                let class = class.or(class_of(key)).or(named);
                (key.clone(), redact(value, class))
            };
            Value::Object(members.iter().map(member).collect())
        }
    }
}
