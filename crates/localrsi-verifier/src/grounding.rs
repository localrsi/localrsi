//! Numeric grounding (`05` section 8): every number in a text must come from a receipt.
//!
//! [`lexer`] finds the numbers, this module matches them. All comparisons are exact: a receipt
//! value is its shortest decimal, which is what the receipt prints.
//!
//! Choices the specification leaves open:
//! - `9 of 23` is one citation, and its `parsed` value is the numerator.
//! - A plain number does not match a currency receipt. The currency has to be written.
//! - A table cell is a clause of its own, because columns are different quantities.

mod lexer;

use std::collections::BTreeSet;

use localrsi_types::{
    error::VerifyError,
    id::{ContentHash, HypothesisId},
    num::ExactDecimal,
    schema,
    verify::{GroundedValue, GroundingReport, NumberUnit, NumericCitation},
};

use crate::exact::Big;
use lexer::{Bound, Form, Number, Span, Value};

/// A receipt value as `mantissa * 10^exponent`.
fn exact(value: &GroundedValue) -> Result<ExactDecimal, VerifyError> {
    Ok(format!("{:e}", value.value.get()).parse()?)
}

/// `n / d`, with `d > 0`.
#[derive(Debug, Clone)]
struct Ratio {
    n: Big,
    d: Big,
}

impl Ratio {
    /// `a * 10^shift`.
    fn new(a: ExactDecimal, shift: i32) -> Self {
        let power = i32::from(a.exponent()) + shift;
        let scale = Big::power_of_ten(power.unsigned_abs());
        let n = Big::from(a.mantissa());
        if power >= 0 {
            Self {
                n: n.times(&scale),
                d: Big::from(1),
            }
        } else {
            Self { n, d: scale }
        }
    }

    fn minus(&self, other: &Self) -> Self {
        Self {
            n: self.n.times(&other.d).minus(&other.n.times(&self.d)),
            d: self.d.times(&other.d),
        }
    }

    fn over(&self, other: &Self) -> Option<Self> {
        let (n, d) = (self.n.times(&other.d), self.d.times(&other.n));
        match d.cmp(&Big::default()) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(Self { n, d }),
            std::cmp::Ordering::Less => Some(Self {
                n: n.negated(),
                d: d.negated(),
            }),
        }
    }

    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.n.times(&other.d).cmp(&other.n.times(&self.d))
    }

    fn absolute(&self) -> Self {
        Self {
            n: self.n.absolute(),
            d: self.d.clone(),
        }
    }

    fn sign(&self) -> std::cmp::Ordering {
        self.n.cmp(&Big::default())
    }
}

/// GR-02: `u` lies in the closed interval of half a unit of the last printed digit.
fn rounds_to(printed: Value, u: &Ratio) -> bool {
    let end = |half: i128| {
        let doubled = printed.mantissa.checked_mul(2)?.checked_add(half)?;
        let mut end = Ratio::new(ExactDecimal::new(doubled, 0), printed.exponent);
        end.d = end.d.times(&Big::from(2));
        Some(end)
    };
    end(-1)
        .zip(end(1))
        .is_some_and(|(low, high)| u.compare(&low).is_ge() && u.compare(&high).is_le())
}

/// GR-08. The receipt satisfies the bound and is within a factor of ten of it, or the bound is a
/// conventional level of a p-value.
fn satisfies(bound: Bound, printed: Value, u: &Ratio, p_value: bool) -> bool {
    let limit = |shift: i32| {
        Ratio::new(
            ExactDecimal::new(printed.mantissa, 0),
            printed.exponent + shift,
        )
    };
    let order = u.compare(&limit(0));
    let conventional = p_value
        && [(5, -2), (1, -2), (1, -3)].iter().any(|(m, e)| {
            let level = Ratio::new(ExactDecimal::new(*m, 0), *e);
            level.compare(&limit(0)).is_eq()
        });
    match bound {
        Bound::Below { strict } => {
            (order.is_lt() || (order.is_eq() && !strict))
                && (conventional || u.compare(&limit(-1)).is_ge())
        }
        Bound::Above { strict } => {
            (order.is_gt() || (order.is_eq() && !strict)) && u.compare(&limit(1)).is_le()
        }
    }
}

/// GR-03: the power of ten that brings a receipt of `receipt` to the unit `cited`.
fn conversion(cited: &NumberUnit, receipt: &NumberUnit) -> Option<i32> {
    use NumberUnit as U;
    match (cited, receipt) {
        (U::Percent, U::Plain) => Some(2),
        (U::Plain, U::PValue) => Some(0),
        (a, b) if a == b => Some(0),
        _ => None,
    }
}

/// Words that a label shares with every other label.
const GENERIC: [&str; 12] = [
    "n", "num", "number", "count", "total", "of", "the", "a", "in", "and", "value", "rate",
];

fn singular(word: &str) -> String {
    let word = word.to_lowercase();
    if let Some(stem) = word.strip_suffix("ies").filter(|s| s.len() > 1) {
        return format!("{stem}y");
    }
    match word.strip_suffix('s') {
        Some(stem) if stem.len() > 1 && !stem.ends_with('s') => stem.to_owned(),
        _ => word,
    }
}

fn tokens(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(singular)
        .filter(|word| !GENERIC.contains(&word.as_str()))
        .collect()
}

struct Matcher<'a> {
    text: &'a str,
    /// GR-04: receipts of this finding and of the run.
    values: Vec<(&'a GroundedValue, ExactDecimal)>,
}

impl Matcher<'_> {
    /// GR-05.
    fn shares_label(&self, clause: Span, label: &str) -> bool {
        let words = tokens(&self.text[clause.0..clause.1]);
        tokens(label).iter().any(|token| words.contains(token))
    }

    /// GR-11 rule 1: both halves come from one count.
    fn pair(&self, a: Value, b: Value) -> Vec<ContentHash> {
        let equal = |value: Value, u: ExactDecimal| {
            let printed = ExactDecimal::new(value.mantissa, 0);
            Ratio::new(printed, value.exponent)
                .compare(&Ratio::new(u, 0))
                .is_eq()
        };
        for (numerator, value) in &self.values {
            let Some(label) = &numerator.denominator else {
                continue;
            };
            if !equal(a, *value) {
                continue;
            }
            for (denominator, value) in &self.values {
                let same =
                    denominator.finding.is_none() || denominator.finding == numerator.finding;
                if denominator.label == *label && same && equal(b, *value) {
                    return distinct([numerator.receipt, denominator.receipt]);
                }
            }
        }
        Vec::new()
    }

    fn plain(&self, number: &Number, printed: Value) -> Vec<ContentHash> {
        // A p-value may not print as zero.
        let zero = printed.mantissa == 0;
        if number.unit == NumberUnit::PValue && zero {
            return Vec::new();
        }
        // GR-06: the sign belongs to the verb.
        let signed = match number.direction {
            Some(up) if printed.mantissa < 0 && up => return Vec::new(),
            Some(false) if !number.multiple => Value {
                mantissa: -printed.mantissa.abs(),
                ..printed
            },
            _ => printed,
        };
        let small = number.unit == NumberUnit::Plain
            && !number.multiple
            && printed.exponent == 0
            && printed.mantissa.abs() < 10;
        let one = Ratio::new(ExactDecimal::new(1, 0), 0);
        let direct = self.values.iter().filter(|(receipt, value)| {
            let Some(shift) = conversion(&number.unit, &receipt.unit) else {
                return false;
            };
            let p_value = receipt.unit == NumberUnit::PValue;
            if zero && p_value || small && !self.shares_label(number.clause, &receipt.label) {
                return false;
            }
            let u = Ratio::new(*value, shift);
            // "3.2x higher" needs a ratio above 1.
            let sided = match number.direction {
                Some(up) if number.multiple => {
                    let order = u.compare(&one);
                    if up { order.is_ge() } else { order.is_le() }
                }
                _ => true,
            };
            sided
                && match (number.bound, number.direction) {
                    // P2-L4: in "fell more than 5%" the verb gives the sign and the bound the
                    // size, so the receipt must have that sign and its size satisfy the bound.
                    (Some(bound), Some(up)) if !number.multiple => {
                        let size = Value {
                            mantissa: printed.mantissa.abs(),
                            ..printed
                        };
                        let sign = u.sign();
                        (if up { sign.is_gt() } else { sign.is_lt() })
                            && satisfies(bound, size, &u.absolute(), p_value)
                    }
                    (Some(bound), _) => satisfies(bound, signed, &u, p_value),
                    (None, _) => rounds_to(signed, &u),
                }
        });
        let found = distinct(direct.map(|(receipt, _)| receipt.receipt));
        if found.is_empty() && number.bound.is_none() {
            self.derived(number, signed)
        } else {
            found
        }
    }

    /// GR-07. Only where the text says that it compares two values, and with two significant
    /// digits: among many receipts some difference is close to every short number.
    fn derived(&self, number: &Number, printed: Value) -> Vec<ContentHash> {
        use NumberUnit as U;
        let change = number.direction.is_some();
        let points = number.unit == U::PercentPoint;
        if !(number.multiple || (change || points) && printed.mantissa.abs() >= 10) {
            return Vec::new();
        }
        for (a, x) in &self.values {
            for (b, y) in &self.values {
                if a.unit != b.unit || a.finding != b.finding || a.label == b.label {
                    continue;
                }
                let (x, y) = (Ratio::new(*x, 0), Ratio::new(*y, 0));
                let share = a.unit == U::Plain;
                let result = match (&number.unit, &a.unit) {
                    (_, U::Date | U::PValue) => None,
                    _ if number.multiple => x.over(&y),
                    (U::PercentPoint, U::Plain | U::Percent) => {
                        let mut difference = x.minus(&y);
                        if share {
                            difference.n = difference.n.times(&Big::from(100));
                        }
                        Some(difference)
                    }
                    (U::Percent, _) => x.minus(&y).over(&y).map(|mut r| {
                        r.n = r.n.times(&Big::from(100));
                        r
                    }),
                    (cited, unit) if cited == unit => Some(x.minus(&y)),
                    _ => None,
                };
                if result.is_some_and(|u| rounds_to(printed, &u)) {
                    return distinct([a.receipt, b.receipt]);
                }
            }
        }
        Vec::new()
    }

    /// A date matches at its printed precision, a year like a plain number of a date receipt.
    fn date(&self, from: i64, until: i64) -> Vec<ContentHash> {
        let within = |value: &GroundedValue| {
            let ms = value.value.get();
            value.unit == NumberUnit::Date && ms >= from as f64 && ms < until as f64
        };
        distinct(
            self.values
                .iter()
                .filter(|(value, _)| within(value))
                .map(|(value, _)| value.receipt),
        )
    }
}

/// Keeps the order. A pair from one receipt lists it once.
fn distinct(hashes: impl IntoIterator<Item = ContentHash>) -> Vec<ContentHash> {
    let mut found: Vec<ContentHash> = Vec::new();
    for hash in hashes {
        if !found.contains(&hash) {
            found.push(hash);
        }
    }
    found
}

fn decimal(value: Value) -> Option<ExactDecimal> {
    Some(ExactDecimal::new(
        value.mantissa,
        i16::try_from(value.exponent).ok()?,
    ))
}

pub(crate) fn ground(
    text: &str,
    finding: Option<HypothesisId>,
    values: &[GroundedValue],
    names: &[String],
) -> Result<GroundingReport, VerifyError> {
    let numbers = lexer::numbers(text, names);
    let matcher = Matcher {
        text,
        values: values
            .iter()
            .filter(|value| value.finding.is_none() || value.finding == finding)
            .map(|value| Ok((value, exact(value)?)))
            .collect::<Result<_, VerifyError>>()?,
    };
    let pairs: Vec<(usize, Span, Value, Value, Vec<ContentHash>)> = numbers
        .iter()
        .filter_map(|number| match number.form {
            Form::Pair(a, b) => {
                let proper = b.mantissa > 0 && a.mantissa >= 0 && a.mantissa <= b.mantissa;
                let receipts = if proper {
                    matcher.pair(a, b)
                } else {
                    Vec::new()
                };
                Some((number.span.0, number.clause, a, b, receipts))
            }
            _ => None,
        })
        .collect();
    let citations: Vec<NumericCitation> = numbers
        .iter()
        .map(|number| {
            let (parsed, receipts) = match number.form {
                Form::Unparsed => (None, Vec::new()),
                Form::Pair(a, _) => (
                    decimal(a),
                    pairs
                        .iter()
                        .find(|pair| pair.0 == number.span.0)
                        .map_or(Vec::new(), |pair| pair.4.clone()),
                ),
                Form::Date { from, until } => (
                    Some(ExactDecimal::new(i128::from(from), 0)),
                    matcher.date(from, until),
                ),
                Form::Value(value) => {
                    // GR-11 rule 2: a percentage next to a fraction is that fraction. With two
                    // fractions in a clause it belongs to the one before it.
                    let same = pairs.iter().filter(|pair| pair.1 == number.clause);
                    let pair = same
                        .clone()
                        .rfind(|pair| pair.0 < number.span.0)
                        .or_else(|| same.clone().next());
                    let receipts = match pair {
                        Some((_, _, a, b, receipts)) if number.unit == NumberUnit::Percent => {
                            let part = |v: &Value, shift| {
                                Ratio::new(ExactDecimal::new(v.mantissa, 0), v.exponent + shift)
                            };
                            let share = part(a, 2).over(&part(b, 0));
                            if share.is_some_and(|share| rounds_to(value, &share)) {
                                receipts.clone()
                            } else {
                                Vec::new()
                            }
                        }
                        _ => {
                            let mut found = matcher.plain(number, value);
                            if found.is_empty()
                                && let Some((from, until)) = number.year
                            {
                                found = matcher.date(from, until);
                            }
                            found
                        }
                    };
                    (decimal(value), receipts)
                }
            };
            NumericCitation {
                raw: text[number.span.0..number.span.1].to_owned(),
                byte_offset: number.span.0 as u64,
                receipts: if parsed.is_some() {
                    receipts
                } else {
                    Vec::new()
                },
                parsed,
                unit: number.unit.clone(),
            }
        })
        .collect();
    let grounded = citations.iter().filter(|c| !c.receipts.is_empty()).count();
    Ok(GroundingReport {
        schema_version: schema::GROUNDING_REPORT,
        text_hash: ContentHash::of_parts("localrsi.text.v1", &[text.as_bytes()]),
        grounded: grounded as u64,
        total: citations.len() as u64,
        citations,
    })
}

#[cfg(test)]
mod tests;
