//! Numeric newtypes that make invalid JSON numbers unrepresentable.
//!
//! `serde_json` silently writes `NaN` and `±Infinity` as `null`. These types reject
//! non-finite input on construction and on deserialization, so that cannot happen.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::error::NumError;

/// An `f64` that is never `NaN` or infinite.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct FiniteF64(f64);

impl FiniteF64 {
    pub const ZERO: Self = Self(0.0);

    pub fn new(value: f64) -> Result<Self, NumError> {
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(NumError::NonFinite)
        }
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for FiniteF64 {
    type Error = NumError;
    fn try_from(value: f64) -> Result<Self, NumError> {
        Self::new(value)
    }
}

impl From<FiniteF64> for f64 {
    fn from(value: FiniteF64) -> Self {
        value.0
    }
}

/// A finite `f64` in `[0, 1]`: probabilities, fractions, rates, normalized rewards.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct UnitF64(f64);

impl UnitF64 {
    pub const ZERO: Self = Self(0.0);
    pub const ONE: Self = Self(1.0);

    pub fn new(value: f64) -> Result<Self, NumError> {
        if !value.is_finite() {
            return Err(NumError::NonFinite);
        }
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(NumError::OutOfUnitRange)
        }
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for UnitF64 {
    type Error = NumError;
    fn try_from(value: f64) -> Result<Self, NumError> {
        Self::new(value)
    }
}

impl From<UnitF64> for f64 {
    fn from(value: UnitF64) -> Self {
        value.0
    }
}

/// A p-value that cannot lose its magnitude.
///
/// `log10_p` is authoritative. `p` is the same value as a plain number, floored at
/// `f64::MIN_POSITIVE` when `10^log10_p` underflows, so an extreme result is never `0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawPValue")]
pub struct PValue {
    p: f64,
    log10_p: f64,
}

#[derive(Deserialize)]
struct RawPValue {
    p: f64,
    log10_p: f64,
}

impl TryFrom<RawPValue> for PValue {
    type Error = NumError;
    fn try_from(raw: RawPValue) -> Result<Self, NumError> {
        let value = Self::from_log10(raw.log10_p)?;
        // `p` is redundant on the wire; reject documents where the two disagree.
        let tolerance = 1e-9 * value.p;
        if raw.p.is_finite() && (raw.p - value.p).abs() <= tolerance {
            Ok(Self {
                p: raw.p,
                log10_p: raw.log10_p,
            })
        } else {
            Err(NumError::InconsistentPValue)
        }
    }
}

impl PValue {
    /// Rejects exactly `0.0`: the caller must supply an underflowed tail via [`Self::from_log10`].
    pub fn new(p: f64) -> Result<Self, NumError> {
        if !p.is_finite() {
            return Err(NumError::NonFinite);
        }
        if p == 0.0 {
            return Err(NumError::ZeroPValue);
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(NumError::OutOfUnitRange);
        }
        Ok(Self {
            p: p.max(f64::MIN_POSITIVE),
            log10_p: p.log10(),
        })
    }

    pub fn from_log10(log10_p: f64) -> Result<Self, NumError> {
        if !log10_p.is_finite() {
            return Err(NumError::NonFinite);
        }
        if log10_p > 0.0 {
            return Err(NumError::OutOfUnitRange);
        }
        Ok(Self {
            p: 10f64.powf(log10_p).max(f64::MIN_POSITIVE),
            log10_p,
        })
    }

    #[must_use]
    pub const fn p(self) -> f64 {
        self.p
    }

    #[must_use]
    pub const fn log10_p(self) -> f64 {
        self.log10_p
    }
}

/// An exact decimal `mantissa * 10^exponent`. JSON and YAML form: a string such as `"47.5"`.
///
/// Always canonical: the mantissa has no trailing zero, and zero has exponent 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExactDecimal {
    mantissa: i128,
    exponent: i16,
}

impl ExactDecimal {
    pub const ZERO: Self = Self {
        mantissa: 0,
        exponent: 0,
    };

    #[must_use]
    pub const fn new(mut mantissa: i128, mut exponent: i16) -> Self {
        if mantissa == 0 {
            return Self::ZERO;
        }
        while mantissa % 10 == 0 && exponent < i16::MAX {
            mantissa /= 10;
            exponent += 1;
        }
        Self { mantissa, exponent }
    }

    #[must_use]
    pub const fn mantissa(self) -> i128 {
        self.mantissa
    }

    #[must_use]
    pub const fn exponent(self) -> i16 {
        self.exponent
    }
}

impl fmt::Display for ExactDecimal {
    /// Plain digits when the exponent is in `-30..=0`, otherwise `<mantissa>e<exponent>`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.mantissa < 0 { "-" } else { "" };
        let digits = self.mantissa.unsigned_abs();
        match self.exponent {
            0 => write!(f, "{sign}{digits}"),
            places @ -30..=-1 => {
                let places = usize::from(places.unsigned_abs());
                let text = format!("{digits:0>width$}", width = places + 1);
                let (whole, fraction) = text.split_at(text.len() - places);
                write!(f, "{sign}{whole}.{fraction}")
            }
            exponent => write!(f, "{sign}{digits}e{exponent}"),
        }
    }
}

impl FromStr for ExactDecimal {
    type Err = NumError;

    /// Accepts `-12.50` and `375e-9`. Rejects separators, spaces, `+`, `NaN` and overflow.
    fn from_str(text: &str) -> Result<Self, NumError> {
        let (body, exponent) = match text.split_once(['e', 'E']) {
            Some((body, exponent)) => (
                body,
                exponent.parse::<i16>().map_err(|_| NumError::BadDecimal)?,
            ),
            None => (text, 0),
        };
        let (negative, digits) = match body.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, body),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        if whole.is_empty() || (digits.contains('.') && fraction.is_empty()) {
            return Err(NumError::BadDecimal);
        }
        let mut mantissa = 0i128;
        for byte in whole.bytes().chain(fraction.bytes()) {
            if !byte.is_ascii_digit() {
                return Err(NumError::BadDecimal);
            }
            mantissa = mantissa
                .checked_mul(10)
                .and_then(|m| m.checked_add(i128::from(byte - b'0')))
                .ok_or(NumError::BadDecimal)?;
        }
        let places = i16::try_from(fraction.len()).map_err(|_| NumError::BadDecimal)?;
        let exponent = exponent.checked_sub(places).ok_or(NumError::BadDecimal)?;
        Ok(Self::new(
            if negative { -mantissa } else { mantissa },
            exponent,
        ))
    }
}

impl Serialize for ExactDecimal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ExactDecimal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }
}

/// Money in integer micro-US-dollars. Floats never touch the budget.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct MicroUsd(pub u64);

impl MicroUsd {
    #[must_use]
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        match self.0.checked_add(other.0) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }

    #[must_use]
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn rejects_non_finite() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(FiniteF64::new(bad).is_err());
            assert!(UnitF64::new(bad).is_err());
            assert!(PValue::new(bad).is_err());
            assert!(PValue::from_log10(bad).is_err());
        }
        assert!(serde_json::from_str::<FiniteF64>("null").is_err());
    }

    #[test]
    fn p_value_keeps_scientific_precision() {
        let small = PValue::new(1e-12).unwrap();
        assert_eq!(
            serde_json::from_str::<PValue>(&serde_json::to_string(&small).unwrap()).unwrap(),
            small
        );
        assert_eq!(small.p(), 1e-12);
        let underflow = PValue::from_log10(-5000.0).unwrap();
        assert!(underflow.p() > 0.0);
        assert_eq!(underflow.log10_p(), -5000.0);
        assert!(PValue::new(0.0).is_err());
        assert!(serde_json::from_str::<PValue>(r#"{"p":0.5,"log10_p":-12.0}"#).is_err());
    }

    #[test]
    fn decimals_are_exact_and_canonical() {
        for (text, canonical) in [
            ("12.50", "12.5"),
            ("-0.0123", "-0.0123"),
            ("375e-9", "0.000000375"),
            ("1000", "1e3"),
            ("0.000", "0"),
            ("-0", "0"),
            ("0.1", "0.1"),
        ] {
            assert_eq!(
                text.parse::<ExactDecimal>().unwrap().to_string(),
                canonical,
                "{text}"
            );
        }
        for bad in [
            "", "-", ".5", "5.", "1,000", "+1", "NaN", "1e", " 1", "1_0", "--1",
        ] {
            assert!(bad.parse::<ExactDecimal>().is_err(), "{bad}");
        }
        assert!("9".repeat(39).parse::<ExactDecimal>().is_err());
    }

    proptest! {
        #[test]
        fn decimals_round_trip(mantissa: i128, exponent in -300i16..300) {
            prop_assume!(mantissa != i128::MIN);
            let x = ExactDecimal::new(mantissa, exponent);
            let back: ExactDecimal = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            prop_assert_eq!(back, x);
        }

        #[test]
        fn finite_round_trips(v in prop::num::f64::NORMAL | prop::num::f64::SUBNORMAL | prop::num::f64::ZERO) {
            let x = FiniteF64::new(v).unwrap();
            let back: FiniteF64 = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            prop_assert_eq!(back.get().to_bits(), v.to_bits());
        }

        #[test]
        fn p_value_round_trips(l in -400.0f64..=0.0) {
            let x = PValue::from_log10(l).unwrap();
            let back: PValue = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            prop_assert_eq!(back, x);
        }
    }
}
