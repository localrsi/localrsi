//! Integer arithmetic of any size, for checks that must not round (OPT-05).

use std::cmp::Ordering;

use localrsi_types::num::ExactDecimal;

/// Sign and magnitude, least significant limb first, no leading zero limb. Zero is not negative.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Big {
    negative: bool,
    limbs: Vec<u32>,
}

impl From<i128> for Big {
    fn from(value: i128) -> Self {
        let mut rest = value.unsigned_abs();
        let mut limbs = Vec::with_capacity(4);
        while rest > 0 {
            limbs.push(rest as u32);
            rest >>= 32;
        }
        Self {
            negative: value < 0,
            limbs,
        }
    }
}

impl Big {
    fn trimmed(negative: bool, mut limbs: Vec<u32>) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        Self {
            negative: negative && !limbs.is_empty(),
            limbs,
        }
    }

    fn compare_magnitude(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    pub(crate) fn plus(&self, other: &Self) -> Self {
        if self.negative == other.negative {
            let mut limbs = Vec::with_capacity(self.limbs.len().max(other.limbs.len()) + 1);
            let mut carry = 0u64;
            for i in 0..self.limbs.len().max(other.limbs.len()) {
                let at = |v: &[u32]| u64::from(v.get(i).copied().unwrap_or(0));
                carry += at(&self.limbs) + at(&other.limbs);
                limbs.push(carry as u32);
                carry >>= 32;
            }
            limbs.push(carry as u32);
            return Self::trimmed(self.negative, limbs);
        }
        let (large, small) = if self.compare_magnitude(other) == Ordering::Less {
            (other, self)
        } else {
            (self, other)
        };
        let mut limbs = Vec::with_capacity(large.limbs.len());
        let mut borrow = 0i64;
        for (i, limb) in large.limbs.iter().enumerate() {
            let mut value =
                i64::from(*limb) - i64::from(small.limbs.get(i).copied().unwrap_or(0)) - borrow;
            borrow = i64::from(value < 0);
            if value < 0 {
                value += 1 << 32;
            }
            limbs.push(value as u32);
        }
        Self::trimmed(large.negative, limbs)
    }

    pub(crate) fn negated(&self) -> Self {
        Self::trimmed(!self.negative, self.limbs.clone())
    }

    pub(crate) fn minus(&self, other: &Self) -> Self {
        self.plus(&other.negated())
    }

    pub(crate) fn times(&self, other: &Self) -> Self {
        let mut limbs = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, b) in other.limbs.iter().enumerate() {
                carry += u64::from(limbs[i + j]) + u64::from(*a) * u64::from(*b);
                limbs[i + j] = carry as u32;
                carry >>= 32;
            }
            limbs[i + other.limbs.len()] = carry as u32;
        }
        Self::trimmed(self.negative != other.negative, limbs)
    }

    pub(crate) fn absolute(&self) -> Self {
        Self {
            negative: false,
            limbs: self.limbs.clone(),
        }
    }

    pub(crate) fn power_of_ten(exponent: u32) -> Self {
        let mut result = Self::from(1);
        let mut left = exponent;
        while left > 0 {
            let step = left.min(38);
            result = result.times(&Self::from(10i128.pow(step)));
            left -= step;
        }
        result
    }

    /// Quotient and remainder of the magnitude by a small number.
    fn divide_small(&self, divisor: u32) -> (Self, u32) {
        let mut rest = 0u64;
        let mut limbs = self.limbs.clone();
        for limb in limbs.iter_mut().rev() {
            rest = rest << 32 | u64::from(*limb);
            *limb = (rest / u64::from(divisor)) as u32;
            rest %= u64::from(divisor);
        }
        (Self::trimmed(self.negative, limbs), rest as u32)
    }

    pub(crate) fn to_i128(&self) -> Option<i128> {
        let mut value = 0i128;
        for limb in self.limbs.iter().rev() {
            value = value.checked_mul(1 << 32)?;
            value = if self.negative {
                value.checked_sub(i128::from(*limb))?
            } else {
                value.checked_add(i128::from(*limb))?
            };
        }
        Some(value)
    }

    /// `self * 10^exponent`, if its significant digits fit an [`ExactDecimal`].
    pub(crate) fn to_decimal(&self, exponent: i32) -> Option<ExactDecimal> {
        let (mut value, mut exponent) = (self.clone(), exponent);
        loop {
            if let Some(mantissa) = value.to_i128() {
                return Some(ExactDecimal::new(mantissa, i16::try_from(exponent).ok()?));
            }
            let (shorter, digit) = value.divide_small(10);
            if digit != 0 {
                return None;
            }
            value = shorter;
            exponent += 1;
        }
    }
}

impl Ord for Big {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.negative, other.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => self.compare_magnitude(other),
            (true, true) => other.compare_magnitude(self),
        }
    }
}

impl PartialOrd for Big {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The nearest `f64`. Infinite if out of range.
pub(crate) fn nearest(value: ExactDecimal) -> f64 {
    // Rust parses decimals with correct rounding.
    format!("{}e{}", value.mantissa(), value.exponent())
        .parse()
        .unwrap_or(f64::NAN)
}

/// Compares two decimals without scaling either to a common exponent beyond `i128`.
pub(crate) fn compare(a: ExactDecimal, b: ExactDecimal) -> Ordering {
    let low = a.exponent().min(b.exponent());
    let at_low = |v: ExactDecimal| {
        let shift = u32::try_from(i32::from(v.exponent()) - i32::from(low)).unwrap_or(0);
        Big::from(v.mantissa()).times(&Big::power_of_ten(shift))
    };
    if a.mantissa() == 0 || b.mantissa() == 0 || a.mantissa().signum() != b.mantissa().signum() {
        return a.mantissa().signum().cmp(&b.mantissa().signum());
    }
    at_low(a).cmp(&at_low(b))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn agrees_with_i128(a in -(1i128 << 62)..1i128 << 62, b in -(1i128 << 62)..1i128 << 62) {
            let (x, y) = (Big::from(a), Big::from(b));
            prop_assert_eq!(x.plus(&y).to_i128(), Some(a + b));
            prop_assert_eq!(x.minus(&y).to_i128(), Some(a - b));
            prop_assert_eq!(x.times(&y).to_i128(), Some(a * b));
            prop_assert_eq!(x.cmp(&y), a.cmp(&b));
            prop_assert_eq!(x.absolute().to_i128(), Some(a.abs()));
        }

        #[test]
        fn wide_products_distribute(a: i128, b: i128, c: i128) {
            let (a, b, c) = (Big::from(a), Big::from(b), Big::from(c));
            let left = a.plus(&b).times(&c);
            prop_assert_eq!(left, a.times(&c).plus(&b.times(&c)));
        }
    }

    #[test]
    fn decimals_survive() {
        let wide = Big::from(7).times(&Big::power_of_ten(60));
        assert_eq!(wide.to_i128(), None);
        assert_eq!(wide.to_decimal(-61).unwrap().to_string(), "0.7");
        assert_eq!(Big::from(i128::MIN).to_i128(), Some(i128::MIN));
        let decimal = |text: &str| text.parse::<ExactDecimal>().unwrap();
        assert_eq!(nearest(decimal("0.1")), 0.1);
        assert_eq!(compare(decimal("0.1"), decimal("1e-1")), Ordering::Equal);
        assert_eq!(compare(decimal("-3"), decimal("2e-300")), Ordering::Less);
        assert_eq!(compare(decimal("1e300"), decimal("9")), Ordering::Greater);
    }
}
