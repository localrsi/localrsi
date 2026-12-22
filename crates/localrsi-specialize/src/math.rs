//! Seeded randomness, compensated sums and small conversions.

use localrsi_types::{
    error::{NumError, SwarmError, VerifyError},
    id::ContentHash,
    num::{FiniteF64, UnitF64},
};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

/// The same stream on every platform. Keyed by content, never by a clock.
pub(crate) struct Random(ChaCha8Rng);

impl Random {
    pub fn new(domain: &str, parts: &[&[u8]]) -> Self {
        Self(ChaCha8Rng::from_seed(
            ContentHash::of_parts(domain, parts).0,
        ))
    }

    /// Uniform on `[0, 1)`, 53 bits.
    pub fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform on `0..n`, without bias (Lemire). An empty range gives 0.
    pub fn below(&mut self, n: usize) -> usize {
        let n = n.max(1) as u64;
        loop {
            let wide = u128::from(self.0.next_u64()) * u128::from(n);
            if (wide as u64) >= n.wrapping_neg() % n {
                return (wide >> 64) as usize;
            }
        }
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }

    /// An index with probability proportional to its weight. `None` when no weight is positive.
    pub fn weighted(&mut self, weights: &[f64]) -> Option<usize> {
        let total = sum(weights.iter().copied().filter(|w| *w > 0.0));
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        let mut left = self.unit() * total;
        let mut last = None;
        for (index, weight) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            last = Some(index);
            left -= weight;
            if left < 0.0 {
                break;
            }
        }
        last
    }

    #[cfg(test)]
    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.unit()).cos()
    }
}

/// Neumaier's compensated sum (NUM-04).
pub(crate) fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut lost) = (0.0f64, 0.0f64);
    for value in values {
        let next = total + value;
        lost += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    total + lost
}

/// `None` for an empty slice.
pub(crate) fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| sum(values.iter().copied()) / values.len() as f64)
}

/// Population standard deviation. 0 for fewer than two values.
pub(crate) fn population_std(values: &[f64]) -> f64 {
    let Some(center) = mean(values).filter(|_| values.len() > 1) else {
        return 0.0;
    };
    (sum(values.iter().map(|v| (v - center) * (v - center))) / values.len() as f64).sqrt()
}

pub(crate) fn finite(value: f64) -> Result<FiniteF64, SwarmError> {
    FiniteF64::new(value).map_err(num)
}

pub(crate) fn unit(value: f64) -> Result<UnitF64, SwarmError> {
    UnitF64::new(value).map_err(num)
}

/// `part / whole`, or 0 for an empty whole.
pub(crate) fn share(part: u64, whole: u64) -> UnitF64 {
    if whole == 0 {
        return UnitF64::ZERO;
    }
    UnitF64::new(part as f64 / whole as f64).unwrap_or(UnitF64::ONE)
}

pub(crate) fn num(error: NumError) -> SwarmError {
    VerifyError::Num(error).into()
}

pub(crate) fn config(reason: impl Into<String>) -> SwarmError {
    SwarmError::Config {
        reason: reason.into(),
    }
}

/// Too little data. The CLI ends with exit code 4 (`07`, N-13).
pub(crate) fn insufficient(what: &str, needed: u64, found: u64) -> SwarmError {
    VerifyError::InsufficientData {
        test: what.to_owned(),
        needed,
        found,
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_are_compensated() {
        assert_eq!(sum([1.0, 1e100, 1.0, -1e100]), 2.0);
        assert_eq!(population_std(&[3.0]), 0.0);
        assert_eq!(population_std(&[1.0, 3.0]), 1.0);
    }

    #[test]
    fn weighted_choice_skips_zero_weights() {
        let mut random = Random::new("test", &[]);
        assert_eq!(random.weighted(&[0.0, 0.0]), None);
        for _ in 0..100 {
            assert_eq!(random.weighted(&[0.0, 2.0, 0.0]), Some(1));
        }
    }
}
