//! Descriptive statistics. None of these is a p-value, so they are public.

use localrsi_types::{
    error::{NumError, VerifyError},
    num::{FiniteF64, UnitF64},
    verify::{Correction, Direction},
};

use crate::{
    math::{Z95, finite, invalid, sum},
    multiplicity::first_rank_factor,
};

/// ST-14: 95% Wilson interval of `successes` in `n`, clamped so that `0` and `n` give exact ends.
pub fn wilson_interval(successes: u64, n: u64) -> Result<(UnitF64, UnitF64), VerifyError> {
    if n == 0 || successes > n {
        return Err(invalid("a proportion needs 0 <= successes <= n and n > 0"));
    }
    let (low, high) = wilson(successes as f64, n as f64);
    Ok((UnitF64::new(low)?, UnitF64::new(high)?))
}

pub(super) fn wilson(x: f64, n: f64) -> (f64, f64) {
    let (p, z2) = (x / n, Z95 * Z95);
    let scale = 1.0 + z2 / n;
    let centre = (p + z2 / (2.0 * n)) / scale;
    let half = Z95 / scale * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    // For small x the difference cancels; the product of the roots is x²/(n² scale).
    let high = if x == n {
        1.0
    } else {
        (centre + half).min(1.0)
    };
    let low = if x == 0.0 {
        0.0
    } else {
        (p * p / scale / (centre + half)).clamp(0.0, 1.0)
    };
    (low, high)
}

/// ST-19: Gini coefficient of non-negative values, on normalized shares so nothing overflows.
pub fn gini(values: &[FiniteF64]) -> Result<UnitF64, VerifyError> {
    let mut shares: Vec<f64> = values.iter().map(|v| v.get()).collect();
    if shares.is_empty() || shares.iter().any(|x| *x < 0.0) {
        return Err(invalid("a Gini coefficient needs non-negative values"));
    }
    shares.sort_unstable_by(f64::total_cmp);
    let largest = shares.last().copied().unwrap_or(0.0);
    if largest == 0.0 {
        return Ok(UnitF64::ZERO);
    }
    for share in &mut shares {
        *share /= largest;
    }
    let (n, total) = (shares.len() as f64, sum(shares.iter().copied()));
    let weighted = sum(shares
        .iter()
        .enumerate()
        .map(|(i, share)| (2.0 * (i as f64 + 1.0) - n - 1.0) * (share / total)));
    Ok(UnitF64::new((weighted / n).clamp(0.0, 1.0))?)
}

/// Rows per entity above which rows are not independent.
pub(crate) const MAX_ROWS_PER_ENTITY: f64 = 1.2;

/// Refuses rows that repeat their entities: more than 1.2 rows each on average are not
/// independent. Whoever builds a [`TestSample`] calls this first, because a sample holds no keys.
///
/// [`TestSample`]: localrsi_types::verify::TestSample
pub fn check_independence(rows: u64, entities: u64) -> Result<(), VerifyError> {
    if entities == 0 {
        return Err(invalid("no entities"));
    }
    let rows_per_entity = rows as f64 / entities as f64;
    if rows_per_entity > MAX_ROWS_PER_ENTITY {
        return Err(VerifyError::PseudoReplication { rows_per_entity });
    }
    Ok(())
}

/// ST-18: the fewest resamples whose smallest p-value can pass `correction` at rank 1. That
/// p-value is `1 / (B + 1)`, or `2 / (B + 1)` for a two-sided claim, and the correction multiplies
/// it by the denominator, with Benjamini-Yekutieli also by `1 + 1/2 + ... + 1/D` (P2-M4). Choose
/// it before the Vault opens.
pub fn required_resamples(
    alpha_look: UnitF64,
    denominator: u64,
    correction: Correction,
    direction: Direction,
) -> Result<u32, VerifyError> {
    if alpha_look.get() == 0.0 {
        return Err(NumError::OutOfUnitRange.into());
    }
    let tails = if direction == Direction::TwoSided {
        2.0
    } else {
        1.0
    };
    let factor = first_rank_factor(denominator, correction);
    let needed = finite(tails * factor / alpha_look.get())?.get().ceil();
    if needed > f64::from(u32::MAX) {
        return Err(VerifyError::TooLarge {
            reason: "more than 2^32 resamples".to_owned(),
        });
    }
    // `B + 1 >= needed`, and never below the default.
    Ok((needed as u32).max(9_999))
}
