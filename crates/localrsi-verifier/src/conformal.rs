//! Split conformal calibration (`05` section 12).

use localrsi_types::{
    error::VerifyError,
    num::{FiniteF64, UnitF64},
    verify::CalibrationSet,
};

use crate::math::invalid;

/// Coverage is read in steps of `1 / RESOLUTION`, so that `(n + 1) * 0.8` is an integer
/// calculation and never lands just above a whole number.
const RESOLUTION: u128 = 1_000_000_000;

/// `k = ceil((n + 1) coverage)`, the rank of the score that becomes the half width.
fn rank(n: usize, coverage: UnitF64) -> u128 {
    let share = (coverage.get() * RESOLUTION as f64).round() as u128;
    ((n as u128 + 1) * share).div_ceil(RESOLUTION)
}

pub(crate) fn quantile(
    calibration: &CalibrationSet,
    coverage: UnitF64,
) -> Result<FiniteF64, VerifyError> {
    let mut scores: Vec<f64> = calibration.scores().iter().map(|s| s.get()).collect();
    if scores.iter().any(|s| *s < 0.0) {
        return Err(invalid("a conformal score is an absolute residual"));
    }
    if coverage.get() <= 0.0 || coverage.get() >= 1.0 {
        return Err(invalid("coverage must lie strictly between 0 and 1"));
    }
    let k = rank(scores.len(), coverage);
    // The interval would be unbounded.
    let index = usize::try_from(k.saturating_sub(1))
        .ok()
        .filter(|index| *index < scores.len())
        .ok_or_else(|| VerifyError::InsufficientData {
            test: "split_conformal".to_owned(),
            needed: u64::try_from(k).unwrap_or(u64::MAX),
            found: scores.len() as u64,
        })?;
    let (_, score, _) = scores.select_nth_unstable_by(index, f64::total_cmp);
    Ok(FiniteF64::new(*score)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Random;

    fn unit(v: f64) -> UnitF64 {
        UnitF64::new(v).unwrap()
    }

    #[test]
    fn cp_rank_is_exact() {
        assert_eq!(rank(99, unit(0.8)), 80);
        assert_eq!(rank(1000, unit(0.8)), 801);
        for n in 100..5_000 {
            assert_eq!(rank(n, unit(0.8)), ((n as u128 + 1) * 80).div_ceil(100));
        }
    }

    #[test]
    fn cp_refuses() {
        let scores = |n: i32| {
            (0..n)
                .map(|i| FiniteF64::new(f64::from(i)).unwrap())
                .collect()
        };
        assert!(CalibrationSet::from_calibration_rows(scores(99)).is_err());
        let set = CalibrationSet::from_calibration_rows(scores(100)).unwrap();
        assert_eq!(quantile(&set, unit(0.8)).unwrap().get(), 80.0);
        assert!(quantile(&set, unit(0.999)).is_err());
        assert!(quantile(&set, unit(1.0)).is_err());
    }

    /// NFR-023: 20 seeds, 500 calibration points, heavy-tailed noise.
    #[test]
    fn cp_coverage() {
        let mut total = 0.0;
        for seed in 0u32..20 {
            let mut random = Random::new("test.conformal", &[&seed.to_le_bytes()]);
            let mut residual = || {
                let v = random.normal();
                FiniteF64::new((v * v * v).abs()).unwrap()
            };
            let set = CalibrationSet::from_calibration_rows((0..500).map(|_| residual()).collect())
                .unwrap();
            let q = quantile(&set, unit(0.8)).unwrap();
            total += (0..20_000).filter(|_| residual() <= q).count() as f64 / 20_000.0;
        }
        let mean = total / 20.0;
        assert!((0.78..=0.84).contains(&mean), "{mean}");
    }
}
