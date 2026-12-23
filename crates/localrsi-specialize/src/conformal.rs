//! Split conformal calibration (`05` section 12), on the Calibration partition only.
//!
//! [`calibrate`] takes [`CalibrationRows`], which only the splitter can create. Validation rows
//! have another type, so residuals of the rows that chose the model cannot get in (CP-01, CP-02):
//! hazard 7 of `06` Track B is a compile error.

use std::collections::BTreeMap;

use localrsi_types::{
    error::SwarmError,
    id::ContentHash,
    num::{FiniteF64, UnitF64},
    verify::CalibrationSet,
};
use serde::{Deserialize, Serialize};

use crate::{
    math::{Random, config, finite, insufficient, unit},
    split::CalibrationRows,
};

/// 80% intervals. Integer percent keeps the rank exact.
pub(crate) const COVERAGE_PERCENT: usize = 80;
/// CP-08.
const GROUP_MIN: usize = 100;

/// `k = ceil((n + 1) * percent / 100)`, in integers: `(n + 1) * 0.8` can land just above a whole
/// number in floating point.
const fn rank(n: usize, percent: usize) -> usize {
    ((n + 1) * percent).div_ceil(100)
}

/// The `k`-th smallest score. Refused when the interval would be unbounded.
fn quantile(scores: &[FiniteF64], percent: usize) -> Result<FiniteF64, SwarmError> {
    let k = rank(scores.len(), percent);
    let mut sorted: Vec<f64> = scores.iter().map(|s| s.get()).collect();
    sorted.sort_by(f64::total_cmp);
    let value = k
        .checked_sub(1)
        .and_then(|index| sorted.get(index))
        .ok_or_else(|| insufficient("split conformal", k as u64, scores.len() as u64))?;
    finite(*value)
}

/// What a prediction needs to become an interval or a set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// Half width for regression; for classification, the largest accepted `1 - p(label)`.
    pub q_hat: FiniteF64,
    pub coverage: UnitF64,
    /// Rows used, one per entity (CP-06).
    pub points: u64,
    /// CP-08: levels with at least 100 calibration rows. Descriptive.
    pub by_group: BTreeMap<String, FiniteF64>,
    /// `true` when the rows are a time series: the guarantee is then approximate (CP-07).
    pub approximate: bool,
}

/// One conformal score per calibration row, in the order of the rows.
pub(crate) struct Scored<'a> {
    pub rows: &'a CalibrationRows,
    pub scores: &'a [f64],
}

/// `entities` picks one random row per entity, because repeated entities are not exchangeable
/// (CP-06). `levels` names the subgroup of each dataset row, for CP-08.
pub(crate) fn calibrate(
    scored: &Scored<'_>,
    entities: Option<&[Option<u32>]>,
    levels: Option<&[Option<String>]>,
    time_series: bool,
    seed: u64,
) -> Result<Calibration, SwarmError> {
    let rows = scored.rows.rows();
    if rows.len() != scored.scores.len() {
        return Err(config("each calibration row needs exactly one score"));
    }
    if scored.scores.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err(config("a conformal score must be finite and not negative"));
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    if let Some(entities) = entities {
        Random::new("localrsi.conformal_entity.v1", &[&seed.to_le_bytes()]).shuffle(&mut order);
        let mut seen = std::collections::HashSet::new();
        order.retain(|i| entities[rows[*i]].is_none_or(|entity| seen.insert(entity)));
    }
    let scores = order
        .iter()
        .map(|i| finite(scored.scores[*i]))
        .collect::<Result<Vec<_>, _>>()?;
    let set = CalibrationSet::from_calibration_rows(scores)?;
    let mut by_group = BTreeMap::new();
    if let Some(levels) = levels {
        let mut grouped: BTreeMap<&str, Vec<FiniteF64>> = BTreeMap::new();
        for (score, i) in set.scores().iter().zip(&order) {
            if let Some(level) = &levels[rows[*i]] {
                grouped.entry(level).or_default().push(*score);
            }
        }
        for (level, scores) in grouped.into_iter().filter(|(_, s)| s.len() >= GROUP_MIN) {
            by_group.insert(level.to_owned(), quantile(&scores, COVERAGE_PERCENT)?);
        }
    }
    Ok(Calibration {
        q_hat: quantile(set.scores(), COVERAGE_PERCENT)?,
        coverage: unit(COVERAGE_PERCENT as f64 / 100.0)?,
        points: set.scores().len() as u64,
        by_group,
        approximate: time_series,
    })
}

impl Calibration {
    #[must_use]
    pub fn interval(&self, point: f64) -> (f64, f64) {
        (point - self.q_hat.get(), point + self.q_hat.get())
    }

    /// Whether a class with this probability belongs to the prediction set.
    #[must_use]
    pub fn includes(&self, probability: f64) -> bool {
        1.0 - probability <= self.q_hat.get()
    }

    #[must_use]
    pub fn hash(&self) -> ContentHash {
        ContentHash::of_parts(
            "localrsi.calibration.v1",
            &[&self.q_hat.get().to_le_bytes(), &self.points.to_le_bytes()],
        )
    }
}

/// CV+ for fewer than 500 development rows (CP-04). `held_out[i]` is the residual of row `i` under
/// the model that was fitted without its fold; `at_x[i]` is the forecast of that same model for the
/// new row. Coverage is at least `1 - 2 alpha`, here 60%.
pub fn cv_plus(at_x: &[f64], held_out: &[f64]) -> Result<(f64, f64), SwarmError> {
    let n = at_x.len();
    if n != held_out.len() || at_x.iter().chain(held_out).any(|v| !v.is_finite()) {
        return Err(config(
            "CV+ needs one finite residual and one forecast per row",
        ));
    }
    if n < CalibrationSet::MIN_POINTS {
        return Err(insufficient(
            "CV+",
            CalibrationSet::MIN_POINTS as u64,
            n as u64,
        ));
    }
    let sorted = |sign: f64| {
        let mut v: Vec<f64> = at_x
            .iter()
            .zip(held_out)
            .map(|(f, s)| f + sign * s.abs())
            .collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let lower = (n + 1) * (100 - COVERAGE_PERCENT) / 100;
    let upper = rank(n, COVERAGE_PERCENT);
    match (
        sorted(-1.0).get(lower.wrapping_sub(1)),
        sorted(1.0).get(upper - 1),
    ) {
        (Some(low), Some(high)) => Ok((*low, *high)),
        _ => Err(insufficient("CV+", upper as u64, n as u64)),
    }
}

/// CP-07: `alpha_(t+1) = alpha_t + 0.01 (alpha - err_t)`, for series that drift.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveLevel {
    alpha: f64,
}

impl Default for AdaptiveLevel {
    fn default() -> Self {
        Self { alpha: 0.2 }
    }
}

impl AdaptiveLevel {
    #[must_use]
    pub const fn alpha(self) -> f64 {
        self.alpha
    }

    pub fn observe(&mut self, covered: bool) {
        let miss = if covered { 0.0 } else { 1.0 };
        self.alpha = (self.alpha + 0.01 * (0.2 - miss)).clamp(0.001, 0.999);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::{Clusters, Scope, Split, SplitInput, split};

    fn parts(rows: usize) -> Split {
        split(SplitInput {
            seed: 3,
            scope: Scope::Development { vault_rows: 0 },
            dataset: ContentHash::of_parts("test", &[]),
            usable: &vec![true; rows],
            clusters: Clusters::new(rows),
            groups: None,
            times: None,
            classes: None,
            series: false,
        })
        .unwrap()
    }

    #[test]
    fn cp_rank_matches_the_specification() {
        assert_eq!(rank(99, 80), 80);
        assert_eq!(rank(1_000, 80), 801);
        assert_eq!(rank(500, 80), 401);
    }

    #[test]
    fn cp05_refuses_fewer_than_100_points() {
        let split = parts(495);
        let rows = split.calibration();
        assert_eq!(rows.rows().len(), 99);
        let scored = Scored {
            rows: &rows,
            scores: &[1.0; 99],
        };
        let error = calibrate(&scored, None, None, false, 0).err().unwrap();
        assert_eq!(crate::preflight::exit_code(&error), 4);
    }

    /// NFR-023: 20 seeds, 500 calibration points, heavy tails. Coverage is measured on rows that
    /// took no part in anything (CP-03).
    #[test]
    fn cp_coverage() {
        let split = parts(2_500);
        let rows = split.calibration();
        let mut total = 0.0;
        for seed in 0u64..20 {
            let mut random = Random::new("test.coverage", &[&seed.to_le_bytes()]);
            let mut residual = || random.normal().powi(3).abs();
            let scores: Vec<f64> = rows.rows().iter().map(|_| residual()).collect();
            let c = calibrate(
                &Scored {
                    rows: &rows,
                    scores: &scores,
                },
                None,
                None,
                false,
                seed,
            )
            .unwrap();
            let hits = (0..20_000).filter(|_| residual() <= c.q_hat.get()).count();
            total += hits as f64 / 20_000.0;
        }
        let mean = total / 20.0;
        assert!((0.78..=0.84).contains(&mean), "{mean}");
    }

    #[test]
    fn cp06_uses_one_row_per_entity() {
        let split = parts(5_000);
        let rows = split.calibration();
        let entities: Vec<Option<u32>> = (0..5_000).map(|r| Some(r / 4)).collect();
        let scores: Vec<f64> = rows.rows().iter().map(|r| *r as f64).collect();
        let c = calibrate(
            &Scored {
                rows: &rows,
                scores: &scores,
            },
            Some(&entities),
            None,
            false,
            1,
        )
        .unwrap();
        let distinct: std::collections::HashSet<_> = rows.rows().iter().map(|r| r / 4).collect();
        assert_eq!(c.points as usize, distinct.len());
    }

    #[test]
    fn cp04_cv_plus_brackets_the_forecast() {
        let residuals: Vec<f64> = (1..=200).map(|i| f64::from(i) / 100.0).collect();
        let (low, high) = cv_plus(&[10.0; 200], &residuals).unwrap();
        // k = ceil(201 * 0.8) = 161, and floor(201 * 0.2) = 40 from below: 10 - 1.61.
        assert_eq!((low, high), (10.0 - 1.61, 10.0 + 1.61));
        assert!(cv_plus(&[1.0; 99], &[1.0; 99]).is_err());
    }

    #[test]
    fn cp07_adapts_to_misses() {
        let mut level = AdaptiveLevel::default();
        (0..50).for_each(|_| level.observe(false));
        assert!(level.alpha() < 0.2);
        (0..1_000).for_each(|_| level.observe(true));
        assert!(level.alpha() > 0.2 && level.alpha() < 1.0);
    }
}
