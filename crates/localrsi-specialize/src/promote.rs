//! TR-06: an adapter becomes active only if it beats the active one on held-out databases.

use std::collections::BTreeMap;

use localrsi_types::{error::SwarmError, id::ContentHash, num::FiniteF64};
use serde::{Deserialize, Serialize};

use crate::math::{Random, finite, mean, sum};

pub(crate) const MIN_TASKS: usize = 200;
const RESAMPLES: usize = 10_000;

/// The reward of both policies on one held-out task.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pairing {
    pub database: ContentHash,
    pub candidate: f64,
    pub active: f64,
}

/// Body of an `AdapterPromotion` receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionReport {
    pub schema_version: u32,
    /// `investigator` or `skeptic`.
    pub role: String,
    pub candidate: ContentHash,
    /// `None` is the base model.
    pub active: Option<ContentHash>,
    pub tasks: u64,
    pub databases: u64,
    pub candidate_mean: FiniteF64,
    pub active_mean: FiniteF64,
    pub improvement: FiniteF64,
    pub ci95_low: FiniteF64,
    pub ci95_high: FiniteF64,
    /// `ci95_low > 0`.
    pub promoted: bool,
    /// Every database the candidate and its parents were trained on, sorted. None of them is
    /// among the held-out databases above (`11b`, P2-M10).
    #[serde(default)]
    pub training_databases: Vec<ContentHash>,
}

/// Mean paired difference with its 95% interval from a bootstrap over databases, then tasks:
/// tasks of one database are not independent.
pub(crate) fn interval(pairs: &[Pairing], seed: u64, resamples: usize) -> Option<(f64, f64, f64)> {
    let mut by_database: BTreeMap<ContentHash, Vec<f64>> = BTreeMap::new();
    for p in pairs {
        by_database
            .entry(p.database)
            .or_default()
            .push(p.candidate - p.active);
    }
    let databases: Vec<Vec<f64>> = by_database.into_values().collect();
    let differences: Vec<f64> = databases.iter().flatten().copied().collect();
    let center = mean(&differences)?;
    let mut random = Random::new("localrsi.promotion.v1", &[&seed.to_le_bytes()]);
    let mut means: Vec<f64> = (0..resamples)
        .map(|_| {
            let (mut total, mut n) = (0.0, 0usize);
            for _ in 0..databases.len() {
                let tasks = &databases[random.below(databases.len())];
                total += sum((0..tasks.len()).map(|_| tasks[random.below(tasks.len())]));
                n += tasks.len();
            }
            total / n.max(1) as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let at = |q: f64| means[((resamples - 1) as f64 * q).round() as usize];
    Some((center, at(0.025), at(0.975)))
}

pub(crate) fn report(
    role: &str,
    candidate: ContentHash,
    active: Option<ContentHash>,
    pairs: &[Pairing],
    seed: u64,
) -> Result<PromotionReport, SwarmError> {
    let (improvement, low, high) = interval(pairs, seed, RESAMPLES)
        .ok_or_else(|| crate::math::insufficient("promotion: held-out tasks", 200, 0))?;
    let side = |pick: fn(&Pairing) -> f64| {
        finite(mean(&pairs.iter().map(pick).collect::<Vec<_>>()).unwrap_or(0.0))
    };
    let databases: std::collections::BTreeSet<_> = pairs.iter().map(|p| p.database).collect();
    Ok(PromotionReport {
        schema_version: 1,
        role: role.to_owned(),
        candidate,
        active,
        tasks: pairs.len() as u64,
        databases: databases.len() as u64,
        candidate_mean: side(|p| p.candidate)?,
        active_mean: side(|p| p.active)?,
        improvement: finite(improvement)?,
        ci95_low: finite(low)?,
        ci95_high: finite(high)?,
        promoted: low > 0.0,
        training_databases: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(gain: f64, noise: f64, seed: u64) -> Vec<Pairing> {
        let mut random = Random::new("test", &[&seed.to_le_bytes()]);
        (0..240u64)
            .map(|i| {
                let active = 0.3 + 0.1 * random.normal();
                Pairing {
                    database: ContentHash::of_parts("db", &[&(i % 6).to_le_bytes()]),
                    candidate: active + gain + noise * random.normal(),
                    active,
                }
            })
            .collect()
    }

    #[test]
    fn fr077_only_a_certain_gain_promotes() {
        assert!(
            report(
                "investigator",
                ContentHash([1; 32]),
                None,
                &pairs(0.1, 0.2, 1),
                1
            )
            .unwrap()
            .promoted
        );
        assert!(
            !report(
                "investigator",
                ContentHash([1; 32]),
                None,
                &pairs(-0.1, 0.2, 1),
                1
            )
            .unwrap()
            .promoted
        );
        // Equal policies have a zero-width interval, and zero is not above zero.
        assert!(
            !report(
                "investigator",
                ContentHash([1; 32]),
                None,
                &pairs(0.0, 0.0, 1),
                1
            )
            .unwrap()
            .promoted
        );
        let wrong = (0..40)
            .filter(|s| interval(&pairs(0.0, 0.2, *s), 1, 500).unwrap().1 > 0.0)
            .count();
        assert!(wrong <= 5, "{wrong} of 40 equal adapters were promoted");
    }

    /// 200 tasks of two databases that disagree are weak evidence, whatever the task count is.
    #[test]
    fn databases_are_the_resampling_unit() {
        let mut two = pairs(0.0, 0.0, 1);
        for (i, p) in two.iter_mut().enumerate() {
            p.database = ContentHash([(i % 2) as u8; 32]);
            p.candidate = p.active + if i % 2 == 0 { 0.3 } else { -0.1 };
        }
        let report = report("x", ContentHash([1; 32]), None, &two, 1).unwrap();
        assert!(report.improvement.get() > 0.09 && !report.promoted);
    }
}
