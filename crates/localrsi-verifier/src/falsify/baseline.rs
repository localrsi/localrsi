//! FB-4: a prediction must beat the best simple rule on rows it was not fitted on.

use std::collections::{BTreeMap, BTreeSet};

use localrsi_types::{error::VerifyError, id::HypothesisId, num::FiniteF64, verify::*};

use super::{Finding, evidence::Frame, is_predictive};
use crate::{
    math::{invalid, sum},
    stats::{Losses, plain, skill_test},
};

const MIN_SKILL: f64 = 0.02;
const RESAMPLES: u32 = 2_000;
/// Earlier blocks that a naive forecast needs: `best_naive_forecast` holds out a fifth of them.
const MIN_HISTORY: usize = 5;
/// Rows of the losses query that may lack an outcome or a prediction (P2-H4). Above this the
/// comparison says nothing about the rows that were left out.
pub(crate) const MAX_MISSING_SHARE: f64 = 0.05;

/// Losses of a prediction and of the best naive forecast, both computed here (`05` section 6.4,
/// P2-H4). The claim supplies the outcome and its own prediction, never a baseline.
///
/// Blocks are numbered in time order. The baseline of block `k` is the best simple rule fitted on
/// the mean outcomes of blocks `0..k`, chosen on the last fifth of them, so it never sees the rows
/// it is compared on (rolling origin). Rows of the first [`MIN_HISTORY`] blocks have no baseline
/// and are left out. Losses are absolute errors.
pub(crate) fn forecast_losses(
    block: &[u32],
    outcome: &[f64],
    prediction: &[f64],
) -> Result<Losses, VerifyError> {
    if block.len() != outcome.len() || block.len() != prediction.len() {
        return Err(invalid(
            "block, outcome and prediction have different lengths",
        ));
    }
    let mut totals: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (b, y) in block.iter().zip(outcome) {
        let entry = totals.entry(*b).or_default();
        entry.0 += y;
        entry.1 += 1.0;
    }
    let means: Vec<(u32, f64)> = totals.iter().map(|(b, (s, n))| (*b, s / n)).collect();
    let mut baseline_of: BTreeMap<u32, f64> = BTreeMap::new();
    for (at, (b, _)) in means.iter().enumerate().skip(MIN_HISTORY) {
        let history = means[..at]
            .iter()
            .map(|(_, mean)| crate::math::finite(*mean))
            .collect::<Result<Vec<FiniteF64>, _>>()?;
        let (_, predicted) = best_naive_forecast(&history, 1, 1)?;
        if let Some(value) = predicted.first() {
            baseline_of.insert(*b, value.get());
        }
    }
    let (mut kept, mut model, mut baseline) = (Vec::new(), Vec::new(), Vec::new());
    for ((b, y), p) in block.iter().zip(outcome).zip(prediction) {
        if let Some(base) = baseline_of.get(b) {
            kept.push(*b);
            model.push(crate::math::finite((y - p).abs())?.get());
            baseline.push(crate::math::finite((y - base).abs())?.get());
        }
    }
    if baseline_of.len() < 2 {
        return Err(VerifyError::InsufficientData {
            test: "paired skill".to_owned(),
            needed: (MIN_HISTORY + 2) as u64,
            found: means.len() as u64,
        });
    }
    Losses::new(&kept, &model, &baseline)
}

pub(super) fn check(
    hypothesis: HypothesisId,
    claim: &Claim,
    evidence: &EvidenceSet,
) -> Result<Finding, VerifyError> {
    if !is_predictive(claim) {
        return Ok(Finding::not_applicable("The claim predicts nothing."));
    }
    let frame = Frame::get(evidence, "fb4.losses")?;
    if frame.truncated() {
        return Ok(Finding::unresolved("The losses were cut at the row limit."));
    }
    if !["block", "outcome", "prediction"]
        .iter()
        .all(|column| frame.has(column))
    {
        return Ok(Finding::unresolved(
            "The measurement gives no outcomes and predictions before its transform.",
        ));
    }
    let labels = frame.text("block")?;
    let outcomes = frame.optional_numbers("outcome")?;
    let predictions = frame.optional_numbers("prediction")?;
    // A missing loss is not a perfect one: rows without both values are dropped in pairs, and
    // counted.
    let rows = labels.len();
    let mut complete: Vec<(String, f64, f64)> = Vec::with_capacity(rows);
    for ((label, y), p) in labels.into_iter().zip(outcomes).zip(predictions) {
        if let (false, Some(y), Some(p)) = (label == "!", y, p) {
            complete.push((label, y, p));
        }
    }
    let missing = rows - complete.len();
    if rows == 0 || missing as f64 > MAX_MISSING_SHARE * rows as f64 {
        return Ok(
            Finding::unresolved("Too many rows have no outcome or no prediction.")
                .with("rows_missing", missing as f64),
        );
    }
    let names: BTreeSet<&str> = complete.iter().map(|row| row.0.as_str()).collect();
    let numbers: BTreeMap<&str, u32> = names.into_iter().zip(0..).collect();
    let blocks: Vec<u32> = complete.iter().map(|row| numbers[row.0.as_str()]).collect();
    let outcome: Vec<f64> = complete.iter().map(|row| row.1).collect();
    let prediction: Vec<f64> = complete.iter().map(|row| row.2).collect();
    let losses = match forecast_losses(&blocks, &outcome, &prediction) {
        Ok(losses) => losses,
        Err(VerifyError::InsufficientData { .. }) => {
            return Ok(Finding::unresolved(
                "Too few blocks to fit a naive forecast on earlier ones.",
            ));
        }
        Err(error) => return Err(error),
    };
    if losses.baseline_total() == 0.0 {
        return Ok(Finding::reject(
            CheckId::TrivialTask,
            "The simple rule makes no error, so there is nothing to predict.",
        ));
    }
    let outcome = match skill_test(&losses, Direction::Greater, RESAMPLES, 0, hypothesis) {
        Ok(outcome) => outcome,
        Err(VerifyError::InsufficientData { .. }) => {
            return Ok(Finding::unresolved("Fewer than two blocks of losses."));
        }
        Err(error) => return Err(error),
    };
    let Some(skill) = outcome.effect else {
        return Ok(Finding::unresolved("The skill is not a finite number."));
    };
    let (value, low) = (skill.value.get(), skill.ci95_low.get());
    let finding = if value >= MIN_SKILL && low > 0.0 {
        Finding::pass("The prediction beats the best simple rule out of sample.")
    } else {
        Finding::reject(
            CheckId::BelowBaseline,
            "The prediction does not beat the best simple rule out of sample.",
        )
    };
    Ok(finding
        .with("skill", value)
        .with("skill_ci95_low", low)
        .with("rows_missing", missing as f64))
}

/// The simple rules of FB-4 for numeric targets. A classifier's prior is the mean of 0 and 1, and
/// its majority class is the median.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NaiveForecast {
    Mean,
    Median,
    LastValue,
    /// `ŷ(t + h) = y(t + h - m ⌈h / m⌉)` for a season of `m` steps.
    SeasonalNaive,
    Drift,
}

impl NaiveForecast {
    fn predict(self, history: &[f64], horizon: usize, season: usize) -> Option<f64> {
        let last = *history.last()?;
        let n = history.len();
        Some(match self {
            Self::Mean => sum(history.iter().copied()) / n as f64,
            Self::Median => {
                let mut sorted = history.to_vec();
                sorted.sort_unstable_by(f64::total_cmp);
                f64::midpoint(sorted[(n - 1) / 2], sorted[n / 2])
            }
            Self::LastValue => last,
            Self::SeasonalNaive => {
                let back = season * horizon.div_ceil(season.max(1));
                *history.get((n + horizon - 1).checked_sub(back)?)?
            }
            Self::Drift => {
                last + horizon as f64 * (last - history[0]) / (n.checked_sub(1)?.max(1)) as f64
            }
        })
    }
}

/// Predictions of the best simple rule for the `horizon` values after `train`.
///
/// The rule is chosen by its absolute error on the last fifth of `train`, never on the values it
/// is then compared on. `season` is 1 if there is none.
pub fn best_naive_forecast(
    train: &[FiniteF64],
    horizon: usize,
    season: usize,
) -> Result<(NaiveForecast, Vec<FiniteF64>), VerifyError> {
    let values = plain(train);
    let held = values.len() / 5;
    if held == 0 || horizon == 0 || season == 0 {
        return Err(invalid(
            "a baseline needs 5 training values, a horizon and a season of at least 1",
        ));
    }
    let (fit, check) = values.split_at(values.len() - held);
    let predict = |rule: NaiveForecast, history: &[f64], steps: usize| {
        (1..=steps)
            .map(|h| rule.predict(history, h, season))
            .collect::<Option<Vec<f64>>>()
    };
    let (_, rule) = [
        NaiveForecast::Mean,
        NaiveForecast::Median,
        NaiveForecast::LastValue,
        NaiveForecast::SeasonalNaive,
        NaiveForecast::Drift,
    ]
    .into_iter()
    .filter_map(|rule| {
        let error = predict(rule, fit, held)?
            .iter()
            .zip(check)
            .map(|(p, y)| (p - y).abs())
            .collect::<crate::math::Sum>()
            .get();
        Some((error, rule))
    })
    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
    .ok_or_else(|| invalid("no simple rule fits this history"))?;
    let predictions = predict(rule, &values, horizon)
        .ok_or_else(|| invalid("the season is longer than the history"))?
        .into_iter()
        .map(crate::math::finite)
        .collect::<Result<_, _>>()?;
    Ok((rule, predictions))
}
