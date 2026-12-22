//! FB-4: a prediction must beat the best simple rule on rows it was not fitted on.

use std::collections::BTreeMap;

use localrsi_types::{error::VerifyError, id::HypothesisId, num::FiniteF64, verify::*};

use super::{Finding, evidence::Frame, is_predictive};
use crate::{
    math::{invalid, sum},
    stats::{Losses, plain, skill_test},
};

const MIN_SKILL: f64 = 0.02;
const RESAMPLES: u32 = 2_000;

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
    if !["block", "model_loss", "baseline_loss"]
        .iter()
        .all(|column| frame.has(column))
    {
        return Ok(Finding::unresolved(
            "The measurement gives no paired losses before its transform.",
        ));
    }
    let mut numbers: BTreeMap<String, u32> = BTreeMap::new();
    let blocks: Vec<u32> = frame
        .text("block")?
        .into_iter()
        .map(|name| {
            let next = numbers.len() as u32;
            *numbers.entry(name).or_insert(next)
        })
        .collect();
    let losses = Losses::new(
        &blocks,
        &frame.numbers("model_loss")?,
        &frame.numbers("baseline_loss")?,
    )?;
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
    Ok(finding.with("skill", value).with("skill_ci95_low", low))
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
