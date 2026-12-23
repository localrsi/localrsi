//! FB-4: a prediction must beat the best simple rule on rows it was not fitted on.

use std::collections::BTreeMap;

use localrsi_types::{error::VerifyError, id::HypothesisId, num::FiniteF64, verify::*};

use super::{Finding, evidence::Frame, is_predictive, plan::BLOCKS_KEY, timeline::Timeline};
use crate::{
    math::{invalid, sum},
    stats::{Losses, MIN_BLOCKS, plain, skill_test},
};

const MIN_SKILL: f64 = 0.02;
const RESAMPLES: u32 = 10_000;
/// One-sided, as the lower end of a 95% interval would be.
const MAX_P: f64 = 0.025;
/// Earlier blocks that a naive forecast needs.
const MIN_HISTORY: usize = 5;
/// Blocks after its first season that a seasonal rule needs to take part: each is forecast from
/// a block one season back, and the skill test needs [`MIN_BLOCKS`] of them.
const MIN_SEASONAL_PAIRS: usize = MIN_BLOCKS;
/// Rows of the losses query that may lack an outcome or a prediction (P2-H4). Above this the
/// comparison says nothing about the rows that were left out.
pub(crate) const MAX_MISSING_SHARE: f64 = 0.05;

/// One simple forecast of a block from the blocks before it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Rule {
    Mean,
    Median,
    Last,
    Drift,
    /// The latest value a whole number of these periods ago.
    Seasonal(i64),
}

/// What the blocks before the current one say, updated block by block.
#[derive(Default)]
pub(super) struct History {
    means: BTreeMap<i64, f64>,
    sorted: Vec<f64>,
    total: crate::math::Sum,
    /// For each season, the periods seen by their remainder: the latest block a whole number of
    /// seasons back is one lookup, however many periods between are missing (P5-C2a-fix3 #7).
    /// Labels `0, 1` and `1000000000000` are three blocks, not a trillion steps.
    classes: BTreeMap<i64, BTreeMap<i64, BTreeMap<i64, f64>>>,
}

impl History {
    pub(super) fn new(seasons: &[i64]) -> Self {
        Self {
            classes: seasons.iter().map(|s| (*s, BTreeMap::new())).collect(),
            ..Self::default()
        }
    }

    pub(super) fn add(&mut self, period: i64, mean: f64) {
        self.means.insert(period, mean);
        let at = self.sorted.partition_point(|value| *value < mean);
        self.sorted.insert(at, mean);
        self.total.add(mean);
        for (season, classes) in &mut self.classes {
            let class = classes.entry(period.rem_euclid(*season)).or_default();
            class.insert(period, mean);
        }
    }

    pub(super) fn predict(&self, rule: Rule, period: i64) -> Option<f64> {
        let (first, start) = self.means.first_key_value()?;
        let (last, end) = self.means.last_key_value()?;
        let n = self.sorted.len();
        Some(match rule {
            Rule::Mean => self.total.get() / n as f64,
            Rule::Median => f64::midpoint(self.sorted[(n - 1) / 2], self.sorted[n / 2]),
            Rule::Last => *end,
            Rule::Drift => {
                let slope = (end - start) / (last - first).max(1) as f64;
                end + (period - last) as f64 * slope
            }
            Rule::Seasonal(season) => {
                // A block may be missing, then the season before it answers. Without any the rule
                // has nothing better than the last value.
                let ahead = period.saturating_sub(*last).saturating_add(season - 1);
                let at = period.saturating_sub(season.saturating_mul((ahead / season).max(1)));
                let class = self.classes.get(&season);
                let class = class.and_then(|classes| classes.get(&at.rem_euclid(season)));
                let found = class.and_then(|class| class.range(..=at).next_back());
                found.map_or(*end, |(_, value)| *value)
            }
        })
    }
}

/// Losses of a prediction and of the best naive forecast, both computed here (`05` section 6.4,
/// P2-H4). The claim supplies the outcome and its own prediction, never a baseline.
///
/// The order of the blocks, the distance between them and the seasons come from what their labels
/// say about time ([`Timeline`]). A block is forecast from the mean outcomes of the blocks before
/// it alone (rolling origin). All eligible rules (simple and seasonal with at least
/// [`MIN_SEASONAL_PAIRS`] blocks after their first season) are scored on the same shared suffix
/// starting once every eligible rule has a full warmup window, and the rule with the smallest
/// error on that shared suffix is the baseline. That choice sees the outcomes, which can only
/// favour the baseline. Losses are absolute errors.
pub(crate) fn forecast_losses(
    block: &[String],
    outcome: &[f64],
    prediction: &[f64],
) -> Result<Losses, VerifyError> {
    forecast_losses_at(block, outcome, prediction, None)
}

/// [`forecast_losses`] with the seconds per step that the event times of whole-number blocks show
/// ([`cadence`]).
fn forecast_losses_at(
    block: &[String],
    outcome: &[f64],
    prediction: &[f64],
    cadence: Option<i64>,
) -> Result<Losses, VerifyError> {
    if block.len() != outcome.len() || block.len() != prediction.len() {
        return Err(invalid(
            "block, outcome and prediction have different lengths",
        ));
    }
    let timeline = Timeline::read_at(block, cadence)?;
    let mut rows: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (row, period) in timeline.periods.iter().enumerate() {
        rows.entry(*period).or_default().push(row);
    }
    if rows.len() < MIN_HISTORY + MIN_BLOCKS {
        return Err(VerifyError::InsufficientData {
            test: "paired skill".to_owned(),
            needed: (MIN_HISTORY + MIN_BLOCKS) as u64,
            found: rows.len() as u64,
        });
    }
    // P5-C2a-fix4 #7: a seasonal rule has nothing to say in its first season, and takes part if
    // at least [`MIN_SEASONAL_PAIRS`] blocks remain after it. Every eligible rule (simple and
    // seasonal) is then scored on the same shared suffix starting at `common_start` so a regime
    // shift during warmup cannot penalize a shorter-lag rule relative to a longer-lag one.
    let periods: Vec<i64> = rows.keys().copied().collect();
    let origin = periods.first().copied().unwrap_or(0);
    let after = |season: i64| periods.partition_point(|p| p.saturating_sub(origin) < season);
    let seasons: Vec<i64> = timeline
        .seasons
        .iter()
        .copied()
        .filter(|season| periods.len().saturating_sub(after(*season)) >= MIN_SEASONAL_PAIRS)
        .collect();
    let common_start = seasons
        .iter()
        .map(|season| after(*season))
        .max()
        .unwrap_or(0)
        .max(MIN_HISTORY);
    let rules: Vec<Rule> = [Rule::Mean, Rule::Median, Rule::Last, Rule::Drift]
        .into_iter()
        .chain(seasons.iter().copied().map(Rule::Seasonal))
        .collect();
    let mut history = History::new(&seasons);
    // The forecast of every rule for each block on the common shared suffix.
    let mut forecasts: Vec<Vec<Option<f64>>> = Vec::with_capacity(rows.len());
    for (index, (period, members)) in rows.iter().enumerate() {
        let mut values = Vec::with_capacity(rules.len());
        for rule in &rules {
            values.push(if index >= common_start {
                let value = history.predict(*rule, *period);
                Some(value.ok_or_else(|| invalid("no simple rule fits this history"))?)
            } else {
                None
            });
        }
        forecasts.push(values);
        let mean = sum(members.iter().map(|row| outcome[*row])) / members.len() as f64;
        history.add(*period, crate::math::finite(mean)?.get());
    }
    // Every rule is evaluated on the identical shared suffix (`common_start..`), so comparing
    // skill `1 - L_model / L_rule` is identical to picking the rule with the smallest total error.
    // A rule without any error is beaten by nothing.
    let skill = |r: usize| {
        let (mut rule, mut own) = (crate::math::Sum::default(), crate::math::Sum::default());
        for (members, values) in rows.values().zip(&forecasts) {
            let Some(value) = values[r] else { continue };
            for row in members {
                rule.add((outcome[*row] - value).abs());
                own.add((outcome[*row] - prediction[*row]).abs());
            }
        }
        if rule.get() > 0.0 {
            1.0 - own.get() / rule.get()
        } else {
            f64::NEG_INFINITY
        }
    };
    let skills: Vec<f64> = (0..rules.len()).map(skill).collect();
    let best = (0..rules.len())
        .min_by(|a, b| skills[*a].total_cmp(&skills[*b]).then(a.cmp(b)))
        .unwrap_or(0);
    let (mut kept, mut model, mut baseline) = (Vec::new(), Vec::new(), Vec::new());
    let scored = rows.values().zip(&forecasts);
    let scored = scored.filter_map(|(members, values)| Some((members, values[best]?)));
    for (number, (members, value)) in (0u32..).zip(scored) {
        for row in members {
            kept.push(number);
            model.push(crate::math::finite((outcome[*row] - prediction[*row]).abs())?.get());
            baseline.push(crate::math::finite((outcome[*row] - value).abs())?.get());
        }
    }
    Losses::new(&kept, &model, &baseline)
}

/// Seconds per unit of whole-number blocks, from the event times of their rows (FB-1,
/// [`BLOCKS_KEY`], P5-C2a-fix3 #7). It names the seasons of whole-number labels.
fn cadence(evidence: &EvidenceSet) -> Result<Option<i64>, VerifyError> {
    let Ok(frame) = Frame::get(evidence, BLOCKS_KEY) else {
        return Ok(None);
    };
    let (labels, first) = (frame.text("block")?, frame.numbers("first")?);
    Ok(super::timeline::cadence(&labels, &first))
}

/// Whether the blocks happened in the order, and at the distances, that their labels claim. The
/// label is a part of the claim's own SQL, and a wrong one would hide history from the baseline or
/// show it the future. `None` if they did.
pub(super) fn chronology(evidence: &EvidenceSet) -> Result<Option<Finding>, VerifyError> {
    let unresolved = |reason| Ok(Some(Finding::unresolved(reason)));
    let Ok(frame) = Frame::get(evidence, BLOCKS_KEY) else {
        return unresolved(
            "The rows of the forecast have no event time, so nothing says which block came first.",
        );
    };
    if frame.truncated() {
        return unresolved("The blocks were cut at the row limit.");
    }
    let labels = frame.text("block")?;
    let Ok(timeline) = Timeline::read(&labels) else {
        return unresolved(
            "The blocks are no dates, timestamps or whole numbers, so nothing says which came first.",
        );
    };
    let (first, last) = (frame.numbers("first")?, frame.numbers("last")?);
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_unstable_by_key(|i| timeline.periods[*i]);
    let ordered = order
        .windows(2)
        .all(|pair| last[pair[0]] <= first[pair[1]] && first[pair[0]] < first[pair[1]]);
    let (Some(start), Some(end)) = (order.first(), order.last()) else {
        return Ok(None);
    };
    let steps = timeline.periods[*end].max(1) as f64;
    let length = (first[*end] - first[*start]) / steps;
    // The first row of a block may come late in it, and months differ by days.
    let even = order.iter().all(|i| {
        let expected = first[*start] + timeline.periods[*i] as f64 * length;
        (first[*i] - expected).abs() <= 1.5 * length
    });
    if ordered && even {
        Ok(None)
    } else {
        unresolved("The labels of the blocks do not follow the event time of their rows.")
    }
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
    let labels = frame.labels("block")?;
    let outcomes = frame.optional_numbers("outcome")?;
    let predictions = frame.optional_numbers("prediction")?;
    // A missing loss is not a perfect one: rows without both values are dropped in pairs, and
    // counted.
    let rows = labels.len();
    let (mut blocks, mut outcome, mut prediction) = (Vec::new(), Vec::new(), Vec::new());
    for ((label, y), p) in labels.into_iter().zip(outcomes).zip(predictions) {
        if let (Some(label), Some(y), Some(p)) = (label, y, p) {
            blocks.push(label);
            outcome.push(y);
            prediction.push(p);
        }
    }
    let missing = rows - blocks.len();
    if rows == 0 || missing as f64 > MAX_MISSING_SHARE * rows as f64 {
        return Ok(
            Finding::unresolved("Too many rows have no outcome or no prediction.")
                .with("rows_missing", missing as f64),
        );
    }
    if Timeline::read(&blocks).is_err() {
        return Ok(Finding::unresolved(
            "The blocks are no dates, timestamps or whole numbers, so nothing says which came first.",
        ));
    }
    let cadence = cadence(evidence)?;
    let losses = match forecast_losses_at(&blocks, &outcome, &prediction, cadence) {
        Ok(losses) => losses,
        Err(VerifyError::InsufficientData { .. }) => {
            return Ok(Finding::unresolved(
                "Too few blocks to forecast from earlier ones and to test the difference.",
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
            return Ok(Finding::unresolved(
                "In too few blocks do the prediction and the simple rule differ.",
            ));
        }
        Err(error) => return Err(error),
    };
    let Some(skill) = outcome.effect else {
        return Ok(Finding::unresolved("The skill is not a finite number."));
    };
    let (value, low) = (skill.value.get(), skill.ci95_low.get());
    let p = outcome.ln_p.exp();
    let finding = if value >= MIN_SKILL && p <= MAX_P {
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
        .with("skill_p", p)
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
