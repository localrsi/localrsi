//! The metrics of SP-05, on rows that were not used for fitting.

use std::collections::{BTreeMap, BTreeSet};

use localrsi_types::{error::SwarmError, specialize::TaskKind, verify::MetricKind};

use crate::math::{config, insufficient, sum};

/// One scored row. `label` is the class or canonical JSON; `score` the probability of the positive
/// class; `point` the forecast.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Prediction {
    pub point: Option<f64>,
    pub label: Option<String>,
    pub score: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Truth {
    Number(f64),
    Label(String),
}

/// Mid-ranks, 1-based.
pub(crate) fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
    let mut out = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let value = values[order[start]];
        let end = start
            + order[start..]
                .iter()
                .take_while(|i| values[**i] == value)
                .count();
        for index in &order[start..end] {
            out[*index] = (start + 1 + end) as f64 / 2.0;
        }
        start = end;
    }
    out
}

/// Area under the ROC curve from ranks. `None` without both classes.
pub(crate) fn auc_from_ranks(ranks: &[f64], positive: impl Fn(usize) -> bool) -> Option<f64> {
    let hits: Vec<f64> = (0..ranks.len())
        .filter(|i| positive(*i))
        .map(|i| ranks[i])
        .collect();
    let (n1, n0) = (hits.len() as f64, (ranks.len() - hits.len()) as f64);
    (n1 > 0.0 && n0 > 0.0).then(|| (sum(hits) - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
}

pub(crate) fn roc_auc(scores: &[f64], positive: &[bool]) -> Option<f64> {
    auc_from_ranks(&ranks(scores), |i| {
        positive.get(i).copied().unwrap_or(false)
    })
}

/// Average precision: `sum (R_k - R_(k-1)) P_k` over distinct thresholds, so ties have no order.
pub(crate) fn pr_auc(scores: &[f64], positive: &[bool]) -> Option<f64> {
    let total = positive.iter().filter(|p| **p).count() as f64;
    if total == 0.0 || scores.len() != positive.len() {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let (mut hits, mut seen, mut recall, mut terms) = (0.0, 0.0, 0.0, vec![]);
    let mut at = 0;
    while at < order.len() {
        let value = scores[order[at]];
        while at < order.len() && scores[order[at]] == value {
            seen += 1.0;
            hits += f64::from(u8::from(positive[order[at]]));
            at += 1;
        }
        terms.push((hits / total - recall) * (hits / seen));
        recall = hits / total;
    }
    Some(sum(terms))
}

/// Mean F1 over the classes that occur in the truth. A class that is never predicted scores 0,
/// and that is the point: the majority guess gets no credit for rare classes.
pub(crate) fn macro_f1(truth: &[&str], predicted: &[Option<&str>]) -> Option<f64> {
    let classes: BTreeSet<&str> = truth.iter().copied().collect();
    let mut counts: BTreeMap<&str, (f64, f64, f64)> =
        classes.iter().map(|c| (*c, (0.0, 0.0, 0.0))).collect();
    for (t, p) in truth.iter().zip(predicted) {
        if Some(*t) == *p {
            counts.entry(t).or_default().0 += 1.0;
            continue;
        }
        counts.entry(t).or_default().2 += 1.0;
        if let Some(entry) = p.and_then(|p| counts.get_mut(p)) {
            entry.1 += 1.0;
        }
    }
    let scores = counts
        .values()
        .map(|(tp, fp, fne)| 2.0 * tp / (2.0 * tp + fp + fne));
    (!classes.is_empty()).then(|| sum(scores) / classes.len() as f64)
}

pub(crate) fn higher_is_better(metric: MetricKind) -> bool {
    !matches!(metric, MetricKind::Mae | MetricKind::Mase)
}

/// Mean absolute one-step difference of the fit series: the denominator of MASE.
pub(crate) fn mase_scale(fit_in_time_order: &[f64], season: usize) -> Option<f64> {
    let season = season.max(1);
    let steps = fit_in_time_order.len().checked_sub(season)?;
    let total =
        sum((0..steps).map(|i| (fit_in_time_order[i + season] - fit_in_time_order[i]).abs()));
    (steps > 0 && total > 0.0).then(|| total / steps as f64)
}

/// SP-05. Fixed before any model runs, from the label distribution alone (FR-064).
pub(crate) fn choose(task: TaskKind, minority_fraction: Option<f64>) -> MetricKind {
    let imbalanced = minority_fraction.is_some_and(|share| share < 0.20);
    match (task, imbalanced) {
        (TaskKind::Binary, true) => MetricKind::PrAuc,
        (TaskKind::Binary, false) => MetricKind::RocAuc,
        (TaskKind::Multiclass, true) => MetricKind::MacroF1,
        (TaskKind::Multiclass, false) => MetricKind::Accuracy,
        (TaskKind::Regression, _) => MetricKind::Mae,
        (TaskKind::Forecasting, _) => MetricKind::Mase,
        (TaskKind::Extraction | TaskKind::Generation, _) => MetricKind::ExactFieldMatch,
    }
}

/// Text with sorted JSON keys, or trimmed text when it is not JSON.
pub(crate) fn canonical_json(text: &str) -> String {
    serde_json::from_str::<serde_json::Value>(text)
        .map_or_else(|_| text.trim().to_owned(), |value| value.to_string())
}

/// Share of fields that match exactly; plain text is one field.
pub(crate) fn fields_matched(truth: &str, predicted: &str) -> f64 {
    let parse = |text: &str| serde_json::from_str::<serde_json::Value>(text).ok();
    match (parse(truth), parse(predicted)) {
        (Some(serde_json::Value::Object(want)), Some(serde_json::Value::Object(have))) => {
            // An invented field counts against the answer as a missing one does.
            let names: BTreeSet<&String> = want.keys().chain(have.keys()).collect();
            if names.is_empty() {
                return 1.0;
            }
            let hits = names
                .iter()
                .filter(|name| want.get(**name).is_some() && want.get(**name) == have.get(**name))
                .count();
            hits as f64 / names.len() as f64
        }
        (Some(want), Some(have)) => f64::from(u8::from(want == have)),
        _ => f64::from(u8::from(truth.trim() == predicted.trim())),
    }
}

/// `positive` names the positive class for the two AUC metrics.
pub(crate) fn evaluate(
    metric: MetricKind,
    truth: &[Truth],
    predicted: &[Prediction],
    positive: Option<&str>,
    mase_scale: Option<f64>,
) -> Result<f64, SwarmError> {
    if truth.len() != predicted.len() || truth.is_empty() {
        return Err(insufficient(
            "metric",
            1,
            truth.len().min(predicted.len()) as u64,
        ));
    }
    let undefined = || insufficient("metric: both classes are needed", 2, 1);
    let labels = || -> Result<Vec<&str>, SwarmError> {
        truth
            .iter()
            .map(|t| match t {
                Truth::Label(label) => Ok(label.as_str()),
                Truth::Number(_) => Err(config("this metric needs class labels")),
            })
            .collect()
    };
    match metric {
        MetricKind::PrAuc | MetricKind::RocAuc => {
            let positive = positive.ok_or_else(|| config("no positive class is set"))?;
            let hits: Vec<bool> = labels()?.iter().map(|label| *label == positive).collect();
            let scores: Vec<f64> = predicted
                .iter()
                .map(|p| {
                    p.score.unwrap_or_else(|| {
                        f64::from(u8::from(p.label.as_deref() == Some(positive)))
                    })
                })
                .collect();
            if metric == MetricKind::PrAuc {
                pr_auc(&scores, &hits)
            } else {
                roc_auc(&scores, &hits)
            }
            .ok_or_else(undefined)
        }
        MetricKind::MacroF1 => {
            let predicted: Vec<Option<&str>> =
                predicted.iter().map(|p| p.label.as_deref()).collect();
            macro_f1(&labels()?, &predicted).ok_or_else(undefined)
        }
        MetricKind::Accuracy => {
            let labels = labels()?;
            let hits = labels
                .iter()
                .zip(predicted)
                .filter(|(t, p)| Some(**t) == p.label.as_deref())
                .count();
            Ok(hits as f64 / labels.len() as f64)
        }
        MetricKind::ExactFieldMatch => {
            let labels = labels()?;
            let scores = labels
                .iter()
                .zip(predicted)
                .map(|(t, p)| p.label.as_deref().map_or(0.0, |p| fields_matched(t, p)));
            Ok(sum(scores) / labels.len() as f64)
        }
        MetricKind::Mae | MetricKind::Mase => {
            let mut errors = Vec::with_capacity(truth.len());
            for (t, p) in truth.iter().zip(predicted) {
                let Truth::Number(t) = t else {
                    return Err(config("this metric needs a numeric target"));
                };
                let point = p
                    .point
                    .ok_or_else(|| config("the model left a row without a forecast"))?;
                errors.push((t - point).abs());
            }
            let mae = sum(errors) / truth.len() as f64;
            if metric == MetricKind::Mae {
                return Ok(mae);
            }
            let scale = mase_scale.ok_or_else(|| insufficient("mase scale", 2, 1))?;
            Ok(mae / scale)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_handles_ties_and_order() {
        let positive = [true, false, true, false];
        assert_eq!(roc_auc(&[0.9, 0.1, 0.8, 0.2], &positive), Some(1.0));
        assert_eq!(roc_auc(&[0.5; 4], &positive), Some(0.5));
        assert_eq!(roc_auc(&[0.5; 2], &[true, true]), None);
        // A constant score is worth the prevalence, whatever the row order.
        assert_eq!(pr_auc(&[0.5; 4], &positive), Some(0.5));
        // scikit-learn: average_precision_score([0,0,1,1], [.1,.4,.35,.8]) = 0.8333...
        let ap = pr_auc(&[0.1, 0.4, 0.35, 0.8], &[false, false, true, true]).unwrap();
        assert!((ap - 5.0 / 6.0).abs() < 1e-15);
    }

    /// 95% accuracy by always guessing the majority is worth under 0.5 here.
    #[test]
    fn sp05_majority_guess_gets_no_credit_under_imbalance() {
        let truth: Vec<&str> = (0..100).map(|i| if i < 5 { "yes" } else { "no" }).collect();
        let f1 = macro_f1(&truth, &vec![Some("no"); 100]).unwrap();
        assert!(f1 < 0.5, "{f1}");
        assert_eq!(choose(TaskKind::Binary, Some(0.05)), MetricKind::PrAuc);
        assert_eq!(
            choose(TaskKind::Multiclass, Some(0.05)),
            MetricKind::MacroF1
        );
        assert_eq!(choose(TaskKind::Binary, Some(0.2)), MetricKind::RocAuc);
        assert_eq!(choose(TaskKind::Regression, None), MetricKind::Mae);
    }

    #[test]
    fn field_match_counts_missing_and_invented_fields() {
        assert_eq!(fields_matched(r#"{"a":1,"b":2}"#, r#"{"b":2,"a":1}"#), 1.0);
        assert_eq!(fields_matched(r#"{"a":1}"#, r#"{"a":1,"b":2}"#), 0.5);
        assert_eq!(fields_matched(r#"{"a":1,"b":2}"#, "not json"), 0.0);
        assert_eq!(fields_matched(" x ", "x"), 1.0);
    }

    #[test]
    fn mase_of_the_naive_forecast_is_one() {
        let series = [1.0, 3.0, 2.0, 5.0];
        let scale = mase_scale(&series, 1);
        let truth: Vec<Truth> = series[1..].iter().map(|v| Truth::Number(*v)).collect();
        let naive: Vec<Prediction> = series[..3]
            .iter()
            .map(|v| Prediction {
                point: Some(*v),
                ..Prediction::default()
            })
            .collect();
        assert_eq!(
            evaluate(MetricKind::Mase, &truth, &naive, None, scale).unwrap(),
            1.0
        );
        assert_eq!(mase_scale(&[2.0; 5], 1), None);
    }
}
