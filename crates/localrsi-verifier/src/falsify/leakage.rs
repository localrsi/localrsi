//! FB-3: features that already contain the outcome.

use std::cmp::Ordering;

use localrsi_types::{error::VerifyError, verify::*};

use super::{
    Finding,
    evidence::{Cell, Frame},
    is_volume,
    repeat::{Answer, repeat},
};
use crate::math::{Z95, invalid, sum};

const AUC_LIMIT: f64 = 0.98;
const NULL_AUC_LIMIT: f64 = 0.90;
const EXACT_FIT: f64 = 0.999;

pub(super) fn check(claim: &Claim, evidence: &EvidenceSet) -> Result<Finding, VerifyError> {
    let features = &claim.lineage.features;
    if features.is_empty() || is_volume(claim) {
        return Ok(Finding::not_applicable(
            "The claim uses no feature that could contain the outcome.",
        ));
    }
    if features.contains(&claim.lineage.measure) {
        return Ok(Finding::reject(
            CheckId::Tautology,
            "The outcome is one of its own predictors.",
        ));
    }
    for i in 0..features.len() {
        let prefix = format!("fb3.null.{i:02}:");
        if !evidence.keys().any(|key| key.starts_with(&prefix)) {
            return Err(VerifyError::MissingEvidence { key: prefix });
        }
    }
    let mut passed =
        Finding::pass("No feature is late, identifying or an exact image of the outcome.");
    for (check, id, explanation) in [
        (
            "time",
            CheckId::AvailabilityTime,
            "A feature became known only after the moment it is used for.",
        ),
        (
            "window",
            CheckId::WindowOverlap,
            "The window a feature is aggregated over reaches past the moment it is used for.",
        ),
    ] {
        let prefix = format!("fb3.{check}.");
        for (name, frame) in Frame::all(evidence, &prefix) {
            let (n, late) = (frame.sum("n")?, frame.sum("late")?);
            if late > 0.0 {
                return Ok(
                    Finding::reject(id, explanation).with(format!("late_share[{name}]"), late / n)
                );
            }
        }
    }
    if let Some(finding) = late_children(evidence)? {
        return Ok(finding);
    }
    if let Some(finding) = copies(evidence)? {
        return Ok(finding);
    }
    if let Ok(frame) = Frame::get(evidence, "fb3.overlap") {
        let shared = frame.sum("shared")?;
        if shared > 0.0 {
            return Ok(Finding::reject(
                CheckId::EntityOverlap,
                "The same entity is in the training rows and in the evaluation rows.",
            )
            .with("shared_entities", shared));
        }
    }
    for (name, frame) in Frame::all(evidence, "fb3.identity.") {
        let (n, distinct) = (frame.sum("n")?, frame.sum("n_distinct")?);
        if n >= 20.0 && distinct > 0.95 * n {
            return Ok(Finding::reject(
                CheckId::Identity,
                "A feature identifies single rows, so it can only memorize.",
            )
            .with(format!("distinct_ratio[{name}]"), distinct / n));
        }
    }
    if let Some(finding) = linear(evidence)? {
        return Ok(finding);
    }
    for (name, frame) in Frame::all(evidence, "fb3.fit.") {
        if let Some(ratio) = lack_of_fit(&frame)? {
            return Ok(Finding::reject(
                CheckId::WindowOverlap,
                "A number about a group fits the outcomes of its rows better than chance allows, \
                 so it was computed from them.",
            )
            .with(format!("lack_of_fit[{name}]"), ratio));
        }
    }
    for (name, frame) in Frame::all(evidence, "fb3.power.") {
        let power = ranked_power(&frame)?;
        if power >= AUC_LIMIT {
            return Ok(too_good(name, power));
        }
        passed = passed.with(format!("power[{name}]"), power);
    }
    for (name, frame) in Frame::all(evidence, "fb3.levels.") {
        if frame.truncated() {
            return Ok(Finding::unresolved(
                "A feature has too many levels to measure what it reveals.",
            ));
        }
        let levels = levels(&frame)?;
        let power = level_power(&levels);
        if let Some(entropy) = entropy_left(&levels)
            && entropy < 0.02
        {
            return Ok(Finding::reject(
                CheckId::Determinism,
                "A feature determines the outcome almost completely.",
            )
            .with(format!("entropy_ratio[{name}]"), entropy));
        }
        if power >= AUC_LIMIT {
            return Ok(too_good(name, power));
        }
        passed = passed.with(format!("power[{name}]"), power);
    }
    for (name, frame) in Frame::all(evidence, "fb3.null.") {
        let all = Cell {
            n: frame.sum("n")?,
            sum: frame.sum("sum_y")?,
            squares: frame.sum("sum_y2")?,
        };
        let (missing, positive) = (frame.sum("n_null")?, frame.sum("sum_y_null")?);
        if !all.is_binary() || missing == 0.0 || missing == all.n {
            continue;
        }
        // One threshold: AUC = (sensitivity + specificity) / 2, whichever way it points.
        let (pos, neg) = (all.sum, all.n - all.sum);
        if pos == 0.0 || neg == 0.0 {
            continue;
        }
        let auc = 0.5 + (positive / pos - (missing - positive) / neg) / 2.0;
        let auc = auc.max(1.0 - auc);
        if auc >= NULL_AUC_LIMIT {
            return Ok(Finding::reject(
                CheckId::Missingness,
                "Whether a feature is missing already tells the outcome.",
            )
            .with(format!("null_auc[{name}]"), auc));
        }
    }
    // The weakest of the reasons comes last: it needs no trace of the outcome in the values.
    for (name, frame) in Frame::all(evidence, "fb3.snapshot.") {
        let n = frame.sum("n")?;
        if n > 0.0 {
            return Ok(Finding::reject(
                CheckId::AvailabilityTime,
                "A feature holds the latest state of a joined row, and nothing says since when.",
            )
            .with(format!("undated_rows[{name}]"), n));
        }
    }
    Ok(passed)
}

/// Child rows that came after a row they belong to are a consequence of it at best. The claim may
/// have left them out by itself, so what counts is whether it needs them. In the repeated claim
/// each row has exactly the children that came at or before its own time.
///
/// P5-C2a-fix4 #5: only an exact repeat decides. If a key had more sets of known children than
/// the repeat tells apart, some rows lost children they knew, and if the claim could not be
/// repeated at all, nothing says whether it needs the late ones: both are undecided, whatever
/// the repeat shows. A repeat that holds only approximately never passes.
fn late_children(evidence: &EvidenceSet) -> Result<Option<Finding>, VerifyError> {
    for (name, frame) in Frame::all(evidence, "fb3.children.") {
        let (n, late) = (frame.sum("n")?, frame.sum("late")?);
        if late == 0.0 {
            continue;
        }
        let share = (format!("late_share[{name}]"), late / n);
        let answer = repeat(evidence, "fb3", &format!("known.{name}"), false)?;
        if answer == Answer::Weak {
            return Ok(Some(
                Finding::unresolved(
                    "Some related rows came after the row they belong to, and the claim is too \
                     weak to tell whether it needs them.",
                )
                .with(share.0, share.1),
            ));
        }
        // `mixed` is what earlier plans called it. Without either, exactness is not shown.
        let inexact = match ["inexact", "mixed"].into_iter().find(|c| frame.has(c)) {
            Some(column) => frame.sum(column)?,
            None => 1.0,
        };
        if inexact > 0.0 || answer == Answer::Unknown {
            let reason = if answer == Answer::Unknown {
                "Some related rows came after the row they belong to, and the claim could not be \
                 repeated without them."
            } else {
                "Some related rows came after the row they belong to, and rows of one key knew \
                 more different sets of them than the repeat tells apart, so it is not exact."
            };
            return Ok(Some(
                Finding::unresolved(reason)
                    .with(share.0, share.1)
                    .with(format!("inexact[{name}]"), inexact)
                    .changed(answer.change()),
            ));
        }
        if let Answer::Fails(change) = answer {
            return Ok(Some(
                Finding::reject(
                    CheckId::AvailabilityTime,
                    "The effect needs related rows that came only after the row they belong to.",
                )
                .with(share.0, share.1)
                .changed(Some(change)),
            ));
        }
    }
    Ok(None)
}

/// Entities that are copies of others count one observation several times. A few exist in any data,
/// on both sides of a claim. A group that mostly consists of them is not a sample.
fn copies(evidence: &EvidenceSet) -> Result<Option<Finding>, VerifyError> {
    let answer = repeat(evidence, "fb3", "single", false)?;
    let Some(change) = answer.change() else {
        return Ok(None);
    };
    let one_sided = change.least_kept() < 0.8 && change.kept[0].max(change.kept[1]) > 0.98;
    let gone = matches!(answer, Answer::Fails(_)) && change.least_kept() < 0.8;
    Ok((one_sided || gone).then(|| {
        Finding::reject(
            CheckId::EntityOverlap,
            "Many rows of one group are near-copies of others under another entity.",
        )
        .changed(Some(change))
    }))
}

/// `F` of the lack of fit of a line through group means, if it is too small for chance.
///
/// Means of `n` rows scatter around any true line by the variance within groups over `n`, so `F` is
/// about 1, and larger if groups differ in ways that the feature does not explain. It can only be
/// smaller if the feature knows the scatter itself.
fn lack_of_fit(frame: &Frame<'_>) -> Result<Option<f64>, VerifyError> {
    let read = |name: &str| frame.sum(name);
    let (groups, n) = (read("n_groups")?, read("n")?);
    if groups < 30.0 || n < 2.0 * groups {
        return Ok(None);
    }
    let (sum_x, sum_y) = (read("sum_x")?, read("sum_y")?);
    let between = read("between_y")? - sum_y * sum_y / n;
    let within = (read("sum_y2")? - read("between_y")?) / (n - groups);
    let (sxx, sxy) = (
        read("sum_x2")? - sum_x * sum_x / n,
        read("sum_xy")? - sum_x * sum_y / n,
    );
    if within <= 0.0 || sxx <= 0.0 {
        return Ok(None);
    }
    let df = groups - 2.0;
    let ratio = ((between - sxy * sxy / sxx) / df / within).max(0.0);
    let plain = between / (groups - 1.0) / within;
    // Wilson and Hilferty: the cube root of a chi-square over its df is close to normal.
    let slack = 2.0 / (9.0 * df);
    let z = (ratio.cbrt() - (1.0 - slack)) / slack.sqrt();
    // Groups that are alike beyond chance without the feature are odd for another reason.
    Ok((ratio < 0.75 && z < -4.0 && plain >= 0.8).then_some(ratio))
}

fn too_good(name: &str, power: f64) -> Finding {
    Finding::reject(
        CheckId::SingleFeaturePower,
        "One feature alone predicts the outcome almost perfectly.",
    )
    .with(format!("power[{name}]"), power)
}

/// AUC of a numeric feature for a binary outcome, `|ρ|` for any other. Either direction counts.
fn ranked_power(frame: &Frame<'_>) -> Result<f64, VerifyError> {
    let all = Cell {
        n: frame.sum("n")?,
        sum: frame.sum("sum_y")?,
        squares: frame.sum("sum_y2")?,
    };
    if !all.is_binary() {
        // A constant column has no correlation: `corr` is null, not 0, and says nothing.
        let rho = frame.optional_numbers("rho")?.first().copied().flatten();
        return Ok(rho.map_or(0.0, f64::abs));
    }
    let (pos, neg) = (all.sum, all.n - all.sum);
    if pos < 5.0 || neg < 5.0 {
        return Ok(0.0);
    }
    let auc = (frame.sum("rank_sum")? - pos * (pos + 1.0) / 2.0) / (pos * neg);
    Ok(auc.max(1.0 - auc))
}

fn levels(frame: &Frame<'_>) -> Result<Vec<Cell>, VerifyError> {
    Ok(frame
        .sums("n")?
        .into_iter()
        .zip(frame.sums("sum_y")?)
        .zip(frame.sums("sum_y2")?)
        .map(|((n, sum), squares)| Cell { n, sum, squares })
        .filter(|cell| cell.n > 0.0)
        .collect())
}

/// AUC of the best ordering of the levels, or the correlation ratio for a numeric outcome.
/// Meaningful only with at least 20 rows per level, because the order is fitted on the same rows.
fn level_power(levels: &[Cell]) -> f64 {
    let all: Cell = levels.iter().copied().collect();
    if levels.len() < 2 || all.n < 20.0 * levels.len() as f64 {
        return 0.0;
    }
    if !all.is_binary() {
        let mean = all.sum / all.n;
        let total = all.squares - all.sum * mean;
        let between = sum(levels.iter().map(|c| c.n * (c.sum / c.n - mean).powi(2)));
        return if total > 0.0 {
            (between / total).clamp(0.0, 1.0).sqrt()
        } else {
            0.0
        };
    }
    let (pos, neg) = (all.sum, all.n - all.sum);
    if pos < 5.0 || neg < 5.0 {
        return 0.0;
    }
    let mut order = levels.to_vec();
    order.sort_by(|a, b| (a.sum / a.n).total_cmp(&(b.sum / b.n)));
    let (mut below, mut area) = (0.0, 0.0);
    for cell in order {
        let negatives = cell.n - cell.sum;
        area += cell.sum * (below + negatives / 2.0);
        below += negatives;
    }
    area / (pos * neg)
}

/// `H(Y | X) / H(Y)` for a binary outcome with at least 20 rows per level on average.
fn entropy_left(levels: &[Cell]) -> Option<f64> {
    let all: Cell = levels.iter().copied().collect();
    if !all.is_binary() || all.n < 20.0 * levels.len() as f64 {
        return None;
    }
    let entropy = |c: &Cell| {
        let p = (c.sum / c.n).clamp(0.0, 1.0);
        let part = |p: f64| if p > 0.0 { -p * p.ln() } else { 0.0 };
        part(p) + part(1.0 - p)
    };
    let total = entropy(&all);
    (total > 0.0).then(|| sum(levels.iter().map(|c| c.n / all.n * entropy(c))) / total)
}

/// The outcome is a linear combination of the features: `R² > 0.999` from their correlations.
fn linear(evidence: &EvidenceSet) -> Result<Option<Finding>, VerifyError> {
    let Some((size, frame)) = Frame::all(evidence, "fb3.linear.").next() else {
        return Ok(None);
    };
    let k: usize = size
        .parse()
        .map_err(|_| invalid("evidence key `fb3.linear` has no size"))?;
    let all = Cell {
        n: frame.sum("n")?,
        sum: frame.sum("sum_y")?,
        squares: frame.sum("sum_y2")?,
    };
    // A binary outcome is judged by its AUC.
    if all.is_binary() || all.n < 10.0 * (k as f64 + 1.0) {
        return Ok(None);
    }
    let correlation = |i: usize, j: usize| match i.cmp(&j) {
        Ordering::Less => frame.sum(&format!("c{i}_{j}")),
        Ordering::Equal => Ok(1.0),
        Ordering::Greater => frame.sum(&format!("c{j}_{i}")),
    };
    let mut left = (0..=k)
        .map(|i| (0..=k).map(|j| correlation(i, j)).collect())
        .collect::<Result<Vec<Vec<f64>>, _>>()?;
    // R² = 1 - det(C) / det(C without the outcome): eliminate the features and read what is left
    // of the outcome's variance. A feature that the others already determine is skipped.
    for j in 1..=k {
        let pivot = left[j][j];
        if pivot < 1e-9 {
            continue;
        }
        let row = left[j].clone();
        for (i, other) in left.iter_mut().enumerate() {
            if i != j {
                let factor = other[j] / pivot;
                other
                    .iter_mut()
                    .zip(&row)
                    .for_each(|(v, r)| *v -= factor * r);
            }
        }
    }
    let r_squared = (1.0 - left[0][0]).clamp(0.0, 1.0);
    // The bound of a 95% interval, so that a small sample cannot reach the limit by luck.
    let slack = Z95 * (1.0 - r_squared) * 2.0 / all.n.sqrt();
    Ok((r_squared - slack > EXACT_FIT).then(|| {
        Finding::reject(
            CheckId::Tautology,
            "The outcome is an exact linear combination of the features.",
        )
        .with("r_squared", r_squared)
    }))
}
