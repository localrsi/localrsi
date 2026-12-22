//! FB-5: effects that hang on a few entities or on the exact window.

use localrsi_types::{error::VerifyError, verify::*};

use super::{
    Finding,
    etl::History,
    evidence::{Cell, Exposure, Frame, Levels, by_level, cells, contrast},
    is_volume,
};

const MIN_ENTITIES: f64 = 30.0;
const LN_P_05: f64 = -2.995_732_273_553_991;

pub(super) fn check(claim: &Claim, evidence: &EvidenceSet) -> Result<Finding, VerifyError> {
    let lineage = &claim.lineage;
    let mut finding =
        Finding::pass("The effect does not depend on a few entities or on the exact window.");
    if is_volume(claim) {
        return Ok(Finding::not_applicable(
            "A row count has no entity outcomes to remove.",
        ));
    }
    if lineage.features.is_empty() && lineage.window.is_none() {
        return Ok(Finding::unresolved(
            "The claim names no exposure: neither a feature nor a window.",
        ));
    }
    let frame = Frame::get(evidence, "fb5.entities")?;
    if frame.truncated() {
        return Ok(Finding::unresolved("The exposure has too many levels."));
    }
    let rows = cells(&frame)?;
    let (entities, top) = (frame.numbers("entities")?, frame.numbers("is_top")?);
    let Some((exposure, full)) = Exposure::strongest(&by_level(rows.iter().cloned())) else {
        return Ok(Finding::unresolved(
            "The exposure has fewer than two levels with data.",
        ));
    };
    let count = |exposed: bool| {
        rows.iter()
            .zip(&entities)
            .filter(|((levels, _), _)| exposure.holds(levels) == exposed)
            .map(|(_, n)| *n)
            .sum::<f64>()
    };
    let fewest = count(true).min(count(false));
    finding = finding.with("entities_smaller_arm", fewest);
    if fewest < MIN_ENTITIES {
        return Ok(Finding::reject(
            CheckId::Underpowered,
            "One side of the comparison has fewer than 30 entities.",
        )
        .with("entities_smaller_arm", fewest));
    }
    if full.ln_p <= LN_P_05 {
        let kept: Vec<(Levels, Cell)> = rows
            .iter()
            .zip(&top)
            .filter(|(_, top)| **top == 0.0)
            .map(|(row, _)| row.clone())
            .collect();
        let (a, b) = exposure.split(kept.iter().map(|(l, c)| (l, *c)));
        let holds =
            contrast(a, b).is_some_and(|w| w.t.signum() == full.t.signum() && w.ln_p <= LN_P_05);
        let (all_a, all_b) = exposure.split(rows.iter().map(|(l, c)| (l, *c)));
        let (before, after) = (
            all_a.arm().mean - all_b.arm().mean,
            a.arm().mean - b.arm().mean,
        );
        // A few entities that carry three quarters of an effect carry the finding, even if the rest
        // is still significant.
        if !holds || after.abs() < 0.25 * before.abs() {
            return Ok(Finding::reject(
                CheckId::OutlierDriven,
                "The effect goes away without the 1% most influential entities.",
            )
            .with("effect", before)
            .with("effect_without_top", after));
        }
        finding = finding
            .with("effect", before)
            .with("effect_without_top", after);
    }
    if lineage.window.is_some()
        && lineage.event_time.is_some()
        && History::read(claim, evidence)?.stable_window() == Some(false)
    {
        return Ok(Finding::reject(
            CheckId::WindowSensitive,
            "The effect changes its sign when the window moves by one partition.",
        ));
    }
    Ok(finding)
}
