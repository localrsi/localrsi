//! The falsification battery of `05` section 6.
//!
//! [`plan`] writes the queries, a caller runs them, and [`falsify`] decides from the results
//! alone. Nothing here depends on a model.
//!
//! # The contrast
//!
//! A claim's own SQL cannot be cut by another column without parsing it, so the battery rebuilds
//! the comparison from `ClaimLineage`: the exposure is a condition on at most two `features`, or
//! "inside the window" if there are none. Which condition the claim used is not recorded, so the
//! battery takes the one with the strongest effect, which is the one an analyst would report.
//!
//! Suspicious rows are the exception: the claim's own query runs over a table without them, which
//! takes no parsing ([`repeat`]).
//!
//! # Ontology notes
//!
//! `OntologyMeasure::inference.evidence` may carry `determined_after_exposure`, which keeps a
//! column out of the strata (FB-2, a consequence of the exposure must not be adjusted for), and
//! `confirmed_legitimate`, which exempts a feature from the single-feature power test (FB-3).

mod baseline;
mod etl;
mod evidence;
mod fragility;
mod leakage;
mod plan;
mod repeat;
mod simpson;
mod timeline;

use std::collections::BTreeMap;

use localrsi_types::{
    error::VerifyError,
    id::{ContentHash, HypothesisId},
    num::FiniteF64,
    redact::Redacted,
    schema,
    verify::*,
};

pub(crate) use baseline::forecast_losses;
pub use baseline::{NaiveForecast, best_naive_forecast};
pub(crate) use plan::{INDEPENDENCE_KEY, independence, plan};

/// ST-21 on the result of [`independence`]: more than 1.2 rows per entity are not independent
/// rows, over all groups or inside one of them (P2-H3). Nor may the claim report more rows than
/// have a value, or successes that are not 0 or 1. A result without its two counts, or with
/// nulls, is an error.
pub(crate) fn check_independence(
    counts: &localrsi_types::data::QueryResult,
) -> Result<(), VerifyError> {
    let refuse = |reason: &str| {
        Err(VerifyError::ClaimRoles {
            reason: reason.to_owned(),
        })
    };
    let frame = evidence::Frame::of(counts);
    let one = |column: &str| -> Result<u64, VerifyError> {
        match frame.optional_numbers(column)?.as_slice() {
            [Some(value)] if *value >= 0.0 && value.fract() == 0.0 => Ok(*value as u64),
            _ => Err(crate::math::invalid(format!(
                "the independence count `{column}` is not one whole number"
            ))),
        }
    };
    let optional = |column: &str| {
        if frame.has(column) {
            one(column)
        } else {
            Ok(0)
        }
    };
    let (rows, entities) = (one("n")?, one("entities")?);
    if optional("claimed")? > rows {
        return refuse(
            "`n` counts rows without a label or a value; use count of the measured column, or \
             leave those rows out in WHERE",
        );
    }
    if optional("other")? > 0 {
        return refuse("`successes` adds up values that are not 0 or 1, so it is no count");
    }
    if rows == 0 {
        // No rows, no repetition. The test itself finds the sample too small.
        return Ok(());
    }
    crate::stats::check_independence(rows, entities)?;
    if frame.has("crowded") {
        let rows_per_entity = frame.numbers("crowded")?.first().copied().unwrap_or(0.0);
        if rows_per_entity > crate::stats::MAX_ROWS_PER_ENTITY {
            return Err(VerifyError::PseudoReplication { rows_per_entity });
        }
    }
    Ok(())
}

/// What one falsifier concluded.
#[derive(Debug)]
struct Finding {
    applicable: bool,
    verdict: Verdict,
    metrics: BTreeMap<String, FiniteF64>,
    explanation: &'static str,
}

impl Finding {
    fn pass(explanation: &'static str) -> Self {
        Self {
            applicable: true,
            verdict: Verdict::Pass,
            metrics: BTreeMap::new(),
            explanation,
        }
    }

    fn not_applicable(explanation: &'static str) -> Self {
        Self {
            applicable: false,
            ..Self::pass(explanation)
        }
    }

    fn reject(check: CheckId, explanation: &'static str) -> Self {
        Self {
            verdict: Verdict::Reject { check },
            ..Self::pass(explanation)
        }
    }

    /// The effect of a claim before and after a repair.
    fn changed(self, change: Option<repeat::Change>) -> Self {
        let Some(change) = change else {
            return self;
        };
        self.with("claim_effect", change.before)
            .with("claim_effect_repaired", change.after.unwrap_or(f64::NAN))
            .with("rows_kept", change.least_kept())
    }

    fn unresolved(explanation: &'static str) -> Self {
        Self {
            verdict: Verdict::Unresolved {
                reason: explanation.to_owned(),
            },
            ..Self::pass(explanation)
        }
    }

    /// Values that are not finite are left out: a metric describes, it never decides.
    fn with(mut self, name: impl Into<String>, value: f64) -> Self {
        if let Ok(value) = FiniteF64::new(value) {
            self.metrics.insert(name.into(), value);
        }
        self
    }
}

const NOTHING_APPLIED: &str = "No falsifier applies to this claim, so nothing was checked.";

/// The claim counts rows and has no outcome column. No other measure may say so: an outcome that
/// is called the entity key would switch the batteries off.
fn is_volume(claim: &Claim) -> bool {
    claim.lineage.measure == crate::roles::ROW_COUNT
}

fn is_predictive(claim: &Claim) -> bool {
    matches!(claim.test, StatTest::PairedSkill { .. })
}

fn check(
    falsifier: FalsifierKind,
    hypothesis: HypothesisId,
    claim: &Claim,
    evidence: &EvidenceSet,
) -> Result<Finding, VerifyError> {
    // An outcome of related rows was folded as "any of them is 1". With another value in it, no
    // number of any battery means anything.
    if let Ok(frame) = evidence::Frame::get(evidence, plan::DOMAIN_KEY) {
        let other = frame.sum("other")?;
        if other > 0.0 {
            return Ok(Finding::unresolved(
                "The outcome of the related rows has values that are not 0 or 1.",
            )
            .with("values_outside_domain", other));
        }
    }
    let ordered = matches!(
        falsifier,
        FalsifierKind::EtlOutage | FalsifierKind::NaiveBaseline
    );
    if ordered
        && is_predictive(claim)
        && let Some(finding) = baseline::chronology(evidence)?
    {
        return Ok(finding);
    }
    match falsifier {
        FalsifierKind::EtlOutage => etl::check(claim, evidence),
        FalsifierKind::SimpsonParadox => simpson::check(claim, evidence),
        FalsifierKind::Leakage => leakage::check(claim, evidence),
        FalsifierKind::NaiveBaseline => baseline::check(hypothesis, claim, evidence),
        FalsifierKind::Fragility => fragility::check(claim, evidence),
    }
}

fn prefix(falsifier: FalsifierKind) -> &'static str {
    match falsifier {
        FalsifierKind::EtlOutage => "fb1.",
        FalsifierKind::SimpsonParadox => "fb2.",
        FalsifierKind::Leakage => "fb3.",
        FalsifierKind::NaiveBaseline => "fb4.",
        FalsifierKind::Fragility => "fb5.",
    }
}

/// Queries around the claim's own text. Its shape is known, but not whether an engine takes it as
/// a subquery, so without them the rest of the battery decides, on both sides of the split.
fn is_optional(key: &str) -> bool {
    key.starts_with("fb1.claim.")
}

fn result(falsifier: FalsifierKind, finding: Finding, evidence: &EvidenceSet) -> FalsifierResult {
    let query_receipts: Vec<ContentHash> = evidence
        .iter()
        .filter(|(key, _)| key.starts_with(prefix(falsifier)))
        .map(|(_, result)| result.receipt.result_hash)
        .collect();
    FalsifierResult {
        falsifier,
        applicable: finding.applicable,
        verdict: finding.verdict,
        metrics: finding.metrics,
        explanation: Redacted::literal(finding.explanation),
        query_receipts,
    }
}

/// All five batteries on Discovery evidence.
pub(crate) fn falsify(
    registration: &Registration,
    claim: &Claim,
    evidence: &EvidenceSet,
) -> Result<FalsificationReport, VerifyError> {
    let mut results = FalsifierKind::ALL
        .into_iter()
        .map(|falsifier| {
            let finding = check(falsifier, registration.hypothesis_id, claim, evidence)?;
            Ok(result(falsifier, finding, evidence))
        })
        .collect::<Result<Vec<_>, VerifyError>>()?;
    // A claim that no falsifier could examine has not survived anything (P2-C1).
    if results.iter().all(|line| !line.applicable) {
        for line in &mut results {
            line.verdict = Verdict::Unresolved {
                reason: NOTHING_APPLIED.to_owned(),
            };
            line.explanation = Redacted::literal(NOTHING_APPLIED);
        }
    }
    Ok(FalsificationReport {
        schema_version: schema::FALSIFICATION_REPORT,
        hypothesis_id: registration.hypothesis_id,
        claim_hash: registration.claim_hash,
        survived: results.iter().all(|r| r.verdict == Verdict::Pass),
        results,
    })
}

/// FB-1 and FB-2 on Vault evidence. A missing result blocks the finalist and not the others.
pub(crate) fn on_vault(
    claim: &Claim,
    plan: &EvidencePlan,
    evidence: &EvidenceSet,
) -> Result<Vec<FalsifierResult>, VerifyError> {
    const MISSING: &str = "A Vault query of the frozen plan has no result.";
    FalsifierKind::ALL
        .into_iter()
        .filter(|falsifier| falsifier.reruns_on_vault())
        .map(|falsifier| {
            let complete = plan
                .queries
                .iter()
                .filter(|query| query.falsifier == falsifier)
                .all(|query| is_optional(&query.key) || evidence.contains_key(&query.key));
            let finding = if complete {
                // Neither of the two draws random numbers, so no hypothesis enters.
                match check(falsifier, HypothesisId([0; 16]), claim, evidence) {
                    Err(VerifyError::MissingEvidence { .. }) => Finding::unresolved(MISSING),
                    other => other?,
                }
            } else {
                Finding::unresolved(MISSING)
            };
            Ok(result(falsifier, finding, evidence))
        })
        .collect()
}

/// The part of a plan that is frozen with a finalist and runs again on the Vault.
#[must_use]
pub fn vault_checks(plan: &EvidencePlan) -> EvidencePlan {
    EvidencePlan {
        claim_hash: plan.claim_hash,
        queries: plan
            .queries
            .iter()
            .filter(|query| query.falsifier.reruns_on_vault())
            .cloned()
            .collect(),
    }
}

#[cfg(test)]
mod tests;
