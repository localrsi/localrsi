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

use std::collections::BTreeMap;

use localrsi_types::{
    error::VerifyError,
    id::{ContentHash, HypothesisId},
    num::FiniteF64,
    redact::Redacted,
    schema,
    verify::*,
};

pub use baseline::{NaiveForecast, best_naive_forecast};
pub(crate) use plan::plan;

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

/// The claim counts rows and has no outcome column.
fn is_volume(claim: &Claim) -> bool {
    let lineage = &claim.lineage;
    lineage.measure == "*" || lineage.entity_key.contains(&lineage.measure)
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
    let results = FalsifierKind::ALL
        .into_iter()
        .map(|falsifier| {
            let finding = check(falsifier, registration.hypothesis_id, claim, evidence)?;
            Ok(result(falsifier, finding, evidence))
        })
        .collect::<Result<Vec<_>, VerifyError>>()?;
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
