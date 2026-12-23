//! Statistics, falsifiers, grounding, rewards, MILP and conformal calibration.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use localrsi_types::{
    data::{OntologyGraph, QueryFingerprint, QueryResult, VisibleSchema},
    error::VerifyError,
    id::HypothesisId,
    num::{FiniteF64, UnitF64},
    verify::*,
};

mod attribution;
mod conformal;
mod exact;
mod falsify;
mod grounding;
#[doc(hidden)]
pub mod link_check;
mod math;
mod milp;
mod multiplicity;
mod names;
mod reward;
mod roles;
mod stats;
#[cfg(test)]
mod testing;

pub use attribution::{
    DimensionRank, ShapleyAttribution, rank_dimensions, shapley, volume_and_rate,
};
pub use falsify::{NaiveForecast, best_naive_forecast, vault_checks};
pub use multiplicity::{Candidate, Look, adjust, discovery_screen, select_finalists};
pub use reward::{HoldoutError, holdout_source};
pub use roles::ROW_COUNT;
pub use stats::{check_independence, gini, required_resamples, wilson_interval};

/// Implements [`Verifier`] and [`Analytics`]. Stateless.
///
/// There is no way to a p-value that skips the count of hypotheses (MT-03). With a registration:
///
/// ```
/// use localrsi_types::{error::VerifyError, verify::*};
/// use localrsi_verifier::StandardVerifier;
///
/// fn p_value(
///     registration: &Registration,
///     claim: &Claim,
///     sample: &TestSample,
/// ) -> Result<TestResult, VerifyError> {
///     StandardVerifier.test(registration, claim, sample)
/// }
/// ```
///
/// Without one the same call does not compile, and the tests themselves are private:
///
/// ```compile_fail,E0061
/// use localrsi_types::{error::VerifyError, verify::*};
/// use localrsi_verifier::StandardVerifier;
///
/// fn p_value(claim: &Claim, sample: &TestSample) -> Result<TestResult, VerifyError> {
///     StandardVerifier.test(claim, sample)
/// }
/// ```
///
/// ```compile_fail,E0603
/// use localrsi_verifier::stats::run;
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardVerifier;

/// The claim is the one that was counted toward M.
fn registered(registration: &Registration, claim: &Claim) -> Result<(), VerifyError> {
    if multiplicity::claim_hash(claim)? == registration.claim_hash {
        Ok(())
    } else {
        Err(VerifyError::EvidenceMismatch {
            hypothesis: registration.hypothesis_id,
        })
    }
}

impl Verifier for StandardVerifier {
    fn check_roles(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
    ) -> Result<(), VerifyError> {
        roles::check(claim, sealed, schema, ontology)
    }

    fn independence_query(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
    ) -> Result<Option<EvidenceQuery>, VerifyError> {
        falsify::independence(claim, sealed, schema, ontology)
    }

    fn check_independence(&self, counts: &QueryResult) -> Result<(), VerifyError> {
        falsify::check_independence(counts)
    }

    fn test(
        &self,
        registration: &Registration,
        claim: &Claim,
        sample: &TestSample,
    ) -> Result<TestResult, VerifyError> {
        registered(registration, claim)?;
        stats::run(
            registration.hypothesis_id,
            claim.test,
            claim.direction,
            sample,
        )
    }

    fn plan_evidence(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
        proposals: &[CheckSpec],
    ) -> Result<EvidencePlan, VerifyError> {
        falsify::plan(claim, sealed, schema, ontology, proposals)
    }

    fn falsify(
        &self,
        registration: &Registration,
        claim: &Claim,
        evidence: &EvidenceSet,
    ) -> Result<FalsificationReport, VerifyError> {
        registered(registration, claim)?;
        falsify::falsify(registration, claim, evidence)
    }

    fn ground(
        &self,
        text: &str,
        finding: Option<HypothesisId>,
        values: &[GroundedValue],
        names: &[String],
    ) -> Result<GroundingReport, VerifyError> {
        grounding::ground(text, finding, values, names)
    }

    fn reward(
        &self,
        outcome: &TrajectoryOutcome,
        policy: &RewardPolicy,
    ) -> Result<RewardBreakdown, VerifyError> {
        reward::reward(outcome, policy)
    }

    fn skeptic_reward(&self, outcome: &SkepticOutcome) -> Result<SkepticReward, VerifyError> {
        reward::skeptic_reward(outcome)
    }

    fn vault_tests(
        &self,
        frozen: &FrozenFinalists,
        m_prior: u64,
        uses_prior: u64,
    ) -> Result<Vec<Option<StatTest>>, VerifyError> {
        multiplicity::vault_tests(frozen, m_prior, uses_prior)
    }

    fn certify(&self, input: &CertificationInput<'_>) -> Result<Certification, VerifyError> {
        multiplicity::certify(input)
    }
}

impl Analytics for StandardVerifier {
    fn mix_rate(&self, segments: &[SegmentTotals]) -> Result<MixRateAttribution, VerifyError> {
        attribution::mix_rate(segments)
    }

    fn conformal_quantile(
        &self,
        calibration: &CalibrationSet,
        coverage: UnitF64,
    ) -> Result<FiniteF64, VerifyError> {
        conformal::quantile(calibration, coverage)
    }

    fn solve_milp(&self, problem: &MilpProblem) -> Result<MilpOutcome, VerifyError> {
        milp::solve(problem)
    }
}
