//! Statistics, falsifiers, grounding, rewards, MILP and conformal calibration.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use localrsi_types::{
    data::{OntologyGraph, VisibleSchema},
    error::{LocalRsiError, VerifyError},
    id::HypothesisId,
    num::{FiniteF64, UnitF64},
    verify::*,
};

#[doc(hidden)]
pub mod link_check;

/// Implements [`Verifier`] and [`Analytics`]. Stateless.
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardVerifier;

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

impl Verifier for StandardVerifier {
    fn test(
        &self,
        _registration: &Registration,
        _claim: &Claim,
        _sample: &TestSample,
    ) -> Result<TestResult, VerifyError> {
        Err(todo("Verifier::test").into())
    }

    fn plan_evidence(
        &self,
        _claim: &Claim,
        _schema: &VisibleSchema,
        _ontology: &OntologyGraph,
        _proposals: &[CheckSpec],
    ) -> Result<EvidencePlan, VerifyError> {
        Err(todo("Verifier::plan_evidence").into())
    }

    fn falsify(
        &self,
        _registration: &Registration,
        _claim: &Claim,
        _evidence: &EvidenceSet,
    ) -> Result<FalsificationReport, VerifyError> {
        Err(todo("Verifier::falsify").into())
    }

    fn ground(
        &self,
        _text: &str,
        _finding: Option<HypothesisId>,
        _values: &[GroundedValue],
    ) -> Result<GroundingReport, VerifyError> {
        Err(todo("Verifier::ground").into())
    }

    fn reward(
        &self,
        _outcome: &TrajectoryOutcome,
        _policy: &RewardPolicy,
    ) -> Result<RewardBreakdown, VerifyError> {
        Err(todo("Verifier::reward").into())
    }

    fn skeptic_reward(&self, _outcome: &SkepticOutcome) -> Result<SkepticReward, VerifyError> {
        Err(todo("Verifier::skeptic_reward").into())
    }

    fn certify(&self, _input: &CertificationInput<'_>) -> Result<Certification, VerifyError> {
        Err(todo("Verifier::certify").into())
    }
}

impl Analytics for StandardVerifier {
    fn mix_rate(&self, _segments: &[SegmentTotals]) -> Result<MixRateAttribution, VerifyError> {
        Err(todo("Analytics::mix_rate").into())
    }

    fn conformal_quantile(
        &self,
        _calibration: &CalibrationSet,
        _coverage: UnitF64,
    ) -> Result<FiniteF64, VerifyError> {
        Err(todo("Analytics::conformal_quantile").into())
    }

    fn solve_milp(&self, _problem: &MilpProblem) -> Result<MilpOutcome, VerifyError> {
        Err(todo("Analytics::solve_milp").into())
    }
}

/// AT-02. Exact for up to 12 drivers, seeded antithetic sampling above that.
pub fn shapley(
    _metric: &(dyn Fn(&[f64]) -> f64 + Sync),
    _before: &[FiniteF64],
    _after: &[FiniteF64],
    _seed: u64,
) -> Result<ShapleyAttribution, VerifyError> {
    Err(todo("shapley").into())
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShapleyAttribution {
    pub contributions: Vec<FiniteF64>,
    /// `None` when enumerated exactly.
    pub standard_error: Option<FiniteF64>,
}
