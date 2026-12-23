//! Statistical tests, falsifiers, grounding, reward and vault certification.
//!
//! Formulas, thresholds and reference vectors: spec `05`.

use std::{collections::BTreeMap, fmt};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    data::{
        OntologyGraph, QueryFingerprint, QueryResult, TableRef, VaultEvidence, VaultIsolation,
        VisibleSchema,
    },
    error::{SwarmError, VerifyError},
    id::{ContentHash, HypothesisId, RunId},
    num::{ExactDecimal, FiniteF64, PValue, UnitF64},
    redact::Redacted,
    sandbox::TransformSpec,
    time::UnixMillis,
};

// ---------------------------------------------------------------- claims and tests

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum StatTest {
    WelchT,
    TwoProportionZ,
    ChiSquare,
    FisherExact,
    MannWhitneyU,
    Spearman,
    Pearson,
    /// Slope of the first regressor, HC3 errors. The other regressors are controls.
    OlsSlope,
    Permutation {
        resamples: u32,
        seed: u64,
    },
    /// Paired bootstrap of `baseline_loss - model_loss`, for predictive claims (FB-4). Both
    /// losses are computed by the verifier: the claim gives outcomes and predictions only.
    PairedSkill {
        resamples: u32,
        seed: u64,
    },
}

/// The result columns a measurement query must return, by exact name and order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleShape {
    /// `grp TEXT, n BIGINT, mean DOUBLE, variance DOUBLE`; two rows. Welch t.
    GroupedMoments,
    /// `grp TEXT, n BIGINT, successes BIGINT`; two rows. Two-proportion z.
    GroupedCounts,
    /// `row_label TEXT, col_label TEXT, n BIGINT`. Chi-square, Fisher.
    Contingency,
    /// `grp TEXT, value DOUBLE`; two groups. Mann-Whitney U, permutation, Welch t.
    GroupedValues,
    /// `x DOUBLE, y DOUBLE`. Spearman, Pearson.
    Pairs,
    /// `y DOUBLE, x1 DOUBLE, ..., xk DOUBLE`, `1 <= k <= 32`. OLS slope of `x1`.
    Design,
    /// `block TEXT, outcome DOUBLE, prediction DOUBLE`. Paired skill. A block is a period of the
    /// event time, and its label is the date, timestamp or month of that period, or its number.
    /// The verifier orders the blocks by what the labels say, checks them against the event time,
    /// and scores the prediction against the best naive forecast from earlier blocks only
    /// (`05` section 6.4, P2-H4).
    PairedLosses,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Less,
    Greater,
    TwoSided,
}

/// Unbiased moments of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    pub n: u64,
    pub mean: FiniteF64,
    pub variance: FiniteF64,
}

/// Test input. In-memory only: it may hold vault values, so it implements neither
/// `Serialize` nor a value-printing `Debug`.
///
/// Group `a` is the smaller `grp` in byte order; effects are `a` minus `b`.
#[derive(Clone, PartialEq)]
pub enum TestSample {
    Moments {
        a: Moments,
        b: Moments,
    },
    /// `(n, successes)` per group.
    Counts {
        a: (u64, u64),
        b: (u64, u64),
    },
    /// Row-major.
    Contingency {
        rows: u32,
        cols: u32,
        counts: Vec<u64>,
    },
    Values {
        a: Vec<FiniteF64>,
        b: Vec<FiniteF64>,
    },
    Pairs {
        x: Vec<FiniteF64>,
        y: Vec<FiniteF64>,
    },
    Design {
        y: Vec<FiniteF64>,
        regressors: Vec<Vec<FiniteF64>>,
    },
    /// `block[i]` is the label of row `i` as the query returned it. Rows without a label are left
    /// out. Whoever builds the sample does not order them: the verifier does.
    PairedLosses {
        block: Vec<String>,
        outcome: Vec<FiniteF64>,
        prediction: Vec<FiniteF64>,
    },
}

impl fmt::Debug for TestSample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Moments { .. } => "TestSample::Moments(..)",
            Self::Counts { .. } => "TestSample::Counts(..)",
            Self::Contingency { .. } => "TestSample::Contingency(..)",
            Self::Values { .. } => "TestSample::Values(..)",
            Self::Pairs { .. } => "TestSample::Pairs(..)",
            Self::Design { .. } => "TestSample::Design(..)",
            Self::PairedLosses { .. } => "TestSample::PairedLosses(..)",
        })
    }
}

/// What the claim measures. Runs unchanged on Discovery, the inner holdout and the vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Measurement {
    pub sql: Redacted<String>,
    /// Applied to the query result before it is read as `shape`.
    pub transform: Option<TransformSpec>,
    pub shape: SampleShape,
}

/// Column roles the falsifiers need. Validated against the catalog at registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimLineage {
    pub entity: TableRef,
    pub entity_key: Vec<String>,
    pub measure: String,
    pub features: Vec<String>,
    pub event_time: Option<String>,
    /// Half-open interval the claim talks about.
    pub window: Option<(UnixMillis, UnixMillis)>,
}

/// Smallest effect worth reporting (MT-10). Always a positive magnitude.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "unit", rename_all = "snake_case")]
pub enum MinEffect {
    /// Fraction of the baseline group's value. Default 0.01.
    Relative { value: FiniteF64 },
    /// Standard deviations. Default 0.1 where a relative change has no meaning.
    Standardized { value: FiniteF64 },
    /// In the unit of the test's effect.
    Absolute { value: FiniteF64 },
}

/// A complete, testable statement, fixed at registration.
///
/// `claim_hash = of_json("localrsi.claim.v1", claim)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    pub statement: Redacted<String>,
    pub lineage: ClaimLineage,
    pub measurement: Measurement,
    pub test: StatTest,
    pub direction: Direction,
    pub min_effect: MinEffect,
}

/// Proof that a hypothesis was counted toward M before it was tested (FR-044, MT-03).
/// Obtained from `RunStore::register_hypothesis`. It carries no position: the order of
/// registration depends on timing and must not enter a hash (NFR-029).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registration {
    pub hypothesis_id: HypothesisId,
    pub claim_hash: ContentHash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectKind {
    MeanDifference,
    RiskDifference,
    CramersV,
    OddsRatio,
    RankBiserial,
    SpearmanRho,
    PearsonR,
    Slope,
    /// `1 - model loss / baseline loss`.
    Skill,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Effect {
    pub kind: EffectKind,
    pub value: FiniteF64,
    pub ci95_low: FiniteF64,
    pub ci95_high: FiniteF64,
    /// `value / |value of group b|`, when group `b` has a non-zero value.
    pub relative: Option<FiniteF64>,
    /// Hedges g for mean differences.
    pub standardized: Option<FiniteF64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestWarning {
    /// More than 20% of rows were dropped as null (NUM-07).
    ManyNulls,
    PerfectCorrelation,
    /// HC3 is undefined at leverage 1, so classical errors were used.
    ClassicalErrors,
    /// Expected counts were too small; Fisher or a permutation test ran instead.
    SmallExpectedCounts,
}

/// Every field NUM-08 asks for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestResult {
    /// The test that ran. Differs from the claim's only with `SmallExpectedCounts`.
    pub test: StatTest,
    pub direction: Direction,
    pub n: u64,
    pub nulls_dropped: u64,
    pub statistic: FiniteF64,
    pub df: Option<FiniteF64>,
    pub p: PValue,
    /// `None` when undefined, e.g. an odds ratio with an empty margin.
    pub effect: Option<Effect>,
    pub warnings: Vec<TestWarning>,
    pub input_hash: ContentHash,
}

// ---------------------------------------------------------------- falsification

/// The five batteries of spec `05` §6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FalsifierKind {
    EtlOutage,
    SimpsonParadox,
    Leakage,
    NaiveBaseline,
    Fragility,
}

impl FalsifierKind {
    pub const ALL: [Self; 5] = [
        Self::EtlOutage,
        Self::SimpsonParadox,
        Self::Leakage,
        Self::NaiveBaseline,
        Self::Fragility,
    ];

    /// FB-1 and FB-2 run again on vault rows inside the gate.
    #[must_use]
    pub const fn reruns_on_vault(self) -> bool {
        matches!(self, Self::EtlOutage | Self::SimpsonParadox)
    }
}

/// The single check that rejected a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckId {
    // FB-1
    RowCountCliff,
    MissingPartition,
    NullSpike,
    DuplicateSurge,
    // FB-2
    SignReversal,
    Confounded,
    // FB-3
    AvailabilityTime,
    WindowOverlap,
    SingleFeaturePower,
    Determinism,
    Missingness,
    Identity,
    EntityOverlap,
    Tautology,
    // FB-4
    BelowBaseline,
    TrivialTask,
    // FB-5
    OutlierDriven,
    Underpowered,
    WindowSensitive,
}

/// What a Skeptic may propose. The battery decides; prose has no effect.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckSpec {
    pub falsifier: FalsifierKind,
    /// At most two columns, for `SimpsonParadox`.
    #[serde(default)]
    pub strata: Vec<String>,
    /// For `EtlOutage` and `Fragility`.
    #[serde(default)]
    pub window: Option<(UnixMillis, UnixMillis)>,
}

/// A query the verifier wants run. The verifier itself holds no data handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceQuery {
    pub key: String,
    pub falsifier: FalsifierKind,
    pub sql: Redacted<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidencePlan {
    pub claim_hash: ContentHash,
    /// Sorted by `key`.
    pub queries: Vec<EvidenceQuery>,
}

/// Results keyed by [`EvidenceQuery::key`].
pub type EvidenceSet = BTreeMap<String, QueryResult>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    /// Final.
    Reject {
        check: CheckId,
    },
    /// The data cannot answer. Blocks certification and is listed separately.
    Unresolved {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FalsifierResult {
    pub falsifier: FalsifierKind,
    /// `false` when the battery has no meaning for the claim, e.g. FB-4 for a claim that
    /// predicts nothing. The verdict is then `Pass`, and the report says the check did not run.
    pub applicable: bool,
    #[serde(flatten)]
    pub verdict: Verdict,
    /// Named statistics behind the verdict, e.g. `row_count_ratio`.
    pub metrics: BTreeMap<String, FiniteF64>,
    /// Built from a fixed template, never by a model.
    pub explanation: Redacted<String>,
    pub query_receipts: Vec<ContentHash>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FalsificationReport {
    pub schema_version: u32,
    pub hypothesis_id: HypothesisId,
    pub claim_hash: ContentHash,
    /// Exactly one entry per [`FalsifierKind`], in enum order.
    pub results: Vec<FalsifierResult>,
    /// Every verdict is `Pass`.
    pub survived: bool,
}

// ---------------------------------------------------------------- grounding

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NumberUnit {
    Plain,
    Percent,
    PercentPoint,
    /// ISO 4217.
    Currency {
        code: String,
    },
    PValue,
    /// Epoch milliseconds.
    Date,
}

/// A number that a report may cite, with the receipt that produced it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedValue {
    /// Receipt field, e.g. `n_regions`. Small integers must share a token with it (GR-05).
    pub label: String,
    pub value: FiniteF64,
    pub unit: NumberUnit,
    /// `None` for run-level values. A number matches only its own finding's values (GR-04).
    pub finding: Option<HypothesisId>,
    pub receipt: ContentHash,
    /// The other half of a `(numerator, denominator)` pair, by label (GR-11).
    pub denominator: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericCitation {
    /// Text as written, e.g. `$4.75M`, `3.75e-7`, `9/25`.
    pub raw: String,
    pub byte_offset: u64,
    /// `None` when the form is ambiguous, which counts as ungrounded.
    pub parsed: Option<ExactDecimal>,
    pub unit: NumberUnit,
    /// Matching receipts at the printed precision, two for a derived number (GR-07).
    /// Empty is ungrounded.
    pub receipts: Vec<ContentHash>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundingReport {
    pub schema_version: u32,
    pub text_hash: ContentHash,
    pub citations: Vec<NumericCitation>,
    pub grounded: u64,
    pub total: u64,
}

impl GroundingReport {
    /// Every number has a receipt, and there is at least one. A text in which no number was found
    /// proves nothing (P2-M6).
    #[must_use]
    pub const fn is_fully_grounded(&self) -> bool {
        self.total > 0 && self.grounded == self.total
    }
}

// ---------------------------------------------------------------- reward

/// Where the training `r_vault` term came from. The Sealed Vault is not expressible (FR-074).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum HoldoutSource {
    /// `Partition::InnerHoldout { fold }` of the split `split_hash`.
    InnerHoldout { split_hash: ContentHash, fold: u8 },
    /// A generated database with planted truth.
    Synthetic { database_hash: ContentHash },
}

/// The claim's frozen test on the inner holdout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HoldoutScore {
    pub source: HoldoutSource,
    pub p: PValue,
    pub direction_matches: bool,
    /// Hypotheses this trajectory registered (`M_tau`).
    pub trajectory_hypotheses: u64,
}

/// How a trajectory ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum TrajectoryDecision {
    Abstained,
    /// The claimed hypothesis was already in the archive (RW-02).
    Repeated,
    Claimed {
        numbers_total: u32,
        numbers_matched: u32,
        /// One per [`FalsifierKind`], in enum order, including any Skeptic proposal.
        verdicts: Vec<Verdict>,
        holdout: HoldoutScore,
    },
}

/// Verifier-observed facts about one finished trajectory. No text is interpreted (RW-08).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryOutcome {
    pub transcript_hash: ContentHash,
    /// Excludes memo hits and duplicates.
    pub distinct_queries: u32,
    /// Rejected by the guard or failed in the database, among `distinct_queries`.
    pub failed_queries: u32,
    pub actions: u32,
    pub valid_actions: u32,
    pub budget_exhausted: bool,
    /// Exactly the events spec `05` §9.1 lists. Narrower than `ErrorClass::Security`.
    pub security_event: bool,
    pub decision: TrajectoryDecision,
}

/// Reward constants. Recorded with every reward and every training job.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RewardPolicy {
    /// Share of `R` earned by clean SQL and valid actions. 0.2.
    pub process_share: UnitF64,
    /// Outcome of abstaining. 0.10.
    pub abstain: FiniteF64,
    /// Subtracted for a claim with `q = 0`. 0.10.
    pub false_claim: FiniteF64,
    /// `R = -security` after a security event. 0.2.
    pub security: FiniteF64,
}

/// `R = process_share * (r_sql + r_tool) / 2 + (1 - process_share) * outcome`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardBreakdown {
    pub schema_version: u32,
    pub transcript_hash: ContentHash,
    pub r_sql: UnitF64,
    pub r_tool: UnitF64,
    /// The next three are 0 when nothing was claimed.
    pub r_grounding: UnitF64,
    pub r_skeptic: UnitF64,
    pub r_vault: UnitF64,
    /// `r_grounding * r_skeptic * r_vault`.
    pub q: UnitF64,
    pub outcome: FiniteF64,
    pub security_event: bool,
    pub holdout: Option<HoldoutSource>,
    pub policy: RewardPolicy,
    /// In `[-0.2, 1]` with the default policy.
    pub total: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "move", rename_all = "snake_case")]
pub enum SkepticMove {
    Accept,
    Refute {
        check: CheckSpec,
        /// The battery rejected the claim on this check.
        confirmed: bool,
    },
}

/// One labelled Skeptic decision. Unlabelled claims are excluded before this point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkepticOutcome {
    pub transcript_hash: ContentHash,
    pub claim_is_false: bool,
    /// Running share of claims labelled false. Clamped to `[0.1, 0.9]` by the verifier.
    pub false_share: UnitF64,
    pub action: SkepticMove,
}

/// Class-balanced, so accepting or refuting everything has expected value 0 (FR-073).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkepticReward {
    pub schema_version: u32,
    pub outcome: SkepticOutcome,
    pub total: FiniteF64,
}

// ---------------------------------------------------------------- certification

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Correction {
    /// Default. `--fdr-method bh`.
    BenjaminiHochberg,
    /// `--fdr-method by`.
    BenjaminiYekutieli,
    /// `--fwer`.
    Holm,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finalist {
    /// `F-0001` and up: position in [`FrozenFinalists::finalists`].
    pub finding: String,
    pub registration: Registration,
    pub claim: Claim,
    pub discovery: TestResult,
    pub falsification_hash: ContentHash,
    /// FB-1 and FB-2 queries, frozen with the claim. No query is written after the freeze.
    pub vault_checks: EvidencePlan,
}

/// Stage 1 of the two-stage protocol (spec `05` §5): which candidates may become finalists.
///
/// A function of Discovery results only, so conditional on it the vault p-values of true
/// nulls are still super-uniform. Ties at the cut are broken by `HypothesisId`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryScreen {
    /// `SwarmConfig::max_finalists`. 64.
    pub max_finalists: u32,
    /// `min(0.05, max_finalists / m_run)`. Compared with `Finalist::discovery.p`.
    pub p_threshold: UnitF64,
}

/// The commitment made before the vault opens (FR-047).
///
/// `freeze_hash = of_json("localrsi.freeze.v1", frozen)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenFinalists {
    pub schema_version: u32,
    pub run_id: RunId,
    pub split_hash: ContentHash,
    pub vault_fingerprint: ContentHash,
    pub correction: Correction,
    /// Total error budget of this vault over all its uses.
    pub alpha: UnitF64,
    /// This run's distinct registered hypotheses, including failures and implicit ones.
    pub m_run: u64,
    pub screen: DiscoveryScreen,
    /// Sorted by `HypothesisId`. At most `screen.max_finalists`.
    pub finalists: Vec<Finalist>,
}

/// Outcome for one finalist. The first of these that applies is recorded:
/// `InsufficientData`, `Falsified`, `EffectMismatch`, then `NotSignificant` or `Certified`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultVerdict {
    Certified,
    /// A vault falsifier did not pass, so `p` was set to 1 before the correction (MT-09).
    Falsified,
    NotSignificant,
    /// Opposite in sign or below `min_effect`, so `p` was set to 1 before the correction.
    EffectMismatch,
    /// No usable sample, so `p` was set to 1 before the correction.
    InsufficientData,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaultCertificate {
    pub schema_version: u32,
    pub run_id: RunId,
    pub hypothesis_id: HypothesisId,
    pub claim_hash: ContentHash,
    /// Hash of the [`FrozenFinalists`] this certificate was issued under.
    pub freeze_hash: ContentHash,
    pub split_hash: ContentHash,
    pub isolation: VaultIsolation,
    pub correction: Correction,
    pub alpha: UnitF64,
    pub m_run: u64,
    /// Hypotheses earlier runs charged against the same or an overlapping vault (FR-048).
    pub m_prior: u64,
    /// `k`, 1-based: which opening of this vault issued the certificate (MT-14).
    pub look: u32,
    /// `alpha / 2^look`. `p_adjusted` is compared with this, not with `alpha`.
    pub alpha_look: UnitF64,
    /// What the correction divided by (MT-13): `min(m_run + m_prior, max_finalists)` at look 1,
    /// `m_run + m_prior` at every later look. Never below the number of finalists.
    pub denominator: u64,
    /// Rank among finalists by the p-value used, 1-based.
    pub rank: u64,
    pub discovery: TestResult,
    /// The raw vault result. `None` only for [`VaultVerdict::InsufficientData`].
    pub vault: Option<TestResult>,
    /// The p-value that entered the correction: `vault.p`, or 1.
    pub p_used: PValue,
    pub p_adjusted: PValue,
    /// Results for falsifiers with [`FalsifierKind::reruns_on_vault`].
    pub vault_checks: Vec<FalsifierResult>,
    pub query_receipt: ContentHash,
    pub verdict: VaultVerdict,
}

/// Run-level figures of spec `05` §5. Stored as a receipt next to the certificates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CertificationSummary {
    pub schema_version: u32,
    pub freeze_hash: ContentHash,
    pub correction: Correction,
    pub alpha: UnitF64,
    pub m_run: u64,
    pub m_prior: u64,
    pub look: u32,
    pub alpha_look: UnitF64,
    pub denominator: u64,
    pub finalists: u64,
    pub certified: u64,
    /// What the count would be with `m_run + m_prior` as the denominator at `alpha_look`.
    /// Printed next to `certified`; certifies nothing.
    pub certified_full_m: u64,
    /// Set when `certified = 0`: the smallest standardized effect the vault had 80% power
    /// to detect at `alpha_look / denominator`.
    pub detectable_effect: Option<FiniteF64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Certification {
    pub summary: CertificationSummary,
    /// One per finalist, in finalist order.
    pub certificates: Vec<VaultCertificate>,
}

#[derive(Debug, Clone, Copy)]
pub struct CertificationInput<'a> {
    pub frozen: &'a FrozenFinalists,
    pub freeze_hash: ContentHash,
    pub isolation: VaultIsolation,
    /// `VaultCharge::m_prior`.
    pub m_prior: u64,
    /// `VaultCharge::uses_prior`. The look is `uses_prior + 1`.
    pub uses_prior: u64,
    /// One entry per finalist, in finalist order.
    pub evidence: &'a [VaultEvidence],
}

/// Deterministic verification. All methods are CPU-bound: call through `spawn_blocking`.
/// None of them can reach data, a model or a vault handle.
pub trait Verifier: Send + Sync {
    /// Refuses a claim whose lineage disagrees with the roles its sealed SQL gives each column,
    /// whose key is not one of the ontology, whose sample is not computed the way its shape says,
    /// or whose SQL is circular or selects on the rows it runs on (P2-C1, P2-H2, P2-H5). `sealed`
    /// is `DataSource::fingerprint` of the claim's own SQL. Called at registration, before any
    /// test, by every caller that registers claims.
    fn check_roles(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
    ) -> Result<(), VerifyError>;

    /// ST-21 (`05` section 2.9): the query whose result [`Verifier::check_independence`] reads.
    /// It counts the rows that the claim's own SQL measures, after its filters, joins and missing
    /// values, and their distinct entities. `None` when `sealed` does not prove which rows those
    /// are, which [`Verifier::check_roles`] refuses.
    fn independence_query(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
    ) -> Result<Option<EvidenceQuery>, VerifyError>;

    /// Refuses rows that repeat their entities, an `n` that is larger than the number of measured
    /// values, and successes that are not 0 or 1. Call it before [`Verifier::test`], on the same
    /// partition, with the result of [`Verifier::independence_query`].
    fn check_independence(&self, counts: &QueryResult) -> Result<(), VerifyError>;

    /// The only way to obtain a p-value.
    fn test(
        &self,
        registration: &Registration,
        claim: &Claim,
        sample: &TestSample,
    ) -> Result<TestResult, VerifyError>;

    /// Queries for all five batteries plus the Skeptics' proposals.
    fn plan_evidence(
        &self,
        claim: &Claim,
        sealed: &QueryFingerprint,
        schema: &VisibleSchema,
        ontology: &OntologyGraph,
        proposals: &[CheckSpec],
    ) -> Result<EvidencePlan, VerifyError>;

    fn falsify(
        &self,
        registration: &Registration,
        claim: &Claim,
        evidence: &EvidenceSet,
    ) -> Result<FalsificationReport, VerifyError>;

    /// `finding` is the section being checked; `None` for run-level text. `names` are the tables
    /// and columns of the visible schema: only one of those is exempt in a code span (GR-09).
    fn ground(
        &self,
        text: &str,
        finding: Option<HypothesisId>,
        values: &[GroundedValue],
        names: &[String],
    ) -> Result<GroundingReport, VerifyError>;

    fn reward(
        &self,
        outcome: &TrajectoryOutcome,
        policy: &RewardPolicy,
    ) -> Result<RewardBreakdown, VerifyError>;

    fn skeptic_reward(&self, outcome: &SkepticOutcome) -> Result<SkepticReward, VerifyError>;

    /// The test of each finalist on the Vault, in order (ST-18, P2-M4): the frozen one, with enough
    /// resamples for the look that was charged, its denominator, the correction and the number of
    /// tails. `None` if that takes more resamples than the limit: the gate runs nothing for that
    /// finalist, and [`Verifier::certify`] gives it `p = 1` and keeps it in `M`. The gate calls
    /// this after the charge and before the Vault opens.
    fn vault_tests(
        &self,
        frozen: &FrozenFinalists,
        m_prior: u64,
        uses_prior: u64,
    ) -> Result<Vec<Option<StatTest>>, VerifyError>;

    /// Stage 2 of spec `05` §5, in this order: vault falsifiers, sign and minimum effect (each
    /// failure sets `p = 1`), then the correction with the look's denominator and `alpha_look`.
    fn certify(&self, input: &CertificationInput<'_>) -> Result<Certification, VerifyError>;
}

// ---------------------------------------------------------------- numeric analyses

/// One segment of a ratio metric, as sums. Shares and rates are derived exactly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentTotals {
    pub segment: String,
    pub numerator_before: ExactDecimal,
    pub denominator_before: ExactDecimal,
    pub numerator_after: ExactDecimal,
    pub denominator_after: ExactDecimal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentEffect {
    pub segment: String,
    pub mix: FiniteF64,
    pub rate: FiniteF64,
}

/// `after - before = sum(mix) + sum(rate)` to `1e-9` relative error. There is no
/// interaction term: the midpoint form of AT-01 has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixRateAttribution {
    pub before: FiniteF64,
    pub after: FiniteF64,
    pub mix: FiniteF64,
    pub rate: FiniteF64,
    pub segments: Vec<SegmentEffect>,
}

/// Residuals from the Calibration partition. A distinct type so fitting or validation
/// residuals cannot be passed by accident (FR-059, CP-01).
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSet {
    scores: Vec<FiniteF64>,
}

impl CalibrationSet {
    pub const MIN_POINTS: usize = 100;

    /// `scores` are `|y - f(x)| / g(x)` on rows used for nothing else.
    pub fn from_calibration_rows(scores: Vec<FiniteF64>) -> Result<Self, VerifyError> {
        if scores.len() < Self::MIN_POINTS {
            return Err(VerifyError::InsufficientData {
                test: "split_conformal".to_owned(),
                needed: Self::MIN_POINTS as u64,
                found: scores.len() as u64,
            });
        }
        Ok(Self { scores })
    }

    #[must_use]
    pub fn scores(&self) -> &[FiniteF64] {
        &self.scores
    }
}

/// A mixed-integer program in exact decimals (OPT-01).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilpProblem {
    pub sense: Sense,
    pub columns: Vec<MilpColumn>,
    pub rows: Vec<MilpRow>,
    /// Replaces a time limit so that results replay (OPT-04).
    pub node_limit: u64,
    pub seed: u32,
    /// For rows with continuous variables, relative to the row's largest term (OPT-06).
    pub continuous_tolerance: ExactDecimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    Minimize,
    Maximize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilpColumn {
    pub name: String,
    pub objective: ExactDecimal,
    pub lower: ExactDecimal,
    /// `None` is unbounded.
    pub upper: Option<ExactDecimal>,
    pub integer: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilpRow {
    pub name: String,
    /// `(column index, coefficient)`, sorted by index, no duplicates.
    pub terms: Vec<(u32, ExactDecimal)>,
    pub relation: Relation,
    pub bound: ExactDecimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    LessEqual,
    Equal,
    GreaterEqual,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MilpOutcome {
    /// Solver optimality and a clean exact check. Values and objective are recomputed in
    /// exact arithmetic, never read from the solver. Continuous values have 12 decimals.
    Optimal {
        values: Vec<ExactDecimal>,
        objective: ExactDecimal,
        repair_rounds: u32,
    },
    /// Two solves with different settings agree.
    Infeasible,
    /// No solution is returned (OPT-08).
    Unverified { reason: String },
}

/// CPU-bound analyses used by compiled programs and reports. Shapley attribution (AT-02)
/// takes a closure, so it is a plain function in `localrsi-verifier`, not a trait method.
pub trait Analytics: Send + Sync {
    fn mix_rate(&self, segments: &[SegmentTotals]) -> Result<MixRateAttribution, VerifyError>;
    /// `q` such that `f(x) ± q * g(x)` covers `coverage` on exchangeable data.
    fn conformal_quantile(
        &self,
        calibration: &CalibrationSet,
        coverage: UnitF64,
    ) -> Result<FiniteF64, VerifyError>;
    /// Scales rows by powers of two, checks the rounded solution in exact integer arithmetic,
    /// and repairs violations with cuts, at most 50 rounds (OPT-03, OPT-05, OPT-07).
    fn solve_milp(&self, problem: &MilpProblem) -> Result<MilpOutcome, VerifyError>;
}

// ---------------------------------------------------------------- vault gate

/// A frozen candidate/baseline pair for supervised specialization (FR-066, SP-10).
///
/// `freeze_hash = of_json("localrsi.comparison.v1", frozen)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenComparison {
    pub run_id: RunId,
    pub split_hash: ContentHash,
    pub vault_fingerprint: ContentHash,
    pub candidate: ContentHash,
    pub baseline: ContentHash,
    pub table: TableRef,
    pub feature_columns: Vec<String>,
    pub label_column: String,
    /// Bootstrap unit. Empty means single rows.
    pub group_columns: Vec<String>,
    /// Categorical columns to break down (SP-13).
    pub subgroup_columns: Vec<String>,
    pub metric: MetricKind,
    /// 10,000.
    pub bootstrap_resamples: u32,
    pub seed: u64,
}

/// SP-05 metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    PrAuc,
    RocAuc,
    MacroF1,
    Accuracy,
    Mae,
    Mase,
    ExactFieldMatch,
}

/// A paired bootstrap estimate, oriented so that positive favors the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PairedEffect {
    pub value: FiniteF64,
    pub ci_low: FiniteF64,
    pub ci_high: FiniteF64,
    /// `1 - 0.05 / 2^(k-1)` for the `k`-th use of this vault (SP-12). Two-sided, so the
    /// one-sided error is `0.05 / 2^k`, the same spending as `VaultCertificate::alpha_look`.
    pub level: UnitF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubgroupScore {
    pub column: String,
    pub value: Redacted<String>,
    pub rows: u64,
    pub candidate_score: FiniteF64,
    pub baseline_score: FiniteF64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedComparison {
    pub schema_version: u32,
    pub freeze_hash: ContentHash,
    pub isolation: VaultIsolation,
    pub metric: MetricKind,
    pub candidate_score: FiniteF64,
    pub baseline_score: FiniteF64,
    pub improvement: PairedEffect,
    pub rows: u64,
    /// Share of vault rows inside the candidate's 80% interval, if it gives one (CP-03).
    pub coverage_80: Option<UnitF64>,
    /// Descriptive only. Levels with at least 100 rows.
    pub subgroups: Vec<SubgroupScore>,
    /// `improvement.ci_low > 0`. Otherwise the baseline ships (SP-11).
    pub accept_candidate: bool,
}

/// Scores feature rows. The gate strips the label column before calling this.
#[async_trait]
pub trait Predictor: Send + Sync {
    fn artifact(&self) -> ContentHash;
    /// One output row per input row, in order. Columns: [`crate::columns::prediction_schema`].
    async fn predict(&self, features: RecordBatch) -> Result<RecordBatch, SwarmError>;
}

/// The only path to the Sealed Vault. Implemented in `localrsi-swarm`, which owns the
/// `SealedVault` handle and does not depend on any inference crate.
#[async_trait]
pub trait VaultGate: Send + Sync {
    /// Charges M to the vault ledger, then evaluates each finalist once. Repeating the call
    /// with the same freeze hash returns the stored certification. With no finalists it only
    /// charges M: the vault stays closed and no look is used.
    async fn certify(&self, frozen: &FrozenFinalists) -> Result<Certification, SwarmError>;

    /// One paired evaluation per run.
    async fn compare(
        &self,
        frozen: &FrozenComparison,
        candidate: &dyn Predictor,
        baseline: &dyn Predictor,
    ) -> Result<PairedComparison, SwarmError>;
}
