//! Swarm configuration, hypotheses, archive and events.

use serde::{Deserialize, Serialize};

use crate::{
    control::{BreakerState, CommandAck, CommandActor, ControlCommand},
    data::{QueryLimits, VaultIsolation},
    error::{BudgetResource, ErrorReport},
    hardware::HardwareProfile,
    id::{AgentId, ContentHash, HypothesisId, ProgramId, RunId, StepId},
    inference::{EgressClass, ModelDescriptor, TokenUsage},
    num::{FiniteF64, MicroUsd, UnitF64},
    redact::Redacted,
    sandbox::SandboxLimits,
    specialize::{SpecializeConfig, TrainRequest},
    time::UnixMillis,
    verify::{
        CertificationSummary, CheckId, Claim, Correction, Registration, StatTest, TestResult,
        VaultVerdict,
    },
};

// ---------------------------------------------------------------- configuration

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitPreference {
    Auto,
    Temporal,
    Entity,
}

/// Per-trajectory limits (FR-045).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentLimits {
    pub max_steps: u32,
    pub max_tool_calls: u32,
    pub context_tokens: u32,
    /// A step that dies this many times is quarantined, not retried.
    pub max_step_attempts: u32,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_steps: 24,
            max_tool_calls: 40,
            context_tokens: 32_768,
            max_step_attempts: 3,
        }
    }
}

/// Run-wide ceilings. `None` means unlimited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetSpec {
    pub max_wall_ms: Option<u64>,
    pub max_tokens: Option<u64>,
    /// Must be `Some` whenever a priced backend is configured.
    pub max_spend: Option<MicroUsd>,
    /// Pause below this much free disk.
    pub min_free_disk_bytes: u64,
}

impl Default for BudgetSpec {
    fn default() -> Self {
        Self {
            max_wall_ms: Some(8 * 3_600_000),
            max_tokens: None,
            max_spend: None,
            min_free_disk_bytes: 2_000_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditKind {
    #[default]
    DiscountedUcb,
    Thompson,
    /// Equal shares. Ablation baseline.
    Equal,
}

/// Search policy (spec `08`). Part of the configuration hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlPolicy {
    pub bandit: BanditKind,
    /// `false` runs every agent to `max_steps`.
    pub pruning: bool,
    pub novelty_gate: bool,
    pub blackboard: bool,
    /// `false` starts all Skeptics in `Challenge`.
    pub eager_skeptics: bool,
}

impl Default for ControlPolicy {
    fn default() -> Self {
        Self {
            bandit: BanditKind::DiscountedUcb,
            pruning: true,
            novelty_gate: true,
            blackboard: true,
            eager_skeptics: true,
        }
    }
}

impl ControlPolicy {
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Everything that determines a discovery run's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmConfig {
    pub schema_version: u32,
    pub seed: u64,
    /// 1..=1000.
    pub trajectories: u32,
    pub islands: u32,
    /// Average applied turns per island between two migrations (spec `08`, 4.5).
    pub migration_interval: u32,
    pub skeptics_per_candidate: u32,
    pub archive_max_cells: u32,
    pub split: SplitPreference,
    pub min_isolation: VaultIsolation,
    pub correction: Correction,
    pub alpha: UnitF64,
    /// Finalist cap of the Discovery screen (MT-12). 64. Fixed in the configuration, so it
    /// cannot depend on results.
    pub max_finalists: u32,
    pub agent: AgentLimits,
    pub query: QueryLimits,
    pub sandbox: SandboxLimits,
    pub budget: BudgetSpec,
    pub egress: EgressClass,
    pub model: String,
    pub focus: Option<Redacted<String>>,
    /// Left out of the JSON when default, so it does not change existing configuration hashes.
    #[serde(default, skip_serializing_if = "ControlPolicy::is_default")]
    pub control: ControlPolicy,
}

/// Configuration of any durable run. Hashed into [`RunId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum RunConfig {
    Discover { config: Box<SwarmConfig> },
    Specialize { config: Box<SpecializeConfig> },
    Train { config: Box<TrainRequest> },
}

// ---------------------------------------------------------------- run lifecycle

/// PRD §2.4 phases. A run only moves forward, one phase at a time.
///
/// `specialize` and `train` use the same machine: `Profile` is the audit and baseline,
/// `Scout` is training, `Challenge` is validation. A phase with no work is entered and left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunPhase {
    Connect,
    Seal,
    Profile,
    Scout,
    Challenge,
    Freeze,
    Gate,
    Report,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    /// Resumable: budget, user request or backend outage.
    Paused,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole {
    Scout,
    Skeptic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentPhase {
    Ready,
    AwaitingModel,
    AwaitingTool,
    AwaitingVerifier,
    Finished,
    BudgetExhausted,
    Quarantined,
    Failed,
    Cancelled,
}

impl AgentPhase {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Finished
                | Self::BudgetExhausted
                | Self::Quarantined
                | Self::Failed
                | Self::Cancelled
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    Model,
    Sql,
    Transform,
    Verify,
}

/// Durable state of one trajectory. The conversation itself lives in blobs, not here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSnapshot {
    pub agent_id: AgentId,
    pub role: AgentRole,
    pub island: u32,
    pub phase: AgentPhase,
    pub next_step: u32,
    pub tool_calls: u32,
    pub tokens_used: u64,
    /// Skeptic only.
    pub target: Option<HypothesisId>,
    /// Ordered blob hashes that rebuild the message list.
    pub transcript: Vec<ContentHash>,
}

// ---------------------------------------------------------------- hypotheses and archive

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HypothesisStatus {
    /// A group the author looked at but did not claim (MT-04). Counted, never tested.
    Implicit,
    /// Counted toward M; not yet tested.
    Registered,
    /// Test ran and missed the Discovery threshold.
    Unsupported,
    Candidate,
    Refuted,
    Survived,
    Finalist,
    Certified,
    /// Finalist that did not pass the vault.
    VaultRejected,
    /// Could not be evaluated. Still counts toward M.
    Abandoned,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HypothesisCandidate {
    pub schema_version: u32,
    pub hypothesis_id: HypothesisId,
    /// Display code, e.g. `F-0007`. Assigned at the freeze, see `Finalist::finding`.
    pub finding: Option<String>,
    pub run_id: RunId,
    pub author: AgentId,
    pub island: u32,
    /// Elites this one was derived from.
    pub parents: Vec<HypothesisId>,
    pub registration: Registration,
    pub claim: Claim,
    pub discovery: Option<TestResult>,
    pub status: HypothesisStatus,
}

/// MAP-Elites coordinates (FR-043).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CellKey {
    pub island: u32,
    pub entity: String,
    pub measure_family: String,
    /// Tag of [`StatTest`], e.g. `welch_t`.
    pub method: String,
    /// `floor(5 * |standardized|)` when `Effect::standardized` is set, `floor(20 * |value|)`
    /// for effects bounded by 1, `floor(5 * |ln value|)` for odds ratios; clamped to 0..=9.
    pub effect_band: u8,
    /// 0..=3, from the number of joins, predicates, groupings and subqueries (spec `08`, 4.2).
    #[serde(default)]
    pub complexity_band: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveCell {
    pub schema_version: u32,
    pub run_id: RunId,
    pub key: CellKey,
    pub elite: HypothesisId,
    /// Discovery-only score. Ties go to the smaller `HypothesisId`.
    pub score: FiniteF64,
    pub visits: u64,
}

// ---------------------------------------------------------------- events

/// Why an agent ended before it answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    RungPruned,
    NoveltyStall,
    InvalidActions,
    Security,
    /// Its only parent was refuted.
    Invalidated,
    RunBudget,
    PhaseEnded,
    Operator,
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmEvent {
    pub schema_version: u32,
    pub run_id: RunId,
    /// Gapless from 1 within a run. The order of events from different agents depends on
    /// timing, so replay compares results, not event order.
    pub seq: u64,
    pub at: UnixMillis,
    #[serde(flatten)]
    pub kind: SwarmEventKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SwarmEventKind {
    PhaseEntered {
        phase: RunPhase,
    },
    StatusChanged {
        status: RunStatus,
        budget: Option<BudgetResource>,
    },
    AgentAdvanced {
        agent_id: AgentId,
        role: AgentRole,
        island: u32,
        phase: AgentPhase,
        step: u32,
    },
    StepCompleted {
        step_id: StepId,
        step_kind: StepKind,
        usage: TokenUsage,
        error: Option<ErrorReport>,
    },
    HypothesisRegistered {
        hypothesis_id: HypothesisId,
        m: u64,
    },
    HypothesisStatusChanged {
        hypothesis_id: HypothesisId,
        status: HypothesisStatus,
    },
    CellImproved {
        key: CellKey,
        elite: HypothesisId,
        score: FiniteF64,
    },
    Refuted {
        hypothesis_id: HypothesisId,
        check: CheckId,
    },
    FinalistsFrozen {
        freeze_hash: ContentHash,
        finalists: u64,
        m_run: u64,
    },
    Certified {
        hypothesis_id: HypothesisId,
        verdict: VaultVerdict,
    },
    ProgramCompiled {
        program_id: ProgramId,
        finding: String,
    },
    AgentStopped {
        agent_id: AgentId,
        reason: StopReason,
    },
    EpochClosed {
        epoch: u32,
        turns: u32,
        search_hash: ContentHash,
    },
    /// The elite was refuted. A `CellImproved` follows if another candidate takes the cell.
    CellVacated {
        key: CellKey,
        elite: HypothesisId,
    },
    Migrated {
        from: u32,
        to: u32,
        elites: Vec<HypothesisId>,
    },
    BackendChanged {
        route: u32,
        breaker: BreakerState,
        lanes: u32,
    },
    OperatorCommand {
        command_id: u64,
        actor: CommandActor,
        command: ControlCommand,
        ack: CommandAck,
    },
}

// ---------------------------------------------------------------- receipt

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunReceipt {
    pub schema_version: u32,
    pub run_id: RunId,
    pub config: RunConfig,
    pub config_hash: ContentHash,
    pub code_version: String,
    pub dataset_fingerprint: ContentHash,
    /// Live sources only: the fingerprint after the run. A difference is reported as drift.
    pub dataset_fingerprint_end: Option<ContentHash>,
    pub split_hash: ContentHash,
    /// `None` when the run ended before `Freeze`, or has no finalists (`train`).
    pub freeze_hash: Option<ContentHash>,
    /// `None` for tabular and audit-only runs.
    pub model: Option<ModelDescriptor>,
    pub adapter_hash: Option<ContentHash>,
    pub backend_version: Option<String>,
    pub hardware: HardwareProfile,
    pub m_run: u64,
    /// `None` when the gate did not run.
    pub certification: Option<CertificationSummary>,
    /// `true` when this run created the vault ledger entry.
    pub vault_ledger_new: bool,
    pub certified: Vec<ContentHash>,
    pub rejected: Vec<ContentHash>,
    pub usage_total_tokens: u64,
    pub spend: MicroUsd,
    /// `ContentHash::of_json` over every field above.
    pub receipt_hash: ContentHash,
}

/// Tag used in [`CellKey::method`].
#[must_use]
pub const fn method_tag(test: &StatTest) -> &'static str {
    match test {
        StatTest::WelchT => "welch_t",
        StatTest::TwoProportionZ => "two_proportion_z",
        StatTest::ChiSquare => "chi_square",
        StatTest::FisherExact => "fisher_exact",
        StatTest::MannWhitneyU => "mann_whitney_u",
        StatTest::Spearman => "spearman",
        StatTest::Pearson => "pearson",
        StatTest::OlsSlope => "ols_slope",
        StatTest::Permutation { .. } => "permutation",
        StatTest::PairedSkill { .. } => "paired_skill",
    }
}
