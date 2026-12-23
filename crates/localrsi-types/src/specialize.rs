//! Supervised specialization, dataset audit, and trainer contracts.

use std::pin::Pin;

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::TrainerError,
    hardware::ResearchTier,
    id::{ContentHash, TrainingJobId},
    inference::LoraAdapterRef,
    num::{FiniteF64, MicroUsd, UnitF64},
    redact::Redacted,
    swarm::BudgetSpec,
    verify::{MetricKind, RewardPolicy},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Binary,
    Multiclass,
    Regression,
    Forecasting,
    Extraction,
    Generation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecializeRoute {
    Gepa,
    Rft,
    Grpo,
    Tabular,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecializeConfig {
    pub schema_version: u32,
    pub seed: u64,
    /// File path relative to the working directory. Never a credentialed URL.
    pub source: String,
    pub target: String,
    pub group: Vec<String>,
    pub time: Option<String>,
    pub task: Option<TaskKind>,
    /// `None` applies the PRD §2.5 table.
    pub route: Option<SpecializeRoute>,
    /// Below this many labeled training rows, text tasks use GEPA.
    pub min_rft_examples: u32,
    pub audit_only: bool,
    /// Non-commercial weights the user has accepted, by model ID.
    pub accepted_licenses: Vec<String>,
    pub budget: BudgetSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditIssueKind {
    ExactDuplicates,
    NearDuplicates,
    /// Equal features, different labels (SP-02).
    ConflictingLabels,
    GroupOverlap,
    RepeatedEntityWithoutGroup,
    /// The remaining leakage tests of spec `05` §6.3.
    PostOutcomeFeature,
    WindowOverlap,
    IdLikeFeature,
    /// A single feature with AUC of 0.98 or more.
    SingleFeatureLeak,
    DeterministicFeature,
    MissingnessLeak,
    TautologicalFeature,
    ClassImbalance,
    SparseClass,
    MalformedRows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditSeverity {
    Info,
    Warning,
    /// Exit code 4.
    Blocker,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditIssue {
    pub kind: AuditIssueKind,
    pub severity: AuditSeverity,
    pub columns: Vec<String>,
    pub rows_affected: u64,
    pub metric: Option<FiniteF64>,
    pub remedy: Redacted<String>,
}

/// SP-04: Vault 40%; the rest is Fit 60%, Calibration 20%, Validation 20%.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSizes {
    pub fit_rows: u64,
    pub calibration_rows: u64,
    pub validation_rows: u64,
    pub vault_rows: u64,
    /// Must be 0 (FR-063).
    pub groups_shared: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetAuditReport {
    pub schema_version: u32,
    pub dataset_hash: ContentHash,
    pub rows: u64,
    pub task: TaskKind,
    /// Sorted by severity descending, then kind.
    pub issues: Vec<AuditIssue>,
    pub split_hash: ContentHash,
    pub split: SplitSizes,
    pub minority_fraction: Option<UnitF64>,
    pub primary_metric: MetricKind,
}

impl DatasetAuditReport {
    #[must_use]
    pub fn is_blocked(&self) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.severity == AuditSeverity::Blocker)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecializePlan {
    pub schema_version: u32,
    pub audit_hash: ContentHash,
    pub route: SpecializeRoute,
    /// Which PRD §2.5 row matched, or `user_override`.
    pub route_reason: String,
    pub tier: Option<ResearchTier>,
    pub model: Option<String>,
    pub metric: MetricKind,
    pub training: Option<TrainRequest>,
}

// ---------------------------------------------------------------- training

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum TrainMethod {
    /// SFT on trajectories that passed every verifier.
    Rft,
    /// The reference policy is the same base with the parent RFT adapter, frozen. Its
    /// log-probabilities are computed once and cached (spec `05` §10.3).
    Dpo {
        beta: FiniteF64,
    },
    Grpo {
        grpo: GrpoSpec,
    },
    /// Two adapters on one frozen base, updated alternately.
    SelfPlay {
        grpo: GrpoSpec,
        /// Steps before the other adapter trains. 25.
        swap_every_steps: u32,
        /// Half of the opponents come from this many past snapshots. 8.
        opponent_snapshots: u32,
    },
    /// SFT on verified teacher trajectories (cluster Mode C).
    Distill {
        teacher: String,
    },
}

/// Spec `05` §10.4. Rust computes rewards, advantages and the KL controller; the worker
/// computes the loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrpoSpec {
    /// Trajectories per task, `G >= 4`.
    pub group_size: u32,
    /// `epsilon`, 0.2.
    pub clip_ratio: FiniteF64,
    /// 0.01 per token.
    pub kl_target: FiniteF64,
    /// Starting `beta`, 0.02. The controller keeps it in `[1e-4, 1]`.
    pub kl_beta: FiniteF64,
    /// `T_max`, the constant that divides the loss.
    pub token_budget: u32,
    pub temperature: FiniteF64,
    /// Share of tasks with planted truth, at least 0.2.
    pub synthetic_share: UnitF64,
    pub reward: RewardPolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraSpec {
    pub rank: u32,
    pub alpha: FiniteF64,
    pub target_modules: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrainHyper {
    pub learning_rate: FiniteF64,
    pub batch_size: u32,
    pub gradient_accumulation: u32,
    pub max_sequence_tokens: u32,
    pub max_steps: u64,
    pub checkpoint_every_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainRequest {
    pub schema_version: u32,
    pub job_id: TrainingJobId,
    pub method: TrainMethod,
    pub base_model: String,
    pub base_weights_hash: ContentHash,
    pub init_adapter: Option<LoraAdapterRef>,
    pub lora: LoraSpec,
    pub hyper: TrainHyper,
    /// Hash of the Arrow training set. Online methods receive batches instead.
    pub dataset_hash: Option<ContentHash>,
    pub seed: u64,
    /// `0.80 G`. The worker refuses to exceed it.
    pub memory_limit_bytes: u64,
    /// Rented-hardware cap (Tier 5 only).
    pub max_spend: Option<MicroUsd>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub peak_bytes: u64,
    pub limit_bytes: u64,
    pub step_ms: u64,
    /// Longest Metal command buffer seen; must stay under 2000 (FR-075).
    pub max_command_buffer_ms: Option<u64>,
    pub suggested_batch_size: Option<u32>,
}

/// Complete state needed to continue a job. Directory writes are atomic (rename).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingCheckpoint {
    pub schema_version: u32,
    pub job_id: TrainingJobId,
    pub step: u64,
    pub adapter: LoraAdapterRef,
    /// Second adapter for [`TrainMethod::SelfPlay`].
    pub skeptic_adapter: Option<LoraAdapterRef>,
    pub optimizer_hash: ContentHash,
    pub rng_hash: ContentHash,
    pub data_cursor: u64,
    pub metrics: TrainMetrics,
    /// Relative to the run directory.
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TrainMetrics {
    pub loss: Option<FiniteF64>,
    pub reward_mean: Option<FiniteF64>,
    pub reward_std: Option<FiniteF64>,
    /// Mean per model token (TR-33).
    pub kl: Option<FiniteF64>,
    /// `beta` used for this step.
    pub kl_beta: Option<FiniteF64>,
    /// Share of groups whose rewards are all equal (TR-34).
    pub zero_variance_groups: Option<UnitF64>,
    pub invalid_action_rate: Option<UnitF64>,
    pub token_entropy: Option<FiniteF64>,
    /// On synthetic tasks that contain a signal (TR-37).
    pub abstention_rate: Option<UnitF64>,
    pub tokens_per_second: Option<FiniteF64>,
    pub active_memory_bytes: Option<u64>,
    /// Rows the worker left out of the loss because their importance ratio was too far from 1
    /// (TR-41). `None` when the worker did not count them (`11b`, P2-L9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_policy: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TrainEvent {
    Progress {
        step: u64,
        metrics: TrainMetrics,
    },
    Checkpoint {
        checkpoint: Box<TrainingCheckpoint>,
    },
    /// Critical memory pressure or thermal state. Training resumes by itself.
    Throttled {
        reason: String,
    },
    /// Always the last event of a successful job.
    Finished {
        checkpoint: Box<TrainingCheckpoint>,
    },
}

pub type TrainStream =
    Pin<Box<dyn Stream<Item = Result<TrainEvent, TrainerError>> + Send + 'static>>;

/// Implemented by the MLX and CUDA sidecar clients and by a deterministic fake.
/// Dropping a [`TrainStream`] cancels the job after its current step.
#[async_trait]
pub trait TrainerBackend: Send + Sync {
    fn supports(&self, method: &TrainMethod) -> bool;

    /// Runs one full step at the largest batch and sequence length (FR-069).
    async fn preflight(&self, request: &TrainRequest) -> Result<PreflightReport, TrainerError>;

    async fn train(
        &self,
        request: TrainRequest,
        resume: Option<TrainingCheckpoint>,
    ) -> Result<TrainStream, TrainerError>;
}
