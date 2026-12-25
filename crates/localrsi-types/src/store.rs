//! Durable state. Implemented by `localrsi-swarm` for SQLite and Postgres.
//!
//! Every mutating call takes a [`Lease`] and fails with `LeaseLost` once a newer epoch exists.
//!
//! Every call that returns `Ok` survives process death. Calls marked **durable**, and
//! `begin_step` with a non-zero `reserve_spend`, also survive power loss.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    cluster::{ClusterNode, RolloutBatch},
    error::{ErrorReport, LocalRsiError, StoreError},
    id::{BatchId, ContentHash, HypothesisId, NodeId, ProgramId, RunId, StepId, TrainingJobId},
    inference::{LoraAdapterRef, TokenUsage},
    num::{FiniteF64, MicroUsd, PValue},
    program::{
        CalibrationSummary, CompiledProgram, PredictionDraft, PredictionOutcome, PredictionRecord,
        ProgramHealth,
    },
    redact::Redacted,
    specialize::TrainingCheckpoint,
    swarm::{
        AgentSnapshot, ArchiveCell, HypothesisCandidate, HypothesisStatus, RunConfig, RunPhase,
        RunStatus, StepKind, SwarmEvent, SwarmEventKind,
    },
    time::UnixMillis,
    verify::{Certification, Claim, FrozenFinalists, Registration, StatTest, VaultCertificate},
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewRun {
    pub run_id: RunId,
    pub config: RunConfig,
    pub config_hash: ContentHash,
    pub code_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub run: NewRun,
    pub phase: RunPhase,
    pub status: RunStatus,
    pub dataset_fingerprint: Option<ContentHash>,
    pub split_hash: Option<ContentHash>,
    pub freeze_hash: Option<ContentHash>,
    pub m_run: u64,
    pub spend: SpendSummary,
    pub last_seq: u64,
}

/// Exclusive write access to a run. `epoch` is the fencing token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lease {
    pub run_id: RunId,
    pub owner: String,
    pub epoch: u64,
    pub expires_at: UnixMillis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SpendSummary {
    pub settled: MicroUsd,
    /// Held by steps that have started and not committed.
    pub reserved: MicroUsd,
    pub tokens: u64,
}

/// Written before an effect runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepIntent {
    pub step_id: StepId,
    pub agent: AgentSnapshot,
    pub kind: StepKind,
    pub input_hash: ContentHash,
    /// Upper bound: `max_tokens` at list price. Rejected if it would exceed the budget.
    pub reserve_spend: MicroUsd,
    pub reserve_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum StepOutcome {
    Ok {
        output_hash: ContentHash,
        usage: TokenUsage,
        spend: MicroUsd,
    },
    Err {
        error: ErrorReport,
        usage: TokenUsage,
        spend: MicroUsd,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepStart {
    /// Run the effect, then call `commit_step`.
    Execute { attempt: u32 },
    /// Already committed. Use this result and do not run the effect.
    Replay(StepOutcome),
    /// Died `max_step_attempts` times. The agent is now `Quarantined`.
    Quarantined,
}

/// Applied in one transaction: blobs, outcome, spend settlement, agent state, events.
#[derive(Debug, Clone, PartialEq)]
pub struct StepCommit {
    pub step_id: StepId,
    pub outcome: StepOutcome,
    pub agent: AgentSnapshot,
    pub blobs: Vec<Blob>,
    pub events: Vec<SwarmEventKind>,
}

/// Content-addressed redacted bytes: messages, query results, receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    pub hash: ContentHash,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptKind {
    Query,
    Transform,
    Falsification,
    Grounding,
    Reward,
    Certification,
    Comparison,
    Run,
    DatasetAudit,
    AdapterPromotion,
}

/// A verification receipt as stored: canonical JSON plus its hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredReceipt {
    pub receipt_hash: ContentHash,
    pub kind: ReceiptKind,
    pub subject: Option<HypothesisId>,
    pub schema_version: u32,
    pub body_json: String,
}

/// What a falsifier found on Discovery rows, without its statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FalsifierMark {
    Pass,
    Reject,
    /// The data could not answer.
    Unresolved,
    /// The battery has no meaning for the claim, so nothing was checked.
    NotApplicable,
}

/// A claim that passed its Discovery test, as an observer shows it. It leaves out the SQL, the
/// lineage and the receipts, so a table of thousands stays small.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindingRow {
    pub hypothesis_id: HypothesisId,
    /// Display code, e.g. `F-0007`. `None` before the freeze.
    pub finding: Option<String>,
    pub island: u32,
    pub status: HypothesisStatus,
    /// May end after 480 characters.
    pub statement: Redacted<String>,
    pub test: StatTest,
    pub p: Option<PValue>,
    pub effect: Option<FiniteF64>,
    pub n: u64,
    /// In the order of `FalsifierKind::ALL`. `None`: the store has no result.
    pub checks: [Option<FalsifierMark>; 5],
}

impl FindingRow {
    /// Statuses of a finding, closest to a certificate first. A claim that has one of them never
    /// gets another status than these again.
    pub const STATUSES: [HypothesisStatus; 6] = [
        HypothesisStatus::Certified,
        HypothesisStatus::Finalist,
        HypothesisStatus::VaultRejected,
        HypothesisStatus::Survived,
        HypothesisStatus::Candidate,
        HypothesisStatus::Refuted,
    ];
}

#[async_trait]
pub trait RunStore: Send + Sync {
    /// Idempotent on `run_id`; returns the existing record if there is one.
    async fn create_run(&self, run: &NewRun) -> Result<RunRecord, StoreError>;
    async fn run(&self, run_id: RunId) -> Result<RunRecord, StoreError>;

    async fn acquire_lease(
        &self,
        run_id: RunId,
        owner: &str,
        ttl_ms: u64,
    ) -> Result<Lease, StoreError>;
    async fn renew_lease(&self, lease: &Lease, ttl_ms: u64) -> Result<Lease, StoreError>;
    async fn release_lease(&self, lease: Lease) -> Result<(), StoreError>;

    /// Durable. `from` must be the current phase and `to` its immediate successor.
    async fn advance_phase(
        &self,
        lease: &Lease,
        from: RunPhase,
        to: RunPhase,
    ) -> Result<(), StoreError>;
    async fn set_status(&self, lease: &Lease, status: RunStatus) -> Result<(), StoreError>;
    async fn seal(
        &self,
        lease: &Lease,
        dataset_fingerprint: ContentHash,
        split_hash: ContentHash,
    ) -> Result<(), StoreError>;

    async fn agents(&self, run_id: RunId) -> Result<Vec<AgentSnapshot>, StoreError>;
    async fn put_agents(&self, lease: &Lease, agents: &[AgentSnapshot]) -> Result<(), StoreError>;

    /// Records the intent and reserves budget, atomically.
    async fn begin_step(&self, lease: &Lease, intent: &StepIntent)
    -> Result<StepStart, StoreError>;
    /// Idempotent. A different outcome for a committed step is `ReplayMismatch`.
    async fn commit_step(&self, lease: &Lease, commit: StepCommit) -> Result<(), StoreError>;

    /// Counts the claim toward M, then each unseen ID in `implicit` (MT-04), in one
    /// transaction. A duplicate returns the first registration (FR-044). `M` always equals the
    /// number of hypothesis rows.
    async fn register_hypothesis(
        &self,
        lease: &Lease,
        hypothesis: HypothesisId,
        claim: &Claim,
        implicit: &[HypothesisId],
    ) -> Result<Registration, StoreError>;
    async fn put_hypothesis(
        &self,
        lease: &Lease,
        hypothesis: &HypothesisCandidate,
    ) -> Result<(), StoreError>;
    async fn hypotheses(
        &self,
        run_id: RunId,
        status: Option<HypothesisStatus>,
    ) -> Result<Vec<HypothesisCandidate>, StoreError>;

    /// Returns whether the cell's elite changed.
    async fn offer_elite(&self, lease: &Lease, cell: &ArchiveCell) -> Result<bool, StoreError>;
    async fn archive(&self, run_id: RunId) -> Result<Vec<ArchiveCell>, StoreError>;

    async fn put_receipt(&self, lease: &Lease, receipt: &StoredReceipt) -> Result<(), StoreError>;
    async fn receipt(&self, hash: ContentHash) -> Result<StoredReceipt, StoreError>;
    async fn blob(&self, hash: ContentHash) -> Result<Vec<u8>, StoreError>;

    /// Durable. Stores the commitment and returns its hash. Refused if a different one exists.
    async fn freeze(
        &self,
        lease: &Lease,
        frozen: &FrozenFinalists,
    ) -> Result<ContentHash, StoreError>;
    /// The commitment stored by `freeze`, with its hash checked. `None` before the freeze.
    async fn frozen(&self, run_id: RunId) -> Result<Option<FrozenFinalists>, StoreError>;
    /// All certificates of a freeze and their summary receipt, in one durable transaction.
    async fn put_certification(
        &self,
        lease: &Lease,
        certification: &Certification,
    ) -> Result<(), StoreError>;
    async fn certificates(&self, run_id: RunId) -> Result<Vec<VaultCertificate>, StoreError>;

    async fn put_checkpoint(
        &self,
        lease: &Lease,
        checkpoint: &TrainingCheckpoint,
    ) -> Result<(), StoreError>;
    async fn latest_checkpoint(
        &self,
        run_id: RunId,
    ) -> Result<Option<TrainingCheckpoint>, StoreError>;

    /// Idempotent on `batch_id`; returns `false` for a duplicate.
    async fn put_batch(&self, lease: &Lease, batch: &RolloutBatch) -> Result<bool, StoreError>;
    /// Unconsumed batches with `adapter_version >= oldest_accepted`, oldest first. Marks the
    /// others stale (FR-081).
    async fn ready_batches(
        &self,
        lease: &Lease,
        oldest_accepted: u64,
        limit: u32,
    ) -> Result<Vec<RolloutBatch>, StoreError>;
    /// Called in the same step as `put_checkpoint`, so a batch trains exactly once.
    async fn consume_batches(
        &self,
        lease: &Lease,
        batches: &[BatchId],
        optimizer_step: u64,
    ) -> Result<(), StoreError>;

    /// Events with `seq > after`, ascending, at most `limit`.
    async fn events(
        &self,
        run_id: RunId,
        after: u64,
        limit: u32,
    ) -> Result<Vec<SwarmEvent>, StoreError>;

    /// For observers: at most `limit` findings, in the order of [`FindingRow::STATUSES`], then by
    /// p-value and ID. With `changed_after`, only those that an event with a higher `seq` changed.
    async fn findings(
        &self,
        _run_id: RunId,
        _changed_after: Option<u64>,
        _limit: u32,
    ) -> Result<Vec<FindingRow>, StoreError> {
        Err(LocalRsiError::NotImplemented {
            feature: "RunStore::findings",
        }
        .into())
    }
    /// Findings per status, without a limit. A status without findings may be missing.
    async fn finding_counts(
        &self,
        _run_id: RunId,
    ) -> Result<Vec<(HypothesisStatus, u64)>, StoreError> {
        Err(LocalRsiError::NotImplemented {
            feature: "RunStore::finding_counts",
        }
        .into())
    }
    /// The last closed epoch, 0 before the first close. A discovery run changes its archive only
    /// when an epoch closes.
    async fn closed_epoch(&self, _run_id: RunId) -> Result<u32, StoreError> {
        Err(LocalRsiError::NotImplemented {
            feature: "RunStore::closed_epoch",
        }
        .into())
    }
}

/// One freeze to be charged against a vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultClaim {
    pub freeze_hash: ContentHash,
    pub run_id: RunId,
    pub vault_fingerprint: ContentHash,
    /// `VaultSplitReport::lineage`.
    pub lineage: ContentHash,
    /// Inclusive vault event-time range under a temporal split; `None` for entity splits.
    pub time_range: Option<(UnixMillis, UnixMillis)>,
    /// 1 for a specializer comparison.
    pub m_run: u64,
    /// Claims the vault is opened for: `FrozenFinalists::finalists.len()`, or 1 for a
    /// comparison. With 0 the vault stays closed. The charge still adds `m_run` to M, but it
    /// is not a use.
    pub finalists: u64,
    /// Every hypothesis of the run, sorted. Its length MUST equal `m_run`. A specializer
    /// comparison has one entry, `HypothesisId::derive(&[&freeze_hash.0])`.
    pub tests: Vec<HypothesisId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultCharge {
    pub m_run: u64,
    /// Sum of earlier charges on this vault, or with the same lineage and a vault that may
    /// overlap this one.
    pub m_prior: u64,
    /// Number of those charges with `finalists > 0`. This opening is look `uses_prior + 1`
    /// (MT-14, SP-12).
    pub uses_prior: u64,
    /// `true` when no earlier charge exists for this vault or this lineage.
    pub ledger_new: bool,
}

/// Project-wide account of vault use (FR-048, VLT-50 to VLT-53).
///
/// Two temporal vaults are disjoint only if their time ranges do not intersect. Everything
/// else with the same lineage counts as overlapping, so changing the seed never resets M.
#[async_trait]
pub trait VaultLedger: Send + Sync {
    /// Durable (fsync) before it returns, and called before the first vault read.
    /// Idempotent on `freeze_hash`: a repeat returns the stored charge unchanged.
    async fn charge(&self, claim: &VaultClaim) -> Result<VaultCharge, StoreError>;
    /// Reads a charge without making one.
    async fn find(&self, freeze_hash: ContentHash) -> Result<Option<VaultCharge>, StoreError>;
}

/// Append-only, hash-chained prediction history (FR-089).
#[async_trait]
pub trait PredictionLedger: Send + Sync {
    /// Idempotent on `prediction_id`. Rejects drafts whose `resolves_at` has passed.
    async fn append(&self, draft: &PredictionDraft) -> Result<PredictionRecord, StoreError>;
    /// Unscored predictions with `resolves_at <= now`, oldest first.
    async fn due(
        &self,
        program: ProgramId,
        now: UnixMillis,
        limit: u32,
    ) -> Result<Vec<PredictionRecord>, StoreError>;
    async fn score(&self, outcome: &PredictionOutcome) -> Result<(), StoreError>;
    async fn calibration(
        &self,
        program: ProgramId,
        window: u32,
    ) -> Result<CalibrationSummary, StoreError>;
    /// Recomputes the chain. Returns the first bad `seq`, if any.
    async fn verify_chain(&self, program: ProgramId) -> Result<Option<u64>, StoreError>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramRecord {
    pub program: CompiledProgram,
    pub health: ProgramHealth,
    /// Lets `watch` run a missed schedule once after sleep (FR-088).
    pub last_run: Option<UnixMillis>,
}

/// Project-wide registry: programs, adapters and paired nodes.
#[async_trait]
pub trait ProjectStore: Send + Sync {
    /// Idempotent on `program_id`.
    async fn put_program(&self, program: &CompiledProgram) -> Result<(), StoreError>;
    async fn program(&self, id: ProgramId) -> Result<ProgramRecord, StoreError>;
    async fn record_program_run(
        &self,
        id: ProgramId,
        at: UnixMillis,
        health: ProgramHealth,
    ) -> Result<(), StoreError>;

    /// Stored as a candidate. Idempotent on `adapter_hash`.
    async fn put_adapter(
        &self,
        job: TrainingJobId,
        adapter: &LoraAdapterRef,
    ) -> Result<(), StoreError>;
    /// Retires the active adapter of the same base and activates this one, in one durable
    /// transaction. `receipt` is an `AdapterPromotion` receipt (FR-077). Rolling back is
    /// promoting the previous adapter with its original receipt.
    async fn promote_adapter(
        &self,
        adapter: ContentHash,
        receipt: ContentHash,
    ) -> Result<(), StoreError>;
    async fn active_adapter(&self, base_model: &str) -> Result<Option<LoraAdapterRef>, StoreError>;

    /// Upserts by `node_id`. A revoked node stays revoked.
    async fn put_node(&self, node: &ClusterNode) -> Result<(), StoreError>;
    /// Nodes that are not revoked.
    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError>;
    async fn revoke_node(&self, id: NodeId) -> Result<(), StoreError>;
}

/// Durable tier of the SQL memo cache. Values are Arrow IPC streams of Discovery results.
/// The caller never stores a vault result.
#[async_trait]
pub trait MemoStore: Send + Sync {
    async fn get(&self, key: ContentHash) -> Result<Option<Vec<u8>>, StoreError>;
    /// Evicts least recently used entries until the total is within the byte budget.
    async fn put(&self, key: ContentHash, value: &[u8]) -> Result<(), StoreError>;
}
