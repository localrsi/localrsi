//! SQLite stores. Opening, settings and migrations are real; the operations are stubs.

use async_trait::async_trait;
use localrsi_types::{
    cluster::*, error::*, id::*, inference::LoraAdapterRef, program::*, specialize::*, store::*,
    swarm::*, time::UnixMillis, verify::*,
};

use super::sqlite::Databases;

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

#[async_trait]
impl RunStore for Databases {
    async fn create_run(&self, _run: &NewRun) -> Result<RunRecord, StoreError> {
        Err(todo("RunStore::create_run").into())
    }

    async fn run(&self, _run_id: RunId) -> Result<RunRecord, StoreError> {
        Err(todo("RunStore::run").into())
    }

    async fn acquire_lease(
        &self,
        _run_id: RunId,
        _owner: &str,
        _ttl_ms: u64,
    ) -> Result<Lease, StoreError> {
        Err(todo("RunStore::acquire_lease").into())
    }

    async fn renew_lease(&self, _lease: &Lease, _ttl_ms: u64) -> Result<Lease, StoreError> {
        Err(todo("RunStore::renew_lease").into())
    }

    async fn release_lease(&self, _lease: Lease) -> Result<(), StoreError> {
        Err(todo("RunStore::release_lease").into())
    }

    async fn advance_phase(
        &self,
        _lease: &Lease,
        _from: RunPhase,
        _to: RunPhase,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::advance_phase").into())
    }

    async fn set_status(&self, _lease: &Lease, _status: RunStatus) -> Result<(), StoreError> {
        Err(todo("RunStore::set_status").into())
    }

    async fn seal(
        &self,
        _lease: &Lease,
        _dataset_fingerprint: ContentHash,
        _split_hash: ContentHash,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::seal").into())
    }

    async fn agents(&self, _run_id: RunId) -> Result<Vec<AgentSnapshot>, StoreError> {
        Err(todo("RunStore::agents").into())
    }

    async fn put_agents(
        &self,
        _lease: &Lease,
        _agents: &[AgentSnapshot],
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::put_agents").into())
    }

    async fn begin_step(
        &self,
        _lease: &Lease,
        _intent: &StepIntent,
    ) -> Result<StepStart, StoreError> {
        Err(todo("RunStore::begin_step").into())
    }

    async fn commit_step(&self, _lease: &Lease, _commit: StepCommit) -> Result<(), StoreError> {
        Err(todo("RunStore::commit_step").into())
    }

    async fn register_hypothesis(
        &self,
        _lease: &Lease,
        _hypothesis: HypothesisId,
        _claim: &Claim,
        _implicit: &[HypothesisId],
    ) -> Result<Registration, StoreError> {
        Err(todo("RunStore::register_hypothesis").into())
    }

    async fn put_hypothesis(
        &self,
        _lease: &Lease,
        _hypothesis: &HypothesisCandidate,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::put_hypothesis").into())
    }

    async fn hypotheses(
        &self,
        _run_id: RunId,
        _status: Option<HypothesisStatus>,
    ) -> Result<Vec<HypothesisCandidate>, StoreError> {
        Err(todo("RunStore::hypotheses").into())
    }

    async fn offer_elite(&self, _lease: &Lease, _cell: &ArchiveCell) -> Result<bool, StoreError> {
        Err(todo("RunStore::offer_elite").into())
    }

    async fn archive(&self, _run_id: RunId) -> Result<Vec<ArchiveCell>, StoreError> {
        Err(todo("RunStore::archive").into())
    }

    async fn put_receipt(
        &self,
        _lease: &Lease,
        _receipt: &StoredReceipt,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::put_receipt").into())
    }

    async fn receipt(&self, _hash: ContentHash) -> Result<StoredReceipt, StoreError> {
        Err(todo("RunStore::receipt").into())
    }

    async fn blob(&self, _hash: ContentHash) -> Result<Vec<u8>, StoreError> {
        Err(todo("RunStore::blob").into())
    }

    async fn freeze(
        &self,
        _lease: &Lease,
        _frozen: &FrozenFinalists,
    ) -> Result<ContentHash, StoreError> {
        Err(todo("RunStore::freeze").into())
    }

    async fn frozen(&self, _run_id: RunId) -> Result<Option<FrozenFinalists>, StoreError> {
        Err(todo("RunStore::frozen").into())
    }

    async fn put_certification(
        &self,
        _lease: &Lease,
        _certification: &Certification,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::put_certification").into())
    }

    async fn certificates(&self, _run_id: RunId) -> Result<Vec<VaultCertificate>, StoreError> {
        Err(todo("RunStore::certificates").into())
    }

    async fn put_checkpoint(
        &self,
        _lease: &Lease,
        _checkpoint: &TrainingCheckpoint,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::put_checkpoint").into())
    }

    async fn latest_checkpoint(
        &self,
        _run_id: RunId,
    ) -> Result<Option<TrainingCheckpoint>, StoreError> {
        Err(todo("RunStore::latest_checkpoint").into())
    }

    async fn put_batch(&self, _lease: &Lease, _batch: &RolloutBatch) -> Result<bool, StoreError> {
        Err(todo("RunStore::put_batch").into())
    }

    async fn ready_batches(
        &self,
        _lease: &Lease,
        _oldest_accepted: u64,
        _limit: u32,
    ) -> Result<Vec<RolloutBatch>, StoreError> {
        Err(todo("RunStore::ready_batches").into())
    }

    async fn consume_batches(
        &self,
        _lease: &Lease,
        _batches: &[BatchId],
        _optimizer_step: u64,
    ) -> Result<(), StoreError> {
        Err(todo("RunStore::consume_batches").into())
    }

    async fn events(
        &self,
        _run_id: RunId,
        _after: u64,
        _limit: u32,
    ) -> Result<Vec<SwarmEvent>, StoreError> {
        Err(todo("RunStore::events").into())
    }
}

#[async_trait]
impl VaultLedger for Databases {
    async fn charge(&self, _claim: &VaultClaim) -> Result<VaultCharge, StoreError> {
        Err(todo("VaultLedger::charge").into())
    }

    async fn find(&self, _freeze_hash: ContentHash) -> Result<Option<VaultCharge>, StoreError> {
        Err(todo("VaultLedger::find").into())
    }
}

#[async_trait]
impl PredictionLedger for Databases {
    async fn append(&self, _draft: &PredictionDraft) -> Result<PredictionRecord, StoreError> {
        Err(todo("PredictionLedger::append").into())
    }

    async fn due(
        &self,
        _program: ProgramId,
        _now: UnixMillis,
        _limit: u32,
    ) -> Result<Vec<PredictionRecord>, StoreError> {
        Err(todo("PredictionLedger::due").into())
    }

    async fn score(&self, _outcome: &PredictionOutcome) -> Result<(), StoreError> {
        Err(todo("PredictionLedger::score").into())
    }

    async fn calibration(
        &self,
        _program: ProgramId,
        _window: u32,
    ) -> Result<CalibrationSummary, StoreError> {
        Err(todo("PredictionLedger::calibration").into())
    }

    async fn verify_chain(&self, _program: ProgramId) -> Result<Option<u64>, StoreError> {
        Err(todo("PredictionLedger::verify_chain").into())
    }
}

#[async_trait]
impl ProjectStore for Databases {
    async fn put_program(&self, _program: &CompiledProgram) -> Result<(), StoreError> {
        Err(todo("ProjectStore::put_program").into())
    }

    async fn program(&self, _id: ProgramId) -> Result<ProgramRecord, StoreError> {
        Err(todo("ProjectStore::program").into())
    }

    async fn record_program_run(
        &self,
        _id: ProgramId,
        _at: UnixMillis,
        _health: ProgramHealth,
    ) -> Result<(), StoreError> {
        Err(todo("ProjectStore::record_program_run").into())
    }

    async fn put_adapter(
        &self,
        _job: TrainingJobId,
        _adapter: &LoraAdapterRef,
    ) -> Result<(), StoreError> {
        Err(todo("ProjectStore::put_adapter").into())
    }

    async fn promote_adapter(
        &self,
        _adapter: ContentHash,
        _receipt: ContentHash,
    ) -> Result<(), StoreError> {
        Err(todo("ProjectStore::promote_adapter").into())
    }

    async fn active_adapter(
        &self,
        _base_model: &str,
    ) -> Result<Option<LoraAdapterRef>, StoreError> {
        Err(todo("ProjectStore::active_adapter").into())
    }

    async fn put_node(&self, _node: &ClusterNode) -> Result<(), StoreError> {
        Err(todo("ProjectStore::put_node").into())
    }

    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError> {
        Err(todo("ProjectStore::nodes").into())
    }

    async fn revoke_node(&self, _id: NodeId) -> Result<(), StoreError> {
        Err(todo("ProjectStore::revoke_node").into())
    }
}

#[async_trait]
impl MemoStore for Databases {
    async fn get(&self, _key: ContentHash) -> Result<Option<Vec<u8>>, StoreError> {
        Err(todo("MemoStore::get").into())
    }

    async fn put(&self, _key: ContentHash, _value: &[u8]) -> Result<(), StoreError> {
        Err(todo("MemoStore::put").into())
    }
}
