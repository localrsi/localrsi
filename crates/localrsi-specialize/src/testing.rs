//! Deterministic fakes of every capability this crate is given.
#![allow(clippy::unimplemented)] // a call that no test expects

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Mutex, MutexGuard},
};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use localrsi_types::{
    cluster::{ClusterNode, RolloutBatch},
    error::*,
    hardware::{Accelerator, HardwareProfile, RdmaStatus},
    id::*,
    inference::*,
    num::{FiniteF64, UnitF64},
    program::CompiledProgram,
    redact::{Redacted, RedactionReport, Redactor},
    sidecar::*,
    specialize::*,
    store::*,
    swarm::*,
    time::UnixMillis,
    verify::*,
};
use std::borrow::Cow;

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap()
}

pub(crate) fn f(value: f64) -> FiniteF64 {
    FiniteF64::new(value).unwrap()
}

pub(crate) fn u(value: f64) -> UnitF64 {
    UnitF64::new(value).unwrap()
}

pub(crate) fn hash(tag: &str) -> ContentHash {
    ContentHash::of_parts("test", &[tag.as_bytes()])
}

pub(crate) struct PlainRedactor;

impl Redactor for PlainRedactor {
    fn redact_str<'a>(&self, input: &'a str) -> (Cow<'a, str>, RedactionReport) {
        (
            Cow::Owned(input.replace("hunter2", "[REDACTED]")),
            RedactionReport::default(),
        )
    }

    fn redact_json(&self, input: &str) -> Result<(String, RedactionReport), RedactError> {
        Ok((
            self.redact_str(input).0.into_owned(),
            RedactionReport::default(),
        ))
    }

    fn stream(&self) -> Box<dyn localrsi_types::redact::RedactionStream> {
        unimplemented!()
    }
}

// ---------------------------------------------------------------- requests

pub(crate) fn grpo_method() -> TrainMethod {
    TrainMethod::Grpo { grpo: grpo_spec() }
}

pub(crate) fn grpo_spec() -> GrpoSpec {
    GrpoSpec {
        group_size: 4,
        clip_ratio: f(0.2),
        kl_target: f(0.01),
        kl_beta: f(0.02),
        token_budget: 1024,
        temperature: f(0.9),
        synthetic_share: u(0.2),
        reward: crate::trajectory::tests::policy(),
    }
}

pub(crate) fn train_request(method: TrainMethod) -> TrainRequest {
    TrainRequest {
        schema_version: 1,
        job_id: TrainingJobId::derive(&[b"job"]),
        method,
        base_model: "qwen3-4b".into(),
        base_weights_hash: ContentHash::of_parts("test", &[]),
        init_adapter: None,
        lora: LoraSpec {
            rank: 4,
            alpha: f(4.0),
            target_modules: vec!["q_proj".into()],
        },
        hyper: TrainHyper {
            learning_rate: f(1e-4),
            batch_size: 1,
            gradient_accumulation: 1,
            max_sequence_tokens: 4096,
            max_steps: 6,
            checkpoint_every_ms: 600_000,
        },
        dataset_hash: None,
        seed: 7,
        memory_limit_bytes: 1 << 34,
        max_spend: None,
    }
}

pub(crate) fn adapter_ref(version: u64) -> LoraAdapterRef {
    LoraAdapterRef {
        schema_version: 1,
        adapter_hash: hash(&format!("adapter {version}")),
        version,
        base_model: "qwen3-4b".into(),
        base_weights_hash: ContentHash::of_parts("test", &[]),
        rank: 4,
        target_modules: vec!["q_proj".into()],
        size_bytes: 1,
        path: format!("adapters/{version}"),
    }
}

pub(crate) fn checkpoint(step: u64) -> TrainingCheckpoint {
    TrainingCheckpoint {
        schema_version: 1,
        job_id: TrainingJobId::derive(&[b"job"]),
        step,
        adapter: adapter_ref(step),
        skeptic_adapter: None,
        optimizer_hash: hash("optimizer"),
        rng_hash: hash("rng"),
        data_cursor: 0,
        metrics: TrainMetrics::default(),
        path: format!("checkpoints/step-{step}"),
    }
}

pub(crate) fn hardware() -> HardwareProfile {
    HardwareProfile {
        schema_version: 1,
        os: "macos".into(),
        os_version: "26.2".into(),
        arch: "arm64".into(),
        performance_cores: 8,
        efficiency_cores: 4,
        ram_bytes: 32 << 30,
        free_disk_bytes: 100 << 30,
        accelerator: Accelerator::None,
        gpu_ceiling: None,
        rdma: RdmaStatus {
            thunderbolt_generation: 4,
            os_supported: false,
            enabled: None,
            devices: vec![],
            blockers: vec![],
        },
        backends: vec![],
    }
}

// ---------------------------------------------------------------- project store

#[derive(Default)]
pub(crate) struct MemoryProject {
    adapters: Mutex<BTreeMap<ContentHash, LoraAdapterRef>>,
    active: Mutex<BTreeMap<String, (ContentHash, ContentHash)>>,
}

impl MemoryProject {
    pub fn last_receipt(&self) -> Option<ContentHash> {
        lock(&self.active)
            .values()
            .next()
            .map(|(_, receipt)| *receipt)
    }

    pub fn known(&self, adapter: &LoraAdapterRef) {
        lock(&self.adapters).insert(adapter.adapter_hash, adapter.clone());
    }
}

#[async_trait]
impl ProjectStore for MemoryProject {
    async fn put_program(&self, _: &CompiledProgram) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn program(&self, _: ProgramId) -> Result<ProgramRecord, StoreError> {
        unimplemented!()
    }
    async fn record_program_run(
        &self,
        _: ProgramId,
        _: UnixMillis,
        _: localrsi_types::program::ProgramHealth,
    ) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn put_adapter(&self, _: TrainingJobId, a: &LoraAdapterRef) -> Result<(), StoreError> {
        self.known(a);
        Ok(())
    }
    async fn promote_adapter(&self, a: ContentHash, r: ContentHash) -> Result<(), StoreError> {
        let adapter = lock(&self.adapters)
            .get(&a)
            .cloned()
            .ok_or(StoreError::NotFound {
                entity: "adapter".into(),
            })?;
        lock(&self.active).insert(adapter.base_model, (a, r));
        Ok(())
    }
    async fn active_adapter(&self, base: &str) -> Result<Option<LoraAdapterRef>, StoreError> {
        let active = lock(&self.active).get(base).copied();
        Ok(active.and_then(|(a, _)| lock(&self.adapters).get(&a).cloned()))
    }
    async fn put_node(&self, _: &ClusterNode) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError> {
        unimplemented!()
    }
    async fn revoke_node(&self, _: NodeId) -> Result<(), StoreError> {
        unimplemented!()
    }
}

// ---------------------------------------------------------------- run store

pub(crate) struct MemoryRuns {
    pub record: Mutex<RunRecord>,
    pub receipts: Mutex<Vec<StoredReceipt>>,
    pub blobs: Mutex<BTreeMap<ContentHash, Vec<u8>>>,
    pub checkpoints: Mutex<Vec<TrainingCheckpoint>>,
    pub batches: Mutex<BTreeMap<BatchId, bool>>,
    pub registered: Mutex<BTreeMap<HypothesisId, Registration>>,
    /// The first claim of each hypothesis.
    pub claims: Mutex<Vec<Claim>>,
    pub phases: Mutex<Vec<RunPhase>>,
}

impl MemoryRuns {
    pub fn new(config: RunConfig) -> Self {
        Self {
            record: Mutex::new(RunRecord {
                run: NewRun {
                    run_id: RunId::derive(&[b"run"]),
                    config,
                    config_hash: hash("config"),
                    code_version: "test".into(),
                },
                phase: RunPhase::Connect,
                status: RunStatus::Running,
                dataset_fingerprint: None,
                split_hash: None,
                freeze_hash: None,
                m_run: 0,
                spend: SpendSummary::default(),
                last_seq: 0,
            }),
            receipts: Mutex::default(),
            blobs: Mutex::default(),
            checkpoints: Mutex::default(),
            batches: Mutex::default(),
            registered: Mutex::default(),
            claims: Mutex::default(),
            phases: Mutex::default(),
        }
    }

    pub fn lease(&self) -> Lease {
        Lease {
            run_id: lock(&self.record).run.run_id,
            owner: "test".into(),
            epoch: 1,
            expires_at: UnixMillis(i64::MAX),
        }
    }

    pub fn bodies(&self, kind: ReceiptKind) -> Vec<serde_json::Value> {
        lock(&self.receipts)
            .iter()
            .filter(|r| r.kind == kind)
            .map(|r| serde_json::from_str(&r.body_json).unwrap())
            .collect()
    }
}

#[async_trait]
impl RunStore for MemoryRuns {
    async fn create_run(&self, _: &NewRun) -> Result<RunRecord, StoreError> {
        unimplemented!()
    }
    async fn run(&self, _: RunId) -> Result<RunRecord, StoreError> {
        let mut record = lock(&self.record).clone();
        record.m_run = lock(&self.registered).len() as u64;
        Ok(record)
    }
    async fn acquire_lease(&self, _: RunId, _: &str, _: u64) -> Result<Lease, StoreError> {
        unimplemented!()
    }
    async fn renew_lease(&self, lease: &Lease, _: u64) -> Result<Lease, StoreError> {
        Ok(lease.clone())
    }
    async fn release_lease(&self, _: Lease) -> Result<(), StoreError> {
        Ok(())
    }
    async fn advance_phase(
        &self,
        _: &Lease,
        from: RunPhase,
        to: RunPhase,
    ) -> Result<(), StoreError> {
        let mut record = lock(&self.record);
        if record.phase != from || to as u8 != from as u8 + 1 {
            return Err(StoreError::IllegalTransition {
                from: format!("{from:?}"),
                to: format!("{to:?}"),
            });
        }
        record.phase = to;
        lock(&self.phases).push(to);
        Ok(())
    }
    async fn set_status(&self, _: &Lease, status: RunStatus) -> Result<(), StoreError> {
        lock(&self.record).status = status;
        Ok(())
    }
    async fn seal(&self, _: &Lease, d: ContentHash, s: ContentHash) -> Result<(), StoreError> {
        let mut record = lock(&self.record);
        (record.dataset_fingerprint, record.split_hash) = (Some(d), Some(s));
        Ok(())
    }
    async fn agents(&self, _: RunId) -> Result<Vec<AgentSnapshot>, StoreError> {
        unimplemented!()
    }
    async fn put_agents(&self, _: &Lease, _: &[AgentSnapshot]) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn begin_step(&self, _: &Lease, _: &StepIntent) -> Result<StepStart, StoreError> {
        unimplemented!()
    }
    async fn commit_step(&self, _: &Lease, _: StepCommit) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn register_hypothesis(
        &self,
        _: &Lease,
        id: HypothesisId,
        claim: &Claim,
        _: &[HypothesisId],
    ) -> Result<Registration, StoreError> {
        let claim_hash = ContentHash::of_json("localrsi.claim.v1", claim)?;
        let mut registered = lock(&self.registered);
        Ok(*registered.entry(id).or_insert_with(|| {
            lock(&self.claims).push(claim.clone());
            Registration {
                hypothesis_id: id,
                claim_hash,
            }
        }))
    }
    async fn put_hypothesis(&self, _: &Lease, _: &HypothesisCandidate) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn hypotheses(
        &self,
        _: RunId,
        _: Option<HypothesisStatus>,
    ) -> Result<Vec<HypothesisCandidate>, StoreError> {
        unimplemented!()
    }
    async fn offer_elite(&self, _: &Lease, _: &ArchiveCell) -> Result<bool, StoreError> {
        unimplemented!()
    }
    async fn archive(&self, _: RunId) -> Result<Vec<ArchiveCell>, StoreError> {
        Ok(vec![])
    }
    async fn put_receipt(&self, _: &Lease, receipt: &StoredReceipt) -> Result<(), StoreError> {
        lock(&self.receipts).push(receipt.clone());
        Ok(())
    }
    async fn receipt(&self, hash: ContentHash) -> Result<StoredReceipt, StoreError> {
        let found = lock(&self.receipts)
            .iter()
            .find(|r| r.receipt_hash == hash)
            .cloned();
        found.ok_or(StoreError::NotFound {
            entity: "receipt".into(),
        })
    }
    async fn blob(&self, hash: ContentHash) -> Result<Vec<u8>, StoreError> {
        let found = lock(&self.blobs).get(&hash).cloned();
        found.ok_or(StoreError::NotFound {
            entity: "blob".into(),
        })
    }
    async fn freeze(&self, _: &Lease, _: &FrozenFinalists) -> Result<ContentHash, StoreError> {
        unimplemented!()
    }
    async fn frozen(&self, _: RunId) -> Result<Option<FrozenFinalists>, StoreError> {
        Ok(None)
    }
    async fn put_certification(&self, _: &Lease, _: &Certification) -> Result<(), StoreError> {
        unimplemented!()
    }
    async fn certificates(&self, _: RunId) -> Result<Vec<VaultCertificate>, StoreError> {
        Ok(vec![])
    }
    async fn put_checkpoint(&self, _: &Lease, c: &TrainingCheckpoint) -> Result<(), StoreError> {
        lock(&self.checkpoints).push(c.clone());
        Ok(())
    }
    async fn latest_checkpoint(&self, _: RunId) -> Result<Option<TrainingCheckpoint>, StoreError> {
        Ok(lock(&self.checkpoints).last().cloned())
    }
    async fn put_batch(&self, _: &Lease, batch: &RolloutBatch) -> Result<bool, StoreError> {
        Ok(lock(&self.batches).insert(batch.batch_id, false).is_none())
    }
    async fn ready_batches(
        &self,
        _: &Lease,
        _: u64,
        _: u32,
    ) -> Result<Vec<RolloutBatch>, StoreError> {
        Ok(vec![])
    }
    async fn consume_batches(&self, _: &Lease, ids: &[BatchId], _: u64) -> Result<(), StoreError> {
        let mut batches = lock(&self.batches);
        for id in ids {
            assert_eq!(
                batches.insert(*id, true),
                Some(false),
                "a batch trains exactly once"
            );
        }
        Ok(())
    }
    async fn events(&self, _: RunId, _: u64, _: u32) -> Result<Vec<SwarmEvent>, StoreError> {
        Ok(vec![])
    }
}

// ---------------------------------------------------------------- sidecar host

pub(crate) enum ScriptedTurn {
    Replies(Vec<SidecarReply>),
    Crash(Vec<SidecarReply>, SidecarError),
}

/// Answers each call with the next turn of a script.
pub(crate) struct ScriptedHost {
    script: std::sync::Arc<Mutex<VecDeque<ScriptedTurn>>>,
    seen: std::sync::Arc<Mutex<Vec<String>>>,
    requests: std::sync::Arc<Mutex<Vec<SidecarRequest>>>,
}

impl ScriptedHost {
    pub fn new(turns: Vec<ScriptedTurn>) -> Self {
        Self {
            script: std::sync::Arc::new(Mutex::new(turns.into())),
            seen: std::sync::Arc::default(),
            requests: std::sync::Arc::default(),
        }
    }

    pub fn seen(&self) -> Vec<String> {
        lock(&self.seen).clone()
    }

    pub fn requests(&self) -> Vec<SidecarRequest> {
        lock(&self.requests).clone()
    }
}

struct ScriptedSession {
    hello: SidecarHello,
    script: std::sync::Arc<Mutex<VecDeque<ScriptedTurn>>>,
    seen: std::sync::Arc<Mutex<Vec<String>>>,
    requests: std::sync::Arc<Mutex<Vec<SidecarRequest>>>,
}

#[async_trait]
impl SidecarHost for ScriptedHost {
    async fn open(&self, spec: SidecarSpec) -> Result<Box<dyn SidecarSession>, SidecarError> {
        lock(&self.seen).push("open".into());
        Ok(Box::new(ScriptedSession {
            hello: SidecarHello {
                kind: spec.kind,
                worker_version: "0".into(),
                token: String::new(),
                pid: 1,
                libraries: vec![],
            },
            script: self.script.clone(),
            seen: self.seen.clone(),
            requests: self.requests.clone(),
        }))
    }
}

#[async_trait]
impl SidecarSession for ScriptedSession {
    fn hello(&self) -> &SidecarHello {
        &self.hello
    }

    async fn call(
        &mut self,
        request: SidecarRequest,
        _input: Vec<RecordBatch>,
        _deadline_ms: u64,
    ) -> Result<SidecarStream, SidecarError> {
        lock(&self.seen).push(match &request {
            SidecarRequest::Train { .. } => "train".into(),
            SidecarRequest::TrainStep { step, .. } => format!("train_step {step}"),
            SidecarRequest::Preflight { .. } => "preflight".into(),
            _ => "other".into(),
        });
        lock(&self.requests).push(request);
        let turn = lock(&self.script).pop_front();
        let ok = |replies: Vec<SidecarReply>| -> Vec<Result<SidecarItem, SidecarError>> {
            replies
                .into_iter()
                .map(|r| Ok(SidecarItem::Reply(r)))
                .collect()
        };
        let items = match turn {
            None => vec![],
            Some(ScriptedTurn::Replies(replies)) => ok(replies),
            Some(ScriptedTurn::Crash(replies, error)) => {
                let mut items = ok(replies);
                items.push(Err(error));
                items
            }
        };
        Ok(stream::iter(items).boxed())
    }

    async fn shutdown(self: Box<Self>) -> Result<(), SidecarError> {
        Ok(())
    }
}

// ---------------------------------------------------------------- inference

pub(crate) fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "qwen3-4b".into(),
        backend_model: "qwen3-4b".into(),
        backend: BackendKind::Fake,
        endpoint: None,
        weights_hash: Some(ContentHash::of_parts("test", &[])),
        parameters_millions: 4_000,
        context_tokens: 32_768,
        footprint: MemoryFootprint {
            weights_bytes: 1,
            kv_full_bytes_per_token: 1,
            kv_window_bytes_per_token: 0,
            window_tokens: 0,
            fixed_bytes_per_slot: 0,
        },
        capabilities: BackendCapabilities {
            batching: true,
            kv_4bit: false,
            prefix_cache: true,
            lora_hot_swap: true,
            token_logprobs: true,
            constrained_json: false,
            seed: SeedSupport::Supported,
        },
        price: TokenPrice::default(),
        license: "Apache-2.0".into(),
        outputs_may_train: true,
    }
}

type Answer = dyn Fn(&CompletionRequest) -> String + Send + Sync;

/// Answers with a function of the request. One token per character.
pub(crate) struct EchoBackend {
    descriptor: ModelDescriptor,
    loaded: Mutex<BTreeMap<ContentHash, u64>>,
    answer: Box<Answer>,
}

impl Default for EchoBackend {
    fn default() -> Self {
        Self::answering(|request| format!("{}", request.step_id))
    }
}

impl EchoBackend {
    pub fn answering(
        answer: impl Fn(&CompletionRequest) -> String + Send + Sync + 'static,
    ) -> Self {
        Self {
            descriptor: descriptor(),
            loaded: Mutex::default(),
            answer: Box::new(answer),
        }
    }

    pub fn loaded(&self) -> usize {
        lock(&self.loaded).len()
    }
}

#[async_trait]
impl InferenceBackend for EchoBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
    fn slots(&self) -> u32 {
        4
    }
    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        if let Some(adapter) = &request.adapter {
            assert!(
                lock(&self.loaded).contains_key(&adapter.adapter_hash),
                "adapter is not loaded"
            );
        }
        let text = (self.answer)(&request);
        let tokens: Vec<u32> = text.chars().map(u32::from).collect();
        let usage = TokenUsage {
            prompt_tokens: 10,
            cached_prompt_tokens: 0,
            completion_tokens: tokens.len() as u32,
        };
        let logprobs = vec![-0.5; tokens.len()];
        let mut chunks = vec![Ok(CompletionChunk::Text {
            delta: Redacted::text(&PlainRedactor, &text),
        })];
        if request.token_logprobs {
            chunks.push(
                TokenTrace::new(tokens, logprobs).map(|trace| CompletionChunk::Tokens { trace }),
            );
        }
        chunks.push(Ok(CompletionChunk::Finished {
            reason: FinishReason::Stop,
            usage,
        }));
        Ok(stream::iter(chunks).boxed())
    }
    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        lock(&self.loaded).insert(adapter.adapter_hash, adapter.version);
        Ok(())
    }
    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError> {
        lock(&self.loaded).remove(&adapter);
        Ok(())
    }
}
