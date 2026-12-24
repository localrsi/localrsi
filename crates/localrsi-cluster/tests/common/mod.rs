//! Fakes shared by the unit and integration tests. Uses `localrsi-types` only: `cluster` may not
//! depend on `localrsi-inference` or `localrsi-swarm`, not even for tests (`02`, ARC-04).
#![allow(dead_code)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicI64, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures_util::{StreamExt as _, stream};
use localrsi_types::{
    cluster::*, error::*, hardware::*, id::*, inference::*, num::FiniteF64, program::*,
    redact::Redacted, store::*, time::*,
};

pub const JOB: TrainingJobId = TrainingJobId([0x11; 16]);
pub const BASE: ContentHash = ContentHash([7; 32]);

/// Starts at a fixed time. Moves with the test when `running`, and by [`TestClock::advance`].
pub struct TestClock {
    offset: AtomicI64,
    running: Option<Instant>,
}

impl TestClock {
    pub fn running() -> Arc<Self> {
        Arc::new(Self {
            offset: AtomicI64::new(1_000_000),
            running: Some(Instant::now()),
        })
    }

    pub fn frozen() -> Arc<Self> {
        Arc::new(Self {
            offset: AtomicI64::new(1_000_000),
            running: None,
        })
    }

    pub fn advance(&self, ms: i64) {
        self.offset.fetch_add(ms, Ordering::SeqCst);
    }
}

impl Clock for TestClock {
    fn now(&self) -> UnixMillis {
        let run = self.running.map_or(0, |start| {
            i64::try_from(start.elapsed().as_millis()).unwrap()
        });
        UnixMillis(self.offset.load(Ordering::SeqCst) + run)
    }
}

/// Nodes only.
#[derive(Default)]
pub struct MemoryProject {
    nodes: Mutex<BTreeMap<NodeId, ClusterNode>>,
    revoked: Mutex<HashSet<NodeId>>,
}

fn unused<T>() -> Result<T, StoreError> {
    Err(StoreError::NotFound {
        entity: "not part of this fake".to_owned(),
    })
}

#[async_trait]
impl ProjectStore for MemoryProject {
    async fn put_program(&self, _: &CompiledProgram) -> Result<(), StoreError> {
        unused()
    }
    async fn program(&self, _: ProgramId) -> Result<ProgramRecord, StoreError> {
        unused()
    }
    async fn record_program_run(
        &self,
        _: ProgramId,
        _: UnixMillis,
        _: ProgramHealth,
    ) -> Result<(), StoreError> {
        unused()
    }
    async fn put_adapter(&self, _: TrainingJobId, _: &LoraAdapterRef) -> Result<(), StoreError> {
        unused()
    }
    async fn promote_adapter(&self, _: ContentHash, _: ContentHash) -> Result<(), StoreError> {
        unused()
    }
    async fn active_adapter(&self, _: &str) -> Result<Option<LoraAdapterRef>, StoreError> {
        unused()
    }
    async fn put_node(&self, node: &ClusterNode) -> Result<(), StoreError> {
        self.nodes
            .lock()
            .unwrap()
            .insert(node.node_id, node.clone());
        Ok(())
    }
    async fn nodes(&self) -> Result<Vec<ClusterNode>, StoreError> {
        let revoked = self.revoked.lock().unwrap();
        let nodes = self.nodes.lock().unwrap();
        Ok(nodes
            .values()
            .filter(|node| !revoked.contains(&node.node_id))
            .cloned()
            .collect())
    }
    async fn revoke_node(&self, id: NodeId) -> Result<(), StoreError> {
        self.revoked.lock().unwrap().insert(id);
        Ok(())
    }
}

pub fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "m".to_owned(),
        backend_model: "m".to_owned(),
        backend: BackendKind::Fake,
        endpoint: None,
        weights_hash: Some(BASE),
        parameters_millions: 1,
        context_tokens: 4_096,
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
        license: "Apache-2.0".to_owned(),
        outputs_may_train: true,
    }
}

pub fn hardware(
    chip: &str,
    thunderbolt: u8,
    os_version: &str,
    devices: &[&str],
) -> HardwareProfile {
    HardwareProfile {
        schema_version: 1,
        os: "macos".to_owned(),
        os_version: os_version.to_owned(),
        arch: "aarch64".to_owned(),
        performance_cores: 12,
        efficiency_cores: 4,
        ram_bytes: 128 << 30,
        free_disk_bytes: 1 << 40,
        accelerator: Accelerator::AppleGpu {
            chip: chip.to_owned(),
            gpu_cores: 40,
        },
        gpu_ceiling: None,
        rdma: RdmaStatus {
            thunderbolt_generation: thunderbolt,
            os_supported: true,
            enabled: Some(!devices.is_empty()),
            devices: devices.iter().map(|&device| device.to_owned()).collect(),
            blockers: vec![],
        },
        backends: vec![],
    }
}

pub fn m4_max() -> HardwareProfile {
    hardware("Apple M4 Max", 5, "26.2", &["rdma_en5"])
}

/// The answer of the fake model to a step.
pub fn answer(step: StepId) -> String {
    format!("answer to {step}")
}

pub fn step(n: u32) -> StepId {
    StepId::derive(&[&n.to_le_bytes()])
}

pub fn sampling() -> SamplingParams {
    SamplingParams {
        temperature: FiniteF64::new(1.0).unwrap(),
        top_p: FiniteF64::new(1.0).unwrap(),
        max_tokens: 64,
        stop: vec![],
        seed: Some(1),
    }
}

pub fn prompt() -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: ChatRole::User,
        content: Redacted::literal("why did orders drop?"),
        tool_call_id: None,
    }]
}

pub fn task(n: u32, adapter_version: u64) -> RolloutTask {
    RolloutTask {
        step_id: step(n),
        model: "m".to_owned(),
        adapter_version,
        messages: prompt(),
        sampling: sampling(),
    }
}

pub fn request(n: u32, adapter: Option<LoraAdapterRef>) -> CompletionRequest {
    CompletionRequest {
        schema_version: 1,
        step_id: step(n),
        model: "m".to_owned(),
        messages: prompt(),
        sampling: sampling(),
        json_schema: None,
        token_logprobs: false,
        adapter,
        deadline_ms: 30_000,
        hint: None,
        guard: Default::default(),
    }
}

/// A LoRA file of about `bytes` bytes, rank 16, whose content depends on `fill`.
pub fn lora_file(bytes: usize, fill: u8) -> Vec<u8> {
    let columns = (bytes / 2 / 2 / 16).max(1);
    let data = vec![fill; columns * 16 * 2];
    let view = |shape| {
        safetensors::tensor::TensorView::new(safetensors::Dtype::F16, shape, &data).unwrap()
    };
    let tensors = [
        ("model.layers.0.q_proj.lora_a", view(vec![columns, 16])),
        ("model.layers.0.q_proj.lora_b", view(vec![16, columns])),
    ];
    safetensors::serialize(tensors, None).unwrap()
}

/// Writes the file where a trainer would and describes it.
pub fn lora(project: &std::path::Path, version: u64, bytes: usize) -> LoraAdapterRef {
    let file = lora_file(bytes, u8::try_from(version).unwrap());
    let path = format!("trained/v{version}.safetensors");
    std::fs::create_dir_all(project.join("trained")).unwrap();
    std::fs::write(project.join(&path), &file).unwrap();
    LoraAdapterRef {
        schema_version: 1,
        // The contract of `localrsi-inference`, spelled out.
        adapter_hash: ContentHash::of_parts("localrsi.adapter.v1", &[&file]),
        version,
        base_model: "m".to_owned(),
        base_weights_hash: BASE,
        rank: 16,
        target_modules: vec!["q_proj".to_owned()],
        size_bytes: file.len() as u64,
        path,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Behavior {
    Answer,
    ToolCall,
    /// Never finishes.
    Hang,
    Fail,
}

/// Deterministic model of one worker. Checks adapters on disk as `localrsi-inference` does.
pub struct FakeBackend {
    descriptor: ModelDescriptor,
    slots: u32,
    delay: Duration,
    project_dir: PathBuf,
    pub behavior: Mutex<Behavior>,
    /// Step and adapter version of every request.
    pub seen: Mutex<Vec<(StepId, u64)>>,
    pub running: Arc<AtomicU32>,
    pub loaded: Mutex<HashMap<ContentHash, u64>>,
}

impl FakeBackend {
    pub fn new(project_dir: PathBuf, slots: u32, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            descriptor: descriptor(),
            slots,
            delay,
            project_dir,
            behavior: Mutex::new(Behavior::Answer),
            seen: Mutex::default(),
            running: Arc::default(),
            loaded: Mutex::default(),
        })
    }

    pub fn behave(&self, behavior: Behavior) {
        *self.behavior.lock().unwrap() = behavior;
    }

    pub fn seen(&self) -> Vec<(StepId, u64)> {
        self.seen.lock().unwrap().clone()
    }
}

struct Running(Arc<AtomicU32>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl InferenceBackend for FakeBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        self.slots
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let version = request
            .adapter
            .as_ref()
            .map_or(0, |adapter| adapter.version);
        if let Some(adapter) = &request.adapter {
            let loaded = self
                .loaded
                .lock()
                .unwrap()
                .get(&adapter.adapter_hash)
                .copied();
            assert_eq!(loaded, Some(version), "the adapter was not loaded first");
        }
        self.seen.lock().unwrap().push((request.step_id, version));
        let behavior = *self.behavior.lock().unwrap();
        if behavior == Behavior::Fail {
            return Err(InferenceError::ContextOverflow {
                needed: 9,
                available: 1,
            });
        }
        self.running.fetch_add(1, Ordering::SeqCst);
        let running = Running(Arc::clone(&self.running));
        let delay = self.delay;
        let text: Redacted<String> =
            serde_json::from_value(serde_json::Value::String(answer(request.step_id))).unwrap();
        let mut chunks = vec![CompletionChunk::Text { delta: text }];
        if request.token_logprobs {
            let trace = TokenTrace::new(vec![1, 2, 3], vec![-0.1, -0.2, -0.3]).unwrap();
            chunks.push(CompletionChunk::Tokens { trace });
        }
        let reason = if behavior == Behavior::ToolCall {
            chunks.push(CompletionChunk::ToolCall {
                id: "c1".to_owned(),
                name: "run_sql".to_owned(),
                arguments_json: Redacted::literal(r#"{"sql":"SELECT 1"}"#),
            });
            FinishReason::ToolCall
        } else {
            FinishReason::Stop
        };
        chunks.push(CompletionChunk::Finished {
            reason,
            usage: TokenUsage {
                prompt_tokens: 5,
                cached_prompt_tokens: 0,
                completion_tokens: 3,
            },
        });
        let wait = stream::once(async move {
            let _running = running;
            tokio::time::sleep(delay).await;
            if behavior == Behavior::Hang {
                std::future::pending::<()>().await;
            }
            stream::iter(chunks.into_iter().map(Ok))
        });
        Ok(Box::pin(wait.flatten()))
    }

    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        let dir = self.project_dir.join(&adapter.path);
        let refuse = |reason: &str| InferenceError::Adapter {
            adapter: adapter.adapter_hash,
            reason: reason.to_owned(),
        };
        for name in ["adapters.safetensors", "adapter_model.safetensors"] {
            let bytes = std::fs::read(dir.join(name)).map_err(|_| refuse("missing"))?;
            if ContentHash::of_parts("localrsi.adapter.v1", &[&bytes]) != adapter.adapter_hash {
                return Err(refuse("checksum"));
            }
        }
        self.loaded
            .lock()
            .unwrap()
            .insert(adapter.adapter_hash, adapter.version);
        Ok(())
    }

    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError> {
        self.loaded.lock().unwrap().remove(&adapter);
        Ok(())
    }
}

/// Polls until `check` holds. Panics after 20 s, which only a hung test reaches.
pub async fn eventually(what: &str, mut check: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(20);
    while !check() {
        assert!(Instant::now() < end, "timed out: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
