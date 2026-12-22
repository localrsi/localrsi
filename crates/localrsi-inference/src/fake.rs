//! Scripted backend for tests and benchmarks (FR-039). Uses no network, no clock and no RNG.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use async_trait::async_trait;
use futures_util::stream;
use localrsi_types::{
    error::InferenceError,
    id::{ContentHash, StepId},
    inference::{
        BackendCapabilities, BackendKind, CompletionChunk, CompletionRequest, CompletionStream,
        FinishReason, InferenceBackend, LoraAdapterRef, MemoryFootprint, ModelDescriptor,
        SeedSupport, TokenPrice, TokenTrace, TokenUsage,
    },
    redact::Redacted,
};
use tokio::time::{Instant, sleep, timeout_at};

use crate::{
    adapter::{AdapterLease, AdapterStatus, Handle, Registry},
    admission::{Admission, Permit},
    affinity::prefix_of,
    failure::saturate,
};

const CONTEXT: u32 = 32_768;
/// Requests kept for [`ScriptedBackend::seen`].
const SEEN_MAX: usize = 4096;
const WORDS: [&str; 16] = [
    "orders", "region", "rate", "drop", "month", "check", "median", "churn", "north", "segment",
    "volume", "price", "week", "cohort", "stable", "shift",
];

/// What one request gets. Without a `Finished` chunk or a failure at the end, `Finished` with
/// `Stop` is added.
#[derive(Debug, Clone, Default)]
pub struct Script(Vec<ScriptEvent>);

#[derive(Debug, Clone)]
pub enum ScriptEvent {
    Chunk(CompletionChunk),
    Wait(Duration),
    /// As the first event, `complete` itself fails.
    Fail(ScriptedFailure),
}

/// [`InferenceError`] cannot be cloned, so scripts name the failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptedFailure {
    Connect,
    Saturated {
        retry_after_ms: u64,
    },
    Http(u16),
    /// Also halves the slots, as the router does.
    OutOfMemory,
    Protocol,
    Deadline,
}

impl Script {
    /// `text` must be compiled in, because it is not redacted.
    #[must_use]
    pub fn text(text: &'static str) -> Self {
        Self::default().then(ScriptEvent::Chunk(CompletionChunk::Text {
            delta: Redacted::literal(text),
        }))
    }

    #[must_use]
    pub fn fail(failure: ScriptedFailure) -> Self {
        Self::default().then(ScriptEvent::Fail(failure))
    }

    #[must_use]
    pub fn then(mut self, event: ScriptEvent) -> Self {
        self.0.push(event);
        self
    }

    #[must_use]
    pub fn finish(self, reason: FinishReason, usage: TokenUsage) -> Self {
        self.then(ScriptEvent::Chunk(CompletionChunk::Finished {
            reason,
            usage,
        }))
    }
}

/// One request as the backend saw it, without its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeenRequest {
    pub step_id: StepId,
    pub adapter: Option<(ContentHash, u64)>,
    pub prefix: [u64; 4],
    pub messages: usize,
}

#[derive(Default)]
struct State {
    by_step: HashMap<StepId, Script>,
    queue: VecDeque<Script>,
    seen: VecDeque<SeenRequest>,
}

/// Answers from, in this order: the script of the `StepId`, the queue, and a text that depends
/// only on the seed and the `StepId`.
pub struct ScriptedBackend {
    seed: u64,
    descriptor: ModelDescriptor,
    admission: Arc<Admission>,
    adapters: Arc<Registry>,
    state: Mutex<State>,
}

pub(crate) const fn capabilities() -> BackendCapabilities {
    BackendCapabilities {
        batching: true,
        kv_4bit: false,
        prefix_cache: true,
        lora_hot_swap: true,
        token_logprobs: true,
        constrained_json: false,
        seed: SeedSupport::Supported,
    }
}

pub(crate) fn descriptor(id: &str, backend: BackendKind) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        backend_model: id.to_owned(),
        backend,
        endpoint: None,
        weights_hash: None,
        parameters_millions: 0,
        context_tokens: CONTEXT,
        footprint: MemoryFootprint {
            weights_bytes: 0,
            kv_full_bytes_per_token: 0,
            kv_window_bytes_per_token: 0,
            window_tokens: 0,
            fixed_bytes_per_slot: 0,
        },
        capabilities: capabilities(),
        price: TokenPrice::default(),
        license: "Apache-2.0".to_owned(),
        outputs_may_train: false,
    }
}

impl ScriptedBackend {
    /// 128 slots.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_slots(seed, 128)
    }

    #[must_use]
    pub fn with_slots(seed: u64, slots: u32) -> Self {
        Self {
            seed,
            descriptor: descriptor("fake", BackendKind::Fake),
            admission: Admission::new(seed, slots),
            adapters: Arc::default(),
            state: Mutex::default(),
        }
    }

    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        f(&mut self.state.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// For every request with this ID.
    pub fn script(&self, step: StepId, script: Script) {
        self.with(|state| state.by_step.insert(step, script));
    }

    /// For the next request that has no script of its own.
    pub fn push(&self, script: Script) {
        self.with(|state| state.queue.push_back(script));
    }

    /// The last 4,096 requests, oldest first.
    #[must_use]
    pub fn seen(&self) -> Vec<SeenRequest> {
        self.with(|state| state.seen.iter().copied().collect())
    }

    #[must_use]
    pub fn active(&self) -> u32 {
        self.admission.active()
    }

    #[must_use]
    pub fn adapters(&self) -> Vec<AdapterStatus> {
        self.adapters.status()
    }

    fn default_script(&self, request: &CompletionRequest) -> Script {
        let hash = ContentHash::of_parts(
            "localrsi.fake.v1",
            &[&self.seed.to_le_bytes(), &request.step_id.0],
        );
        let count = (4 + usize::from(hash.0[0] % 12))
            .min(request.sampling.max_tokens as usize)
            .min(hash.0.len());
        let mut script = Script::default();
        for (at, byte) in hash.0[..count].iter().enumerate() {
            let token = u32::from(byte % 16);
            if request.token_logprobs
                && let Ok(trace) = TokenTrace::new(vec![token], vec![-f32::from(*byte) / 64.0])
            {
                script
                    .0
                    .push(ScriptEvent::Chunk(CompletionChunk::Tokens { trace }));
            }
            let word = WORDS[token as usize];
            if at > 0 {
                script = script.then(ScriptEvent::Chunk(CompletionChunk::Text {
                    delta: Redacted::literal(" "),
                }));
            }
            script = script.then(ScriptEvent::Chunk(CompletionChunk::Text {
                delta: Redacted::literal(word),
            }));
        }
        let bytes: usize = request.messages.iter().map(|m| m.content.get().len()).sum();
        script.finish(
            FinishReason::Stop,
            TokenUsage {
                prompt_tokens: saturate(bytes.div_ceil(4) as u64),
                cached_prompt_tokens: 0,
                completion_tokens: saturate(count as u64),
            },
        )
    }
}

struct Playback {
    events: VecDeque<ScriptEvent>,
    held: Option<(Permit, Option<AdapterLease>)>,
    deadline: Instant,
}

impl Playback {
    fn fail(&mut self, failure: ScriptedFailure) -> InferenceError {
        let held = self.held.take();
        let http = |status, text| InferenceError::Http {
            status,
            message: Redacted::literal(text),
        };
        match failure {
            ScriptedFailure::Connect => InferenceError::Connect("scripted".into()),
            ScriptedFailure::Saturated { retry_after_ms } => {
                InferenceError::Saturated { retry_after_ms }
            }
            ScriptedFailure::Http(status) => http(status, "scripted"),
            ScriptedFailure::OutOfMemory => {
                if let Some((permit, _)) = &held {
                    permit.out_of_memory();
                }
                http(500, "scripted: out of memory")
            }
            ScriptedFailure::Protocol => InferenceError::Protocol {
                reason: "scripted".to_owned(),
            },
            ScriptedFailure::Deadline => InferenceError::Deadline,
        }
    }

    async fn next(&mut self) -> Option<Result<CompletionChunk, InferenceError>> {
        self.held.as_ref()?;
        loop {
            match self.events.pop_front() {
                Some(ScriptEvent::Wait(time)) => {
                    if timeout_at(self.deadline, sleep(time)).await.is_err() {
                        return Some(Err(self.fail(ScriptedFailure::Deadline)));
                    }
                }
                Some(ScriptEvent::Fail(failure)) => return Some(Err(self.fail(failure))),
                Some(ScriptEvent::Chunk(chunk)) => {
                    if matches!(chunk, CompletionChunk::Finished { .. }) {
                        self.held = None;
                    }
                    return Some(Ok(chunk));
                }
                None => {
                    self.held = None;
                    return Some(Ok(CompletionChunk::Finished {
                        reason: FinishReason::Stop,
                        usage: TokenUsage::default(),
                    }));
                }
            }
        }
    }
}

#[async_trait]
impl InferenceBackend for ScriptedBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn slots(&self) -> u32 {
        self.admission.limit()
    }

    async fn health(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    /// Accepts any model name.
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError> {
        let wait = Duration::from_millis(request.deadline_ms.min(u64::from(u32::MAX)));
        let deadline = Instant::now() + wait;
        let permit = timeout_at(deadline, self.admission.acquire(request.step_id))
            .await
            .map_err(|_| InferenceError::Deadline)?;
        let adapter = match &request.adapter {
            Some(adapter) if adapter.version > 0 => Some(self.adapters.lease(adapter).map_err(
                |reason| InferenceError::Adapter {
                    adapter: adapter.adapter_hash,
                    reason,
                },
            )?),
            _ => None,
        };
        let tag = adapter.as_ref().map(|adapter| adapter.tag);
        let seen = SeenRequest {
            step_id: request.step_id,
            adapter: tag,
            prefix: request.hint.map_or_else(
                || prefix_of(&request.model, tag.map(|tag| tag.0), &request.messages),
                |hint| hint.prefix,
            ),
            messages: request.messages.len(),
        };
        let script = self.with(|state| {
            if state.seen.len() == SEEN_MAX {
                state.seen.pop_front();
            }
            state.seen.push_back(seen);
            let own = state.by_step.get(&request.step_id).cloned();
            own.or_else(|| state.queue.pop_front())
        });
        let script = script.unwrap_or_else(|| self.default_script(&request));
        let mut playback = Playback {
            events: script.0.into(),
            held: Some((permit, adapter)),
            deadline,
        };
        if let Some(ScriptEvent::Fail(failure)) = playback.events.front() {
            let failure = *failure;
            return Err(playback.fail(failure));
        }
        Ok(Box::pin(stream::unfold(playback, async |mut playback| {
            playback.next().await.map(|item| (item, playback))
        })))
    }

    /// Reads no file.
    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError> {
        let loaded = self.adapters.revive(adapter);
        let loaded = loaded.map_err(|reason| InferenceError::Adapter {
            adapter: adapter.adapter_hash,
            reason,
        })?;
        if !loaded {
            self.adapters.insert(adapter.clone(), Handle::LlamaId(0));
        }
        Ok(())
    }

    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError> {
        if self.adapters.retire(adapter).await.is_some() {
            self.adapters.remove(adapter);
        }
        Ok(())
    }
}
