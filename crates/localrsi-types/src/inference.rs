//! One interface over every local and remote OpenAI-compatible backend.

use std::{fmt, pin::Pin, sync::Arc};

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    error::InferenceError,
    id::{AgentId, ContentHash, StepId},
    num::{FiniteF64, MicroUsd},
    redact::Redacted,
};

/// What may leave the machine. Ordered: each class includes the ones before it (PRD §2.11).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EgressClass {
    #[default]
    None,
    Weights,
    Transcripts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    MlxLm,
    LlamaCpp,
    MuseInference,
    Vllm,
    Ollama,
    /// Sharded cluster endpoint (exo, or `mlx_lm` under JACCL).
    ClusterShard,
    /// Remote API. Needs [`EgressClass::Transcripts`].
    RemoteApi,
    /// In-process `mistral.rs`, feature `embedded-lora`.
    Embedded,
    /// Scripted responses for tests.
    Fake,
    /// Serves a recorded run (FR-096).
    Replay,
}

/// Inputs of the PRD §3.1 slot formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFootprint {
    pub weights_bytes: u64,
    /// fp16 bytes per token in full-attention layers.
    pub kv_full_bytes_per_token: u64,
    /// fp16 bytes per token in sliding-window layers, up to `window_tokens`.
    pub kv_window_bytes_per_token: u64,
    pub window_tokens: u32,
    /// Context-independent state per slot (linear-attention layers).
    pub fixed_bytes_per_slot: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedSupport {
    Unsupported,
    /// Honored, but turns off batching. The router omits the seed (FR-036).
    DisablesBatching,
    Supported,
}

/// Measured by the FR-036 startup test, never assumed from the backend's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub batching: bool,
    pub kv_4bit: bool,
    pub prefix_cache: bool,
    pub lora_hot_swap: bool,
    pub token_logprobs: bool,
    pub constrained_json: bool,
    pub seed: SeedSupport,
}

/// Price per million tokens. Zero for local models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenPrice {
    pub prompt: MicroUsd,
    pub completion: MicroUsd,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    /// Stable catalog name, e.g. `qwen3-8b`.
    pub id: String,
    /// Name the backend expects in requests.
    pub backend_model: String,
    pub backend: BackendKind,
    /// Base URL without credentials. `None` for in-process backends.
    pub endpoint: Option<String>,
    /// Hash of the weight files, when they are local.
    pub weights_hash: Option<ContentHash>,
    pub parameters_millions: u32,
    pub context_tokens: u32,
    pub footprint: MemoryFootprint,
    pub capabilities: BackendCapabilities,
    pub price: TokenPrice,
    /// SPDX identifier.
    pub license: String,
    /// Whether the license lets outputs train another model. Checked before distillation.
    pub outputs_may_train: bool,
}

/// A LoRA adapter on local disk, identified by the hash of its safetensors file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraAdapterRef {
    pub schema_version: u32,
    pub adapter_hash: ContentHash,
    /// Monotonic within a training job; 0 is "base model, no adapter".
    pub version: u64,
    pub base_model: String,
    pub base_weights_hash: ContentHash,
    pub rank: u32,
    pub target_modules: Vec<String>,
    pub size_bytes: u64,
    /// Relative to the project directory.
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: Redacted<String>,
    /// Set on `Tool` messages: the call being answered.
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: FiniteF64,
    pub top_p: FiniteF64,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    /// Dropped by the router unless the backend reports [`SeedSupport::Supported`].
    pub seed: Option<u64>,
}

/// Placement only. Never hashed, and never changes the generated text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementHint {
    /// Turns of one agent prefer one node.
    pub affinity: AgentId,
    /// Cumulative prefix hashes, most shared first.
    pub prefix: [u64; 4],
    pub warm: bool,
}

/// Shared by all copies of one prompt: the request, its clones and the body that a backend sends.
/// What it holds is dropped with the last of them, so its owner learns when the prompt has left the
/// memory (ARC-20). It never leaves the process.
#[derive(Clone, Default)]
pub struct PromptGuard(Option<Arc<dyn Send + Sync>>);

impl PromptGuard {
    #[must_use]
    pub fn new(held: Arc<dyn Send + Sync>) -> Self {
        Self(Some(held))
    }
}

impl fmt::Debug for PromptGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_some() { "held" } else { "none" })
    }
}

/// Two requests that ask for the same are equal, whoever waits for their end.
impl PartialEq for PromptGuard {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub schema_version: u32,
    /// Idempotency key and replay lookup key.
    pub step_id: StepId,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub sampling: SamplingParams,
    /// JSON Schema text for constrained decoding, when the backend supports it.
    pub json_schema: Option<String>,
    /// Ask for the sampled token IDs and their log-probabilities (rollouts only).
    pub token_logprobs: bool,
    pub adapter: Option<LoraAdapterRef>,
    pub deadline_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<PlacementHint>,
    /// The last field, so it is dropped after the messages.
    #[serde(skip)]
    pub guard: PromptGuard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub cached_prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// A stream is zero or more `Text`/`Tokens`/`ToolCall`, then exactly one `Finished`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CompletionChunk {
    Text {
        delta: Redacted<String>,
    },
    /// Present only when `token_logprobs` was requested.
    Tokens {
        trace: TokenTrace,
    },
    /// Emitted once per call, after its arguments are complete.
    ToolCall {
        id: String,
        name: String,
        arguments_json: Redacted<String>,
    },
    Finished {
        reason: FinishReason,
        usage: TokenUsage,
    },
}

/// Parallel token IDs and natural-log probabilities under the sampling policy.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(try_from = "RawTokenTrace")]
pub struct TokenTrace {
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
}

#[derive(Deserialize)]
struct RawTokenTrace {
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
}

impl TryFrom<RawTokenTrace> for TokenTrace {
    type Error = InferenceError;
    fn try_from(raw: RawTokenTrace) -> Result<Self, InferenceError> {
        Self::new(raw.tokens, raw.logprobs)
    }
}

impl TokenTrace {
    /// Requires equal lengths and finite log-probabilities no greater than zero.
    pub fn new(tokens: Vec<u32>, logprobs: Vec<f32>) -> Result<Self, InferenceError> {
        let valid = tokens.len() == logprobs.len()
            && logprobs
                .iter()
                .all(|value| value.is_finite() && *value <= 0.0);
        if valid {
            Ok(Self { tokens, logprobs })
        } else {
            Err(InferenceError::Protocol {
                reason: "invalid token trace".to_owned(),
            })
        }
    }

    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[must_use]
    pub fn logprobs(&self) -> &[f32] {
        &self.logprobs
    }
}

pub type CompletionStream =
    Pin<Box<dyn Stream<Item = Result<CompletionChunk, InferenceError>> + Send + 'static>>;

/// Dropping the returned stream cancels generation and frees the slot.
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    fn descriptor(&self) -> &ModelDescriptor;

    /// Slots currently admitted. Falls after an out-of-memory response (FR-035).
    fn slots(&self) -> u32;

    async fn health(&self) -> Result<(), InferenceError>;

    /// Waits for a slot, then starts generation.
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionStream, InferenceError>;

    /// Later requests may name this adapter. In-flight requests keep theirs (FR-037).
    async fn load_adapter(&self, adapter: &LoraAdapterRef) -> Result<(), InferenceError>;

    /// Frees the adapter once no request uses it.
    async fn unload_adapter(&self, adapter: ContentHash) -> Result<(), InferenceError>;

    /// Restarts a server that this process started. The default is for servers of the user.
    async fn restart(&self) -> Result<(), InferenceError> {
        Err(InferenceError::Unsupported {
            capability: "restart".to_owned(),
        })
    }
}
