//! Multi-machine rollout and training.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::ClusterError,
    hardware::HardwareProfile,
    id::{BatchId, ContentHash, NodeId, StepId, TrainingJobId},
    inference::{ChatMessage, FinishReason, LoraAdapterRef, SamplingParams, TokenTrace},
    num::FiniteF64,
    time::UnixMillis,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterMode {
    /// Mode A: off-policy RLVR over an ordinary LAN.
    AsyncLan,
    /// Mode B: data-parallel LoRA training over Thunderbolt 5 RDMA.
    JacclDataParallel,
    /// Mode C: one large model sharded across Macs, used as a teacher or a swarm model.
    ShardedInference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    /// Owns state, data access, SQL execution and training.
    Coordinator,
    /// Generates text. Never receives credentials, partition files or vault values.
    RolloutWorker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeState {
    Syncing,
    Ready,
    Draining,
    Lost,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterNode {
    pub schema_version: u32,
    pub node_id: NodeId,
    pub name: String,
    pub role: NodeRole,
    pub state: NodeState,
    /// `host:port`.
    pub address: String,
    /// `of_parts("localrsi.node_cert.v1", [certificate_der])`.
    pub certificate_fingerprint: ContentHash,
    pub hardware: HardwareProfile,
    pub slots: u32,
    pub adapter_version: u64,
    /// Mean absolute log-probability difference from the trainer over 8 fixed sequences.
    /// Above 0.05 the trainer recomputes this node's log-probabilities (TR-42).
    pub logprob_drift: Option<FiniteF64>,
    /// Measured at pairing and on reconnect.
    pub link_bytes_per_second: u64,
    pub last_heartbeat: UnixMillis,
}

/// The policy that produced a turn. Stored with each model step and copied into each rollout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicyTag {
    pub base_weights_hash: ContentHash,
    /// `None` is the base model.
    pub adapter_hash: Option<ContentHash>,
    /// 0 is the base model. Grows by one per broadcast.
    pub adapter_version: u64,
}

/// One model turn to generate remotely.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutTask {
    pub step_id: StepId,
    pub model: String,
    /// The newest version at dispatch. The worker must hold exactly this one.
    pub adapter_version: u64,
    pub messages: Vec<ChatMessage>,
    pub sampling: SamplingParams,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rollout {
    pub step_id: StepId,
    /// Hash of the rendered prompt token IDs, so a tokenizer mismatch is caught.
    pub prompt_tokens_hash: ContentHash,
    pub completion: TokenTrace,
    pub finish: FinishReason,
}

/// Upstream unit: completed turns from one worker, all under one adapter version.
/// 48 KB on the wire for 7,000 completion tokens (varint IDs plus `f32` log-probabilities).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutBatch {
    pub schema_version: u32,
    pub batch_id: BatchId,
    pub job_id: TrainingJobId,
    pub node_id: NodeId,
    pub adapter_version: u64,
    pub adapter_hash: Option<ContentHash>,
    pub tokenizer_hash: ContentHash,
    pub rollouts: Vec<Rollout>,
    pub generation_ms: u64,
}

/// Downstream announcement. Bytes follow as chunks and are applied only after the hash matches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterBroadcast {
    pub schema_version: u32,
    pub job_id: TrainingJobId,
    /// `adapter.version` is strictly greater than every earlier broadcast in the job.
    pub adapter: LoraAdapterRef,
    pub chunk_bytes: u32,
    pub chunks: u32,
    /// Rollouts below this version are dropped: `version - max_staleness`.
    pub oldest_accepted: u64,
}

/// Token-level generation with adapter distribution.
/// Implemented locally over one `InferenceBackend`, and by the cluster coordinator.
#[async_trait]
pub trait RolloutPool: Send + Sync {
    fn mode(&self) -> Option<ClusterMode>;
    fn nodes(&self) -> Vec<ClusterNode>;

    /// Returns once every task has a rollout. Tasks lost with a node are reassigned.
    async fn generate(&self, tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError>;

    /// Returns when at least one node serves the new version. Others catch up in the background.
    async fn publish(&self, adapter: AdapterBroadcast) -> Result<(), ClusterError>;
}
