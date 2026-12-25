//! Live view of a run and the commands that steer it (spec `08`, sections 7.4 and 10).

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    id::RunId,
    num::MicroUsd,
    swarm::{RunPhase, RunStatus},
    time::UnixMillis,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum ControlCommand {
    Pause,
    Resume,
    /// `factor_milli` in 1_000..=4_000, `epochs` in 1..=64.
    BoostIsland {
        island: u32,
        factor_milli: u32,
        epochs: u32,
    },
    /// `None` lasts until the island is boosted.
    MuteIsland {
        island: u32,
        epochs: Option<u32>,
    },
    SetLlmConcurrency {
        lanes: u32,
    },
    TriggerEarlyFreeze,
    DrainGracefully,
    DumpDiagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandActor {
    Tui,
    Signal,
    Governor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandEnvelope {
    pub schema_version: u32,
    /// Chosen by the sender. A repeated ID returns the first answer, however old it is. With
    /// another command it is refused.
    pub command_id: u64,
    pub actor: CommandActor,
    pub command: ControlCommand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandRefusal {
    WrongPhase,
    UnknownIsland,
    OutOfRange,
    LastIsland,
    Frozen,
    Busy,
    /// The ID was used before, for another command.
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "ack", rename_all = "snake_case")]
pub enum CommandAck {
    Applied { lsn: u64 },
    Scheduled { lsn: u64, epoch: u32 },
    Refused { reason: CommandRefusal },
}

/// Implemented by `localrsi-swarm`, called by `localrsi-tui` and the signal handler.
#[async_trait]
pub trait ControlPort: Send + Sync {
    /// Returns after the command is durable, or at once if it is refused as `Busy`.
    async fn submit(&self, envelope: CommandEnvelope) -> CommandAck;
}

/// All states of an agent. The durable `AgentPhase` is coarser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum AgentActivity {
    #[default]
    Parked,
    Ready,
    Leased,
    Generating,
    AwaitSql,
    AwaitTransform,
    AwaitVerify,
    Backoff,
    AtRung,
    Held,
    Finished,
    Pruned,
    BudgetExhausted,
    Quarantined,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerState {
    #[default]
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLevel {
    #[default]
    Normal,
    Soft,
    Hard,
    Emergency,
}

/// 8 bytes per arena slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AgentCell {
    pub activity: AgentActivity,
    pub skeptic: bool,
    pub island: u8,
    pub rung: u8,
    pub step: u16,
    pub route: u8,
    pub class: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IslandView {
    pub island: u32,
    pub live: u32,
    pub active: u32,
    pub cells: u32,
    /// Thousandths of all compute.
    pub share_milli: u32,
    pub mean_reward_milli: u32,
    pub muted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RouteView {
    pub route: u32,
    pub model: String,
    pub breaker: BreakerState,
    pub lanes: u32,
    pub lanes_busy: u32,
    pub tokens_per_second: u32,
    /// Cached share of prompt tokens over the last 64 turns, in thousandths.
    pub cache_hit_milli: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PoolView {
    pub sql_running: u32,
    pub sql_waiting: u32,
    pub sql_coalesced: u64,
    pub sandbox_running: u32,
    pub verifier_running: u32,
}

/// Newest durable state, for display. Under 40 KB. Contains no vault value and no prompt text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmSnapshot {
    pub schema_version: u32,
    pub run_id: RunId,
    /// Last `run_events.seq` included.
    pub seq: u64,
    pub at: UnixMillis,
    pub phase: RunPhase,
    pub status: RunStatus,
    pub epoch: u32,
    pub m_run: u64,
    pub candidates: u32,
    pub survived: u32,
    pub refuted: u32,
    pub near_rejections: u64,
    pub tokens: u64,
    pub spend: MicroUsd,
    /// 0 to 1_000. Spec `08`, section 4.5.
    pub diversity_milli: u32,
    pub governed_bytes: u64,
    pub memory: MemoryLevel,
    pub islands: Vec<IslandView>,
    pub routes: Vec<RouteView>,
    pub pools: PoolView,
    /// One entry per arena slot in use, in slot order.
    pub agents: Vec<AgentCell>,
}

/// Never blocks the swarm: the implementation clones an `Arc` and holds no lock afterwards.
pub trait SnapshotSource: Send + Sync {
    fn latest(&self) -> Arc<SwarmSnapshot>;
}
