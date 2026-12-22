//! Hardware facts and the research tier planner.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::ProbeError,
    inference::{BackendKind, ModelDescriptor},
};

/// Tiers 0-3 are algorithms with rising memory cost. Tiers 4-5 are topologies that run
/// Tiers 1-3 on more machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchTier {
    /// Prompt evolution. No weight updates, no Python.
    Tier0Gepa,
    /// SFT on verified trajectories, then optional DPO.
    Tier1Rft,
    /// Online GRPO on the deterministic reward.
    Tier2Grpo,
    /// Investigator vs Skeptic, two adapters on one frozen base.
    Tier3SelfPlay,
    /// Several machines on a LAN or a Thunderbolt 5 mesh.
    Tier4Cluster,
    /// Rented GPUs. Explicit consent and a spend cap required.
    Tier5CloudBurst,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Accelerator {
    AppleGpu {
        chip: String,
        gpu_cores: u32,
    },
    Nvidia {
        name: String,
        count: u32,
        driver: String,
    },
    None,
}

/// A memory ceiling and how it was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCeiling {
    /// `G` in PRD §3.1, per device.
    pub bytes: u64,
    /// `false`: estimated from total RAM because the platform query failed.
    pub measured: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaStatus {
    /// Thunderbolt generation of the fastest port; 0 if none.
    pub thunderbolt_generation: u8,
    pub os_supported: bool,
    /// `None` when `ibv_devices` is absent.
    pub enabled: Option<bool>,
    /// RDMA device names, e.g. `rdma_en2`.
    pub devices: Vec<String>,
    /// Empty when eligible.
    pub blockers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendInstall {
    pub kind: BackendKind,
    pub version: Option<String>,
    /// Set when a server answered on a loopback port.
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub schema_version: u32,
    pub os: String,
    pub os_version: String,
    pub arch: String,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
    pub ram_bytes: u64,
    pub free_disk_bytes: u64,
    pub accelerator: Accelerator,
    pub gpu_ceiling: Option<MemoryCeiling>,
    pub rdma: RdmaStatus,
    pub backends: Vec<BackendInstall>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierAssignment {
    pub tier: ResearchTier,
    /// [`ModelDescriptor::id`].
    pub model: String,
    pub estimated_peak_bytes: u64,
    /// Within 10% of the budget; the preflight decides.
    pub tight: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockedTier {
    pub tier: ResearchTier,
    /// The single constraint that would have to change.
    pub constraint: String,
    pub needed_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierPlan {
    pub schema_version: u32,
    pub swarm_model: Option<String>,
    pub context_tokens: u32,
    pub kv_4bit: bool,
    /// Hard-capped at 128.
    pub slots: u32,
    /// `0.85 G - 1 GiB`.
    pub inference_budget_bytes: u64,
    /// `0.80 G`.
    pub training_budget_bytes: u64,
    /// Largest supported model per tier, ascending by tier.
    pub assignments: Vec<TierAssignment>,
    pub blocked: Vec<BlockedTier>,
}

#[async_trait]
pub trait HardwareProbe: Send + Sync {
    /// Missing hardware is a fact in the profile, not an error.
    async fn profile(&self) -> Result<HardwareProfile, ProbeError>;
}

/// Pure: no I/O, no clock (FR-003).
pub trait TierPlanner: Send + Sync {
    fn plan(&self, profile: &HardwareProfile, catalog: &[ModelDescriptor]) -> TierPlan;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

/// `None` means the platform cannot report the value, and rules based on it are off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HostSample {
    pub rss_bytes: Option<u64>,
    /// Memo cache, query pools, Arrow results and in-process models.
    pub data_plane_bytes: u64,
    pub available_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
    pub free_disk_bytes: Option<u64>,
    pub thermal: Option<ThermalState>,
    pub on_battery: Option<bool>,
    pub battery_percent: Option<u8>,
}

/// Implemented by `localrsi-cli` from `localrsi-probe` and the data plane.
pub trait HostPort: Send + Sync {
    /// Blocking, below 5 ms. Called through `spawn_blocking`.
    fn sample(&self) -> HostSample;
    /// Limits the in-memory memo tier to this share of its budget, 0 to 100, and evicts.
    fn limit_memo(&self, percent: u8);
}
