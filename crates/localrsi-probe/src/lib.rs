//! Hardware facts and the tier planner.
//!
//! | Module | Content |
//! | :--- | :--- |
//! | [`facts`] | Raw platform output to [`HardwareProfile`]. Pure, so every machine is a fixture |
//! | `cgroup` | Memory limits of a Linux container. Pure |
//! | `collect`, `backends` | The commands, files and loopback ports that are read |
//! | `program` | System programs by absolute path, with a time limit |
//! | `planner`, `catalog` | PRD section 3: slots, tiers and models. Pure |
//! | `cluster` | Mode A or B for a set of machines |
//! | `sample`, `sampler` | Periodic host values for the governor, from one thread |
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use async_trait::async_trait;
use localrsi_types::{error::ProbeError, hardware::*};

mod backends;
mod catalog;
mod cgroup;
mod cluster;
mod collect;
pub mod disk;
mod facts;
mod planner;
mod program;
mod sample;
mod sampler;
#[cfg(test)]
mod tests;

pub use catalog::catalog;
pub use cluster::{ClusterAdvice, advise_cluster};
pub use planner::{TablePlanner, training_preflight};
pub use sample::{process_tree_rss_bytes, sample_host};

/// Implements [`HardwareProbe`].
///
/// Reads only. It never changes a system setting and connects to loopback ports only.
#[derive(Debug, Default)]
pub struct SystemProbe;

#[async_trait]
impl HardwareProbe for SystemProbe {
    async fn profile(&self) -> Result<HardwareProfile, ProbeError> {
        collect::collect().await.profile()
    }
}

/// Returns a fixed profile, for tests and for planning a machine that is not this one.
#[derive(Debug, Clone)]
pub struct FixedProbe(pub HardwareProfile);

#[async_trait]
impl HardwareProbe for FixedProbe {
    async fn profile(&self) -> Result<HardwareProfile, ProbeError> {
        Ok(self.0.clone())
    }
}
