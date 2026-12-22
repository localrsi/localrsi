//! Hardware facts and the tier planner.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use async_trait::async_trait;
use localrsi_types::{
    error::{LocalRsiError, ProbeError},
    hardware::*,
    inference::ModelDescriptor,
    schema,
};
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System};

/// Implements [`HardwareProbe`].
#[derive(Debug, Default)]
pub struct SystemProbe;

#[async_trait]
impl HardwareProbe for SystemProbe {
    async fn profile(&self) -> Result<HardwareProfile, ProbeError> {
        Err(LocalRsiError::NotImplemented {
            feature: "SystemProbe::profile",
        }
        .into())
    }
}

/// Implements [`TierPlanner`].
#[derive(Debug, Default)]
pub struct TablePlanner;

impl TierPlanner for TablePlanner {
    /// Scaffold: grants nothing. An empty plan admits no model, slot or training tier.
    fn plan(&self, _: &HardwareProfile, _: &[ModelDescriptor]) -> TierPlan {
        TierPlan {
            schema_version: schema::TIER_PLAN,
            swarm_model: None,
            context_tokens: 0,
            kv_4bit: false,
            slots: 0,
            inference_budget_bytes: 0,
            training_budget_bytes: 0,
            assignments: vec![],
            blocked: vec![],
        }
    }
}

/// The PRD §3.2 model catalog, compiled in.
///
/// Scaffold: empty.
#[must_use]
pub fn catalog() -> Vec<ModelDescriptor> {
    vec![]
}

/// For [`HostPort::sample`]. Blocking, below 5 ms. Values it cannot read are `None`.
///
/// Scaffold: memory only. Disk, temperature and battery are not read yet.
#[must_use]
pub fn sample_host() -> HostSample {
    let mut sample = HostSample::default();
    if let Ok(mut system) = System::new() {
        system.refresh_memory();
        sample.available_bytes = Some(system.available_memory());
        sample.swap_used_bytes = Some(system.used_swap());
        if let Ok(pid) = sysinfo::get_current_pid() {
            let memory = ProcessRefreshKind::nothing().with_memory();
            system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), true, memory);
            sample.rss_bytes = system.process(pid).map(sysinfo::Process::memory);
        }
    }
    sample
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_has_the_memory_of_this_process() {
        let sample = sample_host();
        let rss = sample.rss_bytes.unwrap();
        assert!(rss > 1 << 20 && sample.available_bytes.unwrap() > 0);
    }
}
