//! Dataset audit, routing, GEPA and RLVR orchestration.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::sync::Arc;

use arrow_array::RecordBatch;
use async_trait::async_trait;
use localrsi_types::{
    cluster::*, data::*, error::*, hardware::TierPlan, inference::InferenceBackend,
    sidecar::SidecarHost, specialize::*, store::*, swarm::RunReceipt, verify::*,
};
use tokio_util::sync::CancellationToken;

const fn todo(feature: &'static str) -> LocalRsiError {
    LocalRsiError::NotImplemented { feature }
}

/// CPU-bound and pure. Runs before any model and without Python (FR-062).
pub fn audit(
    _rows: &[RecordBatch],
    _config: &SpecializeConfig,
) -> Result<DatasetAuditReport, SwarmError> {
    Err(todo("specialize::audit").into())
}

/// Pure: the PRD §2.5 table (FR-065).
pub fn plan(
    _audit: &DatasetAuditReport,
    _config: &SpecializeConfig,
    _tiers: &TierPlan,
) -> Result<SpecializePlan, SwarmError> {
    Err(todo("specialize::plan").into())
}

pub struct SpecializeDeps {
    pub runs: Arc<dyn RunStore>,
    pub lease: Lease,
    pub discovery: DiscoveryHandle,
    pub backend: Option<Arc<dyn InferenceBackend>>,
    pub sidecars: Arc<dyn SidecarHost>,
    pub trainer: Arc<dyn TrainerBackend>,
    pub verifier: Arc<dyn Verifier>,
    pub tiers: TierPlan,
}

/// S0 to S8. The gate arrives as a trait object: this crate cannot name the vault.
pub async fn specialize(
    _config: SpecializeConfig,
    _deps: SpecializeDeps,
    _gate: Arc<dyn VaultGate>,
    _cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    Err(todo("specialize::specialize").into())
}

/// One training environment: agents use `fit`, the reward process uses `holdout`.
pub struct TrainFold {
    pub fit: DiscoveryHandle,
    pub holdout: InnerHoldoutHandle,
}

pub struct TrainDeps {
    pub runs: Arc<dyn RunStore>,
    pub lease: Lease,
    /// Per database, its four folds.
    pub environments: Vec<Vec<TrainFold>>,
    pub rollouts: Arc<dyn RolloutPool>,
    pub trainer: Arc<dyn TrainerBackend>,
    pub verifier: Arc<dyn Verifier>,
    pub project: Arc<dyn ProjectStore>,
}

/// Tiers 0 to 3 on whatever `RolloutPool` and `TrainerBackend` it is given.
pub async fn train(
    _request: TrainRequest,
    _deps: TrainDeps,
    _cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    Err(todo("specialize::train").into())
}

/// Single-machine [`RolloutPool`] over one backend.
#[must_use]
pub fn local_rollouts(backend: Arc<dyn InferenceBackend>) -> Arc<dyn RolloutPool> {
    Arc::new(LocalRollouts { _backend: backend })
}

struct LocalRollouts {
    _backend: Arc<dyn InferenceBackend>,
}

#[async_trait]
impl RolloutPool for LocalRollouts {
    fn mode(&self) -> Option<ClusterMode> {
        None
    }

    fn nodes(&self) -> Vec<ClusterNode> {
        vec![]
    }

    async fn generate(&self, _tasks: Vec<RolloutTask>) -> Result<Vec<RolloutBatch>, ClusterError> {
        Err(todo("RolloutPool::generate").into())
    }

    async fn publish(&self, _adapter: AdapterBroadcast) -> Result<(), ClusterError> {
        Err(todo("RolloutPool::publish").into())
    }
}

/// [`TrainerBackend`] over `workers/rlvr-mlx` or `workers/rlvr-cuda`, by platform.
#[must_use]
pub fn sidecar_trainer(host: Arc<dyn SidecarHost>) -> Arc<dyn TrainerBackend> {
    Arc::new(SidecarTrainer { _host: host })
}

struct SidecarTrainer {
    _host: Arc<dyn SidecarHost>,
}

#[async_trait]
impl TrainerBackend for SidecarTrainer {
    fn supports(&self, _method: &TrainMethod) -> bool {
        false
    }

    async fn preflight(&self, _request: &TrainRequest) -> Result<PreflightReport, TrainerError> {
        Err(todo("TrainerBackend::preflight").into())
    }

    async fn train(
        &self,
        _request: TrainRequest,
        _resume: Option<TrainingCheckpoint>,
    ) -> Result<TrainStream, TrainerError> {
        Err(todo("TrainerBackend::train").into())
    }
}
