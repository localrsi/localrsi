//! Dataset audit, routing, GEPA and RLVR orchestration.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

mod adapter;
mod audit;
mod batch;
mod budget;
mod conformal;
mod env;
mod frame;
mod gepa;
pub mod grpo;
mod math;
mod metric;
mod minhash;
mod mipro;
mod online;
mod pipeline;
mod predict;
mod preflight;
mod promote;
mod prompts;
mod receipt;
mod rollout;
mod route;
pub mod selfplay;
mod sidecar;
mod sketch;
mod split;
#[cfg(test)]
mod testing;
mod text;
mod tier1;
mod train;
pub mod trajectory;

use std::sync::Arc;

use arrow_array::RecordBatch;
use localrsi_types::{
    cluster::RolloutPool, data::*, error::*, hardware::TierPlan, inference::InferenceBackend,
    sidecar::SidecarHost, specialize::*, store::*, swarm::RunReceipt, verify::*,
};
use tokio_util::sync::CancellationToken;

pub use adapter::{AdapterStore, adapter_hash, promote, rollback};
pub use audit::{VaultOverlap, describe_vault_overlap};
pub use batch::training_data;
pub use conformal::{AdaptiveLevel, Calibration, cv_plus};
pub use env::{ChatCodec, PlantedSignal, PlantedTruth, Prompts, default_policy};
pub use gepa::{FrontEntry, PromptFile, PromptModule};
pub use pipeline::SpecializeContext;
pub use preflight::{check_tier, exit_code, tier_of};
pub use promote::PromotionReport;
pub use prompts::{PromptOptimizer, PromptRequest, evolve_prompts, read_prompts};
pub use route::{RftEvidence, escalate};
pub use train::TrainContext;

/// CPU-bound and pure. Runs before any model and without Python (FR-062).
pub fn audit(
    rows: &[RecordBatch],
    config: &SpecializeConfig,
) -> Result<DatasetAuditReport, SwarmError> {
    let frame = frame::Frame::read(rows)?;
    Ok(audit::run(frame, config, split::Scope::WholeFile)?.report)
}

/// Pure: the PRD §2.5 table (FR-065).
pub fn plan(
    audit: &DatasetAuditReport,
    config: &SpecializeConfig,
    tiers: &TierPlan,
) -> Result<SpecializePlan, SwarmError> {
    route::choose(audit, config, tiers)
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
    /// What the traits above cannot supply: redactor, tokenizer, directories, the split.
    pub context: SpecializeContext,
}

/// S0 to S8. The gate arrives as a trait object: this crate cannot name the vault.
pub async fn specialize(
    config: SpecializeConfig,
    deps: SpecializeDeps,
    gate: Arc<dyn VaultGate>,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    pipeline::run(config, deps, gate, cancel).await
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
    /// What the traits above cannot supply: tokenizer, redactor, directories, planted truth.
    pub context: TrainContext,
}

/// Tiers 1 to 3 on whatever `RolloutPool` and `TrainerBackend` it is given (FR-071 to FR-077).
pub async fn train(
    request: TrainRequest,
    deps: TrainDeps,
    cancel: CancellationToken,
) -> Result<RunReceipt, SwarmError> {
    train::run(request, deps, cancel).await
}

/// Single-machine [`RolloutPool`] over one backend.
#[must_use]
pub fn local_rollouts(backend: Arc<dyn InferenceBackend>) -> Arc<dyn RolloutPool> {
    Arc::new(rollout::LocalRollouts::new(backend))
}

/// [`TrainerBackend`] over `workers/rlvr-mlx` or `workers/rlvr-cuda`, by platform.
#[must_use]
pub fn sidecar_trainer(host: Arc<dyn SidecarHost>) -> Arc<dyn TrainerBackend> {
    Arc::new(sidecar::SidecarTrainer::new(host))
}
