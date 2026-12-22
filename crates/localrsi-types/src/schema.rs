//! Schema versions of every persisted or transmitted root document.
//!
//! A root document carries `schema_version: u32`; nested types inherit it. Readers accept
//! `1..=CURRENT` (upgrading older versions) and reject anything newer.

use crate::error::SchemaError;

pub const ERROR_REPORT: u32 = 1;
pub const CATALOG: u32 = 1;
pub const ONTOLOGY: u32 = 1;
pub const VAULT_SPLIT: u32 = 1;
pub const INNER_SPLIT: u32 = 1;
pub const VAULT_REWRITE: u32 = 1;
pub const QUERY_RECEIPT: u32 = 1;
pub const REDACTION_REPORT: u32 = 1;
pub const TRANSFORM_SPEC: u32 = 1;
pub const TRANSFORM_RECEIPT: u32 = 1;
pub const FALSIFICATION_REPORT: u32 = 1;
pub const GROUNDING_REPORT: u32 = 1;
pub const REWARD_BREAKDOWN: u32 = 1;
pub const SKEPTIC_REWARD: u32 = 1;
pub const CERTIFICATION_SUMMARY: u32 = 1;
pub const PAIRED_COMPARISON: u32 = 1;
pub const FROZEN_FINALISTS: u32 = 1;
pub const VAULT_CERTIFICATE: u32 = 1;
pub const COMPLETION_REQUEST: u32 = 1;
pub const ADAPTER_REF: u32 = 1;
pub const HARDWARE_PROFILE: u32 = 1;
pub const TIER_PLAN: u32 = 1;
pub const SWARM_CONFIG: u32 = 1;
pub const HYPOTHESIS: u32 = 1;
/// 2: `CellKey::complexity_band`. Version 1 reads as band 0.
pub const ARCHIVE_CELL: u32 = 2;
/// 2: the six control-plane variants of `SwarmEventKind`.
pub const SWARM_EVENT: u32 = 2;
pub const RUN_RECEIPT: u32 = 1;
pub const COMPILED_PROGRAM: u32 = 1;
pub const PREDICTION: u32 = 1;
pub const SPECIALIZE_CONFIG: u32 = 1;
pub const DATASET_AUDIT: u32 = 1;
pub const SPECIALIZE_PLAN: u32 = 1;
pub const TRAIN_REQUEST: u32 = 1;
pub const TRAINING_CHECKPOINT: u32 = 1;
pub const CLUSTER_NODE: u32 = 1;
pub const ROLLOUT_BATCH: u32 = 1;
pub const ADAPTER_BROADCAST: u32 = 1;
pub const SIDECAR_PROTOCOL: u32 = 1;
pub const SWARM_SNAPSHOT: u32 = 1;
pub const CONTROL_COMMAND: u32 = 1;
pub const QUERY_FINGERPRINT: u32 = 1;

pub const fn check(document: &'static str, found: u32, current: u32) -> Result<(), SchemaError> {
    if found >= 1 && found <= current {
        Ok(())
    } else {
        Err(SchemaError {
            document,
            found,
            current,
        })
    }
}
