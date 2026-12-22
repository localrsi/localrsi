//! Deterministic feature transforms written by agents, executed by `monty`.
//!
//! `monty` always runs in a supervised child process (`localrsi __sandbox-worker`), for agent
//! code and for certified programs alike. An abort, a stack overflow or memory exhaustion in
//! the interpreter ends the worker and never the host (SBX-01, SBX-02). There is no type or
//! flag for running it in this process.

use arrow_array::RecordBatch;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{data::LogicalType, error::SandboxError, id::ContentHash, redact::Redacted};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxLimits {
    pub cpu_ms: u64,
    /// Parent-side deadline. The parent kills and replaces the worker when it passes (SBX-04).
    pub wall_ms: u64,
    /// Enforced by the worker's allocator; the parent also watches its RSS (SBX-03).
    pub memory_bytes: u64,
    pub recursion_depth: u32,
    pub input_cells: u64,
    pub output_bytes: u64,
}

impl Default for SandboxLimits {
    /// Spec `04` §7.2 defaults.
    fn default() -> Self {
        Self {
            cpu_ms: 2_000,
            wall_ms: 5_000,
            memory_bytes: 128 * 1024 * 1024,
            recursion_depth: 200,
            input_cells: 5_000_000,
            output_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformColumn {
    pub name: String,
    pub logical_type: LogicalType,
    pub nullable: bool,
}

/// A pure function from columns to columns.
///
/// `source` defines `def transform(columns: dict[str, list]) -> dict[str, list]`. Every
/// output list has the input row count. There are no host functions, files or real clock.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformSpec {
    pub schema_version: u32,
    pub source: Redacted<String>,
    /// `of_parts("localrsi.transform.v1", [source, engine_version])`.
    pub code_hash: ContentHash,
    /// Exact engine pin, e.g. `monty=1.5.0`. A mismatch at run time is an error.
    pub engine: String,
    pub inputs: Vec<TransformColumn>,
    pub outputs: Vec<TransformColumn>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformReceipt {
    pub schema_version: u32,
    pub code_hash: ContentHash,
    pub input_hash: ContentHash,
    pub output_hash: ContentHash,
    pub rows: u64,
    /// Excluded from receipt hashes.
    pub cpu_us: u64,
}

#[derive(Debug, Clone)]
pub struct TransformResult {
    pub batch: RecordBatch,
    pub receipt: TransformReceipt,
}

/// Implementations own a pool of worker processes and replace a worker that dies.
#[async_trait]
pub trait SandboxExecutor: Send + Sync {
    /// Parses and compiles without running.
    async fn check(&self, spec: &TransformSpec) -> Result<(), SandboxError>;

    /// Same spec and input always give the same output hash.
    async fn execute(
        &self,
        spec: &TransformSpec,
        limits: &SandboxLimits,
        input: RecordBatch,
    ) -> Result<TransformResult, SandboxError>;
}
