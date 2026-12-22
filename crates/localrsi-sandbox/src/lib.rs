//! `monty` hosting.
//!
//! Scaffold: supervision is real, the Arrow path of [`SandboxExecutor`] is not. A worker is
//! started, watched, killed and replaced as `04` section 7 asks; the job it runs is a bare
//! expression without columns.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{num::NonZeroUsize, path::PathBuf, process::ExitCode};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use localrsi_types::{
    error::{LocalRsiError, SandboxError},
    sandbox::*,
};

mod pool;
mod protocol;
mod worker;

use pool::Pool;
use protocol::Job;

/// Runs all `monty` code, from agents and from certified programs, in a pool of
/// `localrsi __sandbox-worker` processes. The only implementation of [`SandboxExecutor`].
pub struct WorkerSandbox {
    pool: Pool,
}

impl WorkerSandbox {
    /// Workers start on first use.
    #[must_use]
    pub fn new(executable: PathBuf, workers: NonZeroUsize) -> Self {
        Self {
            pool: Pool::new(executable, workers),
        }
    }

    /// Phase 3B only: evaluates `source` in a worker and returns the value as Python prints it.
    #[doc(hidden)]
    pub async fn evaluate(
        &self,
        source: &str,
        limits: &SandboxLimits,
    ) -> Result<String, SandboxError> {
        self.pool.run(Job::evaluate(source, limits)?, limits).await
    }

    /// Phase 3B only: makes a worker call `abort`, as an allocator failure would.
    #[doc(hidden)]
    pub async fn abort_worker(&self) -> Result<String, SandboxError> {
        self.pool.run(Job::abort(), &SandboxLimits::default()).await
    }

    /// Phase 3B only: process IDs of idle workers.
    #[doc(hidden)]
    pub fn idle_workers(&self) -> Vec<u32> {
        self.pool.idle_workers()
    }

    /// Phase 3B only: lowers the RSS at which the parent kills a worker, to test that layer
    /// without the allocator limit.
    #[doc(hidden)]
    #[must_use]
    pub fn with_rss_ceiling(mut self, bytes: u64) -> Self {
        self.pool.rss_ceiling = Some(bytes);
        self
    }
}

#[async_trait]
impl SandboxExecutor for WorkerSandbox {
    async fn check(&self, _spec: &TransformSpec) -> Result<(), SandboxError> {
        Err(LocalRsiError::NotImplemented {
            feature: "SandboxExecutor::check",
        }
        .into())
    }

    async fn execute(
        &self,
        _spec: &TransformSpec,
        _limits: &SandboxLimits,
        _input: RecordBatch,
    ) -> Result<TransformResult, SandboxError> {
        Err(LocalRsiError::NotImplemented {
            feature: "SandboxExecutor::execute",
        }
        .into())
    }
}

/// Body of the hidden `__sandbox-worker` subcommand. The caller has armed the allocator limit.
#[must_use]
pub fn worker_main() -> ExitCode {
    worker::main()
}
