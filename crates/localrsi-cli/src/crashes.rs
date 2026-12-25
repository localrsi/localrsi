//! The crash log of the sandbox in the store of a run (FR-032; `11f`, P2-L2).

use async_trait::async_trait;
use localrsi_sandbox::CrashLog;
use localrsi_swarm::ProgramCrashes;
use localrsi_types::{error::StoreError, id::ContentHash};

pub struct RunCrashes(pub ProgramCrashes);

#[async_trait]
impl CrashLog for RunCrashes {
    async fn crashes(&self, code: ContentHash) -> Result<u32, StoreError> {
        self.0.of(code).await.inspect_err(warn)
    }

    async fn crashed(&self, code: ContentHash) -> Result<u32, StoreError> {
        self.0.add(code).await.inspect_err(warn)
    }
}

/// The sandbox has no words for it.
fn warn(error: &StoreError) {
    tracing::warn!(%error, "the crashes of a program could not be read or written");
}

#[cfg(all(test, unix))]
mod tests {
    use std::{num::NonZeroUsize, os::unix::fs::PermissionsExt as _, path::Path, sync::Arc};

    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use localrsi_sandbox::{WorkerSandbox, code_hash, engine};
    use localrsi_types::{
        data::LogicalType,
        error::SandboxError,
        redact::Redacted,
        sandbox::{SandboxExecutor as _, SandboxLimits, TransformColumn, TransformSpec},
        schema,
    };

    use super::*;
    use crate::{app::App, model::attempts::Process};

    /// A worker that says hello and dies of its first job.
    const DIES: &str = "#!/bin/sh\nprintf '\\016\\000\\000\\000{\"ready\":true}'\n\
                        dd bs=4 count=1 >/dev/null 2>&1\nkill -ABRT $$\n";

    fn spec(number: u32) -> TransformSpec {
        let source = format!("def transform(columns):\n    return {{'y': [{number}]}}\n");
        let column = |name: &str| TransformColumn {
            name: name.to_owned(),
            logical_type: LogicalType::Int,
            nullable: true,
        };
        TransformSpec {
            schema_version: schema::TRANSFORM_SPEC,
            code_hash: code_hash(&source),
            source: Redacted::text(&localrsi_redact::ByteRedactor, &source),
            engine: engine(),
            inputs: vec![column("x")],
            outputs: vec![column("y")],
        }
    }

    /// What one process of a run does: it opens the run and gives each program one job.
    async fn process(app: &App, worker: &Path, programs: &[u32]) -> Vec<bool> {
        let Process { stores, lease } = Process::start(app).await;
        let log = RunCrashes(ProgramCrashes::new(&stores, lease));
        let sandbox =
            WorkerSandbox::new(worker.to_owned(), NonZeroUsize::MIN).with_crash_log(Arc::new(log));
        let mut blocked = Vec::new();
        for program in programs {
            let x: ArrayRef = Arc::new(Int64Array::from(vec![1]));
            let input = RecordBatch::try_from_iter([("x", x)]).unwrap();
            let limits = SandboxLimits::default();
            match sandbox.execute(&spec(*program), &limits, input).await {
                Err(SandboxError::WorkerCrashed) => blocked.push(false),
                Err(SandboxError::Blocked) => blocked.push(true),
                other => panic!("{other:?}"),
            }
        }
        blocked
    }

    /// `11f`, P2-L2: a program crashes once, the process ends, the run is resumed, and the next
    /// crash blocks it.
    #[tokio::test]
    async fn p2_l2_a_resumed_run_blocks_a_program_at_its_second_crash() {
        let dir = tempfile::tempdir().unwrap();
        let worker = dir.path().join("worker");
        std::fs::write(&worker, DIES).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        let app = crate::bench::b1::tests::app(&dir.path().join("p"));
        assert_eq!(process(&app, &worker, &[1, 2]).await, [false, false]);
        // Its second crash, and not the first one of another program.
        assert_eq!(process(&app, &worker, &[1, 3]).await, [true, false]);
        assert_eq!(process(&app, &worker, &[3, 1, 2]).await, [true; 3]);
    }
}
