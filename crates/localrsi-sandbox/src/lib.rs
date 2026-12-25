//! `monty` hosting.
//!
//! Every program runs in a `localrsi __sandbox-worker` process (`04` section 7). There is no
//! function, type or flag that runs one in this process.
//!
//! | Limit | Held by |
//! | :--- | :--- |
//! | Memory | The interpreter, then the worker's allocator, then the parent, which watches the RSS |
//! | CPU time | The interpreter's CPU clock on Linux, the parent everywhere, then `RLIMIT_CPU` |
//! | Wall time | The parent |
//! | Recursion, host calls, printed text | The worker |
//! | Source and input size | The parent, before a worker sees them |
//! | Output size | The worker, then the parent while it reads the pipe |
//!
//! A program that reaches a limit costs its worker. One that raises an exception does not.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
use std::{
    collections::HashMap,
    num::NonZeroUsize,
    path::PathBuf,
    process::ExitCode,
    sync::{Arc, Mutex, PoisonError},
};

use arrow_array::{Array, RecordBatch, RecordBatchOptions};
use arrow_ipc::reader::StreamReader;
use arrow_schema::Schema;
use async_trait::async_trait;
use bytes::Bytes;
use localrsi_types::{
    error::{LocalRsiError, SandboxError, SandboxLimitKind},
    id::ContentHash,
    redact::{Redacted, Redactor},
    sandbox::*,
    schema,
    time::UnixMillis,
};

mod columns;
mod pool;
mod programs;
mod protocol;
mod source;
#[cfg(test)]
mod testing;
mod worker;

pub use source::{code_hash, engine};

use pool::{Ending, Pool};
pub use programs::CrashLog;
use programs::{Program, Programs};
use protocol::{Job, Reply, Surroundings, Task, cut};

/// Bytes in live allocations of this process, as `monty-alloc` counts them for the memory limit of
/// a worker. `None` where it is not the global allocator. Memory of C libraries is not in it.
#[must_use]
pub fn live_heap_bytes() -> Option<u64> {
    let live = monty_types::LIVE_MEMORY.load(std::sync::atomic::Ordering::Relaxed);
    (live > 0).then_some(live as u64)
}

/// Rows in one message batch. Part of the input hash, so it never changes.
const BATCH_ROWS: usize = 65_536;
/// `04` section 7.4.
const MAX_MESSAGE_CHARS: usize = 256;

/// Runs all `monty` code, from agents and from certified programs, in a pool of
/// `localrsi __sandbox-worker` processes. The only implementation of [`SandboxExecutor`].
pub struct WorkerSandbox {
    pool: Pool,
    redactor: Option<Arc<dyn Redactor>>,
    seed: u64,
    now: UnixMillis,
    /// What this run has learned about its programs.
    programs: Mutex<Programs>,
    crashes: Option<Arc<dyn CrashLog>>,
}

impl WorkerSandbox {
    /// Workers start on first use.
    #[must_use]
    pub fn new(executable: PathBuf, workers: NonZeroUsize) -> Self {
        Self {
            pool: Pool::new(executable, workers),
            redactor: None,
            seed: 0,
            now: UnixMillis(0),
            programs: Mutex::new(Programs::default()),
            crashes: None,
        }
    }

    /// The sandbox of the Vault Gate (SBX-13), for frozen programs on Vault rows.
    ///
    /// Each call gets a new worker, which is gone before the call returns. Errors keep their kind
    /// and lose every text, including the type of the exception, because Vault rows may have
    /// shaped them. The caller passes the output to the verifier and to nothing else.
    ///
    /// A program is not run twice here: it was compared with itself on Discovery rows before it
    /// was frozen.
    #[must_use]
    pub fn for_gate(executable: PathBuf) -> Self {
        let mut sandbox = Self::new(executable, NonZeroUsize::MIN);
        sandbox.pool.one_job_each = true;
        sandbox
    }

    /// Passes on the messages of exceptions, redacted and cut to 256 characters. Without a
    /// redactor they are dropped, because they can contain cell values.
    #[must_use]
    pub fn with_redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    /// Crashes count over all processes of a run (FR-032). Without a log they count until the sandbox
    /// is dropped, which is enough for a command that nobody resumes.
    #[must_use]
    pub fn with_crash_log(mut self, log: Arc<dyn CrashLog>) -> Self {
        self.crashes = Some(log);
        self
    }

    /// SBX-11: the seed of `random` and the time that every clock shows. Both are 0 by default.
    #[must_use]
    pub fn with_surroundings(mut self, seed: u64, logical_time: UnixMillis) -> Self {
        self.seed = seed;
        self.now = logical_time;
        self
    }

    /// Ends the idle workers and waits until they are gone. Workers of running jobs end with
    /// their jobs, or when the sandbox is dropped.
    pub async fn shutdown(&self) {
        self.pool.shutdown().await;
    }

    /// Phase 3B only: evaluates `source` in a worker and returns the value as Python prints it.
    #[doc(hidden)]
    pub async fn evaluate(
        &self,
        source: &str,
        limits: &SandboxLimits,
    ) -> Result<String, SandboxError> {
        source::limit(source)?;
        let job = job(Task::Evaluate, source.to_owned(), limits);
        match self.settle(self.pool.run(&job).await.ending)? {
            Reply::Value(text) => Ok(text),
            _ => Err(SandboxError::WorkerCrashed),
        }
    }

    /// Phase 3B only: makes a worker call `abort`, as an allocator failure would.
    #[doc(hidden)]
    pub async fn abort_worker(&self) -> Result<String, SandboxError> {
        let job = job(Task::Abort, String::new(), &SandboxLimits::default());
        self.settle(self.pool.run(&job).await.ending)?;
        Ok(String::new())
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

    fn is_gate(&self) -> bool {
        self.pool.one_job_each
    }

    /// What is known about a program, also from an earlier process of the run.
    async fn program(&self, code: ContentHash) -> Result<Program, SandboxError> {
        let known = {
            let mut programs = self.programs.lock().unwrap_or_else(PoisonError::into_inner);
            programs.get(code)
        };
        if let Some(program) = known {
            return Ok(program);
        }
        let Some(log) = &self.crashes else {
            return Ok(Program::default());
        };
        // A program whose past nobody can read is not run.
        let crashes = log.crashes(code).await;
        let crashes = crashes.map_err(|_| SandboxError::WorkerCrashed)?;
        // Another job of the same program may have crashed in the meantime.
        Ok(self.remember(code, |p| {
            p.logged |= p.crashes <= crashes;
            p.crashes = p.crashes.max(crashes);
        }))
    }

    async fn crashed(&self, code: ContentHash) -> Program {
        let logged = match &self.crashes {
            Some(log) => log.crashed(code).await.ok(),
            None => None,
        };
        self.remember(code, |p| {
            p.crashes = p.crashes.saturating_add(1).max(logged.unwrap_or_default());
            p.logged = logged.is_some_and(|logged| logged >= p.crashes);
        })
    }

    fn remember(&self, code: ContentHash, change: impl FnOnce(&mut Program)) -> Program {
        let mut programs = self.programs.lock().unwrap_or_else(PoisonError::into_inner);
        programs.change(code, change)
    }

    /// Runs a job of a program, and blocks the program at its second crash (FR-032).
    async fn run(&self, code: ContentHash, job: &Job) -> Result<(Reply, u64), SandboxError> {
        if self.program(code).await?.is_blocked() {
            return Err(SandboxError::Blocked);
        }
        let report = self.pool.run(job).await;
        if matches!(report.ending, Ending::Crashed) && self.crashed(code).await.is_blocked() {
            return Err(SandboxError::Blocked);
        }
        Ok((self.settle(report.ending)?, report.cpu_ms))
    }

    /// The reply of a job that succeeded.
    fn settle(&self, ending: Ending) -> Result<Reply, SandboxError> {
        Err(match ending {
            Ending::Limit(limit) => SandboxError::Limit { limit },
            Ending::Crashed | Ending::NoWorker => SandboxError::WorkerCrashed,
            Ending::Unlimited => LocalRsiError::NotImplemented {
                feature: "a sandbox whose memory limit holds",
            }
            .into(),
            Ending::Reply(Reply::Syntax(message)) => SandboxError::Syntax {
                message: self.message(message),
            },
            Ending::Reply(Reply::Raised { exception, message }) => SandboxError::Runtime {
                exception,
                message: self.message(message),
            },
            Ending::Reply(Reply::Input(message)) => input_mismatch(self.message(message)),
            Ending::Reply(Reply::HostCall(name)) => SandboxError::HostCallDenied { name },
            Ending::Reply(Reply::Output(reason)) => SandboxError::OutputMismatch { reason },
            Ending::Reply(reply) => return Ok(reply),
        })
    }

    fn message(&self, text: String) -> Redacted<String> {
        match &self.redactor {
            Some(redactor) if !self.is_gate() => {
                // Redacted before it is cut, so that no half of a secret goes unnoticed.
                let text = Redacted::text(redactor.as_ref(), &text).into_inner();
                let end = text.char_indices().nth(MAX_MESSAGE_CHARS);
                let end = end.map_or(text.len(), |(end, _)| end);
                Redacted::text(redactor.as_ref(), &cut(text, end))
            }
            _ => Redacted::literal(""),
        }
    }
}

fn job(task: Task, source: String, limits: &SandboxLimits) -> Job {
    Job {
        task,
        source,
        limits: *limits,
        payload: Bytes::new(),
    }
}

/// There is no variant for this: to the program, a wrong input is an exception before its first
/// line.
fn input_mismatch(message: Redacted<String>) -> SandboxError {
    SandboxError::Runtime {
        exception: "InputMismatch".to_owned(),
        message,
    }
}

/// The declared columns of `input`, in their declared order, as an Arrow stream. A program gets
/// no column that it did not declare.
fn encode_input(columns: &[TransformColumn], input: &RecordBatch) -> Result<Bytes, SandboxError> {
    let mismatch = |text| Err(input_mismatch(Redacted::literal(text)));
    let schema = input.schema();
    let mut positions = Vec::with_capacity(columns.len());
    for column in columns {
        let Ok(position) = schema.index_of(&column.name) else {
            return mismatch("a declared input column is missing");
        };
        let array = input.column(position);
        if !columns::is_readable(&column.logical_type, array.data_type()) {
            return mismatch("an input column has another type than declared");
        }
        if !column.nullable && array.null_count() > 0 {
            return mismatch("an input column has nulls and is declared without");
        }
        positions.push(position);
    }
    let rows = input.num_rows();
    let project = || {
        let fields: Vec<_> = positions.iter().map(|i| schema.field(*i).clone()).collect();
        // Metadata of the source is no business of the program, and not part of the hash.
        let fields: Vec<_> = fields
            .into_iter()
            .map(|field| field.with_metadata(HashMap::new()))
            .collect();
        let arrays = positions.iter().map(|i| input.column(*i).clone()).collect();
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let batch =
            RecordBatch::try_new_with_options(Arc::new(Schema::new(fields)), arrays, &options)?;
        let batches: Vec<RecordBatch> = (0..rows)
            .step_by(BATCH_ROWS)
            .map(|start| batch.slice(start, BATCH_ROWS.min(rows - start)))
            .collect();
        worker::encode(batches.iter(), &batch.schema())
    };
    match project() {
        Ok(bytes) => Ok(bytes.into()),
        Err(_) => mismatch("the input cannot be sent as an Arrow stream"),
    }
}

/// Reads what the worker sent. It is not trusted to keep to the declaration.
fn decode_output(
    columns: &[TransformColumn],
    rows: usize,
    table: Bytes,
) -> Result<RecordBatch, SandboxError> {
    let mismatch = |reason: &str| SandboxError::OutputMismatch {
        reason: reason.to_owned(),
    };
    let broken = |_| mismatch("it is not an Arrow stream");
    let expected = columns::output_schema(columns)
        .map_err(|reason| SandboxError::OutputMismatch { reason })?;
    let mut reader = StreamReader::try_new(table.as_ref(), None).map_err(broken)?;
    let batch = reader.next().ok_or_else(|| mismatch("it is empty"))?;
    let batch = batch.map_err(broken)?;
    if batch.schema() != expected || batch.num_rows() != rows || reader.next().is_some() {
        return Err(mismatch("it has other columns or rows than declared"));
    }
    Ok(batch)
}

/// Encoding and hashing up to 16 MiB takes too long for a thread of the runtime.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, SandboxError> + Send + 'static,
) -> Result<T, SandboxError> {
    let result = tokio::task::spawn_blocking(work).await;
    result.unwrap_or(Err(SandboxError::WorkerCrashed))
}

fn batch_hash(stream: &[u8]) -> ContentHash {
    ContentHash::of_parts("localrsi.transform_batch.v1", &[stream])
}

#[async_trait]
impl SandboxExecutor for WorkerSandbox {
    async fn check(&self, spec: &TransformSpec) -> Result<(), SandboxError> {
        let source = source::validate(spec)?;
        columns::output_schema(&spec.outputs)
            .map_err(|reason| SandboxError::OutputMismatch { reason })?;
        let job = job(Task::Check, source, &SandboxLimits::default());
        match self.run(spec.code_hash, &job).await? {
            (Reply::Done, _) => Ok(()),
            _ => Err(SandboxError::WorkerCrashed),
        }
    }

    async fn execute(
        &self,
        spec: &TransformSpec,
        limits: &SandboxLimits,
        input: RecordBatch,
    ) -> Result<TransformResult, SandboxError> {
        let source = source::validate(spec)?;
        if self.program(spec.code_hash).await?.deterministic == Some(false) {
            return Err(SandboxError::NonDeterministic);
        }
        let rows = input.num_rows();
        let too_large = SandboxError::Limit {
            limit: SandboxLimitKind::Input,
        };
        let cells = (rows as u64).saturating_mul(spec.inputs.len() as u64);
        if cells > limits.input_cells {
            return Err(too_large);
        }
        let columns = spec.inputs.clone();
        let (payload, input_hash) = blocking(move || {
            let payload = encode_input(&columns, &input)?;
            let hash = batch_hash(&payload);
            Ok((payload, hash))
        })
        .await?;
        if payload.len() as u64 > limits.memory_bytes {
            return Err(too_large);
        }
        let seed = ContentHash::of_parts(
            "localrsi.transform_seed.v1",
            &[&self.seed.to_le_bytes(), &spec.code_hash.0],
        );
        let task = Task::Transform {
            inputs: spec.inputs.clone(),
            outputs: spec.outputs.clone(),
            rows,
            surroundings: Surroundings {
                now: self.now,
                seed: seed.0,
            },
            quiet: self.is_gate(),
        };
        let job = Job {
            payload,
            ..job(task, source, limits)
        };
        let (table, cpu_ms) = self.table(spec.code_hash, &job).await?;
        if !self.is_gate() && self.program(spec.code_hash).await?.deterministic.is_none() {
            let (again, _) = self.table(spec.code_hash, &job).await?;
            let same = table == again;
            self.remember(spec.code_hash, |p| p.deterministic = Some(same));
            if !same {
                return Err(SandboxError::NonDeterministic);
            }
        }
        let columns = spec.outputs.clone();
        let code_hash = spec.code_hash;
        blocking(move || {
            let output_hash = batch_hash(&table);
            Ok(TransformResult {
                batch: decode_output(&columns, rows, table)?,
                receipt: TransformReceipt {
                    schema_version: schema::TRANSFORM_RECEIPT,
                    code_hash,
                    input_hash,
                    output_hash,
                    rows: rows as u64,
                    cpu_us: cpu_ms.saturating_mul(1000),
                },
            })
        })
        .await
    }
}

impl WorkerSandbox {
    async fn table(&self, code: ContentHash, job: &Job) -> Result<(Bytes, u64), SandboxError> {
        match self.run(code, job).await? {
            (Reply::Table(table), cpu_ms) => Ok((table, cpu_ms)),
            _ => Err(SandboxError::WorkerCrashed),
        }
    }
}

/// Body of the hidden `__sandbox-worker` subcommand. The caller has armed the allocator limit.
#[must_use]
pub fn worker_main() -> ExitCode {
    worker::main()
}
