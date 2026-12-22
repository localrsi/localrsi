//! Parent side: starts workers, watches them, and kills and replaces the ones that misbehave.

use std::{
    io,
    num::NonZeroUsize,
    path::PathBuf,
    process::Stdio,
    sync::{Mutex, PoisonError},
    time::Duration,
};

use localrsi_types::{
    error::{SandboxError, SandboxLimitKind},
    redact::Redacted,
    sandbox::SandboxLimits,
};
use sysinfo::{Pid, Process, ProcessRefreshKind, ProcessesToUpdate, System};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Semaphore,
    time::{interval, sleep},
};

use crate::protocol::{Job, MAX_MESSAGE, OOM_EXIT_CODE, Reply};

/// Code and allocator overhead of a worker above the memory its program may use. Matches the
/// headroom of the hard allocator limit that `localrsi-cli` arms.
const RSS_HEADROOM: u64 = 64 << 20;
const RSS_POLL: Duration = Duration::from_millis(20);
/// SBX-12: `RLIMIT_CPU` counts over the life of a worker, so it is retired well before.
const RETIRE_AFTER_CPU_MS: u64 = 3_000;

pub(crate) struct Pool {
    executable: PathBuf,
    permits: Semaphore,
    idle: Mutex<Vec<Worker>>,
    pub(crate) rss_ceiling: Option<u64>,
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

enum Ending {
    Reply(Reply),
    /// The pipe closed or carried something a worker would not send.
    Died,
    Killed(SandboxLimitKind),
}

impl Pool {
    pub(crate) fn new(executable: PathBuf, workers: NonZeroUsize) -> Self {
        Self {
            executable,
            permits: Semaphore::new(workers.get()),
            idle: Mutex::new(Vec::new()),
            rss_ceiling: None,
        }
    }

    pub(crate) fn idle_workers(&self) -> Vec<u32> {
        let idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        idle.iter().filter_map(|worker| worker.child.id()).collect()
    }

    pub(crate) async fn run(
        &self,
        job: Job,
        limits: &SandboxLimits,
    ) -> Result<String, SandboxError> {
        // Closed never: the semaphore lives as long as the pool.
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|_| SandboxError::WorkerCrashed)?;
        let idle = self
            .idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        // A worker is dropped, and by `kill_on_drop` killed, if this future is cancelled.
        let mut worker = match idle {
            Some(worker) => worker,
            None => self.start().map_err(|_| SandboxError::WorkerCrashed)?,
        };
        let ceiling = self
            .rss_ceiling
            .unwrap_or_else(|| limits.memory_bytes.saturating_add(RSS_HEADROOM));
        let mut usage = Usage::of(&worker.child).ok_or(SandboxError::WorkerCrashed)?;
        let ending = tokio::select! {
            reply = worker.exchange(&job) => match reply {
                Ok(Some(reply)) => Ending::Reply(reply),
                Ok(None) | Err(_) => Ending::Died,
            },
            () = sleep(Duration::from_millis(limits.wall_ms)) => {
                Ending::Killed(SandboxLimitKind::Wall)
            }
            () = usage.exceeds_rss(ceiling) => Ending::Killed(SandboxLimitKind::Memory),
        };
        let (keep, result) = match ending {
            Ending::Reply(Reply::Value(text)) => (true, Ok(text)),
            Ending::Reply(Reply::Syntax) => (
                true,
                Err(SandboxError::Syntax {
                    message: Redacted::literal("invalid syntax"),
                }),
            ),
            Ending::Reply(Reply::Raised(exception)) => (
                true,
                Err(SandboxError::Runtime {
                    exception,
                    message: Redacted::literal(""),
                }),
            ),
            // The program reached a limit. Its worker is not trusted with another one.
            Ending::Reply(Reply::Limit(limit)) | Ending::Killed(limit) => {
                (false, Err(SandboxError::Limit { limit }))
            }
            Ending::Died => {
                let status = worker.child.wait().await.ok();
                let error = if status.and_then(|status| status.code()) == Some(OOM_EXIT_CODE) {
                    SandboxError::Limit {
                        limit: SandboxLimitKind::Memory,
                    }
                } else {
                    SandboxError::WorkerCrashed
                };
                (false, Err(error))
            }
        };
        if keep && usage.cpu_ms() < RETIRE_AFTER_CPU_MS {
            self.idle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(worker);
        } else {
            // Kill and reap. The next job starts a new worker.
            worker.child.kill().await.ok();
        }
        result
    }

    /// SBX-12: empty environment, and only the three standard streams.
    fn start(&self) -> io::Result<Worker> {
        let mut child = Command::new(&self.executable)
            .arg("__sandbox-worker")
            .env_clear()
            .current_dir("/")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let pipes = child.stdin.take().zip(child.stdout.take());
        let (stdin, stdout) = pipes.ok_or(io::ErrorKind::BrokenPipe)?;
        Ok(Worker {
            child,
            stdin,
            stdout,
        })
    }
}

impl Worker {
    async fn exchange(&mut self, job: &Job) -> io::Result<Option<Reply>> {
        let length = u32::try_from(job.0.len()).map_err(|_| io::ErrorKind::InvalidInput)?;
        self.stdin.write_all(&length.to_le_bytes()).await?;
        self.stdin.write_all(&job.0).await?;
        self.stdin.flush().await?;
        let length = self.stdout.read_u32_le().await?;
        if length > MAX_MESSAGE {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut body = vec![0; length as usize];
        self.stdout.read_exact(&mut body).await?;
        Ok(Reply::decode(&body))
    }
}

/// What a worker process has used.
struct Usage {
    pid: Pid,
    system: System,
}

impl Usage {
    /// `None` if the worker is gone or cannot be watched. An unwatched worker runs nothing.
    fn of(child: &Child) -> Option<Self> {
        Some(Self {
            pid: Pid::from_u32(child.id()?),
            system: System::new().ok()?,
        })
    }

    /// Second layer of SBX-03. Completes when the RSS is above `ceiling`.
    async fn exceeds_rss(&mut self, ceiling: u64) {
        let mut ticks = interval(RSS_POLL);
        loop {
            ticks.tick().await;
            let worker = self.refresh(ProcessRefreshKind::nothing().with_memory());
            if worker.is_some_and(|worker| worker.memory() > ceiling) {
                return;
            }
        }
    }

    fn cpu_ms(&mut self) -> u64 {
        self.refresh(ProcessRefreshKind::nothing().with_cpu())
            .map_or(u64::MAX, Process::accumulated_cpu_time)
    }

    fn refresh(&mut self, kind: ProcessRefreshKind) -> Option<&Process> {
        let only = ProcessesToUpdate::Some(&[self.pid]);
        self.system.refresh_processes_specifics(only, true, kind);
        self.system.process(self.pid)
    }
}
