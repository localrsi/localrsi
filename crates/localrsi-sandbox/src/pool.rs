//! Parent side: starts workers, watches them, and kills and replaces the ones that misbehave.

use std::{
    fs, io,
    num::NonZeroUsize,
    path::PathBuf,
    process::{ExitStatus, Stdio},
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use localrsi_types::{error::SandboxLimitKind, sandbox::SandboxLimits};
use sysinfo::{Pid, Process, ProcessRefreshKind, ProcessesToUpdate, System};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{Mutex as AsyncMutex, Semaphore},
    time::{interval, sleep, timeout},
};

use crate::protocol::{Job, MAX_HEADER, OOM_EXIT_CODE, Reply};

/// Code and allocator overhead of a worker above the memory its program may use. Matches the
/// headroom of the hard allocator limit that `localrsi-cli` arms.
const RSS_HEADROOM: u64 = 64 << 20;
const POLL: Duration = Duration::from_millis(20);
/// SBX-12: `RLIMIT_CPU` counts over the life of a worker, so it is retired well before.
const RETIRE_AFTER_CPU_MS: u64 = 3_000;
/// The system allocator keeps freed memory resident. A worker with more than this from earlier
/// jobs is replaced, or the parent would count it against the next one.
const MAX_LEFTOVER: u64 = 24 << 20;
/// `08` section 7.
const RETIRE_AFTER_JOBS: u32 = 256;
/// From the end of the pipe to the end of the process.
const EXIT: Duration = Duration::from_millis(200);
/// A start includes the self-test, and on macOS the first scan of a new binary.
const START_DEADLINE: Duration = Duration::from_secs(30);
const FIRST_DELAY: Duration = Duration::from_millis(100);
const MAX_DELAY: Duration = Duration::from_secs(5);
#[cfg(unix)]
const SIGXCPU: i32 = rustix::process::Signal::XCPU.as_raw();

pub(crate) struct Pool {
    executable: PathBuf,
    permits: Semaphore,
    idle: Mutex<Vec<Worker>>,
    /// Starts in a row that failed. Held during a start only after a failure.
    failures: AsyncMutex<u32>,
    home: Mutex<Option<Home>>,
    pub(crate) rss_ceiling: Option<u64>,
    /// SBX-13: every job gets a worker of its own.
    pub(crate) one_job_each: bool,
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    usage: Usage,
    jobs: u32,
    cpu_ms: u64,
    /// Before the first job.
    first_rss: u64,
}

/// How a job ended.
pub(crate) enum Ending {
    /// Any reply but a limit.
    Reply(Reply),
    Limit(SandboxLimitKind),
    /// The worker died during the job, or sent something a worker would not send.
    Crashed,
    /// No worker could be started. The job did not run.
    NoWorker,
    /// SBX-03: the binary has no memory limit, so it runs nothing.
    Unlimited,
}

pub(crate) struct Report {
    pub(crate) ending: Ending,
    pub(crate) cpu_ms: u64,
}

enum StartError {
    Failed,
    Unlimited,
}

impl Pool {
    pub(crate) fn new(executable: PathBuf, workers: NonZeroUsize) -> Self {
        Self {
            executable,
            permits: Semaphore::new(workers.get()),
            idle: Mutex::new(Vec::new()),
            failures: AsyncMutex::new(0),
            home: Mutex::new(None),
            rss_ceiling: None,
            one_job_each: false,
        }
    }

    fn idle(&self) -> MutexGuard<'_, Vec<Worker>> {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn idle_workers(&self) -> Vec<u32> {
        let idle = self.idle();
        idle.iter().filter_map(|worker| worker.child.id()).collect()
    }

    /// Ends all idle workers and waits until they are gone.
    pub(crate) async fn shutdown(&self) {
        let workers = std::mem::take(&mut *self.idle());
        for worker in workers {
            worker.end(false).await;
        }
    }

    /// Runs `job` in one worker. Callers beyond the number of workers wait here in order, and
    /// their time limits start only when they have a worker.
    pub(crate) async fn run(&self, job: &Job) -> Report {
        let none = |ending| Report { ending, cpu_ms: 0 };
        // Closed never: the semaphore lives as long as the pool.
        let Ok(_permit) = self.permits.acquire().await else {
            return none(Ending::NoWorker);
        };
        loop {
            // A worker is dropped, and by `kill_on_drop` killed, if this future is cancelled.
            let mut worker = match self.take().await {
                Ok(worker) => worker,
                Err(StartError::Failed) => return none(Ending::NoWorker),
                Err(StartError::Unlimited) => return none(Ending::Unlimited),
            };
            let (before, is_new) = (worker.cpu_ms, worker.jobs == 0);
            let ending = self.supervise(&mut worker, job).await;
            worker.jobs += 1;
            let used = worker.usage.now();
            worker.cpu_ms = used.map_or(u64::MAX, |used| used.cpu_ms);
            let cpu_ms = worker.cpu_ms.saturating_sub(before);
            // A reply shows that the worker is well. A limit does not: it is not trusted again.
            let keep = matches!(ending, Ending::Reply(_))
                && !self.one_job_each
                && worker.jobs < RETIRE_AFTER_JOBS
                && worker.cpu_ms < RETIRE_AFTER_CPU_MS
                && used
                    .is_some_and(|used| used.rss < worker.first_rss.saturating_add(MAX_LEFTOVER));
            if keep {
                self.idle().push(worker);
                return Report { ending, cpu_ms };
            }
            let crashed = matches!(ending, Ending::Crashed);
            let status = worker.end(crashed).await;
            // `RLIMIT_CPU` counted earlier jobs too. This one gets a worker without a past.
            let ran_out = crashed && is_cpu_limit(status);
            if ran_out && !is_new {
                continue;
            }
            let ending = match ending {
                Ending::Crashed if ran_out => Ending::Limit(SandboxLimitKind::Cpu),
                Ending::Crashed if status.and_then(|s| s.code()) == Some(OOM_EXIT_CODE) => {
                    Ending::Limit(SandboxLimitKind::Memory)
                }
                other => other,
            };
            let cpu_ms = if cpu_ms > u64::from(u32::MAX) {
                0
            } else {
                cpu_ms
            };
            return Report { ending, cpu_ms };
        }
    }

    async fn supervise(&self, worker: &mut Worker, job: &Job) -> Ending {
        let limits = &job.limits;
        let ceiling = self
            .rss_ceiling
            .unwrap_or_else(|| limits.memory_bytes.saturating_add(RSS_HEADROOM));
        let last_cpu_ms = worker.cpu_ms.saturating_add(cpu_deadline(limits));
        let Worker {
            stdin,
            stdout,
            usage,
            ..
        } = worker;
        tokio::select! {
            reply = exchange(stdin, stdout, job) => match reply {
                Ok(Some(Reply::Limit(limit))) => Ending::Limit(limit),
                // Only a new worker says this.
                Ok(None | Some(Reply::Ready | Reply::Unlimited)) | Err(_) => Ending::Crashed,
                Ok(Some(reply)) => Ending::Reply(reply),
            },
            () = sleep(Duration::from_millis(limits.wall_ms)) => {
                Ending::Limit(SandboxLimitKind::Wall)
            }
            limit = usage.exceeds(ceiling, last_cpu_ms) => Ending::Limit(limit),
        }
    }

    /// An idle worker that is still alive, or a new one.
    async fn take(&self) -> Result<Worker, StartError> {
        // The Gate's workers are never idle, so it always gets a new one.
        loop {
            let Some(mut worker) = self.idle().pop() else {
                break;
            };
            // It may have been killed while it was idle. That is not the fault of the next job.
            if matches!(worker.child.try_wait(), Ok(None)) {
                return Ok(worker);
            }
        }
        // If the last start failed, the next ones wait in turn, longer after each failure.
        let mut failures = self.failures.lock().await;
        if *failures == 0 {
            drop(failures);
            let started = self.start().await;
            if matches!(started, Err(StartError::Failed)) {
                *self.failures.lock().await += 1;
            }
            return started;
        }
        sleep(delay(*failures)).await;
        let started = self.start().await;
        *failures = match started {
            Err(StartError::Failed) => failures.saturating_add(1),
            _ => 0,
        };
        started
    }

    /// SBX-12: an empty environment, an empty directory, and only the three standard streams.
    async fn start(&self) -> Result<Worker, StartError> {
        let home = self.home().map_err(|_| StartError::Failed)?;
        let child = Command::new(&self.executable)
            .arg("__sandbox-worker")
            .env_clear()
            .current_dir(home)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn();
        let mut child = child.map_err(|_| StartError::Failed)?;
        let pipes = child.stdin.take().zip(child.stdout.take());
        let (stdin, mut stdout) = pipes.ok_or(StartError::Failed)?;
        // An unwatched worker runs nothing.
        let mut usage = Usage::of(&child).ok_or(StartError::Failed)?;
        let hello = timeout(START_DEADLINE, receive(&mut stdout, 0)).await;
        let error = match hello {
            Ok(Ok(Some(Reply::Ready))) => match usage.now() {
                Some(used) => {
                    return Ok(Worker {
                        child,
                        stdin,
                        stdout,
                        usage,
                        jobs: 0,
                        // The start does not count as a job, but it does count for the limit.
                        cpu_ms: used.cpu_ms,
                        first_rss: used.rss,
                    });
                }
                None => StartError::Failed,
            },
            Ok(Ok(Some(Reply::Unlimited))) => StartError::Unlimited,
            _ => StartError::Failed,
        };
        child.kill().await.ok();
        Err(error)
    }

    fn home(&self) -> io::Result<PathBuf> {
        let mut home = self.home.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(home) = &*home
            && home.0.is_dir()
        {
            return Ok(home.0.clone());
        }
        let new = Home::create()?;
        let path = new.0.clone();
        *home = Some(new);
        Ok(path)
    }
}

impl Worker {
    /// Kills and reaps. `None` if the status is unknown.
    async fn end(mut self, crashed: bool) -> Option<ExitStatus> {
        // A worker that closed its pipe is about to exit, and its status says why.
        if crashed && let Ok(status) = timeout(EXIT, self.child.wait()).await {
            return status.ok();
        }
        self.child.start_kill().ok();
        self.child.wait().await.ok()
    }
}

/// The parent's CPU limit. Where the interpreter has a CPU clock, that one is exact and answers
/// first; this one also covers the reading of the input, and an interpreter that hangs.
fn cpu_deadline(limits: &SandboxLimits) -> u64 {
    if cfg!(target_os = "linux") {
        limits.cpu_ms.saturating_add(500)
    } else {
        limits.cpu_ms
    }
}

fn delay(failures: u32) -> Duration {
    let factor = 2u32.saturating_pow(failures.saturating_sub(1));
    FIRST_DELAY.saturating_mul(factor).min(MAX_DELAY)
}

#[cfg(unix)]
fn is_cpu_limit(status: Option<ExitStatus>) -> bool {
    use std::os::unix::process::ExitStatusExt;
    status.and_then(|status| status.signal()) == Some(SIGXCPU)
}

#[cfg(not(unix))]
fn is_cpu_limit(_status: Option<ExitStatus>) -> bool {
    false
}

async fn exchange(
    stdin: &mut ChildStdin,
    stdout: &mut ChildStdout,
    job: &Job,
) -> io::Result<Option<Reply>> {
    let header = job.header();
    let length = u32::try_from(header.len()).map_err(|_| io::ErrorKind::InvalidInput)?;
    stdin.write_all(&length.to_le_bytes()).await?;
    stdin.write_all(&header).await?;
    stdin.write_all(&job.payload).await?;
    stdin.flush().await?;
    receive(stdout, job.limits.output_bytes).await
}

/// SBX-08: nothing beyond the limit is read.
async fn receive(stdout: &mut ChildStdout, max_payload: u64) -> io::Result<Option<Reply>> {
    let length = stdout.read_u32_le().await?;
    if length > MAX_HEADER {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut header = vec![0; length as usize];
    stdout.read_exact(&mut header).await?;
    let Some((reply, payload)) = Reply::decode(&header) else {
        return Ok(None);
    };
    if payload > max_payload {
        return Ok(Some(Reply::Limit(SandboxLimitKind::Output)));
    }
    let Reply::Table(_) = reply else {
        return Ok(Some(reply));
    };
    let length = usize::try_from(payload).map_err(|_| io::ErrorKind::InvalidData)?;
    let mut table = vec![0; length];
    stdout.read_exact(&mut table).await?;
    Ok(Some(Reply::Table(table.into())))
}

#[derive(Clone, Copy)]
struct Used {
    rss: u64,
    cpu_ms: u64,
}

/// Reads what a worker process has used.
struct Usage {
    pid: Pid,
    system: System,
}

impl Usage {
    fn of(child: &Child) -> Option<Self> {
        Some(Self {
            pid: Pid::from_u32(child.id()?),
            system: System::new().ok()?,
        })
    }

    /// Second layer of SBX-03 and SBX-04. Completes when the worker is above a limit.
    async fn exceeds(&mut self, rss: u64, cpu_ms: u64) -> SandboxLimitKind {
        let mut ticks = interval(POLL);
        loop {
            ticks.tick().await;
            let Some(used) = self.now() else {
                continue;
            };
            if used.rss > rss {
                return SandboxLimitKind::Memory;
            }
            if used.cpu_ms > cpu_ms {
                return SandboxLimitKind::Cpu;
            }
        }
    }

    /// `None` if the process is gone.
    fn now(&mut self) -> Option<Used> {
        let kind = ProcessRefreshKind::nothing().with_memory().with_cpu();
        let worker = self.refresh(kind)?;
        Some(Used {
            rss: worker.memory(),
            cpu_ms: worker.accumulated_cpu_time(),
        })
    }

    fn refresh(&mut self, kind: ProcessRefreshKind) -> Option<&Process> {
        let only = ProcessesToUpdate::Some(&[self.pid]);
        self.system.refresh_processes_specifics(only, true, kind);
        self.system.process(self.pid)
    }
}

/// An empty directory that nobody can write to, removed with the pool.
struct Home(PathBuf);

impl Home {
    fn create() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let process = std::process::id();
        for _ in 0..1000 {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("localrsi-sandbox-{process}-{n}"));
            // Never an existing directory: it may belong to somebody else.
            match fs::create_dir(&path) {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
                Ok(()) => {
                    let home = Self(path);
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        fs::set_permissions(&home.0, fs::Permissions::from_mode(0o500))?;
                    }
                    return Ok(home);
                }
            }
        }
        Err(io::ErrorKind::AlreadyExists.into())
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        // Only succeeds on an empty directory. A leftover one holds nothing.
        fs::remove_dir(&self.0).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_starts_wait_longer_each_time() {
        let waits: Vec<u128> = (1..8).map(|n| delay(n).as_millis()).collect();
        assert_eq!(waits, [100, 200, 400, 800, 1600, 3200, 5000]);
        assert_eq!(delay(u32::MAX), MAX_DELAY);
    }

    #[test]
    fn homes_are_empty_and_removed() {
        let (a, b) = (Home::create().unwrap(), Home::create().unwrap());
        assert_ne!(a.0, b.0);
        assert_eq!(fs::read_dir(&a.0).unwrap().count(), 0);
        let path = a.0.clone();
        drop(a);
        assert!(!path.exists() && b.0.exists());
    }

    /// A binary that is missing or that is no worker costs an error, and no process stays.
    #[tokio::test]
    async fn what_is_no_worker_starts_nothing() {
        let job = |limits| Job {
            task: crate::protocol::Task::Check,
            source: String::new(),
            limits,
            payload: bytes::Bytes::new(),
        };
        for executable in ["/nonexistent", "/usr/bin/true"] {
            let pool = Pool::new(executable.into(), NonZeroUsize::MIN);
            for failures in 1..3 {
                let report = pool.run(&job(SandboxLimits::default())).await;
                assert!(matches!(report.ending, Ending::NoWorker));
                assert_eq!(*pool.failures.lock().await, failures);
            }
            assert!(pool.idle_workers().is_empty());
        }
    }
}
