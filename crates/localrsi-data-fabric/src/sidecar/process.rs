//! A worker process and everything that must end with it.

use std::{
    collections::HashSet,
    ffi::OsString,
    io,
    path::{Path, PathBuf},
    process::{ExitStatus, Stdio},
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use localrsi_types::error::SidecarError;
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
use tokio::{
    io::AsyncReadExt,
    process::{Child, ChildStderr, ChildStdin, Command},
    sync::{oneshot, watch},
};

use crate::reason::redacted;

/// Between `SIGTERM` and `SIGKILL`.
const TERM_GRACE: Duration = Duration::from_secs(5);
const STDERR_BYTES: usize = 4 * 1024;
/// What a worker may see of our environment (spec `02`, section 7.4).
const ENVIRONMENT: [&str; 6] = ["PATH", "HOME", "TMPDIR", "LANG", "HF_HOME", "HF_HUB_CACHE"];

/// A program and its arguments. The path of the socket is appended.
#[derive(Debug, Clone)]
pub(super) struct Launch {
    pub(super) program: PathBuf,
    pub(super) arguments: Vec<OsString>,
}

/// `None` while the process runs.
type Exit = Option<ExitStatus>;

enum Stop {
    /// The worker was asked to leave.
    Within(Duration),
    Now,
}

/// The process ends when this value does.
pub(super) struct Process {
    stop: Mutex<Option<oneshot::Sender<Stop>>>,
    exit: watch::Receiver<Exit>,
    stderr: Arc<Mutex<Vec<u8>>>,
    pid: u32,
}

fn spawn_error(error: &io::Error, program: &Path) -> SidecarError {
    let name = program.file_name().unwrap_or_default().to_string_lossy();
    SidecarError::Spawn {
        reason: match error.kind() {
            io::ErrorKind::NotFound => format!("`{name}` is not installed"),
            kind => format!("cannot start `{name}`: {kind}"),
        },
    }
}

impl Process {
    /// Starts the program in a process group of its own, in `directory`, without our variables.
    pub(super) fn start(
        launch: &Launch,
        socket: &Path,
        directory: &Path,
    ) -> Result<(Self, ChildStdin), SidecarError> {
        // `sh` sets the limit and is then replaced, so it leaves no extra process. The program
        // is an argument and never a part of the script.
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", "ulimit -n 1024; exec \"$0\" \"$@\""])
            .arg(&launch.program)
            .args(&launch.arguments)
            .arg(socket)
            .current_dir(directory)
            .env_clear()
            .envs(
                ENVIRONMENT
                    .iter()
                    .filter_map(|name| Some((name, std::env::var_os(name)?))),
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        let mut child = command
            .spawn()
            .map_err(|error| spawn_error(&error, &launch.program))?;
        let (Some(pid), Some(stdin), Some(errors)) =
            (child.id(), child.stdin.take(), child.stderr.take())
        else {
            return Err(SidecarError::Spawn {
                reason: "the worker has no pipes".to_owned(),
            });
        };
        let stderr = Arc::new(Mutex::new(Vec::new()));
        tokio::spawn(keep_tail(errors, Arc::clone(&stderr)));
        let (stop, stopped) = oneshot::channel();
        let (ended, exit) = watch::channel(None);
        tokio::spawn(supervise(child, pid, stopped, ended));
        let process = Self {
            stop: Mutex::new(Some(stop)),
            exit,
            stderr,
            pid,
        };
        Ok((process, stdin))
    }

    fn send(&self, stop: Stop) {
        let mut slot = self.stop.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(sender) = slot.take() {
            // An error means that the process has already ended.
            let _ = sender.send(stop);
        }
    }

    pub(super) fn kill(&self) {
        self.send(Stop::Now);
    }

    /// Waits for a worker that was asked to leave. After `grace` it is made to leave.
    pub(super) async fn finish(&self, grace: Duration) -> Option<ExitStatus> {
        self.send(Stop::Within(grace));
        self.exited().await
    }

    /// Returns when the process has ended and was reaped. `None` if its status is unknown.
    pub(super) async fn exited(&self) -> Option<ExitStatus> {
        let mut exit = self.exit.clone();
        match exit.wait_for(Option::is_some).await {
            Ok(status) => *status,
            Err(_) => None,
        }
    }

    /// The last output, for a message to the operator.
    pub(super) fn last_words(&self) -> String {
        let tail = self.stderr.lock().unwrap_or_else(PoisonError::into_inner);
        redacted(String::from_utf8_lossy(&tail).trim()).into_inner()
    }

    /// Resident bytes of the process and its descendants. `uv` is the child, Python is its
    /// child. Reads the process table, so it runs on a blocking thread.
    pub(super) fn resident_bytes(&self, system: &mut System) -> u64 {
        let kind = ProcessRefreshKind::nothing().with_memory();
        system.refresh_processes_specifics(ProcessesToUpdate::All, true, kind);
        let mut family = HashSet::from([Pid::from_u32(self.pid)]);
        loop {
            let processes = system.processes().iter();
            let children = processes.filter(|(pid, process)| {
                !family.contains(*pid) && process.parent().is_some_and(|up| family.contains(&up))
            });
            let children = children.map(|(pid, _)| *pid).collect::<Vec<_>>();
            if children.is_empty() {
                break;
            }
            family.extend(children);
        }
        let family = family.iter().filter_map(|pid| system.process(*pid));
        family.map(sysinfo::Process::memory).sum()
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.kill();
    }
}

async fn keep_tail(mut errors: ChildStderr, tail: Arc<Mutex<Vec<u8>>>) {
    let mut chunk = [0; 1_024];
    while let Ok(read @ 1..) = errors.read(&mut chunk).await {
        let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
        tail.extend_from_slice(&chunk[..read]);
        let excess = tail.len().saturating_sub(STDERR_BYTES);
        tail.drain(..excess);
    }
}

/// Owns the child, so it is always reaped. Ends the whole group, also after a normal exit: a
/// helper of the worker must not outlive it.
async fn supervise(
    mut child: Child,
    group: u32,
    mut stop: oneshot::Receiver<Stop>,
    ended: watch::Sender<Exit>,
) {
    let status = tokio::select! {
        status = child.wait() => status.ok(),
        stop = &mut stop => {
            let grace = match stop {
                Ok(Stop::Within(grace)) => grace,
                Ok(Stop::Now) | Err(_) => Duration::ZERO,
            };
            let mut status = tokio::time::timeout(grace, child.wait()).await.ok();
            if status.is_none() && !grace.is_zero() {
                signal(group, "-TERM").await;
                status = tokio::time::timeout(TERM_GRACE, child.wait()).await.ok();
            }
            if status.is_none() {
                signal(group, "-KILL").await;
                status = Some(child.wait().await);
            }
            status.and_then(Result::ok)
        }
    };
    signal(group, "-KILL").await;
    // `send_replace` works without receivers.
    ended.send_replace(status.or_else(|| Some(ExitStatus::default())));
}

/// `kill(2)` needs `unsafe`, and this crate has none.
async fn signal(group: u32, signal: &str) {
    let sent = Command::new("/bin/kill")
        .args([signal, "--", &format!("-{group}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    // It fails when no process is left, which is the normal case.
    let _ = sent.await;
}
