//! What every command gets: global flags, the shutdown token, the clock and the redactor.

use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

use localrsi_swarm::store::private;
use localrsi_types::{
    inference::EgressClass,
    redact::Redactor,
    time::{Clock, UnixMillis},
};
use tokio_util::sync::CancellationToken;

use crate::cli::{EgressArg, GlobalArgs};

pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> UnixMillis {
        let elapsed = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        UnixMillis(i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
    }
}

pub struct App {
    pub seed: u64,
    pub json: bool,
    pub project: PathBuf,
    pub egress: EgressClass,
    pub config: Option<PathBuf>,
    /// Cancelled by `SIGINT` or `SIGTERM` (CP-164). Long work drains and stays resumable.
    pub cancel: CancellationToken,
    pub clock: Arc<dyn Clock>,
    pub redactor: Arc<dyn Redactor>,
}

impl App {
    pub fn new(global: GlobalArgs, cancel: CancellationToken) -> Self {
        Self {
            seed: global.seed,
            json: global.json,
            project: global.project,
            egress: match global.allow_egress {
                EgressArg::None => EgressClass::None,
                EgressArg::Weights => EgressClass::Weights,
                EgressArg::Transcripts => EgressClass::Transcripts,
            },
            config: global.config,
            cancel,
            clock: Arc::new(SystemClock),
            redactor: Arc::new(localrsi_redact::ByteRedactor),
        }
    }

    /// Human text: stdout, or stderr when stdout carries JSON (`01` section 2.2).
    pub fn say(&self, text: impl AsRef<str>) {
        let text = self.redactor.redact_str(text.as_ref()).0.into_owned();
        if self.json {
            eprintln!("{text}");
        } else {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{text}");
        }
    }

    /// Always stderr.
    pub fn note(&self, text: impl AsRef<str>) {
        eprintln!("{}", self.redactor.redact_str(text.as_ref()).0);
    }

    /// The machine-readable result, on stdout, only with `--json`.
    pub fn emit(&self, value: &impl serde::Serialize) -> anyhow::Result<()> {
        if self.json {
            let text = serde_json::to_string_pretty(value)?;
            let text = self.redactor.redact_str(&text).0.into_owned();
            let mut out = std::io::stdout().lock();
            writeln!(out, "{text}")?;
        }
        Ok(())
    }

    pub fn runs_dir(&self) -> PathBuf {
        self.project.join("runs")
    }

    pub fn run_dir(&self, run: impl std::fmt::Display) -> PathBuf {
        self.runs_dir().join(run.to_string())
    }

    /// Creates a directory of the project. Every directory from the project down is `0700` after
    /// this, also one that was open to others (NFR-018).
    pub fn private_dir(&self, dir: &Path) -> anyhow::Result<()> {
        Ok(private::dir_in(&self.project, dir)?)
    }
}

/// The binary itself, which also serves as `__sandbox-worker`.
pub fn executable() -> anyhow::Result<PathBuf> {
    Ok(std::env::current_exe()?)
}

/// Mode `0600`, whole or absent, and durable. Every file of the project is written here or by a
/// store (NFR-018).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    Ok(private::write_atomic(path, bytes)?)
}

pub fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// `workers/`, which holds the `uv` projects of the Python sidecars: `$LOCALRSI_WORKERS`, else
/// the nearest `workers/` above the working directory or the binary.
pub fn workers_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("LOCALRSI_WORKERS") {
        return PathBuf::from(dir);
    }
    let starts = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            let candidate = dir.join("workers");
            if candidate.join("ml-zoo").is_dir() || candidate.join("pretrain-runner").is_dir() {
                return candidate;
            }
        }
    }
    PathBuf::from("workers")
}

/// `templates/`, found like [`workers_dir`] (`$LOCALRSI_TEMPLATES` first).
pub fn templates_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("LOCALRSI_TEMPLATES") {
        return PathBuf::from(dir);
    }
    let starts = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            let candidate = dir.join("templates");
            if candidate.join("validate.py").is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from("templates")
}
