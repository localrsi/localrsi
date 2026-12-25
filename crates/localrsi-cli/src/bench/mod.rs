//! `bench` (`06` section 7): receipts, `verify` and the release `gate`.
//!
//! Every receipt follows `06` section 1.9. `receipt_id` is BLAKE3 over its RFC 8785 form without
//! `receipt_id`. The checker never trusts `metrics`: it recomputes every gated value from
//! `raw_trials` (INT-11) and decides on those.

pub(crate) mod b1;
pub(crate) mod canonical;
pub(crate) mod soak;
pub(crate) mod systems;
pub(crate) mod trapbench;

use std::{
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::{
    app::{App, hex, write_atomic},
    cli::{BenchCommand, Exit, ProfileArg},
    exit::refuse,
};

pub const fn profile_name(profile: ProfileArg) -> &'static str {
    match profile {
        ProfileArg::Gate => "gate",
        ProfileArg::Nightly => "nightly",
        ProfileArg::Dev => "dev",
        ProfileArg::Smoke => "smoke",
    }
}

pub async fn run(app: &App, command: BenchCommand) -> anyhow::Result<Exit> {
    match command {
        BenchCommand::Systems { profile } => systems::run(app, profile).await,
        BenchCommand::B4(suite) => {
            if suite.estimate {
                app.say("b4 (model-free): about 4 minutes on dev, 50 minutes on nightly, 8.5 hours on gate; no tokens, no dollars");
                return Ok(Exit::Success);
            }
            systems::run(app, suite.profile).await
        }
        BenchCommand::B1(suite) => {
            if suite.suite.estimate {
                app.say(b1::estimate(&suite));
                return Ok(Exit::Success);
            }
            b1::run(app, &suite).await
        }
        BenchCommand::All(suite) => {
            let first = systems::run(app, suite.suite.profile).await?;
            let second = b1::run(app, &suite).await?;
            Ok(worst(&[first, second]))
        }
        BenchCommand::Lock => b1::lock(app).await,
        BenchCommand::B2 { .. } => Err(refuse(
            Exit::BenchVoid,
            "b2 needs the locked datasets and models of `bench lock` and a GPU host; nothing was run",
        )),
        BenchCommand::B3 { .. } => Err(refuse(
            Exit::BenchVoid,
            "b3 needs locked models, the rlvr sidecar and test databases; nothing was run",
        )),
        BenchCommand::B5 { .. } => Err(refuse(
            Exit::BenchVoid,
            "b5 needs two or more paired Macs (`cluster init`); nothing was run",
        )),
        BenchCommand::Verify { receipt } => verify_command(app, &receipt),
        BenchCommand::Gate { release } => gate(app, &release),
    }
}

fn worst(exits: &[Exit]) -> Exit {
    if exits.contains(&Exit::GateFailed) {
        Exit::GateFailed
    } else if exits.contains(&Exit::BenchVoid) {
        Exit::BenchVoid
    } else {
        Exit::Success
    }
}

// ---------------------------------------------------------------- receipts

/// One gate row of a receipt.
#[derive(Debug, Clone)]
pub struct GateRow {
    pub id: &'static str,
    pub threshold: &'static str,
    pub observed: Option<f64>,
    /// `None` is void: the measurement this gate needs was not made here.
    pub pass: Option<bool>,
}

impl GateRow {
    pub fn new(
        id: &'static str,
        threshold: &'static str,
        observed: Option<f64>,
        pass: Option<bool>,
    ) -> Self {
        let pass = if observed.is_some_and(f64::is_finite) {
            pass
        } else {
            None
        };
        Self {
            id,
            threshold,
            observed: observed.filter(|v| v.is_finite()),
            pass,
        }
    }

    fn verdict(&self) -> &'static str {
        match self.pass {
            Some(true) => "pass",
            Some(false) => "fail",
            None => "void",
        }
    }

    fn json(&self) -> Value {
        json!({
            "gate_id": self.id,
            "threshold": self.threshold,
            "observed": self.observed,
            "verdict": self.verdict(),
        })
    }
}

pub struct Evaluated {
    pub metrics: Map<String, Value>,
    pub gates: Vec<GateRow>,
}

pub fn metric(value: Option<f64>, unit: &str, n: usize) -> Value {
    json!({"value": value.filter(|v| v.is_finite()), "unit": unit, "n": n})
}

/// Gated values from `raw_trials` alone, for the suite named by `bench`.
pub fn evaluate(bench: &str, raw: &[Value]) -> anyhow::Result<Evaluated> {
    match bench {
        "b4" => Ok(systems::evaluate(raw)),
        "b1" => b1::evaluate(raw),
        other => Err(anyhow::anyhow!("no checker for suite {other}")),
    }
}

pub fn values<'a>(
    raw: &'a [Value],
    prefix: &str,
) -> impl Iterator<Item = (&'a str, &'a Map<String, Value>)> {
    let prefix = prefix.to_owned();
    raw.iter().filter_map(move |trial| {
        let id = trial.get("unit")?.as_str()?;
        let ok = trial.get("status").and_then(Value::as_str) == Some("ok");
        (ok && id.starts_with(&prefix)).then_some((id, trial.get("values")?.as_object()?))
    })
}

pub fn number(values: &Map<String, Value>, key: &str) -> Option<f64> {
    values
        .get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
}

pub struct Trial {
    pub arm: String,
    pub unit: String,
    pub seed: u64,
    pub status: &'static str,
    pub values: Map<String, Value>,
    pub artifacts: Vec<Value>,
}

impl Trial {
    pub fn ok(arm: &str, unit: impl Into<String>, seed: u64, values: Value) -> Self {
        Self {
            arm: arm.to_owned(),
            unit: unit.into(),
            seed,
            status: "ok",
            values: values.as_object().cloned().unwrap_or_default(),
            artifacts: Vec::new(),
        }
    }

    fn json(&self, bench: &str) -> Value {
        json!({
            "trial_id": format!("{bench}/{}/{}/{}", self.arm, self.seed, self.unit),
            "arm": self.arm,
            "unit": self.unit,
            "seed": self.seed.to_string(),
            "status": self.status,
            "values": self.values,
            "artifacts": self.artifacts,
        })
    }
}

pub struct Envelope {
    pub bench: &'static str,
    pub profile: ProfileArg,
    pub seeds: Map<String, Value>,
    pub inputs: Vec<Value>,
    pub trials: Vec<Trial>,
    pub backend: String,
    pub tokens: (u64, u64),
    pub decode_tok_per_s: Option<f64>,
    pub findings_claimable: bool,
    pub started: SystemTime,
    pub clock: Instant,
}

impl Envelope {
    pub fn new(bench: &'static str, profile: ProfileArg) -> Self {
        Self {
            bench,
            profile,
            seeds: Map::new(),
            inputs: Vec::new(),
            trials: Vec::new(),
            backend: "none".to_owned(),
            tokens: (0, 0),
            decode_tok_per_s: None,
            findings_claimable: false,
            started: SystemTime::now(),
            clock: Instant::now(),
        }
    }
}

fn git(args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn sha256_file(path: &Path) -> Option<String> {
    std::fs::read(path)
        .ok()
        .map(|bytes| hex(&Sha256::digest(&bytes)))
}

const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// RFC 3339 in UTC, from the Unix time.
fn utc(time: SystemTime) -> String {
    let seconds = time.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rest) = ((seconds / 86_400) as i64, seconds % 86_400);
    // Howard Hinnant's civil-from-days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        (rest % 3_600) / 60,
        rest % 60
    )
}

pub fn host_class(hardware: &localrsi_types::hardware::HardwareProfile) -> &'static str {
    use localrsi_types::hardware::Accelerator;
    match (&hardware.accelerator, hardware.os.as_str()) {
        (Accelerator::AppleGpu { .. }, "macos") => "R-MAC",
        (Accelerator::Nvidia { .. }, "linux") => "R-LINUX",
        _ => "OTHER",
    }
}

pub fn self_rss_bytes() -> u64 {
    rss_of(std::process::id()).unwrap_or(0)
}

/// Resident set of a process from `ps`, which macOS and Linux both have.
pub fn rss_of(pid: u32) -> Option<u64> {
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    let kib: u64 = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .ok()?;
    Some(kib * 1024)
}

/// Bench files of the repository: `$LOCALRSI_BENCH_DIR`, else `benchmarks/v0.1`.
pub fn bench_dir() -> PathBuf {
    std::env::var_os("LOCALRSI_BENCH_DIR")
        .map_or_else(|| PathBuf::from("benchmarks/v0.1"), PathBuf::from)
}

/// Writes the receipt and returns its exit: 0 pass, 7 a gate failed, 8 void or incomplete.
pub async fn finish(app: &App, envelope: Envelope) -> anyhow::Result<Exit> {
    let (hardware, _) = crate::probe::detect().await?;
    let profile = profile_name(envelope.profile);
    let git_sha = git(&["rev-parse", "HEAD"]).filter(|s| s.len() == 40);
    let git_dirty =
        git(&["status", "--porcelain"]).is_none_or(|s| !s.is_empty()) || git_sha.is_none();
    let prereg = sha256_file(&bench_dir().join("PREREG.toml"));
    let entropy = json!({"source": "dev", "round": null, "randomness": null});
    let raw: Vec<Value> = envelope
        .trials
        .iter()
        .map(|trial| trial.json(envelope.bench))
        .collect();
    let evaluated = evaluate(envelope.bench, &raw)?;
    let (chip, gpu) = match &hardware.accelerator {
        localrsi_types::hardware::Accelerator::AppleGpu { chip, gpu_cores } => {
            (chip.clone(), format!("integrated, {gpu_cores} cores"))
        }
        localrsi_types::hardware::Accelerator::Nvidia { name, count, .. } => {
            (hardware.arch.clone(), format!("{count} x {name}"))
        }
        localrsi_types::hardware::Accelerator::None => (hardware.arch.clone(), "none".to_owned()),
    };
    let mut command: Vec<String> = std::env::args().collect();
    if let Some(first) = command.first_mut() {
        *first = "localrsi".to_owned();
    }
    let mut receipt = json!({
        "schema_version": 1,
        "receipt_id": "",
        "bench": envelope.bench,
        "profile": profile,
        "attempt": 1,
        "git_sha": git_sha.clone().unwrap_or_else(|| "0".repeat(40)),
        "git_dirty": git_dirty,
        "command": command,
        "prereg_sha256": prereg.clone().unwrap_or_else(|| ZERO_SHA.to_owned()),
        "entropy": entropy,
        "seeds": envelope.seeds,
        "inputs": envelope.inputs,
        "hardware": {
            "host_class": host_class(&hardware),
            "chip": chip,
            "ram_bytes": hardware.ram_bytes.max(1),
            "gpu": gpu,
            "gpu_memory_ceiling_bytes": hardware.gpu_ceiling.map_or(0, |c| c.bytes),
            "node_count": 1,
        },
        "software": {
            "os_build": format!("{} {}", hardware.os, hardware.os_version),
            "rustc": format!("rust {}", env!("CARGO_PKG_RUST_VERSION")),
            "cargo_lock_sha256": sha256_file(Path::new("Cargo.lock")).unwrap_or_else(|| ZERO_SHA.to_owned()),
            "backend": envelope.backend,
        },
        "telemetry": {
            "decode_tok_per_s": envelope.decode_tok_per_s,
            "prefill_tok_per_s": null,
            "peak_rss_bytes": self_rss_bytes(),
            "backend_peak_rss_bytes": null,
            "peak_gpu_bytes": null,
            "swap_delta_bytes": 0,
            "tokens_in": envelope.tokens.0,
            "tokens_out": envelope.tokens.1,
            "api_usd": 0,
        },
        "metrics": evaluated.metrics,
        "gates": evaluated.gates.iter().map(GateRow::json).collect::<Vec<_>>(),
        "raw_trials": raw,
        "findings_claimable": envelope.findings_claimable,
        "started_utc": utc(envelope.started),
        "wall_seconds": envelope.clock.elapsed().as_secs_f64().max(1e-6),
    });
    let dir = app
        .project
        .join("bench")
        .join("receipts")
        .join(envelope.bench);
    let host = host_class(&hardware);
    let attempt = std::fs::read_dir(&dir).map_or(0, |entries| entries.count()) + 1;
    receipt["attempt"] = json!(attempt);
    seal(&mut receipt)?;
    let path = dir.join(format!("{attempt}-{host}.json"));
    write_atomic(&path, serde_json::to_string_pretty(&receipt)?.as_bytes())?;
    let exit = decide(&evaluated.gates, envelope.profile);
    app.emit(&receipt)?;
    let mut table = format!("{} receipt {}\n", envelope.bench, path.display());
    for row in &evaluated.gates {
        table.push_str(&format!(
            "  {:<9} {:<5} observed {:<14} threshold {}\n",
            row.id,
            row.verdict(),
            row.observed
                .map_or_else(|| "null".to_owned(), |v| format!("{v:.6}")),
            row.threshold
        ));
    }
    if envelope.profile != ProfileArg::Gate {
        table.push_str("  (nightly, dev and smoke receipts can never satisfy a release gate)\n");
    }
    app.say(table.trim_end());
    Ok(exit)
}

/// `06` section 7: 0 when every gate evaluated here passed. A dev or smoke receipt can never
/// satisfy a release gate, so its void rows are not failures of the run. A gate profile run
/// here has dev entropy, so its receipt is void by section 1.9 and the run exits 8. A nightly run
/// is there for the soak, so it exits 8 when that gave no verdict (P2-H6).
fn decide(gates: &[GateRow], profile: ProfileArg) -> Exit {
    let void = |id: &str| gates.iter().any(|g| g.id == id && g.pass.is_none());
    if gates.iter().any(|g| g.pass == Some(false)) {
        Exit::GateFailed
    } else if match profile {
        ProfileArg::Gate => true,
        ProfileArg::Nightly => void("G-B4-09") || void("G-B4-10"),
        ProfileArg::Dev | ProfileArg::Smoke => false,
    } {
        Exit::BenchVoid
    } else {
        Exit::Success
    }
}

/// Sets `receipt_id` from the canonical form without it.
pub fn seal(receipt: &mut Value) -> anyhow::Result<()> {
    receipt["receipt_id"] = json!(receipt_id(receipt)?);
    Ok(())
}

pub fn receipt_id(receipt: &Value) -> anyhow::Result<String> {
    let mut copy = receipt.clone();
    if let Some(map) = copy.as_object_mut() {
        map.remove("receipt_id");
    }
    let text = canonical::canonical(&copy)?;
    Ok(format!("blake3:{}", blake3::hash(text.as_bytes()).to_hex()))
}

// ---------------------------------------------------------------- verify

const REQUIRED: [&str; 21] = [
    "schema_version",
    "receipt_id",
    "bench",
    "profile",
    "attempt",
    "git_sha",
    "git_dirty",
    "command",
    "prereg_sha256",
    "entropy",
    "seeds",
    "inputs",
    "hardware",
    "software",
    "telemetry",
    "metrics",
    "gates",
    "raw_trials",
    "findings_claimable",
    "started_utc",
    "wall_seconds",
];

pub enum Checked {
    /// Recomputed gates, and whether the receipt may satisfy a release gate.
    Valid {
        gates: Vec<GateRow>,
        void_reason: Option<String>,
    },
    /// Schema, hash or artifact problem.
    Invalid(String),
    /// The stored metrics or gates disagree with `raw_trials` (INT-11).
    Mismatch(String),
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs())
}

pub fn check(receipt: &Value, dir: &Path) -> Checked {
    let Some(map) = receipt.as_object() else {
        return Checked::Invalid("the receipt is not a JSON object".to_owned());
    };
    if let Some(missing) = REQUIRED.iter().find(|key| !map.contains_key(**key)) {
        return Checked::Invalid(format!("field `{missing}` is missing"));
    }
    if receipt["schema_version"] != json!(1) {
        return Checked::Invalid("schema_version is not 1".to_owned());
    }
    match receipt_id(receipt) {
        Ok(id) if receipt["receipt_id"].as_str() == Some(id.as_str()) => {}
        _ => return Checked::Invalid("receipt_id does not match its content".to_owned()),
    }
    let Some(raw) = receipt["raw_trials"].as_array().filter(|r| !r.is_empty()) else {
        return Checked::Invalid("raw_trials is empty".to_owned());
    };
    for trial in raw {
        let seed_ok = trial["seed"]
            .as_str()
            .is_some_and(|s| s.parse::<u64>().is_ok());
        if !seed_ok {
            return Checked::Invalid("a seed is not a decimal string".to_owned());
        }
        for artifact in trial["artifacts"].as_array().into_iter().flatten() {
            let path = artifact["path"].as_str().unwrap_or("");
            if path.starts_with('/') || path.starts_with('~') || path.contains("..") {
                return Checked::Invalid(format!("artifact path {path} is not relative"));
            }
            if sha256_file(&dir.join(path)).as_deref() != artifact["sha256"].as_str() {
                return Checked::Invalid(format!("artifact {path} is missing or changed"));
            }
        }
    }
    let bench = receipt["bench"].as_str().unwrap_or("");
    let evaluated = match evaluate(bench, raw) {
        Ok(evaluated) => evaluated,
        Err(error) => return Checked::Invalid(error.to_string()),
    };
    let stored: Vec<&Value> = receipt["gates"].as_array().into_iter().flatten().collect();
    if stored.len() != evaluated.gates.len() {
        return Checked::Mismatch("the receipt lists other gates than its suite".to_owned());
    }
    for (row, stored) in evaluated.gates.iter().zip(stored) {
        let same_verdict = stored["verdict"].as_str() == Some(row.verdict());
        let same_value = match (stored["observed"].as_f64(), row.observed) {
            (Some(a), Some(b)) => close(a, b),
            (None, None) => true,
            _ => false,
        };
        if stored["gate_id"].as_str() != Some(row.id) || !same_verdict || !same_value {
            return Checked::Mismatch(format!(
                "{} does not follow from raw_trials (stored {}, recomputed {:?})",
                row.id, stored["observed"], row.observed
            ));
        }
    }
    for (name, value) in &evaluated.metrics {
        let stored = receipt["metrics"][name]["value"].as_f64();
        let recomputed = value["value"].as_f64();
        let same = match (stored, recomputed) {
            (Some(a), Some(b)) => close(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            return Checked::Mismatch(format!("metric {name} does not follow from raw_trials"));
        }
    }
    let void_reason = if receipt["profile"] != json!("gate") {
        Some("profile is not gate".to_owned())
    } else if receipt["git_dirty"] != json!(false) {
        Some("git_dirty is true".to_owned())
    } else if receipt["entropy"]["source"] != json!("drand-default") {
        Some("entropy is not from the beacon".to_owned())
    } else if bench == "b4" {
        soak::too_short_for_a_release(raw)
    } else {
        None
    };
    Checked::Valid {
        gates: evaluated.gates,
        void_reason,
    }
}

fn read_json(path: &Path) -> anyhow::Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|_| {
        refuse(
            Exit::BenchVoid,
            format!("{} cannot be read", path.display()),
        )
    })?;
    serde_json::from_str(&text)
        .map_err(|_| refuse(Exit::BenchVoid, format!("{} is not JSON", path.display())))
}

fn verify_command(app: &App, path: &Path) -> anyhow::Result<Exit> {
    let receipt = read_json(path)?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let (exit, verdict, detail) = match check(&receipt, dir) {
        Checked::Valid { gates, void_reason } => {
            let failed = gates.iter().filter(|g| g.pass == Some(false)).count();
            let void = gates.iter().filter(|g| g.pass.is_none()).count();
            (
                Exit::Success,
                "verified",
                format!(
                    "{} gates recomputed from raw_trials: {failed} failed, {void} void{}",
                    gates.len(),
                    void_reason
                        .map_or_else(String::new, |r| format!("; not a release receipt: {r}"))
                ),
            )
        }
        Checked::Invalid(reason) => (Exit::BenchVoid, "invalid", reason),
        Checked::Mismatch(reason) => (Exit::GateFailed, "mismatch", reason),
    };
    app.emit(&json!({"receipt": path, "verdict": verdict, "detail": detail}))?;
    app.say(format!("{}: {verdict}: {detail}", path.display()));
    Ok(exit)
}

// ---------------------------------------------------------------- gate

const SUITES: [&str; 7] = ["b1", "b2", "b3a", "b3b", "b4", "b5a", "b5b"];

/// The receipt of the latest attempt for a suite: the highest attempt number.
fn latest(dir: &Path, suite: &str) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in std::fs::read_dir(dir.join("receipts").join(suite))
        .ok()?
        .flatten()
    {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let attempt = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.split('-').next())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if best
            .as_ref()
            .is_none_or(|(a, p)| (attempt, &path) > (*a, p))
        {
            best = Some((attempt, path));
        }
    }
    best.map(|(_, path)| path)
}

/// Gates of the suites that this build can check (`06` section 9). A receipt without one of them
/// is not a pass, whatever its suite evaluates.
const REQUIRED_GATES: [(&str, &[&str]); 2] = [
    (
        "b1",
        &[
            "G-B1-01", "G-B1-02", "G-B1-03", "G-B1-04", "G-B1-05", "G-B1-06", "G-B1-07", "G-B1-08",
            "G-B1-09",
        ],
    ),
    (
        "b4",
        &[
            "G-B4-01", "G-B4-02", "G-B4-03", "G-B4-04", "G-B4-05", "G-B4-06", "G-B4-07", "G-B4-08",
            "G-B4-09", "G-B4-10",
        ],
    ),
];

/// What the receipts say about a release.
#[derive(Default)]
struct Verdict {
    /// A gate failed, or a receipt contradicts itself.
    failed: Vec<String>,
    /// Something was not measured, or not in a way that counts.
    void: Vec<String>,
}

impl Verdict {
    /// Row of the report for the receipt of a suite.
    fn judge(&mut self, suite: &str, checked: &Checked) -> Value {
        match checked {
            Checked::Valid { gates, void_reason } => {
                for row in gates {
                    match row.pass {
                        Some(false) => self.failed.push(format!("{} ({suite})", row.id)),
                        None => self.void.push(format!("{}: void", row.id)),
                        Some(true) => {}
                    }
                }
                let required = REQUIRED_GATES.iter().find(|(name, _)| *name == suite);
                let missing: Vec<&str> = required
                    .map_or(&[][..], |(_, ids)| ids)
                    .iter()
                    .filter(|id| !gates.iter().any(|row| row.id == **id))
                    .copied()
                    .collect();
                for id in &missing {
                    self.void.push(format!("{id}: not evaluated"));
                }
                if let Some(reason) = void_reason {
                    self.void.push(format!("{suite}: void, {reason}"));
                }
                let whole = missing.is_empty() && void_reason.is_none();
                json!({
                    "suite": suite,
                    "status": if whole && gates.iter().all(|row| row.pass.is_some()) {
                        "checked"
                    } else {
                        "void"
                    },
                    "gates": gates.iter().map(GateRow::json).collect::<Vec<_>>(),
                })
            }
            Checked::Invalid(reason) => {
                self.void.push(format!("{suite}: invalid, {reason}"));
                json!({"suite": suite, "status": "void", "reason": reason})
            }
            Checked::Mismatch(reason) => {
                self.failed.push(format!("{suite}: {reason}"));
                json!({"suite": suite, "status": "fail", "reason": reason})
            }
        }
    }

    /// `06` section 9: a void or missing gate never becomes a GO.
    fn exit(&self) -> Exit {
        if !self.failed.is_empty() {
            Exit::GateFailed
        } else if !self.void.is_empty() {
            Exit::BenchVoid
        } else {
            Exit::Success
        }
    }
}

fn gate(app: &App, release: &str) -> anyhow::Result<Exit> {
    let dir = bench_dir();
    let mut verdict = Verdict::default();
    let mut rows = Vec::new();
    let prereg = std::fs::read_to_string(dir.join("PREREG.toml")).ok();
    if prereg.is_none() {
        verdict.void.push("PREREG.toml is missing".to_owned());
    }
    let waived = prereg.as_deref().is_some_and(|text| {
        text.lines().any(|line| {
            line.split('#').next().unwrap_or("").replace(' ', "") == "waive_g_b5b_01=true"
        })
    });
    for suite in SUITES {
        let Some(path) = latest(&dir, suite) else {
            if suite == "b5b" && waived {
                rows.push(json!({"suite": suite, "status": "waived"}));
            } else {
                verdict.void.push(format!("{suite}: no receipt"));
                rows.push(json!({"suite": suite, "status": "missing"}));
            }
            continue;
        };
        let Ok(receipt) = read_json(&path) else {
            let problem = format!("{suite}: {} is unreadable", path.display());
            verdict.void.push(problem);
            rows.push(json!({"suite": suite, "status": "void"}));
            continue;
        };
        let parent = path.parent().unwrap_or(Path::new("."));
        let mut row = verdict.judge(suite, &check(&receipt, parent));
        row["receipt"] = json!(path);
        rows.push(row);
    }
    let exit = verdict.exit();
    let decision = if exit == Exit::Success { "GO" } else { "NO-GO" };
    let Verdict { failed, void } = verdict;
    let report = json!({
        "release": release,
        "decision": decision,
        "exit": exit as u8,
        "failed": failed,
        "void_or_missing": void,
        "suites": rows,
    });
    if dir.is_dir() {
        write_atomic(
            &dir.join("GATE.json"),
            serde_json::to_string_pretty(&report)?.as_bytes(),
        )?;
    }
    app.emit(&report)?;
    let mut text = format!("{release}: {decision} (exit {})\n", exit as u8);
    for line in &failed {
        text.push_str(&format!("  FAIL  {line}\n"));
    }
    for line in &void {
        text.push_str(&format!("  VOID  {line}\n"));
    }
    app.say(text.trim_end());
    Ok(exit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_formats_known_instants() {
        assert_eq!(utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        let leap = UNIX_EPOCH + std::time::Duration::from_secs(951_782_400);
        assert_eq!(utc(leap), "2000-02-29T00:00:00Z");
    }

    #[test]
    fn receipt_id_ignores_itself() {
        let mut receipt = json!({"a": 1, "receipt_id": "x"});
        seal(&mut receipt).unwrap();
        let id = receipt["receipt_id"].as_str().unwrap().to_owned();
        assert!(id.starts_with("blake3:") && id.len() == 71);
        assert_eq!(receipt_id(&receipt).unwrap(), id);
    }

    fn rows(suite: &str, verdict: impl Fn(&str) -> Option<bool>) -> Checked {
        let (_, ids) = REQUIRED_GATES
            .iter()
            .find(|(name, _)| *name == suite)
            .unwrap();
        let gates = ids
            .iter()
            .map(|id| GateRow::new(id, "", Some(1.0), verdict(id)))
            .collect();
        Checked::Valid {
            gates,
            void_reason: None,
        }
    }

    /// P2-H6: `G-B4-09` and `G-B4-10` were always empty.
    #[test]
    fn p2_h6_a_void_or_missing_gate_is_never_a_go() {
        let exit = |checked: &Checked| {
            let mut verdict = Verdict::default();
            let row = verdict.judge("b4", checked);
            let whole = row["status"] == json!("checked");
            assert_eq!(whole, verdict.failed.is_empty() && verdict.void.is_empty());
            verdict.exit()
        };
        assert_eq!(exit(&rows("b4", |_| Some(true))), Exit::Success);
        for id in ["G-B4-09", "G-B4-10"] {
            let void = |row: &str| (row != id).then_some(true);
            assert_eq!(exit(&rows("b4", void)), Exit::BenchVoid, "{id}");
            // A checker that forgets the gate is no better.
            let Checked::Valid { mut gates, .. } = rows("b4", |_| Some(true)) else {
                unreachable!()
            };
            gates.retain(|row| row.id != id);
            let without = Checked::Valid {
                gates,
                void_reason: None,
            };
            assert_eq!(exit(&without), Exit::BenchVoid, "{id}");
        }
        // Without a measurement there is no pass, whatever the caller says.
        let unmeasured = GateRow::new("G-B4-10", "", None, Some(true));
        assert_eq!(unmeasured.pass, None);
    }

    #[test]
    fn p2_h6_every_required_gate_is_evaluated() {
        let gates = systems::evaluate(&[]).gates;
        let ids: Vec<&str> = gates.iter().map(|row| row.id).collect();
        assert_eq!(ids, REQUIRED_GATES[1].1);
        assert!(gates.iter().all(|row| row.pass.is_none()));
        let gates = b1::evaluate(&[]).unwrap().gates;
        let ids: Vec<&str> = gates.iter().map(|row| row.id).collect();
        assert_eq!(ids, REQUIRED_GATES[0].1);
    }

    #[test]
    fn a_nightly_run_without_a_soak_is_void() {
        let Checked::Valid { gates, .. } = rows("b4", |id| (id != "G-B4-08").then_some(true))
        else {
            unreachable!()
        };
        assert_eq!(decide(&gates, ProfileArg::Nightly), Exit::Success);
        let gates = systems::evaluate(&[]).gates;
        assert_eq!(decide(&gates, ProfileArg::Nightly), Exit::BenchVoid);
        assert_eq!(decide(&gates, ProfileArg::Dev), Exit::Success);
    }
}
