//! Research templates (`09`): `pretrain-research` and `classical-ml`.
//!
//! `pretrain-research` runs `workers/pretrain-runner` in its socket mode. The core holds every
//! document and splits them by document hash: 60% Discovery (Fit plus a 15% inner holdout) and a
//! 40% Sealed Vault that reaches the worker exactly once, for the frozen finalists, after
//! `vault-ledger.db` has been charged. Candidates are ranked by inner-holdout bits per byte over
//! ASHA rungs with step budgets, so a rerun with the same seed repeats every number.

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::Context;
use localrsi_types::{
    id::{ContentHash, HypothesisId, RunId},
    store::VaultClaim,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream},
};

use crate::{
    app::{App, hex, templates_dir, workers_dir, write_atomic},
    cli::{DiscoverArgs, Exit, RouteArg, SpecializeArgs},
    exit::refuse,
};

// ---------------------------------------------------------------- template registry

/// `python3 templates/validate.py`, then the template itself as JSON.
fn validated(name: &str) -> anyhow::Result<(Value, ContentHash)> {
    let dir = templates_dir();
    let output = std::process::Command::new(python())
        .arg("-I")
        .arg(dir.join("validate.py"))
        .arg(&dir)
        .output()
        .map_err(|_| refuse(Exit::Usage, "python3 is needed to validate templates"))?;
    let text = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() || !text.lines().any(|line| line == format!("{name}: ok")) {
        return Err(refuse(
            Exit::Usage,
            format!("template `{name}` is not valid:\n{}", text.trim()),
        ));
    }
    let path = dir.join(format!("{name}.yaml"));
    let yaml = std::fs::read_to_string(&path)
        .with_context(|| format!("{} cannot be read", path.display()))?;
    let template: Value = serde_saphyr::from_str(&yaml)
        .map_err(|_| refuse(Exit::Usage, format!("{} is not YAML", path.display())))?;
    if template.get("status").and_then(Value::as_str) != Some("executable") {
        return Err(refuse(
            Exit::Usage,
            format!("template `{name}` is not executable in this build"),
        ));
    }
    Ok((
        template,
        ContentHash::of_parts("localrsi.template.v1", &[yaml.as_bytes()]),
    ))
}

fn python() -> String {
    std::env::var("LOCALRSI_PYTHON").unwrap_or_else(|_| "python3".to_owned())
}

// ---------------------------------------------------------------- classical-ml

/// The tabular route of `specialize`: the seven-hazard leakage audit, a 60/40 Vault, ml-zoo
/// models, conformal intervals and the paired comparison with the naive baseline.
pub async fn classical_ml(app: &App, args: &DiscoverArgs) -> anyhow::Result<Exit> {
    validated("classical-ml")?;
    let Some(source) = &args.source else {
        return Err(refuse(Exit::Usage, "classical-ml needs a data file"));
    };
    let Some(target) = &args.target else {
        return Err(refuse(Exit::Usage, "classical-ml needs --target <COLUMN>"));
    };
    let specialize = SpecializeArgs {
        data: PathBuf::from(source),
        target: target.clone(),
        task: None,
        group: None,
        time: None,
        route: RouteArg::Tabular,
        model: None,
        audit_only: false,
        yes: true,
        accept_license: false,
        backend: args.backend.clone(),
    };
    crate::specialize::run(app, specialize).await
}

// ---------------------------------------------------------------- documents and locks

const FIT: u8 = 1;
const INNER: u8 = 2;
const SEALED: u8 = 3;
const VAULT_PERCENT: u64 = 40;
const MAX_DATA_BYTES: usize = 8 << 20;
const MAX_CONTROL_BYTES: usize = 1 << 20;

#[derive(Debug, Clone)]
struct Doc {
    id: String,
    domain: String,
    data: Vec<u8>,
}

/// SHA-256 over a domain and length-prefixed parts, as `_util.hash_parts` of the worker.
fn hash_parts(domain: &str, parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in std::iter::once(domain.as_bytes()).chain(parts.iter().copied()) {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}

fn bucket(id: &str, seed: u64) -> u64 {
    let hash = hash_parts(
        "localrsi.pretrain.split.v1",
        &[&seed.to_le_bytes(), id.as_bytes()],
    );
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash[..8]);
    u64::from_le_bytes(first) % 100
}

struct Split {
    fit: Vec<Doc>,
    inner: Vec<Doc>,
    sealed: Vec<Doc>,
}

/// `[0, 60)` Discovery, `[60, 100)` Sealed; inner fold 0 is `[0, 15)`.
fn split(docs: Vec<Doc>, seed: u64) -> anyhow::Result<Split> {
    let mut out = Split {
        fit: Vec::new(),
        inner: Vec::new(),
        sealed: Vec::new(),
    };
    let mut seen = std::collections::BTreeSet::new();
    for doc in docs {
        if !seen.insert(doc.id.clone()) {
            return Err(refuse(
                Exit::Usage,
                format!("duplicate document `{}`", doc.id),
            ));
        }
        match bucket(&doc.id, seed) {
            b if b >= 100 - VAULT_PERCENT => out.sealed.push(doc),
            b if b < 15 => out.inner.push(doc),
            _ => out.fit.push(doc),
        }
    }
    for part in [&mut out.fit, &mut out.inner, &mut out.sealed] {
        part.sort_by(|a, b| a.id.cmp(&b.id));
    }
    if out.fit.is_empty() || out.inner.is_empty() || out.sealed.is_empty() {
        return Err(refuse(
            Exit::AuditBlocked,
            "the corpus is too small for a Fit, inner holdout and Sealed partition",
        ));
    }
    Ok(out)
}

/// `eval_gate.lock`: hash over `(doc_id, digest)` sorted by ID, then the counts.
fn lock(partition: &str, docs: &[Doc]) -> Value {
    let digests: Vec<[u8; 32]> = docs
        .iter()
        .map(|d| hash_parts("localrsi.pretrain.doc.v1", &[&d.data]))
        .collect();
    let total: u64 = docs.iter().map(|d| d.data.len() as u64).sum();
    let mut counts = Vec::with_capacity(16);
    counts.extend_from_slice(&(docs.len() as u64).to_le_bytes());
    counts.extend_from_slice(&total.to_le_bytes());
    let mut parts: Vec<&[u8]> = vec![partition.as_bytes()];
    for (doc, digest) in docs.iter().zip(&digests) {
        parts.push(doc.id.as_bytes());
        parts.push(digest);
    }
    parts.push(&counts);
    json!({
        "partition": partition,
        "documents": docs.len(),
        "bytes": total,
        "hash": hex(&hash_parts("localrsi.pretrain.lock.v1", &parts)),
    })
}

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A seeded synthetic corpus of two domains, for runs without a corpus directory.
fn synthetic(seed: u64, documents: usize) -> Vec<Doc> {
    const SUBJECTS: [&str; 8] = [
        "The river",
        "A small model",
        "The archive",
        "Our team",
        "The engine",
        "Every node",
        "The ledger",
        "A careful analyst",
    ];
    const VERBS: [&str; 8] = [
        "measures", "records", "compares", "predicts", "rejects", "keeps", "learns", "checks",
    ];
    const OBJECTS: [&str; 8] = [
        "the rate of change",
        "each sealed byte",
        "a new recipe",
        "the baseline",
        "its own error",
        "the quiet signal",
        "every claim",
        "the weekly totals",
    ];
    let mut random = SplitMix(seed ^ 0x5EED_C0DE);
    (0..documents)
        .map(|index| {
            let domain = if index % 3 == 2 { "records" } else { "prose" };
            let mut text = format!("doc {index}. ");
            while text.len() < 320 {
                if domain == "prose" {
                    // A random number in every sentence keeps documents from sharing a span
                    // long enough to trip the worker's contamination audit (PE-02).
                    text.push_str(&format!(
                        "{} {} {} {}. ",
                        random.pick(&SUBJECTS),
                        random.pick(&VERBS),
                        random.pick(&OBJECTS),
                        random.below(10_000)
                    ));
                } else {
                    let id = random.below(10_000);
                    text.push_str(&format!(
                        "id={id:04};region={};units={};price={}.{:02}\n",
                        random.pick(&["north", "south", "east", "west"]),
                        random.below(500),
                        random.below(90) + 10,
                        random.below(100)
                    ));
                }
            }
            Doc {
                id: format!("{domain}-{index:05}"),
                domain: domain.to_owned(),
                data: text.into_bytes(),
            }
        })
        .collect()
}

/// Every regular file below `dir`, by relative path. The first directory is the domain.
fn directory(dir: &Path) -> anyhow::Result<Vec<Doc>> {
    let mut stack = vec![dir.to_owned()];
    let mut docs = Vec::new();
    while let Some(next) = stack.pop() {
        for entry in std::fs::read_dir(&next)? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let relative = path.strip_prefix(dir)?.to_string_lossy().replace('\\', "/");
            if relative.starts_with('.') {
                continue;
            }
            let data = std::fs::read(&path)?;
            if data.len() + 4096 > MAX_DATA_BYTES {
                return Err(refuse(
                    Exit::Usage,
                    format!("document {relative} is larger than one Data frame"),
                ));
            }
            let domain = relative
                .split_once('/')
                .map_or("default", |(first, _)| first)
                .to_owned();
            docs.push(Doc {
                id: relative,
                domain,
                data,
            });
        }
    }
    docs.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(docs)
}

// ---------------------------------------------------------------- the worker

const HELLO: u8 = 1;
const WELCOME: u8 = 2;
const REQUEST: u8 = 3;
const DATA: u8 = 4;
const END_OF_DATA: u8 = 6;
const REPLY: u8 = 7;
const HEARTBEAT: u8 = 8;
const SHUTDOWN: u8 = 10;
/// Longest silence of the worker; it sends a heartbeat every second.
const SILENCE: Duration = Duration::from_secs(30);

struct Worker {
    stream: UnixStream,
    child: tokio::process::Child,
    send_seq: u64,
    recv_seq: u64,
    next_id: u32,
    dir: PathBuf,
    libraries: Vec<Value>,
}

fn header(kind: u8, id: u32, seq: u64, len: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[..4].copy_from_slice(b"LRSI");
    out[4..6].copy_from_slice(&1u16.to_le_bytes());
    out[6] = kind;
    out[8..12].copy_from_slice(&id.to_le_bytes());
    out[16..24].copy_from_slice(&seq.to_le_bytes());
    out[24..32].copy_from_slice(&(len as u64).to_le_bytes());
    out
}

fn record(tag: u8, doc: &Doc, out: &mut Vec<u8>) {
    out.push(tag);
    out.extend_from_slice(&(doc.id.len() as u32).to_le_bytes());
    out.extend_from_slice(doc.id.as_bytes());
    out.extend_from_slice(&(doc.domain.len() as u16).to_le_bytes());
    out.extend_from_slice(doc.domain.as_bytes());
    out.extend_from_slice(&(doc.data.len() as u64).to_le_bytes());
    out.extend_from_slice(&doc.data);
}

impl Worker {
    async fn start(seed: u64, memory_limit_bytes: u64) -> anyhow::Result<Self> {
        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce)?;
        // Short and private: a Unix socket path has at most 104 bytes on macOS.
        let dir = std::env::temp_dir().join(format!("lrsi-{}", hex(&nonce)));
        std::fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }
        let socket = dir.join("w.sock");
        let listener = UnixListener::bind(&socket)?;
        let package = workers_dir().join("pretrain-runner");
        if !package.join("localrsi_pretrain_runner").is_dir() {
            return Err(refuse(
                Exit::Preflight,
                format!(
                    "workers/pretrain-runner is not installed at {}",
                    package.display()
                ),
            ));
        }
        let mut child = tokio::process::Command::new(python())
            .args(["-m", "localrsi_pretrain_runner", "serve"])
            .arg(&socket)
            .env("PYTHONPATH", &package)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| refuse(Exit::Preflight, "python3 cannot start the pretrain runner"))?;
        let mut token = [0u8; 32];
        getrandom::fill(&mut token)?;
        let token = hex(&token);
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(format!("{token}\n").as_bytes()).await?;
            stdin.shutdown().await?;
        }
        let (stream, _) = tokio::time::timeout(Duration::from_secs(60), listener.accept())
            .await
            .map_err(|_| refuse(Exit::Preflight, "the pretrain runner did not connect"))??;
        drop(listener);
        let _ = std::fs::remove_file(&socket);
        let mut worker = Self {
            stream,
            child,
            send_seq: 0,
            recv_seq: 0,
            next_id: 1,
            dir,
            libraries: Vec::new(),
        };
        let (kind, _, payload) = worker.recv().await?;
        let hello: Value = serde_json::from_slice(&payload)?;
        let presented = hello.get("token").and_then(Value::as_str).unwrap_or("");
        if kind != HELLO
            || hello.get("kind").and_then(Value::as_str) != Some("pretrain_runner")
            || blake3::hash(presented.as_bytes()) != blake3::hash(token.as_bytes())
        {
            return Err(refuse(
                Exit::Policy,
                "the pretrain runner did not identify itself",
            ));
        }
        worker.libraries = hello
            .get("libraries")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let welcome = json!({
            "memory_limit_bytes": memory_limit_bytes,
            "heartbeat_ms": 1000,
            "seed": seed,
        });
        worker
            .send(WELCOME, 0, serde_json::to_vec(&welcome)?.as_slice())
            .await?;
        Ok(worker)
    }

    async fn send(&mut self, kind: u8, id: u32, payload: &[u8]) -> anyhow::Result<()> {
        let head = header(kind, id, self.send_seq, payload.len());
        self.stream.write_all(&head).await?;
        self.stream.write_all(payload).await?;
        self.send_seq += 1;
        Ok(())
    }

    async fn recv(&mut self) -> anyhow::Result<(u8, u32, Vec<u8>)> {
        let mut head = [0u8; 32];
        tokio::time::timeout(SILENCE, self.stream.read_exact(&mut head))
            .await
            .map_err(|_| refuse(Exit::Failure, "the pretrain runner stopped answering"))??;
        let word = |range: std::ops::Range<usize>| {
            let mut bytes = [0u8; 8];
            bytes[..range.len()].copy_from_slice(&head[range]);
            u64::from_le_bytes(bytes)
        };
        let (kind, id, seq, len) = (head[6], word(8..12) as u32, word(16..24), word(24..32));
        let limit = if kind == DATA {
            MAX_DATA_BYTES
        } else {
            MAX_CONTROL_BYTES
        };
        let bad = &head[..4] != b"LRSI"
            || word(4..6) != 1
            || head[7] != 0
            || word(12..16) != 0
            || seq != self.recv_seq
            || len > limit as u64;
        if bad {
            return Err(refuse(
                Exit::Failure,
                "the pretrain runner broke the frame protocol",
            ));
        }
        self.recv_seq += 1;
        let mut payload = vec![0u8; len as usize];
        self.stream.read_exact(&mut payload).await?;
        Ok((kind, id, payload))
    }

    /// One operation. Its receipt, or the worker's error code.
    async fn call(&mut self, request: &Value, docs: &[(u8, &[Doc])]) -> anyhow::Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(REQUEST, id, serde_json::to_vec(request)?.as_slice())
            .await?;
        let mut buffer = Vec::new();
        for (tag, part) in docs {
            for doc in *part {
                let mut one = Vec::new();
                record(*tag, doc, &mut one);
                if buffer.len() + one.len() > MAX_DATA_BYTES {
                    let full = std::mem::take(&mut buffer);
                    self.send(DATA, id, &full).await?;
                }
                buffer.extend_from_slice(&one);
            }
        }
        if !buffer.is_empty() {
            self.send(DATA, id, &buffer).await?;
        }
        self.send(END_OF_DATA, id, &[]).await?;
        let mut receipt = None;
        loop {
            let (kind, reply_id, payload) = self.recv().await?;
            if kind == HEARTBEAT {
                continue;
            }
            if kind != REPLY || reply_id != id {
                return Err(refuse(
                    Exit::Failure,
                    "the pretrain runner sent an unexpected frame",
                ));
            }
            let reply: Value = serde_json::from_slice(&payload)?;
            match reply.get("type").and_then(Value::as_str) {
                Some("pretrain") => receipt = reply.get("receipt").cloned(),
                Some("done") => {
                    return receipt.ok_or_else(|| {
                        refuse(
                            Exit::Failure,
                            "the pretrain runner finished without a receipt",
                        )
                    });
                }
                Some("failed") => {
                    let error = reply.get("error").cloned().unwrap_or(Value::Null);
                    let code = error
                        .get("code")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let class = error.get("class").and_then(Value::as_str).unwrap_or("");
                    let exit = match class {
                        "security" => Exit::Policy,
                        "budget" => Exit::Preflight,
                        _ => Exit::Failure,
                    };
                    return Err(refuse(exit, format!("pretrain runner refused: {code}")));
                }
                _ => {
                    return Err(refuse(
                        Exit::Failure,
                        "the pretrain runner sent an unknown reply",
                    ));
                }
            }
        }
    }

    async fn shutdown(mut self) {
        let _ = self.send(SHUTDOWN, 0, &[]).await;
        let _ = tokio::time::timeout(Duration::from_secs(10), self.child.wait()).await;
        let _ = self.child.kill().await;
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

// ---------------------------------------------------------------- the search

/// A genome inside the ranges of `templates/pretrain-research.yaml`, small enough for a proxy run.
fn genome(random: &mut SplitMix) -> Value {
    let d_model = *random.pick(&[32u32, 48, 64]);
    let n_kv_head = *random.pick(&[1u32, 2, 4]);
    let lr = 10f64.powf(-3.0 + 1.5 * random.unit());
    json!({
        "arch": {
            "n_layer": *random.pick(&[1u32, 2]),
            "d_model": d_model,
            "n_head": 4,
            "n_kv_head": n_kv_head,
            "seq_len": *random.pick(&[32u32, 64]),
            "mlp_ratio": *random.pick(&[2.0f64, 4.0]),
            "activation": *random.pick(&["gelu", "relu2", "silu", "swiglu"]),
        },
        "optim": {
            "name": *random.pick(&["adamw", "muon"]),
            "lr": (lr * 1e6).round() / 1e6,
        },
        "schedule": {
            "name": *random.pick(&["cosine", "wsd", "linear", "constant"]),
            "warmup_frac": *random.pick(&[0.0f64, 0.05, 0.1]),
        },
        "data": {
            "batch_size": *random.pick(&[8u32, 16]),
            "curriculum": {"prose": 2.0, "records": 1.0},
        },
    })
}

fn baseline() -> Value {
    json!({
        "arch": {"n_layer": 1, "d_model": 32, "n_head": 4, "n_kv_head": 4, "seq_len": 32,
                 "mlp_ratio": 2.0},
        "optim": {"lr": 0.001},
        "data": {"batch_size": 16},
    })
}

fn bpb(receipt: &Value) -> Option<f64> {
    receipt
        .pointer("/assessment/bpb")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
}

fn exact(receipt: &Value) -> anyhow::Result<String> {
    receipt
        .pointer("/genome/fingerprint/exact")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| refuse(Exit::Failure, "a trial receipt has no genome fingerprint"))
}

fn steps(receipt: &Value) -> u64 {
    receipt
        .get("pinned_steps")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

struct Trial {
    index: usize,
    genome: Value,
    receipt: Value,
}

/// Benjamini-Hochberg at `level` with `denominator` tests. Indexes that are rejected.
fn bh(p_values: &[f64], level: f64, denominator: u64) -> Vec<bool> {
    let mut order: Vec<usize> = (0..p_values.len()).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));
    let mut cutoff = None;
    for (rank, &at) in order.iter().enumerate() {
        if p_values[at] <= (rank as f64 + 1.0) / denominator.max(1) as f64 * level {
            cutoff = Some(rank);
        }
    }
    let mut out = vec![false; p_values.len()];
    if let Some(cutoff) = cutoff {
        for &at in &order[..=cutoff] {
            out[at] = true;
        }
    }
    out
}

fn code_hash(package: &Path) -> anyhow::Result<ContentHash> {
    let dir = package.join("localrsi_pretrain_runner");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "py"))
        .collect();
    files.sort();
    let mut parts = Vec::new();
    for file in &files {
        parts.push(
            file.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
                .into_bytes(),
        );
        parts.push(std::fs::read(file)?);
    }
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    Ok(ContentHash::of_parts(
        "localrsi.code.pretrain_runner.v1",
        &refs,
    ))
}

fn base_steps() -> u64 {
    std::env::var("LOCALRSI_PRETRAIN_BASE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &u64| (1..=100_000).contains(v))
        .unwrap_or(12)
}

pub async fn pretrain(app: &App, args: &DiscoverArgs) -> anyhow::Result<Exit> {
    let (template, template_hash) = validated("pretrain-research")?;
    let eta = template
        .pointer("/action_lane/eta")
        .and_then(Value::as_u64)
        .unwrap_or(3)
        .max(2);
    let rungs: Vec<Value> = template
        .pointer("/action_lane/rungs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if rungs.is_empty() {
        return Err(refuse(Exit::Usage, "the template has no rungs"));
    }
    let alpha = args.fdr;
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(refuse(Exit::Usage, "--fdr must be between 0 and 1"));
    }
    let backend = std::env::var("LOCALRSI_PRETRAIN_BACKEND").unwrap_or_else(|_| "auto".to_owned());
    let docs = match &args.source {
        Some(dir) => directory(Path::new(dir))?,
        None => synthetic(app.seed, 160),
    };
    let corpus_name = args
        .source
        .clone()
        .unwrap_or_else(|| "synthetic".to_owned());
    let parts = split(docs, app.seed)?;
    let (fit_lock, inner_lock, sealed_lock) = (
        lock("fit", &parts.fit),
        lock("inner_holdout", &parts.inner),
        lock("sealed_vault", &parts.sealed),
    );
    let lock_hash = |value: &Value| value["hash"].as_str().unwrap_or("").to_owned();
    let dataset_hash = ContentHash::of_parts(
        "localrsi.pretrain.dataset.v1",
        &[
            lock_hash(&fit_lock).as_bytes(),
            lock_hash(&inner_lock).as_bytes(),
            lock_hash(&sealed_lock).as_bytes(),
        ],
    );
    let split_hash = ContentHash::of_parts(
        "localrsi.pretrain.split.v1",
        &[&app.seed.to_le_bytes(), &dataset_hash.0],
    );
    let population = args.trajectories.max(eta as u32) as usize;
    let run_id = RunId::derive(&[
        b"pretrain-research",
        &template_hash.0,
        &dataset_hash.0,
        &app.seed.to_le_bytes(),
        &(population as u64).to_le_bytes(),
    ]);
    let run_dir = app.run_dir(run_id);
    std::fs::create_dir_all(&run_dir)?;
    let package = workers_dir().join("pretrain-runner");
    let code = code_hash(&package)?;
    let (hardware, plan) = crate::probe::detect().await?;
    app.note(format!(
        "run {run_id}: pretrain-research, {population} recipes, {} rungs (eta {eta}); vault \
         isolation: physical ({} Fit, {} inner holdout, {} Sealed documents)",
        rungs.len(),
        parts.fit.len(),
        parts.inner.len(),
        parts.sealed.len()
    ));

    let mut worker = Worker::start(app.seed, plan.training_budget_bytes.max(1 << 30)).await?;
    let discovery: [(u8, &[Doc]); 2] = [(FIT, &parts.fit), (INNER, &parts.inner)];
    let mut random = SplitMix(app.seed);
    let mut alive: Vec<Trial> = (0..population)
        .map(|index| Trial {
            index,
            genome: genome(&mut random),
            receipt: Value::Null,
        })
        .collect();
    let mut raw_trials = Vec::new();
    let mut ladder = Vec::new();
    let mut base_last = Value::Null;
    for (rung, spec) in rungs.iter().enumerate() {
        if app.cancel.is_cancelled() {
            worker.shutdown().await;
            return Err(refuse(Exit::Failure, "cancelled"));
        }
        let max_steps = base_steps() * eta.pow(rung as u32);
        let step_seconds_max = spec
            .get("step_seconds_max")
            .and_then(Value::as_f64)
            .unwrap_or(10.0);
        let budget =
            json!({"max_steps": max_steps, "rung": rung, "step_seconds_max": step_seconds_max});
        let request = |genome: &Value, reference: Option<f64>| {
            let mut request = json!({
                "op": "train_rung",
                "genome": genome,
                "budget": budget,
                "seed": app.seed,
                "backend": backend,
                "fit_lock": fit_lock,
                "inner_lock": inner_lock,
            });
            if let Some(reference) = reference {
                request["reference_bpb"] = json!(reference);
            }
            request
        };
        let base = worker.call(&request(&baseline(), None), &discovery).await?;
        let reference = bpb(&base).ok_or_else(|| {
            refuse(
                Exit::Failure,
                format!(
                    "the baseline recipe did not train: {}",
                    base.pointer("/assessment").cloned().unwrap_or(Value::Null)
                ),
            )
        })?;
        for trial in &mut alive {
            trial.receipt = worker
                .call(&request(&trial.genome, Some(reference)), &discovery)
                .await?;
            raw_trials.push(json!({
                "rung": rung,
                "candidate": trial.index,
                "exact": exact(&trial.receipt)?,
                "steps": steps(&trial.receipt),
                "inner_bpb": bpb(&trial.receipt),
                "verdict": trial.receipt.pointer("/assessment/verdict"),
                "reward": trial.receipt.get("reward"),
            }));
        }
        alive.sort_by(|a, b| {
            let key = |t: &Trial| bpb(&t.receipt).unwrap_or(f64::INFINITY);
            key(a).total_cmp(&key(b)).then(a.index.cmp(&b.index))
        });
        let best = alive.first().and_then(|t| bpb(&t.receipt));
        app.note(format!(
            "rung {rung}: {} recipes x {max_steps} steps; best inner BPB {} vs baseline {reference:.4}",
            alive.len(),
            best.map_or_else(|| "n/a".to_owned(), |b| format!("{b:.4}"))
        ));
        ladder.push(json!({
            "rung": rung,
            "max_steps": max_steps,
            "recipes": alive.len(),
            "baseline_inner_bpb": reference,
            "best_inner_bpb": best,
        }));
        base_last = base;
        if rung + 1 < rungs.len() {
            let keep = alive.len().div_ceil(eta as usize).max(1);
            alive.truncate(keep);
        }
    }
    let reference = bpb(&base_last).unwrap_or(f64::INFINITY);
    // Discovery screen, from inner-holdout results only: accepted and better than the baseline.
    let mut finalists: Vec<&Trial> = alive
        .iter()
        .filter(|t| {
            t.receipt
                .pointer("/assessment/verdict")
                .and_then(Value::as_str)
                == Some("accepted")
                && bpb(&t.receipt).is_some_and(|b| b < reference)
        })
        .collect();
    finalists.truncate(4);
    let frozen: Vec<Value> = finalists
        .iter()
        .map(|t| Ok(json!({"exact": exact(&t.receipt)?, "steps": steps(&t.receipt)})))
        .collect::<anyhow::Result<_>>()?;
    let canonical = serde_json::to_vec(&frozen)?;
    let freeze_hex = hex(&hash_parts("localrsi.pretrain.freeze.v1", &[&canonical]));
    let freeze_hash = ContentHash(hash_parts("localrsi.pretrain.freeze.v1", &[&canonical]));
    let mut tests: Vec<HypothesisId> = (0..population)
        .map(|i| HypothesisId::derive(&[&run_id.0, &(i as u64).to_le_bytes()]))
        .collect();
    tests.sort();
    let m_run = population as u64;

    // The Vault Gate: charge first, durably, then open the Sealed partition once.
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    let charge = stores
        .vault_ledger
        .charge(&VaultClaim {
            freeze_hash,
            run_id,
            vault_fingerprint: ContentHash::of_parts(
                "localrsi.pretrain.vault.v1",
                &[lock_hash(&sealed_lock).as_bytes()],
            ),
            lineage: ContentHash::of_parts(
                "localrsi.pretrain.lineage.v1",
                &[corpus_name.as_bytes()],
            ),
            time_range: None,
            m_run,
            finalists: frozen.len() as u64,
            tests,
        })
        .await?;
    let look = charge.uses_prior + 1;
    let alpha_look = alpha / 2f64.powi(look as i32);
    let m_total = charge.m_run + charge.m_prior;
    let denominator = if look == 1 { m_total.min(64) } else { m_total };
    let mut sealed = Value::Null;
    let mut certified = Vec::new();
    if !finalists.is_empty() {
        let request = json!({
            "op": "evaluate_sealed",
            "finalists": finalists
                .iter()
                .map(|t| json!({"genome": t.genome, "steps": steps(&t.receipt)}))
                .collect::<Vec<_>>(),
            "baseline": {"genome": baseline(), "steps": steps(&base_last)},
            "freeze_hash": freeze_hex,
            "sealed_lock": sealed_lock,
            "seed": app.seed,
            "replicates": 10_000,
            "chunk_bytes": 1024,
            "backend": backend,
        });
        sealed = worker
            .call(&request, &[(FIT, &parts.fit), (SEALED, &parts.sealed)])
            .await?;
        let base_sealed = sealed
            .pointer("/baseline/sealed/bpb")
            .and_then(Value::as_f64)
            .unwrap_or(f64::INFINITY);
        let rows = sealed
            .get("finalists")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        // A wrong direction is p = 1 before the correction (MT-09).
        let p_values: Vec<f64> = rows
            .iter()
            .map(|row| {
                let better = row
                    .pointer("/sealed/bpb")
                    .and_then(Value::as_f64)
                    .is_some_and(|b| b < base_sealed);
                let p = row.get("p_value").and_then(Value::as_f64).unwrap_or(1.0);
                if better && p.is_finite() {
                    p.clamp(0.0, 1.0)
                } else {
                    1.0
                }
            })
            .collect();
        for (row, keep) in rows.iter().zip(bh(&p_values, alpha_look, denominator)) {
            if keep {
                certified.push(row.clone());
            }
        }
    }
    let libraries = worker.libraries.clone();
    worker.shutdown().await;
    let best = alive.first();
    let mut receipt = json!({
        "schema_version": 1,
        "kind": "pretrain_research",
        "run_id": run_id,
        "template": "pretrain-research",
        "template_version": template.get("version"),
        "template_hash": template_hash,
        "seed": app.seed.to_string(),
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "corpus": corpus_name,
        "corpus_lock": {"fit": fit_lock, "inner_holdout": inner_lock, "sealed_vault": sealed_lock},
        "code_hash": code,
        "isolation_level": "physical",
        "backend": backend,
        "worker_libraries": libraries,
        "hardware": hardware,
        "population": population,
        "eta": eta,
        "rungs": ladder,
        "baseline_inner_bpb": reference,
        "best": best.map(|t| json!({
            "candidate": t.index,
            "genome": t.genome,
            "exact": exact(&t.receipt).ok(),
            "steps": steps(&t.receipt),
            "inner_bpb": bpb(&t.receipt),
            "verdict": t.receipt.pointer("/assessment/verdict"),
        })),
        "freeze_hash": freeze_hex,
        "finalists": frozen,
        "vault": {
            "m_run": charge.m_run,
            "m_prior": charge.m_prior,
            "look": look,
            "alpha": alpha,
            "alpha_look": alpha_look,
            "denominator": denominator,
            "ledger_new": charge.ledger_new,
        },
        "sealed": sealed,
        "certified": certified.len(),
        "gate": if certified.is_empty() { "baseline_kept" } else { "passed" },
        "raw_trials": raw_trials,
        "llm_tokens": 0,
    });
    let hash = ContentHash::of_json("localrsi.receipt.v1", &receipt)?;
    receipt["receipt_hash"] = json!(hash);
    write_atomic(
        &run_dir.join("receipt.json"),
        &serde_json::to_vec_pretty(&receipt)?,
    )?;
    let report = report(&receipt, run_id);
    write_atomic(&run_dir.join("report.md"), report.as_bytes())?;
    app.emit(&receipt)?;
    app.say(format!(
        "run {run_id}: best inner BPB {} vs baseline {reference:.4}; {} of {} finalists certified \
         on the Sealed Vault (look {look}, alpha {alpha_look:.4}); isolation physical\nreport: {}",
        best.and_then(|t| bpb(&t.receipt))
            .map_or_else(|| "n/a".to_owned(), |b| format!("{b:.4}")),
        certified.len(),
        frozen.len(),
        run_dir.join("report.md").display()
    ));
    Ok(Exit::Success)
}

fn report(receipt: &Value, run_id: RunId) -> String {
    let mut out = format!(
        "# pretrain-research run {run_id}\n\nIsolation level: **physical**. The Sealed Vault \
         documents reached the worker once, for the frozen finalists, after the ledger charge.\n\n\
         | Rung | Steps | Recipes | Baseline inner BPB | Best inner BPB |\n| ---: | ---: | ---: | ---: | ---: |\n"
    );
    for rung in receipt["rungs"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "| {} | {} | {} | {:.4} | {} |\n",
            rung["rung"],
            rung["max_steps"],
            rung["recipes"],
            rung["baseline_inner_bpb"].as_f64().unwrap_or(f64::NAN),
            rung["best_inner_bpb"]
                .as_f64()
                .map_or_else(|| "n/a".to_owned(), |b| format!("{b:.4}"))
        ));
    }
    out.push_str(&format!(
        "\nFinalists frozen: {} (freeze hash `{}`). Vault look {}, alpha {}, BH denominator {}.\n\
         Certified on the Sealed Vault: **{}**. Gate: **{}**.\n\nReceipt hash `{}`.\n",
        receipt["finalists"].as_array().map_or(0, Vec::len),
        receipt["freeze_hash"].as_str().unwrap_or(""),
        receipt["vault"]["look"],
        receipt["vault"]["alpha_look"],
        receipt["vault"]["denominator"],
        receipt["certified"],
        receipt["gate"].as_str().unwrap_or(""),
        receipt["receipt_hash"].as_str().unwrap_or("")
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_deterministic_and_disjoint() {
        let docs = synthetic(7, 200);
        let a = split(docs.clone(), 7).unwrap();
        let b = split(docs, 7).unwrap();
        assert_eq!(lock("fit", &a.fit), lock("fit", &b.fit));
        let total = a.fit.len() + a.inner.len() + a.sealed.len();
        assert_eq!(total, 200);
        let sealed: std::collections::BTreeSet<_> = a.sealed.iter().map(|d| &d.id).collect();
        assert!(
            a.fit
                .iter()
                .chain(&a.inner)
                .all(|d| !sealed.contains(&d.id))
        );
        // Roughly 40% sealed.
        assert!((60..=100).contains(&a.sealed.len()), "{}", a.sealed.len());
    }

    #[test]
    fn bh_rejects_in_order() {
        let keep = bh(&[0.001, 0.04, 0.5], 0.05, 3);
        assert_eq!(keep, vec![true, false, false]);
        assert_eq!(bh(&[0.01, 0.02], 0.05, 2), vec![true, true]);
        assert_eq!(bh(&[0.9], 0.05, 1), vec![false]);
    }

    #[test]
    fn frame_header_layout() {
        let head = header(REQUEST, 9, 3, 17);
        assert_eq!(&head[..4], b"LRSI");
        assert_eq!(head[6], REQUEST);
        assert_eq!(u64::from_le_bytes(head[24..32].try_into().unwrap()), 17);
    }
}
