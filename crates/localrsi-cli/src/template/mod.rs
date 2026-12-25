//! Research templates (`09`): `pretrain-research` and `classical-ml`.
//!
//! `pretrain-research` drives `workers/pretrain-runner` over its version-2 socket protocol
//! (`workers/pretrain-runner/README.md`, `11c`). The core holds every document. It drops
//! duplicate content, fingerprints the corpus, derives the split seed from that fingerprint
//! alone and splits by document hash: 60% Discovery (Fit plus a 15% inner holdout) and a 40%
//! Sealed Vault. The training seed never moves a document across the Vault boundary.
//!
//! Candidates are ranked by inner-holdout bits per byte over ASHA rungs whose wall, step and
//! memory budgets come from the template and are enforced on both sides. Only an `accepted`
//! trial ranks, advances or is frozen. The finalists, the baseline and every setting that can
//! change a p-value are frozen in a version-2 manifest; its hash is charged to
//! `vault-ledger.db`; then a fresh worker, which has never seen a search request, receives the
//! three partitions once for `evaluate_sealed`. Its receipt must answer exactly the frozen
//! experiment, and Benjamini-Hochberg runs at the ledger's `alpha / 2^k`.

mod corpus;
mod receipts;
mod worker;

use std::{collections::BTreeSet, path::Path, process::Stdio, time::Duration};

use localrsi_types::{
    id::{ContentHash, HypothesisId, RunId},
    store::VaultClaim,
};
use serde_json::{Value, json};
use tokio::time::Instant;

use self::{
    corpus::{CorpusLock, Doc, FIT, INNER, SEALED, SplitMix, SplitRecord},
    receipts::{EVAL_PROTOCOL, EVAL_WINDOW, Freeze, FrozenRun, NGRAM, Trial, TrialExpect},
    worker::{TAG_FIT, TAG_INNER, TAG_SEALED, Worker},
};
use crate::{
    app::{App, hex, templates_dir, write_atomic},
    cli::{DiscoverArgs, Exit, RouteArg, SpecializeArgs},
    exit::refuse,
};

// ---------------------------------------------------------------- template registry

const VALIDATE: Duration = Duration::from_secs(120);
const MAX_TEMPLATE_BYTES: usize = 1 << 20;

/// `templates/validate.py --emit NAME`: every template is checked (TPL-01 to TPL-21), then the
/// named one is printed as canonical JSON. The core reads that JSON, not its own YAML parse, so
/// both always agree on what the template says (`11c`, section 3).
async fn validated(name: &str) -> anyhow::Result<(Value, ContentHash)> {
    let dir = std::fs::canonicalize(templates_dir())
        .map_err(|_| refuse(Exit::Usage, "the templates directory cannot be found"))?;
    let mut command = worker::isolated_python(&dir)?;
    command
        .arg(dir.join("validate.py"))
        .arg("--emit")
        .arg(name)
        .arg(&dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = match tokio::time::timeout(VALIDATE, command.output()).await {
        Ok(Ok(output)) => output,
        Ok(Err(_)) => {
            return Err(refuse(
                Exit::Usage,
                "python3 is needed to validate templates",
            ));
        }
        Err(_) => {
            return Err(refuse(Exit::Usage, "templates/validate.py did not finish"));
        }
    };
    if !output.status.success() {
        let errors: String = String::from_utf8_lossy(&output.stderr)
            .trim()
            .chars()
            .take(4096)
            .collect();
        return Err(refuse(
            Exit::Usage,
            format!("template `{name}` is not valid:\n{errors}"),
        ));
    }
    let text = std::str::from_utf8(&output.stdout)
        .ok()
        .map(str::trim_end)
        .filter(|text| !text.is_empty() && text.len() <= MAX_TEMPLATE_BYTES)
        .ok_or_else(|| refuse(Exit::Usage, "templates/validate.py printed no template"))?;
    let template: Value = serde_json::from_str(text)
        .map_err(|_| refuse(Exit::Usage, "templates/validate.py printed no template"))?;
    if template.get("name").and_then(Value::as_str) != Some(name) {
        return Err(refuse(
            Exit::Usage,
            format!("templates/validate.py printed another template than `{name}`"),
        ));
    }
    if template.get("status").and_then(Value::as_str) != Some("executable") {
        return Err(refuse(
            Exit::Usage,
            format!("template `{name}` is not executable in this build"),
        ));
    }
    let hash = ContentHash::of_parts("localrsi.template.v2", &[text.as_bytes()]);
    Ok((template, hash))
}

// ---------------------------------------------------------------- classical-ml

/// The tabular route of `specialize`: the seven-hazard leakage audit, a 60/40 Vault, ml-zoo
/// models, conformal intervals and the paired comparison with the naive baseline.
pub async fn classical_ml(app: &App, args: &DiscoverArgs) -> anyhow::Result<Exit> {
    validated("classical-ml").await?;
    let Some(source) = &args.source else {
        return Err(refuse(Exit::Usage, "classical-ml needs a data file"));
    };
    let Some(target) = &args.target else {
        return Err(refuse(Exit::Usage, "classical-ml needs --target <COLUMN>"));
    };
    let specialize = SpecializeArgs {
        data: std::path::PathBuf::from(source),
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

// ---------------------------------------------------------------- the template's settings

const SYNTHETIC_DOCUMENTS: usize = 160;
/// Longest rung the core accepts, as `limits.wall_seconds_max` of the manifest.
const MAX_WALL_SECONDS: f64 = 1e7;
/// The worker's hard wall ceiling plus this share is when the core gives up on a request.
const SLACK: f64 = 1.10;
/// The overlap audit, the inner-holdout evaluation and the frames around a training run.
const OVERHEAD: Duration = Duration::from_secs(120);
const CONTROL: Duration = Duration::from_secs(60);
/// What `receipts.fields` may hold as null: the trial fields when no recipe was accepted.
const IDENTITY: [&str; 11] = [
    "run_id",
    "template",
    "template_version",
    "seed",
    "dataset_hash",
    "split_hash",
    "corpus_lock",
    "code_hash",
    "isolation_level",
    "backend",
    "hardware",
];

/// One rung of `action_lane.rungs`, as the local budget (`pretrain-research.yaml:56-58`).
struct Rung {
    wall_seconds: f64,
    step_seconds_max: f64,
}

fn ladder(template: &Value) -> anyhow::Result<(u64, Vec<Rung>)> {
    let eta = template
        .pointer("/action_lane/eta")
        .and_then(Value::as_u64)
        .filter(|eta| (2..=16).contains(eta))
        .ok_or_else(|| {
            refuse(
                Exit::Usage,
                "action_lane.eta must be an integer from 2 to 16",
            )
        })?;
    let rungs = template
        .pointer("/action_lane/rungs")
        .and_then(Value::as_array)
        .filter(|rungs| (1..=8).contains(&rungs.len()))
        .ok_or_else(|| refuse(Exit::Usage, "action_lane.rungs must list 1 to 8 rungs"))?;
    let mut out = Vec::with_capacity(rungs.len());
    for (index, rung) in rungs.iter().enumerate() {
        let number = |key: &str| {
            rung.get(key)
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value > 0.0 && *value <= MAX_WALL_SECONDS)
        };
        let (Some(wall_seconds), Some(step_seconds_max)) =
            (number("wall_seconds"), number("step_seconds_max"))
        else {
            return Err(refuse(
                Exit::Usage,
                format!("rung {index} needs a positive wall_seconds and step_seconds_max"),
            ));
        };
        if rung.get("rung").and_then(Value::as_u64) != Some(index as u64) {
            return Err(refuse(Exit::Usage, format!("rung {index} is out of order")));
        }
        out.push(Rung {
            wall_seconds,
            step_seconds_max,
        });
    }
    Ok((eta, out))
}

fn base_steps() -> u64 {
    std::env::var("LOCALRSI_PRETRAIN_BASE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &u64| (1..=100_000).contains(v))
        .unwrap_or(12)
}

fn deadline(wall_seconds: f64, extra: Duration) -> Instant {
    let budget = Duration::try_from_secs_f64(wall_seconds.min(MAX_WALL_SECONDS) * SLACK)
        .unwrap_or(Duration::from_secs(1));
    Instant::now() + budget + extra
}

/// The template's receipt fields are all present, and the run's identity is never null.
fn check_receipt(receipt: &Value, template: &Value) -> anyhow::Result<()> {
    // The template states the receipt version it describes; the runner writes exactly that one.
    let version = template.pointer("/receipts/schema_version");
    if version.is_none() || version != receipt.get("schema_version") {
        return Err(refuse(
            Exit::Failure,
            "the run receipt is not the version the template describes",
        ));
    }
    let fields = template
        .pointer("/receipts/fields")
        .and_then(Value::as_array)
        .ok_or_else(|| refuse(Exit::Usage, "the template lists no receipt fields"))?;
    for field in fields {
        let name = field.as_str().unwrap_or_default();
        let value = receipt.get(name);
        if value.is_none() || (IDENTITY.contains(&name) && value.is_some_and(Value::is_null)) {
            return Err(refuse(
                Exit::Failure,
                format!("the run receipt lacks the template field `{name}`"),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- the search

fn choose<T: Copy + Default>(random: &mut SplitMix, items: &[T]) -> T {
    random.pick(items).copied().unwrap_or_default()
}

/// Up to 32 curriculum keys from the Fit domains; with more, the rest share `default`.
fn curriculum_domains(fit: &[Doc]) -> Vec<String> {
    let all: BTreeSet<&str> = fit.iter().map(|doc| doc.domain.as_str()).collect();
    let mut domains: Vec<String> = all.into_iter().map(str::to_owned).collect();
    if domains.len() > 32 {
        domains.truncate(31);
        if !domains.iter().any(|domain| domain == "default") {
            domains.push("default".to_owned());
        }
    }
    domains
}

/// A genome inside the ranges of `templates/pretrain-research.yaml`, small enough for a proxy
/// run, whose curriculum names the domains the Fit partition actually has.
fn genome(random: &mut SplitMix, domains: &[String]) -> Value {
    let lr = 10f64.powf(-3.0 + 1.5 * random.unit());
    let mut curriculum = serde_json::Map::new();
    for domain in domains {
        curriculum.insert(domain.clone(), json!(choose(random, &[0.5f64, 1.0, 2.0])));
    }
    json!({
        "arch": {
            "n_layer": choose(random, &[1u32, 2]),
            "d_model": choose(random, &[32u32, 48, 64]),
            "n_head": 4,
            "n_kv_head": choose(random, &[1u32, 2, 4]),
            "seq_len": choose(random, &[32u32, 64]),
            "mlp_ratio": choose(random, &[2.0f64, 4.0]),
            "activation": choose(random, &["gelu", "relu2", "silu", "swiglu"]),
        },
        "optim": {
            "name": choose(random, &["adamw", "muon"]),
            "lr": (lr * 1e6).round() / 1e6,
        },
        "schedule": {
            "name": choose(random, &["cosine", "wsd", "linear", "constant"]),
            "warmup_frac": choose(random, &[0.0f64, 0.05, 0.1]),
        },
        "data": {
            "batch_size": choose(random, &[8u32, 16]),
            "curriculum": curriculum,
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

struct Candidate {
    index: usize,
    genome: Value,
    trial: Option<Trial>,
}

impl Candidate {
    fn bpb(&self) -> Option<f64> {
        self.trial.as_ref().and_then(|trial| trial.bpb)
    }
}

/// The template's per-trial receipt fields.
fn trial_fields(rung: usize, candidate: Option<usize>, trial: &Trial) -> Value {
    json!({
        "rung": rung,
        "candidate": candidate,
        "genome_hash": trial.exact,
        "steps": trial.pinned_steps,
        "schedule_steps": trial.schedule_steps,
        "tokens_seen": trial.train.tokens_seen,
        "wall_seconds": trial.train.wall_seconds,
        "max_step_seconds": trial.train.step_seconds_max,
        "peak_memory_bytes": trial.train.peak_memory_bytes,
        "inner_bpb": trial.bpb,
        "verdict": trial.verdict,
        "reward": trial.reward,
        "status": trial.train.status,
    })
}

/// The search worker with everything every `train_rung` request repeats.
struct Search<'a> {
    worker: Worker,
    seed: u64,
    backend: &'a str,
    code_hash: &'a str,
    fit_lock: &'a CorpusLock,
    inner_lock: &'a CorpusLock,
    docs: [(u8, &'a [Doc]); 2],
    memory: u64,
}

impl Search<'_> {
    async fn train(
        &mut self,
        genome: &Value,
        rung: usize,
        spec: &Rung,
        max_steps: u64,
        reference: Option<f64>,
    ) -> anyhow::Result<Trial> {
        let mut request = json!({
            "op": "train_rung",
            "genome": genome,
            "budget": {
                "rung": rung,
                "max_steps": max_steps,
                "wall_seconds": spec.wall_seconds,
                "step_seconds_max": spec.step_seconds_max,
                "memory_bytes_max": self.memory,
            },
            "seed": self.seed,
            "backend": self.backend,
            "fit_lock": self.fit_lock,
            "inner_lock": self.inner_lock,
            "eval_window": EVAL_WINDOW,
            "ngram_bytes": NGRAM,
            "max_contaminated_fraction": 0,
        });
        if let Some(reference) = reference {
            request["reference_bpb"] = json!(reference);
        }
        let raw = self
            .worker
            .call(&request, &self.docs, deadline(spec.wall_seconds, OVERHEAD))
            .await?;
        receipts::trial(
            raw,
            &TrialExpect {
                rung: rung as u64,
                seed: self.seed,
                backend: self.backend,
                code_hash: self.code_hash,
                genome,
                fit: self.fit_lock,
                inner: self.inner_lock,
                max_steps,
                wall_seconds: spec.wall_seconds,
                step_seconds_max: spec.step_seconds_max,
                memory_bytes_max: self.memory,
            },
        )
    }
}

/// `preflight` resolves `auto` to the backend that will run, which is what the receipts and the
/// freeze name (`11c`: "auto" was frozen).
async fn resolve_backend(
    worker: &mut Worker,
    requested: &str,
    memory: u64,
) -> anyhow::Result<String> {
    let request = json!({
        "op": "preflight",
        "genome": baseline(),
        "budget": {"max_steps": 1, "memory_bytes_max": memory},
        "backend": requested,
    });
    let reply = worker.call(&request, &[], Instant::now() + CONTROL).await?;
    let backend = reply
        .get("backend")
        .and_then(Value::as_str)
        .filter(|name| ["python", "numpy", "mlx", "torch"].contains(name))
        .ok_or_else(|| refuse(Exit::Failure, "the pretrain runner resolved no backend"))?;
    if reply.get("ok") != Some(&Value::Bool(true)) {
        return Err(refuse(
            Exit::Preflight,
            "the baseline recipe does not fit the memory budget",
        ));
    }
    Ok(backend.to_owned())
}

/// Fit against the inner holdout under PE-02's certified policy, before any training.
async fn audit(
    worker: &mut Worker,
    fit_lock: &CorpusLock,
    inner_lock: &CorpusLock,
    docs: &[(u8, &[Doc])],
) -> anyhow::Result<()> {
    let request = json!({
        "op": "audit_corpus",
        "fit_lock": fit_lock,
        "inner_lock": inner_lock,
        "ngram_bytes": NGRAM,
        "max_contaminated_fraction": 0,
    });
    let reply = worker
        .call(&request, docs, Instant::now() + OVERHEAD + OVERHEAD)
        .await?;
    let passed = reply.get("receipt").and_then(Value::as_str) == Some("pretrain_audit")
        && reply.get("passed") == Some(&Value::Bool(true))
        && reply.pointer("/policy/certified") == Some(&Value::Bool(true));
    if !passed {
        return Err(refuse(
            Exit::AuditBlocked,
            "the Fit and inner holdout partitions share content (PE-02)",
        ));
    }
    Ok(())
}

fn backend_version(libraries: &[String], backend: &str) -> Option<String> {
    let library = if backend == "python" {
        "python"
    } else {
        backend
    };
    libraries
        .iter()
        .find(|entry| {
            entry
                .split_once('=')
                .is_some_and(|(name, _)| name == library)
        })
        .cloned()
}

// ---------------------------------------------------------------- the run

/// Training memory ceiling and effective backend request for `pretrain-research`.
///
/// When the hardware plan allocates a GPU training budget (`plan.training_budget_bytes > 0`), it
/// is used verbatim and never raised (`11e`: 512 MiB must not become 1 GiB). On CPU-only hosts
/// where `plan.training_budget_bytes == 0`, the pure-Python / NumPy CPU runners may still run
/// within a conservative quarter-of-RAM ceiling (capped at 2 GiB), while explicit GPU backends
/// (`mlx`, `torch`) are refused.
fn pretrain_budget(
    hardware: &localrsi_types::hardware::HardwareProfile,
    plan: &localrsi_types::hardware::TierPlan,
    requested: &str,
) -> anyhow::Result<(u64, String)> {
    if plan.training_budget_bytes > 0 {
        return Ok((plan.training_budget_bytes, requested.to_owned()));
    }
    if matches!(requested, "mlx" | "torch") {
        return Err(refuse(
            Exit::Preflight,
            "the hardware plan leaves no memory for training",
        ));
    }
    let cpu_budget = (hardware.ram_bytes / 4).min(2 << 30);
    if cpu_budget < (64 << 20) {
        return Err(refuse(
            Exit::Preflight,
            "the hardware plan leaves no memory for training",
        ));
    }
    let effective = if requested == "auto" {
        "python".to_owned()
    } else {
        requested.to_owned()
    };
    Ok((cpu_budget, effective))
}

pub async fn pretrain(app: &App, args: &DiscoverArgs) -> anyhow::Result<Exit> {
    let (template, template_hash) = validated("pretrain-research").await?;
    let (eta, rungs) = ladder(&template)?;
    let alpha = args.fdr;
    // Bound into the freeze and applied as frozen: never silently replaced by BH (`11e`).
    let alpha_frozen = receipts::alpha_text(alpha)?;
    let correction = crate::discover::correction(args);
    let requested =
        std::env::var("LOCALRSI_PRETRAIN_BACKEND").unwrap_or_else(|_| "auto".to_owned());
    let base = base_steps();
    let max_finalists = (args.max_finalists as usize).clamp(1, receipts::MAX_FINALISTS);

    // Load, drop duplicate content, fingerprint, split by the corpus's own seed, lock, pin.
    let (loaded, corpus_source) = match &args.source {
        Some(dir) => (corpus::directory(Path::new(dir))?, "directory"),
        None => (corpus::synthetic(SYNTHETIC_DOCUMENTS), "synthetic"),
    };
    let loaded_count = loaded.len();
    let (docs, duplicates) = corpus::dedupe(loaded)?;
    let dataset = corpus::fingerprint(&docs);
    let split_seed = corpus::split_seed(&dataset);
    let parts = corpus::split(docs, split_seed)?;
    let fit_lock = corpus::lock(FIT, &parts.fit);
    let inner_lock = corpus::lock(INNER, &parts.inner);
    let sealed_lock = corpus::lock(SEALED, &parts.sealed);
    let record = SplitRecord {
        schema_version: 1,
        dataset_fingerprint: hex(&dataset),
        split_seed,
        fit: fit_lock.hash.clone(),
        inner_holdout: inner_lock.hash.clone(),
        sealed_vault: sealed_lock.hash.clone(),
    };
    let split_new = corpus::pin_split(&app.project.join("pretrain-splits"), &record)?;
    let split_hash = ContentHash::of_json("localrsi.pretrain.split.v2", &record)?;
    let total_bytes = fit_lock.bytes + inner_lock.bytes + sealed_lock.bytes;

    let (hardware, plan) = crate::probe::detect().await?;
    // The plan's training budget, never raised (`11e`: 512 MiB became 1 GiB). On CPU-only hosts
    // (`training_budget_bytes == 0`), CPU backends (`python`/`numpy`) get a bounded RAM ceiling.
    let (memory, effective_requested) = pretrain_budget(&hardware, &plan, &requested)?;
    if total_bytes > memory / 4 {
        return Err(refuse(
            Exit::Preflight,
            "the corpus is larger than a quarter of the training memory budget",
        ));
    }
    let package = worker::package()?;
    let code_hash = worker::code_hash(&package)?;

    let discovery: [(u8, &[Doc]); 2] = [(TAG_FIT, &parts.fit), (TAG_INNER, &parts.inner)];
    let mut search_worker = Worker::start(app.seed, memory).await?;
    let backend = resolve_backend(&mut search_worker, &effective_requested, memory).await?;
    audit(&mut search_worker, &fit_lock, &inner_lock, &discovery).await?;
    let worker_version = search_worker.version.clone();
    let population = args.trajectories.max(eta as u32) as usize;
    let rung_bytes: Vec<u8> = rungs
        .iter()
        .flat_map(|rung| {
            [
                rung.wall_seconds.to_le_bytes(),
                rung.step_seconds_max.to_le_bytes(),
            ]
            .concat()
        })
        .collect();
    // Everything that changes a number of the run is part of its identity.
    let run_id = RunId::derive(&[
        b"pretrain-research.v2",
        &template_hash.0,
        &dataset,
        &split_seed.to_le_bytes(),
        &app.seed.to_le_bytes(),
        &(population as u64).to_le_bytes(),
        backend.as_bytes(),
        code_hash.as_bytes(),
        worker_version.as_bytes(),
        env!("CARGO_PKG_VERSION").as_bytes(),
        &base.to_le_bytes(),
        &eta.to_le_bytes(),
        &rung_bytes,
        &memory.to_le_bytes(),
        &EVAL_WINDOW.to_le_bytes(),
        &alpha.to_le_bytes(),
        receipts::correction_name(correction).as_bytes(),
        &(max_finalists as u64).to_le_bytes(),
    ]);
    let run_dir = app.run_dir(run_id);
    app.private_dir(&run_dir)?;
    app.note(format!(
        "run {run_id}: pretrain-research, {population} recipes, {} rungs (eta {eta}), backend \
         {backend}; vault isolation: physical ({} Fit, {} inner holdout, {} Sealed documents; \
         {duplicates} duplicate documents dropped; split {})",
        rungs.len(),
        parts.fit.len(),
        parts.inner.len(),
        parts.sealed.len(),
        if split_new {
            "pinned"
        } else {
            "matches its pin"
        },
    ));

    let mut search = Search {
        worker: search_worker,
        seed: app.seed,
        backend: &backend,
        code_hash: &code_hash,
        fit_lock: &fit_lock,
        inner_lock: &inner_lock,
        docs: discovery,
        memory,
    };
    let domains = curriculum_domains(&parts.fit);
    let mut random = SplitMix(app.seed);
    let mut alive: Vec<Candidate> = (0..population)
        .map(|index| Candidate {
            index,
            genome: genome(&mut random, &domains),
            trial: None,
        })
        .collect();
    let baseline_genome = baseline();
    let mut raw_trials = Vec::new();
    let mut steps_ladder = Vec::new();
    let mut base_last: Option<Trial> = None;
    let mut libraries = Vec::new();
    for (rung, spec) in rungs.iter().enumerate() {
        let max_steps = u32::try_from(rung)
            .ok()
            .and_then(|power| eta.checked_pow(power))
            .and_then(|factor| base.checked_mul(factor))
            .ok_or_else(|| refuse(Exit::Usage, "the rung step budget overflows"))?;
        if app.cancel.is_cancelled() {
            return Err(refuse(Exit::Failure, "cancelled"));
        }
        let base_trial = search
            .train(&baseline_genome, rung, spec, max_steps, None)
            .await?;
        raw_trials.push(trial_fields(rung, None, &base_trial));
        let Some(reference) = base_trial.bpb.filter(|_| base_trial.accepted()) else {
            return Err(refuse(
                Exit::Failure,
                format!(
                    "the baseline recipe was not accepted at rung {rung} ({}, {})",
                    base_trial.verdict, base_trial.train.status
                ),
            ));
        };
        libraries.clone_from(&base_trial.libraries);
        for candidate in &mut alive {
            if app.cancel.is_cancelled() {
                return Err(refuse(Exit::Failure, "cancelled"));
            }
            let trial = search
                .train(&candidate.genome, rung, spec, max_steps, Some(reference))
                .await?;
            raw_trials.push(trial_fields(rung, Some(candidate.index), &trial));
            candidate.trial = Some(trial);
        }
        let tried = alive.len();
        // A trial that is not accepted never ranks or advances (`11c`, High).
        alive.retain(|candidate| candidate.bpb().is_some());
        alive.sort_by(|a, b| {
            let key = |c: &Candidate| c.bpb().unwrap_or(f64::MAX);
            key(a).total_cmp(&key(b)).then(a.index.cmp(&b.index))
        });
        let best = alive.first().and_then(Candidate::bpb);
        app.note(format!(
            "rung {rung}: {tried} recipes x {max_steps} steps, {} accepted; best inner BPB {} vs \
             baseline {reference:.4}",
            alive.len(),
            best.map_or_else(|| "n/a".to_owned(), |b| format!("{b:.4}"))
        ));
        steps_ladder.push(json!({
            "rung": rung,
            "max_steps": max_steps,
            "wall_seconds": spec.wall_seconds,
            "step_seconds_max": spec.step_seconds_max,
            "recipes": tried,
            "accepted": alive.len(),
            "baseline_inner_bpb": reference,
            "best_inner_bpb": best,
        }));
        base_last = Some(base_trial);
        if rung + 1 < rungs.len() {
            alive.truncate(tried.div_ceil(eta as usize).max(1));
        }
        if alive.is_empty() {
            break;
        }
    }
    search.worker.shutdown().await;
    let base_last = base_last.ok_or_else(|| refuse(Exit::Failure, "no rung ran"))?;
    let reference = base_last
        .bpb
        .ok_or_else(|| refuse(Exit::Failure, "the baseline recipe has no inner BPB"))?;
    let frozen_baseline = base_last
        .freeze
        .clone()
        .ok_or_else(|| refuse(Exit::Failure, "the baseline recipe has no freeze entry"))?;

    // Discovery screen, from inner-holdout results only: accepted, better than the baseline,
    // one entry per recipe, in rank order.
    let mut seen = BTreeSet::new();
    let mut finalists: Vec<(&Candidate, FrozenRun)> = Vec::new();
    for candidate in &alive {
        let Some(trial) = &candidate.trial else {
            continue;
        };
        let (Some(bpb), Some(entry)) = (trial.bpb, &trial.freeze) else {
            continue;
        };
        if bpb < reference && finalists.len() < max_finalists && seen.insert(entry.exact.clone()) {
            finalists.push((candidate, entry.clone()));
        }
    }
    let frozen: Vec<FrozenRun> = finalists.iter().map(|(_, run)| run.clone()).collect();
    let last_wall = rungs.last().map_or(1.0, |rung| rung.wall_seconds);
    // The replay keeps the step ceiling of the rung the finalists were ranked on (`11d`).
    let last_step = rungs.last().map_or(1.0, |rung| rung.step_seconds_max);
    let step_milliseconds_max = (last_step * 1000.0).ceil() as u64;
    let manifest = if frozen.is_empty() {
        None
    } else {
        Some(receipts::manifest(&Freeze {
            seed: app.seed,
            backend: &backend,
            baseline: &frozen_baseline,
            finalists: &frozen,
            fit: &fit_lock,
            inner: &inner_lock,
            sealed: &sealed_lock,
            memory_bytes_max: memory,
            wall_seconds_max: Some(last_wall.ceil() as u64),
            step_milliseconds_max,
            correction,
            alpha: &alpha_frozen,
        })?)
    };
    let freeze_bytes = match &manifest {
        Some(manifest) => receipts::freeze_hash(manifest)?,
        None => corpus::hash_parts("localrsi.pretrain.freeze.v2.none", &[&run_id.0]),
    };
    let freeze_hex = receipts::freeze_hex(&freeze_bytes);
    let mut tests: Vec<HypothesisId> = (0..population)
        .map(|i| HypothesisId::derive(&[&run_id.0, &(i as u64).to_le_bytes()]))
        .collect();
    tests.sort();

    // The Vault Gate: charge first, durably, then open the Sealed partition once, in a worker
    // that has never served a search request.
    let stores = localrsi_swarm::open_sqlite(&app.project, run_id, app.clock.clone()).await?;
    // The corpus, not the path it was read from: a copy elsewhere is the same Vault. The first
    // version charged under the name of the corpus, and those charges count too (`11`, H-2).
    let lineage = ContentHash::of_parts("localrsi.pretrain.lineage.v2", &[&dataset]);
    let former_name = args.source.as_deref().unwrap_or("synthetic");
    let former = ContentHash::of_parts("localrsi.pretrain.lineage.v1", &[former_name.as_bytes()]);
    stores.inherit_lineages(lineage, &[former]).await?;
    let charge = stores
        .vault_ledger
        .charge(&VaultClaim {
            freeze_hash: ContentHash(freeze_bytes),
            run_id,
            vault_fingerprint: ContentHash::of_parts(
                "localrsi.pretrain.vault.v2",
                &[sealed_lock.hash.as_bytes()],
            ),
            lineage,
            time_range: None,
            m_run: population as u64,
            finalists: frozen.len() as u64,
            tests,
        })
        .await?;
    let look = charge.uses_prior + 1;
    let alpha_look = alpha / 2f64.powi(i32::try_from(look).unwrap_or(i32::MAX));
    let m_total = charge.m_run + charge.m_prior;
    let denominator = if look == 1 { m_total.min(64) } else { m_total };
    let mut sealed_summary = Value::Null;
    let mut certified = 0usize;
    if let Some(manifest) = &manifest {
        let mut gate = Worker::start(app.seed, memory).await?;
        let request = json!({
            "op": "evaluate_sealed",
            "manifest": manifest,
            "freeze_hash": freeze_hex,
            "finalists": finalists
                .iter()
                .map(|(candidate, _)| json!({"genome": candidate.genome}))
                .collect::<Vec<_>>(),
            "baseline": {"genome": baseline_genome},
        });
        let all: [(u8, &[Doc]); 3] = [
            (TAG_FIT, &parts.fit),
            (TAG_INNER, &parts.inner),
            (TAG_SEALED, &parts.sealed),
        ];
        let runs = frozen.len() as f64 + 1.0;
        let raw = gate
            .call(&request, &all, deadline(runs * last_wall, OVERHEAD * 2))
            .await?;
        gate.shutdown().await;
        let sealed_hash = raw.get("receipt_hash").cloned().unwrap_or(Value::Null);
        // P5-C2a-fix3 #10: the core replays every sign-flip test of the receipt, which is CPU
        // work, so it runs off the async workers.
        let clusters = corpus::source_clusters(&parts.sealed);
        let held = (
            manifest.clone(),
            freeze_hex.clone(),
            frozen_baseline.clone(),
            frozen.clone(),
            code_hash.clone(),
        );
        let result = tokio::task::spawn_blocking(move || {
            let (manifest, freeze_hex, baseline, frozen, code_hash) = held;
            receipts::sealed(
                raw,
                &manifest,
                &freeze_hex,
                &baseline,
                &frozen,
                &code_hash,
                clusters,
            )
        })
        .await??;
        let p_values: Vec<f64> = result.rows.iter().map(|row| row.p_test).collect();
        let keep = receipts::certify(&p_values, alpha_look, denominator, correction)?;
        certified = keep.iter().filter(|kept| **kept).count();
        sealed_summary = json!({
            "receipt_hash": sealed_hash,
            "baseline_bpb": result.baseline_bpb,
            "source_clusters": result.source_clusters,
            "finalists": result
                .rows
                .iter()
                .zip(&keep)
                .map(|(row, kept)| json!({
                    "exact": row.exact,
                    "bpb": row.bpb,
                    "p_value": row.p_value,
                    "p_test": row.p_test,
                    "certifiable": row.certifiable,
                    "certified": kept,
                }))
                .collect::<Vec<_>>(),
        });
    }

    let best = alive.first().and_then(|candidate| {
        let trial = candidate.trial.as_ref()?;
        Some((candidate, trial))
    });
    let field = |pick: &dyn Fn(&Trial) -> Value| best.map_or(Value::Null, |(_, trial)| pick(trial));
    let mut receipt = json!({
        "schema_version": 2,
        "kind": "pretrain_research",
        "run_id": run_id,
        "template": "pretrain-research",
        "template_version": template.get("version"),
        "template_hash": template_hash,
        "localrsi_version": env!("CARGO_PKG_VERSION"),
        "seed": app.seed.to_string(),
        "dataset_hash": hex(&dataset),
        "split_seed": split_seed.to_string(),
        "split_hash": split_hash,
        "corpus": corpus_source,
        "documents": {
            "loaded": loaded_count,
            "duplicates_dropped": duplicates,
            "fit": parts.fit.len(),
            "inner_holdout": parts.inner.len(),
            "sealed_vault": parts.sealed.len(),
        },
        "corpus_lock": {"fit": fit_lock, "inner_holdout": inner_lock, "sealed_vault": sealed_lock},
        "code_hash": code_hash,
        "worker_version": worker_version,
        "isolation_level": "physical",
        "backend": backend,
        "backend_requested": requested,
        "backend_version": backend_version(&libraries, &backend),
        "worker_libraries": libraries,
        "hardware": hardware,
        "memory_bytes_max": memory,
        "eval_protocol": {"protocol": EVAL_PROTOCOL, "window": EVAL_WINDOW},
        "population": population,
        "eta": eta,
        "base_steps": base,
        "rungs": steps_ladder,
        "baseline_inner_bpb": reference,
    });
    // Split in two: one `json!` this size exceeds the macro recursion limit.
    let rest = json!({
        "best": best.map(|(candidate, trial)| {
            let mut out = trial_fields(rungs.len().saturating_sub(1), Some(candidate.index), trial);
            out["genome"] = candidate.genome.clone();
            out
        }),
        "genome_hash": field(&|t| json!(t.exact)),
        "rung": best.map(|_| rungs.len().saturating_sub(1)),
        "steps": field(&|t| json!(t.pinned_steps)),
        "tokens_seen": field(&|t| json!(t.train.tokens_seen)),
        "wall_seconds": field(&|t| json!(t.train.wall_seconds)),
        "max_step_seconds": field(&|t| json!(t.train.step_seconds_max)),
        "peak_memory_bytes": field(&|t| json!(t.train.peak_memory_bytes)),
        "inner_bpb": field(&|t| json!(t.bpb)),
        "verdict": field(&|t| json!(t.verdict)),
        "reward": field(&|t| json!(t.reward)),
        "freeze_hash": freeze_hex,
        "manifest": manifest,
        "finalists": frozen,
        "vault": {
            "m_run": charge.m_run,
            "m_prior": charge.m_prior,
            "look": look,
            "alpha": alpha,
            "alpha_look": alpha_look,
            "denominator": denominator,
            "correction": receipts::correction_name(correction),
            "ledger_new": charge.ledger_new,
            "opened": manifest.is_some(),
        },
        "sealed": sealed_summary,
        "certified": certified,
        "gate": if certified == 0 { "baseline_kept" } else { "passed" },
        "raw_trials": raw_trials,
        "llm_tokens": 0,
    });
    if let (Some(receipt), Value::Object(rest)) = (receipt.as_object_mut(), rest) {
        receipt.extend(rest);
    }
    check_receipt(&receipt, &template)?;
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
        "run {run_id}: best inner BPB {} vs baseline {reference:.4}; {certified} of {} finalists \
         certified on the Sealed Vault (look {look}, alpha {alpha_look:.4}); isolation physical\n\
         report: {}",
        best.and_then(|(_, trial)| trial.bpb)
            .map_or_else(|| "n/a".to_owned(), |b| format!("{b:.4}")),
        frozen.len(),
        run_dir.join("report.md").display()
    ));
    Ok(Exit::Success)
}

fn report(receipt: &Value, run_id: RunId) -> String {
    let mut out = format!(
        "# pretrain-research run {run_id}\n\nIsolation level: **physical**. The Sealed Vault \
         documents reached a fresh worker once, for the frozen finalists, after the ledger \
         charge.\n\nBackend `{}`, worker code `{}`, dataset `{}`.\n\n\
         | Rung | Steps | Wall budget (s) | Recipes | Accepted | Baseline inner BPB | Best inner BPB |\n\
         | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        receipt["backend"].as_str().unwrap_or(""),
        receipt["code_hash"].as_str().unwrap_or(""),
        receipt["dataset_hash"].as_str().unwrap_or(""),
    );
    let number = |value: &Value| {
        value
            .as_f64()
            .map_or_else(|| "n/a".to_owned(), |b| format!("{b:.4}"))
    };
    for rung in receipt["rungs"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            rung["rung"],
            rung["max_steps"],
            rung["wall_seconds"],
            rung["recipes"],
            rung["accepted"],
            number(&rung["baseline_inner_bpb"]),
            number(&rung["best_inner_bpb"]),
        ));
    }
    out.push_str(&format!(
        "\nFinalists frozen: {} (freeze hash `{}`). Vault look {}, alpha {}, correction `{}`, \
         denominator {}.\n\
         Certified on the Sealed Vault: **{}**. Gate: **{}**.\n\nReceipt hash `{}`.\n",
        receipt["finalists"].as_array().map_or(0, Vec::len),
        receipt["freeze_hash"].as_str().unwrap_or(""),
        receipt["vault"]["look"],
        receipt["vault"]["alpha_look"],
        receipt["vault"]["correction"].as_str().unwrap_or(""),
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

    /// `pretrain-research.yaml:56-58`: the core reads the declared budgets, not defaults.
    #[test]
    fn the_rung_budgets_come_from_the_template() {
        let template = json!({"action_lane": {"eta": 3, "rungs": [
            {"rung": 0, "wall_seconds": 30, "wall_seconds_cloud": 120, "step_seconds_max": 2.0},
            {"rung": 1, "wall_seconds": 300, "step_seconds_max": 5.0},
        ]}});
        let (eta, rungs) = ladder(&template).unwrap();
        assert_eq!(eta, 3);
        assert_eq!(
            rungs
                .iter()
                .map(|r| (r.wall_seconds, r.step_seconds_max))
                .collect::<Vec<_>>(),
            [(30.0, 2.0), (300.0, 5.0)]
        );
        for bad in [
            json!({"action_lane": {"eta": 3, "rungs": [{"rung": 0, "step_seconds_max": 2.0}]}}),
            json!({"action_lane": {"eta": 1, "rungs": [{"rung": 0, "wall_seconds": 1, "step_seconds_max": 1}]}}),
            json!({"action_lane": {"eta": 3, "rungs": [{"rung": 1, "wall_seconds": 1, "step_seconds_max": 1}]}}),
            json!({"action_lane": {"eta": 3, "rungs": []}}),
        ] {
            assert!(ladder(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_receipt_must_carry_every_template_field() {
        let template =
            json!({"receipts": {"schema_version": 2, "fields": ["run_id", "inner_bpb"]}});
        let ok = json!({"schema_version": 2, "run_id": "r", "inner_bpb": null});
        assert!(check_receipt(&ok, &template).is_ok());
        assert!(check_receipt(&json!({"schema_version": 2, "run_id": "r"}), &template).is_err());
        let null_id = json!({"schema_version": 2, "run_id": null, "inner_bpb": 1.0});
        assert!(check_receipt(&null_id, &template).is_err());
    }

    /// `11e`: the template described receipt version 1 while the runner wrote 2. The version the
    /// shipped template states is the one written, and any other is refused.
    #[test]
    fn the_receipt_version_is_the_one_the_template_states() {
        let template = json!({"receipts": {"schema_version": 2, "fields": ["run_id"]}});
        assert!(check_receipt(&json!({"schema_version": 1, "run_id": "r"}), &template).is_err());
        assert!(check_receipt(&json!({"run_id": "r"}), &template).is_err());
        let unversioned = json!({"receipts": {"fields": ["run_id"]}});
        assert!(check_receipt(&json!({"schema_version": 2, "run_id": "r"}), &unversioned).is_err());
        let shipped = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../templates/pretrain-research.yaml"),
        )
        .unwrap();
        assert!(shipped.contains("\n  schema_version: 2\n"));
    }

    /// `11c`, Medium: the genome named domains the corpus did not have.
    #[test]
    fn the_curriculum_names_the_fit_domains() {
        let doc = |domain: &str| Doc {
            id: format!("{domain}/x"),
            domain: domain.to_owned(),
            group: None,
            data: b"x".to_vec(),
        };
        let fit = [doc("news"), doc("code"), doc("news")];
        let domains = curriculum_domains(&fit);
        assert_eq!(domains, ["code", "news"]);
        let genome = genome(&mut SplitMix(1), &domains);
        let keys: Vec<&String> = genome["data"]["curriculum"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        assert_eq!(keys, ["code", "news"]);
        let many: Vec<Doc> = (0..40).map(|i| doc(&format!("d{i:02}"))).collect();
        let domains = curriculum_domains(&many);
        assert_eq!(domains.len(), 32);
        assert_eq!(domains.last().map(String::as_str), Some("default"));
    }

    #[test]
    fn the_backend_version_is_the_backend_library() {
        let libraries = ["numpy=2.1.0".to_owned(), "python=3.12.1".to_owned()];
        assert_eq!(
            backend_version(&libraries, "python").as_deref(),
            Some("python=3.12.1")
        );
        assert_eq!(
            backend_version(&libraries, "numpy").as_deref(),
            Some("numpy=2.1.0")
        );
        assert_eq!(backend_version(&libraries, "mlx"), None);
    }

    #[test]
    fn pretrain_budget_keeps_gpu_ceiling_and_allows_bounded_cpu_fallback() {
        use localrsi_types::{
            hardware::{Accelerator, HardwareProfile, TierPlan},
            schema,
        };
        let mut hw = HardwareProfile {
            schema_version: schema::HARDWARE_PROFILE,
            os: "linux".to_owned(),
            os_version: "24.04".to_owned(),
            arch: "x86_64".to_owned(),
            performance_cores: 4,
            efficiency_cores: 0,
            ram_bytes: 16 << 30,
            free_disk_bytes: 100 << 30,
            accelerator: Accelerator::None,
            gpu_ceiling: None,
            rdma: localrsi_types::hardware::RdmaStatus {
                thunderbolt_generation: 0,
                os_supported: false,
                enabled: None,
                devices: Vec::new(),
                blockers: Vec::new(),
            },
            backends: Vec::new(),
        };
        let mut plan = TierPlan {
            schema_version: schema::TIER_PLAN,
            swarm_model: None,
            context_tokens: 4096,
            kv_4bit: false,
            slots: 1,
            inference_budget_bytes: 0,
            training_budget_bytes: 512 << 20,
            assignments: Vec::new(),
            blocked: Vec::new(),
        };
        // Non-zero GPU training budget is never raised (`11e`).
        assert_eq!(
            pretrain_budget(&hw, &plan, "auto").unwrap(),
            (512 << 20, "auto".to_owned())
        );
        // CPU-only host: python/auto run under a bounded <= 2 GiB RAM ceiling; GPU backends refused.
        plan.training_budget_bytes = 0;
        assert_eq!(
            pretrain_budget(&hw, &plan, "python").unwrap(),
            (2 << 30, "python".to_owned())
        );
        assert_eq!(
            pretrain_budget(&hw, &plan, "auto").unwrap(),
            (2 << 30, "python".to_owned())
        );
        assert!(pretrain_budget(&hw, &plan, "mlx").is_err());
        assert!(pretrain_budget(&hw, &plan, "torch").is_err());
        // Tiny host with < 256 MiB RAM is still refused.
        hw.ram_bytes = 128 << 20;
        assert!(pretrain_budget(&hw, &plan, "python").is_err());
    }
}
