//! Typed receipts of the worker, the version-2 freeze manifest and the Vault correction
//! (`workers/pretrain-runner/README.md`, `11c` section 1, `11d` and `11e`).
//!
//! Nothing here trusts a receipt's shape or its own word about itself. A receipt's digest is
//! recomputed from its body, the genome it names is recomputed from the genome it echoes and
//! bound to the one that was requested, every measurement must be present, finite and within the
//! budget that was sent, and a Sealed receipt must agree with the frozen experiment and with
//! what the core computes itself from the Sealed lock: the number of independent clusters, the
//! method, the replicate grid and the effect. A missing, non-finite or out-of-range number is an
//! error, never a default: there is no infinity fallback and no clamping of p-values.

use std::collections::BTreeMap;

use localrsi_types::{num::PValue, verify::Correction};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::corpus::{CorpusLock, FIT, INNER, SEALED, hash_parts};
use crate::{app::hex, cli::Exit, exit::refuse};

pub(super) const FREEZE_SCHEMA: &str = "localrsi.pretrain.freeze.v2";
pub(super) const EVAL_PROTOCOL: &str = "document_windows.v1";
pub(super) const EVAL_WINDOW: u64 = 32;
/// PE-02 of `templates/pretrain-research.yaml`: `n = 50`, tolerance 0.
pub(super) const NGRAM: u64 = 50;
pub(super) const MAX_FINALISTS: usize = 64;
const TEST_METHOD: &str = "cluster_sign_flip.v1";
const MIN_CLUSTERS: u64 = 8;
const EXACT_MAX_CLUSTERS: u64 = 16;
const MAX_CLUSTERS: u64 = 256;
const REPLICATES: u64 = 10_000;
const CI_REPLICATES: u64 = 2_000;
/// `eval_gate.CI_WORK`: bootstrap draws per comparison, at most.
const CI_WORK: u64 = 1 << 21;
const AUDIT_PAIRS: [&str; 3] = [
    "fit:inner_holdout",
    "fit:sealed_vault",
    "inner_holdout:sealed_vault",
];
const PENALTY_INTEGRITY: f64 = -0.2;
/// `genome.WEIGHT_UNITS`: curriculum shares are whole millionths.
const WEIGHT_UNITS: f64 = 1_000_000.0;

fn malformed(what: &str) -> anyhow::Error {
    refuse(
        Exit::Failure,
        format!("the pretrain runner returned a malformed {what} receipt"),
    )
}

fn is_hex64(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn finite_nonnegative(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite() && *v >= 0.0)
}

// ---------------------------------------------------------------- the worker's canonical JSON

/// Python's `repr(float)`: the shortest digits that round-trip, in fixed notation for decimal
/// exponents from -4 to 15 and as `1e-05` or `1.5e+16` otherwise, with `.0` on integral values.
fn python_float(value: f64) -> String {
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // Rust's `{:e}` prints the same shortest round-trip digits as Python's `repr`.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i64 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
            format!("{sign}0.{zeros}{digits}")
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if point >= digits.len() {
                let zeros = "0".repeat(point - digits.len());
                format!("{sign}{digits}{zeros}.0")
            } else {
                format!("{sign}{}.{}", &digits[..point], &digits[point..])
            }
        }
    } else {
        let mantissa = match digits.split_at_checked(1) {
            Some((first, rest)) if !rest.is_empty() => format!("{first}.{rest}"),
            _ => digits.clone(),
        };
        let mark = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{mark}{:02}", exponent.abs())
    }
}

/// `_util.canonical_json`: sorted keys, no whitespace, `ensure_ascii=False`, floats as Python's
/// `repr`. The bytes the worker hashes into `receipt_hash` and a genome's `exact`.
pub(super) fn python_canonical(value: &Value) -> anyhow::Result<String> {
    fn write(value: &Value, out: &mut String) -> anyhow::Result<()> {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Value::Number(number) => match number.as_f64() {
                Some(float) if number.is_f64() => out.push_str(&python_float(float)),
                _ => out.push_str(&number.to_string()),
            },
            Value::String(text) => out.push_str(&serde_json::to_string(text)?),
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(item, out)?;
                }
                out.push(']');
            }
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (index, key) in keys.into_iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key)?);
                    out.push(':');
                    write(&map[key], out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
    let mut out = String::new();
    write(value, &mut out)?;
    Ok(out)
}

/// `runner._receipt`: `receipt_hash` is SHA-256 of the canonical body without it. A missing,
/// null or wrong digest is refused (`11e`: a null receipt hash was accepted).
fn digest_matches(raw: &Value) -> bool {
    let Some(object) = raw.as_object() else {
        return false;
    };
    let Some(claimed) = object.get("receipt_hash").and_then(Value::as_str) else {
        return false;
    };
    let mut body: Map<String, Value> = object.clone();
    body.remove("receipt_hash");
    python_canonical(&Value::Object(body)).is_ok_and(|text| {
        is_hex64(claimed)
            && hex(&hash_parts(
                "localrsi.pretrain.receipt.v1",
                &[text.as_bytes()],
            )) == claimed
    })
}

// ---------------------------------------------------------------- the genome

/// `genome.effective`: the canonical genome without fields that cannot change training.
fn effective(genome: &Value) -> Option<Value> {
    let mut out = genome.clone();
    let optim = out.pointer("/optim/name")?.as_str()?.to_owned();
    let schedule = out.pointer("/schedule/name")?.as_str()?.to_owned();
    if optim != "muon" {
        let fields = out.get_mut("optim")?.as_object_mut()?;
        fields.remove("muon_momentum");
        fields.remove("muon_ns_steps");
    }
    let fields = out.get_mut("schedule")?.as_object_mut()?;
    if schedule != "wsd" {
        fields.remove("wsd_decay_frac");
    }
    if schedule == "constant" {
        fields.remove("min_lr_ratio");
    }
    Some(out)
}

/// `genome.fingerprint(g).exact`, recomputed from the genome the receipt echoes.
fn genome_exact(genome: &Value) -> Option<String> {
    let text = python_canonical(&effective(genome)?).ok()?;
    Some(hex(&hash_parts(
        "localrsi.pretrain.genome.v1",
        &[text.as_bytes()],
    )))
}

/// The curriculum the worker returned is the requested one, normalized to whole millionths by
/// largest remainder (`genome.normalize_weights`): the same domains, every share within one unit
/// of the requested proportion, and the units summing to exactly one million.
fn same_curriculum(requested: &Map<String, Value>, echoed: &Map<String, Value>) -> bool {
    if requested.len() != echoed.len() || requested.keys().any(|k| !echoed.contains_key(k)) {
        return false;
    }
    let weights: Option<Vec<f64>> = requested.values().map(Value::as_f64).collect();
    let Some(weights) = weights else { return false };
    let total: f64 = weights.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        return false;
    }
    let mut units = 0.0;
    for (name, weight) in requested.keys().zip(&weights) {
        let Some(share) = echoed.get(name).and_then(Value::as_f64) else {
            return false;
        };
        let scaled = share * WEIGHT_UNITS;
        if (scaled - scaled.round()).abs() > 1e-6 || (share - weight / total).abs() > 1.5e-6 {
            return false;
        }
        units += scaled.round();
    }
    units == WEIGHT_UNITS
}

/// Every leaf of the requested genome is in the canonical genome the worker trained, unchanged:
/// numbers bit for bit, strings and booleans exactly. Defaults the worker filled in are allowed.
fn requested_in(requested: &Value, echoed: &Value, path: &str) -> bool {
    match (requested, echoed) {
        (Value::Object(want), Value::Object(got)) if path == "data.curriculum" => {
            same_curriculum(want, got)
        }
        (Value::Object(want), Value::Object(got)) => want.iter().all(|(key, value)| {
            let inner = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            got.get(key)
                .is_some_and(|other| requested_in(value, other, &inner))
        }),
        (Value::Number(want), Value::Number(got)) => match (want.as_f64(), got.as_f64()) {
            (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        },
        (want, got) => want == got,
    }
}

// ---------------------------------------------------------------- the trial receipt

/// `{exact, steps, schedule_steps}`: one recipe as the manifest freezes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FrozenRun {
    pub(super) exact: String,
    pub(super) steps: u64,
    pub(super) schedule_steps: u64,
}

#[derive(Debug, Deserialize)]
struct WorkerInfo {
    kind: String,
    /// Covers `__version__`, which lives in one of the hashed files.
    code_hash: String,
}

#[derive(Debug, Deserialize)]
struct Fingerprint {
    exact: String,
}

#[derive(Debug, Deserialize)]
struct GenomeSummary {
    genome: Value,
    fingerprint: Fingerprint,
}

#[derive(Debug, Deserialize)]
struct EvalProtocol {
    protocol: String,
    window: u64,
}

#[derive(Debug, Deserialize)]
struct TrialCorpus {
    fit: CorpusLock,
    inner_holdout: CorpusLock,
}

#[derive(Debug, Deserialize)]
pub(super) struct Train {
    pub(super) status: String,
    pub(super) backend: String,
    pub(super) steps: u64,
    pub(super) tokens_seen: u64,
    pub(super) tokens_per_step: u64,
    pub(super) wall_seconds: Option<f64>,
    pub(super) step_seconds_max: Option<f64>,
    pub(super) peak_memory_bytes: u64,
}

/// The budget as the worker understood it (`engine.Budget.as_dict`).
#[derive(Debug, Deserialize)]
struct BudgetEcho {
    max_steps: Option<u64>,
    schedule_steps: u64,
    wall_ceiling_seconds: Option<f64>,
    step_seconds_ceiling: Option<f64>,
    memory_bytes_ceiling: u64,
}

/// PE-02 as the worker applied it (`runner.op_train_rung`).
#[derive(Debug, Deserialize)]
struct AuditPolicy {
    ngram_bytes: u64,
    tolerance: f64,
    certified: bool,
}

#[derive(Debug, Deserialize)]
struct Assessment {
    verdict: String,
    reward: f64,
    bpb: Option<f64>,
    /// The Inner BPB as measured, which a failed run keeps too (`eval_gate.Assessment`).
    measured_bpb: Option<f64>,
    #[serde(default)]
    integrity: Vec<String>,
    #[serde(default)]
    failures: Vec<String>,
}

/// `inner_eval`: the Inner holdout as scored (`eval_gate.BpbResult.as_dict`).
#[derive(Debug, Deserialize)]
struct InnerEval {
    bpb: Option<f64>,
    scored_bytes: u64,
    #[serde(default)]
    problems: Vec<String>,
}

/// The positions of a batch that `python_backend.Model.tokens_in` trains on: `MAX_ROWS` rows of
/// `MAX_COLS` bytes (`python_backend.py`).
const PYTHON_MAX_ROWS: u64 = 4;
const PYTHON_MAX_COLS: u64 = 8;

/// The tokens of one completed step, exactly as `engine.train` counts them (P5-C2a-fix4 #11).
/// `engine.Sampler.batch` yields `batch_size` rows of exactly `seq_len` bytes; the python
/// backend trains on its first `MAX_ROWS x MAX_COLS` positions (`tokens_in`), and every other
/// backend on all of them. `None` for a backend the worker does not have.
fn step_tokens(backend: &str, rows: u64, seq_len: u64) -> Option<u64> {
    match backend {
        "python" => rows
            .min(PYTHON_MAX_ROWS)
            .checked_mul(seq_len.min(PYTHON_MAX_COLS)),
        "numpy" | "mlx" | "torch" => rows.checked_mul(seq_len),
        _ => None,
    }
}

#[derive(Debug, Deserialize)]
struct RawTrial {
    schema_version: u32,
    receipt: String,
    worker: WorkerInfo,
    #[serde(default)]
    libraries: Vec<String>,
    rung: u64,
    seed: u64,
    genome: GenomeSummary,
    budget: BudgetEcho,
    eval_protocol: EvalProtocol,
    audit_policy: AuditPolicy,
    corpus: TrialCorpus,
    train: Train,
    pinned_steps: u64,
    schedule_steps: u64,
    freeze_entry: Option<FrozenRun>,
    inner_eval: Option<InnerEval>,
    assessment: Assessment,
    reward: f64,
}

/// What a trial must be about. Anything else in its receipt is an error.
pub(super) struct TrialExpect<'a> {
    pub(super) rung: u64,
    pub(super) seed: u64,
    pub(super) backend: &'a str,
    pub(super) code_hash: &'a str,
    /// The genome that was sent: the receipt must be about it (`11e`).
    pub(super) genome: &'a Value,
    pub(super) fit: &'a CorpusLock,
    pub(super) inner: &'a CorpusLock,
    pub(super) max_steps: u64,
    pub(super) wall_seconds: f64,
    pub(super) step_seconds_max: f64,
    pub(super) memory_bytes_max: u64,
}

/// A validated `pretrain_trial` receipt.
#[derive(Debug)]
pub(super) struct Trial {
    pub(super) exact: String,
    /// `Some` only for an accepted trial, which alone may rank, advance or be frozen.
    pub(super) bpb: Option<f64>,
    pub(super) freeze: Option<FrozenRun>,
    pub(super) verdict: String,
    pub(super) reward: f64,
    pub(super) train: Train,
    pub(super) pinned_steps: u64,
    pub(super) schedule_steps: u64,
    pub(super) libraries: Vec<String>,
}

impl Trial {
    pub(super) fn accepted(&self) -> bool {
        self.bpb.is_some() && self.freeze.is_some()
    }
}

/// `11c`, High: "`assess()` retains valid BPB for failed runs". Only `accepted` carries one.
/// The budget must be the one that was sent, and an accepted trial must have kept it: the wall
/// time, the slowest step and the peak memory are checked here again, not only by the worker.
///
/// `11e`: the receipt's digest is recomputed, its genome must be the requested one and hash to
/// the `exact` it names, every trial reports a finite, non-negative wall time and slowest step,
/// the steps it pinned are the steps it trained over the horizon it was given, and only the
/// certified PE-02 audit (`n = 50`, tolerance 0) can accept.
///
/// P5-C2a-fix3 #11: the ranked BPB must be the measured Inner BPB over every Inner byte, an
/// accepted trial must have completed exactly its steps, and the tokens must add up.
pub(super) fn trial(raw: Value, expect: &TrialExpect<'_>) -> anyhow::Result<Trial> {
    let bad = || malformed("trial");
    if !digest_matches(&raw) {
        return Err(bad());
    }
    let raw: RawTrial = serde_json::from_value(raw).map_err(|_| bad())?;
    let exact = raw.genome.fingerprint.exact;
    let genome_ok = is_hex64(&exact)
        && genome_exact(&raw.genome.genome).as_deref() == Some(exact.as_str())
        && requested_in(expect.genome, &raw.genome.genome, "");
    let measured = |value: Option<f64>| finite_nonnegative(value).is_some();
    // P5-C2a-fix3 #11: a number the receipt states twice must agree. The BPB the assessment
    // measured is the one the Inner evaluation reports, whatever the verdict.
    let inner_bpb = raw.inner_eval.as_ref().and_then(|e| e.bpb);
    let measured_ok = raw.assessment.measured_bpb.map(f64::to_bits) == inner_bpb.map(f64::to_bits);
    // PE-04 as `eval_gate.assess` applies it, so it holds unless the verdict is
    // `rejected_integrity`: the same tokens every step, `tokens_seen = steps * tokens_per_step`,
    // and each completed step exactly the tokens that its backend trains on for this genome
    // (P5-C2a-fix4 #11: any positive count up to `batch_size * seq_len` was accepted, so 16 for
    // the 32 that the python backend counts).
    let genome_u64 = |path: &str| raw.genome.genome.pointer(path).and_then(Value::as_u64);
    let t = &raw.train;
    let exact_step = genome_u64("/data/batch_size")
        .zip(genome_u64("/arch/seq_len"))
        .and_then(|(rows, seq_len)| step_tokens(&t.backend, rows, seq_len));
    let tokens_ok = t.steps.checked_mul(t.tokens_per_step) == Some(t.tokens_seen)
        && (t.steps == 0 || exact_step == Some(t.tokens_per_step));
    let consistent = raw.schema_version == 1
        && raw.receipt == "pretrain_trial"
        && raw.worker.kind == "pretrain_runner"
        && raw.worker.code_hash == expect.code_hash
        && raw.rung == expect.rung
        && raw.seed == expect.seed
        && genome_ok
        && raw.train.backend == expect.backend
        && &raw.corpus.fit == expect.fit
        && &raw.corpus.inner_holdout == expect.inner
        && raw.eval_protocol.protocol == EVAL_PROTOCOL
        && raw.eval_protocol.window == EVAL_WINDOW
        && raw.audit_policy.ngram_bytes == NGRAM
        && raw.audit_policy.tolerance == 0.0
        && raw.budget.max_steps == Some(expect.max_steps)
        && raw.budget.schedule_steps == expect.max_steps
        && raw.schedule_steps == raw.budget.schedule_steps
        && raw.budget.wall_ceiling_seconds.map(f64::to_bits) == Some(expect.wall_seconds.to_bits())
        && raw.budget.step_seconds_ceiling.map(f64::to_bits)
            == Some(expect.step_seconds_max.to_bits())
        && raw.budget.memory_bytes_ceiling == expect.memory_bytes_max
        && raw.pinned_steps == raw.train.steps
        && raw.train.steps <= expect.max_steps
        && measured(raw.train.wall_seconds)
        && measured(raw.train.step_seconds_max)
        && raw.reward.is_finite()
        && (PENALTY_INTEGRITY..=1.0).contains(&raw.reward)
        && raw.assessment.reward.to_bits() == raw.reward.to_bits()
        && measured_ok;
    if !consistent {
        return Err(bad());
    }
    let (bpb, freeze) = match raw.assessment.verdict.as_str() {
        "accepted" => {
            let bpb = finite_nonnegative(raw.assessment.bpb).ok_or_else(bad)?;
            let entry = raw.freeze_entry.ok_or_else(bad)?;
            let within = |value: Option<f64>, ceiling: f64| value.is_some_and(|v| v <= ceiling);
            // P5-C2a-fix3 #11: the ranked BPB is the measured Inner BPB of every Inner byte, and
            // a step-based run that ended `ok` completed exactly the steps it was given.
            let inner_ok = raw.inner_eval.as_ref().is_some_and(|e| {
                e.problems.is_empty()
                    && e.scored_bytes == expect.inner.bytes
                    && e.bpb.map(f64::to_bits) == Some(bpb.to_bits())
            });
            let ok = entry.exact == exact
                && entry.steps == raw.pinned_steps
                && entry.schedule_steps == raw.schedule_steps
                && entry.steps >= 1
                && raw.train.steps == expect.max_steps
                && inner_ok
                && tokens_ok
                && raw.audit_policy.certified
                && raw.train.status == "ok"
                && raw.train.tokens_seen > 0
                && within(raw.train.wall_seconds, expect.wall_seconds)
                && within(raw.train.step_seconds_max, expect.step_seconds_max)
                && raw.train.peak_memory_bytes <= expect.memory_bytes_max
                && raw.assessment.integrity.is_empty()
                && raw.assessment.failures.is_empty();
            if !ok {
                return Err(bad());
            }
            (Some(bpb), Some(entry))
        }
        "failed" | "rejected_integrity" => {
            let accounted = tokens_ok || raw.assessment.verdict == "rejected_integrity";
            if raw.assessment.bpb.is_some() || raw.freeze_entry.is_some() || !accounted {
                return Err(bad());
            }
            (None, None)
        }
        _ => return Err(bad()),
    };
    Ok(Trial {
        exact,
        bpb,
        freeze,
        verdict: raw.assessment.verdict,
        reward: raw.reward,
        train: raw.train,
        pinned_steps: raw.pinned_steps,
        schedule_steps: raw.schedule_steps,
        libraries: raw.libraries,
    })
}

// ---------------------------------------------------------------- the freeze

/// The name a correction has in the manifest (`eval_gate.CORRECTIONS`).
pub(super) const fn correction_name(correction: Correction) -> &'static str {
    match correction {
        Correction::BenjaminiHochberg => "bh",
        Correction::BenjaminiYekutieli => "by",
        Correction::Holm => "holm",
    }
}

/// `alpha` as the manifest spells it: the shortest decimal that reads back as the same number.
pub(super) fn alpha_text(alpha: f64) -> anyhow::Result<String> {
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(refuse(Exit::Usage, "--fdr must be between 0 and 1"));
    }
    let text = format!("{alpha}");
    if text.len() > 32 {
        return Err(refuse(
            Exit::Usage,
            "--fdr has too many digits for the freeze manifest",
        ));
    }
    Ok(text)
}

/// Everything the Vault Gate will run, frozen before the Vault opens (`eval_gate.freeze_manifest`).
pub(super) struct Freeze<'a> {
    pub(super) seed: u64,
    pub(super) backend: &'a str,
    pub(super) baseline: &'a FrozenRun,
    pub(super) finalists: &'a [FrozenRun],
    pub(super) fit: &'a CorpusLock,
    pub(super) inner: &'a CorpusLock,
    pub(super) sealed: &'a CorpusLock,
    pub(super) memory_bytes_max: u64,
    pub(super) wall_seconds_max: Option<u64>,
    /// The step ceiling of the ranked rung, which the replay keeps (`11d`: it was infinite).
    pub(super) step_milliseconds_max: u64,
    /// The Vault correction and its level, bound so that no other method can be substituted.
    pub(super) correction: Correction,
    pub(super) alpha: &'a str,
}

pub(super) fn test_settings() -> Value {
    json!({
        "method": TEST_METHOD,
        "cluster": "content_or_source_group",
        "min_clusters": MIN_CLUSTERS,
        "exact_max_clusters": EXACT_MAX_CLUSTERS,
        "max_clusters": MAX_CLUSTERS,
        "replicates": REPLICATES,
        "ci_replicates": CI_REPLICATES,
        "ci_level_pct": 95,
    })
}

pub(super) fn manifest(freeze: &Freeze<'_>) -> anyhow::Result<Value> {
    if freeze.finalists.is_empty() || freeze.finalists.len() > MAX_FINALISTS {
        return Err(refuse(Exit::Failure, "a freeze has 1 to 64 finalists"));
    }
    let mut seen = std::collections::BTreeSet::new();
    if !freeze.finalists.iter().all(|f| seen.insert(&f.exact)) || freeze.backend == "auto" {
        return Err(refuse(
            Exit::Failure,
            "a freeze has distinct finalists and a resolved backend",
        ));
    }
    if !(1..=10_000_000_000).contains(&freeze.step_milliseconds_max) {
        return Err(refuse(
            Exit::Failure,
            "a freeze has a step ceiling of 1 ms to 10^10 ms",
        ));
    }
    Ok(json!({
        "schema": FREEZE_SCHEMA,
        "seed": freeze.seed,
        "backend": freeze.backend,
        "baseline": freeze.baseline,
        "finalists": freeze.finalists,
        "locks": {FIT: freeze.fit, INNER: freeze.inner, SEALED: freeze.sealed},
        "eval": {"protocol": EVAL_PROTOCOL, "window": EVAL_WINDOW},
        "audit": {"ngram_bytes": NGRAM, "max_contaminated_ppm": 0, "pairs": AUDIT_PAIRS},
        "test": test_settings(),
        "limits": {
            "memory_bytes_max": freeze.memory_bytes_max,
            "wall_seconds_max": freeze.wall_seconds_max,
            "step_milliseconds_max": freeze.step_milliseconds_max,
        },
        "multiplicity": {
            "method": correction_name(freeze.correction),
            "alpha": freeze.alpha,
        },
    }))
}

/// Sorted keys, no whitespace, as `_util.canonical_json`. The manifest holds only integers,
/// strings and null, so both languages print the same bytes; a float is refused.
pub(super) fn canonical(value: &Value) -> anyhow::Result<String> {
    fn floats(value: &Value) -> bool {
        match value {
            Value::Number(number) => number.is_f64(),
            Value::Array(items) => items.iter().any(floats),
            Value::Object(map) => map.values().any(floats),
            _ => false,
        }
    }
    if floats(value) {
        return Err(refuse(
            Exit::Failure,
            "a freeze manifest holds no floating-point number",
        ));
    }
    python_canonical(value)
}

/// `eval_gate.freeze_hash`.
pub(super) fn freeze_hash(manifest: &Value) -> anyhow::Result<[u8; 32]> {
    Ok(hash_parts(
        FREEZE_SCHEMA,
        &[canonical(manifest)?.as_bytes()],
    ))
}

// ---------------------------------------------------------------- the Sealed receipt

#[derive(Debug, Deserialize)]
struct SealedTrain {
    status: String,
    steps: u64,
    verdict: String,
    #[serde(default)]
    integrity: Vec<String>,
    #[serde(default)]
    failures: Vec<String>,
}

impl SealedTrain {
    /// Every PE-01 to PE-08 gate passed on the replay, for exactly the pinned steps (`11d`).
    fn accepted(&self, steps: u64) -> bool {
        self.status == "ok"
            && self.steps == steps
            && self.verdict == "accepted"
            && self.integrity.is_empty()
            && self.failures.is_empty()
    }
}

#[derive(Debug, Deserialize)]
struct SealedScore {
    bpb: Option<f64>,
    scored_bytes: u64,
    #[serde(default)]
    problems: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Comparison {
    status: String,
    method: Option<String>,
    delta_bpb: f64,
    p_value: f64,
    clusters: u64,
    source_clusters: u64,
    positive_clusters: u64,
    /// P5-C2a-fix3 #10: the counts and the p-value are recomputed from these differences.
    nonzero_clusters: u64,
    cluster_deltas: Vec<f64>,
    replicates: u64,
    ci_replicates: u64,
    test: String,
}

#[derive(Debug, Deserialize)]
struct SealedRow {
    exact: String,
    steps: u64,
    schedule_steps: u64,
    status: String,
    train: SealedTrain,
    sealed: SealedScore,
    comparison: Option<Comparison>,
    p_value: f64,
    certifiable: bool,
}

#[derive(Debug, Deserialize)]
struct SealedBaseline {
    exact: String,
    steps: u64,
    schedule_steps: u64,
    train: SealedTrain,
    sealed: SealedScore,
}

#[derive(Debug, Deserialize)]
struct Audit {
    contaminated_bytes: u64,
    #[serde(default)]
    empty: bool,
}

#[derive(Debug, Deserialize)]
struct RawSealed {
    schema_version: u32,
    receipt: String,
    worker: WorkerInfo,
    freeze_hash: String,
    manifest: Value,
    seed: u64,
    backend: String,
    eval_protocol: EvalProtocol,
    locks: BTreeMap<String, CorpusLock>,
    audits: BTreeMap<String, Audit>,
    baseline: SealedBaseline,
    source_clusters: u64,
    finalists: Vec<SealedRow>,
}

/// One finalist's Sealed result, in frozen order.
#[derive(Debug, Clone)]
pub(super) struct SealedResult {
    pub(super) exact: String,
    pub(super) bpb: Option<f64>,
    /// The worker's one-sided p-value, in `(0, 1]`.
    pub(super) p_value: f64,
    /// The p-value that enters the correction: 1 unless the row is certifiable and better than
    /// the baseline (MT-09).
    pub(super) p_test: f64,
    pub(super) certifiable: bool,
}

pub(super) struct Sealed {
    pub(super) baseline_bpb: f64,
    pub(super) source_clusters: u64,
    pub(super) rows: Vec<SealedResult>,
}

fn score(score: &SealedScore) -> Option<f64> {
    finite_nonnegative(score.bpb).filter(|_| score.problems.is_empty())
}

/// What the core expects of a comparison, from the number of independent clusters it computed
/// itself from the Sealed documents (`eval_gate.paired_cluster_test`).
struct Grid {
    source: u64,
    clusters: u64,
}

impl Grid {
    fn new(source: u64) -> Self {
        Self {
            source,
            clusters: source.min(MAX_CLUSTERS),
        }
    }

    fn tested(&self) -> bool {
        self.clusters >= MIN_CLUSTERS
    }

    /// `p` is a value the test can produce: `k / 2^G` with `k >= 1` when exact, `k / (R + 1)`
    /// with `1 <= k <= R + 1` by Monte Carlo. A receipt that invents a p-value fails here.
    fn on_grid(&self, p: f64) -> bool {
        if self.clusters <= EXACT_MAX_CLUSTERS {
            let patterns = (1u64 << self.clusters) as f64;
            let k = p * patterns;
            k.fract() == 0.0 && (1.0..=patterns).contains(&k)
        } else {
            let draws = (REPLICATES + 1) as f64;
            let k = (p * draws).round();
            (1.0..=draws).contains(&k) && (k / draws).to_bits() == p.to_bits()
        }
    }

    fn matches(&self, c: &Comparison) -> bool {
        let common = c.source_clusters == self.source
            && c.clusters == self.clusters
            && c.positive_clusters <= c.clusters
            && c.test == TEST_METHOD
            && c.delta_bpb.is_finite();
        if !common {
            return false;
        }
        if !self.tested() {
            return c.status == "insufficient_clusters"
                && c.method.is_none()
                && c.p_value == 1.0
                && c.replicates == 0
                && c.ci_replicates == 0;
        }
        let (method, replicates) = if self.clusters <= EXACT_MAX_CLUSTERS {
            ("sign_flip_exact", 1u64 << self.clusters)
        } else {
            ("sign_flip_monte_carlo", REPLICATES)
        };
        let ci = CI_REPLICATES.min(CI_WORK / self.clusters).max(99);
        c.status == "tested"
            && c.method.as_deref() == Some(method)
            && c.replicates == replicates
            && c.ci_replicates == ci
            && self.on_grid(c.p_value)
    }

    /// P5-C2a-fix3 #10: the comparison follows from the per-cluster differences it carries:
    /// their number, the positive and non-zero counts, the pooled effect over the Sealed bytes
    /// and, when tested, the p-value itself, recomputed as the worker computes it (every sign
    /// pattern up to 16 clusters, else the worker's own Monte Carlo stream for `seed`). A
    /// p-value its own differences cannot give ("6 of 12 positive, p = 1/4096") is refused.
    /// Call it after `matches`, which bounds the method and the replicates.
    fn reproduced(&self, c: &Comparison, sealed_bytes: u64, seed: u64) -> bool {
        let deltas = &c.cluster_deltas;
        if deltas.len() as u64 != self.clusters
            || sealed_bytes == 0
            || !deltas.iter().all(|d| d.is_finite() && d.abs() <= DELTA_MAX)
        {
            return false;
        }
        let positive = deltas.iter().filter(|d| **d > 0.0).count() as u64;
        let nonzero = deltas.iter().filter(|d| **d != 0.0).count() as u64;
        // `point = math.fsum(diffs) / total_bytes`, and the clusters hold every Sealed byte.
        let effect = fsum(deltas) / sealed_bytes as f64;
        if c.positive_clusters != positive || c.nonzero_clusters != nonzero || c.delta_bpb != effect
        {
            return false;
        }
        if !self.tested() {
            return true;
        }
        let p = if self.clusters <= EXACT_MAX_CLUSTERS {
            // The smallest p that `nonzero` differences can give is one pattern in 2^nonzero.
            if c.p_value < 1.0 / (1u64 << nonzero) as f64 {
                return false;
            }
            exact_sign_flip(deltas)
        } else {
            monte_carlo_sign_flip(deltas, REPLICATES, seed)
        };
        p.to_bits() == c.p_value.to_bits()
    }
}

// ---------------------------------------------------------------- the sign-flip test, again

/// A difference above this is refused, so no sum of 256 of them can overflow and every sum
/// below stays exact (P5-C2a-fix3 #10).
const DELTA_MAX: f64 = 1e300;

/// `eval_gate.ExactSum`: Shewchuk's non-overlapping partials in increasing magnitude, whose sum
/// is exactly the sum of everything added, a value and later its negation included.
#[derive(Default)]
struct ExactSum {
    partials: Vec<f64>,
}

impl ExactSum {
    fn add(&mut self, value: f64) {
        let mut x = value;
        let mut kept = 0;
        for index in 0..self.partials.len() {
            let mut y = self.partials[index];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                self.partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        self.partials.truncate(kept);
        self.partials.push(x);
    }

    /// The exact sum is at most zero. The parts do not overlap, so the sign of the sum is the
    /// sign of the largest non-zero part.
    fn at_most_zero(&self) -> bool {
        self.partials
            .iter()
            .rev()
            .find(|part| **part != 0.0)
            .is_none_or(|part| *part < 0.0)
    }

    /// `math.fsum` of everything added: the exact sum rounded once, half to even, by the last
    /// step of CPython's `math_fsum`.
    fn value(&self) -> f64 {
        let mut parts: Vec<f64> = self
            .partials
            .iter()
            .copied()
            .filter(|p| *p != 0.0)
            .collect();
        let Some(mut hi) = parts.pop() else {
            return 0.0;
        };
        let mut lo = 0.0;
        while let Some(y) = parts.pop() {
            let x = hi;
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        if let Some(next) = parts.last()
            && ((lo < 0.0 && *next < 0.0) || (lo > 0.0 && *next > 0.0))
        {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
            }
        }
        hi
    }
}

fn fsum(values: &[f64]) -> f64 {
    let mut sum = ExactSum::default();
    values.iter().for_each(|v| sum.add(*v));
    sum.value()
}

/// `eval_gate._sign_flip_exact`. A pattern counts when `T* >= T`, which holds exactly when the
/// clusters it flips sum to at most zero. A zero difference doubles the patterns and the count
/// alike, so only the non-zero ones are enumerated, the flipped set walking a Gray code: one
/// cluster in or out per pattern. At most 16 clusters.
fn exact_sign_flip(deltas: &[f64]) -> f64 {
    let nonzero: Vec<f64> = deltas.iter().copied().filter(|d| *d != 0.0).collect();
    let patterns = 1u32 << nonzero.len().min(EXACT_MAX_CLUSTERS as usize);
    let mut flipped = ExactSum::default();
    let mut inside = 0u32;
    let mut count = 1u64; // nothing flipped: the observed pattern
    for step in 1..patterns {
        let bit = step.trailing_zeros();
        let Some(delta) = nonzero.get(bit as usize) else {
            break;
        };
        flipped.add(if (inside >> bit) & 1 == 1 {
            -delta
        } else {
            *delta
        });
        inside ^= 1 << bit;
        count += u64::from(flipped.at_most_zero());
    }
    count as f64 / f64::from(patterns)
}

/// `_util.SplitMix64`, seeded as `SplitMix64.derive(seed, label)`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn derive(seed: u64, label: &str) -> Self {
        let hash = hash_parts(
            "localrsi.pretrain.rng.v1",
            &[&seed.to_le_bytes(), label.as_bytes()],
        );
        let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = hash;
        Self(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// `eval_gate._sign_flip_monte_carlo` on the stream the worker drew: a replicate starts on a
/// fresh word, one byte of it per block of eight clusters, and bit `j` of the byte keeps the sign
/// of the block's cluster `j`. `p = (1 + b) / (R + 1)`.
fn monte_carlo_sign_flip(deltas: &[f64], replicates: u64, seed: u64) -> f64 {
    let mut rng = SplitMix64::derive(seed, "sealed-sign-flip");
    let mut flipped = Vec::with_capacity(deltas.len());
    let mut count = 0u64;
    for _ in 0..replicates {
        flipped.clear();
        let (mut word, mut left) = (0u64, 0u32);
        for block in deltas.chunks(8) {
            if left < 8 {
                (word, left) = (rng.next_u64(), 64);
            }
            for (bit, delta) in block.iter().enumerate() {
                if (word >> bit) & 1 == 0 && *delta != 0.0 {
                    flipped.push(*delta);
                }
            }
            word >>= 8;
            left -= 8;
        }
        count += u64::from(sums_to_at_most_zero(&flipped));
    }
    (count + 1) as f64 / (replicates + 1) as f64
}

/// The exact sum of `values` is at most zero. A plain sum of `n <= 256` terms is off by less
/// than `n 2^-53 sum|v|` (Higham, *Accuracy and Stability of Numerical Algorithms*, section
/// 4.2), so a plain sum beyond eight times that has the exact sum's sign. Only nearer to zero
/// is the sum taken exactly, which keeps 64 finalists of 256 clusters cheap.
fn sums_to_at_most_zero(values: &[f64]) -> bool {
    let (plain, size) = values
        .iter()
        .fold((0.0f64, 0.0f64), |(sum, size), v| (sum + v, size + v.abs()));
    let bound = 4.0 * values.len() as f64 * f64::EPSILON * size;
    if bound >= f64::MIN_POSITIVE && plain.abs() > bound {
        return plain < 0.0;
    }
    let mut exact = ExactSum::default();
    values.iter().for_each(|v| exact.add(*v));
    exact.at_most_zero()
}

/// The effect a comparison reports is the difference of the two Sealed BPBs it compares, up to
/// the rounding of two sums: `delta = baseline - candidate`.
fn same_effect(delta: f64, baseline: f64, candidate: f64) -> bool {
    (delta - (baseline - candidate)).abs() <= 1e-9 * baseline.abs().max(1.0)
}

/// `11c`, High: "Missing baseline BPB becomes infinity. Out-of-range p-values are clamped.
/// Returned rows are not reconciled against frozen identities and counts."
///
/// `11e`: also reconciled are the receipt's digest, the number of independent clusters (which
/// the core computes from the Sealed documents: one document can never be 40 clusters), the
/// method, the replicate grid, the effect, the scored bytes and the replay gates of the baseline
/// and every certifiable finalist.
///
/// P5-C2a-fix3 #10: every comparison's counts, effect and p-value are recomputed from the
/// per-cluster differences it carries (`Grid::reproduced`).
pub(super) fn sealed(
    raw: Value,
    manifest: &Value,
    freeze_hex: &str,
    baseline: &FrozenRun,
    finalists: &[FrozenRun],
    code_hash: &str,
    source_clusters: u64,
) -> anyhow::Result<Sealed> {
    let bad = || malformed("Sealed");
    if !digest_matches(&raw) {
        return Err(bad());
    }
    let raw: RawSealed = serde_json::from_value(raw).map_err(|_| bad())?;
    let frozen_locks = manifest.get("locks").and_then(|locks| {
        serde_json::from_value::<BTreeMap<String, CorpusLock>>(locks.clone()).ok()
    });
    let locks_ok = frozen_locks
        .as_ref()
        .is_some_and(|frozen| *frozen == raw.locks && frozen.len() == 3);
    let sealed_bytes = frozen_locks
        .as_ref()
        .and_then(|frozen| frozen.get(SEALED))
        .map(|lock| lock.bytes)
        .ok_or_else(bad)?;
    let audits_ok = raw.audits.len() == AUDIT_PAIRS.len()
        && AUDIT_PAIRS.iter().all(|pair| {
            raw.audits
                .get(*pair)
                .is_some_and(|audit| audit.contaminated_bytes == 0 && !audit.empty)
        });
    let consistent = raw.schema_version == 1
        && raw.receipt == "pretrain_sealed"
        && raw.worker.kind == "pretrain_runner"
        && raw.worker.code_hash == code_hash
        && raw.freeze_hash == freeze_hex
        && &raw.manifest == manifest
        && Some(raw.seed) == manifest.get("seed").and_then(Value::as_u64)
        && Some(raw.backend.as_str()) == manifest.get("backend").and_then(Value::as_str)
        && raw.eval_protocol.protocol == EVAL_PROTOCOL
        && raw.eval_protocol.window == EVAL_WINDOW
        && raw.source_clusters == source_clusters
        && locks_ok
        && audits_ok;
    if !consistent {
        return Err(bad());
    }
    let grid = Grid::new(source_clusters);
    let base = &raw.baseline;
    let baseline_bpb = score(&base.sealed)
        .filter(|_| {
            base.exact == baseline.exact
                && base.steps == baseline.steps
                && base.schedule_steps == baseline.schedule_steps
                && base.train.accepted(baseline.steps)
                && base.sealed.scored_bytes == sealed_bytes
        })
        .ok_or_else(bad)?;
    if raw.finalists.len() != finalists.len() {
        return Err(bad());
    }
    let mut rows = Vec::with_capacity(finalists.len());
    for (index, (row, frozen)) in raw.finalists.iter().zip(finalists).enumerate() {
        let p = row.p_value;
        // `runner.op_evaluate_sealed` seeds finalist `i`'s test with `seed + i`.
        let seed = raw.seed.wrapping_add(index as u64);
        if row.exact != frozen.exact
            || row.steps != frozen.steps
            || row.schedule_steps != frozen.schedule_steps
            || !p.is_finite()
            || p <= 0.0
            || p > 1.0
        {
            return Err(bad());
        }
        let bpb = score(&row.sealed);
        let p_test = if row.certifiable {
            let comparison = row.comparison.as_ref().ok_or_else(bad)?;
            let valid = grid.tested()
                && row.status == "ok"
                && row.train.accepted(frozen.steps)
                && row.sealed.scored_bytes == sealed_bytes
                && comparison.p_value.to_bits() == p.to_bits()
                && grid.matches(comparison)
                && bpb.is_some_and(|b| same_effect(comparison.delta_bpb, baseline_bpb, b))
                && grid.reproduced(comparison, sealed_bytes, seed);
            if !valid {
                return Err(bad());
            }
            let better = comparison.delta_bpb > 0.0 && bpb.is_some_and(|b| b < baseline_bpb);
            if better { p } else { 1.0 }
        } else {
            // A row that cannot be certified carries p = 1 (`05` MT-09); anything else lies. A
            // comparison it carries must be one that the cluster count made insufficient.
            let explained = row.comparison.as_ref().is_none_or(|c| {
                !grid.tested() && grid.matches(c) && grid.reproduced(c, sealed_bytes, seed)
            });
            if p != 1.0 || !explained {
                return Err(bad());
            }
            1.0
        };
        rows.push(SealedResult {
            exact: row.exact.clone(),
            bpb,
            p_value: p,
            p_test,
            certifiable: row.certifiable,
        });
    }
    Ok(Sealed {
        baseline_bpb,
        source_clusters,
        rows,
    })
}

/// The frozen correction at `level` with `denominator` tests: which rows are certified. Holm, BY
/// and BH come from the verifier itself (`localrsi_verifier::adjust`), never a local copy, and
/// the method is the one bound into the freeze (`11e`: BH was substituted for every method).
pub(super) fn certify(
    p_values: &[f64],
    level: f64,
    denominator: u64,
    correction: Correction,
) -> anyhow::Result<Vec<bool>> {
    let p: Vec<PValue> = p_values
        .iter()
        .map(|p| PValue::new(*p))
        .collect::<Result<_, _>>()
        .map_err(|_| malformed("Sealed"))?;
    let adjusted = localrsi_verifier::adjust(&p, denominator, correction);
    Ok(adjusted.iter().map(|q| q.p() <= level).collect())
}

pub(super) fn freeze_hex(hash: &[u8; 32]) -> String {
    hex(hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::corpus::{Doc, lock};

    /// One change to a receipt, applied once.
    type Edit = Box<dyn FnOnce(&mut Value)>;
    /// One change to a Sealed row, applied to a fresh row each time.
    type Rewrite = Box<dyn Fn(&mut Value)>;

    fn doc(id: &str, domain: &str, data: &[u8]) -> Doc {
        Doc {
            id: id.to_owned(),
            domain: domain.to_owned(),
            group: None,
            data: data.to_vec(),
        }
    }

    fn locks() -> (CorpusLock, CorpusLock, CorpusLock) {
        (
            lock(FIT, &[doc("b/2", "b", b"second text")]),
            lock(INNER, &[doc("a", "default", b"first")]),
            lock(SEALED, &[doc("b/1", "b", &[b'x'; 70])]),
        )
    }

    fn run(c: char, steps: u64, schedule_steps: u64) -> FrozenRun {
        FrozenRun {
            exact: c.to_string().repeat(64),
            steps,
            schedule_steps,
        }
    }

    /// Sets `receipt_hash` as `runner._receipt` does.
    fn signed(mut receipt: Value) -> Value {
        if let Some(object) = receipt.as_object_mut() {
            object.remove("receipt_hash");
        }
        let text = python_canonical(&receipt).unwrap();
        let digest = hex(&hash_parts(
            "localrsi.pretrain.receipt.v1",
            &[text.as_bytes()],
        ));
        receipt["receipt_hash"] = json!(digest);
        receipt
    }

    fn freeze<'a>(
        baseline: &'a FrozenRun,
        finalists: &'a [FrozenRun],
        locks: &'a (CorpusLock, CorpusLock, CorpusLock),
        correction: Correction,
    ) -> Freeze<'a> {
        Freeze {
            seed: 7,
            backend: "python",
            baseline,
            finalists,
            fit: &locks.0,
            inner: &locks.1,
            sealed: &locks.2,
            memory_bytes_max: 2_147_483_648,
            wall_seconds_max: Some(1200),
            step_milliseconds_max: 2500,
            correction,
            alpha: "0.05",
        }
    }

    /// Values of `_util.canonical_json` and `hash_parts` of the worker for the same object: the
    /// receipt digest can be recomputed here, floats included.
    #[test]
    fn the_canonical_json_and_digest_match_the_worker() {
        let object: Value = serde_json::from_str(
            r#"{"floats": [0.1, 1e-05, 1.5e+16, 123456789012345.6, 2.0, -0.0, 5e-324,
                1.7976931348623157e+308, 0.0001, 1e16, 9999999999999998.0, 1e15,
                0.30000000000000004, -2.5e-7, 3.75e-7],
                "ints": [0, -3, 18446744073709551615],
                "text": "caf\u00e9 \"q\" \\ \n\t\u0001 \u2028 /",
                "nested": {"b": null, "a": true, "\u00e9": false}}"#,
        )
        .unwrap();
        let text = python_canonical(&object).unwrap();
        assert_eq!(
            text,
            "{\"floats\":[0.1,1e-05,1.5e+16,123456789012345.6,2.0,-0.0,5e-324,\
             1.7976931348623157e+308,0.0001,1e+16,9999999999999998.0,1000000000000000.0,\
             0.30000000000000004,-2.5e-07,3.75e-07],\"ints\":[0,-3,18446744073709551615],\
             \"nested\":{\"a\":true,\"b\":null,\"\u{e9}\":false},\
             \"text\":\"caf\u{e9} \\\"q\\\" \\\\ \\n\\t\\u0001 \u{2028} /\"}"
        );
        assert_eq!(
            hex(&hash_parts(
                "localrsi.pretrain.receipt.v1",
                &[text.as_bytes()]
            )),
            "6b9877980a963f620635bd60fcbb4cd174f5fe66acd2394b0fd7dfd21c8e2097"
        );
    }

    /// `11e`: `exact` was only checked to be 64 hex digits. It is recomputed from the genome the
    /// receipt echoes, exactly as `genome.fingerprint` of the worker computes it.
    #[tokio::test]
    async fn the_genome_fingerprint_is_recomputed_as_the_worker_computes_it() {
        let requested = json!([
            {"arch": {"n_layer": 2, "d_model": 48, "mlp_ratio": 4.0, "activation": "swiglu"},
             "optim": {"name": "muon", "lr": 0.000_731},
             "schedule": {"name": "wsd", "warmup_frac": 0.05},
             "data": {"batch_size": 8, "curriculum": {"prose": 0.5, "records": 2.0}}},
            {"optim": {"lr": 0.001}, "schedule": {"name": "constant"}},
            {"schedule": {"name": "cosine"}, "data": {"curriculum": {"a": 1.0, "b": 1.0, "c": 1.0}}},
        ]);
        let package =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers/pretrain-runner");
        let package = std::fs::canonicalize(package).unwrap();
        let output = super::super::worker::isolated_python(&package)
            .unwrap()
            .args([
                "-c",
                "import sys, json; sys.path.insert(0, sys.argv[1]); \
                 from localrsi_pretrain_runner import genome; \
                 out = [genome.summary(genome.validate(g)) for g in json.loads(sys.argv[2])]; \
                 print(json.dumps([[s['genome'], s['fingerprint']['exact']] for s in out]))",
            ])
            .arg(&package)
            .arg(requested.to_string())
            .stdout(std::process::Stdio::piped())
            .output()
            .await
            .unwrap();
        assert!(output.status.success());
        let pairs: Vec<(Value, String)> = serde_json::from_slice(&output.stdout).unwrap();
        let requested = requested.as_array().unwrap();
        for ((echoed, exact), want) in pairs.iter().zip(requested) {
            assert_eq!(genome_exact(echoed).as_deref(), Some(exact.as_str()));
            assert!(requested_in(want, echoed, ""), "{want} in {echoed}");
        }
        // Another learning rate, another curriculum or another schedule is another genome.
        let (echoed, _) = &pairs[0];
        let mut other = requested[0].clone();
        other["optim"]["lr"] = json!(0.000_732);
        assert!(!requested_in(&other, echoed, ""));
        let mut other = requested[0].clone();
        other["data"]["curriculum"] = json!({"prose": 1.0, "records": 1.0});
        assert!(!requested_in(&other, echoed, ""));
        let mut other = requested[0].clone();
        other["data"]["curriculum"] = json!({"prose": 0.5, "code": 2.0});
        assert!(!requested_in(&other, echoed, ""));
        let mut other = requested[0].clone();
        other["schedule"]["name"] = json!("cosine");
        assert!(!requested_in(&other, echoed, ""));
    }

    /// The value of `eval_gate.freeze_hash(eval_gate.freeze_manifest(...))` for the same input,
    /// with the step ceiling and the correction bound (`11d`, `11e`).
    #[test]
    fn the_freeze_hash_matches_the_worker() {
        let all = locks();
        let (baseline, finalists) = (run('b', 400, 400), [run('a', 412, 500)]);
        let holm = manifest(&freeze(&baseline, &finalists, &all, Correction::Holm)).unwrap();
        assert_eq!(
            hex(&freeze_hash(&holm).unwrap()),
            "7beb1d790b76b72d18537108d00254e8ccef903090e4a13933667f274160d146"
        );
        let bh = manifest(&freeze(
            &baseline,
            &finalists,
            &all,
            Correction::BenjaminiHochberg,
        ))
        .unwrap();
        assert_eq!(
            hex(&freeze_hash(&bh).unwrap()),
            "ce9f03df9dd8bbba4449a066b4f0b6f744892f44ec577807581e4c043e168a1a"
        );
        // `11c`, High: baseline steps 15 -> 1 kept the freeze hash. Every setting is bound now,
        // the step ceiling too.
        let shorter = run('b', 1, 400);
        let other = manifest(&freeze(&shorter, &finalists, &all, Correction::Holm)).unwrap();
        assert_ne!(freeze_hash(&holm).unwrap(), freeze_hash(&other).unwrap());
        let mut slower = freeze(&baseline, &finalists, &all, Correction::Holm);
        slower.step_milliseconds_max = 2501;
        assert_ne!(
            freeze_hash(&holm).unwrap(),
            freeze_hash(&manifest(&slower).unwrap()).unwrap()
        );
        assert!(canonical(&json!({"x": 0.5})).is_err());
        assert_eq!(alpha_text(0.05).unwrap(), "0.05");
        assert!(alpha_text(1.0).is_err() && alpha_text(f64::NAN).is_err());
    }

    /// `11d`, High: group identity changed the clusters without changing the freeze. A grouped
    /// Sealed partition has another lock, so another freeze hash.
    #[test]
    fn a_source_group_changes_the_freeze() {
        let all = locks();
        let mut grouped = doc("b/1", "b", &[b'x'; 70]);
        grouped.group = Some("source".to_owned());
        let regrouped = (all.0.clone(), all.1.clone(), lock(SEALED, &[grouped]));
        let (baseline, finalists) = (run('b', 4, 4), [run('a', 4, 4)]);
        let one = manifest(&freeze(&baseline, &finalists, &all, Correction::Holm)).unwrap();
        let two = manifest(&freeze(&baseline, &finalists, &regrouped, Correction::Holm)).unwrap();
        assert_ne!(freeze_hash(&one).unwrap(), freeze_hash(&two).unwrap());
    }

    #[test]
    fn a_freeze_refuses_auto_and_repeated_finalists() {
        let all = locks();
        let baseline = run('b', 4, 4);
        let twice = [run('a', 4, 4), run('a', 4, 4)];
        for (backend, finalists) in [
            ("python", &twice[..]),
            ("auto", &twice[..1]),
            ("python", &[][..]),
        ] {
            let mut frozen = freeze(&baseline, finalists, &all, Correction::Holm);
            frozen.backend = backend;
            assert!(manifest(&frozen).is_err());
        }
        let mut frozen = freeze(&baseline, &twice[..1], &all, Correction::Holm);
        frozen.step_milliseconds_max = 0;
        assert!(manifest(&frozen).is_err());
    }

    fn requested_genome() -> Value {
        json!({"arch": {"n_layer": 1}, "optim": {"name": "adamw", "lr": 0.001},
               "data": {"curriculum": {"a": 1.0, "b": 3.0}}})
    }

    fn echoed_genome() -> Value {
        json!({"schema_version": 1,
               "arch": {"n_layer": 1, "d_model": 32, "mlp_ratio": 2.0, "seq_len": 64},
               "optim": {"name": "adamw", "lr": 0.001, "muon_momentum": 0.95, "muon_ns_steps": 5},
               "schedule": {"name": "cosine", "warmup_frac": 0.0, "min_lr_ratio": 0.1,
                            "wsd_decay_frac": 0.2},
               "data": {"batch_size": 16, "curriculum": {"a": 0.25, "b": 0.75}}})
    }

    /// Tokens of one step of the fixture, as `engine.train` counts them for the python backend:
    /// `min(batch_size, 4) * min(seq_len, 8) = 4 * 8` of the genome's `16 * 64` (P5-C2a-fix4 #11).
    const STEP_TOKENS: u64 = 32;

    /// A receipt as `runner.op_train_rung` writes it: the measured and the ranked BPB are the
    /// Inner evaluation's, over every Inner byte, and `tokens_seen = steps * tokens_per_step`
    /// (P5-C2a-fix3 #11: the BPB, the scored bytes and the tokens were not reconciled).
    fn trial_receipt(verdict: &str, bpb: Option<f64>, steps: u64) -> Value {
        let (fit, inner, _) = locks();
        let genome = echoed_genome();
        let exact = genome_exact(&genome).unwrap();
        let accepted = verdict == "accepted";
        let inner_eval = bpb.map_or(Value::Null, |b| {
            json!({"bpb": b, "perplexity": b.exp2(), "nll_nats_per_byte": b * std::f64::consts::LN_2,
                   "scored_bytes": inner.bytes, "problems": []})
        });
        signed(json!({
            "schema_version": 1,
            "receipt": "pretrain_trial",
            "worker": {"kind": "pretrain_runner", "version": "0.1.0", "code_hash": "d".repeat(64)},
            "libraries": ["python=3.12"],
            "rung": 0,
            "seed": 5,
            "genome": {"genome": genome, "fingerprint": {"exact": exact}},
            "budget": {"wall_seconds": null, "max_steps": 12, "schedule_steps": 12,
                       "wall_ceiling_seconds": 30.0, "step_seconds_ceiling": 2.0,
                       "memory_bytes_ceiling": 1000, "eval_every": 0},
            "eval_protocol": {"protocol": EVAL_PROTOCOL, "window": 32},
            "audit_policy": {"ngram_bytes": 50, "tolerance": 0.0, "certified": true},
            "corpus": {"fit": fit, "inner_holdout": inner},
            "train": {"status": if accepted { "ok" } else { "diverged" }, "backend": "python",
                      "steps": steps, "tokens_seen": steps * STEP_TOKENS,
                      "tokens_per_step": STEP_TOKENS, "wall_seconds": 0.5,
                      "step_seconds_max": 0.1, "peak_memory_bytes": 100},
            "pinned_steps": steps,
            "schedule_steps": 12,
            "freeze_entry": if accepted {
                json!({"exact": exact, "steps": steps, "schedule_steps": 12})
            } else {
                Value::Null
            },
            "inner_eval": inner_eval,
            "assessment": {"verdict": verdict, "reward": if accepted { 0.5 } else { -0.1 },
                           "bpb": bpb, "measured_bpb": bpb, "integrity": [], "failures": []},
            "reward": if accepted { 0.5 } else { -0.1 },
        }))
    }

    fn expect<'a>(
        fit: &'a CorpusLock,
        inner: &'a CorpusLock,
        code: &'a str,
        genome: &'a Value,
    ) -> TrialExpect<'a> {
        TrialExpect {
            rung: 0,
            seed: 5,
            backend: "python",
            code_hash: code,
            genome,
            fit,
            inner,
            max_steps: 12,
            wall_seconds: 30.0,
            step_seconds_max: 2.0,
            memory_bytes_max: 1000,
        }
    }

    /// Changes one field of a valid accepted receipt and signs it again, so only that field can
    /// be the reason for a refusal.
    fn edited(edit: impl FnOnce(&mut Value)) -> Value {
        let mut receipt = trial_receipt("accepted", Some(2.5), 12);
        edit(&mut receipt);
        signed(receipt)
    }

    /// `11c`, High: a failed trial must never rank, advance or become the baseline.
    #[test]
    fn only_accepted_trials_carry_a_bpb() {
        let (fit, inner, _) = locks();
        let code = "d".repeat(64);
        let genome = requested_genome();
        let expect = expect(&fit, &inner, &code, &genome);
        let ok = trial(trial_receipt("accepted", Some(2.5), 12), &expect).unwrap();
        assert!(ok.accepted());
        assert_eq!(ok.bpb, Some(2.5));
        let failed = trial(trial_receipt("failed", None, 12), &expect).unwrap();
        assert!(!failed.accepted() && failed.bpb.is_none());
        // A failed trial that still claims a BPB, an accepted one without, an unknown verdict.
        for bad in [
            trial_receipt("failed", Some(2.0), 12),
            trial_receipt("accepted", None, 12),
            trial_receipt("passed", Some(2.0), 12),
        ] {
            assert!(trial(bad, &expect).is_err());
        }
        // A receipt for other locks, another backend or other code.
        assert!(
            trial(
                edited(|r| r["corpus"]["fit"]["hash"] = json!("0".repeat(64))),
                &expect
            )
            .is_err()
        );
        assert!(trial(edited(|r| r["train"]["backend"] = json!("numpy")), &expect).is_err());
        let other_code = TrialExpect {
            code_hash: "f",
            ..expect
        };
        assert!(trial(trial_receipt("accepted", Some(2.5), 12), &other_code).is_err());
        // Another budget than the one sent, or an accepted trial that broke the one it had.
        assert!(
            trial(
                edited(|r| r["budget"]["wall_ceiling_seconds"] = json!(3000.0)),
                &expect
            )
            .is_err()
        );
        assert!(
            trial(
                edited(|r| r["train"]["wall_seconds"] = json!(31.0)),
                &expect
            )
            .is_err()
        );
        assert!(
            trial(
                edited(|r| r["train"]["peak_memory_bytes"] = json!(1001)),
                &expect
            )
            .is_err()
        );
        // A non-finite number cannot even be written: the reward must be a finite number.
        assert!(trial(edited(|r| r["reward"] = Value::Null), &expect).is_err());
    }

    /// `11e`: a receipt with a null or stale digest, a negative wall time, an omitted slowest
    /// step, a horizon other than the budget's, steps it did not train, a genome other than the
    /// requested one or an `exact` that its genome does not hash to, or a relaxed audit, is
    /// refused.
    #[test]
    fn every_measurement_and_digest_of_a_trial_is_reconciled() {
        let (fit, inner, _) = locks();
        let code = "d".repeat(64);
        let genome = requested_genome();
        let expect = expect(&fit, &inner, &code, &genome);
        let mut unsigned = trial_receipt("accepted", Some(2.5), 12);
        unsigned["receipt_hash"] = Value::Null;
        assert!(trial(unsigned, &expect).is_err());
        let mut stale = trial_receipt("accepted", Some(2.5), 12);
        stale["train"]["tokens_seen"] = json!(11);
        assert!(trial(stale, &expect).is_err());
        let refused: [Edit; 11] = [
            Box::new(|r| r["train"]["wall_seconds"] = json!(-1.0)),
            Box::new(|r| r["train"]["step_seconds_max"] = Value::Null),
            Box::new(|r| r["train"]["step_seconds_max"] = json!(2.5)),
            Box::new(|r| r["schedule_steps"] = json!(500)),
            Box::new(|r| r["pinned_steps"] = json!(11)),
            Box::new(|r| r["genome"]["fingerprint"]["exact"] = json!("c".repeat(64))),
            Box::new(|r| r["genome"]["genome"]["optim"]["lr"] = json!(0.002)),
            Box::new(|r| r["genome"]["genome"]["data"]["curriculum"] = json!({"a": 0.5, "b": 0.5})),
            Box::new(|r| {
                r["audit_policy"] =
                    json!({"ngram_bytes": 4096, "tolerance": 0.0, "certified": false})
            }),
            Box::new(|r| r["audit_policy"]["certified"] = json!(false)),
            Box::new(|r| r["train"]["tokens_seen"] = json!(0)),
        ];
        for (index, edit) in refused.into_iter().enumerate() {
            let receipt = edited(|r| {
                edit(r);
                // Keep `exact` consistent with an edited genome, so the binding is what fails.
                if index == 6 || index == 7 {
                    let exact = genome_exact(&r["genome"]["genome"]).unwrap();
                    r["genome"]["fingerprint"]["exact"] = json!(exact);
                    r["freeze_entry"]["exact"] = json!(exact);
                }
            });
            assert!(
                trial(receipt, &expect).is_err(),
                "edit {index} was accepted"
            );
        }
        // A failed trial still reports its measurements.
        let mut failed = trial_receipt("failed", None, 3);
        failed["train"]["wall_seconds"] = Value::Null;
        assert!(trial(signed(failed), &expect).is_err());
    }

    /// P5-C2a-fix3 #11: a ranked BPB of 2.5 when the Inner evaluation measured 3.0, and 12
    /// completed steps with 10 tokens, were accepted. The ranked BPB is the measured Inner BPB
    /// of every Inner byte, an accepted trial completed exactly its steps, and the tokens add up.
    #[test]
    fn fix3_11_the_ranked_bpb_steps_and_tokens_are_reconciled() {
        let (fit, inner, _) = locks();
        let code = "d".repeat(64);
        let genome = requested_genome();
        let expect = expect(&fit, &inner, &code, &genome);
        let honest = trial(trial_receipt("accepted", Some(2.5), 12), &expect).unwrap();
        assert_eq!(
            (honest.bpb, honest.train.steps, honest.train.tokens_seen),
            (Some(2.5), 12, 12 * STEP_TOKENS)
        );
        let refused: [Edit; 13] = [
            // Ranked 2.5, measured 3.0: in the evaluation, the assessment, or both.
            Box::new(|r| r["inner_eval"]["bpb"] = json!(3.0)),
            Box::new(|r| r["assessment"]["measured_bpb"] = json!(3.0)),
            Box::new(|r| {
                r["inner_eval"]["bpb"] = json!(3.0);
                r["assessment"]["measured_bpb"] = json!(3.0);
            }),
            Box::new(|r| r["inner_eval"] = Value::Null),
            // Not every Inner byte scored, or a scoring problem.
            Box::new(|r| r["inner_eval"]["scored_bytes"] = json!(4)),
            Box::new(|r| r["inner_eval"]["problems"] = json!(["coverage"])),
            // 12 completed steps with 10 tokens, however the step size is stated.
            Box::new(|r| {
                r["train"]["tokens_seen"] = json!(10);
                r["train"]["tokens_per_step"] = json!(0);
            }),
            Box::new(|r| {
                r["train"]["tokens_seen"] = json!(10);
                r["train"]["tokens_per_step"] = json!(1);
            }),
            Box::new(|r| r["train"]["tokens_seen"] = json!(10)),
            // A step of zero tokens, or of more than `batch_size * seq_len`.
            Box::new(|r| {
                r["train"]["tokens_seen"] = json!(0);
                r["train"]["tokens_per_step"] = json!(0);
            }),
            Box::new(|r| {
                r["train"]["tokens_seen"] = json!(12 * 1025);
                r["train"]["tokens_per_step"] = json!(1025);
            }),
            Box::new(|r| r["train"]["tokens_per_step"] = Value::Null),
            // 11 of the 12 steps it was given, told consistently everywhere else.
            Box::new(|r| {
                r["train"]["steps"] = json!(11);
                r["train"]["tokens_seen"] = json!(11 * STEP_TOKENS);
                r["pinned_steps"] = json!(11);
                r["freeze_entry"]["steps"] = json!(11);
            }),
        ];
        for (index, edit) in refused.into_iter().enumerate() {
            assert!(
                trial(edited(edit), &expect).is_err(),
                "edit {index} was accepted"
            );
        }
        // A failed trial's tokens must add up too, and its measured BPB, kept out of the
        // ranking, must still be the evaluation's.
        let mut failed = trial_receipt("failed", None, 12);
        assert!(trial(failed.clone(), &expect).is_ok());
        failed["train"]["tokens_seen"] = json!(10);
        assert!(trial(signed(failed), &expect).is_err());
        let mut empty = trial_receipt("failed", None, 12);
        empty["train"]["tokens_seen"] = json!(0);
        empty["train"]["tokens_per_step"] = json!(0);
        assert!(trial(signed(empty), &expect).is_err());
        let mut measured = trial_receipt("failed", None, 12);
        measured["assessment"]["measured_bpb"] = json!(2.5);
        assert!(trial(signed(measured), &expect).is_err());
        // `rejected_integrity` is the worker's own verdict on bad accounting: kept, never ranked.
        let mut rejected = trial_receipt("rejected_integrity", None, 12);
        rejected["train"]["tokens_seen"] = json!(10);
        rejected["assessment"]["integrity"] = json!(["accounting_tokens"]);
        let rejected = trial(signed(rejected), &expect).unwrap();
        assert!(!rejected.accepted() && rejected.bpb.is_none());
    }

    /// P5-C2a-fix4 #11: any positive count up to `batch_size * seq_len` per step was accepted,
    /// so a python trial of the fixture's genome could report 16 tokens a step where
    /// `engine.train` counts 32. Each completed step must have exactly the tokens its backend
    /// trains on for the genome: `min(16, 4) * min(64, 8) = 32` for the python backend, and
    /// `16 * 64 = 1024` for numpy, mlx and torch.
    #[test]
    fn fix4_11_each_step_has_exactly_the_tokens_of_its_backend() {
        let (fit, inner, _) = locks();
        let code = "d".repeat(64);
        let genome = requested_genome();
        let python = expect(&fit, &inner, &code, &genome);
        assert_eq!(step_tokens("python", 16, 64), Some(STEP_TOKENS));
        assert_eq!(step_tokens("python", 2, 6), Some(12));
        assert_eq!(step_tokens("numpy", 16, 64), Some(1024));
        assert_eq!(step_tokens("auto", 16, 64), None);
        assert!(trial(trial_receipt("accepted", Some(2.5), 12), &python).is_ok());
        let steps = |per_step: u64| {
            edited(move |r| {
                r["train"]["tokens_seen"] = json!(12 * per_step);
                r["train"]["tokens_per_step"] = json!(per_step);
            })
        };
        // Under-reported (Astra's 16 of 32, and one short), over-reported, and every position
        // of the batch, which the python backend does not train on.
        for per_step in [16, 31, 1, 33, 1024] {
            assert!(trial(steps(per_step), &python).is_err(), "{per_step}");
        }
        // The same counts on a backend that trains on the whole batch.
        let numpy = TrialExpect {
            backend: "numpy",
            ..python
        };
        let on_numpy = |per_step: u64| {
            edited(move |r| {
                r["train"]["backend"] = json!("numpy");
                r["train"]["tokens_seen"] = json!(12 * per_step);
                r["train"]["tokens_per_step"] = json!(per_step);
            })
        };
        assert!(trial(on_numpy(1024), &numpy).is_ok());
        for per_step in [32, 1023, 1025] {
            assert!(
                trial(on_numpy(per_step), &numpy).is_err(),
                "numpy {per_step}"
            );
        }
        // A failed trial is held to the same count; only `rejected_integrity` may disagree.
        let mut failed = trial_receipt("failed", None, 12);
        failed["train"]["tokens_seen"] = json!(12 * 16);
        failed["train"]["tokens_per_step"] = json!(16);
        assert!(trial(signed(failed), &python).is_err());
    }

    fn sealed_receipt(manifest: &Value, freeze: &str, source: u64, rows: Vec<Value>) -> Value {
        let accepted = json!({"status": "ok", "steps": 4, "verdict": "accepted",
                              "integrity": [], "failures": [], "loss_digest": "x"});
        signed(json!({
            "schema_version": 1,
            "receipt": "pretrain_sealed",
            "worker": {"kind": "pretrain_runner", "version": "0.1.0", "code_hash": "d".repeat(64)},
            "libraries": [],
            "freeze_hash": freeze,
            "manifest": manifest,
            "seed": manifest["seed"],
            "backend": manifest["backend"],
            "eval_protocol": {"protocol": EVAL_PROTOCOL, "window": 32},
            "locks": manifest["locks"],
            "audits": {
                "fit:inner_holdout": {"contaminated_bytes": 0, "empty": false},
                "fit:sealed_vault": {"contaminated_bytes": 0, "empty": false},
                "inner_holdout:sealed_vault": {"contaminated_bytes": 0, "empty": false},
            },
            "baseline": {"exact": "b".repeat(64), "steps": 4, "schedule_steps": 4,
                         "train": accepted,
                         "sealed": {"bpb": 3.0, "scored_bytes": 70, "problems": []}},
            "source_clusters": source,
            "finalists": rows,
        }))
    }

    /// The seed of finalist `c` of the frozen `[a, c]`: `op_evaluate_sealed` tests finalist `i`
    /// with the manifest seed (7) plus `i`.
    fn seed_of(c: char) -> u64 {
        7 + u64::from(c == 'c')
    }

    /// A row as the worker writes it for `source` independent clusters (`paired_cluster_test`):
    /// equal per-cluster differences that add up to the Sealed effect over the 70 Sealed bytes.
    fn row(c: char, bpb: Option<f64>, source: u64) -> Value {
        let clusters = source.min(256);
        let total = bpb.map_or(0.0, |b| (3.0 - b) * 70.0);
        with_deltas(
            c,
            bpb,
            source,
            &vec![total / clusters as f64; clusters as usize],
        )
    }

    /// A row whose comparison carries `deltas`, with the counts, the effect and the p-value they
    /// give (P5-C2a-fix3 #10: the fixture claimed half the clusters positive, and any p).
    fn with_deltas(c: char, bpb: Option<f64>, source: u64, deltas: &[f64]) -> Value {
        let clusters = source.min(256);
        let tested = clusters >= 8;
        let (method, replicates, p) = match (tested, clusters <= 16) {
            (false, _) => (Value::Null, 0, 1.0),
            (true, true) => (
                json!("sign_flip_exact"),
                1u64 << clusters,
                exact_sign_flip(deltas),
            ),
            (true, false) => (
                json!("sign_flip_monte_carlo"),
                10_000,
                monte_carlo_sign_flip(deltas, 10_000, seed_of(c)),
            ),
        };
        json!({
            "exact": c.to_string().repeat(64), "steps": 4, "schedule_steps": 4,
            "status": "ok",
            "train": {"status": "ok", "steps": 4, "verdict": "accepted", "integrity": [],
                      "failures": [], "loss_digest": "x"},
            "sealed": {"bpb": bpb, "scored_bytes": 70, "problems": []},
            "comparison": {"status": if tested { "tested" } else { "insufficient_clusters" },
                           "method": method,
                           "delta_bpb": fsum(deltas) / 70.0,
                           "ci95": null, "p_value": p,
                           "clusters": clusters, "source_clusters": source,
                           "positive_clusters": deltas.iter().filter(|d| **d > 0.0).count(),
                           "nonzero_clusters": deltas.iter().filter(|d| **d != 0.0).count(),
                           "cluster_deltas": deltas,
                           "replicates": replicates,
                           "ci_replicates": if tested { 2000 } else { 0 },
                           "test": "cluster_sign_flip.v1", "null": "symmetric"},
            "p_value": p, "certifiable": tested,
        })
    }

    /// The same row, claiming the p-value `p`.
    fn claiming(mut row: Value, p: f64) -> Value {
        row["p_value"] = json!(p);
        row["comparison"]["p_value"] = json!(p);
        row
    }

    struct Case {
        manifest: Value,
        freeze: String,
        baseline: FrozenRun,
        finalists: [FrozenRun; 2],
    }

    fn case() -> Case {
        let all = locks();
        let baseline = run('b', 4, 4);
        let finalists = [run('a', 4, 4), run('c', 4, 4)];
        let manifest = manifest(&freeze(&baseline, &finalists, &all, Correction::Holm)).unwrap();
        let freeze = hex(&freeze_hash(&manifest).unwrap());
        Case {
            manifest,
            freeze,
            baseline,
            finalists,
        }
    }

    impl Case {
        fn check(&self, receipt: Value, source: u64) -> anyhow::Result<Sealed> {
            sealed(
                receipt,
                &self.manifest,
                &self.freeze,
                &self.baseline,
                &self.finalists,
                &"d".repeat(64),
                source,
            )
        }

        fn rows(&self, rows: Vec<Value>, source: u64) -> anyhow::Result<Sealed> {
            self.check(
                sealed_receipt(&self.manifest, &self.freeze, source, rows),
                source,
            )
        }
    }

    // `(1 + b) / 10001` with `b = 0`: every cluster gained, so no random pattern is as extreme.
    const P_MC: f64 = 1.0 / 10_001.0;

    #[test]
    fn a_sealed_receipt_must_answer_the_frozen_experiment_exactly() {
        let c = case();
        let good = c
            .rows(vec![row('a', Some(2.8), 40), row('c', Some(3.5), 40)], 40)
            .unwrap();
        assert_eq!(good.baseline_bpb, 3.0);
        assert_eq!(good.rows[0].p_test, P_MC);
        // Worse than the baseline on the Vault: p = 1 before the correction.
        assert_eq!(good.rows[1].p_test, 1.0);
        // Wrong order, a missing row, p out of range, a non-certifiable row with p < 1, no BPB.
        let mut uncertified = claiming(row('a', Some(2.8), 40), 0.01);
        uncertified["certifiable"] = json!(false);
        for rows in [
            vec![row('c', Some(2.8), 40), row('a', Some(2.8), 40)],
            vec![row('a', Some(2.8), 40)],
            vec![
                claiming(row('a', Some(2.8), 40), 0.0),
                row('c', Some(2.8), 40),
            ],
            vec![
                claiming(row('a', Some(2.8), 40), 1.5),
                row('c', Some(2.8), 40),
            ],
            vec![uncertified, row('c', Some(2.8), 40)],
            vec![row('a', None, 40), row('c', Some(2.8), 40)],
        ] {
            assert!(c.rows(rows, 40).is_err());
        }
        // A missing baseline BPB is an error, not infinity.
        let mut receipt = sealed_receipt(
            &c.manifest,
            &c.freeze,
            40,
            vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)],
        );
        receipt["baseline"]["sealed"]["bpb"] = Value::Null;
        assert!(c.check(signed(receipt), 40).is_err());
        // A contaminated pair, another freeze.
        let mut receipt = sealed_receipt(
            &c.manifest,
            &c.freeze,
            40,
            vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)],
        );
        receipt["audits"]["inner_holdout:sealed_vault"]["contaminated_bytes"] = json!(50);
        assert!(c.check(signed(receipt), 40).is_err());
        let receipt = sealed_receipt(
            &c.manifest,
            &"0".repeat(64),
            40,
            vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)],
        );
        assert!(c.check(receipt, 40).is_err());
    }

    /// `11e`, Critical: "1 sealed doc, 40 clusters, p = 0.0001" was accepted. The core counts
    /// the independent clusters of the Sealed lock itself, and the method, replicate grid, effect,
    /// scored bytes and replay gates must all follow from that count.
    #[test]
    fn the_cluster_count_method_grid_and_effect_are_the_cores_own() {
        let c = case();
        // The worker claims 40 clusters; the Sealed partition has one document.
        let claimed = vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)];
        assert!(c.rows(claimed, 1).is_err());
        let receipt = sealed_receipt(
            &c.manifest,
            &c.freeze,
            40,
            vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)],
        );
        assert!(c.check(receipt, 1).is_err());
        // With one cluster nothing is certifiable, and the receipt that says so is accepted.
        let honest = c
            .rows(vec![row('a', Some(2.8), 1), row('c', Some(2.9), 1)], 1)
            .unwrap();
        assert!(
            honest
                .rows
                .iter()
                .all(|r| !r.certifiable && r.p_test == 1.0)
        );
        // Exact below 17 clusters: p must be k / 2^G.
        assert!(
            c.rows(vec![row('a', Some(2.8), 12), row('c', Some(2.9), 12)], 12)
                .is_ok()
        );
        assert!(
            c.rows(
                vec![
                    claiming(row('a', Some(2.8), 12), 1e-4),
                    row('c', Some(2.9), 12)
                ],
                12
            )
            .is_err()
        );
        // Monte Carlo: p must be k / 10001; 1e-4 is not.
        assert!(
            c.rows(
                vec![
                    claiming(row('a', Some(2.8), 40), 1e-4),
                    row('c', Some(2.9), 40)
                ],
                40
            )
            .is_err()
        );
        let edits: [Rewrite; 14] = [
            Box::new(|r| r["comparison"]["method"] = json!("sign_flip_exact")),
            Box::new(|r| r["comparison"]["replicates"] = json!(99)),
            Box::new(|r| r["comparison"]["ci_replicates"] = json!(99)),
            Box::new(|r| r["comparison"]["clusters"] = json!(39)),
            Box::new(|r| r["comparison"]["positive_clusters"] = json!(41)),
            Box::new(|r| r["comparison"]["delta_bpb"] = json!(0.9)),
            Box::new(|r| r["sealed"]["scored_bytes"] = json!(69)),
            Box::new(|r| r["train"]["failures"] = json!(["divergence"])),
            // P5-C2a-fix3 #10: counts, differences and effect that do not follow from each other.
            Box::new(|r| r["comparison"]["positive_clusters"] = json!(20)),
            Box::new(|r| r["comparison"]["nonzero_clusters"] = json!(39)),
            Box::new(|r| r["comparison"]["cluster_deltas"] = json!(vec![0.35; 39])),
            Box::new(|r| r["comparison"]["cluster_deltas"] = json!(vec![0.35; 257])),
            Box::new(|r| r["comparison"]["cluster_deltas"][3] = json!(1e301)),
            Box::new(|r| r["comparison"]["cluster_deltas"][3] = json!(0.36)),
        ];
        for (index, edit) in edits.iter().enumerate() {
            let mut first = row('a', Some(2.8), 40);
            edit(&mut first);
            assert!(
                c.rows(vec![first, row('c', Some(2.9), 40)], 40).is_err(),
                "edit {index} was accepted"
            );
        }
        // `11d`, High: the replayed baseline must pass every gate too.
        let mut receipt = sealed_receipt(
            &c.manifest,
            &c.freeze,
            40,
            vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)],
        );
        receipt["baseline"]["train"]["verdict"] = json!("failed");
        assert!(c.check(signed(receipt), 40).is_err());
        // An unsigned or stale Sealed receipt.
        let mut receipt = sealed_receipt(
            &c.manifest,
            &c.freeze,
            40,
            vec![row('a', Some(2.8), 40), row('c', Some(2.9), 40)],
        );
        receipt["receipt_hash"] = Value::Null;
        assert!(c.check(receipt, 40).is_err());
    }

    /// P5-C2a-fix3 #10, Critical: the core took the worker's sign-flip p-value on trust, so "6 of
    /// 12 clusters positive, exact p = 1/4096" passed, 1/4096 being on the exact grid. The row
    /// now carries its 12 differences: only when all 12 are gains is the observed pattern the
    /// only one as extreme as itself.
    #[test]
    fn fix3_10_six_positive_of_twelve_clusters_never_give_one_in_4096() {
        let c = case();
        // Six gains and six losses that add up to the effect: 0.2 bit/byte over 70 bytes.
        let six = [
            3.0, 3.0, 3.0, 3.0, 3.0, 3.0, -1.0, -1.0, -1.0, -0.5, -0.25, -0.25,
        ];
        let lie = claiming(with_deltas('a', Some(2.8), 12, &six), 1.0 / 4096.0);
        assert_eq!(lie["comparison"]["positive_clusters"], 6);
        assert!(Grid::new(12).on_grid(1.0 / 4096.0));
        assert!(c.rows(vec![lie, row('c', Some(2.9), 12)], 12).is_err());
        let mut recounted = claiming(with_deltas('a', Some(2.8), 12, &six), 1.0 / 4096.0);
        recounted["comparison"]["positive_clusters"] = json!(12);
        assert!(
            c.rows(vec![recounted, row('c', Some(2.9), 12)], 12)
                .is_err()
        );
        // What these differences do give, by brute force over every flipped set (the sums are
        // exact in binary): 130 / 4096. With it, the row is accepted.
        let brute = (0u32..1 << 12)
            .filter(|mask| {
                let flipped = (0..12).filter(|j| (mask >> j) & 1 == 1);
                flipped.map(|j| six[j]).sum::<f64>() <= 0.0
            })
            .count();
        assert_eq!(brute, 130);
        assert_eq!(exact_sign_flip(&six), 130.0 / 4096.0);
        let honest = c
            .rows(
                vec![
                    with_deltas('a', Some(2.8), 12, &six),
                    row('c', Some(2.9), 12),
                ],
                12,
            )
            .unwrap();
        assert_eq!(honest.rows[0].p_test, 130.0 / 4096.0);
        // Twelve gains do give 1/4096. Eight gains and four zeros give at best 1/2^8: a zero
        // cluster changes nothing under either sign.
        let twelve = c
            .rows(vec![row('a', Some(2.8), 12), row('c', Some(2.9), 12)], 12)
            .unwrap();
        assert_eq!(twelve.rows[0].p_test, 1.0 / 4096.0);
        let mut eight = vec![1.75; 8];
        eight.extend([0.0; 4]);
        let zeros = with_deltas('a', Some(2.8), 12, &eight);
        assert_eq!(zeros["comparison"]["nonzero_clusters"], 8);
        assert_eq!(zeros["p_value"], json!(1.0 / 256.0));
        let lie = claiming(zeros.clone(), 1.0 / 4096.0);
        assert!(c.rows(vec![lie, row('c', Some(2.9), 12)], 12).is_err());
        assert!(c.rows(vec![zeros, row('c', Some(2.9), 12)], 12).is_ok());
    }

    /// P5-C2a-fix3 #10: above 16 clusters the p-value is the worker's Monte Carlo count. The core
    /// draws the same stream, `SplitMix64.derive(seed + i, "sealed-sign-flip")`, and counts again:
    /// a p-value one replicate off, or the count of another finalist's stream, is refused.
    #[test]
    fn fix3_10_the_monte_carlo_p_value_is_the_workers_own_stream() {
        let c = case();
        // 14 losses of 0.5 and 26 gains, adding up to 14 bits over the 70 bytes.
        let mixed: Vec<f64> = (0..40)
            .map(|i| if i % 3 == 0 { -0.5 } else { 21.0 / 26.0 })
            .collect();
        let p = monte_carlo_sign_flip(&mixed, REPLICATES, 7);
        let k = (p * 10_001.0).round();
        assert!(
            k > 1.0 && k < 10_001.0,
            "a p-value strictly inside the grid: {k}"
        );
        let honest = c
            .rows(
                vec![
                    with_deltas('a', Some(2.8), 40, &mixed),
                    row('c', Some(2.9), 40),
                ],
                40,
            )
            .unwrap();
        assert_eq!(honest.rows[0].p_test, p);
        for other in [(k - 1.0) / 10_001.0, (k + 1.0) / 10_001.0] {
            let lie = claiming(with_deltas('a', Some(2.8), 40, &mixed), other);
            assert!(c.rows(vec![lie, row('c', Some(2.9), 40)], 40).is_err());
        }
        let theirs = monte_carlo_sign_flip(&mixed, REPLICATES, 8);
        assert_ne!(theirs, p);
        let lie = claiming(with_deltas('a', Some(2.8), 40, &mixed), theirs);
        assert!(c.rows(vec![lie, row('c', Some(2.9), 40)], 40).is_err());
    }

    /// `math.fsum` vectors of CPython's `test_math`: the effect is the worker's exact sum,
    /// rounded once, bit for bit.
    #[test]
    fn fix3_10_exact_sums_round_as_math_fsum() {
        let two = |n: i32| 2f64.powi(n);
        let harmonic: Vec<f64> = (1..=1000).map(|n| 1.0 / f64::from(n)).collect();
        let alternating: Vec<f64> = (1..=1000)
            .map(|n| (if n % 2 == 0 { 1.0 } else { -1.0 }) / f64::from(n))
            .collect();
        let cases: [(Vec<f64>, f64); 9] = [
            (vec![], 0.0),
            (vec![1e100, 1.0, -1e100, 1e-100, 1e50, -1.0, -1e50], 1e-100),
            (vec![two(53), -0.5, -two(-54)], two(53) - 1.0),
            (vec![two(53), 1.0, two(-100)], two(53) + 2.0),
            (vec![two(53) + 10.0, 1.0, two(-100)], two(53) + 12.0),
            (vec![two(53) - 4.0, 0.5, two(-54)], two(53) - 3.0),
            (vec![1e16, 1.0, 1e-16], 10_000_000_000_000_002.0),
            (harmonic, f64::from_bits(0x401d_f11f_45f4_e61a)),
            (alternating, f64::from_bits(0xbfe6_2a2a_f1bd_3624)),
        ];
        for (values, want) in cases {
            assert_eq!(fsum(&values).to_bits(), want.to_bits(), "{values:?}");
        }
        // The sign of a sum that rounding would lose is still exact.
        let tiny = f64::from_bits(1);
        for (values, at_most_zero) in [
            (vec![1e16, 1.0, -1e16], false),
            (vec![1e16, -1.0, -1e16], true),
            (vec![1e-300, -1e-300], true),
            (vec![tiny], false),
            (vec![two(60), tiny, -two(60)], false),
            (vec![], true),
        ] {
            assert_eq!(sums_to_at_most_zero(&values), at_most_zero, "{values:?}");
        }
    }

    /// P5-C2a-fix3 #10: the core recomputes, bit for bit, what `eval_gate.paired_cluster_test` of
    /// the worker reports: exact and Monte Carlo, ties, zeros, differences from 1e-300 to 1e16
    /// that no rounded sum could order, clusters merged above 256, and too few clusters.
    #[tokio::test]
    async fn fix3_10_the_core_recomputes_the_workers_sign_flip_tests() {
        let script = r#"
import sys, json
sys.path.insert(0, sys.argv[1])
from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner._util import SplitMix64
rng = SplitMix64(5)
pool = [1e16, -1e16, 1.0, -0.5, -0.5, 3.0, -3.0, 1e-300, 2.0**-60, -(2.0**-60), 7.0, -7.0]
out = []
for g, seed, kind in [(5, 1, 0), (8, 2, 0), (12, 3, 1), (16, 4, 2), (12, 5, 4), (17, 6, 0),
                      (24, 7, 4), (40, 8, 1), (64, 9, 3), (300, 10, 2)]:
    sizes = [50 + rng.below(400) for _ in range(g)]
    base = [0.0 if kind == 4 else 1000.0 + 10.0 * i + rng.random() for i in range(g)]
    diffs = []
    for i in range(g):
        if kind == 1:
            d = [0.0, 2.5, 2.5, -2.5][i % 4]
        elif kind == 2:
            d = (rng.random() - 0.45) * 10.0 ** (rng.below(13) - 9)
        elif kind == 3:
            d = rng.random() - 0.3 if i % 21 == 0 else 0.0
        elif kind == 4:
            d = pool[i % 12] * (1 + i // 12)
        else:
            d = (rng.random() - 0.4) * 10.0
        diffs.append(d)
    keys = tuple(f"c:{i:04d}" for i in range(g))
    scores = lambda bits: V.ClusterScores(keys, tuple(bits), tuple(sizes))
    cand = [b - d for b, d in zip(base, diffs)]
    result = V.paired_cluster_test(scores(cand), scores(base), seed)
    out.append([result.as_dict(), sum(sizes), seed])
print(json.dumps(out))
"#;
        let package =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers/pretrain-runner");
        let package = std::fs::canonicalize(package).unwrap();
        let output = super::super::worker::isolated_python(&package)
            .unwrap()
            .args(["-c", script])
            .arg(&package)
            .stdout(std::process::Stdio::piped())
            .output()
            .await
            .unwrap();
        assert!(output.status.success());
        let cases: Vec<(Value, u64, u64)> = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(cases.len(), 10);
        let mut methods = std::collections::BTreeSet::new();
        for (raw, bytes, seed) in cases {
            let comparison: Comparison = serde_json::from_value(raw.clone()).unwrap();
            let grid = Grid::new(comparison.source_clusters);
            assert!(grid.matches(&comparison), "{raw}");
            assert!(grid.reproduced(&comparison, bytes, seed), "{raw}");
            if grid.tested() {
                let mut lie = comparison;
                let step = if lie.method.as_deref() == Some("sign_flip_exact") {
                    1.0 / (1u64 << lie.clusters) as f64
                } else {
                    1.0 / (REPLICATES + 1) as f64
                };
                lie.p_value = if lie.p_value > 0.5 {
                    lie.p_value - step
                } else {
                    lie.p_value + step
                };
                assert!(!grid.reproduced(&lie, bytes, seed), "{raw}");
                methods.insert(lie.method);
            } else {
                methods.insert(comparison.method);
            }
        }
        assert_eq!(methods.len(), 3, "{methods:?}");
    }

    /// `11e`: BH was applied whatever the run asked for. The frozen method is applied by the
    /// verifier's own code: Holm is stricter than BH, BY stricter still.
    #[test]
    fn the_frozen_correction_is_applied_and_never_replaced_by_bh() {
        let p = [0.01, 0.02, 0.03, 0.5];
        let bh = certify(&p, 0.05, 4, Correction::BenjaminiHochberg).unwrap();
        let holm = certify(&p, 0.05, 4, Correction::Holm).unwrap();
        let by = certify(&p, 0.05, 4, Correction::BenjaminiYekutieli).unwrap();
        assert_eq!(bh, [true, true, true, false]);
        assert_eq!(holm, [true, false, false, false]);
        assert_eq!(by, [false, false, false, false]);
        assert_eq!(
            certify(&[0.001, 0.04, 0.5], 0.05, 3, Correction::BenjaminiHochberg).unwrap(),
            [true, false, false]
        );
        assert!(certify(&[0.0], 0.05, 1, Correction::Holm).is_err());
    }
}
