//! Typed receipts of the worker, the version-2 freeze manifest and the Vault correction
//! (`workers/pretrain-runner/README.md`, `11c` section 1).
//!
//! Nothing here trusts a receipt's shape. A trial that is not `accepted` has no rankable BPB, a
//! Sealed receipt must answer exactly the frozen experiment in the frozen order, and a missing,
//! non-finite or out-of-range number is an error, never a default: there is no infinity
//! fallback and no clamping of p-values.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::corpus::{CorpusLock, FIT, INNER, SEALED, hash_parts};
use crate::{app::hex, cli::Exit, exit::refuse};

pub(super) const FREEZE_SCHEMA: &str = "localrsi.pretrain.freeze.v2";
pub(super) const EVAL_PROTOCOL: &str = "document_windows.v1";
pub(super) const EVAL_WINDOW: u64 = 32;
/// PE-02 of `templates/pretrain-research.yaml`: `n = 50`, tolerance 0.
pub(super) const NGRAM: u64 = 50;
pub(super) const MAX_FINALISTS: usize = 64;
const MIN_CLUSTERS: u64 = 8;
const AUDIT_PAIRS: [&str; 3] = [
    "fit:inner_holdout",
    "fit:sealed_vault",
    "inner_holdout:sealed_vault",
];
const PENALTY_INTEGRITY: f64 = -0.2;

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

#[derive(Debug, Deserialize)]
struct Assessment {
    verdict: String,
    reward: f64,
    bpb: Option<f64>,
    #[serde(default)]
    integrity: Vec<String>,
    #[serde(default)]
    failures: Vec<String>,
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
    corpus: TrialCorpus,
    train: Train,
    pinned_steps: u64,
    schedule_steps: u64,
    freeze_entry: Option<FrozenRun>,
    assessment: Assessment,
    reward: f64,
}

/// What a trial must be about. Anything else in its receipt is an error.
pub(super) struct TrialExpect<'a> {
    pub(super) rung: u64,
    pub(super) seed: u64,
    pub(super) backend: &'a str,
    pub(super) code_hash: &'a str,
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
pub(super) fn trial(raw: Value, expect: &TrialExpect<'_>) -> anyhow::Result<Trial> {
    let bad = || malformed("trial");
    let raw: RawTrial = serde_json::from_value(raw).map_err(|_| bad())?;
    let exact = raw.genome.fingerprint.exact;
    let consistent = raw.schema_version == 1
        && raw.receipt == "pretrain_trial"
        && raw.worker.kind == "pretrain_runner"
        && raw.worker.code_hash == expect.code_hash
        && raw.rung == expect.rung
        && raw.seed == expect.seed
        && is_hex64(&exact)
        && raw.train.backend == expect.backend
        && &raw.corpus.fit == expect.fit
        && &raw.corpus.inner_holdout == expect.inner
        && raw.eval_protocol.protocol == EVAL_PROTOCOL
        && raw.eval_protocol.window == EVAL_WINDOW
        && raw.budget.max_steps == Some(expect.max_steps)
        && raw.budget.schedule_steps == expect.max_steps
        && raw.budget.wall_ceiling_seconds.map(f64::to_bits) == Some(expect.wall_seconds.to_bits())
        && raw.budget.step_seconds_ceiling.map(f64::to_bits)
            == Some(expect.step_seconds_max.to_bits())
        && raw.budget.memory_bytes_ceiling == expect.memory_bytes_max
        && raw.reward.is_finite()
        && (PENALTY_INTEGRITY..=1.0).contains(&raw.reward)
        && raw.assessment.reward.to_bits() == raw.reward.to_bits();
    if !consistent {
        return Err(bad());
    }
    let (bpb, freeze) = match raw.assessment.verdict.as_str() {
        "accepted" => {
            let bpb = finite_nonnegative(raw.assessment.bpb).ok_or_else(bad)?;
            let entry = raw.freeze_entry.ok_or_else(bad)?;
            let ok = entry.exact == exact
                && entry.steps == raw.pinned_steps
                && entry.schedule_steps == raw.schedule_steps
                && entry.steps >= 1
                && raw.train.status == "ok"
                && raw.train.steps == raw.pinned_steps
                && raw.pinned_steps <= expect.max_steps
                && raw
                    .train
                    .wall_seconds
                    .is_some_and(|w| w.is_finite() && w <= expect.wall_seconds)
                && raw
                    .train
                    .step_seconds_max
                    .is_none_or(|s| s.is_finite() && s <= expect.step_seconds_max)
                && raw.train.peak_memory_bytes <= expect.memory_bytes_max
                && raw.assessment.integrity.is_empty()
                && raw.assessment.failures.is_empty();
            if !ok {
                return Err(bad());
            }
            (Some(bpb), Some(entry))
        }
        "failed" | "rejected_integrity" => {
            if raw.assessment.bpb.is_some() || raw.freeze_entry.is_some() {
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
}

pub(super) fn test_settings() -> Value {
    json!({
        "method": "cluster_sign_flip.v1",
        "cluster": "document_content",
        "min_clusters": MIN_CLUSTERS,
        "exact_max_clusters": 16,
        "max_clusters": 256,
        "replicates": 10_000,
        "ci_replicates": 2_000,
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
        },
    }))
}

/// Sorted keys, no whitespace, as `_util.canonical_json`. The manifest holds only integers,
/// strings and null, so both languages print the same bytes; a float is refused.
pub(super) fn canonical(value: &Value) -> anyhow::Result<String> {
    fn write(value: &Value, out: &mut String) -> anyhow::Result<()> {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Value::Number(number) if number.is_f64() => {
                return Err(refuse(
                    Exit::Failure,
                    "a freeze manifest holds no floating-point number",
                ));
            }
            Value::Number(number) => out.push_str(&number.to_string()),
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
}

#[derive(Debug, Deserialize)]
struct SealedScore {
    bpb: Option<f64>,
    #[serde(default)]
    problems: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Comparison {
    status: String,
    delta_bpb: Option<f64>,
    p_value: f64,
    clusters: u64,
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
    pub(super) rows: Vec<SealedResult>,
}

fn score(score: &SealedScore) -> Option<f64> {
    finite_nonnegative(score.bpb).filter(|_| score.problems.is_empty())
}

/// `11c`, High: "Missing baseline BPB becomes infinity. Out-of-range p-values are clamped.
/// Returned rows are not reconciled against frozen identities and counts."
pub(super) fn sealed(
    raw: Value,
    manifest: &Value,
    freeze_hex: &str,
    baseline: &FrozenRun,
    finalists: &[FrozenRun],
    code_hash: &str,
) -> anyhow::Result<Sealed> {
    let bad = || malformed("Sealed");
    let raw: RawSealed = serde_json::from_value(raw).map_err(|_| bad())?;
    let locks_ok = manifest
        .get("locks")
        .and_then(|locks| {
            serde_json::from_value::<BTreeMap<String, CorpusLock>>(locks.clone()).ok()
        })
        .is_some_and(|frozen| frozen == raw.locks && frozen.len() == 3);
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
        && locks_ok
        && audits_ok;
    if !consistent {
        return Err(bad());
    }
    let base = &raw.baseline;
    let baseline_bpb = score(&base.sealed)
        .filter(|_| {
            base.exact == baseline.exact
                && base.steps == baseline.steps
                && base.schedule_steps == baseline.schedule_steps
                && base.train.status == "ok"
                && base.train.steps == baseline.steps
        })
        .ok_or_else(bad)?;
    if raw.finalists.len() != finalists.len() {
        return Err(bad());
    }
    let mut rows = Vec::with_capacity(finalists.len());
    for (row, frozen) in raw.finalists.iter().zip(finalists) {
        let p = row.p_value;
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
            let valid = row.status == "ok"
                && row.train.status == "ok"
                && row.train.steps == frozen.steps
                && bpb.is_some()
                && comparison.status == "tested"
                && comparison.p_value.to_bits() == p.to_bits()
                && comparison.delta_bpb.is_some_and(f64::is_finite)
                && comparison.clusters >= MIN_CLUSTERS;
            if !valid {
                return Err(bad());
            }
            let better = comparison.delta_bpb.is_some_and(|d| d > 0.0)
                && bpb.is_some_and(|b| b < baseline_bpb);
            if better { p } else { 1.0 }
        } else {
            // A row that cannot be certified carries p = 1 (`05` MT-09); anything else lies.
            if p != 1.0 {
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
    Ok(Sealed { baseline_bpb, rows })
}

/// Benjamini-Hochberg at `level` with `denominator` tests. Indexes that are rejected.
pub(super) fn bh(p_values: &[f64], level: f64, denominator: u64) -> Vec<bool> {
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
        for &at in order.iter().take(cutoff + 1) {
            out[at] = true;
        }
    }
    out
}

pub(super) fn freeze_hex(hash: &[u8; 32]) -> String {
    hex(hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::corpus::{Doc, lock};

    fn doc(id: &str, domain: &str, data: &[u8]) -> Doc {
        Doc {
            id: id.to_owned(),
            domain: domain.to_owned(),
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

    /// The value of `eval_gate.freeze_hash(eval_gate.freeze_manifest(...))` for the same input.
    #[test]
    fn the_freeze_hash_matches_the_worker() {
        let (fit, inner, sealed) = locks();
        let (baseline, finalists) = (run('b', 400, 400), [run('a', 412, 500)]);
        let manifest = manifest(&Freeze {
            seed: 7,
            backend: "python",
            baseline: &baseline,
            finalists: &finalists,
            fit: &fit,
            inner: &inner,
            sealed: &sealed,
            memory_bytes_max: 2_147_483_648,
            wall_seconds_max: Some(1200),
        })
        .unwrap();
        assert_eq!(
            hex(&freeze_hash(&manifest).unwrap()),
            "a846b1e452bcc2971f230905d32b81a48c4480b20e961f9f49aad27cb1da63fd"
        );
        // `11c`, High: baseline steps 15 -> 1 kept the freeze hash. Every setting is bound now.
        let shorter = run('b', 1, 400);
        let other = super::manifest(&Freeze {
            seed: 7,
            backend: "python",
            baseline: &shorter,
            finalists: &finalists,
            fit: &fit,
            inner: &inner,
            sealed: &sealed,
            memory_bytes_max: 2_147_483_648,
            wall_seconds_max: Some(1200),
        })
        .unwrap();
        assert_ne!(
            freeze_hash(&manifest).unwrap(),
            freeze_hash(&other).unwrap()
        );
        assert!(canonical(&json!({"x": 0.5})).is_err());
    }

    #[test]
    fn a_freeze_refuses_auto_and_repeated_finalists() {
        let (fit, inner, sealed) = locks();
        let baseline = run('b', 4, 4);
        let twice = [run('a', 4, 4), run('a', 4, 4)];
        for (backend, finalists) in [
            ("python", &twice[..]),
            ("auto", &twice[..1]),
            ("python", &[][..]),
        ] {
            let freeze = Freeze {
                seed: 1,
                backend,
                baseline: &baseline,
                finalists,
                fit: &fit,
                inner: &inner,
                sealed: &sealed,
                memory_bytes_max: 1,
                wall_seconds_max: None,
            };
            assert!(manifest(&freeze).is_err());
        }
    }

    fn trial_receipt(verdict: &str, bpb: Option<f64>, steps: u64) -> Value {
        let (fit, inner, _) = locks();
        let exact = "c".repeat(64);
        let accepted = verdict == "accepted";
        json!({
            "schema_version": 1,
            "receipt": "pretrain_trial",
            "worker": {"kind": "pretrain_runner", "version": "0.1.0", "code_hash": "d".repeat(64)},
            "libraries": ["python=3.12"],
            "rung": 0,
            "seed": 5,
            "genome": {"fingerprint": {"exact": exact}},
            "budget": {"wall_seconds": null, "max_steps": steps, "schedule_steps": steps,
                       "wall_ceiling_seconds": 30.0, "step_seconds_ceiling": 2.0,
                       "memory_bytes_ceiling": 1000, "eval_every": 0},
            "eval_protocol": {"protocol": EVAL_PROTOCOL, "window": 32},
            "corpus": {"fit": fit, "inner_holdout": inner},
            "train": {"status": if accepted { "ok" } else { "diverged" }, "backend": "python",
                      "steps": steps, "tokens_seen": 10, "wall_seconds": 0.5,
                      "step_seconds_max": 0.1, "peak_memory_bytes": 100},
            "pinned_steps": steps,
            "schedule_steps": steps,
            "freeze_entry": if accepted { json!({"exact": exact, "steps": steps, "schedule_steps": steps}) } else { Value::Null },
            "assessment": {"verdict": verdict, "reward": if accepted { 0.5 } else { -0.1 },
                           "bpb": bpb, "measured_bpb": 3.0, "integrity": [], "failures": []},
            "reward": if accepted { 0.5 } else { -0.1 },
            "receipt_hash": "e".repeat(64),
        })
    }

    fn expect<'a>(fit: &'a CorpusLock, inner: &'a CorpusLock, code: &'a str) -> TrialExpect<'a> {
        TrialExpect {
            rung: 0,
            seed: 5,
            backend: "python",
            code_hash: code,
            fit,
            inner,
            max_steps: 12,
            wall_seconds: 30.0,
            step_seconds_max: 2.0,
            memory_bytes_max: 1000,
        }
    }

    /// `11c`, High: a failed trial must never rank, advance or become the baseline.
    #[test]
    fn only_accepted_trials_carry_a_bpb() {
        let (fit, inner, _) = locks();
        let code = "d".repeat(64);
        let ok = trial(
            trial_receipt("accepted", Some(2.5), 12),
            &expect(&fit, &inner, &code),
        )
        .unwrap();
        assert!(ok.accepted());
        assert_eq!(ok.bpb, Some(2.5));
        let failed = trial(
            trial_receipt("failed", None, 12),
            &expect(&fit, &inner, &code),
        )
        .unwrap();
        assert!(!failed.accepted() && failed.bpb.is_none());
        // A failed trial that still claims a BPB, an accepted one without, an unknown verdict.
        for bad in [
            trial_receipt("failed", Some(2.0), 12),
            trial_receipt("accepted", None, 12),
            trial_receipt("passed", Some(2.0), 12),
        ] {
            assert!(trial(bad, &expect(&fit, &inner, &code)).is_err());
        }
        // A receipt for other locks, another backend or other code.
        let mut other = trial_receipt("accepted", Some(2.5), 12);
        other["corpus"]["fit"]["hash"] = json!("0".repeat(64));
        assert!(trial(other, &expect(&fit, &inner, &code)).is_err());
        let mut other = trial_receipt("accepted", Some(2.5), 12);
        other["train"]["backend"] = json!("numpy");
        assert!(trial(other, &expect(&fit, &inner, &code)).is_err());
        assert!(
            trial(
                trial_receipt("accepted", Some(2.5), 12),
                &expect(&fit, &inner, "f")
            )
            .is_err()
        );
        // Another budget than the one sent, or an accepted trial that broke the one it had.
        let mut other = trial_receipt("accepted", Some(2.5), 12);
        other["budget"]["wall_ceiling_seconds"] = json!(3000.0);
        assert!(trial(other, &expect(&fit, &inner, &code)).is_err());
        let mut other = trial_receipt("accepted", Some(2.5), 12);
        other["train"]["wall_seconds"] = json!(31.0);
        assert!(trial(other, &expect(&fit, &inner, &code)).is_err());
        let mut other = trial_receipt("accepted", Some(2.5), 12);
        other["train"]["peak_memory_bytes"] = json!(1001);
        assert!(trial(other, &expect(&fit, &inner, &code)).is_err());
        // A non-finite number cannot even be written: the reward must be a finite number.
        let mut other = trial_receipt("accepted", Some(2.5), 12);
        other["reward"] = Value::Null;
        assert!(trial(other, &expect(&fit, &inner, &code)).is_err());
    }

    fn sealed_receipt(manifest: &Value, freeze: &str, rows: Vec<Value>) -> Value {
        json!({
            "schema_version": 1,
            "receipt": "pretrain_sealed",
            "worker": {"kind": "pretrain_runner", "version": "0.1.0", "code_hash": "d".repeat(64)},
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
                         "train": {"status": "ok", "steps": 4}, "sealed": {"bpb": 3.0, "problems": []}},
            "finalists": rows,
        })
    }

    fn row(c: char, bpb: Option<f64>, p: f64, certifiable: bool) -> Value {
        json!({
            "exact": c.to_string().repeat(64), "steps": 4, "schedule_steps": 4,
            "status": "ok", "train": {"status": "ok", "steps": 4},
            "sealed": {"bpb": bpb, "problems": []},
            "comparison": {"status": if certifiable { "tested" } else { "insufficient_clusters" },
                           "delta_bpb": 0.2, "p_value": p, "clusters": 40},
            "p_value": p, "certifiable": certifiable,
        })
    }

    #[test]
    fn a_sealed_receipt_must_answer_the_frozen_experiment_exactly() {
        let (fit, inner, sealed_lock) = locks();
        let baseline = run('b', 4, 4);
        let finalists = [run('a', 4, 4), run('c', 4, 4)];
        let manifest = manifest(&Freeze {
            seed: 5,
            backend: "python",
            baseline: &baseline,
            finalists: &finalists,
            fit: &fit,
            inner: &inner,
            sealed: &sealed_lock,
            memory_bytes_max: 1 << 30,
            wall_seconds_max: Some(1200),
        })
        .unwrap();
        let freeze = hex(&freeze_hash(&manifest).unwrap());
        let code = "d".repeat(64);
        let check = |rows: Vec<Value>| {
            sealed(
                sealed_receipt(&manifest, &freeze, rows),
                &manifest,
                &freeze,
                &baseline,
                &finalists,
                &code,
            )
        };
        let good = check(vec![
            row('a', Some(2.8), 1e-4, true),
            row('c', Some(3.5), 0.9, true),
        ])
        .unwrap();
        assert_eq!(good.baseline_bpb, 3.0);
        assert_eq!(good.rows[0].p_test, 1e-4);
        // Worse than the baseline on the Vault: p = 1 before the correction.
        assert_eq!(good.rows[1].p_test, 1.0);
        // Wrong order, a missing row, p out of range, a non-certifiable row with p < 1.
        for rows in [
            vec![
                row('c', Some(2.8), 1e-4, true),
                row('a', Some(2.8), 1e-4, true),
            ],
            vec![row('a', Some(2.8), 1e-4, true)],
            vec![
                row('a', Some(2.8), 0.0, true),
                row('c', Some(2.8), 0.5, true),
            ],
            vec![
                row('a', Some(2.8), 1.5, true),
                row('c', Some(2.8), 0.5, true),
            ],
            vec![
                row('a', Some(2.8), 0.01, false),
                row('c', Some(2.8), 0.5, true),
            ],
            vec![row('a', None, 0.01, true), row('c', Some(2.8), 0.5, true)],
        ] {
            assert!(check(rows).is_err());
        }
        // `11c`, High: one Sealed document gave p = 1/10001. Fewer than 8 clusters never
        // certify, whatever the receipt claims.
        let mut few = row('a', Some(2.8), 1e-4, true);
        few["comparison"]["clusters"] = json!(1);
        assert!(check(vec![few, row('c', Some(2.9), 0.5, true)]).is_err());
        let mut few = row('a', Some(2.8), 1.0, false);
        few["comparison"]["clusters"] = json!(1);
        let kept = check(vec![few, row('c', Some(2.9), 0.5, true)]).unwrap();
        assert_eq!(kept.rows[0].p_test, 1.0);
        assert!(!kept.rows[0].certifiable);
        // A missing baseline BPB is an error, not infinity.
        let mut receipt = sealed_receipt(
            &manifest,
            &freeze,
            vec![
                row('a', Some(2.8), 1e-4, true),
                row('c', Some(2.9), 0.5, true),
            ],
        );
        receipt["baseline"]["sealed"]["bpb"] = Value::Null;
        assert!(sealed(receipt, &manifest, &freeze, &baseline, &finalists, &code).is_err());
        // A contaminated pair, another freeze.
        let mut receipt = sealed_receipt(
            &manifest,
            &freeze,
            vec![
                row('a', Some(2.8), 1e-4, true),
                row('c', Some(2.9), 0.5, true),
            ],
        );
        receipt["audits"]["inner_holdout:sealed_vault"]["contaminated_bytes"] = json!(50);
        assert!(sealed(receipt, &manifest, &freeze, &baseline, &finalists, &code).is_err());
        let receipt = sealed_receipt(
            &manifest,
            &"0".repeat(64),
            vec![
                row('a', Some(2.8), 1e-4, true),
                row('c', Some(2.9), 0.5, true),
            ],
        );
        assert!(sealed(receipt, &manifest, &freeze, &baseline, &finalists, &code).is_err());
    }

    #[test]
    fn bh_rejects_in_order() {
        assert_eq!(bh(&[0.001, 0.04, 0.5], 0.05, 3), vec![true, false, false]);
        assert_eq!(bh(&[0.01, 0.02], 0.05, 2), vec![true, true]);
        assert_eq!(bh(&[0.9], 0.05, 1), vec![false]);
    }
}
