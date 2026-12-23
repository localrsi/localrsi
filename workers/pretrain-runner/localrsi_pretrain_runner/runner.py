"""The five operations of the worker (09, section B.3.6), shared by the socket server and the CLI.

Each operation takes a JSON request and the documents of the request, grouped by partition, and
returns a JSON-safe dict. Errors are `RunnerError`, which the server turns into a `Failed` reply
with an `ErrorReport`. No operation reads a file, the network or the environment.
"""

from __future__ import annotations

import functools
import hashlib
import math
import pathlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

from . import SCHEMA_VERSION, WORKER_KIND, __version__, engine, eval_gate, genome
from ._util import Clock, canonical_json, hash_parts
from .eval_gate import FIT, INNER, PARTITIONS, SEALED, Document

MAX_FINALISTS = eval_gate.MAX_FINALISTS
BUDGET_KEYS = frozenset(
    {
        "rung",
        "wall_seconds",
        "max_steps",
        "schedule_steps",
        "step_seconds_max",
        "memory_bytes_max",
        "eval_every",
    }
)
SEALED_REQUEST_KEYS = frozenset({"op", "manifest", "freeze_hash", "finalists", "baseline"})
# Every key each operation reads, and nothing else (finding 11d, Medium: the standalone audit sent
# `fit_lock` and `inner_lock`, the operation read `train_lock` and `eval_lock`, and a wrong Inner lock
# passed unchecked). One spelling everywhere: `fit_lock` and `inner_lock`.
REQUEST_KEYS: dict[str, frozenset[str]] = {
    "preflight": frozenset({"op", "genome", "budget", "backend"}),
    "fingerprint": frozenset({"op", "genome"}),
    "audit_corpus": frozenset({"op", "fit_lock", "inner_lock", "ngram_bytes", "max_contaminated_fraction"}),
    "train_rung": frozenset({"op", "genome", "budget", "seed", "backend", "fit_lock", "inner_lock",
                             "eval_window", "ngram_bytes", "max_contaminated_fraction", "reference_bpb"}),
    "evaluate_sealed": SEALED_REQUEST_KEYS,
}  # fmt: skip


class RunnerError(Exception):
    """`class` follows `ErrorClass` in `localrsi-types`: permanent, security, budget, cancelled."""

    def __init__(self, code: str, message: str, error_class: str = "permanent") -> None:
        self.code = code
        self.error_class = error_class
        super().__init__(message)

    def report(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "class": self.error_class,
            "code": f"pretrain.{self.code}",
            "message": str(self),
        }


def code_hash() -> str:
    """sha256 over the package's own source files, sorted by name, for every receipt."""
    root = pathlib.Path(__file__).resolve().parent
    parts = []
    for path in sorted(root.glob("*.py")):
        parts += [path.name.encode(), hashlib.sha256(path.read_bytes()).digest()]
    return hash_parts("localrsi.pretrain.code.v1", parts).hex()


def _genome(raw: Any) -> dict[str, Any]:
    try:
        return genome.validate(raw)
    except genome.GenomeError as error:
        raise RunnerError("genome_invalid", str(error)) from None


def _number(req: dict[str, Any], key: str, default: float | None = None, lo: float = 0.0) -> float | None:
    value = req.get(key, default)
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < lo
    ):
        raise RunnerError("request_invalid", f"{key} must be a finite number >= {lo:g}")
    return float(value)


def _int(
    req: dict[str, Any], key: str, default: int | None = None, lo: int = 0, hi: int = 2**64 - 1
) -> int | None:
    value = req.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise RunnerError("request_invalid", f"{key} must be an integer from {lo} to {hi}")
    return value


def budget_from(raw: Any) -> engine.Budget:
    """`RungBudget` of 09 section A.7: rung, wall_seconds, step_seconds_max, memory_bytes_max,
    max_steps, schedule_steps, eval_every. With `max_steps` the run is step-based and
    `wall_seconds` is a hard ceiling enforced while it runs. Without it the run is time-based and
    must name `schedule_steps`, the horizon of its step-based LR schedule."""
    if not isinstance(raw, dict):
        raise RunnerError("request_invalid", "budget must be an object")
    unknown = sorted(set(raw) - BUDGET_KEYS)
    if unknown:
        raise RunnerError("request_invalid", f"unknown budget keys {unknown}")
    max_steps = _int(raw, "max_steps", None, 1, engine.MAX_STEPS)
    schedule = _int(raw, "schedule_steps", None, 1, engine.MAX_STEPS)
    wall = _number(raw, "wall_seconds", None)
    if wall is not None and wall <= 0:
        raise RunnerError("request_invalid", "wall_seconds must be positive")
    if max_steps is None and wall is None:
        raise RunnerError("request_invalid", "budget needs wall_seconds or max_steps")
    if max_steps is None and schedule is None:
        raise RunnerError("request_invalid", "a wall-clock budget needs schedule_steps (the LR horizon)")
    step_max = _number(raw, "step_seconds_max", 10.0)
    if step_max is None or step_max <= 0:
        raise RunnerError("request_invalid", "step_seconds_max must be positive")
    try:
        return engine.Budget(
            wall_seconds=None if max_steps is not None else wall,
            max_steps=max_steps,
            step_seconds_ceiling=step_max,
            memory_bytes_ceiling=_int(raw, "memory_bytes_max", 2 * 1024**3, 1) or 1,
            eval_every=_int(raw, "eval_every", 0, 0, 10**9) or 0,
            schedule_steps=schedule,
            wall_ceiling_seconds=wall if max_steps is not None else None,
        )
    except ValueError as error:
        raise RunnerError("request_invalid", str(error)) from None


def policy_for(budget: engine.Budget, max_contaminated_fraction: float) -> eval_gate.Policy:
    wall = budget.wall_seconds or budget.wall_ceiling_seconds or math.inf
    return eval_gate.Policy(
        wall_seconds=wall,
        step_seconds_ceiling=budget.step_seconds_ceiling,
        memory_bytes_ceiling=budget.memory_bytes_ceiling,
        max_contaminated_fraction=max_contaminated_fraction,
    )


def _tolerance(req: dict[str, Any]) -> float:
    value = _number(req, "max_contaminated_fraction", 0.0) or 0.0
    if value > 0.001:
        raise RunnerError("policy_tolerance", "max_contaminated_fraction is at most 0.001", "security")
    return value


def _window(req: dict[str, Any]) -> int:
    window = _int(req, "eval_window", eval_gate.DEFAULT_EVAL_WINDOW, 1, eval_gate.MAX_EVAL_WINDOW)
    return window or eval_gate.DEFAULT_EVAL_WINDOW


def _backend(req: dict[str, Any]) -> str:
    value = req.get("backend", "auto")
    if not isinstance(value, str) or len(value) > 32:
        raise RunnerError("request_invalid", "backend must be a backend name")
    return value


def _check_lock(
    name: str, raw: Any, docs: Sequence[Document], partition: str
) -> tuple[eval_gate.CorpusLock, list[str]]:
    """Parses a version-2 lock and verifies it against `docs` as the lock of `partition`."""
    try:
        expected = eval_gate.CorpusLock.from_dict(raw)
    except eval_gate.LockError as error:
        raise RunnerError("lock_invalid", f"{name}: {error}") from None
    return expected, eval_gate.verify_lock(expected, docs, partition)


def _partitions(docs: dict[str, list[Document]], names: Sequence[str]) -> dict[str, list[Document]]:
    """The named partitions, each with at least one byte, and no document ID in two of them."""
    out = {name: list(docs.get(name, [])) for name in names}
    for name, part in out.items():
        if not sum(len(d.data) for d in part):
            raise RunnerError("corpus_missing", f"the {name} partition is empty")
    ids = [d.doc_id for part in out.values() for d in part]
    if len(set(ids)) != len(ids):
        raise RunnerError("duplicate_id", "a document ID appears twice in the request", "security")
    return out


def check_keys(op: str, req: dict[str, Any]) -> None:
    """Refuses a request with a key its operation does not read."""
    unknown = sorted(set(req) - REQUEST_KEYS[op])
    if unknown:
        raise RunnerError("request_invalid", f"{op} does not take {unknown}")


def _receipt(kind: str, body: dict[str, Any]) -> dict[str, Any]:
    out = {
        "schema_version": SCHEMA_VERSION,
        "receipt": kind,
        "worker": {"kind": WORKER_KIND, "version": __version__, "code_hash": code_hash()},
        "libraries": engine.library_versions(),
        **body,
    }
    out["receipt_hash"] = hash_parts("localrsi.pretrain.receipt.v1", [canonical_json(out)]).hex()
    return out


def _cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise RunnerError("cancelled", "the request was cancelled", "cancelled")


# ---- operations -----------------------------------------------------------------------------


def op_fingerprint(
    req: dict[str, Any], docs: dict[str, list[Document]] | None = None, **_: Any
) -> dict[str, Any]:
    check_keys("fingerprint", req)
    return genome.summary(_genome(req.get("genome", {})))


def op_preflight(
    req: dict[str, Any], docs: dict[str, list[Document]] | None = None, **_: Any
) -> dict[str, Any]:
    check_keys("preflight", req)
    g = _genome(req.get("genome", {}))
    budget = budget_from(req.get("budget", {"max_steps": 1}))
    try:
        report = engine.preflight(g, budget, _backend(req))
    except engine.PreflightError as error:
        raise RunnerError(error.code, str(error), "budget") from None
    return {
        **report,
        "flops_per_token": genome.flops_per_token(g),
        "fingerprint": genome.fingerprint(g).as_dict(),
    }


def op_audit_corpus(
    req: dict[str, Any], docs: dict[str, list[Document]], cancel: threading.Event | None = None, **_: Any
) -> dict[str, Any]:
    """Fit against the inner holdout. The Sealed side is audited inside `evaluate_sealed` only.

    `passed` needs bytes on both sides (an empty audit proves nothing), no contamination above the
    tolerance, both locks, which must match, and PE-02's certified policy: 50-byte windows and
    zero tolerance (finding 11c, Medium)."""
    check_keys("audit_corpus", req)
    if docs.get(SEALED):
        raise RunnerError("vault_bytes_refused", "audit_corpus never accepts Sealed Vault bytes", "security")
    train = docs.get(FIT, [])
    evaluation = docs.get(INNER, [])
    ngram = _int(req, "ngram_bytes", eval_gate.DEFAULT_NGRAM, 8, 4096) or eval_gate.DEFAULT_NGRAM
    tolerance = _tolerance(req)
    problems: list[str] = []
    for key, part, partition in (("fit_lock", train, FIT), ("inner_lock", evaluation, INNER)):
        if key not in req:
            raise RunnerError("request_invalid", f"{key} is required")
        problems += [f"{key}_{p}" for p in _check_lock(key, req[key], part, partition)[1]]
    report = eval_gate.audit_overlap(train, evaluation, ngram, cancel)
    if report.empty:
        problems.append("empty_corpus")
    certified = ngram == eval_gate.CERTIFIED_NGRAM and tolerance == 0.0
    if not certified:
        problems.append("policy_not_certified")
    clean = report.fraction <= tolerance
    return _receipt(
        "pretrain_audit",
        {
            "overlap": report.as_dict(),
            "lock_problems": problems,
            "tolerance": tolerance,
            "policy": {"ngram_bytes": ngram, "tolerance": tolerance, "certified": certified},
            "clean": clean,
            "passed": not problems and clean,
        },
    )


def op_train_rung(
    req: dict[str, Any],
    docs: dict[str, list[Document]],
    clock: Clock | None = None,
    cancel: threading.Event | None = None,
    on_step: Callable[[int, float], None] | None = None,
) -> dict[str, Any]:
    """Train one genome for one rung, score it on the inner holdout, return the receipt."""
    check_keys("train_rung", req)
    if docs.get(SEALED):
        raise RunnerError("vault_bytes_refused", "train_rung never accepts Sealed Vault bytes", "security")
    g = _genome(req.get("genome", {}))
    budget_raw = req.get("budget", {})
    budget = budget_from(budget_raw)
    seed = _int(req, "seed", 0) or 0
    backend = _backend(req)
    tolerance = _tolerance(req)
    ngram = _int(req, "ngram_bytes", eval_gate.DEFAULT_NGRAM, 8, 4096) or eval_gate.DEFAULT_NGRAM
    window = _window(req)
    reference = _number(req, "reference_bpb", None)
    if reference is not None and reference <= 0:
        raise RunnerError("request_invalid", "reference_bpb must be positive")
    # PE-02: only the certified audit (n = 50, tolerance 0) can make a trial promotion-eligible.
    # A relaxed audit is an integrity failure of the request, never an accepted trial with a
    # freeze entry (finding 11d, High: a 100-byte shared span with n = 4096 was accepted).
    certified = ngram == eval_gate.CERTIFIED_NGRAM and tolerance == 0.0
    policy_problems = [] if certified else ["policy_not_certified"]
    parts = _partitions(docs, (FIT, INNER))
    fit, inner = parts[FIT], parts[INNER]
    for key in ("fit_lock", "inner_lock"):
        if key not in req:
            raise RunnerError("request_invalid", f"{key} is required")
    lock_problems = list(_check_lock("inner_lock", req["inner_lock"], inner, INNER)[1])
    lock_problems += [f"fit_{p}" for p in _check_lock("fit_lock", req["fit_lock"], fit, FIT)[1]]
    overlap = eval_gate.audit_overlap(fit, inner, ngram, cancel)
    try:
        if lock_problems or policy_problems or overlap.empty or overlap.fraction > tolerance:
            # Integrity fails before any compute is spent; the receipt says why.
            result = engine.TrainResult(status="skipped", backend=engine.resolve(backend))
        else:
            result = engine.train(g, fit, budget, seed, backend, clock, cancel, inner, on_step, window)
    except engine.PreflightError as error:
        raise RunnerError(error.code, str(error), "budget") from None
    _cancelled(cancel)
    evaluation = None
    if result.model is not None and result.status == "ok" and not lock_problems:
        evaluation = engine.evaluate(result.model, inner, window, cancel)
    policy = policy_for(budget, tolerance)
    verdict = eval_gate.assess(
        result.facts(), evaluation, policy, reference, overlap, lock_problems, policy_problems
    )
    _cancelled(cancel)
    exact = genome.fingerprint(g).exact
    return _receipt(
        "pretrain_trial",
        {
            "rung": _int(budget_raw, "rung", 0, 0, 255),
            "seed": seed,
            "genome": genome.summary(g),
            "budget": budget.as_dict(),
            "policy": policy.as_dict()
            if math.isfinite(policy.wall_seconds)
            else {**policy.as_dict(), "wall_seconds": None},
            "eval_protocol": eval_gate.eval_protocol(window),
            "audit_policy": {"ngram_bytes": ngram, "tolerance": tolerance, "certified": certified},
            "corpus": {
                "fit": eval_gate.lock(FIT, fit).as_dict(),
                "inner_holdout": eval_gate.lock(INNER, inner).as_dict(),
            },
            "overlap": overlap.as_dict(),
            "train": result.as_dict(),
            # Reproduction trains exactly this many steps over the same schedule horizon (PR-05).
            "pinned_steps": result.steps,
            "schedule_steps": budget.horizon,
            "freeze_entry": {"exact": exact, "steps": result.steps, "schedule_steps": budget.horizon}
            if verdict.verdict == "accepted"
            else None,
            "inner_eval": evaluation.as_dict() if evaluation is not None else None,
            "assessment": verdict.as_dict(),
            "reward": verdict.reward,
        },
    )


def _frozen_genomes(raw: Any, runs: Sequence[eval_gate.FrozenRun], what: str) -> list[dict[str, Any]]:
    """The genomes of the request, matched one to one and in order to the frozen fingerprints."""
    if not isinstance(raw, list) or len(raw) != len(runs):
        raise RunnerError("request_invalid", f"{what} must list one genome per frozen entry")
    out = []
    for index, (item, run) in enumerate(zip(raw, runs, strict=True)):
        if not isinstance(item, dict) or set(item) != {"genome"}:
            raise RunnerError(
                "request_invalid", f"{what} {index} carries only its genome; steps come from the manifest"
            )
        g = _genome(item["genome"])
        if genome.fingerprint(g).exact != run.exact:
            raise RunnerError("freeze_mismatch", f"{what} {index} differs from the frozen recipe", "security")
        out.append(g)
    return out


def op_evaluate_sealed(
    req: dict[str, Any],
    docs: dict[str, list[Document]],
    clock: Clock | None = None,
    cancel: threading.Event | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Vault Gate only. Everything that can change a p-value comes from the freeze manifest
    (`eval_gate.freeze_manifest`), whose hash the core charged to the ledger before the Vault
    opened. The gate verifies the three partition locks, audits every pair of partitions
    (Fit-Inner, Fit-Sealed AND Inner-Sealed) under PE-02's fixed policy, re-trains the baseline
    and every finalist for their pinned steps over their schedule horizons, scores each once on
    the Sealed bytes with the frozen window and compares it with the baseline by a paired
    sign-flip test over independent document clusters. Certification is the verifier's job."""
    unknown = sorted(set(req) - SEALED_REQUEST_KEYS)
    if unknown:
        raise RunnerError(
            "request_invalid", f"evaluate_sealed takes every setting from the freeze manifest, not {unknown}"
        )
    raw_manifest = req.get("manifest")
    try:
        frozen = eval_gate.validate_manifest(raw_manifest)
    except eval_gate.ManifestError as error:
        raise RunnerError("freeze_invalid", str(error), "security") from None
    if req.get("freeze_hash") != eval_gate.freeze_hash(raw_manifest):  # type: ignore[arg-type]
        raise RunnerError("freeze_mismatch", "the manifest differs from the frozen hash", "security")
    finalists = _frozen_genomes(req.get("finalists"), frozen.finalists, "finalist")
    baseline = _frozen_genomes([req.get("baseline")], [frozen.baseline], "baseline")[0]
    try:
        resolved = engine.resolve(frozen.backend)
    except engine.PreflightError as error:
        raise RunnerError(error.code, str(error), "budget") from None
    if resolved != frozen.backend:
        raise RunnerError("backend_mismatch", "the frozen backend is not the one that would run")
    parts = _partitions(docs, PARTITIONS)
    for name in PARTITIONS:
        problems = eval_gate.verify_lock(frozen.locks[name], parts[name], name)
        if problems:
            raise RunnerError(
                "eval_lock_mismatch", f"{name} bytes do not match the lock: " + ",".join(problems), "security"
            )
    audits = eval_gate.audit_partitions(parts, eval_gate.CERTIFIED_NGRAM, cancel)
    dirty = sorted(pair for pair, report in audits.items() if report.contaminated_bytes)
    if dirty:
        raise RunnerError("contamination", "partitions overlap: " + ",".join(dirty), "security")
    fit, sealed = parts[FIT], parts[SEALED]
    window = frozen.eval_window
    wall = float(frozen.wall_seconds_max) if frozen.wall_seconds_max is not None else None
    # The replay keeps the ceilings of the rung the recipes were ranked on: wall, step and memory
    # are frozen, and every PE-01 to PE-08 gate of `assess` runs on the baseline and on every
    # finalist BEFORE any comparison (finding 11d, High: injected losses [1, 2, 2, 2, 2] failed
    # ordinary assessment and stayed Sealed-certifiable; the step ceiling was infinite).
    policy = eval_gate.Policy(
        wall_seconds=wall if wall is not None else math.inf,
        step_seconds_ceiling=frozen.step_seconds_max,
        memory_bytes_ceiling=frozen.memory_bytes_max,
        max_contaminated_fraction=0.0,
    )
    audit = audits[f"{FIT}:{SEALED}"]

    def score(
        g: dict[str, Any], run: eval_gate.FrozenRun
    ) -> tuple[eval_gate.BpbResult, eval_gate.ClusterScores | None, engine.TrainResult, eval_gate.Assessment]:
        budget = engine.Budget(
            max_steps=run.steps,
            schedule_steps=run.schedule_steps,
            step_seconds_ceiling=frozen.step_seconds_max,
            memory_bytes_ceiling=frozen.memory_bytes_max,
            wall_ceiling_seconds=wall,
        )
        result = engine.train(g, fit, budget, frozen.seed, frozen.backend, clock, cancel)
        _cancelled(cancel)
        bpb: eval_gate.BpbResult | None = None
        clusters = None
        if result.model is not None and result.status == "ok" and result.steps == run.steps:
            bpb, clusters = engine.score_clusters(result.model, sealed, window, cancel)
        verdict = eval_gate.assess(result.facts(), bpb, policy, None, audit)
        if result.steps != run.steps:
            verdict.failures.append("pinned_steps")
            if verdict.verdict == "accepted":
                verdict.verdict, verdict.reward = "failed", eval_gate.PENALTY_FAILURE
        accepted = verdict.verdict == "accepted" and not verdict.failures and bpb is not None and bpb.valid
        if bpb is None:
            bpb = eval_gate.BpbResult(math.inf, math.inf, math.inf, 0, ("training_" + result.status,))
        return bpb, (clusters if accepted else None), result, verdict

    def trained(result: engine.TrainResult, verdict: eval_gate.Assessment) -> dict[str, Any]:
        return {
            "status": result.status,
            "steps": result.steps,
            "loss_digest": result.loss_digest,
            "verdict": verdict.verdict,
            "integrity": verdict.integrity,
            "failures": verdict.failures,
        }

    base_bpb, base_clusters, base_result, base_verdict = score(baseline, frozen.baseline)
    if base_clusters is None:
        raise RunnerError("baseline_failed", "the baseline recipe did not pass the frozen gates on replay")
    source = eval_gate.source_clusters(sealed)
    rows = []
    for index, (g, run) in enumerate(zip(finalists, frozen.finalists, strict=True)):
        bpb, clusters, result, verdict = score(g, run)
        row: dict[str, Any] = {
            **run.as_dict(),
            "status": result.status,
            "train": trained(result, verdict),
            "sealed": bpb.as_dict(),
        }
        if clusters is not None:
            comparison = eval_gate.paired_cluster_test(
                clusters, base_clusters, frozen.seed + index, frozen.test, cancel
            )
            if comparison.source_clusters != source:
                raise RunnerError("cluster_mismatch", "the clusters differ from the Sealed lock")
            row["comparison"] = comparison.as_dict()
            row["p_value"] = comparison.p_value
            row["certifiable"] = comparison.status == "tested"
        else:
            row["p_value"] = 1.0  # a failed finalist cannot be certified (05 MT-09)
            row["certifiable"] = False
        rows.append(row)
    return _receipt(
        "pretrain_sealed",
        {
            "freeze_hash": req["freeze_hash"],
            "manifest": raw_manifest,
            "seed": frozen.seed,
            "backend": frozen.backend,
            "eval_protocol": eval_gate.eval_protocol(window),
            "locks": {name: frozen.locks[name].as_dict() for name in PARTITIONS},
            "audits": {pair: report.as_dict() for pair, report in audits.items()},
            "baseline": {
                **frozen.baseline.as_dict(),
                "train": trained(base_result, base_verdict),
                "sealed": base_bpb.as_dict(),
            },
            "source_clusters": source,
            "finalists": rows,
            "note": "p-values are one-sided and unadjusted; the verifier applies the frozen multiplicity "
            f"correction ({frozen.multiplicity}) at alpha_k with D_k from the ledger, and only to rows with "
            "certifiable = true",
        },
    )


def _guarded(op: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """A cancel seen deep inside the gate or the engine becomes the `cancelled` error class."""

    @functools.wraps(op)
    def run(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return op(*args, **kwargs)
        except eval_gate.Cancelled:
            raise RunnerError("cancelled", "the request was cancelled", "cancelled") from None

    return run


OPERATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    name: _guarded(op)
    for name, op in {
        "preflight": op_preflight,
        "fingerprint": op_fingerprint,
        "audit_corpus": op_audit_corpus,
        "train_rung": op_train_rung,
        "evaluate_sealed": op_evaluate_sealed,
    }.items()
}
