"""The five operations of the worker (09, section B.3.6), shared by the socket server and the CLI.

Each operation takes a JSON request and the documents of the request, grouped by partition, and
returns a JSON-safe dict. Errors are `RunnerError`, which the server turns into a `Failed` reply
with an `ErrorReport`. No operation reads a file, the network or the environment.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

from . import SCHEMA_VERSION, WORKER_KIND, __version__, engine, eval_gate, genome
from ._util import Clock, canonical_json, hash_parts
from .eval_gate import FIT, INNER, SEALED, Document

MAX_FINALISTS = 64
MAX_REPLICATES = 100_000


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
    max_steps. With `max_steps`, the run is step-based and wall time is only a ceiling."""
    if not isinstance(raw, dict):
        raise RunnerError("request_invalid", "budget must be an object")
    max_steps = _int(raw, "max_steps", None, 1, 10**9)
    wall = _number(raw, "wall_seconds", None)
    if wall is not None and wall <= 0:
        raise RunnerError("request_invalid", "wall_seconds must be positive")
    if max_steps is None and wall is None:
        raise RunnerError("request_invalid", "budget needs wall_seconds or max_steps")
    return engine.Budget(
        wall_seconds=None if max_steps is not None else wall,
        max_steps=max_steps,
        step_seconds_ceiling=_number(raw, "step_seconds_max", 10.0) or 10.0,
        memory_bytes_ceiling=_int(raw, "memory_bytes_max", 2 * 1024**3, 1) or 1,
        eval_every=_int(raw, "eval_every", 0, 0, 10**9) or 0,
    )


def policy_for(
    budget: engine.Budget, raw: dict[str, Any], max_contaminated_fraction: float
) -> eval_gate.Policy:
    wall = budget.wall_seconds
    if wall is None:
        ceiling = _number(raw, "wall_seconds", None)
        wall = ceiling if ceiling is not None else math.inf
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


def _check_lock(name: str, raw: Any, docs: Sequence[Document]) -> tuple[eval_gate.CorpusLock, list[str]]:
    if not isinstance(raw, dict):
        raise RunnerError("request_invalid", f"{name} must be a lock object")
    try:
        expected = eval_gate.CorpusLock.from_dict(raw)
    except (KeyError, TypeError, ValueError):
        raise RunnerError("request_invalid", f"{name} is not a lock") from None
    return expected, eval_gate.verify_lock(expected, docs)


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


# ---- operations -----------------------------------------------------------------------------


def op_fingerprint(
    req: dict[str, Any], docs: dict[str, list[Document]] | None = None, **_: Any
) -> dict[str, Any]:
    return genome.summary(_genome(req.get("genome", {})))


def op_preflight(
    req: dict[str, Any], docs: dict[str, list[Document]] | None = None, **_: Any
) -> dict[str, Any]:
    g = _genome(req.get("genome", {}))
    budget = budget_from(req.get("budget", {"max_steps": 1}))
    try:
        report = engine.preflight(g, budget, str(req.get("backend", "auto")))
    except engine.PreflightError as error:
        raise RunnerError(error.code, str(error), "budget") from None
    return {
        **report,
        "flops_per_token": genome.flops_per_token(g),
        "fingerprint": genome.fingerprint(g).as_dict(),
    }


def op_audit_corpus(req: dict[str, Any], docs: dict[str, list[Document]], **_: Any) -> dict[str, Any]:
    """Fit against the inner holdout. The Sealed side is audited inside `evaluate_sealed` only."""
    if docs.get(SEALED):
        raise RunnerError("vault_bytes_refused", "audit_corpus never accepts Sealed Vault bytes", "security")
    train = docs.get(FIT, [])
    evaluation = docs.get(INNER, [])
    ngram = _int(req, "ngram_bytes", eval_gate.DEFAULT_NGRAM, 8, 4096) or eval_gate.DEFAULT_NGRAM
    tolerance = _tolerance(req)
    problems: list[str] = []
    for key, part in (("train_lock", train), ("eval_lock", evaluation)):
        if key in req:
            problems += [f"{key}_{p}" for p in _check_lock(key, req[key], part)[1]]
    report = eval_gate.audit_overlap(train, evaluation, ngram)
    passed = not problems and report.fraction <= tolerance
    return _receipt(
        "pretrain_audit",
        {"overlap": report.as_dict(), "lock_problems": problems, "tolerance": tolerance, "passed": passed},
    )


def op_train_rung(
    req: dict[str, Any],
    docs: dict[str, list[Document]],
    clock: Clock | None = None,
    cancel: threading.Event | None = None,
    on_step: Callable[[int, float], None] | None = None,
) -> dict[str, Any]:
    """Train one genome for one rung, score it on the inner holdout, return the receipt."""
    if docs.get(SEALED):
        raise RunnerError("vault_bytes_refused", "train_rung never accepts Sealed Vault bytes", "security")
    g = _genome(req.get("genome", {}))
    budget_raw = req.get("budget", {})
    budget = budget_from(budget_raw)
    seed = _int(req, "seed", 0) or 0
    backend = str(req.get("backend", "auto"))
    tolerance = _tolerance(req)
    reference = _number(req, "reference_bpb", None)
    fit, inner = docs.get(FIT, []), docs.get(INNER, [])
    if not fit or not inner:
        raise RunnerError("corpus_missing", "train_rung needs Fit and inner holdout documents")
    lock_problems: list[str] = []
    if "inner_lock" in req:
        lock_problems += _check_lock("inner_lock", req["inner_lock"], inner)[1]
    else:
        raise RunnerError("request_invalid", "inner_lock is required")
    fit_lock = eval_gate.lock(FIT, fit)
    if "fit_lock" in req:
        lock_problems += [f"fit_{p}" for p in _check_lock("fit_lock", req["fit_lock"], fit)[1]]
    overlap = eval_gate.audit_overlap(
        fit, inner, _int(req, "ngram_bytes", eval_gate.DEFAULT_NGRAM, 8, 4096) or 50
    )
    try:
        if lock_problems or overlap.fraction > tolerance:
            # Integrity fails before any compute is spent; the receipt says why.
            result = engine.TrainResult(status="skipped", backend=engine.resolve(backend))
        else:
            result = engine.train(g, fit, budget, seed, backend, clock, cancel, inner, on_step)
    except engine.PreflightError as error:
        raise RunnerError(error.code, str(error), "budget") from None
    evaluation = None
    if result.model is not None and result.status == "ok" and not lock_problems:
        evaluation = engine.evaluate(result.model, inner, g["arch"]["seq_len"])
    policy = policy_for(budget, budget_raw, tolerance)
    verdict = eval_gate.assess(result.facts(), evaluation, policy, reference, overlap, lock_problems)
    if cancel is not None and cancel.is_set():
        raise RunnerError("cancelled", "the request was cancelled", "cancelled")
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
            "corpus": {"fit": fit_lock.as_dict(), "inner_holdout": eval_gate.lock(INNER, inner).as_dict()},
            "overlap": overlap.as_dict(),
            "train": result.as_dict(),
            # Reproduction trains exactly this many steps (PR-05).
            "pinned_steps": result.steps,
            "inner_eval": evaluation.as_dict() if evaluation is not None else None,
            "assessment": verdict.as_dict(),
            "reward": verdict.reward,
        },
    )


def _finalist(raw: Any, index: int) -> tuple[dict[str, Any], int]:
    if not isinstance(raw, dict):
        raise RunnerError("request_invalid", f"finalist {index} must be an object")
    steps = _int(raw, "steps", None, 1, 10**9)
    if steps is None:
        raise RunnerError("request_invalid", f"finalist {index} needs pinned steps")
    return _genome(raw.get("genome", {})), steps


def op_evaluate_sealed(
    req: dict[str, Any],
    docs: dict[str, list[Document]],
    clock: Clock | None = None,
    cancel: threading.Event | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Vault Gate only. Re-trains every frozen finalist and the baseline for their pinned steps
    (step mode, so the result is reproducible), scores each once on the Sealed bytes and compares
    it with the baseline by a paired chunk bootstrap. Certification is the verifier's job."""
    finalists_raw = req.get("finalists")
    if not isinstance(finalists_raw, list) or not 1 <= len(finalists_raw) <= MAX_FINALISTS:
        raise RunnerError("request_invalid", f"finalists must be a list of 1 to {MAX_FINALISTS}")
    finalists = [_finalist(f, i) for i, f in enumerate(finalists_raw)]
    baseline = _finalist(req.get("baseline"), -1)
    frozen = [{"exact": genome.fingerprint(g).exact, "steps": s} for g, s in finalists]
    if req.get("freeze_hash") != eval_gate.freeze_hash(frozen):
        raise RunnerError("freeze_mismatch", "finalists differ from the frozen list", "security")
    fit, sealed = docs.get(FIT, []), docs.get(SEALED, [])
    if docs.get(INNER):
        raise RunnerError("request_invalid", "evaluate_sealed takes Fit and Sealed documents only")
    if not fit or not sealed:
        raise RunnerError("corpus_missing", "evaluate_sealed needs Fit and Sealed documents")
    expected, problems = _check_lock("sealed_lock", req.get("sealed_lock"), sealed)
    if problems:
        raise RunnerError(
            "eval_lock_mismatch", "Sealed bytes do not match the lock: " + ",".join(problems), "security"
        )
    overlap = eval_gate.audit_overlap(
        fit, sealed, _int(req, "ngram_bytes", eval_gate.DEFAULT_NGRAM, 8, 4096) or 50
    )
    if overlap.fraction > _tolerance(req):
        raise RunnerError("contamination", "Fit and Sealed bytes overlap", "security")
    seed = _int(req, "seed", 0) or 0
    replicates = _int(req, "replicates", 10_000, 100, MAX_REPLICATES) or 10_000
    chunk = _int(req, "chunk_bytes", 4096, 64, 1 << 24) or 4096
    backend = str(req.get("backend", "auto"))
    memory = _int(req, "memory_bytes_max", 2 * 1024**3, 1) or 1

    def score(g: dict[str, Any], steps: int) -> tuple[eval_gate.BpbResult, list[float], engine.TrainResult]:
        budget = engine.Budget(max_steps=steps, step_seconds_ceiling=math.inf, memory_bytes_ceiling=memory)
        result = engine.train(g, fit, budget, seed, backend, clock, cancel)
        if cancel is not None and cancel.is_set():
            raise RunnerError("cancelled", "the request was cancelled", "cancelled")
        if result.model is None or result.status != "ok":
            return (
                eval_gate.BpbResult(math.inf, math.inf, math.inf, 0, ("training_" + result.status,)),
                [],
                result,
            )
        windows = eval_gate.eval_windows(sealed, g["arch"]["seq_len"])
        logp = result.model.log2_probs(windows)
        return eval_gate.bits_per_byte(logp, expected.bytes), logp, result

    base_bpb, base_logp, _ = score(*baseline)
    if not base_bpb.valid:
        raise RunnerError("baseline_failed", "the baseline recipe did not produce a valid score")
    base_chunks = eval_gate.chunk_bits(base_logp, chunk)
    rows = []
    for index, (g, steps) in enumerate(finalists):
        bpb, logp, result = score(g, steps)
        row: dict[str, Any] = {
            "exact": frozen[index]["exact"],
            "steps": steps,
            "status": result.status,
            "sealed": bpb.as_dict(),
        }
        if bpb.valid:
            comparison = eval_gate.paired_bootstrap(
                eval_gate.chunk_bits(logp, chunk), base_chunks, seed + index, replicates
            )
            row["comparison"] = comparison.as_dict()
            row["p_value"] = comparison.p_value
        else:
            row["p_value"] = 1.0  # a failed finalist cannot be certified (05 MT-09)
        rows.append(row)
    return _receipt(
        "pretrain_sealed",
        {
            "seed": seed,
            "freeze_hash": req["freeze_hash"],
            "sealed_lock": expected.as_dict(),
            "overlap": overlap.as_dict(),
            "baseline": {
                "exact": genome.fingerprint(baseline[0]).exact,
                "steps": baseline[1],
                "sealed": base_bpb.as_dict(),
            },
            "finalists": rows,
            "note": "p-values are one-sided and unadjusted; the verifier applies BH at alpha_k with D_k from the ledger",
        },
    )


OPERATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "preflight": op_preflight,
    "fingerprint": op_fingerprint,
    "audit_corpus": op_audit_corpus,
    "train_rung": op_train_rung,
    "evaluate_sealed": op_evaluate_sealed,
}
