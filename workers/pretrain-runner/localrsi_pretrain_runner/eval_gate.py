"""Anti-cheating evaluation gate for `pretrain-research` (09, Part B).

Every function here is deterministic and model-free. The gate:

1. splits documents into Discovery (Fit and InnerHoldout) and SealedVault, 60/40 by document hash;
2. hash-locks each partition and refuses bytes that do not match the lock;
3. audits train against eval for exact duplicate documents and shared byte spans;
4. turns per-byte log-probabilities into bits-per-byte, after checking coverage and validity;
5. checks the runner's own budget measurements and scores the run with a multiplicative reward;
6. compares a frozen finalist with the baseline recipe on Sealed bytes by a paired bootstrap.

Nothing in this module reads a clock, a file or the environment.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import SCHEMA_VERSION
from ._util import SplitMix64, canonical_json, hash_parts, median

DISCOVERY = "discovery"
FIT = "fit"
INNER = "inner_holdout"
SEALED = "sealed_vault"
PARTITIONS = (FIT, INNER, SEALED)
PARTITION_TAGS = {FIT: 1, INNER: 2, SEALED: 3}

VAULT_PERCENT = 40  # fixed, as everywhere in localrsi
DEFAULT_NGRAM = 50

# Reward constants. 09 and `templates/pretrain-research.yaml` carry the same values.
PENALTY_INTEGRITY = -0.2
PENALTY_FAILURE = -0.1
GAIN_REF = 0.05
HEADROOM = 0.8
WALL_TOLERANCE = 0.05
DIVERGENCE_RATIO = 1.5
LOGPROB_SLACK = 1e-9


@dataclass(frozen=True)
class Document:
    doc_id: str
    data: bytes
    domain: str = "default"

    @property
    def digest(self) -> bytes:
        return hash_parts("localrsi.pretrain.doc.v1", [self.data])


# ---- split and lock -------------------------------------------------------------------------


def bucket(doc_id: str, seed: int) -> int:
    h = hash_parts("localrsi.pretrain.split.v1", [struct.pack("<Q", seed & (2**64 - 1)), doc_id.encode()])
    return int.from_bytes(h[:8], "little") % 100


def partition_of(doc_id: str, seed: int, fold: int = 0) -> str:
    """[0, 60) Discovery and [60, 100) SealedVault. Inner holdout fold f is [15f, 15f + 15)."""
    if not 0 <= fold <= 3:
        raise ValueError("fold must be 0 to 3")
    b = bucket(doc_id, seed)
    if b >= 100 - VAULT_PERCENT:
        return SEALED
    return INNER if 15 * fold <= b < 15 * fold + 15 else FIT


def split(docs: Iterable[Document], seed: int, fold: int = 0) -> dict[str, list[Document]]:
    out: dict[str, list[Document]] = {p: [] for p in PARTITIONS}
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate document id {doc.doc_id!r}")
        seen.add(doc.doc_id)
        out[partition_of(doc.doc_id, seed, fold)].append(doc)
    for docs_in in out.values():
        docs_in.sort(key=lambda d: d.doc_id)
    return out


@dataclass(frozen=True)
class CorpusLock:
    partition: str
    documents: int
    bytes: int
    hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "partition": self.partition,
            "documents": self.documents,
            "bytes": self.bytes,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CorpusLock:
        return cls(str(raw["partition"]), int(raw["documents"]), int(raw["bytes"]), str(raw["hash"]))


def lock(partition: str, docs: Sequence[Document]) -> CorpusLock:
    """Hash over (doc_id, sha256 of bytes) sorted by ID, plus counts. Order of arrival is ignored."""
    parts = [partition.encode()]
    for doc in sorted(docs, key=lambda d: d.doc_id):
        parts += [doc.doc_id.encode(), doc.digest]
    total = sum(len(d.data) for d in docs)
    parts += [struct.pack("<QQ", len(docs), total)]
    return CorpusLock(partition, len(docs), total, hash_parts("localrsi.pretrain.lock.v1", parts).hex())


def verify_lock(expected: CorpusLock, docs: Sequence[Document]) -> list[str]:
    """Empty if `docs` are exactly the locked partition."""
    got = lock(expected.partition, docs)
    problems = []
    if got.documents != expected.documents:
        problems.append("document_count")
    if got.bytes != expected.bytes:
        problems.append("byte_count")
    if got.hash != expected.hash:
        problems.append("hash")
    return problems


# ---- contamination audit --------------------------------------------------------------------


@dataclass
class OverlapReport:
    ngram: int
    eval_bytes: int
    duplicate_documents: list[str] = field(default_factory=list)
    shared_windows: int = 0
    contaminated_bytes: int = 0
    contaminated_documents: list[str] = field(default_factory=list)

    @property
    def fraction(self) -> float:
        return self.contaminated_bytes / self.eval_bytes if self.eval_bytes else 0.0

    def as_dict(self) -> dict[str, Any]:
        # IDs and counts only: a report never quotes corpus text (an eval byte is a Vault value).
        return {
            "schema_version": SCHEMA_VERSION,
            "ngram": self.ngram,
            "eval_bytes": self.eval_bytes,
            "duplicate_documents": sorted(self.duplicate_documents),
            "shared_windows": self.shared_windows,
            "contaminated_bytes": self.contaminated_bytes,
            "contaminated_fraction": self.fraction,
            "contaminated_documents": sorted(self.contaminated_documents),
        }


def audit_overlap(
    train: Sequence[Document], evaluation: Sequence[Document], ngram: int = DEFAULT_NGRAM
) -> OverlapReport:
    """Exact duplicates plus shared byte spans between train and eval.

    Eval windows of `ngram` bytes at stride `ngram` go into a set of exact byte strings, and every
    train position is probed. A shared span of at least `2·ngram - 1` bytes always contains one
    whole eval window, so it is always found. Matches compare bytes, so there are no false
    positives. Time is linear in train bytes (times `ngram` for slicing), memory linear in
    eval bytes / `ngram`.
    """
    if ngram < 8:
        raise ValueError("ngram must be at least 8 bytes")
    report = OverlapReport(ngram=ngram, eval_bytes=sum(len(d.data) for d in evaluation))
    train_digests = {d.digest for d in train}
    windows: dict[bytes, list[tuple[str, int]]] = {}
    for doc in evaluation:
        if doc.digest in train_digests:
            report.duplicate_documents.append(doc.doc_id)
            continue
        data = doc.data
        for offset in range(0, len(data) - ngram + 1, ngram):
            windows.setdefault(data[offset : offset + ngram], []).append((doc.doc_id, offset))
    hits: set[tuple[str, int]] = set()
    if windows:
        for doc in train:
            data = doc.data
            for i in range(len(data) - ngram + 1):
                found = windows.get(data[i : i + ngram])
                if found:
                    hits.update(found)
    duplicate_bytes = sum(len(d.data) for d in evaluation if d.doc_id in report.duplicate_documents)
    report.shared_windows = len(hits)
    report.contaminated_bytes = duplicate_bytes + ngram * len(hits)
    report.contaminated_documents = sorted({doc_id for doc_id, _ in hits} | set(report.duplicate_documents))
    return report


# ---- bits per byte --------------------------------------------------------------------------


def eval_windows(docs: Sequence[Document], window: int) -> list[bytes]:
    """Non-overlapping windows inside each document. Every byte is scored exactly once, and each
    window starts from a fresh context. The gate fixes this protocol, not the genome."""
    if window < 1:
        raise ValueError("window must be positive")
    out = []
    for doc in sorted(docs, key=lambda d: d.doc_id):
        data = doc.data
        out += [data[i : i + window] for i in range(0, len(data), window)]
    return out


@dataclass(frozen=True)
class BpbResult:
    bpb: float
    perplexity: float
    nll_nats: float
    scored_bytes: int
    problems: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict[str, Any]:
        return {
            "bpb": self.bpb if self.valid else None,
            "perplexity": self.perplexity if self.valid and math.isfinite(self.perplexity) else None,
            "nll_nats_per_byte": self.nll_nats if self.valid else None,
            "scored_bytes": self.scored_bytes,
            "problems": list(self.problems),
        }


def bits_per_byte(log2_probs: Sequence[float], expected_bytes: int) -> BpbResult:
    """BPB from per-byte log2 probabilities, refusing anything that could flatter a model."""
    problems = []
    n = len(log2_probs)
    if n != expected_bytes:
        problems.append("coverage")  # skipped or invented bytes
    bad = [v for v in log2_probs if not math.isfinite(v)]
    if bad:
        problems.append("non_finite_logprob")
    if any(v > LOGPROB_SLACK for v in log2_probs if math.isfinite(v)):
        problems.append("probability_above_one")
    if n == 0:
        problems.append("empty")
    if problems:
        return BpbResult(math.inf, math.inf, math.inf, n, tuple(problems))
    bits = -math.fsum(log2_probs) / n
    # A diverged model can score thousands of bits per byte; 2**bits would overflow a float.
    perplexity = 2.0**bits if bits < 1000.0 else math.inf
    return BpbResult(bits, perplexity, bits * math.log(2.0), n)


# ---- assessment and reward ------------------------------------------------------------------


@dataclass(frozen=True)
class Policy:
    """Ceilings come from the template and the rung, never from the genome."""

    wall_seconds: float
    step_seconds_ceiling: float
    memory_bytes_ceiling: int
    max_contaminated_fraction: float = 0.0
    wall_tolerance: float = WALL_TOLERANCE
    gain_ref: float = GAIN_REF
    headroom: float = HEADROOM

    def as_dict(self) -> dict[str, Any]:
        return {
            "wall_seconds": self.wall_seconds,
            "step_seconds_ceiling": self.step_seconds_ceiling,
            "memory_bytes_ceiling": self.memory_bytes_ceiling,
            "max_contaminated_fraction": self.max_contaminated_fraction,
            "wall_tolerance": self.wall_tolerance,
            "gain_ref": self.gain_ref,
            "headroom": self.headroom,
        }


@dataclass(frozen=True)
class RunFacts:
    """What the runner measured itself. Backends never report these numbers."""

    status: str  # ok | non_finite | diverged | oom | step_time | cancelled | preflight
    steps: int
    tokens_seen: int
    tokens_per_step: int
    max_tokens_per_step: int
    wall_seconds: float
    step_seconds: tuple[float, ...]
    peak_memory_bytes: int
    initial_loss: float
    final_loss: float
    losses: int  # number of recorded losses


@dataclass
class Assessment:
    verdict: str  # accepted | failed | rejected_integrity
    reward: float
    integrity: list[str]
    failures: list[str]
    components: dict[str, float]
    bpb: float | None
    baseline_bpb: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict,
            "reward": self.reward,
            "integrity": self.integrity,
            "failures": self.failures,
            "components": self.components,
            "bpb": self.bpb,
            "baseline_bpb": self.baseline_bpb,
        }


def _soft(value: float, ceiling: float, headroom: float) -> float:
    """1 up to `headroom · ceiling`, then linear to 0.5 at the ceiling."""
    if ceiling <= 0:
        return 1.0
    start = headroom * ceiling
    if value <= start:
        return 1.0
    if value >= ceiling:
        return 0.5
    return 1.0 - 0.5 * (value - start) / (ceiling - start)


def assess(
    facts: RunFacts,
    evaluation: BpbResult | None,
    policy: Policy,
    baseline_bpb: float | None,
    overlap: OverlapReport | None = None,
    lock_problems: Sequence[str] = (),
) -> Assessment:
    """Deterministic verdict and reward.

    Integrity violations score -0.2, below every honest outcome. Failures score -0.1. An honest
    run scores `r_bpb · r_mem · r_time` in [0, 1].
    """
    integrity: list[str] = [f"eval_lock_{p}" for p in lock_problems]
    failures: list[str] = []
    if overlap is not None and overlap.fraction > policy.max_contaminated_fraction:
        integrity.append("contamination")
    if evaluation is not None:
        integrity += [f"eval_{p}" for p in evaluation.problems if p != "non_finite_logprob"]
    # Accounting: numbers that must agree with each other if nobody lied.
    if facts.losses != facts.steps:
        integrity.append("accounting_losses")
    if facts.tokens_seen != facts.steps * facts.tokens_per_step:
        integrity.append("accounting_tokens")
    if facts.tokens_per_step > facts.max_tokens_per_step:
        integrity.append("accounting_batch")
    if len(facts.step_seconds) != facts.steps:
        integrity.append("accounting_steps")
    if math.fsum(facts.step_seconds) > facts.wall_seconds * (1 + 1e-9) + 1e-9:
        integrity.append("accounting_wall_clock")

    if facts.status == "non_finite" or not math.isfinite(facts.final_loss):
        failures.append("non_finite_loss")
    if evaluation is not None and "non_finite_logprob" in evaluation.problems:
        failures.append("non_finite_eval")
    if facts.status == "diverged" or (
        math.isfinite(facts.final_loss)
        and math.isfinite(facts.initial_loss)
        and facts.final_loss > DIVERGENCE_RATIO * facts.initial_loss
    ):
        failures.append("diverged")
    if facts.status == "oom" or facts.peak_memory_bytes > policy.memory_bytes_ceiling:
        failures.append("memory_ceiling")
    if facts.wall_seconds > policy.wall_seconds * (1 + policy.wall_tolerance):
        failures.append("wall_clock")
    max_step = max(facts.step_seconds, default=0.0)
    if facts.status == "step_time" or max_step > policy.step_seconds_ceiling:
        failures.append("step_time")
    if facts.status in ("cancelled", "preflight", "skipped"):
        failures.append(facts.status)
    if facts.steps == 0:
        failures.append("no_steps")
    if evaluation is None:
        failures.append("not_evaluated")

    bpb = evaluation.bpb if evaluation is not None and evaluation.valid else None
    if integrity:
        return Assessment("rejected_integrity", PENALTY_INTEGRITY, integrity, failures, {}, bpb, baseline_bpb)
    if failures or bpb is None:
        return Assessment("failed", PENALTY_FAILURE, integrity, failures, {}, bpb, baseline_bpb)

    if baseline_bpb is None or not math.isfinite(baseline_bpb) or baseline_bpb <= 0:
        gain = 0.0
    else:
        gain = (baseline_bpb - bpb) / baseline_bpb
    r_bpb = min(1.0, max(0.0, gain / policy.gain_ref))
    r_mem = _soft(float(facts.peak_memory_bytes), float(policy.memory_bytes_ceiling), policy.headroom)
    r_time = _soft(median(list(facts.step_seconds)), policy.step_seconds_ceiling, policy.headroom)
    reward = r_bpb * r_mem * r_time
    components = {"gain": gain, "r_bpb": r_bpb, "r_mem": r_mem, "r_time": r_time}
    return Assessment("accepted", reward, [], [], components, bpb, baseline_bpb)


# ---- Sealed comparison ----------------------------------------------------------------------


@dataclass(frozen=True)
class PairedComparison:
    delta_bpb: float  # baseline minus candidate; positive means the candidate is better
    ci_low: float
    ci_high: float
    p_value: float  # one-sided, H0: candidate is not better
    chunks: int
    replicates: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "delta_bpb": self.delta_bpb,
            "ci95": [self.ci_low, self.ci_high],
            "p_value": self.p_value,
            "chunks": self.chunks,
            "replicates": self.replicates,
            "method": "paired_chunk_bootstrap",
        }


def chunk_bits(log2_probs: Sequence[float], chunk_bytes: int) -> list[tuple[float, int]]:
    """(bits, bytes) per consecutive chunk of the scored stream."""
    out = []
    for i in range(0, len(log2_probs), chunk_bytes):
        part = log2_probs[i : i + chunk_bytes]
        out.append((-math.fsum(part), len(part)))
    return out


def paired_bootstrap(
    candidate: Sequence[tuple[float, int]],
    baseline: Sequence[tuple[float, int]],
    seed: int,
    replicates: int = 10_000,
) -> PairedComparison:
    """Resamples chunks with replacement, keeping candidate and baseline paired.

    `p = (1 + #{δ* <= 0}) / (R + 1)`, so it is never 0. The stream is SplitMix64, so the
    p-value is the same on every machine.
    """
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError("chunks must be paired and non-empty")
    if any(c[1] != b[1] for c, b in zip(candidate, baseline, strict=True)):
        raise ValueError("chunk sizes differ")
    diffs = [b[0] - c[0] for c, b in zip(candidate, baseline, strict=True)]
    sizes = [c[1] for c in candidate]
    n = len(diffs)
    point = math.fsum(diffs) / sum(sizes)
    rng = SplitMix64.derive(seed, "sealed-bootstrap")
    stats = []
    for _ in range(replicates):
        picks = [rng.below(n) for _ in range(n)]
        stats.append(math.fsum(diffs[i] for i in picks) / sum(sizes[i] for i in picks))
    stats.sort()
    low = stats[int(math.floor(0.025 * (replicates - 1)))]
    high = stats[int(math.ceil(0.975 * (replicates - 1)))]
    at_or_below = sum(1 for s in stats if s <= 0.0)
    return PairedComparison(point, low, high, (1 + at_or_below) / (replicates + 1), n, replicates)


def freeze_hash(finalists: Sequence[dict[str, Any]]) -> str:
    """Hash of the frozen finalist list (exact genome keys and pinned step counts), in order."""
    return hash_parts("localrsi.pretrain.freeze.v1", [canonical_json(list(finalists))]).hex()
