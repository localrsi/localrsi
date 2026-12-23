"""Anti-cheating evaluation gate for `pretrain-research` (09, Part B).

Every function here is deterministic and model-free. The gate:

1. joins documents into clusters (identical content or one source group) and drops duplicate
   content, then splits whole clusters into Discovery (Fit and InnerHoldout) and SealedVault,
   60/40 by the hash of each cluster's smallest document ID;
2. hash-locks each partition (lock format v2: partition, IDs, domains and bytes) and refuses bytes
   that do not match the lock of the partition the caller expects;
3. audits every pair of partitions for exact duplicate documents and shared byte spans;
4. turns per-byte log-probabilities into bits-per-byte, after checking coverage and validity;
5. checks the runner's own budget measurements and scores the run with a multiplicative reward;
6. compares a frozen finalist with the frozen baseline on Sealed bytes by a paired sign-flip test
   over independent document clusters, under a versioned freeze manifest.

Nothing in this module reads a clock, a file or the environment.
"""

from __future__ import annotations

import bisect
import functools
import math
import re
import struct
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from . import SCHEMA_VERSION
from ._util import SplitMix64, canonical_json, hash_parts, median

DISCOVERY = "discovery"
FIT = "fit"
INNER = "inner_holdout"
SEALED = "sealed_vault"
PARTITIONS = (FIT, INNER, SEALED)
PARTITION_TAGS = {FIT: 1, INNER: 2, SEALED: 3}
# Every pair the gate audits before a Sealed look: (train side, eval side).
AUDIT_PAIRS = ((FIT, INNER), (FIT, SEALED), (INNER, SEALED))

VAULT_PERCENT = 40  # fixed, as everywhere in localrsi
DEFAULT_NGRAM = 50
CERTIFIED_NGRAM = 50  # PE-02 of `templates/pretrain-research.yaml`: n = 50, tolerance 0
CERTIFIED_TOLERANCE_PPM = 0

LOCK_VERSION = 2
LOCK_KEYS = frozenset({"version", "partition", "documents", "bytes", "hash"})

# Reward constants. 09 and `templates/pretrain-research.yaml` carry the same values.
PENALTY_INTEGRITY = -0.2
PENALTY_FAILURE = -0.1
GAIN_REF = 0.05
HEADROOM = 0.8
WALL_TOLERANCE = 0.05
DIVERGENCE_RATIO = 1.5
# A log2-probability in (0, LOGPROB_NOISE] is float rounding of log(1) and is clamped to 0. Anything
# larger claims a probability above one and is refused, so BPB can never be negative.
LOGPROB_NOISE = 1e-12

# Evaluation protocol: the gate, not the genome, fixes the context window (finding 11c, Medium).
EVAL_PROTOCOL = "document_windows.v1"
DEFAULT_EVAL_WINDOW = 32
MAX_EVAL_WINDOW = 8192

FREEZE_SCHEMA = "localrsi.pretrain.freeze.v2"
TEST_METHOD = "cluster_sign_flip.v1"
CLUSTER_KIND = "content_or_source_group"
MIN_CLUSTERS = 8  # fewer independent clusters never certify (p = 1, `insufficient_clusters`)
EXACT_MAX_CLUSTERS = 16  # up to here every sign pattern is enumerated
MAX_CLUSTERS = 256  # above this, clusters are merged round-robin into this many independent buckets
MAX_REPLICATES = 100_000
MAX_CI_REPLICATES = 20_000
CI_WORK = 1 << 21  # bootstrap draws per comparison, at most
CHECK_EVERY = 1 << 12  # loop iterations between cancellation checks

_HEX64 = re.compile(r"[0-9a-f]{64}")


class Cancelled(Exception):
    """The request's cancel event was set inside a long loop of the gate or the engine."""


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


MAX_GROUP_BYTES = 256  # a source group name, UTF-8 (`frames.raw_bytes_v2`, `corpus.rs`)


@dataclass(frozen=True)
class Document:
    doc_id: str
    data: bytes
    domain: str = "default"
    # Optional source group: documents of one group are never independent of each other. It is bound
    # into the partition lock and carried on the wire (finding 11d, High), so it cannot change the
    # number of independent clusters without changing the lock and therefore the freeze.
    group: str | None = None

    @functools.cached_property
    def digest(self) -> bytes:
        return hash_parts("localrsi.pretrain.doc.v1", [self.data])


def check_group(group: Any) -> str | None:
    """`None`, or a non-empty UTF-8 name of at most `MAX_GROUP_BYTES` bytes. An empty name is refused,
    so "no group" has exactly one spelling in the lock and on the wire."""
    if group is None:
        return None
    if (
        not isinstance(group, str)
        or not group
        or len(group.encode("utf-8", "surrogatepass")) > MAX_GROUP_BYTES
    ):
        raise ValueError(f"a source group is a non-empty name of at most {MAX_GROUP_BYTES} bytes")
    group.encode("utf-8")  # a lone surrogate is not UTF-8
    return group


def cluster_index(docs: Sequence[Document]) -> dict[str, str]:
    """Document ID -> key of its independent cluster: the connected component of the graph whose
    edges join documents with identical content OR the same source group (finding 11d, High).

    Twelve copies of one text under twelve groups are one cluster, and so are twelve texts of one
    group. The key is `c:` and the smallest content digest of the component, so it depends on the
    bytes and IDs alone, never on a score."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    first_of: dict[tuple[str, Any], str] = {}
    for doc in docs:
        parent.setdefault(doc.doc_id, doc.doc_id)
        for edge in (("c", doc.digest), ("g", check_group(doc.group))):
            if edge[1] is None:
                continue
            held = first_of.setdefault(edge, doc.doc_id)
            union(held, doc.doc_id)
    best: dict[str, str] = {}
    for doc in docs:
        root = find(doc.doc_id)
        key = doc.digest.hex()
        if root not in best or key < best[root]:
            best[root] = key
    return {doc.doc_id: f"c:{best[find(doc.doc_id)]}" for doc in docs}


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


def dedupe(docs: Iterable[Document]) -> tuple[list[Document], list[str]]:
    """Identical content counts once: keeps the smallest ID of every content digest.

    Run before splitting, so two copies of one text can never land on both sides of the Vault.
    Returns the kept documents sorted by ID and the dropped IDs. Duplicate IDs raise.

    The clusters are found on every document BEFORE any is dropped (P5-C2a-fix3 #12): a dropped
    copy can be the only link between two sources. Every kept document of a cluster with a source
    group then carries the cluster key as its group, so the locks and the wire bind the whole
    cluster and `cluster_index` of any partition finds it again. A cluster without a group gets
    none, so a corpus without groups keeps its locks and its split.
    """
    docs = list(docs)
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate document id {doc.doc_id!r}")
        seen.add(doc.doc_id)
    keys = cluster_index(docs)
    grouped = {keys[d.doc_id] for d in docs if d.group is not None}
    best: dict[bytes, Document] = {}
    for doc in docs:
        held = best.get(doc.digest)
        if held is None or doc.doc_id < held.doc_id:
            best[doc.digest] = doc
    kept = sorted(
        (replace(d, group=keys[d.doc_id]) if keys[d.doc_id] in grouped else d for d in best.values()),
        key=lambda d: d.doc_id,
    )
    kept_ids = {d.doc_id for d in kept}
    return kept, sorted(seen - kept_ids)


def split(docs: Iterable[Document], seed: int, fold: int = 0) -> dict[str, list[Document]]:
    """Whole clusters: every document goes where the smallest ID of its cluster goes
    (P5-C2a-fix3 #12), so one cluster never straddles the Vault. A document alone in its cluster
    is placed by its own ID, as before."""
    kept, _ = dedupe(docs)
    keys = cluster_index(kept)
    anchor: dict[str, str] = {}
    for doc in kept:  # sorted by ID: the first of a cluster is its smallest ID
        anchor.setdefault(keys[doc.doc_id], doc.doc_id)
    out: dict[str, list[Document]] = {p: [] for p in PARTITIONS}
    for doc in kept:
        out[partition_of(anchor[keys[doc.doc_id]], seed, fold)].append(doc)
    return out


class LockError(ValueError):
    """A lock object that is not a version-2 lock of a known partition."""


@dataclass(frozen=True)
class CorpusLock:
    partition: str
    documents: int
    bytes: int
    hash: str
    version: int = LOCK_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "partition": self.partition,
            "documents": self.documents,
            "bytes": self.bytes,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> CorpusLock:
        """Strict: exactly the five keys, integer counts, a known partition, 64 lowercase hex."""
        if not isinstance(raw, dict):
            raise LockError("a lock is a JSON object")
        if set(raw) != LOCK_KEYS:
            raise LockError(f"a version-{LOCK_VERSION} lock has exactly the keys {sorted(LOCK_KEYS)}")
        version = raw["version"]
        if isinstance(version, bool) or version != LOCK_VERSION:
            raise LockError(f"lock version must be {LOCK_VERSION}")
        partition = raw["partition"]
        if partition not in PARTITIONS:
            raise LockError("unknown lock partition")
        counts = []
        for key in ("documents", "bytes"):
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise LockError(f"lock {key} must be a non-negative integer")
            counts.append(value)
        digest = raw["hash"]
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise LockError("lock hash must be 64 lowercase hex characters")
        return cls(partition, counts[0], counts[1], digest, version)


LOCK_DOMAIN = "localrsi.pretrain.lock.v2"
LOCK_DOMAIN_GROUPS = "localrsi.pretrain.lock.v2.groups"


def group_part(group: str | None) -> bytes:
    """`0x00` for no group, `0x01` and the UTF-8 name otherwise: one unambiguous part per document."""
    group = check_group(group)
    return b"\x00" if group is None else b"\x01" + group.encode("utf-8")


def lock(partition: str, docs: Sequence[Document]) -> CorpusLock:
    """Lock v2: sha256 over the partition name, then `(doc_id, domain, sha256 of bytes)` sorted by
    ID, then the counts. Order of arrival is ignored. The domain is bound because it steers the
    curriculum sampler. Duplicate IDs raise `LockError`.

    When any document has a source group, the hash runs under `LOCK_DOMAIN_GROUPS` with
    `(doc_id, domain, group_part, digest)` per document, so a group decides the clusters of the
    Sealed test only together with the lock and the freeze (finding 11d, High). A partition without
    groups keeps the hash it always had, so pinned splits and the Vault ledger stay valid."""
    if partition not in PARTITIONS:
        raise LockError("unknown lock partition")
    ordered = sorted(docs, key=lambda d: d.doc_id)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if a.doc_id == b.doc_id:
            raise LockError(f"duplicate document id {a.doc_id!r}")
    try:
        grouped = any(check_group(d.group) is not None for d in ordered)
    except ValueError as error:
        raise LockError(str(error)) from None
    parts = [partition.encode()]
    for doc in ordered:
        if grouped:
            parts += [doc.doc_id.encode(), doc.domain.encode(), group_part(doc.group), doc.digest]
        else:
            parts += [doc.doc_id.encode(), doc.domain.encode(), doc.digest]
    total = sum(len(d.data) for d in ordered)
    parts.append(struct.pack("<QQ", len(ordered), total))
    domain = LOCK_DOMAIN_GROUPS if grouped else LOCK_DOMAIN
    return CorpusLock(partition, len(ordered), total, hash_parts(domain, parts).hex())


def verify_lock(expected: CorpusLock, docs: Sequence[Document], partition: str) -> list[str]:
    """Empty if `docs` are exactly the locked contents of `partition`.

    The caller names the partition it expects, so an inner-holdout lock presented as the Sealed
    lock fails even when the bytes are identical (finding 11c, Medium)."""
    problems = []
    if expected.version != LOCK_VERSION:
        problems.append("version")
    if expected.partition != partition:
        problems.append("partition")
    ids = [d.doc_id for d in docs]
    if len(set(ids)) != len(ids):
        problems.append("duplicate_id")
        return problems
    got = lock(partition, docs)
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
    train_bytes: int = 0
    duplicate_documents: list[str] = field(default_factory=list)
    shared_windows: int = 0
    contaminated_bytes: int = 0
    contaminated_documents: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        """An audit with nothing on one side proves nothing and never passes."""
        return self.eval_bytes == 0 or self.train_bytes == 0

    @property
    def fraction(self) -> float:
        return self.contaminated_bytes / self.eval_bytes if self.eval_bytes else 0.0

    def as_dict(self) -> dict[str, Any]:
        # IDs and counts only: a report never quotes corpus text (an eval byte is a Vault value).
        return {
            "schema_version": SCHEMA_VERSION,
            "ngram": self.ngram,
            "eval_bytes": self.eval_bytes,
            "train_bytes": self.train_bytes,
            "empty": self.empty,
            "duplicate_documents": sorted(self.duplicate_documents),
            "shared_windows": self.shared_windows,
            "contaminated_bytes": self.contaminated_bytes,
            "contaminated_fraction": self.fraction,
            "contaminated_documents": sorted(self.contaminated_documents),
        }


def audit_overlap(
    train: Sequence[Document],
    evaluation: Sequence[Document],
    ngram: int = DEFAULT_NGRAM,
    cancel: threading.Event | None = None,
) -> OverlapReport:
    """Exact duplicates plus shared byte spans between train and eval.

    Eval windows of `ngram` bytes at stride `ngram` go into a map of exact byte strings to their
    postings, and every train position is probed. A shared span of at least `2·ngram - 1` bytes
    always contains one whole eval window, so it is always found. Matches compare bytes, so there
    are no false positives. A matched window is removed from the map, so each posting list is
    processed once and repetitive text cannot make the audit quadratic. Time is linear in train
    bytes (times `ngram` for slicing) plus eval windows; memory is linear in eval bytes / `ngram`.

    Train documents are audited one by one, which is exactly what the sampler trains on: a
    training row never crosses a document boundary (`engine.Sampler`).
    """
    if ngram < 8:
        raise ValueError("ngram must be at least 8 bytes")
    report = OverlapReport(
        ngram=ngram,
        eval_bytes=sum(len(d.data) for d in evaluation),
        train_bytes=sum(len(d.data) for d in train),
    )
    train_digests = {d.digest for d in train}
    windows: dict[bytes, list[tuple[str, int]]] = {}
    duplicate_bytes = 0
    for doc in evaluation:
        _check_cancel(cancel)
        if doc.digest in train_digests:
            report.duplicate_documents.append(doc.doc_id)
            duplicate_bytes += len(doc.data)
            continue
        data = doc.data
        for offset in range(0, len(data) - ngram + 1, ngram):
            windows.setdefault(data[offset : offset + ngram], []).append((doc.doc_id, offset))
    hits: set[tuple[str, int]] = set()
    for doc in train:
        if not windows:
            break  # every eval window has matched already
        _check_cancel(cancel)
        data = doc.data
        for i in range(len(data) - ngram + 1):
            if not i % CHECK_EVERY:
                _check_cancel(cancel)
            found = windows.pop(data[i : i + ngram], None)
            if found is not None:
                hits.update(found)
    report.shared_windows = len(hits)
    report.contaminated_bytes = duplicate_bytes + ngram * len(hits)
    report.contaminated_documents = sorted({doc_id for doc_id, _ in hits} | set(report.duplicate_documents))
    return report


def audit_partitions(
    parts: dict[str, Sequence[Document]], ngram: int = DEFAULT_NGRAM, cancel: threading.Event | None = None
) -> dict[str, OverlapReport]:
    """Every pair of `AUDIT_PAIRS`, keyed `"<train>:<eval>"`. Inner to Sealed is audited too: an
    inner-holdout copy inside the Vault would let selection on the holdout leak into the look."""
    return {
        f"{a}:{b}": audit_overlap(parts.get(a, []), parts.get(b, []), ngram, cancel) for a, b in AUDIT_PAIRS
    }


# ---- bits per byte --------------------------------------------------------------------------


def check_window(window: Any) -> int:
    if isinstance(window, bool) or not isinstance(window, int) or not 1 <= window <= MAX_EVAL_WINDOW:
        raise ValueError(f"eval window must be an integer from 1 to {MAX_EVAL_WINDOW}")
    return window


def eval_windows(docs: Sequence[Document], window: int) -> list[bytes]:
    """Non-overlapping windows inside each document, documents sorted by ID. Every byte is scored
    exactly once, and each window starts from a fresh context. The gate fixes `window`, not the
    genome, so two recipes are always scored under the same protocol."""
    check_window(window)
    out = []
    for doc in sorted(docs, key=lambda d: d.doc_id):
        data = doc.data
        out += [data[i : i + window] for i in range(0, len(data), window)]
    return out


def eval_protocol(window: int) -> dict[str, Any]:
    return {"protocol": EVAL_PROTOCOL, "window": check_window(window)}


@dataclass(frozen=True)
class BpbResult:
    bpb: float
    perplexity: float
    nll_nats: float
    scored_bytes: int
    problems: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.problems and math.isfinite(self.bpb) and self.bpb >= 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "bpb": self.bpb if self.valid else None,
            "perplexity": self.perplexity if self.valid and math.isfinite(self.perplexity) else None,
            "nll_nats_per_byte": self.nll_nats if self.valid else None,
            "scored_bytes": self.scored_bytes,
            "problems": list(self.problems),
        }


class ExactSum:
    """A running sum that rounds once: Shewchuk's partials, as `math.fsum` keeps them. Adding values
    one chunk at a time gives exactly `math.fsum` of all of them, so streaming an evaluation never
    changes its BPB (finding 11d, High: evaluation materialized every window and score)."""

    __slots__ = ("partials",)

    def __init__(self) -> None:
        self.partials: list[float] = []

    def add(self, x: float) -> None:
        i = 0
        for y in self.partials:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo:
                self.partials[i] = lo
                i += 1
            x = hi
        self.partials[i:] = [x]

    def value(self) -> float:
        return math.fsum(self.partials)


class BitsAccumulator:
    """Streams per-byte log2 probabilities into the numbers BPB needs: count, exact sum and the
    reasons a score is refused. Memory is constant in the number of bytes scored."""

    def __init__(self) -> None:
        self.n = 0
        self.total = ExactSum()
        self.non_finite = False
        self.positive = False
        self.misaligned = False

    def add_chunk(
        self, log2_probs: Sequence[float], expected: int | None = None, into: ExactSum | None = None
    ) -> None:
        """Adds one backend answer; `into` also receives every cleaned value (a document's own sum).
        With `expected`, a chunk with another number of scores than bytes is an alignment fault
        (finding 11d, Medium) and adds nothing, so another chunk can never balance it."""
        if expected is not None and len(log2_probs) != expected:
            self.misaligned = True
            return
        for v in log2_probs:
            v = float(v)
            if not math.isfinite(v):
                self.non_finite = True
                continue
            if v > LOGPROB_NOISE:
                self.positive = True
                continue
            v = min(v, 0.0)
            self.total.add(v)
            if into is not None:
                into.add(v)
        self.n += len(log2_probs)

    def problems(self, expected_bytes: int) -> list[str]:
        problems = []
        if self.misaligned:
            problems.append("alignment")  # a chunk had more or fewer scores than bytes
        if self.n != expected_bytes:
            problems.append("coverage")  # skipped or invented bytes
        if self.non_finite:
            problems.append("non_finite_logprob")
        if self.positive:
            problems.append("probability_above_one")
        if self.n == 0:
            problems.append("empty")
        return problems

    def result(self, expected_bytes: int) -> BpbResult:
        problems = self.problems(expected_bytes)
        if problems:
            return BpbResult(math.inf, math.inf, math.inf, self.n, tuple(problems))
        bits = max(0.0, -self.total.value() / self.n)  # every value is <= 0: only -0.0 becomes 0.0
        # A diverged model can score thousands of bits per byte; 2**bits would overflow a float.
        perplexity = 2.0**bits if bits < 1000.0 else math.inf
        return BpbResult(bits, perplexity, bits * math.log(2.0), self.n)


def clean_log2_probs(log2_probs: Sequence[float]) -> tuple[list[float], list[str]]:
    """Clamps float noise in (0, LOGPROB_NOISE] to 0. Problems for non-finite or positive values."""
    problems = []
    out = []
    non_finite = positive = False
    for v in log2_probs:
        if not math.isfinite(v):
            non_finite = True
            out.append(v)
        elif v > LOGPROB_NOISE:
            positive = True
            out.append(v)
        else:
            out.append(min(v, 0.0))
    if non_finite:
        problems.append("non_finite_logprob")
    if positive:
        problems.append("probability_above_one")
    return out, problems


def bits_per_byte(log2_probs: Sequence[float], expected_bytes: int) -> BpbResult:
    """BPB from per-byte log2 probabilities, refusing anything that could flatter a model."""
    acc = BitsAccumulator()
    acc.add_chunk(log2_probs)
    return acc.result(expected_bytes)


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

    def __post_init__(self) -> None:
        # Ceilings may be infinite (no ceiling), never NaN, zero or negative (finding 11d, Medium).
        for name in ("wall_seconds", "step_seconds_ceiling"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"policy.{name} must be a positive number or infinity")
        if not _count(self.memory_bytes_ceiling) or self.memory_bytes_ceiling < 1:
            raise ValueError("policy.memory_bytes_ceiling must be a positive integer")
        for name in ("max_contaminated_fraction", "wall_tolerance", "gain_ref", "headroom"):
            if not _finite_nonneg(getattr(self, name)):
                raise ValueError(f"policy.{name} must be a finite number >= 0")
        if not (self.gain_ref > 0 and self.headroom <= 1):
            raise ValueError("policy.gain_ref must be positive and policy.headroom at most 1")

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

    # ok | non_finite | diverged | oom | step_time | wall_clock | cancelled | preflight | skipped
    status: str
    steps: int
    tokens_seen: int
    tokens_per_step: int
    # Exactly the tokens of one step of this genome on this backend (P5-C2a-fix4 #11).
    step_tokens: int
    wall_seconds: float
    step_seconds: Sequence[float]
    peak_memory_bytes: int
    initial_loss: float
    final_loss: float
    losses: int  # number of recorded losses
    non_finite_grads: int = 0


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
        # Only an accepted run has a rankable BPB. A failed or rejected run keeps its measurement
        # under `measured_bpb`, so a caller that ranks by `bpb` can never advance it (11c, High).
        accepted = self.verdict == "accepted"
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict,
            "reward": self.reward,
            "integrity": self.integrity,
            "failures": self.failures,
            "components": self.components,
            "bpb": self.bpb if accepted else None,
            "measured_bpb": self.bpb,
            "baseline_bpb": self.baseline_bpb,
        }


def _finite_nonneg(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _count(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


RUN_STATUSES = frozenset({"ok", "non_finite", "non_finite_grad", "diverged", "oom", "step_time",
                          "wall_clock", "cancelled", "preflight", "skipped"})  # fmt: skip


def _real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def check_reference(baseline_bpb: Any) -> float | None:
    """`None` (the baseline itself is being scored), or a positive finite BPB. Anything else is a
    caller error, never a silent gain of zero (finding 11d, Medium)."""
    if baseline_bpb is None:
        return None
    if not _real(baseline_bpb) or not math.isfinite(baseline_bpb) or baseline_bpb <= 0:
        raise ValueError("the reference BPB must be a positive finite number")
    return float(baseline_bpb)


def measurement_problems(facts: RunFacts) -> list[str]:
    """Every measured scalar must be a finite, non-negative number of the right type, checked on
    its own and not only through `problems` (finding 11c, Medium: NaN wall time was accepted).
    The two losses must be real numbers; whether they are finite is a failure, decided in
    `assess` for each of them independently (finding 11d, Medium: `initial_loss=NaN` passed)."""
    out = []
    if facts.status not in RUN_STATUSES:
        out.append("measurement_status")
    for name in ("initial_loss", "final_loss"):
        if not _real(getattr(facts, name)):
            out.append(f"measurement_{name}")
    for name in ("steps", "tokens_seen", "tokens_per_step", "step_tokens", "peak_memory_bytes",
                 "losses", "non_finite_grads"):  # fmt: skip
        if not _count(getattr(facts, name)):
            out.append(f"measurement_{name}")
    if not _finite_nonneg(facts.wall_seconds):
        out.append("measurement_wall_seconds")
    if not all(_finite_nonneg(s) for s in facts.step_seconds):
        out.append("measurement_step_seconds")
    return out


def _soft(value: float, ceiling: float, headroom: float) -> float:
    """1 up to `headroom · ceiling`, then linear to 0.5 at the ceiling."""
    if ceiling <= 0 or not math.isfinite(ceiling):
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
    extra_integrity: Sequence[str] = (),
) -> Assessment:
    """Deterministic verdict and reward.

    Integrity violations score -0.2, below every honest outcome. Failures score -0.1. An honest
    run scores `r_bpb · r_mem · r_time` in [0, 1]. `baseline_bpb` is checked by `check_reference`
    and raises `ValueError` when it is not `None` or a positive finite number.
    """
    baseline_bpb = check_reference(baseline_bpb)
    integrity: list[str] = [f"eval_lock_{p}" for p in lock_problems]
    integrity += list(extra_integrity)
    failures: list[str] = []
    measured = measurement_problems(facts)
    integrity += measured
    if overlap is not None:
        if overlap.empty:
            integrity.append("audit_empty")
        elif overlap.fraction > policy.max_contaminated_fraction:
            integrity.append("contamination")
    if evaluation is not None:
        # PE-03: a non-finite or above-one probability is an integrity violation, not a failure.
        integrity += [f"eval_{p}" for p in evaluation.problems]
        if not evaluation.problems and not evaluation.valid:
            integrity.append("eval_bpb_invalid")  # NaN, infinite or negative BPB without a reason
    if measured:
        bpb = evaluation.bpb if evaluation is not None and evaluation.valid else None
        return Assessment("rejected_integrity", PENALTY_INTEGRITY, integrity, failures, {}, bpb, baseline_bpb)
    # Accounting: numbers that must agree with each other if nobody lied.
    if facts.losses != facts.steps:
        integrity.append("accounting_losses")
    if facts.tokens_seen != facts.steps * facts.tokens_per_step:
        integrity.append("accounting_tokens")
    # P5-C2a-fix4 #11: every completed step trains on the whole batch the backend takes, no fewer.
    if facts.steps and facts.tokens_per_step != facts.step_tokens:
        integrity.append("accounting_batch")
    if len(facts.step_seconds) != facts.steps:
        integrity.append("accounting_steps")
    if math.fsum(facts.step_seconds) > facts.wall_seconds * (1 + 1e-9) + 1e-9:
        integrity.append("accounting_wall_clock")

    if (
        facts.status == "non_finite"
        or not math.isfinite(facts.initial_loss)
        or not math.isfinite(facts.final_loss)
    ):
        failures.append("non_finite_loss")
    if facts.non_finite_grads:
        failures.append("non_finite_grad")
    if facts.status == "diverged" or (
        math.isfinite(facts.final_loss)
        and math.isfinite(facts.initial_loss)
        and facts.final_loss > DIVERGENCE_RATIO * facts.initial_loss
    ):
        failures.append("diverged")
    if facts.status == "oom" or facts.peak_memory_bytes > policy.memory_bytes_ceiling:
        failures.append("memory_ceiling")
    if facts.status == "wall_clock" or facts.wall_seconds > policy.wall_seconds * (1 + policy.wall_tolerance):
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

    gain = 0.0 if baseline_bpb is None else (baseline_bpb - bpb) / baseline_bpb
    r_bpb = min(1.0, max(0.0, gain / policy.gain_ref))
    r_mem = _soft(float(facts.peak_memory_bytes), float(policy.memory_bytes_ceiling), policy.headroom)
    r_time = _soft(median(list(facts.step_seconds)), policy.step_seconds_ceiling, policy.headroom)
    reward = r_bpb * r_mem * r_time
    components = {"gain": gain, "r_bpb": r_bpb, "r_mem": r_mem, "r_time": r_time}
    return Assessment("accepted", reward, [], [], components, bpb, baseline_bpb)


# ---- Sealed comparison: independent clusters ------------------------------------------------


@dataclass(frozen=True)
class ClusterScores:
    """Total bits and bytes per independent cluster, sorted by cluster key."""

    keys: tuple[str, ...]
    bits: tuple[float, ...]
    sizes: tuple[int, ...]


def cluster_totals(docs: Sequence[Document], doc_bits: dict[str, float]) -> ClusterScores:
    """Sums the bits of every document into its cluster (`cluster_index`). Two documents with
    identical content, or of one source group, or joined through a chain of either, are one
    cluster, so a corpus cannot gain evidence by repeating itself (findings 11c and 11d, High)."""
    keys_of = cluster_index(docs)
    parts: dict[str, list[float]] = {}
    sizes: dict[str, int] = {}
    for doc in sorted(docs, key=lambda d: d.doc_id):
        key = keys_of[doc.doc_id]
        parts.setdefault(key, []).append(doc_bits[doc.doc_id])
        sizes[key] = sizes.get(key, 0) + len(doc.data)
    keys = tuple(sorted(k for k in parts if sizes[k] > 0))  # an empty document carries no evidence
    return ClusterScores(keys, tuple(math.fsum(parts[k]) for k in keys), tuple(sizes[k] for k in keys))


def source_clusters(docs: Sequence[Document]) -> int:
    """Independent clusters with at least one byte: what `PairedComparison.source_clusters` must be."""
    keys_of = cluster_index(docs)
    return len({keys_of[d.doc_id] for d in docs if d.data})


def cluster_scores(docs: Sequence[Document], log2_probs: Sequence[float]) -> ClusterScores:
    """Splits the scored stream of `eval_windows(docs, w)` back into documents (windows never cross
    a document, so document `i` owns the next `len(doc)` scores) and sums bits per cluster."""
    ordered = sorted(docs, key=lambda d: d.doc_id)
    if len(log2_probs) != sum(len(d.data) for d in ordered):
        raise ValueError("scores do not cover the documents")
    cleaned, problems = clean_log2_probs(log2_probs)
    if problems:
        raise ValueError("scores are not valid log-probabilities")
    doc_bits: dict[str, float] = {}
    offset = 0
    for doc in ordered:
        n = len(doc.data)
        doc_bits[doc.doc_id] = -math.fsum(cleaned[offset : offset + n])
        offset += n
    return cluster_totals(ordered, doc_bits)


@dataclass(frozen=True)
class TestSettings:
    """Predeclared in the freeze manifest; the Sealed look cannot change them."""

    min_clusters: int = MIN_CLUSTERS
    exact_max_clusters: int = EXACT_MAX_CLUSTERS
    max_clusters: int = MAX_CLUSTERS
    replicates: int = 10_000
    ci_replicates: int = 2_000

    def __post_init__(self) -> None:
        def integer(name: str, lo: int, hi: int) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise ValueError(f"test.{name} must be an integer from {lo} to {hi}")

        # The floor of 8 clusters is not negotiable: it is what keeps 1 or 4 clusters from certifying.
        integer("min_clusters", MIN_CLUSTERS, 4096)
        integer("exact_max_clusters", 1, 20)
        integer("max_clusters", self.min_clusters, 1024)
        integer("replicates", 99, MAX_REPLICATES)
        integer("ci_replicates", 99, MAX_CI_REPLICATES)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": TEST_METHOD,
            "cluster": CLUSTER_KIND,
            "min_clusters": self.min_clusters,
            "exact_max_clusters": self.exact_max_clusters,
            "max_clusters": self.max_clusters,
            "replicates": self.replicates,
            "ci_replicates": self.ci_replicates,
            "ci_level_pct": 95,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> TestSettings:
        if not isinstance(raw, dict):
            raise ValueError("test settings must be an object")
        expected = set(cls().as_dict())
        if set(raw) != expected:
            raise ValueError(f"test settings have exactly the keys {sorted(expected)}")
        level = raw["ci_level_pct"]
        if (
            raw["method"] != TEST_METHOD
            or raw["cluster"] != CLUSTER_KIND
            or type(level) is not int
            or level != 95
        ):
            raise ValueError("unsupported test method, cluster kind or CI level")
        return cls(
            raw["min_clusters"], raw["exact_max_clusters"], raw["max_clusters"],
            raw["replicates"], raw["ci_replicates"],
        )  # fmt: skip


@dataclass(frozen=True)
class PairedComparison:
    status: str  # tested | insufficient_clusters
    method: str | None  # sign_flip_exact | sign_flip_monte_carlo
    delta_bpb: float  # baseline minus candidate, pooled; positive means the candidate is better
    ci_low: float | None
    ci_high: float | None
    p_value: float  # one-sided, H0: cluster differences are symmetric about zero
    clusters: int
    source_clusters: int  # before merging into at most `max_clusters` buckets
    positive_clusters: int
    replicates: int  # sign patterns evaluated (all 2^G when exact)
    ci_replicates: int
    # P5-C2a-fix3 #10: the merged per-cluster bit differences `D_g`, in the order the test used
    # them (at most `max_clusters` finite floats), so the core can recompute the counts, the
    # effect and the p-value instead of taking them on trust.
    nonzero_clusters: int
    cluster_deltas: tuple[float, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "method": self.method,
            "delta_bpb": self.delta_bpb,
            "ci95": None if self.ci_low is None else [self.ci_low, self.ci_high],
            "p_value": self.p_value,
            "clusters": self.clusters,
            "source_clusters": self.source_clusters,
            "positive_clusters": self.positive_clusters,
            "nonzero_clusters": self.nonzero_clusters,
            "cluster_deltas": list(self.cluster_deltas),
            "replicates": self.replicates,
            "ci_replicates": self.ci_replicates,
            "test": TEST_METHOD,
            "null": "per-cluster paired bit differences are symmetric about zero",
        }


def _merge(keys: Sequence[str], values: Sequence[float], sizes: Sequence[int], limit: int):
    """At most `limit` clusters: above it, the cluster of rank `r` in key order joins bucket
    `r % limit`. The assignment depends on the keys only, never on a score, so a sum of
    independent clusters stays independent of the other sums, and symmetric under H0."""
    if len(keys) <= limit:
        return list(values), list(sizes)
    acc: list[list[float]] = [[] for _ in range(limit)]
    size = [0] * limit
    for rank, (_, value, n) in enumerate(sorted(zip(keys, values, sizes, strict=True))):
        acc[rank % limit].append(value)
        size[rank % limit] += n
    return [math.fsum(a) for a in acc], size


def _exact_integers(values: Sequence[float]) -> list[int]:
    """The same values as integers on one power-of-two scale, so every sum below is exact."""
    ratios = [v.as_integer_ratio() for v in values]
    scale = max(d for _, d in ratios)
    return [n * (scale // d) for n, d in ratios]


def _subset_sums(values: Sequence[int]) -> list[int]:
    """`out[mask]` is the sum of `values[j]` for every bit `j` set in `mask`."""
    out = [0]
    for v in values:
        out = out + [s + v for s in out]
    return out


def _sign_flip_exact(ints: Sequence[int]) -> tuple[int, int]:
    """(#sign patterns with T* >= T, 2^G). With `s_g` in {+1, -1}, `T* = 2·P - S` where `P` sums the
    plus clusters and `S` all of them, so `T* >= T = S` exactly when `P >= S`. Meet in the middle."""
    total = sum(ints)
    half = len(ints) // 2
    left, right = _subset_sums(ints[:half]), sorted(_subset_sums(ints[half:]))
    count = sum(len(right) - bisect.bisect_left(right, total - a) for a in left)
    return count, 1 << len(ints)


def _sign_flip_monte_carlo(
    ints: Sequence[int], replicates: int, rng: SplitMix64, cancel: threading.Event | None
) -> int:
    """#random sign patterns with T* >= T. Eight clusters per byte of the random stream, looked up
    in a table of subset sums, so a replicate costs G/8 additions."""
    total = sum(ints)
    tables = [_subset_sums(ints[i : i + 8]) for i in range(0, len(ints), 8)]
    count = 0
    for r in range(replicates):
        if not r % CHECK_EVERY:
            _check_cancel(cancel)
        acc, word, left = 0, 0, 0
        for table in tables:
            if left < 8:
                word, left = rng.next_u64(), 64
            acc += table[word & (len(table) - 1)]
            word >>= 8
            left -= 8
        if acc >= total:
            count += 1
    return count


def _cluster_ci(
    diffs: Sequence[float],
    sizes: Sequence[int],
    point: float,
    replicates: int,
    rng: SplitMix64,
    cancel: threading.Event | None,
) -> tuple[float, float]:
    """Percentile cluster bootstrap of the pooled ratio, widened by `sqrt(G / (G - 1))` around the
    point: the plain bootstrap variance of a mean is `(G - 1) / G` of the unbiased one, which makes
    small-G intervals too narrow. For reporting only; certification uses the p-value."""
    g = len(diffs)
    stats = []
    for r in range(replicates):
        if not r % 256:
            _check_cancel(cancel)
        picks = [rng.below(g) for _ in range(g)]
        stats.append(math.fsum(diffs[i] for i in picks) / sum(sizes[i] for i in picks))
    stats.sort()
    low = stats[int(math.floor(0.025 * (replicates - 1)))]
    high = stats[int(math.ceil(0.975 * (replicates - 1)))]
    widen = math.sqrt(g / (g - 1))
    return point - widen * (point - low), point + widen * (high - point)


def paired_cluster_test(
    candidate: ClusterScores,
    baseline: ClusterScores,
    seed: int,
    settings: TestSettings | None = None,
    cancel: threading.Event | None = None,
) -> PairedComparison:
    """Paired sign-flip test over independent clusters (finding 11c, High: calibration).

    `D_g = bits_baseline_g - bits_candidate_g`, `T = sum D_g`. Under H0 each `D_g` is symmetric
    about zero, so every sign pattern is equally likely and `p = #{T* >= T} / #patterns` is exact:
    over all `2^G` patterns when `G <= exact_max_clusters`, else over `R` random patterns plus the
    observed one, `p = (1 + b) / (R + 1)`, which is valid for every `R`. With fixed `sum D_g^2`
    the sum is a monotone function of the studentized mean, so the test is also asymptotically
    valid when H0 holds only for the mean. Fewer than `min_clusters` clusters give `p = 1`.
    One cluster can never give less than `1/2`, and 4 identical gains not less than `1/16`.
    """
    settings = settings or TestSettings()
    if candidate.keys != baseline.keys or candidate.sizes != baseline.sizes:
        raise ValueError("candidate and baseline must be scored on the same clusters")
    diffs = [math.fsum([b, -c]) for b, c in zip(baseline.bits, candidate.bits, strict=True)]
    if not all(math.isfinite(d) for d in diffs):
        raise ValueError("cluster differences must be finite")
    source = len(diffs)
    diffs, sizes = _merge(candidate.keys, diffs, candidate.sizes, settings.max_clusters)
    g = len(diffs)
    total_bytes = sum(sizes)
    point = math.fsum(diffs) / total_bytes if total_bytes else 0.0
    positive = sum(1 for d in diffs if d > 0)
    nonzero = sum(1 for d in diffs if d != 0)
    deltas = tuple(diffs)  # P5-C2a-fix3 #10: what the core recomputes `p` from
    if g < settings.min_clusters:
        return PairedComparison(
            "insufficient_clusters", None, point, None, None, 1.0, g, source, positive, 0, 0,
            nonzero, deltas,
        )  # fmt: skip
    ints = _exact_integers(diffs)
    if g <= settings.exact_max_clusters:
        count, patterns = _sign_flip_exact(ints)
        p, method, replicates = count / patterns, "sign_flip_exact", patterns
    else:
        rng = SplitMix64.derive(seed, "sealed-sign-flip")
        count = _sign_flip_monte_carlo(ints, settings.replicates, rng, cancel)
        p = (1 + count) / (settings.replicates + 1)
        method, replicates = "sign_flip_monte_carlo", settings.replicates
    ci_reps = max(99, min(settings.ci_replicates, CI_WORK // g))
    low, high = _cluster_ci(
        diffs, sizes, point, ci_reps, SplitMix64.derive(seed, "sealed-cluster-ci"), cancel
    )
    return PairedComparison(
        "tested", method, point, low, high, min(1.0, p), g, source, positive, replicates, ci_reps,
        nonzero, deltas,
    )  # fmt: skip


# ---- freeze manifest ------------------------------------------------------------------------


class ManifestError(ValueError):
    """A freeze manifest that is not a complete, well-typed version-2 manifest."""


@dataclass(frozen=True)
class FrozenRun:
    exact: str
    steps: int
    schedule_steps: int

    def as_dict(self) -> dict[str, Any]:
        return {"exact": self.exact, "steps": self.steps, "schedule_steps": self.schedule_steps}


@dataclass(frozen=True)
class FrozenExperiment:
    finalists: tuple[FrozenRun, ...]
    baseline: FrozenRun
    locks: dict[str, CorpusLock]
    seed: int
    backend: str
    eval_window: int
    test: TestSettings
    memory_bytes_max: int
    wall_seconds_max: int | None
    step_milliseconds_max: int
    multiplicity: str
    alpha: float

    @property
    def step_seconds_max(self) -> float:
        return self.step_milliseconds_max / 1000.0


MANIFEST_KEYS = frozenset({"schema", "seed", "backend", "baseline", "finalists", "locks", "eval", "audit",
                           "test", "limits", "multiplicity"})  # fmt: skip
LIMIT_KEYS = frozenset({"memory_bytes_max", "wall_seconds_max", "step_milliseconds_max"})
MAX_FINALISTS = 64
MAX_STEPS = 10_000_000
MAX_STEP_MILLISECONDS = 10**10
# `05` section 5: the Vault correction the core applies, frozen before the look (finding 11e, High:
# `--fwer` and BY requests silently received BH).
CORRECTIONS = ("bh", "by", "holm")


def _int_field(raw: dict[str, Any], key: str, lo: int, hi: int, where: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ManifestError(f"{where}.{key} must be an integer from {lo} to {hi}")
    return value


def _frozen_run(raw: Any, where: str) -> FrozenRun:
    if not isinstance(raw, dict) or set(raw) != {"exact", "steps", "schedule_steps"}:
        raise ManifestError(f"{where} has exactly the keys exact, steps, schedule_steps")
    exact = raw["exact"]
    if not isinstance(exact, str) or not _HEX64.fullmatch(exact):
        raise ManifestError(f"{where}.exact must be a genome fingerprint")
    steps = _int_field(raw, "steps", 1, MAX_STEPS, where)
    # A time-based run may pass its horizon; the LR then stays at the floor, also on replay.
    horizon = _int_field(raw, "schedule_steps", 1, MAX_STEPS, where)
    return FrozenRun(exact, steps, horizon)


def freeze_manifest(
    finalists: Sequence[FrozenRun],
    baseline: FrozenRun,
    locks: dict[str, CorpusLock],
    seed: int,
    backend: str,
    eval_window: int = DEFAULT_EVAL_WINDOW,
    test: TestSettings | None = None,
    memory_bytes_max: int = 2 * 1024**3,
    wall_seconds_max: int | None = None,
    step_milliseconds_max: int = 10_000,
    correction: str = "bh",
    alpha: str = "0.05",
) -> dict[str, Any]:
    """The complete experiment the Vault Gate will run, frozen before the Vault opens.

    Only integers, strings and null, so the Rust core and this worker serialize it to identical
    canonical JSON and agree on `freeze_hash`. Every setting that can change a Sealed p-value is
    inside: both recipes with their pinned steps and schedule horizons, the three partition locks,
    the seed, the resolved backend, the evaluation window, the audit policy, the test, the rung's
    wall, step and memory ceilings that the replay must keep, and the Vault correction."""
    manifest = {
        "schema": FREEZE_SCHEMA,
        "seed": seed,
        "backend": backend,
        "baseline": baseline.as_dict(),
        "finalists": [f.as_dict() for f in finalists],
        "locks": {p: locks[p].as_dict() for p in PARTITIONS},
        "eval": eval_protocol(eval_window),
        "audit": {
            "ngram_bytes": CERTIFIED_NGRAM,
            "max_contaminated_ppm": CERTIFIED_TOLERANCE_PPM,
            "pairs": [f"{a}:{b}" for a, b in AUDIT_PAIRS],
        },
        "test": (test or TestSettings()).as_dict(),
        "limits": {
            "memory_bytes_max": memory_bytes_max,
            "wall_seconds_max": wall_seconds_max,
            "step_milliseconds_max": step_milliseconds_max,
        },
        "multiplicity": {"method": correction, "alpha": alpha},
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(raw: Any) -> FrozenExperiment:
    """Strict schema check of a version-2 freeze manifest. Unknown, missing or mistyped keys, an
    unresolved backend and any audit policy other than PE-02's (n = 50, tolerance 0) are refused."""
    if not isinstance(raw, dict) or set(raw) != MANIFEST_KEYS:
        raise ManifestError(f"a freeze manifest has exactly the keys {sorted(MANIFEST_KEYS)}")
    if raw["schema"] != FREEZE_SCHEMA:
        raise ManifestError(f"schema must be {FREEZE_SCHEMA}")
    seed = _int_field(raw, "seed", 0, 2**64 - 1, "manifest")
    backend = raw["backend"]
    if not isinstance(backend, str) or backend == "auto" or not backend:
        raise ManifestError("backend must be the resolved backend name, not auto")
    finalists_raw = raw["finalists"]
    if not isinstance(finalists_raw, list) or not 1 <= len(finalists_raw) <= MAX_FINALISTS:
        raise ManifestError(f"finalists must be a list of 1 to {MAX_FINALISTS}")
    finalists = tuple(_frozen_run(f, f"finalists[{i}]") for i, f in enumerate(finalists_raw))
    if len({f.exact for f in finalists}) != len(finalists):
        raise ManifestError("a finalist appears twice")
    baseline = _frozen_run(raw["baseline"], "baseline")
    locks_raw = raw["locks"]
    if not isinstance(locks_raw, dict) or set(locks_raw) != set(PARTITIONS):
        raise ManifestError("locks has exactly fit, inner_holdout and sealed_vault")
    locks: dict[str, CorpusLock] = {}
    for name in PARTITIONS:
        try:
            locks[name] = CorpusLock.from_dict(locks_raw[name])
        except LockError as error:
            raise ManifestError(f"locks.{name}: {error}") from None
        if locks[name].partition != name:
            raise ManifestError(f"locks.{name} is the lock of another partition")
    evaluation = raw["eval"]
    if not isinstance(evaluation, dict) or set(evaluation) != {"protocol", "window"}:
        raise ManifestError("eval has exactly protocol and window")
    if evaluation["protocol"] != EVAL_PROTOCOL:
        raise ManifestError(f"eval.protocol must be {EVAL_PROTOCOL}")
    window = _int_field(evaluation, "window", 1, MAX_EVAL_WINDOW, "eval")
    audit = raw["audit"]
    if (
        audit
        != {
            "ngram_bytes": CERTIFIED_NGRAM,
            "max_contaminated_ppm": CERTIFIED_TOLERANCE_PPM,
            "pairs": [f"{a}:{b}" for a, b in AUDIT_PAIRS],
        }
        or type(audit.get("ngram_bytes")) is not int
        or type(audit.get("max_contaminated_ppm")) is not int
    ):
        raise ManifestError("audit must be PE-02's fixed policy: 50-byte windows, zero tolerance, all pairs")
    try:
        test = TestSettings.from_dict(raw["test"])
    except ValueError as error:
        raise ManifestError(str(error)) from None
    limits = raw["limits"]
    if not isinstance(limits, dict) or set(limits) != LIMIT_KEYS:
        raise ManifestError(f"limits has exactly {sorted(LIMIT_KEYS)}")
    memory = _int_field(limits, "memory_bytes_max", 1, 2**63 - 1, "limits")
    wall = limits["wall_seconds_max"]
    if wall is not None:
        wall = _int_field(limits, "wall_seconds_max", 1, 10**7, "limits")
    # The step ceiling of the rung the finalists were ranked on: the replay keeps it (11d, High).
    step = _int_field(limits, "step_milliseconds_max", 1, MAX_STEP_MILLISECONDS, "limits")
    multiplicity = raw["multiplicity"]
    if not isinstance(multiplicity, dict) or set(multiplicity) != {"method", "alpha"}:
        raise ManifestError("multiplicity has exactly method and alpha")
    method, alpha_text = multiplicity["method"], multiplicity["alpha"]
    if method not in CORRECTIONS:
        raise ManifestError(f"multiplicity.method must be one of {list(CORRECTIONS)}")
    try:
        alpha = float(alpha_text) if isinstance(alpha_text, str) and len(alpha_text) <= 32 else math.nan
    except ValueError:
        alpha = math.nan
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ManifestError("multiplicity.alpha must be a decimal string of a level in (0, 1)")
    return FrozenExperiment(
        finalists, baseline, locks, seed, backend, window, test, memory, wall, step, method, alpha
    )


def freeze_hash(manifest: dict[str, Any]) -> str:
    """`sha256` (length-prefixed, `_util.hash_parts`) of the canonical JSON of the manifest."""
    return hash_parts(FREEZE_SCHEMA, [canonical_json(manifest)]).hex()
