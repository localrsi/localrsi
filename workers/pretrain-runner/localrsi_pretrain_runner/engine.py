"""Training engine: backends, curriculum sampler, learning-rate schedules, budgeted loop.

The loop, not the backend, owns every number the gate later checks: the clock, step count, tokens,
step times, peak memory and the stop reason. A backend only computes a loss, applies an update and
scores bytes.

| Backend | Needs | Model | Peak memory from |
| :--- | :--- | :--- | :--- |
| `numpy` | NumPy | the reference transformer, float64, manual backward | `tracemalloc` |
| `python` | nothing | byte MLP-LM proxy, compact vocabulary with escape | `tracemalloc` |
| `mlx` | `mlx` | the reference transformer, float32, autograd | `mx.get_peak_memory` |
| `torch` | `torch` | the reference transformer, float32, autograd | `torch.cuda.max_memory_allocated` |

`auto` picks `mlx` on Apple Silicon when installed, then `numpy`, then `python`. It never picks
`torch`, whose import alone takes seconds; name it explicitly.
"""

from __future__ import annotations

import bisect
import hashlib
import importlib.util
import math
import platform
import struct
import threading
import tracemalloc
from array import array
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ._util import Clock, MonotonicClock, SplitMix64, median
from .eval_gate import (
    DEFAULT_EVAL_WINDOW,
    WALL_TOLERANCE,
    BitsAccumulator,
    BpbResult,
    Cancelled,
    ClusterScores,
    Document,
    ExactSum,
    RunFacts,
    check_window,
    cluster_totals,
)
from .genome import BOS, mlp_hidden, param_counts

BACKENDS = ("numpy", "python", "mlx", "torch")
ACCELERATOR_LIMIT_BYTES = 0  # set from Welcome; 0 = no limit
EARLY_DIVERGENCE = 3.0  # stop at once when a loss exceeds 3x the first loss


class Trainer(Protocol):
    name: str
    ignored_fields: list[str]

    def step(self, batch_x: list[list[int]], batch_y: list[list[int]], lr: float) -> tuple[float, float]: ...

    def log2_probs(self, windows: list[bytes]) -> list[float]: ...

    def parameter_count(self) -> int: ...


class PreflightError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def available() -> dict[str, bool]:
    """Which backends can load, without importing any of them."""
    found = {name: importlib.util.find_spec(name) is not None for name in ("numpy", "mlx", "torch")}
    return {"numpy": found["numpy"], "python": True, "mlx": found["mlx"], "torch": found["torch"]}


def resolve(name: str) -> str:
    have = available()
    if name == "auto":
        apple = platform.system() == "Darwin" and platform.machine() == "arm64"
        if apple and have["mlx"]:
            return "mlx"
        return "numpy" if have["numpy"] else "python"
    if name not in BACKENDS:
        raise PreflightError("backend_unknown", f"unknown backend {name!r}")
    if not have[name]:
        raise PreflightError("backend_unavailable", f"backend {name!r} is not installed")
    return name


def library_versions() -> list[str]:
    """`name=version` for the receipt and the Hello frame. Sorted; imports nothing new."""
    import sys

    out = [f"python={platform.python_version()}"]
    for name in ("numpy", "mlx", "torch"):
        module = sys.modules.get(name)
        if module is not None:
            out.append(f"{name}={getattr(module, '__version__', 'unknown')}")
    return sorted(out)


def build(genome: dict[str, Any], seed: int, backend: str, train_docs: Sequence[Document]) -> Trainer:
    backend = resolve(backend)
    init_seed = SplitMix64.derive(seed, "init").next_u64()
    if backend == "numpy":
        from .numpy_backend import NumpyTransformer

        return NumpyTransformer(genome, init_seed)
    if backend == "python":
        from .python_backend import PythonMlp

        return PythonMlp(genome, init_seed, _alphabet(train_docs))
    if backend == "mlx":
        from .mlx_backend import MlxTransformer, set_memory_limit

        if ACCELERATOR_LIMIT_BYTES:
            set_memory_limit(ACCELERATOR_LIMIT_BYTES)
        return MlxTransformer(genome, init_seed)
    from .torch_backend import TorchTransformer
    from .torch_backend import set_memory_limit as set_torch_limit

    if ACCELERATOR_LIMIT_BYTES:
        set_torch_limit(ACCELERATOR_LIMIT_BYTES)
    return TorchTransformer(genome, init_seed)


def set_accelerator_limit(memory_limit_bytes: int) -> None:
    """From the Welcome frame: MLX and CUDA get 0.80 of the worker's limit (`02` 7.4, TR-51).
    Applied when a backend is built, because frameworks are imported lazily."""
    global ACCELERATOR_LIMIT_BYTES
    ACCELERATOR_LIMIT_BYTES = int(0.8 * memory_limit_bytes) if memory_limit_bytes > 0 else 0


# ---- schedule -------------------------------------------------------------------------------


def learning_rate(genome: dict[str, Any], progress: float) -> float:
    """Learning rate at `progress` = step / schedule horizon, in [0, 1] (see `Budget`)."""
    s, peak = genome["schedule"], genome["optim"]["lr"]
    p = min(1.0, max(0.0, progress))
    warm = s["warmup_frac"]
    if warm > 0 and p < warm:
        return peak * (p / warm)
    floor = peak * s["min_lr_ratio"]
    rest = (p - warm) / (1.0 - warm) if warm < 1.0 else 1.0
    name = s["name"]
    if name == "constant":
        return peak
    if name == "cosine":
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * rest))
    if name == "linear":
        return peak - (peak - floor) * rest
    # wsd: warmup, stable at the peak, then a linear decay over the last `wsd_decay_frac`
    decay = s["wsd_decay_frac"]
    if decay <= 0 or p < 1.0 - decay:
        return peak
    return peak - (peak - floor) * (p - (1.0 - decay)) / decay


# ---- data -----------------------------------------------------------------------------------

FALLBACK_POOL = "*"


class _Pool:
    """Documents of one curriculum domain. A row is drawn uniformly over every start position at
    which a whole row fits inside one document."""

    __slots__ = ("name", "docs", "ends", "total")

    def __init__(self, name: str, docs: list[bytes], seq_len: int) -> None:
        self.name, self.docs = name, docs
        self.ends: list[int] = []
        acc = 0
        for data in docs:
            acc += len(data) - seq_len + 1
            self.ends.append(acc)
        self.total = acc

    def row(self, rng: SplitMix64, seq_len: int) -> bytes:
        u = rng.below(self.total)
        i = bisect.bisect_right(self.ends, u)
        start = u - (self.ends[i - 1] if i else 0)
        return self.docs[i][start : start + seq_len]


class Sampler:
    """Draws rows by curriculum weight, then uniformly over the start positions of the domain.

    A row is a slice of ONE document. Documents are never concatenated, so the training stream is
    exactly the audited Fit documents and two Fit documents can never join into an evaluation
    document (finding 11c, High). A document shorter than `seq_len` gives no row; it is counted
    in `short_documents` and `short_bytes`.

    A document whose domain is not a curriculum key belongs to `default`. So `{"default": 1}` is
    one pool of everything, and `{"prose": 1}` trains on prose only. When no weighted domain has a
    row, the sampler falls back to one pool of every Fit document (`fallback`), so an ordinary
    directory corpus whose domains the genome does not name still trains (finding 11c, Medium).
    """

    def __init__(
        self, docs: Sequence[Document], curriculum: dict[str, float], seq_len: int, rows: int, seed: int
    ) -> None:
        pools: dict[str, list[bytes]] = {}
        everything: list[bytes] = []
        self.short_documents = 0
        self.short_bytes = 0
        for doc in sorted(docs, key=lambda d: d.doc_id):
            if len(doc.data) < seq_len:
                self.short_documents += 1
                self.short_bytes += len(doc.data)
                continue
            key = doc.domain if doc.domain in curriculum else "default"
            pools.setdefault(key, []).append(doc.data)
            everything.append(doc.data)
        self.domains: list[_Pool] = []
        self.skipped: list[str] = []
        weights: list[float] = []
        for name, weight in sorted(curriculum.items()):
            if weight <= 0:
                continue
            members = pools.get(name)
            if not members:
                self.skipped.append(name)
                continue
            self.domains.append(_Pool(name, members, seq_len))
            weights.append(weight)
        self.fallback = not self.domains
        if self.fallback:
            if not everything:
                raise PreflightError("curriculum_empty", "no Fit document has at least seq_len bytes")
            self.domains.append(_Pool(FALLBACK_POOL, everything, seq_len))
            weights = [1.0]
        total = math.fsum(weights)
        self.cumulative = []
        acc = 0.0
        for w in weights:
            acc += w / total
            self.cumulative.append(acc)
        self.seq_len, self.rows = seq_len, rows
        self.rng = SplitMix64.derive(seed, "sampler")

    def batch(self) -> tuple[list[list[int]], list[list[int]]]:
        xs, ys = [], []
        for _ in range(self.rows):
            u = self.rng.random()
            k = next((i for i, c in enumerate(self.cumulative) if u < c), len(self.domains) - 1)
            y = list(self.domains[k].row(self.rng, self.seq_len))
            xs.append([BOS, *y[:-1]])
            ys.append(y)
        return xs, ys


def _tokens_in(model, ys: list[list[int]]) -> int:
    """Tokens a step trains on: the backend's own count, or every position of the batch."""
    counter = getattr(model, "tokens_in", None)
    return counter(ys) if counter is not None else sum(len(y) for y in ys)


def _step_tokens(model, rows: int, seq_len: int) -> int:
    """`_tokens_in` of a full batch: `Sampler.batch` yields `rows` rows of exactly `seq_len`
    bytes. The Rust core recomputes the same number from the genome (P5-C2a-fix4 #11)."""
    return _tokens_in(model, [[0] * seq_len for _ in range(rows)])


# ---- budget and result ----------------------------------------------------------------------

MAX_STEPS = 10_000_000  # hard cap on any run; bounds the per-step timing array to 80 MB
CURVE_POINTS = 64
EVAL_CHUNK = 256  # windows per backend call, so a cancel is seen during long evaluations


@dataclass(frozen=True)
class Budget:
    """`max_steps` makes the run step-based, which is what ranking, reproduction and a Sealed re-run
    use. `wall_seconds` alone makes it time-based: it ends when the time is spent.

    The learning-rate schedule is ALWAYS step-based, over `schedule_steps` (default `max_steps`),
    so replaying the pinned steps of any run with the same horizon reproduces its losses bit for
    bit; a time-based budget must therefore name its horizon (finding 11c, Medium).
    `wall_ceiling_seconds` is a hard ceiling in step mode: the loop stops as soon as it is spent or
    the next step would overrun it, instead of finishing and being rejected afterwards (11c, High).
    """

    wall_seconds: float | None = None
    max_steps: int | None = None
    step_seconds_ceiling: float = 10.0
    memory_bytes_ceiling: int = 2 * 1024**3
    eval_every: int = 0
    schedule_steps: int | None = None
    wall_ceiling_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.wall_seconds is None and self.max_steps is None:
            raise ValueError("a budget needs wall_seconds or max_steps")
        for name in ("wall_seconds", "wall_ceiling_seconds"):
            value = getattr(self, name)
            if value is not None and not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be positive and finite")
        for name in ("max_steps", "schedule_steps"):
            value = getattr(self, name)
            if value is not None and not 1 <= value <= MAX_STEPS:
                raise ValueError(f"{name} must be from 1 to {MAX_STEPS}")
        if self.max_steps is None and self.schedule_steps is None:
            raise ValueError("a wall-clock budget needs schedule_steps, so its schedule can be replayed")
        if not self.step_seconds_ceiling > 0:
            raise ValueError("step_seconds_ceiling must be positive")

    @property
    def mode(self) -> str:
        return "time" if self.max_steps is None else "steps"

    @property
    def horizon(self) -> int:
        return self.schedule_steps if self.schedule_steps is not None else self.max_steps  # type: ignore[return-value]

    def as_dict(self) -> dict[str, Any]:
        return {
            "wall_seconds": self.wall_seconds,
            "max_steps": self.max_steps,
            "schedule_steps": self.horizon,
            "wall_ceiling_seconds": self.wall_ceiling_seconds,
            "step_seconds_ceiling": self.step_seconds_ceiling
            if math.isfinite(self.step_seconds_ceiling)
            else None,
            "memory_bytes_ceiling": self.memory_bytes_ceiling,
            "eval_every": self.eval_every,
            "progress": self.mode,
            "schedule": "steps",
        }


def _finite(v: float) -> float | None:
    return v if math.isfinite(v) else None


@dataclass
class TrainResult:
    """Bounded summary of a run. Losses and gradient norms are streamed into fixed-size statistics
    (first five, last five, a decimated curve of at most `2 * CURVE_POINTS` points and a sha256 over
    every loss), so memory does not grow with the number of steps. Step times are kept exactly, at
    8 bytes per step, because the reward uses their median and the gate their sum."""

    status: str
    backend: str
    steps: int = 0
    tokens_seen: int = 0
    tokens_per_step: int = 0
    step_tokens: int = 0
    wall_seconds: float = 0.0
    step_seconds: array = field(default_factory=lambda: array("d"))
    loss_count: int = 0
    first_losses: list[float] = field(default_factory=list)
    recent_losses: deque = field(default_factory=lambda: deque(maxlen=5))
    loss_curve: list[tuple[int, float]] = field(default_factory=list)
    curve_stride: int = 1
    non_finite_grads: int = 0
    max_grad_norm: float = 0.0
    eval_curve: list[tuple[int, float]] = field(default_factory=list)
    peak_memory_bytes: int = 0
    ignored_fields: list[str] = field(default_factory=list)
    skipped_domains: list[str] = field(default_factory=list)
    curriculum_fallback: bool = False
    short_documents: int = 0
    memory_source: str = "none"
    model: Any = None
    _loss_hash: Any = field(default_factory=hashlib.sha256, repr=False)

    def record_loss(self, loss: float) -> None:
        index = self.loss_count
        self.loss_count += 1
        if len(self.first_losses) < 5:
            self.first_losses.append(loss)
        self.recent_losses.append(loss)
        self._loss_hash.update(struct.pack("<d", loss))
        if index % self.curve_stride == 0:
            self.loss_curve.append((index, loss))
            if len(self.loss_curve) > 2 * CURVE_POINTS:
                self.loss_curve = self.loss_curve[::2]
                self.curve_stride *= 2

    def record_grad(self, norm: float) -> None:
        if math.isfinite(norm):
            self.max_grad_norm = max(self.max_grad_norm, norm)
        else:
            self.non_finite_grads += 1

    def record_eval(self, step: int, bpb: float) -> None:
        self.eval_curve.append((step, bpb))
        if len(self.eval_curve) > 2 * CURVE_POINTS:
            self.eval_curve = self.eval_curve[::2]

    @property
    def loss_digest(self) -> str:
        """sha256 over every loss as little-endian float64: equal digests mean bit-identical runs."""
        return self._loss_hash.copy().hexdigest()

    def facts(self) -> RunFacts:
        first = self.first_losses[0] if self.first_losses else math.inf
        tail = list(self.recent_losses)
        last = math.fsum(tail) / len(tail) if tail else math.inf
        return RunFacts(
            status=self.status,
            steps=self.steps,
            tokens_seen=self.tokens_seen,
            tokens_per_step=self.tokens_per_step,
            step_tokens=self.step_tokens,
            wall_seconds=self.wall_seconds,
            step_seconds=self.step_seconds,
            peak_memory_bytes=self.peak_memory_bytes,
            initial_loss=first,
            final_loss=last,
            losses=self.loss_count,
            non_finite_grads=self.non_finite_grads,
        )

    def as_dict(self) -> dict[str, Any]:
        facts = self.facts()
        wall_ok = math.isfinite(self.wall_seconds) and self.wall_seconds > 0
        return {
            "status": self.status,
            "backend": self.backend,
            "steps": self.steps,
            "tokens_seen": self.tokens_seen,
            "tokens_per_step": self.tokens_per_step,
            "wall_seconds": _finite(self.wall_seconds),
            "step_seconds_median": _finite(median(list(self.step_seconds))),
            "step_seconds_max": _finite(max(self.step_seconds, default=0.0)),
            "tokens_per_second": self.tokens_seen / self.wall_seconds if wall_ok else None,
            "peak_memory_bytes": self.peak_memory_bytes,
            "memory_source": self.memory_source,
            "loss_curve": [[i, _finite(v)] for i, v in self.loss_curve],
            "loss_digest": self.loss_digest,
            "first_loss": _finite(facts.initial_loss),
            "final_loss": _finite(facts.final_loss),
            "max_grad_norm": _finite(self.max_grad_norm),
            "non_finite_grads": self.non_finite_grads,
            "eval_curve": [[s, _finite(b)] for s, b in self.eval_curve],
            "ignored_fields": self.ignored_fields,
            "skipped_domains": self.skipped_domains,
            "curriculum_fallback": self.curriculum_fallback,
            "short_documents": self.short_documents,
        }


def estimate_memory(genome: dict[str, Any], backend: str) -> int:
    """Upper estimate of training memory in bytes, for the preflight (exit 5 path in `01`)."""
    a, rows = genome["arch"], genome["data"]["batch_size"]
    if backend == "python":
        return 64 * 1024 * 1024  # upper bound: the proxy caps its width (python_backend.MAX_*)
    width = 8 if backend == "numpy" else 4
    n = param_counts(genome)["total"]
    t, d, layers = a["seq_len"], a["d_model"], a["n_layer"]
    per_layer = rows * t * (14 * d + 3 * mlp_hidden(genome)) + 2 * rows * a["n_head"] * t * t
    activations = layers * per_layer + rows * t * 3 * 256
    return width * (4 * n + activations)


def preflight(genome: dict[str, Any], budget: Budget, backend: str) -> dict[str, Any]:
    backend = resolve(backend)
    need = estimate_memory(genome, backend)
    report = {
        "backend": backend,
        "estimated_memory_bytes": need,
        "memory_bytes_ceiling": budget.memory_bytes_ceiling,
        "params": param_counts(genome),
        "ok": need <= budget.memory_bytes_ceiling,
    }
    return report


class _Memory:
    """Peak memory over one run, from BEFORE the model is built (finding 11d, High: allocation
    preceded accounting). tracemalloc runs from the start, so the construction of a NumPy or
    Python model counts; a backend with framework counters (MLX, CUDA) is attached once built and
    its peak is reset first, so both views cover construction and training."""

    def __init__(self) -> None:
        self.model: Any = None
        self.own = False
        self.source = "tracemalloc"
        self.started = False
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self.started = True
        tracemalloc.reset_peak()

    def attach(self, model: Trainer) -> None:
        self.model = model
        self.own = hasattr(model, "peak_memory_bytes")
        if self.own:
            self.source = getattr(model, "memory_source", "framework")

    def peak(self) -> int:
        traced = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else 0
        if self.own:
            return max(traced, int(self.model.peak_memory_bytes()))  # type: ignore[union-attr]
        return traced

    def close(self) -> None:
        if self.started:
            tracemalloc.stop()


def _score_stream(
    model: Trainer,
    docs: Sequence[Document],
    window: int,
    cancel: threading.Event | None,
    per_document: bool,
) -> tuple[BpbResult, dict[str, float]]:
    """Scores every byte of `docs` (sorted by ID) under the gate's window protocol, `EVAL_CHUNK`
    windows per backend call, with a cancel check between calls. Windows are cut lazily and scores
    are folded into exact running sums as they arrive, so nothing grows with the corpus but one
    total per document (finding 11d, High). A call that returns another number of scores than
    bytes is an `alignment` fault and adds nothing (finding 11d, Medium)."""
    check_window(window)
    acc = BitsAccumulator()
    sums: dict[str, ExactSum] = {}
    chunk: list[bytes] = []
    owners: list[ExactSum | None] = []

    def flush() -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        got = list(model.log2_probs(chunk))
        sizes = [len(w) for w in chunk]
        if len(got) != sum(sizes):
            acc.add_chunk(got, sum(sizes))  # records the fault; nothing is added
            return
        at = 0
        for size, own in zip(sizes, owners, strict=True):
            acc.add_chunk(got[at : at + size], None, own)
            at += size

    expected = 0
    for doc in sorted(docs, key=lambda d: d.doc_id):
        expected += len(doc.data)
        own = sums.setdefault(doc.doc_id, ExactSum()) if per_document else None
        data = doc.data
        for i in range(0, len(data), window):
            chunk.append(data[i : i + window])
            owners.append(own)
            if len(chunk) == EVAL_CHUNK:
                flush()
                chunk, owners = [], []
    if chunk:
        flush()
    return acc.result(expected), {doc_id: -total.value() for doc_id, total in sums.items()}


def evaluate(
    model: Trainer,
    docs: Sequence[Document],
    window: int = DEFAULT_EVAL_WINDOW,
    cancel: threading.Event | None = None,
) -> BpbResult:
    return _score_stream(model, docs, window, cancel, per_document=False)[0]


def score_clusters(
    model: Trainer,
    docs: Sequence[Document],
    window: int = DEFAULT_EVAL_WINDOW,
    cancel: threading.Event | None = None,
) -> tuple[BpbResult, ClusterScores | None]:
    """BPB of `docs` and, when it is valid, the bits of every independent cluster, in one pass."""
    bpb, totals = _score_stream(model, docs, window, cancel, per_document=True)
    return bpb, (cluster_totals(docs, totals) if bpb.valid else None)


def _alphabet(docs: Sequence[Document]) -> bytes:
    seen: set[int] = set()
    for doc in docs:
        seen.update(doc.data)
        if len(seen) == 256:
            break
    return bytes(sorted(seen))


def train(
    genome: dict[str, Any],
    train_docs: Sequence[Document],
    budget: Budget,
    seed: int,
    backend: str = "auto",
    clock: Clock | None = None,
    cancel: threading.Event | None = None,
    eval_docs: Sequence[Document] | None = None,
    on_step: Callable[[int, float], None] | None = None,
    eval_window: int = DEFAULT_EVAL_WINDOW,
) -> TrainResult:
    """Trains until the budget ends, a ceiling is hit or the loss or gradient stops being finite.

    An iteration is started only if the median of the last five iteration times still fits in the
    remaining wall time, so an honest run does not end after its rung. In step mode the same rule
    against `wall_ceiling_seconds` (with the gate's tolerance) stops the run with `wall_clock`.
    Evaluation for `eval_curve` is paused time: it does not count against the budget.

    The elapsed time is checked again AFTER every step and before an `ok` return: a step that
    ends past `wall_ceiling_seconds` (or past `wall_seconds` and its tolerance in time mode) sets
    `wall_clock`, so the last step can never overrun the ceiling unnoticed (finding 11d, High:
    `max_steps=1`, a 1 s ceiling and a 2 s step returned `ok`). Peak memory is measured from before
    the model is built, and a model whose construction alone exceeds the ceiling ends as `oom`
    before its first step.
    """
    clock = clock or MonotonicClock()
    name = resolve(backend)
    report = preflight(genome, budget, name)
    if not report["ok"]:
        return TrainResult(status="preflight", backend=name)
    a = genome["arch"]
    rows = genome["data"]["batch_size"]
    sampler = Sampler(train_docs, genome["data"]["curriculum"], a["seq_len"], rows, seed)
    memory = _Memory()
    try:
        model = build(genome, seed, name, train_docs)
    except MemoryError:
        peak = memory.peak()
        memory.close()
        return TrainResult(status="oom", backend=name, peak_memory_bytes=peak, memory_source=memory.source)
    except BaseException:
        memory.close()
        raise
    memory.attach(model)
    ignored = list(getattr(model, "ignored_fields", []))
    if sampler.fallback:
        ignored.append("data.curriculum->all_fit_documents")
    result = TrainResult(
        status="ok",
        backend=name,
        model=model,
        ignored_fields=ignored,
        skipped_domains=sampler.skipped,
        curriculum_fallback=sampler.fallback,
        short_documents=sampler.short_documents,
        step_tokens=_step_tokens(model, rows, a["seq_len"]),
    )
    result.memory_source = memory.source
    horizon = budget.horizon
    ceiling = budget.wall_ceiling_seconds
    # In time mode the run may overshoot its budget by the gate's tolerance, never more.
    if ceiling is not None:
        hard_wall = ceiling
    elif budget.wall_seconds is not None:
        hard_wall = budget.wall_seconds * (1.0 + WALL_TOLERANCE)
    else:
        hard_wall = math.inf
    paused = 0.0
    iterations: list[float] = []  # recent whole loop iterations: sampling, step and bookkeeping
    start = clock.now()
    end: float | None = None
    previous: float | None = None
    try:
        result.peak_memory_bytes = memory.peak()
        if result.peak_memory_bytes > budget.memory_bytes_ceiling:
            result.status = "oom"  # building the model alone broke the ceiling
            end = start
            raise _Stop()
        while True:
            if cancel is not None and cancel.is_set():
                result.status = "cancelled"
                break
            now = clock.now()
            if previous is not None:
                iterations.append(now - previous)
                del iterations[:-5]
            previous = now
            elapsed = now - start - paused
            if budget.max_steps is not None and result.steps >= budget.max_steps:
                end = now
                break
            if result.steps >= MAX_STEPS:
                end = now
                break
            upcoming = median(iterations)
            if budget.wall_seconds is not None and elapsed + upcoming > budget.wall_seconds:
                end = now  # the next iteration would end after the rung
                break
            if ceiling is not None and (
                elapsed >= ceiling or elapsed + upcoming > ceiling * (1.0 + WALL_TOLERANCE)
            ):
                result.status = "wall_clock"  # stop now, not after the remaining steps
                end = now
                break
            lr = learning_rate(genome, min(1.0, result.steps / horizon))
            xs, ys = sampler.batch()
            t0 = clock.now()
            loss, norm = model.step(xs, ys, lr)
            t1 = clock.now()
            loss, norm = float(loss), float(norm)
            tokens = _tokens_in(model, ys)
            result.tokens_per_step = tokens
            result.steps += 1
            result.tokens_seen += tokens
            result.step_seconds.append(t1 - t0)
            result.record_loss(loss)
            result.record_grad(norm)
            if on_step is not None:
                on_step(result.steps, loss)
            if not math.isfinite(loss):
                result.status = "non_finite"
                break
            if not math.isfinite(norm):
                result.status = "non_finite_grad"
                break
            if loss > EARLY_DIVERGENCE * result.first_losses[0]:
                result.status = "diverged"
                break
            result.peak_memory_bytes = max(result.peak_memory_bytes, memory.peak())
            if result.peak_memory_bytes > budget.memory_bytes_ceiling:
                result.status = "oom"
                break
            if t1 - t0 > budget.step_seconds_ceiling:
                result.status = "step_time"
                break
            if t1 - start - paused > hard_wall:
                result.status = "wall_clock"  # this step ended after the ceiling
                end = t1
                break
            if eval_docs and budget.eval_every and result.steps % budget.eval_every == 0:
                e0 = clock.now()
                bpb = evaluate(model, eval_docs, eval_window, cancel)
                result.record_eval(result.steps, bpb.bpb)
                e1 = clock.now()
                paused += e1 - e0
                previous = None if previous is None else previous + (e1 - e0)
    except _Stop:
        pass
    except MemoryError:
        result.status = "oom"
    except Cancelled:
        result.status = "cancelled"
    finally:
        result.wall_seconds = (end if end is not None else clock.now()) - start - paused
        result.peak_memory_bytes = max(result.peak_memory_bytes, memory.peak())
        memory.close()
    # Before an `ok` return, whatever the loop saw: the whole run must fit the ceiling.
    if result.status == "ok" and result.wall_seconds > hard_wall:
        result.status = "wall_clock"
    if result.status == "ok" and result.peak_memory_bytes > budget.memory_bytes_ceiling:
        result.status = "oom"
    return result


class _Stop(Exception):
    """Ends the training loop early without a step."""
