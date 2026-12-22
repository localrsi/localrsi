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

import importlib.util
import math
import platform
import threading
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ._util import Clock, MonotonicClock, SplitMix64, median
from .eval_gate import Document, RunFacts, bits_per_byte, eval_windows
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

        return PythonMlp(genome, init_seed, b"".join(d.data for d in train_docs))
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
    """Learning rate at `progress` in [0, 1] of the run (steps or wall time, see `Budget`)."""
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


class Sampler:
    """Draws windows by curriculum weight, then uniformly inside the chosen domain.

    A document whose domain is not a curriculum key belongs to `default`. So `{"default": 1}` is
    one pool of everything, and `{"prose": 1}` trains on prose only.
    """

    def __init__(
        self, docs: Sequence[Document], curriculum: dict[str, float], seq_len: int, rows: int, seed: int
    ) -> None:
        parts: dict[str, list[bytes]] = {}
        for doc in sorted(docs, key=lambda d: d.doc_id):
            key = doc.domain if doc.domain in curriculum else "default"
            parts.setdefault(key, []).append(doc.data)
        streams = {k: b"".join(v) for k, v in parts.items()}
        self.domains: list[tuple[str, bytes]] = []
        self.skipped: list[str] = []
        weights: list[float] = []
        for name, weight in sorted(curriculum.items()):
            stream = streams.get(name, b"")
            if weight <= 0:
                continue
            if len(stream) < seq_len:
                self.skipped.append(name)
                continue
            self.domains.append((name, stream))
            weights.append(weight)
        if not self.domains:
            raise PreflightError(
                "curriculum_empty", "no curriculum domain has at least seq_len training bytes"
            )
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
            stream = self.domains[k][1]
            start = self.rng.below(len(stream) - self.seq_len + 1)
            y = list(stream[start : start + self.seq_len])
            xs.append([BOS, *y[:-1]])
            ys.append(y)
        return xs, ys


# ---- budget and result ----------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """`wall_seconds` makes progress time-based (ranking inside a rung). `max_steps` alone makes it
    step-based, which is what a reproduction and a Sealed re-run use."""

    wall_seconds: float | None = None
    max_steps: int | None = None
    step_seconds_ceiling: float = 10.0
    memory_bytes_ceiling: int = 2 * 1024**3
    eval_every: int = 0

    def __post_init__(self) -> None:
        if self.wall_seconds is None and self.max_steps is None:
            raise ValueError("a budget needs wall_seconds or max_steps")
        if self.wall_seconds is not None and not (self.wall_seconds > 0 and math.isfinite(self.wall_seconds)):
            raise ValueError("wall_seconds must be positive and finite")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")

    @property
    def mode(self) -> str:
        return "time" if self.wall_seconds is not None else "steps"

    def as_dict(self) -> dict[str, Any]:
        return {
            "wall_seconds": self.wall_seconds,
            "max_steps": self.max_steps,
            "step_seconds_ceiling": self.step_seconds_ceiling,
            "memory_bytes_ceiling": self.memory_bytes_ceiling,
            "eval_every": self.eval_every,
            "progress": self.mode,
        }


@dataclass
class TrainResult:
    status: str
    backend: str
    steps: int = 0
    tokens_seen: int = 0
    tokens_per_step: int = 0
    max_tokens_per_step: int = 0
    wall_seconds: float = 0.0
    step_seconds: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    eval_curve: list[tuple[int, float]] = field(default_factory=list)
    peak_memory_bytes: int = 0
    ignored_fields: list[str] = field(default_factory=list)
    skipped_domains: list[str] = field(default_factory=list)
    memory_source: str = "none"
    model: Any = None

    def facts(self) -> RunFacts:
        first = self.losses[0] if self.losses else math.inf
        tail = self.losses[-5:]
        last = math.fsum(tail) / len(tail) if tail else math.inf
        return RunFacts(
            status=self.status,
            steps=self.steps,
            tokens_seen=self.tokens_seen,
            tokens_per_step=self.tokens_per_step,
            max_tokens_per_step=self.max_tokens_per_step,
            wall_seconds=self.wall_seconds,
            step_seconds=tuple(self.step_seconds),
            peak_memory_bytes=self.peak_memory_bytes,
            initial_loss=first,
            final_loss=last,
            losses=len(self.losses),
        )

    def as_dict(self, curve_points: int = 64) -> dict[str, Any]:
        stride = max(1, math.ceil(len(self.losses) / curve_points))

        def finite(v: float) -> float | None:
            return v if math.isfinite(v) else None

        return {
            "status": self.status,
            "backend": self.backend,
            "steps": self.steps,
            "tokens_seen": self.tokens_seen,
            "tokens_per_step": self.tokens_per_step,
            "wall_seconds": self.wall_seconds,
            "step_seconds_median": median(self.step_seconds),
            "step_seconds_max": max(self.step_seconds, default=0.0),
            "tokens_per_second": self.tokens_seen / self.wall_seconds if self.wall_seconds > 0 else None,
            "peak_memory_bytes": self.peak_memory_bytes,
            "memory_source": self.memory_source,
            "loss_curve": [[i, finite(self.losses[i])] for i in range(0, len(self.losses), stride)],
            "final_loss": finite(self.facts().final_loss),
            "eval_curve": [[s, finite(b)] for s, b in self.eval_curve],
            "ignored_fields": self.ignored_fields,
            "skipped_domains": self.skipped_domains,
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
    """Peak memory over one run. Framework counters when the backend has them, else tracemalloc."""

    def __init__(self, model: Trainer) -> None:
        self.model = model
        self.own = hasattr(model, "peak_memory_bytes")
        self.source = getattr(model, "memory_source", "framework") if self.own else "tracemalloc"
        self.started = False
        if self.own:
            getattr(model, "reset_peak", lambda: None)()
        elif not tracemalloc.is_tracing():
            tracemalloc.start()
            self.started = True
            tracemalloc.reset_peak()
        else:
            tracemalloc.reset_peak()

    def peak(self) -> int:
        if self.own:
            return int(self.model.peak_memory_bytes())  # type: ignore[attr-defined]
        return tracemalloc.get_traced_memory()[1]

    def close(self) -> None:
        if self.started:
            tracemalloc.stop()


def evaluate(model: Trainer, docs: Sequence[Document], window: int):
    windows = eval_windows(docs, window)
    return bits_per_byte(model.log2_probs(windows), sum(len(w) for w in windows))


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
) -> TrainResult:
    """Trains until the budget ends, a ceiling is hit or the loss stops being finite.

    An iteration is started only if the median of the last five iteration times still fits in the
    remaining wall time, so an honest run does not end after its rung. Evaluation for `eval_curve` is paused
    time: it does not count against the budget.
    """
    clock = clock or MonotonicClock()
    name = resolve(backend)
    report = preflight(genome, budget, name)
    if not report["ok"]:
        return TrainResult(status="preflight", backend=name)
    model = build(genome, seed, name, train_docs)
    a = genome["arch"]
    rows = genome["data"]["batch_size"]
    sampler = Sampler(train_docs, genome["data"]["curriculum"], a["seq_len"], rows, seed)
    result = TrainResult(
        status="ok",
        backend=name,
        model=model,
        ignored_fields=list(getattr(model, "ignored_fields", [])),
        skipped_domains=sampler.skipped,
        max_tokens_per_step=rows * a["seq_len"],
    )
    memory = _Memory(model)
    result.memory_source = memory.source
    paused = 0.0
    iterations: list[float] = []  # whole loop iterations: sampling, step and bookkeeping
    start = clock.now()
    end: float | None = None
    previous: float | None = None
    try:
        while True:
            if cancel is not None and cancel.is_set():
                result.status = "cancelled"
                break
            now = clock.now()
            if previous is not None:
                iterations.append(now - previous)
            previous = now
            if budget.max_steps is not None and result.steps >= budget.max_steps:
                end = now
                break
            elapsed = now - start - paused
            if budget.wall_seconds is not None:
                if elapsed + median(iterations[-5:]) > budget.wall_seconds:
                    end = now  # the next iteration would end after the rung
                    break
                progress = elapsed / budget.wall_seconds
            else:
                progress = result.steps / budget.max_steps  # type: ignore[operator]
            lr = learning_rate(genome, progress)
            xs, ys = sampler.batch()
            t0 = clock.now()
            loss, norm = model.step(xs, ys, lr)
            t1 = clock.now()
            counter = getattr(model, "tokens_in", None)
            tokens = counter(ys) if counter is not None else sum(len(y) for y in ys)
            result.tokens_per_step = tokens
            result.steps += 1
            result.tokens_seen += tokens
            result.step_seconds.append(t1 - t0)
            result.losses.append(loss)
            result.grad_norms.append(norm)
            if on_step is not None:
                on_step(result.steps, loss)
            if not math.isfinite(loss):
                result.status = "non_finite"
                break
            if loss > EARLY_DIVERGENCE * result.losses[0]:
                result.status = "diverged"
                break
            result.peak_memory_bytes = max(result.peak_memory_bytes, memory.peak())
            if result.peak_memory_bytes > budget.memory_bytes_ceiling:
                result.status = "oom"
                break
            if t1 - t0 > budget.step_seconds_ceiling:
                result.status = "step_time"
                break
            if eval_docs and budget.eval_every and result.steps % budget.eval_every == 0:
                e0 = clock.now()
                bpb = evaluate(model, eval_docs, a["seq_len"])
                result.eval_curve.append((result.steps, bpb.bpb))
                e1 = clock.now()
                paused += e1 - e0
                previous = None if previous is None else previous + (e1 - e0)
    except MemoryError:
        result.status = "oom"
    finally:
        result.wall_seconds = (end if end is not None else clock.now()) - start - paused
        result.peak_memory_bytes = max(result.peak_memory_bytes, memory.peak())
        memory.close()
    return result
