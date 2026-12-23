"""One training job: data, schedule, losses, checkpoints. Both training workers carry the same copy.

The framework is behind :class:`Engine`. Rust owns sampling, rewards, advantages, the KL controller,
validation and promotion (TR-02); this file turns scored rows into adapter weights.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from .protocol import Job, WorkerError, hash_files, hash_parts
from .reference import scales
from .snapshot import Snapshots

# Checkpoints kept per job. The core may be one step behind, and imports what it wants to keep.
KEEP = 3
# TR-41: a trajectory that the current policy finds this much likelier is no longer on-policy.
RATIO_MAX = 3.0
LOG_RATIO_MAX = math.log(RATIO_MAX)
# P2-L11: what the engines read from a base folder, and so what `base_weights_hash` covers.
BASE_FILES = (".json", ".safetensors")
BASE_DOMAIN = "localrsi.base_weights.v1"
WARMUP = 0.05
GRAD_NORM = 1.0
# DPO stops when the chosen answers lose this share of their log-probability.
CHOSEN_DROP = 0.10


def _list(kind: pa.DataType) -> pa.DataType:
    return pa.list_(pa.field("item", kind, nullable=False))


TRAIN_SCHEMA = pa.schema(
    [
        pa.field("trajectory_id", pa.binary(16), nullable=False),
        pa.field("group_id", pa.uint64(), nullable=False),
        pa.field("tokens", _list(pa.uint32()), nullable=False),
        pa.field("loss_mask", _list(pa.bool_()), nullable=False),
        pa.field("adapter_version", pa.uint64(), nullable=False),
        pa.field("chosen", pa.bool_()),
        pa.field("logprobs", _list(pa.float32())),
        pa.field("reward", pa.float64()),
        pa.field("advantage", pa.float64()),
    ]
)
SCORE_SCHEMA = pa.schema([pa.field("logprobs", _list(pa.float32()), nullable=False)])


@dataclass
class Row:
    id: bytes
    group: int
    tokens: np.ndarray
    # Positions of the tokens that the model wrote (TR-03). Never 0: the first token has no context.
    own: np.ndarray
    chosen: bool | None = None
    old: np.ndarray | None = None
    reward: float | None = None
    advantage: float | None = None


def _cells(column: pa.ListArray) -> Callable[[int], np.ndarray]:
    """Views on the received buffer. Only booleans have to be unpacked."""
    flat = column.values.to_numpy(zero_copy_only=False)
    offsets = column.offsets.to_numpy()
    return lambda i: flat[offsets[i] : offsets[i + 1]]


def read_rows(batches: Sequence[pa.RecordBatch], schema: pa.Schema, vocabulary: int) -> list[Row]:
    """Rows of a request, checked against the contract (`localrsi_types::columns`) and against
    the vocabulary of the loaded model."""
    if not batches:
        raise WorkerError("trainer.no_data", "the request has no rows")
    rows = []
    full = schema is TRAIN_SCHEMA
    for batch in batches:
        if not batch.schema.equals(schema):
            raise WorkerError("trainer.schema", "the training data has another schema than agreed")
        columns = {name: batch.column(name) for name in schema.names}
        tokens, mask = _cells(columns["tokens"]), _cells(columns["loss_mask"])
        old = _cells(columns["logprobs"]) if full else None
        for i in range(batch.num_rows):
            row_tokens, row_mask = tokens(i), mask(i)
            if len(row_tokens) != len(row_mask) or len(row_tokens) < 2:
                raise WorkerError("trainer.schema", "tokens and mask have different lengths")
            # P2-L12: before an ID indexes an embedding. MLX does not check bounds, and on CUDA
            # a bad index is a device assertion that ends the process.
            if row_tokens.min() < 0 or row_tokens.max() >= vocabulary:
                raise WorkerError("trainer.token_range", "a token ID is outside the vocabulary")
            own = np.flatnonzero(row_mask)
            row = Row(b"", 0, row_tokens, own[own > 0])
            if full:
                row.id = columns["trajectory_id"][i].as_py()
                row.group = columns["group_id"][i].as_py()
                row.chosen = columns["chosen"][i].as_py()
                row.reward = columns["reward"][i].as_py()
                row.advantage = columns["advantage"][i].as_py()
                if columns["logprobs"][i].is_valid:
                    row.old = old(i)
                    if len(row.old) != len(row_tokens):
                        raise WorkerError(
                            "trainer.schema",
                            "tokens and logprobs have different lengths",
                        )
            rows.append(row)
    return rows


# What a micro-batch wants: from log-probabilities of its model tokens, one array per row, to
# `dL/dlogp` of the same shape.
Slopes = Callable[[list[np.ndarray]], list[np.ndarray]]


class Engine(Protocol):
    """A frozen base model with one trainable LoRA adapter."""

    def load(self, lora: dict, seed: int, digest: str, verified: Callable[[], Path]) -> None:
        """Starts a new adapter on the base whose files hash to `digest`.

        The base in memory is reused only if it was read under the same `digest`, never for its
        path (`11d`, High). Otherwise the engine reads the folder that `verified` returns, and no
        other: a private copy whose bytes hash to `digest`. `verified` raises when they do not,
        and the engine then keeps nothing (`11e`, High (P5-C2a-fix3 #14))."""

    def snapshot(self) -> Any: ...
    def restore(self, adapter: Any) -> None: ...
    def load_adapter(self, file: Path) -> None: ...
    def save_adapter(self, folder: Path, base_model: str) -> None: ...
    def save_state(self, file: Path) -> None: ...
    def load_state(self, file: Path) -> None: ...
    def score(self, rows: list[Row]) -> tuple[list[np.ndarray], float]:
        """Log-probabilities of the model tokens, and the sum of the entropies there."""

    def accumulate(self, rows: list[Row], slopes: Slopes) -> float:
        """Adds the gradient of one micro-batch. Returns the sum of entropies."""

    def update(self, rate: float, norm: float) -> None: ...
    def discard(self) -> None:
        """Forgets accumulated gradients."""

    def grpo(
        self, logp, old, ref, advantage, scale, clip, beta
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """The loss of :func:`reference.grpo`, in the framework itself."""

    def dpo(self, chosen, chosen_ref, rejected, rejected_ref, beta) -> tuple: ...
    def set_limits(self, memory: int) -> None: ...
    def memory(self) -> int: ...
    def peak(self) -> int: ...
    def reset_peak(self) -> None: ...
    def longest_eval_ms(self) -> int | None:
        """Longest GPU submission since the last call. `None` where nothing bounds one."""

    def shorten(self) -> bool:
        """Splits the work into shorter GPU submissions. `False` when it cannot."""

    vocabulary: int


def learning_rate(peak: float, step: int, steps: int) -> float:
    """Linear warm-up over 5% of the steps, then a cosine to zero. `step` counts from 0."""
    warm = max(1, math.ceil(WARMUP * steps))
    if step < warm:
        return peak * (step + 1) / warm
    share = min(1.0, (step - warm) / max(1, steps - warm))
    return peak * 0.5 * (1.0 + math.cos(math.pi * share))


def micro_batches(rows: list[Row], size: int) -> Iterator[list[Row]]:
    """Rows of similar length go together, so that little is padded."""
    order = sorted(rows, key=lambda r: len(r.tokens))
    for at in range(0, len(order), size):
        yield order[at : at + size]


def out_of_memory(limit: int) -> WorkerError:
    message = f"the step needs more than {limit} bytes"
    return WorkerError("trainer.out_of_memory", message, "transient")


def finite(value: float | None) -> float | None:
    """JSON has no NaN. A loss that is not finite has already stopped the job."""
    return value if value is not None and math.isfinite(value) else None


def on_policy(logp: np.ndarray, old: np.ndarray) -> bool:
    """TR-41: `sum log rho <= ln 3`. NaN is off-policy too, as in the core's `grpo::admit`."""
    return bool(np.sum(logp.astype(np.float64) - old) <= LOG_RATIO_MAX)


def base_files(folder: Path) -> list[str]:
    """The config and weight files of a base folder, sorted by name, so that the order of the
    directory listing never changes the hash."""
    return sorted(
        p.name
        for p in folder.iterdir()
        if p.suffix in BASE_FILES and not p.name.startswith(".") and p.is_file()
    )


class Trainer:
    """Handles the training requests of one worker process."""

    def __init__(
        self,
        job: Job,
        engine: Engine,
        resolve: Callable[[Path, str], Path],
        pressure: Callable[[], str | None] = lambda: None,
    ):
        self.job, self.engine = job, engine
        self.resolve, self.pressure = resolve, pressure
        self.project = job.run.parent.parent
        self.request: dict | None = None
        self.parent: Any = None
        self.references: dict[bytes, np.ndarray] = {}
        self.step = 0
        self.cursor = 0
        self.pass_start = 0
        self.base_hash = ""
        # The one private copy of a base that the engine reads (`11e`, High (P5-C2a-fix3 #14)).
        self.snapshots = Snapshots()

    def __call__(self, request: dict, batches: list, job: Job) -> Iterator[Any]:
        op = request["op"]
        if op == "preflight":
            return self.preflight(request["train"])
        if op == "train":
            return self.train(request["train"], request.get("resume"), batches)
        if op == "train_step":
            return self.train_step(request["step"], request["kl_beta"], batches)
        if op == "score_tokens":
            return self.score_tokens(batches)
        raise WorkerError("worker.unsupported", "this worker does not know the request")

    # ------------------------------------------------------------ job state

    def _open(self, request: dict, resume: dict | None) -> None:
        """Loads base and adapter, and the optimizer when a checkpoint is given."""
        # Until this job's base is verified and loaded, no step runs on what another job left.
        self.request = None
        lora = request["lora"]
        limit = min(request["memory_limit_bytes"], self.job.memory_limit)
        self.engine.set_limits(limit)
        self.limit = limit
        base = self.resolve(self.project, request["base_model"])
        digest = self._hash_base(base)
        # TR-07: the core hashed this folder before the job started. Other files now are another
        # model, refused before the engine reads them (`11d`, High).
        expected = request.get("base_weights_hash")
        if expected is not None and digest != expected:
            raise WorkerError("trainer.base_weights", "the base weights are not those of the job")

        def verified() -> Path:
            # Called by the engine only when it holds no base under `digest`. `11e`, High
            # (P5-C2a-fix3 #14): reading `base` and hashing it again afterwards left a window, as
            # others can write it. The engine reads this copy instead, which only this process
            # can write and whose bytes were hashed as they were written.
            return self.snapshots.take(BASE_DOMAIN, base, base_files(base), digest)

        self.engine.load(lora, request["seed"], digest, verified)
        self.request, self.base_hash = request, digest
        if request["init_adapter"]:
            self.engine.load_adapter(self._adapter_file(request["init_adapter"]))
        # The policy the job started from: the KL reference of GRPO, and of DPO (N-8).
        self.parent = self.engine.snapshot()
        self.references = {}
        self.step = self.cursor = self.pass_start = 0
        if resume:
            self._resume(resume)

    def _hash_base(self, base: Path) -> str:
        """P2-L11: the hash of the files that the engine loads, never the one in the request.

        `11d`, High: every byte is read on every call. A cache by size and change time kept the
        old hash after a rewrite that kept both (`os.utime` sets the time back), while the engine
        kept the old weights by path."""
        return hash_files(BASE_DOMAIN, base, base_files(base))

    def _adapter_file(self, adapter: dict) -> Path:
        root = self.project.resolve()
        path = (root / adapter["path"]).resolve()
        if path.is_dir():
            path /= "adapters.safetensors"
        if not path.is_relative_to(root) or not path.is_file():
            raise WorkerError("trainer.checkpoint", "the adapter file is missing")
        digest = hash_parts("localrsi.adapter.v1", [path.read_bytes()])
        if digest != adapter["adapter_hash"]:
            raise WorkerError("trainer.checkpoint", "the adapter does not match its checksum")
        return path

    def _resume(self, checkpoint: dict) -> None:
        folder = (self.job.run / checkpoint["path"]).resolve()
        if not folder.is_relative_to(self.job.run.resolve()):
            raise WorkerError("trainer.checkpoint", "the checkpoint is outside the run directory")
        try:
            optimizer = (folder / "optimizer.safetensors").read_bytes()
            state = (folder / "state.json").read_bytes()
        except OSError as error:
            raise WorkerError("trainer.checkpoint", "the checkpoint is incomplete") from error
        if (
            hash_parts("localrsi.optimizer.v1", [optimizer]) != checkpoint["optimizer_hash"]
            or hash_parts("localrsi.rng.v1", [state]) != checkpoint["rng_hash"]
        ):
            raise WorkerError("trainer.checkpoint", "the checkpoint does not match its hashes")
        body = json.loads(state)
        if body["job_id"] != self.request["job_id"] or body["step"] != checkpoint["step"]:
            raise WorkerError("trainer.checkpoint", "the checkpoint belongs to another job")
        self.engine.load_state(folder / "optimizer.safetensors")
        self.step, self.cursor = body["step"], body["data_cursor"]
        self.pass_start = body["pass_start"]

    def checkpoint(self, metrics: dict) -> dict:
        """Writes everything a later process needs, as one directory that appears at once."""
        request = self.request
        name = f"{request['job_id'][:12]}-step-{self.step:08d}"
        root = self.job.run / "checkpoints"
        final, draft = root / name, root / f".{name}.tmp"
        shutil.rmtree(draft, ignore_errors=True)
        draft.mkdir(parents=True)
        self.engine.save_adapter(draft, request["base_model"])
        self.engine.save_state(draft / "optimizer.safetensors")
        # Shuffles are functions of seed and pass, so this is the whole random state.
        state = {
            "schema_version": 1,
            "job_id": request["job_id"],
            "seed": request["seed"],
            "step": self.step,
            "data_cursor": self.cursor,
            "pass_start": self.pass_start,
        }
        state_bytes = json.dumps(state, sort_keys=True).encode()
        (draft / "state.json").write_bytes(state_bytes)
        for file in draft.iterdir():
            _sync(file)
        _sync(draft)
        adapter = (draft / "adapters.safetensors").read_bytes()
        optimizer = (draft / "optimizer.safetensors").read_bytes()
        shutil.rmtree(final, ignore_errors=True)
        os.rename(draft, final)
        _sync(root)
        self._prune(root)
        project = self.job.run.relative_to(self.project)
        return {
            "schema_version": 1,
            "job_id": request["job_id"],
            "step": self.step,
            "adapter": {
                "schema_version": 1,
                "adapter_hash": hash_parts("localrsi.adapter.v1", [adapter]),
                "version": self.step,
                "base_model": request["base_model"],
                "base_weights_hash": self.base_hash,
                "rank": request["lora"]["rank"],
                "target_modules": request["lora"]["target_modules"],
                "size_bytes": len(adapter),
                "path": (project / "checkpoints" / name / "adapters.safetensors").as_posix(),
            },
            "skeptic_adapter": None,
            "optimizer_hash": hash_parts("localrsi.optimizer.v1", [optimizer]),
            "rng_hash": hash_parts("localrsi.rng.v1", [state_bytes]),
            "data_cursor": self.cursor,
            "metrics": metrics,
            "path": f"checkpoints/{name}",
        }

    def _prune(self, root: Path) -> None:
        """Removes old checkpoints of this job. Names are fixed-width, so they sort by step."""
        mine = re.compile(re.escape(self.request["job_id"][:12]) + r"-step-\d{8}")
        own = sorted(p for p in root.iterdir() if mine.fullmatch(p.name))
        for old in own[:-KEEP]:
            shutil.rmtree(old, ignore_errors=True)

    # ------------------------------------------------------------ steps

    def _reference(self, rows: list[Row]) -> None:
        """Log-probabilities under the parent adapter, computed once per trajectory."""
        missing = [r for r in rows if r.id not in self.references]
        if not missing:
            return
        current = self.engine.snapshot()
        self.engine.restore(self.parent)
        try:
            for batch in micro_batches(missing, self.request["hyper"]["batch_size"]):
                self.job.check()
                for row, logp in zip(batch, self.engine.score(batch)[0], strict=True):
                    self.references[row.id] = logp
        finally:
            self.engine.restore(current)

    def _after(self, started: float, tokens: int, metrics: dict) -> dict:
        peak = self.engine.peak()
        if peak > self.limit:
            raise out_of_memory(self.limit)
        seconds = max(time.monotonic() - started, 1e-6)
        slow = self.engine.longest_eval_ms()
        if slow is not None and slow > 1_500:  # TR-50
            self.engine.shorten()
        return {
            "loss": None,
            "reward_mean": None,
            "reward_std": None,
            "kl": None,
            "kl_beta": None,
            "zero_variance_groups": None,
            "invalid_action_rate": None,
            "abstention_rate": None,
            # TR-41: trajectories of a GRPO step left out for their sequence ratio (P2-L9).
            "off_policy": None,
            **{k: finite(v) for k, v in metrics.items()},
            "tokens_per_second": finite(tokens / seconds),
            "active_memory_bytes": self.engine.memory(),
        }

    def sft_step(self, rows: list[Row], rate: float) -> dict:
        started, total = time.monotonic(), sum(len(r.own) for r in rows)
        self.engine.reset_peak()
        loss = entropy = 0.0

        def slopes(logps: list[np.ndarray]) -> list[np.ndarray]:
            nonlocal loss
            loss -= sum(float(np.sum(p, dtype=np.float64)) for p in logps) / total
            return [np.full(len(p), -1.0 / total, dtype=np.float32) for p in logps]

        for batch in micro_batches(rows, self.request["hyper"]["batch_size"]):
            self.job.check()
            entropy += self.engine.accumulate(batch, slopes)
        self._apply(loss, rate)
        return self._after(
            started,
            sum(len(r.tokens) for r in rows),
            {"loss": loss, "token_entropy": entropy / max(total, 1)},
        )

    def _apply(self, loss: float, rate: float) -> None:
        if not math.isfinite(loss):
            self.engine.discard()
            raise WorkerError("trainer.diverged", "the loss is not finite")
        self.engine.update(rate, GRAD_NORM)
        self.step += 1

    def dpo_step(self, pairs: list[tuple[Row, Row]], rate: float, beta: float) -> dict:
        """One update. `loss` is `None` when the chosen answers have become too unlikely."""
        started = time.monotonic()
        rows = [r for pair in pairs for r in pair]
        self._reference(rows)
        self.engine.reset_peak()
        loss = entropy = now = before = 0.0
        size = max(1, self.request["hyper"]["batch_size"] // 2)

        def slopes(logps: list[np.ndarray]) -> list[np.ndarray]:
            nonlocal loss, now, before
            sums = np.array([np.sum(p, dtype=np.float64) for p in logps])
            refs = np.array([np.sum(self.references[r.id], dtype=np.float64) for r in batch])
            n = len(batch) // 2
            value, up, down = self.engine.dpo(sums[:n], refs[:n], sums[n:], refs[n:], beta)
            # The engine means over this micro-batch; the step means over all pairs.
            share = n / len(pairs)
            loss += value * share
            now += float(sums[:n].sum())
            before += float(refs[:n].sum())
            push = np.concatenate([up, down]) * share
            return [np.full(len(p), v, dtype=np.float32) for p, v in zip(logps, push, strict=True)]

        for at in range(0, len(pairs), size):
            self.job.check()
            part = pairs[at : at + size]
            batch = [w for w, _ in part] + [loser for _, loser in part]
            entropy += self.engine.accumulate(batch, slopes)
        tokens = sum(len(r.own) for r in rows)
        if now < before * (1.0 + CHOSEN_DROP):  # both are negative
            self.engine.discard()
            loss = None
        else:
            self._apply(loss, rate)
        metrics = {"loss": loss, "token_entropy": entropy / max(tokens, 1)}
        return self._after(started, sum(len(r.tokens) for r in rows), metrics)

    def grpo_step(self, rows: list[Row], beta: float) -> dict:
        started, spec = time.monotonic(), self.request["method"]["grpo"]
        if any(r.old is None or r.advantage is None for r in rows):
            raise WorkerError("trainer.schema", "GRPO needs log-probabilities and advantages")
        self.references = {}
        self._reference(rows)
        self.engine.reset_peak()
        loss = entropy = kl = 0.0
        trained = dropped = 0
        tokens = sum(len(r.own) for r in rows)
        # Dr. GRPO: one constant for all, so an answer cannot dilute its penalty by growing.
        # `B` counts the dropped rows too: which they are is known only after the forward pass.
        scale = {
            r.id: s
            for r, s in zip(
                rows,
                scales([len(r.own) for r in rows], spec["token_budget"]),
                strict=True,
            )
        }

        def slopes(logps: list[np.ndarray]) -> list[np.ndarray]:
            nonlocal loss, kl, trained, dropped
            olds = [r.old[r.own] for r in batch]
            # TR-41, before any `exp`: a dropped row never reaches the loss. With advantage 0
            # instead, a log-ratio above 88.7 made `inf * 0 = NaN` and stopped the job (P2-L12).
            kept = [i for i, (p, o) in enumerate(zip(logps, olds, strict=True)) if on_policy(p, o)]
            dropped += len(batch) - len(kept)
            out = [np.zeros(len(p), dtype=np.float32) for p in logps]
            if not kept:
                return out
            lengths = [len(logps[i]) for i in kept]
            value, slope, token_kl = self.engine.grpo(
                np.concatenate([logps[i] for i in kept]),
                np.concatenate([olds[i] for i in kept]),
                np.concatenate([self.references[batch[i].id] for i in kept]),
                np.repeat([batch[i].advantage for i in kept], lengths),
                np.repeat([scale[batch[i].id] for i in kept], lengths),
                spec["clip_ratio"],
                beta,
            )
            loss += value
            kl += float(np.sum(token_kl, dtype=np.float64))
            trained += len(slope)
            for i, part in zip(kept, np.split(slope, np.cumsum(lengths)[:-1]), strict=True):
                out[i] = part
            return out

        for batch in micro_batches(rows, self.request["hyper"]["batch_size"]):
            self.job.check()
            entropy += self.engine.accumulate(batch, slopes)
        if trained:
            self._apply(loss, self.request["hyper"]["learning_rate"])
        else:
            # `11d`, Medium: every row was dropped (TR-41), so every gradient is 0. Adam would
            # still move the weights by the momentum of earlier steps and count a step for its
            # bias correction. Nothing advances: weights, moments and `self.step` stay, as when
            # DPO stops.
            self.engine.discard()
        rewards = np.array([r.reward for r in rows], dtype=np.float64)
        return self._after(
            started,
            sum(len(r.tokens) for r in rows),
            {
                "loss": loss,
                "reward_mean": float(rewards.mean()),
                "reward_std": float(rewards.std()),
                "kl": kl / max(trained, 1),
                "kl_beta": beta,
                "token_entropy": entropy / max(tokens, 1),
                "off_policy": dropped,  # P2-L9: into the step's receipt
            },
        )

    # ------------------------------------------------------------ requests

    def _wait(self, metrics: dict) -> Iterator[dict]:
        """TR-52: on critical pressure, checkpoint and pause until it is over."""
        reason = self.pressure()
        if reason is None:
            return
        yield _event("checkpoint", checkpoint=self.checkpoint(metrics))
        while reason is not None:
            yield _event("throttled", reason=reason)
            if self.job.stop.wait(10.0):
                self.job.check()
            reason = self.pressure()

    def train(self, request: dict, resume: dict | None, batches: list) -> Iterator[Any]:
        """One pass over a fixed set. An online method only loads: its steps follow."""
        method = request["method"]["method"]
        self._open(request, resume)
        if "grpo" in request["method"]:  # self-play too: the core alternates two such jobs
            return
        rows = read_rows(batches, TRAIN_SCHEMA, self.engine.vocabulary)
        longest = request["hyper"]["max_sequence_tokens"]
        usable = [r for r in rows if len(r.own) and len(r.tokens) <= longest]
        if method == "dpo":
            pairs: dict[int, dict[bool, Row]] = {}
            for row in usable:
                pairs.setdefault(row.group, {})[bool(row.chosen)] = row
            items: list = [(p[True], p[False]) for _, p in sorted(pairs.items()) if len(p) == 2]
        elif method in ("rft", "distill"):
            items = usable
        else:
            raise WorkerError("trainer.unsupported", "this worker does not know the method")
        if not items:
            raise WorkerError("trainer.no_data", "no row fits the sequence length")
        hyper = request["hyper"]
        per_step = hyper["batch_size"] * hyper["gradient_accumulation"]
        if method == "dpo":
            per_step = max(1, per_step // 2)
        if self.cursor == 0:
            self.pass_start = self.step
        order = np.random.default_rng([request["seed"], self.pass_start]).permutation(len(items))
        metrics: dict = {}
        saved = time.monotonic()
        while self.cursor < len(items):
            self.job.check()
            chosen = [items[i] for i in order[self.cursor : self.cursor + per_step].tolist()]
            rate = learning_rate(hyper["learning_rate"], self.step, hyper["max_steps"])
            if method == "dpo":
                metrics = self.dpo_step(chosen, rate, request["method"]["beta"])
            else:
                metrics = self.sft_step(chosen, rate)
            self.cursor += len(chosen)
            yield _event("progress", step=self.step, metrics=metrics)
            if metrics["loss"] is None:
                break
            if self.cursor < len(items):
                yield from self._wait(metrics)
                if (time.monotonic() - saved) * 1000 >= hyper["checkpoint_every_ms"]:
                    yield _event("checkpoint", checkpoint=self.checkpoint(metrics))
                    saved = time.monotonic()
        # The next request with this checkpoint starts the next pass.
        self.cursor = 0
        yield _event("finished", checkpoint=self.checkpoint(metrics))

    def train_step(self, step: int, beta: float, batches: list) -> Iterator[Any]:
        if self.request is None or "grpo" not in self.request["method"]:
            raise WorkerError("trainer.no_job", "a step came before its job")
        if step != self.step:
            raise WorkerError("trainer.checkpoint", "the step does not follow the last one")
        rows = [r for r in read_rows(batches, TRAIN_SCHEMA, self.engine.vocabulary) if len(r.own)]
        if not rows:
            raise WorkerError("trainer.no_data", "no row has a token of the model")
        metrics = self.grpo_step(rows, beta)
        yield _event("progress", step=self.step, metrics=metrics)
        yield from self._wait(metrics)
        yield _event("finished", checkpoint=self.checkpoint(metrics))

    def score_tokens(self, batches: list) -> Iterator[Any]:
        """TR-42: this backend's log-probabilities, 0 where the model did not write."""
        if self.request is None:
            raise WorkerError("trainer.no_job", "no model is loaded")
        names = ("tokens", "loss_mask")
        schema = pa.schema([TRAIN_SCHEMA.field(n) for n in names])
        rows = read_rows(batches, schema, self.engine.vocabulary)
        out: list = [None] * len(rows)
        places = {id(row): i for i, row in enumerate(rows)}
        for batch in micro_batches(rows, self.request["hyper"]["batch_size"]):
            self.job.check()
            for row, logp in zip(batch, self.engine.score(batch)[0], strict=True):
                full = np.zeros(len(row.tokens), dtype=np.float32)
                full[row.own] = logp
                out[places[id(row)]] = full
        column = pa.array(out, type=SCORE_SCHEMA.field(0).type)
        yield pa.record_batch([column], schema=SCORE_SCHEMA)

    def preflight(self, request: dict) -> Iterator[Any]:
        """FR-069: one real step at the largest batch and length. Nothing is kept of it."""
        self._open(request, None)
        hyper, method = request["hyper"], request["method"]
        size, length = hyper["batch_size"], hyper["max_sequence_tokens"]
        random = np.random.default_rng(request["seed"])
        half = length // 2
        rows = []
        for i in range(size):
            tokens = random.integers(0, self.engine.vocabulary, length, dtype=np.uint32)
            own = np.arange(max(1, length - half), length)
            # No log-probability is above 0, so no row is off-policy: GRPO runs its whole loss.
            old = np.zeros(length, dtype=np.float32)
            rows.append(
                Row(i.to_bytes(16, "little"), i // 2, tokens, own, i % 2 == 0, old, 0.5, 0.5)
            )  # fmt: skip
        self.engine.longest_eval_ms()
        started = time.monotonic()
        report: dict = {"limit_bytes": self.limit}
        try:
            if method["method"] == "dpo":
                pair = rows if len(rows) > 1 else [rows[0], rows[0]]
                self.dpo_step([(pair[0], pair[1])], 0.0, method["beta"])
            elif "grpo" in method:
                self.grpo_step(rows, method["grpo"]["kl_beta"])
            else:
                self.sft_step(rows, 0.0)
            fits = True
        except MemoryError:
            fits = False
        except WorkerError as error:
            if error.code != "trainer.out_of_memory":
                raise
            fits = False
        peak = self.engine.peak()
        if not fits:
            # A refused allocation never shows up in the peak.
            peak = max(peak, self.limit + 1)
        report |= {
            "peak_bytes": peak,
            "step_ms": int((time.monotonic() - started) * 1000),
            "max_command_buffer_ms": self.engine.longest_eval_ms(),
            "suggested_batch_size": size // 2 if not fits and size > 1 else None,
        }
        # The next request loads the job itself; nothing of this step may survive.
        self.request = None
        yield {"type": "preflight", "report": report}


def _event(kind: str, **body: Any) -> dict:
    return {"type": "train", "event": {"event": kind, **body}}


def _sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
