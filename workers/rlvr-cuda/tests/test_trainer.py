"""The trainer's own checks, with an engine that has no model, so they run on every machine. Both
training workers carry this file."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

if not all(importlib.util.find_spec(m) for m in ("numpy", "pyarrow")):
    raise unittest.SkipTest("needs numpy and pyarrow")

import numpy as np
import pyarrow as pa

from .training import GRPO, request

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = next(p.name for p in ROOT.glob("localrsi_*") if (p / "trainer.py").is_file())
models = importlib.import_module(f"{PACKAGE}.models")
protocol = importlib.import_module(f"{PACKAGE}.protocol")
reference = importlib.import_module(f"{PACKAGE}.reference")
snapshot = importlib.import_module(f"{PACKAGE}.snapshot")
trainer = importlib.import_module(f"{PACKAGE}.trainer")

VOCABULARY = 50
LENGTH = 12
FILES = {"config.json": b'{"model_type": "qwen3"}', "model.safetensors": b"weights " * 1000}


class Engine:
    """The `Engine` of `trainer.py` without a model. Every model token has log-probability -1;
    the GRPO loss is that of `reference.py`, in float32 as in MLX. One weight, with momentum as
    in Adam, stands for the adapter."""

    vocabulary = VOCABULARY

    def __init__(self) -> None:
        self.losses: list[tuple] = []
        self.pushes: list[np.ndarray] = []
        # The base in memory, as the real engines keep it: by digest.
        self.loaded: str | None = None
        self.reads: list[str] = []
        self.reading = lambda: None  # what happens while the files are read
        self.weight, self.momentum, self.gradient = 1.0, 0.0, 0.0
        self.updates: list[float] = []

    def load(self, lora: dict, seed: int, digest: str, verified) -> None:
        if self.loaded != digest:
            self.loaded = None
            self.reads.append(digest)
            self.reading()
            # The folder a real engine reads: the private copy, never the base folder.
            self.base = verified()
            self.loaded = digest

    def snapshot(self) -> None:
        return None

    def restore(self, adapter) -> None:
        pass

    def save_adapter(self, folder: Path, base_model: str) -> None:
        (folder / "adapters.safetensors").write_bytes(b"adapter")

    def save_state(self, file: Path) -> None:
        file.write_bytes(b"state")

    def score(self, rows) -> tuple[list[np.ndarray], float]:
        return [np.full(len(r.own), -1.0, dtype=np.float32) for r in rows], 0.0

    def accumulate(self, rows, slopes) -> float:
        pushes = slopes(self.score(rows)[0])
        self.pushes += pushes
        self.gradient += sum(float(np.sum(p, dtype=np.float64)) for p in pushes)
        return 0.0

    def grpo(self, logp, old, ref, advantage, scale, clip, beta):
        given = [np.asarray(a, dtype=np.float32) for a in (logp, old, ref, advantage, scale)]
        self.losses.append(tuple(given))
        return reference.grpo(*given, clip, beta)

    def update(self, rate: float, norm: float) -> None:
        """As Adam: a gradient of 0 still moves the weight by the momentum of earlier steps."""
        self.updates.append(rate)
        self.momentum = 0.9 * self.momentum + self.gradient
        self.weight -= rate * self.momentum
        self.gradient = 0.0

    def discard(self) -> None:
        self.gradient = 0.0

    def set_limits(self, memory: int) -> None:
        pass

    def memory(self) -> int:
        return 0

    def peak(self) -> int:
        return 0

    def reset_peak(self) -> None:
        pass

    def longest_eval_ms(self) -> None:
        return None

    def shorten(self) -> bool:
        return False


def batches(rows: list[dict], names: tuple[str, ...] = tuple(trainer.TRAIN_SCHEMA.names)) -> list:
    schema = pa.schema([trainer.TRAIN_SCHEMA.field(n) for n in names])
    return [pa.record_batch({n: [r[n] for r in rows] for n in names}, schema=schema)]


def row(i: int, **fields) -> dict:
    mask = [False] * 4 + [True] * (LENGTH - 4)
    return {
        "trajectory_id": i.to_bytes(16, "little"),
        "group_id": i // 2,
        "tokens": [(7 * i + t) % VOCABULARY for t in range(LENGTH)],
        "loss_mask": mask,
        "adapter_version": 0,
        "chosen": None,
        # Sampled with the log-probabilities the policy still gives: on-policy.
        "logprobs": [-1.0 if m else 0.0 for m in mask],
        "reward": 0.5,
        "advantage": 1.0 if i % 2 else -0.5,
    } | fields


class Steps(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name).resolve()
        self.base = self.project / "models" / "tiny"
        self.base.mkdir(parents=True)
        for name, content in FILES.items():
            (self.base / name).write_bytes(content)
        run = self.project / "runs" / "r"
        run.mkdir(parents=True)
        self.engine = Engine()
        job = protocol.Job(3, 4 << 30, run)
        self.trainer = trainer.Trainer(job, self.engine, models.resolve)
        self.addCleanup(self.trainer.snapshots.close)

    def open(self, method=None, **fields) -> dict:
        body = request(method or GRPO, batch_size=8) | fields
        self.trainer._open(body, None)
        return body

    def refused(self, code: str, method=None, **fields) -> None:
        with self.assertRaises(protocol.WorkerError) as caught:
            self.open(method, **fields)
        self.assertEqual(caught.exception.code, code)

    def step(self, rows: list[dict]) -> dict:
        call = {"op": "train_step", "step": self.trainer.step, "kl_beta": 0.02}
        events = [e["event"] for e in self.trainer(call, batches(rows), self.trainer.job)]
        return events[-1]["checkpoint"]

    # ------------------------------------------------------------ TR-41

    def test_p2_l12_an_off_policy_row_never_reaches_the_loss(self):
        """A log-ratio of 100 per token is `inf` after `exp` in float32. With advantage 0 that
        was `inf * 0 = NaN`, and the job stopped as diverged."""
        self.open()
        far = [-101.0 if m else 0.0 for m in row(1)["loss_mask"]]  # now e^100 times likelier
        nan = [math.nan if m else 0.0 for m in row(2)["loss_mask"]]
        rows = [row(0), row(1, logprobs=far), row(2, logprobs=nan), row(3)]
        checkpoint = self.step(rows)
        metrics = checkpoint["metrics"]
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertNotEqual(metrics["loss"], 0.0)
        self.assertEqual(metrics["off_policy"], 2)
        # One micro-batch. The loss saw the tokens of rows 0 and 3 only.
        (given,) = self.engine.losses
        self.assertEqual(len(given[0]), 2 * (LENGTH - 4))
        self.assertTrue(np.isfinite(np.concatenate(given)).all())
        pushes = self.engine.pushes
        self.assertEqual([bool(np.any(p)) for p in pushes], [True, False, False, True])

    def test_p2_l9_the_count_reaches_the_metrics(self):
        self.open()
        self.assertEqual(self.step([row(0), row(1)])["metrics"]["off_policy"], 0)
        stale = [-3.0 if m else 0.0 for m in row(0)["loss_mask"]]
        metrics = self.step([row(0, logprobs=stale), row(1)])["metrics"]
        self.assertEqual(metrics["off_policy"], 1)
        # Offline methods have no such rows.
        self.open({"method": "rft"})
        self.assertIsNone(self.trainer._after(0.0, 1, {"loss": 1.0})["off_policy"])

    def test_11d_a_step_whose_rows_are_all_dropped_never_calls_the_optimizer(self):
        """`11d`, Medium. P2-L12 drops rows before the loss. When it drops them all, every
        gradient is 0, but an update would still move the weights by Adam's momentum."""
        self.open()
        first = self.step([row(0), row(1)])
        self.assertEqual((len(self.engine.updates), first["step"]), (1, 1))
        self.assertNotEqual(self.engine.momentum, 0.0)
        moved = self.engine.weight
        far = [-101.0 if m else 0.0 for m in row(2)["loss_mask"]]
        stale = [-3.0 if m else 0.0 for m in row(3)["loss_mask"]]
        nan = [math.nan if m else 0.0 for m in row(4)["loss_mask"]]
        rows = [row(2, logprobs=far), row(3, logprobs=stale), row(4, logprobs=nan)]
        second = self.step(rows)
        self.assertEqual(len(self.engine.updates), 1)
        self.assertEqual((self.engine.weight, self.engine.gradient), (moved, 0.0))
        # P2-L9: the count still reaches the core.
        self.assertEqual(second["metrics"]["off_policy"], 3)
        self.assertEqual(second["metrics"]["loss"], 0.0)
        # Nothing was applied, so the step stays, and the next one follows the same checkpoint.
        self.assertEqual(second["step"], 1)
        self.assertEqual(self.step([row(5), row(6)])["step"], 2)
        self.assertEqual(len(self.engine.updates), 2)

    def test_the_boundary_is_a_ratio_of_three(self):
        logp = np.full(4, -1.0, dtype=np.float32)
        below = logp - np.float32(math.log(3.0) / 4 - 1e-4)
        above = logp - np.float32(math.log(3.0) / 4 + 1e-4)
        self.assertTrue(trainer.on_policy(logp, below))
        self.assertFalse(trainer.on_policy(logp, above))
        self.assertFalse(trainer.on_policy(logp, np.full(4, np.nan, dtype=np.float32)))
        self.assertFalse(trainer.on_policy(logp, np.full(4, -np.inf, dtype=np.float32)))

    # ------------------------------------------------------------ token IDs

    def test_p2_l12_token_ids_are_checked_against_the_vocabulary(self):
        self.open()
        for bad in (VOCABULARY, 2**32 - 1):
            tokens = row(1)["tokens"]
            tokens[5] = bad
            for names in (tuple(trainer.TRAIN_SCHEMA.names), ("tokens", "loss_mask")):
                with self.subTest(bad=bad, columns=len(names)):
                    given = batches([row(0), row(1, tokens=tokens)], names)
                    schema = given[0].schema if len(names) == 2 else trainer.TRAIN_SCHEMA
                    with self.assertRaises(protocol.WorkerError) as caught:
                        trainer.read_rows(given, schema, VOCABULARY)
                    self.assertEqual(caught.exception.code, "trainer.token_range")
        # Signed IDs, which the contract does not allow, are refused below 0 as well.
        signed = pa.schema([("tokens", pa.list_(pa.int64())), ("loss_mask", pa.list_(pa.bool_()))])
        data = pa.record_batch({"tokens": [[3, -1]], "loss_mask": [[False, True]]}, schema=signed)
        with self.assertRaisesRegex(protocol.WorkerError, "vocabulary"):
            trainer.read_rows([data], signed, VOCABULARY)
        tokens = row(1)["tokens"]
        tokens[5] = VOCABULARY - 1
        self.assertEqual(self.step([row(0), row(1, tokens=tokens)])["step"], 1)

    # ------------------------------------------------------------ base weights

    def wanted(self) -> str:
        parts = []
        for name in sorted(FILES):
            parts += [name.encode(), (self.base / name).read_bytes()]
        return protocol.hash_parts(trainer.BASE_DOMAIN, parts)

    def test_p2_l11_the_base_weights_hash_is_of_the_files(self):
        self.open({"method": "rft"})
        adapter = self.trainer.checkpoint({})["adapter"]
        self.assertEqual(adapter["base_weights_hash"], self.wanted())
        # Read in chunks: the same as all at once.
        with mock.patch.object(protocol, "HASH_CHUNK", 7):
            names = trainer.base_files(self.base)
            self.assertEqual(
                protocol.hash_files(trainer.BASE_DOMAIN, self.base, names), self.wanted()
            )
        # Files that no engine reads do not count.
        (self.base / "README.md").write_text("notes")
        (self.base / ".cache.json").write_text("{}")
        self.open({"method": "rft"})
        self.assertEqual(self.trainer.checkpoint({})["adapter"]["base_weights_hash"], self.wanted())
        # A changed weight file does.
        before = self.wanted()
        (self.base / "model.safetensors").write_bytes(b"other weights")
        self.open({"method": "rft"})
        after = self.trainer.checkpoint({})["adapter"]["base_weights_hash"]
        self.assertEqual(after, self.wanted())
        self.assertNotEqual(after, before)

    def test_11d_the_base_is_hashed_on_every_open_and_reused_by_its_digest(self):
        """No size or time decides whether the files are the same: every open reads them. The
        engine reads them only for a new digest, from a copy hashed again as it is written."""
        with (
            mock.patch.object(trainer, "hash_files", wraps=trainer.hash_files) as hashing,
            mock.patch.object(snapshot, "_digest", wraps=snapshot._digest) as copying,
        ):
            for _ in range(3):
                self.open()
            self.assertEqual((hashing.call_count, copying.call_count), (3, 1))
        self.assertEqual(self.engine.reads, [self.wanted()])
        (self.base / "config.json").write_bytes(b'{"model_type": "qwen3", "x": 1}')
        self.open()
        self.assertEqual(self.engine.reads[1:], [self.wanted()])
        self.assertEqual(len(set(self.engine.reads)), 2)

    def rewrite(self, content: bytes) -> None:
        """New weights of the same size, with the change time set back."""
        file = self.base / "model.safetensors"
        old = file.stat()
        self.assertEqual(len(content), old.st_size)
        file.write_bytes(content)
        os.utime(file, ns=(old.st_atime_ns, old.st_mtime_ns))
        new = file.stat()
        self.assertEqual((new.st_size, new.st_mtime_ns), (old.st_size, old.st_mtime_ns))

    def test_11d_a_base_rewritten_with_the_same_size_and_time_is_verified_again(self):
        """`11d`, High. A cache by path, size and change time kept the old hash, and the engine
        kept the old weights by path, after a rewrite that kept both."""
        self.open()
        first = self.trainer.checkpoint({})["adapter"]["base_weights_hash"]
        self.rewrite(FILES["model.safetensors"].replace(b"weights", b"WEIGHTS", 1))
        # The job that names the weights it was started with is refused, before any read.
        self.refused("trainer.base_weights", base_weights_hash=first)
        self.assertEqual(self.engine.reads, [first])
        # Without it, the files are hashed and read again, and the checkpoint names them.
        self.open()
        second = self.trainer.checkpoint({})["adapter"]["base_weights_hash"]
        self.assertEqual(second, self.wanted())
        self.assertNotEqual(second, first)
        self.assertEqual(self.engine.reads, [first, second])

    def test_11d_a_base_that_is_not_the_one_the_job_names_is_refused(self):
        """TR-07: the core hashed the folder before the job. Others are refused before the engine
        reads them, and nothing of an earlier job can be stepped on."""
        self.open()
        self.refused("trainer.base_weights", base_weights_hash="11" * 32)
        self.assertEqual(self.engine.reads, [self.wanted()])
        call = {"op": "train_step", "step": 0, "kl_beta": 0.02}
        with self.assertRaises(protocol.WorkerError) as caught:
            list(self.trainer(call, batches([row(0), row(1)]), self.trainer.job))
        self.assertEqual(caught.exception.code, "trainer.no_job")
        # The Rust core's hash of the same files (`localrsi-cli`, `weights.rs`).
        named = "12d56e7a2d3459b1ebd644170b0ea1d06896aafc5d9749a0b66751433444fee7"
        self.assertEqual(self.wanted(), named)
        self.open(base_weights_hash=named)
        self.assertEqual(self.trainer.checkpoint({})["adapter"]["base_weights_hash"], named)

    def test_11d_a_base_swapped_while_the_engine_reads_it_is_refused(self):
        """The files are hashed, then copied for the engine. One replaced in between would leave
        weights in memory that the hash does not describe. The engine keeps nothing of them, and
        no copy is left."""
        original = FILES["model.safetensors"]
        self.engine.reading = lambda: self.rewrite(original.replace(b"weights", b"WEIGHTS", 1))
        self.refused("trainer.base_weights")
        self.assertIsNone(self.engine.loaded)
        self.assertIsNone(self.trainer.request)
        self.assertEqual(list(self.trainer.snapshots.root.iterdir()), [])
        # Put back, the same digest is read again: nothing of the refused read is reused.
        self.engine.reading = lambda: None
        self.rewrite(original)
        self.open()
        self.assertEqual(self.engine.reads, [self.wanted(), self.wanted()])
        self.assertEqual(self.trainer.checkpoint({})["adapter"]["base_weights_hash"], self.wanted())

    def test_11e_the_engine_reads_a_private_copy_and_never_the_base_folder(self):
        """`11e`, High (P5-C2a-fix3 #14). The engine read the base folder by its path, and the
        files were hashed again after the read: swapped for the read and back before the hash,
        other weights stayed in memory. The engine is now handed a copy that only this process
        can write, whose bytes were hashed as they were written."""
        self.open()
        copy = self.engine.base
        self.assertFalse(copy.is_relative_to(self.project))
        self.assertEqual(copy.parent, self.trainer.snapshots.root)
        self.assertEqual({p.name: p.read_bytes() for p in copy.iterdir()}, FILES)
        # Changed after the copy, the base folder changes nothing that the engine reads.
        (self.base / "model.safetensors").write_bytes(b"other weights")
        self.assertEqual((copy / "model.safetensors").read_bytes(), FILES["model.safetensors"])
        # The next job hashes the new files and reads them from a new copy. The old one is gone.
        self.open()
        self.assertFalse(copy.exists())
        self.assertEqual((self.engine.base / "model.safetensors").read_bytes(), b"other weights")
        self.assertEqual(list(self.trainer.snapshots.root.iterdir()), [self.engine.base])


class Models(unittest.TestCase):
    """P2-L11: where a base model may come from."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name).resolve() / "project"
        self.models = self.project / "models"
        for place in (self.models / "tiny", self.project.parent / "outside"):
            place.mkdir(parents=True)
            (place / "config.json").write_text("{}")
        self.fetched: list[tuple] = []

        def download(repository, revision, allow_patterns):
            self.fetched.append((repository, revision))
            return str(self.project.parent / "outside")

        hub = types.SimpleNamespace(snapshot_download=download)
        patch = mock.patch.dict(sys.modules, {"huggingface_hub": hub})
        patch.start()
        self.addCleanup(patch.stop)

    def refused(self, name: str) -> str:
        with self.assertRaises(protocol.WorkerError) as caught:
            models.resolve(self.project, name)
        self.assertEqual(self.fetched, [], name)
        return caught.exception.code

    def test_a_name_never_leads_out_of_the_models_folder(self):
        (self.models / "link").symlink_to(self.project.parent / "outside")
        names = [
            str(self.models / "tiny"),  # absolute, even where it would be inside
            "/etc",
            str(self.project.parent / "outside"),
            "../outside",
            "tiny/../../outside",
            "owner/../outside",
            "link",
            "",
            ".",
            "tiny\0",
        ]
        for name in names:
            with self.subTest(name):
                self.assertEqual(self.refused(name), "trainer.unknown_model")
        self.assertEqual(models.resolve(self.project, "tiny"), self.models / "tiny")

    def test_a_download_is_always_a_fixed_commit(self):
        for name in (
            "owner/repo",
            "owner/repo@main",
            "owner/repo@" + "a" * 39,
            "owner/repo@" + "A" * 40,
            "owner/repo@" + "g" * 40,
        ):
            with self.subTest(name):
                self.assertEqual(self.refused(name), "trainer.unpinned_model")
        self.assertEqual(self.refused("not-in-the-catalog"), "trainer.unknown_model")
        commit = "0123456789abcdef0123456789abcdef01234567"
        models.resolve(self.project, f"owner/repo@{commit}")
        listed, (repository, revision) = next(iter(models.PINNED.items()))
        models.resolve(self.project, listed)
        self.assertEqual(self.fetched, [("owner/repo", commit), (repository, revision)])
        self.assertTrue(all(len(r) == 40 for _, r in models.PINNED.values()))


if __name__ == "__main__":
    unittest.main()
