"""The PyTorch engine on the CPU: the shared training tests, and what only this worker has."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

if not all(importlib.util.find_spec(m) for m in ("torch", "transformers", "pyarrow")):
    raise unittest.SkipTest("needs torch, transformers and pyarrow")

import torch

import localrsi_rlvr_cuda as package
from localrsi_rlvr_cuda import engine, host, models, protocol, reference, trainer  # noqa: F401

from .core import Core
from .training import GRPO, TrainingTests, request


class Training(TrainingTests, unittest.TestCase):
    package = package
    loader = "load_base"

    @staticmethod
    def engine() -> engine.TorchEngine:
        return engine.TorchEngine("cpu")

    @staticmethod
    def tensor(value: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(value.astype(np.float32))

    @staticmethod
    def gradients(own: engine.TorchEngine) -> dict[str, np.ndarray]:
        return {n: w.grad.numpy().copy() for n, w in own.adapters.items()}

    def test_only_the_adapter_trains(self):
        own = self.open()
        trainable = [n for n, p in own.model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable and all("lora_" in n for n in trainable))
        self.assertTrue(own.model.is_gradient_checkpointing)

    def test_the_adapter_has_peft_names_and_shapes(self):
        own = self.open()
        name = "base_model.model.model.layers.0.self_attn.q_proj.lora_"
        self.assertEqual(own.adapters[f"{name}A.weight"].shape, (4, 64))
        self.assertEqual(own.adapters[f"{name}B.weight"].shape, (64, 4))

    def test_out_of_memory_becomes_a_memory_error(self):
        own = self.open()
        rows = self.parsed(self.rows(2))

        def refuse(rows):
            raise torch.OutOfMemoryError("CUDA out of memory")

        own._read_out = refuse
        with self.assertRaises(MemoryError):
            own.accumulate(rows, None)
        self.assertEqual(protocol.failure(MemoryError())["error"]["code"], "trainer.out_of_memory")

    @unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "needs mlx-lm")
    def test_mlx_and_torch_agree_on_the_same_model(self):
        """Same base, same adapter: same log-probabilities and same gradient."""
        import sys

        import mlx.core as mx

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rlvr-mlx"))
        from localrsi_rlvr_mlx.engine import MlxEngine

        ours, theirs = self.open(), MlxEngine()
        body = request(GRPO)
        folder = self.project / "models" / "tiny"
        # Under the digest of the files that `ours` was verified to have loaded.
        theirs.load(body["lora"], 1, self.trainer.base_hash, lambda: folder)
        random = np.random.default_rng(4)
        adapter = {n: random.normal(0, 0.05, w.shape) for n, w in ours.adapters.items()}
        ours.restore({n: self.tensor(v) for n, v in adapter.items()})
        same = lambda n: (  # noqa: E731
            n.removeprefix(engine.PREFIX)
            .replace(".lora_A.weight", ".lora_a")
            .replace(".lora_B.weight", ".lora_b")
        )
        theirs.restore({same(n): mx.array(v.T.astype(np.float32)) for n, v in adapter.items()})
        rows = self.parsed(self.rows(3))
        for a, b in zip(ours.score(rows)[0], theirs.score(rows)[0], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-3)
        push = lambda logps: [np.ones(len(p), dtype=np.float32) for p in logps]  # noqa: E731
        ours.accumulate(rows, push)
        theirs.accumulate(rows, push)
        for name, value in self.gradients(ours).items():
            np.testing.assert_allclose(value.T, theirs.grads[same(name)], atol=1e-2)


class Host(unittest.TestCase):
    def test_pressure_is_read_from_meminfo(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "meminfo"
            state = (
                "MemTotal: 1000000 kB\nMemAvailable: {} kB\nSwapTotal: 900000 kB\nSwapFree: {} kB\n"
            )
            file.write_text(state.format(500_000, 900_000))
            watch = host.Watch(file)
            self.assertIsNone(watch())
            file.write_text(state.format(500_000, 600_000))
            self.assertIn("swap", watch())
            self.assertIsNone(watch())
            file.write_text(state.format(10_000, 600_000))
            self.assertIn("memory", watch())
            self.assertIsNone(host.Watch(Path(folder) / "missing")())


class EndToEnd(unittest.TestCase):
    @unittest.skipIf(torch.cuda.is_available(), "tests the refusal without a GPU")
    def test_without_a_gpu_the_worker_says_so(self):
        with tempfile.TemporaryDirectory() as folder:
            core = Core(protocol, "localrsi_rlvr_cuda", Path(folder).resolve())
            self.addCleanup(core.process.kill)
            self.assertEqual(core.hello["kind"], "rlvr_cuda")
            replies, _ = core.call({"op": "preflight", "train": request(GRPO)})
            self.assertEqual(replies[-1]["error"]["code"], "worker.no_accelerator")
            self.assertEqual(core.close(), 0)


if __name__ == "__main__":
    unittest.main()
