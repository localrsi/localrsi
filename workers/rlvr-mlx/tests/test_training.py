"""The MLX engine: the shared training tests, and what only MLX has."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

if not all(importlib.util.find_spec(m) for m in ("mlx", "mlx_lm", "pyarrow")):
    raise unittest.SkipTest("needs mlx, mlx-lm and pyarrow")

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

import localrsi_rlvr_mlx as package
from localrsi_rlvr_mlx import engine, host, models, protocol, reference, trainer  # noqa: F401

from .core import Core
from .training import GRPO, TrainingTests, request, write_model


class Training(TrainingTests, unittest.TestCase):
    package = package
    engine = staticmethod(engine.MlxEngine)
    loader = "load_model"

    @staticmethod
    def tensor(value: np.ndarray) -> mx.array:
        return mx.array(value.astype(np.float32))

    @staticmethod
    def gradients(own: engine.MlxEngine) -> dict[str, np.ndarray]:
        return {n: np.array(g) for n, g in own.grads.items()}

    def test_segments_give_the_gradient_of_the_whole_model(self):
        """Against plain `mx.grad` through `mlx-lm`'s own forward pass."""
        own = self.open()
        rows = self.parsed(self.rows(1))
        tokens = mx.array(rows[0].tokens.astype(np.int32))[None]
        places = mx.array(rows[0].own)

        def loss(adapter):
            own.model.update(tree_unflatten(list(adapter.items())))
            logits = own.model(tokens[:, :-1])[0]
            logps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            return logps[places - 1, tokens[0, places]].sum()

        start = own.snapshot()
        whole = mx.grad(loss)(start)
        own.restore(start)
        for segment in (1, 2, 4, 9):
            own.segment = segment
            own.discard()
            own.accumulate(rows, lambda logps: [np.ones(len(p)) for p in logps])
            for name, value in self.gradients(own).items():
                np.testing.assert_allclose(value, whole[name], atol=2e-3, err_msg=name)

    def test_the_adapter_loads_in_mlx_lm(self):
        """FR-068: an export must load in the backend that serves it."""
        from mlx_lm.tuner.utils import load_adapters
        from mlx_lm.utils import load_model

        rows = self.rows(4)
        checkpoint = self.train(request({"method": "rft"}), rows)[-1]["checkpoint"]
        served, _ = load_model(self.project / "models" / "tiny")
        load_adapters(served, str(self.run_dir / checkpoint["path"]))
        row = self.parsed(rows)[0]
        logits = served(mx.array(row.tokens[:-1].astype(np.int32))[None])[0]
        logps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        have = np.array(logps)[row.own - 1, row.tokens[row.own]]
        want = self.trainer.engine.score([row])[0][0]
        np.testing.assert_allclose(have, want, atol=0.01)

    def test_a_four_bit_base_stays_frozen(self):
        from mlx import nn
        from mlx_lm.utils import load_model, save_config, save_model

        plain, config = load_model(self.project / "models" / "tiny")
        nn.quantize(plain, group_size=64, bits=4)
        folder = self.project / "models" / "four"
        folder.mkdir()
        save_model(folder, plain)
        config["quantization"] = {"group_size": 64, "bits": 4}
        save_config(config, folder / "config.json")
        body = request({"method": "rft"}) | {"base_model": "four"}
        self.train(body, self.rows(4))
        own = self.trainer.engine
        names = [n for n, _ in tree_flatten(own.model.trainable_parameters())]
        self.assertTrue(names and all("lora_" in n for n in names))
        after = dict(tree_flatten(own.model.parameters()))
        for name, value in tree_flatten(plain.parameters()):
            adapted = "q_proj" in name or "v_proj" in name
            place = name.replace("_proj.", "_proj.linear.") if adapted else name
            np.testing.assert_array_equal(np.array(after[place]), np.array(value))

    def test_an_unsupported_architecture_is_refused(self):
        from mlx_lm.utils import load_model

        model, _ = load_model(self.project / "models" / "tiny")
        text, layers = engine._parts(model)
        with self.assertRaisesRegex(protocol.WorkerError, "not supported"):
            engine.MlxEngine()._check(model, text, layers[:-1])

    def test_tr50_long_evaluations_shorten_the_segments(self):
        own = engine.MlxEngine()
        own.longest = 1.6
        self.assertEqual(own.longest_eval_ms(), 1600)
        self.assertEqual(own.longest_eval_ms(), 0)
        self.assertTrue(own.shorten() and own.shorten())
        self.assertEqual((own.segment, own.shorten()), (1, False))


class Host(unittest.TestCase):
    def test_the_host_can_be_read(self):
        self.assertIn(host.pressure_level(), (1, 2, 4))
        self.assertGreaterEqual(host.swap_used(), 0)
        self.assertIn(host.thermal_state(), (0, 1, 2, 3))

    def test_swap_growth_is_reported_once(self):
        watch = host.Watch()
        watch.swap = host.swap_used() - host.SWAP_GROWTH_BYTES - (64 << 20)
        self.assertIsNotNone(watch())


class EndToEnd(unittest.TestCase):
    """A real process, as the core starts it."""

    def test_the_worker_trains_over_its_socket(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder).resolve()
            write_model(project / "models" / "tiny", layers=2)
            run = project / "runs" / "r"
            run.mkdir(parents=True)
            core = Core(protocol, "localrsi_rlvr_mlx", run)
            self.addCleanup(core.process.kill)
            self.assertEqual(core.hello["kind"], "rlvr_mlx")
            self.assertEqual(core.hello["token"], core.token.hex())
            self.assertTrue(any(v.startswith("mlx=") for v in core.hello["libraries"]))
            maker = Training()
            maker.trainer_module = trainer
            replies, _ = core.call({"op": "preflight", "train": request(GRPO)})
            self.assertGreater(replies[0]["report"]["peak_bytes"], 0)
            self.assertIsNotNone(replies[0]["report"]["max_command_buffer_ms"])
            rows = maker.batches(maker.rows(6))
            body = {"op": "train", "train": request({"method": "rft"}), "resume": None}
            replies, _ = core.call(body, rows)
            self.assertEqual(replies[-1], {"type": "done"}, json.dumps(replies))
            last = replies[-2]["event"]
            self.assertEqual(last["event"], "finished")
            self.assertTrue((project / last["checkpoint"]["adapter"]["path"]).is_file())
            replies, _ = core.call({"op": "nonsense"})
            self.assertEqual(replies[-1]["error"]["code"], "worker.unsupported")
            self.assertTrue(any(b["accelerator_bytes"] > 0 for b in core.beats))
            self.assertEqual(core.close(), 0)


if __name__ == "__main__":
    unittest.main()
