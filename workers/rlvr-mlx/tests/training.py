"""Tests of the training job on a tiny random model. Both training workers run them, each with its
own engine, and carry the same copy of this file."""

from __future__ import annotations

import itertools
import json
import math
import os
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

VOCABULARY = 48
FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "loss_parity.json"


def write_model(folder: Path, layers: int = 5, width: int = 64) -> None:
    """A random Qwen3 in the format of Hugging Face."""
    from safetensors.numpy import save_file

    random = np.random.default_rng(1)
    heads, head = 4, 16
    weight = lambda *shape: random.normal(0, 0.15, shape).astype(np.float32)  # noqa: E731
    ones = lambda n: np.ones(n, dtype=np.float32)  # noqa: E731
    tensors = {
        "model.embed_tokens.weight": weight(VOCABULARY, width),
        "model.norm.weight": ones(width),
        "lm_head.weight": weight(VOCABULARY, width),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        for name in ("q", "k", "v"):
            tensors[f"{p}self_attn.{name}_proj.weight"] = weight(heads * head, width)
        tensors[f"{p}self_attn.o_proj.weight"] = weight(width, heads * head)
        tensors[f"{p}self_attn.q_norm.weight"] = ones(head)
        tensors[f"{p}self_attn.k_norm.weight"] = ones(head)
        tensors[f"{p}mlp.gate_proj.weight"] = weight(128, width)
        tensors[f"{p}mlp.up_proj.weight"] = weight(128, width)
        tensors[f"{p}mlp.down_proj.weight"] = weight(width, 128)
        tensors[f"{p}input_layernorm.weight"] = ones(width)
        tensors[f"{p}post_attention_layernorm.weight"] = ones(width)
    folder.mkdir(parents=True)
    save_file(tensors, folder / "model.safetensors", {"format": "pt"})
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": width,
        "num_hidden_layers": layers,
        "intermediate_size": 128,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "head_dim": head,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCABULARY,
        "max_position_embeddings": 512,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "torch_dtype": "float32",
    }
    (folder / "config.json").write_text(json.dumps(config))


def request(method: dict, **hyper) -> dict:
    return {
        "schema_version": 1,
        "job_id": "ab" * 16,
        "method": method,
        "base_model": "tiny",
        # The core always names the hash it computed (TR-07). The tests change the files, so they
        # name it only where they test the comparison.
        "base_weights_hash": None,
        "init_adapter": None,
        "lora": {"rank": 4, "alpha": 4.0, "target_modules": ["q_proj", "v_proj"]},
        "hyper": {
            "learning_rate": 1e-2,
            "batch_size": 2,
            "gradient_accumulation": 2,
            "max_sequence_tokens": 64,
            "max_steps": 8,
            "checkpoint_every_ms": 600_000,
            **hyper,
        },
        "dataset_hash": None,
        "seed": 5,
        "memory_limit_bytes": 4 << 30,
        "max_spend": None,
    }


GRPO = {
    "method": "grpo",
    "grpo": {
        "group_size": 4,
        "clip_ratio": 0.2,
        "kl_target": 0.01,
        "kl_beta": 0.02,
        "token_budget": 32,
        "temperature": 0.9,
        "synthetic_share": 0.2,
        "reward": {"process_share": 0.2, "abstain": 0.1, "false_claim": 0.1, "security": 0.2},
    },
}


class TrainingTests:
    """Mixed into a `unittest.TestCase` that sets `package`, `engine()`, and `loader`: the name of
    the function in `engine.py` that reads a base folder."""

    def setUp(self):
        self.trainer_module, self.protocol = self.package.trainer, self.package.protocol
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name).resolve()
        write_model(self.project / "models" / "tiny")
        self.run_dir = self.project / "runs" / "r"
        self.run_dir.mkdir(parents=True)
        self.trainer = self.fresh()

    def fresh(self, pressure=lambda: None):
        """A trainer as in a new process."""
        job = self.protocol.Job(3, 4 << 30, self.run_dir)
        trainer = self.trainer_module.Trainer(
            job, self.engine(), self.package.models.resolve, pressure
        )
        self.addCleanup(trainer.snapshots.close)
        return trainer

    def rows(self, count: int, seed: int = 0, **fields) -> list:
        random = np.random.default_rng(seed)
        out = []
        for i in range(count):
            n = int(random.integers(8, 40))
            mask = np.zeros(n, dtype=bool)
            mask[n // 3 : n // 2] = mask[2 * n // 3 :] = True
            row = {
                "trajectory_id": (1000 * seed + i).to_bytes(16, "little"),
                "group_id": i // 2,
                "tokens": random.integers(0, VOCABULARY, n).tolist(),
                "loss_mask": mask.tolist(),
                "adapter_version": 0,
                "chosen": None,
                "logprobs": None,
                "reward": None,
                "advantage": None,
            }
            out.append(row | {k: v(i) for k, v in fields.items()})
        return out

    def batches(self, rows: list) -> list:
        import pyarrow as pa

        schema = self.trainer_module.TRAIN_SCHEMA
        # Two batches, so that offsets are not all zero-based.
        columns = {n: [r[n] for r in rows] for n in schema.names}
        whole = pa.record_batch(columns, schema=schema)
        half = whole.num_rows // 2
        return [b for b in (whole.slice(0, half), whole.slice(half)) if b.num_rows]

    def open(self, method=None, trainer=None, **hyper):
        trainer = trainer or self.trainer
        trainer._open(request(method or GRPO, **hyper), None)
        return trainer.engine

    def parsed(self, rows: list) -> list:
        module = self.trainer_module
        return module.read_rows(self.batches(rows), module.TRAIN_SCHEMA, VOCABULARY)

    def train(self, body, rows=None, resume=None, trainer=None) -> list[dict]:
        trainer = trainer or self.trainer
        batches = self.batches(rows) if rows else []
        call = {"op": "train", "train": body, "resume": resume}
        return [e["event"] for e in trainer(call, batches, trainer.job)]

    def step(self, step, rows, beta=0.02, trainer=None) -> dict:
        trainer = trainer or self.trainer
        call = {"op": "train_step", "step": step, "kl_beta": beta}
        events = [e["event"] for e in trainer(call, self.batches(rows), trainer.job)]
        self.assertEqual([e["event"] for e in events], ["progress", "finished"])
        return events[-1]["checkpoint"]

    def on_policy(self, engine, rows: list, advantage) -> list:
        """Fills in log-probabilities under the current adapter, and advantages."""
        parsed = self.parsed(rows)
        for row, p, i in zip(rows, parsed, range(len(rows)), strict=True):
            full = np.zeros(len(row["tokens"]), dtype=np.float32)
            full[p.own] = engine.score([p])[0][0]
            row["logprobs"] = full.tolist()
            row["advantage"] = float(advantage(i))
            row["reward"] = 0.5
        return rows

    def mean_logp(self, engine, rows: list) -> np.ndarray:
        return np.array([engine.score([r])[0][0].sum() for r in rows])

    def weights(self, engine) -> dict[str, np.ndarray]:
        return {n: np.array(v) for n, v in engine.snapshot().items()}

    # ------------------------------------------------------------ losses

    def test_tr_loss_parity(self):
        """The shared fixture, whose values the Rust and NumPy versions reproduce too."""
        fixture = json.loads(FIXTURE.read_text())
        rows, reference = fixture["rows"], self.package.reference
        masks = [np.array(r["mask"]) for r in rows]

        def own(key: str) -> np.ndarray:
            return np.concatenate([np.array(r[key])[m] for r, m in zip(rows, masks, strict=True)])

        flat = [own(key) for key in ("logp", "old", "ref")]
        lengths = [int(m.sum()) for m in masks]
        advantage = np.repeat([r["advantage"] for r in rows], lengths)
        for case in fixture["cases"]:
            budget = fixture["token_budget"]
            budget = budget if case["normalization"] == "dr_grpo" else None
            scale = np.repeat(reference.scales(lengths, budget), lengths)
            given = (*flat, advantage, scale, fixture["clip"], case["beta"])
            for name, run, limit in [
                ("numpy", reference.grpo, 1e-12),
                ("engine", self.engine().grpo, 1e-5),
            ]:
                with self.subTest(name, **{k: case[k] for k in ("normalization", "beta")}):
                    loss, slope, kl = run(*given)
                    self.assertLess(abs(loss / case["loss"] - 1), limit)
                    self.assertLess(abs(kl.mean() / case["kl_mean"] - 1), max(limit, 1e-12))
                    np.testing.assert_allclose(slope, case["slope"], rtol=2e-5, atol=1e-9)

    def test_dpo_matches_the_reference(self):
        given = (
            np.array([-20.0, -31.5, -8.0]), np.array([-21.0, -30.0, -8.0]),
            np.array([-25.0, -29.0, -9.0]), np.array([-22.0, -29.5, -9.0]),
        )  # fmt: skip
        want = self.package.reference.dpo(*given, 0.1)
        have = self.engine().dpo(*given, 0.1)
        for a, b in zip(have, want, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6)

    def test_answers_of_any_length_get_the_same_push_under_dr_grpo(self):
        scales = self.package.reference.scales
        self.assertEqual(scales([10, 1000], 32).tolist(), [64.0, 64.0])
        self.assertEqual(scales([10, 1000], None).tolist(), [20.0, 2000.0])

    # ------------------------------------------------------------ gradients

    def test_the_gradient_matches_finite_differences(self):
        engine = self.open()
        # `lora_b` starts at zero, which hides half of the gradient. Move away from there.
        random = np.random.default_rng(3)
        start = engine.snapshot()
        noise = {n: random.normal(0, 0.05, v.shape) for n, v in start.items()}
        moved = {n: self.tensor(np.array(v) + noise[n]) for n, v in start.items()}
        engine.restore(moved)
        rows = self.parsed(self.rows(3))
        coefficients = [random.normal(0, 1, len(r.own)).astype(np.float32) for r in rows]
        engine.accumulate(rows, lambda logps: coefficients)
        gradient = self.gradients(engine)
        way = {n: random.normal(0, 1, g.shape) for n, g in gradient.items()}
        slope = sum(float((way[n] * g).sum()) for n, g in gradient.items())

        def value(h: float) -> float:
            engine.restore({n: self.tensor(np.array(v) + h * way[n]) for n, v in moved.items()})
            return sum(
                float((c.astype(np.float64) * p).sum())
                for c, p in zip(coefficients, engine.score(rows)[0], strict=True)
            )

        h = 2e-3
        numeric = (value(h) - value(-h)) / (2 * h)
        self.assertLess(abs(numeric - slope), 0.01 * max(1.0, abs(slope)))

    def test_batching_and_padding_do_not_change_the_result(self):
        engine = self.open()
        rows = self.parsed(self.rows(4))
        push = lambda logps: [np.ones(len(p), dtype=np.float32) for p in logps]  # noqa: E731
        together, entropy = engine.score(rows)
        engine.accumulate(rows, push)
        one = self.gradients(engine)
        engine.discard()
        alone, spread = [], 0.0
        for row in rows:
            logps, e = engine.score([row])
            alone.append(logps[0])
            spread += e
            engine.accumulate([row], push)
        many = self.gradients(engine)
        for a, b in zip(together, alone, strict=True):
            np.testing.assert_allclose(a, b, atol=2e-4)
        self.assertAlmostEqual(entropy, spread, delta=1e-2)
        self.assertLess(entropy / sum(len(r.own) for r in rows), math.log(VOCABULARY))
        for name in one:
            np.testing.assert_allclose(one[name], many[name], atol=3e-3)

    def test_tr_tool_mask(self):
        """TR-03: what a tool wrote is context. It is never a target."""
        rows = self.rows(1)
        parsed = self.parsed(rows)[0]
        self.assertEqual(parsed.own.tolist(), np.flatnonzero(rows[0]["loss_mask"]).tolist())
        rows[0]["loss_mask"][0] = True
        self.assertNotIn(0, self.parsed(rows)[0].own)
        engine = self.open()
        # The last token is a tool's. Changing it changes nothing that comes before.
        rows[0]["loss_mask"][-1] = False
        before = engine.score(self.parsed(rows))[0][0]
        rows[0]["tokens"][-1] = (rows[0]["tokens"][-1] + 1) % VOCABULARY
        np.testing.assert_array_equal(before, engine.score(self.parsed(rows))[0][0])

    # ------------------------------------------------------------ methods

    def test_rft_raises_the_likelihood_of_its_rows(self):
        rows = self.rows(8)
        body = request({"method": "rft"}, max_steps=6)
        events, resume = [], None
        for _ in range(3):  # as the core does: one request per pass
            events += self.train(body, rows, resume)
            resume = events[-1]["checkpoint"]
        losses = [e["metrics"]["loss"] for e in events if e["event"] == "progress"]
        self.assertEqual(len(losses), 6)
        self.assertLess(losses[-1], losses[0] - 0.1)
        self.assertEqual((resume["step"], resume["data_cursor"]), (6, 0))

    def test_dpo_separates_the_pair_and_scores_the_reference_once(self):
        rows = self.rows(12, chosen=lambda i: i % 2 == 0)
        body = request({"method": "dpo", "beta": 0.1}, learning_rate=3e-3, max_steps=3)
        engine = self.trainer.engine
        with mock.patch.object(engine, "score", wraps=engine.score) as score:
            events = self.train(body, rows)
        self.assertEqual(sum(len(c.args[0]) for c in score.call_args_list), 12)
        self.assertEqual(len([e for e in events if e["event"] == "progress"]), 3)
        parsed = self.parsed(rows)
        references = np.array([self.trainer.references[r.id].sum() for r in parsed])
        gains = self.mean_logp(engine, parsed) - references
        self.assertGreater((gains[::2] - gains[1::2]).mean(), 0.5)

    def test_dpo_stops_when_the_chosen_answers_become_unlikely(self):
        rows = self.rows(12, chosen=lambda i: i % 2 == 0)
        body = request({"method": "dpo", "beta": 0.1}, max_steps=3)
        reference = self.trainer._reference

        def easier(batch):
            reference(batch)
            for r in batch:  # as if the parent had liked them much better
                self.trainer.references[r.id] = self.trainer.references[r.id] * 0.5

        with mock.patch.object(self.trainer, "_reference", easier):
            events = self.train(body, rows)
        self.assertEqual([e["event"] for e in events], ["progress", "finished"])
        self.assertIsNone(events[0]["metrics"]["loss"])
        self.assertEqual(events[-1]["checkpoint"]["step"], 0)

    def test_grpo_follows_the_advantages(self):
        self.train(request(GRPO, learning_rate=3e-3))
        engine = self.trainer.engine
        rows = self.on_policy(engine, self.rows(8), lambda i: 1.0 if i % 2 else -1.0)
        parsed = self.parsed(rows)
        before = self.mean_logp(engine, parsed)
        first = self.step(0, rows)
        self.assertAlmostEqual(first["metrics"]["kl"], 0.0, places=5)
        self.assertEqual(first["metrics"]["kl_beta"], 0.02)
        self.assertGreater(first["metrics"]["token_entropy"], 0.1)
        second = self.step(1, self.on_policy(engine, rows, lambda i: 1.0 if i % 2 else -1.0))
        self.assertGreater(second["metrics"]["kl"], 0.0)
        gains = self.mean_logp(engine, parsed) - before
        self.assertGreater(gains[1::2].mean(), 0.0)
        self.assertLess(gains[::2].mean(), 0.0)

    def test_grpo_without_advantage_changes_nothing(self):
        self.train(request(GRPO))
        engine = self.trainer.engine
        before = self.weights(engine)
        self.step(0, self.on_policy(engine, self.rows(4), lambda i: 0.0), beta=0.0)
        for name, value in self.weights(engine).items():
            np.testing.assert_array_equal(value, before[name])

    def test_tr41_off_policy_trajectories_do_not_train(self):
        self.train(request(GRPO))
        engine = self.trainer.engine
        rows = self.on_policy(engine, self.rows(4), lambda i: 1.0)
        for row in rows:  # sampled by a policy that found them far less likely
            row["logprobs"] = [p - 1.0 if p else 0.0 for p in row["logprobs"]]
        before = self.weights(engine)
        checkpoint = self.step(0, rows, beta=0.0)
        for name, value in self.weights(engine).items():
            np.testing.assert_array_equal(value, before[name])
        # P2-L9: the count reaches the core, which writes it into the step's receipt.
        self.assertEqual(checkpoint["metrics"]["off_policy"], 4)

    def test_11d_a_step_whose_rows_are_all_dropped_leaves_adam_alone(self):
        """`11d`, Medium. After a real step Adam has momentum, which an update with a zero
        gradient still applies. A step whose rows are all off-policy updates nothing."""
        self.train(request(GRPO))
        engine = self.trainer.engine
        rows = self.on_policy(engine, self.rows(4), lambda i: 1.0 if i % 2 else -1.0)
        first = self.step(0, rows)
        before = self.weights(engine)
        stale = self.on_policy(engine, self.rows(4, 1), lambda i: 1.0)
        for row in stale:
            row["logprobs"] = [p - 1.0 if p else 0.0 for p in row["logprobs"]]
        second = self.step(first["step"], stale)
        for name, value in self.weights(engine).items():
            np.testing.assert_array_equal(value, before[name], err_msg=name)
        self.assertEqual(second["metrics"]["off_policy"], 4)
        # Moments and Adam's step count are those of the first step, and so is the job's step.
        self.assertEqual(second["optimizer_hash"], first["optimizer_hash"])
        self.assertEqual(second["step"], first["step"])
        # The next step with rows to train on follows from there.
        rows = self.on_policy(engine, self.rows(4, 2), lambda i: 1.0 if i % 2 else -1.0)
        self.assertEqual(self.step(second["step"], rows)["step"], first["step"] + 1)

    def test_p2_l12_a_huge_ratio_on_a_dropped_row_keeps_the_loss_finite(self):
        """`exp` of a log-ratio above 88.7 is `inf` in float32. That row is dropped before the
        loss, so `inf * 0 = NaN` never stops the step, and the other rows still train."""
        self.train(request(GRPO))
        engine = self.trainer.engine
        rows = self.on_policy(engine, self.rows(4), lambda i: 1.0 if i % 2 else -1.0)
        rows[0]["logprobs"] = [p - 100.0 if p else 0.0 for p in rows[0]["logprobs"]]
        before = self.weights(engine)
        checkpoint = self.step(0, rows)
        self.assertTrue(math.isfinite(checkpoint["metrics"]["loss"]))
        self.assertEqual(checkpoint["metrics"]["off_policy"], 1)
        changed = [not np.array_equal(v, before[n]) for n, v in self.weights(engine).items()]
        self.assertTrue(any(changed))

    def test_p2_l12_token_ids_outside_the_vocabulary_are_refused(self):
        self.train(request(GRPO))
        engine = self.trainer.engine
        self.assertEqual(engine.vocabulary, VOCABULARY)
        rows = self.on_policy(engine, self.rows(2), lambda i: 1.0)
        rows[1]["tokens"][3] = VOCABULARY
        whole = self.batches(rows)
        calls = [
            ({"op": "train_step", "step": 0, "kl_beta": 0.02}, whole),
            (
                {"op": "score_tokens", "adapter_version": 0},
                [b.select(["tokens", "loss_mask"]) for b in whole],
            ),
        ]
        for call, batches in calls:
            with self.subTest(call["op"]), self.assertRaises(self.protocol.WorkerError) as caught:
                list(self.trainer(call, batches, self.trainer.job))
            self.assertEqual(caught.exception.code, "trainer.token_range")
        rows[1]["tokens"][3] = VOCABULARY - 1
        self.step(0, rows)

    def test_score_tokens_answers_in_the_order_of_the_rows(self):
        import pyarrow as pa

        self.train(request(GRPO))
        rows = self.rows(5)
        whole = self.batches(rows)
        batches = [b.select(["tokens", "loss_mask"]) for b in whole]
        call = {"op": "score_tokens", "adapter_version": 0}
        (out,) = self.trainer(call, batches, self.trainer.job)
        self.assertIsInstance(out, pa.RecordBatch)
        for row, have in zip(self.parsed(rows), out.column(0).to_pylist(), strict=True):
            want = self.trainer.engine.score([row])[0][0]
            np.testing.assert_allclose(np.array(have)[row.own], want, atol=2e-4)
            self.assertEqual(len(have), len(row.tokens))

    # ------------------------------------------------------------ checkpoints

    def test_fr076_a_resumed_pass_equals_an_uninterrupted_one(self):
        rows = self.rows(12)
        body = request({"method": "rft"}, checkpoint_every_ms=0, max_steps=6)
        events = self.train(body, rows)
        straight = self.weights(self.trainer.engine)
        middle = next(e["checkpoint"] for e in events if e["event"] == "checkpoint")
        self.assertEqual((middle["step"], middle["data_cursor"]), (1, 4))
        other = self.fresh()
        again = self.train(body, rows, middle, other)
        for name, value in self.weights(other.engine).items():
            np.testing.assert_allclose(value, straight[name], atol=1e-7, err_msg=name)
        self.assertEqual(again[-1]["checkpoint"]["step"], events[-1]["checkpoint"]["step"])

    def test_checkpoints_carry_the_agreed_hashes_and_paths(self):
        self.train(request(GRPO))
        engine = self.trainer.engine
        names = []
        for step in range(5):
            rows = self.on_policy(engine, self.rows(4, step), lambda i: 1.0 - i % 2)
            names.append(self.step(step, rows))
        last = names[-1]
        adapter = last["adapter"]
        file = self.project / adapter["path"]
        self.assertEqual(adapter["path"].split("/")[:3], ["runs", "r", "checkpoints"])
        content = file.read_bytes()
        self.assertEqual(adapter["size_bytes"], len(content))
        self.assertEqual(
            adapter["adapter_hash"],
            self.protocol.hash_parts("localrsi.adapter.v1", [content]),
        )
        folder = self.run_dir / last["path"]
        self.assertTrue((folder / "adapter_config.json").is_file())
        kept = sorted(p.name for p in (self.run_dir / "checkpoints").iterdir())
        self.assertEqual(kept, [c["path"].split("/")[1] for c in names[-3:]])

    def test_p2_l11_the_base_weights_hash_is_of_the_loaded_files(self):
        """Computed from the folder the engine loads, not copied from the request."""
        base = self.project / "models" / "tiny"

        def wanted() -> str:
            parts = []
            for name in ("config.json", "model.safetensors"):
                parts += [name.encode(), (base / name).read_bytes()]
            return self.protocol.hash_parts("localrsi.base_weights.v1", parts)

        body = request({"method": "rft"})
        first = self.train(body, self.rows(4))[-1]["checkpoint"]["adapter"]
        self.assertEqual(first["base_weights_hash"], wanted())
        (base / "notes.txt").write_text("not read by any engine")
        config = json.loads((base / "config.json").read_text())
        (base / "config.json").write_text(json.dumps(config | {"localrsi_note": 1}))
        other = self.fresh()
        second = self.train(body, self.rows(4), trainer=other)[-1]["checkpoint"]["adapter"]
        self.assertEqual(second["base_weights_hash"], wanted())
        self.assertNotEqual(second["base_weights_hash"], first["base_weights_hash"])
        # TR-07: a job that names the earlier hash is another model now.
        with self.assertRaises(self.protocol.WorkerError) as caught:
            self.train(body | {"base_weights_hash": first["base_weights_hash"]}, self.rows(4))
        self.assertEqual(caught.exception.code, "trainer.base_weights")

    def test_11d_an_engine_reuses_a_base_only_under_its_digest(self):
        """`11d`, High: by digest, not by path. A read that fails verification leaves nothing to
        reuse."""
        engine = self.engine()
        base, lora = self.project / "models" / "tiny", request(GRPO)["lora"]
        reads = []

        def refuse():
            raise self.protocol.WorkerError("trainer.base_weights", "changed while copied")

        def copy(name: str):
            def verified() -> Path:
                reads.append(name)
                return base

            return verified

        with self.assertRaises(self.protocol.WorkerError):
            engine.load(lora, 1, "a", refuse)
        engine.load(lora, 1, "a", copy("a"))
        engine.load(lora, 1, "a", copy("reused"))
        engine.load(lora, 1, "b", copy("b"))
        self.assertEqual(reads, ["a", "b"])

    def test_11e_the_loader_reads_the_private_copy_and_not_the_base_folder(self):
        """`11e`, High (P5-C2a-fix3 #14). The loader read the base folder, which others can
        write, and the files were hashed again after the read: swapped for the read and back
        before the hash, other weights stayed in memory. The loader is now handed a private copy
        whose bytes were hashed as they were written, and no change to the folder reaches it."""
        module = self.package.engine
        real = getattr(module, self.loader)
        base = self.project / "models" / "tiny"
        original = {n: (base / n).read_bytes() for n in ("config.json", "model.safetensors")}
        (self.project / "elsewhere.json").write_bytes(original["config.json"])
        seen = []

        def load(folder, *rest):
            folder = Path(folder)
            seen.append((folder, {p.name: p.read_bytes() for p in folder.iterdir()}))
            # While the engine reads: other weights, a link in place of a file, a file more.
            (base / "model.safetensors").write_bytes(bytes(len(original["model.safetensors"])))
            (base / "config.json").unlink()
            (base / "config.json").symlink_to(self.project / "elsewhere.json")
            (base / "added.json").write_text("{}")
            return real(folder, *rest)

        with mock.patch.object(module, self.loader, load):
            engine = self.open({"method": "rft"})
        ((folder, files),) = seen
        self.assertFalse(folder.is_relative_to(self.project))
        self.assertEqual(folder.parent, self.trainer.snapshots.root)
        self.assertEqual(files, original)
        parts = [part for n, content in original.items() for part in (n.encode(), content)]
        verified = self.protocol.hash_parts("localrsi.base_weights.v1", parts)
        self.assertEqual((self.trainer.base_hash, folder.name), (verified, verified))
        # In memory are the verified weights: the scores of a new engine on the original files.
        rows = self.parsed(self.rows(2))
        loaded = engine.score(rows)[0]
        for name in ("config.json", "added.json"):
            (base / name).unlink()
        for name, content in original.items():
            (base / name).write_bytes(content)
        other = self.fresh()
        clean = self.open({"method": "rft"}, trainer=other).score(rows)[0]
        for a, b in zip(loaded, clean, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)

    def test_11d_a_base_rewritten_with_the_same_size_and_time_is_loaded_again(self):
        """`11d`, High. Before, the hash was cached by size and change time and the engine kept
        its weights by path, so both survived this rewrite: the checkpoint named the old hash
        and the old weights went on training."""
        from safetensors.numpy import load_file, save_file

        file = self.project / "models" / "tiny" / "model.safetensors"
        engine = self.open({"method": "rft"})
        first = self.trainer.base_hash
        rows = self.parsed(self.rows(2))
        before = engine.score(rows)[0]
        old = file.stat()
        tensors = load_file(file)
        tensors["model.norm.weight"] = tensors["model.norm.weight"] * 2
        save_file(tensors, file, {"format": "pt"})
        os.utime(file, ns=(old.st_atime_ns, old.st_mtime_ns))
        new = file.stat()
        self.assertEqual((new.st_size, new.st_mtime_ns), (old.st_size, old.st_mtime_ns))
        self.assertIs(self.open({"method": "rft"}), engine)
        self.assertNotEqual(self.trainer.base_hash, first)
        after = engine.score(rows)[0]
        self.assertFalse(all(np.allclose(a, b) for a, b in zip(before, after, strict=True)))

    def test_a_damaged_checkpoint_is_refused(self):
        body = request({"method": "rft"})
        checkpoint = self.train(body, self.rows(4))[-1]["checkpoint"]
        file = self.run_dir / checkpoint["path"] / "optimizer.safetensors"
        content = bytearray(file.read_bytes())
        content[-1] ^= 1
        file.write_bytes(content)
        for bad in (checkpoint, checkpoint | {"path": "../../models/tiny"}):
            with self.assertRaises(self.protocol.WorkerError) as caught:
                self.train(body, self.rows(4), bad, self.fresh())
            self.assertEqual(caught.exception.code, "trainer.checkpoint")

    def test_a_job_continues_from_a_parent_adapter(self):
        first = self.train(request({"method": "rft"}), self.rows(4))[-1]["checkpoint"]
        body = request(GRPO) | {"init_adapter": first["adapter"]}
        other = self.fresh()
        self.train(body, trainer=other)
        parent = self.weights(other.engine)
        for name, value in self.weights(self.trainer.engine).items():
            np.testing.assert_allclose(parent[name], value, atol=1e-3)
        body["init_adapter"] = first["adapter"] | {"adapter_hash": "11" * 32}
        with self.assertRaisesRegex(self.protocol.WorkerError, "checksum"):
            self.train(body, trainer=self.fresh())

    # ------------------------------------------------------------ limits

    def test_fr069_preflight_measures_one_step_and_keeps_nothing(self):
        call = {"op": "preflight", "train": request(GRPO)}
        (reply,) = self.trainer(call, [], self.trainer.job)
        report = reply["report"]
        self.assertEqual(report["limit_bytes"], 4 << 30)
        self.assertTrue(0 < report["peak_bytes"] < report["limit_bytes"])
        self.assertIsNone(report["suggested_batch_size"])
        self.assertFalse((self.run_dir / "checkpoints").exists())
        with self.assertRaisesRegex(self.protocol.WorkerError, "before its job"):
            self.step(0, self.rows(2))
        call["train"]["memory_limit_bytes"] = 1000
        for method in (GRPO, {"method": "rft"}, {"method": "dpo", "beta": 0.1}):
            call["train"]["method"] = method
            (reply,) = self.trainer(call, [], self.trainer.job)
            self.assertGreater(reply["report"]["peak_bytes"], 1000)
            self.assertEqual(reply["report"]["suggested_batch_size"], 1)

    def test_a_step_above_the_limit_is_out_of_memory(self):
        body = request({"method": "rft"}) | {"memory_limit_bytes": 1000}
        with self.assertRaises(self.protocol.WorkerError) as caught:
            self.train(body, self.rows(4))
        self.assertEqual(caught.exception.code, "trainer.out_of_memory")

    def test_tr52_pressure_pauses_after_a_checkpoint(self):
        reasons = iter(["swap grew", None, None])
        trainer = self.fresh(lambda: next(reasons))
        with mock.patch.object(trainer.job.stop, "wait", return_value=False):
            events = self.train(request({"method": "rft"}), self.rows(8), trainer=trainer)
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds, ["progress", "checkpoint", "throttled", "progress", "finished"])

    def test_cancel_stops_between_micro_batches(self):
        self.trainer.job.stop.set()
        with self.assertRaises(self.protocol.Cancelled):
            self.train(request({"method": "rft"}), self.rows(4))

    def test_steps_and_data_are_checked(self):
        self.train(request(GRPO))
        bad = self.protocol.WorkerError
        with self.assertRaisesRegex(bad, "follow"):
            self.step(3, self.rows(2))
        with self.assertRaisesRegex(bad, "advantages"):
            self.step(0, self.rows(2))
        batch = self.batches(self.rows(2))[0].rename_columns(list("abcdefghi"))
        with self.assertRaisesRegex(bad, "schema"):
            list(self.trainer({"op": "train_step", "step": 0, "kl_beta": 0.1}, [batch], None))
        with self.assertRaisesRegex(bad, "sequence length"):
            self.train(request({"method": "rft"}, max_sequence_tokens=4), self.rows(2))

    def test_learning_rate_warms_up_and_decays(self):
        rate = self.trainer_module.learning_rate
        steps = [rate(1.0, s, 100) for s in range(100)]
        self.assertAlmostEqual(steps[0], 0.2)
        self.assertAlmostEqual(max(steps), 1.0)
        self.assertEqual(steps.index(max(steps)), 4)
        self.assertTrue(all(a >= b for a, b in itertools.pairwise(steps[5:])))
        self.assertLess(steps[-1], 0.001)
