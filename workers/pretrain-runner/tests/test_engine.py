"""Training engine: schedules, sampler, gradients, real offline training, budgets (09 B.3.5, B.3.6)."""

from __future__ import annotations

import math
import threading
import time
import unittest
from unittest import mock

from _support import HAVE_NUMPY, backend, parts, small

from localrsi_pretrain_runner import engine as E
from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner import genome as G
from localrsi_pretrain_runner._util import FakeClock, SplitMix64

EVAL_DOCS = 300


class ScheduleTest(unittest.TestCase):
    def lr(self, schedule: dict, p: float) -> float:
        return E.learning_rate(small(optim={"lr": 0.01}, schedule=schedule), p)

    def test_warmup_then_cosine(self):
        s = {"name": "cosine", "warmup_frac": 0.1, "min_lr_ratio": 0.1}
        self.assertEqual(self.lr(s, 0.0), 0.0)
        self.assertAlmostEqual(self.lr(s, 0.05), 0.005)
        self.assertAlmostEqual(self.lr(s, 0.1), 0.01)
        self.assertAlmostEqual(self.lr(s, 0.55), 0.0055)
        self.assertAlmostEqual(self.lr(s, 1.0), 0.001)

    def test_wsd_is_stable_then_decays(self):
        s = {"name": "wsd", "warmup_frac": 0.0, "wsd_decay_frac": 0.2, "min_lr_ratio": 0.0}
        self.assertAlmostEqual(self.lr(s, 0.5), 0.01)
        self.assertAlmostEqual(self.lr(s, 0.79), 0.01)
        self.assertAlmostEqual(self.lr(s, 0.9), 0.005)
        self.assertAlmostEqual(self.lr(s, 1.0), 0.0)

    def test_linear_and_constant(self):
        self.assertAlmostEqual(self.lr({"name": "linear", "warmup_frac": 0, "min_lr_ratio": 0}, 0.25), 0.0075)
        self.assertAlmostEqual(self.lr({"name": "constant", "warmup_frac": 0}, 0.9), 0.01)


class SamplerTest(unittest.TestCase):
    def test_deterministic_and_curriculum_aware(self):
        fit = parts()["fit"]
        a = E.Sampler(fit, {"default": 1.0}, 32, 4, seed=1).batch()
        self.assertEqual(a, E.Sampler(fit, {"default": 1.0}, 32, 4, seed=1).batch())
        self.assertNotEqual(a, E.Sampler(fit, {"default": 1.0}, 32, 4, seed=2).batch())
        xs, ys = a
        self.assertEqual(xs[0][0], G.BOS)
        self.assertEqual(xs[0][1:], ys[0][:-1])
        records = E.Sampler(fit, {"records": 1.0}, 32, 64, seed=1).batch()[1]
        self.assertTrue(all(b"=" in bytes(y) or bytes(y).isdigit() for y in records))

    def test_rows_never_cross_a_document(self):
        # 11c High: two 32-byte Fit documents were concatenated into a 64-byte evaluation document.
        a, b = bytes(range(32)), bytes(range(100, 132))
        fit = [V.Document("a", a), V.Document("b", b)]
        for seq_len in (16, 32):
            sampler = E.Sampler(fit, {"default": 1.0}, seq_len, 64, seed=seq_len)
            for _ in range(20):
                for y in sampler.batch()[1]:
                    row = bytes(y)
                    self.assertTrue(row in a or row in b, row)
        # The evaluation document a + b is a training row of neither length.
        sampler = E.Sampler(fit, {"default": 1.0}, 32, 256, seed=1)
        self.assertTrue(all(bytes(y) in (a, b) for y in sampler.batch()[1]))
        short = E.Sampler([*fit, V.Document("c", b"tiny")], {"default": 1.0}, 32, 4, seed=1)
        self.assertEqual((short.short_documents, short.short_bytes), (1, 4))

    def test_an_unnamed_domain_falls_back_to_every_fit_document(self):
        # 11c Medium: root-level files have domain `default`, genomes name `prose` and `records`.
        docs = [V.Document(f"file-{i}.txt", parts()["fit"][i].data) for i in range(20)]
        sampler = E.Sampler(docs, {"prose": 2.0, "records": 1.0}, 32, 4, seed=1)
        self.assertTrue(sampler.fallback)
        self.assertEqual(sampler.skipped, ["prose", "records"])
        self.assertEqual(len(sampler.batch()[1]), 4)
        named = E.Sampler(parts()["fit"], {"prose": 1.0}, 32, 4, seed=1)
        self.assertFalse(named.fallback)
        with self.assertRaises(E.PreflightError):
            E.Sampler([V.Document("x", b"short")], {"default": 1.0}, 32, 4, seed=1)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class GradientTest(unittest.TestCase):
    def test_backward_matches_finite_differences(self):
        import numpy as np

        from localrsi_pretrain_runner.numpy_backend import NumpyTransformer

        configs = [
            {"activation": "gelu", "n_kv_head": 1, "qk_norm": True, "weight_tying": True},
            {"activation": "swiglu", "n_kv_head": 2, "qk_norm": False, "weight_tying": False},
            {"activation": "relu2", "n_kv_head": 4, "qk_norm": True, "weight_tying": False},
        ]
        for over in configs:
            g = G.validate(
                {"arch": {"n_layer": 2, "d_model": 16, "n_head": 4, "seq_len": 16, "mlp_ratio": 2.0, **over}}
            )
            model = NumpyTransformer(g, 1)
            rng = np.random.default_rng(0)
            x, y = rng.integers(0, 257, (2, 16)), rng.integers(0, 256, (2, 16))
            _, grads = model.loss_and_grads(x, y)
            worst = 0.0
            for name, w in model.params.items():
                for _ in range(2):
                    i = tuple(int(rng.integers(0, s)) for s in w.shape)
                    old = w[i]
                    w[i] = old + 1e-5
                    up, _ = model.loss_and_grads(x, y)
                    w[i] = old - 1e-5
                    down, _ = model.loss_and_grads(x, y)
                    w[i] = old
                    numeric, analytic = (up - down) / 2e-5, grads[name][i]
                    if abs(numeric) + abs(analytic) > 1e-8:
                        worst = max(worst, abs(numeric - analytic) / (abs(numeric) + abs(analytic)))
            self.assertLess(worst, 1e-3, over)

    def test_distribution_sums_to_one(self):
        from localrsi_pretrain_runner.numpy_backend import NumpyTransformer

        model = NumpyTransformer(small(), 3)
        windows = [b"the model" + bytes([b]) for b in range(256)]
        total = math.fsum(2.0 ** model.log2_probs([w])[-1] for w in windows)
        self.assertAlmostEqual(total, 1.0, places=9)


class TrainingTest(unittest.TestCase):
    def run_backend(self, name: str, steps: int, every: int, seed: int = 1):
        p = parts()
        budget = E.Budget(max_steps=steps, eval_every=every)
        return E.train(small(), p["fit"], budget, seed, name, eval_docs=p["inner_holdout"][:6])

    def check_learns(self, name: str, steps: int, every: int):
        t0 = time.perf_counter()
        result = self.run_backend(name, steps, every)
        elapsed = time.perf_counter() - t0
        curve = [b for _, b in result.eval_curve]
        print(f"\n{name}: {steps} steps in {elapsed:.3f} s, inner BPB {curve[0]:.3f} -> {curve[-1]:.3f}")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.steps, steps)
        self.assertTrue(
            all(b < a for a, b in zip(curve, curve[1:], strict=False)), curve
        )  # strictly decreasing
        first, last = result.first_losses, list(result.recent_losses)
        self.assertLess(sum(last) / 5, sum(first) / 5)
        again = self.run_backend(name, steps, every)
        self.assertEqual(again.loss_digest, result.loss_digest)  # bit-for-bit with one seed
        self.assertEqual(again.eval_curve, result.eval_curve)
        self.assertNotEqual(self.run_backend(name, steps, every, seed=2).loss_digest, result.loss_digest)
        return result

    @unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
    def test_numpy_transformer_learns_and_reproduces(self):
        result = self.check_learns("numpy", 60, 10)
        self.assertLess(result.eval_curve[-1][1], 4.5)
        self.assertEqual(result.memory_source, "tracemalloc")
        self.assertGreater(result.peak_memory_bytes, 0)

    def test_python_mlp_learns_and_reproduces(self):
        result = self.check_learns("python", 30, 10)
        self.assertIn("arch.n_head", result.ignored_fields)

    def test_python_distribution_sums_to_one(self):
        # 11c Medium: with all 256 bytes seen, the unused escape class kept 0.5% of the mass.
        from localrsi_pretrain_runner.python_backend import PythonMlp

        for alphabet in (b"a", b"abcdef", bytes(range(255)), bytes(range(256))):
            model = PythonMlp(small(), 3, alphabet)
            self.assertEqual(model.vout, len(alphabet) + (len(alphabet) < 256))
            for prefix in (b"", b"ab", bytes([alphabet[0]])):
                total = math.fsum(2.0 ** model.log2_probs([prefix + bytes([b])])[-1] for b in range(256))
                self.assertAlmostEqual(total, 1.0, places=12, msg=(len(alphabet), prefix))

    @unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
    def test_muon_and_every_schedule_train(self):
        p = parts()
        for over in ({"optim": {"name": "muon", "lr": 0.02}}, {"schedule": {"name": "wsd"}},
                     {"schedule": {"name": "linear"}}, {"schedule": {"name": "constant"}}):  # fmt: skip
            result = E.train(small(**over), p["fit"], E.Budget(max_steps=30), 1, "numpy")
            self.assertEqual(result.status, "ok", over)
            self.assertLess(sum(result.recent_losses), sum(result.first_losses), over)


class ScriptedClock:
    """Returns the given instants in order, then repeats the last one."""

    def __init__(self, *instants: float) -> None:
        self.instants = list(instants)

    def now(self) -> float:
        return self.instants.pop(0) if len(self.instants) > 1 else self.instants[0]


class BudgetTest(unittest.TestCase):
    def test_time_mode_never_starts_a_step_it_cannot_finish(self):
        # Every clock read advances 0.1 s, so each step measures 0.1 s.
        clock = FakeClock(tick=0.1)
        budget = E.Budget(wall_seconds=3.0, schedule_steps=20)
        result = E.train(small(), parts()["fit"], budget, 1, backend(), clock)
        self.assertEqual(result.status, "ok")
        self.assertLessEqual(result.wall_seconds, 3.0 + 1e-9)
        self.assertGreater(result.steps, 5)
        self.assertEqual(len(result.step_seconds), result.steps)
        self.assertEqual(result.tokens_seen, result.steps * result.tokens_per_step)
        # P5-C2a-fix4 #11: every step trains on exactly the tokens of a full batch.
        self.assertEqual(result.tokens_per_step, result.step_tokens)
        self.assertGreater(result.step_tokens, 0)

    def test_step_ceiling_stops_the_run(self):
        clock = FakeClock(tick=2.0)
        budget = E.Budget(max_steps=10, step_seconds_ceiling=1.0)
        result = E.train(small(), parts()["fit"], budget, 1, backend(), clock)
        self.assertEqual((result.status, result.steps), ("step_time", 1))

    def test_memory_ceiling(self):
        tiny = E.Budget(max_steps=5, memory_bytes_ceiling=1024)
        self.assertEqual(E.train(small(), parts()["fit"], tiny, 1, backend()).status, "preflight")
        big = G.validate({"arch": {"n_layer": 48, "d_model": 4096, "n_head": 32, "seq_len": 8192}})
        # The pure-Python proxy caps its own width, so even this genome fits there.
        self.assertTrue(E.preflight(big, E.Budget(max_steps=1), "python")["ok"])
        if HAVE_NUMPY:
            self.assertFalse(E.preflight(big, E.Budget(max_steps=1), "numpy")["ok"])

    def test_cancel_stops_at_the_next_step(self):
        cancel = threading.Event()
        cancel.set()
        result = E.train(small(), parts()["fit"], E.Budget(max_steps=1000), 1, backend(), cancel=cancel)
        self.assertEqual((result.status, result.steps), ("cancelled", 0))

    def test_budget_needs_a_limit(self):
        with self.assertRaises(ValueError):
            E.Budget()
        with self.assertRaises(ValueError):
            E.Budget(wall_seconds=math.inf, schedule_steps=10)
        with self.assertRaises(ValueError):
            E.Budget(wall_seconds=10.0)  # a time budget must name its schedule horizon
        with self.assertRaises(ValueError):
            E.Budget(max_steps=E.MAX_STEPS + 1)

    def test_pinned_steps_replay_a_time_based_run_bit_for_bit(self):
        # 11c Medium: a fake-clock run and its nine-step replay had different second losses.
        fit = parts()["fit"]
        g = small(schedule={"name": "cosine", "warmup_frac": 0.2})
        timed = E.train(
            g, fit, E.Budget(wall_seconds=1.0, schedule_steps=12), 1, backend(), FakeClock(tick=0.03)
        )
        self.assertEqual(timed.status, "ok")
        self.assertGreater(timed.steps, 3)
        replay = E.train(g, fit, E.Budget(max_steps=timed.steps, schedule_steps=12), 1, backend())
        self.assertEqual((replay.steps, replay.loss_digest), (timed.steps, timed.loss_digest))
        other = E.train(g, fit, E.Budget(max_steps=timed.steps), 1, backend())  # another horizon
        self.assertNotEqual(other.loss_digest, timed.loss_digest)

    def test_a_step_that_ends_after_the_wall_ceiling_is_not_ok(self):
        # 11e, High: max_steps = 1, a 1 s ceiling and one step of 2 s (within its 2 s step ceiling)
        # returned `ok`, so the run could be accepted and certified. The ceiling is checked after
        # the step too. Clock reads: start, loop, before the step, after it, then the stop.
        budget = E.Budget(max_steps=1, wall_ceiling_seconds=1.0, step_seconds_ceiling=2.0)
        result = E.train(small(), parts()["fit"], budget, 1, backend(), ScriptedClock(0, 0, 0, 2.0))
        self.assertEqual((result.status, result.steps), ("wall_clock", 1))
        self.assertEqual(result.wall_seconds, 2.0)
        policy = V.Policy(wall_seconds=1.0, step_seconds_ceiling=2.0, memory_bytes_ceiling=2**31)
        evaluation = E.evaluate(result.model, parts()["inner_holdout"], 32)
        verdict = V.assess(result.facts(), evaluation, policy, None)
        self.assertEqual(verdict.verdict, "failed")
        self.assertIn("wall_clock", verdict.failures)
        self.assertIsNone(verdict.as_dict()["bpb"])

    def test_memory_is_counted_from_before_the_model_is_built(self):
        # 11d, High: accounting started after construction, so a model that allocated 96 MiB while
        # it was built ran under an 80 MiB ceiling. Construction counts now, and no step runs.
        real = E.build
        held: list[bytearray] = []

        def heavy(*args, **kwargs):
            held.append(bytearray(96 * 1024 * 1024))
            return real(*args, **kwargs)

        budget = E.Budget(max_steps=5, memory_bytes_ceiling=80 * 1024 * 1024)
        with mock.patch.object(E, "build", heavy):
            result = E.train(small(), parts()["fit"], budget, 1, "python")
        held.clear()
        self.assertEqual((result.status, result.steps), ("oom", 0))
        self.assertGreaterEqual(result.peak_memory_bytes, 96 * 1024 * 1024)

    def test_the_wall_ceiling_stops_a_step_run_at_once(self):
        # 11c High: a three-step run with a one-second ceiling ran five seconds before rejection.
        clock = FakeClock(tick=0.5)  # every clock read advances 0.5 s, a step about 1.5 s
        budget = E.Budget(max_steps=3, wall_ceiling_seconds=1.0, step_seconds_ceiling=100.0)
        result = E.train(small(), parts()["fit"], budget, 1, backend(), clock)
        self.assertEqual(result.status, "wall_clock")
        self.assertLess(result.steps, 3)
        self.assertLessEqual(result.wall_seconds, 2.5)  # at most one step past the ceiling
        long = E.Budget(max_steps=3, wall_ceiling_seconds=1000.0, step_seconds_ceiling=100.0)
        self.assertEqual(E.train(small(), parts()["fit"], long, 1, backend(), FakeClock(0.5)).status, "ok")

    def test_a_non_finite_gradient_stops_the_run(self):
        from localrsi_pretrain_runner.python_backend import PythonMlp

        original = PythonMlp.step
        calls = {"n": 0}

        def poisoned(self, xs, ys, lr):
            calls["n"] += 1
            loss, norm = original(self, xs, ys, lr)
            return (loss, math.nan) if calls["n"] == 3 else (loss, norm)

        PythonMlp.step = poisoned
        try:
            result = E.train(small(), parts()["fit"], E.Budget(max_steps=10), 1, "python")
        finally:
            PythonMlp.step = original
        self.assertEqual((result.status, result.steps, result.non_finite_grads), ("non_finite_grad", 3, 1))
        self.assertIn(
            "non_finite_grad", V.assess(result.facts(), None, V.Policy(math.inf, 10.0, 2**31), 8.0).failures
        )

    def test_training_summaries_are_bounded(self):
        # 11c Medium: histories grew with every step. 100,000 losses keep a bounded summary.
        result = E.TrainResult(status="ok", backend="python")
        rng = SplitMix64(1)
        losses = [5.0 - rng.random() for _ in range(100_000)]
        for loss in losses:
            result.record_loss(loss)
            result.record_grad(1.0)
        self.assertLessEqual(len(result.loss_curve), 2 * E.CURVE_POINTS)
        self.assertEqual(result.loss_curve[0], (0, losses[0]))
        self.assertEqual(result.first_losses, losses[:5])
        self.assertEqual(list(result.recent_losses), losses[-5:])
        import hashlib
        import struct

        self.assertEqual(
            result.loss_digest, hashlib.sha256(b"".join(struct.pack("<d", v) for v in losses)).hexdigest()
        )
        for step in range(1, 1000):
            result.record_eval(step, 1.0)
        self.assertLessEqual(len(result.eval_curve), 2 * E.CURVE_POINTS)


class EvalWindowTest(unittest.TestCase):
    def test_the_gate_fixes_the_window_not_the_genome(self):
        # 11c Medium: changing seq_len from 32 to 64 changed how the evaluation reset its context.
        class Recorder:
            def __init__(self):
                self.lengths = []

            def log2_probs(self, windows):
                self.lengths += [len(w) for w in windows]
                return [-8.0] * sum(len(w) for w in windows)

        docs = parts()["inner_holdout"]
        for window in (32, 64):
            model = Recorder()
            result = E.evaluate(model, docs, window)
            self.assertTrue(result.valid)
            self.assertEqual(max(model.lengths), window)
            self.assertEqual(sum(model.lengths), sum(len(d.data) for d in docs))

    def test_a_backend_that_skips_bytes_fails_coverage(self):
        class Short:
            def log2_probs(self, windows):
                return [-8.0] * (sum(len(w) for w in windows) - 1)

        self.assertIn("coverage", E.evaluate(Short(), parts()["inner_holdout"], 32).problems)

    def test_a_misaligned_answer_is_refused_even_when_another_balances_it(self):
        # 11d, Medium: one call with a score too many and the next with one too few summed to the
        # right count and passed coverage. Each call must answer exactly its own bytes.
        class Shifted:
            calls = 0

            def log2_probs(self, windows):
                Shifted.calls += 1
                extra = 1 if Shifted.calls == 1 else -1 if Shifted.calls == 2 else 0
                return [-8.0] * (sum(len(w) for w in windows) + extra)

        docs = [V.Document(f"d{i:03d}", bytes(range(32)) * 2) for i in range(EVAL_DOCS)]
        result = E.evaluate(Shifted(), docs, 32)
        self.assertIn("alignment", result.problems)
        self.assertFalse(result.valid)

    def test_evaluation_streams_a_bounded_chunk_at_a_time(self):
        # 11d, High: every window and every score of the corpus was materialized before summing.
        # The backend now sees at most EVAL_CHUNK windows per call, and the exact running sum equals
        # math.fsum over all scores, so streaming never changes the BPB.
        seen: list[int] = []
        scores: list[float] = []

        class Recording:
            def log2_probs(self, windows):
                seen.append(len(windows))
                out = [-(1.0 + (b % 7) / 3.0) for w in windows for b in w]
                scores.extend(out)
                return out

        docs = [
            V.Document(f"d{i:03d}", bytes((i * 31 + j) % 256 for j in range(100))) for i in range(EVAL_DOCS)
        ]
        result, clusters = E.score_clusters(Recording(), docs, 32)
        windows = EVAL_DOCS * 4  # 100 bytes in windows of 32: 32 + 32 + 32 + 4
        self.assertEqual(sum(seen), windows)
        self.assertLessEqual(max(seen), E.EVAL_CHUNK)
        self.assertEqual(len(seen), -(-windows // E.EVAL_CHUNK))
        self.assertTrue(result.valid)
        self.assertEqual(result.bpb, -math.fsum(scores) / (EVAL_DOCS * 100))
        self.assertEqual(result.scored_bytes, EVAL_DOCS * 100)
        self.assertAlmostEqual(math.fsum(clusters.bits), -math.fsum(scores), delta=1e-9)
        exact = V.ExactSum()
        for value in scores:
            exact.add(value)
        self.assertEqual(exact.value(), math.fsum(scores))


class BackendRegistryTest(unittest.TestCase):
    def test_optional_backends_fail_cleanly(self):
        have = E.available()
        self.assertTrue(have["python"])
        for name in ("mlx", "torch"):
            if not have[name]:
                with self.assertRaises(E.PreflightError) as ctx:
                    E.resolve(name)
                self.assertEqual(ctx.exception.code, "backend_unavailable")
        self.assertIn(E.resolve("auto"), ("mlx", "numpy", "python"))
        with self.assertRaises(E.PreflightError):
            E.resolve("tpu")

    @unittest.skipUnless(E.available()["mlx"], "mlx not installed")
    def test_mlx_backend_trains(self):  # pragma: no cover - needs Apple Silicon with mlx
        p = parts()
        result = E.train(small(), p["fit"], E.Budget(max_steps=30), 1, "mlx")
        self.assertEqual(result.status, "ok")
        self.assertLess(sum(result.recent_losses), sum(result.first_losses))
        self.assertEqual(result.memory_source, "mlx")
        self.assertTrue(E.evaluate(result.model, p["inner_holdout"], 32).valid)

    @unittest.skipUnless(E.available()["torch"], "torch not installed")
    def test_torch_backend_trains(self):  # pragma: no cover - needs torch
        p = parts()
        result = E.train(small(), p["fit"], E.Budget(max_steps=30), 1, "torch")
        self.assertEqual(result.status, "ok")
        self.assertLess(sum(result.recent_losses), sum(result.first_losses))
        self.assertTrue(E.evaluate(result.model, p["inner_holdout"], 32).valid)


if __name__ == "__main__":
    unittest.main()
