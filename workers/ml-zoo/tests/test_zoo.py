from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

if not importlib.util.find_spec("pyarrow"):
    raise unittest.SkipTest("needs pyarrow")

import pyarrow as pa

from localrsi_ml_zoo import container, models, protocol, series, table, zoo

from .core import Core

DAY = 86_400_000.0
SCHEMA = [
    ("point", pa.float64()),
    ("lower", pa.float64()),
    ("upper", pa.float64()),
    ("label", pa.string()),
    ("score", pa.float64()),
]
LIGHTGBM = importlib.util.find_spec("lightgbm") is not None


def tabpfn_ready() -> bool:
    """Only with weights on the disk: a test does not download."""
    if not importlib.util.find_spec("tabpfn"):
        return False
    from tabpfn.model_loading import get_cache_dir

    return len(list(get_cache_dir().glob("tabpfn-v2-[cr]*.ckpt"))) >= 2


def batch(columns: dict, **about) -> pa.RecordBatch:
    out = pa.record_batch(
        {
            n: pa.array(v, pa.string() if isinstance(v[0], str) else pa.float64())
            for n, v in columns.items()
        }
    )
    return out.replace_schema_metadata({f"localrsi.{k}": v for k, v in about.items()})


def people(rows: int, seed: int = 0) -> tuple[dict, np.ndarray, np.ndarray]:
    """Features with gaps, a ring-shaped class boundary, and a number to predict."""
    random = np.random.default_rng(seed)
    x, y = random.uniform(-1, 1, (2, rows))
    plan = random.choice(["free", "pro", "team"], rows)
    ring = x**2 + y**2 < 0.4 + 0.3 * (plan == "team")
    number = 10 * np.abs(x) + 5 * (plan == "pro") + random.normal(0, 0.2, rows)
    hole = random.random(rows) < 0.05
    columns = {
        "x": [None if h else float(v) for h, v in zip(hole, x, strict=True)],
        "y": y.tolist(),
        "plan": plan.tolist(),
    }
    return columns, ring, number


def shops(days: range) -> tuple[dict, np.ndarray]:
    """Two shops with a week pattern, different levels and a promotion that adds 20."""
    columns: dict = {"day": [], "shop": [], "promotion": []}
    target = []
    for shop, level in (("a", 100.0), ("b", 300.0)):
        for d in days:
            promotion = float((d * 7 + len(shop)) % 11 == 0)
            columns["day"].append(1_700_000_000_000.0 + d * DAY)
            columns["shop"].append(shop)
            columns["promotion"].append(promotion)
            target.append(level + 10 * (d % 7) + 20 * promotion)
    return columns, np.array(target)


FORECAST = {"time": "day", "groups": '["shop"]'}


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        self.zoo = self.fresh()

    def fresh(self) -> zoo.Zoo:
        """As in a new process."""
        self.job = protocol.Job(1, 64 << 30, self.run_dir)
        return zoo.Zoo(self.job)

    def fit(self, model, task, data, seed=3) -> dict:
        request = {"op": "fit_tabular", "task": task, "metric": "mae", "model": model, "seed": seed}
        (reply,) = self.zoo(request, [data], self.job)
        self.assertEqual(reply["type"], "fitted")
        return reply

    def predict(self, reply, data, handler=None) -> pa.RecordBatch:
        request = {"op": "predict_tabular", "artifact": reply["artifact"]}
        (out,) = (handler or self.zoo)(request, [data], self.job)
        self.assertEqual([(f.name, f.type) for f in out.schema], SCHEMA)
        self.assertEqual(out.num_rows, data.num_rows)
        return out

    def refused(self, code: str):
        test = self

        class Refused:
            def __enter__(self):
                return self

            def __exit__(self, kind, error, trace):
                test.assertIsInstance(error, protocol.WorkerError)
                test.assertEqual(error.code, code)
                return True

        return Refused()


class Learning(Case):
    """The same three problems for every learner."""

    def classify(self, model, least):
        columns, ring, _ = people(600)
        names = np.where(ring, "in", "out")
        data = batch(columns | {"label": names.tolist()}, positive_class="in")
        reply = self.fit(model, "binary", data)
        test, truth, _ = people(400, 1)
        out = self.predict(reply, batch(test))
        score = np.array(out["score"])
        # The score is about the positive class, whatever the label says.
        self.assertGreater(score[truth].mean(), score[~truth].mean())
        label = np.array(out["label"].to_pylist())
        np.testing.assert_array_equal(label == "in", score > 0.5)
        self.assertGreater((label == np.where(truth, "in", "out")).mean(), least)
        self.assertEqual(out["point"].null_count, 400)
        return reply, test, out

    def regress(self, model, most):
        columns, _, number = people(600)
        reply = self.fit(model, "regression", batch(columns | {"label": number.tolist()}))
        test, _, truth = people(400, 1)
        out = self.predict(reply, batch(test))
        self.assertLess(np.abs(np.array(out["point"]) - truth).mean(), most)
        self.assertEqual(out["label"].null_count, 400)
        return reply, test, out

    def many(self, model, least):
        columns, _, number = people(600)
        names = np.array(["low", "mid", "high"])
        kind = names[np.digitize(number, [4, 9])]
        reply = self.fit(model, "multiclass", batch(columns | {"label": kind.tolist()}))
        test, _, number = people(400, 1)
        out = self.predict(reply, batch(test))
        hits = np.array(out["label"].to_pylist()) == names[np.digitize(number, [4, 9])]
        self.assertGreater(hits.mean(), least)
        # The score is the probability of the class it names.
        score = np.array(out["score"])
        self.assertGreaterEqual(score.min(), 1 / 3)

    def forecast(self, model, most):
        columns, target = shops(range(150))
        data = batch(columns | {"label": target.tolist()}, **FORECAST)
        reply = self.fit(model, "forecasting", data)
        later, truth = shops(range(160, 200))
        out = self.predict(reply, batch(later))
        self.assertLess(np.abs(np.array(out["point"]) - truth).mean(), most)
        return reply, later, out

    def survives_a_restart(self, reply, data, out, exact=True):
        """FR-068, SP-12: the file is the model."""
        again = self.predict(reply, batch(data), self.fresh())
        for name in ("point", "score"):
            a, b = (np.array(o[name].fill_null(0)) for o in (out, again))
            np.testing.assert_allclose(a, b, atol=0 if exact else 1e-3)
        self.assertEqual(out["label"], again["label"])

    @unittest.skipUnless(LIGHTGBM, "needs lightgbm")
    def test_fr067_lightgbm(self):
        made = self.classify("light_gbm", 0.88)
        self.survives_a_restart(*made)
        self.survives_a_restart(*self.regress("light_gbm", 0.8))
        self.many("light_gbm", 0.85)
        self.survives_a_restart(*self.forecast("light_gbm", 4.0))
        # The same rows and seed give the same model.
        self.assertEqual(self.classify("light_gbm", 0.88)[0], made[0])

    @unittest.skipUnless(tabpfn_ready(), "needs tabpfn with the v2 weights")
    def test_fr067_tabpfn_v2(self):
        self.survives_a_restart(*self.classify("tab_pfn_v2", 0.92), exact=False)
        self.survives_a_restart(*self.regress("tab_pfn_v2", 0.5), exact=False)
        self.many("tab_pfn_v2", 0.9)

    @unittest.skipUnless(tabpfn_ready(), "needs tabpfn with the v2 weights")
    def test_d10_only_the_v2_weights_are_used(self):
        columns, ring, _ = people(60)
        names = np.where(ring, "in", "out").tolist()
        reply = self.fit("tab_pfn_v2", "binary", batch(columns | {"label": names}))
        model = self.zoo.models[reply["artifact"]].learner.model
        self.assertIn("tabpfn-v2-classifier", str(model.model_path))

    def test_ridge(self):
        self.survives_a_restart(*self.regress("ridge", 2.7))
        self.many("ridge", 0.45)
        self.survives_a_restart(*self.forecast("ridge", 3.0))
        columns, _, _ = people(500)
        straight = 3 * np.array(columns["y"]) + 2 * (np.array(columns["plan"]) == "pro")
        reply = self.fit("ridge", "regression", batch(columns | {"label": straight.tolist()}))
        out = self.predict(reply, batch(columns))
        np.testing.assert_allclose(np.array(out["point"]), straight, atol=0.01)

    def test_naive(self):
        columns, ring, number = people(100)
        reply = self.fit("naive", "regression", batch(columns | {"label": number.tolist()}))
        out = self.predict(reply, batch(columns))
        self.assertEqual(set(out["point"].to_pylist()), {float(np.median(number))})
        names = np.where(ring, "in", "out").tolist()
        reply = self.fit("naive", "binary", batch(columns | {"label": names}, positive_class="in"))
        out = self.predict(reply, batch(columns))
        self.assertAlmostEqual(out["score"][0].as_py(), ring.mean())
        # A promotion now and then: the rest of the week pattern is exact.
        self.survives_a_restart(*self.forecast("naive", 8.0))


class Rules(Case):
    def test_missing_libraries_have_a_stable_code(self):
        columns, ring, _ = people(50)
        data = batch(columns | {"label": np.where(ring, "in", "out").tolist()})
        hidden = {"tabpfn": None, "lightgbm": None, "timesfm": None}
        with mock.patch.dict(sys.modules, hidden):
            for model in ("tab_pfn_v2", "light_gbm"):
                with self.refused("zoo.missing_library"):
                    self.fit(model, "binary", data)
            days, target = shops(range(30))
            with self.refused("zoo.missing_library"):
                data = batch(days | {"label": target.tolist()}, **FORECAST)
                self.fit("times_fm", "forecasting", data)

    def test_what_the_worker_cannot_do_is_refused(self):
        columns, ring, number = people(50)
        data = batch(columns | {"label": number.tolist()})
        for model, task, code in [
            ("naive", "extraction", "zoo.unsupported"),
            ("times_fm", "regression", "zoo.unsupported"),
            ("tab_pfn_v3", "regression", "zoo.unsupported"),
            ("naive", "binary", "zoo.data"),
            ("naive", "forecasting", "zoo.schema"),
        ]:
            with self.refused(code):
                self.fit(model, task, data)
        with self.refused("zoo.schema"):
            self.fit("naive", "regression", batch(columns))
        with self.refused("zoo.schema"):
            text = batch(columns | {"label": np.where(ring, "in", "out").tolist()})
            self.fit("naive", "regression", text)
        with self.refused("worker.unsupported"):
            list(self.zoo({"op": "train"}, [], self.job))
        with self.refused("zoo.unsupported"):
            models.TabPfn.fit(np.zeros((10_001, 2)), np.zeros(10_001), 2, [], 0, None)

    def test_new_levels_and_nulls_are_missing_values(self):
        data = batch({"plan": ["b", "a", "b", None], "n": [1.0, None, float("inf"), 2]})
        data = table.read([data])
        encoder = table.Encoder.fit(data, ["plan", "n"])
        self.assertEqual((encoder.levels, encoder.categorical()), ({"plan": ["b", "a"]}, [0]))
        other = table.read([batch({"n": [5.0, 6.0], "plan": ["c", "a"]})])
        x = encoder.transform(other)
        np.testing.assert_array_equal(x, [[np.nan, 5], [1, 6]])
        with self.refused("zoo.schema"):
            encoder.transform(table.read([batch({"n": [1.0], "plan": [1.0]})]))
        with self.refused("zoo.schema"):
            encoder.transform(table.read([batch({"n": [1.0]})]))

    def test_the_positive_class_defaults_to_the_rarer_one(self):
        label = ["yes"] * 20 + ["no"] * 30
        data = {"x": [float(i) for i in range(50)], "label": label}
        reply = self.fit("ridge", "binary", batch(data))
        out = self.predict(reply, batch({"x": [0.0, 49.0]}))
        self.assertGreater(out["score"][0].as_py(), 0.5)
        self.assertEqual(out["label"].to_pylist(), ["yes", "no"])
        reply = self.fit("ridge", "binary", batch(data, positive_class="no"))
        out = self.predict(reply, batch({"x": [0.0, 49.0]}))
        self.assertLess(out["score"][0].as_py(), 0.5)

    def test_files_are_checked_and_private(self):
        columns, _, number = people(50)
        reply = self.fit("ridge", "regression", batch(columns | {"label": number.tolist()}))
        file = self.run_dir / reply["path"]
        content = file.read_bytes()
        name = protocol.hash_parts("localrsi.tabular_artifact.v1", [content])
        self.assertEqual(reply["artifact"], name)
        self.assertEqual(stat.S_IMODE(os.stat(file).st_mode), 0o600)
        self.assertEqual([p.name for p in file.parent.iterdir()], [file.name])
        file.write_bytes(content[:-1] + b"\x00")
        for artifact in (name, "00" * 32, "../secret"):
            with self.refused("zoo.artifact"):
                self.predict({"artifact": artifact}, batch(columns), self.fresh())

    def test_the_container_round_trips_and_rejects_damage(self):
        arrays = {"b": np.arange(6.0).reshape(2, 3), "a": np.array([1, 2], dtype=np.int64)}
        content = container.pack({"k": [1, "é"]}, arrays)
        header, back = container.unpack(content)
        self.assertEqual(header, {"k": [1, "é"]})
        for name, value in arrays.items():
            np.testing.assert_array_equal(back[name], value)
        for bad in (content[:-1], content + b"x", b"x" + content[1:], content[:20], b""):
            with self.refused("zoo.artifact"):
                container.unpack(bad)
        with self.assertRaises(TypeError):
            container.pack({}, {"o": np.array([None])})

    def test_cancel_stops_a_fit(self):
        self.job.stop.set()
        columns, _, number = people(50)
        with self.refused("worker.cancelled"):
            self.fit("ridge", "regression", batch(columns | {"label": number.tolist()}))

    @unittest.skipUnless(LIGHTGBM, "needs lightgbm")
    def test_the_lightgbm_process_stops_on_cancel_and_comes_back(self):
        columns, _, number = people(3000)
        data = batch(columns | {"label": number.tolist()})
        calls = []

        def check():
            calls.append(models.LightGbm.child.resident())
            if len(calls) == 6:
                raise protocol.Cancelled

        with mock.patch.object(self.job, "check", check), self.refused("worker.cancelled"):
            self.fit("light_gbm", "regression", data)
        self.assertGreater(max(calls), 1 << 20)
        self.assertIsNone(models.LightGbm.child.process)
        self.fit("light_gbm", "regression", data)
        models.LightGbm.child.process.kill()
        models.LightGbm.child.process.wait()
        self.fit("light_gbm", "regression", data)

    def test_a_few_models_stay_in_memory(self):
        columns, _, number = people(50)
        replies = [
            self.fit("naive", "regression", batch(columns | {"label": (number + i).tolist()}))
            for i in range(6)
        ]
        self.assertEqual(len(self.zoo.models), zoo.KEEP)
        self.predict(replies[0], batch(columns))


class Time(Case):
    def read(self, days: range) -> tuple[table.Table, np.ndarray]:
        columns, target = shops(days)
        return table.read([batch(columns, **FORECAST)]), target

    def test_the_season_and_step_are_found(self):
        data, target = self.read(range(100))
        history = series.Series.fit(data, target)
        self.assertEqual((history.season, history.clock.step), (7, DAY))
        self.assertEqual(history.values.shape, (3, 100))
        np.testing.assert_allclose(history.values[2], history.values[:2].mean(0))

    def test_months_are_counted_not_measured(self):
        months = np.arange("2015-01", "2025-01", dtype="datetime64[M]")
        times = months.astype("datetime64[ms]").astype(np.float64)
        clock = series.Clock.fit(times, np.zeros(len(times)))
        self.assertEqual((clock.months, clock.seasons()), (1, [12]))
        np.testing.assert_array_equal(clock.steps(times), np.arange(120))
        quarters = series.Clock.fit(times[::3], np.zeros(40))
        self.assertEqual((quarters.months, quarters.seasons()), (3, [4]))

    def test_no_feature_sees_past_its_origin(self):
        data, target = self.read(range(100))
        history = series.Series.fit(data, target)
        later = data.take(np.flatnonzero(history.place(data)[1] >= 60))
        before = history.features(later, 60)
        history.values[:, 60:] = 1e9
        after = history.features(later, 60)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        # And a training row is only ever predicted from an origin before it.
        rows, made, _ = history.simulate(data)
        self.assertGreaterEqual(made[:, series.NAMES.index("steps_ahead")].min(), 0)
        self.assertEqual(len(made), len(rows))

    def test_calendar(self):
        when = np.array(["2024-02-29T18:30"], dtype="datetime64[ms]").astype(np.float64)
        self.assertEqual([float(c[0]) for c in series.calendar(when)], [18.5, 3, 29, 2])

    def test_an_unknown_group_gets_the_mean_of_the_others(self):
        columns, target = shops(range(100))
        data = batch(columns | {"label": target.tolist()}, **FORECAST)
        reply = self.fit("naive", "forecasting", data)
        day = 1_700_000_000_000.0 + 105 * DAY
        out = self.predict(reply, batch({"day": [day], "shop": ["new"], "promotion": [0.0]}))
        self.assertAlmostEqual(out["point"][0].as_py(), 200 + 10 * (105 % 7), delta=12)

    def test_times_fm_reads_the_history(self):
        calls = []

        class Model:
            @classmethod
            def from_pretrained(cls, repository, revision):
                calls.append((repository, revision))
                return cls()

            def compile(self, config):
                self.config = config

            def forecast(self, horizon, inputs):
                calls.append((horizon, [len(i) for i in inputs]))
                return np.array([i[-7:].repeat(1).tolist() * 200 for i in inputs]), None

        fake = types.SimpleNamespace(
            TimesFM_2p5_200M_torch=Model, ForecastConfig=lambda **k: types.SimpleNamespace(**k)
        )
        columns, target = shops(range(98))
        data = batch(columns | {"label": target.tolist()}, **FORECAST)
        with mock.patch.dict(sys.modules, {"timesfm": fake}):
            reply = self.fit("times_fm", "forecasting", data)
            later, truth = shops(range(98, 120))
            out = self.predict(reply, batch(later))
            again = self.predict(reply, batch(later), self.fresh())
        self.assertEqual(out, again)
        self.assertLess(np.abs(np.array(out["point"]) - truth).mean(), 8)
        # Version 2.5 at a fixed revision: later weights are non-commercial.
        self.assertEqual(calls[0], ("google/timesfm-2.5-200m-pytorch", models.TimesFm.REVISION))
        self.assertEqual(calls[1], (22, [98, 98]))

    def test_gaps_are_bridged(self):
        values = np.array([np.nan, np.nan, 1, np.nan, 3])
        np.testing.assert_array_equal(models._filled(values), [1, 2, 3])


class EndToEnd(unittest.TestCase):
    """A real process, as the core starts it."""

    @unittest.skipUnless(LIGHTGBM, "needs lightgbm")
    def test_both_models_in_one_process(self):
        """LightGBM and PyTorch bring their own OpenMP. They must live together."""
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder).resolve()
            core = Core(protocol, "localrsi_ml_zoo", run)
            self.addCleanup(core.process.kill)
            self.assertEqual(core.hello["kind"], "ml_zoo")
            columns, ring, _ = people(300)
            data = batch(columns | {"label": np.where(ring, "in", "out").tolist()})
            request = {"op": "fit_tabular", "task": "binary", "metric": "pr_auc", "seed": 1}
            for model in ["light_gbm", *["tab_pfn_v2"] * tabpfn_ready(), "light_gbm"]:
                replies, _ = core.call(request | {"model": model}, [data])
                kinds = [r["type"] for r in replies]
                self.assertEqual(kinds, ["fitted", "done"], json.dumps(replies))
                call = {"op": "predict_tabular", "artifact": replies[0]["artifact"]}
                replies, (out,) = core.call(call, [batch(columns)])
                self.assertEqual(replies, [{"type": "done"}])
                hits = (np.array(out["label"].to_pylist()) == "in") == ring
                self.assertGreater(hits.mean(), 0.9)
            replies, _ = core.call({"op": "predict_tabular", "artifact": "0" * 64}, [data])
            self.assertEqual(replies[-1]["error"]["code"], "zoo.artifact")
            self.assertTrue(any(b["busy"] for b in core.beats))
            self.assertEqual(core.close(), 0)


if __name__ == "__main__":
    unittest.main()
