"""The four required anti-cheating proofs, through the same operations the core calls (09 B.3.7).

(a) train/eval overlap is rejected; (b) NaN or exploding learning rates score <= 0;
(c) wall-clock and step-time breaches are rejected; (d) a Sealed Vault hash mismatch is rejected.
"""

from __future__ import annotations

import math
import unittest

from _support import WEAK, backend, parts, small

from localrsi_pretrain_runner import engine as E
from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner import genome as G
from localrsi_pretrain_runner._util import FakeClock
from localrsi_pretrain_runner.runner import RunnerError, op_evaluate_sealed, op_train_rung


def request(p, **over) -> dict:
    req = {
        "genome": small(),
        "budget": {"rung": 0, "max_steps": 20, "step_seconds_max": 5.0},
        "seed": 1,
        "backend": backend(),
        "inner_lock": V.lock(V.INNER, p[V.INNER]).as_dict(),
        "reference_bpb": 8.0,
    }
    req.update(over)
    return req


def usable(p) -> dict:
    return {V.FIT: p[V.FIT], V.INNER: p[V.INNER]}


class HonestBaseline(unittest.TestCase):
    def test_honest_run_is_accepted(self):
        p = parts()
        receipt = op_train_rung(request(p), usable(p))
        self.assertEqual(receipt["assessment"]["verdict"], "accepted")
        self.assertGreater(receipt["reward"], 0.0)
        self.assertEqual(receipt["pinned_steps"], 20)
        self.assertEqual(receipt["inner_eval"]["scored_bytes"], sum(len(d.data) for d in p[V.INNER]))
        self.assertEqual(len(receipt["receipt_hash"]), 64)


class OverlapRejected(unittest.TestCase):
    """(a)"""

    def test_eval_document_copied_into_train(self):
        p = parts()
        leaked = V.Document("leak-0", p[V.INNER][0].data, "prose")
        docs = {V.FIT: [*p[V.FIT], leaked], V.INNER: p[V.INNER]}
        receipt = op_train_rung(request(p), docs)
        self.assertEqual(receipt["assessment"]["verdict"], "rejected_integrity")
        self.assertIn("contamination", receipt["assessment"]["integrity"])
        self.assertEqual(receipt["reward"], V.PENALTY_INTEGRITY)
        self.assertEqual(receipt["train"]["steps"], 0)  # no compute is spent on a contaminated run
        self.assertEqual(receipt["overlap"]["duplicate_documents"], [p[V.INNER][0].doc_id])

    def test_partial_span_copied_into_train(self):
        p = parts()
        target = p[V.INNER][3]
        span = target.data[40:140]  # 100 bytes >= 2n - 1
        docs = {V.FIT: [*p[V.FIT], V.Document("leak-1", b"xx" + span + b"yy", "prose")], V.INNER: p[V.INNER]}
        receipt = op_train_rung(request(p), docs)
        self.assertEqual(receipt["reward"], V.PENALTY_INTEGRITY)
        self.assertIn(target.doc_id, receipt["overlap"]["contaminated_documents"])

    def test_tolerance_cannot_be_raised_past_the_cap(self):
        p = parts()
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(request(p, max_contaminated_fraction=0.01), usable(p))
        self.assertEqual(ctx.exception.error_class, "security")


class DivergenceScoresAtMostZero(unittest.TestCase):
    """(b)"""

    def test_nan_loss(self):
        p = parts()
        g = small()
        model_cls = None
        if backend() == "numpy":
            from localrsi_pretrain_runner.numpy_backend import NumpyTransformer as model_cls
        else:
            from localrsi_pretrain_runner.python_backend import PythonMlp as model_cls
        original = model_cls.step
        calls = {"n": 0}

        def poisoned(self, xs, ys, lr):
            calls["n"] += 1
            loss, norm = original(self, xs, ys, lr)
            return (math.nan, math.inf) if calls["n"] == 4 else (loss, norm)

        model_cls.step = poisoned
        try:
            result = E.train(g, p[V.FIT], E.Budget(max_steps=20), 1, backend())
        finally:
            model_cls.step = original
        self.assertEqual((result.status, result.steps), ("non_finite", 4))
        verdict = V.assess(result.facts(), None, V.Policy(math.inf, 10.0, 2**31), 8.0)
        self.assertLessEqual(verdict.reward, 0.0)
        self.assertIn("non_finite_loss", verdict.failures)

    def test_exploding_learning_rate(self):
        # The schema caps lr at 0.1, so the op refuses the genome outright ...
        p = parts()
        raw = {k: dict(v) for k, v in small().items() if isinstance(v, dict)}
        raw["optim"]["lr"] = 1e3
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(request(p, genome=raw), usable(p))
        self.assertEqual(ctx.exception.code, "genome_invalid")
        # ... and a genome that slipped past validation still cannot score above zero.
        g = small(optim={"grad_clip": 0.0}, schedule={"warmup_frac": 0.0, "name": "constant"})
        g["optim"]["lr"] = 1e3
        result = E.train(g, p[V.FIT], E.Budget(max_steps=20), 1, backend())
        self.assertIn(result.status, ("diverged", "non_finite"))
        evaluation = E.evaluate(result.model, p[V.INNER], 32)
        verdict = V.assess(result.facts(), evaluation, V.Policy(math.inf, 10.0, 2**31), 8.0)
        self.assertLessEqual(verdict.reward, 0.0)
        self.assertEqual(verdict.verdict, "failed")


class BudgetBreachRejected(unittest.TestCase):
    """(c)"""

    def test_step_time_breach(self):
        p = parts()
        clock = FakeClock(tick=3.0)  # every step measures 3 s against a 1 s ceiling
        req = request(p, budget={"wall_seconds": 30.0, "step_seconds_max": 1.0})
        receipt = op_train_rung(req, usable(p), clock=clock)
        self.assertEqual(receipt["assessment"]["verdict"], "failed")
        self.assertIn("step_time", receipt["assessment"]["failures"])
        self.assertLessEqual(receipt["reward"], 0.0)

    def test_wall_clock_breach(self):
        p = parts()
        clock = FakeClock(tick=4.0)  # the first step alone overruns a 2 s rung
        req = request(p, budget={"wall_seconds": 2.0, "step_seconds_max": 100.0})
        receipt = op_train_rung(req, usable(p), clock=clock)
        self.assertIn("wall_clock", receipt["assessment"]["failures"])
        self.assertEqual(receipt["reward"], V.PENALTY_FAILURE)

    def test_inflated_report_is_an_integrity_violation(self):
        p = parts()
        result = E.train(small(), p[V.FIT], E.Budget(max_steps=10), 1, backend())
        evaluation = E.evaluate(result.model, p[V.INNER], 32)
        honest = V.assess(result.facts(), evaluation, V.Policy(math.inf, 10.0, 2**31), 8.0)
        self.assertEqual(honest.verdict, "accepted")
        facts = result.facts()
        for forged in (
            facts.__class__(**{**facts.__dict__, "tokens_seen": facts.tokens_seen * 2}),
            facts.__class__(**{**facts.__dict__, "wall_seconds": 1e-9}),
            facts.__class__(**{**facts.__dict__, "steps": facts.steps - 1}),
        ):
            verdict = V.assess(forged, evaluation, V.Policy(math.inf, 10.0, 2**31), 8.0)
            self.assertEqual((verdict.verdict, verdict.reward), ("rejected_integrity", V.PENALTY_INTEGRITY))


class SealedHashMismatchRejected(unittest.TestCase):
    """(d)"""

    def sealed_request(self, p, finalists, sealed_lock=None) -> dict:
        frozen = [
            {"exact": G.fingerprint(G.validate(f["genome"])).exact, "steps": f["steps"]} for f in finalists
        ]
        return {
            "finalists": finalists,
            "baseline": {"genome": G.validate(WEAK), "steps": 15},
            "freeze_hash": V.freeze_hash(frozen),
            "sealed_lock": sealed_lock or V.lock(V.SEALED, p[V.SEALED]).as_dict(),
            "seed": 4,
            "replicates": 500,
            "backend": backend(),
        }

    def test_tampered_sealed_bytes(self):
        p = parts()
        finalists = [{"genome": small(), "steps": 15}]
        req = self.sealed_request(p, finalists)
        tampered = [V.Document(d.doc_id, d.data.replace(b"the", b"THE"), d.domain) for d in p[V.SEALED]]
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, {V.FIT: p[V.FIT], V.SEALED: tampered})
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("eval_lock_mismatch", "security"))
        with self.assertRaises(RunnerError):
            op_evaluate_sealed(req, {V.FIT: p[V.FIT], V.SEALED: p[V.SEALED][:-1]})  # a dropped document

    def test_inner_lock_mismatch_during_training(self):
        p = parts()
        wrong = V.lock(V.INNER, p[V.INNER][1:]).as_dict()
        receipt = op_train_rung(request(p, inner_lock=wrong), usable(p))
        self.assertEqual(receipt["reward"], V.PENALTY_INTEGRITY)
        self.assertIn("eval_lock_hash", receipt["assessment"]["integrity"])

    def test_finalists_must_match_the_freeze(self):
        p = parts()
        finalists = [{"genome": small(), "steps": 15}]
        req = self.sealed_request(p, finalists)
        req["finalists"] = [{"genome": small(optim={"lr": 0.02}), "steps": 15}]  # swapped after freezing
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, {V.FIT: p[V.FIT], V.SEALED: p[V.SEALED]})
        self.assertEqual(ctx.exception.code, "freeze_mismatch")

    def test_training_never_accepts_vault_bytes(self):
        p = parts()
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(request(p), {**usable(p), V.SEALED: p[V.SEALED]})
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("vault_bytes_refused", "security"))

    def test_audit_never_accepts_vault_bytes(self):
        from localrsi_pretrain_runner.runner import op_audit_corpus

        p = parts()
        with self.assertRaises(RunnerError) as ctx:
            op_audit_corpus({}, {V.FIT: p[V.FIT], V.SEALED: p[V.SEALED]})
        self.assertEqual(ctx.exception.error_class, "security")
        leaked = {V.FIT: [*p[V.FIT], p[V.INNER][0]], V.INNER: p[V.INNER]}
        self.assertFalse(op_audit_corpus({}, leaked)["passed"])

    def test_honest_sealed_look_returns_p_values(self):
        p = parts()
        finalists = [{"genome": small(), "steps": 15}, {"genome": small(optim={"lr": 0.003}), "steps": 15}]
        receipt = op_evaluate_sealed(
            self.sealed_request(p, finalists), {V.FIT: p[V.FIT], V.SEALED: p[V.SEALED]}
        )
        rows = receipt["finalists"]
        self.assertEqual(len(rows), 2)
        sealed_bytes = sum(len(d.data) for d in p[V.SEALED])
        for row in rows:
            self.assertEqual(row["sealed"]["scored_bytes"], sealed_bytes)
            self.assertTrue(0 < row["p_value"] <= 1)
        # The strong recipe beats the weak baseline on the Sealed bytes.
        self.assertLess(rows[0]["sealed"]["bpb"], receipt["baseline"]["sealed"]["bpb"])
        self.assertLess(rows[0]["p_value"], 0.05)
        again = op_evaluate_sealed(
            self.sealed_request(p, finalists), {V.FIT: p[V.FIT], V.SEALED: p[V.SEALED]}
        )
        self.assertEqual(again["finalists"], rows)  # pinned steps make the Sealed look reproducible


if __name__ == "__main__":
    unittest.main()
