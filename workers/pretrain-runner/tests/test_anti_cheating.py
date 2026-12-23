"""The four required anti-cheating proofs, through the same operations the core calls (09 B.3.7),
and the regressions of the Phase 5 audit (`docs/sdlc/11c`).

(a) train/eval overlap is rejected; (b) NaN or exploding learning rates score <= 0;
(c) wall-clock and step-time breaches are rejected; (d) a Sealed Vault hash mismatch is rejected.
"""

from __future__ import annotations

import math
import unittest
from collections import deque
from unittest import mock

from _support import WEAK, backend, parts, sign_flip_p, small

from localrsi_pretrain_runner import engine as E
from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner import genome as G
from localrsi_pretrain_runner._util import FakeClock
from localrsi_pretrain_runner.runner import (
    RunnerError,
    op_audit_corpus,
    op_evaluate_sealed,
    op_train_rung,
)


def request(p, **over) -> dict:
    req = {
        "genome": small(),
        "budget": {"rung": 0, "max_steps": 20, "step_seconds_max": 5.0},
        "seed": 1,
        "backend": backend(),
        "fit_lock": V.lock(V.FIT, p[V.FIT]).as_dict(),
        "inner_lock": V.lock(V.INNER, p[V.INNER]).as_dict(),
        "reference_bpb": 8.0,
    }
    req.update(over)
    return req


def usable(p) -> dict:
    return {V.FIT: p[V.FIT], V.INNER: p[V.INNER]}


def audit(docs: dict, **over) -> dict:
    """`audit_corpus` with the locks the core computes from the documents it sends."""
    req = {
        "fit_lock": V.lock(V.FIT, docs.get(V.FIT, [])).as_dict(),
        "inner_lock": V.lock(V.INNER, docs.get(V.INNER, [])).as_dict(),
        **over,
    }
    return op_audit_corpus(req, docs)


class ScriptedClock:
    """Returns the given instants in order, then repeats the last one."""

    def __init__(self, *instants: float) -> None:
        self.instants = list(instants)

    def now(self) -> float:
        return self.instants.pop(0) if len(self.instants) > 1 else self.instants[0]


class HonestBaseline(unittest.TestCase):
    def test_honest_run_is_accepted(self):
        p = parts()
        receipt = op_train_rung(request(p), usable(p))
        self.assertEqual(receipt["assessment"]["verdict"], "accepted")
        self.assertGreater(receipt["reward"], 0.0)
        self.assertEqual(receipt["pinned_steps"], 20)
        self.assertEqual(receipt["schedule_steps"], 20)
        self.assertEqual(receipt["inner_eval"]["scored_bytes"], sum(len(d.data) for d in p[V.INNER]))
        self.assertEqual(
            receipt["eval_protocol"], {"protocol": V.EVAL_PROTOCOL, "window": V.DEFAULT_EVAL_WINDOW}
        )
        self.assertEqual(
            receipt["freeze_entry"],
            {"exact": receipt["genome"]["fingerprint"]["exact"], "steps": 20, "schedule_steps": 20},
        )
        self.assertEqual(len(receipt["receipt_hash"]), 64)

    def test_the_eval_window_does_not_follow_the_genome(self):
        # 11c Medium: the genome's seq_len chose the evaluation context.
        p = parts()
        receipt = op_train_rung(request(p, genome=small(arch={"seq_len": 64})), usable(p))
        self.assertEqual(receipt["eval_protocol"]["window"], V.DEFAULT_EVAL_WINDOW)
        pinned = op_train_rung(request(p, eval_window=48), usable(p))
        self.assertEqual(pinned["eval_protocol"]["window"], 48)

    def test_both_locks_are_required_and_versioned(self):
        p = parts()
        for key in ("fit_lock", "inner_lock"):
            req = request(p)
            del req[key]
            with self.assertRaises(RunnerError) as ctx:
                op_train_rung(req, usable(p))
            self.assertEqual(ctx.exception.code, "request_invalid")
        old = {k: v for k, v in V.lock(V.INNER, p[V.INNER]).as_dict().items() if k != "version"}
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(request(p, inner_lock=old), usable(p))
        self.assertEqual(ctx.exception.code, "lock_invalid")

    def test_an_ordinary_directory_corpus_trains(self):
        # 11c Medium: root-level files have domain `default`; every genome named prose and records.
        p = parts()
        flat = {name: [V.Document(d.doc_id, d.data) for d in docs] for name, docs in usable(p).items()}
        g = small(data={"curriculum": {"prose": 2.0, "records": 1.0}})
        req = request(
            {V.FIT: flat[V.FIT], V.INNER: flat[V.INNER]},
            genome=g,
            fit_lock=V.lock(V.FIT, flat[V.FIT]).as_dict(),
            inner_lock=V.lock(V.INNER, flat[V.INNER]).as_dict(),
        )
        receipt = op_train_rung(req, flat)
        self.assertEqual(receipt["assessment"]["verdict"], "accepted")
        self.assertTrue(receipt["train"]["curriculum_fallback"])


class OverlapRejected(unittest.TestCase):
    """(a)"""

    def test_eval_document_copied_into_train(self):
        p = parts()
        leaked = V.Document("leak-0", p[V.INNER][0].data, "prose")
        fit = [*p[V.FIT], leaked]
        docs = {V.FIT: fit, V.INNER: p[V.INNER]}
        receipt = op_train_rung(request(p, fit_lock=V.lock(V.FIT, fit).as_dict()), docs)
        self.assertEqual(receipt["assessment"]["verdict"], "rejected_integrity")
        self.assertIn("contamination", receipt["assessment"]["integrity"])
        self.assertEqual(receipt["reward"], V.PENALTY_INTEGRITY)
        self.assertEqual(receipt["train"]["steps"], 0)  # no compute is spent on a contaminated run
        self.assertEqual(receipt["overlap"]["duplicate_documents"], [p[V.INNER][0].doc_id])
        self.assertIsNone(receipt["freeze_entry"])

    def test_partial_span_copied_into_train(self):
        p = parts()
        target = p[V.INNER][3]
        span = target.data[40:140]  # 100 bytes >= 2n - 1
        fit = [*p[V.FIT], V.Document("leak-1", b"xx" + span + b"yy", "prose")]
        receipt = op_train_rung(
            request(p, fit_lock=V.lock(V.FIT, fit).as_dict()), {V.FIT: fit, V.INNER: p[V.INNER]}
        )
        self.assertEqual(receipt["reward"], V.PENALTY_INTEGRITY)
        self.assertIn(target.doc_id, receipt["overlap"]["contaminated_documents"])

    def test_tolerance_cannot_be_raised_past_the_cap(self):
        p = parts()
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(request(p, max_contaminated_fraction=0.01), usable(p))
        self.assertEqual(ctx.exception.error_class, "security")

    def test_an_audit_passes_only_with_bytes_and_the_certified_policy(self):
        # 11c Medium (PE-02): an empty audit returned passed = true; n and tolerance were free.
        p = parts()
        self.assertTrue(audit(usable(p))["passed"])
        empty = audit({V.FIT: p[V.FIT], V.INNER: []})
        self.assertFalse(empty["passed"])
        self.assertIn("empty_corpus", empty["lock_problems"])
        loose = audit(usable(p), ngram_bytes=64)
        self.assertTrue(loose["clean"])
        self.assertFalse(loose["passed"])
        self.assertIn("policy_not_certified", loose["lock_problems"])

    def test_an_audit_names_its_locks_fit_lock_and_inner_lock(self):
        # 11e: the core sent `train_lock` and `eval_lock` while the worker read other names, and a
        # wrong inner lock passed unchecked. One spelling everywhere; the old names are refused.
        p = parts()
        locks = {
            "fit_lock": V.lock(V.FIT, p[V.FIT]).as_dict(),
            "inner_lock": V.lock(V.INNER, p[V.INNER]).as_dict(),
        }
        for missing in ("fit_lock", "inner_lock"):
            with self.assertRaises(RunnerError) as ctx:
                op_audit_corpus({k: v for k, v in locks.items() if k != missing}, usable(p))
            self.assertEqual(ctx.exception.code, "request_invalid")
        for old in ("train_lock", "eval_lock"):
            with self.assertRaises(RunnerError) as ctx:
                op_audit_corpus({**locks, old: locks["fit_lock"]}, usable(p))
            self.assertEqual(ctx.exception.code, "request_invalid")
        wrong = audit(usable(p), inner_lock=V.lock(V.INNER, p[V.INNER][1:]).as_dict())
        self.assertFalse(wrong["passed"])
        self.assertTrue(any(problem.startswith("inner_lock_") for problem in wrong["lock_problems"]))

    def test_a_relaxed_audit_never_makes_a_trial_eligible(self):
        # 11d, High (PE-02): with n = 4096 a 100-byte span shared by Fit and the inner holdout went
        # unseen, and the trial was accepted with a freeze entry. Only n = 50 and tolerance 0 can
        # accept; anything else fails integrity before any compute is spent.
        p = parts()
        target = p[V.INNER][3]
        fit = [*p[V.FIT], V.Document("leak-1", b"xx" + target.data[40:140] + b"yy", "prose")]
        req = request(p, fit_lock=V.lock(V.FIT, fit).as_dict(), ngram_bytes=4096)
        receipt = op_train_rung(req, {V.FIT: fit, V.INNER: p[V.INNER]})
        self.assertEqual(receipt["overlap"]["contaminated_bytes"], 0)  # the relaxed audit missed it
        self.assertEqual(receipt["assessment"]["verdict"], "rejected_integrity")
        self.assertIn("policy_not_certified", receipt["assessment"]["integrity"])
        self.assertIsNone(receipt["freeze_entry"])
        self.assertEqual(receipt["train"]["steps"], 0)
        self.assertEqual(receipt["audit_policy"], {"ngram_bytes": 4096, "tolerance": 0.0, "certified": False})
        honest = op_train_rung(request(p), usable(p))
        self.assertEqual(honest["audit_policy"], {"ngram_bytes": 50, "tolerance": 0.0, "certified": True})

    def test_a_document_id_cannot_appear_in_two_partitions(self):
        p = parts()
        twin = V.Document(p[V.INNER][0].doc_id, b"different bytes entirely " * 4)
        fit = [*p[V.FIT], twin]
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(
                request(p, fit_lock=V.lock(V.FIT, fit).as_dict()), {V.FIT: fit, V.INNER: p[V.INNER]}
            )
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("duplicate_id", "security"))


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
        self.assertIn(result.status, ("diverged", "non_finite", "non_finite_grad"))
        evaluation = E.evaluate(result.model, p[V.INNER], 32)
        verdict = V.assess(result.facts(), evaluation, V.Policy(math.inf, 10.0, 2**31), 8.0)
        self.assertLessEqual(verdict.reward, 0.0)
        self.assertIn(verdict.verdict, ("failed", "rejected_integrity"))


class BudgetBreachRejected(unittest.TestCase):
    """(c)"""

    def test_step_time_breach(self):
        p = parts()
        clock = FakeClock(tick=3.0)  # every step measures 3 s against a 1 s ceiling
        req = request(p, budget={"wall_seconds": 30.0, "schedule_steps": 20, "step_seconds_max": 1.0})
        receipt = op_train_rung(req, usable(p), clock=clock)
        self.assertEqual(receipt["assessment"]["verdict"], "failed")
        self.assertIn("step_time", receipt["assessment"]["failures"])
        self.assertLessEqual(receipt["reward"], 0.0)
        self.assertIsNone(receipt["assessment"]["bpb"])

    def test_wall_clock_breach(self):
        p = parts()
        clock = FakeClock(tick=4.0)  # the first step alone overruns a 2 s rung
        req = request(p, budget={"wall_seconds": 2.0, "schedule_steps": 20, "step_seconds_max": 100.0})
        receipt = op_train_rung(req, usable(p), clock=clock)
        self.assertIn("wall_clock", receipt["assessment"]["failures"])
        self.assertEqual(receipt["reward"], V.PENALTY_FAILURE)

    def test_the_wall_ceiling_holds_in_step_mode(self):
        # 11c High: a three-step, one-second budget ran five seconds before retrospective rejection.
        p = parts()
        req = request(p, budget={"max_steps": 3, "wall_seconds": 1.0, "step_seconds_max": 100.0})
        receipt = op_train_rung(req, usable(p), clock=FakeClock(tick=0.5))
        self.assertEqual(receipt["train"]["status"], "wall_clock")
        self.assertLess(receipt["train"]["steps"], 3)
        self.assertLessEqual(receipt["train"]["wall_seconds"], 2.5)
        self.assertIn("wall_clock", receipt["assessment"]["failures"])

    def test_a_step_that_ends_after_the_ceiling_is_never_eligible(self):
        # 11e, High, the repro: max_steps = 1, wall 1 s, step ceiling 2 s and one 2 s step was `ok`.
        p = parts()
        req = request(p, budget={"rung": 0, "max_steps": 1, "wall_seconds": 1.0, "step_seconds_max": 2.0})
        receipt = op_train_rung(req, usable(p), clock=ScriptedClock(0, 0, 0, 2.0))
        self.assertEqual((receipt["train"]["status"], receipt["train"]["steps"]), ("wall_clock", 1))
        self.assertEqual(receipt["assessment"]["verdict"], "failed")
        self.assertIn("wall_clock", receipt["assessment"]["failures"])
        self.assertIsNone(receipt["freeze_entry"])
        self.assertIsNone(receipt["assessment"]["bpb"])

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
            facts.__class__(**{**facts.__dict__, "wall_seconds": math.nan}),
            facts.__class__(**{**facts.__dict__, "steps": facts.steps - 1}),
        ):
            verdict = V.assess(forged, evaluation, V.Policy(math.inf, 10.0, 2**31), 8.0)
            self.assertEqual((verdict.verdict, verdict.reward), ("rejected_integrity", V.PENALTY_INTEGRITY))


# ---- the Vault Gate -------------------------------------------------------------------------


def frozen(p, finalists, baseline=(WEAK, 15), **over) -> tuple[dict, dict]:
    """A complete Sealed request and its documents, frozen the way the core freezes it."""
    docs = {V.FIT: p[V.FIT], V.INNER: p[V.INNER], V.SEALED: p[V.SEALED]}
    runs = [V.FrozenRun(G.fingerprint(G.validate(g)).exact, s, s) for g, s in finalists]
    base_genome, base_steps = baseline
    manifest = V.freeze_manifest(
        finalists=runs,
        baseline=V.FrozenRun(G.fingerprint(G.validate(base_genome)).exact, base_steps, base_steps),
        locks={name: V.lock(name, docs[name]) for name in V.PARTITIONS},
        seed=4,
        backend=E.resolve(backend()),
        test=V.TestSettings(replicates=999, ci_replicates=500),
        **over,
    )
    req = {
        "op": "evaluate_sealed",
        "manifest": manifest,
        "freeze_hash": V.freeze_hash(manifest),
        "finalists": [{"genome": g} for g, _ in finalists],
        "baseline": {"genome": base_genome},
    }
    return req, docs


class SealedHashMismatchRejected(unittest.TestCase):
    """(d) and the Vault Gate regressions."""

    def test_tampered_sealed_bytes(self):
        p = parts()
        req, docs = frozen(p, [(small(), 15)])
        tampered = [V.Document(d.doc_id, d.data.replace(b"the", b"THE"), d.domain) for d in p[V.SEALED]]
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, {**docs, V.SEALED: tampered})
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("eval_lock_mismatch", "security"))
        with self.assertRaises(RunnerError):
            op_evaluate_sealed(req, {**docs, V.SEALED: p[V.SEALED][:-1]})  # a dropped document

    def test_inner_lock_mismatch_during_training(self):
        p = parts()
        wrong = V.lock(V.INNER, p[V.INNER][1:]).as_dict()
        receipt = op_train_rung(request(p, inner_lock=wrong), usable(p))
        self.assertEqual(receipt["reward"], V.PENALTY_INTEGRITY)
        self.assertIn("eval_lock_hash", receipt["assessment"]["integrity"])
        as_sealed = V.lock(V.SEALED, p[V.INNER]).as_dict()  # the right bytes, the wrong partition
        receipt = op_train_rung(request(p, inner_lock=as_sealed), usable(p))
        self.assertIn("eval_lock_partition", receipt["assessment"]["integrity"])

    def test_finalists_must_match_the_freeze(self):
        p = parts()
        req, docs = frozen(p, [(small(), 15)])
        req["finalists"] = [{"genome": small(optim={"lr": 0.02})}]  # swapped after freezing
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, docs)
        self.assertEqual(ctx.exception.code, "freeze_mismatch")

    def test_the_freeze_binds_the_baseline_steps(self):
        # 11c High: baseline steps 15 -> 1 changed the baseline BPB under the same freeze hash.
        p = parts()
        req, docs = frozen(p, [(small(), 15)])
        req["manifest"] = {**req["manifest"], "baseline": {**req["manifest"]["baseline"], "steps": 1}}
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, docs)
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("freeze_mismatch", "security"))

    def test_no_setting_comes_from_outside_the_manifest(self):
        p = parts()
        req, docs = frozen(p, [(small(), 15)])
        for extra in ({"replicates": 5}, {"seed": 9}, {"ngram_bytes": 4096}, {"sealed_lock": {}}):
            with self.assertRaises(RunnerError) as ctx:
                op_evaluate_sealed({**req, **extra}, docs)
            self.assertEqual(ctx.exception.code, "request_invalid", extra)
        with_steps = {**req, "finalists": [{"genome": small(), "steps": 1}]}
        with self.assertRaises(RunnerError):
            op_evaluate_sealed(with_steps, docs)
        auto = {**req["manifest"], "backend": "auto"}
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed({**req, "manifest": auto, "freeze_hash": V.freeze_hash(auto)}, docs)
        self.assertEqual(ctx.exception.code, "freeze_invalid")

    def test_an_inner_copy_inside_the_vault_is_refused(self):
        # 11c High: an inner-holdout copy under another Sealed ID passed both audits.
        p = parts()
        copy = V.Document("sealed-copy", p[V.INNER][0].data, "prose")
        p = {**p, V.SEALED: [*p[V.SEALED], copy]}
        req, docs = frozen(p, [(small(), 15)])
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, docs)
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("contamination", "security"))
        self.assertIn("inner_holdout:sealed_vault", str(ctx.exception))

    def test_all_three_partitions_are_required(self):
        p = parts()
        req, docs = frozen(p, [(small(), 15)])
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, {V.FIT: docs[V.FIT], V.SEALED: docs[V.SEALED]})
        self.assertEqual(ctx.exception.code, "corpus_missing")

    def test_training_never_accepts_vault_bytes(self):
        p = parts()
        with self.assertRaises(RunnerError) as ctx:
            op_train_rung(request(p), {**usable(p), V.SEALED: p[V.SEALED]})
        self.assertEqual((ctx.exception.code, ctx.exception.error_class), ("vault_bytes_refused", "security"))

    def test_audit_never_accepts_vault_bytes(self):
        p = parts()
        with self.assertRaises(RunnerError) as ctx:
            op_audit_corpus({}, {V.FIT: p[V.FIT], V.SEALED: p[V.SEALED]})
        self.assertEqual(ctx.exception.error_class, "security")
        leaked = {V.FIT: [*p[V.FIT], p[V.INNER][0]], V.INNER: p[V.INNER]}
        self.assertFalse(audit(leaked)["passed"])

    def test_one_sealed_document_never_certifies(self):
        # 11c High: a single 320-byte Sealed document produced p = 0.0001.
        p = parts()
        p = {**p, V.SEALED: p[V.SEALED][:1]}
        req, docs = frozen(p, [(small(), 15)])
        row = op_evaluate_sealed(req, docs)["finalists"][0]
        self.assertEqual(row["comparison"]["status"], "insufficient_clusters")
        self.assertEqual((row["p_value"], row["certifiable"]), (1.0, False))

    def test_every_gate_runs_on_the_sealed_replay(self):
        # 11d, High: injected losses [1, 2, 2, 2, 2] failed ordinary assessment and stayed
        # certifiable on the Sealed replay, which never ran `assess`. A finalist that fails a gate
        # is not compared and carries p = 1; a baseline that fails one stops the gate.
        p = parts()
        strong = small()
        req, docs = frozen(p, [(strong, 15)])
        real = E.train

        def rising(target):
            def train(g, *args, **kwargs):
                result = real(g, *args, **kwargs)
                if G.fingerprint(g).exact == G.fingerprint(G.validate(target)).exact:
                    result.first_losses = [1.0, 2.0, 2.0, 2.0, 2.0]
                    result.recent_losses = deque([2.0] * 5, maxlen=5)
                return result

            return train

        with mock.patch.object(E, "train", rising(strong)):
            row = op_evaluate_sealed(req, docs)["finalists"][0]
        self.assertEqual((row["p_value"], row["certifiable"]), (1.0, False))
        self.assertNotIn("comparison", row)
        self.assertEqual(row["train"]["verdict"], "failed")
        self.assertIn("diverged", row["train"]["failures"])
        with mock.patch.object(E, "train", rising(WEAK)):
            with self.assertRaises(RunnerError) as ctx:
                op_evaluate_sealed(req, docs)
        self.assertEqual(ctx.exception.code, "baseline_failed")

    def test_the_replay_keeps_the_frozen_step_ceiling(self):
        # 11d, High: the replay ran with an infinite step ceiling. Every read of this clock is 10 ms
        # later, so each step measures 10 ms: over a frozen 5 ms ceiling, within a 10 s one.
        p = parts()
        req, docs = frozen(p, [(small(), 15)], step_milliseconds_max=5)
        with self.assertRaises(RunnerError) as ctx:
            op_evaluate_sealed(req, docs, clock=FakeClock(tick=0.01))
        self.assertEqual(ctx.exception.code, "baseline_failed")
        req, docs = frozen(p, [(small(), 15)])
        receipt = op_evaluate_sealed(req, docs, clock=FakeClock(tick=0.01))
        self.assertEqual(receipt["baseline"]["train"]["verdict"], "accepted")

    def test_sealed_documents_of_one_source_are_one_cluster(self):
        # 11d, High: clusters ignored source groups unless the content matched. Every Sealed
        # document from one source is one cluster: nothing is certifiable, and the receipt says so.
        p = parts()
        one = [V.Document(d.doc_id, d.data, d.domain, "one-source") for d in p[V.SEALED]]
        req, docs = frozen({**p, V.SEALED: one}, [(small(), 15)])
        receipt = op_evaluate_sealed(req, docs)
        self.assertEqual(receipt["source_clusters"], 1)
        row = receipt["finalists"][0]
        self.assertEqual(row["comparison"]["status"], "insufficient_clusters")
        self.assertEqual((row["p_value"], row["certifiable"]), (1.0, False))
        self.assertIn("the frozen multiplicity correction (bh)", receipt["note"])

    def test_honest_sealed_look_returns_p_values(self):
        p = parts()
        finalists = [(small(), 15), (small(optim={"lr": 0.003}), 15)]
        req, docs = frozen(p, finalists)
        receipt = op_evaluate_sealed(req, docs)
        rows = receipt["finalists"]
        self.assertEqual(len(rows), 2)
        sealed_bytes = sum(len(d.data) for d in p[V.SEALED])
        self.assertEqual(
            sorted(receipt["audits"]), ["fit:inner_holdout", "fit:sealed_vault", "inner_holdout:sealed_vault"]
        )
        self.assertEqual(receipt["manifest"], req["manifest"])
        for row in rows:
            self.assertEqual(row["sealed"]["scored_bytes"], sealed_bytes)
            self.assertTrue(0 < row["p_value"] <= 1)
            self.assertEqual(row["comparison"]["clusters"], len(p[V.SEALED]))
            self.assertEqual(row["comparison"]["method"], "sign_flip_monte_carlo")
        # The strong recipe beats the weak baseline on the Sealed bytes, document by document.
        self.assertLess(rows[0]["sealed"]["bpb"], receipt["baseline"]["sealed"]["bpb"])
        self.assertLess(rows[0]["p_value"], 0.05)
        self.assertTrue(rows[0]["certifiable"])
        again = op_evaluate_sealed(req, docs)
        self.assertEqual(again["finalists"], rows)  # pinned steps make the Sealed look reproducible

    def test_fix3_10_the_sealed_receipt_carries_deltas_that_reproduce_p(self):
        # P5-C2a-fix3 #10: every compared row of the Sealed receipt carries its per-cluster
        # differences, bounded by the frozen `max_clusters`, and the counts, the effect and the
        # p-value of finalist `i`, drawn with seed `manifest seed + i`, follow from them alone.
        p = parts()
        req, docs = frozen(p, [(small(), 15), (small(optim={"lr": 0.003}), 15)])
        receipt = op_evaluate_sealed(req, docs)
        sealed_bytes = sum(len(d.data) for d in p[V.SEALED])
        test = req["manifest"]["test"]
        for index, row in enumerate(receipt["finalists"]):
            c = row["comparison"]
            deltas = c["cluster_deltas"]
            self.assertEqual(len(deltas), c["clusters"])
            self.assertEqual(c["clusters"], min(receipt["source_clusters"], test["max_clusters"]))
            self.assertTrue(all(isinstance(d, float) and math.isfinite(d) for d in deltas))
            self.assertEqual(c["positive_clusters"], sum(d > 0 for d in deltas))
            self.assertEqual(c["nonzero_clusters"], sum(d != 0 for d in deltas))
            self.assertEqual(c["delta_bpb"], math.fsum(deltas) / sealed_bytes)
            self.assertEqual(c["replicates"], test["replicates"])
            want = sign_flip_p(deltas, c["method"], c["replicates"], receipt["seed"] + index)
            self.assertEqual((c["p_value"], row["p_value"]), (want, want))


if __name__ == "__main__":
    unittest.main()
