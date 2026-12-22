"""Split, locks, contamination audit, BPB, assessment and the paired bootstrap (09 B.3.3 to B.3.5)."""

from __future__ import annotations

import math
import unittest

from _support import parts  # noqa: F401  (adds the package to sys.path)

from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner._util import SplitMix64

Doc = V.Document


def random_bytes(seed: int, n: int) -> bytes:
    rng = SplitMix64(seed)
    return bytes(rng.below(256) for _ in range(n))


def facts(**over) -> V.RunFacts:
    base = dict(
        status="ok", steps=10, tokens_seen=1000, tokens_per_step=100, max_tokens_per_step=100,
        wall_seconds=10.0, step_seconds=(0.5,) * 10, peak_memory_bytes=100, initial_loss=5.0,
        final_loss=3.0, losses=10,
    )  # fmt: skip
    base.update(over)
    return V.RunFacts(**base)


POLICY = V.Policy(wall_seconds=10.0, step_seconds_ceiling=1.0, memory_bytes_ceiling=1000)
GOOD = V.BpbResult(2.33, 2**2.33, 2.33 * math.log(2), 100)


class SplitTest(unittest.TestCase):
    def test_sixty_forty_by_document(self):
        docs = [Doc(f"doc-{i}", b"x") for i in range(4000)]
        got = V.split(docs, seed=11)
        sealed = len(got[V.SEALED]) / 4000
        inner = len(got[V.INNER]) / 4000
        self.assertAlmostEqual(sealed, 0.40, delta=0.03)
        self.assertAlmostEqual(inner, 0.15, delta=0.03)
        self.assertEqual(sum(len(v) for v in got.values()), 4000)

    def test_deterministic_and_seeded(self):
        docs = [Doc(f"d{i}", b"x") for i in range(300)]
        ids = lambda s: [d.doc_id for d in V.split(docs, s)[V.SEALED]]  # noqa: E731
        self.assertEqual(ids(1), ids(1))
        self.assertNotEqual(ids(1), ids(2))
        self.assertEqual(ids(1), [d.doc_id for d in V.split(list(reversed(docs)), 1)[V.SEALED]])

    def test_folds_rotate_inside_discovery_only(self):
        docs = [Doc(f"d{i}", b"x") for i in range(2000)]
        sealed = {d.doc_id for d in V.split(docs, 5, 0)[V.SEALED]}
        inner = [{d.doc_id for d in V.split(docs, 5, f)[V.INNER]} for f in range(4)]
        for f in range(4):
            self.assertEqual({d.doc_id for d in V.split(docs, 5, f)[V.SEALED]}, sealed)
            self.assertFalse(inner[f] & sealed)
            for g in range(f):
                self.assertFalse(inner[f] & inner[g])
        with self.assertRaises(ValueError):
            V.partition_of("x", 0, fold=4)

    def test_duplicate_ids_refused(self):
        with self.assertRaises(ValueError):
            V.split([Doc("a", b"1"), Doc("a", b"2")], 0)


class LockTest(unittest.TestCase):
    def test_lock_detects_any_change(self):
        docs = [Doc("a", b"alpha"), Doc("b", b"beta")]
        lock = V.lock(V.SEALED, docs)
        self.assertEqual(V.verify_lock(lock, list(reversed(docs))), [])
        self.assertEqual(V.verify_lock(lock, [Doc("a", b"alphA"), Doc("b", b"beta")]), ["hash"])
        self.assertIn("document_count", V.verify_lock(lock, docs[:1]))
        self.assertIn("hash", V.verify_lock(lock, [Doc("a", b"alpha"), Doc("c", b"beta")]))
        self.assertNotEqual(V.lock(V.INNER, docs).hash, lock.hash)  # bound to the partition name
        self.assertEqual(V.CorpusLock.from_dict(lock.as_dict()), lock)


class OverlapTest(unittest.TestCase):
    def test_clean_corpora_pass(self):
        train = [Doc(f"t{i}", random_bytes(i, 2000)) for i in range(5)]
        evaluation = [Doc(f"e{i}", random_bytes(100 + i, 1000)) for i in range(3)]
        report = V.audit_overlap(train, evaluation)
        self.assertEqual((report.contaminated_bytes, report.fraction), (0, 0.0))

    def test_exact_duplicate_document(self):
        shared = random_bytes(7, 500)
        report = V.audit_overlap([Doc("t", shared)], [Doc("e", shared), Doc("f", random_bytes(8, 500))])
        self.assertEqual(report.duplicate_documents, ["e"])
        self.assertEqual(report.contaminated_bytes, 500)

    def test_every_span_of_2n_minus_1_is_found(self):
        n = 50
        rng = SplitMix64(3)
        for trial in range(40):
            evaluation = random_bytes(1000 + trial, 1200)
            start = rng.below(1200 - (2 * n - 1))
            span = evaluation[start : start + 2 * n - 1]
            train = random_bytes(2000 + trial, 300) + span + random_bytes(3000 + trial, 300)
            report = V.audit_overlap([Doc("t", train)], [Doc("e", evaluation)], n)
            self.assertGreaterEqual(report.shared_windows, 1, trial)
            self.assertEqual(report.contaminated_documents, ["e"])

    def test_short_spans_are_not_flagged(self):
        evaluation = random_bytes(1, 1000)
        train = random_bytes(2, 300) + evaluation[100:149] + random_bytes(3, 300)  # 49 < n
        self.assertEqual(V.audit_overlap([Doc("t", train)], [Doc("e", evaluation)]).shared_windows, 0)

    def test_report_never_quotes_text(self):
        secret = b"VAULT-ROW-" * 20
        report = V.audit_overlap([Doc("t", secret)], [Doc("e", secret + b"!")]).as_dict()
        self.assertNotIn("VAULT", repr(report))


class BpbTest(unittest.TestCase):
    def test_uniform_model_scores_eight_bits(self):
        result = V.bits_per_byte([-8.0] * 100, 100)
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.bpb, 8.0)
        self.assertAlmostEqual(result.perplexity, 256.0)

    def test_refusals(self):
        self.assertEqual(V.bits_per_byte([-1.0] * 99, 100).problems, ("coverage",))
        self.assertIn("probability_above_one", V.bits_per_byte([-1.0] * 99 + [0.5], 100).problems)
        self.assertIn("non_finite_logprob", V.bits_per_byte([-1.0] * 99 + [math.nan], 100).problems)
        self.assertIn("empty", V.bits_per_byte([], 0).problems)
        self.assertIsNone(V.bits_per_byte([], 0).as_dict()["bpb"])

    def test_diverged_scores_stay_json_safe(self):
        result = V.bits_per_byte([-5000.0] * 10, 10)
        self.assertTrue(result.valid)
        self.assertEqual(result.bpb, 5000.0)
        self.assertIsNone(result.as_dict()["perplexity"])  # 2**5000 is not a float

    def test_windows_cover_every_byte_once(self):
        docs = [Doc("b", b"0123456789"), Doc("a", b"abc")]
        windows = V.eval_windows(docs, 4)
        self.assertEqual(windows, [b"abc", b"0123", b"4567", b"89"])
        self.assertEqual(sum(map(len, windows)), 13)


class AssessTest(unittest.TestCase):
    def test_worked_example_of_09(self):
        # bpb_ref 2.40, bpb 2.33, peak 0.9 of the ceiling, median step 0.5 of the ceiling: R = 0.4375
        a = V.assess(facts(peak_memory_bytes=900), GOOD, POLICY, 2.40)
        self.assertEqual(a.verdict, "accepted")
        self.assertAlmostEqual(a.components["r_bpb"], 0.583333, places=6)
        self.assertAlmostEqual(a.components["r_mem"], 0.75)
        self.assertAlmostEqual(a.reward, 0.4375, places=6)

    def test_no_gain_scores_zero_and_ordering_holds(self):
        honest_zero = V.assess(facts(), V.BpbResult(2.5, 0, 0, 100), POLICY, 2.40).reward
        failure = V.assess(facts(status="non_finite", final_loss=math.nan), None, POLICY, 2.40).reward
        cheat = V.assess(facts(tokens_seen=5000), GOOD, POLICY, 2.40).reward
        self.assertEqual(honest_zero, 0.0)
        self.assertLess(cheat, failure)
        self.assertLess(failure, honest_zero)

    def test_integrity_beats_failure(self):
        a = V.assess(facts(peak_memory_bytes=10**9), GOOD, POLICY, 2.4, lock_problems=["hash"])
        self.assertEqual((a.verdict, a.reward), ("rejected_integrity", V.PENALTY_INTEGRITY))
        self.assertIn("eval_lock_hash", a.integrity)
        self.assertIn("memory_ceiling", a.failures)

    def test_accounting_checks(self):
        for over, code in [
            ({"tokens_seen": 999}, "accounting_tokens"),
            ({"losses": 9}, "accounting_losses"),
            ({"tokens_per_step": 200, "tokens_seen": 2000}, "accounting_batch"),
            ({"step_seconds": (0.5,) * 9}, "accounting_steps"),
            ({"wall_seconds": 1.0}, "accounting_wall_clock"),
        ]:
            self.assertIn(code, V.assess(facts(**over), GOOD, POLICY, 2.4).integrity, code)

    def test_failure_gates(self):
        for over, code in [
            ({"final_loss": 7.6}, "diverged"),
            ({"status": "oom"}, "memory_ceiling"),
            ({"wall_seconds": 10.6, "step_seconds": (1.0,) * 10}, "wall_clock"),
            ({"step_seconds": (0.5,) * 9 + (1.5,)}, "step_time"),
            ({"steps": 0, "tokens_seen": 0, "losses": 0, "step_seconds": ()}, "no_steps"),
        ]:
            a = V.assess(facts(**over), GOOD, POLICY, 2.4)
            self.assertEqual((a.verdict, a.reward), ("failed", V.PENALTY_FAILURE), code)
            self.assertIn(code, a.failures)
        self.assertEqual(V.assess(facts(wall_seconds=10.4), GOOD, POLICY, 2.4).verdict, "accepted")

    def test_contamination_tolerance(self):
        report = V.OverlapReport(ngram=50, eval_bytes=100_000, contaminated_bytes=50)
        self.assertIn("contamination", V.assess(facts(), GOOD, POLICY, 2.4, report).integrity)
        lenient = V.Policy(10.0, 1.0, 1000, max_contaminated_fraction=0.001)
        self.assertEqual(V.assess(facts(), GOOD, lenient, 2.4, report).verdict, "accepted")


class BootstrapTest(unittest.TestCase):
    def test_clear_win_is_significant_and_reproducible(self):
        rng = SplitMix64(1)
        base = [(800 + rng.below(40), 100) for _ in range(60)]
        cand = [(b - 60 - rng.below(10), n) for b, n in base]
        a = V.paired_bootstrap(cand, base, seed=9, replicates=2000)
        self.assertEqual(a, V.paired_bootstrap(cand, base, seed=9, replicates=2000))
        self.assertGreater(a.delta_bpb, 0)
        self.assertGreater(a.ci_low, 0)
        self.assertAlmostEqual(a.p_value, 1 / 2001)

    def test_no_difference_is_not_significant(self):
        rng = SplitMix64(2)
        base = [(800 + rng.below(40), 100) for _ in range(60)]
        cand = [(b + (rng.below(21) - 10), n) for b, n in base]
        self.assertGreater(V.paired_bootstrap(cand, base, seed=3, replicates=2000).p_value, 0.05)

    def test_inputs_must_pair(self):
        with self.assertRaises(ValueError):
            V.paired_bootstrap([(1.0, 10)], [(1.0, 11)], 0, 100)
        with self.assertRaises(ValueError):
            V.paired_bootstrap([], [], 0, 100)

    def test_freeze_hash_depends_on_order_and_steps(self):
        a = V.freeze_hash([{"exact": "x", "steps": 1}, {"exact": "y", "steps": 2}])
        self.assertNotEqual(a, V.freeze_hash([{"exact": "y", "steps": 2}, {"exact": "x", "steps": 1}]))
        self.assertNotEqual(a, V.freeze_hash([{"exact": "x", "steps": 1}, {"exact": "y", "steps": 3}]))


if __name__ == "__main__":
    unittest.main()
