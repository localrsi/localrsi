"""Split, locks, contamination audit, BPB, assessment, the cluster test and the freeze manifest
(09 B.3.3 to B.3.5, and the regressions of `docs/sdlc/11c`)."""

from __future__ import annotations

import itertools
import json
import math
import threading
import time
import unittest
from dataclasses import replace
from fractions import Fraction

from _support import parts, sign_flip_p  # noqa: F401  (adds the package to sys.path)

from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner._util import SplitMix64, canonical_json

Doc = V.Document
HEX = "ab" * 32


def random_bytes(seed: int, n: int) -> bytes:
    rng = SplitMix64(seed)
    return bytes(rng.below(256) for _ in range(n))


def facts(**over) -> V.RunFacts:
    base = dict(
        status="ok", steps=10, tokens_seen=1000, tokens_per_step=100, step_tokens=100,
        wall_seconds=10.0, step_seconds=(0.5,) * 10, peak_memory_bytes=100, initial_loss=5.0,
        final_loss=3.0, losses=10,
    )  # fmt: skip
    base.update(over)
    return V.RunFacts(**base)


POLICY = V.Policy(wall_seconds=10.0, step_seconds_ceiling=1.0, memory_bytes_ceiling=1000)
GOOD = V.BpbResult(2.33, 2**2.33, 2.33 * math.log(2), 100)


class SplitTest(unittest.TestCase):
    def test_sixty_forty_by_document(self):
        docs = [Doc(f"doc-{i}", str(i).encode()) for i in range(4000)]
        got = V.split(docs, seed=11)
        sealed = len(got[V.SEALED]) / 4000
        inner = len(got[V.INNER]) / 4000
        self.assertAlmostEqual(sealed, 0.40, delta=0.03)
        self.assertAlmostEqual(inner, 0.15, delta=0.03)
        self.assertEqual(sum(len(v) for v in got.values()), 4000)

    def test_deterministic_and_seeded(self):
        docs = [Doc(f"d{i}", str(i).encode()) for i in range(300)]
        ids = lambda s: [d.doc_id for d in V.split(docs, s)[V.SEALED]]  # noqa: E731
        self.assertEqual(ids(1), ids(1))
        self.assertNotEqual(ids(1), ids(2))
        self.assertEqual(ids(1), [d.doc_id for d in V.split(list(reversed(docs)), 1)[V.SEALED]])

    def test_folds_rotate_inside_discovery_only(self):
        docs = [Doc(f"d{i}", str(i).encode()) for i in range(2000)]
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

    def test_identical_content_is_deduplicated_before_splitting(self):
        # 11c High: an exact copy under another ID could land on the other side of the Vault.
        docs = [Doc(f"copy-{i}", b"the same text") for i in range(50)] + [Doc("other", b"x")]
        kept, dropped = V.dedupe(docs)
        self.assertEqual([d.doc_id for d in kept], ["copy-0", "other"])
        self.assertEqual(len(dropped), 49)
        got = V.split(docs, seed=3)
        placed = [d for part in got.values() for d in part]
        self.assertEqual(sorted(d.doc_id for d in placed), ["copy-0", "other"])

    def test_fix3_12_one_component_that_split_into_twelve_stays_one_cluster_on_one_side(self):
        # P5-C2a-fix3 #12: twelve sources, each with its own text and one copy of a shared
        # paragraph, are one connected component. Dedupe ran first and dropped eleven copies, the
        # only links, so the Sealed test saw 12 clusters, and the split by ID spread them over all
        # three partitions. The same values are pinned in `corpus.rs`.
        docs = [
            Doc(f"text-{i:02d}", f"text of source {i}".encode(), group=f"source-{i:02d}") for i in range(12)
        ]
        docs += [Doc(f"copy-{i:02d}", b"one shared paragraph", group=f"source-{i:02d}") for i in range(12)]
        docs += [Doc(f"other-{i:02d}", f"an unrelated document {i}".encode()) for i in range(40)]
        component = {d.doc_id for d in docs if d.group}
        # The old order: drop the copies, then find clusters among what is left.
        old = [d for d in docs if d.doc_id in component - {f"copy-{i:02d}" for i in range(1, 12)}]
        self.assertEqual(V.source_clusters(old), 12)
        self.assertEqual({V.partition_of(d.doc_id, 1) for d in old}, set(V.PARTITIONS))

        kept, dropped = V.dedupe(docs)
        self.assertEqual(dropped, [f"copy-{i:02d}" for i in range(1, 12)])
        key = "c:09dfa1eb406568a519414ac2766b425062fac52f985e3a734cb32e37942107e7"
        self.assertEqual({d.group for d in kept if d.doc_id in component}, {key})
        self.assertEqual({d.group for d in kept if d.doc_id not in component}, {None})
        self.assertEqual(V.cluster_index(docs)["text-07"], key)
        self.assertEqual(V.source_clusters([d for d in kept if d.doc_id in component]), 1)

        for fold in range(4):
            got = V.split(docs, 1, fold)
            sides = {p for p, part in got.items() for d in part if d.doc_id in component}
            self.assertEqual(sides, {V.SEALED})
        got = V.split(docs, 1)
        self.assertEqual(V.source_clusters(got[V.SEALED]), 16)  # the component and 15 others
        self.assertEqual(len({V.cluster_index(got[V.SEALED])[i] for i in component - set(dropped)}), 1)
        locks = {p: V.lock(p, got[p]) for p in V.PARTITIONS}
        self.assertEqual(
            {p: (lk.documents, lk.bytes, lk.hash) for p, lk in locks.items()},
            {
                V.FIT: (14, 329, "1d3d37b54b3a1e0d95bbc55d454db1d00e3eb951d24b28d7d5a769515f5bd9fc"),
                V.INNER: (11, 263, "863396bb602ee8337f17df26389fd6bab5f961a1811ba75575b77eb020b83296"),
                V.SEALED: (28, 572, "0b25eb2c1f40f023bc855dbf9be94d28efd6415f27f31d804426ca8577b5a99f"),
            },
        )
        # The lock binds the membership: the Sealed documents with their sources' own group names,
        # which no longer join them, do not verify.
        named = {d.doc_id: d.group for d in docs}
        renamed = [replace(d, group=named[d.doc_id]) for d in got[V.SEALED]]
        self.assertEqual(V.verify_lock(locks[V.SEALED], renamed, V.SEALED), ["hash"])
        self.assertEqual(V.source_clusters(renamed), 15 + 12)


class LockTest(unittest.TestCase):
    def test_lock_detects_any_change(self):
        docs = [Doc("a", b"alpha"), Doc("b", b"beta")]
        lock = V.lock(V.SEALED, docs)
        self.assertEqual(lock.version, 2)
        self.assertEqual(V.verify_lock(lock, list(reversed(docs)), V.SEALED), [])
        self.assertEqual(V.verify_lock(lock, [Doc("a", b"alphA"), Doc("b", b"beta")], V.SEALED), ["hash"])
        self.assertIn("document_count", V.verify_lock(lock, docs[:1], V.SEALED))
        self.assertIn("hash", V.verify_lock(lock, [Doc("a", b"alpha"), Doc("c", b"beta")], V.SEALED))
        self.assertNotEqual(V.lock(V.INNER, docs).hash, lock.hash)  # bound to the partition name
        self.assertEqual(V.CorpusLock.from_dict(lock.as_dict()), lock)

    def test_the_source_group_is_bound(self):
        # 11d, High: a change of group identity changed the clusters but neither the lock nor the
        # freeze. A partition without groups keeps its old hash, so pinned splits stay valid.
        plain = [Doc("a", b"x"), Doc("b", b"y")]
        grouped = [Doc("a", b"x", group="s1"), Doc("b", b"y")]
        regrouped = [Doc("a", b"x", group="s2"), Doc("b", b"y")]
        hashes = {V.lock(V.SEALED, d).hash for d in (plain, grouped, regrouped)}
        self.assertEqual(len(hashes), 3)
        self.assertEqual(V.lock(V.SEALED, plain), V.lock(V.SEALED, [Doc("b", b"y"), Doc("a", b"x")]))
        frozen = [manifest(locks={**locks(), V.SEALED: V.lock(V.SEALED, d)}) for d in (grouped, regrouped)]
        self.assertNotEqual(V.freeze_hash(frozen[0]), V.freeze_hash(frozen[1]))

    def test_domain_is_bound(self):
        # 11c Medium: the domain steers the curriculum, so changing it must change the lock.
        a = V.lock(V.FIT, [Doc("a", b"alpha", "prose")])
        b = V.lock(V.FIT, [Doc("a", b"alpha", "records")])
        self.assertNotEqual(a.hash, b.hash)
        self.assertEqual(V.verify_lock(a, [Doc("a", b"alpha", "records")], V.FIT), ["hash"])

    def test_a_lock_of_another_partition_is_refused(self):
        # 11c Medium: an inner-holdout lock presented as the Sealed lock verified against equal bytes.
        docs = [Doc("a", b"alpha"), Doc("b", b"beta")]
        inner_lock = V.lock(V.INNER, docs)
        problems = V.verify_lock(inner_lock, docs, V.SEALED)
        self.assertIn("partition", problems)
        self.assertIn("hash", problems)

    def test_duplicate_ids_are_refused(self):
        twice = [Doc("a", b"1"), Doc("a", b"2")]
        with self.assertRaises(V.LockError):
            V.lock(V.FIT, twice)
        self.assertEqual(V.verify_lock(V.lock(V.FIT, twice[:1]), twice, V.FIT), ["duplicate_id"])

    def test_parsing_is_strict(self):
        good = V.lock(V.FIT, [Doc("a", b"alpha")]).as_dict()
        bad = [
            {k: v for k, v in good.items() if k != "version"},  # a version-1 lock
            {**good, "version": 1},
            {**good, "version": True},
            {**good, "documents": True},
            {**good, "bytes": -1},
            {**good, "partition": "discovery"},
            {**good, "hash": good["hash"].upper()},
            {**good, "extra": 1},
            [],
        ]
        for raw in bad:
            with self.assertRaises(V.LockError, msg=raw):
                V.CorpusLock.from_dict(raw)


class OverlapTest(unittest.TestCase):
    def test_clean_corpora_pass(self):
        train = [Doc(f"t{i}", random_bytes(i, 2000)) for i in range(5)]
        evaluation = [Doc(f"e{i}", random_bytes(100 + i, 1000)) for i in range(3)]
        report = V.audit_overlap(train, evaluation)
        self.assertEqual((report.contaminated_bytes, report.fraction, report.empty), (0, 0.0, False))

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

    def test_each_posting_list_is_processed_once(self):
        # 11c Medium: one repeated window with thousands of postings, matched at every train
        # position, used to be re-added each time (about 10^9 set updates here).
        evaluation = [Doc("e", b"a" * 200_000)]
        train = [Doc("t", b"a" * 200_001)]  # not a duplicate document: every window matches
        started = time.perf_counter()
        report = V.audit_overlap(train, evaluation)
        self.assertLess(time.perf_counter() - started, 5.0)
        self.assertEqual(report.shared_windows, 4000)
        self.assertEqual(report.contaminated_bytes, 200_000)

    def test_an_empty_side_is_never_clean(self):
        self.assertTrue(V.audit_overlap([], [Doc("e", b"x" * 100)]).empty)
        self.assertTrue(V.audit_overlap([Doc("t", b"x" * 100)], []).empty)
        self.assertIn("audit_empty", V.assess(facts(), GOOD, POLICY, 2.4, V.OverlapReport(50, 0)).integrity)

    def test_cancel_stops_the_audit(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(V.Cancelled):
            V.audit_overlap(
                [Doc("t", random_bytes(1, 5000))], [Doc("e", random_bytes(2, 5000))], cancel=cancel
            )

    def test_all_three_pairs_are_audited(self):
        # 11c High: an exact inner-holdout copy under another Sealed ID passed both old audits.
        fit = [Doc("f", random_bytes(1, 600))]
        inner = [Doc("i", random_bytes(2, 600))]
        sealed = [Doc("s", inner[0].data), Doc("s2", random_bytes(3, 600))]
        reports = V.audit_partitions({V.FIT: fit, V.INNER: inner, V.SEALED: sealed})
        self.assertEqual(
            sorted(reports), ["fit:inner_holdout", "fit:sealed_vault", "inner_holdout:sealed_vault"]
        )
        self.assertEqual(reports["fit:inner_holdout"].contaminated_bytes, 0)
        self.assertEqual(reports["fit:sealed_vault"].contaminated_bytes, 0)
        self.assertEqual(reports["inner_holdout:sealed_vault"].duplicate_documents, ["s"])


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

    def test_bpb_is_never_negative(self):
        # 11c Medium: bits_per_byte([5e-10], 1) used to accept a negative BPB.
        self.assertIn("probability_above_one", V.bits_per_byte([5e-10], 1).problems)
        noise = V.bits_per_byte([1e-13, 0.0, -0.0, 1e-12], 4)
        self.assertTrue(noise.valid)
        self.assertEqual(noise.bpb, 0.0)
        self.assertEqual(math.copysign(1.0, noise.bpb), 1.0)
        self.assertIn("probability_above_one", V.bits_per_byte([-1.0, 2e-12], 2).problems)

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
        for bad in (0, -1, True, 1.5, V.MAX_EVAL_WINDOW + 1):
            with self.assertRaises(ValueError):
                V.eval_windows(docs, bad)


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
            # P5-C2a-fix4 #11: fewer tokens than the batch holds are under-reported, not honest.
            ({"tokens_per_step": 50, "tokens_seen": 500}, "accounting_batch"),
            ({"step_seconds": (0.5,) * 9}, "accounting_steps"),
            ({"wall_seconds": 1.0}, "accounting_wall_clock"),
        ]:
            self.assertIn(code, V.assess(facts(**over), GOOD, POLICY, 2.4).integrity, code)

    def test_a_non_finite_initial_loss_fails(self):
        # 11d, Medium: only the final loss was checked; a NaN first loss passed every gate.
        for initial in (math.nan, math.inf):
            verdict = V.assess(facts(initial_loss=initial), GOOD, POLICY, None)
            self.assertEqual(verdict.verdict, "failed")
            self.assertIn("non_finite_loss", verdict.failures)
            self.assertIsNone(verdict.as_dict()["bpb"])

    def test_losses_that_rise_fail_on_every_path(self):
        # 11d, High: injected losses [1, 2, 2, 2, 2] (first 1, mean of the last five 2) were
        # certifiable on the Sealed replay, which never assessed the run. `assess` refuses them,
        # and the gate now runs it on the replay as well (`test_anti_cheating`).
        verdict = V.assess(facts(initial_loss=1.0, final_loss=2.0), GOOD, POLICY, None)
        self.assertEqual(verdict.verdict, "failed")
        self.assertIn("diverged", verdict.failures)

    def test_failure_gates(self):
        for over, code in [
            ({"final_loss": 7.6}, "diverged"),
            ({"status": "oom"}, "memory_ceiling"),
            ({"wall_seconds": 10.6, "step_seconds": (1.0,) * 10}, "wall_clock"),
            ({"status": "wall_clock"}, "wall_clock"),
            ({"step_seconds": (0.5,) * 9 + (1.5,)}, "step_time"),
            ({"steps": 0, "tokens_seen": 0, "losses": 0, "step_seconds": ()}, "no_steps"),
            ({"non_finite_grads": 1}, "non_finite_grad"),
        ]:
            a = V.assess(facts(**over), GOOD, POLICY, 2.4)
            self.assertEqual((a.verdict, a.reward), ("failed", V.PENALTY_FAILURE), code)
            self.assertIn(code, a.failures)
        self.assertEqual(V.assess(facts(wall_seconds=10.4), GOOD, POLICY, 2.4).verdict, "accepted")

    def test_every_measured_scalar_is_checked(self):
        # 11c Medium: direct assess() with a NaN wall time returned `accepted` and reward 0.583.
        for over, code in [
            ({"wall_seconds": math.nan}, "measurement_wall_seconds"),
            ({"wall_seconds": math.inf}, "measurement_wall_seconds"),
            ({"wall_seconds": -1.0}, "measurement_wall_seconds"),
            ({"step_seconds": (0.5,) * 9 + (math.nan,)}, "measurement_step_seconds"),
            ({"step_seconds": (0.5,) * 9 + (-0.5,)}, "measurement_step_seconds"),
            ({"peak_memory_bytes": -1}, "measurement_peak_memory_bytes"),
            ({"peak_memory_bytes": 1.5}, "measurement_peak_memory_bytes"),
            ({"steps": True}, "measurement_steps"),
            ({"non_finite_grads": -1}, "measurement_non_finite_grads"),
        ]:
            a = V.assess(facts(**over), GOOD, POLICY, 2.4)
            self.assertEqual((a.verdict, a.reward), ("rejected_integrity", V.PENALTY_INTEGRITY), over)
            self.assertIn(code, a.integrity, over)

    def test_bpb_is_checked_independently_of_problems(self):
        for bad in (math.nan, math.inf, -0.5):
            a = V.assess(facts(), V.BpbResult(bad, 1.0, 1.0, 100), POLICY, 2.4)
            self.assertEqual(a.verdict, "rejected_integrity", bad)
            self.assertIn("eval_bpb_invalid", a.integrity)

    def test_non_finite_eval_probabilities_are_integrity(self):
        # 11c Medium (PE-03): NaN log-probabilities scored -0.1 instead of -0.2.
        evaluation = V.bits_per_byte([-1.0] * 99 + [math.nan], 100)
        a = V.assess(facts(), evaluation, POLICY, 2.4)
        self.assertEqual((a.verdict, a.reward), ("rejected_integrity", V.PENALTY_INTEGRITY))
        self.assertIn("eval_non_finite_logprob", a.integrity)

    def test_only_an_accepted_run_exposes_a_rankable_bpb(self):
        # 11c High: a failed run kept its BPB, and ranking by BPB alone advanced it.
        failed = V.assess(facts(status="oom"), GOOD, POLICY, 2.4).as_dict()
        self.assertEqual(failed["verdict"], "failed")
        self.assertIsNone(failed["bpb"])
        self.assertEqual(failed["measured_bpb"], 2.33)
        self.assertEqual(V.assess(facts(), GOOD, POLICY, 2.4).as_dict()["bpb"], 2.33)

    def test_contamination_tolerance(self):
        report = V.OverlapReport(ngram=50, eval_bytes=100_000, train_bytes=100_000, contaminated_bytes=50)
        self.assertIn("contamination", V.assess(facts(), GOOD, POLICY, 2.4, report).integrity)
        lenient = V.Policy(10.0, 1.0, 1000, max_contaminated_fraction=0.001)
        self.assertEqual(V.assess(facts(), GOOD, lenient, 2.4, report).verdict, "accepted")


# ---- the Sealed cluster test ----------------------------------------------------------------


def clusters(bits: list[float], sizes: list[int] | None = None) -> V.ClusterScores:
    sizes = sizes or [100] * len(bits)
    return V.ClusterScores(tuple(f"k{i:05d}" for i in range(len(bits))), tuple(bits), tuple(sizes))


def paired(diffs: list[float], sizes: list[int] | None = None, base: float = 800.0):
    """Baseline and candidate cluster scores whose differences are `diffs`."""
    baseline = clusters([base + 50.0 * i for i in range(len(diffs))], sizes)
    candidate = clusters([b - d for b, d in zip(baseline.bits, diffs, strict=True)], sizes)
    return candidate, baseline


def brute_force_p(diffs: list[float]) -> Fraction:
    exact = [Fraction(d) for d in diffs]
    total = sum(exact)
    hits = sum(
        1
        for signs in itertools.product((1, -1), repeat=len(exact))
        if sum(s * d for s, d in zip(signs, exact, strict=True)) >= total
    )
    return Fraction(hits, 2 ** len(exact))


class ClusterTest(unittest.TestCase):
    def test_one_cluster_is_never_significant(self):
        # 11c High: one 320-byte Sealed document gave p = 0.0001 for any positive improvement.
        doc = Doc("only", random_bytes(1, 320))
        base = V.cluster_scores([doc], [-6.0] * 320)
        cand = V.cluster_scores([doc], [-5.0] * 320)
        result = V.paired_cluster_test(cand, base, seed=1)
        self.assertEqual((result.status, result.p_value, result.clusters), ("insufficient_clusters", 1.0, 1))
        self.assertIsNone(result.ci_low)
        self.assertGreater(result.delta_bpb, 0)

    def test_four_identical_gains_are_not_significant(self):
        # 11c High: four equal positive differences gave p = 1/10001 under the bootstrap.
        cand, base = paired([60.0] * 4)
        self.assertEqual(V.paired_cluster_test(cand, base, seed=1).p_value, 1.0)
        cand, base = paired([60.0] * 8)
        eight = V.paired_cluster_test(cand, base, seed=1)
        self.assertEqual((eight.status, eight.method), ("tested", "sign_flip_exact"))
        self.assertEqual(eight.p_value, 1 / 256)  # only the observed sign pattern is as extreme

    def test_exact_test_equals_brute_force(self):
        rng = SplitMix64(17)
        for trial in range(25):
            g = 8 + trial % 5
            diffs = [(rng.random() - 0.4) * 10 ** (rng.below(5) - 2) for _ in range(g)]
            if trial % 4 == 0:
                diffs[1] = diffs[0]  # ties are exact, not rounded
            cand, base = paired(diffs)
            got = V.paired_cluster_test(cand, base, seed=trial).p_value
            used = [math.fsum([b, -c]) for b, c in zip(base.bits, cand.bits, strict=True)]
            self.assertEqual(Fraction(got), brute_force_p(used), trial)

    def test_clear_win_is_significant_and_reproducible(self):
        rng = SplitMix64(1)
        diffs = [60.0 + rng.below(10) for _ in range(60)]
        cand, base = paired(diffs)
        a = V.paired_cluster_test(cand, base, seed=9, settings=V.TestSettings(replicates=1999))
        self.assertEqual(
            a, V.paired_cluster_test(cand, base, seed=9, settings=V.TestSettings(replicates=1999))
        )
        self.assertEqual(a.method, "sign_flip_monte_carlo")
        self.assertGreater(a.delta_bpb, 0)
        self.assertGreater(a.ci_low, 0)
        self.assertAlmostEqual(a.p_value, 1 / 2000)

    def test_no_difference_is_not_significant(self):
        rng = SplitMix64(2)
        diffs = [float(rng.below(21) - 10) for _ in range(60)]
        cand, base = paired(diffs)
        self.assertGreater(V.paired_cluster_test(cand, base, seed=3).p_value, 0.05)

    def test_a_worse_candidate_is_never_significant(self):
        cand, base = paired([-5.0] * 40)
        result = V.paired_cluster_test(cand, base, seed=3)
        self.assertLess(result.delta_bpb, 0)
        self.assertEqual(result.p_value, 1.0)

    def test_null_calibration(self):
        """Monte Carlo check of the type-I error at alpha = 0.05 across numbers of clusters, cluster
        sizes and symmetric null distributions (normal, heavy-tailed, discrete, with exact zeros).
        Each rate must stay below 0.05 plus three binomial standard errors, and the pooled rate below
        0.05 plus two; the exact branch's size is also checked over every sign pattern."""
        alpha = 0.05
        rng = SplitMix64(2026)

        def draw(kind: int) -> float:
            if kind == 0:
                return rng.normal()
            if kind == 1:  # Laplace: heavy tails
                u = rng.random() - 0.5
                return -math.copysign(1.0, u) * math.log(1 - 2 * abs(u) + 1e-300)
            if kind == 2:
                return float(rng.below(5) - 2)  # discrete, with ties and zeros
            return rng.normal() * (10.0 if rng.below(10) == 0 else 0.1)  # scale mixture

        pooled_hits = pooled_trials = 0
        for g, trials, replicates in (
            (8, 1200, 0),
            (12, 1200, 0),
            (16, 800, 0),
            (17, 800, 199),
            (40, 600, 199),
        ):
            settings = V.TestSettings(replicates=max(replicates, 99), ci_replicates=99)
            hits = 0
            for t in range(trials):
                sizes = [50 + rng.below(400) for _ in range(g)]
                diffs = [draw(t % 4) * n / 10.0 for n in sizes]
                cand, base = paired(diffs, sizes)
                hits += V.paired_cluster_test(cand, base, seed=t, settings=settings).p_value <= alpha
            rate = hits / trials
            se = math.sqrt(alpha * (1 - alpha) / trials)
            self.assertLessEqual(rate, alpha + 3 * se, f"G={g}: type-I error {rate:.4f}")
            pooled_hits += hits
            pooled_trials += trials
        pooled = pooled_hits / pooled_trials
        print(f"\nsign-flip null calibration: pooled type-I error {pooled:.4f} over {pooled_trials} tests")
        self.assertLessEqual(pooled, alpha + 2 * math.sqrt(alpha * (1 - alpha) / pooled_trials))
        # Exact size of the exact branch for one draw: the share of sign patterns with p <= alpha.
        magnitudes = [abs(rng.normal()) + 0.01 for _ in range(10)]
        rejected = 0
        for signs in itertools.product((1, -1), repeat=10):
            cand, base = paired([s * m for s, m in zip(signs, magnitudes, strict=True)])
            rejected += V.paired_cluster_test(cand, base, seed=0).p_value <= alpha
        self.assertLessEqual(rejected / 2**10, alpha)

    def test_confidence_interval_coverage(self):
        rng = SplitMix64(4)
        covered = trials = 0
        for t in range(150):
            g = 24
            sizes = [100 + rng.below(300) for _ in range(g)]
            diffs = [n * (0.2 + 0.3 * rng.normal()) for n in sizes]  # true pooled gain 0.2 bit/byte
            cand, base = paired(diffs, sizes)
            result = V.paired_cluster_test(
                cand, base, seed=t, settings=V.TestSettings(replicates=99, ci_replicates=400)
            )
            covered += result.ci_low <= 0.2 <= result.ci_high
            trials += 1
        self.assertGreaterEqual(covered / trials, 0.88)

    def test_copies_and_source_groups_are_one_cluster(self):
        docs = [Doc("a", b"same text"), Doc("b", b"same text"), Doc("c", b"other", group="g1"),
                Doc("d", b"more", group="g1")]  # fmt: skip
        logp = [-1.0] * sum(len(d.data) for d in docs)
        scores = V.cluster_scores(docs, logp)
        self.assertEqual(len(scores.keys), 2)
        self.assertEqual(sorted(scores.sizes), [9, 18])
        with self.assertRaises(ValueError):
            V.cluster_scores(docs, logp[:-1])

    def test_twelve_copies_in_twelve_groups_are_one_cluster(self):
        # 11d, High: clusters were content OR group, not their connected components, so twelve
        # copies of one document under twelve source groups became twelve clusters and p < 1.
        docs = [Doc(f"copy-{i:02d}", b"one and the same text", group=f"g{i}") for i in range(12)]
        self.assertEqual(V.source_clusters(docs), 1)
        self.assertEqual(len(set(V.cluster_index(docs).values())), 1)
        n = sum(len(d.data) for d in docs)
        result = V.paired_cluster_test(
            V.cluster_scores(docs, [-5.0] * n), V.cluster_scores(docs, [-6.0] * n), seed=1
        )
        self.assertEqual((result.status, result.p_value, result.clusters), ("insufficient_clusters", 1.0, 1))
        # Content joins a to b, the group joins b to c: one component. d stays apart.
        chain = [
            Doc("a", b"text"),
            Doc("b", b"text", group="s"),
            Doc("c", b"else", group="s"),
            Doc("d", b"x"),
        ]
        index = V.cluster_index(chain)
        self.assertEqual(len({index["a"], index["b"], index["c"]}), 1)
        self.assertNotEqual(index["a"], index["d"])
        self.assertEqual(V.source_clusters(chain), 2)

    def test_a_group_is_a_non_empty_bounded_name(self):
        self.assertIsNone(V.check_group(None))
        self.assertEqual(V.check_group("source"), "source")
        for bad in ("", "g" * (V.MAX_GROUP_BYTES + 1), 5, b"bytes"):
            with self.assertRaises(ValueError):
                V.check_group(bad)

    def test_clusters_are_merged_above_the_cap(self):
        cand, base = paired([1.0] * 600)
        result = V.paired_cluster_test(
            cand, base, seed=1, settings=V.TestSettings(replicates=99, ci_replicates=99)
        )
        self.assertEqual((result.clusters, result.source_clusters), (V.MAX_CLUSTERS, 600))

    def test_inputs_must_pair(self):
        with self.assertRaises(ValueError):
            V.paired_cluster_test(clusters([1.0] * 8), clusters([1.0] * 8, [99] * 8), 0)
        with self.assertRaises(ValueError):
            V.paired_cluster_test(clusters([1.0] * 8), clusters([1.0] * 9), 0)

    def test_the_floor_of_eight_clusters_cannot_be_lowered(self):
        for over in (
            {"min_clusters": 4},
            {"replicates": 10},
            {"max_clusters": 4},
            {"exact_max_clusters": 30},
        ):
            with self.assertRaises(ValueError, msg=over):
                V.TestSettings(**over)

    def test_cancel_stops_the_test(self):
        cancel = threading.Event()
        cancel.set()
        cand, base = paired([1.0] * 40)
        with self.assertRaises(V.Cancelled):
            V.paired_cluster_test(cand, base, seed=1, cancel=cancel)

    def test_fix3_10_the_comparison_carries_bounded_deltas_that_reproduce_p(self):
        # P5-C2a-fix3 #10: the core took the sign-flip p-value on trust. The comparison now carries
        # its merged per-cluster differences, at most `max_clusters` finite floats in the order the
        # test used them, and its counts, effect and p-value follow from those alone.
        rng = SplitMix64(23)
        settings = V.TestSettings(replicates=999, ci_replicates=99)
        methods = set()
        for g, seed in ((5, 1), (9, 2), (12, 3), (40, 4), (600, 5)):
            diffs = [[0.0, 2.5, -2.5, (rng.random() - 0.4) * 10][i % 4] for i in range(g)]
            sizes = [50 + rng.below(400) for _ in range(g)]
            cand, base = paired(diffs, sizes)
            result = V.paired_cluster_test(cand, base, seed=seed, settings=settings)
            out = json.loads(canonical_json(result.as_dict()))  # the bytes the receipt hashes
            deltas = out["cluster_deltas"]
            self.assertEqual(len(deltas), out["clusters"])
            self.assertEqual(len(deltas), min(g, V.MAX_CLUSTERS))
            self.assertTrue(all(isinstance(d, float) and math.isfinite(d) for d in deltas))
            self.assertEqual(out["positive_clusters"], sum(d > 0 for d in deltas))
            self.assertEqual(out["nonzero_clusters"], sum(d != 0 for d in deltas))
            self.assertLess(out["nonzero_clusters"], len(deltas))  # the zero clusters are kept
            self.assertEqual(out["delta_bpb"], math.fsum(deltas) / sum(sizes))
            methods.add(out["method"])
            if out["status"] != "tested":
                self.assertEqual(out["p_value"], 1.0)
                continue
            want = sign_flip_p(deltas, out["method"], out["replicates"], seed)
            self.assertEqual(out["p_value"], want, g)
            if out["method"] == "sign_flip_exact":
                self.assertEqual(Fraction(out["p_value"]), brute_force_p(deltas), g)
        self.assertEqual(methods, {None, "sign_flip_exact", "sign_flip_monte_carlo"})


# ---- the freeze manifest --------------------------------------------------------------------


def locks() -> dict[str, V.CorpusLock]:
    return {p: V.lock(p, [Doc(f"{p}-doc", p.encode())]) for p in V.PARTITIONS}


def manifest(**over) -> dict:
    args = dict(
        finalists=[V.FrozenRun("cd" * 32, 15, 15)],
        baseline=V.FrozenRun(HEX, 15, 15),
        locks=locks(),
        seed=4,
        backend="python",
    )
    args.update(over)
    return V.freeze_manifest(**args)


class FreezeTest(unittest.TestCase):
    def test_manifest_is_plain_integers_and_strings(self):
        m = manifest()
        V.validate_manifest(m)

        def walk(value):
            if isinstance(value, dict):
                for v in value.values():
                    walk(v)
            elif isinstance(value, list):
                for v in value:
                    walk(v)
            else:
                self.assertTrue(value is None or type(value) in (int, str), value)

        walk(m)  # no floats, so Rust and Python serialize it to the same canonical bytes
        self.assertEqual(V.freeze_hash(json.loads(canonical_json(m))), V.freeze_hash(m))

    def test_every_setting_is_in_the_hash(self):
        # 11c High: changing the baseline steps from 15 to 1 kept the same freeze hash.
        h = V.freeze_hash(manifest())
        changed = [
            manifest(baseline=V.FrozenRun(HEX, 1, 15)),
            manifest(baseline=V.FrozenRun(HEX, 15, 30)),
            manifest(finalists=[V.FrozenRun("cd" * 32, 14, 15)]),
            manifest(seed=5),
            manifest(backend="numpy"),
            manifest(eval_window=64),
            manifest(test=V.TestSettings(replicates=999)),
            manifest(memory_bytes_max=1 << 30),
            manifest(wall_seconds_max=600),
            manifest(step_milliseconds_max=2_500),
            manifest(correction="holm"),
            manifest(correction="by"),
            manifest(alpha="0.01"),
            manifest(locks={**locks(), V.FIT: V.lock(V.FIT, [Doc("fit-doc", b"fit", "prose")])}),
        ]
        hashes = [V.freeze_hash(m) for m in changed]
        self.assertNotIn(h, hashes)
        self.assertEqual(len(set(hashes)), len(hashes))

    def test_the_step_ceiling_and_the_correction_are_frozen(self):
        # 11d: the replay ran with an infinite step ceiling. 11e: BH was applied whatever the run
        # asked for. Both are in the manifest, validated and read back by the gate.
        frozen = V.validate_manifest(manifest(step_milliseconds_max=2_500, correction="holm", alpha="0.01"))
        self.assertEqual(frozen.step_milliseconds_max, 2_500)
        self.assertEqual(frozen.step_seconds_max, 2.5)
        self.assertEqual((frozen.multiplicity, frozen.alpha), ("holm", 0.01))
        self.assertEqual(V.CORRECTIONS, ("bh", "by", "holm"))
        with self.assertRaises(V.ManifestError):
            manifest(correction="none")

    def test_manifest_is_strict(self):
        good = manifest()
        bad = [
            {**good, "extra": 1},
            {**good, "backend": "auto"},
            {**good, "seed": -1},
            {**good, "seed": True},
            {**good, "finalists": []},
            {**good, "finalists": good["finalists"] * 2},
            {**good, "audit": {**good["audit"], "ngram_bytes": 64}},
            {**good, "audit": {**good["audit"], "ngram_bytes": 50.0}},  # equal in Python, not in the hash
            {**good, "audit": {**good["audit"], "max_contaminated_ppm": False}},
            {**good, "audit": {**good["audit"], "max_contaminated_ppm": 1000}},
            {**good, "audit": {**good["audit"], "pairs": good["audit"]["pairs"][:2]}},
            {**good, "test": {**good["test"], "min_clusters": 1}},
            {**good, "test": {**good["test"], "ci_level_pct": 95.0}},
            {**good, "eval": {"protocol": V.EVAL_PROTOCOL, "window": 0}},
            {**good, "locks": {**good["locks"], V.SEALED: good["locks"][V.INNER]}},  # wrong slot
            {**good, "baseline": {**good["baseline"], "steps": 0}},
            {**good, "schema": "localrsi.pretrain.freeze.v1"},
            {**good, "limits": {**good["limits"], "step_milliseconds_max": 0}},
            {**good, "limits": {**good["limits"], "step_milliseconds_max": 10**10 + 1}},
            {**good, "limits": {**good["limits"], "step_milliseconds_max": True}},
            {**good, "limits": {k: v for k, v in good["limits"].items() if k != "step_milliseconds_max"}},
            {**good, "multiplicity": {"method": "bonferroni", "alpha": "0.05"}},
            {**good, "multiplicity": {"method": "bh", "alpha": 0.05}},
            {**good, "multiplicity": {"method": "bh", "alpha": "1"}},
            {**good, "multiplicity": {"method": "bh", "alpha": "0"}},
            {**good, "multiplicity": {"method": "bh", "alpha": "nan"}},
            {**good, "multiplicity": {"method": "bh", "alpha": "0.05", "extra": 1}},
            {**good, "multiplicity": {"method": "bh"}},
        ]
        for raw in bad:
            with self.assertRaises(V.ManifestError):
                V.validate_manifest(raw)


if __name__ == "__main__":
    unittest.main()
