"""Genome schema, MAP-Elites descriptor and novelty gate (09 B.3.1, B.3.2; PG-01 to PG-05)."""

from __future__ import annotations

import copy
import time
import unittest

from _support import HAVE_NUMPY, small

from localrsi_pretrain_runner import genome as G


def codes(raw) -> set[str]:
    with unittest.TestCase().assertRaises(G.GenomeError) as ctx:
        G.validate(raw)
    return {f"{i.path}:{i.code}" for i in ctx.exception.issues}


class ValidationTest(unittest.TestCase):
    def test_defaults_are_valid_and_complete(self):
        g = G.default_genome()
        self.assertEqual(g["schema_version"], 1)
        for path, spec in G.FIELDS.items():
            section, name = path.split(".")
            self.assertEqual(g[section][name], spec.default if spec.kind != "float" else float(spec.default))

    def test_unknown_keys_rejected(self):
        self.assertIn("seed:unknown", codes({"seed": 1}))  # PG-05: the seed is not a genome field
        self.assertIn("arch.n_layers:unknown", codes({"arch": {"n_layers": 2}}))

    def test_every_issue_is_reported_at_once(self):
        found = codes({"arch": {"n_layer": 0, "activation": "tanh", "qk_norm": 1}, "optim": {"lr": "fast"}})
        self.assertEqual(
            found,
            {"arch.n_layer:range", "arch.activation:enum", "arch.qk_norm:type", "optim.lr:type"},
        )

    def test_types_are_strict(self):
        self.assertIn("arch.n_layer:type", codes({"arch": {"n_layer": True}}))  # bool is not int
        self.assertIn("arch.n_layer:type", codes({"arch": {"n_layer": 2.0}}))
        self.assertIn("optim.lr:non_finite", codes({"optim": {"lr": float("nan")}}))
        self.assertIn("optim.lr:range", codes({"optim": {"lr": 1.0}}))
        self.assertEqual(G.validate({"optim": {"weight_decay": 0}})["optim"]["weight_decay"], 0.0)

    def test_cross_field_rules(self):
        self.assertIn("arch.n_kv_head:gqa", codes({"arch": {"n_head": 4, "n_kv_head": 3}}))  # PG-01
        self.assertIn("arch.d_model:heads", codes({"arch": {"d_model": 130, "n_head": 4}}))  # PG-02
        self.assertIn(
            "arch.d_model:rope", codes({"arch": {"d_model": 60, "n_head": 4, "n_kv_head": 4}})
        )  # PG-03
        bad = {"schedule": {"name": "wsd", "warmup_frac": 0.5, "wsd_decay_frac": 0.6}}
        self.assertIn("schedule.wsd_decay_frac:schedule", codes(bad))  # PG-04

    def test_curriculum_is_normalized(self):
        g = G.validate({"data": {"curriculum": {"b": 3, "a": 1}}})
        self.assertEqual(g["data"]["curriculum"], {"a": 0.25, "b": 0.75})
        self.assertIn("data.curriculum:sum", codes({"data": {"curriculum": {"a": 0}}}))
        self.assertIn("data.curriculum:range", codes({"data": {"curriculum": {"a": -1}}}))
        self.assertIn("data.curriculum:type", codes({"data": {"curriculum": {}}}))

    def test_huge_finite_weights_are_a_valid_curriculum(self):
        # 11d, Medium: the weights were summed as floats, so two weights of 1e308 overflowed to
        # infinity. Any positive weight is enough, and the shares are exact.
        g = G.validate({"data": {"curriculum": {"a": 1e308, "b": 1e308}}})
        self.assertEqual(g["data"]["curriculum"], {"a": 0.5, "b": 0.5})
        g = G.validate({"data": {"curriculum": {"a": 1.7976931348623157e308, "b": 0, "c": 5e-324}}})
        self.assertEqual(g["data"]["curriculum"]["a"], 1.0)
        self.assertIn("data.curriculum:sum", codes({"data": {"curriculum": {"a": 0, "b": 0.0}}}))

    def test_canonical_genome_is_idempotent(self):
        # 11c Medium: 1,1,4 normalized to .166667,.166667,.666667, then .666666 on revalidation.
        g = G.validate({"data": {"curriculum": {"a": 1, "b": 1, "c": 4}}})
        units = {k: round(v * G.WEIGHT_UNITS) for k, v in g["data"]["curriculum"].items()}
        self.assertEqual(sum(units.values()), G.WEIGHT_UNITS)
        self.assertEqual(G.validate(g), g)
        self.assertEqual(G.fingerprint(G.validate(g)), G.fingerprint(g))
        import random

        rng = random.Random(7)
        for _ in range(300):
            n = rng.randint(1, G.MAX_DOMAINS)
            raw = {f"d{i}": rng.choice([0, rng.random(), rng.randint(1, 10**6), 1e-9, 1e9]) for i in range(n)}
            raw["d0"] = rng.random() + 1e-6  # never all zero
            once = G.validate({"data": {"curriculum": raw}})
            weights = once["data"]["curriculum"]
            self.assertEqual(sum(round(v * G.WEIGHT_UNITS) for v in weights.values()), G.WEIGHT_UNITS)
            self.assertEqual(G.validate(once), once, raw)
            self.assertEqual(G.fingerprint(G.validate(once)).exact, G.fingerprint(once).exact)


class DescriptorTest(unittest.TestCase):
    def test_attention_families(self):
        self.assertEqual(G.descriptor(small(arch={"n_kv_head": 4})).arch_family, "mha.gelu.qkn")
        self.assertEqual(G.descriptor(small(arch={"n_kv_head": 2})).arch_family, "gqa.gelu.qkn")
        mqa = small(arch={"n_kv_head": 1, "activation": "swiglu", "qk_norm": False})
        self.assertEqual(G.descriptor(mqa).arch_family, "mqa.swiglu")
        self.assertEqual(
            G.descriptor(small(optim={"name": "muon"}, schedule={"name": "wsd"})).optim_family, "muon.wsd"
        )

    def test_buckets_follow_the_formulas(self):
        g = G.default_genome()
        counts = G.param_counts(g)
        d = G.descriptor(g)
        self.assertEqual(
            counts["non_embedding"], 4 * (4 * 128 * 128 + 2 * 32 + 2 * 128 * 512 + 2 * 128) + 128
        )
        self.assertEqual(d.param_bucket, counts["non_embedding"].bit_length() - 1)
        self.assertEqual(d.throughput_bucket, G.flops_per_token(g).bit_length() - 1)
        bigger = G.validate({"arch": {"n_layer": 16}})
        self.assertGreater(G.descriptor(bigger).param_bucket, d.param_bucket)

    @unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
    def test_param_counts_match_the_reference_model(self):
        from localrsi_pretrain_runner.numpy_backend import NumpyTransformer

        for over in ({}, {"weight_tying": False}, {"activation": "swiglu", "n_kv_head": 1, "qk_norm": False}):
            g = small(arch=over)
            self.assertEqual(NumpyTransformer(g, 0).parameter_count(), G.param_counts(g)["total"], over)


class NoveltyTest(unittest.TestCase):
    def test_fingerprint_is_deterministic_and_order_free(self):
        raw = {"optim": {"lr": 0.002, "beta1": 0.85}, "arch": {"n_layer": 3}}
        shuffled = {"arch": {"n_layer": 3}, "optim": {"beta1": 0.85, "lr": 0.002}}
        self.assertEqual(G.fingerprint(G.validate(raw)), G.fingerprint(G.validate(shuffled)))
        self.assertEqual(len(G.fingerprint(G.validate(raw)).exact), 64)

    def test_inactive_fields_do_not_change_the_recipe(self):
        a = G.validate({"optim": {"name": "adamw", "muon_momentum": 0.9}})
        b = G.validate({"optim": {"name": "adamw", "muon_momentum": 0.6}})
        self.assertEqual(G.fingerprint(a).exact, G.fingerprint(b).exact)
        c = G.validate({"optim": {"name": "muon", "muon_momentum": 0.9}})
        d = G.validate({"optim": {"name": "muon", "muon_momentum": 0.6}})
        self.assertNotEqual(G.fingerprint(c).exact, G.fingerprint(d).exact)

    def test_gate_decisions(self):
        index = G.NoveltyIndex()
        base = small()
        fp = G.fingerprint(base)
        self.assertEqual(index.decide(fp, agent=1).verdict, "new")
        index.register(fp, owner=1, result={"bpb": 3.2})
        dup = index.decide(fp, agent=2)
        self.assertEqual((dup.verdict, dup.result), ("duplicate", {"bpb": 3.2}))
        # Same structure, lr inside the same half-octave: a near copy.
        near = G.fingerprint(small(optim={"lr": 0.0102}))
        self.assertNotEqual(near.exact, fp.exact)
        self.assertEqual(near.coarse, fp.coarse)
        self.assertEqual(index.decide(near, agent=2).verdict, "near")
        # The author may refine its own line after rung 0 (08 section 4.3).
        self.assertEqual(index.decide(near, agent=1, rung=0).verdict, "near")
        self.assertEqual(index.decide(near, agent=1, rung=1).verdict, "new")
        self.assertEqual(index.decide(near, agent=5, parents=(1,), rung=1).verdict, "new")
        # A structural change is new; so is a large numeric move.
        self.assertEqual(index.decide(G.fingerprint(small(arch={"n_layer": 2})), agent=2).verdict, "new")
        far = G.fingerprint(
            small(optim={"lr": 1e-4, "beta2": 0.99, "weight_decay": 0.4}, schedule={"warmup_frac": 0.3})
        )
        self.assertEqual(index.decide(far, agent=2).verdict, "new")

    def test_gate_is_fast(self):
        index = G.NoveltyIndex()
        genomes = []
        for i in range(300):
            raw = copy.deepcopy(small())
            raw["optim"]["lr"] = 1e-4 * (1 + i)
            raw["arch"]["n_layer"] = 1 + i % 8
            genomes.append(raw)
        for i, g in enumerate(genomes):
            index.register(G.fingerprint(g), owner=i)
        samples = []
        for g in genomes * 5:
            t0 = time.perf_counter()
            index.decide(G.fingerprint(g), agent=-1)
            samples.append(time.perf_counter() - t0)
        samples.sort()
        p50 = samples[len(samples) // 2]
        print(f"\nnovelty gate p50 {p50 * 1e6:.1f} us, p99 {samples[int(0.99 * len(samples))] * 1e6:.1f} us")
        # 09 NFR-041 targets 50 us; this bound only catches regressions on a loaded machine.
        self.assertLess(p50, 500e-6)


if __name__ == "__main__":
    unittest.main()
