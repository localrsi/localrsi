"""Template registry: every manifest validates, and `pretrain-research.yaml` equals the runner (PR-01)."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import unittest

from _support import REPO

from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner import genome as G

TEMPLATES = REPO / "templates"
NAMES = ("db-discovery", "classical-ml", "pretrain-research", "lora-research", "rl-env")


def load_validator():
    spec = importlib.util.spec_from_file_location("localrsi_template_validate", TEMPLATES / "validate.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless((TEMPLATES / "validate.py").exists(), "templates/ is not in this checkout")
class TemplateRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validate = load_validator()
        cls.pretrain = cls.validate.load_yaml(TEMPLATES / "pretrain-research.yaml")

    def test_validator_cli_accepts_all_five(self):
        out = subprocess.run(
            [sys.executable, str(TEMPLATES / "validate.py")], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        for name in NAMES:
            self.assertIn(f"{name}: ok", out.stdout)
        self.assertIn("5 templates, 0 invalid", out.stdout)

    def test_validator_api_reports_no_errors(self):
        results = self.validate.validate_all(TEMPLATES)
        self.assertEqual(sorted(results), sorted(NAMES))
        self.assertEqual({k: v for k, v in results.items() if v}, {})

    def test_genome_fields_equal_genome_py(self):
        fields = self.pretrain["genome"]["fields"]
        self.assertEqual(sorted(fields), sorted(G.FIELDS))
        for path, spec in G.FIELDS.items():
            row = fields[path]
            self.assertEqual(row["type"], spec.kind, path)
            if spec.kind == "weights":
                self.assertEqual(row["default"], spec.default, path)
                self.assertEqual(row["max_keys"], G.MAX_DOMAINS, path)
                continue
            self.assertEqual(row["default"], spec.default, path)
            if spec.kind in ("int", "float"):
                self.assertTrue(math.isclose(row["min"], spec.lo) and math.isclose(row["max"], spec.hi), path)
            if spec.kind == "enum":
                self.assertEqual(tuple(row["values"]), spec.values, path)
            self.assertEqual(bool(row.get("log", False)), spec.log, path)

    def test_reward_and_gate_constants_agree(self):
        verifier = self.pretrain["verifier"]
        self.assertEqual(
            verifier["reward"]["penalties"], {"integrity": V.PENALTY_INTEGRITY, "failure": V.PENALTY_FAILURE}
        )
        shares = {p["name"]: p["share"] for p in verifier["partitions"]}
        self.assertEqual(shares, {"fit": 45, "inner_holdout": 15, "sealed_vault": V.VAULT_PERCENT})
        classes = {g["id"]: g["class"] for g in verifier["hard_gates"]}
        self.assertEqual(
            [k for k, v in classes.items() if v == "integrity"], ["PE-01", "PE-02", "PE-03", "PE-04"]
        )
        self.assertEqual(self.pretrain["verifier"]["multiplicity"]["screen_cap"], 64)

    def test_rungs_and_ops_match_the_runner(self):
        from localrsi_pretrain_runner.runner import OPERATIONS

        lane = self.pretrain["action_lane"]
        self.assertEqual(sorted(lane["ops"]), sorted(OPERATIONS))
        self.assertEqual([r["wall_seconds"] for r in lane["rungs"]], [30, 300, 1200])
        self.assertEqual(lane["eta"], 3)
        novelty = self.pretrain["descriptor"]["novelty"]
        self.assertEqual((novelty["near_hamming"], novelty["scan_cap"]), (G.NEAR_HAMMING, G.SCAN_CAP))


if __name__ == "__main__":
    unittest.main()
