"""The loss formulas in NumPy alone, so they are checked on every machine. Both training workers
carry this file."""

from __future__ import annotations

import importlib
import importlib.util
import json
import unittest
from pathlib import Path

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("needs numpy")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = next(p.name for p in ROOT.glob("localrsi_*") if (p / "reference.py").is_file())
reference = importlib.import_module(f"{PACKAGE}.reference")
FIXTURE = json.loads((ROOT.parent / "fixtures" / "loss_parity.json").read_text())


def fixture_tokens(case: dict) -> tuple:
    """The arguments of `reference.grpo`: the model's own tokens of all rows, in one list."""
    rows = FIXTURE["rows"]
    masks = [np.array(r["mask"]) for r in rows]
    lengths = [int(m.sum()) for m in masks]

    def own(key: str) -> np.ndarray:
        return np.concatenate([np.array(r[key])[m] for r, m in zip(rows, masks, strict=True)])

    budget = FIXTURE["token_budget"] if case["normalization"] == "dr_grpo" else None
    scale = np.repeat(reference.scales(lengths, budget), lengths)
    advantage = np.repeat([r["advantage"] for r in rows], lengths)
    return own("logp"), own("old"), own("ref"), advantage, scale, FIXTURE["clip"], case["beta"]


class Reference(unittest.TestCase):
    def test_tr_loss_parity(self):
        for case in FIXTURE["cases"]:
            loss, slope, kl = reference.grpo(*fixture_tokens(case))
            self.assertLess(abs(loss / case["loss"] - 1), 1e-12)
            self.assertLess(abs(kl.mean() / case["kl_mean"] - 1), 1e-12)
            np.testing.assert_allclose(slope, case["slope"], atol=1e-14)

    def test_tr31_by_its_definition(self):
        """`-sum(min(rho A, clip(rho) A) - beta (exp(d) - d - 1)) / scale`, written out token by
        token, without the code under test."""
        for case in FIXTURE["cases"]:
            given = fixture_tokens(case)
            total = 0.0
            for p, o, r, a, s in zip(*given[:5], strict=True):
                ratio = np.exp(p - o)
                clipped = min(max(ratio, 1 - FIXTURE["clip"]), 1 + FIXTURE["clip"])
                d = r - p
                total -= (min(ratio * a, clipped * a) - case["beta"] * (np.exp(d) - d - 1)) / s
            self.assertAlmostEqual(total, case["loss"], places=12)

    def test_the_slope_is_the_derivative(self):
        for case in FIXTURE["cases"]:
            given = fixture_tokens(case)
            _, slope, _ = reference.grpo(*given)
            h = 1e-6
            for t in range(len(slope)):
                step = np.zeros(len(slope))
                step[t] = h
                up = reference.grpo(given[0] + step, *given[1:])[0]
                down = reference.grpo(given[0] - step, *given[1:])[0]
                self.assertAlmostEqual((up - down) / (2 * h), slope[t], places=8)

    def test_rw10_no_length_bias(self):
        """At the start of training, a wrong answer gets the same push per token however long it
        is. Under GRPO the push fades as the answer grows."""

        def push(length: int, budget: int | None) -> float:
            p = np.full(length, -1.0)
            scale = np.repeat(reference.scales([length], budget), length)
            return reference.grpo(p, p, p, np.full(length, -1.0), scale, 0.2, 0.0)[1][0]

        self.assertEqual(push(10, 2048), push(1000, 2048))
        self.assertAlmostEqual(push(10, None) / push(1000, None), 100)

    def test_dpo_is_the_logistic_loss_of_the_margin(self):
        chosen, rejected = np.array([-10.0, -20.0]), np.array([-12.0, -15.0])
        zero = np.zeros(2)
        loss, up, down = reference.dpo(chosen, zero, rejected, zero, 0.1)
        margin = 0.1 * (chosen - rejected)
        self.assertAlmostEqual(loss, float(np.log1p(np.exp(-margin)).mean()))
        np.testing.assert_allclose(up, -0.1 / (1 + np.exp(margin)) / 2)
        np.testing.assert_allclose(down, -up)


if __name__ == "__main__":
    unittest.main()
