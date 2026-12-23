"""Shared fixtures. Tests run with `PYTHONPATH=workers/pretrain-runner` or from the package root."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from localrsi_pretrain_runner import corpus, eval_gate, genome  # noqa: E402
from localrsi_pretrain_runner._util import SplitMix64  # noqa: E402

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
REPO = ROOT.parent.parent

SMALL = {
    "arch": {"n_layer": 1, "d_model": 32, "n_head": 4, "n_kv_head": 2, "seq_len": 32, "mlp_ratio": 2.0},
    "optim": {"lr": 0.01},
    "schedule": {"warmup_frac": 0.1},
    "data": {"batch_size": 16},
}
WEAK = {
    "arch": {"n_layer": 1, "d_model": 32, "n_head": 4, "n_kv_head": 4, "seq_len": 32, "mlp_ratio": 2.0},
    "optim": {"lr": 0.0005},
    "data": {"batch_size": 16},
}


def small(**overrides: dict) -> dict:
    raw = {k: dict(v) for k, v in SMALL.items()}
    for section, values in overrides.items():
        raw.setdefault(section, {}).update(values)
    return genome.validate(raw)


def parts(seed: int = 3, documents: int = 120, size: int = 320) -> dict[str, list[eval_gate.Document]]:
    return eval_gate.split(corpus.synthetic(seed, documents, size), seed=7)


def backend() -> str:
    return "numpy" if HAVE_NUMPY else "python"


def sign_flip_p(deltas: list[float], method: str, replicates: int, seed: int) -> float:
    """The p-value a comparison's own `cluster_deltas` give, recounted without `eval_gate` in exact
    fractions (P5-C2a-fix3 #10). A sign pattern is as extreme as the observed one when the clusters
    it flips sum to at most zero. Exact: every pattern. Monte Carlo: the worker's own stream, where
    bit `j` of byte `k` of a replicate's words keeps the sign of cluster `8k + j`."""
    exact = [Fraction(d) for d in deltas]
    if method == "sign_flip_exact":
        hits = sum(
            sum((d for j, d in enumerate(exact) if mask >> j & 1), Fraction(0)) <= 0
            for mask in range(1 << len(exact))
        )
        return hits / (1 << len(exact))
    rng = SplitMix64.derive(seed, "sealed-sign-flip")
    hits = 0
    for _ in range(replicates):
        word = left = 0
        flipped = Fraction(0)
        for start in range(0, len(exact), 8):
            if left < 8:
                word, left = rng.next_u64(), 64
            flipped += sum((d for j, d in enumerate(exact[start : start + 8]) if not word >> j & 1), Fraction(0))
            word >>= 8
            left -= 8
        hits += flipped <= 0
    return (1 + hits) / (replicates + 1)
