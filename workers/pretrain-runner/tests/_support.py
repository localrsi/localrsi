"""Shared fixtures. Tests run with `PYTHONPATH=workers/pretrain-runner` or from the package root."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from localrsi_pretrain_runner import corpus, eval_gate, genome  # noqa: E402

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
