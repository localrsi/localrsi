"""Writes `loss_parity.json`: one fixed batch, with the loss and its gradient from the NumPy
reference. Rust, NumPy, MLX and PyTorch are tested against it (`tr_loss_parity`).

    python3 workers/fixtures/make_loss_parity.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rlvr-mlx"))

from localrsi_rlvr_mlx import reference
from localrsi_rlvr_mlx.protocol import hash_parts

random = np.random.default_rng(20)
CLIP, BUDGET = 0.2, 64
rows = []
for length, advantage in [(12, 1.3), (30, -0.8), (5, 0.4), (21, -1.7), (9, 0.0)]:
    logp = -random.exponential(1.0, length)
    # Three turns: what the model wrote, what a tool answered, what the model wrote.
    mask = np.ones(length, dtype=bool)
    mask[length // 3 : length // 2 + 1] = False
    old = logp + random.normal(0, 0.15, length)
    ref = logp + random.normal(0, 0.2, length)
    rows.append((logp.round(6), old.round(6), ref.round(6), mask, advantage))

cases = []
for name, budget in [("dr_grpo", BUDGET), ("grpo", None)]:
    for beta in (0.0, 0.02):
        own = [r[3] for r in rows]
        flat = [np.concatenate([r[i][m] for r, m in zip(rows, own)]) for i in range(3)]
        lengths = [int(m.sum()) for m in own]
        scale = reference.scales(lengths, budget)
        loss, slope, kl = reference.grpo(
            *flat, np.repeat([r[4] for r in rows], lengths), np.repeat(scale, lengths), CLIP, beta
        )  # fmt: skip
        cases.append(
            {
                "normalization": name,
                "beta": beta,
                "loss": loss,
                "kl_mean": float(kl.mean()),
                "slope": slope.tolist(),
            }
        )

out = {
    "about": "workers/fixtures/make_loss_parity.py; slopes cover the model tokens, row by row",
    "clip": CLIP,
    "token_budget": BUDGET,
    "rows": [
        {
            "logp": r[0].tolist(),
            "old": r[1].tolist(),
            "ref": r[2].tolist(),
            "mask": r[3].tolist(),
            "advantage": r[4],
        }
        for r in rows
    ],
    "cases": cases,
    "adapter_hash_of_abc": hash_parts("localrsi.adapter.v1", [b"abc"]),
}
(HERE / "loss_parity.json").write_text(json.dumps(out, indent=1) + "\n")
