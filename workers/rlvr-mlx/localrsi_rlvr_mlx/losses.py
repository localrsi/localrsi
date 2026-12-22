"""The GRPO, Dr. GRPO and DPO losses in MLX (`docs/sdlc/05`, 10.3 and 10.4).

Written here and not taken from a library: library trainers were found to ignore the options that
make the difference (TR-32). `reference.py` has the same formulas in NumPy.
"""

from __future__ import annotations

import mlx.core as mx


def grpo_loss(
    logp: mx.array,
    old: mx.array,
    ref: mx.array,
    advantage: mx.array,
    scale: mx.array,
    clip: float,
    beta: float,
) -> tuple[mx.array, mx.array]:
    """TR-31 over a flat list of model tokens. Returns the loss and the KL term of each token.

    `scale` is `B T_max` for Dr. GRPO, and `B` times the length of the answer for GRPO.
    """
    ratio = mx.exp(logp - old)
    clipped = mx.clip(ratio, 1.0 - clip, 1.0 + clip)
    surrogate = mx.minimum(ratio * advantage, clipped * advantage)
    d = ref - logp
    kl = mx.expm1(d) - d
    return -mx.sum((surrogate - beta * kl) / scale), kl


def dpo_loss(up: mx.array, down: mx.array, beta: float) -> mx.array:
    """`up` and `down`: gains of the chosen and the rejected answer over the frozen reference."""
    return mx.mean(mx.logaddexp(mx.array(0.0), -beta * (up - down)))
