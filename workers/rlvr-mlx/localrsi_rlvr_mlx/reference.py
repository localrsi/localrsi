"""The training losses in NumPy, with their gradients (`docs/sdlc/05`, 10.3 and 10.4).

This is the definition that the MLX, PyTorch and Rust versions are compared with
(`tr_loss_parity`). Both training workers carry the same copy.
"""

from __future__ import annotations

import numpy as np


def scales(lengths, token_budget: int | None) -> np.ndarray:
    """What the loss of each trajectory is divided by, `B` included.

    Dr. GRPO divides by the constant `T_max`. GRPO (`token_budget=None`) divides by the length of
    the answer, which rewards long wrong ones; it exists for comparison only.
    """
    own = np.maximum(np.asarray(lengths, dtype=np.float64), 1.0)
    divisor = np.full_like(own, float(token_budget)) if token_budget else own
    return divisor * len(own)


def grpo(logp, old, ref, advantage, scale, clip: float, beta: float):
    """TR-31 over a flat list of model tokens. `advantage` and `scale` are given per token.

    `L = -sum((min(r A, clamp(r, 1-e, 1+e) A) - b kl) / scale)` with `r = exp(logp - old)`,
    `d = ref - logp` and `kl = exp(d) - d - 1`.

    Returns the loss, `dL/dlogp`, and `kl` per token.
    """
    ratio = np.exp(logp - old)
    free = ratio * advantage
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip) * advantage
    d = ref - logp
    kl = np.exp(d) - d - 1.0
    loss = -np.sum((np.minimum(free, clipped) - beta * kl) / scale)
    # Where the clip binds, the surrogate is flat.
    surrogate = np.where(free <= clipped, free, 0.0)
    slope = -(surrogate - beta * (1.0 - np.exp(d))) / scale
    return float(loss), slope, kl


def dpo(chosen, chosen_ref, rejected, rejected_ref, beta: float):
    """`-mean log sigmoid(beta [(cw - rw) - (cl - rl)])` over pairs of sequence log-probabilities.

    Returns the loss and its derivatives with respect to `chosen` and `rejected`.
    """
    margin = beta * ((chosen - chosen_ref) - (rejected - rejected_ref))
    loss = np.logaddexp(0.0, -margin)
    push = -beta / (1.0 + np.exp(margin)) / len(margin)
    return float(np.mean(loss)), push, -push


def sft(logp, tokens: int):
    """Mean negative log-likelihood of the model tokens of a step."""
    return float(-np.sum(logp) / tokens), np.full(len(logp), -1.0 / tokens)
