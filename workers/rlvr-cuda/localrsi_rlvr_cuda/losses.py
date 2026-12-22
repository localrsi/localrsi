"""The GRPO, Dr. GRPO and DPO losses in PyTorch (`docs/sdlc/05`, 10.3 and 10.4).

`reference.py` has the same formulas in NumPy. The settings that TR-32 lists for TRL are built in:
the advantage is not rescaled per group, the length divisor is the constant `T_max`, and the KL
term is the plain estimate against the parent adapter.
"""

from __future__ import annotations

import torch


def grpo_loss(
    logp: torch.Tensor,
    old: torch.Tensor,
    ref: torch.Tensor,
    advantage: torch.Tensor,
    scale: torch.Tensor,
    clip: float,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TR-31 over a flat list of model tokens. Returns the loss and the KL term of each token.

    `scale` is `B T_max` for Dr. GRPO, and `B` times the length of the answer for GRPO.
    """
    ratio = torch.exp(logp - old)
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    d = ref - logp
    kl = torch.expm1(d) - d
    return -torch.sum((surrogate - beta * kl) / scale), kl


def dpo_loss(up: torch.Tensor, down: torch.Tensor, beta: float) -> torch.Tensor:
    """`up` and `down`: gains of the chosen and the rejected answer over the frozen reference."""
    return torch.nn.functional.softplus(-beta * (up - down)).mean()
