"""Apple Silicon backend: the reference transformer in MLX, float32, autograd.

Same architecture and parameter shapes as `numpy_backend` (`genome.param_counts`): RMSNorm,
RoPE (`mx.fast.rope`), optional QK-norm, grouped-query attention through
`mx.fast.scaled_dot_product_attention`, five activations, optional weight tying. The optimizer is
written here rather than taken from `mlx.optimizers`, so that AdamW decays only matrices, exactly
as the NumPy backend does, and so that Muon is available on every MLX version.

`mlx` is imported when this module is, which happens only when the `mlx` backend is chosen.
Peak memory comes from MLX itself. The worker sets `mx.set_memory_limit` from the Welcome frame
(`02` section 7.4).
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .genome import BOS, INPUT_VOCAB, VOCAB_BYTES, mlp_hidden

NS_COEFFS = (3.4445, -4.7750, 2.0315)
MATRICES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
EVAL_BATCH = 64


def _peak() -> int:
    for owner in (mx, getattr(mx, "metal", None)):
        fn = getattr(owner, "get_peak_memory", None) if owner is not None else None
        if fn is not None:
            return int(fn())
    return 0


def _reset_peak() -> None:
    for owner in (mx, getattr(mx, "metal", None)):
        fn = getattr(owner, "reset_peak_memory", None) if owner is not None else None
        if fn is not None:
            fn()
            return


def set_memory_limit(limit_bytes: int) -> None:
    fn = getattr(mx, "set_memory_limit", None) or getattr(
        getattr(mx, "metal", None), "set_memory_limit", None
    )
    if fn is not None and limit_bytes > 0:
        fn(int(limit_bytes))


def _act(name: str, a: mx.array) -> mx.array:
    if name == "gelu":
        return nn.gelu_approx(a)
    if name == "relu":
        return nn.relu(a)
    if name == "relu2":
        return mx.square(nn.relu(a))
    return nn.silu(a)


class _Block(nn.Module):
    def __init__(
        self, d: int, heads: int, kv: int, hidden: int, activation: str, qk_norm: bool, theta: float
    ):
        super().__init__()
        self.heads, self.kv, self.hd = heads, kv, d // heads
        self.activation, self.qk_norm = activation, qk_norm
        self.theta = theta
        std, proj = 0.02, 0.02
        self.g1 = mx.ones((d,))
        self.wq = mx.random.normal((d, d)) * std
        self.wk = mx.random.normal((d, kv * self.hd)) * std
        self.wv = mx.random.normal((d, kv * self.hd)) * std
        self.wo = mx.random.normal((d, d)) * proj
        if qk_norm:
            self.gq = mx.ones((self.hd,))
            self.gk = mx.ones((self.hd,))
        self.g2 = mx.ones((d,))
        self.w1 = mx.random.normal((d, hidden)) * std
        if activation == "swiglu":
            self.w3 = mx.random.normal((d, hidden)) * std
        self.w2 = mx.random.normal((hidden, d)) * proj

    def scale_projections(self, factor: float) -> None:
        self.wo = self.wo * factor
        self.w2 = self.w2 * factor

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        b, t, d = x.shape
        h = mx.fast.rms_norm(x, self.g1, 1e-6)
        q = (h @ self.wq).reshape(b, t, self.heads, self.hd)
        k = (h @ self.wk).reshape(b, t, self.kv, self.hd)
        v = (h @ self.wv).reshape(b, t, self.kv, self.hd)
        if self.qk_norm:
            q = mx.fast.rms_norm(q, self.gq, 1e-6)
            k = mx.fast.rms_norm(k, self.gk, 1e-6)
        q, k, v = (z.transpose(0, 2, 1, 3) for z in (q, k, v))
        q = mx.fast.rope(q, self.hd, traditional=False, base=self.theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.hd, traditional=False, base=self.theta, scale=1.0, offset=0)
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask=mask)
        x = x + att.transpose(0, 2, 1, 3).reshape(b, t, d) @ self.wo
        h2 = mx.fast.rms_norm(x, self.g2, 1e-6)
        if self.activation == "swiglu":
            z = nn.silu(h2 @ self.w1) * (h2 @ self.w3)
        else:
            z = _act(self.activation, h2 @ self.w1)
        return x + z @ self.w2


class _Model(nn.Module):
    def __init__(self, genome: dict[str, Any]):
        super().__init__()
        a = genome["arch"]
        d = a["d_model"]
        self.tied = a["weight_tying"]
        self.emb = mx.random.normal((INPUT_VOCAB, d)) * 0.02
        self.layers = [
            _Block(
                d,
                a["n_head"],
                a["n_kv_head"],
                mlp_hidden(genome),
                a["activation"],
                a["qk_norm"],
                a["rope_theta"],
            )
            for _ in range(a["n_layer"])
        ]
        for block in self.layers:
            block.scale_projections(1.0 / math.sqrt(2 * a["n_layer"]))
        self.gf = mx.ones((d,))
        if not self.tied:
            self.head = mx.random.normal((d, VOCAB_BYTES)) * 0.02

    def __call__(self, idx: mx.array) -> mx.array:
        t = idx.shape[1]
        mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(mx.float32)
        x = self.emb[idx]
        for block in self.layers:
            x = block(x, mask)
        x = mx.fast.rms_norm(x, self.gf, 1e-6)
        head = self.emb[:VOCAB_BYTES].T if self.tied else self.head
        return x @ head


def _newton_schulz(g: mx.array, steps: int) -> mx.array:
    a, b, c = NS_COEFFS
    x = g / (mx.linalg.norm(g) + 1e-7)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * (m @ m)) @ x
    return x.T if tall else x


class MlxTransformer:
    name = "mlx"
    memory_source = "mlx"

    def __init__(self, genome: dict[str, Any], seed: int) -> None:
        mx.random.seed(seed % (2**32))
        self.genome = genome
        self.optim = genome["optim"]
        self.ignored_fields: list[str] = []
        self.model = _Model(genome)
        mx.eval(self.model.parameters())
        flat = tree_flatten(self.model.parameters())
        self.m = {k: mx.zeros_like(v) for k, v in flat}
        self.v = {k: mx.zeros_like(v) for k, v in flat}
        self.t = 0

        def loss_fn(model: _Model, idx: mx.array, targets: mx.array) -> mx.array:
            logits = model(idx)
            return nn.losses.cross_entropy(logits, targets, reduction="mean")

        self._value_and_grad = nn.value_and_grad(self.model, loss_fn)

    def parameter_count(self) -> int:
        return int(sum(v.size for _, v in tree_flatten(self.model.parameters())))

    def peak_memory_bytes(self) -> int:
        return _peak()

    def reset_peak(self) -> None:
        _reset_peak()

    @staticmethod
    def _is_matrix(name: str) -> bool:
        return name.rsplit(".", 1)[-1] in MATRICES

    def step(self, batch_x: list[list[int]], batch_y: list[list[int]], lr: float) -> tuple[float, float]:
        idx, targets = mx.array(batch_x), mx.array(batch_y)
        loss, grads = self._value_and_grad(self.model, idx, targets)
        flat = dict(tree_flatten(grads))
        norm = mx.sqrt(sum(mx.sum(g * g) for g in flat.values()))
        mx.eval(loss, norm)
        loss_f, norm_f = float(loss.item()), float(norm.item())
        if not math.isfinite(loss_f):
            return loss_f, math.inf
        o = self.optim
        if o["grad_clip"] > 0 and norm_f > o["grad_clip"]:
            factor = o["grad_clip"] / (norm_f + 1e-12)
            flat = {k: g * factor for k, g in flat.items()}
        self.t += 1
        b1, b2, eps, wd = o["beta1"], o["beta2"], o["eps"], o["weight_decay"]
        c1, c2 = 1.0 - b1**self.t, 1.0 - b2**self.t
        params = dict(tree_flatten(self.model.parameters()))
        new = {}
        for name, w in params.items():
            g = flat[name]
            matrix = self._is_matrix(name)
            decay = wd if (matrix or name == "head") else 0.0
            if o["name"] == "muon" and matrix:
                mu = o["muon_momentum"]
                self.m[name] = mu * self.m[name] + g
                direction = _newton_schulz(g + mu * self.m[name], o["muon_ns_steps"])
                direction = direction * math.sqrt(max(1.0, w.shape[0] / w.shape[1]))
                new[name] = w - lr * (direction + decay * w)
                continue
            self.m[name] = b1 * self.m[name] + (1.0 - b1) * g
            self.v[name] = b2 * self.v[name] + (1.0 - b2) * g * g
            new[name] = w - lr * ((self.m[name] / c1) / (mx.sqrt(self.v[name] / c2) + eps) + decay * w)
        self.model.update(tree_unflatten(list(new.items())))
        mx.eval(self.model.parameters(), list(self.m.values()), list(self.v.values()))
        return loss_f, norm_f

    def log2_probs(self, windows: list[bytes]) -> list[float]:
        by_len: dict[int, list[int]] = {}
        for i, w in enumerate(windows):
            by_len.setdefault(len(w), []).append(i)
        scores: dict[int, list[float]] = {}
        inv_ln2 = 1.0 / math.log(2.0)
        for _, members in sorted(by_len.items()):
            for start in range(0, len(members), EVAL_BATCH):
                chunk = members[start : start + EVAL_BATCH]
                targets = mx.array([list(windows[i]) for i in chunk])
                idx = mx.concatenate(
                    [mx.full((len(chunk), 1), BOS, dtype=targets.dtype), targets[:, :-1]], axis=1
                )
                logits = self.model(idx).astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                picked = mx.take_along_axis(logp, targets[..., None], axis=-1)[..., 0] * inv_ln2
                mx.eval(picked)
                rows = picked.tolist()
                for row, i in enumerate(chunk):
                    scores[i] = rows[row]
        out: list[float] = []
        for i in range(len(windows)):
            out += scores[i]
        return out
