"""Byte-level decoder-only transformer in NumPy with a hand-written backward pass.

Pre-norm blocks: RMSNorm, attention with RoPE, optional QK-norm and grouped-query heads, RMSNorm,
MLP (GELU, ReLU, ReLU², SiLU or SwiGLU), final RMSNorm, output head tied to the input embedding
or not. Shapes match `genome.param_counts` exactly. Parameters are float64 so that a finite
difference check can confirm every gradient, and so that two runs with one seed agree bit for bit
on one machine.

Imported only when the `numpy` backend is chosen.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .genome import BOS, INPUT_VOCAB, VOCAB_BYTES, mlp_hidden

RMS_EPS = 1e-6
NS_COEFFS = (3.4445, -4.7750, 2.0315)  # quintic Newton-Schulz of Muon (Jordan et al. 2024)
GELU_K = math.sqrt(2.0 / math.pi)
EVAL_BATCH = 64


def _normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    # Box-Muller on PCG64 doubles: the uniform stream is stable across NumPy versions.
    u1 = 1.0 - rng.random(shape)
    u2 = rng.random(shape)
    return std * np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def _rms(x: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    r = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + RMS_EPS)
    xh = x * r
    return xh * g, (xh, r)


def _rms_back(dy: np.ndarray, g: np.ndarray, cache: tuple[np.ndarray, np.ndarray]):
    xh, r = cache
    dg = (dy * xh).reshape(-1, xh.shape[-1]).sum(0)
    dxh = dy * g
    dx = r * (dxh - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg


def _rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def _rope_back(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = dy.shape[-1] // 2
    d1, d2 = dy[..., :half], dy[..., half:]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return np.concatenate([d1 * c + d2 * s, -d1 * s + d2 * c], -1)


def _sigmoid(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * a))  # stable for large |a|


def _act(name: str, a: np.ndarray) -> np.ndarray:
    if name == "gelu":
        return 0.5 * a * (1.0 + np.tanh(GELU_K * (a + 0.044715 * a**3)))
    if name == "relu":
        return np.maximum(a, 0.0)
    if name == "relu2":
        return np.maximum(a, 0.0) ** 2
    if name in ("silu", "swiglu"):
        return a * _sigmoid(a)
    raise ValueError(name)


def _act_grad(name: str, a: np.ndarray) -> np.ndarray:
    if name == "gelu":
        t = np.tanh(GELU_K * (a + 0.044715 * a**3))
        return 0.5 * (1.0 + t) + 0.5 * a * (1.0 - t * t) * GELU_K * (1.0 + 3 * 0.044715 * a * a)
    if name == "relu":
        return (a > 0).astype(a.dtype)
    if name == "relu2":
        return 2.0 * np.maximum(a, 0.0)
    if name in ("silu", "swiglu"):
        s = _sigmoid(a)
        return s * (1.0 + a * (1.0 - s))
    raise ValueError(name)


def newton_schulz(g: np.ndarray, steps: int) -> np.ndarray:
    """Approximately orthogonalizes `g` (Muon's update direction)."""
    a, b, c = NS_COEFFS
    x = g / (np.linalg.norm(g) + 1e-7)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return x.T if tall else x


class NumpyTransformer:
    name = "numpy"

    def __init__(self, genome: dict[str, Any], seed: int) -> None:
        a, o = genome["arch"], genome["optim"]
        self.genome = genome
        self.d, self.layers = a["d_model"], a["n_layer"]
        self.heads, self.kv = a["n_head"], a["n_kv_head"]
        self.hd = self.d // self.heads
        self.group = self.heads // self.kv
        self.hidden = mlp_hidden(genome)
        self.activation = a["activation"]
        self.qk_norm = a["qk_norm"]
        self.tied = a["weight_tying"]
        self.seq_len = a["seq_len"]
        self.rope_theta = a["rope_theta"]
        self.optim = o
        self.ignored_fields: list[str] = []
        rng = np.random.Generator(np.random.PCG64(seed & (2**64 - 1)))
        d, kvd, std = self.d, self.kv * self.hd, 0.02
        proj_std = std / math.sqrt(2 * self.layers)
        p: dict[str, np.ndarray] = {"emb": _normal(rng, (INPUT_VOCAB, d), std)}
        for layer in range(self.layers):
            pre = f"l{layer}."
            p[pre + "g1"] = np.ones(d)
            p[pre + "wq"] = _normal(rng, (d, d), std)
            p[pre + "wk"] = _normal(rng, (d, kvd), std)
            p[pre + "wv"] = _normal(rng, (d, kvd), std)
            p[pre + "wo"] = _normal(rng, (d, d), proj_std)
            if self.qk_norm:
                p[pre + "gq"] = np.ones(self.hd)
                p[pre + "gk"] = np.ones(self.hd)
            p[pre + "g2"] = np.ones(d)
            p[pre + "w1"] = _normal(rng, (d, self.hidden), std)
            if self.activation == "swiglu":
                p[pre + "w3"] = _normal(rng, (d, self.hidden), std)
            p[pre + "w2"] = _normal(rng, (self.hidden, d), proj_std)
        p["gf"] = np.ones(d)
        if not self.tied:
            p["head"] = _normal(rng, (d, VOCAB_BYTES), std)
        self.params = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0
        self._rope_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # -- bookkeeping --------------------------------------------------------------------------

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def state_bytes(self) -> int:
        return int(sum(v.nbytes for v in self.params.values())) * 3

    def _rope_tables(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        if t not in self._rope_cache:
            half = self.hd // 2
            inv = self.rope_theta ** (-np.arange(half) / half)
            ang = np.arange(t)[:, None] * inv[None, :]
            self._rope_cache[t] = (np.cos(ang), np.sin(ang))
        return self._rope_cache[t]

    def _head(self) -> np.ndarray:
        return self.params["emb"][:VOCAB_BYTES].T if self.tied else self.params["head"]

    # -- forward and backward -----------------------------------------------------------------

    def _forward(self, idx: np.ndarray, keep: bool):
        p, (b, t) = self.params, idx.shape
        cos, sin = self._rope_tables(t)
        mask = np.triu(np.ones((t, t), dtype=bool), 1)
        scale = 1.0 / math.sqrt(self.hd)
        x = p["emb"][idx]
        caches = []
        for layer in range(self.layers):
            pre = f"l{layer}."
            h, c1 = _rms(x, p[pre + "g1"])
            q = (h @ p[pre + "wq"]).reshape(b, t, self.heads, self.hd)
            k = (h @ p[pre + "wk"]).reshape(b, t, self.kv, self.hd)
            v = (h @ p[pre + "wv"]).reshape(b, t, self.kv, self.hd)
            cq = ck = None
            if self.qk_norm:
                q, cq = _rms(q, p[pre + "gq"])
                k, ck = _rms(k, p[pre + "gk"])
            qr, kr = _rope(q, cos, sin), _rope(k, cos, sin)
            Q = qr.transpose(0, 2, 1, 3)
            K = np.repeat(kr.transpose(0, 2, 1, 3), self.group, axis=1)
            V = np.repeat(v.transpose(0, 2, 1, 3), self.group, axis=1)
            s = (Q @ K.transpose(0, 1, 3, 2)) * scale
            s = np.where(mask, -np.inf, s)
            s = s - s.max(-1, keepdims=True)
            P = np.exp(s)
            P /= P.sum(-1, keepdims=True)
            att = (P @ V).transpose(0, 2, 1, 3).reshape(b, t, self.d)
            x = x + att @ p[pre + "wo"]
            h2, c2 = _rms(x, p[pre + "g2"])
            a1 = h2 @ p[pre + "w1"]
            if self.activation == "swiglu":
                a3 = h2 @ p[pre + "w3"]
                z = _act("silu", a1) * a3
            else:
                a3 = None
                z = _act(self.activation, a1)
            x = x + z @ p[pre + "w2"]
            if keep:
                caches.append((h, c1, cq, ck, Q, K, V, P, att, h2, c2, a1, a3, z))
        xf, cf = _rms(x, p["gf"])
        logits = xf @ self._head()
        return logits, (caches, xf, cf)

    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        m = logits.max(-1, keepdims=True)
        return logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))

    def loss_and_grads(self, idx: np.ndarray, targets: np.ndarray):
        p = self.params
        b, t = idx.shape
        logits, (caches, xf, cf) = self._forward(idx, keep=True)
        logp = self._log_softmax(logits)
        n = b * t
        loss = -float(np.take_along_axis(logp, targets[..., None], -1).sum() / n)
        dlogits = np.exp(logp)
        np.put_along_axis(
            dlogits, targets[..., None], np.take_along_axis(dlogits, targets[..., None], -1) - 1.0, -1
        )
        dlogits /= n
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dW = xf.reshape(-1, self.d).T @ dlogits.reshape(-1, VOCAB_BYTES)
        if self.tied:
            g["emb"][:VOCAB_BYTES] += dW.T
        else:
            g["head"] += dW
        dx, g["gf"] = _rms_back(dlogits @ self._head().T, p["gf"], cf)
        cos, sin = self._rope_tables(t)
        scale = 1.0 / math.sqrt(self.hd)
        for layer in reversed(range(self.layers)):
            pre = f"l{layer}."
            h, c1, cq, ck, Q, K, V, P, att, h2, c2, a1, a3, z = caches[layer]
            # MLP
            g[pre + "w2"] += z.reshape(-1, self.hidden).T @ dx.reshape(-1, self.d)
            dz = dx @ p[pre + "w2"].T
            if self.activation == "swiglu":
                da1 = dz * a3 * _act_grad("silu", a1)
                da3 = dz * _act("silu", a1)
                g[pre + "w3"] += h2.reshape(-1, self.d).T @ da3.reshape(-1, self.hidden)
                dh2 = da3 @ p[pre + "w3"].T
            else:
                da1 = dz * _act_grad(self.activation, a1)
                dh2 = 0.0
            g[pre + "w1"] += h2.reshape(-1, self.d).T @ da1.reshape(-1, self.hidden)
            dh2 = dh2 + da1 @ p[pre + "w1"].T
            dxn, g[pre + "g2"] = _rms_back(dh2, p[pre + "g2"], c2)
            dx = dx + dxn
            # attention
            g[pre + "wo"] += att.reshape(-1, self.d).T @ dx.reshape(-1, self.d)
            datt = (dx @ p[pre + "wo"].T).reshape(b, t, self.heads, self.hd).transpose(0, 2, 1, 3)
            dP = datt @ V.transpose(0, 1, 3, 2)
            dV = P.transpose(0, 1, 3, 2) @ datt
            dS = P * (dP - (dP * P).sum(-1, keepdims=True)) * scale
            dQ = dS @ K
            dK = dS.transpose(0, 1, 3, 2) @ Q
            dK = dK.reshape(b, self.kv, self.group, t, self.hd).sum(2)
            dV = dV.reshape(b, self.kv, self.group, t, self.hd).sum(2)
            dq = _rope_back(dQ.transpose(0, 2, 1, 3), cos, sin)
            dk = _rope_back(dK.transpose(0, 2, 1, 3), cos, sin)
            dv = dV.transpose(0, 2, 1, 3)
            if self.qk_norm:
                dq, g[pre + "gq"] = _rms_back(dq, p[pre + "gq"], cq)
                dk, g[pre + "gk"] = _rms_back(dk, p[pre + "gk"], ck)
            kvd = self.kv * self.hd
            h2d = h.reshape(-1, self.d)
            dq2, dk2, dv2 = dq.reshape(-1, self.d), dk.reshape(-1, kvd), dv.reshape(-1, kvd)
            g[pre + "wq"] += h2d.T @ dq2
            g[pre + "wk"] += h2d.T @ dk2
            g[pre + "wv"] += h2d.T @ dv2
            dh = dq2 @ p[pre + "wq"].T + dk2 @ p[pre + "wk"].T + dv2 @ p[pre + "wv"].T
            dxn, g[pre + "g1"] = _rms_back(dh.reshape(b, t, self.d), p[pre + "g1"], c1)
            dx = dx + dxn
        np.add.at(g["emb"], idx, dx)
        return loss, g

    # -- optimizer ----------------------------------------------------------------------------

    @staticmethod
    def _is_matrix(name: str) -> bool:
        return name.rsplit(".", 1)[-1] in ("wq", "wk", "wv", "wo", "w1", "w2", "w3")

    def apply(self, grads: dict[str, np.ndarray], lr: float) -> float:
        """Clips by global norm, then one AdamW or Muon step. Returns the norm before clipping."""
        o = self.optim
        norm = math.sqrt(math.fsum(float((v * v).sum()) for v in grads.values()))
        if o["grad_clip"] > 0 and norm > o["grad_clip"] and math.isfinite(norm):
            factor = o["grad_clip"] / (norm + 1e-12)
            grads = {k: v * factor for k, v in grads.items()}
        self.t += 1
        b1, b2, eps, wd = o["beta1"], o["beta2"], o["eps"], o["weight_decay"]
        c1, c2 = 1.0 - b1**self.t, 1.0 - b2**self.t
        muon = o["name"] == "muon"
        for name, w in self.params.items():
            grad = grads[name]
            decay = wd if (self._is_matrix(name) or name == "head") else 0.0
            if muon and self._is_matrix(name):
                mu = o["muon_momentum"]
                buf = self.m[name]
                buf *= mu
                buf += grad
                direction = newton_schulz(grad + mu * buf, o["muon_ns_steps"])
                direction *= math.sqrt(max(1.0, w.shape[0] / w.shape[1]))
                w -= lr * (direction + decay * w)
                continue
            m, v = self.m[name], self.v[name]
            m *= b1
            m += (1.0 - b1) * grad
            v *= b2
            v += (1.0 - b2) * grad * grad
            w -= lr * ((m / c1) / (np.sqrt(v / c2) + eps) + decay * w)
        return norm

    def step(self, batch_x: list[list[int]], batch_y: list[list[int]], lr: float) -> tuple[float, float]:
        idx, targets = np.asarray(batch_x, dtype=np.int64), np.asarray(batch_y, dtype=np.int64)
        with np.errstate(all="ignore"):
            loss, grads = self.loss_and_grads(idx, targets)
            if not math.isfinite(loss):
                return loss, math.inf
            norm = self.apply(grads, lr)
        return loss, norm

    # -- evaluation ---------------------------------------------------------------------------

    def log2_probs(self, windows: list[bytes]) -> list[float]:
        """log2 p(byte | earlier bytes of its window), for every byte, in window order."""
        out: list[float] = []
        by_len: dict[int, list[int]] = {}
        for i, w in enumerate(windows):
            by_len.setdefault(len(w), []).append(i)
        scores: dict[int, np.ndarray] = {}
        inv_ln2 = 1.0 / math.log(2.0)
        with np.errstate(all="ignore"):
            for _length, members in sorted(by_len.items()):
                for start in range(0, len(members), EVAL_BATCH):
                    chunk = members[start : start + EVAL_BATCH]
                    targets = np.array([list(windows[i]) for i in chunk], dtype=np.int64)
                    idx = np.concatenate([np.full((len(chunk), 1), BOS, dtype=np.int64), targets[:, :-1]], 1)
                    logits, _ = self._forward(idx, keep=False)
                    lp = np.take_along_axis(self._log_softmax(logits), targets[..., None], -1)[..., 0]
                    for row, i in enumerate(chunk):
                        scores[i] = lp[row] * inv_ln2
        for i in range(len(windows)):
            out += scores[i].tolist()
        return out
