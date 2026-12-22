"""NVIDIA (or CPU) backend: the reference transformer in PyTorch, float32, autograd.

Same architecture, shapes and optimizer rules as `numpy_backend`: RMSNorm, RoPE, optional
QK-norm, grouped-query attention through `F.scaled_dot_product_attention` (keys and values are
repeated for older PyTorch without `enable_gqa`), five activations, optional tying, AdamW that
decays matrices only, and Muon on hidden matrices.

`torch` is imported when this module is, which happens only when the `torch` backend is named.
Peak memory is `torch.cuda.max_memory_allocated` on CUDA. On CPU it is the process's peak
resident set, which also counts the interpreter; the receipt says which one it is.
"""

from __future__ import annotations

import math
import resource
import sys
from typing import Any

import torch
import torch.nn.functional as F

from .genome import BOS, INPUT_VOCAB, VOCAB_BYTES, mlp_hidden

NS_COEFFS = (3.4445, -4.7750, 2.0315)
MATRICES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
EVAL_BATCH = 64


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def set_memory_limit(limit_bytes: int) -> None:
    """`torch.cuda.set_per_process_memory_fraction` for the CUDA device; no-op on CPU."""
    if limit_bytes > 0 and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit_bytes / total))


def _rms(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def _act(name: str, a: torch.Tensor) -> torch.Tensor:
    if name == "gelu":
        return F.gelu(a, approximate="tanh")
    if name == "relu":
        return F.relu(a)
    if name == "relu2":
        return F.relu(a).square()
    return F.silu(a)


def _newton_schulz(g: torch.Tensor, steps: int) -> torch.Tensor:
    a, b, c = NS_COEFFS
    x = g / (g.norm() + 1e-7)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * (m @ m)) @ x
    return x.T if tall else x


class TorchTransformer:
    name = "torch"

    def __init__(self, genome: dict[str, Any], seed: int) -> None:
        a = genome["arch"]
        self.genome, self.optim = genome, genome["optim"]
        self.ignored_fields: list[str] = []
        self.device = _device()
        self.memory_source = "cuda" if self.device.type == "cuda" else "rss"
        torch.manual_seed(seed % (2**63))
        self.d, self.layers = a["d_model"], a["n_layer"]
        self.heads, self.kv = a["n_head"], a["n_kv_head"]
        self.hd = self.d // self.heads
        self.hidden = mlp_hidden(genome)
        self.activation, self.qk_norm, self.tied = a["activation"], a["qk_norm"], a["weight_tying"]
        self.theta = a["rope_theta"]
        d, kvd, std = self.d, self.kv * self.hd, 0.02
        proj = std / math.sqrt(2 * self.layers)
        dev = self.device

        def normal(*shape: int, s: float = std) -> torch.Tensor:
            return (torch.randn(*shape) * s).to(dev).requires_grad_()

        def ones(n: int) -> torch.Tensor:
            return torch.ones(n, device=dev, requires_grad=True)

        p: dict[str, torch.Tensor] = {"emb": normal(INPUT_VOCAB, d)}
        for layer in range(self.layers):
            pre = f"l{layer}."
            p[pre + "g1"] = ones(d)
            p[pre + "wq"], p[pre + "wk"], p[pre + "wv"] = normal(d, d), normal(d, kvd), normal(d, kvd)
            p[pre + "wo"] = normal(d, d, s=proj)
            if self.qk_norm:
                p[pre + "gq"], p[pre + "gk"] = ones(self.hd), ones(self.hd)
            p[pre + "g2"] = ones(d)
            p[pre + "w1"] = normal(d, self.hidden)
            if self.activation == "swiglu":
                p[pre + "w3"] = normal(d, self.hidden)
            p[pre + "w2"] = normal(self.hidden, d, s=proj)
        p["gf"] = ones(d)
        if not self.tied:
            p["head"] = normal(d, VOCAB_BYTES)
        self.params = p
        self.m = {k: torch.zeros_like(v) for k, v in p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in p.items()}
        self.t = 0
        self._rope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def parameter_count(self) -> int:
        return int(sum(v.numel() for v in self.params.values()))

    def peak_memory_bytes(self) -> int:
        if self.device.type == "cuda":
            return int(torch.cuda.max_memory_allocated())
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss if sys.platform == "darwin" else rss * 1024)

    def reset_peak(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def _tables(self, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        if t not in self._rope:
            half = self.hd // 2
            inv = self.theta ** (-torch.arange(half, dtype=torch.float32) / half)
            ang = torch.arange(t, dtype=torch.float32)[:, None] * inv[None, :]
            self._rope[t] = (ang.cos().to(self.device), ang.sin().to(self.device))
        return self._rope[t]

    def _forward(self, idx: torch.Tensor) -> torch.Tensor:
        p, (b, t) = self.params, idx.shape
        cos, sin = self._tables(t)
        x = p["emb"][idx]
        for layer in range(self.layers):
            pre = f"l{layer}."
            h = _rms(x, p[pre + "g1"])
            q = (h @ p[pre + "wq"]).view(b, t, self.heads, self.hd)
            k = (h @ p[pre + "wk"]).view(b, t, self.kv, self.hd)
            v = (h @ p[pre + "wv"]).view(b, t, self.kv, self.hd)
            if self.qk_norm:
                q, k = _rms(q, p[pre + "gq"]), _rms(k, p[pre + "gk"])
            q, k, v = (z.transpose(1, 2) for z in (q, k, v))
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            if self.kv != self.heads:
                group = self.heads // self.kv
                k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + att.transpose(1, 2).reshape(b, t, self.d) @ p[pre + "wo"]
            h2 = _rms(x, p[pre + "g2"])
            if self.activation == "swiglu":
                z = F.silu(h2 @ p[pre + "w1"]) * (h2 @ p[pre + "w3"])
            else:
                z = _act(self.activation, h2 @ p[pre + "w1"])
            x = x + z @ p[pre + "w2"]
        x = _rms(x, p["gf"])
        head = p["emb"][:VOCAB_BYTES].T if self.tied else p["head"]
        return x @ head

    @staticmethod
    def _is_matrix(name: str) -> bool:
        return name.rsplit(".", 1)[-1] in MATRICES

    def step(self, batch_x: list[list[int]], batch_y: list[list[int]], lr: float) -> tuple[float, float]:
        idx = torch.tensor(batch_x, device=self.device)
        targets = torch.tensor(batch_y, device=self.device)
        for w in self.params.values():
            w.grad = None
        logits = self._forward(idx)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_BYTES), targets.reshape(-1))
        loss_f = float(loss.item())
        if not math.isfinite(loss_f):
            return loss_f, math.inf
        loss.backward()
        o = self.optim
        with torch.no_grad():
            grads = {k: w.grad if w.grad is not None else torch.zeros_like(w) for k, w in self.params.items()}
            norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
            if o["grad_clip"] > 0 and norm > o["grad_clip"]:
                factor = o["grad_clip"] / (norm + 1e-12)
                grads = {k: g * factor for k, g in grads.items()}
            self.t += 1
            b1, b2, eps, wd = o["beta1"], o["beta2"], o["eps"], o["weight_decay"]
            c1, c2 = 1.0 - b1**self.t, 1.0 - b2**self.t
            for name, w in self.params.items():
                g = grads[name]
                matrix = self._is_matrix(name)
                decay = wd if (matrix or name == "head") else 0.0
                if o["name"] == "muon" and matrix:
                    mu = o["muon_momentum"]
                    self.m[name].mul_(mu).add_(g)
                    direction = _newton_schulz(g + mu * self.m[name], o["muon_ns_steps"])
                    direction *= math.sqrt(max(1.0, w.shape[0] / w.shape[1]))
                    w.sub_(lr * (direction + decay * w))
                    continue
                self.m[name].mul_(b1).add_((1.0 - b1) * g)
                self.v[name].mul_(b2).add_((1.0 - b2) * g * g)
                w.sub_(lr * ((self.m[name] / c1) / ((self.v[name] / c2).sqrt() + eps) + decay * w))
        return loss_f, norm

    def log2_probs(self, windows: list[bytes]) -> list[float]:
        by_len: dict[int, list[int]] = {}
        for i, w in enumerate(windows):
            by_len.setdefault(len(w), []).append(i)
        scores: dict[int, list[float]] = {}
        inv_ln2 = 1.0 / math.log(2.0)
        with torch.no_grad():
            for _, members in sorted(by_len.items()):
                for start in range(0, len(members), EVAL_BATCH):
                    chunk = members[start : start + EVAL_BATCH]
                    targets = torch.tensor([list(windows[i]) for i in chunk], device=self.device)
                    bos = torch.full((len(chunk), 1), BOS, dtype=targets.dtype, device=self.device)
                    idx = torch.cat([bos, targets[:, :-1]], 1)
                    logp = torch.log_softmax(self._forward(idx).float(), -1)
                    picked = logp.gather(-1, targets[..., None])[..., 0] * inv_ln2
                    rows = picked.cpu().tolist()
                    for row, i in enumerate(chunk):
                        scores[i] = rows[row]
        out: list[float] = []
        for i in range(len(windows)):
            out += scores[i]
        return out
