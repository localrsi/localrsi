"""Pure-Python byte MLP language model: the backend that is always there.

A Bengio-style model: the embeddings of the previous `CONTEXT` bytes go through one hidden layer
to a softmax. The vocabulary is the set of bytes seen in training plus, when some byte value was
never seen, an escape class whose probability is shared evenly by the unseen values. That keeps
the output an exact distribution over all 256 bytes (also with 1, 255 or 256 seen values), so
bits-per-byte stays honest, while the softmax stays small enough for plain Python.

It honors `d_model` (embedding width, capped), `mlp_ratio`, `activation`, `weight_tying`, every
optimizer and schedule field and the batch size. Attention fields do not apply; they are listed in
`ignored_fields` and in the receipt.
"""

from __future__ import annotations

import math
from typing import Any

from ._util import SplitMix64
from .genome import BOS, mlp_hidden

CONTEXT = 2
MAX_EMBED = 8
MAX_HIDDEN = 16
MAX_ROWS = 4
MAX_COLS = 8
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _act(name: str, a: float) -> float:
    if name == "gelu":
        return 0.5 * a * (1.0 + math.tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)))
    if name == "relu":
        return a if a > 0 else 0.0
    if name == "relu2":
        return a * a if a > 0 else 0.0
    return a / (1.0 + math.exp(-a)) if a > -60 else 0.0  # silu


def _act_grad(name: str, a: float) -> float:
    if name == "gelu":
        k = 0.7978845608028654
        t = math.tanh(k * (a + 0.044715 * a**3))
        return 0.5 * (1.0 + t) + 0.5 * a * (1.0 - t * t) * k * (1.0 + 3 * 0.044715 * a * a)
    if name == "relu":
        return 1.0 if a > 0 else 0.0
    if name == "relu2":
        return 2.0 * a if a > 0 else 0.0
    if a < -60:
        return 0.0
    s = 1.0 / (1.0 + math.exp(-a))
    return s * (1.0 + a * (1.0 - s))


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    bt = list(zip(*b, strict=True))
    return [[sum(x * y for x, y in zip(row, col, strict=True)) for col in bt] for row in a]


def _newton_schulz(g: list[list[float]], steps: int) -> list[list[float]]:
    a, b, c = NS_COEFFS
    norm = math.sqrt(sum(v * v for row in g for v in row)) + 1e-7
    x = [[v / norm for v in row] for row in g]
    tall = len(x) > len(x[0])
    if tall:
        x = [list(r) for r in zip(*x, strict=True)]
    for _ in range(steps):
        m = _matmul(x, [list(r) for r in zip(*x, strict=True)])
        mm = _matmul(m, m)
        poly = [[b * m[i][j] + c * mm[i][j] for j in range(len(m))] for i in range(len(m))]
        px = _matmul(poly, x)
        x = [[a * x[i][j] + px[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    return [list(r) for r in zip(*x, strict=True)] if tall else x


class PythonMlp:
    name = "python"

    def __init__(self, genome: dict[str, Any], seed: int, alphabet: bytes) -> None:
        a = genome["arch"]
        self.optim = genome["optim"]
        self.alpha = sorted(set(alphabet))
        if not self.alpha:
            raise ValueError("the training corpus is empty")
        self.index = {byte: i for i, byte in enumerate(self.alpha)}
        self.unseen = 256 - len(self.alpha)
        # Input rows: the seen bytes, one row for any unseen byte, then BOS. Output classes: the seen
        # bytes, plus an escape class only if some byte value was never seen. With all 256 seen, an
        # escape output would hold probability mass that no byte receives (finding 11c, Medium).
        self.esc = len(self.alpha)
        self.bos = self.esc + 1
        self.vout = len(self.alpha) + (1 if self.unseen else 0)
        self.vin = self.esc + 2
        self.e = min(MAX_EMBED, a["d_model"])
        self.h = min(MAX_HIDDEN, mlp_hidden(genome))
        self.activation = "silu" if a["activation"] == "swiglu" else a["activation"]
        self.tied = a["weight_tying"]
        self.ignored_fields = [
            "arch.n_layer", "arch.n_head", "arch.n_kv_head", "arch.qk_norm", "arch.rope_theta",
        ]  # fmt: skip
        if a["activation"] == "swiglu":
            self.ignored_fields.append("arch.activation=swiglu->silu")
        rng = SplitMix64.derive(seed, "python-backend-init")
        e, h, ctx = self.e, self.h, CONTEXT * self.e
        shapes = {"E": (self.vin, e), "W1": (ctx, h), "b1": (h,)}
        if self.tied:
            shapes["P"] = (h, e)
        else:
            shapes["W2"] = (h, self.vout)
            shapes["b2"] = (self.vout,)
        self.shapes = shapes
        self.offsets: dict[str, int] = {}
        size = 0
        for name, shape in shapes.items():
            self.offsets[name] = size
            size += math.prod(shape)
        std = {"E": 0.5, "W1": 1.0 / math.sqrt(ctx), "P": 1.0 / math.sqrt(h), "W2": 1.0 / math.sqrt(h)}
        self.w = [0.0] * size
        for name, shape in shapes.items():
            if name in std:
                o = self.offsets[name]
                self.w[o : o + math.prod(shape)] = rng.normals(math.prod(shape), std[name])
        self.m = [0.0] * size
        self.v = [0.0] * size
        self.t = 0
        self._decay = [0.0] * size
        for name in ("W1", "P", "W2"):
            if name in shapes:
                o = self.offsets[name]
                for i in range(o, o + math.prod(shapes[name])):
                    self._decay[i] = 1.0

    def parameter_count(self) -> int:
        return len(self.w)

    def state_bytes(self) -> int:
        return 3 * 8 * len(self.w)

    memory_source = "analytic"

    def peak_memory_bytes(self) -> int:
        """Weights, two moment buffers and one gradient, 8 bytes each, plus one position's
        activations. `tracemalloc` would slow this backend down about fifty times."""
        return 4 * 8 * len(self.w) + 8 * (CONTEXT * self.e + 2 * self.h + 2 * self.vout)

    def reset_peak(self) -> None:
        return None

    @staticmethod
    def tokens_in(batch_y: list[list[int]]) -> int:
        """The proxy trains on the first `MAX_ROWS` x `MAX_COLS` positions of a batch."""
        return sum(min(len(y), MAX_COLS) for y in batch_y[:MAX_ROWS])

    # -- model --------------------------------------------------------------------------------

    def _in(self, byte: int) -> int:
        return self.bos if byte == BOS else self.index.get(byte, self.esc)

    def _forward(self, ctx: tuple[int, ...]):
        w, e, h = self.w, self.e, self.h
        oE, oW1, ob1 = self.offsets["E"], self.offsets["W1"], self.offsets["b1"]
        u = []
        for c in ctx:
            base = oE + c * e
            u.extend(w[base : base + e])
        a = [w[ob1 + j] for j in range(h)]
        for i, ui in enumerate(u):
            row = oW1 + i * h
            for j in range(h):
                a[j] += ui * w[row + j]
        z = [_act(self.activation, aj) for aj in a]
        if self.tied:
            oP = self.offsets["P"]
            r = [sum(z[j] * w[oP + j * e + k] for j in range(h)) for k in range(e)]
            logits = []
            for v in range(self.vout):
                base = oE + v * e
                logits.append(sum(r[k] * w[base + k] for k in range(e)))
        else:
            oW2, ob2 = self.offsets["W2"], self.offsets["b2"]
            r = None
            logits = [w[ob2 + v] for v in range(self.vout)]
            for j in range(h):
                zj, row = z[j], oW2 + j * self.vout
                for v in range(self.vout):
                    logits[v] += zj * w[row + v]
        top = max(logits)
        exps = [math.exp(x - top) for x in logits]
        total = sum(exps)
        probs = [x / total for x in exps]
        logz = top + math.log(total)
        return u, a, z, r, logits, probs, logz

    def _contexts(self, inputs: list[int]) -> list[tuple[int, ...]]:
        """Context of position i: inputs i-CONTEXT+1 to i, where inputs start with BOS, as for the
        transformer. Positions before the window are BOS as well."""
        padded = [self.bos] * (CONTEXT - 1) + [self._in(b) for b in inputs]
        return [tuple(padded[i : i + CONTEXT]) for i in range(len(inputs))]

    def step(self, batch_x: list[list[int]], batch_y: list[list[int]], lr: float) -> tuple[float, float]:
        rows = [
            (x[:MAX_COLS], y[:MAX_COLS]) for x, y in zip(batch_x[:MAX_ROWS], batch_y[:MAX_ROWS], strict=True)
        ]
        grad = [0.0] * len(self.w)
        e, h, w = self.e, self.h, self.w
        oE, oW1, ob1 = self.offsets["E"], self.offsets["W1"], self.offsets["b1"]
        n = sum(len(y) for _, y in rows)
        loss = 0.0
        for x, y in rows:
            for ctx, target in zip(self._contexts(x), y, strict=True):
                u, a, z, r, _, probs, _ = self._forward(ctx)
                t = self.index.get(target)
                if t is None:  # a target outside the training alphabet: only the escape class
                    if not self.unseen:
                        raise ValueError("target byte outside the alphabet")
                    t = self.esc
                p_t = probs[t]
                if p_t <= 0.0:
                    return math.inf, math.inf
                loss -= math.log(p_t)
                dlog = [p / n for p in probs]
                dlog[t] -= 1.0 / n
                dz = [0.0] * h
                if self.tied:
                    oP = self.offsets["P"]
                    dr = [0.0] * e
                    for v in range(self.vout):
                        base, dv = oE + v * e, dlog[v]
                        for k in range(e):
                            dr[k] += dv * w[base + k]
                            grad[base + k] += dv * r[k]
                    for j in range(h):
                        row = oP + j * e
                        for k in range(e):
                            grad[row + k] += z[j] * dr[k]
                            dz[j] += w[row + k] * dr[k]
                else:
                    oW2, ob2 = self.offsets["W2"], self.offsets["b2"]
                    for v in range(self.vout):
                        grad[ob2 + v] += dlog[v]
                    for j in range(h):
                        row, zj = oW2 + j * self.vout, z[j]
                        acc = 0.0
                        for v in range(self.vout):
                            grad[row + v] += zj * dlog[v]
                            acc += w[row + v] * dlog[v]
                        dz[j] = acc
                da = [dz[j] * _act_grad(self.activation, a[j]) for j in range(h)]
                for j in range(h):
                    grad[ob1 + j] += da[j]
                for i, ui in enumerate(u):
                    row = oW1 + i * h
                    du = 0.0
                    for j in range(h):
                        grad[row + j] += ui * da[j]
                        du += w[row + j] * da[j]
                    c = ctx[i // e]
                    grad[oE + c * e + i % e] += du
        loss /= n
        if not math.isfinite(loss):
            return loss, math.inf
        return loss, self._apply(grad, lr)

    def _apply(self, grad: list[float], lr: float) -> float:
        o = self.optim
        norm = math.sqrt(math.fsum(g * g for g in grad))
        if o["grad_clip"] > 0 and norm > o["grad_clip"]:
            f = o["grad_clip"] / (norm + 1e-12)
            grad = [g * f for g in grad]
        self.t += 1
        b1, b2, eps, wd = o["beta1"], o["beta2"], o["eps"], o["weight_decay"]
        c1, c2 = 1.0 - b1**self.t, 1.0 - b2**self.t
        skip: set[int] = set()
        if o["name"] == "muon":
            mu = o["muon_momentum"]
            for name in ("W1", "P", "W2"):
                if name not in self.shapes:
                    continue
                rows, cols = self.shapes[name]
                base = self.offsets[name]
                nest = []
                for i in range(rows):
                    row = []
                    for j in range(cols):
                        k = base + i * cols + j
                        self.m[k] = mu * self.m[k] + grad[k]
                        row.append(grad[k] + mu * self.m[k])
                    nest.append(row)
                direction = _newton_schulz(nest, o["muon_ns_steps"])
                scale = math.sqrt(max(1.0, rows / cols))
                for i in range(rows):
                    for j in range(cols):
                        k = base + i * cols + j
                        self.w[k] -= lr * (scale * direction[i][j] + wd * self.w[k])
                        skip.add(k)
        w, m, v, decay = self.w, self.m, self.v, self._decay
        for k, g in enumerate(grad):
            if k in skip:
                continue
            m[k] = b1 * m[k] + (1.0 - b1) * g
            v[k] = b2 * v[k] + (1.0 - b2) * g * g
            w[k] -= lr * ((m[k] / c1) / (math.sqrt(v[k] / c2) + eps) + wd * decay[k] * w[k])
        return norm

    def log2_probs(self, windows: list[bytes]) -> list[float]:
        cache: dict[tuple[int, ...], tuple[list[float], float]] = {}
        inv_ln2 = 1.0 / math.log(2.0)
        esc_penalty = math.log2(self.unseen) if self.unseen else 0.0
        out: list[float] = []
        for window in windows:
            inputs = [BOS, *window[:-1]]
            for ctx, byte in zip(self._contexts(inputs), window, strict=True):
                if ctx not in cache:
                    _, _, _, _, logits, _, logz = self._forward(ctx)
                    cache[ctx] = (logits, logz)
                logits, logz = cache[ctx]
                t = self.index.get(byte)
                if t is None:  # only reachable when unseen > 0, so the escape class exists
                    out.append((logits[self.esc] - logz) * inv_ln2 - esc_penalty)
                else:
                    out.append((logits[t] - logz) * inv_ln2)
        return out
