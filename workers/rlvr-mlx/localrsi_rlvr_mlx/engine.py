"""LoRA training on Apple GPUs, written directly in MLX.

The backward pass runs by hand, a few layers at a time. That bounds three things at once: the
length of a Metal command buffer (TR-50), the activations in memory (MEM-04), and the size of the
logits (MEM-03).

1. Forward without gradients. Keep the input of every segment of `k` layers.
2. Log-probabilities of the model's own tokens, 256 at a time. The loss turns them into `dL/dlogp`.
3. Backward through the head, 256 tokens at a time, then through the segments in reverse.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load_model

from .losses import dpo_loss, grpo_loss
from .protocol import WorkerError
from .trainer import Row, Slopes

LOGIT_CHUNK = 256
CACHE_BYTES = 1 << 30
BETA_1, BETA_2, EPSILON = 0.9, 0.999, 1e-8


def _parts(model: nn.Module) -> tuple[nn.Module, list]:
    """The decoder with its embedding, layers and norm. Multimodal models wrap it once more."""
    text = getattr(model, "language_model", model)
    decoder = getattr(text, "model", None)
    names = ("embed_tokens", "layers", "norm")
    if decoder is None or not all(hasattr(decoder, n) for n in names):
        raise WorkerError(
            "trainer.unsupported", "the architecture of the base model is not supported"
        )
    return text, list(decoder.layers)


class MlxEngine:
    def __init__(self) -> None:
        self.loaded: tuple | None = None
        self.segment = 4  # layers per evaluation, TR-50
        self.longest = 0.0
        self.limit = 0

    # ------------------------------------------------------------ model

    def load(self, lora: dict, seed: int, digest: str, verified: Callable[[], Path]) -> None:
        # `11d`, High: by the digest the files were verified under, never by their path. A folder
        # whose files changed has another digest and is read again.
        key = (digest, json.dumps(lora, sort_keys=True))
        if self.loaded != key:
            self.loaded = self.model = None
            mx.clear_cache()
            # `11e`, High (P5-C2a-fix3 #14): only from the private copy whose bytes hash to
            # `digest`, never from the base folder, which others can write while it is read. If
            # the copy is refused, nothing is read and the next load copies again.
            # Not lazy: every weight is in memory when this returns.
            model, _ = load_model(verified())
            model.freeze()
            text, layers = _parts(model)
            self._check(model, text, layers)
            wanted = set(lora["target_modules"])
            names = {
                name
                for layer in layers
                for name, _ in layer.named_modules()
                if name.rsplit(".", 1)[-1] in wanted
            }
            if {n.rsplit(".", 1)[-1] for n in names} != wanted:
                raise WorkerError(
                    "trainer.unsupported", "the base model lacks a LoRA target module"
                )
            self.config = {
                "fine_tune_type": "lora",
                "num_layers": len(layers),
                "lora_parameters": {
                    "rank": lora["rank"],
                    # `alpha / rank`: the factor in front of `B A x`.
                    "scale": lora["alpha"] / lora["rank"],
                    "dropout": 0.0,
                    "keys": sorted(names),
                },
            }
            linear_to_lora_layers(model, len(layers), self.config["lora_parameters"])
            self.model, self.text, self.layers = model, text, layers
            # IDs index the embedding, and as targets the rows of the head (P2-L12).
            rows = self._embedding().weight.shape[0]
            head = getattr(text, "lm_head", None)
            self.vocabulary = rows if head is None else min(rows, head.weight.shape[0])
            self.loaded = key
        self._fresh(seed)

    def _fresh(self, seed: int) -> None:
        """A new adapter, which changes nothing yet, and a new optimizer."""
        key = mx.random.key(seed)
        adapter = {}
        for name, value in self.snapshot().items():
            if name.endswith("lora_a"):
                key, sub = mx.random.split(key)
                bound = value.shape[0] ** -0.5
                adapter[name] = mx.random.uniform(-bound, bound, value.shape, key=sub)
            else:
                adapter[name] = mx.zeros(value.shape)
        self.restore(adapter)
        mx.eval(adapter)
        self.first = {n: mx.zeros(v.shape) for n, v in adapter.items()}
        self.second = {n: mx.zeros(v.shape) for n, v in adapter.items()}
        self.steps = 0
        self.grads: dict[str, mx.array] = {}

    def _embedding(self) -> nn.Module:
        return self.text.model.embed_tokens

    def _head(self, hidden: mx.array) -> mx.array:
        hidden = self.text.model.norm(hidden)
        if (head := getattr(self.text, "lm_head", None)) is not None:
            return head(hidden)
        return self._embedding().as_linear(hidden)

    def _check(self, model: nn.Module, text: nn.Module, layers: list) -> None:
        """Our walk through the layers must be the model. Some scale embeddings or mix masks."""
        self.text = text
        tokens = mx.arange(1, 9)[None]
        h = text.model.embed_tokens(tokens)
        mask = create_attention_mask(h)
        try:
            for layer in layers:
                h = layer(h, mask, None)
            ours = self._head(h)
        except TypeError:
            ours = None
        if ours is None or not mx.allclose(ours, model(tokens), rtol=1e-3, atol=1e-2):
            raise WorkerError(
                "trainer.unsupported",
                "the architecture of the base model is not supported",
            )

    def snapshot(self) -> dict[str, mx.array]:
        return dict(tree_flatten(self.model.trainable_parameters()))

    def restore(self, adapter: dict[str, mx.array]) -> None:
        self.model.update(tree_unflatten(list(adapter.items())))

    # ------------------------------------------------------------ files

    def _adopt(self, weights: dict[str, mx.array]) -> None:
        own = self.snapshot()
        if own.keys() != weights.keys() or any(own[n].shape != w.shape for n, w in weights.items()):
            raise WorkerError("trainer.checkpoint", "the adapter does not fit the base model")
        self.restore({n: w.astype(mx.float32) for n, w in weights.items()})

    def load_adapter(self, file: Path) -> None:
        self._adopt(mx.load(str(file)))

    def save_adapter(self, folder: Path, base_model: str) -> None:
        # Half precision, as it is sent to rollout workers (TR-43). Training continues from the
        # full weights in the optimizer file.
        half = {n: v.astype(mx.float16) for n, v in self.snapshot().items()}
        mx.save_safetensors(str(folder / "adapters.safetensors"), half)
        config = json.dumps({"base_model": base_model, **self.config}, indent=2)
        (folder / "adapter_config.json").write_text(config)

    def save_state(self, file: Path) -> None:
        state = {f"w.{n}": v for n, v in self.snapshot().items()}
        state |= {f"m.{n}": v for n, v in self.first.items()}
        state |= {f"v.{n}": v for n, v in self.second.items()}
        mx.save_safetensors(str(file), state, {"steps": str(self.steps)})

    def load_state(self, file: Path) -> None:
        state, metadata = mx.load(str(file), return_metadata=True)

        def part(prefix: str) -> dict[str, mx.array]:
            return {n[2:]: v for n, v in state.items() if n.startswith(prefix)}

        self._adopt(part("w."))
        self.first, self.second = part("m."), part("v.")
        self.steps = int(metadata["steps"])

    # ------------------------------------------------------------ passes

    def _eval(self, *arrays) -> None:
        started = time.perf_counter()
        mx.eval(*arrays)
        self.longest = max(self.longest, time.perf_counter() - started)

    def _forward(self, rows: list[Row], keep: bool):
        """Hidden states of the last layer, and the inputs of all segments when `keep`."""
        width = max(len(r.tokens) for r in rows) - 1
        inputs = np.zeros((len(rows), width), dtype=np.int32)
        places = []
        for i, row in enumerate(rows):
            # The last token predicts nothing. Padding is on the right, where no token looks.
            inputs[i, : len(row.tokens) - 1] = row.tokens[:-1]
            places.append(i * width + row.own - 1)
        h = self._embedding()(mx.array(inputs))
        mask = create_attention_mask(h)
        starts = []
        for at in range(0, len(self.layers), self.segment):
            if keep:
                starts.append((at, h))
            for layer in self.layers[at : at + self.segment]:
                h = layer(h, mask, None)
            self._eval(h)
        return h, mask, mx.array(np.concatenate(places)), starts

    def _logps(self, hidden: mx.array, targets: mx.array) -> tuple[mx.array, mx.array]:
        logits = self._head(hidden).astype(mx.float32)
        logits = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        chosen = mx.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
        return chosen, logits

    def _read(self, rows: list[Row], hidden: mx.array, places: mx.array):
        """Log-probabilities of the model's tokens, one array per row, and the sum of entropies."""
        chosen = hidden.reshape(-1, hidden.shape[-1])[places]
        own = np.concatenate([r.tokens[r.own] for r in rows]).astype(np.int32)
        targets = mx.array(own)
        out, entropy = [], 0.0
        for at in range(0, len(own), LOGIT_CHUNK):
            part = slice(at, at + LOGIT_CHUNK)
            logp, all_logps = self._logps(chosen[part], targets[part])
            spread = -(mx.exp(all_logps) * all_logps).sum()
            self._eval(logp, spread)
            out.append(np.array(logp))
            entropy += spread.item()
        flat = np.concatenate(out)
        lengths = [len(r.own) for r in rows]
        return np.split(flat, np.cumsum(lengths)[:-1]), entropy, chosen, targets

    def score(self, rows: list[Row]) -> tuple[list[np.ndarray], float]:
        hidden, _, places, _ = self._forward(rows, keep=False)
        logps, entropy, _, _ = self._read(rows, hidden, places)
        return logps, entropy

    def accumulate(self, rows: list[Row], slopes: Slopes) -> float:
        hidden, mask, places, starts = self._forward(rows, keep=True)
        logps, entropy, chosen, targets = self._read(rows, hidden, places)
        push = np.concatenate(slopes(logps)).astype(np.float32)
        pushes = []
        for at in range(0, len(push), LOGIT_CHUNK):
            part = slice(at, at + LOGIT_CHUNK)
            wanted = targets[part]
            _, back = mx.vjp(
                lambda h, t=wanted: self._logps(h, t)[0],
                [chosen[part]],
                [mx.array(push[part])],
            )
            self._eval(back[0])
            pushes.append(back[0])
        flat = mx.zeros((hidden.shape[0] * hidden.shape[1], hidden.shape[2]), hidden.dtype)
        back = flat.at[places].add(mx.concatenate(pushes)).reshape(hidden.shape)
        for at, start in reversed(starts):
            back = self._segment_back(at, start, mask, back)
        return entropy

    def _segment_back(self, at, start, mask, back) -> mx.array:
        layers = self.layers[at : at + self.segment]
        flat = [tree_flatten(layer.trainable_parameters()) for layer in layers]
        names = [[n for n, _ in f] for f in flat]
        sizes = [len(f) for f in flat]

        def run(h, *weights):
            used = 0
            for layer, own, size in zip(layers, names, sizes, strict=True):

                def one(h, *w, layer=layer, own=own):
                    layer.update(tree_unflatten(list(zip(own, w, strict=True))))
                    return layer(h, mask, None)

                # Within a segment every layer is recomputed on the way back (MEM-04).
                h = mx.checkpoint(one)(h, *weights[used : used + size])
                used += size
            return h

        weights = [w for f in flat for _, w in f]
        try:
            _, (first, *grads) = mx.vjp(run, [start, *weights], [back])
        finally:
            # The trace left its own arrays in the layers.
            for layer, f in zip(layers, flat, strict=True):
                layer.update(tree_unflatten(f))
        prefix = self._prefixes()
        full = [f"{prefix[at + i]}.{n}" for i, own in enumerate(names) for n in own]
        for name, grad in zip(full, grads, strict=True):
            old = self.grads.get(name)
            self.grads[name] = grad if old is None else old + grad
        self._eval(first, *(self.grads[n] for n in full))
        return first

    def _prefixes(self) -> list[str]:
        """Path of each layer inside the whole model."""
        names = {id(m): n for n, m in self.model.named_modules()}
        return [names[id(layer)] for layer in self.layers]

    def update(self, rate: float, norm: float) -> None:
        """Adam with bias correction, after clipping the global gradient norm."""
        grads, self.grads = self.grads, {}
        total = mx.sqrt(sum(mx.square(g).sum() for g in grads.values()))
        if not mx.isfinite(total):
            raise WorkerError("trainer.diverged", "the gradient is not finite")
        factor = mx.minimum(norm / (total + 1e-6), 1.0)
        self.steps += 1
        old, new = self.snapshot(), {}
        fix_1, fix_2 = 1 - BETA_1**self.steps, 1 - BETA_2**self.steps
        for name, grad in grads.items():
            grad = grad * factor
            first = BETA_1 * self.first[name] + (1 - BETA_1) * grad
            second = BETA_2 * self.second[name] + (1 - BETA_2) * mx.square(grad)
            step = (first / fix_1) / (mx.sqrt(second / fix_2) + EPSILON)
            self.first[name], self.second[name] = first, second
            new[name] = old[name] - rate * step
        self.restore(new)
        self._eval(new, self.first, self.second)

    def discard(self) -> None:
        self.grads = {}

    # ------------------------------------------------------------ losses

    def grpo(self, logp, old, ref, advantage, scale, clip, beta):
        numbers = (logp, old, ref, advantage, scale)
        given = [mx.array(np.asarray(a, dtype=np.float32)) for a in numbers]
        run = mx.value_and_grad(lambda p: grpo_loss(p, *given[1:], clip, beta))
        (loss, kl), slope = run(given[0])
        mx.eval(loss, kl, slope)
        return loss.item(), np.array(slope), np.array(kl)

    def dpo(self, chosen, chosen_ref, rejected, rejected_ref, beta):
        # Differences first, in double precision: sums over long answers are large, and only
        # their small changes matter.
        gains = (
            mx.array((chosen - chosen_ref).astype(np.float32)),
            mx.array((rejected - rejected_ref).astype(np.float32)),
        )
        loss, slopes = mx.value_and_grad(lambda up, down: dpo_loss(up, down, beta), argnums=(0, 1))(
            *gains
        )
        mx.eval(loss, slopes)
        return loss.item(), np.array(slopes[0]), np.array(slopes[1])

    # ------------------------------------------------------------ host

    def set_limits(self, memory: int) -> None:
        # TR-51. Never `iogpu.wired_limit_mb`.
        mx.set_memory_limit(memory)
        mx.set_cache_limit(CACHE_BYTES)

    def memory(self) -> int:
        return mx.get_active_memory()

    def peak(self) -> int:
        return mx.get_peak_memory()

    def reset_peak(self) -> None:
        mx.reset_peak_memory()

    def longest_eval_ms(self) -> int:
        """Longest `mx.eval`. A command buffer is never longer than the evaluation it is part of."""
        longest, self.longest = self.longest, 0.0
        return int(longest * 1000)

    def shorten(self) -> bool:
        if self.segment == 1:
            return False
        self.segment //= 2
        return True
