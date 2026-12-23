"""LoRA training in PyTorch. The base comes from Unsloth in 4 bits, or from `transformers`.

The LoRA layers are our own, so that names, scale and initial values do not depend on a library
version. Files use the PEFT names, which vLLM loads.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from .losses import dpo_loss, grpo_loss
from .protocol import WorkerError
from .trainer import Row, Slopes

LOGIT_CHUNK = 256
PREFIX = "base_model.model."


class LoraLinear(torch.nn.Module):
    """`base(x) + (alpha / rank) B A x`, with the small matrices in full precision."""

    def __init__(self, base: torch.nn.Module, rank: int, scale: float, device):
        super().__init__()
        self.base, self.scale = base, scale
        self.lora_A = torch.nn.Parameter(torch.empty(rank, base.in_features, device=device))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        with torch.autocast(x.device.type, enabled=False):
            z = (x.float() @ self.lora_A.T) @ self.lora_B.T
        return y + (self.scale * z).to(y.dtype)


def load_base(folder: Path, device: str) -> torch.nn.Module:
    """In 4 bits on a GPU; as stored on a CPU, for tests."""
    if device != "cuda":
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32)
    kind = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        four_bits = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=kind,
            bnb_4bit_use_double_quant=True,
        )
        return AutoModelForCausalLM.from_pretrained(
            folder, dtype=kind, quantization_config=four_bits, device_map={"": 0}
        )
    model, _ = FastLanguageModel.from_pretrained(
        str(folder), dtype=kind, load_in_4bit=True, max_seq_length=None
    )
    return model


def _memory_errors(method):
    """The trainer knows `MemoryError`. PyTorch has a type of its own."""

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except torch.OutOfMemoryError as error:
            self.discard()
            raise MemoryError from error

    return run


class TorchEngine:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.loaded: tuple | None = None
        self.model = None

    # ------------------------------------------------------------ model

    @_memory_errors
    def load(self, lora: dict, seed: int, digest: str, verified: Callable[[], Path]) -> None:
        # `11d`, High: by the digest the files were verified under, never by their path. A folder
        # whose files changed has another digest and is read again.
        key = (digest, json.dumps(lora, sort_keys=True))
        if self.loaded != key:
            self.loaded = self.model = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
            # `11e`, High (P5-C2a-fix3 #14): only from the private copy whose bytes hash to
            # `digest`, never from the base folder, which others can write while it is read. If
            # the copy is refused, nothing is read and the next load copies again.
            model = load_base(verified(), self.device)
            model.requires_grad_(False)
            wanted = set(lora["target_modules"])
            decoder = model.get_decoder()
            inside = {id(m) for m in decoder.modules()}
            targets = [
                (name, module)
                for name, module in model.named_modules()
                if name.rsplit(".", 1)[-1] in wanted
                and hasattr(module, "in_features")
                and id(module) in inside
            ]
            if {n.rsplit(".", 1)[-1] for n, _ in targets} != wanted:
                raise WorkerError(
                    "trainer.unsupported", "the base model lacks a LoRA target module"
                )
            self.adapters: dict[str, torch.nn.Parameter] = {}
            for name, module in targets:
                parent, _, leaf = name.rpartition(".")
                wrapped = LoraLinear(
                    module, lora["rank"], lora["alpha"] / lora["rank"], self.device
                )
                setattr(model.get_submodule(parent), leaf, wrapped)
                self.adapters[f"{PREFIX}{name}.lora_A.weight"] = wrapped.lora_A
                self.adapters[f"{PREFIX}{name}.lora_B.weight"] = wrapped.lora_B
            # Every layer is recomputed on the way back (MEM-04). This needs training mode; the
            # adapters have no dropout, and `eval` of the rest is the same for these models.
            model.config.use_cache = False
            model.gradient_checkpointing_enable({"use_reentrant": False})
            model.train()
            self.model, self.decoder = model, decoder
            self.head = model.get_output_embeddings()
            # IDs index the embedding, and as targets the rows of the head (P2-L12).
            rows = model.get_input_embeddings().weight.shape[0]
            self.vocabulary = min(rows, self.head.weight.shape[0])
            self.config = {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": lora["rank"],
                "lora_alpha": lora["alpha"],
                "lora_dropout": 0.0,
                "bias": "none",
                "target_modules": sorted(wanted),
            }
            self.loaded = key
        self._fresh(seed)

    def _fresh(self, seed: int) -> None:
        """A new adapter, which changes nothing yet, and a new optimizer."""
        random = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, weight in self.adapters.items():
                if name.endswith("lora_A.weight"):
                    bound = weight.shape[1] ** -0.5
                    value = torch.rand(weight.shape, generator=random) * 2 - 1
                    weight.copy_(value * bound)
                else:
                    weight.zero_()
        self._optimizer()

    def _optimizer(self) -> None:
        self.optimizer = torch.optim.Adam(self.adapters.values(), lr=0.0, foreach=False)
        self.discard()

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {n: w.detach().clone() for n, w in self.adapters.items()}

    def restore(self, adapter: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, weight in self.adapters.items():
                weight.copy_(adapter[name])

    # ------------------------------------------------------------ files

    def _read(self, file: Path) -> tuple[dict[str, torch.Tensor], dict]:
        with safe_open(file, framework="pt") as opened:
            tensors = {n: opened.get_tensor(n) for n in opened.keys()}  # noqa: SIM118
            return tensors, opened.metadata() or {}

    def _adopt(self, weights: dict[str, torch.Tensor]) -> None:
        own = self.adapters
        if own.keys() != weights.keys() or any(own[n].shape != w.shape for n, w in weights.items()):
            raise WorkerError("trainer.checkpoint", "the adapter does not fit the base model")
        self.restore(weights)

    def load_adapter(self, file: Path) -> None:
        self._adopt(self._read(file)[0])

    def save_adapter(self, folder: Path, base_model: str) -> None:
        # Half precision, as it is sent to rollout workers (TR-43). Training continues from the
        # full weights in the optimizer file.
        half = {n: w.half().cpu().contiguous() for n, w in self.snapshot().items()}
        save_file(half, folder / "adapters.safetensors")
        config = {"base_model_name_or_path": base_model, **self.config}
        (folder / "adapter_config.json").write_text(json.dumps(config, indent=2))

    def save_state(self, file: Path) -> None:
        out, steps = {}, 0
        for name, weight in self.adapters.items():
            state = self.optimizer.state.get(weight, {})
            zero = torch.zeros_like(weight)
            out[f"w.{name}"] = weight.detach()
            out[f"m.{name}"] = state.get("exp_avg", zero)
            out[f"v.{name}"] = state.get("exp_avg_sq", zero)
            steps = int(state.get("step", 0))
        save_file(
            {n: t.cpu().contiguous().clone() for n, t in out.items()},
            file,
            {"steps": str(steps)},
        )

    def load_state(self, file: Path) -> None:
        state, metadata = self._read(file)
        self._adopt({n[2:]: t for n, t in state.items() if n.startswith("w.")})
        self._optimizer()
        for name, weight in self.adapters.items():
            self.optimizer.state[weight] = {
                "step": torch.tensor(float(metadata["steps"])),
                "exp_avg": state[f"m.{name}"].to(self.device),
                "exp_avg_sq": state[f"v.{name}"].to(self.device),
            }

    # ------------------------------------------------------------ passes

    def _hidden(self, rows: list[Row]) -> tuple[torch.Tensor, torch.Tensor]:
        """Final hidden states where the model's own tokens are predicted, and those tokens."""
        width = max(len(r.tokens) for r in rows) - 1
        inputs = np.zeros((len(rows), width), dtype=np.int64)
        seen = np.zeros((len(rows), width), dtype=np.int64)
        places = []
        for i, row in enumerate(rows):
            inputs[i, : len(row.tokens) - 1] = row.tokens[:-1]
            seen[i, : len(row.tokens) - 1] = 1
            places.append(i * width + row.own - 1)
        move = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        out = self.decoder(
            input_ids=move(inputs), attention_mask=move(seen), use_cache=False
        ).last_hidden_state
        own = np.concatenate([r.tokens[r.own] for r in rows]).astype(np.int64)
        flat = out.reshape(-1, out.shape[-1])
        return flat[move(np.concatenate(places))], move(own)

    def _logps(self, hidden: torch.Tensor, targets: torch.Tensor):
        logits = torch.log_softmax(self.head(hidden).float(), dim=-1)
        with torch.no_grad():
            entropy = -(logits.exp() * logits).sum()
        return logits.gather(1, targets[:, None])[:, 0], entropy

    def _read_out(self, rows: list[Row]) -> tuple[torch.Tensor, float]:
        kind = getattr(self.model, "dtype", torch.float32)
        mixed = kind in (torch.bfloat16, torch.float16)
        with torch.autocast(self.device, dtype=kind if mixed else None, enabled=mixed):
            hidden, targets = self._hidden(rows)
            out, entropy = [], 0.0
            for h, t in zip(hidden.split(LOGIT_CHUNK), targets.split(LOGIT_CHUNK), strict=True):
                # The logits of a chunk are computed again on the way back (MEM-03).
                logp, spread = checkpoint(self._logps, h, t, use_reentrant=False)
                out.append(logp)
                entropy += float(spread)
        return torch.cat(out), entropy

    def _split(self, rows: list[Row], flat: torch.Tensor) -> list[np.ndarray]:
        lengths = [len(r.own) for r in rows]
        return np.split(flat.detach().float().cpu().numpy(), np.cumsum(lengths)[:-1])

    @_memory_errors
    def score(self, rows: list[Row]) -> tuple[list[np.ndarray], float]:
        with torch.no_grad():
            logps, entropy = self._read_out(rows)
        return self._split(rows, logps), entropy

    @_memory_errors
    def accumulate(self, rows: list[Row], slopes: Slopes) -> float:
        logps, entropy = self._read_out(rows)
        push = np.concatenate(slopes(self._split(rows, logps))).astype(np.float32)
        logps.backward(torch.from_numpy(push).to(self.device))
        return entropy

    @_memory_errors
    def update(self, rate: float, norm: float) -> None:
        total = torch.nn.utils.clip_grad_norm_(self.adapters.values(), norm)
        if not torch.isfinite(total):
            self.discard()
            raise WorkerError("trainer.diverged", "the gradient is not finite")
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()
        self.discard()

    def discard(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    # ------------------------------------------------------------ losses

    def grpo(self, logp, old, ref, advantage, scale, clip, beta):
        # On the CPU in double precision: a few thousand numbers, next to billions of weights.
        numbers = (logp, old, ref, advantage, scale)
        given = [torch.from_numpy(np.asarray(a, dtype=np.float64)) for a in numbers]
        given[0].requires_grad_()
        loss, kl = grpo_loss(*given, clip, beta)
        (slope,) = torch.autograd.grad(loss, given[0])
        return loss.item(), slope.numpy(), kl.detach().numpy()

    def dpo(self, chosen, chosen_ref, rejected, rejected_ref, beta):
        up = torch.from_numpy(chosen - chosen_ref).requires_grad_()
        down = torch.from_numpy(rejected - rejected_ref).requires_grad_()
        loss = dpo_loss(up, down, beta)
        first, second = torch.autograd.grad(loss, (up, down))
        return loss.item(), first.numpy(), second.numpy()

    # ------------------------------------------------------------ host

    def set_limits(self, memory: int) -> None:
        self.budget = memory
        if self.device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, memory / total))

    def memory(self) -> int:
        return torch.cuda.memory_allocated() if self.device == "cuda" else self._weights()

    def peak(self) -> int:
        return torch.cuda.max_memory_allocated() if self.device == "cuda" else self._weights()

    def _weights(self) -> int:
        """A lower bound without a GPU, where only tests run."""
        return sum(p.nbytes for p in self.model.parameters())

    def reset_peak(self) -> None:
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def longest_eval_ms(self) -> None:
        return None

    def shorten(self) -> bool:
        return False
