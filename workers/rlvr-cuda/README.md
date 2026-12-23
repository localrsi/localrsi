# rlvr-cuda

LoRA training on one NVIDIA GPU for `localrsi`: RFT, DPO, GRPO and Dr. GRPO. It speaks the same
protocol as `rlvr-mlx` and shares its `protocol.py`, `trainer.py`, `reference.py` and
`snapshot.py`.

```sh
uv sync --extra unsloth                                 # or without, for plain transformers
uv run python -P -m localrsi_rlvr_cuda --socket <path>  # 32-byte token on stdin
uv run python -m unittest discover -s tests -t .        # on the CPU
```

The base model is loaded in 4 bits, by Unsloth if it is installed. LoRA layers, losses and training
loop are our own, so results do not depend on the version of a training library. Adapters are saved
with PEFT names and `adapter_config.json`, which vLLM loads.

The tests run the engine on the CPU with a tiny random model. Where `mlx-lm` is installed too, they
also compare its log-probabilities and gradients with those of `rlvr-mlx`. Loading in 4 bits,
Unsloth and the GPU memory limit need a CUDA device and are not covered by the tests.
