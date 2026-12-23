# rlvr-mlx

LoRA training on Apple silicon for `localrsi`: RFT, DPO, GRPO and Dr. GRPO. The core starts this
worker when a job needs it, and talks to it over a Unix socket (`docs/sdlc/02-ARCHITECTURE.md`,
section 7).

```sh
uv sync
uv run python -P -m localrsi_rlvr_mlx --socket <path>   # 32-byte token on stdin
uv run python -m unittest discover -s tests -t .
```

The working directory is the run directory. The weights of a base model come from `models/<name>`
in the project, from the Hugging Face cache, or from a pinned revision on Hugging Face.

| File | Content |
|---|---|
| `protocol.py` | Frames, Arrow IPC, file handoff, heartbeats, cancel. The same file in all workers |
| `trainer.py` | Jobs, batches, learning rate, checkpoints, preflight. The same file in `rlvr-cuda` |
| `reference.py` | The losses in NumPy, which the tests trust. The same file in `rlvr-cuda` |
| `snapshot.py` | The private copy of the base weights, the only folder the engine reads. The same file in `rlvr-cuda` |
| `losses.py` | The losses in MLX: our own, as `docs/sdlc/05` TR-32 asks |
| `engine.py` | Model, LoRA layers, gradients layer by layer, optimizer |
| `host.py` | Memory pressure, swap and heat of the Mac |

The gradient is computed a few layers at a time, each in its own evaluation. That bounds memory
(MEM-04) and keeps GPU command buffers short: macOS ends one that runs for about five seconds.

`../fixtures/loss_parity.json` holds loss values that NumPy, MLX, PyTorch and the Rust core must
all reproduce. `../fixtures/make_loss_parity.py` writes it.
