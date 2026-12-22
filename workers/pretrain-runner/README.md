# `pretrain-runner`

The sidecar behind the `pretrain-research` template (`docs/sdlc/09-RESEARCH-TEMPLATES-AND-KERNEL.md`, section B.3). It trains small byte-level language models from a declarative genome, measures bits per byte on hash-locked evaluation corpora and returns a deterministic, multiplicative reward. The Rust core decides what to train next and what to certify. This worker only measures.

It needs nothing beyond the Python standard library (3.11 or later). NumPy, MLX and PyTorch are optional extras and are imported lazily.

| Module | Purpose |
| :--- | :--- |
| `genome.py` | Schema and validation (PG-01 to PG-05), parameter counts, the MAP-Elites descriptor, and the exact, coarse and sketch novelty keys with the novelty gate |
| `eval_gate.py` | 60/40 document-hash split, partition locks, contamination audit, BPB, hard gates, reward, Sealed paired bootstrap |
| `engine.py` | Backend registry, curriculum sampler, LR schedules, the budgeted training loop with rung cutoffs |
| `numpy_backend.py` | Reference transformer with a hand-written backward pass (RMSNorm, RoPE, GQA/MQA, QK-norm, 5 activations, tying, AdamW, Muon) |
| `python_backend.py` | Pure-stdlib byte MLP-LM proxy, always available |
| `mlx_backend.py`, `torch_backend.py` | The same transformer on Apple Silicon and CUDA |
| `frames.py`, `server.py` | `02` section 7.2 frames and the Unix domain socket worker loop |
| `runner.py` | The five operations: `preflight`, `fingerprint`, `audit_corpus`, `train_rung`, `evaluate_sealed` |
| `corpus.py` | Directory loader and a seeded synthetic corpus |

## Run

```sh
# from the repository root
PYTHONPATH=workers/pretrain-runner python3 -m unittest discover -s workers/pretrain-runner/tests -v
PYTHONPATH=workers/pretrain-runner python3 -m localrsi_pretrain_runner --demo
PYTHONPATH=workers/pretrain-runner python3 -m localrsi_pretrain_runner --config run.json --out receipt.json
PYTHONPATH=workers/pretrain-runner python3 -m localrsi_pretrain_runner --backends
```

`serve <socket>` is the worker mode the core uses. The core appends the socket path as the last argument and writes the one-time token to stdin (`02` section 7.1). Standalone mode never opens the Sealed Vault. `evaluate_sealed` runs only through the core's Vault Gate, which charges `vault-ledger.db` first. Exit codes follow `01` section 2.2: 0 done, 1 failure, 2 usage, 3 policy refusal, 5 resource preflight.

## Determinism

Initialization, batch sampling and the bootstrap draw from SplitMix64 keyed by the request seed. The NumPy backend seeds PCG64 from that stream. Rungs on a wall-clock budget are fair for ranking. The receipt pins the number of steps reached, and reproduction and the Sealed look train for exactly that many steps. On one machine the NumPy and pure-Python backends reproduce losses and BPB bit for bit. Tests use a fake clock and never depend on wall time.
