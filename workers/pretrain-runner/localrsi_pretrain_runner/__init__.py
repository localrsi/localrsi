"""`pretrain-research` sidecar for localrsi (spec: docs/sdlc/09-RESEARCH-TEMPLATES-AND-KERNEL.md).

The package trains small byte-level language models from a declarative genome, measures
bits-per-byte on hash-locked evaluation corpora and turns the result into a deterministic,
multiplicative reward. It needs only the Python standard library. NumPy, MLX and PyTorch are
optional and imported lazily.
"""

__all__ = ["__version__", "SCHEMA_VERSION", "WORKER_KIND"]

__version__ = "0.1.0"
SCHEMA_VERSION = 1
WORKER_KIND = "pretrain_runner"
