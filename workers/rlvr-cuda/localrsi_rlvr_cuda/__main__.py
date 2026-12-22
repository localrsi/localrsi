"""`python -m localrsi_rlvr_cuda --socket <path>`."""

from __future__ import annotations

import sys

from . import __version__
from .protocol import Handler, Job, WorkerError, main

LIBRARIES = (
    "torch",
    "transformers",
    "unsloth",
    "bitsandbytes",
    "numpy",
    "pyarrow",
    "blake3",
)


def make(job: Job) -> Handler:
    """Runs at the first request, after the handshake: importing PyTorch takes seconds."""
    try:
        import torch

        from .engine import TorchEngine
    except ImportError as error:
        raise WorkerError(
            "worker.missing_library", "torch and transformers are not installed"
        ) from error
    if not torch.cuda.is_available():
        raise WorkerError("worker.no_accelerator", "this worker needs a CUDA device")
    from .host import Watch
    from .models import resolve
    from .trainer import Trainer

    return Trainer(job, TorchEngine(), resolve, Watch())


def accelerator() -> int:
    # Only once PyTorch is loaded: a heartbeat must not be the one to import it.
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    return cuda.memory_allocated() if cuda and cuda.is_initialized() else 0


def run() -> int:
    return main("rlvr_cuda", __version__, LIBRARIES, make, accelerator)


if __name__ == "__main__":
    sys.exit(run())
