"""`python -m localrsi_rlvr_mlx --socket <path>`."""

from __future__ import annotations

import sys

from . import __version__
from .protocol import Handler, Job, WorkerError, main

LIBRARIES = ("mlx", "mlx-lm", "numpy", "pyarrow", "blake3")


def make(job: Job) -> Handler:
    """Runs at the first request, after the handshake: importing MLX takes seconds."""
    try:
        from .engine import MlxEngine
    except ImportError as error:
        raise WorkerError("worker.missing_library", "mlx and mlx-lm are not installed") from error
    from .host import Watch
    from .models import resolve
    from .trainer import Trainer

    return Trainer(job, MlxEngine(), resolve, Watch())


def accelerator() -> int:
    # Only once MLX is loaded: a heartbeat must not be the one to import it.
    core = sys.modules.get("mlx.core")
    return core.get_active_memory() if core else 0


def run() -> int:
    return main("rlvr_mlx", __version__, LIBRARIES, make, accelerator)


if __name__ == "__main__":
    sys.exit(run())
