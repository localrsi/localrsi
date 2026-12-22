"""`python -m localrsi_ml_zoo --socket <path>`."""

from __future__ import annotations

import sys

from . import __version__
from .protocol import Handler, Job, main, resident_bytes

LIBRARIES = ("lightgbm", "tabpfn", "timesfm", "torch", "numpy", "pyarrow", "blake3")


def make(job: Job) -> Handler:
    from .zoo import Zoo

    return Zoo(job)


def resident() -> int:
    """With the LightGBM process, once there is one."""
    models = sys.modules.get("localrsi_ml_zoo.models")
    return resident_bytes() + (models.LightGbm.child.resident() if models else 0)


def run() -> int:
    return main("ml_zoo", __version__, LIBRARIES, make, resident=resident)


if __name__ == "__main__":
    sys.exit(run())
