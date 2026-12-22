"""LightGBM in a process of its own.

LightGBM and PyTorch each load a copy of the OpenMP library. On macOS, using both in one process
hangs or crashes it, in any order. So the worker, which may load PyTorch for TabPFN, never imports
LightGBM. It starts `python -m localrsi_ml_zoo.booster` and talks to it over pipes, with the
container format of the model files. This also lets it stop a fit at once.
"""

from __future__ import annotations

import atexit
import importlib.util
import os
import selectors
import struct
import subprocess
import sys
from collections.abc import Callable
from typing import BinaryIO

import numpy as np

from .container import pack, unpack
from .protocol import WorkerError, resident_bytes

LENGTH = struct.Struct("<Q")
POLL_SECONDS = 0.05


class Child:
    """Starts on first use, and again after it was stopped."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        atexit.register(self.stop)

    def _start(self) -> subprocess.Popen:
        if self.process is None or self.process.poll() is not None:
            # `-P`: the run directory, where this starts, is not a place for modules.
            command = [sys.executable, "-P", "-m", __name__]
            source = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": path},
            )
        return self.process

    def stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.communicate()
            self.process = None

    def resident(self) -> int:
        process = self.process
        return resident_bytes(process.pid) if process and process.poll() is None else 0

    def call(
        self, header: dict, arrays: dict[str, np.ndarray], check: Callable[[], None]
    ) -> tuple[dict, dict[str, np.ndarray]]:
        """`check` runs while the child works. If it raises, the child is stopped."""
        if importlib.util.find_spec("lightgbm") is None:
            raise WorkerError("zoo.missing_library", "lightgbm is not installed")
        process = self._start()
        try:
            _send(process.stdin, pack(header, arrays))
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout, selectors.EVENT_READ)
                while not ready.select(POLL_SECONDS):
                    check()
            content = _receive(process.stdout)
            if content is None:
                raise EOFError
        except (OSError, EOFError) as error:
            self.stop()
            raise WorkerError("zoo.lightgbm", "the LightGBM process ended early") from error
        except BaseException:
            self.stop()
            raise
        header, arrays = unpack(content)
        if "error" in header:
            raise WorkerError(*header["error"])
        return header, arrays


def _send(pipe: BinaryIO, content: bytes) -> None:
    pipe.write(LENGTH.pack(len(content)))
    pipe.write(content)
    pipe.flush()


def _receive(pipe: BinaryIO) -> bytes | None:
    head = pipe.read(LENGTH.size)
    if len(head) < LENGTH.size:
        return None
    (size,) = LENGTH.unpack(head)
    content = pipe.read(size)
    return content if len(content) == size else None


# ---------------------------------------------------------------- in the child


def _answer(header: dict, arrays: dict, loaded: dict) -> tuple[dict, dict[str, np.ndarray]]:
    import lightgbm

    if header["op"] == "fit":
        quiet = {"verbosity": -1}
        data = lightgbm.Dataset(
            arrays["x"], arrays["y"], categorical_feature=header["categorical"], params=quiet
        )
        parent = os.getppid()

        def alive(_) -> None:
            if os.getppid() != parent:
                os._exit(1)

        booster = lightgbm.train(header["settings"], data, header["trees"], callbacks=[alive])
        return {"text": booster.model_to_string()}, {}
    if loaded.get("text") != header["text"]:
        loaded["model"] = lightgbm.Booster(model_str=header["text"])
        loaded["text"] = header["text"]
    out = loaded["model"].predict(arrays["x"], num_threads=header["threads"])
    return {}, {"out": np.asarray(out, dtype=np.float64)}


def run() -> int:
    # Whatever a library prints must not end up between the messages.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    loaded: dict = {}
    while (content := _receive(sys.stdin.buffer)) is not None:
        header, arrays = unpack(content)
        try:
            reply = _answer(header, arrays, loaded)
        except (ImportError, OSError):  # `OSError`: the OpenMP library is missing
            error = ["zoo.missing_library", "lightgbm could not be loaded"]
            reply = {"error": error}, {}
        except MemoryError:
            error = ["zoo.out_of_memory", "LightGBM ran out of memory", "transient"]
            reply = {"error": error}, {}
        except Exception as problem:
            # Only the type: the text of an error can quote data.
            reply = {"error": ["zoo.lightgbm", f"LightGBM: {type(problem).__name__}"]}, {}
        _send(out, pack(*reply))
    return 0


if __name__ == "__main__":
    sys.exit(run())
