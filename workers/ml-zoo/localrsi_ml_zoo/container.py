"""The file of a fitted model: a JSON header and raw arrays.

No pickle: loading a model must never run code from its file. The same content always gives the same
bytes, so the hash of the file names the model.
"""

from __future__ import annotations

import json
import struct

import numpy as np

from .protocol import WorkerError

MAGIC = b"LRSIZOO1"
KINDS = {"<f8", "<f4", "<i8", "<i4"}


def pack(header: dict, arrays: dict[str, np.ndarray]) -> bytes:
    parts, listed = [], []
    for name, array in sorted(arrays.items()):
        array = np.ascontiguousarray(array)
        if array.dtype.str not in KINDS:
            raise TypeError(f"cannot store {array.dtype}")
        listed.append([name, array.dtype.str, list(array.shape)])
        parts.append(array.tobytes())
    head = json.dumps({"header": header, "arrays": listed}, sort_keys=True, allow_nan=False)
    head = head.encode()
    return b"".join([MAGIC, struct.pack("<Q", len(head)), head, *parts])


def unpack(content: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    try:
        if content[:8] != MAGIC:
            raise ValueError
        (size,) = struct.unpack_from("<Q", content, 8)
        head = json.loads(content[16 : 16 + size])
        at, arrays = 16 + size, {}
        for name, kind, shape in head["arrays"]:
            if kind not in KINDS:
                raise ValueError
            count = int(np.prod(shape, dtype=np.int64))
            array = np.frombuffer(content, dtype=kind, count=count, offset=at)
            arrays[name] = array.reshape(shape)
            at += array.nbytes
        if at != len(content):
            raise ValueError
        return head["header"], arrays
    except (ValueError, KeyError, TypeError, struct.error) as error:
        raise WorkerError("zoo.artifact", "the model file is damaged") from error
