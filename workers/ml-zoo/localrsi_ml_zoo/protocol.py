"""Wire protocol between the Rust core and a Python worker (`docs/sdlc/02-ARCHITECTURE.md`, 7).

The three workers carry the same copy of this file, so each can be installed alone. A test
compares the copies. The types mirror `crates/localrsi-types/src/sidecar.rs`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import resource
import socket
import struct
import sys
import threading
import traceback
from collections.abc import Callable, Iterable, Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

MAGIC = b"LRSI"
VERSION = 1
HEADER = struct.Struct("<4sHBBIIQQ")

HELLO, WELCOME, REQUEST, DATA, FILE = 1, 2, 3, 4, 5
END_OF_DATA, REPLY, HEARTBEAT, CANCEL, SHUTDOWN = 6, 7, 8, 9, 10

MAX_CONTROL_BYTES = 1024 * 1024
MAX_DATA_BYTES = 8 * 1024 * 1024
# Payload totals above this go through a file.
FILE_HANDOFF_BYTES = 64 * 1024 * 1024
TOKEN_BYTES = 32
SCHEMA_VERSION = 1


def max_payload(kind: int) -> int:
    if kind == DATA:
        return MAX_DATA_BYTES
    if kind in (END_OF_DATA, CANCEL, SHUTDOWN):
        return 0
    return MAX_CONTROL_BYTES


class ProtocolError(Exception):
    """The peer broke the protocol. The connection cannot be used any more."""


class WorkerError(Exception):
    """An error with a stable code. It becomes a `Failed` reply. The message holds no data."""

    def __init__(self, code: str, message: str, kind: str = "permanent"):
        super().__init__(message)
        self.code, self.message, self.kind = code, message, kind


class Cancelled(WorkerError):
    def __init__(self) -> None:
        super().__init__("worker.cancelled", "the request was cancelled", "cancelled")


# ---------------------------------------------------------------- blake3

_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)  # fmt: skip
_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_MASK = 0xFFFFFFFF
_CHUNK_START, _CHUNK_END, _PARENT, _ROOT = 1, 2, 4, 8


def _compress(cv, block, counter, length, flags):
    s = [*cv, *_IV[:4], counter & _MASK, counter >> 32, length, flags]
    words = block

    def g(a, b, c, d, x, y):
        s[a] = (s[a] + s[b] + x) & _MASK
        s[d] ^= s[a]
        s[d] = (s[d] >> 16 | s[d] << 16) & _MASK
        s[c] = (s[c] + s[d]) & _MASK
        s[b] ^= s[c]
        s[b] = (s[b] >> 12 | s[b] << 20) & _MASK
        s[a] = (s[a] + s[b] + y) & _MASK
        s[d] ^= s[a]
        s[d] = (s[d] >> 8 | s[d] << 24) & _MASK
        s[c] = (s[c] + s[d]) & _MASK
        s[b] ^= s[c]
        s[b] = (s[b] >> 7 | s[b] << 25) & _MASK

    for _ in range(7):
        m = words
        g(0, 4, 8, 12, m[0], m[1])
        g(1, 5, 9, 13, m[2], m[3])
        g(2, 6, 10, 14, m[4], m[5])
        g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9])
        g(1, 6, 11, 12, m[10], m[11])
        g(2, 7, 8, 13, m[12], m[13])
        g(3, 4, 9, 14, m[14], m[15])
        words = [m[i] for i in _PERMUTATION]
    return [s[i] ^ s[i + 8] for i in range(8)]


def _chunk(data, counter, root):
    cv, blocks = _IV, [data[i : i + 64] for i in range(0, len(data), 64)] or [b""]
    for i, block in enumerate(blocks):
        flags = (_CHUNK_START if i == 0 else 0) | (_CHUNK_END | root if i == len(blocks) - 1 else 0)
        words = struct.unpack("<16I", bytes(block).ljust(64, b"\0"))
        cv = _compress(cv, words, counter, len(block), flags)
    return cv


def _subtree(data, counter, root):
    if len(data) <= 1024:
        return _chunk(data, counter, root)
    chunks = (len(data) - 1) // 1024
    left = 1024 << (chunks.bit_length() - 1)
    parts = _subtree(data[:left], counter, 0) + _subtree(data[left:], counter + left // 1024, 0)
    return _compress(_IV, parts, 0, 64, _PARENT | root)


def pure_blake3(data: bytes) -> bytes:
    """Reference implementation, for machines without the `blake3` package. About 1 MB/s."""
    return struct.pack("<8I", *_subtree(memoryview(data), 0, _ROOT))


def blake3(data: bytes) -> bytes:
    try:
        from blake3 import blake3 as native
    except ImportError:
        return pure_blake3(data)
    return native(data).digest()


def hash_parts(domain: str, parts: Iterable[bytes]) -> str:
    """`ContentHash::of_parts`: every part has a length prefix, so parts cannot run together."""
    out = bytearray()
    for part in (domain.encode(), *parts):
        out += len(part).to_bytes(8, "little")
        out += part
    return blake3(bytes(out)).hex()


HASH_CHUNK = 16 * 1024 * 1024


def hash_files(domain: str, folder: Path, names: Iterable[str]) -> str:
    """`hash_parts(domain, [name, content, ...])` over files in `folder`, in the given order.

    Read in chunks, so a weight file of many GB is never in memory at once. Needs the native
    `blake3`: the reference implementation would take hours.
    """
    try:
        from blake3 import blake3 as native
    except ImportError as error:
        message = "blake3 is not installed"
        raise WorkerError("worker.missing_library", message) from error
    hasher = native(max_threads=native.AUTO)
    hasher.update(len(domain.encode()).to_bytes(8, "little") + domain.encode())
    buffer = memoryview(bytearray(HASH_CHUNK))
    for name in names:
        hasher.update(len(name.encode()).to_bytes(8, "little") + name.encode())
        with (folder / name).open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            hasher.update(size.to_bytes(8, "little"))
            left = size
            while left and (n := file.readinto(buffer[: min(left, HASH_CHUNK)])):
                hasher.update(buffer[:n])
                left -= n
        if left:
            raise WorkerError("worker.file_changed", "a file changed while it was hashed")
    return hasher.hexdigest()


# ---------------------------------------------------------------- frames


class Connection:
    """Frames over one stream socket. Sending is thread-safe: heartbeats have their own thread."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._sent = self._received = 0
        self._lock = threading.Lock()

    def send(self, kind: int, payload: bytes = b"", request: int = 0) -> None:
        size = len(payload)
        if size > max_payload(kind):
            raise ProtocolError("payload exceeds the limit for its kind")
        with self._lock:
            header = HEADER.pack(MAGIC, VERSION, kind, 0, request, 0, self._sent, size)
            self._sent += 1
            self.sock.sendall(header)
            if size:
                self.sock.sendall(payload)

    def send_json(self, kind: int, body: Any, request: int = 0) -> None:
        text = json.dumps(body, allow_nan=False, separators=(",", ":"))
        self.send(kind, text.encode(), request)

    def _fill(self, view: memoryview) -> bool:
        """Reads exactly `len(view)` bytes. `False` when the peer closed before the first one."""
        at = 0
        while at < len(view):
            n = self.sock.recv_into(view[at:])
            if n == 0:
                if at == 0:
                    return False
                raise ProtocolError("the connection ended inside a frame")
            at += n
        return True

    def receive(self) -> tuple[int, int, Any] | None:
        """Kind, request ID and payload of the next frame. `None` at the end of the connection."""
        raw = bytearray(HEADER.size)
        if not self._fill(memoryview(raw)):
            return None
        magic, version, kind, flags, request, reserved, sequence, size = HEADER.unpack(raw)
        if magic != MAGIC:
            raise ProtocolError("bad magic")
        if version != VERSION:
            raise ProtocolError("unsupported protocol version")
        if flags or reserved:
            raise ProtocolError("reserved bits are set")
        if not HELLO <= kind <= SHUTDOWN:
            raise ProtocolError("unknown frame kind")
        if sequence != self._received:
            raise ProtocolError("gap in the sequence")
        # Before any memory is allocated for the payload.
        if size > max_payload(kind):
            raise ProtocolError("payload exceeds the limit for its kind")
        self._received += 1
        if not size:
            return kind, request, b""
        payload = _aligned(size) if kind == DATA else bytearray(size)
        if not self._fill(memoryview(payload).cast("B")):
            raise ProtocolError("the connection ended inside a frame")
        return kind, request, payload


def _aligned(size: int) -> Any:
    """Arrow buffers want 64-byte alignment; then arrays point into the frame without a copy."""
    import pyarrow as pa

    return pa.allocate_buffer(size)


# ---------------------------------------------------------------- Arrow


class BatchReader:
    """Record batches from the `Data` and `File` frames of one request."""

    def __init__(self, folder: Path):
        self.folder, self.schema, self.batches = folder.resolve(), None, []

    def data(self, payload: Any) -> None:
        import pyarrow as pa

        source = pa.BufferReader(payload)
        while source.tell() < len(payload):
            try:
                message = pa.ipc.read_message(source)
                if message.type == "schema":
                    if self.schema is not None:
                        raise ProtocolError("a request has one schema")
                    self.schema = pa.ipc.read_schema(message)
                elif self.schema is None:
                    raise ProtocolError("a batch came before the schema")
                else:
                    self.batches.append(pa.ipc.read_record_batch(message, self.schema))
            except EOFError:  # the end marker of an Arrow stream
                break
            except pa.ArrowInvalid as error:
                raise ProtocolError("a data frame is not valid Arrow IPC") from error

    def file(self, payload: bytes) -> None:
        import pyarrow as pa

        handoff = json.loads(payload)
        path = (self.folder / handoff["path"]).resolve()
        if not path.is_relative_to(self.folder):
            raise ProtocolError("a data file is outside the run directory")
        with pa.memory_map(str(path), "r") as mapped:
            content = mapped.read_buffer()
            if len(content) != handoff["bytes"] or blake3(content).hex() != handoff["hash"]:
                raise ProtocolError("a data file does not match its hash")
            reader = pa.ipc.open_file(content)
            self.schema = reader.schema
            self.batches += [reader.get_batch(i) for i in range(reader.num_record_batches)]


def send_batches(connection: Connection, request: int, batches: list, folder: Path) -> None:
    """Sends `batches` in frames of at most 8 MiB, or as one file when they are large."""
    import pyarrow as pa

    if not batches:
        return
    if sum(b.nbytes for b in batches) > FILE_HANDOFF_BYTES:
        path = folder / f"out-{request}.arrow"
        with (
            pa.OSFile(str(path), "wb") as sink,
            pa.ipc.new_file(sink, batches[0].schema) as writer,
        ):
            for batch in batches:
                writer.write_batch(batch)
        content = path.read_bytes()
        body = {
            "path": path.name,
            "bytes": len(content),
            "hash": blake3(content).hex(),
        }
        connection.send_json(FILE, body, request)
    else:
        connection.send(DATA, batches[0].schema.serialize(), request)
        todo = list(reversed(batches))
        while todo:
            batch = todo.pop()
            message = batch.serialize()
            if len(message) <= MAX_DATA_BYTES:
                connection.send(DATA, message, request)
            elif batch.num_rows < 2:
                raise WorkerError("worker.row_too_large", "one row is larger than a frame")
            else:
                half = batch.num_rows // 2
                todo += [batch.slice(half), batch.slice(0, half)]
    connection.send(END_OF_DATA, b"", request)


# ---------------------------------------------------------------- memory


def resident_bytes(pid: int = 0) -> int:
    """Resident memory of a process now, not its peak. By default of this one."""
    own = pid in (0, os.getpid())
    try:
        if sys.platform == "darwin":
            # `struct proc_taskinfo` starts with the virtual and the resident size.
            buffer = (ctypes.c_uint64 * 12)()
            size = ctypes.sizeof(buffer)
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
            read = libproc.proc_pidinfo(pid or os.getpid(), 4, ctypes.c_uint64(0), buffer, size)
            if read == size:
                return int(buffer[1])
        else:
            pages = int(Path(f"/proc/{pid or 'self'}/statm").read_text().split()[1])
            return pages * resource.getpagesize()
    except (OSError, ValueError, IndexError):
        pass
    if not own:
        return 0
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit


# ---------------------------------------------------------------- server


class Job:
    """What a handler may ask about its request.

    The server gives `stop` a new event for every request, and never clears one (P2-L13).
    """

    def __init__(self, seed: int, memory_limit: int, run: Path):
        self.seed, self.memory_limit, self.run = seed, memory_limit, run
        self.stop = threading.Event()

    def check(self) -> None:
        """Call at every safe point."""
        if self.stop.is_set():
            raise Cancelled


Handler = Callable[[dict, list, Job], Iterator[Any]]


def failure(error: BaseException) -> dict:
    if isinstance(error, WorkerError):
        code, message, kind = error.code, error.message, error.kind
    elif isinstance(error, MemoryError):
        code, message = "trainer.out_of_memory", "the worker ran out of memory"
        kind = "transient"
    else:
        # The text of a library error can quote data or a path, so only its type is sent.
        code, message = "worker.internal", type(error).__name__
        kind = "permanent"
    report = {
        "schema_version": SCHEMA_VERSION,
        "class": kind,
        "code": code,
        "message": message,
    }
    return {"type": "failed", "error": report}


def versions(names: Iterable[str]) -> list[str]:
    """`name=version` of the packages that are installed, without importing one."""
    out = []
    for name in names:
        try:
            out.append(f"{name}={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            continue
    return sorted(out)


class Server:
    """One connection, one request at a time (ARC-53).

    Three threads: this one computes, one reads, so that `Cancel` is seen during a computation,
    and one sends heartbeats (ARC-54).
    """

    def __init__(
        self,
        sock: socket.socket,
        kind: str,
        version: str,
        libraries: list[str],
        run: Path,
        accelerator: Callable[[], int] = lambda: 0,
        resident: Callable[[], int] = resident_bytes,
    ):
        self.connection = Connection(sock)
        self.kind, self.version, self.libraries = kind, version, libraries
        self.run, self.accelerator, self.resident = run, accelerator, resident
        self.busy = False
        self.frames: queue.Queue = queue.Queue(maxsize=16)
        self.closed = threading.Event()

    def _read(self) -> None:
        error: Exception | None = None
        # The ID and stop event of the request read last.
        request, stop = 0, threading.Event()
        try:
            while (frame := self.connection.receive()) is not None:
                if frame[0] == CANCEL:
                    if frame[1] == request:  # a late one for an older request stops nothing
                        stop.set()
                elif frame[0] == SHUTDOWN:
                    break
                elif frame[0] == REQUEST:
                    # P2-L13: made here, in the order of the frames, and sent with the request.
                    # A `Cancel` right behind its `Request` is then never lost.
                    request, stop = frame[1], threading.Event()
                    self.frames.put((*frame, stop))
                else:
                    self.frames.put(frame)
        except (ProtocolError, OSError) as problem:
            error = problem
        except Exception as problem:
            # Where, not what. The process ends, rather than beating on without a reader.
            where = "".join(traceback.format_tb(problem.__traceback__))
            print(f"{where}{type(problem).__name__}", file=sys.stderr)
            error = ProtocolError(f"the reader failed with {type(problem).__name__}")
        finally:
            self.closed.set()
            stop.set()
            self.frames.put(error)

    def _beat(self, seconds: float) -> None:
        while not self.closed.wait(seconds):
            body = {
                "resident_bytes": self.resident(),
                "accelerator_bytes": self.accelerator(),
                "busy": self.busy,
            }
            try:
                self.connection.send_json(HEARTBEAT, body)
            except OSError:
                return

    def _next(self) -> tuple | None:
        """The next frame. A `Request` carries its stop event as a fourth item."""
        frame = self.frames.get()
        if isinstance(frame, Exception):
            raise frame
        return frame

    def serve(self, token: bytes, make: Callable[[Job], Handler]) -> None:
        hello = {
            "kind": self.kind,
            "worker_version": self.version,
            "token": token.hex(),
            "pid": os.getpid(),
            "libraries": self.libraries,
        }
        self.connection.send_json(HELLO, hello)
        frame = self.connection.receive()
        if frame is None or frame[0] != WELCOME:
            raise ProtocolError("expected `Welcome`")
        welcome = json.loads(frame[2])
        job = Job(welcome["seed"], welcome["memory_limit_bytes"], self.run)
        threading.Thread(target=self._read, daemon=True).start()
        beat = (welcome["heartbeat_ms"] / 1000,)
        threading.Thread(target=self._beat, args=beat, daemon=True).start()
        handler: Handler | None = None
        try:
            while (frame := self._next()) is not None:
                if frame[0] != REQUEST:
                    raise ProtocolError("expected `Request`")
                request, body, job.stop = frame[1], json.loads(frame[2]), frame[3]
                reader = BatchReader(self.run)
                while (frame := self._next()) is not None and frame[0] != END_OF_DATA:
                    if frame[1] != request:
                        raise ProtocolError("data for another request")
                    if frame[0] == DATA:
                        reader.data(frame[2])
                    elif frame[0] == FILE:
                        reader.file(frame[2])
                    else:
                        raise ProtocolError("expected data")
                if frame is None:
                    return
                self.busy = True
                try:
                    handler = handler or make(job)
                    self._answer(handler, request, body, reader.batches, job)
                except (ConnectionError, ProtocolError):
                    raise
                except Exception as error:
                    if not isinstance(error, WorkerError):
                        # Where, not what: the text of an error can quote data.
                        where = "".join(traceback.format_tb(error.__traceback__))
                        print(f"{where}{type(error).__name__}", file=sys.stderr)
                    self.connection.send_json(REPLY, failure(error), request)
                finally:
                    self.busy = False
        finally:
            self.closed.set()

    def _answer(self, handler, request, body, batches, job) -> None:
        import pyarrow as pa

        out = []
        for item in handler(body, batches, job):
            if isinstance(item, pa.RecordBatch):
                out.append(item)
            else:
                self.connection.send_json(REPLY, item, request)
        send_batches(self.connection, request, out, self.run)
        self.connection.send_json(REPLY, {"type": "done"}, request)


def main(
    kind: str,
    version: str,
    libraries: Iterable[str],
    make: Callable[[Job], Handler],
    accelerator: Callable[[], int] = lambda: 0,
    resident: Callable[[], int] = resident_bytes,
) -> int:
    """`python -m <package> --socket <path>`, with the 32-byte token on stdin."""
    parser = argparse.ArgumentParser(description=f"localrsi worker `{kind}`")
    parser.add_argument("--socket", required=True, help="Unix socket of the core")
    arguments = parser.parse_args()
    token = sys.stdin.buffer.read(TOKEN_BYTES)
    if len(token) != TOKEN_BYTES:
        print("the token on stdin must have 32 bytes", file=sys.stderr)
        return 2
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = 1024 if hard == resource.RLIM_INFINITY else min(1024, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(arguments.socket)
        server = Server(sock, kind, version, versions(libraries), Path.cwd(), accelerator, resident)
        try:
            server.serve(token, make)
        except (ProtocolError, OSError) as error:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
            return 1
    return 0
