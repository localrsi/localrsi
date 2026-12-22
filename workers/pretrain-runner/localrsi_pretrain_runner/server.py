"""Unix domain socket worker loop (`02` section 7.1, 09 section B.3.6).

```text
core                                           worker
 bind private socket, spawn, write token  ──►  read token from stdin, connect
                                          ◄──  Hello { kind, worker_version, token, pid, libraries }
 Welcome { memory_limit_bytes, heartbeat_ms, seed } ──►
 Request, Data..., EndOfData               ──►  run the operation on its own thread
                                          ◄──  Heartbeat every heartbeat_ms, from its own thread
                                          ◄──  Reply { type: pretrain, receipt }, Reply { type: done }
                                                or Reply { type: failed, error }
 Cancel                                    ──►  the operation stops at its next step
 Shutdown, or SIGTERM                      ──►  stop, exit 0
```

One request at a time (ARC-53). A second Request while one runs, an unknown frame, or a frame the
core never sends is a protocol violation, and the worker closes the connection and exits 1.
Errors carry a code and a fixed message; no corpus byte and no exception text from a library reaches
the reply.
"""

from __future__ import annotations

import json
import os
import resource
import select
import signal
import socket
import sys
import threading
from typing import Any

from . import WORKER_KIND, __version__, engine, frames
from ._util import Clock, dumps
from .eval_gate import Document
from .runner import OPERATIONS, RunnerError

POLL_SECONDS = 0.2
DEFAULT_HEARTBEAT_MS = 1000


def resident_bytes() -> int:
    """Current resident set on Linux; peak resident set elsewhere (the stdlib has nothing better
    on macOS). Either way an upper bound for the core's memory watch."""
    try:
        with open("/proc/self/statm", "rb") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss if sys.platform == "darwin" else rss * 1024)


def accelerator_bytes() -> int:
    """Framework-reported accelerator memory, only for frameworks already imported."""
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        for owner in (mx, getattr(mx, "metal", None)):
            fn = getattr(owner, "get_active_memory", None) if owner is not None else None
            if fn is not None:
                return int(fn())
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return int(torch.cuda.memory_allocated())
    return 0


class Worker:
    def __init__(self, conn: frames.Connection, clock: Clock | None = None) -> None:
        self.conn = conn
        self.clock = clock
        self.welcome: dict[str, Any] = {}
        self.busy = threading.Event()
        self.stop = threading.Event()
        self.cancel = threading.Event()
        self.job: threading.Thread | None = None
        self.exit_code = 0

    # -- connection ---------------------------------------------------------------------------

    def handshake(self, token: str) -> None:
        hello = {
            "kind": WORKER_KIND,
            "worker_version": __version__,
            "token": token,
            "pid": os.getpid(),
            "libraries": engine.library_versions(),
        }
        self.conn.send(frames.HELLO, 0, dumps(hello).encode())
        frame = self.conn.recv()
        if frame is None or frame[0] != frames.WELCOME or frame[1] != 0:
            raise frames.FrameError("the first frame from the core is not Welcome")
        welcome = json.loads(frame[2])
        if not isinstance(welcome, dict):
            raise frames.FrameError("Welcome is not an object")
        self.welcome = welcome
        engine.set_accelerator_limit(int(welcome.get("memory_limit_bytes", 0) or 0))

    def _heartbeat(self) -> None:
        period = max(0.05, int(self.welcome.get("heartbeat_ms", DEFAULT_HEARTBEAT_MS)) / 1000.0)
        while not self.stop.wait(period):
            beat = {
                "resident_bytes": resident_bytes(),
                "accelerator_bytes": accelerator_bytes(),
                "busy": self.busy.is_set(),
            }
            try:
                self.conn.send(frames.HEARTBEAT, 0, dumps(beat).encode())
            except OSError:
                self.stop.set()
                return

    def _reply(self, request_id: int, body: dict[str, Any]) -> None:
        self.conn.send(frames.REPLY, request_id, dumps(body).encode())

    # -- requests -----------------------------------------------------------------------------

    def _run(self, request_id: int, request: dict[str, Any], docs: dict[str, list[Document]]) -> None:
        try:
            op = request.get("op")
            handler = OPERATIONS.get(op) if isinstance(op, str) else None
            if handler is None:
                raise RunnerError("unknown_op", "unknown operation")
            receipt = handler(request, docs, clock=self.clock, cancel=self.cancel)
            self._reply(request_id, {"type": "pretrain", "receipt": receipt})
            self._reply(request_id, {"type": "done"})
        except RunnerError as error:
            self._safe_failed(request_id, error.report())
        except (MemoryError, engine.PreflightError) as error:
            code = getattr(error, "code", "out_of_memory")
            self._safe_failed(request_id, RunnerError(code, "resource limit", "budget").report())
        except Exception as error:  # noqa: BLE001 - the worker must answer, never crash silently
            report = RunnerError("internal", f"internal error: {type(error).__name__}").report()
            self._safe_failed(request_id, report)
        finally:
            self.busy.clear()
            self.cancel.clear()

    def _safe_failed(self, request_id: int, report: dict[str, Any]) -> None:
        try:
            self._reply(request_id, {"type": "failed", "error": report})
        except OSError:
            self.stop.set()

    def serve(self, install_signals: bool = False) -> int:
        """Reads frames until Shutdown, SIGTERM, end of stream or a protocol error."""
        if install_signals:
            signal.signal(signal.SIGTERM, lambda *_: self._terminate())
        beat = threading.Thread(target=self._heartbeat, name="heartbeat", daemon=True)
        beat.start()
        # The request being received: id, body, documents, and the refusal to send at EndOfData.
        pending: tuple[int, dict[str, Any], dict[str, list[Document]], RunnerError | None] | None = None
        try:
            while not self.stop.is_set():
                # Wait at frame boundaries only, so a timeout never splits a frame; the socket stays
                # blocking for the heartbeat thread's sends.
                readable, _, _ = select.select([self.conn.sock], [], [], POLL_SECONDS)
                if not readable:
                    continue
                frame = self.conn.recv()
                if frame is None:
                    break
                kind, request_id, payload = frame
                if kind == frames.SHUTDOWN:
                    self._terminate()
                    break
                if kind == frames.CANCEL:
                    if self.busy.is_set():
                        self.cancel.set()
                    continue
                if kind == frames.REQUEST:
                    if self.busy.is_set() or pending is not None:
                        raise frames.FrameError("a second request while one is active")
                    request = json.loads(payload)
                    if not isinstance(request, dict):
                        raise frames.FrameError("a request is not a JSON object")
                    pending = (request_id, request, {}, None)
                    continue
                if kind == frames.DATA:
                    if pending is None or pending[0] != request_id:
                        raise frames.FrameError("data outside a request")
                    if pending[3] is None:
                        for partition, doc in frames.unpack_documents(payload):
                            pending[2].setdefault(partition, []).append(doc)
                    continue
                if kind == frames.FILE:
                    if pending is None or pending[0] != request_id:
                        raise frames.FrameError("file outside a request")
                    # Hand-off files are Arrow IPC with a blake3 hash; neither is in the stdlib.
                    # The request is answered with Failed once its EndOfData arrives.
                    refusal = RunnerError("file_handoff_unsupported", "send documents in Data frames")
                    pending = (pending[0], pending[1], {}, refusal)
                    continue
                if kind == frames.END_OF_DATA:
                    if pending is None or pending[0] != request_id:
                        raise frames.FrameError("end of data outside a request")
                    rid, request, docs, refusal = pending
                    pending = None
                    if refusal is not None:
                        self._safe_failed(rid, refusal.report())
                        continue
                    self.busy.set()
                    self.job = threading.Thread(
                        target=self._run, args=(rid, request, docs), name="request", daemon=True
                    )
                    self.job.start()
                    continue
                raise frames.FrameError(f"unexpected frame {frames.NAMES.get(kind, kind)}")
        except (frames.FrameError, json.JSONDecodeError, UnicodeDecodeError):
            self.exit_code = 1
        finally:
            self.stop.set()
            if self.job is not None:
                self.job.join(timeout=10.0)
            self.conn.close()
        return self.exit_code

    def _terminate(self) -> None:
        self.cancel.set()
        self.stop.set()


def connect(path: str) -> frames.Connection:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(path)
    return frames.Connection(sock)


def main(socket_path: str, token: str | None = None) -> int:
    """Entry point when the core starts the worker: token on stdin, socket path as argument."""
    token = token if token is not None else sys.stdin.readline().strip()
    conn = connect(socket_path)
    worker = Worker(conn)
    try:
        worker.handshake(token)
    except (frames.FrameError, json.JSONDecodeError, OSError):
        conn.close()
        return 1
    return worker.serve(install_signals=threading.current_thread() is threading.main_thread())
