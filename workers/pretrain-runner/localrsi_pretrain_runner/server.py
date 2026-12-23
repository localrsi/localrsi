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
import math
import os
import resource
import select
import signal
import socket
import sys
import threading
import time
from typing import Any

from . import WORKER_KIND, __version__, engine, frames
from ._util import Clock, dumps
from .eval_gate import Document
from .runner import OPERATIONS, RunnerError

POLL_SECONDS = 0.2
DEFAULT_HEARTBEAT_MS = 1000
# The core may name how long a request may take (`deadline_ms`, at most ~115 days). The worker then
# cancels the job itself at that instant and every reply of the job shares the same deadline plus
# `REPLY_GRACE_SECONDS` (finding 11d, Medium: the request lifecycle was unbounded).
MAX_DEADLINE_MS = 10**10
REPLY_GRACE_SECONDS = 5.0
MAX_REQUEST_DOCUMENTS = 200_000
MAX_REQUEST_BYTES = 1024 * 1024 * 1024  # and at most a quarter of the Welcome memory limit
TOKEN_CHARS = frozenset("0123456789abcdefABCDEF")
MIN_TOKEN_CHARS, MAX_TOKEN_CHARS = 32, 256


def read_token(stream: Any) -> str | None:
    """The one-time token from stdin: one line of 32 to 256 hex digits, read with a length bound
    (finding 11c, Low). Anything else is None, and the worker exits without connecting."""
    line = stream.readline(MAX_TOKEN_CHARS + 2)
    if isinstance(line, bytes):
        try:
            line = line.decode("ascii")
        except UnicodeDecodeError:
            return None
    token = line.strip()
    if not MIN_TOKEN_CHARS <= len(token) <= MAX_TOKEN_CHARS or not set(token) <= TOKEN_CHARS:
        return None
    return token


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


class _Job:
    """One request. Its own cancel event, so a Cancel that arrives right after the Request can
    never be erased by the end of the previous job (finding 11c Low, P2-L13)."""

    def __init__(self, request_id: int, deadline: float | None = None) -> None:
        self.request_id = request_id
        self.cancel = threading.Event()
        self.steps = 0
        self.loss: float | None = None
        self.deadline = deadline  # time.monotonic() instant, or None
        self.overdue = threading.Event()

    @property
    def reply_deadline(self) -> float | None:
        return None if self.deadline is None else self.deadline + REPLY_GRACE_SECONDS

    def check_deadline(self, now: float) -> None:
        if self.deadline is not None and now >= self.deadline and not self.overdue.is_set():
            self.overdue.set()
            self.cancel.set()


class _Pending:
    """A request whose Data frames are arriving. Counts its documents and bytes against the
    aggregate budget, and remembers a refusal or a Cancel to answer at EndOfData."""

    def __init__(self, request_id: int, request: dict[str, Any], deadline: float | None = None) -> None:
        self.request_id = request_id
        self.request = request
        self.deadline = deadline
        self.docs: dict[str, list[Document]] = {}
        self.documents = 0
        self.bytes = 0
        self.refusal: RunnerError | None = None


class Worker:
    def __init__(self, conn: frames.Connection, clock: Clock | None = None) -> None:
        self.conn = conn
        self.clock = clock
        self.welcome: dict[str, Any] = {}
        self.busy = threading.Event()
        self.stop = threading.Event()
        self.job: threading.Thread | None = None
        self.active: _Job | None = None
        self.exit_code = 0
        self.memory_limit = 0
        self.over_memory = threading.Event()
        self.measure = resident_bytes  # replaceable in tests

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
        limit = welcome.get("memory_limit_bytes", 0) or 0
        beat = welcome.get("heartbeat_ms", DEFAULT_HEARTBEAT_MS)
        for value in (limit, beat):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise frames.FrameError("Welcome has an invalid number")
        self.welcome = welcome
        self.memory_limit = limit
        engine.set_accelerator_limit(limit)

    def request_byte_budget(self) -> int:
        if self.memory_limit > 0:
            return min(MAX_REQUEST_BYTES, self.memory_limit // 4)
        return MAX_REQUEST_BYTES

    def _heartbeat(self) -> None:
        period = max(0.05, int(self.welcome.get("heartbeat_ms", DEFAULT_HEARTBEAT_MS)) / 1000.0)
        while not self.stop.wait(period):
            resident = self.measure()
            job = self.active
            if job is not None:
                job.check_deadline(time.monotonic())
            if self.memory_limit and resident > self.memory_limit and not self.over_memory.is_set():
                # The process ceiling is the core's to enforce; the worker also stops itself.
                self.over_memory.set()
                if job is not None:
                    job.cancel.set()
                else:
                    self.exit_code = 1
                    self.stop.set()
            beat = {
                "resident_bytes": resident,
                "accelerator_bytes": accelerator_bytes(),
                "busy": self.busy.is_set(),
                "request_id": job.request_id if job is not None else 0,
                # Bounded progress summary of the running request: two numbers, never a history.
                "progress": {"steps": job.steps, "loss": job.loss} if job is not None else None,
            }
            try:
                self.conn.send(frames.HEARTBEAT, 0, dumps(beat).encode())
            except (OSError, ValueError, frames.FrameError):
                self.stop.set()
                return

    def _reply(self, request_id: int, body: dict[str, Any], deadline: float | None = None) -> None:
        self.conn.send(frames.REPLY, request_id, dumps(body).encode(), deadline=deadline)

    # -- requests -----------------------------------------------------------------------------

    def _run(self, job: _Job, request: dict[str, Any], docs: dict[str, list[Document]]) -> None:
        def on_step(steps: int, loss: float) -> None:
            job.steps = steps
            job.loss = loss if math.isfinite(loss) else None

        rid = job.request_id
        try:
            op = request.get("op")
            handler = OPERATIONS.get(op) if isinstance(op, str) else None
            if handler is None:
                raise RunnerError("unknown_op", "unknown operation")
            receipt = handler(request, docs, clock=self.clock, cancel=job.cancel, on_step=on_step)
            if self.over_memory.is_set():
                raise RunnerError("memory_limit", "resource limit", "budget")
            job.check_deadline(time.monotonic())
            if job.overdue.is_set():
                raise RunnerError("deadline_exceeded", "the request missed its deadline", "budget")
            self._reply(rid, {"type": "pretrain", "receipt": receipt}, job.reply_deadline)
            self._reply(rid, {"type": "done"}, job.reply_deadline)
        except RunnerError as error:
            if self.over_memory.is_set():
                final = RunnerError("memory_limit", "resource limit", "budget")
            elif job.overdue.is_set():
                final = RunnerError("deadline_exceeded", "the request missed its deadline", "budget")
            else:
                final = error
            self._safe_failed(rid, final.report(), job.reply_deadline)
        except (MemoryError, engine.PreflightError) as error:
            code = getattr(error, "code", "out_of_memory")
            self._safe_failed(rid, RunnerError(code, "resource limit", "budget").report(), job.reply_deadline)
        except frames.FrameError:
            self.stop.set()  # a reply missed its deadline: the stream is in an unknown state
        except Exception as error:  # noqa: BLE001 - the worker must answer, never crash silently
            report = RunnerError("internal", f"internal error: {type(error).__name__}").report()
            self._safe_failed(rid, report, job.reply_deadline)
        finally:
            self.active = None
            self.busy.clear()
            if self.over_memory.is_set():
                self.exit_code = 1  # resident memory does not shrink reliably: stop serving
                self.stop.set()

    def _safe_failed(self, request_id: int, report: dict[str, Any], deadline: float | None = None) -> None:
        try:
            self._reply(request_id, {"type": "failed", "error": report}, deadline)
        except (OSError, ValueError, frames.FrameError):
            self.stop.set()

    def _ingest(self, pending: _Pending, payload: bytes) -> None:
        """Adds one Data frame to the pending request, within the document and byte budgets.
        Every encoded byte of a record counts, its ID, domain and group included, and the budget is
        charged from the record header BEFORE the document is built (finding 11d, High: a 1,523-byte
        record counted as one byte). Over a budget, the request is refused at EndOfData and its
        documents are dropped."""
        if pending.refusal is not None:
            return
        for record in frames.iter_records(payload):
            pending.documents += 1
            pending.bytes += record.encoded
            if pending.documents > MAX_REQUEST_DOCUMENTS or pending.bytes > self.request_byte_budget():
                pending.refusal = RunnerError(
                    "request_too_large", "the request exceeds the document or byte budget", "budget"
                )
                pending.docs = {}
                return
            pending.docs.setdefault(record.partition, []).append(record.document(payload))

    def serve(self, install_signals: bool = False) -> int:
        """Reads frames until Shutdown, SIGTERM, end of stream, a protocol error or a reader fault."""
        if install_signals:
            signal.signal(signal.SIGTERM, lambda *_: self._terminate())
        beat = threading.Thread(target=self._heartbeat, name="heartbeat", daemon=True)
        beat.start()
        pending: _Pending | None = None
        try:
            while not self.stop.is_set():
                # Wait at frame boundaries only; the frame itself then has an absolute deadline.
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
                    # A Cancel names its request. One for the running job stops it; one for the
                    # request still receiving data refuses it at EndOfData; any other is stale.
                    job = self.active
                    if job is not None and job.request_id == request_id:
                        job.cancel.set()
                    elif pending is not None and pending.request_id == request_id and pending.refusal is None:
                        pending.refusal = RunnerError("cancelled", "the request was cancelled", "cancelled")
                        pending.docs = {}
                    continue
                if kind == frames.REQUEST:
                    if self.busy.is_set() or pending is not None:
                        raise frames.FrameError("a second request while one is active")
                    if request_id == 0:
                        raise frames.FrameError("a request needs a non-zero ID")
                    request = json.loads(payload)
                    if not isinstance(request, dict):
                        raise frames.FrameError("a request is not a JSON object")
                    pending = _Pending(request_id, request, request_deadline(request))
                    continue
                if kind == frames.DATA:
                    if pending is None or pending.request_id != request_id:
                        raise frames.FrameError("data outside a request")
                    self._ingest(pending, payload)
                    continue
                if kind == frames.FILE:
                    if pending is None or pending.request_id != request_id:
                        raise frames.FrameError("file outside a request")
                    # Hand-off files are Arrow IPC with a blake3 hash; neither is in the stdlib.
                    # The request is answered with Failed once its EndOfData arrives.
                    if pending.refusal is None:
                        pending.refusal = RunnerError(
                            "file_handoff_unsupported", "send documents in Data frames"
                        )
                    pending.docs = {}
                    continue
                if kind == frames.END_OF_DATA:
                    if pending is None or pending.request_id != request_id:
                        raise frames.FrameError("end of data outside a request")
                    done, pending = pending, None
                    if done.refusal is not None:
                        self._safe_failed(done.request_id, done.refusal.report())
                        continue
                    job = _Job(done.request_id, done.deadline)
                    self.active = job
                    self.busy.set()
                    self.job = threading.Thread(
                        target=self._run, args=(job, done.request, done.docs), name="request", daemon=True
                    )
                    self.job.start()
                    continue
                raise frames.FrameError(f"unexpected frame {frames.NAMES.get(kind, kind)}")
        except (frames.FrameError, json.JSONDecodeError, UnicodeDecodeError):
            self.exit_code = 1
        except Exception:  # noqa: BLE001 - a reader fault must end the process, never leave beats running
            self.exit_code = 1
        finally:
            self.stop.set()
            job = self.active
            if job is not None:
                job.cancel.set()
            if self.job is not None:
                self.job.join(timeout=10.0)
            self.conn.close()
        return self.exit_code

    def _terminate(self) -> None:
        job = self.active
        if job is not None:
            job.cancel.set()
        self.stop.set()


def request_deadline(request: dict[str, Any]) -> float | None:
    """Removes `deadline_ms` from the request (no operation reads it) and returns the absolute
    `time.monotonic()` instant it names, counted from the Request frame. An invalid value is a
    protocol error."""
    if "deadline_ms" not in request:
        return None
    value = request.pop("deadline_ms")
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_DEADLINE_MS:
        raise frames.FrameError("deadline_ms must be an integer from 1 to 10^10")
    return time.monotonic() + value / 1000.0


def connect(path: str) -> frames.Connection:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(path)
    return frames.Connection(sock)


def main(socket_path: str, token: str | None = None) -> int:
    """Entry point when the core starts the worker: token on stdin, socket path as argument."""
    token = token if token is not None else read_token(sys.stdin)
    if token is None:
        print("pretrain-runner: expected a hex token of 32 to 256 digits on stdin", file=sys.stderr)
        return 1
    conn = connect(socket_path)
    worker = Worker(conn)
    try:
        worker.handshake(token)
    except (frames.FrameError, json.JSONDecodeError, UnicodeDecodeError, OSError):
        conn.close()
        return 1
    return worker.serve(install_signals=threading.current_thread() is threading.main_thread())
