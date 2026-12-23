"""Frames of `02` section 7.2 and a real loopback Unix domain socket round trip with a worker process."""

from __future__ import annotations

import json
import os
import pathlib
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from _support import ROOT, backend, parts, small

from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner import frames as F
from localrsi_pretrain_runner import server as S


class HeaderTest(unittest.TestCase):
    def test_layout_matches_the_rust_header(self):
        header = F.encode_header(F.REPLY, request_id=5, sequence=9, length=3)
        expected = (
            b"LRSI" + (1).to_bytes(2, "little") + bytes([7, 0]) + (5).to_bytes(4, "little")
            + bytes(4) + (9).to_bytes(8, "little") + (3).to_bytes(8, "little")
        )  # fmt: skip
        self.assertEqual(header, expected)
        self.assertEqual(len(header), 32)
        self.assertEqual(F.decode_header(header), (F.REPLY, 5, 9, 3))

    def test_every_bad_field_is_refused_before_the_payload(self):
        good = bytearray(F.encode_header(F.REQUEST, 1, 0, 10))
        cases = {
            "bad magic": (0, b"XRSI"),
            "unsupported protocol version": (4, (2).to_bytes(2, "little")),
            "unknown frame kind": (6, bytes([11])),
            "reserved bits are set": (7, bytes([1])),
        }
        for reason, (offset, value) in cases.items():
            raw = bytearray(good)
            raw[offset : offset + len(value)] = value
            with self.assertRaisesRegex(F.FrameError, reason):
                F.decode_header(bytes(raw))
        reserved = bytearray(good)
        reserved[12] = 1
        with self.assertRaisesRegex(F.FrameError, "reserved"):
            F.decode_header(bytes(reserved))
        for kind, length in (
            (F.REQUEST, F.MAX_CONTROL_BYTES + 1),
            (F.DATA, F.MAX_DATA_BYTES + 1),
            (F.CANCEL, 1),
        ):
            raw = bytearray(F.encode_header(kind, 1, 0, 0))
            raw[24:32] = length.to_bytes(8, "little")
            with self.assertRaisesRegex(F.FrameError, "limit"):
                F.decode_header(bytes(raw))

    def test_sequence_gaps_close_the_connection(self):
        a, b = socket.socketpair()
        try:
            a.sendall(F.encode_header(F.HEARTBEAT, 0, 0, 2) + b"{}")
            a.sendall(F.encode_header(F.HEARTBEAT, 0, 2, 2) + b"{}")
            conn = F.Connection(b)
            self.assertEqual(conn.recv(), (F.HEARTBEAT, 0, b"{}"))
            with self.assertRaisesRegex(F.FrameError, "sequence"):
                conn.recv()
        finally:
            a.close()
            b.close()


class RecordsTest(unittest.TestCase):
    def test_round_trip_and_limits(self):
        docs = {
            V.FIT: [V.Document("a/ü", b"\x00\xffbytes", "prose")],
            V.INNER: [V.Document("b", b"", "default")],
        }
        payloads = list(F.pack_documents(docs))
        self.assertEqual(len(payloads), 1)
        self.assertEqual(
            F.unpack_documents(payloads[0]),
            [(V.FIT, docs[V.FIT][0]), (V.INNER, docs[V.INNER][0])],
        )
        many = {V.FIT: [V.Document(f"d{i}", b"x" * 100) for i in range(50)]}
        chunks = list(F.pack_documents(many, limit=1000))
        self.assertTrue(all(len(c) <= 1000 for c in chunks))
        self.assertEqual(sum(len(F.unpack_documents(c)) for c in chunks), 50)
        with self.assertRaises(F.FrameError):
            F.unpack_documents(payloads[0][:-3])
        with self.assertRaises(F.FrameError):
            F.unpack_documents(b"\x09" + payloads[0][1:])

    def test_records_carry_the_source_group_and_bound_their_metadata(self):
        # 11d, High: the source group crossed no wire, and metadata lengths were unbounded.
        grouped = V.Document("a", b"text", "prose", "source-1")
        (payload,) = F.pack_documents({V.SEALED: [grouped, V.Document("b", b"x")]})
        records = list(F.iter_records(payload))
        self.assertEqual([r.group for r in records], ["source-1", None])
        self.assertEqual(records[0].document(payload), grouped)
        # Every byte of the record counts: tag, lengths, ID, domain, group and data.
        self.assertEqual(records[0].encoded, 1 + 4 + 1 + 2 + 5 + 2 + 8 + 8 + 4)
        self.assertEqual(sum(r.encoded for r in records), len(payload))
        for bad in (
            V.Document("", b"x"),
            V.Document("i" * (F.MAX_ID_BYTES + 1), b"x"),
            V.Document("a", b"x", "d" * (F.MAX_DOMAIN_BYTES + 1)),
            V.Document("a", b"x", "default", "g" * (V.MAX_GROUP_BYTES + 1)),
        ):
            with self.assertRaises(F.FrameError):
                F.encode_record(V.FIT, bad)
        # A header claiming more than the payload holds is refused before any copy.
        forged = bytearray(F.encode_record(V.FIT, V.Document("a", b"x")))
        forged[1:5] = (F.MAX_ID_BYTES + 1).to_bytes(4, "little")
        with self.assertRaisesRegex(F.FrameError, "invalid length"):
            list(F.iter_records(bytes(forged)))
        huge = F.encode_record(V.FIT, V.Document("a", b"x"))[:-9] + (2**40).to_bytes(8, "little") + b"x"
        with self.assertRaisesRegex(F.FrameError, "truncated"):
            list(F.iter_records(huge))

    def test_records_are_decoded_one_at_a_time(self):
        # 11d, High: the whole frame was decoded before any budget check. The decoder is lazy: a
        # bad second record is found only after the first was handed out.
        good = F.encode_record(V.FIT, V.Document("a", b"x"))
        records = F.iter_records(good + b"\x09")
        self.assertEqual(next(records).doc_id, "a")
        with self.assertRaises(F.FrameError):
            next(records)


class Core:
    """The host side of `02` section 7.1, as `localrsi-data-fabric` does it."""

    def __init__(self, test: unittest.TestCase) -> None:
        self.test = test
        self.dir = tempfile.mkdtemp(prefix="lrsi-", dir="/tmp")  # short: macOS caps socket paths at 104 bytes
        os.chmod(self.dir, 0o700)
        self.path = os.path.join(self.dir, "s")
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen(1)
        self.listener.settimeout(60)
        self.token = secrets.token_hex(32)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", ""),
            "PYTHONPATH": str(ROOT),
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "localrsi_pretrain_runner", "serve", self.path],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.dir, env=env,
        )  # fmt: skip
        assert self.proc.stdin is not None
        self.proc.stdin.write((self.token + "\n").encode())
        self.proc.stdin.close()
        sock, _ = self.listener.accept()
        sock.settimeout(60)
        self.conn = F.Connection(sock)
        os.unlink(self.path)  # the connection stays, its name goes (ARC-52)
        self.heartbeats: list[dict] = []

    def handshake(self) -> dict:
        kind, rid, payload = self.conn.recv()
        hello = json.loads(payload)
        self.test.assertEqual((kind, rid), (F.HELLO, 0))
        self.test.assertEqual(hello["token"], self.token)
        self.test.assertEqual(hello["kind"], "pretrain_runner")
        self.test.assertEqual(hello["pid"], self.proc.pid)
        self.test.assertEqual(hello["libraries"], sorted(hello["libraries"]))
        welcome = {"memory_limit_bytes": 2**31, "heartbeat_ms": 100, "seed": 7}
        self.conn.send(F.WELCOME, 0, json.dumps(welcome).encode())
        return hello

    def send_request(self, rid: int, body: dict, docs: dict | None = None) -> None:
        self.conn.send(F.REQUEST, rid, json.dumps(body).encode())
        for payload in F.pack_documents(docs or {}):
            self.conn.send(F.DATA, rid, payload)
        self.conn.send(F.END_OF_DATA, rid)

    def replies(self, rid: int, on_heartbeat=None) -> list[dict]:
        out = []
        while True:
            frame = self.conn.recv()
            self.test.assertIsNotNone(frame, "the worker closed the connection")
            kind, frame_rid, payload = frame
            if kind == F.HEARTBEAT:
                beat = json.loads(payload)
                self.heartbeats.append(beat)
                if on_heartbeat is not None:
                    on_heartbeat(beat)
                continue
            self.test.assertEqual((kind, frame_rid), (F.REPLY, rid))
            reply = json.loads(payload)
            out.append(reply)
            if reply["type"] in ("done", "failed"):
                return out

    def close(self) -> int:
        try:
            code = self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = self.proc.wait()
        self.conn.close()
        self.listener.close()
        shutil.rmtree(self.dir, ignore_errors=True)
        assert self.proc.stderr is not None
        self.proc.stderr.close()
        return code


def train_body(p: dict, steps: int) -> dict:
    return {
        "op": "train_rung",
        "genome": small(),
        "budget": {"rung": 0, "max_steps": steps, "step_seconds_max": 30.0},
        "seed": 3,
        "backend": backend(),
        "fit_lock": V.lock(V.FIT, p[V.FIT]).as_dict(),
        "inner_lock": V.lock(V.INNER, p[V.INNER]).as_dict(),
        "reference_bpb": 8.0,
    }


class SocketRoundTripTest(unittest.TestCase):
    def test_requests_heartbeats_cancel_and_shutdown(self):
        core = Core(self)
        try:
            core.handshake()
            # fingerprint: no data
            core.send_request(1, {"op": "fingerprint", "genome": small()})
            replies = core.replies(1)
            self.assertEqual([r["type"] for r in replies], ["pretrain", "done"])
            self.assertEqual(replies[0]["receipt"]["descriptor"]["arch_family"], "gqa.gelu.qkn")
            # train_rung with Fit and inner holdout bytes in Data frames
            p = parts()
            docs = {V.FIT: p[V.FIT], V.INNER: p[V.INNER]}
            core.send_request(2, train_body(p, 15), docs)
            replies = core.replies(2)
            receipt = replies[0]["receipt"]
            self.assertEqual(receipt["assessment"]["verdict"], "accepted")
            self.assertEqual(receipt["pinned_steps"], 15)
            self.assertEqual(receipt["corpus"]["inner_holdout"], V.lock(V.INNER, p[V.INNER]).as_dict())
            # an unknown operation fails cleanly and the worker keeps serving
            core.send_request(3, {"op": "rm_rf"})
            failed = core.replies(3)[-1]
            self.assertEqual((failed["type"], failed["error"]["code"]), ("failed", "pretrain.unknown_op"))
            # a File hand-off is refused for that request only
            core.conn.send(F.REQUEST, 5, json.dumps({"op": "audit_corpus"}).encode())
            core.conn.send(F.FILE, 5, json.dumps({"path": "x.arrow", "bytes": 1, "hash": "00"}).encode())
            core.conn.send(F.END_OF_DATA, 5)
            refused = core.replies(5)[-1]
            self.assertEqual(refused["error"]["code"], "pretrain.file_handoff_unsupported")
            # an audit over Fit and inner holdout bytes, under the locks the core computed
            audit = {
                "op": "audit_corpus",
                "fit_lock": V.lock(V.FIT, p[V.FIT]).as_dict(),
                "inner_lock": V.lock(V.INNER, p[V.INNER]).as_dict(),
            }
            core.send_request(6, audit, docs)
            self.assertTrue(core.replies(6)[0]["receipt"]["passed"])
            # a long run is cancelled once a heartbeat says the worker is busy
            core.send_request(4, train_body(p, 10**6), docs)
            sent = []

            def cancel_when_busy(beat):
                if beat["busy"] and not sent:
                    core.conn.send(F.CANCEL, 4)
                    sent.append(True)

            failed = core.replies(4, on_heartbeat=cancel_when_busy)[-1]
            self.assertEqual((failed["type"], failed["error"]["class"]), ("failed", "cancelled"))
            self.assertTrue(core.heartbeats)
            self.assertTrue(all(b["resident_bytes"] > 0 for b in core.heartbeats))
            core.conn.send(F.SHUTDOWN)
        finally:
            code = core.close()
        self.assertEqual(code, 0)

    def test_sigterm_exits_cleanly(self):
        core = Core(self)
        try:
            core.handshake()
            time.sleep(0.3)
            core.proc.send_signal(signal.SIGTERM)
        finally:
            code = core.close()
        self.assertEqual(code, 0)

    def test_protocol_violation_closes_the_connection(self):
        core = Core(self)
        try:
            core.handshake()
            core.conn.send(F.DATA, 9, b"\x01")  # Data outside a request
            while True:
                frame = core.conn.recv()
                if frame is None:
                    break
                self.assertEqual(frame[0], F.HEARTBEAT)
        finally:
            code = core.close()
        self.assertEqual(code, 1)


class InProcess:
    """A worker on one end of a socket pair, served on a thread; the test is the core."""

    def __init__(self, test: unittest.TestCase, memory: int = 2**31, measure=None) -> None:
        self.test = test
        a, b = socket.socketpair()
        self.worker = S.Worker(F.Connection(a))
        if measure is not None:
            self.worker.measure = measure
        self.core = F.Connection(b)
        self.code: list[int] = []

        def run() -> None:
            self.worker.handshake("ab" * 32)
            self.code.append(self.worker.serve())

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        kind, _, _ = self.core.recv()
        test.assertEqual(kind, F.HELLO)
        welcome = {"memory_limit_bytes": memory, "heartbeat_ms": 50, "seed": 1}
        self.core.send(F.WELCOME, 0, json.dumps(welcome).encode())

    def send_request(self, rid: int, body: dict, docs: dict | None = None, end: bool = True) -> None:
        self.core.send(F.REQUEST, rid, json.dumps(body).encode())
        for payload in F.pack_documents(docs or {}):
            self.core.send(F.DATA, rid, payload)
        if end:
            self.core.send(F.END_OF_DATA, rid)

    def replies(self, rid: int, on_heartbeat=None) -> list[dict]:
        out = []
        while True:
            frame = self.core.recv()
            self.test.assertIsNotNone(frame, "the worker closed the connection")
            kind, frame_rid, payload = frame
            if kind == F.HEARTBEAT:
                if on_heartbeat is not None:
                    on_heartbeat(json.loads(payload))
                continue
            self.test.assertEqual((kind, frame_rid), (F.REPLY, rid))
            out.append(json.loads(payload))
            if out[-1]["type"] in ("done", "failed"):
                return out

    def drain(self) -> None:
        """Reads until the worker closes its end."""
        while True:
            try:
                if self.core.recv() is None:
                    return
            except (F.FrameError, OSError):
                return

    def close(self) -> int | None:
        try:
            self.core.send(F.SHUTDOWN)
        except OSError:
            pass
        self.thread.join(20)
        self.core.close()
        return self.code[0] if self.code else None


class WorkerLoopTest(unittest.TestCase):
    def test_a_cancel_right_behind_its_request_is_kept(self):
        # P2-L13 / 11c Low: a Cancel between Request and EndOfData must not be lost.
        w = InProcess(self)
        try:
            w.send_request(1, {"op": "fingerprint", "genome": small()}, end=False)
            w.core.send(F.CANCEL, 1)
            w.core.send(F.END_OF_DATA, 1)
            failed = w.replies(1)[-1]
            self.assertEqual((failed["type"], failed["error"]["class"]), ("failed", "cancelled"))
            w.send_request(2, {"op": "fingerprint", "genome": small()})  # a fresh event per job
            self.assertEqual(w.replies(2)[-1]["type"], "done")
        finally:
            self.assertEqual(w.close(), 0)

    def test_a_cancel_names_its_request(self):
        p = parts()
        w = InProcess(self)
        try:
            w.send_request(3, train_body(p, 10**6), {V.FIT: p[V.FIT], V.INNER: p[V.INNER]})
            state: dict = {"stale_at": None, "sent": False, "beats": []}

            def cancel_late(beat):
                state["beats"].append(beat)
                steps = (beat.get("progress") or {}).get("steps", 0)
                if state["stale_at"] is None and beat["busy"] and steps:
                    w.core.send(F.CANCEL, 99)  # names another request: must be ignored
                    state["stale_at"] = steps
                elif state["stale_at"] is not None and steps >= state["stale_at"] + 3 and not state["sent"]:
                    state["sent"] = True
                    w.core.send(F.CANCEL, 3)

            failed = w.replies(3, on_heartbeat=cancel_late)[-1]
            self.assertEqual(failed["error"]["class"], "cancelled")
            self.assertTrue(state["sent"])  # the job kept training after the stale cancel
            self.assertTrue(all(b["request_id"] in (0, 3) for b in state["beats"]))
        finally:
            self.assertEqual(w.close(), 0)

    def test_the_request_budget_is_enforced_while_data_arrives(self):
        w = InProcess(self, memory=4 * 1024 * 1024)  # a quarter of it, 1 MiB, for one request's bytes
        try:
            docs = {V.FIT: [V.Document(f"d{i}", bytes(200_000)) for i in range(8)]}
            w.send_request(4, {"op": "audit_corpus"}, docs)
            failed = w.replies(4)[-1]
            self.assertEqual(failed["error"]["code"], "pretrain.request_too_large")
            self.assertEqual(failed["error"]["class"], "budget")
        finally:
            self.assertEqual(w.close(), 0)

    def test_every_encoded_byte_counts_against_the_request_budget(self):
        # 11d, High: a record with a 4,000-byte ID and one data byte was charged one byte. 300 such
        # records hold 300 data bytes and about 1.2 MB on the wire, over the 1 MiB request budget.
        w = InProcess(self, memory=4 * 1024 * 1024)
        try:
            docs = {V.FIT: [V.Document(f"{i:04d}" + "i" * 3996, b"x") for i in range(300)]}
            w.send_request(4, {"op": "audit_corpus"}, docs)
            failed = w.replies(4)[-1]
            self.assertEqual(failed["error"]["code"], "pretrain.request_too_large")
        finally:
            self.assertEqual(w.close(), 0)

    def test_a_request_deadline_ends_the_job_at_that_instant(self):
        # 11e: the core's deadline was not propagated; the worker trained on after the core gave up.
        p = parts()
        w = InProcess(self)
        try:
            body = {**train_body(p, 10**6), "deadline_ms": 1500}
            started = time.monotonic()
            w.send_request(7, body, {V.FIT: p[V.FIT], V.INNER: p[V.INNER]})
            failed = w.replies(7)[-1]
            self.assertLess(time.monotonic() - started, 1.5 + S.REPLY_GRACE_SECONDS)
            self.assertEqual(
                (failed["error"]["code"], failed["error"]["class"]), ("pretrain.deadline_exceeded", "budget")
            )
            w.send_request(8, {"op": "fingerprint", "genome": small()})  # the worker keeps serving
            self.assertEqual(w.replies(8)[-1]["type"], "done")
        finally:
            self.assertEqual(w.close(), 0)

    def test_an_invalid_deadline_is_a_protocol_error(self):
        for bad in (0, -1, True, 1.5, "100", 10**10 + 1):
            with self.assertRaises(F.FrameError, msg=repr(bad)):
                S.request_deadline({"op": "fingerprint", "deadline_ms": bad})
        request = {"op": "fingerprint", "deadline_ms": 1000}
        self.assertIsNotNone(S.request_deadline(request))
        self.assertNotIn("deadline_ms", request)  # no operation sees it
        self.assertIsNone(S.request_deadline({"op": "fingerprint"}))

    def test_a_send_waits_for_the_stream_no_longer_than_its_deadline(self):
        # 11e: a reply waited on the send lock without bound while another thread held it.
        a, b = socket.socketpair()
        conn = F.Connection(a)
        try:
            conn._send_lock.acquire()
            started = time.monotonic()
            with self.assertRaisesRegex(F.FrameError, "deadline"):
                conn.send(F.REPLY, 1, b"{}", deadline=time.monotonic() + 0.2)
            self.assertLess(time.monotonic() - started, 2.0)
            conn._send_lock.release()
            with self.assertRaisesRegex(F.FrameError, "deadline"):
                conn.send(F.REPLY, 1, b"{}", deadline=time.monotonic() - 1)
        finally:
            a.close()
            b.close()

    def test_resident_memory_above_the_limit_stops_the_job_and_the_worker(self):
        p = parts()
        over = threading.Event()
        w = InProcess(self, memory=2**31, measure=lambda: 2**40 if over.is_set() else 1)
        try:
            w.send_request(5, train_body(p, 10**6), {V.FIT: p[V.FIT], V.INNER: p[V.INNER]})

            def grow(beat):
                if beat["busy"]:
                    over.set()

            failed = w.replies(5, on_heartbeat=grow)[-1]
            self.assertEqual(
                (failed["error"]["code"], failed["error"]["class"]), ("pretrain.memory_limit", "budget")
            )
            w.drain()
        finally:
            code = w.close()
        self.assertEqual(code, 1)

    def test_a_reader_fault_ends_the_worker_and_its_heartbeats(self):
        # P2-L13 / 11c: an unexpected exception in the reader must not leave heartbeats running.
        original = S.frames.iter_records

        def broken(payload):
            raise RuntimeError("boom")

        S.frames.iter_records = broken
        w = InProcess(self)
        try:
            w.send_request(6, {"op": "audit_corpus"}, {V.FIT: [V.Document("d", b"x" * 100)]})
            w.drain()  # the worker closes the connection
            w.thread.join(20)
            self.assertFalse(w.thread.is_alive())
            self.assertEqual(w.code, [1])
            self.assertTrue(w.worker.stop.is_set())
        finally:
            S.frames.iter_records = original
            w.close()

    def test_a_frame_has_an_absolute_deadline(self):
        a, b = socket.socketpair()
        conn = F.Connection(a, frame_seconds=0.3)
        try:
            b.sendall(F.encode_header(F.REQUEST, 1, 0, 100)[:10])  # a header that never completes
            started = time.monotonic()
            with self.assertRaises(F.FrameError):
                conn.recv()
            self.assertLess(time.monotonic() - started, 5.0)
            b.sendall(b"")
        finally:
            a.close()
            b.close()

    def test_the_token_is_bounded_and_hex(self):
        import io

        good = "ab" * 32
        self.assertEqual(S.read_token(io.StringIO(good + "\n")), good)
        self.assertEqual(S.read_token(io.BytesIO(good.encode() + b"\n")), good)
        for bad in ("", "ab" * 8, "zz" * 32, "ab" * 200, "ab" * 32 + " extra", "\xff" * 64):
            self.assertIsNone(S.read_token(io.StringIO(bad + "\n")), bad)


class CliTest(unittest.TestCase):
    def run_cli(self, *args: str, cwd: pathlib.Path) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
        return subprocess.run(
            [sys.executable, "-m", "localrsi_pretrain_runner", *args],
            capture_output=True, text=True, cwd=cwd, env=env, timeout=120,
        )  # fmt: skip

    def test_config_mode_writes_a_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {
                "op": "train_rung",
                "genome": small(),
                "budget": {"max_steps": 10},
                "backend": backend(),
                "corpus": {"synthetic": {"seed": 1}},
            }
            path = pathlib.Path(tmp, "run.json")
            path.write_text(json.dumps(config))
            out = self.run_cli(
                "--config", str(path), "--out", str(pathlib.Path(tmp, "r.json")), cwd=pathlib.Path(tmp)
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            receipt = json.loads(out.stdout)
            self.assertEqual(receipt["receipt"], "pretrain_trial")
            self.assertEqual(json.loads(pathlib.Path(tmp, "r.json").read_text()), receipt)
            self.assertEqual(sorted(os.listdir(tmp)), ["r.json", "run.json"])  # no temporary file left

    def test_config_size_and_types_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "run.json")
            path.write_text(json.dumps({"op": "fingerprint", "pad": "x" * (1024 * 1024)}))
            self.assertEqual(self.run_cli("--config", str(path), cwd=pathlib.Path(tmp)).returncode, 2)
            for config in (
                {"op": "train_rung", "split_seed": True, "corpus": {"synthetic": {}}},
                {"op": "train_rung", "fold": 9, "corpus": {"synthetic": {}}},
                {"op": "train_rung", "corpus": {"synthetic": {"documents": "120"}}},
                {"op": "train_rung", "corpus": {"synthetic": {"documents": 10**9}}},
                {"op": "train_rung", "corpus": {"documents": [{"doc_id": 1, "text": "x"}]}},
                {"op": ["train_rung"]},
            ):
                path.write_text(json.dumps(config))
                out = self.run_cli("--config", str(path), cwd=pathlib.Path(tmp))
                self.assertIn(out.returncode, (2, 5), (config, out.stderr))

    def test_config_keys_are_the_operations_own(self):
        # 11d, Medium: config mode read `train_lock`/`eval_lock` for audits and ignored unknown keys,
        # so a misspelled lock silently fell back to a computed one. Only `fit_lock`/`inner_lock`.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "run.json")
            path.write_text(json.dumps({"op": "audit_corpus", "corpus": {"synthetic": {"seed": 1}}}))
            out = self.run_cli("--config", str(path), cwd=pathlib.Path(tmp))
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue(json.loads(out.stdout)["passed"])
            for extra in ({"train_lock": {}}, {"eval_lock": {}}, {"genome": small()}, {"budgets": {}}):
                path.write_text(json.dumps({"op": "audit_corpus", "corpus": {"synthetic": {}}, **extra}))
                out = self.run_cli("--config", str(path), cwd=pathlib.Path(tmp))
                self.assertEqual(out.returncode, 2, (extra, out.stderr))
                self.assertIn("config_invalid", out.stderr)

    def test_a_symlinked_corpus_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = pathlib.Path(tmp, "real")
            real.mkdir()
            (real / "a.txt").write_text("hello " * 50)
            pathlib.Path(tmp, "link").symlink_to(real, target_is_directory=True)
            path = pathlib.Path(tmp, "run.json")
            path.write_text(
                json.dumps({"op": "audit_corpus", "corpus": {"directory": str(pathlib.Path(tmp, "link"))}})
            )
            out = self.run_cli("--config", str(path), cwd=pathlib.Path(tmp))
            self.assertEqual(out.returncode, 3, out.stderr)  # policy refusal
            self.assertIn("corpus_symlink", out.stderr)

    def test_sealed_evaluation_is_refused_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "run.json")
            path.write_text(json.dumps({"op": "evaluate_sealed"}))
            out = self.run_cli("--config", str(path), cwd=pathlib.Path(tmp))
            self.assertEqual(out.returncode, 3)  # policy refusal, `01` section 2.2
            self.assertIn("vault_gate_only", out.stderr)

    def test_bad_genome_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "run.json")
            path.write_text(json.dumps({"op": "fingerprint", "genome": {"arch": {"n_layer": 0}}}))
            self.assertEqual(self.run_cli("--config", str(path), cwd=pathlib.Path(tmp)).returncode, 2)


if __name__ == "__main__":
    unittest.main()
