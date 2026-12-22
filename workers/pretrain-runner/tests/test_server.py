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
import time
import unittest

from _support import ROOT, backend, parts, small

from localrsi_pretrain_runner import eval_gate as V
from localrsi_pretrain_runner import frames as F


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
            # an audit over Fit and inner holdout bytes
            core.send_request(6, {"op": "audit_corpus"}, docs)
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
