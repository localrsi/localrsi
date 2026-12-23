"""Frames, handshake, hashes and the server loop. Needs no MLX."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from localrsi_rlvr_mlx import protocol

ARROW = importlib.util.find_spec("pyarrow") is not None
WORKERS = Path(__file__).resolve().parents[2]


class Frames(unittest.TestCase):
    def setUp(self):
        self.left, self.right = socket.socketpair()
        self.addCleanup(self.left.close)
        self.addCleanup(self.right.close)
        self.connection = protocol.Connection(self.right)

    def raw(self, magic=b"LRSI", version=1, kind=7, flags=0, reserved=0, seq=0, size=0):
        header = struct.pack("<4sHBBIIQQ", magic, version, kind, flags, 5, reserved, seq, size)
        self.left.sendall(header)

    def test_header_has_the_layout_of_the_contract(self):
        self.connection.send(protocol.REPLY, b"{}", 9)
        self.assertEqual(
            self.left.recv(64),
            b"LRSI" + b"\x01\x00" + b"\x07\x00" + b"\x09\x00\x00\x00" + bytes(4)
            + bytes(8) + b"\x02" + bytes(7) + b"{}",
        )  # fmt: skip

    def test_sequence_counts_per_direction(self):
        peer = protocol.Connection(self.left)
        for i in range(3):
            peer.send_json(protocol.REQUEST, {"i": i}, 1)
            self.assertEqual(json.loads(self.connection.receive()[2]), {"i": i})
        self.connection.send(protocol.CANCEL)
        self.assertEqual(peer.receive(), (protocol.CANCEL, 0, b""))

    def test_bad_headers_are_refused_before_the_payload_is_read(self):
        bad = {
            "bad magic": {"magic": b"NOPE"},
            "version": {"version": 2},
            "reserved": {"flags": 1},
            "reserved bits": {"reserved": 1},
            "unknown": {"kind": 11},
            "gap": {"seq": 1},
            "exceeds": {"size": protocol.MAX_CONTROL_BYTES + 1},
            "exceeds the limit": {"kind": protocol.CANCEL, "size": 1},
        }
        for reason, header in bad.items():
            with self.subTest(reason):
                connection = protocol.Connection(self.right)
                self.raw(**header)
                with self.assertRaisesRegex(protocol.ProtocolError, reason):
                    connection.receive()

    def test_a_connection_that_ends_inside_a_frame_is_an_error(self):
        self.raw(size=10)
        self.left.sendall(b"abc")
        self.left.shutdown(socket.SHUT_WR)
        with self.assertRaises(protocol.ProtocolError):
            self.connection.receive()

    def test_nan_never_reaches_the_wire(self):
        with self.assertRaises(ValueError):
            self.connection.send_json(protocol.REPLY, {"loss": float("nan")})


class Hashes(unittest.TestCase):
    # Official test vectors: the input is 0, 1, ..., 250, 0, 1, ...
    VECTORS = {
        0: "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        1: "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
        1024: "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        1025: "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
        3072: "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
    }

    def test_blake3_vectors(self):
        for size, digest in self.VECTORS.items():
            data = bytes(i % 251 for i in range(size))
            self.assertEqual(protocol.pure_blake3(data).hex(), digest, size)

    @unittest.skipUnless(importlib.util.find_spec("blake3"), "needs blake3")
    def test_pure_and_native_agree(self):
        for size in (63, 64, 65, 2048, 2049, 5000, 9216, 20_000):
            data = hashlib.shake_128(str(size).encode()).digest(size)
            self.assertEqual(protocol.pure_blake3(data), protocol.blake3(data), size)

    def test_parts_do_not_run_together(self):
        a = protocol.hash_parts("d", [b"ab", b"c"])
        self.assertNotEqual(a, protocol.hash_parts("d", [b"a", b"bc"]))
        # The same call in Rust: `ContentHash::of_parts("localrsi.adapter.v1", &[b"abc"])`.
        fixture = json.loads((WORKERS / "fixtures/loss_parity.json").read_text())
        self.assertEqual(
            protocol.hash_parts("localrsi.adapter.v1", [b"abc"]),
            fixture["adapter_hash_of_abc"],
        )


class Failures(unittest.TestCase):
    def test_an_unknown_error_sends_its_type_only(self):
        report = protocol.failure(ValueError("row 17 has the value 42"))["error"]
        self.assertEqual(report["message"], "ValueError")
        self.assertEqual(report["class"], "permanent")
        self.assertEqual(protocol.failure(MemoryError())["error"]["code"], "trainer.out_of_memory")
        self.assertEqual(protocol.failure(protocol.Cancelled())["error"]["class"], "cancelled")


@unittest.skipUnless(ARROW, "needs pyarrow")
class Serving(unittest.TestCase):
    """The server loop over a socket pair, with a handler that echoes."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.run_dir = Path(self.folder.name)
        ours, theirs = socket.socketpair()
        self.addCleanup(ours.close)
        self.core = protocol.Connection(ours)
        ours.settimeout(20)
        self.started = threading.Event()
        server = protocol.Server(theirs, "ml_zoo", "1", ["a=1"], self.run_dir)

        def handler(request, batches, job):
            if request["op"] == "wait":
                self.started.set()
                yield {"type": "working"}
                job.stop.wait(20)
                job.check()
            if request["op"] == "fail":
                raise protocol.WorkerError("zoo.bad", "no")
            if request["op"] == "crash":
                raise RuntimeError("secret value")
            yield {"type": "rows", "rows": sum(b.num_rows for b in batches)}
            yield from batches

        def serve():
            self.result = None
            try:
                server.serve(b"\x01" * 32, lambda job: handler)
            except protocol.ProtocolError as error:
                self.result = error
            finally:
                theirs.close()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        kind, _, payload = self.core.receive()
        self.assertEqual(kind, protocol.HELLO)
        hello = json.loads(payload)
        self.assertEqual((hello["token"], hello["kind"]), ("01" * 32, "ml_zoo"))
        welcome = {"memory_limit_bytes": 1 << 30, "heartbeat_ms": 20, "seed": 3}
        self.core.send_json(protocol.WELCOME, welcome)

    def answer(self):
        replies, reader, beats = [], protocol.BatchReader(self.run_dir), 0
        while True:
            kind, _, payload = self.core.receive()
            if kind == protocol.HEARTBEAT:
                beats += 1
                self.assertGreater(json.loads(payload)["resident_bytes"], 1 << 20)
            elif kind == protocol.DATA:
                reader.data(payload)
            elif kind == protocol.FILE:
                reader.file(payload)
            elif kind == protocol.REPLY:
                replies.append(json.loads(payload))
                if replies[-1]["type"] in ("done", "failed"):
                    return replies, reader.batches, beats

    def ask(self, op, batches=None, request=1):
        self.core.send_json(protocol.REQUEST, {"op": op}, request)
        if batches:
            protocol.send_batches(self.core, request, batches, self.run_dir)
        else:
            self.core.send(protocol.END_OF_DATA, b"", request)

    def test_batches_come_back_unchanged(self):
        import pyarrow as pa

        batch = pa.record_batch({"x": list(range(1000)), "s": ["a", None] * 500})
        self.ask("echo", [batch, batch.slice(10, 5)])
        replies, batches, _ = self.answer()
        self.assertEqual(replies[0]["rows"], 1005)
        self.assertEqual(replies[-1], {"type": "done"})
        self.assertTrue(batches[0].equals(batch))
        self.assertEqual(batches[1].num_rows, 5)

    def test_a_batch_above_the_frame_limit_is_split_and_a_large_one_is_a_file(self):
        import numpy as np
        import pyarrow as pa

        wide = pa.record_batch({"x": np.arange(1_500_000)})
        self.ask("echo", [wide])
        _, batches, _ = self.answer()
        self.assertGreater(len(batches), 1)
        self.assertEqual(sum(b.num_rows for b in batches), wide.num_rows)
        with mock.patch.object(protocol, "FILE_HANDOFF_BYTES", 1000):
            self.ask("echo", [wide.slice(0, 5000)], 2)
            _, batches, _ = self.answer()
        self.assertTrue((self.run_dir / "out-2.arrow").is_file())
        self.assertEqual(batches[0].num_rows, 5000)

    def test_a_changed_file_is_refused(self):
        (self.run_dir / "x.arrow").write_bytes(b"other")
        self.core.send_json(protocol.REQUEST, {"op": "echo"}, 1)
        body = {"path": "x.arrow", "bytes": 5, "hash": "00" * 32}
        self.core.send_json(protocol.FILE, body, 1)
        self.thread.join(20)
        self.assertIn("hash", str(self.result))

    def test_a_file_outside_the_run_directory_is_refused(self):
        reader = protocol.BatchReader(self.run_dir)
        with self.assertRaisesRegex(protocol.ProtocolError, "outside"):
            reader.file(b'{"path": "../x", "bytes": 1, "hash": ""}')

    def test_errors_are_replies_and_the_worker_goes_on(self):
        self.ask("fail")
        self.assertEqual(self.answer()[0][-1]["error"]["code"], "zoo.bad")
        with mock.patch("sys.stderr"):
            self.ask("crash")
            self.assertNotIn("secret", json.dumps(self.answer()[0]))
        self.ask("echo")
        self.assertEqual(self.answer()[0][-1]["type"], "done")

    def test_cancel_is_seen_during_a_computation_and_heartbeats_continue(self):
        self.ask("wait")
        self.assertTrue(self.started.wait(20))
        for _ in range(3):  # `working` and at least two heartbeats
            self.core.receive()
        self.core.send(protocol.CANCEL, b"", 1)  # the core names the request it cancels
        self.assertEqual(self.answer()[0][-1]["error"]["code"], "worker.cancelled")
        self.ask("echo")
        self.assertEqual(self.answer()[0][-1]["type"], "done")

    def test_shutdown_ends_the_server(self):
        self.core.send(protocol.SHUTDOWN)
        self.thread.join(20)
        self.assertFalse(self.thread.is_alive())
        self.assertIsNone(self.result)


@unittest.skipUnless(ARROW, "needs pyarrow")
class Threads(unittest.TestCase):
    """P2-L13: the stop event of each request, and a reader thread that fails."""

    def start(self, handler, prepare=lambda server: None) -> protocol.Connection:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        ours, theirs = socket.socketpair()
        self.addCleanup(ours.close)
        ours.settimeout(20)
        server = protocol.Server(theirs, "ml_zoo", "1", [], Path(folder.name))
        prepare(server)
        self.result: Exception | None = None

        def serve():
            try:
                server.serve(b"\x01" * 32, lambda job: handler)
            except protocol.ProtocolError as error:
                self.result = error
            finally:
                theirs.close()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        core = protocol.Connection(ours)
        self.assertEqual(core.receive()[0], protocol.HELLO)
        welcome = {"memory_limit_bytes": 1 << 30, "heartbeat_ms": 20, "seed": 3}
        core.send_json(protocol.WELCOME, welcome)
        return core

    @staticmethod
    def reply(core: protocol.Connection) -> dict:
        while (frame := core.receive())[0] == protocol.HEARTBEAT:
            pass
        return json.loads(frame[2])

    def test_a_cancel_right_behind_its_request_is_kept(self):
        """The worst order: the computation starts only once the reader has seen the `Cancel`.
        A shared event, cleared at the start of each request, lost it there."""
        handled = threading.Semaphore(0)

        def prepare(server):
            receive, take = server.connection.receive, server.frames.get
            after_cancel = False

            def reading():
                nonlocal after_cancel
                if after_cancel:  # back for the next frame: done with the `Cancel`
                    handled.release()
                frame = receive()
                after_cancel = frame is not None and frame[0] == protocol.CANCEL
                return frame

            def taking():
                frame = take()
                if isinstance(frame, tuple) and frame[0] == protocol.REQUEST:
                    handled.acquire(timeout=20)
                return frame

            server.connection.receive, server.frames.get = reading, taking

        def handler(request, batches, job):
            job.check()
            yield {"type": "ran"}

        core = self.start(handler, prepare)
        core.send_json(protocol.REQUEST, {"op": "x"}, 1)
        core.send(protocol.END_OF_DATA, b"", 1)
        core.send(protocol.CANCEL, b"", 1)
        self.assertEqual(self.reply(core)["error"]["code"], "worker.cancelled")
        # A late `Cancel` of request 1 does not stop request 2.
        core.send_json(protocol.REQUEST, {"op": "x"}, 2)
        core.send(protocol.END_OF_DATA, b"", 2)
        core.send(protocol.CANCEL, b"", 1)
        self.assertEqual(self.reply(core), {"type": "ran"})
        self.assertEqual(self.reply(core), {"type": "done"})
        core.send(protocol.SHUTDOWN)
        self.thread.join(20)
        self.assertIsNone(self.result)

    def test_a_failed_reader_ends_the_server_and_its_heartbeats(self):
        def prepare(server):
            receive = server.connection.receive
            calls = 0

            def reading():
                nonlocal calls
                calls += 1
                if calls > 1:  # the first is the handshake
                    raise RuntimeError("row 17 has the value 42")
                return receive()

            server.connection.receive = reading

        with mock.patch("sys.stderr"):
            core = self.start(lambda *_: iter(()), prepare)
            self.thread.join(20)
        self.assertFalse(self.thread.is_alive())
        self.assertIsInstance(self.result, protocol.ProtocolError)
        self.assertNotIn("42", str(self.result))
        while (frame := core.receive()) is not None:  # heartbeats sent before, then the end
            self.assertEqual(frame[0], protocol.HEARTBEAT)

    def test_a_failed_reader_ends_the_process_with_an_error(self):
        """As the core starts a worker. Before, the process beat on and never read again."""
        script = (
            "import sys\n"
            f"from {protocol.__name__} import Connection, main\n"
            "receive, calls = Connection.receive, []\n"
            "def reading(self):\n"
            "    calls.append(1)\n"
            "    if len(calls) > 1:\n"
            "        raise RuntimeError('in the reader')\n"
            "    return receive(self)\n"
            "Connection.receive = reading\n"
            "sys.exit(main('ml_zoo', '1', [], lambda job: None))\n"
        )
        with (
            tempfile.TemporaryDirectory(prefix="lrsi-", dir="/tmp") as folder,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
        ):
            listener.bind(f"{folder}/s")
            listener.listen(1)
            listener.settimeout(20)
            process = subprocess.Popen(
                [sys.executable, "-P", "-c", script, "--socket", f"{folder}/s"],
                cwd=folder,
                env={**os.environ, "PYTHONPATH": str(WORKERS / "rlvr-mlx")},
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.addCleanup(process.kill)
            process.stdin.write(b"\x01" * protocol.TOKEN_BYTES)
            process.stdin.close()
            sock, _ = listener.accept()
            with sock:
                sock.settimeout(20)
                core = protocol.Connection(sock)
                self.assertEqual(core.receive()[0], protocol.HELLO)
                welcome = {"memory_limit_bytes": 1 << 30, "heartbeat_ms": 20, "seed": 3}
                core.send_json(protocol.WELCOME, welcome)
                self.assertEqual(process.wait(timeout=20), 1)
                self.assertIn(b"RuntimeError", process.stderr.read())


class Copies(unittest.TestCase):
    """Each worker can be installed alone, so shared files are copied. The copies are equal."""

    def test_shared_files_are_the_same_everywhere(self):
        packages = {
            "protocol.py": ["rlvr-mlx", "rlvr-cuda", "ml-zoo"],
            "trainer.py": ["rlvr-mlx", "rlvr-cuda"],
            "reference.py": ["rlvr-mlx", "rlvr-cuda"],
            "snapshot.py": ["rlvr-mlx", "rlvr-cuda"],
            "../tests/core.py": ["rlvr-mlx", "rlvr-cuda", "ml-zoo"],
            "../tests/training.py": ["rlvr-mlx", "rlvr-cuda"],
            "../tests/test_reference.py": ["rlvr-mlx", "rlvr-cuda"],
            "../tests/test_trainer.py": ["rlvr-mlx", "rlvr-cuda"],
            "../tests/test_snapshot.py": ["rlvr-mlx", "rlvr-cuda"],
        }
        for name, workers in packages.items():
            texts = {
                (WORKERS / w / f"localrsi_{w.replace('-', '_')}" / name).read_text()
                for w in workers
                if (WORKERS / w).is_dir()
            }
            self.assertEqual(len(texts), 1, name)


if __name__ == "__main__":
    unittest.main()
