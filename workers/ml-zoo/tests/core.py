"""The Rust side of the protocol, for tests. All three workers carry the same copy."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


class Core:
    """Starts `python -m <package>` in a run directory and talks to it as the core does."""

    def __init__(self, protocol, package: str, run: Path, memory: int = 8 << 30):
        self.protocol, self.run = protocol, run
        self.token = os.urandom(protocol.TOKEN_BYTES)
        self.requests = 0
        self.beats: list[dict] = []
        with tempfile.TemporaryDirectory(prefix="lrsi-", dir="/tmp") as folder:
            path = f"{folder}/s"
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(path)
                listener.listen(1)
                listener.settimeout(60)
                source = str(Path(protocol.__file__).resolve().parent.parent)
                self.process = subprocess.Popen(
                    [sys.executable, "-P", "-m", package, "--socket", path],
                    cwd=run,
                    env={**os.environ, "PYTHONPATH": source},
                    stdin=subprocess.PIPE,
                )
                self.process.stdin.write(self.token)
                self.process.stdin.close()
                self.sock, _ = listener.accept()
        self.sock.settimeout(120)
        self.connection = protocol.Connection(self.sock)
        kind, _, payload = self.connection.receive()
        assert kind == protocol.HELLO
        self.hello = json.loads(payload)
        welcome = {"memory_limit_bytes": memory, "heartbeat_ms": 100, "seed": 7}
        self.connection.send_json(protocol.WELCOME, welcome)

    def ask(self, request: dict, batches: list | None = None) -> int:
        self.requests += 1
        self.connection.send_json(self.protocol.REQUEST, request, self.requests)
        p = self.protocol
        if batches:
            p.send_batches(self.connection, self.requests, batches, self.run)
        else:
            self.connection.send(p.END_OF_DATA, b"", self.requests)
        return self.requests

    def answer(self) -> tuple[list[dict], list]:
        """Replies up to `done` or `failed`, and the batches in between."""
        p = self.protocol
        replies, reader = [], p.BatchReader(self.run)
        while True:
            frame = self.connection.receive()
            assert frame is not None, "the worker closed the connection"
            kind, request, payload = frame
            if kind == p.HEARTBEAT:
                self.beats.append(json.loads(payload))
                continue
            assert request == self.requests
            if kind == p.DATA:
                reader.data(payload)
            elif kind == p.FILE:
                reader.file(payload)
            elif kind == p.REPLY:
                replies.append(json.loads(payload))
                if replies[-1]["type"] in ("done", "failed"):
                    return replies, reader.batches
            else:
                assert kind == p.END_OF_DATA

    def call(self, request: dict, batches: list | None = None):
        self.ask(request, batches)
        return self.answer()

    def close(self) -> int:
        self.connection.send(self.protocol.SHUTDOWN)
        try:
            return self.process.wait(timeout=10)
        finally:
            self.process.kill()
            self.sock.close()
