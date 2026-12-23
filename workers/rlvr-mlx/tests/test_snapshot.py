"""`11e`, High (P5-C2a-fix3 #14): the engine reads a private copy of the base weights, whose bytes
hash to the verified digest. No model is needed, so these run on every machine. Both training
workers carry this file."""

from __future__ import annotations

import importlib
import importlib.util
import os
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if not all(importlib.util.find_spec(m) for m in ("numpy", "pyarrow", "blake3")):
    raise unittest.SkipTest("needs numpy, pyarrow and blake3")

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = next(p.name for p in ROOT.glob("localrsi_*") if (p / "snapshot.py").is_file())
protocol = importlib.import_module(f"{PACKAGE}.protocol")
snapshot = importlib.import_module(f"{PACKAGE}.snapshot")
trainer = importlib.import_module(f"{PACKAGE}.trainer")

FILES = {"config.json": b'{"model_type": "qwen3"}', "model.safetensors": b"weights " * 1000}
# The Rust core's hash of `FILES` (`localrsi-cli`, `weights.rs`), as in `test_trainer.py`.
RUST = "12d56e7a2d3459b1ebd644170b0ea1d06896aafc5d9749a0b66751433444fee7"
# A process that takes a copy, then ends by itself or by `SIGKILL`.
WORKER = f"""
import os, signal, sys
from pathlib import Path
from {PACKAGE}.snapshot import Snapshots
domain, base, temporary, digest, how = sys.argv[1:]
held = Snapshots(Path(temporary))
print(held.take(domain, Path(base), sorted(os.listdir(base)), digest), flush=True)
if how == "killed":
    os.kill(os.getpid(), signal.SIGKILL)
"""


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def contents(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


class Snapshots(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.top = Path(folder.name).resolve()
        self.base = self.top / "models" / "tiny"
        self.base.mkdir(parents=True)
        for name, content in FILES.items():
            (self.base / name).write_bytes(content)
        # A temporary folder of the tests' own: nothing outside it is touched.
        self.temporary = self.top / "tmp"
        self.temporary.mkdir(mode=0o700)
        self.snapshots = snapshot.Snapshots(self.temporary)
        self.addCleanup(self.snapshots.close)

    def digest(self, folder: Path | None = None) -> str:
        """The worker's own hash of a base folder, as `Trainer._hash_base` computes it."""
        folder = folder or self.base
        return protocol.hash_files(trainer.BASE_DOMAIN, folder, trainer.base_files(folder))

    def take(self, digest=None, folder=None, names=None, snapshots=None) -> Path:
        folder = folder or self.base
        names = trainer.base_files(folder) if names is None else names
        snapshots = snapshots or self.snapshots
        return snapshots.take(trainer.BASE_DOMAIN, folder, names, digest or self.digest(folder))

    def left(self) -> list[Path]:
        root = self.snapshots.root
        return [] if root is None else sorted(root.iterdir())

    def refused(self, code: str = "trainer.base_weights", **given) -> None:
        with self.assertRaises(protocol.WorkerError) as caught:
            self.take(**given)
        self.assertEqual(caught.exception.code, code)
        self.assertIsNone(self.snapshots.held)
        self.assertEqual(self.left(), [])

    def worker(self, digest: str, how: str) -> tuple[int, Path]:
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        given = [trainer.BASE_DOMAIN, str(self.base), str(self.temporary), digest, how]
        done = subprocess.run(
            [sys.executable, "-P", "-c", WORKER, *given],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return done.returncode, Path(done.stdout.strip())

    # ------------------------------------------------------------ the copy

    def test_the_copy_keeps_the_verified_bytes_whatever_then_happens_to_the_base(self):
        digest = self.digest()
        copy = self.take(digest)
        self.assertFalse(copy.is_relative_to(self.base))
        self.assertEqual(copy, self.snapshots.root / digest)
        # After the verification: other bytes, a link in place of a file, and a file more.
        (self.base / "model.safetensors").write_bytes(b"other weights")
        (self.top / "elsewhere.json").write_bytes(b'{"model_type": "other"}')
        (self.base / "config.json").unlink()
        (self.base / "config.json").symlink_to(self.top / "elsewhere.json")
        (self.base / "added.safetensors").write_bytes(b"more weights")
        self.assertNotEqual(self.digest(), digest)
        self.assertEqual(contents(copy), FILES)
        self.assertEqual(self.digest(copy), digest)

    def test_the_copy_is_hashed_as_the_worker_and_the_core_hash_a_base(self):
        with mock.patch.object(snapshot, "CHUNK", 7):
            copy = self.take()
        self.assertEqual((self.digest(copy), self.digest()), (RUST, RUST))

    def test_a_base_that_does_not_hash_to_the_digest_is_refused_and_nothing_is_left(self):
        self.refused(digest="11" * 32)
        self.refused(digest="../" + "1" * 61)
        # Changed between the hash and the copy: what `verify` found after the read before.
        digest = self.digest()
        (self.base / "model.safetensors").write_bytes(FILES["model.safetensors"].upper())
        self.refused(digest=digest)
        # The copy held before goes too: a refusal never leaves the old base to read.
        self.take()
        self.refused(digest=digest)
        # A disk without room for the copy and some to spare.
        with mock.patch.object(snapshot, "HEADROOM", 1 << 62):
            self.refused("trainer.snapshot")

    def test_links_and_files_that_are_not_regular_are_refused(self):
        digest = self.digest()
        # A link to the very same bytes: its target hashes to the digest, the link is refused.
        (self.top / "same.json").write_bytes(FILES["config.json"])
        (self.base / "config.json").unlink()
        (self.base / "config.json").symlink_to(self.top / "same.json")
        self.assertEqual(self.digest(), digest)
        self.refused(digest=digest)
        (self.base / "config.json").unlink()
        (self.base / "config.json").write_bytes(FILES["config.json"])
        # A FIFO must not hold the copy open. A folder, a name out of the folder, a hidden or a
        # missing file are no weights either.
        os.mkfifo(self.base / "pipe.json")
        (self.base / "folder.json").mkdir()
        for name in ("pipe.json", "folder.json", "../tiny/config.json", ".x.json", "gone.json"):
            with self.subTest(name):
                self.refused(digest=digest, names=["config.json", name])
        self.assertEqual(contents(self.take(digest)), FILES)

    def test_links_of_the_hugging_face_cache_lead_to_its_blobs_and_nowhere_else(self):
        """The cache links every file of a snapshot to `../../blobs/<hash>`, and the CLI hashes
        the targets. Those links are followed, and no others."""
        repository = self.top / "hub" / "models--owner--repo"
        hub = repository / "snapshots" / ("c" * 40)
        blobs = repository / "blobs"
        hub.mkdir(parents=True)
        blobs.mkdir()
        for name, content in FILES.items():
            blob = ("a" if name.endswith(".json") else "b") * 64
            (blobs / blob).write_bytes(content)
            (hub / name).symlink_to(f"../../blobs/{blob}")
        self.assertEqual(contents(self.take(folder=hub)), FILES)
        self.assertEqual(self.digest(self.snapshots.held[1]), self.digest())
        self.snapshots.drop()
        (self.top / "same").write_bytes(FILES["config.json"])
        (blobs / ("f" * 64)).symlink_to(self.top / "same")
        names, digest = sorted(FILES), self.digest()
        for target in (
            str(self.top / "same"),
            "../../blobs/../../../../same",
            "../../blobs/" + "f" * 64,  # a link itself
            "../../blobs/" + "g" * 64,
            "../blobs/" + "a" * 64,
        ):
            with self.subTest(target):
                (hub / "config.json").unlink()
                (hub / "config.json").symlink_to(target)
                self.refused(folder=hub, names=names, digest=digest)
        # Out of the cache, a link of the same form is refused too.
        (self.top / "blobs").mkdir()
        (self.top / "blobs" / ("a" * 64)).write_bytes(FILES["config.json"])
        (self.base / "config.json").unlink()
        (self.base / "config.json").symlink_to("../../blobs/" + "a" * 64)
        self.refused(names=names, digest=digest)

    # ------------------------------------------------------------ where it lives

    def test_the_copy_is_read_only_in_a_folder_that_only_this_process_writes(self):
        copy = self.take()
        root = self.snapshots.root
        self.assertEqual((copy.parent, root.parent), (root, self.temporary))
        self.assertTrue(root.name.startswith(f"{snapshot.PREFIX}{os.getpid()}-"))
        self.assertEqual((mode(root), os.lstat(root).st_uid), (0o700, os.getuid()))
        self.assertEqual(mode(copy), 0o500)
        self.assertEqual({p.name: mode(p) for p in copy.iterdir()}, dict.fromkeys(FILES, 0o400))
        # In a folder that others can write, they could rename ours and put theirs in its place.
        shared = self.top / "shared"
        shared.mkdir()
        os.chmod(shared, 0o777)
        with self.assertRaises(protocol.WorkerError) as caught:
            self.take(snapshots=snapshot.Snapshots(shared))
        self.assertEqual(caught.exception.code, "trainer.snapshot")
        self.assertEqual(list(shared.iterdir()), [])
        # Unless it is sticky, as `/tmp` is.
        os.chmod(shared, 0o1777)
        sticky = snapshot.Snapshots(shared)
        self.addCleanup(sticky.close)
        self.assertEqual(contents(self.take(snapshots=sticky)), FILES)

    def test_one_copy_at_a_time_and_none_once_the_process_has_ended(self):
        first = self.take()
        with mock.patch.object(snapshot, "_digest", wraps=snapshot._digest) as hashing:
            self.assertEqual(self.take(), first)
        # The same digest: the copy is hashed again, not copied again.
        ((call, _),) = hashing.call_args_list
        self.assertIsNone(call[3])
        # A new digest replaces it.
        (self.base / "model.safetensors").write_bytes(b"other weights")
        second = self.take()
        self.assertFalse(first.exists())
        self.assertEqual(self.left(), [second])
        # A copy changed after it was made is never used again: it is made anew.
        os.chmod(second, 0o700)
        os.chmod(second / "model.safetensors", 0o600)
        (second / "model.safetensors").write_bytes(b"tampered")
        self.assertEqual(contents(self.take()), contents(self.base))
        root = self.snapshots.root
        self.snapshots.close()
        self.assertFalse(root.exists())

    def test_exit_removes_the_folder_and_a_killed_worker_leaves_none_for_long(self):
        digest = self.digest()
        code, copy = self.worker(digest, "ended")
        self.assertEqual(code, 0)
        self.assertEqual((copy.name, copy.exists()), (digest, False))
        self.assertEqual(list(self.temporary.iterdir()), [])
        # `SIGKILL` runs no exit handler. The next worker of this user removes what it left.
        code, copy = self.worker(digest, "killed")
        self.assertEqual(code, -signal.SIGKILL)
        self.assertEqual(contents(copy), FILES)
        self.take(digest)
        self.assertFalse(copy.parent.exists())
        self.assertEqual(list(self.temporary.iterdir()), [self.snapshots.root])


if __name__ == "__main__":
    unittest.main()
