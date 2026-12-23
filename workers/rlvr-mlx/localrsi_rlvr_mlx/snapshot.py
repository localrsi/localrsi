"""The private copy of the base weights that an engine reads (`11e`, High (P5-C2a-fix3 #14)).

Before, the engine read the base folder by its path and hashed it again afterwards. Others can
write that folder: a file swapped in for the read and back before the hash left weights in memory
that the digest did not describe. Now the files are copied into a folder that only this process
can write, every chunk is hashed as it is written, and the engine reads that copy and nothing else.

Both training workers carry the same copy of this file. Standard library only, besides the native
`blake3` that `protocol.hash_files` needs too.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
import weakref
from pathlib import Path

from .protocol import HASH_CHUNK, WorkerError

# `<temporary folder>/localrsi-base-<pid>-<random>/<digest>/<file>`.
PREFIX = "localrsi-base-"
CHUNK = HASH_CHUNK
# Left free on the disk of the copy: a full disk would stop the core's own writes too.
HEADROOM = 1 << 30
HEX = frozenset("0123456789abcdef")
# `O_NONBLOCK`: a FIFO put in the place of a file cannot hold the open. Regular files ignore it.
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_WRITE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
LINK = "a file of the base model is a link, and not one of the Hugging Face cache"


def _refuse(message: str) -> WorkerError:
    """What `verify` raised before: these are not the weights that the digest names."""
    return WorkerError("trainer.base_weights", message)


def _failed(message: str) -> WorkerError:
    return WorkerError("trainer.snapshot", message)


def _part(data: bytes) -> bytes:
    return len(data).to_bytes(8, "little") + data


def _blob(folder: Path, directory: int, name: str) -> int:
    """The target of a link in a snapshot of the Hugging Face cache: `../../blobs/<hash>`, a
    regular file of the same repository. The cache links every file so, and the CLI hashes the
    targets (`localrsi-cli`, `weights.rs`). Any other link is refused."""
    hub = folder.parent.name == "snapshots" and folder.parent.parent.name.startswith("models--")
    parts = os.readlink(name, dir_fd=directory).split("/")
    blob = parts[-1]
    if not hub or parts[:-1] != ["..", "..", "blobs"] or len(blob) not in (40, 64):
        raise _refuse(LINK)
    if not HEX.issuperset(blob):
        raise _refuse(LINK)
    blobs = os.open("../../blobs", _FOLDER | os.O_NOFOLLOW, dir_fd=directory)
    try:
        return os.open(blob, _READ, dir_fd=blobs)
    finally:
        os.close(blobs)


def _open(folder: Path, directory: int, name: str) -> int:
    """`name` in `folder`, opened without following a link, and only if it is a regular file."""
    if not name or name.startswith(".") or "/" in name or "\0" in name:
        raise _refuse("a file of the base model is named outside its folder")
    try:
        try:
            source = os.open(name, _READ, dir_fd=directory)
        except OSError as error:
            if error.errno not in (errno.ELOOP, errno.EMLINK):
                raise
            source = _blob(folder, directory, name)
    except OSError as error:
        raise _refuse("a file of the base model cannot be read") from error
    if not stat.S_ISREG(os.fstat(source).st_mode):
        os.close(source)
        raise _refuse("a file of the base model is not a regular file")
    return source


def _write(out: int, data: memoryview) -> None:
    while data:
        data = data[os.write(out, data) :]


def _digest(domain: str, folder: Path, names: list[str], into: int | None) -> str:
    """`protocol.hash_files(domain, folder, names)`, of files opened as :func:`_open` does. With
    `into`, a folder, each chunk is also written there as it is hashed: the copy holds exactly the
    bytes that were hashed, and no later change of `folder` reaches it."""
    try:
        from blake3 import blake3 as native
    except ImportError as error:
        raise WorkerError("worker.missing_library", "blake3 is not installed") from error
    hasher = native(max_threads=native.AUTO)
    hasher.update(_part(domain.encode()))
    buffer = memoryview(bytearray(CHUNK))
    try:
        directory = os.open(folder, _FOLDER)
    except OSError as error:
        raise _refuse("the folder of the base model cannot be read") from error
    sources: list[int] = []
    try:
        # All open before the first byte: their sizes decide whether the copy fits.
        for name in names:
            sources.append(_open(folder, directory, name))
        sizes = [os.fstat(source).st_size for source in sources]
        if into is not None:
            disk = os.fstatvfs(into)
            if disk.f_bavail * disk.f_frsize < sum(sizes) + HEADROOM:
                raise _failed("the temporary folder has no room for a copy of the base weights")
        for name, source, size in zip(names, sources, sizes, strict=True):
            hasher.update(_part(name.encode()) + size.to_bytes(8, "little"))
            out = None if into is None else os.open(name, _WRITE, 0o600, dir_fd=into)
            try:
                left = size
                while left and (n := os.readv(source, [buffer[: min(left, CHUNK)]])):
                    hasher.update(buffer[:n])
                    if out is not None:
                        _write(out, buffer[:n])
                    left -= n
                if left:
                    raise _refuse("the base weights changed while they were copied")
                if out is not None:
                    os.fchmod(out, 0o400)
            finally:
                if out is not None:
                    os.close(out)
    finally:
        for source in sources:
            os.close(source)
        os.close(directory)
    return hasher.hexdigest()


def _remove(path: Path) -> None:
    """Removes a tree that was made read-only. Links are removed, never followed."""
    if not stat.S_ISDIR(os.lstat(path).st_mode):
        os.unlink(path)
        return
    os.chmod(path, 0o700)
    with os.scandir(path) as entries:
        for entry in list(entries):
            _remove(Path(entry.path))
    os.rmdir(path)


def _discard(path: Path) -> None:
    with contextlib.suppress(OSError):
        _remove(path)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        return True
    return True


def _sweep(temporary: Path) -> None:
    """Removes the folders of this user's workers that ended without removing theirs. No exit
    handler runs after `SIGKILL`, which the core sends when `SIGTERM` was not enough."""
    with contextlib.suppress(OSError), os.scandir(temporary) as entries:
        for entry in entries:
            pid = entry.name.removeprefix(PREFIX).partition("-")[0]
            if not (entry.name.startswith(PREFIX) and pid.isascii() and pid.isdigit()):
                continue
            if _alive(int(pid)) or not entry.is_dir(follow_symlinks=False):
                continue
            if entry.stat(follow_symlinks=False).st_uid == os.getuid():
                _discard(Path(entry.path))


class Snapshots:
    """The private copies of base weights of one worker process. It holds one at a time."""

    def __init__(self, temporary: Path | None = None) -> None:
        # Where the folder of this process is made; by default where `TMPDIR` says. A base of
        # many GB wants a disk with room there, not a `tmpfs`.
        self.temporary = temporary
        self.root: Path | None = None
        self.held: tuple[str, Path, list[str]] | None = None
        self._finalizer: weakref.finalize | None = None

    def take(self, domain: str, folder: Path, names: list[str], digest: str) -> Path:
        """A private copy of `names` in `folder` whose bytes hash to `digest`, as
        `protocol.hash_files(domain, folder, names)` hashes them. The engine reads this folder and
        nothing else. Refused, and nothing left behind, when the copied bytes hash to anything
        else."""
        if len(digest) != 64 or not HEX.issuperset(digest):
            raise _refuse("the digest of the base weights is malformed")
        names = list(names)
        if self.held is not None:
            held, target, kept = self.held
            if held == digest and self._intact(domain, target, kept, digest):
                return target
            # A new digest replaces the old copy: never more than one base on the disk.
            self.drop()
        target = self._root() / digest
        try:
            _discard(target)
            os.mkdir(target, 0o700)
            into = os.open(target, _FOLDER)
            try:
                copied = _digest(domain, folder, names, into)
            finally:
                os.close(into)
            if copied != digest:
                raise _refuse("the base weights changed while they were copied")
            os.chmod(target, 0o500)
        except OSError as error:
            _discard(target)
            raise _failed("the base weights could not be copied into a private folder") from error
        except BaseException:
            _discard(target)
            raise
        self.held = (digest, target, names)
        return target

    @staticmethod
    def _intact(domain: str, target: Path, kept: list[str], digest: str) -> bool:
        """A copy is used again for its digest only while it holds that, and nothing else."""
        try:
            same = sorted(os.listdir(target)) == sorted(kept)
            return same and _digest(domain, target, kept, None) == digest
        except (OSError, WorkerError):
            return False

    def drop(self) -> None:
        """Removes the copy held, if any. A model already read from it stays in memory."""
        if self.held is not None:
            target, self.held = self.held[1], None
            _discard(target)

    def close(self) -> None:
        """Removes every copy and the folder of this process. Runs at exit too."""
        self.held = None
        if self._finalizer is not None:
            self._finalizer()
        self.root = self._finalizer = None

    def _root(self) -> Path:
        """`<temporary>/localrsi-base-<pid>-<random>`, mode 0700, made by this process.

        Per process, by `mkdtemp`, rather than a cache that outlives it: `mkdtemp` makes the folder
        atomically, under a name no one can guess, with mode 0700. No other user can have made it
        first, put a file in it or read from it, and nothing that another process left is ever
        trusted. A shared cache would need its owner and mode checked on every use."""
        if self.root is not None:
            return self.root
        temporary = self.temporary or Path(tempfile.gettempdir())
        try:
            shared = os.stat(temporary).st_mode
            # Where others may write and the sticky bit is off, they could rename our folder
            # away and put theirs in its place.
            if shared & (stat.S_IWGRP | stat.S_IWOTH) and not shared & stat.S_ISVTX:
                raise _failed("the temporary folder is writable by others")
            _sweep(temporary)
            root = Path(tempfile.mkdtemp(prefix=f"{PREFIX}{os.getpid()}-", dir=temporary))
            # Removed with every copy in it when this object goes, and at the latest at exit.
            self._finalizer = weakref.finalize(self, _discard, root)
            os.chmod(root, 0o700)  # whatever the umask
            mine = os.lstat(root)
        except OSError as error:
            raise _failed("no private folder could be made for the base weights") from error
        if not stat.S_ISDIR(mine.st_mode) or mine.st_uid != os.getuid():
            raise _failed("the private folder for the base weights is not ours")
        self.root = root
        return root
