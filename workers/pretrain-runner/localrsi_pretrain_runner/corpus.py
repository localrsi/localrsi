"""Corpus loading and a seeded synthetic corpus for smoke runs and offline tests.

The synthetic corpus has two domains with different statistics, so curriculum weights change
what a model learns: `prose` is template English, `records` is key=value lines with digits.
Every document has a unique ID and unique content, and every sentence or line carries a random
number, so no two documents share a span long enough to trip the contamination audit.

`load_directory` is the only code here that touches the file system. It opens the root one path
component at a time, each relative to the descriptor of the one before and with `O_NOFOLLOW`, then
walks the tree depth first through directory descriptors, so a symbolic link (the root, any
component of its path, or anything below it) is refused rather than followed. So is a mount point
below the root: another file system may be shared, slow or without end, and no link shows that the
walk has left the corpus. It accepts regular files only, holds at most one descriptor per level of the current path (never one per sibling),
counts every directory entry against one budget for the whole tree, and checks the per-file,
total-byte and document budgets against `fstat` BEFORE a byte is read into memory.
"""

from __future__ import annotations

import os
import pathlib
import stat
from collections.abc import Iterable
from typing import Any

from ._util import SplitMix64
from .eval_gate import Document

_SUBJECTS = ["the model", "a swarm", "the verifier", "each agent", "the vault", "a skeptic"]
_VERBS = ["checks", "trains", "rejects", "measures", "records", "compares"]
_OBJECTS = ["the loss", "every byte", "a finding", "the receipt", "its budget", "the baseline"]
_TAILS = ["today", "again", "with care", "before noon", "on the holdout", "in order"]
_KEYS = ["step", "loss", "lr", "rung", "seed", "bpb"]

# One document must fit a `Data` frame with its record header (`frames.MAX_DATA_BYTES`).
MAX_FILE_BYTES = 8 * 1024 * 1024 - 4096
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_DOCUMENTS = 200_000
MAX_DEPTH = 64
# Directory entries listed over the whole tree, files and directories alike (finding 11d, High:
# entries were listed and sorted without a bound).
MAX_DIRECTORY_ENTRIES = 2 * MAX_DOCUMENTS
MAX_ID_BYTES = 4096
MAX_DOMAIN_BYTES = 64
MAX_SYNTHETIC_DOCUMENTS = 100_000
MAX_SYNTHETIC_SIZE = 1024 * 1024

_O_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_O_DIR = _O_FLAGS | getattr(os, "O_DIRECTORY", 0)


class CorpusError(ValueError):
    """A corpus that is refused before training. `code` is stable; the message names no bytes."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _prose(rng: SplitMix64, size: int, tag: str) -> bytes:
    words = [f"doc {tag}."]
    length = len(words[0])  # the running length of " ".join(words): linear, not quadratic
    while length < size:
        subject, verb, obj, tail = (p[rng.below(len(p))] for p in (_SUBJECTS, _VERBS, _OBJECTS, _TAILS))
        # A random number in every sentence keeps documents from sharing long spans, so the
        # contamination audit passes on an honest split.
        words.append(f"{subject} {verb} {obj} {rng.below(10000)} {tail}.")
        length += len(words[-1]) + 1
    return " ".join(words).encode()[:size]


def _records(rng: SplitMix64, size: int, tag: str) -> bytes:
    lines = [f"id={tag}"]
    length = len(lines[0])
    while length < size:
        key = _KEYS[rng.below(len(_KEYS))]
        lines.append(f"{key}={rng.below(1000)}")
        length += len(lines[-1]) + 1
    return "\n".join(lines).encode()[:size]


def _bounded_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise CorpusError("corpus_invalid", f"{name} must be an integer from {lo} to {hi}")
    return value


def synthetic(seed: int, documents: int = 120, size: int = 320) -> list[Document]:
    _bounded_int(seed, "synthetic seed", 0, 2**64 - 1)
    _bounded_int(documents, "synthetic documents", 1, MAX_SYNTHETIC_DOCUMENTS)
    _bounded_int(size, "synthetic size", 1, MAX_SYNTHETIC_SIZE)
    if documents * size > MAX_TOTAL_BYTES:
        raise CorpusError("corpus_too_large", "the synthetic corpus exceeds the byte budget")
    rng = SplitMix64.derive(seed, "synthetic-corpus")
    out = []
    for i in range(documents):
        tag = f"{seed:x}-{i:05d}"
        if i % 3 == 2:
            out.append(Document(f"rec-{tag}", _records(rng, size, tag), "records"))
        else:
            out.append(Document(f"txt-{tag}", _prose(rng, size, tag), "prose"))
    return out


def _name(raw: str) -> str:
    """Directory entries are decoded with `surrogateescape`; an ID must be real UTF-8."""
    try:
        raw.encode("utf-8")
    except UnicodeEncodeError:
        raise CorpusError("corpus_name", "a file name is not valid UTF-8") from None
    return raw


def _read_file(dir_fd: int, name: str, expected: os.stat_result, budget: int) -> bytes:
    """Opens `name` relative to `dir_fd` without following links, confirms it is the regular file
    that `lstat` saw, and reads at most its size, refusing it if that exceeds `budget`."""
    try:
        fd = os.open(name, _O_FLAGS | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    except OSError:
        raise CorpusError(
            "corpus_unreadable", "a corpus file cannot be opened without following links"
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (expected.st_dev, expected.st_ino):
            raise CorpusError("corpus_changed", "a corpus file changed while it was read")
        if st.st_size > budget:
            raise CorpusError("corpus_too_large", "a corpus file exceeds the per-file or total budget")
        chunks, got = [], 0
        while got <= st.st_size:  # one byte more than the size detects a file that grows
            chunk = os.read(fd, min(1 << 20, st.st_size + 1 - got))
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
        if got != st.st_size:
            raise CorpusError("corpus_changed", "a corpus file changed while it was read")
        return b"".join(chunks)
    finally:
        os.close(fd)


MAX_ROOT_LINKS = 16


def _open_root(path: str, expected: os.stat_result) -> int:
    """The root directory, opened one component at a time from `/`, each relative to the descriptor
    of its parent and with `O_NOFOLLOW | O_DIRECTORY` (finding 11d, High: root components could
    traverse links). A link among the components is followed only when the link and the directory
    holding it both belong to root, which is how a system aliases its own directories (`/var` and
    `/tmp` on macOS); a link anyone else could plant refuses the corpus. The opened root must be
    the directory that `lstat` described."""
    pending = [c for c in os.path.abspath(path).split(os.sep) if c]
    fd = os.open(os.sep, _O_DIR)
    links = 0
    try:
        while pending:
            name = pending.pop(0)
            if name == ".":
                continue
            if name == "..":
                raise CorpusError("corpus_unreadable", "the corpus path is not plain")
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISLNK(st.st_mode):
                links += 1
                if not pending or links > MAX_ROOT_LINKS or st.st_uid != 0 or os.fstat(fd).st_uid != 0:
                    raise CorpusError("corpus_symlink", "the corpus path goes through a symbolic link")
                target = os.readlink(name, dir_fd=fd)
                pending = [c for c in target.split(os.sep) if c] + pending
                if target.startswith(os.sep):
                    os.close(fd)
                    fd = os.open(os.sep, _O_DIR)
                continue
            child = os.open(name, _O_DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) != (expected.st_dev, expected.st_ino):
            raise CorpusError("corpus_changed", "the corpus root changed while it was opened")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _on_device(st: os.stat_result, root_dev: int) -> None:
    """Refuses a name on another file system than the corpus root, before it is opened, as the Rust
    core does (P5-C2a-fix4 #13). What is opened later is compared with this `st`, device included."""
    if st.st_dev != root_dev:
        raise CorpusError("corpus_mount", "the corpus contains a mount point of another file system")


def load_directory(
    root: str | pathlib.Path,
    domain_from_parent: bool = True,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    max_documents: int = MAX_DOCUMENTS,
    max_entries: int = MAX_DIRECTORY_ENTRIES,
) -> list[Document]:
    """Every regular file below `root` is one document. Its ID is the relative path; its domain
    is the first directory below `root`, or `default`. Names starting with `.` at the top level
    are skipped, as the Rust core does. A symbolic link anywhere (the root and its path included),
    a mount point below the root, a device, socket or FIFO, a name that is not UTF-8, a tree deeper than `MAX_DEPTH`, more than
    `max_entries` directory entries and any budget overrun refuse the whole corpus with
    `CorpusError`."""
    path = os.fspath(root)
    try:
        st = os.lstat(path)
    except OSError:
        raise CorpusError("corpus_unreadable", "the corpus root cannot be read") from None
    if stat.S_ISLNK(st.st_mode):
        raise CorpusError("corpus_symlink", "the corpus root is a symbolic link")
    if not stat.S_ISDIR(st.st_mode):
        raise CorpusError("corpus_not_directory", "the corpus root is not a directory")
    try:
        root_fd = _open_root(path, st)
    except OSError:
        raise CorpusError(
            "corpus_symlink", "the corpus root cannot be opened without following links"
        ) from None
    docs: list[Document] = []
    total = 0
    entries_seen = 0
    # The path above the root may cross mount points; the corpus below it may not.
    root_dev = st.st_dev

    def listing(dir_fd: int) -> list[tuple[str, os.DirEntry[str]]]:
        nonlocal entries_seen
        out = []
        with os.scandir(dir_fd) as it:
            for entry in it:
                entries_seen += 1
                if entries_seen > max_entries:
                    raise CorpusError("corpus_too_large", f"the corpus has more than {max_entries} entries")
                out.append((_name(entry.name), entry))
        out.sort(key=lambda pair: pair[0])
        return out

    # Depth first. A frame is one open directory, its relative path and the entries not yet visited;
    # only the directories of the current path are open, at most `MAX_DEPTH` descriptors.
    stack: list[tuple[int, tuple[str, ...], list[tuple[str, os.DirEntry[str]]], int]] = []
    try:
        stack.append((root_fd, (), [], 0))  # owned by the stack from here: `finally` closes it
        stack[-1] = (root_fd, (), listing(root_fd), 0)
        while stack:
            dir_fd, prefix, entries, index = stack[-1]
            if index >= len(entries):
                stack.pop()
                os.close(dir_fd)
                continue
            stack[-1] = (dir_fd, prefix, entries, index + 1)
            name, entry = entries[index]
            if not prefix and name.startswith("."):
                continue
            est = entry.stat(follow_symlinks=False)
            _on_device(est, root_dev)
            rel = (*prefix, name)
            if stat.S_ISLNK(est.st_mode):
                raise CorpusError("corpus_symlink", "the corpus contains a symbolic link")
            if stat.S_ISDIR(est.st_mode):
                if len(rel) >= MAX_DEPTH:
                    raise CorpusError("corpus_too_deep", f"the corpus is deeper than {MAX_DEPTH}")
                child = os.open(name, _O_DIR, dir_fd=dir_fd)
                stack.append((child, rel, [], 0))
                cst = os.fstat(child)
                if (cst.st_dev, cst.st_ino) != (est.st_dev, est.st_ino):
                    raise CorpusError("corpus_changed", "a corpus directory changed while it was read")
                stack[-1] = (child, rel, listing(child), 0)
                continue
            if not stat.S_ISREG(est.st_mode):
                raise CorpusError("corpus_special_file", "the corpus contains a non-regular file")
            if len(docs) >= max_documents:
                raise CorpusError("corpus_too_large", f"the corpus has more than {max_documents} files")
            doc_id = "/".join(rel)
            if len(doc_id.encode()) > MAX_ID_BYTES:
                raise CorpusError("corpus_name", "a corpus path is too long")
            data = _read_file(dir_fd, name, est, min(max_file_bytes, max_total_bytes - total))
            total += len(data)
            domain = rel[0] if domain_from_parent and len(rel) > 1 else "default"
            if len(domain.encode()) > MAX_DOMAIN_BYTES:
                raise CorpusError("corpus_name", "a domain directory name is too long")
            docs.append(Document(doc_id, data, domain))
    except OSError:
        raise CorpusError("corpus_unreadable", "the corpus tree cannot be read") from None
    finally:
        for fd, _, _, _ in stack:
            os.close(fd)
    docs.sort(key=lambda d: d.doc_id)
    return docs


def from_records(
    records: Iterable[Any], *, max_total_bytes: int = MAX_TOTAL_BYTES, max_documents: int = MAX_DOCUMENTS
) -> list[Document]:
    """`[{"doc_id": ..., "text": ..., "domain": ...}]` as in a standalone config file. Types are
    checked, not coerced, and the budgets of `load_directory` apply."""
    if not isinstance(records, list):
        raise CorpusError("corpus_invalid", "documents must be a list")
    if len(records) > max_documents:
        raise CorpusError("corpus_too_large", f"more than {max_documents} documents")
    out, total = [], 0
    for index, r in enumerate(records):
        if not isinstance(r, dict) or not set(r) <= {"doc_id", "text", "domain"}:
            raise CorpusError("corpus_invalid", f"document {index} has keys other than doc_id, text, domain")
        doc_id, text, domain = r.get("doc_id"), r.get("text"), r.get("domain", "default")
        if not isinstance(doc_id, str) or not doc_id or len(doc_id.encode("utf-8", "replace")) > MAX_ID_BYTES:
            raise CorpusError("corpus_invalid", f"document {index} needs a doc_id string")
        if not isinstance(text, str):
            raise CorpusError("corpus_invalid", f"document {index} needs a text string")
        if (
            not isinstance(domain, str)
            or not domain
            or len(domain.encode("utf-8", "replace")) > MAX_DOMAIN_BYTES
        ):
            raise CorpusError("corpus_invalid", f"document {index} has an invalid domain")
        try:
            data = text.encode("utf-8")
            doc_id.encode("utf-8")
            domain.encode("utf-8")
        except UnicodeEncodeError:
            raise CorpusError("corpus_invalid", f"document {index} is not valid UTF-8") from None
        total += len(data)
        if len(data) > MAX_FILE_BYTES or total > max_total_bytes:
            raise CorpusError("corpus_too_large", "the documents exceed the byte budget")
        out.append(Document(doc_id, data, domain))
    return out
