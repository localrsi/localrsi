"""Corpus loading and a seeded synthetic corpus for smoke runs and offline tests.

The synthetic corpus has two domains with different statistics, so curriculum weights change
what a model learns: `prose` is template English, `records` is key=value lines with digits.
Every document has a unique ID and unique content, and every sentence or line carries a random
number, so no two documents share a span long enough to trip the contamination audit.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable

from ._util import SplitMix64
from .eval_gate import Document

_SUBJECTS = ["the model", "a swarm", "the verifier", "each agent", "the vault", "a skeptic"]
_VERBS = ["checks", "trains", "rejects", "measures", "records", "compares"]
_OBJECTS = ["the loss", "every byte", "a finding", "the receipt", "its budget", "the baseline"]
_TAILS = ["today", "again", "with care", "before noon", "on the holdout", "in order"]
_KEYS = ["step", "loss", "lr", "rung", "seed", "bpb"]


def _prose(rng: SplitMix64, size: int, tag: str) -> bytes:
    words = [f"doc {tag}."]
    while sum(len(w) + 1 for w in words) < size:
        subject, verb, obj, tail = (p[rng.below(len(p))] for p in (_SUBJECTS, _VERBS, _OBJECTS, _TAILS))
        # A random number in every sentence keeps documents from sharing long spans, so the
        # contamination audit passes on an honest split.
        words.append(f"{subject} {verb} {obj} {rng.below(10000)} {tail}.")
    return " ".join(words).encode()[:size]


def _records(rng: SplitMix64, size: int, tag: str) -> bytes:
    lines = [f"id={tag}"]
    while sum(len(line) + 1 for line in lines) < size:
        key = _KEYS[rng.below(len(_KEYS))]
        lines.append(f"{key}={rng.below(1000)}")
    return "\n".join(lines).encode()[:size]


def synthetic(seed: int, documents: int = 120, size: int = 320) -> list[Document]:
    rng = SplitMix64.derive(seed, "synthetic-corpus")
    out = []
    for i in range(documents):
        tag = f"{seed:x}-{i:05d}"
        if i % 3 == 2:
            out.append(Document(f"rec-{tag}", _records(rng, size, tag), "records"))
        else:
            out.append(Document(f"txt-{tag}", _prose(rng, size, tag), "prose"))
    return out


def load_directory(root: str | pathlib.Path, domain_from_parent: bool = True) -> list[Document]:
    """Every regular file below `root` is one document. Its ID is the relative path; its domain
    is the first directory below `root`, or `default`. Symbolic links are not followed."""
    base = pathlib.Path(root)
    docs = []
    for path in sorted(base.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(base)
        domain = rel.parts[0] if domain_from_parent and len(rel.parts) > 1 else "default"
        docs.append(Document(rel.as_posix(), path.read_bytes(), domain))
    return docs


def from_records(records: Iterable[dict]) -> list[Document]:
    """`[{"doc_id": ..., "text": ..., "domain": ...}]` as in a standalone config file."""
    return [
        Document(str(r["doc_id"]), str(r["text"]).encode("utf-8"), str(r.get("domain", "default")))
        for r in records
    ]
