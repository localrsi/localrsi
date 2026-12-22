"""Hashing, canonical JSON, a portable PRNG and clocks. Standard library only."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from collections.abc import Iterable
from typing import Any, Protocol

MASK64 = (1 << 64) - 1


def hash_parts(domain: str, parts: Iterable[bytes]) -> bytes:
    """sha256 over a domain label and length-prefixed parts.

    Mirrors `ContentHash::of_parts` in `localrsi-types` (which uses blake3): every part carries a
    u64 little-endian length, so `["ab", "c"]` and `["a", "bc"]` never collide.
    """
    hasher = hashlib.sha256()
    for part in [domain.encode("utf-8"), *parts]:
        hasher.update(struct.pack("<Q", len(part)))
        hasher.update(part)
    return hasher.digest()


def hex_parts(domain: str, parts: Iterable[bytes]) -> str:
    return hash_parts(domain, parts).hex()


def canonical_json(value: Any) -> bytes:
    """Sorted keys, no whitespace, shortest round-trip floats. `allow_nan=False` makes `json`
    raise `ValueError` on NaN and infinity instead of emitting invalid JSON."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def dumps(value: Any, indent: int | None = None) -> str:
    """JSON for receipts and replies. Fails on non-finite floats instead of emitting `NaN`."""
    return json.dumps(value, sort_keys=True, indent=indent, allow_nan=False)


class SplitMix64:
    """SplitMix64 (Steele, Lea, Flood 2014). Same stream on every platform and Python version."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    @classmethod
    def derive(cls, seed: int, *labels: str | int) -> SplitMix64:
        parts = [struct.pack("<Q", seed & MASK64)]
        parts += [str(label).encode("utf-8") for label in labels]
        return cls(int.from_bytes(hash_parts("localrsi.pretrain.rng.v1", parts)[:8], "little"))

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def random(self) -> float:
        """Uniform in [0, 1) with 53 random bits."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def below(self, n: int) -> int:
        """Uniform integer in [0, n) without modulo bias (Lemire's rejection)."""
        if n <= 0:
            raise ValueError("n must be positive")
        threshold = (1 << 64) % n
        while True:
            value = self.next_u64()
            if value >= threshold:
                return value % n

    def normal(self) -> float:
        """Standard normal by Box-Muller. Uses two uniforms per value, so streams stay aligned."""
        u1 = 1.0 - self.random()  # (0, 1]
        u2 = self.random()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def normals(self, count: int, std: float) -> list[float]:
        return [self.normal() * std for _ in range(count)]


class Clock(Protocol):
    def now(self) -> float: ...


class MonotonicClock:
    """`time.perf_counter`. Never wall time, so suspend or NTP steps cannot reward a cheat."""

    def now(self) -> float:
        return time.perf_counter()


class FakeClock:
    """Deterministic clock for tests: advances `tick` seconds on every read."""

    def __init__(self, tick: float = 0.0, start: float = 0.0) -> None:
        self.t = start
        self.tick = tick

    def now(self) -> float:
        value = self.t
        self.t += self.tick
        return value

    def advance(self, seconds: float) -> None:
        self.t += seconds


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
