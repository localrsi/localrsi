"""Protecting the host (TR-52): swap growth and memory that runs out."""

from __future__ import annotations

from pathlib import Path

SWAP_GROWTH_BYTES = 256 * 1024 * 1024
FREE_SHARE = 0.03


def memory(path: Path = Path("/proc/meminfo")) -> dict[str, int]:
    """Bytes by name. Empty where the file does not exist."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    pairs = (line.split() for line in lines)
    return {p[0].rstrip(":"): int(p[1]) * 1024 for p in pairs if len(p) == 3}


def _swap(state: dict[str, int]) -> int:
    return state.get("SwapTotal", 0) - state.get("SwapFree", 0)


class Watch:
    """Called between steps. Names the reason to pause, or returns `None`."""

    def __init__(self, path: Path = Path("/proc/meminfo")) -> None:
        self.path = path
        self.swap = _swap(memory(path))

    def __call__(self) -> str | None:
        state = memory(self.path)
        if state.get("MemAvailable", 1) < FREE_SHARE * state.get("MemTotal", 0):
            return "memory pressure is critical"
        if _swap(state) - self.swap > SWAP_GROWTH_BYTES:
            self.swap = _swap(state)
            return "swap grew by more than 256 MiB"
        return None
