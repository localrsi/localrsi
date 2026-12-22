#!/usr/bin/env python3
"""The Phase 3B measurements of docs/sdlc/07-SPEC-REVIEW.md, section 7.4.

    cargo build --release -p localrsi-cli
    python3 scripts/measure_scaffold.py [size] [start] [idle] [steady] [linked] [gate]

Without arguments every part but `gate` runs, about two minutes. `gate` is the memory gate itself:
five runs of 10 minutes with 1,000 agents. They run side by side, because each process has its own
peak RSS; compare `steady`, which runs alone. Prints one JSON document. Exits 1 if a limit is
missed. MB is 10^6 bytes.
"""

import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGET = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
BINARY = pathlib.Path(os.environ.get("LOCALRSI_BIN", TARGET / "release/localrsi"))
MB = 1e6
LAUNCHES = 100
TRIALS = 5


def percentile(values, q):
    """Nearest rank, so the result is a measured value."""
    ordered = sorted(values)
    return ordered[math.ceil(q * len(ordered)) - 1]


def size():
    bytes_ = BINARY.stat().st_size
    return {"bytes": bytes_, "mb": round(bytes_ / MB, 2), "ok": bytes_ <= 40 * MB}


def start():
    """Spawn to exit, seen from this process. One launch of each kind is discarded."""
    lines = {"--version": ["--version"], "discover --help": ["discover", "--help"]}
    times = {name: [] for name in lines}
    for launch in range(LAUNCHES + 1):
        for name, arguments in lines.items():
            begin = time.perf_counter()
            subprocess.run([BINARY, *arguments], check=True, stdout=subprocess.DEVNULL)
            if launch:
                times[name].append((time.perf_counter() - begin) * 1e3)
    report = {
        name: {
            "launches": len(values),
            "p50_ms": round(percentile(values, 0.5), 2),
            "p95_ms": round(percentile(values, 0.95), 2),
            "max_ms": round(max(values), 2),
        }
        for name, values in times.items()
    }
    return report | {"ok": all(line["p95_ms"] < 30 for line in report.values())}


def soak(agents, seconds, seed, *extra):
    """Peak RSS of the kernel for the whole process, plus `ps` once a second for the trend."""
    if platform.system() == "Darwin":
        timer = ["/usr/bin/time", "-l"]
    else:
        timer = ["/usr/bin/time", "-v"]
    with tempfile.TemporaryDirectory(prefix="localrsi-gate-") as directory:
        gate = [
            BINARY,
            "__scaffold-gate",
            "soak",
            directory,
            agents,
            seconds,
            seed,
            *extra,
        ]
        process = subprocess.Popen(
            [*timer, *map(str, gate)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        trend = []
        while process.poll() is None:
            child = subprocess.run(
                ["pgrep", "-P", str(process.pid)],
                check=False,
                capture_output=True,
                text=True,
            )
            if pid := child.stdout.split()[:1]:
                ps = subprocess.run(
                    ["ps", "-o", "rss=", "-p", *pid],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                trend += [int(kib) * 1024 / MB for kib in ps.stdout.split()]
            time.sleep(1)
        out, err = process.communicate()
    if process.returncode:
        sys.exit(f"soak failed: {err}")
    if platform.system() == "Darwin":
        peak = int(re.search(r"(\d+)\s+maximum resident set size", err)[1]) / MB
        footprint = int(re.search(r"(\d+)\s+peak memory footprint", err)[1]) / MB
    else:
        peak = (
            int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)[1])
            * 1024
            / MB
        )
        footprint = None
    third = max(1, len(trend) // 3)
    return {
        "peak_rss_mb": round(peak, 2),
        "peak_footprint_mb": footprint and round(footprint, 2),
        "mean_rss_second_third_mb": round(
            sum(trend[third : 2 * third] or trend)
            / max(1, len(trend[third : 2 * third] or trend)),
            2,
        ),
        "mean_rss_last_third_mb": round(
            sum(trend[-third:]) / max(1, len(trend[-third:])), 2
        ),
        "load": json.loads(out.strip().splitlines()[-1]),
    }


def summary(runs, limit):
    worst = max(run["peak_rss_mb"] for run in runs)
    return {
        "worst_peak_rss_mb": worst,
        "ok": limit is None or worst < limit,
        "runs": runs,
    }


def trials(agents, seconds):
    with ThreadPoolExecutor(TRIALS) as pool:
        return list(
            pool.map(lambda seed: soak(agents, seconds, seed), range(1, TRIALS + 1))
        )


PARTS = {
    "size": size,
    "start": start,
    # Above 18 MB the account of 02, section 5.1, no longer adds up. Recorded, not a gate.
    "idle": lambda: summary(trials(0, 3), None),
    "steady": lambda: summary([soak(1000, 60, 1)], 50),
    # Every heavy library is used once before the load, so its memory counts too.
    "linked": lambda: summary([soak(1000, 15, 1, "linked")], None),
    "gate": lambda: summary(trials(1000, 600), 50),
}


def main():
    parts = sys.argv[1:] or [part for part in PARTS if part != "gate"]
    host = {
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "load_average": [round(value, 1) for value in os.getloadavg()],
    }
    report = {"host": host} | {part: PARTS[part]() for part in parts}
    print(json.dumps(report, indent=2))
    return 0 if all(report[part]["ok"] for part in parts) else 1


if __name__ == "__main__":
    sys.exit(main())
