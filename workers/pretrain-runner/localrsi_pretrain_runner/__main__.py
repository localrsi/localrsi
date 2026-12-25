"""Command line.

    python3 -m localrsi_pretrain_runner serve <socket>          worker mode; token on stdin
    python3 -m localrsi_pretrain_runner --config run.json        one operation, receipt on stdout
    python3 -m localrsi_pretrain_runner --demo                   seeded synthetic smoke run
    python3 -m localrsi_pretrain_runner --backends               which backends can load

Exit codes follow `01` section 2.2: 0 done, 1 runtime failure, 2 usage or configuration error,
3 policy refusal, 5 resource preflight refused.

A config file is JSON:

    {
      "op": "train_rung",                 // or preflight, fingerprint, audit_corpus
      "genome": {...},
      "budget": {"max_steps": 60} | {"wall_seconds": 30, "schedule_steps": 200, "step_seconds_max": 2},
      "seed": 0, "backend": "auto",
      "corpus": {"synthetic": {"seed": 0, "documents": 120, "size": 320}}
              | {"directory": "corpus/"} | {"documents": [{"doc_id": "...", "text": "..."}]},
      "split_seed": 0, "fold": 0,
      "baseline_genome": {...}            // optional: trains it first to get reference_bpb
    }

The config file is at most 1 MiB, the synthetic corpus at most 100,000 documents of 1 MiB, and a
directory or inline corpus obeys the budgets of `corpus.py`. Integers are checked, not coerced.
`--out` is written atomically: a temporary file in the same directory, flushed, then renamed.

Standalone mode never opens the Sealed Vault: `evaluate_sealed` runs only through the core's
Vault Gate, which charges `vault-ledger.db` first.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
from typing import Any

from . import corpus, engine, eval_gate
from ._util import dumps
from .runner import OPERATIONS, REQUEST_KEYS, RunnerError

EXIT = {"permanent": 1, "transient": 1, "cancelled": 1, "security": 3, "budget": 5}
MAX_CONFIG_BYTES = 1024 * 1024
CONFIG_KEYS = frozenset({"corpus", "split_seed", "fold", "baseline_genome"})
USAGE_CODES = ("config_invalid", "request_invalid", "genome_invalid", "lock_invalid", "corpus_invalid")
# A link or special file is a policy refusal (exit 3), a corpus over budget a resource refusal (5).
CORPUS_CLASSES = {
    "corpus_symlink": "security",
    "corpus_mount": "security",
    "corpus_special_file": "security",
    "corpus_changed": "security",
    "corpus_too_large": "budget",
    "corpus_too_deep": "budget",
}


def _config_int(config: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise RunnerError("config_invalid", f"{key} must be an integer from {lo} to {hi}")
    return value


def _load_corpus(spec: Any) -> list[eval_gate.Document]:
    if not isinstance(spec, dict) or len(spec) != 1:
        raise RunnerError("config_invalid", "corpus needs exactly one of synthetic, directory, documents")
    ((kind, value),) = spec.items()
    try:
        if kind == "synthetic":
            value = {} if value is None else value
            if not isinstance(value, dict) or not set(value) <= {"seed", "documents", "size"}:
                raise RunnerError("config_invalid", "synthetic takes seed, documents and size")
            return corpus.synthetic(value.get("seed", 0), value.get("documents", 120), value.get("size", 320))
        if kind == "directory":
            if not isinstance(value, str) or not value:
                raise RunnerError("config_invalid", "directory must be a path string")
            return corpus.load_directory(value)
        if kind == "documents":
            return corpus.from_records(value)
    except corpus.CorpusError as error:
        raise RunnerError(error.code, str(error), CORPUS_CLASSES.get(error.code, "permanent")) from None
    raise RunnerError("config_invalid", f"unknown corpus kind {kind!r}")


def run_config(config: dict[str, Any]) -> dict[str, Any]:
    op = config.get("op", "train_rung")
    if op == "evaluate_sealed":
        raise RunnerError(
            "vault_gate_only", "evaluate_sealed runs only through the core's Vault Gate", "security"
        )
    if not isinstance(op, str) or op not in OPERATIONS:
        raise RunnerError("config_invalid", f"unknown op {op!r}")
    # Every key is one the operation or this command reads; `fit_lock` and `inner_lock` are the
    # only lock names, for `audit_corpus` as for `train_rung` (finding 11d, Medium).
    unknown = sorted(set(config) - REQUEST_KEYS[op] - CONFIG_KEYS)
    if unknown:
        raise RunnerError("config_invalid", f"{op} does not take {unknown}")
    request = {k: v for k, v in config.items() if k not in CONFIG_KEYS}
    request["op"] = op
    if op in ("preflight", "fingerprint"):
        return OPERATIONS[op](request, {})
    split_seed = _config_int(config, "split_seed", 0, 0, 2**64 - 1)
    fold = _config_int(config, "fold", 0, 0, 3)
    docs = _load_corpus(config.get("corpus", {"synthetic": {}}))
    parts = eval_gate.split(docs, split_seed, fold)
    usable = {eval_gate.FIT: parts[eval_gate.FIT], eval_gate.INNER: parts[eval_gate.INNER]}
    request.setdefault("fit_lock", eval_gate.lock(eval_gate.FIT, usable[eval_gate.FIT]).as_dict())
    request.setdefault("inner_lock", eval_gate.lock(eval_gate.INNER, usable[eval_gate.INNER]).as_dict())
    if op == "train_rung" and "baseline_genome" in config and "reference_bpb" not in request:
        base = OPERATIONS[op]({**request, "genome": config["baseline_genome"]}, usable)
        if base["assessment"]["bpb"] is not None:
            request["reference_bpb"] = base["assessment"]["bpb"]
    return OPERATIONS[op](request, usable)


def read_config(path: str) -> dict[str, Any]:
    """At most `MAX_CONFIG_BYTES`, read with a bound before parsing."""
    with open(path, "rb") as fh:
        raw = fh.read(MAX_CONFIG_BYTES + 1)
    if len(raw) > MAX_CONFIG_BYTES:
        raise RunnerError("config_invalid", f"the config is larger than {MAX_CONFIG_BYTES} bytes")
    config = json.loads(raw.decode("utf-8"))
    if not isinstance(config, dict):
        raise RunnerError("config_invalid", "the config is not a JSON object")
    return config


def write_atomic(path: str, text: str) -> None:
    """Temporary file in the target's directory, fsync, then `os.replace`: a reader sees the old
    receipt or the new one, never a torn one."""
    target = pathlib.Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".receipt-", suffix=".tmp", dir=target.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


DEMO = {
    "op": "train_rung",
    "genome": {
        "arch": {"n_layer": 1, "d_model": 32, "n_head": 4, "n_kv_head": 2, "seq_len": 32, "mlp_ratio": 2.0},
        "optim": {"lr": 0.01},
        "schedule": {"warmup_frac": 0.1},
        "data": {"batch_size": 16, "curriculum": {"prose": 2.0, "records": 1.0}},
    },
    "baseline_genome": {
        "arch": {"n_layer": 1, "d_model": 32, "n_head": 4, "n_kv_head": 4, "seq_len": 32, "mlp_ratio": 2.0},
        "optim": {"lr": 0.001},
        "data": {"batch_size": 16},
    },
    "budget": {"max_steps": 40, "step_seconds_max": 5.0},
    "seed": 0,
    "corpus": {"synthetic": {"seed": 0}},
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "serve":
        if len(args) != 2:
            print("usage: python3 -m localrsi_pretrain_runner serve <socket>", file=sys.stderr)
            return 2
        from .server import main as serve

        return serve(args[1])
    parser = argparse.ArgumentParser(prog="localrsi_pretrain_runner", description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="JSON config file")
    group.add_argument("--demo", action="store_true", help="seeded synthetic smoke run")
    group.add_argument("--backends", action="store_true", help="list loadable backends")
    parser.add_argument("--backend", help="override the config's backend")
    parser.add_argument("--out", help="also write the receipt to this file")
    ns = parser.parse_args(args)
    if ns.backends:
        print(dumps(engine.available(), indent=2))
        return 0
    try:
        config = json.loads(json.dumps(DEMO)) if ns.demo else read_config(ns.config)
        if ns.backend:
            config["backend"] = ns.backend
        receipt = run_config(config)
    except RunnerError as error:
        print(dumps({"error": error.report()}, indent=2), file=sys.stderr)
        code = EXIT.get(error.error_class, 1)
        return 2 if error.code in USAGE_CODES else code
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        print(
            dumps({"error": {"code": "pretrain.config_unreadable", "message": type(error).__name__}}),
            file=sys.stderr,
        )
        return 2
    text = dumps(receipt, indent=2)
    if ns.out:
        try:
            write_atomic(ns.out, text + "\n")
        except OSError as error:
            print(dumps({"error": {"code": "pretrain.receipt_unwritable", "message": type(error).__name__}}),
                  file=sys.stderr)  # fmt: skip
            return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
