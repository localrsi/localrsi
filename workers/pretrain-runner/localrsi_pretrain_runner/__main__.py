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
      "budget": {"max_steps": 60} | {"wall_seconds": 30, "step_seconds_max": 2},
      "seed": 0, "backend": "auto",
      "corpus": {"synthetic": {"seed": 0, "documents": 120, "size": 320}}
              | {"directory": "corpus/"} | {"documents": [{"doc_id": "...", "text": "..."}]},
      "split_seed": 0, "fold": 0,
      "baseline_genome": {...}            // optional: trains it first to get reference_bpb
    }

Standalone mode never opens the Sealed Vault: `evaluate_sealed` runs only through the core's
Vault Gate, which charges `vault-ledger.db` first.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import corpus, engine, eval_gate
from ._util import dumps
from .runner import OPERATIONS, RunnerError

EXIT = {"permanent": 1, "transient": 1, "cancelled": 1, "security": 3, "budget": 5}


def _load_corpus(spec: Any) -> list[eval_gate.Document]:
    if not isinstance(spec, dict) or len(spec) != 1:
        raise RunnerError("config_invalid", "corpus needs exactly one of synthetic, directory, documents")
    ((kind, value),) = spec.items()
    if kind == "synthetic":
        value = value or {}
        return corpus.synthetic(
            int(value.get("seed", 0)), int(value.get("documents", 120)), int(value.get("size", 320))
        )
    if kind == "directory":
        return corpus.load_directory(str(value))
    if kind == "documents":
        return corpus.from_records(value)
    raise RunnerError("config_invalid", f"unknown corpus kind {kind!r}")


def run_config(config: dict[str, Any]) -> dict[str, Any]:
    op = config.get("op", "train_rung")
    if op == "evaluate_sealed":
        raise RunnerError(
            "vault_gate_only", "evaluate_sealed runs only through the core's Vault Gate", "security"
        )
    if op not in OPERATIONS:
        raise RunnerError("config_invalid", f"unknown op {op!r}")
    request = {
        k: v for k, v in config.items() if k not in ("corpus", "split_seed", "fold", "baseline_genome")
    }
    if op in ("preflight", "fingerprint"):
        return OPERATIONS[op](request, {})
    docs = _load_corpus(config.get("corpus", {"synthetic": {}}))
    parts = eval_gate.split(docs, int(config.get("split_seed", 0)), int(config.get("fold", 0)))
    usable = {eval_gate.FIT: parts[eval_gate.FIT], eval_gate.INNER: parts[eval_gate.INNER]}
    request.setdefault("inner_lock", eval_gate.lock(eval_gate.INNER, usable[eval_gate.INNER]).as_dict())
    if op == "train_rung" and "baseline_genome" in config and "reference_bpb" not in request:
        base = OPERATIONS[op]({**request, "genome": config["baseline_genome"]}, usable)
        request["reference_bpb"] = base["assessment"]["bpb"]
    return OPERATIONS[op](request, usable)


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
        if ns.demo:
            config = json.loads(json.dumps(DEMO))
        else:
            with open(ns.config, encoding="utf-8") as fh:
                config = json.load(fh)
            if not isinstance(config, dict):
                raise RunnerError("config_invalid", "the config is not a JSON object")
        if ns.backend:
            config["backend"] = ns.backend
        receipt = run_config(config)
    except RunnerError as error:
        print(dumps({"error": error.report()}, indent=2), file=sys.stderr)
        code = EXIT.get(error.error_class, 1)
        return 2 if error.code in ("config_invalid", "request_invalid", "genome_invalid") else code
    except (OSError, json.JSONDecodeError) as error:
        print(
            dumps({"error": {"code": "pretrain.config_unreadable", "message": type(error).__name__}}),
            file=sys.stderr,
        )
        return 2
    text = dumps(receipt, indent=2)
    if ns.out:
        with open(ns.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
