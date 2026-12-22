"""Writes `wire.json`: requests as the tests send them, and what real workers answer. A Rust test
reads all of it with the types of `localrsi-types`.

    cd workers && PYTHONPATH=rlvr-mlx:ml-zoo python fixtures/make_wire.py     # needs mlx-lm
"""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "rlvr-mlx"), str(HERE.parent / "ml-zoo")]

import localrsi_ml_zoo.protocol as zoo_protocol
from localrsi_rlvr_mlx import protocol
from tests.core import Core
from tests.test_training import Training, trainer
from tests.training import GRPO, request, write_model


def main() -> None:
    import pyarrow as pa

    requests, replies, hellos = [], [], []

    def call(core: Core, body: dict, batches=None) -> list[dict]:
        answer, _ = core.call(body, batches)
        requests.append(body)
        replies.extend(r for r in answer if r not in replies)
        return answer

    with tempfile.TemporaryDirectory() as folder:
        project = Path(folder).resolve()
        write_model(project / "models" / "tiny", layers=1)
        run = project / "runs" / "r"
        run.mkdir(parents=True)
        maker = Training()
        maker.trainer_module = trainer
        core = Core(protocol, "localrsi_rlvr_mlx", run)
        hellos.append(core.hello)
        call(core, {"op": "preflight", "train": request(GRPO)})
        rft = request({"method": "rft"}, checkpoint_every_ms=0)
        body = {"op": "train", "train": rft, "resume": None}
        last = call(core, body, maker.batches(maker.rows(6)))[-2]["event"]["checkpoint"]
        dpo = request({"method": "dpo", "beta": 0.1}) | {
            "init_adapter": last["adapter"]
        }
        pairs = maker.batches(maker.rows(4, chosen=lambda i: i % 2 == 0))
        call(core, {"op": "train", "train": dpo, "resume": None}, pairs)
        call(
            core,
            {"op": "train", "train": rft, "resume": last},
            maker.batches(maker.rows(6)),
        )
        call(core, {"op": "train", "train": request(GRPO), "resume": None})
        rows = maker.rows(
            4,
            logprobs=lambda i: [-1.0] * 64,
            reward=lambda i: 0.5,
            advantage=lambda i: 1.0 - i % 2,
        )
        for row in rows:
            row["logprobs"] = row["logprobs"][: len(row["tokens"])]
        call(
            core, {"op": "train_step", "step": 0, "kl_beta": 0.02}, maker.batches(rows)
        )
        call(core, {"op": "score_tokens", "adapter_version": 1}, [
            b.select(["tokens", "loss_mask"]) for b in maker.batches(rows)
        ])  # fmt: skip
        beat = next(b for b in core.beats if b["busy"])
        core.close()

        core = Core(zoo_protocol, "localrsi_ml_zoo", run)
        hellos.append(core.hello)
        table = pa.record_batch({"x": [1.0, 2.0, 3.0], "label": [1.0, 2.0, 4.0]})
        fit = {"op": "fit_tabular", "task": "regression", "metric": "mae", "seed": 1}
        call(
            core, fit | {"model": "tab_pfn_v2"}, [table.slice(0, 1)]
        )  # refused: one row
        # `naive` is not in the Rust enum, so the request is not recorded.
        answer, _ = core.call(fit | {"model": "naive"}, [table])
        replies.append(answer[0])
        call(
            core, {"op": "predict_tabular", "artifact": answer[0]["artifact"]}, [table]
        )
        core.close()
    for hello in hellos:  # nothing about the machine that made this file
        hello["pid"], hello["token"], hello["libraries"] = 1, "00" * 32, ["numpy=2.0.0"]
    out = {
        "requests": requests,
        "replies": replies,
        "hellos": hellos,
        "heartbeat": beat,
    }
    text = json.dumps(out, indent=1, sort_keys=True)
    assert str(Path.home()) not in text and os.uname().nodename not in text
    assert socket.gethostname() not in text
    (HERE / "wire.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
