"""`fit_tabular` and `predict_tabular` (`docs/sdlc/02`, ARC-51)."""

from __future__ import annotations

import os
import re
from collections import Counter, OrderedDict
from collections.abc import Iterator
from typing import Any

import numpy as np

from .container import pack, unpack
from .models import LEARNERS, LightGbm, TimesFm
from .protocol import Job, WorkerError, hash_parts, resident_bytes
from .series import Series, fallback_metadata
from .table import LABEL, Encoder, Table, read, text

FOLDER = "tabular"
DOMAIN = "localrsi.tabular_artifact.v1"
VERSION = 1
KEEP = 4
CLASSES = {"binary", "multiclass"}
NUMBERS = {"regression", "forecasting"}
TIMESFM = "times_fm"


class Fitted:
    """Everything between the feature rows and the answers."""

    def __init__(self, header: dict, encoder: Encoder, learner: Any, series: Series | None):
        self.header, self.encoder = header, encoder
        self.learner, self.series = learner, series

    # -------------------------------------------------------------- fit

    @classmethod
    def fit(cls, request: dict, table: Table, job: Job) -> Fitted:
        task, model = request["task"], request["model"]
        if task not in CLASSES | NUMBERS:
            raise WorkerError("zoo.unsupported", "this task has no tabular model")
        if model not in LEARNERS and model != TIMESFM:
            raise WorkerError("zoo.unsupported", "this worker does not have the model")
        if model == TIMESFM and task != "forecasting":
            raise WorkerError("zoo.unsupported", "TimesFM only forecasts")
        label = table.column(LABEL)
        table = table.take(np.flatnonzero([text(v) is not None for v in label]))
        label = table.column(LABEL)
        if table.rows < 2:
            raise WorkerError("zoo.data", "there are not enough rows with a label")
        special = {LABEL, table.time, *table.groups} if task == "forecasting" else {LABEL}
        names = [n for n in table.columns if n not in special]
        header = {
            "schema_version": VERSION,
            "model": model,
            "task": task,
            "time": table.time if task == "forecasting" else None,
            "groups": list(table.groups) if task == "forecasting" else [],
            "classes": [],
            "positive": None,
        }
        classes: list[str] = []
        if task in CLASSES:
            keys = [text(v) for v in label]
            counts = Counter(keys)
            classes = sorted(counts, key=lambda k: (-counts[k], k))
            if len(classes) < 2 or (task == "binary" and len(classes) != 2):
                raise WorkerError("zoo.data", "the number of classes does not fit the task")
            codes = {name: float(i) for i, name in enumerate(classes)}
            y = np.array([codes[k] for k in keys])
            header["classes"] = classes
            if task == "binary":
                positive = classes[1] if table.positive is None else table.positive
                if positive not in classes:
                    raise WorkerError("zoo.data", "no row has the positive class")
                header["positive"] = positive
        elif label.dtype == object:
            raise WorkerError("zoo.schema", "the label must be a number")
        else:
            y = label
        series = Series.fit(table, y) if task == "forecasting" else None
        if model == TIMESFM:
            return cls(header, Encoder([], {}), TimesFm(), series)
        if series:
            # Groups are features too, next to their history.
            names += [g for g in table.groups if g not in names]
        encoder = Encoder.fit(table, names)
        x = encoder.transform(table)
        if series:
            rows, made, base = series.simulate(table)
            x, y = np.hstack([x[rows], made]), y[rows] - base
        if x.shape[1] == 0:
            raise WorkerError("zoo.data", "there are no features")
        job.check()
        seed = request["seed"]
        fit = LEARNERS[model].fit
        learner = fit(x, y, len(classes), encoder.categorical(), seed, job.check)
        return cls(header, encoder, learner, series)

    # -------------------------------------------------------------- predict

    def predict(self, table: Table):
        table.time, table.groups = self.header["time"], tuple(self.header["groups"])
        if isinstance(self.learner, TimesFm):
            point, fallback = self._continued(table)
            return self._batch(point=point, fallback=fallback)
        x = self.encoder.transform(table)
        base, fallback = 0.0, None
        if self.series:
            made, base, fallback = self.series.features(table, self.series.values.shape[1])
            x = np.hstack([x, made])
        out = self.learner.predict(x) if table.rows else np.empty((0, 2))
        classes = self.header["classes"]
        if not classes:
            point = out.reshape(table.rows, -1)[:, 0] + base if table.rows else []
            return self._batch(point=point, fallback=fallback)
        best = out.argmax(1)
        label = [classes[i] for i in best]
        positive = self.header["positive"]
        score = out[:, classes.index(positive)] if positive is not None else out.max(1)
        return self._batch(label=label, score=np.clip(score, 0.0, 1.0))

    def _continued(self, table: Table) -> tuple[np.ndarray, np.ndarray]:
        """The forecasts, and which rows fell back (see `Series.features`)."""
        rows, steps = self.series.place(table)
        end = self.series.values.shape[1]
        if table.rows == 0:
            return np.empty(0), np.zeros(0, dtype=bool)
        used, where = np.unique(rows, return_inverse=True)
        horizon = max(1, int(steps.max()) - end + 1)
        ahead = self.learner.forecast(self.series.values[used], horizon)
        # A time inside the history gets its known value, or else the seasonal forecast.
        _, base, fallback = self.series.features(table, end)
        out = np.where(steps < end, base, 0.0)
        later = steps >= end
        out[later] = ahead[where[later], steps[later] - end]
        # Later, TimesFM continues the group's own history, or for a new group the mean of all.
        fallback[later] = self.series.unseen(rows[later])
        return out, fallback

    @staticmethod
    def _batch(point=None, fallback=None, label=None, score=None):
        """`fallback`, for a forecast: which rows fell back. Their share goes into the schema's
        metadata, which the core may read and older cores ignore: they compare the fields only."""
        import pyarrow as pa

        rows = next(len(c) for c in (point, label) if c is not None)
        for values in (point, score):
            if values is not None and not np.isfinite(values).all():
                raise WorkerError("zoo.diverged", "the model gave a number that is not finite")
        columns = {"point": point, "lower": None, "upper": None, "label": label, "score": score}
        kinds = {n: pa.string() if n == "label" else pa.float64() for n in columns}
        arrays = [
            pa.nulls(rows, kinds[n]) if c is None else pa.array(c, kinds[n])
            for n, c in columns.items()
        ]
        about = None if fallback is None else fallback_metadata(np.asarray(fallback, dtype=bool))
        return pa.record_batch(arrays, schema=pa.schema(list(kinds.items()), metadata=about))

    # -------------------------------------------------------------- file

    def to_bytes(self) -> bytes:
        header = {**self.header, "encoder": self.encoder.to_json()}
        arrays: dict[str, np.ndarray] = {}
        if not isinstance(self.learner, TimesFm):
            header["learner"], arrays = self.learner.parts()
        if self.series:
            header["series"], more = self.series.to_parts()
            arrays = arrays | more
        return pack(header, arrays)

    @classmethod
    def from_bytes(cls, content: bytes, check) -> Fitted:
        header, arrays = unpack(content)
        if header.get("schema_version") != VERSION:
            raise WorkerError("zoo.artifact", "the model file has another version")
        series = Series.from_parts(header["series"], arrays) if "series" in header else None
        encoder = Encoder.from_json(header["encoder"])
        model = header["model"]
        if model == TIMESFM:
            learner = TimesFm()
        else:
            learner = LEARNERS[model].load(header["learner"], arrays, check)
        return cls(header, encoder, learner, series)


class Zoo:
    """The handler. Models stay in memory, and are read again from their files after a restart."""

    def __init__(self, job: Job):
        self.folder = job.run / FOLDER
        self.models: OrderedDict[str, Fitted] = OrderedDict()

    def __call__(self, request: dict, batches: list, job: Job) -> Iterator[Any]:
        if request.get("op") == "fit_tabular":
            fitted = Fitted.fit(request, read(batches), job)
            if resident_bytes() + LightGbm.child.resident() > job.memory_limit:
                raise WorkerError(
                    "zoo.out_of_memory", "the model needs more memory than allowed", "transient"
                )
            artifact, path = self._save(fitted.to_bytes())
            self._keep(artifact, fitted)
            yield {"type": "fitted", "artifact": artifact, "path": path}
        elif request.get("op") == "predict_tabular":
            yield self._get(request["artifact"], job).predict(read(batches))
        else:
            raise WorkerError("worker.unsupported", "this worker only fits and predicts tables")

    def _keep(self, artifact: str, fitted: Fitted) -> None:
        self.models[artifact] = fitted
        self.models.move_to_end(artifact)
        while len(self.models) > KEEP:
            self.models.popitem(last=False)

    def _save(self, content: bytes) -> tuple[str, str]:
        artifact = hash_parts(DOMAIN, [content])
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / f"{artifact}.zoo"
        # The file appears complete or not at all.
        part = file.with_suffix(f".{os.getpid()}.part")
        # The file can hold training rows, so only the owner may read it.
        with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        os.replace(part, file)
        return artifact, f"{FOLDER}/{file.name}"

    def _get(self, artifact: str, job: Job) -> Fitted:
        if artifact not in self.models:
            if not re.fullmatch("[0-9a-f]{64}", artifact):
                raise WorkerError("zoo.artifact", "this is not the name of a model")
            try:
                content = (self.folder / f"{artifact}.zoo").read_bytes()
            except OSError as error:
                raise WorkerError("zoo.artifact", "the model file is missing") from error
            if hash_parts(DOMAIN, [content]) != artifact:
                raise WorkerError("zoo.artifact", "the model file does not match its hash")
            self._keep(artifact, Fitted.from_bytes(content, job.check))
        self.models.move_to_end(artifact)
        return self.models[artifact]
