"""Feature columns, and how they become numbers. Everything here is fitted on the training rows."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .protocol import WorkerError

LABEL = "label"
# LightGBM's default bin count is 255; rarer levels share one code.
MAX_LEVELS = 254


@dataclass
class Table:
    """Numbers as `float64` with NaN for null, texts as `object` with `None`."""

    rows: int
    columns: dict[str, np.ndarray]
    # From the schema: which column is the time, which are the groups, and the positive class.
    time: str | None = None
    groups: tuple[str, ...] = ()
    positive: str | None = None

    def column(self, name: str) -> np.ndarray:
        if name not in self.columns:
            raise WorkerError("zoo.schema", "a feature of the model is missing")
        return self.columns[name]

    def take(self, rows: np.ndarray) -> Table:
        columns = {n: c[rows] for n, c in self.columns.items()}
        return Table(len(rows), columns, self.time, self.groups, self.positive)


def read(batches: list) -> Table:
    import pyarrow as pa
    import pyarrow.compute as pc

    if not batches:
        raise WorkerError("zoo.schema", "the request has no data")
    if any(b.schema != batches[0].schema for b in batches):
        raise WorkerError("zoo.schema", "the batches have different schemas")
    table = pa.Table.from_batches(batches)
    if len(set(table.column_names)) != table.num_columns:
        raise WorkerError("zoo.schema", "two columns have the same name")
    columns = {}
    for name, column in zip(table.column_names, table.columns, strict=True):
        kind = column.type
        if pa.types.is_string(kind) or pa.types.is_large_string(kind):
            columns[name] = np.array([*column.to_pylist(), None], dtype=object)[:-1]
        elif pa.types.is_boolean(kind) or pa.types.is_integer(kind) or pa.types.is_floating(kind):
            values = np.array(pc.cast(column, pa.float64()).to_numpy(), dtype=np.float64)
            values[~np.isfinite(values)] = np.nan
            columns[name] = values
        else:
            raise WorkerError("zoo.schema", "a column is neither a number nor text")
    about = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
    return Table(
        table.num_rows,
        columns,
        about.get("localrsi.time"),
        tuple(json.loads(about.get("localrsi.groups", "[]"))),
        about.get("localrsi.positive_class"),
    )


def text(value: object) -> str | None:
    """A group key or class name. `7.0` and `"7"` are the same key."""
    if value is None or value != value:
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class Encoder:
    """Numbers stay. A text becomes the rank of its level by frequency; one that the training rows
    do not have becomes a missing value."""

    def __init__(self, names: list[str], levels: dict[str, list[str]]):
        self.names, self.levels = names, levels

    @classmethod
    def fit(cls, table: Table, names: list[str]) -> Encoder:
        levels = {}
        for name in names:
            column = table.column(name)
            if column.dtype != object:
                continue
            counts: dict[str, int] = {}
            for value in column:
                if value is not None:
                    counts[value] = counts.get(value, 0) + 1
            ranked = sorted(counts, key=lambda v: (-counts[v], v))
            levels[name] = ranked[:MAX_LEVELS]
        return cls(names, levels)

    def categorical(self) -> list[int]:
        return [i for i, n in enumerate(self.names) if n in self.levels]

    def transform(self, table: Table) -> np.ndarray:
        out = np.empty((table.rows, len(self.names)))
        for i, name in enumerate(self.names):
            column = table.column(name)
            if (column.dtype == object) != (name in self.levels):
                raise WorkerError("zoo.schema", "a feature changed between number and text")
            if name in self.levels:
                codes = {level: float(c) for c, level in enumerate(self.levels[name])}
                column = np.array([codes.get(v, np.nan) for v in column], dtype=np.float64)
            out[:, i] = column
        return out

    def to_json(self) -> dict:
        return {"names": self.names, "levels": self.levels}

    @classmethod
    def from_json(cls, body: dict) -> Encoder:
        return cls(body["names"], body["levels"])
