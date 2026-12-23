"""Time series: a regular grid per group, and features that a forecast can really have.

A forecast for a time long after the last observation cannot use the value of the day before. So the
training rows are made the same way as the forecasts: pick an origin inside the training period,
use only values up to it, and predict what comes after.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .protocol import WorkerError
from .table import Table, text

DAY = 86_400_000.0
# Shares of the training period at which forecasts are simulated.
ORIGINS = (0.5, 0.6, 0.7, 0.8, 0.9)
NAMES = (
    "last_season",
    "season_mean",
    "recent_mean",
    "recent_spread",
    "steps_ahead",
    "hour",
    "weekday",
    "monthday",
    "month",
)
RECENT = 28
# Above this share of rows without a forecast of their own, a comparison of forecasts says little
# (`docs/sdlc/11b`, P2-M7). The core refuses it; the worker reports the share.
FALLBACK_LIMIT = Fraction(1, 5)


@dataclass(frozen=True)
class Clock:
    """Turns times into steps of a grid. Months have no fixed length, so they are counted."""

    start: float
    step: float
    months: int

    @classmethod
    def fit(cls, times: np.ndarray, groups: np.ndarray) -> Clock:
        gaps = []
        for group in np.unique(groups):
            gaps.append(np.diff(np.unique(times[groups == group])))
        gaps = np.concatenate(gaps)
        if not len(gaps):
            raise WorkerError("zoo.series", "every series has a single point in time")
        step = float(np.median(gaps))
        months = round(step / (DAY * 30.44))
        if months < 1 or abs(step / (DAY * 30.44) - months) > 0.1 * months:
            months = 0
        return cls(float(times.min()), step, months)

    def steps(self, times: np.ndarray) -> np.ndarray:
        if self.months:
            month = _dates(times).astype("datetime64[M]").astype(np.int64)
            first = _dates(np.array([self.start])).astype("datetime64[M]").astype(np.int64)
            return (month - first) // self.months
        return np.round((times - self.start) / self.step).astype(np.int64)

    def seasons(self) -> list[int]:
        """Season lengths that make sense for this step."""
        if self.months:
            return [12 // self.months] if self.months < 12 else []
        spans = (DAY, 7 * DAY, 365.25 * DAY)
        return [n for n in (round(span / self.step) for span in spans) if 2 <= n <= 1000]


def _dates(times: np.ndarray) -> np.ndarray:
    return times.astype(np.int64).astype("datetime64[ms]")


def calendar(times: np.ndarray) -> list[np.ndarray]:
    dates = _dates(times)
    day, month = dates.astype("datetime64[D]"), dates.astype("datetime64[M]")
    return [
        (dates - day).astype(np.int64) / 3_600_000,
        (day.astype(np.int64) + 3) % 7,
        (day - month.astype("datetime64[D]")).astype(np.int64) + 1,
        month.astype(np.int64) % 12 + 1,
    ]


class Series:
    """The history: one row per group and one column per step, NaN where nothing is known.

    The last row is the mean over all groups. It answers for a group that is not in the history,
    and `features` reports every row for which it, or the overall mean, answered.
    """

    def __init__(self, clock: Clock, keys: list[str], values: np.ndarray, season: int):
        self.clock, self.keys, self.values, self.season = clock, keys, values, season
        self.index = {key: i for i, key in enumerate(keys)}

    @classmethod
    def fit(cls, table: Table, target: np.ndarray) -> Series:
        times = cls._times(table)
        names = _keys(table)
        keys = sorted(set(names))
        index = {key: i for i, key in enumerate(keys)}
        rows = np.array([index[n] for n in names])
        clock = Clock.fit(times, rows)
        steps = clock.steps(times)
        width = int(steps.max()) + 1
        if width * (len(keys) + 1) > 50_000_000:
            raise WorkerError("zoo.series", "the series have too many steps")
        total, count = np.zeros((len(keys), width)), np.zeros((len(keys), width))
        np.add.at(total, (rows, steps), target)
        np.add.at(count, (rows, steps), 1)
        known = np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
        out = cls(clock, keys, np.vstack([known, _quiet(np.nanmean, known, axis=0)]), 1)
        errors = {n: out._seasonal_error(n) for n in (1, *clock.seasons()) if n * 2 <= width}
        out.season = min(errors, key=lambda n: (errors[n], n), default=1)
        return out

    @staticmethod
    def _times(table: Table) -> np.ndarray:
        if table.time is None:
            raise WorkerError("zoo.schema", "the schema does not name the time column")
        times = table.column(table.time)
        if times.dtype == object or np.isnan(times).any():
            raise WorkerError("zoo.schema", "the time column has rows without a time")
        return times

    def _seasonal_error(self, season: int) -> float:
        known = self.values[:-1]
        gaps = np.abs(known[:, season:] - known[:, :-season])
        return float(np.nanmean(gaps)) if np.isfinite(gaps).any() else np.inf

    def place(self, table: Table) -> tuple[np.ndarray, np.ndarray]:
        """Row of the history and step of every row of `table`."""
        rows = np.array([self.index.get(k, len(self.keys)) for k in _keys(table)], dtype=np.int64)
        return rows, self.clock.steps(self._times(table))

    def unseen(self, rows: np.ndarray) -> np.ndarray:
        """Which rows from `place` have a group that is not in the history."""
        return rows == len(self.keys)

    def features(self, table: Table, origin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Features from values before the step `origin`, the seasonal forecast itself, and which
        rows fell back: their forecast is not from their own group, but from the mean over all
        groups (a group not in the history) or over everything (a group with no value in the
        windows read here)."""
        rows, steps = self.place(table)
        history = self.values[:, :origin]
        season = self.season
        # The value at the same place in the last seasons before the origin.
        back = np.maximum(steps - origin, 0) // season + 1
        seasons = np.stack([_at(history, rows, steps - (back + i) * season) for i in range(4)])
        recent = history[:, -max(RECENT, season) :]
        level, spread = _quiet(np.nanmean, recent), _quiet(np.nanstd, recent)
        empty = ~np.isfinite(level)
        overall = np.nanmean(history) if np.isfinite(history).any() else 0.0
        level = np.where(empty, overall, level)
        mean = _quiet(np.nanmean, seasons, axis=0)
        own = np.isfinite(mean)
        base = np.where(own, mean, level[rows])
        fallback = self.unseen(rows) | (~own & empty[rows])
        columns = [seasons[0], mean, level[rows], spread[rows], steps - origin]
        columns += calendar(self._times(table))
        return np.column_stack(columns).astype(np.float64), base, fallback

    def simulate(self, table: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row numbers, features and seasonal forecasts for several origins in the past."""
        _, steps = self.place(table)
        rows, features, bases = [], [], []
        for share in ORIGINS:
            origin = int(share * self.values.shape[1])
            later = np.flatnonzero(steps >= origin)
            if origin < 2 or not len(later):
                continue
            made, base, _ = self.features(table.take(later), origin)
            rows.append(later)
            features.append(made)
            bases.append(base)
        if not rows:
            raise WorkerError("zoo.series", "the series are too short")
        return np.concatenate(rows), np.vstack(features), np.concatenate(bases)

    def to_parts(self) -> tuple[dict, dict[str, np.ndarray]]:
        clock = [self.clock.start, self.clock.step, self.clock.months]
        return {"clock": clock, "keys": self.keys, "season": self.season}, {"series": self.values}

    @classmethod
    def from_parts(cls, header: dict, arrays: dict[str, np.ndarray]) -> Series:
        return cls(Clock(*header["clock"]), header["keys"], arrays["series"], header["season"])


def fallback_metadata(fallback: np.ndarray) -> dict[str, str]:
    """Schema metadata of a forecast's predictions, for the core to refuse a comparison (P2-M7).

    The values describe the whole response, not each batch: the count of rows that fell back, its
    exact share of the rows (0 for no rows), and whether that share is above `FALLBACK_LIMIT`."""
    rows, fell = len(fallback), int(np.count_nonzero(fallback))
    # Compared as a fraction: 0.2 has no exact binary form.
    share = Fraction(fell, rows) if rows else Fraction(0)
    return {
        "localrsi.fallback_rows": str(fell),
        "localrsi.fallback_fraction": repr(float(share)),
        "localrsi.fallback_above_limit": str(share > FALLBACK_LIMIT).lower(),
    }


def _keys(table: Table) -> list[str]:
    columns = [table.column(g) for g in table.groups]
    return ["\x1f".join(text(c[r]) or "" for c in columns) for r in range(table.rows)]


def _quiet(of, values: np.ndarray, axis: int = 1) -> np.ndarray:
    """`of` over the known values; NaN, without a warning, where there are none."""
    known = np.isfinite(values).any(axis=axis)
    filled = np.where(np.expand_dims(known, axis), values, 0.0)
    return np.where(known, of(filled, axis=axis), np.nan)


def _at(history: np.ndarray, rows: np.ndarray, steps: np.ndarray) -> np.ndarray:
    inside = (steps >= 0) & (steps < history.shape[1])
    out = np.full(len(rows), np.nan)
    out[inside] = history[rows[inside], steps[inside]]
    return out
