"""The learners. Each turns a matrix into numbers or class probabilities, and itself into parts that
`container.py` stores."""

from __future__ import annotations

import atexit
import functools
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .booster import Child
from .protocol import WorkerError

# The benchmark's settings (`docs/sdlc/06`, Track 3A).
TREES, RATE, LEAVES, LEAF_ROWS = 400, 0.03, 31, 50
THREADS = min(4, os.cpu_count() or 1)
# Limits of TabPFN v2.
TABPFN_ROWS, TABPFN_FEATURES, TABPFN_CLASSES = 10_000, 500, 10
TABPFN_CHUNK = 2_000

Parts = tuple[dict, dict[str, np.ndarray]]


class Learner(Protocol):
    def predict(self, x: np.ndarray) -> np.ndarray:
        """One number per row, or one probability per row and class."""

    def parts(self) -> Parts: ...


def missing(name: str) -> WorkerError:
    return WorkerError("zoo.missing_library", f"{name} is not installed")


def inside(folder: Path, name: str) -> Path:
    """`folder / name`, if `name` is relative, has no `..` and, links followed, stays in `folder`.

    A model name must not reach a file outside the models directory (`docs/sdlc/11b`, P2-L11)."""
    path = Path(name)
    root = folder.resolve()
    if not name or "\x00" in name or path.is_absolute() or ".." in path.parts:
        raise WorkerError("zoo.model_path", "a model name must stay inside the models directory")
    out = (root / path).resolve()
    if out == root or not out.is_relative_to(root):
        raise WorkerError("zoo.model_path", "a model name must stay inside the models directory")
    return out


@dataclass(frozen=True)
class Weights:
    """One file of weights at a fixed revision, with the SHA-256 that Hugging Face lists for it.

    A download names the revision, never a branch, and the file is checked before it is loaded:
    a `.ckpt` is a pickle. What is loaded is a private copy of the bytes that were checked."""

    repository: str
    revision: str
    file: str
    sha256: str


# The two checkpoints that TabPFN's `create_default_for_version(ModelVersion.V2)` loads.
TABPFN_V2 = {
    "classifier": Weights(
        "Prior-Labs/TabPFN-v2-clf",
        "275f19d2add9c2c0de38f9ebaded3856599fa2e7",
        "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
        "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
    ),
    "regressor": Weights(
        "Prior-Labs/TabPFN-v2-reg",
        "02a44705ff7790b50cded404bc59adb94da456a1",
        "tabpfn-v2-regressor.ckpt",
        "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736",
    ),
}


def fetch(weights: Weights, folder: Path) -> Path:
    """The file in `folder`, downloaded at the pinned revision if it is missing, and checked.
    Returns a private copy of the checked bytes, which is what the model loads."""
    path = inside(folder, weights.file)
    if not path.is_file():
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise missing("huggingface_hub") from error
        try:
            got = hf_hub_download(
                weights.repository,
                weights.file,
                revision=weights.revision,
                local_dir=path.parent,
            )
        except Exception as error:
            raise WorkerError("zoo.download", "the weights could not be fetched") from error
        if Path(got).resolve() != path:
            raise WorkerError("zoo.download", "the weights were saved in another place")
    # `11d`, High: checked on every call, by content. A cache by path, size and change time
    # reused the check after a rewrite that kept both (`os.utime` sets the time back). One read,
    # held in memory (a checkpoint has tens of MB): the bytes checked are the bytes handed on.
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != weights.sha256:
        raise WorkerError("zoo.weights", "the weights on disk are not the pinned ones")
    return _private_copy(content, weights)


@functools.cache
def _private_folder() -> Path:
    """Only this process writes here (mode 0700). Removed when the process ends."""
    folder = Path(tempfile.mkdtemp(prefix="localrsi-zoo-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def _private_copy(content: bytes, weights: Weights) -> Path:
    """`content`, checked against `weights.sha256`, in a read-only file of this process.

    `11d`, High: the shared cache file could be replaced between the check and the load, and
    TabPFN keeps a loaded checkpoint by path, size and change time. This path holds only bytes
    with this digest, under the file name that TabPFN reads the version from."""
    out = _private_folder() / weights.sha256 / Path(weights.file).name
    if out.is_file():
        if out.read_bytes() != content:
            raise WorkerError("zoo.weights", "the checked copy of the weights has changed")
        return out
    out.parent.mkdir(mode=0o700, exist_ok=True)
    draft = out.with_name(f".{out.name}.tmp")
    draft.unlink(missing_ok=True)
    draft.write_bytes(content)
    draft.chmod(0o400)
    os.replace(draft, out)
    return out


class LightGbm:
    """Runs in the process of `booster.py`."""

    child = Child()

    def __init__(self, text: str, classes: int, check) -> None:
        self.text, self.classes, self.check = text, classes, check

    @classmethod
    def fit(cls, x, y, classes: int, categorical: list[int], seed: int, check) -> LightGbm:
        """`classes` is 0 for a number, whose median is estimated: both metrics for numbers are
        absolute errors."""
        goal = {0: "regression_l1", 2: "binary"}.get(classes, "multiclass")
        settings = {
            "objective": goal,
            "learning_rate": RATE,
            "num_leaves": LEAVES,
            # The benchmark's 50 rows would leave a small dataset without a single split.
            "min_data_in_leaf": int(np.clip(len(y) // 40, 5, LEAF_ROWS)),
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": THREADS,
            "seed": seed % 2**31,
            "verbosity": -1,
        }
        if goal == "multiclass":
            settings["num_class"] = classes
        request = {"op": "fit", "settings": settings, "trees": TREES, "categorical": categorical}
        reply, _ = cls.child.call(request, {"x": x, "y": y}, check)
        return cls(reply["text"], classes, check)

    def predict(self, x: np.ndarray) -> np.ndarray:
        request = {"op": "predict", "text": self.text, "threads": THREADS}
        _, arrays = self.child.call(request, {"x": x}, self.check)
        out = arrays["out"]
        return np.column_stack([1 - out, out]) if self.classes == 2 else out

    def parts(self) -> Parts:
        return {"classes": self.classes, "text": self.text}, {}

    @classmethod
    def load(cls, header: dict, arrays: dict, check) -> LightGbm:
        return cls(header["text"], header["classes"], check)


class TabPfn:
    """TabPFN with the v2 weights (D-10): Apache-2.0 with an attribution clause. Later weights are
    non-commercial, so this worker has no way to choose them.

    The model is its training rows, and so is its file.
    """

    def __init__(self, x, y, classes: int, categorical: list[int], seed: int, check) -> None:
        # No login window, and no usage reports from older versions.
        os.environ.setdefault("TABPFN_NO_BROWSER", "1")
        os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
            from tabpfn.constants import ModelVersion
            from tabpfn.model_loading import get_cache_dir
        except ImportError as error:
            raise missing("tabpfn") from error
        self.x, self.y = x.astype(np.float32), y
        self.header = {"classes": classes, "categorical": categorical, "seed": seed}
        self.check = check
        kind = TabPFNClassifier if classes else TabPFNRegressor
        # TabPFN itself would download from `main`, or else from a mirror. An existing file at
        # `model_path` is loaded and nothing is fetched.
        weights = fetch(TABPFN_V2["classifier" if classes else "regressor"], get_cache_dir())
        self.model = kind.create_default_for_version(
            ModelVersion.V2,
            model_path=str(weights),
            random_state=seed % 2**31,
            categorical_features_indices=categorical or None,
        )
        check()
        self.model.fit(self.x, y.astype(np.int64) if classes else y)

    @classmethod
    def fit(cls, x, y, classes: int, categorical: list[int], seed: int, check) -> TabPfn:
        if len(y) > TABPFN_ROWS or x.shape[1] > TABPFN_FEATURES or classes > TABPFN_CLASSES:
            raise WorkerError("zoo.unsupported", "the data is above the limits of TabPFN v2")
        return cls(x, y, classes, categorical, seed, check)

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = []
        for at in range(0, len(x), TABPFN_CHUNK):
            self.check()
            part = x[at : at + TABPFN_CHUNK].astype(np.float32)
            if self.header["classes"]:
                out.append(self.model.predict_proba(part))
            else:
                out.append(self.model.predict(part, output_type="median"))
        return np.concatenate(out).astype(np.float64)

    def parts(self) -> Parts:
        return self.header, {"x": self.x, "y": self.y}

    @classmethod
    def load(cls, header: dict, arrays: dict, check) -> TabPfn:
        body = (header["classes"], header["categorical"], header["seed"])
        return cls(arrays["x"].copy(), arrays["y"].copy(), *body, check)


class Ridge:
    """Least squares with a penalty chosen by exact leave-one-out error. Classes are fitted as 0 and
    1. A baseline, in NumPy."""

    PENALTIES = 10.0 ** np.arange(-3, 6)

    def __init__(self, header: dict, arrays: dict[str, np.ndarray]) -> None:
        self.header, self.arrays = header, arrays

    @classmethod
    def fit(cls, x, y, classes: int, categorical: list[int], seed: int, check) -> Ridge:
        widths = [int(np.nanmax(x[:, i], initial=-1)) + 1 for i in categorical]
        numeric = [i for i in range(x.shape[1]) if i not in categorical]
        known = np.isfinite(x[:, numeric])
        middle = np.where(known, x[:, numeric], 0).sum(0) / np.maximum(known.sum(0), 1)
        out = cls(
            {"classes": classes, "categorical": categorical, "widths": widths},
            {"middle": middle},
        )
        z = out._design(x)
        out.arrays["center"] = z.mean(0)
        spread = z.std(0)
        out.arrays["spread"] = np.where(spread > 1e-12, spread, 1.0)
        z = (z - out.arrays["center"]) / out.arrays["spread"]
        t = np.eye(classes)[y.astype(np.int64)] if classes else y[:, None]
        offset = t.mean(0)
        check()
        u, s, v = np.linalg.svd(z, full_matrices=False)
        projected, best = u.T @ (t - offset), None
        for penalty in cls.PENALTIES * len(y) / 1000:
            shrink = s**2 / (s**2 + penalty)
            leverage = np.minimum((u**2) @ shrink + 1 / len(y), 1 - 1e-9)
            rest = t - offset - u @ (shrink[:, None] * projected)
            error = float(np.mean((rest / (1 - leverage)[:, None]) ** 2))
            if best is None or error < best[0]:
                best = (error, v.T @ ((s / (s**2 + penalty))[:, None] * projected))
        out.arrays |= {"weights": best[1], "offset": offset}
        return out

    def _design(self, x: np.ndarray) -> np.ndarray:
        """Numbers, a flag for each missing one, and one column per level."""
        categorical = self.header["categorical"]
        numbers = np.delete(x, categorical, axis=1)
        lost = ~np.isfinite(numbers)
        columns = [np.where(lost, self.arrays["middle"], numbers), lost.astype(np.float64)]
        for i, width in zip(categorical, self.header["widths"], strict=True):
            columns.append((x[:, i, None] == np.arange(width)).astype(np.float64))
        return np.hstack(columns)

    def predict(self, x: np.ndarray) -> np.ndarray:
        a = self.arrays
        out = ((self._design(x) - a["center"]) / a["spread"]) @ a["weights"] + a["offset"]
        if not self.header["classes"]:
            return out[:, 0]
        out = np.clip(out, 1e-6, 1.0)
        return out / out.sum(1, keepdims=True)

    def parts(self) -> Parts:
        return self.header, self.arrays

    @classmethod
    def load(cls, header: dict, arrays: dict, check) -> Ridge:
        return cls(header, arrays)


class Naive:
    """The class shares, or the median. In a forecast, where the target is the distance from the
    seasonal forecast, it is that forecast."""

    def __init__(self, answer: np.ndarray, classes: int) -> None:
        self.answer, self.classes = answer, classes

    @classmethod
    def fit(cls, x, y, classes: int, categorical: list[int], seed: int, check) -> Naive:
        if classes:
            return cls(np.bincount(y.astype(np.int64), minlength=classes) / len(y), classes)
        return cls(np.array([np.median(y)]), 0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.tile(self.answer, (len(x), 1)) if self.classes else np.full(len(x), self.answer)

    def parts(self) -> Parts:
        return {"classes": self.classes}, {"answer": self.answer}

    @classmethod
    def load(cls, header: dict, arrays: dict, check) -> Naive:
        return cls(arrays["answer"], header["classes"])


class TimesFm:
    """TimesFM 2.5, whose weights are Apache-2.0. Version 3 is non-commercial. It needs no training:
    it reads the history and continues it."""

    REPOSITORY = "google/timesfm-2.5-200m-pytorch"
    REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
    CONTEXT, HORIZON = 1024, 1024

    def __init__(self) -> None:
        try:
            import timesfm

            kind = timesfm.TimesFM_2p5_200M_torch
        except (ImportError, AttributeError) as error:
            raise missing("timesfm") from error
        self.model = kind.from_pretrained(self.REPOSITORY, revision=self.REVISION)
        self.config = timesfm.ForecastConfig

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """`history`: series by step, NaN where unknown. Returns the medians that follow."""
        if horizon > self.HORIZON:
            raise WorkerError("zoo.unsupported", "TimesFM forecasts at most 1,024 steps")
        # The compiled lengths are multiples of the patches: 32 steps in, 128 out.
        settings = self.config(
            max_context=self.CONTEXT,
            max_horizon=-(-horizon // 128) * 128,
            normalize_inputs=True,
            per_core_batch_size=min(32, len(history)),
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
        self.model.compile(settings)
        series = [_filled(h)[-self.CONTEXT :] for h in history]
        points, _ = self.model.forecast(horizon=horizon, inputs=series)
        return np.asarray(points, dtype=np.float64)[:, :horizon]


def _filled(values: np.ndarray) -> np.ndarray:
    """Gaps are bridged by straight lines. What comes before the first value is dropped."""
    known = np.flatnonzero(np.isfinite(values))
    if not len(known):
        return np.zeros(1, dtype=np.float32)
    steps = np.arange(known[0], len(values))
    return np.interp(steps, known, values[known]).astype(np.float32)


LEARNERS: dict[str, type] = {
    "light_gbm": LightGbm,
    "tab_pfn_v2": TabPfn,
    "ridge": Ridge,
    "naive": Naive,
}
