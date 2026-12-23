"""Candidate genome for `pretrain-research`: schema, validation, descriptor, novelty (09, Part B).

A genome is a declarative recipe. It names an architecture, an optimizer, a learning-rate schedule
and curriculum weights. It contains no code and no seed. The runner, not the genome, decides how
long a candidate trains and how it is evaluated.

Three keys follow `08` section 4.3:

| Key | Built from | Finds |
| :--- | :--- | :--- |
| exact, 256 bits | effective canonical genome | the same recipe, also with inactive fields changed |
| coarse, 32 bits | integer, boolean and enum fields, curriculum domains | the same structure |
| sketch, 64 bits | SimHash over continuous fields on fixed grids | the same structure with nearly equal numbers |
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from . import SCHEMA_VERSION
from ._util import canonical_json, hash_parts

VOCAB_BYTES = 256  # output distribution: every byte value
BOS = 256  # input-only start token, so the first byte of a window has a context
INPUT_VOCAB = 257
ACTIVATIONS = ("gelu", "relu", "relu2", "silu", "swiglu")
OPTIMIZERS = ("adamw", "muon")
SCHEDULES = ("cosine", "wsd", "linear", "constant")
MAX_DOMAINS = 32


@dataclass(frozen=True)
class Field:
    kind: str  # int | float | bool | enum | weights
    default: Any
    lo: float | None = None
    hi: float | None = None
    values: tuple[str, ...] = ()
    log: bool = False
    grid: float | None = None  # sketch grid; log fields use half-octaves


# Exact copy of the table in 09 and `templates/pretrain-research.yaml`; a test compares them.
FIELDS: dict[str, Field] = {
    "arch.n_layer": Field("int", 4, 1, 48),
    "arch.d_model": Field("int", 128, 16, 4096),
    "arch.n_head": Field("int", 4, 1, 64),
    "arch.n_kv_head": Field("int", 4, 1, 64),
    "arch.qk_norm": Field("bool", True),
    "arch.rope_theta": Field("float", 10000.0, 100.0, 1e7, log=True),
    "arch.mlp_ratio": Field("float", 4.0, 1.0, 8.0, grid=0.25),
    "arch.activation": Field("enum", "gelu", values=ACTIVATIONS),
    "arch.weight_tying": Field("bool", True),
    "arch.seq_len": Field("int", 64, 16, 8192),
    "optim.name": Field("enum", "adamw", values=OPTIMIZERS),
    "optim.lr": Field("float", 3e-3, 1e-5, 1e-1, log=True),
    "optim.beta1": Field("float", 0.9, 0.5, 0.999, grid=0.01),
    "optim.beta2": Field("float", 0.95, 0.8, 0.9999, grid=0.005),
    "optim.eps": Field("float", 1e-8, 1e-10, 1e-6, log=True),
    "optim.weight_decay": Field("float", 0.1, 0.0, 0.5, grid=0.05),
    "optim.grad_clip": Field("float", 1.0, 0.0, 10.0, grid=0.25),
    "optim.muon_momentum": Field("float", 0.95, 0.5, 0.99, grid=0.01),
    "optim.muon_ns_steps": Field("int", 5, 1, 10),
    "schedule.name": Field("enum", "cosine", values=SCHEDULES),
    "schedule.warmup_frac": Field("float", 0.05, 0.0, 0.5, grid=0.025),
    "schedule.wsd_decay_frac": Field("float", 0.2, 0.0, 0.9, grid=0.05),
    "schedule.min_lr_ratio": Field("float", 0.1, 0.0, 1.0, grid=0.05),
    "data.batch_size": Field("int", 16, 1, 1024),
    "data.curriculum": Field("weights", {"default": 1.0}, 0.0, None, grid=0.05),
}

SECTIONS = ("arch", "optim", "schedule", "data")


@dataclass(frozen=True)
class GenomeIssue:
    path: str
    code: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path, "code": self.code, "message": self.message}


class GenomeError(ValueError):
    """Raised with every issue at once, so a Proposer can fix them in one turn."""

    def __init__(self, issues: list[GenomeIssue]) -> None:
        self.issues = issues
        super().__init__("; ".join(f"{i.path}: {i.code}" for i in issues))


def _check_field(path: str, spec: Field, value: Any, issues: list[GenomeIssue]) -> Any:
    def bad(code: str, message: str) -> None:
        issues.append(GenomeIssue(path, code, message))

    if spec.kind == "bool":
        if not isinstance(value, bool):
            return bad("type", "expected a boolean")
        return value
    if spec.kind == "enum":
        if not isinstance(value, str) or value not in spec.values:
            return bad("enum", f"expected one of {list(spec.values)}")
        return value
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return bad("type", "expected an integer")
        if not spec.lo <= value <= spec.hi:  # type: ignore[operator]
            return bad("range", f"expected {spec.lo:g} to {spec.hi:g}")
        return value
    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return bad("type", "expected a number")
        value = float(value)
        if not math.isfinite(value):
            return bad("non_finite", "NaN and infinity are refused")
        if not spec.lo <= value <= spec.hi:  # type: ignore[operator]
            return bad("range", f"expected {spec.lo:g} to {spec.hi:g}")
        return value
    if spec.kind == "weights":
        if not isinstance(value, dict) or not 1 <= len(value) <= MAX_DOMAINS:
            return bad("type", f"expected a map of 1 to {MAX_DOMAINS} domains to weights")
        out: dict[str, float] = {}
        for name, weight in value.items():
            if not isinstance(name, str) or not name or len(name) > 64:
                bad("domain", "domain names are 1 to 64 characters")
                continue
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                bad("type", f"weight of {name!r} is not a number")
                continue
            if not math.isfinite(weight) or weight < 0:
                bad("range", f"weight of {name!r} must be finite and >= 0")
                continue
            out[name] = float(weight)
        if not out:
            return None
        # Not a float sum: two finite weights of 1e308 overflow it (finding 11d, Medium). The shares
        # below are exact rationals, so any positive weight is enough.
        if not any(w > 0 for w in out.values()):
            return bad("sum", "curriculum weights must not all be zero")
        return normalize_weights(out)
    raise AssertionError(f"unknown field kind {spec.kind}")  # pragma: no cover


WEIGHT_UNITS = 1_000_000


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Exactly `WEIGHT_UNITS` integer units by largest remainder, returned as `units / 10^6`.

    Shares are computed in exact rational arithmetic, each domain gets the floor of its share, and
    the units left over go to the largest remainders (ties by name). Re-normalizing the output gives
    the same units, because every share is then within 1e-9 of an integer: validation is idempotent
    and the fingerprint of a canonical genome never moves (finding 11c, Medium)."""
    exact = {k: Fraction(v) for k, v in weights.items()}
    total = sum(exact.values(), Fraction(0))
    units: dict[str, int] = {}
    remainders: list[tuple[Fraction, str]] = []
    for name in sorted(exact):
        share = exact[name] * WEIGHT_UNITS / total
        units[name] = share.numerator // share.denominator
        remainders.append((share - units[name], name))
    left = WEIGHT_UNITS - sum(units.values())
    for _, name in sorted(remainders, key=lambda r: (-r[0], r[1]))[:left]:
        units[name] += 1
    return {name: units[name] / WEIGHT_UNITS for name in sorted(units)}


def validate(raw: Any) -> dict[str, Any]:
    """Returns the canonical nested genome, or raises `GenomeError` with every issue."""
    issues: list[GenomeIssue] = []
    if not isinstance(raw, dict):
        raise GenomeError([GenomeIssue("$", "type", "a genome is a JSON object")])
    version = raw.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        issues.append(GenomeIssue("schema_version", "version", f"expected {SCHEMA_VERSION}"))
    for key in raw:
        if key not in (*SECTIONS, "schema_version"):
            issues.append(GenomeIssue(key, "unknown", "unknown top-level key"))
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    for section in SECTIONS:
        given = raw.get(section, {})
        if not isinstance(given, dict):
            issues.append(GenomeIssue(section, "type", "expected an object"))
            given = {}
        known = {path.split(".", 1)[1] for path in FIELDS if path.startswith(section + ".")}
        for key in given:
            if key not in known:
                issues.append(GenomeIssue(f"{section}.{key}", "unknown", "unknown field"))
        out[section] = {}
        for name in sorted(known):
            path = f"{section}.{name}"
            spec = FIELDS[path]
            value = given.get(name, spec.default)
            checked = _check_field(path, spec, value, issues)
            if checked is not None:
                out[section][name] = checked
    if not issues:
        _cross_field(out, issues)
    if issues:
        raise GenomeError(issues)
    return out


def _cross_field(g: dict[str, Any], issues: list[GenomeIssue]) -> None:
    a, s = g["arch"], g["schedule"]
    if a["n_head"] % a["n_kv_head"]:
        issues.append(GenomeIssue("arch.n_kv_head", "gqa", "n_head must be a multiple of n_kv_head"))
    if a["d_model"] % a["n_head"]:
        issues.append(GenomeIssue("arch.d_model", "heads", "d_model must be a multiple of n_head"))
    elif (a["d_model"] // a["n_head"]) % 2:
        issues.append(GenomeIssue("arch.d_model", "rope", "head dimension must be even for RoPE"))
    if s["warmup_frac"] + s["wsd_decay_frac"] > 1.0 and s["name"] == "wsd":
        issues.append(GenomeIssue("schedule.wsd_decay_frac", "schedule", "warmup + decay exceed the run"))


def effective(g: dict[str, Any]) -> dict[str, Any]:
    """The canonical genome without fields that cannot change training.

    `muon_*` only matter for Muon, `wsd_decay_frac` only for WSD and `min_lr_ratio` not for a
    constant schedule. Two recipes that differ only there are the same experiment.
    """
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in g.items()}
    if out["optim"]["name"] != "muon":
        out["optim"].pop("muon_momentum", None)
        out["optim"].pop("muon_ns_steps", None)
    if out["schedule"]["name"] != "wsd":
        out["schedule"].pop("wsd_decay_frac", None)
    if out["schedule"]["name"] == "constant":
        out["schedule"].pop("min_lr_ratio", None)
    return out


# ---- sizes and descriptor -------------------------------------------------------------------


def mlp_hidden(g: dict[str, Any]) -> int:
    a = g["arch"]
    ratio = a["mlp_ratio"] * (2.0 / 3.0 if a["activation"] == "swiglu" else 1.0)
    return max(1, int(round(ratio * a["d_model"])))


def param_counts(g: dict[str, Any]) -> dict[str, int]:
    """Exact parameter counts of the reference architecture. The NumPy backend uses these shapes."""
    a = g["arch"]
    d, layers = a["d_model"], a["n_layer"]
    head_dim = d // a["n_head"]
    kv = a["n_kv_head"] * head_dim
    attention = d * d + 2 * d * kv + d * d + (2 * head_dim if a["qk_norm"] else 0)
    hidden = mlp_hidden(g)
    mlp = (3 if a["activation"] == "swiglu" else 2) * d * hidden
    per_layer = attention + mlp + 2 * d  # two RMSNorm gains
    non_embedding = layers * per_layer + d  # final norm
    embedding = INPUT_VOCAB * d + (0 if a["weight_tying"] else VOCAB_BYTES * d)
    return {
        "non_embedding": non_embedding,
        "embedding": embedding,
        "total": non_embedding + embedding,
    }


def flops_per_token(g: dict[str, Any]) -> int:
    """6N for weights (forward and backward) plus 12·L·T·d for attention scores and values."""
    a = g["arch"]
    return 6 * param_counts(g)["total"] + 12 * a["n_layer"] * a["seq_len"] * a["d_model"]


def attention_kind(g: dict[str, Any]) -> str:
    heads, kv = g["arch"]["n_head"], g["arch"]["n_kv_head"]
    if kv == heads:
        return "mha"
    return "mqa" if kv == 1 else "gqa"


@dataclass(frozen=True)
class Descriptor:
    param_bucket: int
    arch_family: str
    optim_family: str
    throughput_bucket: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "param_bucket": self.param_bucket,
            "arch_family": self.arch_family,
            "optim_family": self.optim_family,
            "throughput_bucket": self.throughput_bucket,
        }


def descriptor(g: dict[str, Any]) -> Descriptor:
    """MAP-Elites cell: all four axes are known before training starts."""
    a = g["arch"]
    family = f"{attention_kind(g)}.{a['activation']}" + (".qkn" if a["qk_norm"] else "")
    params = param_counts(g)["non_embedding"]
    return Descriptor(
        param_bucket=min(40, max(0, int(math.log2(max(1, params))))),
        arch_family=family,
        optim_family=f"{g['optim']['name']}.{g['schedule']['name']}",
        throughput_bucket=min(63, max(0, int(math.log2(max(1, flops_per_token(g)))))),
    )


# ---- fingerprints ---------------------------------------------------------------------------


def _quantize(path: str, value: Any) -> Any:
    spec = FIELDS[path]
    if spec.kind == "float":
        if spec.log:
            return int(round(2.0 * math.log2(value)))  # half-octave
        return int(round(value / spec.grid))  # type: ignore[operator]
    if spec.kind == "weights":
        return {k: int(round(v / spec.grid)) for k, v in value.items()}  # type: ignore[operator]
    return value


def _flatten(g: dict[str, Any]) -> list[tuple[str, Any]]:
    return [
        (f"{section}.{name}", value) for section in SECTIONS for name, value in sorted(g[section].items())
    ]


@dataclass(frozen=True)
class Fingerprint:
    exact: str  # 64 hex characters
    coarse: int  # 32 bits
    sketch: int  # 64 bits

    def as_dict(self) -> dict[str, Any]:
        return {"exact": self.exact, "coarse": self.coarse, "sketch": f"{self.sketch:016x}"}


@functools.lru_cache(maxsize=65536)
def _token_bits(token: str) -> str:
    """64 bits of a sketch token, least significant first. Quantized tokens repeat, so cached."""
    h = int.from_bytes(hash_parts("localrsi.pretrain.sketch.v1", [token.encode()])[:8], "little")
    return format(h, "064b")[::-1]


def fingerprint(g: dict[str, Any]) -> Fingerprint:
    eff = effective(g)
    exact = hash_parts("localrsi.pretrain.genome.v1", [canonical_json(eff)]).hex()
    structure: list[Any] = []
    tokens: list[str] = []
    for path, value in _flatten(eff):
        kind = FIELDS[path].kind
        if kind in ("int", "bool", "enum"):
            structure.append([path, value])
        elif kind == "weights":
            structure.append([path, sorted(value)])
            tokens += [f"{path}.{k}={q}" for k, q in sorted(_quantize(path, value).items())]
        else:
            tokens.append(f"{path}={_quantize(path, value)}")
    coarse_digest = hash_parts("localrsi.pretrain.coarse.v1", [canonical_json(structure)])
    # SimHash: bit i is set when more tokens have it set than clear.
    rows = [_token_bits(token) for token in tokens]
    half = len(rows) / 2
    sketch = 0
    for bit, column in enumerate(zip(*rows, strict=True)):
        if column.count("1") > half:
            sketch |= 1 << bit
    return Fingerprint(exact, int.from_bytes(coarse_digest[:4], "little"), sketch)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# ---- novelty gate ---------------------------------------------------------------------------

NEAR_HAMMING = 3
SCAN_CAP = 256


@dataclass
class _Entry:
    exact: str
    sketch: int
    owner: int
    result: Any = None


@dataclass(frozen=True)
class Decision:
    verdict: str  # "duplicate" | "near" | "new"
    match: str | None = None  # exact key of the matched entry
    owner: int | None = None
    distance: int | None = None
    result: Any = None


@dataclass
class NoveltyIndex:
    """In-memory gate over closed-epoch entries (CP-48). The Rust core keeps the durable index."""

    near_hamming: int = NEAR_HAMMING
    scan_cap: int = SCAN_CAP
    _exact: dict[str, _Entry] = field(default_factory=dict)
    _coarse: dict[int, list[_Entry]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self._exact)

    def decide(self, fp: Fingerprint, agent: int, parents: tuple[int, ...] = (), rung: int = 0) -> Decision:
        hit = self._exact.get(fp.exact)
        if hit is not None:
            return Decision("duplicate", hit.exact, hit.owner, 0, hit.result)
        for entry in self._coarse.get(fp.coarse, [])[: self.scan_cap]:
            distance = hamming(fp.sketch, entry.sketch)
            if distance <= self.near_hamming:
                lineage = entry.owner == agent or entry.owner in parents
                if lineage and rung >= 1:
                    continue  # refining one's own line is allowed after rung 0 (08 §4.3)
                return Decision("near", entry.exact, entry.owner, distance)
        return Decision("new")

    def register(self, fp: Fingerprint, owner: int, result: Any = None) -> None:
        if fp.exact in self._exact:
            return
        entry = _Entry(fp.exact, fp.sketch, owner, result)
        self._exact[fp.exact] = entry
        self._coarse.setdefault(fp.coarse, []).append(entry)


def summary(g: dict[str, Any]) -> dict[str, Any]:
    """What a receipt or a Proposer prompt shows about a genome. Typed fields only."""
    fp = fingerprint(g)
    return {
        "schema_version": SCHEMA_VERSION,
        "genome": g,
        "fingerprint": fp.as_dict(),
        "descriptor": descriptor(g).as_dict(),
        "params": param_counts(g),
        "flops_per_token": flops_per_token(g),
        "mlp_hidden": mlp_hidden(g),
    }


def default_genome() -> dict[str, Any]:
    return validate({})


def field_table() -> dict[str, dict[str, Any]]:
    """The schema in the form used by `templates/pretrain-research.yaml`."""
    out: dict[str, dict[str, Any]] = {}
    for path, spec in FIELDS.items():
        row: dict[str, Any] = {"type": spec.kind, "default": spec.default}
        if spec.kind in ("int", "float"):
            row["min"], row["max"] = spec.lo, spec.hi
        if spec.kind == "weights":
            row["min"] = spec.lo
        if spec.values:
            row["values"] = list(spec.values)
        if spec.log:
            row["log"] = True
        out[path] = row
    return out
