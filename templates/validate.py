#!/usr/bin/env python3
"""Validates the research template registry (`09`, section A.6).

    python3 templates/validate.py [--self-test] [DIR]

Standard library only. Parses each `*.yaml` in DIR (default: this directory) with a small YAML
subset parser, checks it against `template.schema.json` with a JSON-Schema subset, then runs the
semantic rules TPL-10 to TPL-21. Prints one line per template and exits 1 on any error.

The YAML subset: block maps, block sequences of scalars or maps, flow lists `[a, b]`, flow maps
`{a: 1}`, single- and double-quoted strings, ints, floats (`1e-5`), `true`/`false`, `null`/`~`
and `#` comments. Anchors, tags, multi-line scalars and multiple documents are rejected, so a
template cannot depend on a feature this parser would read differently from a full YAML library.
"""

import copy
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "template.schema.json"

# ---------------------------------------------------------------------------------------------
# YAML subset
# ---------------------------------------------------------------------------------------------

INT_RE = re.compile(r"^[-+]?[0-9]+$")
FLOAT_RE = re.compile(r"^[-+]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)([eE][-+]?[0-9]+)?$")
KEY_RE = re.compile(r"^([A-Za-z0-9_.\-/$]+|\"[^\"]*\"|'[^']*')\s*:(\s|$)")


class YamlError(ValueError):
    pass


def _strip_comment(line):
    """Removes a `#` comment that is outside quotes and starts a word."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _open_brackets(text):
    """Depth of `[`/`{` left open at the end of `text`, outside quotes."""
    depth, quote = 0, None
    for ch in text:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
    return depth


def _scalar(text, where):
    text = text.strip()
    if text == "":
        return None
    if text[0] in "\"'":
        if len(text) < 2 or text[-1] != text[0]:
            raise YamlError(f"{where}: unterminated string {text!r}")
        body = text[1:-1]
        if text[0] == '"':
            return json.loads(text)
        return body.replace("''", "'")
    if text[0] in "&*!|>%@`":
        raise YamlError(f"{where}: unsupported YAML feature {text[0]!r}")
    if text in ("null", "~", "Null", "NULL"):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False
    if INT_RE.match(text):
        return int(text)
    if FLOAT_RE.match(text):
        return float(text)
    if text in (".inf", "-.inf", ".nan"):
        raise YamlError(f"{where}: non-finite numbers are not allowed")
    return text


def _flow(text, pos, where):
    """Parses a flow value starting at `pos`. Returns `(value, next_pos)`."""
    n = len(text)

    def skip(p):
        while p < n and text[p] in " \t":
            p += 1
        return p

    pos = skip(pos)
    if pos >= n:
        raise YamlError(f"{where}: unexpected end of flow value")
    ch = text[pos]
    if ch == "[":
        out, pos = [], skip(pos + 1)
        if pos < n and text[pos] == "]":
            return out, pos + 1
        while True:
            value, pos = _flow(text, pos, where)
            out.append(value)
            pos = skip(pos)
            if pos < n and text[pos] == ",":
                pos += 1
                continue
            if pos < n and text[pos] == "]":
                return out, pos + 1
            raise YamlError(f"{where}: expected ',' or ']' in flow list")
    if ch == "{":
        out, pos = {}, skip(pos + 1)
        if pos < n and text[pos] == "}":
            return out, pos + 1
        while True:
            pos = skip(pos)
            end = text.find(":", pos)
            if end < 0:
                raise YamlError(f"{where}: expected ':' in flow map")
            key = _scalar(text[pos:end], where)
            if not isinstance(key, str):
                key = str(key)
            if key in out:
                raise YamlError(f"{where}: duplicate key {key!r}")
            value, pos = _flow(text, end + 1, where)
            out[key] = value
            pos = skip(pos)
            if pos < n and text[pos] == ",":
                pos += 1
                continue
            if pos < n and text[pos] == "}":
                return out, pos + 1
            raise YamlError(f"{where}: expected ',' or '}}' in flow map")
    if ch in "\"'":
        end = pos + 1
        while end < n:
            if text[end] == "\\" and ch == '"':
                end += 2
                continue
            if text[end] == ch:
                if ch == "'" and end + 1 < n and text[end + 1] == "'":
                    end += 2
                    continue
                break
            end += 1
        return _scalar(text[pos : end + 1], where), end + 1
    end = pos
    while end < n and text[end] not in ",]}":
        end += 1
    return _scalar(text[pos:end], where), end


def _value(text, where):
    text = text.strip()
    if text.startswith(("[", "{")):
        value, end = _flow(text, 0, where)
        if text[end:].strip():
            raise YamlError(f"{where}: trailing text after flow value")
        return value
    return _scalar(text, where)


def parse_yaml(source, name="<yaml>"):
    lines = []
    for number, raw in enumerate(source.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise YamlError(f"{name}:{number}: tabs are not allowed for indentation")
        if raw.strip() in ("---", "..."):
            if lines:
                raise YamlError(f"{name}:{number}: one document per file")
            continue
        text = _strip_comment(raw)
        if not text.strip():
            continue
        if lines and _open_brackets(lines[-1][2]) > 0:
            # A flow collection continues on this line.
            prev = lines[-1]
            lines[-1] = (prev[0], prev[1], prev[2] + " " + text.strip())
            continue
        lines.append((number, len(text) - len(text.lstrip()), text.strip()))
    if lines and _open_brackets(lines[-1][2]) > 0:
        raise YamlError(f"{name}:{lines[-1][0]}: unterminated flow collection")
    if not lines:
        return None
    value, index = _block(lines, 0, lines[0][1], name)
    if index != len(lines):
        number = lines[index][0]
        raise YamlError(f"{name}:{number}: unexpected indentation")
    return value


def _block(lines, index, indent, name):
    number, col, text = lines[index]
    if text.startswith("- ") or text == "-":
        return _sequence(lines, index, indent, name)
    if KEY_RE.match(text):
        return _mapping(lines, index, indent, name)
    if index + 1 < len(lines) and lines[index + 1][1] > col:
        raise YamlError(f"{name}:{number}: multi-line scalars are not supported")
    return _value(text, f"{name}:{number}"), index + 1


def _child(lines, index, parent_indent, name, number):
    """The value of a key or item whose text after ':' or '-' was empty."""
    if index < len(lines) and lines[index][1] > parent_indent:
        return _block(lines, index, lines[index][1], name)
    if (
        index < len(lines)
        and lines[index][1] == parent_indent
        and lines[index][2].startswith("-")
    ):
        return _sequence(lines, index, parent_indent, name)
    return None, index


def _mapping(lines, index, indent, name):
    out = {}
    while index < len(lines):
        number, col, text = lines[index]
        if col < indent:
            break
        if col > indent:
            raise YamlError(f"{name}:{number}: unexpected indentation")
        match = KEY_RE.match(text)
        if not match:
            break
        key = _scalar(match.group(1), f"{name}:{number}")
        key = key if isinstance(key, str) else str(key)
        if key in out:
            raise YamlError(f"{name}:{number}: duplicate key {key!r}")
        rest = text[match.end() :].strip()
        index += 1
        if rest:
            out[key] = _value(rest, f"{name}:{number}")
        else:
            out[key], index = _child(lines, index, indent, name, number)
    return out, index


def _sequence(lines, index, indent, name):
    out = []
    while index < len(lines):
        number, col, text = lines[index]
        if col != indent or not (text.startswith("- ") or text == "-"):
            if col > indent:
                raise YamlError(f"{name}:{number}: unexpected indentation")
            break
        rest = text[1:].strip()
        index += 1
        if not rest:
            value, index = _child(lines, index, indent, name, number)
            out.append(value)
        elif KEY_RE.match(rest) and not rest.startswith(("{", "[")):
            # `- key: value` starts a map whose keys sit two columns further in.
            inner = col + (len(text) - len(rest))
            lines[index - 1] = (number, inner, rest)
            value, index = _mapping(lines, index - 1, inner, name)
            out.append(value)
        else:
            out.append(_value(rest, f"{name}:{number}"))
    return out, index


def load_yaml(path):
    path = pathlib.Path(path)
    return parse_yaml(path.read_text(encoding="utf-8"), path.name)


# ---------------------------------------------------------------------------------------------
# JSON-Schema subset
# ---------------------------------------------------------------------------------------------

TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def schema_errors(value, schema, root, path="$"):
    """Supports type, enum, const, required, properties, additionalProperties, items,
    minItems, maxItems, minimum, maximum, pattern, minLength, $ref (local) and anyOf."""
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            return [f"{path}: unsupported $ref {ref}"]
        target = root
        for part in ref[2:].split("/"):
            target = target[part]
        return schema_errors(value, target, root, path)
    errors = []
    if "anyOf" in schema:
        options = [schema_errors(value, s, root, path) for s in schema["anyOf"]]
        if all(options):
            best = min(options, key=len)
            return [f"{path}: matches no allowed form ({best[0]})"]
    kind = schema.get("type")
    if kind is not None:
        kinds = kind if isinstance(kind, list) else [kind]
        if not any(TYPES[k](value) for k in kinds):
            return [f"{path}: expected {'|'.join(kinds)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if TYPES["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{path}: non-finite number")
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: {value!r} does not match {schema['pattern']}")
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errors += schema_errors(item, schema["items"], root, f"{path}[{i}]")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required key {key!r}")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                errors += schema_errors(item, props[key], root, f"{path}.{key}")
            elif extra is False:
                errors.append(f"{path}: unknown key {key!r}")
            elif isinstance(extra, dict):
                errors += schema_errors(item, extra, root, f"{path}.{key}")
    return errors


# ---------------------------------------------------------------------------------------------
# Semantic rules (09, section A.6)
# ---------------------------------------------------------------------------------------------

RECEIPT_FIELDS = {
    "seed",
    "dataset_hash",
    "split_hash",
    "code_hash",
    "genome_hash",
    "isolation_level",
}
BUDGET_KEYS = ("wall_seconds", "turns", "steps", "env_steps")


def _field_errors(name, spec):
    """TPL-16: ranges are ordered, `log` needs a positive range, defaults are legal."""
    errors, kind, where = [], spec.get("type"), f"genome.fields.{name}"
    default = spec.get("default")
    if kind in ("int", "float"):
        lo, hi = spec.get("min"), spec.get("max")
        if lo is None or hi is None:
            return [f"TPL-16 {where}: numeric field needs min and max"]
        if lo > hi:
            errors.append(f"TPL-16 {where}: min {lo} > max {hi}")
        if spec.get("log") and lo <= 0:
            errors.append(f"TPL-16 {where}: log scale needs min > 0")
        if kind == "int" and not all(TYPES["integer"](v) for v in (lo, hi)):
            errors.append(f"TPL-16 {where}: int field has non-integer bounds")
        if default is not None:
            ok = (
                TYPES["integer"](default) if kind == "int" else TYPES["number"](default)
            )
            if not ok or not lo <= default <= hi:
                errors.append(
                    f"TPL-16 {where}: default {default!r} outside [{lo}, {hi}]"
                )
    elif kind == "bool":
        if not isinstance(default, bool):
            errors.append(f"TPL-16 {where}: bool field needs a bool default")
    elif kind == "enum":
        values = spec.get("values") or []
        if len(set(map(str, values))) != len(values) or not values:
            errors.append(f"TPL-16 {where}: enum values must be non-empty and unique")
        if default not in values:
            errors.append(f"TPL-16 {where}: default {default!r} not in values")
    elif kind == "enum_list":
        values = spec.get("values") or []
        lo, hi = spec.get("min_items", 0), spec.get("max_items", len(values))
        if not isinstance(default, list) or any(v not in values for v in default):
            errors.append(f"TPL-16 {where}: default must be a list of allowed values")
        elif not lo <= len(default) <= hi:
            errors.append(
                f"TPL-16 {where}: default has {len(default)} items, not in [{lo}, {hi}]"
            )
    elif kind == "weights":
        lo, hi = spec.get("min_keys", 1), spec.get("max_keys", 32)
        if not isinstance(default, dict) or not lo <= len(default) <= hi:
            errors.append(f"TPL-16 {where}: weights default needs {lo} to {hi} keys")
        elif any(not TYPES["number"](w) or w < 0 for w in default.values()):
            errors.append(f"TPL-16 {where}: weights must be numbers >= 0")
        elif sum(default.values()) <= 0:
            errors.append(f"TPL-16 {where}: weights must have a positive sum")
    elif kind == "ref" and default is not None:
        errors.append(
            f"TPL-16 {where}: a ref is bound at run time, default must be null"
        )
    return errors


def semantic_errors(doc, name):
    errors = []
    if doc.get("name") != name:
        errors.append(
            f"TPL-10 name {doc.get('name')!r} does not match file name {name!r}"
        )
    genome = doc.get("genome", {})
    for field, spec in (genome.get("fields") or {}).items():
        errors += _field_errors(field, spec)
    archetypes = genome.get("archetypes") or []
    total = math.fsum(a.get("share", 0) for a in archetypes)
    if abs(total - 1.0) > 1e-9:
        errors.append(f"TPL-11 archetype shares sum to {total!r}, not 1")
    roles = {a.get("role") for a in archetypes}
    if not {"proposer", "auditor"} <= roles:
        errors.append(
            "TPL-11 a template needs at least one proposer and one auditor archetype"
        )
    names = [a.get("name") for a in archetypes]
    if len(set(names)) != len(names):
        errors.append("TPL-11 archetype names must be unique")

    lane = doc.get("action_lane", {})
    rungs = lane.get("rungs") or []
    keys = {k for r in rungs for k in BUDGET_KEYS if k in r}
    if len(keys) != 1 or any(sum(k in r for k in BUDGET_KEYS) != 1 for r in rungs):
        errors.append(
            f"TPL-12 every rung needs exactly one budget key of {BUDGET_KEYS}, the same one"
        )
    else:
        key = keys.pop()
        budgets = [r[key] for r in rungs]
        # Not `itertools.pairwise`, which the Python 3.9 of macOS does not have.
        if any(b <= a for a, b in zip(budgets, budgets[1:])):
            errors.append(f"TPL-12 rung budgets {budgets} must strictly increase")
        cloud = [r.get(key + "_cloud") for r in rungs]
        for r, c in zip(rungs, cloud):
            if c is not None and c < r[key]:
                errors.append(
                    "TPL-12 a cloud rung budget may not be below the local one"
                )
    if [r.get("rung") for r in rungs] != list(range(len(rungs))):
        errors.append("TPL-12 rungs must be numbered 0, 1, 2, ... in order")
    executor, sidecar = lane.get("executor"), lane.get("sidecar")
    if doc.get("status") == "executable" and executor != "sql_monty" and not sidecar:
        errors.append(
            "TPL-13 an executable template needs a sidecar or the sql_monty executor"
        )
    if sidecar is not None and not str(sidecar).startswith("workers/"):
        errors.append("TPL-13 a sidecar path must be under workers/")

    novelty = doc.get("descriptor", {}).get("novelty", {})
    if novelty.get("budget_us", 0) > 50:
        errors.append(
            "TPL-14 novelty budget_us may not exceed 50 (NFR-041, 08 CP-48 to CP-51)"
        )
    axes = doc.get("descriptor", {}).get("axes") or []
    if len({a.get("name") for a in axes}) != len(axes):
        errors.append("TPL-14 descriptor axis names must be unique")

    verifier = doc.get("verifier", {})
    parts = verifier.get("partitions") or []
    shares = {p.get("name"): p.get("share") for p in parts}
    if shares.get("sealed_vault") != 40:
        errors.append(
            f"TPL-15 sealed_vault share is {shares.get('sealed_vault')!r}, must be 40"
        )
    if sum(p.get("share", 0) for p in parts) != 100:
        errors.append("TPL-15 partition shares must add up to 100")
    vault_holders = {p.get("holder") for p in parts if p.get("name") == "sealed_vault"}
    if vault_holders and vault_holders != {"vault_gate"}:
        errors.append("TPL-15 only the vault_gate may hold sealed_vault")
    if any(
        p.get("holder") == "vault_gate" and p.get("name") != "sealed_vault"
        for p in parts
    ):
        errors.append("TPL-15 the vault_gate holds sealed_vault and nothing else")
    reward = verifier.get("reward", {})
    if reward.get("partition") == "sealed_vault":
        errors.append("TPL-17 the reward may never be computed on sealed_vault (D-1)")
    pen = reward.get("penalties", {})
    integrity, failure = pen.get("integrity"), pen.get("failure")
    if not (
        isinstance(integrity, (int, float))
        and isinstance(failure, (int, float))
        and integrity < failure < 0
    ):
        errors.append(
            f"TPL-17 penalties need integrity < failure < 0, got {integrity!r}, {failure!r}"
        )
    gates = verifier.get("hard_gates") or []
    ids = [g.get("id") for g in gates]
    if len(set(ids)) != len(ids):
        errors.append("TPL-18 hard gate IDs must be unique")
    if "integrity" not in {g.get("class") for g in gates}:
        errors.append("TPL-18 at least one hard gate must be of class integrity")
    multi = verifier.get("multiplicity", {})
    if multi.get("screen_cap", 0) > 64:
        errors.append("TPL-19 screen_cap may not exceed 64 (05 MT-12)")

    fields = set((doc.get("receipts") or {}).get("fields") or [])
    missing = sorted(RECEIPT_FIELDS - fields)
    if missing:
        errors.append(f"TPL-20 receipts lack {missing} (CLAUDE.md invariants 4 and 5)")
    if doc.get("status") == "contract" and doc.get("version", "").startswith("0.1"):
        errors.append("TPL-21 a contract template targets v0.2 or later")
    return errors


def validate_template(doc, name, schema=None):
    if schema is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return ["the document is not a map"]
    errors = schema_errors(doc, schema, schema)
    if errors:
        return errors  # semantic rules assume the shape is right
    return semantic_errors(doc, name)


def validate_all(directory=HERE):
    directory = pathlib.Path(directory)
    schema = json.loads(
        (directory / "template.schema.json").read_text(encoding="utf-8")
    )
    results = {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            doc = load_yaml(path)
        except YamlError as error:
            results[path.stem] = [f"parse: {error}"]
            continue
        results[path.stem] = validate_template(doc, path.stem, schema)
    return results


# ---------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------


def self_test(directory=HERE):
    """Every rule fires on a broken copy and stays quiet on the committed templates."""
    sample = parse_yaml(
        "a: 1\nb: -2.5e-3\nc: [x, 'y z', 3]\nd: {k: true, m: null, n: [1, 2]}\n"
        'e:\n  - name: s\n    share: 0.5\n  - plain\nf: "q # not a comment"  # comment\n'
        "g:\n- 1\n- 2\n"
    )
    assert sample == {
        "a": 1, "b": -0.0025, "c": ["x", "y z", 3],
        "d": {"k": True, "m": None, "n": [1, 2]},
        "e": [{"name": "s", "share": 0.5}, "plain"], "f": "q # not a comment", "g": [1, 2],
    }, sample  # fmt: skip
    for bad in [
        "a: &x 1\n",
        "a: 1\na: 2\n",
        "a: 1\n  b: 2\n",
        "a: |\n  text\n",
        "a: [1, 2\n",
    ]:
        try:
            parse_yaml(bad)
        except YamlError:
            continue
        raise AssertionError(f"parser accepted {bad!r}")

    schema = json.loads(
        (pathlib.Path(directory) / "template.schema.json").read_text("utf-8")
    )
    base = load_yaml(pathlib.Path(directory) / "pretrain-research.yaml")
    assert validate_template(base, "pretrain-research", schema) == []

    def broken(rule, edit, name="pretrain-research"):
        doc = copy.deepcopy(base)
        edit(doc)
        errors = validate_template(doc, name, schema)
        assert any(rule in e for e in errors), (rule, errors)

    fields = lambda d: d["genome"]["fields"]
    broken("TPL-10", lambda d: None, name="other")
    broken("TPL-11", lambda d: d["genome"]["archetypes"][0].update(share=0.9))
    broken(
        "TPL-11",
        lambda d: [a.update(role="proposer") for a in d["genome"]["archetypes"]],
    )
    broken("TPL-12", lambda d: d["action_lane"]["rungs"][1].update(wall_seconds=10))
    broken("TPL-12", lambda d: d["action_lane"]["rungs"][1].update(turns=3))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar=None))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar="/opt/x"))
    broken("TPL-14", lambda d: d["descriptor"]["novelty"].update(budget_us=51))
    broken("TPL-15", lambda d: d["verifier"]["partitions"][-1].update(share=30))
    broken("TPL-15", lambda d: d["verifier"]["partitions"][-1].update(holder="reward"))
    broken("TPL-16", lambda d: fields(d)["arch.n_layer"].update(default=99))
    broken("TPL-16", lambda d: fields(d)["optim.name"].update(default="sgd"))
    broken("TPL-16", lambda d: fields(d)["optim.weight_decay"].update(log=True))
    broken("TPL-16", lambda d: fields(d)["data.curriculum"].update(default={"a": 0.0}))
    broken(
        "TPL-17", lambda d: d["verifier"]["reward"]["penalties"].update(integrity=-0.05)
    )
    # The schema already refuses it; TPL-17 repeats the rule for documents built in code.
    broken(
        "'sealed_vault' is not one of",
        lambda d: d["verifier"]["reward"].update(partition="sealed_vault"),
    )
    assert any(
        "TPL-17" in e
        for e in semantic_errors(
            {
                **base,
                "verifier": {
                    **base["verifier"],
                    "reward": {
                        **base["verifier"]["reward"],
                        "partition": "sealed_vault",
                    },
                },
            },
            "pretrain-research",
        )
    )
    broken(
        "TPL-18",
        lambda d: [g.update({"class": "failure"}) for g in d["verifier"]["hard_gates"]],
    )
    broken("TPL-19", lambda d: d["verifier"]["multiplicity"].update(screen_cap=128))
    broken("TPL-20", lambda d: d["receipts"]["fields"].remove("split_hash"))
    broken("TPL-21", lambda d: d.update(status="contract", version="0.1.0"))
    broken("missing required key", lambda d: d.pop("verifier"))
    broken("unknown key", lambda d: d.update(surprise=1))
    broken("is not one of", lambda d: d["action_lane"].update(executor="shell"))
    print("self-test passed")


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    directory = pathlib.Path(args[0]) if args else HERE
    self_test(HERE)
    if "--self-test" in argv:
        return 0
    results = validate_all(directory)
    if not results:
        print(f"no templates in {directory}", file=sys.stderr)
        return 1
    failed = 0
    for name, errors in results.items():
        print(f"{name}: {'ok' if not errors else f'{len(errors)} error(s)'}")
        for error in errors:
            print(f"  error: {error}", file=sys.stderr)
        failed += bool(errors)
    print(f"{len(results)} templates, {failed} invalid")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
