#!/usr/bin/env python3
"""Validates the research template registry (`09`, section A.6).

    python3 templates/validate.py [--self-test] [DIR]
    python3 templates/validate.py --emit NAME [DIR]

Standard library only, and compatible with the Python 3.9 that ships with macOS. Parses each
`*.yaml` in DIR (default: this directory) with a small YAML subset parser, checks it against
`template.schema.json` with a JSON-Schema subset, then runs the semantic rules TPL-10 to TPL-21.
Prints one line per template and exits 1 on any error.

`--emit NAME` validates every template, then prints the canonical JSON (sorted keys, no
whitespace) of the one named template on stdout. This parser is the only one that reads the
YAML: the Rust core consumes this JSON, so both sides always see the same document (11c, section
3). The JSON printed is the very object that was validated; the file is read once (11e, section
4).

The YAML subset: block maps, block sequences of scalars or maps, flow lists `[a, b]`, flow maps
`{a: 1}`, single- and double-quoted strings, ints, floats (`1e-5`), `true`/`false`, `null`/`~`
and `#` comments. Anchors, tags, multi-line scalars, multiple documents, trailing commas in flow
collections, non-finite numbers (`1e999`, `.inf`), integers outside the signed 64-bit range and
nesting deeper than 64 levels are rejected, so a template cannot depend on a feature this parser
would read differently from a full YAML library. Every such input is a validation error of its
file, never a traceback.
"""

import copy
import io
import json
import math
import pathlib
import posixpath
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "template.schema.json"
WORKERS_ROOT = HERE.parent / "workers"

# ---------------------------------------------------------------------------------------------
# YAML subset
# ---------------------------------------------------------------------------------------------

INT_RE = re.compile(r"^[-+]?[0-9]+$")
FLOAT_RE = re.compile(r"^[-+]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)([eE][-+]?[0-9]+)?$")
KEY_RE = re.compile(r"^([A-Za-z0-9_.\-/$]+|\"[^\"]*\"|'[^']*')\s*:(\s|$)")
# The Rust core reads the emitted JSON with `serde_json`, which holds an integer as i64/u64 and
# reads a wider one as a lossy float. A wider integer also raises `OverflowError` in float math
# (`10**400`, 11e section 4), and past 4,300 digits Python 3.11+ refuses to convert it at all.
INT_MIN, INT_MAX = -(2**63), 2**63 - 1
# Flow collections and indented blocks nest at most this deep, far below Python's recursion limit.
MAX_NESTING = 64


class YamlError(ValueError):
    pass


def _quotes(line):
    """Yields `(index, char, quoted)` for every character, where `quoted` is the quote character
    that is open at that character. Inside double quotes a backslash escapes the next character;
    inside single quotes `''` is an escaped quote (it closes and reopens, which is the same)."""
    quote, escaped = None, False
    for i, ch in enumerate(line):
        if quote == '"':
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
                yield i, ch, '"'
                continue
            yield i, ch, quote
            continue
        if quote == "'":
            if ch == "'":
                quote = None
            yield i, ch, "'"
            continue
        if ch in "\"'":
            quote = ch
            yield i, ch, ch
            continue
        yield i, ch, None


def _strip_comment(line):
    """Removes a `#` comment that is outside quotes and starts a word."""
    for i, ch, quoted in _quotes(line):
        if quoted is None and ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _open_brackets(text):
    """Depth of `[`/`{` left open at the end of `text`, outside quotes."""
    depth = 0
    for _, ch, quoted in _quotes(text):
        if quoted is None:
            if ch in "[{":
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
            try:
                value = json.loads(text)
            except ValueError:
                # `json.JSONDecodeError` is a `ValueError`: a bad escape is a structured error.
                raise YamlError(f"{where}: invalid escape in a double-quoted string") from None
            if not isinstance(value, str):
                raise YamlError(f"{where}: invalid double-quoted string")
            return value
        if "'" in body.replace("''", ""):
            raise YamlError(f"{where}: unescaped quote in a single-quoted string")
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
        # Count digits before converting: `int()` of a 5,000-digit string raises `ValueError` on
        # Python 3.11+. 19 significant digits hold every 64-bit integer.
        if len(text.lstrip("+-").lstrip("0")) > 19 or not INT_MIN <= int(text) <= INT_MAX:
            raise YamlError(f"{where}: integer outside the signed 64-bit range")
        return int(text)
    if FLOAT_RE.match(text):
        value = float(text)
        if not math.isfinite(value):
            # `1e999` parses as infinity in Python; the runner refuses it (11c, section 3).
            raise YamlError(f"{where}: non-finite number {text!r}")
        return value
    if text.lower() in (".inf", "-.inf", "+.inf", ".nan"):
        raise YamlError(f"{where}: non-finite numbers are not allowed")
    return text


def _flow(text, pos, where, depth=1):
    """Parses a flow value starting at `pos`, nested `depth` levels deep. Returns `(value,
    next_pos)`."""
    n = len(text)

    def skip(p):
        while p < n and text[p] in " \t":
            p += 1
        return p

    pos = skip(pos)
    if pos >= n:
        raise YamlError(f"{where}: unexpected end of flow value")
    ch = text[pos]
    if ch in ",]}":
        # `[a, b,]` or `[a,,b]`: an empty item is not a null (11c, section 3).
        raise YamlError(f"{where}: empty item in a flow collection")
    if ch in "[{" and depth > MAX_NESTING:
        # Each level is one Python frame: `[[[...]]]` would otherwise end in `RecursionError`.
        raise YamlError(f"{where}: flow collections nested deeper than {MAX_NESTING} levels")
    if ch == "[":
        out, pos = [], skip(pos + 1)
        if pos < n and text[pos] == "]":
            return out, pos + 1
        while True:
            value, pos = _flow(text, pos, where, depth + 1)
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
            if pos < n and text[pos] in ",}":
                raise YamlError(f"{where}: empty entry in a flow map")
            end = text.find(":", pos)
            if end < 0:
                raise YamlError(f"{where}: expected ':' in flow map")
            key = _scalar(text[pos:end], where)
            if key is None:
                raise YamlError(f"{where}: empty key in a flow map")
            if not isinstance(key, str):
                key = str(key)
            if key in out:
                raise YamlError(f"{where}: duplicate key {key!r}")
            value, pos = _flow(text, end + 1, where, depth + 1)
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
        if end >= n:
            raise YamlError(f"{where}: unterminated string in a flow collection")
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
    # Every nested block is indented further than its parent, so the stack of open indentations
    # bounds the recursion of `_block` before it starts.
    indents = []
    for number, col, _ in lines:
        while indents and indents[-1] > col:
            indents.pop()
        if not indents or indents[-1] < col:
            indents.append(col)
        if len(indents) > MAX_NESTING:
            raise YamlError(f"{name}:{number}: blocks nested deeper than {MAX_NESTING} levels")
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
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise YamlError(f"{path.name}: not UTF-8") from None
    return parse_yaml(source, path.name)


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


def json_equal(a, b):
    """Equality as JSON defines it. Python says `True == 1` and `1 == 1.0`; JSON says a boolean is
    never a number, while `1` and `1.0` are the same number (11c, section 3: `schema_version:
    true` passed `const: 1`)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if TYPES["number"](a) or TYPES["number"](b):
        return TYPES["number"](a) and TYPES["number"](b) and a == b
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(json_equal(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and set(a) == set(b)
            and all(json_equal(a[k], b[k]) for k in a)
        )
    return type(a) is type(b) and a == b


def json_in(value, options):
    return any(json_equal(value, option) for option in options)


def json_unique(values):
    """True when no two items are JSON-equal (so `[1, true]` is unique, `[1, 1.0]` is not)."""
    return all(
        not json_equal(values[i], values[j])
        for i in range(len(values))
        for j in range(i + 1, len(values))
    )


def number_errors(value):
    """One error for every NaN, infinity or integer outside the signed 64-bit range below
    `value`. The parser refuses all three, so this guards documents built in code. Once it
    passes, no comparison or sum of the document's numbers can raise `OverflowError`. Walks with
    an explicit stack, in document order."""
    errors, stack = [], [("$", value)]
    while stack:
        path, item = stack.pop()
        if isinstance(item, bool):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                errors.append(f"{path}: non-finite number")
        elif isinstance(item, int):
            if not INT_MIN <= item <= INT_MAX:
                errors.append(f"{path}: integer outside the signed 64-bit range")
        elif isinstance(item, dict):
            stack += reversed([(f"{path}.{key}", child) for key, child in item.items()])
        elif isinstance(item, list):
            stack += reversed([(f"{path}[{i}]", child) for i, child in enumerate(item)])
    return errors


# The keywords `schema_errors` evaluates, and the annotations it may ignore. The self-test
# refuses a schema that uses any other keyword, so `template.schema.json` never states a rule
# that this validator, which runs without the `jsonschema` package, would skip.
SCHEMA_KEYWORDS = {
    "type", "enum", "const", "required", "properties", "additionalProperties", "items",
    "minItems", "maxItems", "uniqueItems", "minimum", "maximum", "pattern", "minLength", "$ref",
    "anyOf", "allOf", "if", "then", "else",
}  # fmt: skip
SCHEMA_ANNOTATIONS = {"$schema", "$id", "title", "description", "$comment", "$defs"}


def unsupported_keywords(schema):
    """The JSON pointer of every schema keyword that `schema_errors` does not evaluate."""
    out, stack = [], [("#", schema)]
    while stack:
        where, node = stack.pop()
        if not isinstance(node, dict):
            out.append(f"{where} (not a schema object)")
            continue
        for key, sub in node.items():
            if key not in SCHEMA_KEYWORDS | SCHEMA_ANNOTATIONS:
                out.append(f"{where}/{key}")
            elif key in ("properties", "$defs"):
                stack += [(f"{where}/{key}/{name}", s) for name, s in sub.items()]
            elif key in ("anyOf", "allOf"):
                stack += [(f"{where}/{key}/{i}", s) for i, s in enumerate(sub)]
            elif key in ("items", "if", "then", "else"):
                stack.append((f"{where}/{key}", sub))
            elif key == "additionalProperties" and not isinstance(sub, bool):
                stack.append((f"{where}/{key}", sub))
    return out


def schema_errors(value, schema, root, path="$"):
    """Supports type, enum, const, required, properties, additionalProperties, items,
    minItems, maxItems, uniqueItems, minimum, maximum, pattern, minLength, $ref (local), anyOf,
    allOf and if/then/else (`SCHEMA_KEYWORDS`). `enum`, `const` and `uniqueItems` compare JSON
    types."""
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
    if "enum" in schema and not json_in(value, schema["enum"]):
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and not json_equal(value, schema["const"]):
        errors.append(f"{path}: must equal {schema['const']!r}")
    if TYPES["number"](value):
        if isinstance(value, float) and not math.isfinite(value):
            return errors + [f"{path}: non-finite number"]
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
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
        if schema.get("uniqueItems") and not json_unique(value):
            errors.append(f"{path}: items are not unique")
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
    for sub in schema.get("allOf", []):
        errors += schema_errors(value, sub, root, path)
    if "if" in schema:
        # Draft 2020-12: `then` applies when the value is valid against `if`, `else` otherwise.
        branch = "then" if not schema_errors(value, schema["if"], root, path) else "else"
        if branch in schema:
            errors += schema_errors(value, schema[branch], root, path)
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
VAULT = "sealed_vault"
# A reward may also be computed on generated data with planted truth, which is no slice of the
# dataset and so is not a partition.
SYNTHETIC = "synthetic"
# TPL-13: the package each executor may run. `None`: the executor needs no sidecar.
EXECUTOR_SIDECARS = {
    "sql_monty": (),
    "ml_zoo": ("workers/ml-zoo",),
    "pretrain_runner": ("workers/pretrain-runner",),
    "rlvr": ("workers/rlvr-mlx", "workers/rlvr-cuda"),
    "rl_env": ("workers/rl-env",),
}
CONTRACT_MIN_VERSION = (0, 2, 0)
# TPL-20: the receipt `schema_version` each runner writes. The pretrain runner's receipt carries
# top-level `"schema_version": 2` (`crates/localrsi-cli/src/template/mod.rs`), so its template
# must declare 2. `template.schema.json` states the same rule.
RECEIPT_VERSIONS = {"pretrain_runner": 2}
# Properties a genome field may carry, by type. `type`, `default` and `note` are always allowed.
FIELD_PROPERTIES = {
    "int": ({"min", "max"}, {"log"}),
    "float": ({"min", "max"}, {"log"}),
    "bool": (set(), set()),
    "enum": ({"values"}, set()),
    "enum_list": ({"values", "min_items", "max_items"}, set()),
    "weights": ({"min_keys", "max_keys"}, set()),
    "ref": ({"source"}, set()),
}


def _finite_number(value):
    """A JSON number that converts to a finite float. `math.isfinite(10**400)` raises
    `OverflowError`, so integers are checked against the 64-bit range instead."""
    if not TYPES["number"](value):
        return False
    if isinstance(value, int):
        return INT_MIN <= value <= INT_MAX
    return math.isfinite(value)


def _finite_sum(values):
    """The exact sum of finite numbers, or None when it is not a finite float. `math.fsum`
    raises `OverflowError` when a partial sum overflows (two weights of `1e308`, 11e section 4)
    and `ValueError` on `inf - inf`."""
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError):
        return None
    return total if math.isfinite(total) else None


def _field_errors(name, spec):
    """TPL-16: every field declares its default and the properties of its type, ranges are
    ordered and finite, `log` needs a positive range, and defaults are legal."""
    errors, kind, where = [], spec.get("type"), f"genome.fields.{name}"
    if "default" not in spec:
        return [f"TPL-16 {where}: every field needs an explicit default"]
    default = spec["default"]
    required, optional = FIELD_PROPERTIES.get(kind, (set(), set()))
    present = set(spec) - {"type", "default", "note"}
    missing = sorted(required - present)
    if missing:
        return [f"TPL-16 {where}: a {kind} field needs {missing}"]
    stray = sorted(present - required - optional)
    if stray:
        errors.append(f"TPL-16 {where}: {stray} do not apply to a {kind} field")
    if kind in ("int", "float"):
        lo, hi = spec["min"], spec["max"]
        if not (_finite_number(lo) and _finite_number(hi)):
            return errors + [f"TPL-16 {where}: bounds must be finite numbers"]
        if lo > hi:
            errors.append(f"TPL-16 {where}: min {lo} > max {hi}")
        if spec.get("log") and lo <= 0:
            errors.append(f"TPL-16 {where}: log scale needs min > 0")
        if kind == "int" and not all(TYPES["integer"](v) for v in (lo, hi)):
            errors.append(f"TPL-16 {where}: int field has non-integer bounds")
        ok = TYPES["integer"](default) if kind == "int" else _finite_number(default)
        if not ok or not lo <= default <= hi:
            errors.append(f"TPL-16 {where}: default {default!r} outside [{lo}, {hi}]")
    elif kind == "bool":
        if not isinstance(default, bool):
            errors.append(f"TPL-16 {where}: bool field needs a bool default")
    elif kind == "enum":
        values = spec["values"]
        if not isinstance(values, list) or not values or not json_unique(values):
            errors.append(f"TPL-16 {where}: enum values must be non-empty and unique")
        elif not json_in(default, values):
            errors.append(f"TPL-16 {where}: default {default!r} not in values")
    elif kind == "enum_list":
        values, lo, hi = spec["values"], spec["min_items"], spec["max_items"]
        if not isinstance(values, list) or not values or not json_unique(values):
            errors.append(f"TPL-16 {where}: enum_list values must be non-empty and unique")
        elif not (TYPES["integer"](lo) and TYPES["integer"](hi) and 0 <= lo <= hi <= len(values)):
            errors.append(
                f"TPL-16 {where}: needs 0 <= min_items <= max_items <= {len(values)} values"
            )
        elif not isinstance(default, list) or any(not json_in(v, values) for v in default):
            errors.append(f"TPL-16 {where}: default must be a list of allowed values")
        elif not json_unique(default):
            errors.append(f"TPL-16 {where}: default repeats a value")
        elif not lo <= len(default) <= hi:
            errors.append(
                f"TPL-16 {where}: default has {len(default)} items, not in [{lo}, {hi}]"
            )
    elif kind == "weights":
        lo, hi = spec["min_keys"], spec["max_keys"]
        if not (TYPES["integer"](lo) and TYPES["integer"](hi) and 1 <= lo <= hi):
            errors.append(f"TPL-16 {where}: needs 1 <= min_keys <= max_keys")
        elif not isinstance(default, dict) or not lo <= len(default) <= hi:
            errors.append(f"TPL-16 {where}: weights default needs {lo} to {hi} keys")
        elif any(not _finite_number(w) or w < 0 for w in default.values()):
            errors.append(f"TPL-16 {where}: weights must be finite numbers >= 0")
        else:
            total = _finite_sum(default.values())
            if total is None or total <= 0:
                errors.append(f"TPL-16 {where}: weights must have a positive finite sum")
    elif kind == "ref":
        if default is not None:
            errors.append(f"TPL-16 {where}: a ref is bound at run time, default must be null")
        if not isinstance(spec["source"], str) or not spec["source"]:
            errors.append(f"TPL-16 {where}: a ref needs a source")
    return errors


def _rung_errors(rungs):
    """TPL-12: one budget unit, strictly increasing locally and in the cloud. A rung without a
    cloud budget runs in the cloud on its local one, so the check uses that fallback."""
    errors = []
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
        for r in rungs:
            cloud = r.get(key + "_cloud")
            if cloud is not None and cloud < r[key]:
                errors.append("TPL-12 a cloud rung budget may not be below the local one")
        effective = [r.get(key + "_cloud", r[key]) for r in rungs]
        if any(b <= a for a, b in zip(effective, effective[1:])):
            errors.append(
                f"TPL-12 effective cloud rung budgets {effective} must strictly increase"
            )
        stray = sorted({k for r in rungs for k in r if k.endswith("_cloud") and k != key + "_cloud"})
        if stray:
            errors.append(f"TPL-12 cloud budgets {stray} do not match the budget unit {key}")
    if [r.get("rung") for r in rungs] != list(range(len(rungs))):
        errors.append("TPL-12 rungs must be numbered 0, 1, 2, ... in order")
    return errors


def _sidecar_errors(doc, workers_root=WORKERS_ROOT):
    """TPL-13: a normalized relative path under `workers/`, the package of its executor, and
    resolved inside the trusted workers root (no `..`, no link out)."""
    lane = doc.get("action_lane", {})
    executor, sidecar = lane.get("executor"), lane.get("sidecar")
    errors = []
    if doc.get("status") == "executable" and executor != "sql_monty" and not sidecar:
        errors.append("TPL-13 an executable template needs a sidecar or the sql_monty executor")
    if sidecar is None:
        return errors
    text = str(sidecar)
    parts = text.split("/")
    normalized = posixpath.normpath(text)
    if (
        text.startswith("/")
        or "\\" in text
        or normalized != text
        or any(part in ("", ".", "..") for part in parts)
        or len(parts) < 2
        or parts[0] != "workers"
    ):
        return errors + ["TPL-13 a sidecar path must be a normalized relative path under workers/"]
    allowed = EXECUTOR_SIDECARS.get(executor, ())
    if text not in allowed:
        errors.append(f"TPL-13 executor {executor!r} may only run {list(allowed) or 'no sidecar'}")
    root = pathlib.Path(workers_root).resolve()
    target = (root.parent / text).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        errors.append("TPL-13 the sidecar path resolves outside workers/")
    return errors


def _partition_errors(verifier):
    """TPL-15 and TPL-17: unique partitions, exactly one Vault of 40 held by the Vault Gate, and a
    reward partition that is declared or explicitly derived from a non-Vault partition."""
    errors = []
    parts = verifier.get("partitions") or []
    names = [p.get("name") for p in parts]
    # Before any map is built: a repeated name would merge two shares (11c, section 3).
    if len(set(names)) != len(names):
        return [f"TPL-15 partition names must be unique, got {names}"]
    if names.count(VAULT) != 1:
        return ["TPL-15 exactly one sealed_vault partition is required"]
    shares = {p.get("name"): p.get("share") for p in parts}
    if not json_equal(shares.get(VAULT), 40):
        errors.append(f"TPL-15 sealed_vault share is {shares.get(VAULT)!r}, must be 40")
    if sum(p.get("share", 0) for p in parts) != 100:
        errors.append("TPL-15 partition shares must add up to 100")
    vault_holders = {p.get("holder") for p in parts if p.get("name") == VAULT}
    if vault_holders != {"vault_gate"}:
        errors.append("TPL-15 only the vault_gate may hold sealed_vault")
    if any(p.get("holder") == "vault_gate" and p.get("name") != VAULT for p in parts):
        errors.append("TPL-15 the vault_gate holds sealed_vault and nothing else")
    derived = verifier.get("derived") or []
    derived_names = [d.get("name") for d in derived]
    if len(set(names + derived_names)) != len(names) + len(derived_names):
        errors.append("TPL-15 a derived partition repeats a partition name")
    for d in derived:
        parent = d.get("from")
        if parent == VAULT or parent not in shares:
            errors.append(
                f"TPL-15 derived {d.get('name')!r} must come from a declared non-Vault partition"
            )
        elif not d.get("share", 0) < shares[parent]:
            errors.append(f"TPL-15 derived {d.get('name')!r} must be smaller than {parent!r}")
        if d.get("holder") == "vault_gate" or d.get("name") == VAULT:
            errors.append("TPL-15 the vault_gate holds sealed_vault and nothing else")
    reward = verifier.get("reward", {})
    partition = reward.get("partition")
    if partition == VAULT:
        errors.append("TPL-17 the reward may never be computed on sealed_vault (D-1)")
    elif partition != SYNTHETIC and partition not in set(names) | set(derived_names):
        errors.append(
            f"TPL-17 reward partition {partition!r} is neither declared nor derived"
        )
    return errors


def _reward_errors(reward):
    """TPL-17: penalties `integrity < failure < 0`, unique components with ordered finite bounds,
    and a structure that matches the declared form."""
    errors = []
    pen = reward.get("penalties", {})
    integrity, failure = pen.get("integrity"), pen.get("failure")
    if not (
        _finite_number(integrity) and _finite_number(failure) and integrity < failure < 0
    ):
        errors.append(
            f"TPL-17 penalties need integrity < failure < 0, got {integrity!r}, {failure!r}"
        )
    components = reward.get("components") or []
    names = [c.get("name") for c in components]
    if len(set(names)) != len(names):
        errors.append("TPL-17 reward component names must be unique")
    for c in components:
        bounds = c.get("range") or []
        if (
            len(bounds) != 2
            or not all(_finite_number(b) for b in bounds)
            or not bounds[0] < bounds[1]
        ):
            errors.append(
                f"TPL-17 component {c.get('name')!r} needs finite bounds [lo, hi] with lo < hi"
            )
    form = reward.get("form")
    if form == "multiplicative":
        if "process" in reward or "outcome" in reward:
            errors.append("TPL-17 a multiplicative reward has no process or outcome part")
    elif form == "composite":
        process, outcome = reward.get("process") or {}, reward.get("outcome") or {}
        weights = (process.get("weight"), outcome.get("weight"))
        if not all(_finite_number(w) and 0 < w < 1 for w in weights) or not math.isclose(
            weights[0] + weights[1], 1.0, abs_tol=1e-12
        ):
            errors.append("TPL-17 composite weights must lie in (0, 1) and add up to 1")
        elif not weights[1] > weights[0]:
            # Outcome dominance (05 section 9.1): process quality cannot outweigh the finding.
            errors.append("TPL-17 the outcome weight must exceed the process weight")
        if process.get("combine") != "mean" or outcome.get("combine") != "product":
            errors.append("TPL-17 a composite reward is a mean of process terms times outcome")
        used = list(process.get("components") or []) + list(outcome.get("components") or [])
        if sorted(used) != sorted(names) or len(set(used)) != len(used):
            errors.append(
                "TPL-17 process and outcome must use every component exactly once"
            )
    return errors


def _axis_errors(axes):
    """TPL-14: unique names, and the properties of each axis kind."""
    errors = []
    if len({a.get("name") for a in axes}) != len(axes):
        errors.append("TPL-14 descriptor axis names must be unique")
    for a in axes:
        kind, where = a.get("kind"), f"descriptor axis {a.get('name')!r}"
        if kind == "int_bucket":
            if "buckets" not in a:
                errors.append(f"TPL-14 {where}: an int_bucket axis needs buckets")
            if "values" in a:
                errors.append(f"TPL-14 {where}: an int_bucket axis has no values")
        elif kind == "enum":
            values = a.get("values")
            if not isinstance(values, list) or len(values) < 2 or not json_unique(values):
                errors.append(f"TPL-14 {where}: an enum axis needs at least 2 unique values")
            if "buckets" in a:
                errors.append(f"TPL-14 {where}: an enum axis has no buckets")
        elif kind == "family" and ("buckets" in a or "values" in a):
            errors.append(f"TPL-14 {where}: a family axis has neither buckets nor values")
    return errors


def version_tuple(text):
    """`"0.10.0"` -> `(0, 10, 0)`. None for anything else, including a part of more than nine
    digits (`int()` of a 5,000-digit part raises `ValueError` on Python 3.11+)."""
    if not isinstance(text, str) or not re.match(r"^[0-9]{1,9}\.[0-9]{1,9}\.[0-9]{1,9}$", text):
        return None
    return tuple(int(part) for part in text.split("."))


def semantic_errors(doc, name, workers_root=WORKERS_ROOT):
    errors = []
    if doc.get("name") != name:
        errors.append(
            f"TPL-10 name {doc.get('name')!r} does not match file name {name!r}"
        )
    genome = doc.get("genome", {})
    for field, spec in (genome.get("fields") or {}).items():
        errors += _field_errors(field, spec)
    archetypes = genome.get("archetypes") or []
    total = _finite_sum(a.get("share", 0) for a in archetypes)
    if total is None:
        errors.append("TPL-11 archetype shares have no finite sum")
    elif abs(total - 1.0) > 1e-9:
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
    errors += _rung_errors(lane.get("rungs") or [])
    errors += _sidecar_errors(doc, workers_root)

    novelty = doc.get("descriptor", {}).get("novelty", {})
    if novelty.get("budget_us", 0) > 50:
        errors.append(
            "TPL-14 novelty budget_us may not exceed 50 (NFR-041, 08 CP-48 to CP-51)"
        )
    errors += _axis_errors(doc.get("descriptor", {}).get("axes") or [])

    verifier = doc.get("verifier", {})
    errors += _partition_errors(verifier)
    errors += _reward_errors(verifier.get("reward", {}))
    gates = verifier.get("hard_gates") or []
    ids = [g.get("id") for g in gates]
    if len(set(ids)) != len(ids):
        errors.append("TPL-18 hard gate IDs must be unique")
    if "integrity" not in {g.get("class") for g in gates}:
        errors.append("TPL-18 at least one hard gate must be of class integrity")
    multi = verifier.get("multiplicity", {})
    if multi.get("screen_cap", 0) > 64:
        errors.append("TPL-19 screen_cap may not exceed 64 (05 MT-12)")

    fields = list((doc.get("receipts") or {}).get("fields") or [])
    if len(set(fields)) != len(fields):
        errors.append("TPL-20 receipt fields must be unique")
    missing = sorted(RECEIPT_FIELDS - set(fields))
    if missing:
        errors.append(f"TPL-20 receipts lack {missing} (CLAUDE.md invariants 4 and 5)")
    executor = lane.get("executor")
    declared = (doc.get("receipts") or {}).get("schema_version")
    if executor in RECEIPT_VERSIONS and not json_equal(declared, RECEIPT_VERSIONS[executor]):
        errors.append(
            f"TPL-20 receipts.schema_version is {declared!r}, but the {executor} writes "
            f"version {RECEIPT_VERSIONS[executor]}"
        )
    version = version_tuple(doc.get("version"))
    if version is None:
        errors.append("TPL-21 version must be MAJOR.MINOR.PATCH")
    elif doc.get("status") == "contract" and version < CONTRACT_MIN_VERSION:
        errors.append("TPL-21 a contract template targets v0.2 or later")
    return errors


def validate_template(doc, name, schema=None, workers_root=WORKERS_ROOT):
    if schema is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return ["the document is not a map"]
    errors = number_errors(doc)
    if errors:
        return errors  # every check below may then compare and add numbers safely
    errors = schema_errors(doc, schema, schema)
    if errors:
        return errors  # semantic rules assume the shape is right
    return semantic_errors(doc, name, workers_root)


def load_and_validate(directory=HERE):
    """Reads each `*.yaml` in `directory` once and validates it. Returns `(results, documents)`:
    the errors of every template, and the parsed document of every template without errors.
    `--emit` prints from `documents`, never from a second read of the file, so a file changed
    after its validation cannot reach the core unvalidated (11e, section 4)."""
    directory = pathlib.Path(directory)
    try:
        schema = json.loads((directory / "template.schema.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"template.schema.json": [f"schema: {type(error).__name__}"]}, {}
    workers_root = directory.resolve().parent / "workers"
    results, documents = {}, {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            doc = load_yaml(path)
        except (YamlError, OSError) as error:
            results[path.stem] = [f"parse: {error}"]
            continue
        results[path.stem] = validate_template(doc, path.stem, schema, workers_root)
        if not results[path.stem]:
            documents[path.stem] = doc
    return results, documents


def validate_all(directory=HERE):
    """The errors of every template in `directory`, by name."""
    return load_and_validate(directory)[0]


def canonical_json(value):
    """Sorted keys, no whitespace, UTF-8. NaN and infinity raise instead of printing."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


# ---------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------


class SelfTestError(Exception):
    pass


def check(condition, message):
    """An explicit check: `assert` disappears under `python -O`."""
    if not condition:
        raise SelfTestError(message)


def self_test(directory=HERE):
    """Every rule fires on a broken copy and stays quiet on the committed templates."""
    sample = parse_yaml(
        "a: 1\nb: -2.5e-3\nc: [x, 'y z', 3]\nd: {k: true, m: null, n: [1, 2]}\n"
        'e:\n  - name: s\n    share: 0.5\n  - plain\nf: "q # not a comment"  # comment\n'
        'g:\n- 1\n- 2\nh: "say \\" # still text"  # comment\n'
    )
    expected = {
        "a": 1, "b": -0.0025, "c": ["x", "y z", 3],
        "d": {"k": True, "m": None, "n": [1, 2]},
        "e": [{"name": "s", "share": 0.5}, "plain"], "f": "q # not a comment", "g": [1, 2],
        "h": 'say " # still text',
    }  # fmt: skip
    check(sample == expected, f"parser read {sample!r}")
    for bad in [
        "a: &x 1\n",
        "a: 1\na: 2\n",
        "a: 1\n  b: 2\n",
        "a: |\n  text\n",
        "a: [1, 2\n",
        "a: [a, b,]\n",
        "a: [a,, b]\n",
        "a: {k: 1,}\n",
        "a: 1e999\n",
        "a: [1, -1e999]\n",
        'a: "bad \\q escape"\n',
        "a: .inf\n",
        # 11e section 4: an integer of 10**400 later raised `OverflowError` in float math.
        "a: 1" + "0" * 400 + "\n",
        "a: [1, -1" + "0" * 400 + "]\n",
        "a: {k: 9223372036854775808}\n",
        # Past 4,300 digits Python 3.11+ raised `ValueError` inside `int()` itself.
        "a: " + "9" * 5000 + "\n",
        # `RecursionError` in the parser, for flow and for block nesting.
        "a: " + "[" * 3000 + "]" * 3000 + "\n",
        "a: " + "{k: " * 100 + "1" + "}" * 100 + "\n",
        "".join(" " * i + f"k{i}:\n" for i in range(600)) + " " * 600 + "k: v\n",
    ]:
        try:
            parse_yaml(bad)
        except YamlError:
            continue
        raise SelfTestError(f"parser accepted {bad[:60]!r}")
    edge = parse_yaml("a: 9223372036854775807\nb: -9223372036854775808\nc: 000000000000000000000001\n")
    check(edge == {"a": INT_MAX, "b": INT_MIN, "c": 1}, f"parser refused a 64-bit integer: {edge}")
    nested = "a: " + "[" * MAX_NESTING + "]" * MAX_NESTING + "\n"
    check(parse_yaml(nested) is not None, "parser refused nesting at the limit")

    check(json_equal(1, 1.0) and not json_equal(True, 1) and not json_equal(0, False), "json_equal")
    check(json_unique([1, True]) and not json_unique([1, 1.0]), "json_unique")
    check(version_tuple("0.10.0") > (0, 2, 0) and version_tuple("0.0.1") < (0, 2, 0), "versions")
    check(version_tuple("1" * 5000 + ".0.0") is None, "version_tuple converted a 5,000-digit part")
    check(_finite_sum([1e308, 1e308]) is None and _finite_sum([0.25, 0.75]) == 1.0, "_finite_sum")
    check(not _finite_number(10**400) and _finite_number(INT_MAX), "_finite_number")

    directory = pathlib.Path(directory)
    schema = json.loads((directory / "template.schema.json").read_text("utf-8"))
    # The schema says no more than `schema_errors` checks (11e section 4: conditional rules).
    unknown = unsupported_keywords(schema)
    check(unknown == [], f"template.schema.json uses keywords validate.py ignores: {unknown}")
    workers_root = directory.resolve().parent / "workers"
    base = load_yaml(directory / "pretrain-research.yaml")
    db = load_yaml(directory / "db-discovery.yaml")
    ml = load_yaml(directory / "classical-ml.yaml")
    for doc, name in ((base, "pretrain-research"), (db, "db-discovery"), (ml, "classical-ml")):
        errors = validate_template(doc, name, schema, workers_root)
        check(errors == [], f"{name} is not valid: {errors}")

    def broken(rule, edit, name="pretrain-research", doc=None):
        copied = copy.deepcopy(base if doc is None else doc)
        edit(copied)
        errors = validate_template(copied, name, schema, workers_root)
        check(any(rule in e for e in errors), f"{rule} did not fire: {errors}")

    def semantic(rule, edit, name="pretrain-research", doc=None):
        """The semantic rule alone, for a document built in code that skipped the schema."""
        copied = copy.deepcopy(base if doc is None else doc)
        edit(copied)
        errors = semantic_errors(copied, name, workers_root)
        check(any(rule in e for e in errors), f"{rule} did not fire without the schema: {errors}")

    fields = lambda d: d["genome"]["fields"]
    rungs = lambda d: d["action_lane"]["rungs"]
    parts = lambda d: d["verifier"]["partitions"]
    reward = lambda d: d["verifier"]["reward"]
    broken("TPL-10", lambda d: None, name="other")
    broken("TPL-11", lambda d: d["genome"]["archetypes"][0].update(share=0.9))
    broken(
        "TPL-11",
        lambda d: [a.update(role="proposer") for a in d["genome"]["archetypes"]],
    )
    broken("TPL-12", lambda d: rungs(d)[1].update(wall_seconds=10))
    broken("TPL-12", lambda d: rungs(d)[1].update(turns=3))
    # 11c: cloud budgets [400, 300, 1200] decreased and passed.
    broken(
        "TPL-12 effective cloud",
        lambda d: [r.update(wall_seconds_cloud=c) for r, c in zip(rungs(d), (400, 300, 1200))],
    )
    # A local fallback counts: rung 1 has no cloud budget, so it runs on its local 300 < 400.
    broken(
        "TPL-12 effective cloud",
        lambda d: [rungs(d)[0].update(wall_seconds_cloud=400), rungs(d)[1].pop("wall_seconds_cloud")],
    )
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar=None))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar="/opt/x"))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar="workers/../x"))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar="workers/./pretrain-runner"))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar="workers/ml-zoo"))
    broken("TPL-13", lambda d: d["action_lane"].update(sidecar="workers"))
    broken("TPL-14", lambda d: d["descriptor"]["novelty"].update(budget_us=51))
    # 11e section 4: the schema alone accepted a bucketless int_bucket axis.
    broken("axes[0]: missing required key 'buckets'", lambda d: d["descriptor"]["axes"][0].pop("buckets"))
    semantic("TPL-14", lambda d: d["descriptor"]["axes"][0].pop("buckets"))
    broken(
        "axes[0]: missing required key 'values'",
        lambda d: d["descriptor"]["axes"][0].pop("values"),
        name="classical-ml",
        doc=ml,
    )
    broken("TPL-14", lambda d: d["descriptor"]["axes"][1].update(values=["a", "b"]))
    broken(
        "TPL-14",
        lambda d: d["descriptor"]["axes"][0].update(values=["a", "a"]),
        name="classical-ml",
        doc=ml,
    )
    broken("TPL-15", lambda d: parts(d)[-1].update(share=30))
    broken("TPL-15", lambda d: parts(d)[-1].update(holder="reward"))
    # 11c: shares [sealed=5, fit=40, inner=15, sealed=40] validated with a 45% Vault.
    broken(
        "TPL-15 partition names must be unique",
        lambda d: d["verifier"].update(
            partitions=[
                {"name": "sealed_vault", "share": 5, "holder": "vault_gate"},
                {"name": "fit", "share": 40, "holder": "agents"},
                {"name": "inner_holdout", "share": 15, "holder": "reward"},
                {"name": "sealed_vault", "share": 40, "holder": "vault_gate"},
            ]
        ),
    )
    # 11d (`validate.py:490-500`): a repeated non-Vault name merged two shares in the map too.
    broken("TPL-15 partition names must be unique", lambda d: parts(d)[1].update(name="fit"))
    broken(
        "TPL-15 exactly one sealed_vault",
        lambda d: parts(d).__setitem__(-1, {"name": "validation", "share": 40, "holder": "verifier"}),
    )
    broken("TPL-16", lambda d: fields(d)["arch.n_layer"].update(default=99))
    broken("missing required key 'default'", lambda d: fields(d)["arch.n_layer"].pop("default"))
    # 11e section 4: the schema alone accepted a null numeric default. It now gives every type
    # its default's JSON type and its required properties; TPL-16 still checks without it.
    broken("arch.n_layer.default: expected integer", lambda d: fields(d)["arch.n_layer"].update(default=None))
    broken("optim.lr.default: expected number", lambda d: fields(d)["optim.lr"].update(default=None))
    semantic("TPL-16", lambda d: fields(d)["arch.n_layer"].update(default=None))
    semantic("TPL-16", lambda d: fields(d)["optim.lr"].update(default=None))
    broken("arch.n_layer.default: expected integer", lambda d: fields(d)["arch.n_layer"].update(default=True))
    broken("arch.n_layer.default: expected integer", lambda d: fields(d)["arch.n_layer"].update(default=4.5))
    broken("arch.n_layer.min: expected integer", lambda d: fields(d)["arch.n_layer"].update(min=0.5))
    broken("arch.qk_norm.default: expected boolean", lambda d: fields(d)["arch.qk_norm"].update(default=1))
    broken("arch.d_model: missing required key 'max'", lambda d: fields(d)["arch.d_model"].pop("max"))
    semantic("TPL-16", lambda d: fields(d)["arch.d_model"].pop("max"))
    broken("optim.name: missing required key 'values'", lambda d: fields(d)["optim.name"].pop("values"))
    broken(
        "data.curriculum.default.a: -1 < minimum 0",
        lambda d: fields(d)["data.curriculum"].update(default={"a": -1}),
    )
    broken(
        "x.ref.default: expected null",
        lambda d: fields(d).update({"x.ref": {"type": "ref", "source": "s", "default": 0}}),
    )
    broken(
        "x.ref: missing required key 'source'",
        lambda d: fields(d).update({"x.ref": {"type": "ref", "default": None}}),
    )
    broken("TPL-16", lambda d: fields(d)["optim.name"].update(default="sgd"))
    broken("TPL-16", lambda d: fields(d)["optim.name"].update(values=["adamw", "adamw"]))
    broken("TPL-16", lambda d: fields(d)["optim.weight_decay"].update(log=True))
    broken("TPL-16", lambda d: fields(d)["arch.qk_norm"].update(values=[True]))
    broken("TPL-16", lambda d: fields(d)["data.curriculum"].update(default={"a": 0.0}))
    broken("missing required key 'max_keys'", lambda d: fields(d)["data.curriculum"].pop("max_keys"))
    semantic("TPL-16", lambda d: fields(d)["data.curriculum"].pop("max_keys"))
    # An enum list without values and with an empty default passed (11c).
    no_values = {"type": "enum_list", "min_items": 0, "max_items": 2, "default": []}
    broken("x.list: missing required key 'values'", lambda d: fields(d).update({"x.list": no_values}))
    semantic("TPL-16", lambda d: fields(d).update({"x.list": dict(no_values)}))
    broken(
        "TPL-16",
        lambda d: fields(d).update({"x.list": {"type": "enum_list", "values": ["a", "b"],
                                               "min_items": 0, "max_items": 2,
                                               "default": ["a", "a"]}}),
    )  # fmt: skip
    # 11c: a nested curriculum weight of 1e999 parsed as infinity and passed.
    broken(
        "non-finite",
        lambda d: fields(d)["data.curriculum"].update(default={"default": float("inf")}),
    )
    # 11e section 4: two finite weights of 1e308 overflowed `math.fsum`, and an integer of 10**400
    # overflowed `math.isfinite`; both raised `OverflowError` instead of reporting an error.
    huge = {"a": 1e308, "b": 1e308}
    broken("TPL-16 genome.fields.data.curriculum: weights must have a positive finite sum",
           lambda d: fields(d)["data.curriculum"].update(default=huge))  # fmt: skip
    semantic("positive finite sum", lambda d: fields(d)["data.curriculum"].update(default=huge))
    broken("integer outside", lambda d: fields(d)["arch.n_layer"].update(default=10**400))
    broken("integer outside", lambda d: fields(d)["arch.n_layer"].update(min=-(10**400)))
    broken("integer outside", lambda d: fields(d)["data.curriculum"].update(default={"a": 10**400}))
    broken("integer outside", lambda d: parts(d)[0].update(share=10**5000))
    semantic("TPL-16", lambda d: fields(d)["arch.n_layer"].update(min=-(10**400)))
    semantic("TPL-16", lambda d: fields(d)["data.curriculum"].update(default={"a": 10**400}))
    semantic("TPL-11 archetype shares have no finite sum",
             lambda d: [a.update(share=1e308) for a in d["genome"]["archetypes"]])  # fmt: skip
    # Python 3.11+ refused `int()` of a 5,000-digit version part with `ValueError`.
    broken("TPL-21 version must be", lambda d: d.update(version="1" * 5000 + ".0.0"))
    # The same overflow from the YAML text, as `validate_all` reads a template.
    text = (directory / "pretrain-research.yaml").read_text("utf-8")
    weights_line = "default: {default: 1.0}"
    check(weights_line in text, "pretrain-research.yaml has no curriculum default to replace")
    overflowing = parse_yaml(text.replace(weights_line, "default: {a: 1e308, b: 1e308}"))
    errors = validate_template(overflowing, "pretrain-research", schema, workers_root)
    check(any("positive finite sum" in e for e in errors), f"1e308 weights from YAML: {errors}")
    broken("TPL-17", lambda d: reward(d)["penalties"].update(integrity=-0.05))
    # 11c: undeclared reward partitions and inverted component ranges passed.
    broken("TPL-17", lambda d: reward(d)["components"][0].update(range=[1, 0]))
    broken("TPL-17", lambda d: reward(d).update(partition="validation"))
    broken(
        "TPL-17",
        lambda d: reward(d).update(process={"weight": 0.2, "combine": "mean", "components": ["r_bpb"]}),
    )
    broken("TPL-17", lambda d: d["verifier"].pop("derived"), name="db-discovery", doc=db)
    broken(
        "TPL-17 the outcome weight",
        lambda d: [reward(d)["process"].update(weight=0.8), reward(d)["outcome"].update(weight=0.2)],
        name="db-discovery",
        doc=db,
    )
    broken(
        "TPL-17 process and outcome",
        lambda d: reward(d)["outcome"]["components"].pop(),
        name="db-discovery",
        doc=db,
    )
    broken(
        "TPL-15 derived",
        lambda d: d["verifier"]["derived"][0].update({"from": "fit"}),
        name="db-discovery",
        doc=db,
    )
    broken(
        "is not one of",
        lambda d: d["verifier"]["derived"][0].update({"from": "sealed_vault"}),
        name="db-discovery",
        doc=db,
    )
    # The schema already refuses it; TPL-17 repeats the rule for documents built in code.
    broken("'sealed_vault' is not one of", lambda d: reward(d).update(partition="sealed_vault"))
    vault_reward = copy.deepcopy(base)
    vault_reward["verifier"]["reward"]["partition"] = "sealed_vault"
    check(
        any("TPL-17" in e for e in semantic_errors(vault_reward, "pretrain-research", workers_root)),
        "TPL-17 did not fire on a Vault reward",
    )
    broken(
        "TPL-18",
        lambda d: [g.update({"class": "failure"}) for g in d["verifier"]["hard_gates"]],
    )
    broken("TPL-19", lambda d: d["verifier"]["multiplicity"].update(screen_cap=128))
    broken("TPL-20", lambda d: d["receipts"]["fields"].remove("split_hash"))
    # 11e section 4: the template declared receipt version 1, the runner writes version 2.
    broken("receipts.schema_version: must equal 2", lambda d: d["receipts"].update(schema_version=1))
    semantic("TPL-20 receipts.schema_version", lambda d: d["receipts"].update(schema_version=1))
    semantic("TPL-20 receipts.schema_version", lambda d: d["receipts"].update(schema_version=True))
    check(
        json_equal(base["receipts"]["schema_version"], RECEIPT_VERSIONS["pretrain_runner"]),
        "pretrain-research.yaml declares another receipt version than the runner writes",
    )
    broken("TPL-21", lambda d: d.update(status="contract", version="0.1.0"))
    # 11c: `0.0.1` passed and `0.10.0` failed, by string prefix.
    broken("TPL-21", lambda d: d.update(status="contract", version="0.0.1"))
    tenth = copy.deepcopy(base)
    tenth.update(status="contract", version="0.10.0")
    check(
        not any("TPL-21" in e for e in validate_template(tenth, "pretrain-research", schema, workers_root)),
        "TPL-21 refused 0.10.0",
    )
    # 11c: `schema_version: true` passed `const: 1`.
    broken("schema_version", lambda d: d.update(schema_version=True))
    broken("schema_version", lambda d: d["genome"].update(schema_version=True))
    broken("missing required key", lambda d: d.pop("verifier"))
    broken("unknown key", lambda d: d.update(surprise=1))
    broken("is not one of", lambda d: d["action_lane"].update(executor="shell"))

    # 11e section 4: `--emit` read the file a second time after validating it, so a file changed
    # in between printed JSON that was never validated. Here every later read of a template sees
    # a changed, invalid file; the emitted JSON must still be the document that was validated.
    real_load = load_yaml
    validated = canonical_json(real_load(directory / "pretrain-research.yaml"))
    reads = []

    def changed_after_first_read(path):
        doc = real_load(path)
        reads.append(pathlib.Path(path).stem)
        if reads.count(pathlib.Path(path).stem) > 1:
            doc["surprise"] = "written after validation"
            doc["verifier"]["reward"]["partition"] = VAULT
        return doc

    def emit_with(loader, name):
        out, err, emitted = io.StringIO(), io.StringIO(), io.StringIO()
        globals()["load_yaml"] = loader
        try:
            code = run(directory, name, out, err, emitted)
        finally:
            globals()["load_yaml"] = real_load
        return code, err.getvalue(), emitted.getvalue()

    code, err, emitted = emit_with(changed_after_first_read, "pretrain-research")
    check(code == 0, f"--emit failed: {err}")
    check(emitted == validated + "\n", "--emit printed a document other than the one it validated")
    check(
        reads.count("pretrain-research") == 1,
        f"--emit read pretrain-research.yaml {reads.count('pretrain-research')} times",
    )
    # An invalid template is never emitted, and neither is an unknown one.
    code, _, emitted = emit_with(lambda path: dict(real_load(path), surprise=1), "pretrain-research")
    check(code == 1 and emitted == "", "--emit printed an invalid template")
    code, _, emitted = emit_with(real_load, "no-such-template")
    check(code == 1 and emitted == "", "--emit printed something for an unknown template")


def run(directory, emit, out, err, emitted):
    """Validates every template in `directory` and reports on `out` and `err`. With `emit`, then
    prints the canonical JSON of that template's validated document on `emitted`. Returns the
    exit code."""
    results, documents = load_and_validate(directory)
    if not results:
        print(f"no templates in {directory}", file=err)
        return 1
    failed = 0
    for name, errors in results.items():
        print(f"{name}: {'ok' if not errors else f'{len(errors)} error(s)'}", file=out)
        for error in errors:
            print(f"  error: {error}", file=err)
        failed += bool(errors)
    print(f"{len(results)} templates, {failed} invalid", file=out)
    if failed:
        return 1
    if emit is not None:
        if emit not in documents:
            print(f"no template {emit!r}", file=err)
            return 1
        print(canonical_json(documents[emit]), file=emitted)
    return 0


def main(argv):
    emit = None
    args = []
    rest = list(argv)
    while rest:
        arg = rest.pop(0)
        if arg == "--emit":
            if not rest:
                print("usage: validate.py --emit NAME [DIR]", file=sys.stderr)
                return 2
            emit = rest.pop(0)
        elif not arg.startswith("--"):
            args.append(arg)
    directory = pathlib.Path(args[0]) if args else HERE
    # With `--emit`, stdout carries the template JSON and nothing else.
    out = sys.stderr if emit is not None else sys.stdout
    try:
        self_test(HERE)
    except (SelfTestError, YamlError, OSError, ValueError, KeyError) as error:
        print(f"self-test failed: {error}", file=sys.stderr)
        return 1
    print("self-test passed", file=out)
    if "--self-test" in argv:
        return 0
    return run(directory, emit, out, sys.stderr, sys.stdout)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
