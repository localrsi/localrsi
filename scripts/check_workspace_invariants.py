#!/usr/bin/env python3
"""Workspace guards: crate graph (02, ARC-04), banned Rust imports and the banned trainer.

    python3 scripts/check_workspace_invariants.py [--self-test]

Uses `cargo metadata` and the standard library only. Prints every violation and exits 1 if there
is one.
"""

import io
import json
import pathlib
import re
import subprocess
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parent.parent
PREFIX = "localrsi-"

# 02, section 3.1. Direct edges; 28 in total.
EDGES = {
    "types": [],
    "redact": ["types"],
    "sql-vault": ["types"],
    "verifier": ["types"],
    "sandbox": ["types"],
    "probe": ["types"],
    "tui": ["types"],
    "data-fabric": ["types", "redact", "sql-vault"],
    "inference": ["types", "redact"],
    "specialize": ["types"],
    "cluster": ["types"],
    "swarm": ["types", "redact", "sql-vault"],
    "cli": [
        "types", "redact", "sql-vault", "data-fabric", "sandbox", "verifier",
        "probe", "inference", "swarm", "specialize", "cluster", "tui",
    ],
}  # fmt: skip
CRATES, EDGE_COUNT = 13, 28

# ARC-04: no path at all, direct or not.
FORBIDDEN = [
    ("swarm", "inference"),
    ("verifier", "sql-vault"),
    ("specialize", "sql-vault"),
    ("inference", "sql-vault"),
    ("cluster", "sql-vault"),
    ("verifier", "data-fabric"),
    ("cluster", "data-fabric"),
    ("tui", "data-fabric"),
]


def graph(metadata):
    """Edges between workspace members, of every dependency kind."""
    members = {
        p["name"]
        for p in metadata["packages"]
        if p["id"] in metadata["workspace_members"]
    }
    short = lambda name: name.removeprefix(PREFIX)
    return {
        short(p["name"]): sorted(
            {short(d["name"]) for d in p["dependencies"] if d["name"] in members}
        )
        for p in metadata["packages"]
        if p["name"] in members
    }


def reachable(edges, start):
    seen, stack = set(), list(edges.get(start, []))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(edges.get(node, []))
    return seen


def check_graph(edges):
    errors = []
    count = sum(len(targets) for targets in edges.values())
    if len(edges) != CRATES:
        errors.append(f"graph: {len(edges)} crates, expected {CRATES}")
    if count != EDGE_COUNT:
        errors.append(f"graph: {count} internal edges, expected {EDGE_COUNT}")
    for crate in sorted(edges.keys() | EDGES.keys()):
        have, want = set(edges.get(crate, [])), set(EDGES.get(crate, []))
        errors += [
            f"graph: {crate} -> {t} is not in 02 section 3.1"
            for t in sorted(have - want)
        ]
        errors += [f"graph: {crate} -> {t} is missing" for t in sorted(want - have)]
    errors += [
        f"graph: {c} is on a cycle" for c in sorted(edges) if c in reachable(edges, c)
    ]
    errors += [
        f"graph: forbidden path {a} -> {b}"
        for a, b in FORBIDDEN
        if b in reachable(edges, a)
    ]
    return errors


def rust_code(text):
    """`text` without comments and literals. Rust block comments nest."""
    out, i, n = [], 0, len(text)
    raw = re.compile(r'b?r(#*)"')
    char = re.compile(r"b?'(\\(x..|u\{[^}]*\}|.)|[^\\'])'")
    while i < n:
        if text.startswith("//", i):
            i = text.find("\n", i)
            i = n if i < 0 else i
        elif text.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                step = {"/*": 1, "*/": -1}.get(text[i : i + 2], 0)
                depth += step
                i += 2 if step else 1
            out.append(" ")
        elif (m := raw.match(text, i)) and not (
            i and (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            end = text.find('"' + m[1], m.end())
            i = n if end < 0 else end + 1 + len(m[1])
        elif text[i] == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i += 1
        elif m := char.match(text, i):
            i = m.end()
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def check_statrs(text):
    """`statrs::stats_tests` in any spelling, also inside `use statrs::{...}` or after a rename."""
    code = rust_code(text)
    if re.search(r"\bstatrs\b", code) and re.search(r"\bstats_tests\b", code):
        return [
            "`statrs::stats_tests` is banned: its p-values are wrong or underflow (05, section 2)"
        ]
    if re.search(r"\bstatrs\s*(::\s*\*|::\s*\{[^;]*\*|\s+as\b)", code):
        return ["glob import or rename of `statrs` hides `stats_tests`"]
    return []


def check_trainer(text):
    """`GRPOTrainer` as a name or attribute. Comments and strings may explain the ban."""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        found = any(
            t.type == tokenize.NAME and t.string == "GRPOTrainer" for t in tokens
        )
    except (tokenize.TokenError, SyntaxError):
        found = "GRPOTrainer" in text
    return ["`GRPOTrainer` is banned (05, TR-32)"] if found else []


def check_files(root):
    errors, counts = [], []
    for folder, pattern, check in [
        ("crates", "*.rs", check_statrs),
        ("workers/rlvr-mlx", "*.py", check_trainer),
    ]:
        skipped = {"target", ".venv", "node_modules"}
        files = [
            path
            for path in sorted((root / folder).rglob(pattern))
            if not skipped & set(path.relative_to(root).parts)
        ]
        counts.append(f"{len(files)} files in {folder}")
        for path in files:
            text = path.read_text(encoding="utf-8")
            errors += [f"{path.relative_to(root)}: {error}" for error in check(text)]
    return errors, counts


def self_test():
    """Every guard must fire on a violation and stay quiet on its near misses."""
    assert check_graph(EDGES) == []
    bad = {
        **EDGES,
        "swarm": [*EDGES["swarm"], "specialize"],
        "specialize": ["types", "inference"],
    }
    assert any("forbidden path swarm -> inference" in e for e in check_graph(bad))
    assert any("30 internal edges" in e for e in check_graph(bad))
    assert any("cycle" in e for e in check_graph({**EDGES, "types": ["cli"]}))
    assert any(
        "12 crates" in e
        for e in check_graph({k: v for k, v in EDGES.items() if k != "tui"})
    )
    for text in [
        "use statrs::stats_tests::fisher;",
        "use statrs::{\n  distribution::Normal,\n  stats_tests::mannwhitneyu,\n};",
        "let c = '\"'; statrs :: stats_tests::f()",
        'let s = r#"a " b"#; use statrs::stats_tests;',
        "use statrs::*;",
        "use statrs as s;",
    ]:
        assert check_statrs(text), text
    for text in [
        "// statrs::stats_tests is banned\nuse statrs::distribution::Normal;",
        "/* a /* statrs::stats_tests */ b */ use statrs::distribution::Normal;",
        'const X: &str = "statrs::stats_tests";',
        "fn f<'a>(x: &'a str) {} use statrs::distribution::{Normal, StudentsT};",
    ]:
        assert not check_statrs(text), text
    assert check_trainer("from mlx_tune import GRPOTrainer\n")
    assert check_trainer("import mlx_tune\nmlx_tune.GRPOTrainer()\n")
    assert not check_trainer("# never GRPOTrainer\nx = 'GRPOTrainer'\n")
    print("self-test passed")


def main():
    self_test()
    if "--self-test" in sys.argv[1:]:
        return 0
    metadata = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    edges = graph(json.loads(metadata))
    errors, counts = check_files(ROOT)
    errors = check_graph(edges) + errors
    total = sum(map(len, edges.values()))
    print(
        f"{len(edges)} crates, {total} internal edges, {len(FORBIDDEN)} forbidden paths checked"
    )
    print("; ".join(counts))
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    print("FAILED" if errors else "ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
