#!/usr/bin/env python3
"""Keeps `docs/sdlc/03-CRATE-CONTRACTS.md` and the workspace identical.

A block in `03` that follows a line with its path in bold is the content of that file.

    contracts.py extract   write every block to its path
    contracts.py check     fail if a file differs from its block, or if a signature from
                           section 5 is missing in its crate
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "docs/sdlc/03-CRATE-CONTRACTS.md"
FILE_BLOCK = re.compile(
    r"^\*\*`([^`\n]+)`\*\*\n\n```\w+\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
SURFACE = re.compile(
    r"^### 5\.\d+ `(localrsi-[\w-]+)`\n\n```rust\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
# Public items of a surface block, up to the body or the closing semicolon.
ITEM = re.compile(
    r"^\s*pub (?:async |const )*(?:fn|struct|enum|trait|const|mod|type)\b[^;{]*",
    re.MULTILINE,
)


def file_blocks(text: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    for path, body in FILE_BLOCK.findall(text):
        if path in blocks:
            raise SystemExit(f"{path}: two blocks in {SPEC.name}")
        blocks[path] = body
    return blocks


def squash(code: str) -> str:
    """Rust text without comments, layout or trailing commas. A stub may name a parameter it does
    not use yet `_name`."""
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"\b_(?=[a-z]\w*\s*:)", "", code)
    return re.sub(r",(?=[)}\]>])", "", re.sub(r"\s+", "", code))


def missing_items(text: str) -> list[str]:
    problems = []
    for crate, body in SURFACE.findall(text):
        sources = sorted((ROOT / "crates" / crate / "src").rglob("*.rs"))
        code = squash("\n".join(path.read_text() for path in sources))
        for item in ITEM.findall(re.sub(r"//[^\n]*", "", body)):
            if squash(item) not in code:
                problems.append(f"{crate}: not found: {' '.join(item.split())}")
    return problems


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in {"extract", "check"}:
        print(__doc__)
        return 2
    text = SPEC.read_text()
    blocks = file_blocks(text)
    if mode == "extract":
        for path, body in blocks.items():
            target = ROOT / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        print(f"wrote {len(blocks)} files")
        return 0
    problems = [
        f"{path}: differs from its block in {SPEC.name}"
        for path, body in blocks.items()
        if not (ROOT / path).is_file() or (ROOT / path).read_text() != body
    ]
    problems += missing_items(text)
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{len(blocks)} contract files checked, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
