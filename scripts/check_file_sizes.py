#!/usr/bin/env python3
"""Ratcheting production file-size guard for Plotato.

Production LOC Counting Rule (explicit contract)
------------------------------------------------
This guard measures **production lines of code (LOC)** — physical line counts
of production source files in:

- ``python/plotato/**/*.py``
- ``crates/*/src/**/*.rs``
- ``crates/plotato-wasm/src/**/*.js``

Explicitly **excluded** from production LOC:
- Any path inside ``tests/``, ``benches/``, or ``examples/`` directories
  (including ``crates/*/src/**/tests/**``).
- Dedicated test files named ``tests.rs``, ``*_tests.rs``, or ``*_test.rs``.
- Inline Rust ``#[cfg(test)]`` items (``mod tests { ... }``, test helpers, and
  ``#[cfg(test)]`` blocks are stripped before counting lines).

Enforcement Policy
------------------
1. Every **new** production file not listed in ``.github/file_size_baseline.json``
   must have ``<= 800`` production LOC (configurable via ``--max-lines``).
2. Every **grandfathered** monolith recorded in ``.github/file_size_baseline.json``
   must not exceed ``baseline_loc + grace`` (default ``--grace 0``, strict no-growth).
3. Run ``python3 scripts/check_file_sizes.py --update-baseline`` after splitting
   or shrinking monoliths to ratchet ceilings downward and remove files now
   ``<= 800`` LOC.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = REPO_ROOT / ".github" / "file_size_baseline.json"
DEFAULT_MAX_LINES = 800
DEFAULT_GRACE = 0

COUNTING_RULE = (
    "Physical production LOC across python/plotato/**/*.py, crates/*/src/**/*.rs, "
    "and crates/plotato-wasm/src/**/*.js; excludes tests/, benches/, examples/, "
    "tests.rs, *_tests.rs, *_test.rs, and inline Rust #[cfg(test)] blocks."
)

_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_EXCLUDED_DIR_NAMES = frozenset({"tests", "benches", "examples"})


@dataclass(frozen=True)
class FileSizeViolation:
    path: str
    loc: int
    limit: int
    kind: str  # "new_over_cap" | "baseline_exceeded"


def is_excluded_path(rel_posix: str) -> bool:
    """Return True if a repo-relative path is a test, bench, or example file."""
    p = Path(rel_posix)
    if any(part in _EXCLUDED_DIR_NAMES for part in p.parts[:-1]):
        return True
    name = p.name
    return name == "tests.rs" or name.endswith(("_tests.rs", "_test.rs"))


def strip_rust_cfg_test_lines(src: str) -> str:
    """Remove inline Rust `#[cfg(test)]` items (modules/functions/impls) accurately."""
    out: list[str] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _CFG_TEST_RE.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        # Backtrack to the start of the `#[cfg(test)]` line so no blank ghost line remains.
        line_start = src.rfind("\n", pos, m.start())
        cut_start = line_start + 1 if line_start != -1 else m.start()
        out.append(src[pos:cut_start])
        i = m.end()
        in_str: str | None = None
        in_line_comment = False
        in_block_comment = 0
        # Advance through any stacked attributes and item signature until `;` or `{ ... }`.
        while i < n:
            ch = src[i]
            if in_line_comment:
                if ch == "\n":
                    in_line_comment = False
                i += 1
                continue
            if in_block_comment > 0:
                if ch == "/" and i + 1 < n and src[i + 1] == "*":
                    in_block_comment += 1
                    i += 2
                    continue
                if ch == "*" and i + 1 < n and src[i + 1] == "/":
                    in_block_comment -= 1
                    i += 2
                    continue
                i += 1
                continue
            if in_str is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "/" and i + 1 < n and src[i + 1] == "/":
                in_line_comment = True
                i += 2
                continue
            if ch == "/" and i + 1 < n and src[i + 1] == "*":
                in_block_comment = 1
                i += 2
                continue
            if ch == '"':
                in_str = '"'
                i += 1
                continue
            if ch == ";":
                i += 1
                if i < n and src[i] == "\n":
                    i += 1
                break
            if ch == "{":
                depth = 1
                i += 1
                while i < n and depth > 0:
                    c2 = src[i]
                    if in_line_comment:
                        if c2 == "\n":
                            in_line_comment = False
                        i += 1
                        continue
                    if in_block_comment > 0:
                        if c2 == "/" and i + 1 < n and src[i + 1] == "*":
                            in_block_comment += 1
                            i += 2
                            continue
                        if c2 == "*" and i + 1 < n and src[i + 1] == "/":
                            in_block_comment -= 1
                            i += 2
                            continue
                        i += 1
                        continue
                    if in_str is not None:
                        if c2 == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if c2 == in_str:
                            in_str = None
                        i += 1
                        continue
                    if c2 == "/" and i + 1 < n and src[i + 1] == "/":
                        in_line_comment = True
                        i += 2
                        continue
                    if c2 == "/" and i + 1 < n and src[i + 1] == "*":
                        in_block_comment = 1
                        i += 2
                        continue
                    if c2 == '"':
                        in_str = '"'
                    elif c2 == "{":
                        depth += 1
                    elif c2 == "}":
                        depth -= 1
                    i += 1
                if i < n and src[i] == "\n":
                    i += 1
                break
            i += 1
        pos = i
    return "".join(out)


def count_production_loc(path: Path) -> int:
    """Count physical production LOC for a Python, Rust, or JS source file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".rs":
        text = strip_rust_cfg_test_lines(text)
    if not text:
        return 0
    return len(text.splitlines())


def iter_scoped_production_files(repo_root: Path) -> list[Path]:
    """Collect all in-scope production files in deterministic sorted order."""
    files: set[Path] = set()

    py_root = repo_root / "python" / "plotato"
    if py_root.is_dir():
        for p in py_root.rglob("*.py"):
            rel = p.relative_to(repo_root).as_posix()
            if not is_excluded_path(rel):
                files.add(p)

    crates_root = repo_root / "crates"
    if crates_root.is_dir():
        for crate_dir in sorted(crates_root.iterdir()):
            src_dir = crate_dir / "src"
            if not src_dir.is_dir():
                continue
            for p in src_dir.rglob("*.rs"):
                rel = p.relative_to(repo_root).as_posix()
                if not is_excluded_path(rel):
                    files.add(p)

    wasm_src = repo_root / "crates" / "plotato-wasm" / "src"
    if wasm_src.is_dir():
        for p in wasm_src.rglob("*.js"):
            rel = p.relative_to(repo_root).as_posix()
            if not is_excluded_path(rel):
                files.add(p)

    return sorted(files, key=lambda p: p.relative_to(repo_root).as_posix())


def measure_all_production_files(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, int]:
    """Return `{repo_rel_posix: production_loc}` for all scoped production files."""
    counts: dict[str, int] = {}
    for path in iter_scoped_production_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        if filter_paths is not None and rel not in filter_paths:
            continue
        counts[rel] = count_production_loc(path)
    return counts


def build_baseline_payload(
    counts: dict[str, int],
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    existing_baseline: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a ratcheted baseline payload keeping only files > `max_lines`.

    When `existing_baseline` is provided, each grandfathered file's ceiling is
    ratcheted downward (`min(old_cap, current_loc)`) so `--update-baseline`
    never silently inflates an existing cap.
    """
    files_over: dict[str, int] = {}
    for rel, loc in sorted(counts.items()):
        if loc > max_lines:
            if existing_baseline and rel in existing_baseline:
                files_over[rel] = min(existing_baseline[rel], loc)
            else:
                files_over[rel] = loc

    by_lang = {
        "python": sum(1 for p in files_over if p.endswith(".py")),
        "rust": sum(1 for p in files_over if p.endswith(".rs")),
        "js": sum(1 for p in files_over if p.endswith(".js")),
    }
    return {
        "schema_version": 1,
        "max_lines": max_lines,
        "counting_rule": COUNTING_RULE,
        "summary": {
            "total_grandfathered": len(files_over),
            **by_lang,
        },
        "files": files_over,
    }


def evaluate_file_sizes(
    counts: dict[str, int],
    baseline_files: dict[str, int],
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    grace: int = DEFAULT_GRACE,
    check_ratchet: bool = True,
) -> tuple[list[FileSizeViolation], list[str]]:
    """Evaluate measured LOC against `max_lines` and grandfathered `baseline_files`.

    Returns `(violations, ratchetable_paths)`.
    """
    violations: list[FileSizeViolation] = []
    ratchetable: list[str] = []

    for rel, loc in sorted(counts.items()):
        if rel in baseline_files:
            cap = baseline_files[rel]
            allowed = cap + grace
            if loc > allowed:
                violations.append(
                    FileSizeViolation(
                        path=rel,
                        loc=loc,
                        limit=allowed,
                        kind="baseline_exceeded",
                    )
                )
            elif loc < cap:
                ratchetable.append(rel)
        elif loc > max_lines:
            violations.append(
                FileSizeViolation(
                    path=rel,
                    loc=loc,
                    limit=max_lines,
                    kind="new_over_cap",
                )
            )

    if check_ratchet:
        for rel in sorted(baseline_files):
            if rel not in counts:
                ratchetable.append(rel)

    return violations, sorted(set(ratchetable))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ratcheting production LOC file-size guard for Plotato."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to file-size baseline JSON (default: <repo-root>/.github/file_size_baseline.json).",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=DEFAULT_MAX_LINES,
        help=f"Hard production LOC cap for all new files (default: {DEFAULT_MAX_LINES}).",
    )
    parser.add_argument(
        "--grace",
        type=int,
        default=DEFAULT_GRACE,
        help=f"Allowed LOC growth above grandfathered baseline ceilings (default: {DEFAULT_GRACE}).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write/ratchet the baseline JSON from current production LOC counts.",
    )
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help="Optional repo-relative file paths to restrict checks to.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print machine-readable JSON summary.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    baseline_path = args.baseline or (repo_root / ".github" / "file_size_baseline.json")

    t0 = time.monotonic()
    filter_paths = set(args.paths) if args.paths else None
    counts = measure_all_production_files(repo_root, filter_paths=filter_paths)
    elapsed = time.monotonic() - t0

    if args.update_baseline:
        if filter_paths is not None:
            print(
                "ERROR: --update-baseline cannot be combined with --paths.",
                file=sys.stderr,
            )
            return 1
        existing_files: dict[str, int] | None = None
        if baseline_path.exists():
            raw = json.loads(baseline_path.read_text(encoding="utf-8"))
            existing_files = {str(k): int(v) for k, v in raw.get("files", {}).items()}
        payload = build_baseline_payload(
            counts,
            max_lines=args.max_lines,
            existing_baseline=existing_files,
        )
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(
            json.dumps(payload, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        s = payload["summary"]
        rel_out = (
            baseline_path.relative_to(repo_root)
            if baseline_path.is_relative_to(repo_root)
            else baseline_path
        )
        print(
            f"Updated {rel_out} ({s['total_grandfathered']} grandfathered files: "
            f"{s['rust']} Rust, {s['python']} Python, {s['js']} JS; "
            f"max_lines={args.max_lines}) in {elapsed:.2f}s."
        )
        return 0

    if not baseline_path.exists():
        print(
            f"ERROR: Baseline file {baseline_path} does not exist. "
            "Run `python3 scripts/check_file_sizes.py --update-baseline` first.",
            file=sys.stderr,
        )
        return 1

    raw_base = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_files = {str(k): int(v) for k, v in raw_base.get("files", {}).items()}
    max_lines = args.max_lines

    violations, ratchetable = evaluate_file_sizes(
        counts,
        baseline_files,
        max_lines=max_lines,
        grace=args.grace,
        check_ratchet=filter_paths is None,
    )

    if args.emit_json:
        print(
            json.dumps(
                {
                    "ok": len(violations) == 0,
                    "elapsed_s": round(elapsed, 4),
                    "files_checked": len(counts),
                    "grandfathered_count": len(baseline_files),
                    "max_lines": max_lines,
                    "grace": args.grace,
                    "violation_count": len(violations),
                    "violations": [
                        {
                            "path": v.path,
                            "loc": v.loc,
                            "limit": v.limit,
                            "kind": v.kind,
                        }
                        for v in violations
                    ],
                    "ratchetable_count": len(ratchetable),
                },
                indent=2,
            )
        )
        return 1 if violations else 0

    if violations:
        print(
            f"File-size guard FAILED ({len(violations)} violation(s) in {elapsed:.2f}s; "
            f"new-file cap <= {max_lines} prod LOC, grace=+{args.grace}):",
            file=sys.stderr,
        )
        for v in violations:
            if v.kind == "new_over_cap":
                print(
                    f"  - [NEW > {v.limit}] {v.path}: {v.loc} production LOC "
                    f"(split into <= {v.limit}-LOC modules)",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  - [EXCEEDED CAP {v.limit}] {v.path}: {v.loc} production LOC "
                    f"(+{v.loc - v.limit} over grandfathered ceiling)",
                    file=sys.stderr,
                )
        return 1

    msg = (
        f"File-size guard PASSED in {elapsed:.2f}s: "
        f"{len(counts)} production files checked "
        f"(cap <= {max_lines} LOC for new files, {len(baseline_files)} grandfathered, "
        f"grace=+{args.grace})."
    )
    if ratchetable:
        msg += (
            f" {len(ratchetable)} grandfathered file(s) shrank or were removed -- run "
            "`python3 scripts/check_file_sizes.py --update-baseline` to ratchet ceilings down."
        )
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
