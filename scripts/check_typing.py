#!/usr/bin/env python3
"""Ratcheting static type-checking gate for Plotato using Pyright.

Enforces two invariants:
1. Strictly typed core modules (``python/plotato/_typing.py``,
   ``python/plotato/_typing_protocols.py``, ``python/plotato/typing.py``,
   ``python/plotato/errors.py``, ``python/plotato/_plotato.pyi``, and
   ``tests/python/test_typing_ergonomics.py``) must maintain **0 errors** at
   all times.
2. All other files under ``python/plotato/`` must incur **0 regressions**
   against the per-file, per-rule error ceilings stored in
   ``.github/typing_baseline.json``.

As Wave 2 typing PRs eliminate legacy errors, run ``--update-baseline`` to
ratchet ``.github/typing_baseline.json`` downward toward zero.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = REPO_ROOT / ".github" / "typing_baseline.json"
DEFAULT_TARGETS = (
    "python/plotato",
    "tests/python/test_typing_ergonomics.py",
)
CORE_STRICT_PATHS: frozenset[str] = frozenset(
    {
        "python/plotato/_typing.py",
        "python/plotato/_typing_protocols.py",
        "python/plotato/typing.py",
        "python/plotato/errors.py",
        "python/plotato/_plotato.pyi",
        "tests/python/test_typing_ergonomics.py",
    }
)


def _find_pyright_cmd() -> list[str]:
    """Locate an executable Pyright command (native, uvx, or npx)."""
    pyright_bin = shutil.which("pyright")
    if pyright_bin:
        return [pyright_bin]
    uvx_bin = shutil.which("uvx")
    if uvx_bin:
        return [uvx_bin, "pyright"]
    npx_bin = shutil.which("npx")
    if npx_bin:
        return [npx_bin, "--yes", "pyright"]
    raise FileNotFoundError(
        "Could not find `pyright`, `uvx`, or `npx` on PATH. "
        "Install pyright (`pip install pyright`) or uv (`uvx pyright`)."
    )


def _normalize_rel_path(raw_path: str, repo_root: Path) -> str:
    p = Path(raw_path)
    try:
        return p.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def run_pyright(
    repo_root: Path,
    targets: list[str],
    *,
    python_path: str | None = None,
) -> dict[str, Any]:
    """Invoke ``pyright --outputjson`` and return the parsed JSON report."""
    cmd = _find_pyright_cmd()
    cmd.extend(["--outputjson", "--project", str(repo_root / "pyproject.toml")])
    if python_path:
        cmd.extend(["--pythonpath", python_path])
    cmd.extend(targets)

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(
            f"Pyright produced no JSON output (exit={proc.returncode}):\n{proc.stderr}"
        )
    # Strip any non-JSON prefix (e.g., uvx/npx preamble lines) before first '{'
    brace_idx = stdout.find("{")
    if brace_idx < 0:
        raise RuntimeError(
            f"Unexpected pyright output (exit={proc.returncode}):\n{stdout}\n{proc.stderr}"
        )
    return json.loads(stdout[brace_idx:])


def collect_error_counts(
    report: dict[str, Any],
    repo_root: Path,
) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    """Extract per-file, per-rule error counts and raw error diagnostics."""
    by_file: dict[str, Counter[str]] = defaultdict(Counter)
    errors: list[dict[str, Any]] = []
    for diag in report.get("generalDiagnostics", []):
        if diag.get("severity") != "error":
            continue
        rel = _normalize_rel_path(str(diag.get("file", "")), repo_root)
        rule = str(diag.get("rule") or "general")
        by_file[rel][rule] += 1
        line = int(diag.get("range", {}).get("start", {}).get("line", 0)) + 1
        errors.append(
            {
                "file": rel,
                "line": line,
                "rule": rule,
                "message": str(diag.get("message", "")).splitlines()[0],
            }
        )
    sorted_files = {
        rel: dict(sorted(counts.items())) for rel, counts in sorted(by_file.items())
    }
    return sorted_files, errors


def build_baseline_payload(
    by_file: dict[str, dict[str, int]],
    *,
    pyright_version: str = "",
) -> dict[str, Any]:
    """Build deterministic JSON baseline payload."""
    by_rule: Counter[str] = Counter()
    total = 0
    for rule_map in by_file.values():
        for rule, cnt in rule_map.items():
            by_rule[rule] += cnt
            total += cnt
    return {
        "schema_version": 1,
        "pyright_version": pyright_version,
        "core_strict_paths": sorted(CORE_STRICT_PATHS),
        "counts": {
            "total": total,
            "files_with_errors": len(by_file),
            "by_rule": dict(sorted(by_rule.items())),
        },
        "files": by_file,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ratcheting Pyright static typing gate for Plotato."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Path to typing baseline JSON (default: .github/typing_baseline.json).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write current Pyright error counts to the baseline JSON file.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any Pyright error regardless of baseline.",
    )
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help="Optional repo-relative file or directory paths to check.",
    )
    parser.add_argument(
        "--pythonpath",
        default=sys.executable,
        help="Python interpreter path passed to Pyright (default: current interpreter).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable summary JSON.",
    )
    args = parser.parse_args(argv)

    if args.paths:
        targets = [p for p in args.paths if (REPO_ROOT / p).exists()]
        if not targets:
            print("ERROR: None of the provided --paths exist.", file=sys.stderr)
            return 1
    else:
        targets = [p for p in DEFAULT_TARGETS if (REPO_ROOT / p).exists()]

    t0 = time.monotonic()
    try:
        report = run_pyright(REPO_ROOT, targets, python_path=args.pythonpath or None)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - t0

    by_file, errors = collect_error_counts(report, REPO_ROOT)
    total_errors = sum(sum(r.values()) for r in by_file.values())
    pyright_version = str(report.get("version", ""))

    # Core strictly typed modules must ALWAYS have 0 errors (even on --update-baseline)
    core_errors = [e for e in errors if e["file"] in CORE_STRICT_PATHS]

    if args.update_baseline:
        if core_errors:
            print(
                f"ERROR: Cannot update baseline while {len(core_errors)} error(s) "
                "exist in strictly typed core files:",
                file=sys.stderr,
            )
            for err in core_errors[:25]:
                print(
                    f"  - {err['file']}:{err['line']} [{err['rule']}] {err['message']}",
                    file=sys.stderr,
                )
            return 1
        payload = build_baseline_payload(by_file, pyright_version=pyright_version)
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rel_base = (
            args.baseline.relative_to(REPO_ROOT)
            if args.baseline.is_relative_to(REPO_ROOT)
            else args.baseline
        )
        print(
            f"Updated {rel_base} with {payload['counts']['total']} baseline errors "
            f"across {payload['counts']['files_with_errors']} files in {elapsed:.2f}s."
        )
        return 0

    baseline_files: dict[str, dict[str, int]] = {}
    if not args.strict:
        if not args.baseline.exists():
            print(
                f"ERROR: Baseline file {args.baseline} does not exist. "
                "Run `python3 scripts/check_typing.py --update-baseline` first.",
                file=sys.stderr,
            )
            return 1
        raw_base = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline_files = {
            str(k): {str(rk): int(rv) for rk, rv in v.items()}
            for k, v in raw_base.get("files", {}).items()
        }

    regressions: list[tuple[str, str, int, int]] = []
    for rel, rule_map in sorted(by_file.items()):
        for rule, cur_cnt in sorted(rule_map.items()):
            base_cnt = (
                0
                if (args.strict or rel in CORE_STRICT_PATHS)
                else baseline_files.get(rel, {}).get(rule, 0)
            )
            if cur_cnt > base_cnt:
                regressions.append((rel, rule, base_cnt, cur_cnt))

    resolved_count = 0
    if not args.strict and not args.paths:
        for rel, base_rules in baseline_files.items():
            cur_rules = by_file.get(rel, {})
            for rule, base_cnt in base_rules.items():
                cur_cnt = cur_rules.get(rule, 0)
                if cur_cnt < base_cnt:
                    resolved_count += base_cnt - cur_cnt

    if args.emit_json:
        print(
            json.dumps(
                {
                    "elapsed_s": round(elapsed, 3),
                    "pyright_version": pyright_version,
                    "total_errors": total_errors,
                    "core_errors": len(core_errors),
                    "regressions": [
                        {
                            "file": rel,
                            "rule": rule,
                            "baseline": base_cnt,
                            "current": cur_cnt,
                        }
                        for rel, rule, base_cnt, cur_cnt in regressions
                    ],
                    "resolved": resolved_count,
                },
                indent=2,
            )
        )
        return 1 if regressions else 0

    if regressions:
        reg_delta = sum(cur - base for _, _, base, cur in regressions)
        print(
            f"Typing gate FAILED ({reg_delta} new/regressed error(s) across "
            f"{len(regressions)} file/rule bucket(s) in {elapsed:.2f}s):",
            file=sys.stderr,
        )
        reg_pairs = {(rel, rule) for rel, rule, _, _ in regressions}
        for rel, rule, base_cnt, cur_cnt in regressions[:30]:
            tag = " [CORE STRICT]" if rel in CORE_STRICT_PATHS else ""
            print(
                f"  - {rel} [{rule}]{tag}: {base_cnt} -> {cur_cnt} (+{cur_cnt - base_cnt})",
                file=sys.stderr,
            )
        sample_errs = [e for e in errors if (e["file"], e["rule"]) in reg_pairs]
        if sample_errs:
            print("\nSample diagnostics:", file=sys.stderr)
            for err in sample_errs[:25]:
                print(
                    f"  {err['file']}:{err['line']} [{err['rule']}] {err['message']}",
                    file=sys.stderr,
                )
        return 1

    msg = (
        f"Typing gate PASSED in {elapsed:.2f}s "
        f"(0 core errors; 0 regressions; {total_errors} tracked baseline errors)."
    )
    if resolved_count > 0:
        msg += (
            f" {resolved_count} baseline error(s) cleared -- run "
            "`python3 scripts/check_typing.py --update-baseline` to ratchet the baseline down."
        )
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
