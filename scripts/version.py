#!/usr/bin/env python3
"""Single-source version checker and bumper for Plotato.

Keeps all workspace manifests, package metadata, and citation files in sync:
  - Cargo.toml ([workspace.package] and internal [workspace.dependencies])
  - crates/*/Cargo.toml (must inherit version.workspace = true or match)
  - Cargo.lock (optional --check-lock verification / automatic refresh on bump)
  - pyproject.toml ([project].version)
  - julia/Project.toml (version)
  - r/DESCRIPTION (Version)
  - packages/plotato-wasm/package.json (version)
  - CITATION.cff (version and date-released)
  - website/package.json (version)
  - README.md (BibTeX citation synced from CITATION.cff)

Usage:
  python3 scripts/version.py check [--tag v0.4.0] [--check-lock]
  python3 scripts/version.py --check [--tag v0.4.0] [--check-lock]
  python3 scripts/version.py bump 0.5.0 [--date YYYY-MM-DD] [--no-lock]
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent

SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


def validate_semver(version: str) -> str:
    v = version.strip()
    if not SEMVER_RE.match(v):
        raise ValueError(f"Invalid SemVer version: {version!r} (expected e.g. '0.5.0')")
    return v


def normalize_tag(tag: str) -> str:
    t = tag.strip()
    if not t.startswith("v"):
        raise ValueError(f"Release tag must start with 'v': {tag!r}")
    return validate_semver(t[1:])


def collect_versions(root: Path) -> list[tuple[str, str]]:
    """Return (source_label, version_string) pairs for every manifest in root."""
    entries: list[tuple[str, str]] = []

    cargo_path = root / "Cargo.toml"
    cargo_data = tomllib.loads(cargo_path.read_text(encoding="utf-8"))
    ws_version = cargo_data.get("workspace", {}).get("package", {}).get("version")
    entries.append(("Cargo.toml [workspace.package]", str(ws_version or "<missing>")))

    ws_deps = cargo_data.get("workspace", {}).get("dependencies", {})
    for dep_name, dep_spec in ws_deps.items():
        if isinstance(dep_spec, dict) and str(dep_spec.get("path", "")).startswith(
            "crates/"
        ):
            entries.append(
                (
                    f"Cargo.toml [workspace.dependencies].{dep_name}",
                    str(dep_spec.get("version") or "<missing>"),
                )
            )

    for crate_toml in sorted((root / "crates").glob("*/Cargo.toml")):
        cdata = tomllib.loads(crate_toml.read_text(encoding="utf-8"))
        pkg_ver = cdata.get("package", {}).get("version")
        rel = crate_toml.relative_to(root).as_posix()
        if isinstance(pkg_ver, dict) and pkg_ver.get("workspace") is True:
            entries.append((rel, str(ws_version or "<missing>")))
        else:
            entries.append((rel, str(pkg_ver or "<missing>")))

    pyproject_path = root / "pyproject.toml"
    py_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    entries.append(
        (
            "pyproject.toml [project]",
            str(py_data.get("project", {}).get("version") or "<missing>"),
        )
    )

    julia_path = root / "julia" / "Project.toml"
    julia_data = tomllib.loads(julia_path.read_text(encoding="utf-8"))
    entries.append(
        ("julia/Project.toml", str(julia_data.get("version") or "<missing>"))
    )

    r_desc_path = root / "r" / "DESCRIPTION"
    r_desc_text = r_desc_path.read_text(encoding="utf-8")
    r_match = re.search(r"^Version:\s*([^\s#]+)\s*$", r_desc_text, flags=re.MULTILINE)
    entries.append(
        ("r/DESCRIPTION", r_match.group(1).strip() if r_match else "<missing>")
    )

    wasm_pkg_path = root / "packages" / "plotato-wasm" / "package.json"
    wasm_pkg_json = json.loads(wasm_pkg_path.read_text(encoding="utf-8"))
    entries.append(
        (
            "packages/plotato-wasm/package.json",
            str(wasm_pkg_json.get("version") or "<missing>"),
        )
    )

    cff_path = root / "CITATION.cff"
    cff_text = cff_path.read_text(encoding="utf-8")
    m = re.search(r'^version:\s*"?([^"\n#]+?)"?\s*$', cff_text, flags=re.MULTILINE)
    entries.append(("CITATION.cff", m.group(1).strip() if m else "<missing>"))

    pkg_json_path = root / "website" / "package.json"
    pkg_json = json.loads(pkg_json_path.read_text(encoding="utf-8"))
    entries.append(
        ("website/package.json", str(pkg_json.get("version") or "<missing>"))
    )

    return entries


def check_versions(
    root: Path,
    tag: str | None = None,
    check_lock: bool = False,
    check_citation: bool = True,
) -> int:
    expected: str | None = None
    if tag is not None:
        try:
            expected = normalize_tag(tag)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    entries = collect_versions(root)
    if expected is None:
        expected = entries[0][1]

    try:
        validate_semver(expected)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mismatches = [(src, ver) for src, ver in entries if ver != expected]

    if mismatches:
        print(
            f"ERROR: Version mismatch detected (expected {expected}):", file=sys.stderr
        )
        width = max(len(src) for src, _ in entries)
        for src, ver in entries:
            marker = "OK  " if ver == expected else "DIFF"
            print(f"  [{marker}] {src:<{width}}  {ver}", file=sys.stderr)
        print(
            f"\nRun: python3 scripts/version.py bump {expected}",
            file=sys.stderr,
        )
        return 1

    if check_citation:
        sync_script = root / "website" / "scripts" / "sync_citation.py"
        if sync_script.is_file():
            proc = subprocess.run(
                [sys.executable, str(sync_script), "--check"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(
                    "ERROR: README.md BibTeX citation is out of sync with CITATION.cff.",
                    file=sys.stderr,
                )
                if proc.stdout:
                    print(proc.stdout.strip(), file=sys.stderr)
                if proc.stderr:
                    print(proc.stderr.strip(), file=sys.stderr)
                print(
                    "Run: python3 website/scripts/sync_citation.py --write",
                    file=sys.stderr,
                )
                return 1

    if check_lock:
        proc = subprocess.run(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print("ERROR: Cargo.lock is out of sync with Cargo.toml.", file=sys.stderr)
            if proc.stderr:
                print(proc.stderr.strip(), file=sys.stderr)
            print("Run: cargo metadata --format-version 1 > /dev/null", file=sys.stderr)
            return 1

    tag_note = f" (matches tag {tag})" if tag else ""
    print(
        f"Version check PASSED: all {len(entries)} manifests are at {expected}{tag_note}."
    )
    return 0


def _replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Expected 1 match while updating {label}, got {count}")
    return new_text


def bump_versions(
    root: Path,
    new_version: str,
    release_date: str | None = None,
    update_lock: bool = True,
) -> int:
    ver = validate_semver(new_version)
    date_str = release_date or datetime.date.today().isoformat()

    # 1. Cargo.toml: [workspace.package] version + internal crates/* path deps
    cargo_path = root / "Cargo.toml"
    cargo_text = cargo_path.read_text(encoding="utf-8")
    cargo_text = _replace_once(
        cargo_text,
        r'(\[workspace\.package\]\s*\nversion\s*=\s*")[^"]+(")',
        rf"\g<1>{ver}\g<2>",
        "Cargo.toml [workspace.package].version",
    )
    cargo_text, dep_count = re.subn(
        r'^([A-Za-z0-9_-]+\s*=\s*\{\s*version\s*=\s*")[^"]+("\s*,\s*path\s*=\s*"crates/[^"]+"[^}]*\})',
        rf"\g<1>{ver}\g<2>",
        cargo_text,
        flags=re.MULTILINE,
    )
    if dep_count == 0:
        raise RuntimeError(
            "No internal workspace path dependencies found in Cargo.toml"
        )
    cargo_path.write_text(cargo_text, encoding="utf-8")

    # 2. pyproject.toml
    py_path = root / "pyproject.toml"
    py_text = py_path.read_text(encoding="utf-8")
    py_text = _replace_once(
        py_text,
        r'(\[project\]\s*\n(?:[^\[]*?\n)?version\s*=\s*")[^"]+(")',
        rf"\g<1>{ver}\g<2>",
        "pyproject.toml [project].version",
    )
    py_path.write_text(py_text, encoding="utf-8")

    # 3. julia/Project.toml
    julia_path = root / "julia" / "Project.toml"
    julia_text = julia_path.read_text(encoding="utf-8")
    julia_text = _replace_once(
        julia_text,
        r'^(version\s*=\s*")[^"]+(")',
        rf"\g<1>{ver}\g<2>",
        "julia/Project.toml version",
    )
    julia_path.write_text(julia_text, encoding="utf-8")

    # 3b. r/DESCRIPTION
    r_desc_path = root / "r" / "DESCRIPTION"
    r_desc_text = r_desc_path.read_text(encoding="utf-8")
    r_desc_text = _replace_once(
        r_desc_text,
        r"^(Version:\s*)[^\s#]+(\s*)$",
        rf"\g<1>{ver}\g<2>",
        "r/DESCRIPTION Version",
    )
    r_desc_path.write_text(r_desc_text, encoding="utf-8")

    # 3c. packages/plotato-wasm/package.json
    wasm_pkg_path = root / "packages" / "plotato-wasm" / "package.json"
    wasm_pkg_text = wasm_pkg_path.read_text(encoding="utf-8")
    wasm_pkg_text = _replace_once(
        wasm_pkg_text,
        r'^(\s*"version"\s*:\s*")[^"]+(")',
        rf"\g<1>{ver}\g<2>",
        "packages/plotato-wasm/package.json version",
    )
    wasm_pkg_path.write_text(wasm_pkg_text, encoding="utf-8")

    # 4. CITATION.cff
    cff_path = root / "CITATION.cff"
    cff_text = cff_path.read_text(encoding="utf-8")
    cff_text = _replace_once(
        cff_text,
        r'^(version:\s*")[^"]+(")',
        rf"\g<1>{ver}\g<2>",
        "CITATION.cff version",
    )
    cff_text = _replace_once(
        cff_text,
        r'^(date-released:\s*")[^"]+(")',
        rf"\g<1>{date_str}\g<2>",
        "CITATION.cff date-released",
    )
    cff_path.write_text(cff_text, encoding="utf-8")

    # 5. website/package.json
    pkg_json_path = root / "website" / "package.json"
    pkg_text = pkg_json_path.read_text(encoding="utf-8")
    pkg_text = _replace_once(
        pkg_text,
        r'^(\s*"version"\s*:\s*")[^"]+(")',
        rf"\g<1>{ver}\g<2>",
        "website/package.json version",
    )
    pkg_json_path.write_text(pkg_text, encoding="utf-8")

    # 6. README.md BibTeX citation sync
    sync_script = root / "website" / "scripts" / "sync_citation.py"
    if sync_script.is_file():
        subprocess.run(
            [sys.executable, str(sync_script), "--write"],
            cwd=root,
            check=True,
        )

    # 7. Refresh Cargo.lock
    if update_lock and (root / "Cargo.lock").is_file():
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1"],
            cwd=root,
            stdout=subprocess.DEVNULL,
            check=True,
        )

    return check_versions(
        root,
        tag=f"v{ver}",
        check_lock=update_lock and (root / "Cargo.lock").is_file(),
        check_citation=sync_script.is_file(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or bump Plotato release versions."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to repo containing this script).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Verify all version manifests match.")
    p_check.add_argument(
        "--tag",
        default=None,
        help="Optional release tag (e.g. v0.4.0) that all manifests must match.",
    )
    p_check.add_argument(
        "--check-lock",
        action="store_true",
        help="Also verify Cargo.lock is synchronized with Cargo.toml.",
    )
    p_check.add_argument(
        "--skip-citation",
        action="store_true",
        help="Skip README.md BibTeX sync check.",
    )

    p_bump = sub.add_parser(
        "bump", help="Bump version across all manifests, citation, and Cargo.lock."
    )
    p_bump.add_argument(
        "version", help="New SemVer version (e.g. 0.5.0, without leading 'v')."
    )
    p_bump.add_argument(
        "--date",
        default=None,
        help="Release date for CITATION.cff in YYYY-MM-DD (defaults to today).",
    )
    p_bump.add_argument(
        "--no-lock",
        action="store_true",
        help="Do not refresh Cargo.lock via cargo metadata.",
    )

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" in raw_argv and "check" not in raw_argv and "bump" not in raw_argv:
        raw_argv = ["check" if tok == "--check" else tok for tok in raw_argv]

    args = parser.parse_args(raw_argv)
    root = args.root.resolve()

    if args.command == "check":
        return check_versions(
            root,
            tag=args.tag,
            check_lock=args.check_lock,
            check_citation=not args.skip_citation,
        )
    if args.command == "bump":
        return bump_versions(
            root,
            new_version=args.version,
            release_date=args.date,
            update_lock=not args.no_lock,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
