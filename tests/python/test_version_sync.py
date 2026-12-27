"""Tests for scripts/version.py release version sync & bump guard."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "version.py"


def _copy_manifests(dst: Path) -> None:
    """Copy minimal manifest tree into a temporary directory for isolated tests."""
    for rel in [
        "Cargo.toml",
        "pyproject.toml",
        "CITATION.cff",
        "README.md",
        "julia/Project.toml",
        "r/DESCRIPTION",
        "packages/plotato-wasm/package.json",
        "website/package.json",
        "website/scripts/sync_citation.py",
    ]:
        src_path = REPO_ROOT / rel
        dst_path = dst / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

    for crate_toml in (REPO_ROOT / "crates").glob("*/Cargo.toml"):
        rel = crate_toml.relative_to(REPO_ROOT)
        dst_path = dst / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(crate_toml, dst_path)


def test_repo_manifests_are_in_sync() -> None:
    for flag in ("check", "--check"):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), flag],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        assert "Version check PASSED" in proc.stdout


def test_check_fails_on_tag_mismatch() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "check", "--tag", "v99.99.99"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Version mismatch detected" in proc.stderr
    assert "python3 scripts/version.py bump 99.99.99" in proc.stderr


def test_bump_updates_all_manifests_and_passes_check(tmp_path: Path) -> None:
    _copy_manifests(tmp_path)

    bump = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "bump",
            "0.9.1",
            "--date",
            "2027-01-15",
            "--no-lock",
        ],
        capture_output=True,
        text=True,
    )
    assert bump.returncode == 0, bump.stderr + bump.stdout
    assert "all" in bump.stdout and "0.9.1" in bump.stdout
    assert "Version: 0.9.1" in (tmp_path / "r" / "DESCRIPTION").read_text(
        encoding="utf-8"
    )
    assert '"version": "0.9.1"' in (
        tmp_path / "packages" / "plotato-wasm" / "package.json"
    ).read_text(encoding="utf-8")

    # Drift r/DESCRIPTION and verify check catches it
    r_desc = tmp_path / "r" / "DESCRIPTION"
    r_desc_orig = r_desc.read_text(encoding="utf-8")
    r_desc.write_text(r_desc_orig.replace("0.9.1", "0.9.0", 1), encoding="utf-8")
    r_check = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "check",
            "--tag",
            "v0.9.1",
        ],
        capture_output=True,
        text=True,
    )
    assert r_check.returncode != 0
    assert "r/DESCRIPTION" in r_check.stderr
    r_desc.write_text(r_desc_orig, encoding="utf-8")

    # Drift packages/plotato-wasm/package.json and verify check catches it
    wasm_pkg = tmp_path / "packages" / "plotato-wasm" / "package.json"
    wasm_orig = wasm_pkg.read_text(encoding="utf-8")
    wasm_pkg.write_text(wasm_orig.replace("0.9.1", "0.9.0", 1), encoding="utf-8")
    wasm_check = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "--check",
            "--tag",
            "v0.9.1",
        ],
        capture_output=True,
        text=True,
    )
    assert wasm_check.returncode != 0
    assert "packages/plotato-wasm/package.json" in wasm_check.stderr
    wasm_pkg.write_text(wasm_orig, encoding="utf-8")

    # Drift one manifest and verify check catches it
    py_toml = tmp_path / "pyproject.toml"
    py_toml.write_text(
        py_toml.read_text(encoding="utf-8").replace("0.9.1", "0.9.0", 1),
        encoding="utf-8",
    )

    check = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "check",
            "--tag",
            "v0.9.1",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode != 0
    assert "pyproject.toml" in check.stderr
