"""Unit tests for ``scripts/check_scorecard.py`` hard invariants, soft warnings, and anti-cheat."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORECARD_SCRIPT = REPO_ROOT / "scripts" / "check_scorecard.py"


def _load_scorecard() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_check_scorecard", SCORECARD_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_check_scorecard"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def scorecard() -> Any:
    return _load_scorecard()


def _init_git(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "ci@example.com"], cwd=root, check=True
    )
    subprocess.run(["git", "config", "user.name", "CI"], cwd=root, check=True)


def _git_commit_all(root: Path, msg: str) -> None:
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=root, check=True)


def _build_synthetic_repo(root: Path) -> None:
    """Create a minimal valid git repository that passes all 6 hard invariants."""
    (root / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
    (root / "python" / "plotato").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "plotato-ffi" / "src").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "plotato-py" / "src").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "plotato-core" / "src").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "plotato-wasm" / "src").mkdir(parents=True, exist_ok=True)
    (root / "include").mkdir(parents=True, exist_ok=True)
    (root / "r" / "src").mkdir(parents=True, exist_ok=True)
    (root / "r" / "man").mkdir(parents=True, exist_ok=True)
    (root / "r" / "R").mkdir(parents=True, exist_ok=True)
    (root / "julia" / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "python").mkdir(parents=True, exist_ok=True)
    (root / "website" / "src" / "data").mkdir(parents=True, exist_ok=True)

    (root / "python" / "plotato" / "__init__.py").write_text(
        '"""Synthetic Plotato package."""\n\n__all__ = ["demo_fn"]\n',
        encoding="utf-8",
    )
    (root / "python" / "plotato" / "demo.py").write_text(
        '"""Synthetic domain module."""\n\n'
        "def demo_fn(value: float) -> float:\n"
        '    """Double a numeric value.\n\n'
        "    Parameters\n"
        "    ----------\n"
        "    value : float\n"
        "        Input value.\n\n"
        "    Returns\n"
        "    -------\n"
        "    float\n"
        "        Doubled value.\n"
        '    """\n'
        "    return float(value) * 2.0\n",
        encoding="utf-8",
    )
    (root / "python" / "plotato" / "_plotato.pyi").write_text(
        '"""Stub."""\n\ndef ping() -> int: ...\n',
        encoding="utf-8",
    )
    (root / "crates" / "plotato-py" / "src" / "lib.rs").write_text(
        "/// Return 1.\n#[pyfunction]\npub fn ping() -> i32 { 1 }\n",
        encoding="utf-8",
    )
    (root / "crates" / "plotato-core" / "src" / "lib.rs").write_text(
        "pub fn add_one(x: i32) -> i32 { x + 1 }\n",
        encoding="utf-8",
    )
    (root / "crates" / "plotato-core" / "Cargo.toml").write_text(
        '[package]\nname = "plotato-core"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (root / "crates" / "plotato-wasm" / "src" / "embed.js").write_text(
        "const x = 1;\n",
        encoding="utf-8",
    )
    (root / "crates" / "plotato-ffi" / "src" / "lib.rs").write_text(
        '#[unsafe(no_mangle)]\npub extern "C" fn plotato_ping() -> i32 { 0 }\n',
        encoding="utf-8",
    )
    hdr = "int32_t plotato_ping(void);\n"
    (root / "include" / "plotato.h").write_text(hdr, encoding="utf-8")
    (root / "r" / "src" / "plotato.h").write_text(hdr, encoding="utf-8")
    (root / "r" / "NAMESPACE").write_text("", encoding="utf-8")
    (root / "website" / "src" / "data" / "api_reference.json").write_text(
        json.dumps({"items": []}), encoding="utf-8"
    )
    (root / ".github" / "file_size_baseline.json").write_text(
        json.dumps({"max_lines": 800, "files": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / ".github" / "typing_baseline.json").write_text(
        json.dumps({"counts": {"total": 10}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n  lint:\n    steps:\n      - run: python3 scripts/check_docstrings.py\n",
        encoding="utf-8",
    )

    ref = {
        "backend_dup_ratio": 0.2212,
        "backend_identical_fn_loc": 775,
        "ci_gates": 0.2,
        "eager_import_modules": 5,
        "extensibility_checks": 0.05,
        "files_over_800": 193,
        "functions_over_650": 31,
        "loc_in_files_over_800": 339583,
        "max_function_loc": 1650,
        "max_js_loc": 3712,
        "py_any": 6390,
        "py_swallowed_excepts": 135,
        "pyi_any": 1519,
        "pyright_errors": 2003,
        "rust_allow_attrs": 533,
        "rust_unwrap_expect": 231,
        "series_arm_copies": 73,
    }
    (root / ".github" / "scorecard_baseline.json").write_text(
        json.dumps(
            {"schema_version": 1, "reference_v080": ref, "metrics": {}, "scores": {}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _init_git(root)


def test_scorecard_passes_on_repo(scorecard: Any) -> None:
    """Live repository passes all 6 hard invariants and matches baseline schema."""
    rc = scorecard.main(["--root", str(REPO_ROOT)])
    assert rc == 0
    base = json.loads(
        (REPO_ROOT / ".github" / "scorecard_baseline.json").read_text("utf-8")
    )
    assert base["schema_version"] == 1
    assert base["reference_v080"]["pyi_any"] == 1519
    assert base["reference_v080"]["rust_unwrap_expect"] == 231
    assert len(base["scores"]) == 4


def test_scorecard_hard_invariants_catch_every_violation(
    scorecard: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """All 6 hard invariants fail with exit 1 and ::error annotations."""
    _build_synthetic_repo(tmp_path)
    assert scorecard.main(["--root", str(tmp_path), "--update-baseline"]) == 0
    assert scorecard.main(["--root", str(tmp_path)]) == 0
    capsys.readouterr()

    demo_py = tmp_path / "python" / "plotato" / "demo.py"
    orig_demo = demo_py.read_text("utf-8")

    # 1. Silent broad except
    demo_py.write_text(
        orig_demo
        + "\ndef _bad() -> None:\n    try:\n        pass\n    except Exception:\n        pass\n",
        encoding="utf-8",
    )
    assert scorecard.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "::error file=python/plotato/demo.py" in out
    assert scorecard.main(["--root", str(tmp_path), "--update-baseline"]) == 1
    demo_py.write_text(orig_demo, encoding="utf-8")
    capsys.readouterr()

    # 2. Domain ._handle access
    demo_py.write_text(
        orig_demo + "\ndef _leak(fig: object) -> object:\n    return fig._handle\n",
        encoding="utf-8",
    )
    assert scorecard.main(["--root", str(tmp_path)]) == 1
    assert "::error file=python/plotato/demo.py" in capsys.readouterr().out
    demo_py.write_text(orig_demo, encoding="utf-8")

    # 3. New file over 800 LOC
    big_py = tmp_path / "python" / "plotato" / "too_big.py"
    big_py.write_text(
        '"""Too big."""\n' + "\n".join(f"_X_{i} = {i}" for i in range(810)) + "\n",
        encoding="utf-8",
    )
    assert scorecard.main(["--root", str(tmp_path)]) == 1
    assert "::error file=python/plotato/too_big.py" in capsys.readouterr().out
    big_py.unlink()

    # 4. C99 ABI return type drift
    hdr = tmp_path / "include" / "plotato.h"
    r_hdr = tmp_path / "r" / "src" / "plotato.h"
    orig_hdr = hdr.read_text("utf-8")
    hdr.write_text("void plotato_ping(void);\n", encoding="utf-8")
    r_hdr.write_text("void plotato_ping(void);\n", encoding="utf-8")
    assert scorecard.main(["--root", str(tmp_path)]) == 1
    assert "::error" in capsys.readouterr().out
    hdr.write_text(orig_hdr, encoding="utf-8")
    r_hdr.write_text(orig_hdr, encoding="utf-8")

    # 5. Stub drift
    stub = tmp_path / "python" / "plotato" / "_plotato.pyi"
    orig_stub = stub.read_text("utf-8")
    stub.write_text(orig_stub + "def ghost_fn() -> None: ...\n", encoding="utf-8")
    assert scorecard.main(["--root", str(tmp_path)]) == 1
    assert "::error file=python/plotato/_plotato.pyi" in capsys.readouterr().out
    stub.write_text(orig_stub, encoding="utf-8")

    # 6. Undocumented public Python function
    demo_py.write_text(
        orig_demo + "\ndef undocumented_api(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    assert scorecard.main(["--root", str(tmp_path)]) == 1
    assert "::error" in capsys.readouterr().out
    demo_py.write_text(orig_demo, encoding="utf-8")


def test_scorecard_soft_warnings_anti_cheat_and_summary(
    scorecard: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Soft warnings exit 0, attribute culprit files, and defeat baseline self-editing via --base-ref."""
    _build_synthetic_repo(tmp_path)
    # Also seed a grandfathered 820-LOC file to verify file_size_baseline anti-cheat
    legacy = tmp_path / "python" / "plotato" / "legacy.py"
    legacy.write_text(
        '"""Legacy."""\n' + "\n".join(f"_L_{i} = {i}" for i in range(820)) + "\n",
        encoding="utf-8",
    )
    (tmp_path / ".github" / "file_size_baseline.json").write_text(
        json.dumps(
            {"max_lines": 800, "files": {"python/plotato/legacy.py": 821}}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    assert scorecard.main(["--root", str(tmp_path), "--update-baseline"]) == 0
    _git_commit_all(tmp_path, "base commit")
    capsys.readouterr()

    # Add Any annotations + Rust .unwrap(), AND try to hide both by updating scorecard_baseline.json
    demo_py = tmp_path / "python" / "plotato" / "demo.py"
    demo_py.write_text(
        demo_py.read_text("utf-8")
        + "\nfrom typing import Any\ndef _helper(a: Any, b: Any) -> Any:\n    return a\n",
        encoding="utf-8",
    )
    rust_lib = tmp_path / "crates" / "plotato-core" / "src" / "lib.rs"
    rust_lib.write_text(
        rust_lib.read_text("utf-8") + "\npub fn risky() -> i32 { Some(1).unwrap() }\n",
        encoding="utf-8",
    )
    # Attempt to cheat by updating baseline in working tree
    assert scorecard.main(["--root", str(tmp_path), "--update-baseline"]) == 0
    capsys.readouterr()

    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    rc = scorecard.main(["--root", str(tmp_path), "--base-ref", "HEAD"])
    assert rc == 0
    out = capsys.readouterr().out
    assert (
        "::warning file=python/plotato/demo.py,title=Scorecard - py_any regressed::"
        in out
    )
    assert (
        "::warning file=crates/plotato-core/src/lib.rs,title=Scorecard - rust_unwrap_expect regressed::"
        in out
    )
    assert "## Engineering scorecard" in summary_file.read_text("utf-8")

    # Anti-cheat for file_size_baseline: grow legacy.py AND raise its cap in working tree
    legacy.write_text(legacy.read_text("utf-8") + "_EXTRA = 1\n", encoding="utf-8")
    (tmp_path / ".github" / "file_size_baseline.json").write_text(
        json.dumps(
            {"max_lines": 800, "files": {"python/plotato/legacy.py": 900}}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    assert scorecard.main(["--root", str(tmp_path), "--base-ref", "HEAD"]) == 1
    assert "::error file=python/plotato/legacy.py" in capsys.readouterr().out

    # Shallow clone / missing --base-ref falls back cleanly to working tree baseline
    legacy.write_text(
        '"""Legacy."""\n' + "\n".join(f"_L_{i} = {i}" for i in range(820)) + "\n",
        encoding="utf-8",
    )
    assert (
        scorecard.main(["--root", str(tmp_path), "--base-ref", "nonexistent_ref"]) == 0
    )
