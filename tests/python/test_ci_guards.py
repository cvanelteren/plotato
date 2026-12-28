"""Unit tests for Plotato CI guards: C99 FFI header, file-size ratchet, and docstring runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FFI_SCRIPT = REPO_ROOT / "scripts" / "check_ffi_header.py"
SIZE_SCRIPT = REPO_ROOT / "scripts" / "check_file_sizes.py"
DOC_SCRIPT = REPO_ROOT / "scripts" / "check_docstrings.py"


def _load_script(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ffi_guard() -> Any:
    return _load_script("_test_check_ffi_header", FFI_SCRIPT)


@pytest.fixture(scope="module")
def size_guard() -> Any:
    return _load_script("_test_check_file_sizes", SIZE_SCRIPT)


@pytest.fixture(scope="module")
def doc_guard() -> Any:
    return _load_script("_test_check_docstrings_ci", DOC_SCRIPT)


# ---------------------------------------------------------------------------
# 1. C99 FFI Header Guard (`scripts/check_ffi_header.py`)
# ---------------------------------------------------------------------------


def test_ffi_header_passes_on_repo(ffi_guard: Any) -> None:
    report = ffi_guard.check_ffi_header(REPO_ROOT)
    assert report.ok, f"FFI header errors: {report.errors}"
    assert report.rust_count == report.header_count
    assert report.rust_count >= 158
    assert report.r_header_identical is True
    assert ffi_guard.main([]) == 0


@pytest.mark.parametrize(
    ("rust_ty", "c_decl", "is_param"),
    [
        ("()", "void", False),
        ("i32", "int32_t", False),
        ("usize", "size_t n", True),
        ("f64", "double alpha", True),
        ("bool", "bool flag", True),
        ("*const c_char", "const char *label", True),
        ("*const f64", "const double *x", True),
        ("*const f64", "double const *x", True),
        ("*mut PlotatoFigure", "PlotatoFigure *fig", True),
        ("*const PlotatoFigure", "const PlotatoFigure *fig", True),
        ("PlotatoBuffer", "PlotatoBuffer buf", True),
        ("*const *const c_char", "const char *const *labels", True),
        ("*const *const u8", "const uint8_t *const *ptrs", True),
        ("*const *const PlotatoFigure", "const PlotatoFigure *const *figs", True),
        ("std::ffi::c_char", "char c", True),
    ],
)
def test_ffi_type_mapping_and_normalization(
    ffi_guard: Any, rust_ty: str, c_decl: str, is_param: bool
) -> None:
    assert ffi_guard.rust_type_to_c99(rust_ty) == ffi_guard.normalize_c_type(
        c_decl, is_param=is_param
    )


def _write_synthetic_ffi_repo(
    root: Path,
    rust_src: str,
    header_src: str,
    r_header_src: str | None = None,
) -> None:
    (root / "crates" / "plotato-ffi" / "src").mkdir(parents=True, exist_ok=True)
    (root / "include").mkdir(parents=True, exist_ok=True)
    (root / "r" / "src").mkdir(parents=True, exist_ok=True)
    (root / "crates" / "plotato-ffi" / "src" / "lib.rs").write_text(
        rust_src, encoding="utf-8"
    )
    (root / "include" / "plotato.h").write_text(header_src, encoding="utf-8")
    (root / "r" / "src" / "plotato.h").write_text(
        header_src if r_header_src is None else r_header_src, encoding="utf-8"
    )


def test_ffi_header_detects_type_const_pointer_and_r_drift(
    ffi_guard: Any, tmp_path: Path
) -> None:
    rust_ok = """
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_demo(
    fig: *mut PlotatoFigure,
    xs: *const f64,
    labels: *const *const c_char,
    n: usize,
) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    pub extern "C" fn plotato_test_only_ignored() -> i32 { 0 }
}
"""
    header_ok = """
int32_t plotato_demo(
    PlotatoFigure *fig,
    const double *xs,
    const char *const *labels,
    size_t n
);
"""
    _write_synthetic_ffi_repo(tmp_path, rust_ok, header_ok)
    rep = ffi_guard.check_ffi_header(tmp_path)
    assert rep.ok
    assert rep.rust_count == 1
    assert rep.header_count == 1

    # 1. Scalar type mismatch (`float *` instead of `double *`)
    _write_synthetic_ffi_repo(
        tmp_path,
        rust_ok,
        header_ok.replace("const double *xs", "const float *xs"),
    )
    rep = ffi_guard.check_ffi_header(tmp_path)
    assert not rep.ok
    assert any("Parameter 1 type mismatch" in e for e in rep.errors)

    # 2. Missing `const` qualifier on pointer target (`double *xs`)
    _write_synthetic_ffi_repo(
        tmp_path,
        rust_ok,
        header_ok.replace("const double *xs", "double *xs"),
    )
    rep = ffi_guard.check_ffi_header(tmp_path)
    assert not rep.ok
    assert any("Parameter 1 type mismatch" in e for e in rep.errors)

    # 3. Missing inner `const` on double pointer (`const char **labels`)
    _write_synthetic_ffi_repo(
        tmp_path,
        rust_ok,
        header_ok.replace("const char *const *labels", "const char **labels"),
    )
    rep = ffi_guard.check_ffi_header(tmp_path)
    assert not rep.ok
    assert any("Parameter 2 type mismatch" in e for e in rep.errors)

    # 4. Return type mismatch (`void` instead of `int32_t`)
    _write_synthetic_ffi_repo(
        tmp_path,
        rust_ok,
        header_ok.replace("int32_t plotato_demo", "void plotato_demo"),
    )
    rep = ffi_guard.check_ffi_header(tmp_path)
    assert not rep.ok
    assert any("Return type mismatch" in e for e in rep.errors)

    # 5. Byte drift between include/plotato.h and r/src/plotato.h
    _write_synthetic_ffi_repo(
        tmp_path,
        rust_ok,
        header_ok,
        r_header_src=header_ok + "\n/* drift */\n",
    )
    rep = ffi_guard.check_ffi_header(tmp_path)
    assert not rep.ok
    assert rep.r_header_identical is False
    assert any("not byte-identical" in e for e in rep.errors)


# ---------------------------------------------------------------------------
# 2. Ratcheting File-Size Guard (`scripts/check_file_sizes.py`)
# ---------------------------------------------------------------------------


def test_file_size_guard_passes_on_repo(size_guard: Any) -> None:
    assert size_guard.main([]) == 0
    baseline_path = REPO_ROOT / ".github" / "file_size_baseline.json"
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data["max_lines"] == 800
    assert "#[cfg(test)]" in data["counting_rule"]
    assert data["summary"]["total_grandfathered"] == len(data["files"])
    assert data["summary"]["total_grandfathered"] == 0
    assert data["files"] == {}


def test_file_size_production_loc_excludes_cfg_test_and_enforces_ratchet(
    size_guard: Any, tmp_path: Path
) -> None:
    # Create synthetic Rust, Python, JS, and excluded test files
    rs_src_dir = tmp_path / "crates" / "demo" / "src"
    rs_src_dir.mkdir(parents=True)
    py_dir = tmp_path / "python" / "plotato"
    py_dir.mkdir(parents=True)
    js_dir = tmp_path / "crates" / "plotato-wasm" / "src"
    js_dir.mkdir(parents=True)

    # Rust file with 700 production LOC + 300 inline #[cfg(test)] LOC = 1000 raw lines
    prod_rs = "\n".join(f"pub fn f_{i}() -> usize {{ {i} }}" for i in range(700))
    test_rs = (
        "\n#[cfg(test)]\nmod tests {\n"
        + "\n".join(f"    fn t_{i}() {{ assert_eq!({i}, {i}); }}" for i in range(297))
        + "\n}\n"
    )
    (rs_src_dir / "with_tests.rs").write_text(prod_rs + test_rs, encoding="utf-8")

    # Dedicated test file > 800 LOC MUST be excluded completely
    (rs_src_dir / "foo_tests.rs").write_text(
        "\n".join(f"// line {i}" for i in range(1200)), encoding="utf-8"
    )
    (rs_src_dir / "tests").mkdir()
    (rs_src_dir / "tests" / "big.rs").write_text(
        "\n".join(f"// line {i}" for i in range(1200)), encoding="utf-8"
    )

    # Grandfathered Python monolith (900 LOC) and compliant JS file (100 LOC)
    py_mono = py_dir / "legacy_big.py"
    py_mono.write_text("\n".join(f"x_{i} = {i}" for i in range(900)), encoding="utf-8")
    (js_dir / "small.js").write_text(
        "\n".join(f"const v{i} = {i};" for i in range(100)), encoding="utf-8"
    )

    # Production LOC of with_tests.rs must be ~700 (<= 800), NOT 1000
    assert size_guard.count_production_loc(rs_src_dir / "with_tests.rs") == 700

    baseline = tmp_path / ".github" / "file_size_baseline.json"
    assert (
        size_guard.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline),
                "--update-baseline",
            ]
        )
        == 0
    )
    base_data = json.loads(baseline.read_text(encoding="utf-8"))
    assert list(base_data["files"].keys()) == ["python/plotato/legacy_big.py"]
    assert base_data["files"]["python/plotato/legacy_big.py"] == 900

    # Passes cleanly at baseline
    assert (
        size_guard.main(["--repo-root", str(tmp_path), "--baseline", str(baseline)])
        == 0
    )

    # Growing grandfathered file by +1 line FAILS under strict default --grace 0
    py_mono.write_text("\n".join(f"x_{i} = {i}" for i in range(901)), encoding="utf-8")
    assert (
        size_guard.main(["--repo-root", str(tmp_path), "--baseline", str(baseline)])
        == 1
    )
    # Passes with --grace 5
    assert (
        size_guard.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline),
                "--grace",
                "5",
            ]
        )
        == 0
    )

    # Restore monolith, add a NEW file > 800 LOC -> MUST FAIL even with grace
    py_mono.write_text("\n".join(f"x_{i} = {i}" for i in range(850)), encoding="utf-8")
    new_big = py_dir / "brand_new.py"
    new_big.write_text("\n".join(f"y_{i} = {i}" for i in range(805)), encoding="utf-8")
    assert (
        size_guard.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline),
                "--grace",
                "50",
            ]
        )
        == 1
    )
    new_big.unlink()

    # Ratchet downward with --update-baseline (900 -> 850)
    assert (
        size_guard.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline),
                "--update-baseline",
            ]
        )
        == 0
    )
    ratcheted = json.loads(baseline.read_text(encoding="utf-8"))
    assert ratcheted["files"]["python/plotato/legacy_big.py"] == 850

    # Shrinking below cap removes it from baseline completely
    py_mono.write_text("\n".join(f"x_{i} = {i}" for i in range(750)), encoding="utf-8")
    assert (
        size_guard.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline),
                "--update-baseline",
            ]
        )
        == 0
    )
    cleared = json.loads(baseline.read_text(encoding="utf-8"))
    assert cleared["files"] == {}


# ---------------------------------------------------------------------------
# 3. Docstring Gate Prefix Matching & `--run-examples` (`scripts/check_docstrings.py`)
# ---------------------------------------------------------------------------


def test_docstring_prefix_matching_covers_split_private_submodules(
    doc_guard: Any, tmp_path: Path
) -> None:
    """Split private submodules must inherit docstring & example coverage."""
    no_example_fn = '''
def moved_plot(values: list[float]) -> dict[str, int]:
    """Render a moved plot without an example.

    Parameters
    ----------
    values : list of float
        Input numeric samples.

    Returns
    -------
    dict
        Summary dictionary.
    """
    return {"n": len(values)}
'''.lstrip()

    no_example_mixin = '''
class _Axes1DPlotMixin:
    def moved_method(self, values: list[float]) -> int:
        """Draw a series without an example.

        Parameters
        ----------
        values : list of float
            Series values.

        Returns
        -------
        int
            Series count.
        """
        return len(values)
'''.lstrip()

    undoc_fig_mixin = """
class _FigureGridSubMixin:
    def moved_helper(self, count: int) -> int:
        return count
""".lstrip()

    files = {
        "python/plotato/_axes_1d_plot.py": no_example_mixin,
        "python/plotato/_facet_grid.py": no_example_fn,
        "python/plotato/bio/_genomics_manhattan.py": no_example_fn,
        "python/plotato/chem/_electrochem_bode.py": no_example_fn,
        "python/plotato/sci_proj/_broken_axis_seg.py": no_example_fn,
        "python/plotato/_figure_grid_sub.py": undoc_fig_mixin,
        # _common.py internal helpers stay excluded
        "python/plotato/bio/_common.py": "def internal_helper(x):\n    return x\n",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    violations = doc_guard.check_python_docstrings(tmp_path)
    ex_q = violations["py.example_quality"]
    assert (
        "python/plotato/_axes_1d_plot.py::_Axes1DPlotMixin.moved_method::missing_example"
        in ex_q
    )
    assert "python/plotato/_facet_grid.py::moved_plot::missing_example" in ex_q
    assert (
        "python/plotato/bio/_genomics_manhattan.py::moved_plot::missing_example" in ex_q
    )
    assert (
        "python/plotato/chem/_electrochem_bode.py::moved_plot::missing_example" in ex_q
    )
    assert (
        "python/plotato/sci_proj/_broken_axis_seg.py::moved_plot::missing_example"
        in ex_q
    )
    assert (
        "python/plotato/_figure_grid_sub.py::_FigureGridSubMixin.moved_helper"
        in violations["py.missing_docstring"]
    )
    # Internal _common.py helper must not be flagged
    assert not any("bio/_common.py" in v for cat in violations.values() for v in cat)


def test_docstring_run_examples_isolation_skip_and_no_swallow(
    doc_guard: Any, tmp_path: Path
) -> None:
    good_example = (
        "import os\n"
        "import plotato as plt\n"
        "assert os.environ.get('PLOTATO_NO_RC') == '1'\n"
        "assert os.environ.get('PLOTATO_BACKEND') == 'cpu'\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0])\n"
        "fig.show()\n"
        "fig.save('isolated_out.svg')\n"
    )
    optional_dep_example = (
        "import nonexistent_optional_sci_dep_plotato_test\n"
        "assert nonexistent_optional_sci_dep_plotato_test is not None\n"
    )
    plotato_import_err_example = (
        "from plotato.nonexistent_submodule_xyz import boom\nboom()\n"
    )
    plotato_runtime_err_example = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "raise ValueError('intentional plotato failure')\n"
    )

    # Passing + optional-dep skip
    cwd_before = Path.cwd()
    res = doc_guard.run_python_examples(
        [
            ("good::ok", good_example),
            ("opt::skip", optional_dep_example),
        ]
    )
    assert Path.cwd() == cwd_before
    assert not (cwd_before / "isolated_out.svg").exists()
    assert res["passed"] == 1
    assert res["skipped"] == 1
    assert res["failed"] == 0

    # Plotato import error & Plotato runtime error MUST NEVER be swallowed
    bad_res = doc_guard.run_python_examples(
        [
            ("bad::plotato_import", plotato_import_err_example),
            ("bad::plotato_error", plotato_runtime_err_example),
        ]
    )
    assert bad_res["passed"] == 0
    assert bad_res["skipped"] == 0
    assert bad_res["failed"] == 2
    failed_keys = {f["key"] for f in bad_res["failures"]}
    assert failed_keys == {"bad::plotato_import", "bad::plotato_error"}

    # Verify --example-filter and deterministic --run-examples-sample on live repo
    filtered = doc_guard.collect_python_examples(REPO_ROOT, example_filter="_axes_1d")
    assert len(filtered) >= 5
    assert all("_axes_1d" in k for k, _ in filtered)
    s1 = doc_guard._select_example_sample(filtered, 3)
    s2 = doc_guard._select_example_sample(filtered, 3)
    assert s1 == s2
    assert len(s1) == 3
