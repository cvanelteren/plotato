"""Verification tests for PEP 561 typing, IDE hover docstrings, and static inference."""

from __future__ import annotations

import ast
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "python" / "plotato"


def test_py_typed_marker_exists() -> None:
    """PEP 561 ``py.typed`` marker file exists inside the ``plotato`` package."""
    marker = PKG_DIR / "py.typed"
    assert marker.is_file(), f"Missing PEP 561 marker at {marker}"


def test_top_level_exports_resolvable_and_statically_declared() -> None:
    """Every ``__all__`` symbol resolves at runtime and every lazy export is declared for type checkers."""
    import plotato as plt

    for name in plt.__all__:
        obj = getattr(plt, name)
        assert obj is not None, f"plotato.{name} resolved to None"

    init_tree = ast.parse((PKG_DIR / "__init__.py").read_text(encoding="utf-8"))

    # Collect names imported inside top-level `if TYPE_CHECKING:` blocks.
    tc_names: set[str] = set()
    unguarded_getattr = False
    guarded_getattr = False
    for node in init_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
            unguarded_getattr = True
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
                for stmt in node.body:
                    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                        for alias in stmt.names:
                            tc_names.add(alias.asname or alias.name)
            elif (
                isinstance(test, ast.UnaryOp)
                and isinstance(test.op, ast.Not)
                and isinstance(test.operand, ast.Name)
                and test.operand.id == "TYPE_CHECKING"
            ):
                for stmt in node.body:
                    if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__":
                        guarded_getattr = True

    assert not unguarded_getattr, (
        "__getattr__ in __init__.py must be guarded with `if not TYPE_CHECKING:`"
    )
    assert guarded_getattr, (
        "Expected runtime `__getattr__` inside `if not TYPE_CHECKING:`"
    )

    missing_lazy = sorted(set(plt._LAZY_IMPORTS) - tc_names)
    missing_submods = sorted(set(plt._LAZY_SUBMODULES) - tc_names)
    assert missing_lazy == [], (
        f"Lazy exports missing from TYPE_CHECKING: {missing_lazy}"
    )
    assert missing_submods == [], (
        f"Lazy submodules missing from TYPE_CHECKING: {missing_submods}"
    )


def test_import_stays_lazy_and_fast() -> None:
    """Fresh ``import plotato`` must not eagerly load heavy third-party or plotting submodules."""
    forbidden = [
        "xarray",
        "pandas",
        "matplotlib",
        "numpy",
        "plotato.figure",
        "plotato.axes",
        "plotato._typing",
    ]
    code = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import plotato\n"
        "dt = time.perf_counter() - t0\n"
        f"forbidden = {forbidden!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'loaded': loaded, 'dt': dt}))\n"
    )
    env = os.environ.copy()
    env["PLOTATO_NO_RC"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert payload["loaded"] == [], f"Eagerly imported modules: {payload['loaded']}"
    assert payload["dt"] < 5.0


def test_subplots_squeeze_and_grid_indexing_runtime() -> None:
    """``subplots()`` and ``SubplotGrid`` indexing/iteration match static overload contracts."""
    import plotato as plt
    from plotato import Axes, Figure, SubplotGrid

    fig1, ax1 = plt.subplots()
    assert isinstance(fig1, Figure)
    assert isinstance(ax1, Axes)

    fig_ns, axs_ns = plt.subplots(1, 1, squeeze=False)
    assert isinstance(fig_ns, Figure)
    assert isinstance(axs_ns, SubplotGrid)
    assert len(axs_ns) == 1
    assert isinstance(axs_ns[0], Axes)

    fig2, axs2 = plt.subplots(2, 2)
    assert isinstance(fig2, Figure)
    assert isinstance(axs2, SubplotGrid)
    assert isinstance(axs2[0], Axes)
    assert isinstance(axs2[0, 1], Axes)
    assert isinstance(axs2[:], SubplotGrid)
    assert isinstance(axs2[0, :], SubplotGrid)
    assert all(isinstance(ax, Axes) for ax in axs2)


def test_core_hover_docstrings_present() -> None:
    """Top-level, Figure, SubplotGrid, and 44 core Axes methods carry rich multi-line hover docstrings."""
    import plotato as plt
    from plotato import Axes, Figure, SubplotGrid

    top_and_figure_targets: list[tuple[str, object]] = [
        ("subplots", plt.subplots),
        ("figure", plt.figure),
        ("Figure.save", Figure.save),
        ("Figure.format", Figure.format),
        ("Figure.legend", Figure.legend),
        ("Figure.colorbar", Figure.colorbar),
        ("Figure.to_embed_html", Figure.to_embed_html),
        ("Figure.to_svg", Figure.to_svg),
        ("Figure.to_pdf", Figure.to_pdf),
        ("Figure.to_png", Figure.to_png),
        ("Figure.show", Figure.show),
        ("SubplotGrid.format", SubplotGrid.format),
    ]
    for label, obj in top_and_figure_targets:
        doc = inspect.getdoc(obj) or ""
        assert "\n" in doc, f"{label} docstring should be multi-line"
        assert "Example" in doc, f"{label} docstring should include a compact Example"

    axes_methods = [
        "plot",
        "scatter",
        "bar",
        "barh",
        "hist",
        "boxplot",
        "violinplot",
        "errorbar",
        "fill_between",
        "step",
        "stem",
        "imshow",
        "pcolormesh",
        "heatmap",
        "contour",
        "contourf",
        "quiver",
        "streamplot",
        "curved_quiver",
        "raincloud",
        "ridgeline",
        "beeswarm",
        "volcano",
        "forest",
        "qqplot",
        "bland_altman",
        "chord",
        "parallel_coords",
        "radar",
        "treemap",
        "sankey",
        "choropleth",
        "fixed_points",
        "bifurcation",
        "trajectory",
        "format",
        "legend",
        "colorbar",
        "annotate",
        "text",
        "inset",
        "panel",
        "twinx",
        "twiny",
    ]
    for name in axes_methods:
        fn = getattr(Axes, name)
        doc = inspect.getdoc(fn) or ""
        assert "\n" in doc, f"Axes.{name} docstring should be multi-line"
        assert "Parameters" in doc, f"Axes.{name} docstring should document Parameters"
        assert "Returns" in doc, f"Axes.{name} docstring should document Returns"
        assert "Example" in doc, f"Axes.{name} docstring should include an Example"


def test_inspect_signatures_typeddicts_and_py310_syntax() -> None:
    """Signatures inspect cleanly, TypedDicts are complete/non-overlapping, and syntax is Python 3.10+ safe."""
    import plotato as plt
    from plotato import Axes, Figure, SubplotGrid, _typing

    for obj in (
        plt.subplots,
        plt.figure,
        Figure.format,
        Figure.save,
        Axes.format,
        Axes.violinplot,
        SubplotGrid.format,
        SubplotGrid.__getitem__,
    ):
        sig = inspect.signature(obj)
        assert len(sig.parameters) >= 1

    # Verify TypedDicts and Literal aliases exist
    for sym in (
        "AxesFormatKwargs",
        "FigureFormatKwargs",
        "ViolinPlotKwargs",
        "LegendLoc",
        "ViolinSide",
        "BackendName",
        "StabilityKind",
    ):
        assert hasattr(_typing, sym), f"Missing plotato._typing.{sym}"

    # Verify zero PEP 692 overlap between explicit keyword params and Unpack TypedDicts
    ax_fmt_params = set(inspect.signature(Axes.format).parameters) - {
        "self",
        "extra_format_kwargs",
    }
    fig_fmt_params = set(inspect.signature(Figure.format).parameters) - {
        "self",
        "axes_kwargs",
    }
    vio_params = set(inspect.signature(Axes.violinplot).parameters) - {
        "self",
        "extra_kwargs",
    }
    assert ax_fmt_params.isdisjoint(_typing.AxesExtraFormatKwargs.__annotations__)
    assert fig_fmt_params.isdisjoint(_typing._FigureAxesBroadcastKwargs.__annotations__)
    assert vio_params.isdisjoint(_typing.ViolinPlotExtraKwargs.__annotations__)

    # Verify Python 3.10 AST compatibility across modified typing modules
    for rel in ("__init__.py", "_typing.py", "figure.py", "axes.py"):
        src = (PKG_DIR / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))


def test_static_type_checker_inference(tmp_path: Path) -> None:
    """When ``basedpyright``/``pyright``/``mypy`` is available, verify static inference and typo catching."""
    checker = (
        shutil.which("basedpyright") or shutil.which("pyright") or shutil.which("mypy")
    )
    if checker is None:
        pytest.skip("No static type checker (basedpyright/pyright/mypy) installed")

    good = tmp_path / "check_good.py"
    good.write_text(
        "from __future__ import annotations\n"
        "from typing import assert_type\n"
        "import plotato as plt\n"
        "from plotato import Axes, Figure, SubplotGrid\n\n"
        "fig, ax = plt.subplots()\n"
        "assert_type(fig, Figure)\n"
        "assert_type(ax, Axes)\n"
        "ax.format(xlim=(0.0, 1.0), xbounds=(0.0, 1.0), gridalpha=0.3, title='OK')\n"
        "ax.violinplot([1.0, 2.0, 3.0], side='low', bandwidth=0.5)\n"
        "ax.legend(loc='upper right')\n\n"
        "fig2, axs = plt.subplots(2, 2)\n"
        "assert_type(fig2, Figure)\n"
        "assert_type(axs, SubplotGrid)\n"
        "assert_type(axs[0], Axes)\n"
        "assert_type(axs[0, 1], Axes)\n"
        "assert_type(axs[:], SubplotGrid)\n"
        "assert_type(axs[0, :], SubplotGrid)\n"
        "for item in axs:\n"
        "    assert_type(item, Axes)\n"
        "fig2.format(suptitle='Main', xlim=(0.0, 1.0), xbounds=(0.0, 1.0), abc='a.')\n"
        "axs.format(xlabel='X', gridalpha=0.25)\n",
        encoding="utf-8",
    )

    bad = tmp_path / "check_bad.py"
    bad.write_text(
        "from __future__ import annotations\n"
        "import plotato as plt\n\n"
        "_ = plt.nonexistent_top_level_symbol_xyz\n"
        "fig, ax = plt.subplots()\n"
        "ax.format(xlmi=(0.0, 1.0))\n"
        "ax.violinplot([1.0, 2.0], side='bogus')\n",
        encoding="utf-8",
    )

    checker_name = Path(checker).name
    if "pyright" in checker_name:
        cfg = tmp_path / "pyrightconfig.json"
        cfg.write_text(
            json.dumps(
                {
                    "extraPaths": [str(REPO_ROOT / "python")],
                    "typeCheckingMode": "standard",
                }
            ),
            encoding="utf-8",
        )
        res_good = subprocess.run(
            [checker, "-p", str(cfg), str(good)],
            capture_output=True,
            text=True,
        )
        assert res_good.returncode == 0, res_good.stdout + res_good.stderr

        res_bad = subprocess.run(
            [checker, "-p", str(cfg), str(bad)],
            capture_output=True,
            text=True,
        )
        assert res_bad.returncode != 0
        out = res_bad.stdout + res_bad.stderr
        assert "nonexistent_top_level_symbol_xyz" in out
        assert "xlmi" in out
        assert "bogus" in out
    else:
        env = os.environ.copy()
        env["MYPYPATH"] = str(REPO_ROOT / "python")
        res_good = subprocess.run(
            [checker, str(good)], capture_output=True, text=True, env=env
        )
        assert res_good.returncode == 0, res_good.stdout + res_good.stderr
        res_bad = subprocess.run(
            [checker, str(bad)], capture_output=True, text=True, env=env
        )
        assert res_bad.returncode != 0
