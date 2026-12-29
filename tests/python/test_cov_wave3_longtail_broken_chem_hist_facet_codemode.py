"""Wave 3 long-tail behavioral tests for broken axes, phase tie lines, hist, facet subsets, and codemode exec."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._codemode_exec import (
    _MAX_CODE_BYTES,
    _MAX_SPEC_BYTES,
    CodeModeExecError,
    _apply_rust_patch,
    _build_spec_via_rust_exec,
    _execute_plot,
    _png_dimensions,
    _render_spec_in_process,
    _validate_output_path,
    _write_output_file,
)
from plotato._facet_subsets import _datetime_step_seconds, _global_categories
from plotato.chem._phase_mol_tie_line import (
    _extract_binary_x0,
    _extract_point,
    _is_scalar,
    _looks_like_len3,
    tie_line,
)


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_broken_axes_core_and_scatter_branches() -> None:
    """Verify BrokenAxes log sync, dunders, cycle/hue/color/masked scatter, and validation."""
    bax = plt.sci_proj.broken_axes(xlims=((0.0, 5.0), (10.0, 15.0)), yscale="log")
    assert len(bax) == 2
    assert len(list(bax)) == 2
    assert "BrokenAxes(" in repr(bax)

    # Constant positive y on log unbroken axis + masked array + auto-x
    y_masked = np.ma.array([10.0, 10.0, 10.0], mask=[False, True, False])
    bax.plot(np.array([1.0, 2.0, 12.0]), y_masked)
    bax.plot([1.0, 12.0], [10.0, 100.0], cycle="Set1")
    assert bax._spans("x", 0.1, 0.9)

    bax_y = plt.sci_proj.broken_axes(ylims=((0.0, 5.0), (10.0, 15.0)))
    assert bax_y._spans("y", 0.1, 0.9)
    with pytest.raises(ValueError, match="same length"):
        bax_y.plot([1.0, 2.0], [1.0, 2.0, 3.0])

    # Scatter validation and rich options
    with pytest.raises(TypeError, match="at most 4 positional"):
        bax.scatter(1, 2, 3, 4, 5)
    with pytest.raises(TypeError, match="multiple values for argument"):
        bax.scatter([1, 2], [1, 2], x=[1, 2])

    # Single-arg scatter (auto-x), per-point string colors, alpha list, empty/transparent color, hue+df, colorbar+legend
    bax_s = plt.sci_proj.broken_axes(xlims=((0.0, 4.0), (8.0, 12.0)))
    bax_s.scatter([1.0, 2.0, 3.0])
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 9.0, 10.0],
            "y": [2.0, 3.0, 4.0, 5.0],
            "sz": [20.0, 30.0, 40.0, 50.0],
            "val": [0.1, 0.4, 0.7, 0.9],
            "grp": ["G1", "G2", "G1", "G2"],
        }
    )
    bax_s.scatter(
        "x",
        "y",
        s="sz",
        c="val",
        data=df,
        cmap="viridis",
        alpha=[0.7, 0.8, 0.9, 1.0],
        colorbar=True,
        legend=False,
    )
    bax_s.scatter(
        [1.0, 9.0],
        [1.0, 2.0],
        c=["#cc0000", "#0055cc"],
        edgecolor="#000000",
        label="Colored",
    )
    bax_s.scatter([1.0, 9.0], [2.0, 3.0], color=["#11aa33", "#aa11aa"], c="#008844")
    bax_s.scatter([1.0], [1.0], color="none")
    bax_s.scatter("x", "y", hue="grp", data=df, legend=True)
    # Out-of-range group emits empty legend proxy on ref_ax
    bax_s.scatter([50.0, 60.0], [1.0, 2.0], label="OffRange")
    svg = bax_s.fig.to_svg()
    assert "OffRange" in svg or "G1" in svg


def test_chem_phase_mol_tie_line_extractors_and_conflicts() -> None:
    """Verify tie_line point extractors, DataFrame/mapping/scalar edge cases, and temp conflicts."""
    assert _is_scalar(True) is False
    assert _is_scalar(1.5) is True

    with pytest.raises(ValueError, match="2-element coordinate"):
        _extract_point("bad", dims=2, name="p", candidates=(("x", "t"),))
    assert _extract_point(
        {"a": 0.2, "b": 500.0}, dims=2, name="p", candidates=(("x", "t"),)
    ) == (0.2, 500.0)
    with pytest.raises(ValueError, match="must contain 2 values"):
        _extract_point({"a": 1.0}, dims=2, name="p", candidates=(("x", "t"),))

    df1 = pd.DataFrame({"c1": [0.3], "c2": [600.0]})
    assert _extract_point(df1, dims=2, name="p", candidates=(("x", "t"),)) == (
        0.3,
        600.0,
    )
    with pytest.raises(ValueError, match="exactly 1 row"):
        _extract_point(
            pd.DataFrame({"c1": [0.1, 0.2], "c2": [500, 600]}),
            dims=2,
            name="p",
            candidates=(("x", "t"),),
        )
    with pytest.raises(ValueError, match="must have 2 columns"):
        _extract_point(
            pd.DataFrame({"c1": [0.1]}), dims=2, name="p", candidates=(("x", "t"),)
        )

    # Series with index and to_dict matching candidate keys
    ser_pt = pd.Series({"x": 0.4, "T": 700.0})
    assert _extract_point(ser_pt, dims=2, name="p", candidates=(("x", "t"),)) == (
        0.4,
        700.0,
    )

    # _looks_like_len3 branches
    assert _looks_like_len3(None) is False
    assert _looks_like_len3(1.0) is False
    assert _looks_like_len3({"a": 0.2, "b": 0.3, "c": 0.5}) is True
    assert _looks_like_len3(pd.DataFrame({"a": [0.2], "b": [0.3], "c": [0.5]})) is True
    assert _looks_like_len3(object()) is False

    # _extract_binary_x0 single-entry mapping, 1-element array, invalid 3-element array
    assert _extract_binary_x0({"comp": 0.45}, 600.0) == pytest.approx(0.45)
    assert _extract_binary_x0(np.array([0.45]), 600.0) == pytest.approx(0.45)
    with pytest.raises(ValueError, match="scalar composition or"):
        _extract_binary_x0([0.1, 0.2, 0.3], 600.0)

    # tie_line matching and conflicting temperature kwarg
    fig, ax = plt.subplots()
    res_ok = tie_line(ax, (0.2, 600.0), (0.8, 600.0), x0=0.5, temperature=600.0)
    assert res_ok is not None
    with pytest.raises(ValueError, match="conflicts with endpoint temperatures"):
        tie_line(ax, (0.2, 600.0), (0.8, 600.0), x0=0.5, temperature=750.0)


def test_axes_stats_hist_step_stacked_multibar_and_edges() -> None:
    """Verify hist array bins, step/stacked/multi-bar cumulative & density modes, and hue stacking."""
    rng = np.random.default_rng(7)
    x1 = rng.normal(0.0, 1.0, 40)
    x2 = rng.normal(1.5, 1.0, 40)
    edges = np.linspace(-3.0, 4.0, 8)
    bin_w = float(edges[1] - edges[0])
    c1, _ = np.histogram(x1, bins=edges)
    c2, _ = np.histogram(x2, bins=edges)
    total_area = float((c1.sum() + c2.sum()) * bin_w)

    fig, axs = plt.subplots(nrows=2, ncols=3)
    # Explicit array bins + step + cumulative + density
    r0 = axs[0, 0].hist(
        [x1, x2], bins=edges, histtype="step", cumulative=True, density=True
    )
    # Stacked + cumulative + density
    r1 = axs[0, 1].hist(
        [x1, x2], bins=edges, stacked=True, cumulative=True, density=True
    )
    # Multi-bar + cumulative + density
    r2 = axs[0, 2].hist(
        [x1, x2], bins=edges, stacked=False, cumulative=True, density=True
    )
    # Empty inputs hit empty finite_parts early returns across all 3 emitters
    r3a = axs[1, 0].hist([np.array([]), np.array([])], histtype="step")
    r3b = axs[1, 0].hist([np.array([]), np.array([])], stacked=True)
    r3c = axs[1, 0].hist([np.array([]), np.array([])], stacked=False)
    # DataFrame hue with stacked=True
    df_h = pd.DataFrame(
        {"v": np.concatenate([x1, x2]), "g": (["A"] * 40) + (["B"] * 40)}
    )
    r4 = axs[1, 1].hist("v", hue="g", data=df_h, stacked=True, bins=6)
    # bins="auto" string fallback
    r5 = axs[1, 2].hist(x1, bins="auto")

    assert (
        r0 is axs[0, 0]
        and r1 is axs[0, 1]
        and r2 is axs[0, 2]
        and r3a is axs[1, 0]
        and r3b is axs[1, 0]
        and r3c is axs[1, 0]
        and r4 is axs[1, 1]
        and r5 is axs[1, 2]
    )

    spec = json.loads(fig.to_json())
    axes_spec = spec["axes"]
    # Panel (0,0): step cumulative density produces 2 Line series matching expected cumulative density
    step_s = axes_spec[0]["series"]
    assert len(step_s) == 2 and all("Line" in s for s in step_s)
    assert max(step_s[0]["Line"]["y"]) == pytest.approx(
        float(c1.sum()) / total_area, rel=1e-5
    )
    assert max(step_s[1]["Line"]["y"]) == pytest.approx(
        float(c2.sum()) / total_area, rel=1e-5
    )

    # Panel (0,1): stacked cumulative density -> 2 Bar series where bar1 bottoms == bar0 heights
    stk_s = axes_spec[1]["series"]
    assert len(stk_s) == 2 and all("Bar" in s for s in stk_s)
    exp_h0 = np.cumsum(c1, dtype=np.float64) / total_area
    exp_h1 = np.cumsum(c2, dtype=np.float64) / total_area
    assert np.allclose(stk_s[0]["Bar"]["heights"], exp_h0, rtol=1e-5)
    assert np.allclose(stk_s[1]["Bar"]["bottoms"], exp_h0, rtol=1e-5)
    assert np.allclose(stk_s[1]["Bar"]["heights"], exp_h1, rtol=1e-5)

    # Panel (0,2): multi-bar cumulative density -> each series normalized to its own total area
    mb_s = axes_spec[2]["series"]
    assert len(mb_s) == 2 and all("Bar" in s for s in mb_s)
    assert np.allclose(
        mb_s[0]["Bar"]["heights"],
        np.cumsum(c1, dtype=np.float64) / (float(x1.size) * bin_w),
        rtol=1e-5,
    )
    assert np.allclose(
        mb_s[1]["Bar"]["heights"],
        np.cumsum(c2, dtype=np.float64) / (float(x2.size) * bin_w),
        rtol=1e-5,
    )

    # Panel (1,0): all-NaN emits 0 series
    assert axes_spec[3]["series"] == []

    # Panel (1,1): DataFrame hue stacked -> 2 labeled Bar series ("A", "B"), 40 samples each
    hue_s = axes_spec[4]["series"]
    assert [s["Bar"]["label"] for s in hue_s] == ["A", "B"]
    assert sum(hue_s[0]["Bar"]["heights"]) == pytest.approx(40.0)
    assert sum(hue_s[1]["Bar"]["heights"]) == pytest.approx(40.0)
    assert np.allclose(hue_s[1]["Bar"]["bottoms"], hue_s[0]["Bar"]["heights"])

    # Panel (1,2): auto bins -> native Histogram with all 40 seeded values
    auto_s = axes_spec[5]["series"]
    assert len(auto_s) == 1 and "Histogram" in auto_s[0]
    assert np.allclose(auto_s[0]["Histogram"]["values"], x1)

    svg = fig.to_svg()
    assert "#0072b2" in svg.lower() and "#d55e00" in svg.lower()


def test_facet_subsets_categorical_horizontal_datetime_and_empty() -> None:
    """Verify FacetGrid numeric categories, horizontal strip/box/bar, datetime regplot, and empty subsets."""
    assert _global_categories(
        np.array([None, "a", "b"], dtype=object), dropna=True
    ) == ["a", "b"]
    assert _datetime_step_seconds(np.array([], dtype="datetime64[D]")) == pytest.approx(
        86400.0
    )
    assert _datetime_step_seconds(
        np.array(["2024-01-01"], dtype="datetime64[D]")
    ) == pytest.approx(86400.0)

    df = pd.DataFrame(
        {
            "cat_num": [1, 1, 2, 2, 1, 2],
            "val": [1.0, np.nan, 3.0, 4.0, 2.0, 5.0],
            "panel": ["P1", "P1", "P1", "P1", "P2", "P2"],
            "hue": ["H1", "H2", "H1", "H2", "H1", "H1"],
            "dt": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                    "2024-01-06",
                ]
            ),
            "empty_v": [np.nan] * 6,
        }
    )

    # Numeric discrete categories + horizontal violinplot & boxplot + NaNs
    g_strip = plt.FacetGrid(df, col="panel", hue="hue")
    g_strip.map_dataframe(plt.Axes.violinplot, x="val", y="cat_num")
    assert "P1" in g_strip.fig.to_svg()

    g_box = plt.FacetGrid(df, col="panel", hue="hue")
    g_box.map_dataframe(plt.Axes.boxplot, x="val", y="cat_num")
    assert "<rect" in g_box.fig.to_svg() or "<path" in g_box.fig.to_svg()

    # Single-series (no cat_col) boxplot via map()
    g_single = plt.FacetGrid(df, col="panel", hue="hue")
    g_single.map(plt.Axes.boxplot, "val")
    assert "<rect" in g_single.fig.to_svg() or "<path" in g_single.fig.to_svg()

    # Empty ecdf and regplot subsets + datetime regplot + numeric barh
    g_ecdf = plt.FacetGrid(df, col="panel")
    g_ecdf.map_dataframe(plt.Axes.ecdf, x="empty_v")
    assert "<svg" in g_ecdf.fig.to_svg()

    from plotato._facet_subsets import _plot_reg_subset

    fig_r, ax_r = plt.subplots()
    _plot_reg_subset(
        ax_r,
        df["dt"].to_numpy(),
        df["val"].to_numpy(),
        color="#2255aa",
        label="Reg",
        plot_kwargs={},
    )
    assert "<path" in fig_r.to_svg()

    fig_re, ax_re = plt.subplots()
    _plot_reg_subset(
        ax_re,
        df["cat_num"].to_numpy(),
        df["empty_v"].to_numpy(),
        color=None,
        label=None,
        plot_kwargs={},
    )
    assert "<svg" in fig_re.to_svg()

    g_barh = plt.FacetGrid(df, col="panel", hue="hue")
    g_barh.map_dataframe(plt.Axes.barh, y="cat_num", width="val")
    assert "<rect" in g_barh.fig.to_svg()


def test_codemode_exec_validation_patch_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _codemode_exec input guards, patch handling, output writing, and worker error mapping."""
    assert _png_dimensions(b"not-a-png") == (None, None)

    with pytest.raises(IsADirectoryError):
        _validate_output_path(str(tmp_path) + "/")
    with pytest.raises(RuntimeError, match="neither binary nor text"):
        _write_output_file(str(tmp_path / "out.svg"), {"format": "svg"})

    with pytest.raises(TypeError, match="JSON object"):
        _render_spec_in_process(
            "[1, 2, 3]", output_format="svg", dpi=100.0, backend=None
        )
    with pytest.raises(TypeError, match="JSON string or dict"):
        _render_spec_in_process(123, output_format="svg", dpi=100.0, backend=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        _render_spec_in_process(
            {"pad": "x" * (_MAX_SPEC_BYTES + 10)},
            output_format="svg",
            dpi=100.0,
            backend=None,
        )

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    spec_json = fig.to_json()

    with pytest.raises(ValueError, match="Unsupported output_format"):
        _render_spec_in_process(spec_json, output_format="bmp", dpi=100.0, backend=None)

    # _apply_rust_patch validation and string JSON patch
    with pytest.raises(TypeError, match="spec must be"):
        _apply_rust_patch(123, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="patch must be"):
        _apply_rust_patch(spec_json, 123)  # type: ignore[arg-type]
    patched, n_ops = _apply_rust_patch(
        spec_json, json.dumps([{"op": "replace", "path": "/dpi", "value": 120}])
    )
    assert n_ops == 1 and "120" in patched

    # _build_spec_via_rust_exec fallback to meta["text"] and empty error
    monkeypatch.setattr(
        "plotato._plotato.mcp_exec_json",
        lambda _args: json.dumps({"content": [{"text": json.dumps({"text": ""})}]}),
    )
    with pytest.raises(RuntimeError, match="did not produce a FigureSpec"):
        _build_spec_via_rust_exec(
            display_list=[{"op": "line"}],
            display_list_label="L",
            patch=[{"op": "replace", "path": "/dpi", "value": 100}],
        )

    # _execute_plot argument validation errors
    with pytest.raises(ValueError, match="cannot be combined with"):
        _execute_plot(code="fig, ax = plt.subplots()", patch=[])
    with pytest.raises(TypeError, match="output_format must be a string"):
        _execute_plot(spec=spec_json, output_format=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout_s must be"):
        _execute_plot(spec=spec_json, timeout_s=0.01)
    with pytest.raises(TypeError, match="output_path must be"):
        _execute_plot(spec=spec_json, output_path=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty Python source"):
        _execute_plot(code="   ")
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        _execute_plot(code="a = 1\n" * (_MAX_CODE_BYTES // 5))

    # Worker subprocess error mappings (empty stdout, PermissionError, SyntaxError, generic error, stderr)
    def make_run_stub(stdout: bytes, stderr: bytes = b"", rc: int = 0) -> object:
        return lambda *_a, **_kw: subprocess.CompletedProcess(
            ["python"], rc, stdout=stdout, stderr=stderr
        )

    monkeypatch.setattr(subprocess, "run", make_run_stub(b"", b"fatal crash", rc=1))
    with pytest.raises(CodeModeExecError, match="exited with code 1"):
        _execute_plot(code="fig, ax = plt.subplots()")

    for err_t, exc_cls in (
        ("PermissionError", PermissionError),
        ("SyntaxError", SyntaxError),
        ("CustomError", CodeModeExecError),
    ):
        payload = json.dumps(
            {"ok": False, "error_type": err_t, "error": "bad", "stderr": "warn"}
        ).encode()
        monkeypatch.setattr(subprocess, "run", make_run_stub(payload))
        with pytest.raises(exc_cls):
            _execute_plot(code="fig, ax = plt.subplots()")

    # Success with stderr included
    svg_txt = fig.to_svg()
    ok_payload = json.dumps(
        {
            "ok": True,
            "spec_json": spec_json,
            "layout_json": fig.layout_json(),
            "output_format": "svg",
            "mime_type": "image/svg+xml",
            "text": svg_txt,
            "size_bytes": len(svg_txt.encode("utf-8")),
            "stderr": "some warning",
        }
    ).encode()
    monkeypatch.setattr(subprocess, "run", make_run_stub(ok_payload))
    res, _raw = _execute_plot(code="fig, ax = plt.subplots()", output_format="svg")
    assert res["stderr"] == "some warning"
    assert (
        "<svg" in str(res.get("text", res.get("svg", "")))
        or res.get("output_format") == "svg"
    )
