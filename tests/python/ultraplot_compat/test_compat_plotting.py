"""Public-facing UltraPlot behavioral compatibility tests for Plotato."""

from __future__ import annotations

import io
import json
import re

import networkx as nx
import numpy as np
import pandas as pd
import pint
import pytest
import xarray as xr
from PIL import Image

import plotato as uplt


# ---------------------------------------------------------------------------
# Helpers: public JSON/SVG/PNG validation & non-blank ink verification
# ---------------------------------------------------------------------------


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    assert isinstance(png_bytes, bytes)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 500
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    assert rgba.ndim == 3 and rgba.shape[2] == 4
    assert rgba.shape[0] > 10 and rgba.shape[1] > 10
    return rgba


def _assert_render_ink(
    fig: uplt.Figure,
    *,
    min_ink_pixels: int = 30,
    dpi: int = 72,
) -> tuple[dict, str, np.ndarray]:
    """Export JSON, SVG, and PNG and assert non-empty output with visible ink."""
    spec = json.loads(fig.to_json())
    svg = fig.to_svg()
    assert svg.lstrip().startswith("<svg") and "</svg>" in svg

    png = fig.to_png(dpi=dpi)
    rgba = _decode_png_rgba(png)

    bg = rgba[0, 0, :3]
    diff = np.abs(rgba[:, :, :3].astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    ink_pixels = int(np.count_nonzero(diff > 8))
    assert ink_pixels >= min_ink_pixels, (
        f"Expected at least {min_ink_pixels} non-background pixels, found {ink_pixels}"
    )
    return spec, svg, rgba


def _series_of(spec: dict, ax_idx: int = 0) -> list[dict]:
    return spec["axes"][ax_idx]["series"]


def _rgba_key(color_obj: dict | str) -> tuple[float, ...]:
    if isinstance(color_obj, dict):
        return (
            round(float(color_obj.get("r", 0.0)), 3),
            round(float(color_obj.get("g", 0.0)), 3),
            round(float(color_obj.get("b", 0.0)), 3),
            round(float(color_obj.get("a", 1.0)), 3),
        )
    return (hash(str(color_obj)),)


def _svg_texts(svg: str) -> list[str]:
    return [
        re.sub(r"<[^>]+>", " ", m).strip()
        for m in re.findall(r"<text[^>]*>(.*?)</text>", svg, flags=re.DOTALL)
    ]


# ---------------------------------------------------------------------------
# 1. 1D Plotting Behavioral Tests
# ---------------------------------------------------------------------------


def test_plot_format_strings_and_colors() -> None:
    x = np.linspace(0.0, 5.0, 12)
    y1 = np.sin(x)
    y2 = np.cos(x)

    fig, ax = uplt.subplots()
    h1 = ax.plot(x, y1, "ko-", label="obs")
    h2 = ax.plot(x, y2, "C0", label="model")

    assert len(h1) == 1 and len(h2) == 1
    assert h1[0].get_marker() == "o"
    assert h1[0].get_linestyle() in ("-", "solid")

    spec, svg, _ = _assert_render_ink(fig)
    lines = [s["Line"] for s in _series_of(spec) if "Line" in s]
    assert len(lines) == 2
    assert _rgba_key(lines[0]["color"])[:3] == (0.0, 0.0, 0.0)
    assert lines[0]["marker"] is not None
    assert _rgba_key(lines[0]["color"]) != _rgba_key(lines[1]["color"])
    assert "<svg" in svg
    uplt.close(fig)


def test_plot_multi_group_positional_args() -> None:
    x = np.linspace(0.0, 4.0, 15)
    fig, ax = uplt.subplots()
    handles = ax.plot(x, np.sin(x), "r--", x, np.cos(x), "b:")

    assert len(handles) == 2
    spec, _, _ = _assert_render_ink(fig)
    lines = [s["Line"] for s in _series_of(spec) if "Line" in s]
    assert len(lines) == 2
    assert _rgba_key(lines[0]["color"]) != _rgba_key(lines[1]["color"])
    assert lines[0]["linestyle"] != lines[1]["linestyle"]
    uplt.close(fig)


def test_plot_2d_column_iteration() -> None:
    rng = np.random.default_rng(101)
    y = rng.normal(size=(20, 4)).cumsum(axis=0)

    fig, ax = uplt.subplots()
    handles = ax.plot(y)

    assert len(handles) == 4
    spec, _, _ = _assert_render_ink(fig)
    lines = [s["Line"] for s in _series_of(spec) if "Line" in s]
    assert len(lines) == 4
    assert len({_rgba_key(ln["color"]) for ln in lines}) == 4
    assert np.allclose(lines[0]["x"], np.arange(20))
    uplt.close(fig)


def test_plot_autoformat_xarray_and_pint() -> None:
    da = xr.DataArray(
        np.array([280.0, 285.0, 290.0]),
        dims=("height",),
        coords={
            "height": xr.DataArray(
                [0.0, 1.0, 2.0],
                dims=("height",),
                attrs={"long_name": "Altitude", "units": "km"},
            )
        },
        attrs={"long_name": "Temperature", "units": "K"},
        name="T",
    )

    ureg = pint.UnitRegistry()
    qx = np.linspace(0.0, 4.0, 8) * ureg.meter
    qy = np.linspace(1.0, 9.0, 8) * ureg.second

    fig, axs = uplt.subplots(ncols=3, share=False)
    axs[0].plot(da)
    axs[1].plot(qx, qy)
    axs[2].plot(qx, qy, autoformat=False)

    assert "Altitude" in axs[0].get_xlabel()
    assert "Temperature" in axs[0].get_ylabel()
    assert "meter" in axs[1].get_xlabel() or "m" in axs[1].get_xlabel()
    assert "second" in axs[1].get_ylabel() or "s" in axs[1].get_ylabel()
    assert axs[2].get_xlabel() == ""
    assert axs[2].get_ylabel() == ""

    _assert_render_ink(fig)
    uplt.close(fig)


def test_plot_autoformat_dataframe_index_name() -> None:
    df = pd.DataFrame(
        {"Alpha": [1.0, 2.5, 4.0], "Beta": [2.0, 1.5, 3.0]},
        index=pd.Index([10, 20, 30], name="Time (s)"),
    )
    fig, ax = uplt.subplots()
    ax.plot(df, legend="ul")
    assert ax.get_xlabel() == "Time (s)"
    uplt.close(fig)


def test_plot_and_bar_negpos() -> None:
    x = np.linspace(0.0, 2.0 * np.pi, 40)
    y = np.sin(x)
    bx = np.arange(6, dtype=np.float64)
    by = np.array([2.0, -1.5, 3.0, -2.5, 1.0, -0.5])

    fig, axs = uplt.subplots(ncols=3, share=False)
    axs[0].plot(x, y, negpos=True, poscolor="#d62728", negcolor="#1f77b4")
    bars_v = axs[1].bar(bx, by, negpos=True, alpha=0.8)
    bars_h = axs[2].barh(bx, by, negpos=True, alpha=0.8)

    assert len(bars_v) >= 1
    assert len(bars_h) >= 1

    spec, _, _ = _assert_render_ink(fig)
    line_cols = {
        _rgba_key(s["Line"]["color"]) for s in _series_of(spec, 0) if "Line" in s
    }
    assert len(line_cols) == 2
    bar_v_cols = {
        _rgba_key(s["Bar"]["color"]) for s in _series_of(spec, 1) if "Bar" in s
    }
    bar_h_cols = {
        _rgba_key(s["Bar"]["color"]) for s in _series_of(spec, 2) if "Bar" in s
    }
    assert len(bar_v_cols) == 2
    assert len(bar_h_cols) == 2
    uplt.close(fig)


def test_bar_relative_and_absolute_width() -> None:
    x = [0.0, 10.0]
    h = [1.0, 2.0]

    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].bar(x, h, absolute_width=False)  # relative width scales with step=10 -> 8.0
    axs[1].bar(x, h, absolute_width=True)  # raw width 0.8

    spec, _, _ = _assert_render_ink(fig)
    b_rel = [s["Bar"] for s in _series_of(spec, 0) if "Bar" in s][0]
    b_abs = [s["Bar"] for s in _series_of(spec, 1) if "Bar" in s][0]
    assert b_rel["width"] == pytest.approx(8.0, rel=1e-4)
    assert b_abs["width"] == pytest.approx(0.8, rel=1e-4)
    uplt.close(fig)


def test_bar_default_relative_width() -> None:
    fig, ax = uplt.subplots()
    ax.bar([0.0, 10.0], [1.0, 2.0])
    spec = json.loads(fig.to_json())
    b_rel = [s["Bar"] for s in _series_of(spec, 0) if "Bar" in s][0]
    assert b_rel["width"] == pytest.approx(8.0, rel=1e-4)
    uplt.close(fig)


def test_bar_vector_widths_and_props() -> None:
    x = np.arange(5, dtype=np.float64)
    h = np.arange(1, 6, dtype=np.float64)
    widths = [0.3, 0.5, 0.7, 0.4, 0.6]

    fig, ax = uplt.subplots()
    bars = ax.bar(
        x,
        h,
        width=widths,
        absolute_width=True,
        edgecolor=["#111111", "#222222", "#333333", "#444444", "#555555"],
        alpha=np.linspace(0.4, 1.0, 5),
        hatch=[None, "//", None, "//", None],
    )
    assert len(bars) >= 1
    spec, _, _ = _assert_render_ink(fig)
    bar_series = [s["Bar"] for s in _series_of(spec) if "Bar" in s]
    assert len(bar_series) == 5
    assert [b["width"] for b in bar_series] == pytest.approx(widths)
    uplt.close(fig)


def test_bar_stacked_and_bar_labels() -> None:
    positions = np.array([1.0, 2.0, 3.0])
    values = np.array([[1.0, 2.0, 3.0], [4.0, 2.0, 1.0], [2.0, 3.0, 4.0]])
    original = values.copy()

    fig, axs = uplt.subplots(ncols=3, share=False)
    c_v = axs[0].bar(positions, values, stacked=True)
    c_h = axs[1].barh(positions, values, stacked=True)
    df = pd.DataFrame(
        {"Pct": [25.3, 42.1, 18.7, 65.2]}, index=["Apple", "Banana", "Orange", "Grape"]
    )
    axs[2].barh(y="Pct", data=df, bar_labels=True)

    assert len(c_v) == 3 and len(c_h) == 3
    np.testing.assert_array_equal(values, original)

    spec, svg, _ = _assert_render_ink(fig)
    v_bars = [s["Bar"] for s in _series_of(spec, 0) if "Bar" in s]
    assert len(v_bars) == 3
    assert np.allclose(v_bars[1]["bottoms"], values[:, 0])
    assert np.allclose(v_bars[2]["bottoms"], values[:, :2].sum(axis=1))
    assert "65.2" in svg or "42.1" in svg
    uplt.close(fig)


def test_hist_and_histh_2d_dodged_overlaid_unfilled_labels() -> None:
    rng = np.random.default_rng(12)
    data = rng.normal(size=(80, 3)) + np.array([0.0, 1.2, 2.4])

    fig, axs = uplt.subplots(ncols=4, share=False)
    axs[0].hist(data, bins=10, labels=["A", "B", "C"], legend="ur")
    axs[1].hist(data, bins=10, stack=True, ec="k")
    axs[2].hist(data, bins=10, fill=False)
    axs[3].histh(data[:, 0], bins=12, color="teal", ec="k")

    spec, svg, _ = _assert_render_ink(fig)
    hist3 = [s["Histogram"] for s in _series_of(spec, 3) if "Histogram" in s]
    assert len(hist3) == 1 and hist3[0]["horizontal"] is True
    assert len(_series_of(spec, 2)) >= 3
    texts = _svg_texts(svg)
    assert "A" in texts and "B" in texts and "C" in texts
    uplt.close(fig)


def test_boxplot_and_violinplot_colors_means_medians_inhomogeneous() -> None:
    rng = np.random.default_rng(22)
    inhom = [
        rng.normal(0.0, 1.0, 35),
        rng.normal(1.5, 0.7, 90),
        rng.normal(-0.8, 1.2, 55),
    ]

    fig, axs = uplt.subplots(ncols=4, share=False)
    b_res = axs[0].boxplot(
        inhom, labels=["G1", "G2", "G3"], cycle="pastel2", means=True
    )
    v_res = axs[1].violinplot(
        inhom, labels=["G1", "G2", "G3"], fillcolor="gray6", means=True, medians=True
    )
    axs[2].boxh(
        inhom, labels=["G1", "G2", "G3"], cycle=["#e76f51", "#2a9d8f", "#264653"]
    )
    axs[3].violinh(inhom, labels=["G1", "G2", "G3"], cycle="pastel1")

    assert len(b_res) == 3
    assert len(v_res) == 3

    spec, _, _ = _assert_render_ink(fig)
    assert len([s["BoxPlot"] for s in _series_of(spec, 0) if "BoxPlot" in s]) >= 1
    assert len([s["ViolinPlot"] for s in _series_of(spec, 1) if "ViolinPlot" in s]) >= 1
    bh = [s["BoxPlot"] for s in _series_of(spec, 2) if "BoxPlot" in s][0]
    vh = [s["ViolinPlot"] for s in _series_of(spec, 3) if "ViolinPlot" in s][0]
    assert bh["horizontal"] is True
    assert vh["horizontal"] is True
    uplt.close(fig)


def test_scatter_fc_ec_sizes_area_size_and_rgba_cmap() -> None:
    rng = np.random.default_rng(33)
    x = np.arange(8, dtype=np.float64)
    y = rng.normal(size=8)
    c_vals = np.linspace(0.0, 10.0, 8)
    rgba = np.column_stack(
        [np.linspace(0.1, 0.9, 8), np.full(8, 0.3), np.full(8, 0.7), np.full(8, 0.9)]
    )

    fig, axs = uplt.subplots(ncols=4, share=False)
    h0 = axs[0].scatter(x, y, s=60, fc="none", ec="red")
    assert h0.get_sizes()[0] == pytest.approx(60.0)

    h1 = axs[1].scatter(x, y, size=[4, 6, 8, 10, 12, 14, 16, 18], area_size=False)
    assert h1.get_sizes()[0] == pytest.approx(16.0)

    m = axs[2].scatter(x, y, c=c_vals, cmap="Viridis", colorbar="b")
    assert isinstance(m, uplt.Mappable)
    assert "viridis" in m.colormap.lower()

    with pytest.warns(UserWarning, match="RGB\\(A\\)"):
        axs[3].scatter(x, y, c=rgba, cmap="Reds")

    _assert_render_ink(fig)
    uplt.close(fig)


def test_errorbar_2d_asymmetric_yerr() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 3.5, 2.8, 4.2, 3.9])
    yerr = np.array([[0.2, 0.4, 0.1, 0.5, 0.3], [0.6, 0.2, 0.8, 0.3, 0.7]])
    xerr = np.full(5, 0.15)

    fig, ax = uplt.subplots()
    ax.errorbar(x, y, yerr=yerr, xerr=xerr, color="#1f77b4", capsize=4.0, label="asym")

    spec, _, _ = _assert_render_ink(fig)
    eb = [s["ErrorBar"] for s in _series_of(spec) if "ErrorBar" in s]
    assert len(eb) == 1
    assert eb[0]["yerr"] is not None and eb[0]["xerr"] is not None
    assert np.allclose(eb[0]["y"], y)
    assert np.allclose(eb[0]["yerr_low"], yerr[0])
    assert np.allclose(eb[0]["yerr"], yerr[1])
    uplt.close(fig)


def test_fill_between_and_area_stacked_facecolor_legend() -> None:
    x = np.linspace(0.0, 4.0, 25)
    y_mat = np.column_stack(
        [1.0 + 0.3 * np.sin(x), 0.8 + 0.2 * np.cos(x), 0.5 + 0.1 * x]
    )

    fig, axs = uplt.subplots(ncols=3, share=False)
    axs[0].fill_between(
        x,
        np.sin(x) - 0.3,
        np.sin(x) + 0.3,
        facecolor="teal",
        alpha=0.4,
        label="CI",
        legend="ur",
    )
    axs[1].area(x, y_mat, stack=True, labels=["S1", "S2", "S3"], legend="ul")
    axs[2].areax(x, y_mat, stack=True, labels=["H1", "H2", "H3"])

    spec, svg, _ = _assert_render_ink(fig)
    fb0 = [s for s in _series_of(spec, 0) if "FillBetween" in s]
    fb1 = [s for s in _series_of(spec, 1) if "FillBetween" in s]
    assert len(fb0) == 1
    assert len(fb1) == 3
    texts = _svg_texts(svg)
    assert "CI" in texts and "S1" in texts and "S3" in texts
    uplt.close(fig)


def test_parametric_categorical_midpoint_split_and_explicit_colors() -> None:
    rng = np.random.default_rng(44)
    vals = rng.random(5)

    fig, axs = uplt.subplots(ncols=3, share=False)
    m_cat = axs[0].parametric(vals, c=list("abcde"), lw=10, colorbar="b")
    assert isinstance(m_cat, uplt.Mappable)

    m_list = axs[1].parametric(
        np.arange(5, dtype=np.float64),
        rng.random(5),
        color=["#ff0000", "#00ff00", "#0000ff", "#ffaa00", "#aa00ff"],
        lw=3,
    )
    assert isinstance(m_list, uplt.Mappable)

    m_mono = axs[2].parametric(
        np.arange(5, dtype=np.float64),
        rng.random(5),
        color="black",
        lw=2,
        label="mono",
        legend="ul",
    )
    assert isinstance(m_mono, uplt.Mappable)

    spec, _, _ = _assert_render_ink(fig)
    lines0 = [s["Line"] for s in _series_of(spec, 0) if "Line" in s]
    assert len(lines0) == 5
    assert len({_rgba_key(ln["color"]) for ln in lines0}) >= 4
    uplt.close(fig)


def test_lollipop_and_lollipoph() -> None:
    df = pd.DataFrame(
        {"A": [1.0, 2.5, 1.8, 3.2], "B": [0.7, 1.9, 2.8, 2.1]},
        index=["r1", "r2", "r3", "r4"],
    )
    fig, axs = uplt.subplots(ncols=3, share=False)
    axs[0].lollipop([0, 1, 2, 3], [1.2, 2.6, 0.9, 2.1], stemcolor="green", marker="d")
    axs[1].lollipoph(df)
    axs[2].lollipoph([0, 1, 2], [2.0, 3.0, 1.5])

    spec, _, _ = _assert_render_ink(fig)
    assert len(_series_of(spec, 0)) >= 2
    assert len(_series_of(spec, 1)) >= 2
    uplt.close(fig)


def test_pie_pandas_series_and_labels() -> None:
    series = pd.Series([15.0, 30.0, 45.0, 10.0], index=["foo", "bar", "baz", "biff"])
    df = pd.DataFrame({"y": [10, 20, 30, 40]}, index=pd.Index(list("abcd"), name="cat"))

    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].pie(series, cycle="blues", ec="k")
    axs[0].pie_label(fmt="%.0f%%")
    axs[1].pie(df["y"], cycle="reds", autopct=True)

    spec, svg, _ = _assert_render_ink(fig)
    pie0 = [s["Pie"] for s in _series_of(spec, 0) if "Pie" in s][0]
    assert pie0["labels"] == ["foo", "bar", "baz", "biff"]
    texts = _svg_texts(svg)
    assert "foo" in texts and "baz" in texts
    uplt.close(fig)


def test_pie_label_brace_percent_fmt() -> None:
    fig, ax = uplt.subplots()
    ax.pie([25.0, 75.0], labels=["A", "B"])
    ax.pie_label(fmt="{:.0f}%")
    uplt.close(fig)


def test_triplot_tricontour_tricontourf() -> None:
    x = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.5])
    y = np.array([0.0, 0.0, 1.0, 2.0, 2.0, 1.0])
    z = np.array([0.0, 1.0, -1.0, 0.0, 2.0, 0.6])
    triangles = np.array([[0, 1, 5], [1, 4, 5], [4, 3, 5], [3, 2, 5], [2, 0, 5]])
    df = {"x": x, "y": y, "z": z}

    fig, axs = uplt.subplots(ncols=3, share=False)
    m0 = axs[0].tricontourf(x, y, z, triangles=triangles, levels=12, cmap="PuBu")
    axs[0].triplot(x, y, triangles, "ko-")
    m1 = axs[1].tricontour("x", "y", "z", data=df, levels=6, cmap="Viridis")
    m2 = axs[2].tricontourf("x", "y", "z", data=df, levels=8, cmap="Plasma")

    assert isinstance(m0, uplt.Mappable)
    assert isinstance(m1, uplt.Mappable)
    assert isinstance(m2, uplt.Mappable)
    _assert_render_ink(fig)
    uplt.close(fig)


# ---------------------------------------------------------------------------
# 2. 2D Plotting Behavioral Tests
# ---------------------------------------------------------------------------


def test_pcolormesh_pcolor_imshow_discrete_and_levels() -> None:
    rng = np.random.default_rng(55)
    data = 10.0 + rng.normal(0.0, 1.0, size=(12, 12)).cumsum(axis=0).cumsum(axis=1)

    fig, axs = uplt.subplots(ncols=4, share=False)
    m_pc = axs[0].pcolor(data, cmap="Viridis", colorbar="b")
    m_pm_cont = axs[1].pcolormesh(data, discrete=False, cmap="Viridis", colorbar="b")
    m_im = axs[2].imshow(data, cmap="oslo", colorbar="b")
    m_lvl = axs[3].pcolormesh(
        data, levels=[5.0, 10.0, 15.0, 20.0], cmap="Plasma", colorbar="b"
    )

    assert m_pc.levels is not None and isinstance(m_pc.norm, uplt.DiscreteNorm)
    assert m_im.levels is None and not isinstance(m_im.norm, uplt.DiscreteNorm)
    assert not isinstance(m_pm_cont.norm, uplt.DiscreteNorm)
    assert list(m_lvl.levels) == [5.0, 10.0, 15.0, 20.0]

    _assert_render_ink(fig)
    uplt.close(fig)


def test_2d_diverging_and_vcenter() -> None:
    rng = np.random.default_rng(66)
    pos_data = rng.random((8, 8)) * 5.0 + 1.0
    div_data = rng.random((8, 8)) * 10.0 - 5.0

    fig, axs = uplt.subplots(ncols=3, share=False)
    m_pos = axs[0].pcolor(pos_data, cmap="RdBu", discrete=False, colorbar="b")
    m_div = axs[1].pcolor(div_data, cmap="RdBu", discrete=False, colorbar="b")
    m_vc = axs[2].pcolor(pos_data, vcenter=3.0, discrete=False, colorbar="b")

    assert not isinstance(m_pos.norm, uplt.DivergingNorm)
    assert isinstance(m_div.norm, uplt.DivergingNorm)
    assert m_div.norm.vcenter == pytest.approx(0.0)
    assert isinstance(m_vc.norm, uplt.DivergingNorm)
    assert m_vc.norm.vcenter == pytest.approx(3.0)

    _assert_render_ink(fig)
    uplt.close(fig)


def test_2d_auto_diverging_default_cmap_and_norm_conflict() -> None:
    rng = np.random.default_rng(67)
    div_data = rng.random((6, 6)) * 10.0 - 5.0
    fig, ax = uplt.subplots()
    m = ax.pcolor(div_data, discrete=False)
    assert isinstance(m.norm, uplt.DivergingNorm)
    with pytest.raises(ValueError, match="vcenter"):
        ax.pcolor(div_data, norm=uplt.Normalize(), vcenter=1.0)
    uplt.close(fig)


@pytest.mark.parametrize("extend", ["neither", "min", "max", "both"])
def test_2d_extend_both_min_max_neither(extend: str) -> None:
    rng = np.random.default_rng(77)
    data = rng.random((10, 10))
    levels = np.linspace(0.1, 0.9, 6)

    fig, axs = uplt.subplots(ncols=2, share=False)
    m_cf = axs[0].contourf(data, levels=levels, extend=extend, cmap="Viridis")
    axs[0].colorbar(m_cf, loc="r", extend=extend)
    m_pm = axs[1].pcolormesh(data, levels=levels, extend=extend, cmap="Fire")
    axs[1].colorbar(m_pm, loc="r", extend=extend)

    assert isinstance(m_cf, uplt.Mappable) and isinstance(m_pm, uplt.Mappable)

    spec, _, _ = _assert_render_ink(fig)
    cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert len(cb_guides) == 2
    assert all(cb["extend"].lower() == extend for cb in cb_guides)
    uplt.close(fig)


def test_2d_colorbar_auto_extend_forwarding() -> None:
    data = np.linspace(0.0, 1.0, 25).reshape(5, 5)
    fig, ax = uplt.subplots()
    ax.contourf(
        data, levels=[0.2, 0.5, 0.8], extend="both", cmap="Viridis", colorbar="r"
    )
    spec = json.loads(fig.to_json())
    cb = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g][0]
    assert cb["extend"].lower() == "both"
    uplt.close(fig)


def test_contour_and_contourf_labels_edgecolor_colors() -> None:
    rng = np.random.default_rng(88)
    data = rng.normal(0.0, 2.0, size=(12, 12))

    fig, axs = uplt.subplots(ncols=3, share=False)
    m0 = axs[0].contourf(
        data,
        edgecolor="k",
        linewidth=1.2,
        labels=True,
        labels_kw={"color": "k"},
        cmap="Viridis",
    )
    m1 = axs[1].contour(
        data,
        levels=[-1.5, 0.0, 1.5],
        colors=["#1f77b4", "#2ca02c", "#d62728"],
        linewidths=1.6,
    )
    m2 = axs[2].contour(data, color="k")

    assert isinstance(m0, uplt.Mappable)
    assert isinstance(m1, uplt.Mappable)
    assert isinstance(m2, uplt.Mappable)

    spec, _, _ = _assert_render_ink(fig)
    assert len(_series_of(spec, 0)) >= 2
    uplt.close(fig)


def test_2d_cell_edge_coords_to_centers_and_data_z() -> None:
    rng = np.random.default_rng(99)
    x = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    y = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    xedges = uplt.edges(x)
    yedges = uplt.edges(y)
    data = rng.random((y.size, x.size))
    ds = {"x": x, "y": y, "z": data}

    fig, axs = uplt.subplots(ncols=4, share=False)
    axs[0].pcolormesh(x, y, data)
    axs[1].pcolormesh(xedges, yedges, data)
    axs[2].contourf(xedges, yedges, data)
    axs[3].pcolormesh("x", "y", "z", data=ds, cmap="Grays")
    fig_im, ax_im = uplt.subplots()
    ax_im.imshow(z="z", data=ds, cmap="Viridis")

    spec, _, _ = _assert_render_ink(fig)
    _assert_render_ink(fig_im)
    pm0 = [s["QuadMesh"] for s in _series_of(spec, 0) if "QuadMesh" in s][0]
    pm1 = [s["QuadMesh"] for s in _series_of(spec, 1) if "QuadMesh" in s][0]
    assert np.allclose(pm0["x_edges"], pm1["x_edges"])
    assert np.allclose(pm0["y_edges"], pm1["y_edges"])
    uplt.close(fig)
    uplt.close(fig_im)


def test_2d_levels_warning_on_conflicting_flags() -> None:
    rng = np.random.default_rng(109)
    data = rng.random((10, 10)) * 5.0
    x_pts = rng.random(200)
    y_pts = rng.random(200)

    fig, axs = uplt.subplots(ncols=3, share=False)
    with pytest.warns(UserWarning):
        axs[0].contour(data, levels=uplt.arange(0, 5, 1), symmetric=True)
    with pytest.warns(UserWarning):
        axs[1].contourf(data, levels=np.linspace(0, 5, 6), locator=5)
    with pytest.warns(UserWarning):
        axs[2].hexbin(
            x_pts, y_pts, levels=np.arange(1, 10), gridsize=8, locator=2, cmap="Blues"
        )

    _assert_render_ink(fig)
    uplt.close(fig)


def test_quiver_2_3_4_5_args_and_colormapping() -> None:
    gx = np.linspace(-2.0, 2.0, 8)
    gy = np.linspace(-2.0, 2.0, 8)
    X, Y = np.meshgrid(gx, gy)
    U = -Y
    V = X
    speed = np.hypot(U, V)

    fig, axs = uplt.subplots(ncols=4, share=False)
    axs[0].quiver(U, V)
    m3 = axs[1].quiver(U, V, speed, cmap="Viridis")
    axs[2].quiver(X, Y, U, V, color="#2b5b84")
    m5 = axs[3].quiver(X, Y, U, V, speed, cmap="Plasma", colorbar="r")

    assert isinstance(m3, uplt.Mappable)
    assert isinstance(m5, uplt.Mappable)
    _assert_render_ink(fig)
    uplt.close(fig)


def test_streamplot_2arg_and_color_ndarray() -> None:
    gx = np.linspace(-3.0, 3.0, 14)
    gy = np.linspace(-3.0, 3.0, 14)
    X, Y = np.meshgrid(gx, gy)
    U = -Y
    V = X
    speed = np.hypot(U, V)

    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].streamplot(U, V)
    m = axs[1].streamplot(X, Y, U, V, color=speed, cmap="Viridis", colorbar="r")

    assert isinstance(m, uplt.Mappable)
    _assert_render_ink(fig)
    uplt.close(fig)


def test_curved_quiver_rk4_lines_and_nan_handling() -> None:
    gx = np.linspace(-2.0, 2.0, 16)
    gy = np.linspace(-2.0, 2.0, 16)
    X, Y = np.meshgrid(gx, gy)
    U = -Y
    V = X
    speed = np.hypot(U, V)

    U_nan = U.copy()
    V_nan = V.copy()
    mask = (np.abs(X) < 0.4) & (np.abs(Y) < 0.4)
    U_nan[mask] = np.nan
    V_nan[mask] = np.nan

    fig, axs = uplt.subplots(ncols=2, share=False)
    m0 = axs[0].curved_quiver(
        X,
        Y,
        U,
        V,
        color=speed,
        cmap="Viridis",
        arrow_at_end=True,
        grains=8,
        colorbar="r",
    )
    m1 = axs[1].curved_quiver(X, Y, U_nan, V_nan, color=speed, cmap="Plasma", grains=8)

    assert hasattr(m0, "lines") and len(m0.lines.get_segments()) > 0
    assert all(np.isfinite(seg).all() for seg in m0.lines.get_segments())
    assert hasattr(m1, "lines") and len(m1.lines.get_segments()) > 0
    assert all(np.isfinite(seg).all() for seg in m1.lines.get_segments())

    _assert_render_ink(fig)
    uplt.close(fig)


def test_hexbin_and_hist2d() -> None:
    rng = np.random.default_rng(115)
    x = rng.normal(size=400)
    y = 0.6 * x + rng.normal(scale=0.7, size=400)

    fig, axs = uplt.subplots(ncols=2, share=False)
    m_hb = axs[0].hexbin(x, y, gridsize=12, cmap="Blues", colorbar="r")
    m_h2 = axs[1].hist2d(x, y, bins=16, cmap="Fire", colorbar="r")

    assert isinstance(m_hb, uplt.Mappable)
    assert isinstance(m_h2, uplt.Mappable)
    _assert_render_ink(fig)
    uplt.close(fig)


def test_heatmap_labels_with_nans() -> None:
    rng = np.random.default_rng(121)
    mat = rng.random((6, 6))
    mat[0, 0] = np.nan
    mat[2:4, 2:4] = np.nan

    fig, ax = uplt.subplots()
    m = ax.heatmap(mat, labels=True, cmap="Viridis")

    assert isinstance(m, uplt.Mappable)
    _, svg, _ = _assert_render_ink(fig)
    texts = [t.strip().lower() for t in _svg_texts(svg)]
    assert "nan" not in texts
    uplt.close(fig)


# ---------------------------------------------------------------------------
# 3. Statistical, Specialized & Groupby Plotting Tests
# ---------------------------------------------------------------------------


def test_beeswarm_vertical_categorical() -> None:
    rng = np.random.default_rng(131)
    groups = [rng.normal(loc=i * 1.2, scale=0.5, size=25) for i in range(3)]

    fig, ax = uplt.subplots()
    ret = ax.beeswarm(
        groups, labels=["Ctrl", "Low", "High"], orientation="vertical", ss=26, alpha=0.8
    )
    assert ret is ax

    spec, svg, _ = _assert_render_ink(fig)
    sc_series = [s["Scatter"] for s in _series_of(spec) if "Scatter" in s]
    assert len(sc_series) == 3
    for sc in sc_series:
        pts = np.column_stack([sc["x"], sc["y"]])
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        assert float(np.min(dists)) > 1e-3
    texts = _svg_texts(svg)
    assert "Ctrl" in texts and "High" in texts
    uplt.close(fig)


def test_beeswarm_horizontal_feature_values_default_burd_colorbar() -> None:
    rng = np.random.default_rng(141)
    n_pts, n_cats = 30, 4
    data = np.column_stack([rng.normal(i * 0.8, 0.6, n_pts) for i in range(n_cats)])
    levels = np.tile(np.arange(n_cats, dtype=np.float64), (n_pts, 1))
    fv = rng.standard_normal((n_pts, n_cats))

    fig, ax = uplt.subplots()
    m = ax.beeswarm(
        data,
        levels,
        feature_values=fv,
        orientation="horizontal",
        ss=28,
        colorbar="r",
        colorbar_kw={"title": "Feature Score"},
    )
    ax.format(yticks=np.arange(n_cats), yticklabels=["F0", "F1", "F2", "F3"])

    assert isinstance(m, uplt.Mappable)
    assert m.colormap == "BuRd"
    assert m.levels is not None and len(m.levels) >= 3

    spec, svg, _ = _assert_render_ink(fig)
    cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert len(cb_guides) == 1
    assert "Feature Score" in svg
    uplt.close(fig)


def test_beeswarm_singular_horizontal_default() -> None:
    rng = np.random.default_rng(151)
    vals = rng.normal(0.0, 1.0, size=35)

    fig, ax = uplt.subplots()
    ret = ax.beeswarm(vals)
    assert ret is ax

    spec, _, _ = _assert_render_ink(fig)
    sc = [s["Scatter"] for s in _series_of(spec) if "Scatter" in s][0]
    assert np.all(np.abs(sc["y"]) <= 0.6)
    assert np.ptp(sc["x"]) > 1.0
    uplt.close(fig)


def test_ridgeline_and_ridgelineh_cmap_and_facecolor() -> None:
    rng = np.random.default_rng(161)
    data = [rng.normal(i * 0.8, 0.9, 150) for i in range(4)]
    labels = ["Alpha", "Beta", "Gamma", "Delta"]

    fig, axs = uplt.subplots(ncols=3, share=False)
    a0 = axs[0].ridgeline(data, labels=labels, overlap=0.6, cmap="Viridis", alpha=0.8)
    a1 = axs[1].ridgelineh(
        data, labels=labels, overlap=0.5, facecolor="skyblue", alpha=0.7
    )
    a2 = axs[2].ridgeline(
        data,
        labels=labels,
        facecolor=["#e63946", "#2a9d8f", "#457b9d", "#e9c46a"],
        edgecolor="k",
    )

    assert len(a0) == 4 and len(a1) == 4 and len(a2) == 4
    _, svg, _ = _assert_render_ink(fig)
    texts = _svg_texts(svg)
    assert "Alpha" in texts and "Delta" in texts
    uplt.close(fig)


def test_ridgeline_hist_true_and_continuous_positions() -> None:
    rng = np.random.default_rng(171)
    data = [rng.normal(i * 1.2, 0.8, 120) for i in range(4)]
    depths = [0.0, 10.0, 25.0, 50.0]

    fig, axs = uplt.subplots(ncols=3, share=False)
    a0 = axs[0].ridgeline(data, hist=True, bins=16, cmap="Plasma")
    a1 = axs[1].ridgeline(data, hist=True, histtype="bar", bins=12)
    a2 = axs[2].ridgeline(
        data, labels=["0m", "10m", "25m", "50m"], positions=depths, cmap="CoolWarm"
    )

    assert len(a0) == 4 and len(a1) == 4 and len(a2) == 4
    _assert_render_ink(fig)
    uplt.close(fig)


def test_ridgeline_error_validation() -> None:
    data = [np.random.default_rng(1).normal(size=50) for _ in range(3)]
    fig, ax = uplt.subplots()

    with pytest.raises(ValueError, match="No valid distributions"):
        ax.ridgeline([[], []])
    with pytest.raises(ValueError, match="Number of labels"):
        ax.ridgeline(data, labels=["A", "B"])
    with pytest.raises(ValueError, match="Number of positions"):
        ax.ridgeline(data, positions=[0.0, 1.0])
    uplt.close(fig)


def test_raincloud_vertical_horizontal_and_components() -> None:
    rng = np.random.default_rng(181)
    data = [
        rng.normal(0.0, 1.0, 40),
        rng.normal(2.0, 0.8, 50),
        rng.normal(-0.5, 1.1, 45),
    ]

    fig, axs = uplt.subplots(ncols=3, share=False)
    axs[0].raincloud(data, labels=["A", "B", "C"], orientation="v", seed=42)
    axs[1].raincloud(data, labels=["A", "B", "C"], orientation="h", seed=42)
    axs[2].raincloud(data, show_box=False, show_points=True, seed=42)

    with pytest.raises(ValueError, match="positions length"):
        axs[0].raincloud(data, positions=[0.0, 1.0])

    _, svg, _ = _assert_render_ink(fig)
    texts = _svg_texts(svg)
    assert "A" in texts and "C" in texts
    uplt.close(fig)


def test_sankey_classic_flows() -> None:
    fig, ax = uplt.subplots()
    diagram = ax.sankey(
        flows=[1.0, -0.6, -0.4],
        labels=["in", "out_a", "out_b"],
        orientations=[0, 1, -1],
        trunklength=1.1,
        facecolor="red",
        edgecolor="blue",
        linewidth=1.5,
    )
    assert getattr(diagram, "patch", None) is not None
    assert len(diagram.flows) == 3
    assert diagram.patch.get_linewidth() == pytest.approx(1.5)

    _, svg, _ = _assert_render_ink(fig)
    texts = _svg_texts(svg)
    assert any("in" in t for t in texts) and any("out_a" in t for t in texts)
    uplt.close(fig)


def test_sankey_layered_nodes_flows_styles_and_errors() -> None:
    nodes = ["Budget", "Ops", "R&D", "Marketing"]
    flows = [
        ("Budget", "Ops", 5.0),
        ("Budget", "R&D", 3.0),
        ("Budget", "Marketing", 2.0),
    ]

    fig, axs = uplt.subplots(ncols=2, share=False)
    d0 = axs[0].sankey(
        nodes=nodes,
        flows=flows,
        style="budget",
        flow_labels=True,
        value_format="{:.1f}",
        node_label_box=True,
    )
    d1 = axs[1].sankey(
        flows=[{"source": "A", "target": "X", "value": 0.2}, ("A", "Y", 2.0)],
        flow_other=0.5,
        other_label="Other",
        node_labels=True,
    )

    assert len(d0.nodes) == 4 and len(d0.flows) == 3
    assert any(isinstance(k, tuple) for k in d0.labels)
    assert "Other" in d1.nodes

    with pytest.raises(ValueError):
        axs[0].sankey(flows=[("A", "B", -1.0)])
    with pytest.raises(ValueError):
        axs[0].sankey(nodes=["A", "B"], flows=[("A", "B", 1.0), ("B", "A", 1.0)])

    _assert_render_ink(fig)
    uplt.close(fig)


def test_treemap_flat_and_hierarchical() -> None:
    values = [3.0, 12.0, 1.0, 7.0, 2.0]
    nested = {
        "A": {"a": 4.0, "nested": {"b": 2.0, "c": 1.0}},
        "B": {"d": 2.0},
        "E": 1.0,
    }

    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].treemap(
        values, labels=list("ABCDE"), pad=0.0, show_values=True, fmt="{:.0f}"
    )
    axs[1].treemap(nested, cmap="Viridis", pad=0.01, group_pad=0.02)

    with pytest.raises(ValueError):
        axs[0].treemap([0.0, -2.0])
    with pytest.raises(ValueError):
        axs[0].treemap([])

    spec, svg, _ = _assert_render_ink(fig)
    patches0 = spec["axes"][0]["patches"]
    assert len(patches0) == len(values)
    # Verify total area conservation for pad=0 on [0,1]^2
    total_area = sum(
        p["Rect"]["width"] * p["Rect"]["height"] for p in patches0 if "Rect" in p
    )
    assert total_area == pytest.approx(1.0, rel=1e-4)
    assert "A" in svg and "B" in svg
    uplt.close(fig)


def test_treemap_mixed_negative_value_raises() -> None:
    fig, ax = uplt.subplots()
    with pytest.raises(ValueError):
        ax.treemap([1.0, -2.0])
    uplt.close(fig)


def test_ribbon_matrix_and_longform() -> None:
    mat = {"Alpha": [5, 2, 4], "Beta": [3, 6, 2], "Gamma": [2, 2, 4]}
    records = [
        ("E1", "P1", "T1"),
        ("E1", "P2", "T2"),
        ("E1", "P3", "T2"),
        ("E2", "P1", "T1"),
        ("E2", "P2", "T1"),
        ("E2", "P3", "T3"),
        ("E3", "P1", "T2"),
        ("E3", "P2", "T2"),
        ("E3", "P3", "T3"),
    ]
    df = pd.DataFrame(records, columns=["id", "period", "topic"])

    fig, axs = uplt.subplots(ncols=2, share=False)
    axs[0].ribbon(mat)
    axs[1].ribbon(
        df,
        id_col="id",
        period_col="period",
        topic_col="topic",
        period_order=["P1", "P2", "P3"],
        topic_order=["T1", "T2", "T3"],
        group_map={"T1": "G1", "T2": "G1", "T3": "G2"},
        group_colors={"G1": "#2b5b84", "G2": "#c85a32"},
    )

    spec, svg, _ = _assert_render_ink(fig)
    assert len(spec["axes"][0]["patches"]) >= 3
    assert len(spec["axes"][1]["patches"]) >= 6
    texts = _svg_texts(svg)
    assert "Alpha" in texts and "P1" in texts
    uplt.close(fig)


def test_graph_node_kw_edge_kw_layouts_and_inputs() -> None:
    g = nx.path_graph(5)
    adj = nx.to_numpy_array(g)
    edge_list = list(g.edges())

    fig, axs = uplt.subplots(ncols=3, share=False)
    nodes0, edges0, labels0 = axs[0].graph(
        g,
        nodes=[0, 1, 2],
        labels={0: "Start", 1: "Mid", 2: "End"},
        node_kw={"node_size": 240, "node_color": "#2a9d8f"},
        edge_kw={"alpha": 0.7, "edge_color": "#264653"},
    )
    axs[1].graph(adj, layout="circular", node_kw={"node_size": 180})
    nodes2, _, _ = axs[2].graph(edge_list, layout="spring", rescale=True)

    assert len(nodes0.get_offsets()) == 3
    assert len(edges0.get_offsets()) == 2
    assert len(labels0) == 3
    pts2 = nodes2.get_offsets()
    assert np.all((pts2 >= 0.0) & (pts2 <= 1.0))

    with pytest.raises(TypeError):
        axs[0].graph("invalid_graph_input")

    _assert_render_ink(fig)
    uplt.close(fig)


def _sample_groupby_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "y": [10.0, 12.0, 11.0, 20.0, 22.0, 25.0, 15.0, 14.0, 18.0],
            "y_low": [8.0, 10.0, 9.0, 18.0, 20.0, 23.0, 13.0, 12.0, 16.0],
            "city": ["AMS", "AMS", "AMS", "BER", "BER", "BER", "PAR", "PAR", "PAR"],
        }
    )


@pytest.mark.parametrize("kwarg", ["hue", "by"])
def test_groupby_plot_scatter_hue_by_aliases_and_legend(kwarg: str) -> None:
    df = _sample_groupby_df()
    fig, axs = uplt.subplots(ncols=2, share=False)
    lines = axs[0].plot(
        data=df, x="x", y="y", legend="ul", cycle="Viridis", **{kwarg: "city"}
    )
    sc = axs[1].scatter(
        data=df, x="x", y="y", cycle="Plasma", legend="ul", **{kwarg: "city"}
    )

    assert len(lines) == 3
    assert [ln.get_label() for ln in lines] == ["AMS", "BER", "PAR"]
    assert sc is not None

    spec, svg, _ = _assert_render_ink(fig)
    assert len([s for s in _series_of(spec, 0) if "Line" in s]) == 3
    assert len([s for s in _series_of(spec, 1) if "Scatter" in s]) == 3
    texts = _svg_texts(svg)
    assert "AMS" in texts and "BER" in texts and "PAR" in texts
    uplt.close(fig)


def test_groupby_bar_barh_hist_box_violin_and_errors() -> None:
    df = _sample_groupby_df()
    rag = pd.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 15.0],
            "group": ["G1", "G1", "G1", "G1", "G2", "G2", "G2"],
        }
    )

    fig, axs = uplt.subplots(ncols=3, nrows=2, share=False)
    axs[0, 0].bar(data=df, x="x", height="y", hue="city", legend="ul")
    axs[0, 1].barh(data=df, y="x", width="y", by="city")
    axs[0, 2].hist(data=rag, x="score", hue="group", legend="ul")
    axs[1, 0].boxplot(data=rag, y="score", by="group")
    axs[1, 1].violinplot(data=rag, y="score", hue="group")
    axs[1, 2].scatter(
        np.array([1.0, 2.0, 1.0, 2.0]),
        np.array([3.0, 4.0, 5.0, 6.0]),
        hue=np.array(["left", "left", "right", "right"]),
        legend="ul",
    )

    with pytest.raises((KeyError, ValueError)):
        axs[0, 0].plot(data=df, x="x", y="y", hue="missing_col")

    spec, svg, _ = _assert_render_ink(fig)
    assert len([s for s in _series_of(spec, 0) if "Bar" in s]) == 3
    texts = _svg_texts(svg)
    assert "G1" in texts and "G2" in texts
    assert "left" in texts and "right" in texts
    uplt.close(fig)


def test_groupby_positional_df_fill_between_and_xarray() -> None:
    df = _sample_groupby_df()
    t = np.array([1.0, 2.0, 3.0])
    da = xr.DataArray(
        np.array([[10.0, 12.0, 11.0], [20.0, 22.0, 25.0]]),
        dims=("city", "time"),
        coords={"city": ["AMS", "BER"], "time": t},
        name="temp",
    )
    fig, axs = uplt.subplots(ncols=3, share=False)
    axs[0].plot(df, x="x", y="y", hue="city")
    axs[1].fill_between(data=df, x="x", y1="y_low", y2="y", hue="city")
    axs[2].plot(da, x="time", hue="city")
    uplt.close(fig)
