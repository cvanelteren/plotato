"""Wave 2 behavioral coverage for units, cvd, demos_colors, facet_grid, and pandas_backend_plot."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._demos_colors import show_channels, show_colors, show_colorspaces
from plotato._pandas_backend_plot import hist_frame, hist_series
from plotato._pandas_backend_plot import plot as pd_plot
from plotato.cvd import check_palette, simulate_cvd
from plotato.facet import FacetGrid
from plotato.units import arange, edges, edges2d, units


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_units_conversions_edges_and_arange() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    # Physical & typographic unit conversions: in, cm, mm, pt, pc, em, ex, px, ax, fig
    assert units("2.54cm", dest="in") == pytest.approx(1.0, rel=1e-3)
    assert units("25.4mm", dest="in") == pytest.approx(1.0, rel=1e-3)
    assert units("72pt", dest="in") == pytest.approx(1.0, rel=1e-3)
    assert units("6pc", dest="in") == pytest.approx(1.0, rel=1e-3)
    assert units("2em", dest="pt", fontsize=10.0) == pytest.approx(20.0, rel=1e-3)
    assert units("2en", dest="pt", fontsize="12pt") > 0.0
    assert units("96px", dest="in", dpi=96.0) == pytest.approx(1.0, rel=1e-3)
    assert units("0.5ax", dest="in", axes=ax) > 0.0
    assert units("0.5fig", dest="in", figure=fig) == pytest.approx(1.5, rel=0.05)
    assert units("0.5fig", dest="in", figure=fig, width=True) == pytest.approx(
        2.0, rel=0.05
    )
    assert units([1.0, "72pt"], dest="in") == [pytest.approx(1.0), pytest.approx(1.0)]
    assert units(None) is None
    with pytest.raises(ValueError):
        units("12bogusunit")

    # edges, edges2d, arange
    e1 = edges(np.array([1.0, 2.0, 4.0]))
    assert (
        e1.shape == (4,)
        and e1[0] == pytest.approx(0.5)
        and e1[-1] == pytest.approx(5.0)
    )
    e2 = edges(np.array([[1.0, 2.0], [3.0, 4.0]]), axis=0)
    assert e2.shape == (3, 2)
    e2d = edges2d(np.array([[0.0, 1.0], [2.0, 3.0]]))
    assert e2d.shape == (3, 3)
    a_incl = arange(0.0, 1.0, 0.25)
    assert a_incl[-1] == pytest.approx(1.0) and a_incl.size == 5
    a_single = arange(4)
    assert np.allclose(a_single, [0, 1, 2, 3, 4])


def test_cvd_simulation_report_and_demos_colors(tmp_path: Path) -> None:
    # simulate_cvd on hex color, RGB tuple, RGBA image array, and Figure + save
    c_sim = simulate_cvd("#dc2626", kind="deuteranopia", severity=0.8)
    assert isinstance(c_sim, str) and c_sim.startswith("#")
    c_ach = simulate_cvd((0.2, 0.6, 0.9), kind="achromatopsia")
    assert (
        isinstance(c_ach, tuple)
        and len(c_ach) == 3
        and c_ach[0] == pytest.approx(c_ach[1])
    )
    img = np.full((8, 8, 3), [220, 40, 40], dtype=np.uint8)
    img_sim = simulate_cvd(img, kind="protanopia", severity=1.0)
    assert isinstance(img_sim, np.ndarray) and img_sim.shape == (8, 8, 3)

    fig_in, ax_in = plt.subplots(figsize=(2.0, 1.5), dpi=72)
    ax_in.plot([0.0, 1.0], [0.0, 1.0], color="#dc2626")
    save_p = tmp_path / "cvd_sim.png"
    fig_sim = simulate_cvd(fig_in, kind="tritanopia", dpi=72.0, save=str(save_p))
    assert fig_sim is not None and save_p.exists() and save_p.stat().st_size > 100

    # check_palette report __str__ and _repr_html_
    rep = check_palette(["#dc2626", "#16a34a", "#2563eb"], min_delta_e=10.0)
    assert "protanopia" in str(rep).lower() or len(str(rep)) > 20
    if hasattr(rep, "_repr_html_"):
        assert "<table" in rep._repr_html_() or "<div" in rep._repr_html_()

    # Demos: show_colorspaces, show_channels (HCL & RGB), show_colors
    fig_cs, _ = show_colorspaces(luminance=55.0)
    assert "<rect" in fig_cs.to_svg() or "<image" in fig_cs.to_svg()
    fig_cs2, _ = show_colorspaces(saturation=60.0)
    assert "saturation 60" in fig_cs2.to_svg()
    fig_ch, _ = show_channels("viridis", "plasma", N=32, rgb=True)
    assert "<path" in fig_ch.to_svg()
    fig_col, _ = show_colors(
        {"Alpha": "#2563eb", "Beta": "#dc2626", "Gamma": "#16a34a"}
    )
    assert "Alpha" in fig_col.to_svg()


def test_facet_grid_and_pandas_backend_plot_hist() -> None:
    rng = np.random.default_rng(123)
    df = pd.DataFrame(
        {
            "x": np.tile(np.linspace(0.0, 4.0, 8), 4),
            "y": rng.normal(loc=2.0, scale=0.8, size=32),
            "grp": np.repeat(["G1", "G2"], 16),
            "cond": np.tile(np.repeat(["C1", "C2"], 8), 2),
            "hue": np.tile(["H1", "H2"], 16),
        }
    )

    # FacetGrid with row, col, hue, col_wrap, legend metadata, dict/list table extraction
    fg = FacetGrid(df, row="grp", col="cond", hue="hue", refwidth=2.0)
    fg.map(lambda ax, x, y, **kw: ax.scatter(x, y, **kw), "x", "y")
    fg.add_legend(title="Hue Group")
    svg_fg = fg.fig.to_svg()
    assert "Hue Group" in svg_fg and "G1" in svg_fg and "C1" in svg_fg

    fg_wrap = FacetGrid(
        {
            "x": [0.0, 1.0, 0.0, 1.0],
            "y": [1.0, 2.0, 2.0, 1.0],
            "cat": ["A", "A", "B", "B"],
        },
        col="cat",
        col_wrap=2,
        refwidth=2.0,
    )
    fg_wrap.map_dataframe(lambda ax, data, **kw: ax.plot(data["x"], data["y"], **kw))
    assert "A" in fg_wrap.fig.to_svg()

    # Pandas backend plot(), hist_frame(), and hist_series()
    df_num = pd.DataFrame(
        {
            "a": rng.normal(0.0, 1.0, 30),
            "b": rng.normal(1.5, 0.6, 30),
            "cat": ["X"] * 15 + ["Y"] * 15,
        }
    )
    ax_p = pd_plot(df_num[["a", "b"]], kind="line", title="PD Line")
    assert "PD Line" in ax_p._figure.to_svg()
    ax_bar = pd_plot(df_num[["a", "b"]].iloc[:4].abs(), kind="bar", stacked=True)
    assert "<rect" in ax_bar._figure.to_svg()
    ax_sc = pd_plot(df_num, kind="scatter", x="a", y="b")
    assert "<circle" in ax_sc._figure.to_svg() or "<path" in ax_sc._figure.to_svg()

    res_hf = hist_frame(
        df_num, column=["a", "b"], bins=6, xlabelsize=8, xrot=20, legend=True
    )
    assert res_hf is not None
    res_hf_by = hist_frame(df_num, column="a", by="cat", bins=5)
    assert res_hf_by is not None
    res_hs = hist_series(df_num["a"], bins=6, legend=True, ylabelsize=8, yrot=15)
    assert res_hs is not None
    res_hs_by = hist_series(df_num["a"], by=df_num["cat"], bins=5)
    assert res_hs_by is not None
