"""Wave 3 behavioral tests for 1D plot/scatter emit, scales, parsing, and axes format titles."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import plotato as plt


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


def test_axes_1d_plot_negpos_nan_runs_rasterize_and_inputs() -> None:
    """1D plot handles negpos NaN-split runs, rasterize variants, pandas Series, Pint, and capstyles."""
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    # negpos with NaN gaps and all-NaN input exercises finite_runs split branches
    x_gap = np.array([0.0, 1.0, np.nan, 3.0, 4.0, 5.0])
    y_gap = np.array([-1.0, 2.0, np.nan, -2.0, 3.0, -0.5])
    ax.plot(x_gap, y_gap, negpos=True, dash_capstyle="round", solid_capstyle="butt")
    ax.plot([np.nan, np.nan], [np.nan, np.nan], negpos=True)

    # 1D pandas Series auto-formats index name + series name
    s = pd.Series(
        [2.0, 4.0, 3.5], index=pd.Index([10, 20, 30], name="Cycle"), name="Yield"
    )
    ax.plot(s)

    # Plot with >3 args into _plot_parse_inputs raises TypeError
    with pytest.raises(TypeError):
        ax._plot_parse_inputs(
            ([1, 2], [3, 4], "r-", "extra"),
            x=None,
            y=None,
            data=None,
            label=None,
            autoformat=True,
        )

    # rasterize=True on plot: single y, (y, fmt), (x, y, fmt), data=, and empty/mismatch checks
    fig_r, ax_r = plt.subplots(figsize=(5.0, 3.2))
    ax_r.plot(np.linspace(0, 1, 30), rasterize=True, nx=32, ny=24)
    ax_r.plot(np.linspace(0, 1, 30), "b-", rasterize=True, nx=32, ny=24)
    ax_r.plot(
        "x",
        "y",
        data={"x": np.linspace(0, 1, 30), "y": np.sin(np.linspace(0, 3, 30))},
        rasterize=True,
        nx=32,
        ny=24,
    )
    ax_r.plot([], [], rasterize=True, nx=20, ny=20)
    with pytest.raises(ValueError):
        ax_r.plot([], [], rasterize=True, values=[1.0, 2.0], nx=20, ny=20)

    # Duck xarray DataArray inputs for x and y
    da_x = SimpleNamespace(
        dims=("t",),
        coords={},
        values=np.array([0.0, 1.0, 2.0]),
        attrs={"long_name": "Time", "units": "s"},
    )
    da_y = SimpleNamespace(
        dims=("t",),
        coords={},
        values=np.array([1.0, 3.0, 2.0]),
        attrs={"long_name": "Signal", "units": "mV"},
    )
    fig_xr, ax_xr = plt.subplots()
    ax_xr.plot(da_x, da_y)
    svg_xr = fig_xr.to_svg()
    assert "Time [s]" in svg_xr and "Signal [mV]" in svg_xr
    assert fig.to_svg().startswith("<svg") and fig_r.to_svg().startswith("<svg")


def test_axes_1d_scatter_rasterize_sizes_colors_grouped_and_inbounds() -> None:
    """scatter covers rasterize, positional arg validation, smin/smax rescaling, per-point str colors, and inbounds."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))

    # Positional arg errors and 4/5 positional args
    ax.scatter(
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 1.0],
        [20.0, 40.0, 60.0],
        ["#ef4444", "#2563eb", "#16a34a"],
    )
    with pytest.raises(TypeError):
        ax.scatter([1.0], [2.0], x=[1.0])
    with pytest.raises(TypeError):
        ax.scatter([1.0], [2.0], y=[2.0])
    with pytest.raises(TypeError):
        ax.scatter([1.0], [2.0], [10.0], s=[10.0])
    with pytest.raises(TypeError):
        ax.scatter([1.0], [2.0], [10.0], "#111", c="#222")
    with pytest.raises(TypeError):
        ax.scatter(1, 2, 3, 4, 5)  # type: ignore[arg-type]

    # smin/smax rescaling + per-point string color array + hue with continuous c values
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [2.0, 1.0, 4.0, 3.0],
            "sz": [1.0, 2.0, 3.0, 4.0],
            "val": [0.1, 0.5, 0.8, 1.0],
            "grp": ["A", "A", "B", "B"],
        }
    )
    ax.scatter(
        "x",
        "y",
        s="sz",
        c="val",
        hue="grp",
        data=df,
        smin=12.0,
        smax=80.0,
        cmap="viridis",
    )

    # scatter rasterize=True with single-color string, data column c, single-arg y, and missing data error
    fig_sr, ax_sr = plt.subplots()
    ax_sr.scatter(
        np.linspace(0, 1, 40),
        np.linspace(0, 2, 40),
        c="#2563eb",
        rasterize=True,
        nx=24,
        ny=24,
    )
    ax_sr.scatter("x", "y", c="val", data=df, rasterize=True, nx=24, ny=24)
    ax_sr.scatter(np.linspace(0, 1, 20), rasterize=True, nx=24, ny=24)
    with pytest.raises(ValueError, match="requires x and y"):
        ax_sr.scatter(rasterize=True)

    # inbounds=True with explicit xlim (auto-adjusts ylim) and explicit ylim (auto-adjusts xlim)
    fig_ib, (ax_ix, ax_iy) = plt.subplots(1, 2, figsize=(6.0, 3.0))
    ax_ix.format(xlim=(1.5, 3.5))
    ax_ix.scatter(
        [0.0, 2.0, 3.0, 10.0],
        [500.0, 1.0, 2.0, -500.0],
        c=[100.0, 1.0, 2.0, 100.0],
        inbounds=True,
    )
    ax_iy.format(ylim=(1.5, 3.5))
    ax_iy.scatter([500.0, 1.0, 2.0, -500.0], [0.0, 2.0, 3.0, 10.0], inbounds=True)

    # Assert real plotted scatter geometry/colors/inbounds limits (not just "<svg" prefix)
    svg_main = fig.to_svg()
    assert svg_main.startswith("<svg") and "<circle" in svg_main
    svg_sr = fig_sr.to_svg()
    assert svg_sr.startswith("<svg") and "<image" in svg_sr
    svg_ib = fig_ib.to_svg()
    assert svg_ib.startswith("<svg") and "<circle" in svg_ib
    y_lo, y_hi = ax_ix.get_ylim()
    assert -10.0 < y_lo < 2.0 and 1.0 < y_hi < 10.0
    x_lo, x_hi = ax_iy.get_xlim()
    assert -10.0 < x_lo < 2.0 and 1.0 < x_hi < 10.0


def test_axes_format_titles_prop_cycle_cla_and_abc() -> None:
    """set_prop_cycle, cla, tuple titles, abcstyle/abc=False, and geo format meta work cleanly."""
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
    ax0, ax1 = axs[0], axs[1]

    # set_prop_cycle via color kwarg and None no-op
    ax0.set_prop_cycle(None, color=["#2563eb", "#dc2626"])
    ax0.set_prop_cycle(None)
    ax0.plot([0.0, 1.0], [0.0, 1.0], label="S1")

    # Sequence titles + titleloc right/center + abc=False / abcstyle
    ax0.format(title=["First Panel", "Second Panel"], titleloc="right", abc=False)
    ax1.format(title=["First Panel", "Second Panel"], titleloc="center", abcstyle="(A)")

    # Geo metadata kwargs recorded in _format_meta
    ax0.format(
        lonticklen="4pt",
        latticklen="4pt",
        lonminorlocator=5,
        latminorlocator=5,
        lonformatter="deglon",
        latformatter="deglat",
    )
    assert "lonticklen" in ax0._format_meta and "latformatter" in ax0._format_meta

    # cla() with axisbelow="line" and queued legend / fancy arrow detaches cleanly
    from plotato.patches import FancyArrowPatch

    ax0.add_patch(FancyArrowPatch((0.0, 0.0), (1.0, 1.0)))
    ax0.legend(loc="r", queue=True)
    with plt.rc.context({"axes.axisbelow": "line"}):
        ax0.cla()
    assert ax0._axisbelow == "line"
    svg = fig.to_svg()
    assert "Second Panel" in svg
