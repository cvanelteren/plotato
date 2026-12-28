"""Compare Plotato directly against UltraPlot's official pytest-mpl baseline PNGs.

Reads golden ``baseline.png`` files from ``ULTRAPLOT_RESULTS_DIR`` (defaulting to
``../ultraplot/results``) and renders equivalent Plotato figures side-by-side in an
HTML comparison gallery.

Usage:
    python3 benchmarks/build_ultraplot_baseline_parity.py
"""

from __future__ import annotations

import base64
import html
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import plotato as mp
import plotato.demos as mp_demos

REPO_ROOT = Path(__file__).resolve().parent.parent
ULTRAPLOT_RESULTS = Path(
    os.environ.get("ULTRAPLOT_RESULTS_DIR", str(REPO_ROOT.parent / "ultraplot" / "results"))
)
OUT_DIR = REPO_ROOT / "benchmarks" / "baseline_parity"
_SCRATCH_ENV = os.environ.get("PLOTATO_BENCH_SCRATCH_DIR")
SCRATCH_DIR = Path(_SCRATCH_ENV) if _SCRATCH_ENV else None
SCRATCH_HTML = (
    SCRATCH_DIR / "ultraplot_official_baselines_vs_plotato.html"
    if SCRATCH_DIR is not None
    else None
)
DPI = 120.0


@dataclass
class BaselineCase:
    slug: str
    category: str
    title: str
    uplt_test: str
    baseline_rel: str
    render_mp: Callable[[], bytes]
    note: str = ""


def _fresh_rng() -> np.random.Generator:
    return np.random.default_rng(51423)


def _setup_rc() -> None:
    mp.rc.reset()
    mp.rc["cycle"] = "seaborn"


# ---------------------------------------------------------------------------
# 1. Axes & Formatting Baselines
# ---------------------------------------------------------------------------


def _mp_twin_axes_1() -> bytes:
    _setup_rc()
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.format(
        ycolor="blue",
        ylabel="orig",
        ylabelcolor="blue9",
        yspineloc="l",
        xlabel="xlabel",
        xtickloc="t",
    )
    ax.alty(color="red", labelcolor="red9", label="other")
    return fig.to_png()


def _mp_inset_colors_2() -> bytes:
    _setup_rc()
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.format(xlim=(0, 100), ylim=(0, 100))
    ix = ax.inset_axes(
        (0.3, 0.5, 0.5, 0.3),
        zoom=True,
        zoom_kw={"lw": 3, "ec": "red9", "fc": mp.set_alpha("red4", 0.5)},
    )
    ix.format(xlim=(10, 20), ylim=(10, 20))
    return fig.to_png()


def _mp_panels_three_hor() -> bytes:
    _setup_rc()
    fig, ax = mp.subplots(refwidth=1.8, dpi=DPI)
    for _ in range(3):
        ax.panel("l", width=0.5)
    ax.format(xlabel="xlabel", ylabel="ylabel\nylabel\nylabel")
    fig.suptitle("sup")
    return fig.to_png()


def _mp_axes_colors() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(
        ncols=3,
        nrows=2,
        share=False,
        proj=("cyl", None, "polar", "cyl", None, "polar"),
        width_ratios=(2, 2, 1),
        refwidth=2.0,
        dpi=DPI,
    )
    axs[0, 0].format(labels=True, color="red", coast=False, land=False, ocean=False)
    axs[1, 0].format(labels=True, color="red", coast=False, land=False, ocean=False)
    axs[0, 1].format(color="red")
    axs[0, 2].format(color="red")
    axs[1, 1].format(color="red")
    axs[1, 2].format(color="red")
    return fig.to_png()


def _mp_unequal_abc_padding() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(ncols=2, nrows=2, share=False, refwidth=2.4, dpi=DPI)
    x = np.linspace(0.0, 1.0, 20)
    axs[0, 0].plot(x, x, alpha=0.0)
    axs[0, 0].format(yscale="asinh", ylim=(-10.0, 10.0))
    axs[0, 1].plot(x, x, alpha=0.0)
    axs[1, 0].plot(x, x, alpha=0.0)
    axs[1, 0].format(yscale="mercator", ylim=(-80.0, 80.0))
    axs[1, 1].plot(x, np.linspace(0.001, 0.999, 20), alpha=0.0)
    axs[1, 1].format(yscale="logit", ylim=(1e-5, 1.0 - 1e-5))
    fig.format(abc="a.", abcloc="ol")
    return fig.to_png()


# ---------------------------------------------------------------------------
# 2. 1D & Statistical Baselines
# ---------------------------------------------------------------------------


def _mp_boxplot_colors() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    box_data = rng.uniform(-3, 3, size=(1000, 5))
    violin_data = rng.normal(0, 1, size=(1000, 5))
    fig, axs = mp.subplots(nrows=2, ncols=2, share=False, refwidth=2.5, dpi=DPI)
    axs[0, 0].boxplot(
        box_data,
        fillcolor=["red", "blue", "green", "orange", "yellow"],
    )
    axs[0, 1].violinplot(
        violin_data,
        cycle=["gray1", "gray7"],
    )
    axs[1, 0].boxh(box_data, cycle="pastel2")
    axs[1, 1].violinh(violin_data, cycle="pastel1")
    return fig.to_png()


def _mp_inhomogeneous_violin() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    data = [rng.normal(size=100), rng.normal(size=200)]
    ax.violinplot(data, positions=[0.0, 1.0], vert=True)
    return fig.to_png()


def _mp_bar_labels() -> bytes:
    _setup_rc()
    categories = ["Apple", "Banana", "Orange", "Grape"]
    percentages = [25.3, 42.1, 18.7, 65.2]
    fig, axs = mp.subplots(ncols=2, nrows=1, share=False, refwidth=2.6, dpi=DPI)
    axs[0].barh(categories, percentages)
    axs[0].bar_label(
        np.arange(len(categories)),
        percentages,
        horizontal=True,
        fmt="%.1f",
    )
    axs[0].format(xlabel="Percentages", xlim=(0, 76))
    axs[1].bar(categories, percentages)
    axs[1].bar_label(
        np.arange(len(categories)),
        percentages,
        horizontal=False,
        fmt="%.1f",
    )
    axs[1].format(ylabel="Percentages", ylim=(0, 74))
    fig.format(abc="a", abcloc="ul")
    return fig.to_png()


def _mp_histogram_types() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    data = rng.normal(size=(100, 5)) + np.arange(5)
    fig, axs = mp.subplots(ncols=2, nrows=2, share=False, refwidth=2.4, dpi=DPI)
    axs[0, 0].hist(data, ec="k", stack=0)
    axs[0, 1].hist(data, ec="k", stack=1)
    axs[1, 0].hist(data, ec="k", fill=0)
    axs[1, 1].hist(data, ec="k", fill=1, alpha=0.5)
    return fig.to_png()


def _mp_parametric_labels() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    vals = rng.random(5)
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.parametric(
        vals,
        c=list("abcde"),
        lw=16,
        cmap="Fire",
        cmap_kw={"left": 0.2},
        colorbar="b",
    )
    return fig.to_png()


def _mp_beeswarm() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    n_points, n_cats = 40, 4
    data = [rng.normal(cat * 1.5, 0.6, n_points) for cat in range(n_cats)]
    feat = [rng.standard_normal(n_points) for _ in range(n_cats)]
    labels = ["Group A", "Group B", "Group C", "Group D"]

    fig, axs = mp.subplots(ncols=3, share=False, refwidth=2.4, dpi=DPI)
    axs[0].beeswarm(data, labels=labels, orientation="vertical", ss=26, alpha=0.75)
    axs[0].format(title="Beeswarm Plot", xlabel="Category", ylabel="Value")

    axs[1].beeswarm(
        data,
        labels=labels,
        feature_values=feat,
        orientation="horizontal",
        ss=26,
        colorbar="ul",
        colorbar_kw={"title": "Feature Score"},
    )
    axs[1].format(title="Feature Value Beeswarm", xlabel="Value", ylabel="Category")

    axs[2].beeswarm([data[0]], positions=[0.0], orientation="vertical", ss=26)
    axs[2].format(title="Singular Beeswarm")
    return fig.to_png()


def _mp_lollipop_graph() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    arr = rng.random((5, 5)).cumsum(axis=0).cumsum(axis=1)[:, ::-1]
    df = pd.DataFrame(
        arr,
        columns=pd.Index(np.arange(1, 6), name="column"),
        index=pd.Index(["a", "b", "c", "d", "e"], name="row idx"),
    )

    fig, axs = mp.subplots(ncols=3, share=False, refwidth=2.3, dpi=DPI)
    axs[0].lollipop(df, stemcolor="green", stemwidth=2, marker="d", edgecolor="k")
    axs[1].lollipoph(df)
    axs[2].lollipop([0, 1, 2], [0, 2, 3])
    axs[2].format(xlim=(-1.5, 3.5))
    return fig.to_png()


def _mp_line_plot_cyclers() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    M, N = 50, 10
    data1 = (rng.random((M, N)) - 0.48).cumsum(axis=1).cumsum(axis=0) + rng.random((M, N))
    data2 = (
        (rng.random((M, N)) - 0.48).cumsum(axis=1).cumsum(axis=0) * 1.5
        + rng.random((M, N))
    )
    data1 *= 2
    y = data1 + data2
    x = np.arange(M, dtype=float)

    fig, axs = mp.subplots(ncols=3, sharey=True, refwidth=2.2, dpi=DPI)
    ls_seq = ("-", "--", "-.", ":")
    grays = mp.Cycle("Greys", N=N, left=0.25, right=0.95).colors
    for j in range(N):
        axs[0].plot(x, y[:, j], color=grays[j], ls=ls_seq[j % len(ls_seq)])
    axs[0].format(title="Property cycle")

    joined = mp.Cycle("Blues", N=N // 2, left=0.35).colors + mp.Cycle(
        "Reds", N=N - N // 2, left=0.35
    ).colors
    for j in range(N):
        axs[1].plot(x, y[:, j], color=joined[j])
    axs[1].format(title="Joined cycle")

    for j in range(N):
        axs[2].plot(x, y[:, j], color=joined[j])
    axs[2].format(title="Separate cycles")

    fig.format(xlabel="xlabel", ylabel="ylabel", suptitle="On-the-fly property cycles")
    return fig.to_png()


# ---------------------------------------------------------------------------
# 3. 2D, Colorbar & Legend Baselines
# ---------------------------------------------------------------------------


def _mp_contour_negative() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    data = rng.random((10, 10)) * 10 - 5
    tx, ty, tz = rng.random((3, 20)) * 10 - 5
    fig, axs = mp.subplots(ncols=3, share=False, refwidth=2.2, dpi=DPI)
    axs[0].contour(data, color="k")
    axs[1].tricontour(tx, ty, tz, color="k")
    axs[2].contour(data, color="k", linestyles="solid")
    return fig.to_png()


def _mp_contour_labels() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    data = rng.random((5, 5)) * 10 - 5
    fig, axs = mp.subplots(ncols=2, refwidth=2.6, dpi=DPI)
    axs[0].contourf(
        data,
        cmap="RdBu_r",
        edgecolor="k",
        linewidth=1.4,
        labels=True,
        labels_kw={"color": "k", "size": 9.0},
    )

    m1 = axs[1].contourf(data, cmap="RdBu_r")
    axs[1].clabel(m1, fontsize=9.0, color="k")
    return fig.to_png()


def _mp_autodiverging3() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, axs = mp.subplots(ncols=2, nrows=2, refwidth=2.1, dpi=DPI)
    cmap_disc = mp.Colormap(
        ("red7", "red3", "red1", "blue1", "blue3", "blue7"),
        listmode="discrete",
    )
    data1 = 10 * rng.random((10, 10))
    data2 = data1 - 2
    for i, cmap in enumerate(("RdBu_r", cmap_disc)):
        for j, data in enumerate((data1, data2)):
            axs[i, j].pcolormesh(data, cmap=cmap, colorbar="b")
    return fig.to_png()


def _mp_colorbar_extends() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, axs = mp.subplots(nrows=2, ncols=2, share=False, refwidth=2.2, dpi=DPI)
    data = rng.random((20, 20))
    levels = np.linspace(0, 1, 11)
    for extend, ax in zip(["neither", "both", "min", "max"], axs):
        m = ax.contourf(data, levels=levels, extend=extend, cmap="Fire")
        ax.colorbar(m, loc="r", extend=extend)
    return fig.to_png()


def _mp_inset_colorbars() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, axs = mp.subplots(ncols=2, share=False, refwidth=2.4, dpi=DPI)
    data = 1 + (rng.random((12, 10)) - 0.45).cumsum(axis=0)
    x = np.arange(data.shape[0], dtype=float)
    algae_cols = mp.Cycle("algae", N=data.shape[1]).colors
    for j in range(data.shape[1]):
        axs[0].plot(x, data[:, j], color=algae_cols[j], linewidth=3.2)
    axs[0].colorbar(
        "algae",
        loc="lr",
        vmin=0.0,
        vmax=9.0,
        values=list(range(10)),
        label="line colorbar",
        length=0.45,
    )
    axs[0].colorbar(
        "algae",
        loc="t",
        vmin=0.0,
        vmax=9.0,
        values=list(range(10)),
        label="line colorbar",
        ticks=[0, 2, 4, 6, 8],
    )

    m = axs[1].contourf(
        data.T,
        extend="both",
        cmap="algae",
        levels=np.arange(0.0, 3.01, 0.5),
    )
    fig.colorbar(m, loc="r", label="interior ticks", tickloc="left", extend="both")
    axs[1].colorbar(m, loc="ul", label="inset colorbar", length=0.45, extend="both")
    fig.format(suptitle="Colorbar formatting demo", xlabel="xlabel", ylabel="ylabel")
    return fig.to_png()


def _mp_centered_legends() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    _ = rng.random((10, 6))
    y = rng.random((10, 5))
    x = np.arange(10, dtype=float)
    fig, ax = mp.subplots(refwidth=3.2, dpi=DPI)
    for j, lbl in enumerate(list("abcde")):
        ax.plot(x, y[:, j], label=lbl)
    ax.legend(loc="b", center=True, ncol=3)
    ax.legend(loc="r", ncol=1)
    ax.legend(loc="t", center=True, ncol=3)
    return fig.to_png()


# ---------------------------------------------------------------------------
# 4. Subplots, Geographic, Polar & Demos Baselines
# ---------------------------------------------------------------------------


def _mp_share_level(share: int) -> bytes:
    _setup_rc()
    x = np.arange(10, dtype=float)
    fig, axs = mp.subplots(nrows=2, ncols=2, share=share, refwidth=2.2, dpi=DPI)
    axs[0, 0].plot(x, x)
    axs[1, 1].plot(x * 1000, x * 1000)
    fig.format(xlabel="xlabel", ylabel="ylabel", suptitle=f"Share level={share}")
    return fig.to_png()


def _mp_share_level_3() -> bytes:
    return _mp_share_level(3)


def _mp_grid_geo_and_cartesian() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(
        nrows=2,
        ncols=2,
        proj=(None, None, None, "cyl"),
        refwidth=2.3,
        dpi=DPI,
    )
    axs[1, 1].format(
        land=True,
        ocean=True,
        landcolor="green",
        oceancolor="ocean blue",
        title="Cylindrical Projection",
        lonlabels=True,
        latlabels=True,
        longrid=False,
        latgrid=False,
    )
    return fig.to_png()


def _mp_geoticks() -> bytes:
    _setup_rc()
    lonlim, latlim = (-140, 60), (-10, 50)
    fig, axs = mp.subplots(ncols=3, proj="cyl", share=False, refwidth=2.4, dpi=DPI)
    common = dict(lonlim=lonlim, latlim=latlim, land="#22252A", labels=True, lonlines=20, latlines=20)
    axs[0].format(**common, longrid=True, latgrid=True)
    axs[1].format(**common, longrid=True, latgrid=True, geogridminor=True)
    axs[2].format(**common, longrid=False, latgrid=False)
    return fig.to_png()


def _mp_polar_projections() -> bytes:
    _setup_rc()
    fig, ax = mp.subplots(proj="polar", refwidth=3.2, dpi=DPI)
    ax.format(
        rlabelpos=45,
        thetadir=-1,
        thetalines=90,
        thetalim=(0, 270),
        theta0="N",
        r0=0,
        rlim=(0.5, 1.0),
        rlines=0.25,
    )
    return fig.to_png()


def _mp_show_colorspaces() -> bytes:
    _setup_rc()
    fig, _ = mp_demos.show_colorspaces()
    return fig.to_png()


# ---------------------------------------------------------------------------
# 5. Extended Parity Baselines (25–36)
# ---------------------------------------------------------------------------


def _mp_align_labels() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(
        [[2, 1, 4], [2, 3, 5]],
        refnum=2,
        refwidth=1.5,
        span=False,
        align=1,
        dpi=DPI,
    )
    fig.format(xlabel="xlabel", ylabel="ylabel", abc="A.", abcloc="ul")
    axs[0].set_ylim(10000, 20000)
    axs[-1].panel_axes("bottom", share=False)
    return fig.to_png()


def _mp_outer_align() -> bytes:
    _setup_rc()
    fig, ax = mp.subplots(refwidth=3.2, dpi=DPI)
    ax.plot(np.empty((0, 4)), label=list("abcd"))
    ax.legend(loc="bottom", align="right", ncol=2)
    ax.legend(loc="left", align="bottom", ncol=1)
    ax.colorbar(
        "magma",
        loc="top",
        ticklen=0,
        tickloc="bottom",
        align="left",
        shrink=0.5,
        label="Title",
        extend="both",
        labelloc="top",
        labelweight="bold",
    )
    ax.colorbar(
        "magma",
        loc="r",
        align="top",
        shrink=0.5,
        label="label",
        extend="both",
        labelrotation=90,
    )
    ax.colorbar(
        "magma",
        loc="right",
        extend="both",
        label="test extensions",
        labelrotation=90,
    )
    fig.suptitle("Align demo")
    return fig.to_png()


def _mp_tuple_handles() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, ax = mp.subplots(refwidth=3.0, abc="A.", abcloc="ul", span=False, dpi=DPI)
    x = np.arange(10, dtype=float)
    stack_data = rng.random((10, 3))
    line_data = 1.0 + 0.5 * (rng.random((10, 3)) - 0.5).cumsum(axis=0)
    ax.fill_between(x, stack_data, stack=True)
    ax.line(x, line_data)
    cycle_cols = mp.Cycle("seaborn", N=3).colors
    h_lines = tuple(mp.LegendEntry("", color=c, kind="line") for c in cycle_cols)
    h_patches = tuple(mp.LegendEntry("", color=c, kind="patch") for c in cycle_cols)
    ax.legend(
        handles=[h_lines, h_patches],
        labels=["joint label (lines)", "joint label (patches)"],
        loc="bottom",
        ncol=1,
    )
    return fig.to_png()


def _mp_curved_quiver() -> bytes:
    _setup_rc()
    x = np.linspace(-4.0, 4.0, 20)
    y = np.linspace(-3.0, 3.0, 20)
    X, Y = np.meshgrid(x, y)
    U = -Y
    V = X
    speed = np.sqrt(U**2 + V**2)

    fig, axs = mp.subplots(ncols=3, sharey=True, figsize=(12.0, 4.0), dpi=DPI)
    axs[0].streamplot(X, Y, U, V, cmap="viridis")
    axs[0].set_title("streamplot (native)")

    axs[1].quiver(X, Y, U, V, speed, cmap="viridis")
    axs[1].set_title("quiver")

    m = axs[2].curved_quiver(
        X,
        Y,
        U,
        V,
        color=speed,
        cmap="viridis",
        arrow_at_end=True,
        scale=2.0,
        grains=10,
    )
    axs[2].set_title("curved_quiver")
    fig.colorbar(m, ax=axs[:], label="speed")
    return fig.to_png()


def _mp_flow_functions() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, axs = mp.subplots(ncols=2, refwidth=2.8, dpi=DPI)
    ax = axs[0]
    for _ in range(2):
        u = rng.random((10, 10))
        v = 5.0 * rng.random((10, 10))
        ax.streamplot(u, v, label="label")

    qu = rng.random((10, 10))
    qv = 5.0 * rng.random((10, 10))
    qc = rng.random((10, 10))
    ax.quiver(qu, qv, qc, label="label")

    ax = axs[1]
    ax.quiver(rng.random(10), rng.random(10), label="single")
    return fig.to_png()


def _mp_geo_globe_seam() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    offset = -40
    lon = mp.arange(offset, 360 + offset - 1, 60)
    lat = mp.arange(-60, 60 + 1, 30)
    data = rng.random((len(lat), len(lon)))

    fig, axs = mp.subplots(nrows=2, ncols=2, proj="kav7", refwidth=2.5, dpi=DPI)
    for i, ax in enumerate(axs):
        cmap = ("sunset", "sunrise")[i % 2]
        if i > 1:
            ax.pcolor(lon, lat, data, cmap=cmap, globe=True, extend="both")
        else:
            m = ax.contourf(lon, lat, data, cmap=cmap, globe=True, extend="both")
            fig.colorbar(m, loc="b", col=i, label="values", extend="both")
    fig.format(
        suptitle="Geophysical data with global coverage",
        toplabels=("Cartopy example", "Basemap example"),
        leftlabels=("Filled contours", "Grid boxes"),
        coast=True,
        lonlines=90,
        abc="A.",
        abcloc="ul",
    )
    return fig.to_png()


def _mp_pie_charts() -> bytes:
    _setup_rc()
    labels = ["foo", "bar", "baz", "biff", "buzz"]
    array = np.arange(1, 6)
    data = pd.Series(array, index=labels)
    fig, axs = mp.subplots(ncols=2, refwidth=2.6, dpi=DPI)
    axs[0].pie(
        array,
        labels=labels,
        colors=mp.Cycle("reds", N=len(array)).colors,
    )
    axs[1].pie(
        data,
        labels=list(data.index),
        colors=mp.Cycle("blues", N=len(data)).colors,
    )
    return fig.to_png()


def _mp_datetime_short_range() -> bytes:
    _setup_rc()
    import xarray as xr

    time = xr.date_range("2000-01-01", periods=10, calendar="standard")
    da = xr.DataArray(
        data=np.sin(np.linspace(0, 2 * np.pi, 10)),
        dims=("time",),
        coords={"time": time},
    )
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.plot(data=da)
    ax.format(title="Short time range (days)")
    return fig.to_png()


# ---------------------------------------------------------------------------
# 6. Wave B Official Baselines (37–50)
# ---------------------------------------------------------------------------


def _mp_cutoff_ticks() -> bytes:
    _setup_rc()
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.format(
        xlim=(-10, 10),
        xscale=mp.CutoffScale(0, 2),
        xspineloc="top",
        xtickloc="top",
    )
    ax.axvspan(0, 100, facecolor="k", alpha=0.1)
    return fig.to_png()


def _mp_alt_axes_y_shared() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(ncols=2, nrows=2, refwidth=2.2, dpi=DPI)
    for axi in axs:
        alt = axi.alty()
        alt.set_ylabel("Alt Y")
        axi.set_ylabel("Y")
    return fig.to_png()


def _mp_datetime_long_range() -> bytes:
    _setup_rc()
    import xarray as xr

    time = xr.date_range("2000-01-01", periods=365 * 200, calendar="standard")
    da = xr.DataArray(
        data=np.sin(np.linspace(0, 2 * np.pi, 365 * 200)),
        dims=("time",),
        coords={"time": time},
    )
    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.plot(data=da)
    ax.format(title="Long time range (centuries)")
    return fig.to_png()


def _mp_geo_single_robin() -> bytes:
    _setup_rc()
    fig = mp.figure(refwidth=3.0, dpi=DPI)
    axs = fig.subplots(nrows=2, proj="robin", proj_kw={"lon_0": 180})
    axs.format(
        suptitle="Figure with single projection",
        land=True,
        latlines=30,
        lonlines=60,
    )
    return fig.to_png()


def _mp_geo_multiple_projs() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(
        ncols=2,
        nrows=3,
        share=0,
        proj=("cyl", "cyl", "hammer", "hammer", "npstere", "npstere"),
        height_ratios=(1, 1, 1.4),
        refwidth=2.2,
        dpi=DPI,
    )
    axs.format(
        land=True,
        suptitle="Figure with several projections",
        toplabels=("Basemap projections", "Cartopy projections"),
        latlines=30,
        lonlines=60,
        lonlabels="b",
        latlabels="r",
    )
    axs[-2:].format(
        latlines=20,
        lonlines=30,
        labels=True,
    )
    return fig.to_png()


def _mp_geo_with_panels() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    lat_zoom = np.linspace(0, 60, 60)
    lon_zoom = np.linspace(60, 180, 120)
    lz, lz_grid = np.meshgrid(lon_zoom, lat_zoom)
    elevation = (
        2000 * np.exp(-((lz - 90) ** 2 + (lz_grid - 30) ** 2) / 400)
        + 1000 * np.exp(-((lz - 120) ** 2 + (lz_grid - 45) ** 2) / 225)
        + rng.normal(0, 100, lz.shape)
    )
    elevation = np.clip(elevation, 0, 4000)

    fig, axs = mp.subplots(nrows=2, proj="cyl", refwidth=2.8, dpi=DPI)
    axs.format(latlabels="r")
    p0 = axs[0].panel("r")
    p1 = axs[1].panel("r")
    p0.barh(lat_zoom, elevation.sum(axis=1))
    p1.barh(lat_zoom - 30, elevation.sum(axis=1))
    axs[0].pcolormesh(
        lon_zoom,
        lat_zoom,
        elevation,
        cmap="bilbao",
        colorbar="t",
        colorbar_kw={"align": "l", "length": 0.5},
    )
    axs[1].pcolormesh(
        lon_zoom,
        lat_zoom - 30,
        elevation,
        cmap="glacial",
        colorbar="t",
        colorbar_kw={"align": "r", "length": 0.5},
    )
    axs.format(oceancolor="blue", coast=True)
    return fig.to_png()


def _mp_statistical_boxplot() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    N = 500
    data1 = rng.normal(size=(N, 5)) + 2 * (rng.random((N, 5)) - 0.5) * np.arange(5)
    data2 = rng.random((100, 7))

    fig, axs = mp.subplots(
        [[1, 1, 2, 2], [0, 3, 3, 0]],
        span=False,
        refwidth=1.8,
        dpi=DPI,
    )
    axs.format(abc="A.", grid=False, suptitle="Boxes and violins demo")
    axs[0].box(data1, labels=list("abcde"), showmeans=True, fillcolor="gray4")
    axs[0].format(ltitle="Box plots", xlabel="label")
    axs[1].violin(data1, labels=list("abcde"), fillcolor="gray6", showmedians=True)
    axs[1].format(ltitle="Violin plots", xlabel="label")
    axs[2].boxh(data2, labels=list("abcdefg"), cycle="pastel2")
    axs[2].format(ltitle="Multiple colors", ylabel="label", ymargin=0.15)
    return fig.to_png()


def _mp_panel_dist() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    N = 500
    x = rng.normal(size=(N,))
    y = rng.normal(size=(N,))
    bins = mp.arange(-3, 3, 0.25)

    fig, axs = mp.subplots(ncols=2, refwidth=2.3, dpi=DPI)
    axs.format(
        abc="A.",
        abcloc="l",
        ylabel="y axis",
        suptitle="Histograms with marginal distributions",
    )
    colors = ("indigo9", "red9")
    titles = ("Group 1", "Group 2")
    mp.register_cmaps(
        [
            mp.PerceptualColormap.from_color(f"seq_{c}", c)
            for c in colors
        ]
    )
    for ax, which, color, title in zip(axs, "lr", colors, titles):
        ax.hist2d(
            x,
            y,
            bins=bins,
            vmin=0,
            vmax=10,
            levels=50,
            cmap=f"seq_{color}",
            colorbar="b",
            colorbar_kw={"label": "count"},
        )
        bar_color = mp.scale_luminance(color, 1.5)
        px = ax.panel(which, space=0)
        px.histh(
            y,
            bins=len(bins) - 1,
            range=(float(bins[0]), float(bins[-1])),
            color=bar_color,
            fill=True,
            ec="k",
        )
        px.format(grid=False, xlocator=[], xreverse=(which == "l"))
        px = ax.panel("t", space=0)
        px.hist(
            x,
            bins=len(bins) - 1,
            range=(float(bins[0]), float(bins[-1])),
            color=bar_color,
            fill=True,
            ec="k",
        )
        px.format(grid=False, ylocator=[], ltitle=title)
    return fig.to_png()


def _mp_heatmap_labels() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    x = rng.random((10, 10))
    x[0, 0] = np.nan
    x[0, -1] = np.nan
    x[-1, 0] = np.nan
    x[-1, -1] = np.nan
    x[4:6, 4:6] = np.nan

    fig, ax = mp.subplots(refwidth=3.6, dpi=DPI)
    ax.heatmap(x, labels=True)
    return fig.to_png()


def _mp_uneven_levels() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    N = 20
    data = np.cumsum(rng.random((N, N)), axis=1) * 12
    colors = [
        "white",
        "indigo1",
        "indigo3",
        "indigo5",
        "indigo7",
        "indigo9",
        "yellow1",
        "yellow3",
        "yellow5",
        "yellow7",
        "yellow9",
        "violet1",
        "violet3",
    ]
    cmap = mp.Colormap(colors, listmode="discrete")
    levels_even = mp.arange(1, 12, 1)
    levels_uneven = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.75, 4.5, 6.0, 7.5, 9.0, 12.0]
    fig, axs = mp.subplots(ncols=2, refwidth=3.0, dpi=DPI)
    axs[0].pcolor(data, levels=levels_uneven, cmap=cmap, colorbar="r", extend="both")
    axs[1].pcolor(data, levels=levels_even, cmap=cmap, colorbar="r", extend="both")
    return fig.to_png()


def _mp_imshow_colorbar() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    data = 10 + rng.normal(0, 1, size=(33, 33)).cumsum(axis=0).cumsum(axis=1)

    fig, axs = mp.subplots(
        [[1, 1, 2, 2], [0, 3, 3, 0]],
        refnum=3,
        refwidth=2.3,
        dpi=DPI,
    )
    axs.format(yformatter="none", suptitle="Discrete vs. smooth colormap levels")
    axs[0].pcolor(data, cmap="viridis", colorbar="l")
    axs[0].set_title("Pcolor plot\ndiscrete=True (default)")
    axs[1].pcolor(data, discrete=False, cmap="viridis", colorbar="r")
    axs[1].set_title("Pcolor plot\ndiscrete=False")
    axs[2].imshow(data, cmap="oslo", colorbar="b")
    axs[2].format(title="Imshow plot\ndiscrete=False (default)", yformatter="auto")
    return fig.to_png()


def _mp_discrete_ticks() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    levels = mp.arange(0, 2, 0.1)
    data = rng.random((5, 5)) * 2
    fig, axs = mp.subplots(share=False, ncols=2, nrows=2, refwidth=2.0, dpi=DPI)
    for i, ax in enumerate(axs):
        cmd = ax.contourf if i // 2 == 0 else ax.pcolormesh
        m = cmd(data, levels=levels, extend="both")
        ax.colorbar(m, loc="t" if i // 2 == 0 else "b")
        ax.colorbar(m, loc="l" if i % 2 == 0 else "r")
    return fig.to_png()


def _mp_uneven_span_subplots() -> bytes:
    _setup_rc()
    rng = _fresh_rng()
    fig, axs = mp.subplots(
        [[1, 1, 2], [3, 4, 2], [3, 4, 5]],
        height_ratios=[2.2, 1, 1],
        refwidth=1.0,
        refnum=5,
        span=False,
        dpi=DPI,
    )
    axs.format(xlabel="xlabel", ylabel="ylabel", suptitle="Complex SubplotGrid")
    axs[0].format(facecolor="gray1")
    axs[1].format(facecolor="blush")
    axs[2].format(facecolor="sky blue")
    axs[3].format(facecolor="blush")
    axs[4].format(facecolor="gray4", grid=False)
    y = (rng.random((50, 10)) - 0.5).cumsum(axis=0)
    grays = mp.Cycle("Grays_r", N=10).colors
    for j in range(10):
        axs[0].plot(y[:, j], color=grays[j], lw=2)
    return fig.to_png()


def _mp_inset_basic_panels() -> bytes:
    _setup_rc()
    fig, axs = mp.subplots(nrows=2, ncols=2, refwidth=1.5, share=False, dpi=DPI)
    for ax, side in zip(axs, "tlbr"):
        ax.panel_axes(side, width="3em")
    fig.format(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="xlabel",
        ylabel="ylabel",
        xlocator=0.2,
        ylocator=0.2,
        uctitle="Title",
        suptitle="Complex arrangement of panels",
        toplabels=("Column 1", "Column 2"),
        abc=True,
        abcloc="ul",
    )
    return fig.to_png()


CASES: list[BaselineCase] = [
    BaselineCase(
        "01_twin_axes_1",
        "Axes & Format",
        "Colored Host Y + Red Right alty + Top X-Ticks",
        "test_axes.py::test_twin_axes_1",
        "ultraplot.tests.test_axes.test_twin_axes_1/baseline.png",
        _mp_twin_axes_1,
    ),
    BaselineCase(
        "02_inset_colors_2",
        "Axes & Format",
        "Zoom Inset with Red Indicator & Connectors",
        "test_axes.py::test_inset_colors_2",
        "ultraplot.tests.test_axes.test_inset_colors_2/baseline.png",
        _mp_inset_colors_2,
    ),
    BaselineCase(
        "03_panels_three_hor",
        "Axes & Format",
        "Three Stacked Left Panels + Multiline Y-Label",
        "test_axes.py::test_panels_suplabels_three_hor_panels",
        "ultraplot.tests.test_axes.test_panels_suplabels_three_hor_panels/baseline.png",
        _mp_panels_three_hor,
    ),
    BaselineCase(
        "04_axes_colors",
        "Axes & Format",
        "Colored Spines & Ticks Across Cyl / Cart / Polar",
        "test_format.py::test_axes_colors",
        "ultraplot.tests.test_format.test_axes_colors/baseline.png",
        _mp_axes_colors,
    ),
    BaselineCase(
        "05_unequal_abc_padding",
        "Axes & Format",
        "Outer-Left abc Across asinh / mercator / logit",
        "test_format.py::test_unequal_abc_padding",
        "ultraplot.tests.test_format.test_unequal_abc_padding/baseline.png",
        _mp_unequal_abc_padding,
    ),
    BaselineCase(
        "06_boxplot_colors",
        "1D & Stats",
        "Box / Violin Per-Item Colors & Cycles (2×2)",
        "test_1dplots.py::test_boxplot_colors",
        "ultraplot.tests.test_1dplots.test_boxplot_colors/baseline.png",
        _mp_boxplot_colors,
    ),
    BaselineCase(
        "07_inhomogeneous_violin",
        "1D & Stats",
        "Ragged-Length Violin Plot Color Cycling",
        "test_plot.py::test_inhomogeneous_violin",
        "ultraplot.tests.test_plot.test_inhomogeneous_violin/baseline.png",
        _mp_inhomogeneous_violin,
    ),
    BaselineCase(
        "08_bar_labels",
        "1D & Stats",
        "Horizontal & Vertical Bars with Numeric Labels",
        "test_1dplots.py::test_bar_labels",
        "ultraplot.tests.test_1dplots.test_bar_labels/baseline.png",
        _mp_bar_labels,
    ),
    BaselineCase(
        "09_histogram_types",
        "1D & Stats",
        "Histogram Modes (Default / Stacked / Outline / Alpha)",
        "test_1dplots.py::test_histogram_types",
        "ultraplot.tests.test_1dplots.test_histogram_types/baseline.png",
        _mp_histogram_types,
    ),
    BaselineCase(
        "10_parametric_labels",
        "1D & Stats",
        "Thick Parametric Line + Categorical Colorbar",
        "test_1dplots.py::test_parametric_labels",
        "ultraplot.tests.test_1dplots.test_parametric_labels/baseline.png",
        _mp_parametric_labels,
    ),
    BaselineCase(
        "11_beeswarm",
        "1D & Stats",
        "Beeswarm (Vertical, Horizontal Feature-Colored, Single)",
        "test_1dplots.py::test_beeswarm",
        "ultraplot.tests.test_1dplots.test_beeswarm/baseline.png",
        _mp_beeswarm,
    ),
    BaselineCase(
        "12_lollipop_graph",
        "1D & Stats",
        "Grouped Vertical & Horizontal Lollipop Charts",
        "test_1dplots.py::test_lollipop_graph",
        "ultraplot.tests.test_1dplots.test_lollipop_graph/baseline.png",
        _mp_lollipop_graph,
    ),
    BaselineCase(
        "13_line_plot_cyclers",
        "1D & Stats",
        "On-the-Fly Property & Colormap Line Cyclers",
        "test_1dplots.py::test_line_plot_cyclers",
        "ultraplot.tests.test_1dplots.test_line_plot_cyclers/baseline.png",
        _mp_line_plot_cyclers,
    ),
    BaselineCase(
        "14_contour_negative",
        "2D & Guides",
        "Contour & TriContour Monochrome Negative Levels",
        "test_2dplots.py::test_contour_negative",
        "ultraplot.tests.test_2dplots.test_contour_negative/baseline.png",
        _mp_contour_negative,
    ),
    BaselineCase(
        "15_contour_labels",
        "2D & Guides",
        "Filled Contours + Contour Edges & Inline Labels",
        "test_2dplots.py::test_contour_labels",
        "ultraplot.tests.test_2dplots.test_contour_labels/baseline.png",
        _mp_contour_labels,
    ),
    BaselineCase(
        "16_autodiverging3",
        "2D & Guides",
        "Diverging vs 6-Color Discrete Listed Pcolormesh",
        "test_2dplots.py::test_autodiverging3",
        "ultraplot.tests.test_2dplots.test_autodiverging3/baseline.png",
        _mp_autodiverging3,
    ),
    BaselineCase(
        "17_colorbar_extends",
        "2D & Guides",
        "Colorbar Extend Triangles (neither / both / min / max)",
        "test_2dplots.py::test_colorbar_extends",
        "ultraplot.tests.test_2dplots.test_colorbar_extends/baseline.png",
        _mp_colorbar_extends,
    ),
    BaselineCase(
        "18_inset_colorbars",
        "2D & Guides",
        "Line Cycle, Inset (ul / lr) & Figure Colorbars",
        "test_colorbar.py::test_inset_colorbars",
        "ultraplot.tests.test_colorbar.test_inset_colorbars/baseline.png",
        _mp_inset_colorbars,
    ),
    BaselineCase(
        "19_centered_legends",
        "2D & Guides",
        "Centered Multi-Row Top / Bottom & Right Legends",
        "test_legend.py::test_centered_legends",
        "ultraplot.tests.test_legend.test_centered_legends/baseline.png",
        _mp_centered_legends,
    ),
    BaselineCase(
        "20_share_level_3",
        "Subplots & Geo",
        "Subplot Share Level 3 (Row/Col Shared + Hidden Inner Ticks)",
        "test_subplots.py::test_all_share_levels_3",
        "ultraplot.tests.test_subplots.test_all_share_levels_3/baseline.png",
        _mp_share_level_3,
    ),
    BaselineCase(
        "21_grid_geo_and_cartesian",
        "Subplots & Geo",
        "Mixed Cartesian + Cylindrical Geo Grid",
        "test_subplots.py::test_grid_geo_and_cartesian",
        "ultraplot.tests.test_subplots.test_grid_geo_and_cartesian/baseline.png",
        _mp_grid_geo_and_cartesian,
    ),
    BaselineCase(
        "22_geoticks",
        "Subplots & Geo",
        "Regional Atlantic/Americas Geo Ticks & Minor Grid",
        "test_geographic.py::test_geoticks",
        "ultraplot.tests.test_geographic.test_geoticks/baseline.png",
        _mp_geoticks,
    ),
    BaselineCase(
        "23_polar_projections",
        "Subplots & Geo",
        "Annular 270° Clockwise Polar Sector (North 0°)",
        "test_projections.py::test_polar_projections",
        "ultraplot.tests.test_projections.test_polar_projections/baseline.png",
        _mp_polar_projections,
    ),
    BaselineCase(
        "24_show_colorspaces",
        "Subplots & Geo",
        "Perceptual Colorspaces Cross-Section (HCL / HSL / HPL)",
        "test_demos.py::test_show_colorspaces_default_and_options",
        "ultraplot.tests.test_demos.test_show_colorspaces_default_and_options/baseline.png",
        _mp_show_colorspaces,
    ),
    BaselineCase(
        "25_share_level_0",
        "Subplots & Geo",
        "Subplot Share Level 0 (No Sharing)",
        "test_subplots.py::test_all_share_levels_0",
        "ultraplot.tests.test_subplots.test_all_share_levels_0/baseline.png",
        lambda: _mp_share_level(0),
    ),
    BaselineCase(
        "26_share_level_1",
        "Subplots & Geo",
        "Subplot Share Level 1 (Labels Only)",
        "test_subplots.py::test_all_share_levels_1",
        "ultraplot.tests.test_subplots.test_all_share_levels_1/baseline.png",
        lambda: _mp_share_level(1),
    ),
    BaselineCase(
        "27_share_level_2",
        "Subplots & Geo",
        "Subplot Share Level 2 (Limits Shared, Ticks Visible)",
        "test_subplots.py::test_all_share_levels_2",
        "ultraplot.tests.test_subplots.test_all_share_levels_2/baseline.png",
        lambda: _mp_share_level(2),
    ),
    BaselineCase(
        "28_share_level_4",
        "Subplots & Geo",
        "Subplot Share Level 4 (Limits & All Inner Labels Hidden)",
        "test_subplots.py::test_all_share_levels_4",
        "ultraplot.tests.test_subplots.test_all_share_levels_4/baseline.png",
        lambda: _mp_share_level(4),
    ),
    BaselineCase(
        "29_align_labels",
        "Subplots & Geo",
        "Mosaic Spanning & Aligned Labels with Bottom Panel",
        "test_subplots.py::test_align_labels",
        "ultraplot.tests.test_subplots.test_align_labels/baseline.png",
        _mp_align_labels,
    ),
    BaselineCase(
        "30_outer_align",
        "2D & Guides",
        "Aligned Outer Legends & Multiple Colorbars",
        "test_colorbar.py::test_outer_align",
        "ultraplot.tests.test_colorbar.test_outer_align/baseline.png",
        _mp_outer_align,
    ),
    BaselineCase(
        "31_tuple_handles",
        "2D & Guides",
        "Stacked Area + Lines with Joint Legend Handles",
        "test_legend.py::test_tuple_handles",
        "ultraplot.tests.test_legend.test_tuple_handles/baseline.png",
        _mp_tuple_handles,
    ),
    BaselineCase(
        "32_curved_quiver",
        "2D & Guides",
        "Streamplot vs Quiver vs Curved Quiver Vector Field",
        "test_plot.py::test_curved_quiver",
        "ultraplot.tests.test_plot.test_curved_quiver/baseline.png",
        _mp_curved_quiver,
    ),
    BaselineCase(
        "33_flow_functions",
        "2D & Guides",
        "Streamplot & Quiver Flow Shorthand Forms",
        "test_2dplots.py::test_flow_functions",
        "ultraplot.tests.test_2dplots.test_flow_functions/baseline.png",
        _mp_flow_functions,
    ),
    BaselineCase(
        "34_geo_globe_seam",
        "Subplots & Geo",
        "Kavrayskiy VII Global Seam Contourf & Pcolor",
        "test_geographic.py::test_drawing_in_projection_with_globe",
        "ultraplot.tests.test_geographic.test_drawing_in_projection_with_globe/baseline.png",
        _mp_geo_globe_seam,
    ),
    BaselineCase(
        "35_pie_charts",
        "1D & Stats",
        "Pie Charts from Array & Series with Color Cycles",
        "test_1dplots.py::test_pie_charts",
        "ultraplot.tests.test_1dplots.test_pie_charts/baseline.png",
        _mp_pie_charts,
    ),
    BaselineCase(
        "36_datetime_short_range",
        "Axes & Format",
        "Short-Range Datetime Axis Formatting (Days)",
        "test_tickers.py::test_datetime_short_range",
        "ultraplot.tests.test_tickers.test_datetime_short_range/baseline.png",
        _mp_datetime_short_range,
    ),
    BaselineCase(
        "37_cutoff_ticks",
        "Axes & Format",
        "Piecewise Cutoff Scale with Top Spine & Shaded Span",
        "test_format.py::test_cutoff_ticks",
        "ultraplot.tests.test_format.test_cutoff_ticks/baseline.png",
        _mp_cutoff_ticks,
    ),
    BaselineCase(
        "38_alt_axes_y_shared",
        "Axes & Format",
        "2×2 Shared Y-Axis Grid with Individual Right Twin Alt-Y Axes",
        "test_axes.py::test_alt_axes_y_shared",
        "ultraplot.tests.test_axes.test_alt_axes_y_shared/baseline.png",
        _mp_alt_axes_y_shared,
    ),
    BaselineCase(
        "39_datetime_long_range",
        "Axes & Format",
        "Long-Range Datetime Axis Formatting (200 Years)",
        "test_tickers.py::test_datetime_long_range",
        "ultraplot.tests.test_tickers.test_datetime_long_range/baseline.png",
        _mp_datetime_long_range,
    ),
    BaselineCase(
        "40_geo_single_robin",
        "Subplots & Geo",
        "Pacific-Centered Robinson Projection Stack (lon_0=180)",
        "test_geographic.py::test_geographic_single_projection",
        "ultraplot.tests.test_geographic.test_geographic_single_projection/baseline.png",
        _mp_geo_single_robin,
    ),
    BaselineCase(
        "41_geo_multiple_projs",
        "Subplots & Geo",
        "Multi-Projection Grid (Cyl / Hammer / Polar NP Stereographic)",
        "test_geographic.py::test_geographic_multiple_projections",
        "ultraplot.tests.test_geographic.test_geographic_multiple_projections/baseline.png",
        _mp_geo_multiple_projs,
    ),
    BaselineCase(
        "42_geo_with_panels",
        "Subplots & Geo",
        "Regional Asia Pcolormesh + Marginal Elevation Barh Panels",
        "test_geographic.py::test_geo_with_panels",
        "ultraplot.tests.test_geographic.test_geo_with_panels/baseline.png",
        _mp_geo_with_panels,
    ),
    BaselineCase(
        "43_statistical_boxplot",
        "1D & Stats",
        "Statistical Mosaic (Box Means, Violin Medians & Horizontal Boxes)",
        "test_statistical_plotting.py::test_statistical_boxplot",
        "ultraplot.tests.test_statistical_plotting.test_statistical_boxplot/baseline.png",
        _mp_statistical_boxplot,
    ),
    BaselineCase(
        "44_panel_dist",
        "1D & Stats",
        "2D Histograms with Marginal Top & Left/Right Distribution Panels",
        "test_statistical_plotting.py::test_panel_dist",
        "ultraplot.tests.test_statistical_plotting.test_panel_dist/baseline.png",
        _mp_panel_dist,
    ),
    BaselineCase(
        "45_heatmap_labels",
        "1D & Stats",
        "Annotated 10×10 Heatmap with Masked NaN Cells",
        "test_1dplots.py::test_heatmap_labels",
        "ultraplot.tests.test_1dplots.test_heatmap_labels/baseline.png",
        _mp_heatmap_labels,
    ),
    BaselineCase(
        "46_uneven_levels",
        "2D & Guides",
        "Uneven vs Even Discrete Color Levels (13-Color Pcolor)",
        "test_colorbar.py::test_uneven_levels",
        "ultraplot.tests.test_colorbar.test_uneven_levels/baseline.png",
        _mp_uneven_levels,
    ),
    BaselineCase(
        "47_imshow_colorbar",
        "2D & Guides",
        "Discrete vs Smooth Pcolor & Imshow Colorbar Comparison",
        "test_imshow.py::test_colorbar",
        "ultraplot.tests.test_imshow.test_colorbar/baseline.png",
        _mp_imshow_colorbar,
    ),
    BaselineCase(
        "48_discrete_ticks",
        "2D & Guides",
        "2×2 Contourf & Pcolormesh with Dual Outer Discrete Colorbars",
        "test_colorbar.py::test_discrete_ticks",
        "ultraplot.tests.test_colorbar.test_discrete_ticks/baseline.png",
        _mp_discrete_ticks,
    ),
    BaselineCase(
        "49_uneven_span_subplots",
        "Subplots & Geo",
        "Asymmetric 3×3 GridSpec Mosaic with Custom Panel Colors",
        "test_subplots.py::test_uneven_span_subplots",
        "ultraplot.tests.test_subplots.test_uneven_span_subplots/baseline.png",
        _mp_uneven_span_subplots,
    ),
    BaselineCase(
        "50_inset_basic_panels",
        "Axes & Format",
        "2×2 Subplots with Top / Left / Bottom / Right 3em Panels",
        "test_inset.py::test_inset_basic",
        "ultraplot.tests.test_inset.test_inset_basic/baseline.png",
        _mp_inset_basic_panels,
    ),
]


def _b64(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Warm up Plotato GPU/font pipeline once before timing
    _setup_rc()
    f0, a0 = mp.subplots(refwidth=2.0, dpi=DPI)
    a0.plot([0, 1], [0, 1])
    _ = f0.to_png()

    rows = []
    cards_html = []
    categories: list[str] = []

    for case in CASES:
        if case.category not in categories:
            categories.append(case.category)
        baseline_path = ULTRAPLOT_RESULTS / case.baseline_rel
        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing UltraPlot baseline: {baseline_path}")
        uplt_png = baseline_path.read_bytes()
        (OUT_DIR / f"{case.slug}_uplt_baseline.png").write_bytes(uplt_png)

        t0 = time.perf_counter()
        err_msg = None
        mp_png = b""
        try:
            mp_png = case.render_mp()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            (OUT_DIR / f"{case.slug}_mp.png").write_bytes(mp_png)
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[FAIL] {case.slug}: {err_msg}")

        if err_msg is None:
            print(f"[OK]   {case.slug:28s} | Plotato {dt_ms:6.1f} ms")
        rows.append(
            {
                "slug": case.slug,
                "category": case.category,
                "title": case.title,
                "uplt_test": case.uplt_test,
                "mp_ms": round(dt_ms, 2),
                "error": err_msg,
            }
        )

        right_panel = (
            f'<div class="err-box">{html.escape(err_msg)}</div>'
            if err_msg
            else f'<img src="{_b64(mp_png)}" alt="{html.escape(case.title)} (Plotato)" />'
        )
        cards_html.append(
            f"""
            <section class="card" data-cat="{html.escape(case.category)}">
              <div class="card-head">
                <div>
                  <span class="pill">{html.escape(case.category)}</span>
                  <h2>{html.escape(case.slug.split('_')[0])}. {html.escape(case.title)}</h2>
                  <div class="sub">{html.escape(case.uplt_test)}</div>
                </div>
                <div class="timing">Plotato: <strong>{dt_ms:.1f} ms</strong></div>
              </div>
              <div class="pair">
                <figure>
                  <figcaption>UltraPlot Official Baseline (<code>results/.../baseline.png</code>)</figcaption>
                  <div class="img-wrap"><img src="{_b64(uplt_png)}" alt="{html.escape(case.title)} (UltraPlot baseline)" /></div>
                </figure>
                <figure>
                  <figcaption>Plotato v0.5 Native Rust ({dt_ms:.1f} ms)</figcaption>
                  <div class="img-wrap">{right_panel}</div>
                </figure>
              </div>
            </section>
            """
        )

    ok_rows = [r for r in rows if r["error"] is None]
    median_ms = float(np.median([r["mp_ms"] for r in ok_rows])) if ok_rows else 0.0
    total_ms = sum(r["mp_ms"] for r in ok_rows)

    filter_btns = ['<button class="fbtn active" data-cat="ALL">All (' + str(len(CASES)) + ')</button>']
    for cat in categories:
        cnt = sum(1 for c in CASES if c.category == cat)
        filter_btns.append(
            f'<button class="fbtn" data-cat="{html.escape(cat)}">{html.escape(cat)} ({cnt})</button>'
        )

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>UltraPlot Official Baselines vs Plotato v0.5</title>
<style>
  :root {{
    --bg: #f6f7f9; --card: #ffffff; --border: #e2e6ec;
    --text: #1c2026; --muted: #5a6472; --accent: #0072b2;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 24px 48px; background: var(--bg); color: var(--text);
    font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  header {{ max-width: 1420px; margin: 0 auto 18px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
  .stat {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; }}
  .stat b {{ font-size: 16px; color: var(--accent); }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .fbtn {{
    border: 1px solid var(--border); background: var(--card); color: var(--text);
    border-radius: 999px; padding: 5px 12px; cursor: pointer; font-size: 12.5px;
  }}
  .fbtn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  main {{ max-width: 1420px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }}
  .card-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
    border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 12px;
  }}
  .card-head h2 {{ margin: 4px 0 2px; font-size: 16px; }}
  .sub {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); }}
  .pill {{
    display: inline-block; font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--accent); background: #eaf3fa; padding: 2px 8px; border-radius: 999px;
  }}
  .timing {{
    white-space: nowrap; font-size: 12.5px; color: var(--muted);
    background: #f1f4f8; padding: 5px 10px; border-radius: 6px;
  }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 900px) {{ .pair {{ grid-template-columns: 1fr; }} }}
  figure {{ margin: 0; display: flex; flex-direction: column; gap: 6px; }}
  figcaption {{ font-size: 12.5px; font-weight: 600; color: var(--muted); }}
  .img-wrap {{
    background: #fff; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; display: flex; align-items: center; justify-content: center; min-height: 200px;
  }}
  .img-wrap img {{ max-width: 100%; max-height: 460px; height: auto; display: block; }}
  .err-box {{ color: #b42318; background: #fef3f2; border: 1px solid #fecdca; padding: 12px; border-radius: 6px; font-family: monospace; }}
</style>
</head>
<body>
<header>
  <h1>UltraPlot Official Test Baselines vs. Plotato v0.5</h1>
  <div class="meta">
    Left: actual golden <code>baseline.png</code> images from UltraPlot's official pytest-mpl test suite (<code>ultraplot/results/</code>).
    Right: Plotato v0.5 native Rust renders using matching parameters and <code>cycle="seaborn"</code>.
  </div>
  <div class="stats">
    <div class="stat">Baselines Compared: <b>{len(ok_rows)}/{len(CASES)}</b></div>
    <div class="stat">Median Plotato Render: <b>{median_ms:.1f} ms</b></div>
    <div class="stat">All {len(ok_rows)} Figures Total: <b>{total_ms:.0f} ms</b></div>
  </div>
  <div class="filters">{''.join(filter_btns)}</div>
</header>
<main>
  {''.join(cards_html)}
</main>
<script>
  document.querySelectorAll('.fbtn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const cat = btn.dataset.cat;
      document.querySelectorAll('.card').forEach(c => {{
        c.style.display = (cat === 'ALL' || c.dataset.cat === cat) ? '' : 'none';
      }});
    }});
  }});
</script>
</body>
</html>
"""

    (OUT_DIR / "index.html").write_text(page_html, encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if SCRATCH_DIR is not None and SCRATCH_DIR.exists() and SCRATCH_HTML is not None:
        SCRATCH_HTML.write_text(page_html, encoding="utf-8")
    print(f"\nWrote {len(ok_rows)}/{len(CASES)} pairs to {OUT_DIR / 'index.html'}")
    if SCRATCH_DIR is not None and SCRATCH_DIR.exists() and SCRATCH_HTML is not None:
        print(f"Copied inline visual to {SCRATCH_HTML}")


if __name__ == "__main__":
    main()
