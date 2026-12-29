"""Wave 2 behavioral coverage tests for axes format locators, getters, ticks, and spines."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato.tickers import FixedLocator, FuncFormatter


class _DummyLocator(FixedLocator):
    def __init__(self, vals: list[float]) -> None:
        super().__init__(vals)
        self._vals = vals

    def to_plotato_spec(self) -> None:
        return None

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        return [v for v in self._vals if vmin <= v <= vmax] or list(self._vals)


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


def _dummy_fmt(x: float, pos: int | None = None) -> str:
    return f"v={x:.1f}"


def test_format_fast_apply_titles_limits_grids_margins_and_fallbacks() -> None:
    fig, axs = plt.subplots(nrows=1, ncols=2, refwidth=2.5)
    ax0, ax1 = axs[0], axs[1]
    ax0.plot([0.0, 5.0], [1.0, 4.0])
    ax1.plot([0.0, 5.0], [2.0, 6.0])

    # Tuple title selection by subplot number + alignment + reversed limits + grids + minor
    ax0.format(
        title=("First", "Second"),
        title_align="left",
        xlabel="X axis",
        ylabel="Y axis",
        xlim=(5.0, 0.0),
        ylim=(10.0, 1.0),
        grid=True,
        gridminor=True,
        minor=True,
        margin=0.05,
        xrotation=30.0,
        yrotation=15.0,
        facecolor="#f8fafc",
        abc=True,
        abcloc="ul",
    )
    assert ax0.get_title() == "First"
    assert ax0._format_meta["title_align"] == "left"
    assert ax0.xaxis_inverted() is True
    assert ax0.yaxis_inverted() is True
    assert ax0._facecolor == "#f8fafc"
    assert ax0._yrotation == pytest.approx(15.0)

    # Second subplot picks index 1, center/right alignment, explicit non-reversed limits
    ax1.format(
        centertitle=("OnlyOne",),
        title_align="right",
        rlim=(0.0, 8.0),
        xlim=(0.0, 5.0),
        ylim=(0.0, 8.0),
        xreverse=False,
        yreverse=False,
        abc=False,
    )
    assert ax1.get_title() == "OnlyOne"
    assert ax1._format_meta["title_align"] == "right"
    assert ax1.xaxis_inverted() is False
    assert ax1.yaxis_inverted() is False

    # Empty tuple title, center align, equal limits, non-finite limits, string margins/rotations bail out cleanly
    ax1.format(title=(), title_align="center", xlim=(2.0, 2.0), ylim=(3.0, 3.0))
    assert ax1._format_meta["title_align"] == "center"
    ax1.format(margin="0.05", xrotation="45", yrotation="0")

    # Fast-path bailout when handle lacks format_axes_basic or on geo gridminor / taylor rlim
    assert ax0._format_fast_apply({"xlim": (None, 5.0)}) is False
    assert ax0._format_fast_apply({"ylim": (0.0, None)}) is False
    assert ax0._format_fast_apply({"margin": "bad"}) is False
    assert ax0._format_fast_apply({"ymargin": "bad"}) is False
    assert ax0._format_fast_apply({"xrotation": "bad"}) is False
    assert ax0._format_fast_apply({"yrotation": "bad"}) is False

    svg = fig.to_svg()
    assert "First" in svg and "OnlyOne" in svg
    assert "#f8fafc" in svg.lower()


def test_format_locators_formatters_rlines_and_theme_overrides() -> None:
    # Polar rlines scalar & sequence
    fig_p, ax_p = plt.subplots(proj="polar", refwidth=2.5)
    ax_p.plot(np.linspace(0.0, 2.0 * np.pi, 32), np.linspace(0.2, 2.0, 32))
    ax_p.format(rlim=(0.0, 2.0), rlines=0.5)
    assert list(ax_p.get_yticks()) == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_p.format(rlines=[0.4, 1.2, 2.0])
    assert list(ax_p.get_yticks()) == pytest.approx([0.4, 1.2, 2.0])

    # Custom Python locator & formatter fallbacks (both with and without explicit limits)
    fig, ax = plt.subplots(refwidth=3.0)
    ax.plot([0.0, 10.0], [0.0, 20.0])
    loc_x = _DummyLocator([0.0, 5.0, 10.0])
    loc_y = _DummyLocator([0.0, 10.0, 20.0])
    fmt = FuncFormatter(_dummy_fmt)
    ax.format(
        xlocator=loc_x,
        ylocator=loc_y,
        xformatter=fmt,
        yformatter=fmt,
    )
    assert list(ax.get_xticks()) == pytest.approx([0.0, 5.0, 10.0])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["v=0.0", "v=5.0", "v=10.0"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["v=0.0", "v=10.0", "v=20.0"]

    # Formatter without explicit ticks (reads major ticks from layout)
    fig2, ax2 = plt.subplots(refwidth=3.0)
    ax2.plot([0.0, 4.0], [0.0, 8.0])
    ax2.format(xformatter=fmt, yformatter=fmt)
    assert len(ax2.get_xticklabels()) > 0
    assert all(t.get_text().startswith("v=") for t in ax2.get_xticklabels())
    assert len(ax2.get_yticklabels()) > 0
    assert all(t.get_text().startswith("v=") for t in ax2.get_yticklabels())

    # Scalar xticks/yticks shorthand -> multiple locator
    ax2.format(xticks=1.0, yticks=2.0)
    assert len(ax2.get_xticks()) >= 3

    # Theme overrides + text_mode + typst_preamble + extra colors/pads
    ax2.format(
        fc="#eef2ff",
        labelpad=6.0,
        xlabelpad=8.0,
        ylabelpad=7.0,
        tickcolor="#334155",
        ticklabelcolor="#1e293b",
        titlesize=12.0,
        titleweight="bold",
        titlecolor="#0f172a",
        abc="A)",
        abcsize=11.0,
        abccolor="#dc2626",
        abcweight="bold",
        suptitlesize=13.0,
        suptitleweight="bold",
        suptitlepad=8.0,
        gridcolor="#cbd5e1",
        gridlinestyle="--",
        gridlinewidth=0.7,
        gridalpha=0.5,
        edgecolor="#475569",
        lw=1.2,
        text_mode="mathtext",
        typst_preamble="#set text(size: 10pt)",
    )
    assert ax2._facecolor == "#eef2ff"
    svg = fig2.to_svg()
    assert "#eef2ff" in svg.lower()


def test_format_getters_scales_grid_aspect_axis_and_frame() -> None:
    fig, ax = plt.subplots(refwidth=3.0)
    ax.plot([1.0, 10.0, 100.0], [1.0, 10.0, 100.0])

    # Tick getters (major & minor)
    ax.format(xminor=True, yminor=True)
    assert ax.get_xticks().size >= 2
    assert ax.get_yticks().size >= 2
    assert isinstance(ax.get_xticks(minor=True), np.ndarray)
    assert isinstance(ax.get_yticks(minor=True), np.ndarray)
    assert len(ax.get_xticklabels()) >= 2
    assert len(ax.get_yticklabels()) >= 2
    assert isinstance(ax.get_xticklabels(minor=True), list)
    assert isinstance(ax.get_yticklabels(minor=True), list)

    # Scales with kwargs
    ax.set_xscale("log", base=10)
    ax.set_yscale("log", base=10)

    # Grid major/minor/both on x, y, both with style kwargs
    ax.grid(True, which="both", axis="both", ls="--", lw=0.8, alpha=0.5, c="#64748b")
    ax.grid(False, which="minor", axis="x")
    ax.grid(True, which="major", axis="y", color="#94a3b8", linestyle=":")

    # Inversion toggles
    assert ax.xaxis_inverted() is False
    ax.invert_xaxis()
    assert ax.xaxis_inverted() is True
    ax.invert_xaxis()
    assert ax.xaxis_inverted() is False
    ax.invert_yaxis()
    assert ax.yaxis_inverted() is True
    ax.invert_yaxis()
    assert ax.yaxis_inverted() is False

    # Aspect, box aspect, anchor, axisbelow, frame_on, axis() modes
    ax.set_aspect("equal", anchor="NW")
    assert ax.get_anchor() == "NW"
    ax.set_box_aspect(0.75)
    assert ax._box_aspect == pytest.approx(0.75)
    ax.set_box_aspect(None)
    assert ax._box_aspect is None

    ax.set_axisbelow(True)
    assert ax.get_axisbelow() is True
    ax.set_axisbelow("line")
    assert ax.get_axisbelow() == "line"
    ax.set_axisbelow(False)
    assert ax.get_axisbelow() is False
    with pytest.raises(ValueError, match="axisbelow"):
        ax.set_axisbelow("invalid")

    ax.format(spines=["left", "bottom"])
    snapped = ax._snapshot_spines_from_spec()
    assert snapped == ["bottom", "left"]

    ax.set_frame_on(False)
    assert ax.get_frame_on() is False
    ax.set_frame_on(True)
    assert ax.get_frame_on() is True

    bounds = ax.axis([1.0, 50.0, 2.0, 80.0])
    assert len(bounds) == 4
    assert bounds[:2] == pytest.approx((1.0, 50.0))
    assert bounds[2:] == pytest.approx((2.0, 80.0))
    ax.axis("off")
    assert ax._axis_on is False
    ax.axis("on")
    assert ax._axis_on is True
    ax.axis("scaled")
    ax.axis("normal")
    ax.axis("tight")
    assert ax.margins() == pytest.approx((0.0, 0.0))

    # 3D set_zlim & set_zscale
    fig3, ax3 = plt.subplots(proj="3d", refwidth=2.5)
    ax3.plot3d([0.0, 1.0], [0.0, 1.0], [1.0, 10.0])
    ax3.set_zlim((1.0, 20.0))
    ax3.set_zlim(1.0, 15.0)
    ax3.set_zscale("log", base=10)
    svg3 = fig3.to_svg()
    assert ("<line" in svg3 or "<polyline" in svg3 or "<path" in svg3) and "10" in svg3


def test_format_ticks_setters_margins_and_tick_params() -> None:
    fig, ax = plt.subplots(refwidth=3.2)
    ax.plot([0.0, 1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0])

    ax.set_xticks([0.0, 1.0, 2.0, 3.0], labels=["A", "B", "C", "D"])
    ax.set_yticks([10.0, 25.0, 40.0], labels=["Low", "Mid", "High"])
    assert list(ax.get_xticks()) == pytest.approx([0.0, 1.0, 2.0, 3.0])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Low", "Mid", "High"]

    x_prox = ax.set_xticklabels(
        ["X0", "X1", "X2", "X3"],
        rotation="vertical",
        fontsize=9.0,
        color="#1d4ed8",
        fontweight="bold",
    )
    assert len(x_prox) == 4
    assert x_prox[0].get_text() == "X0"
    assert ax._format_meta["xticklabelsize"] == pytest.approx(9.0)
    assert ax._format_meta["xticklabelweight"] == "bold"

    y_prox = ax.set_yticklabels(
        ["Y0", "Y1", "Y2"],
        rotation="horizontal",
        size=8.5,
        color="#b91c1c",
        weight="semibold",
    )
    assert len(y_prox) == 3
    assert ax._format_meta["yticklabelsize"] == pytest.approx(8.5)
    assert ax._format_meta["yticklabelweight"] == "semibold"

    # Facolor & margins positional/keyword/query
    ax.set_facecolor("#ffffff")
    assert ax._facecolor == "#ffffff"
    ax.margins(0.1)
    assert ax.margins() == pytest.approx((0.1, 0.1))
    ax.margins(0.02, 0.08)
    assert ax.margins() == pytest.approx((0.02, 0.08))
    ax.margins(x=0.05)
    assert ax.margins() == pytest.approx((0.05, 0.08))

    # tick_params validation
    with pytest.raises(ValueError, match="axis"):
        ax.tick_params(axis="z")
    with pytest.raises(ValueError, match="which"):
        ax.tick_params(which="all")

    # tick_params minor length==0 disables minor, positive enables minor
    ax.tick_params(axis="both", which="minor", length=0.0, bottom=False, left=False)
    ax.tick_params(axis="x", which="minor", length=2.5, color="#334155")
    ax.tick_params(axis="y", which="minor", length=2.0, color="#475569")

    # tick_params major & both across x, y, both, sides, labels, direction, width, rotation
    ax.tick_params(
        axis="both",
        which="both",
        length=4.5,
        width=1.0,
        direction="in",
        colors="#0f172a",
        labelsize=9.0,
        labelrotation=15.0,
        top=True,
        bottom=True,
        labeltop=True,
        labelbottom=False,
        left=True,
        right=True,
        labelleft=False,
        labelright=True,
    )
    assert ax._format_meta["xtickloc"] == "both"
    assert ax._format_meta["xticklabelloc"] == "top"
    assert ax._format_meta["ytickloc"] == "both"
    assert ax._format_meta["yticklabelloc"] == "right"

    ax.tick_params(
        axis="x",
        which="major",
        length=5.0,
        width=1.2,
        direction="out",
        labelsize=8.5,
        top=False,
        bottom=False,
        labeltop=False,
        labelbottom=False,
    )
    assert ax._format_meta["xtickloc"] == "neither"
    assert ax._format_meta["xticklabelloc"] == "neither"

    ax.tick_params(
        axis="y",
        which="major",
        length=5.0,
        width=1.2,
        direction="inout",
        labelsize=8.5,
        left=False,
        right=False,
        labelleft=False,
        labelright=False,
    )
    assert ax._format_meta["ytickloc"] == "neither"
    assert ax._format_meta["yticklabelloc"] == "neither"

    svg = fig.to_svg()
    text_nodes = re.findall(r"<text\b[^>]*>(.*?)</text>", svg)
    for hidden_lbl in ("X0", "X1", "X2", "Y0", "Y1", "Y2"):
        assert hidden_lbl not in text_nodes
    assert "<path" in svg


def test_format_spines_offset_tuples_gridwhich_and_datetime_limits() -> None:
    fig, ax = plt.subplots(refwidth=3.2)
    ax.plot([0.0, 5.0], [0.0, 10.0])

    # Offset spine tuples: axes fraction and outward points
    ax.format(
        xspineloc=("axes", 0.2),
        yspineloc=("outward", 6.0),
        ticklen=5.0,
        tickminorlen=2.5,
        ticklenratio=0.5,
        tickwidth=1.1,
        tickwidthratio=0.6,
        gridwhich="both",
    )
    assert ax._spine_offsets["bottom"] == ("axes", 0.2)
    assert ax._spine_offsets["left"] == ("outward", 6.0)
    assert ax._format_meta["xticklenratio"] == pytest.approx(0.5)
    assert ax._format_meta["xtickwidthratio"] == pytest.approx(0.6)

    # Top/right axes-fraction spine offsets and invalid tuple value
    ax.format(xspineloc=("axes", 0.8), yspineloc=("axes", 0.8), gridwhich="minor")
    assert ax._spine_offsets["top"] == ("axes", 0.8)
    assert ax._spine_offsets["right"] == ("axes", 0.8)

    # gridwhich="major" and invalid gridwhich
    ax.format(gridwhich="major")
    with pytest.raises(ValueError, match="gridwhich"):
        ax.format(gridwhich="diagonal")

    # xloc/yloc="none" hides spines and ticks; single-side xspineloc/yspineloc
    fig2, ax2 = plt.subplots(refwidth=3.0)
    ax2.plot([0.0, 4.0], [0.0, 4.0])
    ax2.format(xloc="none", yloc="none", spines={"top": True, "left": True})
    assert ax2.spines["top"]._visible is False
    assert ax2.spines["bottom"]._visible is False
    assert ax2.spines["left"]._visible is False
    assert ax2.spines["right"]._visible is False

    ax2.format(xspineloc="top", yspineloc="right", spines={"bottom": True})
    assert ax2.spines["top"]._visible is True
    assert ax2.spines["right"]._visible is True

    # Non-positive linewidth hides spines & non-positive tickwidth zeros ticklen
    fig3, ax3 = plt.subplots(refwidth=2.8)
    ax3.plot([0.0, 2.0], [0.0, 2.0])
    ax3.format(linewidth=0.0, xtickwidth=0.0, ytickwidth=0.0)
    spec3 = json.loads(fig3._handle.to_json())
    assert spec3["axes"][0]["config"]["spines"]["left"] is False

    # Datetime limits, partial None limits, xmin/xmax/ymin/ymax, xbounds/ybounds
    fig4, ax4 = plt.subplots(refwidth=3.2)
    t0 = dt.datetime(2025, 1, 1)
    t1 = dt.datetime(2025, 1, 10)
    t2 = dt.datetime(2025, 1, 20)
    ax4.plot([t0, t1, t2], [1.0, 3.0, 2.0])
    ax4.format(
        xlim=(t0, None),
        ylim=(None, 5.0),
        xmin=t0,
        xmax=t2,
        ymin=0.0,
        ymax=5.0,
        xbounds=(t0, t2),
        ybounds=(0.0, 5.0),
    )
    assert ax4._is_datetime_x is True
    svg4 = fig4.to_svg()
    assert "2025" in svg4
