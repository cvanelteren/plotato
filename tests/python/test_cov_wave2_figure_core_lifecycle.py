"""Wave 2 behavioral coverage for figure lifecycle, layout solver, format, and insets."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._axes_helpers_bbox import _Bbox
from plotato.patches import Circle, Rectangle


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


def test_figure_set_size_journal_add_subplot_add_axes_and_clear() -> None:
    fig = plt.figure(figsize=(4.0, 3.0))
    # set_size_inches tuple, scalar, stringified, and invalid
    fig.set_size_inches((5.0, 3.5))
    w, h = fig.get_size_inches()
    assert w == pytest.approx(5.0, rel=0.02)
    assert h == pytest.approx(3.5, rel=0.02)
    fig.set_size_inches(4.5, 3.0)
    with pytest.raises(TypeError, match="set_size_inches"):
        fig.set_size_inches(4.5)  # type: ignore[arg-type]

    # add_subplot with 3-digit int, GridSpec spanning, and subgridspec + add_axes + add_patch/add_artist
    gs = plt.GridSpec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[:, 1])
    sub_gs = gs[1, 0].subgridspec(1, 2)
    ax3 = fig.add_subplot(sub_gs[0, 0])
    ax3b = fig.add_subplot(sub_gs[0, 1])
    ax3b.plot([0.0, 1.0], [1.0, 0.0], color="#0891b2")
    ax1.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], color="#2563eb", label="s1")
    ax2.scatter([0.0, 1.0], [0.5, 1.5], color="#dc2626")
    ax3.bar([0.0, 1.0], [2.0, 3.0])

    ax_free = fig.add_axes([0.55, 0.55, 0.35, 0.32])
    ax_free.plot([0.0, 1.0], [0.0, 1.0], color="#16a34a")
    fig.add_patch(Rectangle((0.02, 0.02), 0.1, 0.08, facecolor="#f59e0b", alpha=0.5))
    fig.add_artist(Circle((0.92, 0.92), 0.03, facecolor="#7c3aed"))

    fig.apply_journal("nature", columns=2, aspect=1.6)
    w_j, h_j = fig.get_size_inches()
    assert w_j > 6.0 and h_j > 3.0
    svg_before = fig.to_svg()
    assert "<path" in svg_before and "<rect" in svg_before

    # clear() resets artists, added_axes, figure annotations, and guide queues
    fig.legend(loc="b")
    fig.text(0.5, 0.96, "Temp note")
    fig.clear()
    assert len(fig.patches) == 0
    assert len(fig.artists) == 0
    assert len(fig._added_axes) == 0
    assert len(fig._guide_queue) == 0
    assert "Temp note" not in fig.to_svg()


def test_figure_subplots_adjust_validation_and_refwidth_solver() -> None:
    fig, axs = plt.subplots(nrows=2, ncols=2, refwidth=2.2, refheight=1.6)
    for idx, ax in enumerate(axs):
        ax.plot([0.0, 1.0, 2.0], [idx, idx + 1.0, idx + 0.5], label=f"p{idx}")
    # Solve refwidth/refheight layout path
    fig.tight_layout()
    w0, h0 = fig.get_size_inches()
    assert w0 > 4.0 and h0 > 3.0

    # No-op subplots_adjust
    assert fig.subplots_adjust() is fig

    # Valid adjustments with partial margins and wspace/hspace
    fig.subplots_adjust(left=0.12, wspace=0.3, hspace=0.25)
    fig.subplots_adjust(right=0.94, bottom=0.1, top=0.92)
    svg = fig.to_svg()
    assert "<svg" in svg and "<path" in svg

    # Validation errors in subplots_adjust
    with pytest.raises(TypeError, match="not bool"):
        fig.subplots_adjust(left=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        fig.subplots_adjust(left=math.nan)
    with pytest.raises(ValueError, match="left"):
        fig.subplots_adjust(left=1.2)
    with pytest.raises(ValueError, match="right"):
        fig.subplots_adjust(right=0.0)
    with pytest.raises(ValueError, match="bottom"):
        fig.subplots_adjust(bottom=-0.1)
    with pytest.raises(ValueError, match="top"):
        fig.subplots_adjust(top=1.5)
    with pytest.raises(ValueError, match="wspace"):
        fig.subplots_adjust(wspace=-0.2)
    with pytest.raises(ValueError, match="hspace"):
        fig.subplots_adjust(hspace=-0.1)
    with pytest.raises(ValueError, match="cannot be >= right"):
        fig.subplots_adjust(left=0.8, right=0.5)
    with pytest.raises(ValueError, match="cannot be >= top"):
        fig.subplots_adjust(bottom=0.8, top=0.4)


def test_figure_format_comprehensive_options_and_targets() -> None:
    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(6.0, 4.5))
    x = np.linspace(0.0, 5.0, 20)
    for i, ax in enumerate(axs):
        ax.plot(x, np.sin(x + i), color="#2563eb")

    fig.format(
        suptitle="Master Title",
        suptitlesize="large",
        suptitleweight="bold",
        suptitlepad=6.0,
        suptitlecolor="#1e293b",
        abc="a)",
        abcloc="ul",
        abcsize=10.0,
        abcweight="bold",
        abccolor="#0f172a",
        abcborder=False,
        abcbbox=True,
        abcpad=3.0,
        titleweight="bold",
        titlecolor="#334155",
        titlesize=10.5,
        labelpad=5.0,
        gridlinestyle="--",
        align_row_titles=True,
        text_mode="mathtext",
        dpi=120,
        leftlabels=["Row 1", "Row 2"],
        toplabels=["Col A", "Col B"],
        rightlabels=["R1", "R2"],
        bottomlabels=["B1", "B2"],
        includepanels=True,
        outerpad=6.0,
        innerpad=8.0,
        panelpad=4.0,
        tight=False,
        left=10.0,
        right=10.0,
        top=12.0,
        bottom=10.0,
        grid=True,
    )
    # Toggle tight back on and abc off/bool/abcloc-only update
    fig.format(tight=True)
    fig.format(abcloc="ur")
    fig.format(abc=True)
    fig.format(abc=False)
    fig.format(abc="A.", abcloc="ul")

    # Target subsets via axs= (single Axes, int index, list of ints, list of Axes, AxesGrid, invalid)
    fig.format(axs=axs[0], title="Single")
    fig.format(axs=1, title="ByInt")
    fig.format(axs=[2, 3], xlabel="Subset X")
    fig.format(axs=[axs[0], axs[1]], ylabel="Top Y")
    fig.format(axs=axs, grid=True)
    with pytest.raises(TypeError, match="axs must be"):
        fig.format(axs="bad", title="Nope")  # type: ignore[arg-type]

    svg = fig.to_svg()
    for token in ("Master Title", "Row 1", "Col A", "Single", "ByInt", "Subset X"):
        assert token in svg


def test_axes_inset_transforms_adjust_text_twiny_and_temporal_ticks() -> None:
    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    ax0, ax1 = axs[0], axs[1]
    x = np.linspace(0.0, 10.0, 40)
    ax0.plot(x, np.sin(x), color="#2563eb")
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(-1.5, 1.5)
    ax1.plot(x, np.cos(x), color="#16a34a")

    # inset_axes with data transform, figure transform, cross-axes transform, xaxis/yaxis blended, zoom_kw
    in_data = ax0.inset_axes(
        [2.0, 0.2, 4.0, 0.8],
        transform=ax0.transData,
        zoom=True,
        zoom_kw={"ec": "#dc2626", "lw": 1.2, "fc": "#fef2f2", "alpha": 0.4, "ls": "--"},
    )
    in_data.plot(x, np.sin(x), color="#dc2626")

    in_fig = ax0.inset_axes(
        [0.42, 0.62, 0.16, 0.22],
        transform=fig.transFigure,
        zoom=False,
    )
    in_fig.plot([0.0, 1.0], [1.0, 0.0], color="#7c3aed")

    in_cross = ax0.inset_axes(
        ([0.1, 0.1, 0.3, 0.3], ax1.transAxes),
        zoom=False,
    )
    in_cross.plot([0.0, 1.0], [0.0, 1.0])

    in_xblend = ax0.inset_axes(
        [1.0, 0.55, 3.0, 0.3],
        transform="xaxis",
        zoom=False,
    )
    in_xblend.plot([0.0, 1.0], [0.0, 1.0])

    in_yblend = ax0.inset_axes(
        [0.55, -0.5, 0.3, 0.8],
        transform="yaxis",
        zoom=False,
    )
    in_yblend.plot([0.0, 1.0], [0.0, 1.0])

    with pytest.raises(ValueError, match="4 elements"):
        ax0.inset_axes([0.1, 0.2, 0.3])

    # twiny + adjust_text repulsion on overlapping text labels with obstacles
    ax_top = ax1.twiny()
    ax_top.plot([10.0, 20.0], [0.0, 1.0], color="#f59e0b")
    tx = np.array([5.0, 5.05, 5.02])
    ty = np.array([0.0, 0.02, -0.02])
    placed = ax1.adjust_text(
        tx,
        ty,
        ["Cluster A", "Cluster B", "Cluster C"],
        font_size=9.0,
        c="#1e293b",
        lw=0.8,
        weight="bold",
        obstacles=(tx, ty),
    )
    assert len(placed) == 3
    with pytest.raises(TypeError, match="unexpected keyword"):
        ax1.adjust_text(tx, ty, ["A", "B", "C"], bad_kw=1)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="identical lengths"):
        ax1.adjust_text(tx, ty, ["A"])

    # Temporal x-ticks across multiple spans (days, months, years)
    fig_dt, axs_dt = plt.subplots(ncols=3, figsize=(9.0, 2.5))
    d_short = [dt.datetime(2025, 1, 1) + dt.timedelta(hours=6 * i) for i in range(12)]
    d_med = [dt.datetime(2025, 1, 1) + dt.timedelta(days=15 * i) for i in range(12)]
    d_long = [dt.datetime(2020 + i, 1, 1) for i in range(8)]
    axs_dt[0].plot(d_short, np.arange(len(d_short)))
    axs_dt[1].plot(d_med, np.arange(len(d_med)))
    axs_dt[2].plot(d_long, np.arange(len(d_long)))
    svg_dt = fig_dt.to_svg()
    assert "2025" in svg_dt and "2020" in svg_dt
    assert "Cluster A" in fig.to_svg()
    assert isinstance(_Bbox.from_extents(0.0, 0.0, 1.0, 1.0), _Bbox)
