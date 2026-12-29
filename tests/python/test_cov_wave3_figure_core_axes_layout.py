"""Wave 3 behavioral tests for Figure core axes, layout, lifecycle, and guide queue."""

from __future__ import annotations

import json
from types import SimpleNamespace

import matplotlib.text as mtext
import numpy as np
import pytest

import plotato as plt
from plotato.gridspec import GridSpec
from plotato.patches import Line2D, Rectangle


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


def test_figure_core_axes_add_subplot_add_axes_add_artist_and_clear() -> None:
    """Figure add_subplot, add_axes, add_artist, set_size_inches, and clear cover all core paths."""
    fig = plt.figure(figsize=(6.0, 4.0))

    # set_size_inches with sequence, scalars, string-coercible values, and invalid TypeError
    fig.set_size_inches((5.5, 3.8))
    fig.set_size_inches("5.2", "3.6")  # type: ignore[arg-type]
    w_in, h_in = fig.get_size_inches()
    assert w_in == pytest.approx(5.2, rel=0.05)
    assert h_in == pytest.approx(3.6, rel=0.05)
    with pytest.raises(TypeError, match="set_size_inches"):
        fig.set_size_inches(5.0)  # type: ignore[arg-type]

    # add_subplot with 0 args, 3 args, mismatched grid inset fallback, fig kwargs, and errors
    ax1 = fig.add_subplot()
    assert ax1 is fig._axes[0]
    ax2 = fig.add_subplot(2, 2, 2, title="Panel 2", suptitle="Multi")
    assert ax2 is not None
    # Requesting a non-matching (3, 1, 3) grid creates an inset axes cleanly
    ax3 = fig.add_subplot(3, 1, 3, title="Fallback Inset")
    assert ax3 is not None
    # 1, 1, 1 on existing multi-axes returns axes[0]
    assert fig.add_subplot(1, 1, 1) is fig._axes[0]

    with pytest.raises(TypeError, match="0, 1, or 3"):
        fig.add_subplot(1, 2)
    with pytest.raises(ValueError, match="Invalid subplot specification"):
        fig.add_subplot(2, 2, 5)

    # SubplotSpec with spanning cells and nested subgridspec
    fig_gs = plt.figure(figsize=(6.0, 4.0))
    gs = GridSpec(2, 2)
    top_span = fig_gs.add_subplot(gs[0, :])
    top_span.plot([0.0, 1.0], [1.0, 2.0])
    sub_gs = gs[1, 1].subgridspec(1, 2)
    sub_l = fig_gs.add_subplot(sub_gs[0, 0])
    sub_r = fig_gs.add_subplot(sub_gs[0, 1])
    sub_l.plot([0.0, 1.0], [0.0, 1.0])
    sub_r.plot([0.0, 1.0], [1.0, 0.0])
    svg_gs = fig_gs.to_svg()
    assert svg_gs.startswith("<svg") and "<path" in svg_gs

    # add_axes validation + frameon + projection
    fig_ax = plt.figure(figsize=(5.0, 4.0))
    with pytest.raises(ValueError, match="4 elements"):
        fig_ax.add_axes([0.1, 0.1, 0.8])
    pos_ax = fig_ax.add_axes(
        [0.15, 0.15, 0.7, 0.7], proj="polar", frameon=False, title="Polar Box"
    )
    pos_ax.plot([0.0, 1.5, 3.0], [1.0, 2.0, 1.5])

    # Figure-level add_patch, add_artist (Line2D, Text, unknown object)
    rect = Rectangle(
        (0.02, 0.02), 0.96, 0.96, facecolor="none", edgecolor="#2563eb", linewidth=1.2
    )
    assert fig_ax.add_patch(rect) is rect
    assert fig_ax.add_patch(rect) is rect  # duplicate returns same object
    line = Line2D([0.1, 0.9], [0.95, 0.95], color="#dc2626", linewidth=1.5)
    assert fig_ax.add_artist(line) is line
    txt = mtext.Text(
        0.5, 0.97, "Figure Note", color="#111827", fontsize=10, ha="center", va="top"
    )
    assert fig_ax.add_artist(txt) is txt
    custom_obj = object()
    assert fig_ax.add_artist(custom_obj) is custom_obj

    svg_ax = fig_ax.to_svg()
    assert "Figure Note" in svg_ax and "#2563eb" in svg_ax.lower()

    # clear() resets added axes, overlay, dirty texts, tracked arrows/collections, and suptitle
    pos_ax.datashade(np.linspace(0, 1, 20), np.linspace(0, 1, 20), nx=20, ny=20)
    ft = fig_ax.text(0.2, 0.2, "Mutable Fig Text")
    ft.set_text("Changed Fig Text")
    fig_ax.clear()
    assert len(fig_ax._added_axes) == 0
    assert fig_ax._figure_patch_axes is None
    assert len(fig_ax.patches) == 0
    assert len(fig_ax.texts) == 0


def test_figure_core_layout_auto_layout_refwidth_and_subplots_adjust() -> None:
    """auto_layout converges refwidth/refaspect, subplots_adjust validates bounds, and axis sharing toggles."""
    fig, axs = plt.subplots(2, 2, refwidth=2.6, refaspect=1.4)
    for idx, ax in enumerate(axs):
        ax.plot([0.0, 1.0, 2.0], [idx, idx + 1.0, idx + 0.5], label=f"S{idx}")
        ax.format(xlabel="Time ($t$)", ylabel="Value ($y$)")
    fig.colorbar(
        axs[0].pcolormesh(np.arange(9, dtype=float).reshape(3, 3)),
        loc="r",
        label="Intensity ($I$)",
    )
    fig.auto_layout()
    layout = json.loads(fig._handle.layout_json())
    pb0 = layout["axes"][0]["plot_box"]
    assert abs(pb0["width"] / 72.0 - 2.6) < 0.08
    assert abs(pb0["height"] / 72.0 - (2.6 / 1.4)) < 0.08

    # subplots_adjust: no-op when all None, valid adjustments, and error validation
    assert fig.subplots_adjust() is fig
    fig.subplots_adjust(
        left=0.12, right=0.92, bottom=0.14, top=0.90, wspace=0.25, hspace=0.30
    )
    fig.subplots_adjust(wspace=0.2, hspace=0.25)

    with pytest.raises(TypeError, match="not bool"):
        fig.subplots_adjust(left=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be finite"):
        fig.subplots_adjust(left=float("nan"))
    with pytest.raises(ValueError, match="left must be in"):
        fig.subplots_adjust(left=1.2)
    with pytest.raises(ValueError, match="right must be in"):
        fig.subplots_adjust(right=0.0)
    with pytest.raises(ValueError, match="bottom must be in"):
        fig.subplots_adjust(bottom=-0.1)
    with pytest.raises(ValueError, match="top must be in"):
        fig.subplots_adjust(top=1.5)
    with pytest.raises(ValueError, match="wspace must be non-negative"):
        fig.subplots_adjust(wspace=-0.2)
    with pytest.raises(ValueError, match="hspace must be non-negative"):
        fig.subplots_adjust(hspace=-0.2)
    with pytest.raises(ValueError, match="left .* >= right"):
        fig.subplots_adjust(left=0.8, right=0.4)
    with pytest.raises(ValueError, match="bottom .* >= top"):
        fig.subplots_adjust(bottom=0.8, top=0.3)

    # gridspec property and get/set_axis_sharing
    gs = fig.gridspec
    assert gs.nrows == 2 and gs.ncols == 2
    fig.set_axis_sharing(0, which="x")
    fig.set_axis_sharing("all", which="y")
    sx, sy = fig.get_axis_sharing()
    assert sx == 0 and sy == 3
    with pytest.raises(ValueError, match="which must be"):
        fig.set_axis_sharing(2, which="z")

    # Fallback size_inches when layout_json fails
    orig_handle = fig._handle
    try:
        fig._handle = SimpleNamespace(
            layout_json=lambda: "{bad",
            spec_meta_json=lambda: json.dumps({"size_in": [7.2, 4.1]}),
        )
        assert fig.get_size_inches() == (7.2, 4.1)
        fig._handle = SimpleNamespace(
            layout_json=lambda: "{bad",
            spec_meta_json=lambda: "{bad",
        )
        assert fig.get_size_inches() == (6.4, 4.8)
    finally:
        fig._handle = orig_handle


def test_figure_lifecycle_format_and_guide_queue_flush() -> None:
    """Figure format options, journal presets, guide queueing, and flush/merge work end-to-end."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2))
    m0 = axs[0].pcolormesh(np.linspace(0, 1, 16).reshape(4, 4), cmap="viridis")
    m1 = axs[1].pcolormesh(np.linspace(1, 2, 16).reshape(4, 4), cmap="plasma")
    axs[0].plot([0, 1, 2], [0, 2, 1], label="Obs")
    axs[1].plot([0, 1, 2], [2, 1, 0], label="Sim")

    # Queue multiple legends and colorbars targeting the same side to exercise merge/flush paths
    fig.legend(loc="b", queue=True, title="Shared")
    fig.legend(handles=[axs[0]], labels=["Extra"], loc="b", queue=True)
    fig.colorbar(m0, loc="r", label="Scale A", queue=True)
    fig.colorbar(m1, loc="t", label="Scale B", queue=True)

    fig.format(
        suptitle="Queued Guides",
        abc="A.",
        abcloc="ul",
        toplabels=("Left Col", "Right Col"),
        leftlabels=("Row 1",),
        xlabel="X ($x$)",
        ylabel="Y ($y$)",
    )
    fig.apply_journal("nature", columns=2, aspect=2.1)
    assert fig._dpi == 300.0
    svg = fig.to_svg()
    assert "Queued Guides" in svg
    assert "Left Col" in svg and "Right Col" in svg
    assert "Scale A" in svg and "Scale B" in svg

    # tight_layout compatibility no-op returns fig
    assert fig.tight_layout(pad=1.0) is fig
