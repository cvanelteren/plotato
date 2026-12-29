"""Wave 2 behavioral coverage for patch sync, FancyArrowPatch, path arrows, and LineCollection."""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib.collections as mcoll
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import numpy as np
import pytest

import plotato as plt
from plotato._patches_collections import (
    _capstyle_to_serde,
    _is_line_collection,
    _linestyle_to_serde,
    _resolve_collection_colors,
    _resolve_collection_linestyles,
    _resolve_collection_linewidths,
    _resolve_segment_linestyle,
    _segment_item_to_raw_xy,
)
from plotato._patches_sync import (
    sync_fancy_arrows_in_handle,
    sync_fancy_arrows_in_spec,
    sync_transformed_patches_in_spec,
)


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


def test_fancy_arrow_straight_curved_bidirectional_and_path_sync() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot([0.0, 10.0], [0.0, 10.0], color="#94a3b8")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    # Straight double-headed FancyArrowPatch (triggers arrow_a & arrow_b sync)
    arr_straight = mpatches.FancyArrowPatch(
        (1.0, 2.0),
        (8.0, 3.0),
        arrowstyle="<->",
        mutation_scale=14.0,
        shrinkA=4.0,
        shrinkB=4.0,
        color="#2563eb",
        linewidth=1.5,
    )
    ax.add_patch(arr_straight)

    # Curved bidirectional filled & unfilled FancyArrowPatch (arc3 rad != 0)
    arr_curved_filled = mpatches.FancyArrowPatch(
        (1.5, 4.0),
        (8.5, 7.5),
        arrowstyle="<|-|>",
        connectionstyle="arc3,rad=0.25",
        mutation_scale=16.0,
        shrinkA=3.0,
        shrinkB=3.0,
        facecolor="#dc2626",
        edgecolor="#991b1b",
        linewidth=1.4,
    )
    ax.add_patch(arr_curved_filled)

    arr_curved_open = mpatches.FancyArrowPatch(
        (2.0, 8.5),
        (7.5, 5.0),
        arrowstyle="<->",
        connectionstyle="arc3,rad=-0.2",
        mutation_scale=12.0,
        color="#16a34a",
        linestyle="--",
    )
    ax.add_patch(arr_curved_open)

    # Axes-fraction transformed patch + path-based FancyArrowPatch (Bezier curve)
    verts = np.array([[1.0, 1.0], [4.0, 9.0], [7.0, 1.0], [9.0, 8.0]])
    codes = [
        mpath.Path.MOVETO,
        mpath.Path.CURVE4,
        mpath.Path.CURVE4,
        mpath.Path.CURVE4,
    ]
    curve_path = mpath.Path(verts, codes)
    arr_path = mpatches.FancyArrowPatch(
        path=curve_path,
        arrowstyle="-|>",
        mutation_scale=15.0,
        color="#7c3aed",
        linewidth=1.8,
        linestyle="-.",
    )
    ax.add_patch(arr_path)

    # Transformed polygon/rectangle patch in axes coordinates
    rect_ax = mpatches.Rectangle(
        (0.05, 0.75),
        0.2,
        0.15,
        transform=ax.transAxes,
        facecolor="#f59e0b",
        edgecolor="#b45309",
        alpha=0.6,
    )
    ax.add_patch(rect_ax)

    svg_1 = fig.to_svg()
    assert "#2563eb" in svg_1 and "#dc2626" in svg_1 and "#7c3aed" in svg_1

    # Mutate axis bounds + figure size + path arrow live style to force full resync branches
    ax.set_xlim(-1.0, 12.0)
    ax.set_ylim(-1.0, 11.0)
    fig.set_size_inches(6.2, 4.2)
    arr_path.set_edgecolor("#0891b2")
    arr_path.set_facecolor("#0891b2")
    arr_path.set_linewidth(2.4)
    arr_path.set_linestyle(":")
    arr_path.set_mutation_scale(20.0)
    svg_2 = fig.to_svg()
    assert "#0891b2" in svg_2

    # Hide path arrow and resync
    arr_path.set_visible(False)
    svg_3 = fig.to_svg()
    assert "<path" in svg_3

    # Direct handle sync call returns bool cleanly
    import json

    changed = sync_fancy_arrows_in_handle(fig, json.loads(fig._handle.spec_meta_json()))
    assert isinstance(changed, bool)

    # Empty figure returns False for spec sync helpers
    fig_empty, _ = plt.subplots()
    assert sync_fancy_arrows_in_spec(fig_empty, {}) is False
    assert sync_transformed_patches_in_spec(fig_empty, {}) is False


def test_line_collection_colors_styles_and_live_mutation_sync() -> None:
    # Unit coverage of collection helper branches
    assert _is_line_collection(object()) is False
    assert _capstyle_to_serde("projecting") is not None
    assert _capstyle_to_serde("round") is not None
    assert _linestyle_to_serde("--") is not None
    assert _linestyle_to_serde((0.0, [4.0, 2.0])) is not None
    assert _resolve_segment_linestyle("--") is not None
    assert _resolve_segment_linestyle((1.0, (3.0, 1.5))) is not None
    assert _resolve_segment_linestyle("none") is not None

    xy_raw = _segment_item_to_raw_xy(False, np.array([[0.0, 1.0], [2.0, 3.0]]))
    assert xy_raw is not None and len(xy_raw[0]) == 2
    assert _segment_item_to_raw_xy(False, np.array([[0.0, 1.0]])) == ([], [])

    # Fake collection variants to cover all _resolve_collection_colors branches
    class _EmptyColl:
        def get_colors(self):
            return []

    assert _resolve_collection_colors(_EmptyColl(), 2) == [
        ("none", 0.0),
        ("none", 0.0),
    ]

    class _ArrayRgbColl:
        def get_alpha(self):
            return 0.5

        def get_colors(self):
            return np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 1.0]])

    cols_rgb = _resolve_collection_colors(_ArrayRgbColl(), 3)
    assert len(cols_rgb) == 3 and cols_rgb[0][1] == pytest.approx(0.5)

    class _TupleListColl:
        def get_alpha(self):
            return 0.5

        def get_edgecolors(self):
            return [(0.0, 1.0, 0.0, 0.8), "#2563eb", "none"]

    cols_tl = _resolve_collection_colors(_TupleListColl(), 3)
    assert cols_tl[2] == ("none", 0.0) and cols_tl[1][0] == "#2563eb"

    class _SingleRgba1DColl:
        def get_color(self):
            return np.array([0.2, 0.4, 0.6, 1.0])

    assert len(_resolve_collection_colors(_SingleRgba1DColl(), 2)) == 2

    class _NoApiColl:
        def get_alpha(self):
            return 0.7

    assert len(_resolve_collection_colors(_NoApiColl(), 2)) == 2

    class _ScalarMapColl:
        def get_alpha(self):
            return 0.6

        def get_array(self):
            return np.array([0.0, 0.5, 1.0])

        def to_rgba(self, arr, alpha=None):
            a = 1.0 if alpha is None else alpha
            return np.array(
                [[1.0, 0.0, 0.0, a], [0.0, 1.0, 0.0, a], [0.0, 0.0, 1.0, a]]
            )

    cols_sm = _resolve_collection_colors(_ScalarMapColl(), 3)
    assert len(cols_sm) == 3 and cols_sm[0][0] == "#ff0000"

    # Real Matplotlib LineCollection with ScalarMappable + live mutation sync on Plotato Axes
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    segs = [
        np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]]),
        np.array([[0.0, 1.5], [1.0, 2.2], [2.0, 1.8]]),
        np.array([[0.0, 2.5], [1.0, 3.0], [2.0, 2.8]]),
    ]
    lc = mcoll.LineCollection(
        segs,
        cmap="viridis",
        linewidths=[1.0, 2.0, 3.0],
        linestyles=["-", "--", ":"],
        capstyle="projecting",
    )
    lc.set_array(np.array([0.1, 0.5, 0.9]))
    lc.set_clim(0.0, 1.0)
    ax.add_collection(lc)
    assert len(_resolve_collection_linewidths(lc, 3)) == 3
    assert len(_resolve_collection_linestyles(lc, 3)) == 3
    svg_a = fig.to_svg()
    assert "<path" in svg_a or "<polyline" in svg_a

    # Mutate segments, colors, linewidths, alpha, and visibility and re-render to trigger live sync
    lc.set_segments([s + np.array([0.5, 0.2]) for s in segs])
    lc.set_array(None)
    lc.set_colors(["#dc2626", "#2563eb", "#16a34a"])
    lc.set_linewidths([2.5, 2.5, 2.5])
    lc.set_alpha(0.75)
    svg_b = fig.to_svg()
    assert "#dc2626" in svg_b and "#2563eb" in svg_b

    lc.set_visible(False)
    svg_c = fig.to_svg()
    assert "#dc2626" not in svg_c
