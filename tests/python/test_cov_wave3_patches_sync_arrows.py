"""Wave 3 behavioral tests for patch/arrow synchronization and path-arrow geometry."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import matplotlib.patches as mpatches
import matplotlib.path as mpath
import pytest

import plotato as plt
from plotato._patches_path_arrow import (
    _apply_path_arrow_to_spec,
    _compute_path_data_bounds,
    _draw_path_fancy_arrow,
    _extract_path_arrow_live_state,
    _fallback_path_cartesian_state,
    _ls_to_serde,
    _presync_path_arrow_data_bounds,
)
from plotato._patches_sync import (
    sync_fancy_arrows_in_handle,
    sync_fancy_arrows_in_spec,
    sync_transformed_patches_in_spec,
)
from plotato.patches import FancyArrowPatch, Line2D, Polygon, Rectangle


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


def test_sync_transformed_patches_and_scatter_bounds_isolation() -> None:
    """Transformed patches, closed lines, and scatter markers sync without polluting autolim."""
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.plot([0.0, 10.0], [0.0, 20.0], label="data")

    # Add axes-fraction polygon and line to create transformed patch records
    poly = Polygon(
        [(0.1, 0.1), (0.3, 0.1), (0.2, 0.35)],
        facecolor="#2563eb",
        edgecolor="#1e3a8a",
        transform=ax.transAxes,
    )
    ax.add_patch(poly)
    line = Line2D(
        [0.15, 0.85],
        [0.85, 0.85],
        color="#dc2626",
        linewidth=1.5,
        transform=ax.transAxes,
    )
    ax.add_artist(line)

    # Mark one record as closed_line and add a scatter-backed transformed record
    spec_doc = json.loads(fig._handle.to_json())
    records = getattr(ax, "_transformed_patches", [])
    assert len(records) >= 1
    for rec in records:
        rec["layout_key"] = None
        if rec.get("line_idx") is not None:
            rec["closed_line"] = True

    # Add a scatter series linked as a transformed patch record
    ax.scatter([0.5, 0.6], [0.5, 0.7], color="#16a34a", s=30.0)
    spec_doc = json.loads(fig._handle.to_json())
    s_idx = len(spec_doc["axes"][0]["series"]) - 1
    records.append(
        {
            "owner_handle": fig._handle,
            "scatter_idx": s_idx,
            "raw_pts": [(0.25, 0.25), (0.75, 0.75)],
            "transform": ax.transAxes,
            "layout_key": None,
        }
    )
    # Include defensive skipped records (wrong handle, empty raw_pts, non-finite transform)
    records.append(
        {"owner_handle": object(), "raw_pts": [(0.1, 0.1)], "transform": ax.transAxes}
    )
    records.append(
        {"owner_handle": fig._handle, "raw_pts": [], "transform": ax.transAxes}
    )
    records.append(
        {
            "owner_handle": fig._handle,
            "raw_pts": [(float("nan"), 0.5)],
            "transform": ax.transAxes,
        }
    )

    changed = sync_transformed_patches_in_spec(fig, spec_doc)
    assert changed is True
    # Scatter coordinates must have been transformed into data coordinates ~[2.5, 7.5]
    sc = spec_doc["axes"][0]["series"][s_idx]["Scatter"]
    assert all(math.isfinite(v) for v in sc["x"])
    assert sc["x"][0] < sc["x"][1]
    assert spec_doc["axes"][0]["config"]["xlim"] is not None

    # Repeat sync with same layout_key -> no-op returns False
    assert sync_transformed_patches_in_spec(fig, spec_doc) is False

    # Missing handle or failing layout_json returns False safely
    assert sync_transformed_patches_in_spec(SimpleNamespace(_handle=None), {}) is False
    bad_handle = SimpleNamespace(layout_json=lambda: "{bad-json")
    bad_ax = SimpleNamespace(
        _handle=bad_handle, _id=0, _transformed_patches=[{"owner_handle": bad_handle}]
    )
    bad_fig = SimpleNamespace(_handle=bad_handle, _axes=[bad_ax])
    assert sync_transformed_patches_in_spec(bad_fig, {}) is False


def test_sync_fancy_arrows_in_spec_and_handle_straight_curved_and_path() -> None:
    """sync_fancy_arrows_in_spec and sync_fancy_arrows_in_handle cover straight, curved, and path arrows."""
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot([0.0, 10.0], [0.0, 10.0])

    # 1. Straight bidirectional arrow (<->)
    straight = FancyArrowPatch(
        (1.0, 2.0),
        (8.0, 7.0),
        arrowstyle="<->",
        mutation_scale=14.0,
        color="#2563eb",
    )
    ax.add_patch(straight)

    # 2. Curved hollow-head arrow (arc3)
    curved = FancyArrowPatch(
        (2.0, 8.0),
        (8.0, 3.0),
        connectionstyle="arc3,rad=0.25",
        arrowstyle="-|>",
        mutation_scale=16.0,
        edgecolor="#dc2626",
        facecolor="none",
    )
    ax.add_patch(curved)

    # 3. Path-only arrow with Bezier curve
    bez_path = mpath.Path(
        [(1.0, 1.0), (4.0, 9.0), (7.0, 2.0), (9.0, 8.0)],
        [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4],
    )
    path_arrow = mpatches.FancyArrowPatch(
        path=bez_path,
        arrowstyle="<|-|>",
        mutation_scale=15.0,
        edgecolor="#059669",
        facecolor="#a7f3d0",
        linewidth=1.8,
        linestyle="--",
    )
    ax.add_patch(path_arrow)

    # Reset layout_key to force spec sync for all arrow types
    spec_doc = json.loads(fig._handle.to_json())
    for rec in ax._fancy_arrows:
        rec["layout_key"] = None
    assert sync_fancy_arrows_in_spec(fig, spec_doc) is True

    # Mutate path arrow style & visibility -> triggers live resync via spec and handle
    path_arrow.set_linestyle("-.")
    path_arrow.set_arrowstyle("<->")
    path_arrow.set_color("#7c3aed")
    meta_doc = json.loads(fig._handle.spec_meta_json())
    assert sync_fancy_arrows_in_handle(fig, meta_doc) is True

    # Hide then reveal path arrow to exercise _presync_path_arrow_data_bounds
    path_arrow.set_visible(False)
    spec_doc2 = json.loads(fig._handle.to_json())
    assert sync_fancy_arrows_in_spec(fig, spec_doc2) is True

    path_arrow.set_visible(True)
    meta_doc2 = json.loads(fig._handle.spec_meta_json())
    for rec in ax._fancy_arrows:
        rec["layout_key"] = None
    assert sync_fancy_arrows_in_handle(fig, meta_doc2) is True

    # Render SVG and verify concrete geometry exists
    svg = fig.to_svg()
    assert svg.startswith("<svg") and svg.strip().endswith("</svg>")
    assert "<path" in svg or "<polyline" in svg
    assert "#7c3aed" in svg.lower() or "#2563eb" in svg.lower()

    # Defensive early-return paths
    assert sync_fancy_arrows_in_spec(SimpleNamespace(_handle=None), {}) is False
    assert sync_fancy_arrows_in_handle(SimpleNamespace(_handle=None), {}) is False


def test_path_arrow_helpers_edge_cases_and_fallback_state() -> None:
    """Path-arrow helpers handle fallback states, linestyle serde, hollow/unfilled heads, and degenerate paths."""
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    # Degenerate limits fall back cleanly to path bounds and default [0, 1]
    st = _fallback_path_cartesian_state(ax, (2.0, 3.0), (2.0, 3.0))
    assert st["x0"] == 0.0 and st["x1"] == 1.0
    assert st["y0"] == 0.0 and st["y1"] == 1.0
    assert st["width_pt"] >= 36.0 and st["height_pt"] >= 36.0

    # Linestyle serde mapping
    assert _ls_to_serde("--") == "Dashed"
    assert _ls_to_serde(":") == "Dotted"
    assert _ls_to_serde("-.") == "DashDot"
    assert _ls_to_serde("none") == "None"
    assert _ls_to_serde("-") == "Solid"

    # Degenerate path (<2 finite points) returns None bounds
    assert _compute_path_data_bounds([(1.0, 1.0)], None) is None
    assert (
        _compute_path_data_bounds([(float("nan"), 1.0), (2.0, float("inf"))], None)
        is None
    )

    # Live state extraction with fallback vertices and explicit facecolor="none"
    fap = FancyArrowPatch(
        (0.0, 0.0), (1.0, 1.0), arrowstyle="fancy", facecolor="none", edgecolor="none"
    )
    live = _extract_path_arrow_live_state(
        ax, fap, fallback_verts=[(0.0, 0.0), (2.0, 3.0)]
    )
    assert live is not None
    assert live["col"] == "#000000"
    assert live["head_fc"] == "none"
    assert live["data_bounds"] == ([0.0, 2.0], [0.0, 3.0])

    # Missing path and no fallback returns None
    assert _extract_path_arrow_live_state(ax, SimpleNamespace()) is None

    # _apply_path_arrow_to_spec switches between filled polygon heads, open line heads, and cleared invisible heads
    ax_spec: dict = {
        "series": [{"Line": {"x": [0.0, 1.0], "y": [0.0, 1.0]}}],
        "patches": [],
    }
    rec = {
        "shaft_series_idx": 0,
        "head_b_patch_idx": None,
        "head_b_series_idx": None,
        "head_a_patch_idx": None,
        "head_a_series_idx": None,
    }
    geom = {
        "shaft_data": [(0.0, 0.0), (1.0, 1.0)],
        "head_b_data": [(1.0, 1.0), (0.8, 0.9), (0.9, 0.8)],
        "head_a_data": [(0.0, 0.0), (0.2, 0.1), (0.1, 0.2)],
    }
    live_filled = dict(
        live, visible=True, filled=True, head_a=True, head_b=True, ls=":"
    )
    assert _apply_path_arrow_to_spec(ax_spec, rec, live_filled, geom) is True
    assert rec["head_b_patch_idx"] == 0 and rec["head_a_patch_idx"] == 1
    assert len(ax_spec["patches"]) == 2

    # Switch to unfilled line arrowheads -> clears old polygon points and adds line series
    live_open = dict(live_filled, filled=False)
    assert _apply_path_arrow_to_spec(ax_spec, rec, live_open, geom) is True
    assert rec["head_b_series_idx"] is not None and rec["head_a_series_idx"] is not None
    assert ax_spec["patches"][0]["Polygon"]["points"] == []

    # Switch back to filled -> clears line head x/y and refills polygon
    assert _apply_path_arrow_to_spec(ax_spec, rec, live_filled, geom) is True
    assert ax_spec["series"][rec["head_b_series_idx"]]["Line"]["x"] == []
    assert len(ax_spec["patches"][0]["Polygon"]["points"]) == 3

    # Invisible arrow clears both polygon and line heads
    live_hidden = dict(live_filled, visible=False)
    assert _apply_path_arrow_to_spec(ax_spec, rec, live_hidden, None) is True
    assert ax_spec["series"][0]["Line"]["x"] == []
    assert ax_spec["patches"][0]["Polygon"]["points"] == []

    # _draw_path_fancy_arrow with single degenerate point exits cleanly without crash
    _draw_path_fancy_arrow(ax, fap, {}, [(1.0, 1.0)], None)

    # _presync_path_arrow_data_bounds with empty / detached records returns False
    assert _presync_path_arrow_data_bounds(fig, [ax], fig._handle) is False
    rect = Rectangle((0.0, 0.0), 1.0, 1.0)
    assert rect.get_width() == 1.0
