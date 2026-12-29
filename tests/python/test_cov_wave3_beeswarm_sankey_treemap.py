"""Wave 3 behavioral tests for beeswarm, sankey, treemap, eventplot/quiverkey/axline, and ridgeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._extra_flow_sankey import sankey
from plotato._extra_flow_treemap import _squarify, treemap
from plotato._extra_primitives_eventplot import (
    axline,
    broken_barh,
    eventplot,
    quiverkey,
)
from plotato._extra_stats_beeswarm import _normalize_feature_groups, beeswarm
from plotato._extra_stats_ridgeline import ridgeline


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


def test_beeswarm_shap_levels_feature_groups_and_validation() -> None:
    """beeswarm handles DataFrame/dict/2D feature_values, 2D/1D levels, max_display, zero_line, and errors."""
    df_fv = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert len(_normalize_feature_groups(df_fv, 2)) == 2
    assert len(_normalize_feature_groups({"a": [1.0, 2.0], "b": [3.0, 4.0]}, 2)) == 2
    assert len(_normalize_feature_groups([[1.0, 2.0], [3.0, 4.0]], 2)) == 2
    assert (
        len(_normalize_feature_groups(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), 2))
        == 2
    )
    assert len(_normalize_feature_groups(np.array([1.0, 2.0]), 1)) == 1
    with pytest.raises(ValueError, match="feature_values"):
        _normalize_feature_groups(np.array([1.0, 2.0]), 3)

    rng = np.random.default_rng(11)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5))

    # SHAP mode with 2D array, max_display, zero_line, colorbar, and feature_values
    shap_vals = rng.normal(0.0, 1.5, size=(20, 4))
    feat_vals = rng.uniform(0.0, 10.0, size=(20, 4))
    m = beeswarm(
        axs[0],
        shap_vals,
        feature_values=feat_vals,
        max_display=3,
        zero_line=True,
        colorbar="r",
        colorbar_kw={"title": "Feature"},
    )
    assert m is not None

    # 1D vector split by per-sample levels + 2D non-uniform levels + empty/all-NaN no-ops
    y1 = rng.normal(size=18)
    lvls1 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    beeswarm(axs[1], y1, levels=lvls1, vertical=True)
    assert beeswarm(axs[1], []) is axs[1]
    assert beeswarm(axs[1], [np.nan, np.nan]) is axs[1]

    # 2D non-uniform levels array
    fig2, ax2 = plt.subplots()
    d2 = rng.normal(size=(6, 2))
    l2 = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]])
    beeswarm(ax2, d2, levels=l2, cmap="viridis")

    # Validation errors
    with pytest.raises(ValueError):
        beeswarm(ax2, shap_vals, positions=[0.0, 1.0])
    with pytest.raises(ValueError):
        beeswarm(ax2, y1, levels=[0, 1])

    svg = fig.to_svg()
    assert "Feature" in svg and "<circle" in svg


def test_sankey_and_treemap_advanced_options_and_validation() -> None:
    """sankey and treemap cover layers/node_order/group_cycle/labels/cmap and error validation."""
    fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(7.5, 3.6))

    flows = [
        {
            "source": "Coal",
            "target": "Grid",
            "value": 40.0,
            "group": "fossil",
            "label": "40 MW",
        },
        {"source": "Solar", "target": "Grid", "value": 25.0, "group": "clean"},
        {"source": "Grid", "target": "Homes", "value": 65.0, "group": "dist"},
        {"source": "Solar", "target": "Homes", "value": 0.0},  # zero skipped
    ]
    nodes = [
        {"id": "Coal", "label": "Coal Plant", "color": "#475569"},
        {"id": "Solar", "label": "Solar PV", "color": "#f59e0b"},
        {"id": "Grid", "label": "Power Grid", "color": "#2563eb"},
        {"id": "Homes", "label": "Homes", "color": "#16a34a"},
    ]
    res_s = sankey(
        ax_s,
        flows,
        nodes=nodes,
        layers={"Coal": 0, "Solar": 0, "Grid": 1, "Homes": 2},
        layer_order=[0, 1, 2],
        node_order={0: ["Solar", "Coal"]},
        group_cycle=["#64748b", "#eab308", "#3b82f6"],
        node_labels={"Grid": "Main Grid"},
        node_label_outside=True,
        show_values=True,
        value_format=lambda v: f"{v:.0f}u",
    )
    assert res_s is not None

    # Exercise list node_order and validation errors
    fig_s2, ax_s2 = plt.subplots()
    sankey(
        ax_s2,
        [("A", "B", 10.0), ("B", "C", 10.0)],
        node_order=["A", "B", "C"],
        node_label_outside=False,
    )
    with pytest.raises(ValueError, match="Flows are required"):
        sankey(ax_s2, None)
    with pytest.raises(ValueError, match="non-zero"):
        sankey(ax_s2, [("A", "B", 0.0)])
    with pytest.raises(ValueError, match="layer_order"):
        sankey(ax_s2, [("A", "B", 5.0)], layer_order=[0])
    with pytest.raises(ValueError, match="Missing layer"):
        sankey(ax_s2, [("A", "B", 5.0)], layers={"A": 0})
    with pytest.raises(ValueError, match="node_order"):
        sankey(ax_s2, [("A", "B", 5.0)], node_order=["A"])
    with pytest.raises(ValueError):
        sankey(ax_s2, [("A", "B", 5.0)], style="nonexistent_style")

    # Exercise _SankeyNodePatch, _SankeyLabelProxy, and _SankeyPatchProxy getters
    if hasattr(res_s, "patches") and res_s.patches:
        p0 = res_s.patches[0]
        if hasattr(p0, "get_width"):
            assert p0.get_width() > 0.0 and p0.get_height() > 0.0
            assert len(p0.get_facecolor()) == 4 and len(p0.get_edgecolor()) == 4
    if hasattr(res_s, "texts") and res_s.texts:
        assert len(res_s.texts[0].get_position()) == 2

    # treemap with cmap color mapping + _squarify empty
    assert _squarify([], 0.0, 0.0, 0.0, 0.0) == []
    res_t = treemap(
        ax_t, [50.0, 30.0, 20.0], labels=["Alpha", "Beta", "Gamma"], cmap="viridis"
    )
    assert res_t is ax_t and ax_t._last_mappable is not None

    with pytest.raises(ValueError):
        treemap(ax_t, {"Empty": {}})

    svg = fig.to_svg()
    assert "Main Grid" in svg and "Alpha" in svg


def test_eventplot_quiverkey_broken_barh_axline_and_ridgeline() -> None:
    """quiverkey, broken_barh, eventplot, axline, and ridgeline cover all layout and validation branches."""
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.5))

    # quiverkey with data coords, scale, and W/N/S label positions + bad coordinates error
    axs[0].plot([0.0, 10.0], [0.0, 10.0])
    quiverkey(
        axs[0], 5.0, 8.0, 2.0, "West", coordinates="data", scale=10.0, labelpos="W"
    )
    quiverkey(axs[0], 0.5, 0.5, 2.0, "North", coordinates="axes", labelpos="N")
    quiverkey(axs[0], 0.5, 0.2, 2.0, "South", coordinates="axes", labelpos="S")
    with pytest.raises(ValueError):
        quiverkey(axs[0], 0.5, 0.5, 1.0, "Bad", coordinates="invalid_coord")

    # broken_barh: empty no-op, str color, color list, zero-width skip, label
    assert broken_barh(axs[1], [], (0.0, 1.0)) is axs[1]
    broken_barh(
        axs[1],
        [(0.0, 2.0), (3.0, 0.0), (4.0, 3.0)],
        (1.0, 0.8),
        facecolors="#2563eb",
        label="Span A",
    )
    broken_barh(
        axs[1], [(1.0, 2.0), (5.0, 1.5)], (2.5, 0.8), facecolors=["#dc2626", "#16a34a"]
    )

    # eventplot: empty no-op, sequence labels, color cycle
    assert eventplot(axs[1], []) is axs[1]
    eventplot(
        axs[1],
        [[0.5, 1.5, 2.5], [1.0, 3.0]],
        colors=["#7c3aed", "#0284c7"],
        label=["Ch1", "Ch2"],
    )

    # axline: vertical (inf slope), horizontal (0 slope), two-point, and validation errors
    axs[2].plot([0.0, 10.0], [0.0, 10.0])
    axline(axs[2], (3.0, 2.0), slope=float("inf"), color="#dc2626")
    axline(axs[2], (3.0, 2.0), slope=0.0, color="#2563eb")
    axline(axs[2], (1.0, 1.0), xy2=(8.0, 5.0), color="#16a34a")
    with pytest.raises(ValueError, match="not both"):
        axline(axs[2], (0.0, 0.0), xy2=(1.0, 1.0), slope=1.0)
    with pytest.raises(ValueError, match="requires"):
        axline(axs[2], (0.0, 0.0))
    with pytest.raises(ValueError, match="distinct"):
        axline(axs[2], (2.0, 2.0), xy2=(2.0, 2.0))

    # ridgeline: explicit positions & height list, horizontal hist, weighted KDE, cmap+colorbar, errors
    rng = np.random.default_rng(21)
    g1 = rng.normal(0.0, 1.0, 40)
    g2 = rng.normal(2.0, 0.8, 40)
    ridgeline(
        axs[3],
        [g1, g2],
        positions=[0.0, 2.0],
        height=[1.2, 1.2],
        color="#2563eb",
        kde_kw={"weights": np.ones((40, 2))},
        cmap="viridis",
        colorbar=True,
    )
    fig_rh, ax_rh = plt.subplots()
    ridgeline(
        ax_rh,
        [g1, g2],
        hist=True,
        bins=np.linspace(-3, 5, 10),
        horizontal=True,
        histtype="stepfilled",
    )
    ridgeline(ax_rh, [g1, g2], hist=True, horizontal=True, histtype="bar")

    with pytest.raises(ValueError):
        ridgeline(ax_rh, [g1, g2], labels=["OnlyOne"])
    with pytest.raises(ValueError):
        ridgeline(ax_rh, [])
    with pytest.raises(ValueError):
        ridgeline(ax_rh, [g1, g2], positions=[0.0])
    with pytest.raises(ValueError):
        ridgeline(ax_rh, [g1, g2], positions=[0.0, 1.0], height=[1.0])

    svg = fig.to_svg()
    assert "West" in svg and "North" in svg and fig_rh.to_svg().startswith("<svg")
