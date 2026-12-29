"""Wave 2 behavioral coverage for extra_helpers, legends build/size/geo, ribbon, and area."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._extra_helpers import (
    _gaussian_kde,
    _is_color_sequence,
    _normalize_groups,
    _normalize_positions,
    _pick_colors,
    _step_vertices,
)
from plotato._legends_build import _build_legend_entries, _handle_to_entry_dict
from plotato._legends_size_geo import geolegend, sizelegend
from plotato._plot_types_area import area, areax
from plotato._plot_types_ribbon import _extract_long_form_rows
from plotato.legends import LegendEntry
from plotato.patches import Patch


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


def test_extra_helpers_colors_groups_kde_step_and_positions() -> None:
    # _pick_colors
    assert _pick_colors(0) == []
    assert _pick_colors(3, colors="#2563eb") == ["#2563eb"] * 3
    rgb_arr = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert _pick_colors(3, colors=rgb_arr) == ["#ff0000", "#0000ff", "#ff0000"]
    assert _pick_colors(2, colors=(0.0, 1.0, 0.0)) == ["#00ff00", "#00ff00"]
    assert len(_pick_colors(3, cmap="viridis")) == 3
    assert len(_pick_colors(2)) == 2

    # _is_color_sequence
    assert _is_color_sequence(None) is False
    assert _is_color_sequence("#fff") is False
    assert _is_color_sequence([]) is False
    assert _is_color_sequence((0.1, 0.2, 0.3)) is False
    assert _is_color_sequence(["#2563eb", "#dc2626"]) is True

    # _normalize_groups: DataFrame, Mapping, 2D array, list of lists, 1D array
    df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]})
    g_df, l_df = _normalize_groups(df)
    assert l_df == ["A", "B"] and len(g_df) == 2
    g_map, l_map = _normalize_groups({"X": [1.0, 2.0], "Y": [3.0, 4.0]})
    assert l_map == ["X", "Y"] and len(g_map) == 2
    g_2d, l_2d = _normalize_groups(np.ones((4, 3)))
    assert l_2d is None and len(g_2d) == 3
    g_seq, _ = _normalize_groups([[1.0, 2.0], [3.0, 4.0, 5.0]])
    assert len(g_seq) == 2
    g_1d, _ = _normalize_groups([1.0, 2.0, 3.0])
    assert len(g_1d) == 1

    # _gaussian_kde: empty, single-point, weighted, scott, silverman, numeric, errors
    grid = np.linspace(-3.0, 3.0, 30)
    assert np.all(_gaussian_kde(np.array([np.nan]), grid) == 0.0)
    single = _gaussian_kde(np.array([0.0]), grid, bandwidth=0.5)
    assert float(np.max(single)) > 0.7
    vals = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    w = np.array([1.0, 2.0, 3.0, 2.0, 1.0, 1.0])
    d_scott = _gaussian_kde(vals, grid, bandwidth="scott", weights=w)
    d_silv = _gaussian_kde(vals, grid, bandwidth="silverman", weights=np.zeros_like(w))
    d_num = _gaussian_kde(vals, grid, bandwidth=0.4)
    assert (
        float(np.max(d_scott)) > 0.0
        and float(np.max(d_silv)) > 0.0
        and float(np.max(d_num)) > 0.0
    )
    # Zero-variance values fallback (grid includes 1.0 so narrow peak is sampled)
    d_const = _gaussian_kde(np.array([1.0, 1.0, 1.0]), np.linspace(0.0, 2.0, 21))
    assert float(np.max(d_const)) > 0.0
    with pytest.raises(ValueError, match="weights length"):
        _gaussian_kde(vals, grid, weights=np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="Unknown bw_method"):
        _gaussian_kde(vals, grid, bandwidth="invalid")
    with pytest.raises(ValueError, match="must be positive"):
        _gaussian_kde(vals, grid, bandwidth=-0.5)

    # _step_vertices and _normalize_positions
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([1.0, 3.0, 2.0])
    for where in ("pre", "mid", "post"):
        sx, sy = _step_vertices(xs, ys, where)
        assert sx.size == sy.size and sx.size >= 5
    pts = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    norm_pts = _normalize_positions(pts, target_radius=1.0)
    assert norm_pts.shape == (3, 2) and float(np.max(np.abs(norm_pts))) <= 1.01
    assert _normalize_positions(np.empty((0, 2))).shape == (0, 2)


def test_legends_build_sizelegend_and_geolegend() -> None:
    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    ax0, ax1 = axs[0], axs[1]
    ax0.plot([0.0, 1.0], [0.0, 1.0], color="#2563eb", label="Series A")
    ax1.scatter(
        [0.0, 1.0, 2.0], [1.0, 2.0, 1.5], s=[20.0, 60.0, 120.0], color="#dc2626"
    )

    # _handle_to_entry_dict & _build_legend_entries with Patch, LegendEntry, dict, and tuples
    p_handle = Patch(
        facecolor="#16a34a", edgecolor="#065f46", hatch="//", label="Forest"
    )
    d_patch = _handle_to_entry_dict(p_handle)
    assert d_patch is not None and d_patch["label"] == "Forest"
    d_tup = _handle_to_entry_dict((p_handle, None, [p_handle]))
    assert d_tup is not None and d_tup["label"] == "Forest"
    le = LegendEntry(label="Custom", color="#7c3aed", kind="line", linestyle="--")
    entries = _build_legend_entries([p_handle, le], ["Forest", "Custom"])
    assert len(entries) == 2

    # sizelegend: explicit values, vmin/vmax, smin/smax, scale, area=False, errors
    sizelegend(
        ax0,
        values=[10.0, 50.0, 100.0],
        smin=16.0,
        smax=144.0,
        labels=["Small", "Med", "Large"],
        color="#2563eb",
        scale=1.1,
        loc="ul",
        title="Magnitude",
    )
    sizelegend(ax0, vmin=0.0, vmax=10.0, n=3, area=False, loc="lr")
    sizelegend(ax1, smin=20.0, smax=100.0, n=3, loc="ur")
    with pytest.raises(ValueError, match="requires"):
        sizelegend(ax0)
    with pytest.raises(ValueError, match="finite"):
        sizelegend(ax0, sizes=[-5.0, 10.0])
    with pytest.raises(ValueError, match="labels length"):
        sizelegend(ax0, sizes=[10.0, 20.0], labels=["Only one"])

    # geolegend: mapping (dict-spec, geometry-spec, color), structured list, label list + hatches
    geolegend(
        ax1,
        {
            "Ocean": "#bae6fd",
            "Forest": {"color": "#16a34a", "hatch": "//"},
            "Region": "polygon",
        },
        hatches=["/", "\\"],
        loc="ll",
        title="Land Cover",
    )
    geolegend(
        fig,
        [
            ("Zone A", "polygon"),
            LegendEntry(label="Zone B", color="#f59e0b", kind="patch"),
        ],
        colors=["#2563eb", "#f59e0b"],
        loc="b",
    )
    geolegend(
        ax0,
        ["polygon", "box"],
        labels=["Poly", "Box"],
        colors=["#9333ea", "#0ea5e9"],
        loc="ur",
    )

    svg = fig.to_svg()
    for token in ("Magnitude", "Small", "Land Cover", "Ocean", "Zone A"):
        assert token in svg


def test_plot_types_ribbon_long_form_alluvial_and_area_areax() -> None:
    # Long-form ribbon via dict of columns (no id_col -> stacked stream) & list of dicts (alluvial with id_col)
    fig, axs = plt.subplots(ncols=3, figsize=(9.5, 3.2))
    col_dict = {
        "period": ["2020", "2020", "2021", "2021", "2022", "2022"],
        "topic": ["AI", "Bio", "AI", "Bio", "AI", "Bio"],
        "value": [10.0, 20.0, 25.0, 15.0, 35.0, 18.0],
    }
    from plotato._plot_types_ribbon import _ribbon_long_form

    _ribbon_long_form(
        axs[0],
        col_dict,
        id_col=None,
        period_col="period",
        topic_col="topic",
        value_col="value",
        period_order=None,
        topic_order=None,
        group_map={"AI": "Tech", "Bio": "Life"},
        group_colors={"Tech": "#2563eb", "Life": "#16a34a"},
        flow_curvature=0.4,
        colors=None,
        alpha=0.85,
        gap=0.05,
        smooth_steps=16,
        show_labels=True,
        edgecolor="#ffffff",
        edgewidth=0.5,
    )

    records = [
        {"entity": "E1", "period": "T1", "topic": "Alpha", "value": 5.0},
        {"entity": "E1", "period": "T2", "topic": "Beta", "value": 5.0},
        {"entity": "E2", "period": "T1", "topic": "Beta", "value": 8.0},
        {"entity": "E2", "period": "T2", "topic": "Alpha", "value": 8.0},
        {"entity": "E3", "period": "T1", "topic": "Alpha", "value": 4.0},
        {"entity": "E3", "period": "T2", "topic": "Alpha", "value": 4.0},
    ]
    _ribbon_long_form(
        axs[1],
        records,
        id_col="entity",
        period_col="period",
        topic_col="topic",
        value_col="value",
        period_order=["T1", "T2"],
        topic_order=None,
        group_map=None,
        group_colors=None,
        flow_curvature=0.45,
        colors=None,
        alpha=0.8,
        gap=0.06,
        smooth_steps=16,
        show_labels=True,
        edgecolor="#ffffff",
        edgewidth=0.5,
    )
    with pytest.raises(TypeError, match="Long-form"):
        _extract_long_form_rows(12345, None, "p", "t", None)

    # area & areax: stacked, negpos, DataFrame, explicit y2
    x = np.linspace(0.0, 5.0, 20)
    y_osc = np.sin(x)
    area(axs[2], x, y_osc, negpos=True, negcolor="#dc2626", poscolor="#16a34a")

    fig_a, axs_a = plt.subplots(ncols=2, figsize=(6.5, 3.0))
    df_stack = pd.DataFrame(
        {"G1": [1.0, 2.0, 1.5, 2.5], "G2": [0.5, 1.0, 1.2, 0.8]},
        index=[0.0, 1.0, 2.0, 3.0],
    )
    area(
        axs_a[0],
        df_stack.index.to_numpy(),
        df_stack.to_numpy(),
        stack=True,
        labels=["G1", "G2"],
    )
    areax(
        axs_a[1],
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([-1.0, 2.0, -0.5, 1.5]),
        negpos=True,
    )

    svg1 = fig.to_svg()
    svg2 = fig_a.to_svg()
    assert "Alpha" in svg1 and "#dc2626" in svg1 and "#16a34a" in svg1
    assert "<path" in svg2
