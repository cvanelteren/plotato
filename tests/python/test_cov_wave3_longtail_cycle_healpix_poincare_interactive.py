"""Wave 3 long-tail behavioral tests for cycles, healpix/geo_mesh, axes props, poincare coercion, interactive, serde, and facet style."""

from __future__ import annotations

import json
import types

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._colors_cycle import Cycle, _extract_cycler_colors, get_colors
from plotato._figure_export_serde import _roundtrip_spec_doc
from plotato._figure_interactive import (
    _normalize_keyframe_stop,
    _normalize_scale_spec,
    _resolve_axes_id,
)
from plotato.sci_proj._poincare_coerce import (
    _coerce_color_sequence,
    _coerce_edges,
    _coerce_horocycles,
    _coerce_labels,
    _coerce_points_2d,
    _extract_named_columns,
    _has_column,
    _iter_1d_items,
)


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


def test_colors_cycle_sampling_and_cycler_extraction() -> None:
    """Verify Cycle slicing, reversing, kw_colors, cycler extraction, and get_colors."""
    c_slice = Cycle("Set1", samples=3)
    assert len(c_slice) == 3

    c_combo = Cycle("Set1", "viridis", samples=(2, 3), reverse=(True, False))
    assert len(c_combo) == 5

    c_kw = Cycle(color=["#112233", "#445566"])
    assert len(c_kw) == 2

    # _extract_cycler_colors fallback when by_key() fails and iterable yields dicts
    class FallbackCycler:
        def by_key(self) -> dict[str, list[str]]:
            raise TypeError("force iterable fallback")

        def __iter__(self):
            return iter([{"color": "#cc0000"}, {"c": "#00aa44"}])

    cols = _extract_cycler_colors(FallbackCycler())
    assert cols == ["#cc0000", "#00aa44"]
    assert _extract_cycler_colors(123) is None

    gc = get_colors("Set1", samples=4)
    assert len(gc) == 4


def test_healpix_geo_mesh_and_axes_core_props() -> None:
    """Verify healpix/geo_mesh validation, nodata masking, and Axes core properties/compat methods."""
    fig, ax = plt.subplots(proj="moll")
    vals = np.arange(12, dtype=np.float64)
    with pytest.raises(ValueError, match="'ring' or 'nested'"):
        ax.healpix(vals, ordering="bad")
    ax.healpix(vals, ordering="ring", nodata=0.0, edgecolor="none")

    with pytest.raises(ValueError, match="requires `values`"):
        ax.geo_mesh(cell_vertices=np.zeros((2, 3, 2)), values=None)
    with pytest.raises(ValueError, match="cell_vertices=\\(lons, lats\\)"):
        ax.geo_mesh(
            cell_vertices=np.zeros((2, 3, 2)), triangles=[[0, 1, 2]], values=[1.0]
        )
    with pytest.raises(ValueError, match="3D cell_vertices must have shape"):
        ax.geo_mesh(cell_vertices=np.zeros((2, 3, 3)), values=[1.0, 2.0])
    with pytest.raises(ValueError, match="Each cell ring must have shape"):
        ax.geo_mesh(cell_vertices=[np.zeros((3, 1))], values=[1.0])

    # geo_mesh valid polygon ring with nodata & edgecolor="none"
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    ax.geo_mesh(cell_vertices=[ring], values=[5.0], nodata=-999.0, edgecolor="none")

    # Axes core props: set(), compat no-ops, findobj, get_texts, external
    fig2, ax2 = plt.subplots()
    ax2.plot([0, 1], [1, 2], label="LabeledLine")
    ax2.set(fc="#fafafa", axisbelow=False, frame_on=True)
    assert ax2.autoscale_view() is None
    assert ax2.relim() is None
    assert ax2.set_autoscale_on(True) is None
    assert ax2.get_autoscale_on() is True
    texts = ax2.get_texts()
    assert any(t.get_text() == "LabeledLine" for t in texts)
    found = ax2.findobj(match=lambda _o: False)
    assert isinstance(found, list)
    ext = ax2.external()
    assert ext is not None
    assert ax2.get_external() is False


def test_poincare_coerce_dataframe_array_and_edge_variants() -> None:
    """Verify _poincare_coerce helpers across DataFrame, ndarray, empty, and error shapes."""
    df = pd.DataFrame({"u": [0.1, 0.2], "v": [0.3, 0.4], "lbl": ["p1", "p2"]})
    assert _has_column(df, "u") is True
    assert _has_column(types.SimpleNamespace(column_names=["x"]), "x") is True
    assert list(_iter_1d_items(np.array([1, 2]), type_err="bad")) == [1, 2]
    assert list(_iter_1d_items(pd.Series([3, 4]), type_err="bad")) == [3, 4]

    assert _extract_named_columns(pd.DataFrame(), (("x", "y"),)) == []
    cols = _extract_named_columns(
        pd.DataFrame({"a": [1], "b": [2]}), (("x", "y"),), allow_positional_n=2
    )
    assert cols is not None and len(cols) == 2

    c_seq = _coerce_color_sequence(np.array(["#ff0000", "#00ff00"]), count=2)
    assert c_seq == ["#ff0000", "#00ff00"]

    assert _coerce_horocycles(pd.DataFrame()) == []
    assert _coerce_horocycles(np.empty((0, 2))) == []
    assert _coerce_points_2d(pd.DataFrame()).shape == (0, 2)
    assert _coerce_points_2d(pd.DataFrame({"x": [], "y": []})).shape == (0, 2)

    assert _coerce_edges(pd.DataFrame()).shape == (0, 4)
    assert _coerce_edges(
        pd.DataFrame({"x0": [], "y0": [], "x1": [], "y1": []})
    ).shape == (0, 4)
    assert _coerce_edges({"u": np.empty((0, 2)), "v": np.empty((0, 2))}).shape == (0, 4)
    assert _coerce_edges(np.empty((0, 4))).shape == (0, 4)

    e_mixed = _coerce_edges([np.array([0.0, 0.1, 0.2, 0.3]), [0.1, 0.2, 0.3, 0.4]])
    assert e_mixed.shape == (2, 4)
    with pytest.raises(ValueError, match="2 coordinates each"):
        _coerce_edges([([0.1], [0.2, 0.3])])
    with pytest.raises(ValueError, match="2 coordinates each"):
        _coerce_edges([(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2]))])

    assert _coerce_labels("lbl", source=df) == ["p1", "p2"]
    assert _coerce_labels("missing_col", source=df) == ["missing_col"]


def test_figure_interactive_helpers_controls_and_serde_roundtrip() -> None:
    """Verify interactive control validation, bindings, keyframes, and _roundtrip_spec_doc sanitization."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [1, 2, 3], label="S")
    ax.twinx().plot([0, 1, 2], [3, 2, 1])

    assert _resolve_axes_id(0) == 0
    assert _resolve_axes_id(types.SimpleNamespace(_axes_id=2)) == 2
    with pytest.raises(TypeError, match="not bool"):
        _resolve_axes_id(True)
    with pytest.raises(TypeError, match="Expected Axes or int"):
        _resolve_axes_id("bad")

    assert _normalize_scale_spec({"kind": "log"}) == {"kind": "log"}
    with pytest.raises(TypeError, match="str or dict"):
        _normalize_scale_spec(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported scale"):
        _normalize_scale_spec("bogus_scale")

    stop = _normalize_keyframe_stop(
        {
            "t": 0.5,
            "label": "Mid",
            "title": "Frame",
            "patch": [{"op": "replace", "path": "/dpi", "value": 96}],
        },
        0,
    )
    assert stop["label"] == "Mid" and len(stop["patch"]) == 1

    with pytest.raises(ValueError, match="bind_scale must be"):
        fig.add_toggle("t1", bind_scale=(ax, "x"))  # type: ignore[arg-type]
    fig.add_toggle("t_ok", on_change=lambda _v: None)
    fig.add_slider("sl1", 0.0, 1.0, value=0.0)
    fig.add_keyframes("track1", frames=[{"t": 0.0}, {"t": 1.0}], slider="sl1")
    fig.add_dropdown(
        "dd1",
        options=["a", ("b", "Option B"), {"value": "c", "label": "Option C"}],
        bind_track="track1",
        on_change=lambda _v: None,
    )
    with pytest.raises(TypeError, match="Dropdown options must be"):
        fig.add_dropdown("dd_bad", options=[123])  # type: ignore[list-item]

    with pytest.raises(TypeError, match="callback must be callable"):
        fig.on_control_change("sl1", 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callback must be callable"):
        fig.on_selection(123)  # type: ignore[arg-type]

    # _roundtrip_spec_doc sanitization across series variants (keeping valid variants for FigureHandle.from_json)
    fig_s, ax_s = plt.subplots()
    ax_s.plot([0.0, 1.0], [1.0, 2.0])
    ax_s.fill_between([0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    ax_s.scatter([0.0, 1.0], [1.0, 2.0])
    ax_s.bar([0.0, 1.0], [1.0, 2.0])
    ax_s.errorbar([0.0, 1.0], [1.0, 2.0], yerr=[0.1, 0.2])
    ax_s.stem([0.0, 1.0], [1.0, 2.0])
    ax_s.hist([0.1, 0.5, 0.9], bins=3)
    ax_s.boxplot([[1.0, 2.0, 3.0]])
    ax_s.imshow(np.arange(4, dtype=np.float64).reshape(2, 2))
    ax_s.pcolormesh(np.arange(4, dtype=np.float64).reshape(2, 2))
    ax_s.contour(np.arange(9, dtype=np.float64).reshape(3, 3))
    ax_s.twinx().plot([0.0, 1.0], [2.0, 1.0])
    sanitized = _roundtrip_spec_doc(json.loads(fig_s.to_json()))
    assert hasattr(sanitized, "to_svg") and "<svg" in sanitized.to_svg()


def test_facet_grid_style_titles_format_and_legend() -> None:
    """Verify FacetGrid set_titles templates, format on full & partial grids, and add_legend variants."""
    df_full = pd.DataFrame(
        {
            "x": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            "y": [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0],
            "r": ["R1", "R1", "R1", "R1", "R2", "R2", "R2", "R2"],
            "c": ["C1", "C1", "C2", "C2", "C1", "C1", "C2", "C2"],
            "h": ["H1", "H2"] * 4,
        }
    )
    g = plt.FacetGrid(df_full, row="r", col="c", hue="h")
    g.map_dataframe(plt.Axes.plot, x="x", y="y", linestyle="--", marker="o")
    g.set_titles(template="{row_name}-{col_name}")
    g.set_titles(row_template="Row {row_name}", col_template="Col {col_name}")
    g.format(xlabel="X ($x$)")
    g.add_legend(loc="r")
    assert "Row R1" in g.fig.to_svg()

    # Single-panel FacetGrid with template and no hue
    g_one = plt.FacetGrid(df_full)
    g_one.map_dataframe(plt.Axes.plot, x="x", y="y")
    g_one.set_titles(template="Single Title")
    g_one.add_legend(loc="r")
    assert "Single Title" in g_one.fig.to_svg()

    # Partial wrapped grid (has _unused_axes) with figure format keys & abc=False
    df_3 = pd.DataFrame(
        {
            "x": [1, 2, 1, 2, 1, 2],
            "y": [1, 2, 2, 3, 3, 4],
            "p": ["A", "A", "B", "B", "C", "C"],
        }
    )
    g_wrap = plt.FacetGrid(df_3, col="p", col_wrap=2)
    g_wrap.map_dataframe(plt.Axes.plot, x="x", y="y")
    g_wrap.format(suptitle="Wrapped Sup", abc=False)
    assert "Wrapped Sup" in g_wrap.fig.to_svg()
