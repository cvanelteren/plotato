"""Wave 3 behavioral tests for LineCollection sync, text style helpers, and artist handles."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.collections as mcoll
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import numpy as np
import pytest

import plotato as plt
from plotato._axes_helpers_artists import _ArtistHandle
from plotato._axes_helpers_text import (
    _build_legend_entries,
    _coerce_font_family,
    _coerce_fontstyle_italic,
    _coerce_handle_color,
    _coerce_mpl_rotation_to_svg_deg,
    _extract_axes_last_series_entry,
    _format_pint_label,
    _format_xarray_label,
    _handle_to_entry_dict,
    _map_font_weight_spec,
    _map_text_align_spec,
    _map_text_valign_spec,
    _normalize_guide_loc,
    _resolve_text_style,
    _rgba_dict_from_color,
    _to_float_array,
)
from plotato._patches_collections import (
    _capstyle_to_serde,
    _coerce_capstyle,
    _extract_line_collection_specs,
    _is_line_collection,
    _linestyle_to_serde,
    _resolve_collection_colors,
    _resolve_collection_linestyles,
    _resolve_collection_linewidths,
    _resolve_segment_linestyle,
    sync_line_collections_in_spec,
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


def test_line_collection_styling_batching_and_live_sync() -> None:
    """LineCollection supports custom dashes, capstyles, uniform batching, and post-hoc shrink/grow sync."""
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    segs = [
        np.array([[0.0, 0.0], [1.0, 1.0], [np.nan, np.nan], [1.5, 0.5], [2.0, 1.2]]),
        np.array([[0.0, 1.5], [2.0, 2.0]]),
        np.array([[0.2, 0.4], [1.8, 1.6]]),
    ]
    lc = mcoll.LineCollection(
        segs,
        colors=["#ef4444", "#2563eb", "#16a34a"],
        linewidths=[1.5, 2.2, 1.0],
        linestyles=["--", (0.5, (4.0, 2.0)), ":"],
        capstyle="round",
        alpha=0.85,
        label="Segments",
    )
    ax.add_collection(lc)
    svg1 = fig.to_svg()
    assert "#ef4444" in svg1.lower()
    assert "#2563eb" in svg1.lower()

    # Shrink segment count post-hoc -> extra series slots are emptied cleanly
    lc.set_segments([np.array([[0.0, 0.5], [2.0, 0.5]])])
    lc.set_colors(["#7c3aed"])
    assert sync_line_collections_in_spec(fig, phase="data") is True
    svg2 = fig.to_svg()
    assert "#7c3aed" in svg2.lower()

    # Transformed LineCollection syncs in transformed phase and does not crash
    lc_tf = mcoll.LineCollection(
        [np.array([[0.1, 0.2], [0.9, 0.8]])],
        colors=["#ea580c"],
        transform=ax.transAxes,
    )
    ax.add_collection(lc_tf, autolim=False)
    lc_tf.set_segments([np.array([[0.2, 0.3], [0.8, 0.7]])])
    assert sync_line_collections_in_spec(fig, phase="transformed") is True

    # >256 uniform segments trigger batching into a single Line spec
    many_segs = [np.array([[float(i), 0.0], [float(i), 1.0]]) for i in range(265)]
    lc_big = mcoll.LineCollection(many_segs, colors="#0284c7", linewidths=0.8)
    specs, _sig, _tf = _extract_line_collection_specs(ax, lc_big, autolim=True)
    assert len(specs) == 1
    assert len(specs[0]["x"]) > 500


def test_line_collection_helper_edge_cases() -> None:
    """LineCollection helper decoders cover duck-typed collections, empty palettes, and serde variants."""
    assert _is_line_collection(None) is False
    assert _is_line_collection(SimpleNamespace(get_segments=lambda: [])) is True
    assert _coerce_capstyle("projecting") == "projecting"
    assert _coerce_capstyle("invalid") is None
    assert _capstyle_to_serde("round") == "Round"
    assert _capstyle_to_serde("projecting") == "Square"
    assert _capstyle_to_serde("butt") == "Butt"
    assert _capstyle_to_serde("unknown") is None
    assert _linestyle_to_serde("--") == "Dashed"
    assert _linestyle_to_serde(":") == "Dotted"
    assert _linestyle_to_serde("-.") == "DashDot"
    assert _linestyle_to_serde("none") == "None"
    assert _linestyle_to_serde("weird") == "Solid"

    assert _resolve_segment_linestyle(None) == ("-", None, None)
    assert _resolve_segment_linestyle((0, None)) == ("-", None, None)
    assert _resolve_segment_linestyle((1.5, [3.0, 1.5])) == ("--", [3.0, 1.5], 1.5)
    assert _resolve_segment_linestyle(("bad", [2.0])) == ("--", [2.0], None)
    assert _resolve_segment_linestyle((0, [0.0, -1.0])) == ("-", None, None)
    assert _resolve_segment_linestyle(123) == ("-", None, None)

    # Duck-typed scalar-mappable collection with get_array + to_rgba
    duck_sm = SimpleNamespace(
        get_alpha=lambda: 0.7,
        get_array=lambda: np.ma.array([0.0, 1.0]),
        to_rgba=lambda arr, alpha=None: np.array(
            [[1.0, 0.0, 0.0, alpha or 1.0], [0.0, 0.0, 1.0, alpha or 1.0]]
        ),
    )
    cols_sm = _resolve_collection_colors(duck_sm, 3)
    assert cols_sm[0][0] == "#ff0000" and pytest.approx(cols_sm[0][1]) == 0.7
    assert cols_sm[2][0] == "#ff0000"

    # Explicit empty palette yields ("none", 0.0)
    duck_empty = SimpleNamespace(get_colors=lambda: np.empty((0, 4)))
    assert _resolve_collection_colors(duck_empty, 2) == [("none", 0.0), ("none", 0.0)]

    # 2D RGB array + 1D RGBA + list of strings + no color API fallback
    duck_rgb = SimpleNamespace(
        get_colors=lambda: np.array([[0.0, 0.5, 1.0]]), get_alpha=lambda: 0.5
    )
    assert _resolve_collection_colors(duck_rgb, 1)[0][1] == pytest.approx(0.5)
    duck_str = SimpleNamespace(get_color=lambda: "none")
    assert _resolve_collection_colors(duck_str, 1) == [("none", 0.0)]
    assert _resolve_collection_colors(SimpleNamespace(), 1)[0][0] == "#1f77b4"

    # Linewidths and linestyles on duck objects
    assert _resolve_collection_linewidths(SimpleNamespace(), 2) == [1.5, 1.5]
    assert _resolve_collection_linewidths(
        SimpleNamespace(get_linewidth=lambda: [np.nan]), 1
    ) == [1.5]
    assert _resolve_collection_linestyles(SimpleNamespace(), 1) == [("-", None, None)]
    assert (
        _resolve_collection_linestyles(SimpleNamespace(get_linestyle=lambda: "--"), 2)[
            0
        ][0]
        == "--"
    )
    assert _resolve_collection_linestyles(
        SimpleNamespace(get_linestyle=lambda: (0, [2, 1])), 1
    )[0][1] == [2.0, 1.0]

    # Sync with missing handle or detached/empty records returns False
    assert sync_line_collections_in_spec(SimpleNamespace(_handle=None)) is False
    fig, ax = plt.subplots()
    assert sync_line_collections_in_spec(fig) is False
    # Path collection with CURVE3 path
    p_curved = mpath.Path(
        [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)],
        [mpath.Path.MOVETO, mpath.Path.CURVE3, mpath.Path.CURVE3],
    )
    duck_p = SimpleNamespace(get_paths=lambda: [p_curved], get_segments=lambda: [])
    specs_p, _, _ = _extract_line_collection_specs(ax, duck_p, autolim=True)
    assert len(specs_p) == 1 and len(specs_p[0]["x"]) >= 10


def test_axes_helpers_text_style_legend_entries_and_units() -> None:
    """Text style coercion, guide loc normalization, handle extraction, and Pint/array formatting work."""
    assert _coerce_mpl_rotation_to_svg_deg("vertical") == -90.0
    assert _coerce_mpl_rotation_to_svg_deg("horizontal") == 0.0
    assert _coerce_mpl_rotation_to_svg_deg("45") == -45.0
    assert _coerce_mpl_rotation_to_svg_deg(0) == 0.0

    assert _coerce_font_family(["DejaVu Sans", " ", "Arial"]) == "DejaVu Sans, Arial"
    assert _coerce_font_family(None, family="  ") is None
    assert _coerce_font_family(123) == "123"  # type: ignore[arg-type]

    assert _coerce_fontstyle_italic("italic") is True
    assert _coerce_fontstyle_italic("roman") is False
    with pytest.raises(ValueError, match="Unsupported fontstyle"):
        _coerce_fontstyle_italic("curvy")

    # _resolve_text_style with boxstyle params, explicit radius, bad alpha color, and border=False
    st1 = _resolve_text_style(
        rotation=30.0,
        fontstyle="oblique",
        border=False,
        bbox={
            "fc": "#fef08a",
            "ec": "#854d0e",
            "boxstyle": "round,pad=0.4,rounding_size=0.3,noeq,bad=xyz",
            "alpha": 0.6,
            "lw": 1.2,
        },
        fontsize=10.0,
    )
    assert st1["rotation_deg"] == -30.0
    assert st1["italic"] is True
    assert st1["border_width"] == 0.0
    assert st1["bbox_pad"] == pytest.approx(4.0)
    assert st1["bbox_radius_pt"] == pytest.approx(3.0)
    assert st1["bbox_linewidth"] == pytest.approx(1.2)
    assert st1["bbox_facecolor"].startswith("#fef08a")

    st2 = _resolve_text_style(
        border=True,
        bbox={"fc": "not-a-color", "alpha": 0.5, "radius": 4.5, "boxstyle": "square"},
    )
    assert st2["border_color"] == "white"
    assert st2["bbox_radius_pt"] == pytest.approx(4.5)

    assert _normalize_guide_loc(None) == "ur"
    assert _normalize_guide_loc("outer bottom") == "b"
    assert _normalize_guide_loc("lower-left") == "ll"

    # _coerce_handle_color edge cases
    assert _coerce_handle_color("") is None
    assert _coerce_handle_color("none", allow_none=True) == "none"
    assert _coerce_handle_color("none", allow_none=False) is None
    assert _coerce_handle_color("0.5") == "#808080"
    assert _coerce_handle_color(np.array([[1.0, 0.0, 0.0, 1.0]])).startswith("#ff0000")
    assert _coerce_handle_color(np.array([1.0, 2.0])) is None
    assert _coerce_handle_color(["#123456"]) == "#123456"
    assert _coerce_handle_color([]) is None

    # _handle_to_entry_dict and _build_legend_entries
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [1.0, 2.0], color="#dc2626", linewidth=2.5, label="Trend")
    cache: dict = {}
    e_ax = _extract_axes_last_series_entry(ax, figure_spec_cache=cache)
    assert e_ax["kind"] == "line" and e_ax["label"] == "Trend" and "doc" in cache
    # Cached hit path
    assert (
        _extract_axes_last_series_entry(ax, figure_spec_cache=cache)["label"] == "Trend"
    )

    # Tuple handle taking label from second element
    l1 = mlines.Line2D([], [], color="#2563eb")
    p1 = mpatches.Patch(
        facecolor="#16a34a", edgecolor="#14532d", hatch="//", label="Band"
    )
    t_entry = _handle_to_entry_dict((l1, p1))
    assert t_entry["kind"] == "tuple" and t_entry["label"] == "Band"
    assert _handle_to_entry_dict(()) == {"kind": "line"}

    # Custom to_dict handle and marker-only handle
    custom_h = SimpleNamespace(to_dict=lambda: {"label": "Custom", "color": "#111111"})
    assert _handle_to_entry_dict(custom_h)["label"] == "Custom"
    marker_h = SimpleNamespace(
        color="#2563eb",
        markerfacecolor="#93c5fd",
        marker="o",
        markeredgewidth=1.2,
        markersize=7.0,
        alpha=0.8,
        kind=None,
    )
    m_entry = _handle_to_entry_dict(marker_h)
    assert m_entry["kind"] == "marker" and m_entry["edgecolor"] == "#2563eb"

    assert _build_legend_entries(None, None) is None
    assert (
        _build_legend_entries(labels=[custom_h, {"label": "Dict"}, "Plain"])[2]["label"]
        == "Plain"
    )

    # xarray / float array / Pint label formatting
    assert (
        _format_xarray_label(SimpleNamespace(attrs="not-a-map", name="temp")) == "temp"
    )
    assert _format_xarray_label(SimpleNamespace(attrs={"units": "K"})) == "[K]"
    assert _format_xarray_label(SimpleNamespace(attrs={})) is None

    class _FallbackToNumpy:
        def to_numpy(self, zero_copy_only: bool = True):
            if zero_copy_only:
                raise ValueError("need copy")
            return np.array([1.0, 2.0])

    np.testing.assert_allclose(_to_float_array(_FallbackToNumpy()), [1.0, 2.0])

    # Pint formatting including explicit rc['unitformat'] and fallback
    class _WeirdUnit:
        def __format__(self, spec: str) -> str:
            raise ValueError("bad spec")

        def __str__(self) -> str:
            return "m/s"

    assert _format_pint_label(SimpleNamespace(units=None)) is None
    assert _format_pint_label(SimpleNamespace(units="km")) == "[km]"
    assert _format_pint_label(SimpleNamespace(units=_WeirdUnit())) == "[m/s]"
    with plt.rc.context({"unitformat": "P"}):
        assert _format_pint_label(SimpleNamespace(units=_WeirdUnit())) == "m/s"

    # Text align / valign / weight / rgba helpers
    assert _map_text_align_spec("centre") == "Center"
    assert _map_text_align_spec("r") == "Right"
    assert _map_text_valign_spec("t") == "Top"
    assert _map_text_valign_spec("baseline") == "Baseline"
    assert _map_font_weight_spec("750") == "Bold"
    assert _map_font_weight_spec("520") == "Medium"
    assert _map_font_weight_spec("300") == "Normal"
    assert _map_font_weight_spec("light") == "Normal"
    assert _rgba_dict_from_color(None) is None
    assert _rgba_dict_from_color("#ff0000", alpha_override=0.5)["a"] == pytest.approx(
        0.5
    )


def test_artist_handle_live_mutations_and_getters() -> None:
    """_ArtistHandle supports color, linewidth, linestyle, marker, alpha, label, and visibility mutations."""
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    lines = ax.plot(
        [0.0, 1.0, 2.0],
        [1.0, 3.0, 2.0],
        color="#1d4ed8",
        linewidth=1.5,
        label="Series A",
    )
    h = lines[0]
    assert isinstance(h, _ArtistHandle)

    h.set_color("#b91c1c")
    h.set_linewidth(2.8)
    h.set_linestyle("--")
    h.set_alpha(0.75)
    h.set_markerfacecolor("#fbbf24")
    h.set_markeredgecolor("#111827")
    h.set_markeredgewidth(1.2)
    h.set_drawstyle("steps-post")
    h.set_label("Series B")
    h.set_visible(True)

    assert h.get_label() == "Series B"
    assert h.get_markerfacecolor() == "#fbbf24"
    assert h.get_markeredgecolor() == "#111827"
    assert h.get_markeredgewidth() == pytest.approx(1.2)
    assert h.get_drawstyle() == "steps-post"
    assert h.get_visible() is True
    assert h.get_datalim() is not None

    # Scatter artist handle mutations (offsets, sizes, facecolors)
    sc = ax.scatter(
        [0.5, 1.5], [1.5, 2.5], s=[20.0, 40.0], color="#059669", label="Pts"
    )
    sc.set_sizes([35.0, 55.0])
    sc.set_offsets(np.array([[0.6, 1.6], [1.6, 2.6]]))
    assert sc.get_datalim().width == pytest.approx(1.0)
    sc.set_facecolors(["#dc2626", "#2563eb"])
    sc.set_edgecolor("#111827")

    svg = fig.to_svg()
    assert "#b91c1c" in svg.lower()
    assert "<circle" in svg or "<path" in svg
