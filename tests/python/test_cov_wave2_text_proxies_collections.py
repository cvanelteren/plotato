"""Wave 2 behavioral coverage tests for text helpers, proxies, LineCollection, and path arrows."""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib.collections as mcoll
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pytest
from matplotlib.path import Path as MplPath

import plotato as plt
from plotato._axes_helpers_proxies import _AxisLabelProxy, _TickLabelProxy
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
    _is_duck_xarray_dataarray,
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
    _is_line_collection,
    _linestyle_to_serde,
    _resolve_collection_colors,
    _resolve_segment_linestyle,
)
from plotato.patches import FancyArrowPatch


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


def test_axes_helpers_text_style_coercion_legend_handles_and_labels() -> None:
    assert _coerce_mpl_rotation_to_svg_deg("vertical") == -90.0
    assert _coerce_mpl_rotation_to_svg_deg("horizontal") == 0.0
    assert _coerce_mpl_rotation_to_svg_deg("45") == -45.0
    assert _coerce_mpl_rotation_to_svg_deg(30) == -30.0

    assert _coerce_font_family(None, None) is None
    assert _coerce_font_family("  ") is None
    assert _coerce_font_family(["DejaVu Sans", " ", "Arial"]) == "DejaVu Sans, Arial"
    assert _coerce_font_family(family=123) == "123"  # type: ignore[arg-type]

    assert _coerce_fontstyle_italic("italic") is True
    assert _coerce_fontstyle_italic("oblique") is True
    assert _coerce_fontstyle_italic("normal") is False
    with pytest.raises(ValueError, match="Unsupported fontstyle"):
        _coerce_fontstyle_italic("cursive")

    st_false = _resolve_text_style(border=False)
    assert st_false["border_width"] == 0.0
    st_border = _resolve_text_style(border=True, bordercolor="#111", borderwidth=1.5)
    assert st_border["border_color"] == "#111" and st_border["border_width"] == 1.5
    st_box = _resolve_text_style(
        bbox={
            "fc": "#ffffff",
            "ec": "#0f172a",
            "boxstyle": "round,pad=0.4,rounding_size=0.3,bad=xyz",
            "alpha": 0.8,
            "lw": 1.2,
        },
        fontsize=10.0,
    )
    assert st_box["bbox_pad"] == pytest.approx(4.0)
    assert st_box["bbox_radius_pt"] == pytest.approx(3.0)
    assert st_box["bbox_linewidth"] == pytest.approx(1.2)
    st_sq = _resolve_text_style(
        bbox={"fc": "#eee", "boxstyle": "square"}, fontsize=10.0
    )
    assert st_sq["bbox_radius_pt"] == 0.0
    st_round_def = _resolve_text_style(
        bbox={"fc": "#eee", "boxstyle": "round"}, fontsize=10.0
    )
    assert st_round_def["bbox_radius_pt"] == pytest.approx(2.5)
    st_bool = _resolve_text_style(bbox=True, bboxcolor="#f8fafc", bboxpad=3.0)
    assert st_bool["bbox_facecolor"] == "#f8fafc" and st_bool["bbox_pad"] == 3.0

    assert _normalize_guide_loc("upper-left") == "ul"
    assert _normalize_guide_loc("outer bottom") == "b"
    assert _normalize_guide_loc(None, "ll") == "ll"

    assert _coerce_handle_color(None) is None
    assert _coerce_handle_color("none", allow_none=True) == "none"
    assert _coerce_handle_color("0.5") == "#808080"
    assert _coerce_handle_color(np.array([[1.0, 0.0, 0.0, 1.0]])) == "#ff0000"
    assert _coerce_handle_color([(0.0, 1.0, 0.0, 1.0)]) == "#00ff00"

    # _extract_axes_last_series_entry & _handle_to_entry_dict & _build_legend_entries
    fig, axs = plt.subplots(ncols=3, refwidth=2.4)
    axs[0].bar([0, 1], [2, 3], color="#2563eb", label="Bars")
    axs[1].scatter([0, 1], [1, 2], color="#dc2626", label="Pts")
    m2 = axs[2].imshow(np.arange(4.0).reshape(2, 2), cmap="viridis")
    e_bar = _extract_axes_last_series_entry(axs[0])
    e_sc = _extract_axes_last_series_entry(axs[1])
    assert e_bar["kind"] == "patch" and e_bar["label"] == "Bars"
    assert e_sc["kind"] == "marker" and e_sc["label"] == "Pts"

    mpl_line = mlines.Line2D(
        [],
        [],
        color="#0f766e",
        marker="o",
        mfc="#f59e0b",
        mec="#111827",
        mew=1.2,
        ls="--",
        lw=2.0,
        ms=7.0,
        alpha=0.8,
        label="MLine",
    )
    mpl_patch = mpatches.Patch(
        facecolor="#7c3aed", edgecolor="#1e293b", hatch="/", label="MPatch"
    )
    d_tup = _handle_to_entry_dict((mpl_line, mpl_patch))
    assert d_tup["kind"] == "tuple" and len(d_tup["swatches"]) == 2
    assert _handle_to_entry_dict(()) == {"kind": "line"}
    assert _handle_to_entry_dict(m2)["kind"] == "patch"
    assert _handle_to_entry_dict(axs[0])["kind"] == "patch"

    built_hl = _build_legend_entries(handles=[mpl_line, mpl_patch], labels=["L1", "L2"])
    assert built_hl is not None and [b["label"] for b in built_hl] == ["L1", "L2"]
    built_h = _build_legend_entries(handles=[m2, {"color": "#111"}])
    assert built_h is not None and built_h[0]["label"] == "Series 1"
    built_l = _build_legend_entries(
        labels=[plt.LegendEntry("LE", color="#2563eb"), {"label": "D"}, "Raw"]
    )
    assert built_l is not None and [b["label"] for b in built_l] == ["LE", "D", "Raw"]

    # Duck xarray, MaskedArray, Pint, align/valign/weight/rgba helpers
    class _DuckDA:
        dims = ("x",)
        coords = {"x": [0, 1]}
        values = np.array([1.0, 2.0])
        name = "temp"
        attrs = {"long_name": "Temperature", "units": "K"}

    assert _is_duck_xarray_dataarray(_DuckDA()) is True
    assert _format_xarray_label(_DuckDA()) == "Temperature [K]"
    assert _format_xarray_label(type("U", (), {"attrs": {"units": "m/s"}})()) == "[m/s]"
    assert (
        _format_xarray_label(type("N", (), {"attrs": {}, "name": "flux"})()) == "flux"
    )

    ma = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
    fa = _to_float_array(ma)
    assert np.isnan(fa[1]) and fa[0] == 1.0

    class _DuckUnits:
        units = "mol/L"

    assert _format_pint_label(_DuckUnits()) == "[mol/L]"
    assert _map_text_align_spec("center") == "Center"
    assert _map_text_align_spec("right") == "Right"
    assert _map_text_align_spec("left") == "Left"
    assert _map_text_valign_spec("top") == "Top"
    assert _map_text_valign_spec("bottom") == "Bottom"
    assert _map_text_valign_spec("baseline") == "Baseline"
    assert _map_text_valign_spec("center") == "Center"
    assert _map_font_weight_spec("bold") == "Bold"
    assert _map_font_weight_spec("medium") == "Medium"
    assert _map_font_weight_spec(700) == "Bold"
    assert _map_font_weight_spec(550) == "Medium"
    assert _map_font_weight_spec("light") == "Normal"
    assert _rgba_dict_from_color("#ff0000", alpha_override=0.5)["a"] == pytest.approx(
        0.5
    )  # type: ignore[index]


def test_axes_helpers_proxies_tick_text_and_axis_label() -> None:
    fig, ax = plt.subplots(refwidth=3.0)
    ax.plot([0.0, 5.0], [0.0, 10.0])
    ax.format(xlabel="OrigX", ylabel="OrigY")

    # _TickLabelProxy mutations on both x and y axes
    xt = _TickLabelProxy("10", visible=True, ax=ax, axis="x")
    yt = _TickLabelProxy("20", visible=True, ax=ax, axis="y")
    for p, rot in ((xt, "vertical"), (yt, "horizontal")):
        p.set_text("T1")
        p.set_visible(False)
        p.set_visible(True)
        assert p.get_visible() is True and p.get_children() == []
        p.set_rotation(rot)
        assert p.get_rotation() == rot
        p.set_ha("right")
        assert p.get_ha() == "right"
        p.set_va("top")
        assert p.get_va() == "top"
        p.set_fontweight("bold")
        assert p.get_fontweight() == "bold"
        p.set_color("#1d4ed8")
        assert p.get_color() == "#1d4ed8"
        p.set_fontsize(10.0)
        assert p.get_fontsize() == 10.0
        p.set(text="T2")
        assert str(p) == "T2" and p == "T2" and "T2" in repr(p)
        assert p.get_window_extent().width > 0.0
    assert xt == _TickLabelProxy("T2")

    # Live _TextProxy full setter/getter/spec-sync coverage
    tp = ax.text(2.5, 5.0, "Hello\nWorld", color="#2563eb", fontsize=9.0)
    tp.set_fontfamily(["DejaVu Sans", "sans-serif"])
    assert tp.get_fontfamily() == ["DejaVu Sans", "sans-serif"]
    tp.set_fontname("monospace")
    assert tp.get_fontname() == "monospace"
    tp.set_position((3.0, 6.0))
    assert tp.get_position() == pytest.approx((3.0, 6.0))
    with pytest.raises(ValueError, match="2-element"):
        tp.set_position((1.0,))
    tp.set_x(3.5)
    tp.set_y(6.5)
    assert tp.get_x() == pytest.approx(3.5) and tp.get_y() == pytest.approx(6.5)
    tp.set_linespacing(1.6)
    assert tp.get_linespacing() == pytest.approx(1.6)
    tp.set_rotation(25.0)
    assert tp.get_rotation() == pytest.approx(25.0)
    tp.set_ha("left")
    tp.set_va("top")
    tp.set_fontweight("bold")
    tp.set_fontstyle("italic")
    tp.set_alpha(0.75)
    assert tp.get_alpha() == pytest.approx(0.75)
    with pytest.raises(ValueError, match="finite"):
        tp.set_alpha(float("nan"))
    tp.set_fontsize(11.0)
    tp.set_zorder(5.0)
    assert tp.get_zorder() == pytest.approx(5.0)
    tp.set_clip_on(True)
    assert tp.get_clip_on() is True
    tp.set_bbox({"fc": "#fef08a", "ec": "#ca8a04", "boxstyle": "round,pad=0.3"})
    assert isinstance(tp.get_bbox_patch(), dict)
    tp.set(text="Updated\nText")
    assert tp.get_children() == []
    assert tp.get_window_extent().width > 0.0
    assert "Updated" in repr(tp) and str(tp) == "Updated\nText"
    svg1 = fig.to_svg()
    assert "Updated" in svg1

    # Clear bbox & alpha=None
    tp.set_bbox(None)
    tp.set_color(None)
    tp.set_alpha(0.6)
    svg2 = fig.to_svg()
    assert "Updated" in svg2

    # _AxisLabelProxy
    xlp = _AxisLabelProxy(ax, "x")
    ylp = _AxisLabelProxy(ax, "y")
    xlp.set_text("NewX")
    ylp.set_text("NewY")
    assert str(xlp) == "NewX" and "NewX" in repr(xlp)
    assert str(ylp) == "NewY"
    xlp.set_visible(False)
    ylp.set_visible(False)
    assert xlp.get_visible() is False and ylp.get_visible() is False


def test_line_collection_and_path_arrow_edge_cases() -> None:
    assert _is_line_collection(None) is False
    assert _coerce_capstyle("round") == "round"
    assert _coerce_capstyle("bad") is None
    assert _capstyle_to_serde("round") == "Round"
    assert _capstyle_to_serde("square") == "Square"
    assert _capstyle_to_serde("butt") == "Butt"
    assert _capstyle_to_serde(None) is None
    assert _linestyle_to_serde("--") == "Dashed"
    assert _linestyle_to_serde(":") == "Dotted"
    assert _linestyle_to_serde("-.") == "DashDot"
    assert _linestyle_to_serde("none") == "None"
    assert _linestyle_to_serde("-") == "Solid"
    assert _resolve_segment_linestyle((2.0, [4.0, 2.0])) == ("--", [4.0, 2.0], 2.0)
    assert _resolve_segment_linestyle((0.0, None)) == ("-", None, None)

    # Duck-typed LineCollection with array + to_rgba + ndarray colors + capstyle + batched uniform (>256)
    class _DuckLC:
        def __init__(
            self, segs: list[np.ndarray], arr: np.ndarray | None = None
        ) -> None:
            self._segs = segs
            self._arr = arr
            self.alpha = 0.8
            self.capstyle = "round"
            self.zorder = 3

        def get_segments(self) -> list[np.ndarray]:
            return self._segs

        def get_array(self) -> np.ndarray | None:
            return self._arr

        def to_rgba(self, arr: np.ndarray, alpha: float | None = None) -> np.ndarray:
            a = 1.0 if alpha is None else alpha
            return np.array([[0.1, 0.4, 0.8, a] for _ in range(len(arr))])

        def get_linewidths(self) -> list[float]:
            return [1.5]

        def get_linestyles(self) -> str:
            return "--"

    duck_lc = _DuckLC(
        [np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 0.0], [2.0, 1.0]])],
        arr=np.array([0.2, 0.8]),
    )
    assert _is_line_collection(duck_lc) is True
    assert len(_resolve_collection_colors(duck_lc, 2)) == 2

    # Uniform large LineCollection (>256 segments) triggers uniform batching
    fig, ax = plt.subplots(refwidth=3.0)
    segs_big = [np.array([[float(i), 0.0], [float(i), 1.0]]) for i in range(265)]
    lc_big = mcoll.LineCollection(
        segs_big, colors="#2563eb", linewidths=1.0, capstyle="projecting"
    )
    ax.add_collection(lc_big)
    ax.add_collection(duck_lc)
    # Shrink segment count post-hoc to exercise slot blanking in sync_line_collections_in_spec
    lc_big.set_segments(segs_big[:2])
    lc_big.set_linestyle((1.0, [3.0, 1.5]))
    svg_lc = fig.to_svg()
    assert "#2563eb" in svg_lc.lower()

    # Path-only FancyArrowPatch: open (unfilled) double-headed arrow, live style & visibility mutation
    fig_pa, ax_pa = plt.subplots(refwidth=3.0)
    ax_pa.plot([0.0, 10.0], [0.0, 10.0])
    path = MplPath(
        [(1.0, 2.0), (5.0, 8.0), (9.0, 3.0)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
    )
    pa_open = FancyArrowPatch(
        path=path, arrowstyle="<->", color="#dc2626", linewidth=1.8, mutation_scale=14.0
    )
    ax_pa.add_patch(pa_open)
    svg_pa1 = fig_pa.to_svg()
    assert "#dc2626" in svg_pa1.lower()

    # Mutate open -> filled hollow -> dotted -> invisible -> visible again
    pa_open.set_arrowstyle("<|-|>")
    pa_open.set_facecolor("none")
    pa_open.set_linestyle(":")
    pa_open.set_color("#16a34a")
    svg_pa2 = fig_pa.to_svg()
    assert "#16a34a" in svg_pa2.lower()

    pa_open.set_visible(False)
    svg_pa3 = fig_pa.to_svg()
    pa_open.set_visible(True)
    svg_pa4 = fig_pa.to_svg()
    assert svg_pa3 != svg_pa4
