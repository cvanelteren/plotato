"""Wave 1 behavioral tests for annotation sync/style helpers, broken-axis bands, and Poincare coercion."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._annotate_helpers_style import (
    _active_font_family_for_axes,
    _active_text_mode_for_axes,
    _bezier_tangent,
    _build_bar_polyline,
    _coerce_color_str,
    _coerce_fontsize_pt,
    _default_text_align,
    _estimate_rust_text_size_pt,
    _has_visual_bbox,
    _is_bold_font_weight,
    _make_arrowhead_triangle,
    _normalize_bbox_kw,
    _normalize_vec,
    _parse_style_spec,
    _polyline_arclengths,
    _sample_quadratic_bezier,
    _trim_polyline,
)
from plotato._annotate_helpers_sync import (
    sync_blended_annotations_in_spec,
    sync_custom_arrows_in_handle,
    sync_custom_arrows_in_spec,
)
from plotato.colors import Colormap
from plotato.sci_proj import broken_axes
from plotato.sci_proj._poincare_coerce import (
    _coerce_color_sequence,
    _coerce_edges,
    _coerce_horocycles,
    _coerce_origin,
    _coerce_points_2d,
    _coerce_tiling,
)


class TestAnnotateHelpersStyleAndSync:
    def test_style_bbox_polyline_and_text_helpers(self) -> None:
        assert _coerce_color_str(None) is None
        assert _coerce_color_str("  ") is None
        assert _coerce_color_str((1.0, 0.0, 0.0, 0.5)) == "#ff000080"
        assert _coerce_color_str(123) == "123"

        assert _coerce_fontsize_pt(None) is None
        assert _coerce_fontsize_pt("large") is not None
        assert _coerce_fontsize_pt("12pt") == 12.0
        assert _coerce_fontsize_pt(10) == 10.0

        assert _parse_style_spec(None, "arc3") == ("arc3", {})
        assert _parse_style_spec(" ", "arc3") == ("arc3", {})
        assert _parse_style_spec("arc3,rad=0.25,bad=nan_str,noval", "arc3") == (
            "arc3",
            {"rad": 0.25},
        )

        assert _has_visual_bbox({}) is False
        bb = _normalize_bbox_kw(
            {
                "fc": "#ffffff",
                "ec": "#111111",
                "boxstyle": "round,pad=0.3,rounding_size=0.4",
                "lw": 1.2,
                "alpha": 0.8,
                "italic": True,
                "rotation_deg": 15.0,
            },
            fontsize=10.0,
        )
        assert _has_visual_bbox(bb) is True
        assert bb["bbox_pad"] == pytest.approx(3.0)
        assert bb["bbox_radius_pt"] == pytest.approx(4.0)
        assert bb["bbox_linewidth"] == pytest.approx(1.2)
        assert bb["bbox_facecolor"].endswith("cc")

        bb_sq = _normalize_bbox_kw({"boxstyle": "square", "pad": 2.0, "radius": 1.5})
        assert bb_sq["bbox_radius_pt"] == 1.5
        bb_sq2 = _normalize_bbox_kw({"boxstyle": "square"})
        assert bb_sq2["bbox_radius_pt"] == 0.0
        bb_rnd = _normalize_bbox_kw({"boxstyle": "round"})
        assert bb_rnd["bbox_radius_pt"] > 0.0

        # Polyline, bezier, bar, arrowhead, align, bold, text measurement
        pts = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
        assert np.allclose(_polyline_arclengths(pts), [0.0, 3.0, 7.0])
        assert _polyline_arclengths(np.array([[1.0, 2.0]])).tolist() == [0.0]
        trimmed = _trim_polyline(pts, 1.0, 1.0)
        assert trimmed[0, 0] == pytest.approx(1.0) and trimmed[-1, 1] == pytest.approx(
            3.0
        )
        collapsed = _trim_polyline(pts, 5.0, 5.0)
        assert collapsed.shape == (2, 2) and np.allclose(collapsed[0], collapsed[1])

        p0, ctrl, p2 = np.array([0.0, 0.0]), np.array([1.0, 2.0]), np.array([2.0, 0.0])
        curve = _sample_quadratic_bezier(p0, ctrl, p2, np.linspace(0.0, 1.0, 5))
        assert curve.shape == (5, 2) and curve[2, 1] == pytest.approx(1.0)
        tan = _bezier_tangent(p0, ctrl, p2, 0.5)
        assert tan[0] == pytest.approx(2.0) and tan[1] == pytest.approx(0.0)
        assert _normalize_vec(np.array([0.0, 0.0])) is None
        assert np.allclose(_normalize_vec(np.array([3.0, 4.0])), [0.6, 0.8])  # type: ignore[arg-type]

        bar1 = _build_bar_polyline(p0, p2, {"fraction": 0.25})
        bar2 = _build_bar_polyline(p0, p2, {"angle": 45.0, "arma": 1.0, "armb": 1.5})
        bar0 = _build_bar_polyline(p0, p0, {})
        assert bar1.shape == (4, 2) and bar2.shape == (4, 2) and bar0.shape == (2, 2)

        tri = _make_arrowhead_triangle(
            np.array([2.0, 0.0]), np.array([1.0, 0.0]), 0.5, 0.4
        )
        assert tri.shape == (3, 2)
        assert _default_text_align(5.0) == "right"
        assert _default_text_align(-5.0) == "left"
        assert _default_text_align(0.0) == "center"

        assert _is_bold_font_weight(None) is False
        assert _is_bold_font_weight("bold") is True
        assert _is_bold_font_weight(700) is True
        assert _is_bold_font_weight("normal") is False

        w_pt, h_pt = _estimate_rust_text_size_pt(
            "Hello\nWorld", 10.0, bold=True, italic=True, linespacing=1.2
        )
        assert w_pt > 0.0 and h_pt > 0.0

    def test_sync_blended_annotations_and_custom_arrows(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 10.0], [0.0, 20.0])
        ax.text(5.0, 0.9, "TopBand", transform=ax.get_xaxis_transform())
        ax.text(0.1, 10.0, "LeftBand", transform=ax.get_yaxis_transform())
        ax.annotate(
            "Curved",
            xy=(8.0, 16.0),
            xytext=(2.0, 4.0),
            arrowprops={
                "arrowstyle": "<->",
                "connectionstyle": "arc3,rad=0.2",
                "color": "#dc2626",
            },
        )
        # Render once, then change limits and trigger spec + handle sync directly
        assert "<svg" in fig.to_svg()
        ax.set_xlim(0.0, 20.0)
        ax.set_ylim(0.0, 40.0)

        spec_doc = json.loads(fig._handle.to_json())
        # Reset layout keys to force resync through both spec and handle paths
        for rec in getattr(ax, "_blended_annotations", []):
            rec["layout_key"] = None
        for rec in getattr(ax, "_custom_arrows", []):
            rec["layout_key"] = None

        assert sync_blended_annotations_in_spec(fig, spec_doc) is True
        assert sync_custom_arrows_in_spec(fig, spec_doc) is True

        for rec in getattr(ax, "_custom_arrows", []):
            rec["layout_key"] = None
        spec_meta = json.loads(fig._handle.spec_meta_json())
        assert sync_custom_arrows_in_handle(fig, spec_meta) is True
        assert isinstance(_active_font_family_for_axes(ax, spec_meta), str)
        assert _active_text_mode_for_axes(ax, spec_meta) == "mathtext"


class TestBrokenAxisBandsAndPoincareCoerce:
    def test_broken_axes_fill_between_all_modes(self) -> None:
        x = np.concatenate([np.linspace(0.0, 4.0, 20), np.linspace(20.0, 24.0, 20)])
        y1 = np.sin(x) + 1.0
        y2 = np.sin(x) - 0.5

        bax = broken_axes(xlims=[(0.0, 4.0), (20.0, 24.0)], refwidth=4.5)
        # Standard fill_between with facecolor tuple + alpha, step='post', where mask, legend
        bax.fill_between(
            x,
            y1,
            y2,
            facecolor=(0.1, 0.4, 0.8, 0.3),
            step="post",
            where=x > 0.2,
            label="Band1",
        )
        # Grouped via hue + DataFrame input
        df = pd.DataFrame(
            {
                "x": np.tile(x, 2),
                "y1": np.concatenate([y1, y1 + 0.5]),
                "y2": np.concatenate([y2, y2 + 0.5]),
                "grp": ["A"] * x.size + ["B"] * x.size,
            }
        )
        bax.fill_between(
            "x",
            "y1",
            "y2",
            data=df,
            hue="grp",
            colors=["#2563eb", "#dc2626"],
            legend=True,
        )
        # 2D stacked & unstacked fill_between
        mat = np.column_stack([np.ones_like(x), 0.5 * np.ones_like(x)])
        bax.fill_between(x, mat, stack=True, label=["L1", "L2"])
        bax.fill_between(x, mat, stack=False, color="#16a34a")
        # All-NaN band with label still registers legend entry cleanly
        bax.fill_between(x, np.full_like(x, np.nan), 0.0, label="EmptyBand")
        svg_b = bax.fig.to_svg()
        assert len(bax.axs) == 2
        assert "<svg" in svg_b
        assert len(re.findall(r"<clipPath\b", svg_b)) >= 2
        assert len(re.findall(r"<path\b", svg_b)) >= 10
        svg_b_lower = svg_b.lower()
        assert (
            "#2563eb" in svg_b_lower
            and "#dc2626" in svg_b_lower
            and "#16a34a" in svg_b_lower
        )
        assert "Band1" in svg_b and "/" in svg_b

        with pytest.raises(ValueError):
            bax.fill_between([0.0, 1.0], [1.0, 2.0, 3.0], [0.0, 0.0])

    def test_poincare_coerce_all_inputs_and_errors(self) -> None:
        # _coerce_color_sequence: None, Colormap, column lookup, single color, RGB tuple, 1D/2D ndarray, list, error
        assert _coerce_color_sequence(None, count=3) is None
        assert len(_coerce_color_sequence(Colormap("viridis"), count=4) or []) == 4
        assert _coerce_color_sequence(
            "c", count=2, source={"c": ["#111111", "#222222"]}
        ) == ["#111111", "#222222"]
        assert _coerce_color_sequence("#ff0000", count=2) == ["#ff0000"]
        assert _coerce_color_sequence((1.0, 0.0, 0.0, 0.5), count=1) == ["#ff000080"]
        assert _coerce_color_sequence(np.array([0.0, 1.0, 0.0]), count=1) == ["#00ff00"]
        assert _coerce_color_sequence(
            np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), count=2
        ) == ["#ff0000", "#0000ff"]
        assert _coerce_color_sequence(np.array([]), count=0) == []
        with pytest.raises(TypeError):
            _coerce_color_sequence(12345, count=1)

        # _coerce_origin
        assert _coerce_origin(None) is None
        assert _coerce_origin({"re": 0.1, "im": -0.2}) == (0.1, -0.2)
        assert _coerce_origin([0.2, 0.3]) == (0.2, 0.3)
        with pytest.raises(ValueError):
            _coerce_origin({"a": 1, "b": 2})
        with pytest.raises(ValueError):
            _coerce_origin([0.1, 0.2, 0.3])

        # _coerce_horocycles: mapping scalar/array, DataFrame, ndarray, list of mappings/tuples, errors
        assert _coerce_horocycles(None) is None
        assert _coerce_horocycles({"angle": 0.5, "radius": 0.2}) == [(0.5, 0.2)]
        assert _coerce_horocycles(
            pd.DataFrame({"angle_rad": [0.1, 0.2], "radius": [0.3, 0.4]})
        ) == [(0.1, 0.3), (0.2, 0.4)]
        assert _coerce_horocycles(np.array([[0.1, 0.2]])) == [(0.1, 0.2)]
        assert _coerce_horocycles([{"angle": 0.0, "radius": 0.5}, (1.0, 0.25)]) == [
            (0.0, 0.5),
            (1.0, 0.25),
        ]
        with pytest.raises(ValueError):
            _coerce_horocycles({"bad": [1.0]})
        with pytest.raises(ValueError):
            _coerce_horocycles({"angle": [0.1, 0.2], "radius": [0.3]})
        with pytest.raises(ValueError):
            _coerce_horocycles(np.ones((2, 3)))
        with pytest.raises(ValueError):
            _coerce_horocycles([{"bad": 1.0}])
        with pytest.raises(ValueError):
            _coerce_horocycles([[0.1, 0.2, 0.3]])

        # _coerce_tiling
        assert _coerce_tiling(None) is None
        assert _coerce_tiling((7, 3, 2)) == (7, 3, 2)
        assert (
            _coerce_tiling(
                {"p": 5, "q": 4, "depth": 2, "rotation_rad": 0.1, "color": "#222222"}
            )["p"]
            == 5
        )  # type: ignore[index]
        with pytest.raises(ValueError):
            _coerce_tiling((7, 3))
        with pytest.raises(ValueError):
            _coerce_tiling((-1, 3, 2))
        with pytest.raises(ValueError):
            _coerce_tiling({"p": -1, "q": 3, "depth": 1})

        # _coerce_points_2d
        assert _coerce_points_2d(None).shape == (0, 2)
        assert _coerce_points_2d(
            pd.DataFrame({"x": [0.1, 0.2], "y": [0.3, 0.4]})
        ).shape == (2, 2)
        assert _coerce_points_2d(np.array([[0.1, 0.2], [0.3, 0.4]])).shape == (2, 2)
        with pytest.raises(ValueError):
            _coerce_points_2d({"a": [1.0], "b": [2.0], "c": [3.0]})
        with pytest.raises(ValueError):
            _coerce_points_2d({"x": [0.1, 0.2], "y": [0.3]})
        with pytest.raises(ValueError):
            _coerce_points_2d(np.ones((2, 3)))

        # _coerce_edges: quad mapping/df, pair mapping/df, (M,4) & (M,2,2) ndarray, list of dicts/pairs, errors
        assert _coerce_edges(None).shape == (0, 4)
        assert _coerce_edges(
            {"x0": [0.0], "y0": [0.0], "x1": [0.5], "y1": [0.5]}
        ).shape == (1, 4)
        assert _coerce_edges({"u": [[0.0, 0.0]], "v": [[0.5, 0.5]]}).shape == (1, 4)
        df_pair = pd.DataFrame({"u": [[0.0, 0.0]], "v": [[0.5, 0.5]]})
        assert _coerce_edges(df_pair).shape == (1, 4)
        assert _coerce_edges(np.zeros((2, 4))).shape == (2, 4)
        assert _coerce_edges(np.zeros((2, 2, 2))).shape == (2, 4)
        assert _coerce_edges([{"u": [0.0, 0.0], "v": [0.5, 0.5]}]).shape == (1, 4)
        with pytest.raises(ValueError):
            _coerce_edges({"x0": [0.0, 0.1], "y0": [0.0], "x1": [0.5], "y1": [0.5]})
        with pytest.raises(ValueError):
            _coerce_edges({"u": [[0.0, 0.0]], "v": [[0.1, 0.1], [0.2, 0.2]]})
        with pytest.raises(ValueError):
            _coerce_edges({"bad": [1.0]})
        with pytest.raises(ValueError):
            _coerce_edges(np.zeros((2, 5)))
        with pytest.raises(ValueError):
            _coerce_edges([{"bad": 1.0}])
