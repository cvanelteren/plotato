"""Wave 2 behavioral coverage tests for patch coercion, dispatch, sync, and annotation coords."""

from __future__ import annotations

import json
from collections.abc import Iterator

import matplotlib.patches as mpatches
import numpy as np
import pytest

import plotato as plt
from plotato._annotate_helpers_coords import (
    _coord_spec_for_axis,
    _data_to_axes_frac,
    _frac_to_data_coord,
    _get_axes_metrics_pt,
    _get_axes_scale_and_inversion,
    _resolve_axis_coord,
    resolve_coord,
)
from plotato._patches_coerce import (
    _apply_alpha_to_color,
    _axes_limits,
    _coerce_color,
    _is_axes_transform,
    _is_geo_or_wcs_transform,
    _normalize_hatch,
    _normalize_linestyle,
    _normalize_marker,
    _transform_points,
)
from plotato._patches_dispatch import draw_artist, draw_patch
from plotato._patches_sync import (
    sync_fancy_arrows_in_handle,
    sync_fancy_arrows_in_spec,
    sync_transformed_patches_in_spec,
)
from plotato.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Line2D,
    Polygon,
    Rectangle,
    RegularPolygon,
    Wedge,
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


def test_patches_coerce_colors_styles_and_transforms() -> None:
    assert _coerce_color(None) is None
    assert _coerce_color("   ") is None
    assert _coerce_color("transparent") == "none"
    assert _coerce_color((1.0, 0.0, 0.0)) == "#ff0000"
    assert _coerce_color((1.0, 0.0, 0.0, 0.0)) == "none"
    assert _coerce_color((1.0, 0.0, 0.0, 0.5)) == "#ff000080"
    assert _coerce_color(123) == "123"

    assert _apply_alpha_to_color(None, 0.5) is None
    assert _apply_alpha_to_color("none", 0.5) == "none"
    assert _apply_alpha_to_color("#ff0000", 1.0) == "#ff0000"
    assert _apply_alpha_to_color("#ff0000", 0.0) == "none"
    assert _apply_alpha_to_color("#ff0000", 0.5) == "#ff000080"
    assert _apply_alpha_to_color("not_a_real_color_xyz", 0.5) == "not_a_real_color_xyz"

    assert _normalize_linestyle(None) is None
    assert _normalize_linestyle("solid") == "-"
    assert _normalize_linestyle("dashed") == "--"
    assert _normalize_linestyle("dotted") == ":"
    assert _normalize_linestyle("dashdot") == "-."
    assert _normalize_linestyle("none") == "none"
    assert _normalize_linestyle("unknown") == "-"
    assert _normalize_linestyle((0, ())) == "-"
    assert _normalize_linestyle((0, (3, 1, 1, 1))) == "-."
    assert _normalize_linestyle((0, (1.0, 2.0))) == ":"
    assert _normalize_linestyle((0, (5.0, 2.0))) == "--"
    assert _normalize_linestyle(42) == "-"

    assert _normalize_marker(None) is None
    assert _normalize_marker("none") is None
    assert _normalize_marker("o") == "o"
    assert _normalize_marker("circle") == "o"
    assert _normalize_marker("triangle_up") == "^"
    assert _normalize_marker("unknown_mk") is None

    assert _normalize_hatch(None) is None
    assert _normalize_hatch("none") is None
    assert _normalize_hatch("///") == "///"
    assert _normalize_hatch("???") is None

    # Geo/WCS transform detection & _axes_limits fallback
    class _FakeGeoTf:
        proj4_init = "+proj=longlat"

    class WcsTransform:
        pass

    assert _is_geo_or_wcs_transform(_FakeGeoTf()) is True
    assert _is_geo_or_wcs_transform(WcsTransform()) is True
    assert _is_geo_or_wcs_transform(None) is False
    assert _axes_limits(object(), "x") == (0.0, 1.0)

    # _transform_points across axes, xaxis, yaxis, figure, cross-axes, and custom .transform()
    fig, axs = plt.subplots(ncols=2, refwidth=2.6)
    axs[0].format(xlim=(0.0, 10.0), ylim=(0.0, 20.0))
    axs[1].format(xlim=(0.0, 100.0), ylim=(0.0, 200.0))
    assert _is_axes_transform(axs[0], "axes") is True
    assert _is_axes_transform(axs[0], axs[0].transAxes) is True

    pts_ax = _transform_points(axs[0], [(0.5, 0.5)], axs[0].transAxes)
    assert pts_ax[0] == pytest.approx((5.0, 10.0), rel=1e-3)
    pts_x = _transform_points(axs[0], [(3.0, 0.5)], axs[0].get_xaxis_transform())
    assert pts_x[0] == pytest.approx((3.0, 10.0), rel=1e-3)
    pts_y = _transform_points(axs[0], [(0.5, 4.0)], axs[0].get_yaxis_transform())
    assert pts_y[0] == pytest.approx((5.0, 4.0), rel=1e-3)
    pts_fig = _transform_points(axs[0], [(0.5, 0.5)], fig.transFigure)
    assert len(pts_fig) == 1 and all(np.isfinite(v) for v in pts_fig[0])
    pts_cross = _transform_points(axs[0], [(50.0, 100.0)], axs[1].transData)
    assert len(pts_cross) == 1 and all(np.isfinite(v) for v in pts_cross[0])

    # Arbitrary callable .transform() object
    class _CustomDisplayTf:
        def transform(self, pts: np.ndarray) -> np.ndarray:
            return axs[0].transData.transform(pts)

    pts_custom = _transform_points(axs[0], [(2.0, 8.0)], _CustomDisplayTf())
    assert pts_custom[0] == pytest.approx((2.0, 8.0), rel=1e-2)


def test_annotate_helpers_coords_all_systems_scales_and_cross_axes() -> None:
    fig, axs = plt.subplots(ncols=2, refwidth=2.8)
    ax0, ax1 = axs[0], axs[1]
    ax0.plot([1.0, 100.0], [1.0, 100.0])
    ax0.format(xlim=(1.0, 100.0), ylim=(1.0, 100.0), xscale="log", yscale="log")
    ax1.plot([0.0, 10.0], [0.0, 10.0])
    ax1.format(xlim=(0.0, 10.0), ylim=(0.0, 10.0))

    # Twin axes scale/inversion lookup
    twx = ax0.twinx()
    twx.format(ylim=(0.0, 50.0))
    xs_tw, ys_tw, _, _ = _get_axes_scale_and_inversion(twx)
    assert xs_tw != "Linear" and ys_tw == "Linear"

    twy = ax1.twiny()
    twy.format(xlim=(0.0, 20.0))
    assert _get_axes_scale_and_inversion(twy)[1] == "Linear"

    # Log scale frac <-> data roundtrip
    mid = _frac_to_data_coord(0.5, 1.0, 100.0, scale_spec={"Log": {"base": 10.0}})
    assert mid == pytest.approx(10.0, rel=1e-3)
    frac_back = _data_to_axes_frac(10.0, 1.0, 100.0, scale_spec={"Log": {"base": 10.0}})
    assert frac_back == pytest.approx(0.5, rel=1e-3)

    # All coordinate systems in _resolve_axis_coord
    w_pt, h_pt, dpi = _get_axes_metrics_pt(ax1)
    assert w_pt > 0.0 and h_pt > 0.0 and dpi > 0.0
    for cname in (
        "data",
        "axes fraction",
        "figure fraction",
        "offset points",
        "offset pixels",
        "axes points",
        "figure points",
        "axes pixels",
        "figure pixels",
    ):
        val = _resolve_axis_coord(
            0.5, cname, 0.0, 10.0, w_pt, dpi, 2.0, box_origin_pt=20.0, fig_span_pt=400.0
        )
        assert np.isfinite(val)
    with pytest.raises(ValueError, match="Unsupported coordinate system"):
        _resolve_axis_coord(0.5, "mars meters", 0.0, 10.0, w_pt, dpi, 0.0)

    # resolve_coord with transforms, mixed tuples, cross-axes, custom .transform(), and errors
    with pytest.raises(ValueError, match="2-element"):
        resolve_coord(ax1, (1.0,))
    with pytest.raises(ValueError, match="length 2"):
        resolve_coord(ax1, (1.0, 2.0), ("data",))
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_coord(ax1, (1.0, 2.0), object())

    assert resolve_coord(ax1, (2.0, 3.0), ax1.transData) == pytest.approx((2.0, 3.0))
    assert resolve_coord(ax1, (0.5, 0.5), ax1.transAxes) == pytest.approx(
        (5.0, 5.0), rel=1e-3
    )
    assert resolve_coord(ax1, (2.0, 0.5), ax1.get_xaxis_transform()) == pytest.approx(
        (2.0, 5.0), rel=1e-3
    )
    assert resolve_coord(ax1, (0.5, 4.0), ax1.get_yaxis_transform()) == pytest.approx(
        (5.0, 4.0), rel=1e-3
    )
    assert all(np.isfinite(v) for v in resolve_coord(ax1, (0.5, 0.5), fig.transFigure))
    # Cross-axes single transform and mixed tuple transform
    cross_single = resolve_coord(ax1, (10.0, 10.0), ax0.transData)
    assert all(np.isfinite(v) for v in cross_single)
    cross_mixed = resolve_coord(ax1, (10.0, 0.5), (ax0.transData, ax0.transAxes))
    assert all(np.isfinite(v) for v in cross_mixed)
    assert _coord_spec_for_axis(ax1, fig.transFigure, "x") == ("figure fraction", None)
    assert (
        _coord_spec_for_axis(ax1, ax1.get_xaxis_transform(), "y")[0] == "axes fraction"
    )
    assert (
        _coord_spec_for_axis(ax1, ax1.get_yaxis_transform(), "x")[0] == "axes fraction"
    )

    # Fallback metrics when ax has no _handle (uses fig.get_size_inches / defaults)
    class _BareAx:
        def get_xlim(self) -> tuple[float, float]:
            return (0.0, 10.0)

        def get_ylim(self) -> tuple[float, float]:
            return (0.0, 10.0)

    w_b, h_b, dpi_b = _get_axes_metrics_pt(_BareAx())  # type: ignore[arg-type]
    assert w_b > 0.0 and h_b > 0.0 and dpi_b > 0.0


def test_patches_dispatch_subclasses_duck_types_and_live_sync() -> None:
    fig, ax = plt.subplots(refwidth=3.2)
    ax.plot([0.0, 10.0], [0.0, 10.0])

    # Custom subclasses of native Plotato patches (exercises subclass fallback chain in draw_patch)
    class _SubRect(Rectangle):
        pass

    class _SubCircle(Circle):
        pass

    class _SubEllipse(Ellipse):
        pass

    class _SubPoly(Polygon):
        pass

    class _SubRegPoly(RegularPolygon):
        pass

    class _SubWedge(Wedge):
        pass

    class _SubArc(Arc):
        pass

    class _SubBbox(FancyBboxPatch):
        pass

    class _SubArrow(FancyArrowPatch):
        pass

    for p in (
        _SubRect((0.5, 0.5), 1.0, 1.0, facecolor="#2563eb"),
        _SubCircle((3.0, 3.0), 0.6, facecolor="#16a34a"),
        _SubEllipse((5.0, 5.0), 1.2, 0.6, facecolor="#f59e0b"),
        _SubPoly([(6.0, 1.0), (7.0, 1.0), (6.5, 2.0)], facecolor="#dc2626"),
        _SubRegPoly((8.0, 3.0), 5, radius=0.5, facecolor="#7c3aed"),
        _SubWedge((2.0, 7.0), 0.7, 0.0, 120.0, facecolor="#0284c7"),
        _SubArc((4.0, 7.0), 1.2, 0.8, theta1=0.0, theta2=180.0, edgecolor="#0f766e"),
        _SubBbox((6.0, 6.0), 1.5, 1.0, facecolor="#e2e8f0"),
        _SubArrow((1.0, 8.0), (4.0, 9.0), arrowstyle="->", color="#1e293b"),
    ):
        assert draw_patch(ax, p) is p

    # Duck-typed custom patch exposing only get_verts() + transformed
    class _VertsOnlyPatch:
        def get_verts(self) -> np.ndarray:
            return np.array([[0.1, 0.1], [0.2, 0.1], [0.15, 0.2]])

        def get_facecolor(self) -> str:
            return "#ec4899"

        def get_transform(self) -> object:
            return ax.transAxes

    vp = _VertsOnlyPatch()
    assert draw_artist(ax, vp) is vp

    # Matplotlib patches dispatched by class name + draw_artist for Line2D and arbitrary object
    mp_rect = mpatches.Rectangle((1.0, 1.0), 0.5, 0.5, facecolor="#22c55e")
    mp_circ = mpatches.Circle((2.0, 2.0), 0.3, facecolor="#3b82f6")
    mp_arc = mpatches.Arc(
        (3.0, 2.0), 0.8, 0.6, theta1=0, theta2=180, edgecolor="#ef4444"
    )
    mp_wedge = mpatches.Wedge((4.0, 2.0), 0.4, 0, 90, facecolor="#a855f7")
    mp_rpoly = mpatches.RegularPolygon((5.0, 2.0), 6, radius=0.3, facecolor="#14b8a6")
    for mp in (mp_rect, mp_circ, mp_arc, mp_wedge, mp_rpoly):
        assert draw_artist(ax, mp) is mp

    line = Line2D([0.2, 0.8], [0.8, 0.9], color="#0f172a", transform=ax.transAxes)
    assert draw_artist(ax, line) is line
    unknown_obj = type("Mystery", (), {"get_label": lambda self: "M"})()
    assert draw_artist(ax, unknown_obj) is unknown_obj

    # Curved & double-headed straight FancyArrowPatch synced via BOTH spec and handle paths
    arr_curved = FancyArrowPatch(
        (0.1, 0.2),
        (0.9, 0.8),
        connectionstyle="arc3,rad=0.25",
        arrowstyle="<->",
        transform=ax.transAxes,
        color="#dc2626",
    )
    arr_straight = FancyArrowPatch(
        (0.2, 0.9),
        (0.8, 0.1),
        arrowstyle="<->",
        transform=ax.transAxes,
        color="#2563eb",
    )
    ax.add_patch(arr_curved)
    ax.add_patch(arr_straight)

    # Trigger transformed scatter + patch sync & fancy arrow spec/handle sync
    ax.scatter([0.5], [0.5], transform=ax.transAxes, color="#16a34a")
    spec_doc = json.loads(fig._handle.to_json())
    assert sync_transformed_patches_in_spec(fig, spec_doc) in (True, False)
    assert sync_fancy_arrows_in_spec(fig, spec_doc) in (True, False)
    ax.format(xlim=(-2.0, 12.0), ylim=(-2.0, 12.0))
    spec_meta = json.loads(fig._handle.spec_meta_json())
    assert sync_fancy_arrows_in_handle(fig, spec_meta) in (True, False)

    svg = fig.to_svg()
    assert "#ec4899" in svg.lower() and "#dc2626" in svg.lower()
