"""Wave 2 behavioral coverage for axes bbox/coercion/mappable helpers and format mixins."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._axes_helpers_bbox import (
    _Affine2D,
    _Bbox,
    _classify_transform,
    _CompositeTransform,
    _validate_transform_owner,
)
from plotato._axes_helpers_coercion import (
    _bilinear_sample_lonlat_grid,
    _coerce_fontsize_pt,
    _coerce_single_color,
    _color_obj_to_hex,
    _normalize_hatch,
    _normalize_spine_loc_for_rust,
    _normalize_tick_loc_for_rust,
    _normalize_tick_side_for_rust,
    _resolve_geo_color_arg,
    _slice_nd_plane,
)
from plotato._axes_helpers_mappable import (
    Mappable,
    _centers_to_edges,
    _compute_nice_ticks,
    _finite_minmax,
    _format_nice_tick,
    _normalize_linestyle_and_dashes,
    _parse_mpl_fmt,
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


def test_bbox_affine2d_composite_and_transform_classification() -> None:
    bb = _Bbox.from_extents(1.0, 2.0, 5.0, 6.0)
    bb2 = _Bbox.from_extents(1.0, 2.0, 5.0, 6.0)
    assert bb == bb2
    assert (bb == "not-a-bbox") is False
    assert "_Bbox" in repr(bb)
    assert bb.xmin == 1.0 and bb.xmax == 5.0 and bb.ymin == 2.0 and bb.ymax == 6.0

    # Affine2D operations, composition, inversion, and error path
    with pytest.raises(ValueError, match="shape"):
        _Affine2D(np.eye(2))
    af = (
        _Affine2D()
        .translate(2.0, 3.0)
        .scale(2.0, 3.0)
        .rotate_deg_around(0.0, 0.0, 90.0)
    )
    pt = af.transform_point((1.0, 0.0))
    back = af.inverted().transform_point(pt)
    assert np.allclose(back, [1.0, 0.0], atol=1e-9)
    tb = af.transform_bbox(bb)
    assert isinstance(tb, _Bbox)
    assert "_Affine2D" in repr(af)

    # __add__ and __radd__ with _Affine2D, matrix-providing object, and generic transform
    af2 = _Affine2D().translate(1.0, -1.0)
    comb = af + af2
    assert isinstance(comb, _Affine2D)

    class _MatShim:
        def get_matrix(self) -> np.ndarray:
            return np.eye(3)

    assert isinstance(af + _MatShim(), _Affine2D)
    assert isinstance(_MatShim() + af, _Affine2D)

    class _CustomTf:
        def transform(self, vals):
            return np.asarray(vals, dtype=np.float64) + 10.0

        def inverted(self):
            return self

    comp1 = af + _CustomTf()
    comp2 = _CustomTf() + af
    assert isinstance(comp1, _CompositeTransform)
    assert isinstance(comp2, _CompositeTransform)
    assert comp1.transform_point((0.0, 0.0)).shape == (2,)
    assert isinstance(comp1.inverted(), _CompositeTransform)
    assert isinstance(comp1 + _CustomTf(), _CompositeTransform)
    assert af.clear().get_matrix()[0, 0] == pytest.approx(1.0)

    # Transform classification & cross-figure owner validation
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    assert _classify_transform(None) == ("data", None)
    assert _classify_transform("data") == ("data", None)
    assert _classify_transform("axes fraction") == ("axes", None)
    assert _classify_transform("fig") == ("figure", None)
    assert _classify_transform("xaxis transform") == ("xaxis", None)
    assert _classify_transform("yaxis transform") == ("yaxis", None)
    assert _classify_transform("unknown") == (None, None)
    assert _classify_transform(ax1.transAxes, target_ax=ax1) == ("axes", ax1)
    assert _classify_transform(ax1.transData, target_ax=ax1) == ("data", ax1)
    assert _classify_transform(fig1.transFigure, target_fig=fig1) == ("figure", fig1)
    with pytest.raises(ValueError, match="different Figure"):
        _validate_transform_owner("axes", ax2, target_ax=ax1)
    with pytest.raises(ValueError, match="different Figure"):
        _validate_transform_owner("figure", fig2, target_fig=fig1)


def test_axes_coercion_helpers_hatch_color_ticks_slice_and_bilinear() -> None:
    # Hatch normalization
    assert _normalize_hatch(None) is None
    assert _normalize_hatch("none") is None
    assert _normalize_hatch("//") == "//"
    assert _normalize_hatch("***") == "+++"
    assert _normalize_hatch("z/") == "/"
    assert _normalize_hatch("???") == "/"

    # Fontsize, color objects, geo color args, single color coercion
    assert _coerce_fontsize_pt("xx-small") == 6.0
    assert _coerce_fontsize_pt("med-large") == 12.0
    assert _color_obj_to_hex(None) is None
    assert _color_obj_to_hex("#123456") == "#123456"
    assert _color_obj_to_hex({"r": 1.0, "g": 0.0, "b": 0.0, "a": 0.5}).startswith(
        "#ff0000"
    )
    assert _resolve_geo_color_arg(True, None, "#abc") == "#abc"
    assert _resolve_geo_color_arg(False, None, "#abc") == "none"
    assert _resolve_geo_color_arg("#112233", None, "#abc") == "#112233"
    assert _resolve_geo_color_arg(True, "#445566", "#abc") == "#445566"

    assert _coerce_single_color(None) is None
    assert _coerce_single_color(np.array([1.0, 0.0, 0.0])) == "#ff0000"
    assert _coerce_single_color(np.array([[0.0, 1.0, 0.0, 0.5]])).startswith("#00ff00")
    assert _coerce_single_color((0.0, 0.0, 1.0)) == "#0000ff"
    assert _coerce_single_color(["#2563eb", "#dc2626"]) == "#2563eb"

    # Spine & tick locations
    assert _normalize_spine_loc_for_rust(("data", 0.0)) == "zero"
    assert _normalize_spine_loc_for_rust(("axes", 0.5)) == "center"
    assert _normalize_spine_loc_for_rust(("data", 5.0)) is None
    assert _normalize_spine_loc_for_rust("off") == "neither"
    assert _normalize_tick_side_for_rust("t", "x") == "top"
    assert _normalize_tick_side_for_rust("r", "y") == "right"
    assert _normalize_tick_side_for_rust(True, "x") is None
    assert _normalize_tick_loc_for_rust(False, "x") == "neither"
    assert _normalize_tick_loc_for_rust(True, "y") == "left"
    assert _normalize_tick_loc_for_rust("both", "x") == "both"
    assert _normalize_tick_loc_for_rust("top", "x") == "top"
    assert _normalize_tick_loc_for_rust("right", "y") == "right"
    assert _normalize_tick_loc_for_rust("invalid", "x") is None

    # ND plane slicing (Astropy FITS order)
    cube = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    p_xy = _slice_nd_plane(cube, ("x", "y", 1))
    assert p_xy.shape == (3, 4)
    p_yx = _slice_nd_plane(cube, ("y", "x", 0))
    assert p_yx.shape == (4, 3)
    with pytest.raises(ValueError, match="slices length"):
        _slice_nd_plane(cube, ("x", "y"))
    with pytest.raises(ValueError, match="slices entries"):
        _slice_nd_plane(cube, ("x", "z", 0))
    with pytest.raises(ValueError, match="exactly one"):
        _slice_nd_plane(cube, ("x", "x", 0))

    # Bilinear lon/lat grid sampling (descending axes, 360-deg wrap, out-of-range)
    x_desc = np.array([180.0, 90.0, 0.0, -90.0, -180.0])
    y_desc = np.array([60.0, 0.0, -60.0])
    z = np.arange(15, dtype=np.float64).reshape(3, 5)
    vals = _bilinear_sample_lonlat_grid(
        x_desc, y_desc, z, np.array([0.0, 360.0]), np.array([0.0, 90.0])
    )
    assert np.isfinite(vals[0]) and np.isnan(vals[1])
    tiny = _bilinear_sample_lonlat_grid(
        np.array([0.0]),
        np.array([0.0]),
        np.zeros((1, 1)),
        np.array([0.0]),
        np.array([0.0]),
    )
    assert np.isnan(tiny[0])


def test_mappable_helpers_linestyle_fmt_and_nice_ticks() -> None:
    m = Mappable(
        colormap="viridis",
        vmin=0.0,
        vmax=10.0,
        axes_id=0,
        array=np.array([1.0, 5.0, 9.0]),
        edgecolors=np.array([[1.0, 0.0, 0.0, 1.0]]),
        sizes=np.array([16.0, 64.0]),
    )
    assert m.lines == []
    assert m.set_path_effects(["stroke"]) is m
    assert m.get_path_effects() == ["stroke"]
    assert m.get_clim() == (0.0, 10.0)
    assert m.get_cmap().name.lower() == "viridis"
    assert m.get_array() is not None and m.get_array().shape == (3,)
    assert m.get_edgecolors().shape == (1, 4)
    assert np.allclose(m.get_sizes(), [16.0, 64.0])
    assert "Mappable(" in repr(m)

    m_empty = Mappable(colormap="plasma", vmin=0.0, vmax=1.0, axes_id=0)
    assert m_empty.get_edgecolors().shape == (0, 4)
    assert np.allclose(m_empty.get_sizes(), [36.0])

    assert _finite_minmax([np.nan, np.inf]) == (0.0, 1.0)
    assert _parse_mpl_fmt("") == (None, None, None)
    assert _parse_mpl_fmt("none") == (None, None, "none")
    c0, mk0, ls0 = _parse_mpl_fmt("C0o--")
    assert c0 is not None and mk0 == "o" and ls0 == "--"
    assert _parse_mpl_fmt("rs-.") == ("r", "s", "-.")

    assert _normalize_linestyle_and_dashes((2.0, [4.0, 2.0])) == ("-", [4.0, 2.0], 2.0)
    assert _normalize_linestyle_and_dashes((0.0, ())) == ("-", None, None)
    assert _normalize_linestyle_and_dashes([]) == ("-", None, None)
    assert _normalize_linestyle_and_dashes([5.0, 2.0]) == ("-", [5.0, 2.0], 0.0)
    assert _normalize_linestyle_and_dashes("-", dashes=(1.0, [3.0, 1.0])) == (
        "-",
        [3.0, 1.0],
        1.0,
    )
    assert _normalize_linestyle_and_dashes("--", dashes=[None, None]) == (
        "-",
        None,
        None,
    )
    assert _normalize_linestyle_and_dashes("-", dashes=[6.0, 3.0]) == (
        "-",
        [6.0, 3.0],
        0.0,
    )

    assert np.allclose(_centers_to_edges(np.array([])), [0.0, 1.0])
    assert np.allclose(_centers_to_edges(np.array([5.0])), [4.5, 5.5])
    assert np.allclose(
        _centers_to_edges(np.array([1.0, 2.0, 3.0])), [0.5, 1.5, 2.5, 3.5]
    )

    assert _compute_nice_ticks(np.nan, 1.0) == ([0.0, 1.0], 1.0)
    assert _compute_nice_ticks(3.0, 3.0) == ([3.0], 1.0)
    ticks_25, step_25 = _compute_nice_ticks(10.0, 0.0, target_count=5)
    assert step_25 == pytest.approx(2.5) and len(ticks_25) >= 4
    assert _format_nice_tick(1e-15, 1.0) == "0"
    assert "e" in _format_nice_tick(1e6, 1e5).lower()
    assert _format_nice_tick(2.5, 2.5) == "2.5"
    assert _format_nice_tick(1.25, 0.25) == "1.25"


def test_axes_format_titles_setters_and_projection_mixins() -> None:
    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    ax0, ax1 = axs[0], axs[1]
    ax0.plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0], color="#2563eb")
    ax0.set_prop_cycle(["#dc2626", "#16a34a"])
    ax0.plot([0.0, 1.0, 2.0], [2.0, 1.0, 3.0])

    # Titles, titleloc corner mapping, abc styles, extra format meta, invalid kwarg error
    ax0.format(
        title="Corner Title",
        titleloc="ul",
        ltitle="LeftT",
        rtitle="RightT",
        lrtitle="LowerR",
        abc=True,
        abcstyle="a)",
        titleabove=True,
        abcpad=4.0,
        labelweight="bold",
        inlinelabels=True,
        xminorlocator=0.25,
        yminorlocator=0.5,
    )
    assert ax0._format_meta["titleabove"] is True
    assert ax0._format_meta["labelweight"] == "bold"
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        ax0.format(nonexistent_format_kwarg_xyz=123)  # type: ignore[call-arg]

    # Setters: set_title (left/right/center), set_xlabel/ylabel, set_xlim/ylim (inverted & scalar)
    ax1.set_title(
        "Left Aligned", loc="left", pad=4.0, fontweight="bold", color="#0f172a"
    )
    assert ax1.get_title(loc="left") == "Left Aligned"
    ax1.set_title("Center Title", loc="center")
    assert ax1.get_title() == "Center Title"
    ax1.set_xlabel("X Axis ($x$)", labelpad=4.0, fontsize=10.0, color="#1e293b")
    ax1.set_ylabel("Y Axis ($y$)", labelpad=4.0, fontsize=10.0, color="#1e293b")
    ax1.set_xlim(10.0, 0.0)
    ax1.set_ylim(bottom=5.0, top=-5.0)
    assert ax1.get_xlim()[0] > ax1.get_xlim()[1]
    assert ax1.get_ylim()[0] > ax1.get_ylim()[1]

    # Geo warning on non-geo axes
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax1.format(coast=True)
    assert any("non-geographic" in str(w.message) for w in caught)

    # Geo projection gridliner sync (labels/lonlabels/latlabels) + Globe3D formatting
    fig_geo, axs_geo = plt.subplots(
        ncols=2, proj=["eqearth", "globe"], figsize=(7.0, 3.2)
    )
    axs_geo[0].format(
        coast=True,
        borders=True,
        land="#e2e8f0",
        ocean="#dbeafe",
        lonlim=(-120.0, 120.0),
        latlim=(-60.0, 60.0),
        lonlocator=60.0,
        latlocator=30.0,
        labels="both",
        lonlabels="top",
        latlabels="right",
    )
    axs_geo[0].format(lonlabels="both", latlabels="both")
    axs_geo[0].format(lonlabels=False, latlabels=False)
    axs_geo[1].format(
        coast=True,
        borders=True,
        rivers=True,
        longrid=True,
        latgrid=True,
        ocean="#bae6fd",
        land="#dcfce7",
    )
    svg_geo = fig_geo.to_svg()
    assert "<path" in svg_geo and "#dbeafe" in svg_geo

    # 3D zlabel setter
    fig3, ax3 = plt.subplots(proj="3d", figsize=(3.5, 3.0))
    ax3.plot3d([0.0, 1.0, 2.0], [0.0, 1.0, 0.5], [0.0, 0.5, 1.0])
    ax3.set_zlabel("Elevation ($z$)")
    assert "Elevation" in fig3.to_svg()
    assert "Corner Title" in fig.to_svg() and "Left Aligned" in fig.to_svg()
