"""Wave 3 long-tail behavioral tests for format locators, units, logicle scales, parametric, bed/choropleth, circular, display list, and QA."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._display_list import (
    DisplayList,
    _coerce_rect,
    _coerce_space,
    _json_points,
    _validate_cmd_list,
)
from plotato.recipes import CoordSpace, DisplayRect
from plotato._extra_bio_geo_bed import _extract_geo_rings
from plotato._scales_logicle import LogicleScale, Scale, _solve_logicle_d
from plotato.units import _fontsize_to_pt, arange, edges, edges2d, units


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


def test_axes_format_locators_fast_apply_and_limits() -> None:
    """Verify fast_apply bypasses, locator layout-bounds fallback, auto-invert xlim, and text/preamble."""
    fig, ax = plt.subplots()
    ax.plot([0.0, 2.0, 4.0, 6.0], [1.0, 3.0, 2.0, 5.0])
    called = {"inset": 0}
    ax._data_insets = [object()]
    ax._update_data_insets = lambda: called.__setitem__("inset", called["inset"] + 1)  # type: ignore[method-assign]
    ax.format(ylim=(0.0, 6.0))
    assert called["inset"] == 1
    ax._data_insets = []

    # Locators resolved from layout bounds without explicit xlim/ylim
    ax.format(
        xlocator=plt.Locator("multiple", 2.0), ylocator=plt.Locator("multiple", 2.0)
    )
    # Reversed xlim triggers auto-invert
    ax.format(xlim=(6.0, 0.0), text_mode="plain", typst_preamble="% header")
    assert ax._invert_x is True

    # Geo axes gridminor bypasses fast_apply
    fig_g, ax_g = plt.subplots(proj="merc")
    ax_g.format(gridminor=True)
    assert "<svg" in fig_g.to_svg()


def test_units_edges_and_logicle_scale_edges() -> None:
    """Verify units/arange/edges/edges2d validation and LogicleScale/Scale edge branches."""
    with pytest.raises(ValueError, match="Invalid fontsize"):
        _fontsize_to_pt(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid numeric units"):
        units(1.0, numeric="furlong")
    with pytest.raises(ValueError, match="Invalid destination units"):
        units(1.0, dest="furlong")
    with pytest.raises(ValueError, match="Invalid unit size"):
        units("not_a_size")
    with pytest.raises(ValueError, match="Invalid unit size"):
        units(object())  # type: ignore[arg-type]

    assert units("50%", width="4in", dest="in") == pytest.approx(2.0)
    assert units("25%", width=8.0, numeric="in", dest="in") == pytest.approx(2.0)
    assert units("12", numeric="pt", dest="pt") == pytest.approx(12.0)
    arr_u = units(np.array([1.0, 2.0]), numeric="in", dest="pt")
    assert isinstance(arr_u, np.ndarray) and arr_u.tolist() == pytest.approx(
        [72.0, 144.0]
    )
    tup_u = units((1.0, 2.0), numeric="in", dest="pt")
    assert isinstance(tup_u, tuple) and tup_u == pytest.approx((72.0, 144.0))

    with pytest.raises(ValueError, match="step must not be zero"):
        arange(0.0, 5.0, 0.0)
    with pytest.raises(ValueError, match="at least a 1D array"):
        edges(np.array(3.0))
    assert edges([]).size == 0
    assert edges([5.0]).tolist() == pytest.approx([4.5, 5.5])
    with pytest.raises(ValueError, match="expects a 2D array"):
        edges2d(np.ones(4))
    with pytest.raises(ValueError, match="requires shape >= \\(2, 2\\)"):
        edges2d(np.ones((1, 3)))

    # LogicleScale edge cases
    assert _solve_logicle_d(2.0, 0.0) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="must be finite"):
        LogicleScale(a=float("nan"))
    with pytest.raises((ValueError, OverflowError)):
        LogicleScale(m=400.0)

    ls = LogicleScale(t=262144.0, w=0.5, m=4.5, a=0.0)
    assert "LogicleScale(" in repr(ls)
    assert ls._eval_u(1000.0) == (float("inf"), float("inf"))
    assert ls._eval_u(-1000.0) == (float("-inf"), float("inf"))
    assert np.isnan(ls._forward_scalar(float("nan")))
    assert np.isfinite(ls._forward_scalar(1e305))
    assert np.isfinite(ls._forward_scalar(-1e305))
    assert np.isfinite(ls._forward_scalar(1e10))
    assert np.isfinite(ls._forward_scalar(-1e10))

    assert Scale(ls) is ls
    with pytest.raises(ValueError, match="Unknown scale name"):
        Scale("nonexistent_scale_xyz")
    with pytest.raises(TypeError, match="Scale expects"):
        Scale(123)  # type: ignore[arg-type]


def test_parametric_bed_choropleth_and_circular_network_branches(
    tmp_path: Path,
) -> None:
    """Verify parametric norms/categories, bed/choropleth inputs, and chord/parallel_coords/radar."""
    fig, axs = plt.subplots(nrows=2, ncols=3)
    t = np.linspace(0.0, 6.0, 12)
    x = np.cos(t)
    y = np.sin(t)
    # Parametric with scalar robust, diverging fair norm, DiscreteNorm boundaries, and categorical c with NaN
    axs[0, 0].parametric(
        x,
        y,
        c=np.linspace(-2.0, 4.0, 12),
        robust=95,
        norm=plt.Norm("diverging", vcenter=0.0),
    )
    axs[0, 1].parametric(x, y, c=np.linspace(1.0, 10.0, 12), norm="log")
    axs[0, 2].parametric(
        x,
        y,
        c=np.array([0.0, 0.0, 1.0, 1.0, np.nan, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, 2.0]),
        discrete=True,
    )

    # Empty bed early return
    assert axs[1, 0].bed([]) is axs[1, 0]

    # _extract_geo_rings shapes
    r2 = _extract_geo_rings(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]))
    r3 = _extract_geo_rings(np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]))
    r_nest = _extract_geo_rings([[[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]])
    assert (
        len(r2) == 1
        and len(r3) == 1
        and len(r_nest) == 1
        and _extract_geo_rings(123) == []
    )

    # Choropleth from inline GeoJSON file, GeoDataFrame-like object, colorbar="r", mismatch error
    gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "A", "val": 10.0},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
                },
            }
        ],
    }
    gj_path = tmp_path / "poly.geojson"
    gj_path.write_text(json.dumps(gj), encoding="utf-8")
    axs[1, 0].choropleth(str(gj_path), values=[10.0], colorbar="r")

    class FakeGeoDF:
        geometry = [np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]), []]

        def __getitem__(self, key: str) -> list[float]:
            assert key == "score"
            return [2.5, 5.0]

    axs[1, 1].choropleth(FakeGeoDF(), values="score")
    with pytest.raises(ValueError, match="geometries count"):
        axs[1, 1].choropleth(FakeGeoDF(), values=[1.0])

    # Chord with DataFrame index labels, empty matrix, invalid inner_radius
    df_ch = pd.DataFrame([[0, 2], [2, 0]], index=["N1", "N2"], columns=["N1", "N2"])
    axs[1, 2].chord(df_ch)
    assert axs[1, 2].chord(np.empty((0, 0))) is axs[1, 2]
    with pytest.raises(ValueError, match="inner_radius must be strictly less"):
        axs[1, 2].chord(df_ch, inner_radius=1.0, radius=0.9)

    assert "<svg" in fig.to_svg() and "N1" in fig.to_svg()

    # Parallel coords & radar branches
    fig2, axs2 = plt.subplots(ncols=2)
    df_pc = pd.DataFrame(
        {"f1": [1.0, 2.0, 3.0], "f2": [4.0, 5.0, 6.0], "cls": ["A", "B", "A"]}
    )
    axs2[0].parallel_coords(df_pc, groups="cls")
    axs2[0].parallel_coords(
        {"f1": [1.0, 2.0], "f2": [3.0, 4.0], "cls": ["X", "Y"]}, class_column="cls"
    )
    with pytest.raises(ValueError, match="2D array"):
        axs2[0].parallel_coords(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="group_ids length"):
        axs2[0].parallel_coords(np.ones((3, 2)), group_ids=[0, 1])
    with pytest.raises(ValueError, match="groups length"):
        axs2[0].parallel_coords(np.ones((3, 2)), groups=["A"])

    axs2[1].radar([[1.0, 2.0, 3.0]], grid_rings=4, vmax=5.0)
    axs2[1].radar([[1.0, 2.0, 3.0]], grid_interval_ratio=0.25)
    with pytest.raises(ValueError, match="1D/2D values"):
        axs2[1].radar(np.ones((2, 2, 2)))
    assert "<path" in fig2.to_svg()


def test_display_list_validation_and_figure_qa_type_guards() -> None:
    """Verify DisplayList coercion/validation and Figure QA check/simulate_cvd/cvd_preview type errors."""
    with pytest.raises(ValueError, match="Expected \\(N, 2\\)"):
        _json_points(np.ones((2, 3)))
    assert isinstance(_coerce_rect((0.0, 0.0, 1.0, 1.0)), DisplayRect)
    with pytest.raises(ValueError, match="4-tuple"):
        _coerce_rect((0.0, 1.0))
    assert _coerce_space(("points_offset", 2.0, 3.0)) == CoordSpace.points_offset(
        2.0, 3.0
    )
    with pytest.raises(ValueError, match="Unknown coordinate space"):
        _coerce_space("bad_space")
    with pytest.raises(ValueError, match="Invalid coordinate space"):
        _coerce_space(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="malformed command"):
        _validate_cmd_list([{"A": {}, "B": {}}])
    with pytest.raises(TypeError, match="body must be a dict"):
        _validate_cmd_list([{"Wedge": "bad"}])
    with pytest.raises(ValueError, match="inner_radius"):
        _validate_cmd_list([{"Wedge": {"radius": 1.0, "inner_radius": -1.0}}])
    with pytest.raises(ValueError, match="font_size_pt"):
        _validate_cmd_list([{"Text": {"style": {"font_size_pt": 0.0}}}])
    with pytest.raises(ValueError, match="raster rgba len"):
        _validate_cmd_list(
            [
                {
                    "Raster": {
                        "rect": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
                        "width": 2,
                        "height": 2,
                        "rgba": [0, 0],
                    }
                }
            ]
        )
    with pytest.raises(ValueError, match="stroke width_pt"):
        _validate_cmd_list([{"Line": {"stroke": {"width_pt": -1.0}}}])

    dl = DisplayList()
    with pytest.raises(ValueError, match="\\(H, W, 4\\)"):
        dl.raster((0, 0, 1, 1), np.zeros((2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Unknown raster interpolation"):
        dl.raster(
            (0, 0, 1, 1), np.zeros((2, 2, 4), dtype=np.uint8), interpolation="lanczos"
        )
    with pytest.raises(ValueError, match="limits must be finite"):
        dl.bounds_override((0.0, float("nan")), (0.0, 1.0))
    assert dl.exclude_from_bounds(True) is dl
    assert dl.to_dict()["exclude_from_bounds"] is True

    # Figure QA type guards & _preview_legend_slot(None)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    assert (
        fig._preview_legend_slot(("figure", None, None, None, None, None), None) is None
    )
    with pytest.raises(TypeError, match="journal must be"):
        fig.check(journal=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict must be a bool"):
        fig.check(strict="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cvd must be a bool"):
        fig.check(cvd="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cvd_severity must be"):
        fig.check(cvd_severity=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="min_font_pt must be"):
        fig.check(min_font_pt=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="min_contrast must be"):
        fig.check(min_contrast=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="min_series_contrast must be"):
        fig.check(min_series_contrast=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="min_cvd_delta_e must be"):
        fig.check(min_cvd_delta_e=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="kind must be a str"):
        fig.simulate_cvd(kind=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="severity must be a float"):
        fig.simulate_cvd(severity=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dpi must be a float"):
        fig.simulate_cvd(dpi=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="severity must be a float"):
        fig.cvd_preview(severity=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dpi must be a float"):
        fig.cvd_preview(dpi=True)  # type: ignore[arg-type]
