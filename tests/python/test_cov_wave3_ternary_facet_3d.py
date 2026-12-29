"""Wave 3 behavioral tests for ternary, FacetGrid extraction/core, and 3D contour3d/voxels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import plotato as plt
from plotato._facet_extract import (
    _category_key,
    _extract_table,
    _is_column_key,
    _is_missing_scalar,
    _missing_mask,
    _normalize_1d_array,
    _to_numeric_plot_array,
    _to_python_scalar,
    _validate_column_lengths,
)
from plotato._plot3d_voxels import _marching_squares, contour3d, voxels
from plotato.facet import FacetGrid
from plotato.ternary import (
    _fmt_tick,
    barycentric_to_cartesian,
    init_ternary_axes,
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


def test_ternary_init_grid_ticks_labels_and_unnormalized_coords() -> None:
    """init_ternary_axes draws full grid, tick marks, labels, and handles non-unit barycentric sums."""
    x, y = barycentric_to_cartesian([50.0, 0.0], [25.0, 0.0], [25.0, 0.0], scale=None)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    assert _fmt_tick(20.0, 100.0) == "20"
    assert _fmt_tick(0.25, 1.0) == "0.25"

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    init_ternary_axes(
        ax,
        scale=100.0,
        nticks=5,
        grid=True,
        show_ticks=True,
        tlabel="SiO2 (%)",
        llabel="Al2O3 (%)",
        rlabel="FeO (%)",
    )
    sx, sy = barycentric_to_cartesian(
        [60.0, 20.0, 35.0], [20.0, 50.0, 35.0], [20.0, 30.0, 30.0], scale=100.0
    )
    ax.scatter(sx, sy, color="#dc2626")
    svg = fig.to_svg()
    assert "SiO2 (%)" in svg and "Al2O3 (%)" in svg and "FeO (%)" in svg
    assert "20" in svg and "60" in svg


def test_facet_extract_helpers_and_facet_grid_core_options() -> None:
    """FacetGrid extraction helpers and FacetGrid cover masked/timedelta/pyarrow/NA dropna and legend meta."""
    assert _is_missing_scalar(np.timedelta64("NaT")) is True
    assert _missing_mask(np.array([])).size == 0
    ma_f = np.ma.array([1.0, 2.0], mask=[False, True])
    assert np.isnan(_normalize_1d_array(ma_f)[1])
    ma_clean = np.ma.array([1.0, 2.0], mask=[False, False])
    np.testing.assert_allclose(_normalize_1d_array(ma_clean), [1.0, 2.0])
    ma_dt = np.ma.array(
        np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
        mask=[False, True],
    )
    assert np.isnat(_normalize_1d_array(ma_dt)[1])
    ma_td = np.ma.array(np.array([1, 2], dtype="timedelta64[D]"), mask=[False, True])
    assert np.isnat(_normalize_1d_array(ma_td)[1])
    assert _missing_mask(ma_f).tolist() == [False, True]

    assert _to_python_scalar(np.float64(np.nan)) == "NaN"
    assert _to_python_scalar(np.int64(7)) == 7
    assert _category_key(None) == "NaN"
    assert _to_numeric_plot_array(np.array(["a", "b"])).tolist() == ["a", "b"]
    assert _is_column_key([1, 2], {"a": 1}) is False

    with pytest.raises(TypeError):
        _extract_table(None, [])
    with pytest.raises(ValueError):
        _validate_column_lengths({})
    with pytest.raises(KeyError):
        _extract_table(pd.DataFrame({"a": [1]}), ["missing"])
    with pytest.raises(KeyError):
        _extract_table(pa.table({"a": [1]}), ["missing"])

    # FacetGrid with PyArrow table, dropna=False (NA rows/cols), figsize/aspect/subplot_kw, and legend meta
    tbl = pa.table(
        {
            "x": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            "y": [1.0, 3.0, 2.0, 4.0, 1.5, 2.5],
            "r": ["R1", "R1", None, None, "R1", "R1"],
            "c": ["C1", "C1", "C1", "C1", None, None],
            "h": ["H1", "H2", "H1", "H2", "H1", "H2"],
        }
    )
    fg = FacetGrid(
        tbl,
        row="r",
        col="c",
        hue="h",
        dropna=False,
        figsize=(6.0, 4.5),
        aspect=1.2,
        subplot_kw={"grid": True},
    )
    fg.map_dataframe(
        lambda data, **kw: plt.Axes.plot(
            kw.pop("ax", None) or fg.axes[0],
            data["x"].to_pylist(),
            data["y"].to_pylist(),
            marker="o",
            ls="--",
            alpha=0.8,
            color="#2563eb",
        )
    )
    # Also exercise _update_legend_meta directly with marker, ls, alpha, and color
    fg._update_legend_meta(
        "plot", {"marker": "s", "ls": ":", "alpha": "0.7", "color": "#dc2626"}
    )
    assert (
        fg._legend_marker == "s"
        and fg._legend_linestyle == ":"
        and fg._legend_color_override == "#dc2626"
    )

    # FacetGrid with all-NaN row raises ValueError when dropna=True
    with pytest.raises(ValueError):
        FacetGrid(pd.DataFrame({"x": [1, 2], "r": [None, None]}), row="r", dropna=True)
    with pytest.raises(ValueError):
        FacetGrid(pd.DataFrame({"x": [1, 2], "c": [None, None]}), col="c", dropna=True)
    assert fg.fig.to_svg().startswith("<svg")


def test_facet_grid_xarray_dataset_extraction() -> None:
    """FacetGrid handles xarray Dataset columns, missing variable errors, and empty Dataset error."""
    xr = pytest.importorskip("xarray")

    empty_ds = xr.Dataset()
    with pytest.raises(ValueError, match="empty"):
        FacetGrid(empty_ds)

    ds = xr.Dataset(
        {"val": (("grp", "t"), np.array([[1.0, 2.0], [3.0, 4.0]]))},
        coords={"grp": ["G1", "G2"], "t": [0.0, 1.0]},
    )
    fg = FacetGrid(ds, col="grp", axwidth=2.5, axheight=2.0)
    fg.map(plt.Axes.plot, "t", "val")
    svg_fg = fg.fig.to_svg()
    assert (
        svg_fg.startswith("<svg")
        and "<path" in svg_fg
        and "G1" in svg_fg
        and "G2" in svg_fg
    )
    with pytest.raises(KeyError):
        fg._rebind_xarray_columns(["nonexistent_var"])


def test_plot3d_marching_squares_contour3d_and_voxels() -> None:
    """_marching_squares, contour3d, and voxels cover saddle cases 5/10, 1D grids, RGB colors, and errors."""
    # Too-small grid returns empty
    assert (
        _marching_squares(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)), 0.5)
        == []
    )

    # Saddle cases 5 and 10 (checkerboard) + no-crossing level
    X2, Y2 = np.meshgrid([0.0, 1.0], [0.0, 1.0])
    Z_c5 = np.array([[1.0, 0.0], [0.0, 1.0]])
    Z_c10 = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert len(_marching_squares(X2, Y2, Z_c5, 0.5)) >= 1
    assert len(_marching_squares(X2, Y2, Z_c10, 0.5)) >= 1
    assert _marching_squares(X2, Y2, Z_c5, 5.0) == []

    # contour3d with 1D x/y, explicit levels array, constant Z, and validation errors
    fig, ax = plt.subplots(proj="3d", figsize=(5.0, 4.2))
    x1 = np.linspace(-1.0, 1.0, 6)
    y1 = np.linspace(-1.0, 1.0, 5)
    Xg, Yg = np.meshgrid(x1, y1)
    Zg = Xg**2 - Yg**2
    contour3d(ax, x1, y1, Zg, levels=[-0.5, 0.0, 0.5], zdir="z")
    contour3d(ax, Xg, Yg, np.ones_like(Zg), levels=3, zdir="x")
    with pytest.raises(ValueError):
        contour3d(ax, x1, y1, np.zeros((1, 5)))
    with pytest.raises(ValueError):
        contour3d(ax, x1[:3], y1, Zg)
    with pytest.raises(ValueError):
        contour3d(ax, Xg[:2, :2], Yg, Zg)
    with pytest.raises(ValueError, match="zdir"):
        contour3d(ax, Xg, Yg, Zg, zdir="w")

    # voxels: empty filled no-op, single color, 4D numeric RGB array, invalid ndim/facecolors errors
    fig_v, ax_v = plt.subplots(proj="3d", figsize=(4.8, 4.0))
    assert voxels(ax_v, np.zeros((2, 2, 2), dtype=bool)) is ax_v
    filled = np.zeros((2, 2, 2), dtype=bool)
    filled[0, 0, 0] = True
    filled[1, 1, 1] = True
    voxels(ax_v, filled, facecolors="#2563eb")
    rgb_fc = np.full((2, 2, 2, 3), 0.4, dtype=float)
    voxels(ax_v, filled, facecolors=rgb_fc)
    with pytest.raises(ValueError):
        voxels(ax_v, np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        voxels(ax_v, filled, facecolors=np.zeros((2, 2)))

    assert fig.to_svg().startswith("<svg") and fig_v.to_svg().startswith("<svg")
