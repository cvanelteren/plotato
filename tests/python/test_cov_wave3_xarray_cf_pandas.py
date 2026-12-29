"""Wave 3 behavioral tests for xarray CF metadata/units, accessor plotting, and pandas backend."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._pandas_backend_frame import (
    _resolve_color_for_col,
    _select_df_columns,
)
from plotato.pandas_backend import plot as plot_frame
from plotato._xarray_cf_units import (
    _analyze_cyclic_lon,
    _clean_cf_units,
    _detect_diverging,
    _extract_epsg_from_crs,
    _extract_grid_mapping,
    _humanize_cf_name,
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


def test_xarray_cf_units_crs_epsg_lon_and_diverging_helpers() -> None:
    """CF unit/CRS/EPSG/projection hint extractors handle rotated pole, polar, UTM, and edge cases."""
    assert _clean_cf_units("   ") is None
    assert _humanize_cf_name("   ") is None
    assert _clean_cf_units("m s-1") is not None

    # _extract_epsg_from_crs with callable to_epsg (valid + raising), dict mapping, and gm_attrs
    crs_ok = SimpleNamespace(to_epsg=lambda: 3857)
    assert _extract_epsg_from_crs(crs_ok, {}) == 3857
    crs_bad = SimpleNamespace(
        to_epsg=lambda: (_ for _ in ()).throw(RuntimeError("err"))
    )
    assert _extract_epsg_from_crs(crs_bad, {"epsg_code": "EPSG:3413"}) == 3413
    assert _extract_epsg_from_crs({"epsg": "not_int"}, {"epsg": "not_int"}) is None

    # _extract_grid_mapping with rotated_latitude_longitude, single standard_parallel, and EPSG hints
    da_rot = SimpleNamespace(
        attrs={
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_longitude": -162.0,
            "grid_north_pole_latitude": 39.25,
            "standard_parallel": "45.0",
        },
        coords={},
    )
    _gm, _crs, _epsg, _hint, proj_kw_rot = _extract_grid_mapping(da_rot)
    assert proj_kw_rot["pole_lon"] == pytest.approx(-162.0)
    assert proj_kw_rot["pole_lat"] == pytest.approx(39.25)

    for epsg_code, expected_proj in [
        (3857, "merc"),
        (3413, "npstere"),
        (3031, "spstere"),
        (32631, "tmerc"),
    ]:
        da_epsg = SimpleNamespace(
            attrs={},
            coords={"spatial_ref": SimpleNamespace(attrs={"epsg_code": epsg_code})},
        )
        _, _, _, proj_hint, _ = _extract_grid_mapping(da_epsg)
        assert proj_hint == expected_proj

    # Dataset lookup for grid_mapping variable
    da_ds = SimpleNamespace(attrs={"grid_mapping": "lambert_grid"}, coords={})
    ds_map = {
        "lambert_grid": SimpleNamespace(
            attrs={
                "grid_mapping_name": "lambert_conformal_conic",
                "standard_parallel": [33.0, 45.0],
            }
        )
    }
    _, _, _, _, proj_kw_ds = _extract_grid_mapping(da_ds, dataset=ds_map)
    assert proj_kw_ds["standard_parallels"] == (33.0, 45.0)

    # _analyze_cyclic_lon edge cases: short array, non-finite, non-cyclic 0..360
    assert _analyze_cyclic_lon(np.array([0.0, 90.0])) == (None, False, False)
    assert _analyze_cyclic_lon(np.array([0.0, np.nan, 180.0, 270.0])) == (
        None,
        False,
        False,
    )
    conv, is_360, is_cyc = _analyze_cyclic_lon(np.array([10.0, 20.0, 30.0, 40.0]))
    assert conv is not None and is_360 is False and is_cyc is False

    # _detect_diverging on all-NaN array
    assert _detect_diverging(
        np.array([np.nan, np.nan]),
        long_name=None,
        standard_name=None,
        var_name=None,
        units=None,
    ) == (False, None, None, None)


def test_xarray_accessor_1d_hue_2d_facet_and_hist() -> None:
    """xarray .plotato accessor handles 3D->hist default, 1D hue, and 2D row/col facet grids."""
    xr = pytest.importorskip("xarray")
    from plotato import _xarray_accessor_classes as _xr_acc

    missing = object()
    prev_da = xr.DataArray.__dict__.get("plotato", missing)
    prev_ds = xr.Dataset.__dict__.get("plotato", missing)
    prev_names = set(_xr_acc._REGISTERED_NAMES)
    try:
        plt.register_xarray_accessor()

        # 3D DataArray defaults to histogram
        da3 = xr.DataArray(
            np.linspace(-2.0, 2.0, 24).reshape(2, 3, 4),
            dims=["z", "y", "x"],
            name="anomaly",
        )
        ax_h = da3.plotato()
        svg_h = ax_h.figure.to_svg()
        assert svg_h.startswith("<svg") and "<rect" in svg_h

        # 2D DataArray with 1D line + hue
        da2 = xr.DataArray(
            np.array([[1.0, 2.0, 3.0], [3.0, 2.5, 4.0]]),
            dims=["scenario", "year"],
            coords={"scenario": ["Low", "High"], "year": [2020, 2021, 2022]},
            name="temp",
        )
        fig_l, ax_l = plt.subplots()
        da2.plotato.line(ax=ax_l, hue="scenario")
        svg_l = fig_l.to_svg()
        assert "Low" in svg_l or "High" in svg_l or "<path" in svg_l

        # 3D DataArray with row + col faceting (2x2)
        da_fac = xr.DataArray(
            np.arange(36.0).reshape(2, 2, 3, 3),
            dims=["model", "season", "lat", "lon"],
            coords={
                "model": ["A", "B"],
                "season": ["DJF", "JJA"],
                "lat": [-30.0, 0.0, 30.0],
                "lon": [-60.0, 0.0, 60.0],
            },
            name="sst",
        )
        fg_fig, _fg_axs = da_fac.plotato.pcolormesh(row="model", col="season")
        svg_fg = fg_fig.to_svg()
        assert "model = A" in svg_fg and "season = JJA" in svg_fg

        # Direct contour and scatter accessor without explicit ax
        da_c = xr.DataArray(
            np.outer(np.sin(np.linspace(0, 3, 8)), np.cos(np.linspace(0, 3, 8))),
            dims=["y", "x"],
            coords={"y": np.linspace(0, 1, 8), "x": np.linspace(0, 1, 8)},
        )
        m_c = da_c.plotato.contour(figsize=(4.0, 3.0))
        assert m_c is not None and m_c.vmin < m_c.vmax
    finally:
        if prev_da is missing:
            if "plotato" in xr.DataArray.__dict__:
                delattr(xr.DataArray, "plotato")
        else:
            setattr(xr.DataArray, "plotato", prev_da)
        if prev_ds is missing:
            if "plotato" in xr.Dataset.__dict__:
                delattr(xr.Dataset, "plotato")
        else:
            setattr(xr.Dataset, "plotato", prev_ds)
        _xr_acc._REGISTERED_NAMES.clear()
        _xr_acc._REGISTERED_NAMES.update(prev_names)


def test_pandas_backend_frame_all_kinds_and_options() -> None:
    """plot_frame covers barh, hist, kde, single/multi area, box, logx, datetime x, and invalid kind."""
    idx_dt = pd.date_range("2025-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "a": [1.0, 2.5, 3.0, 2.0, 4.5, 3.5],
            "b": [2.0, 1.5, 2.5, 3.0, 2.0, 4.0],
        },
        index=idx_dt,
    )
    assert _resolve_color_for_col("#111111", "a", 0) == "#111111"
    assert _select_df_columns(df, ["a", "b"], None) == ["a", "b"]

    # 1. barh with explicit width and colors
    fig1, ax1 = plt.subplots()
    plot_frame(df, kind="barh", ax=ax1, color=["#2563eb", "#dc2626"], width=0.6)
    assert "<rect" in fig1.to_svg()

    # 2. hist with bins + alpha + edgecolor
    fig2, ax2 = plt.subplots()
    plot_frame(df, kind="hist", ax=ax2, bins=5, alpha=0.6, edgecolor="#111111")
    assert "<rect" in fig2.to_svg()

    # 3. kde with bandwidth and alpha
    fig3, ax3 = plt.subplots()
    plot_frame(df, kind="kde", ax=ax3, alpha=0.7, bandwidth=0.5)
    assert "<path" in fig3.to_svg()

    # 4. single-series area and multi-series stacked area with datetime index
    fig4, ax4 = plt.subplots()
    plot_frame(df[["a"]], kind="area", ax=ax4, color="#16a34a", alpha=0.5)
    assert "<polygon" in fig4.to_svg() or "<path" in fig4.to_svg()

    fig5, ax5 = plt.subplots()
    plot_frame(df, kind="area", ax=ax5, color=["#2563eb", "#f59e0b"], stacked=True)
    assert "<polygon" in fig5.to_svg() or "<path" in fig5.to_svg()

    # 5. box plot with color list and alpha
    fig6, ax6 = plt.subplots()
    plot_frame(df, kind="box", ax=ax6, color=["#0ea5e9", "#f97316"], alpha=0.8)
    assert "<rect" in fig6.to_svg() or "<path" in fig6.to_svg()

    # 6. logx line plot on positive x
    df_pos = pd.DataFrame({"x": [1.0, 10.0, 100.0], "y": [2.0, 4.0, 8.0]})
    fig7, ax7 = plt.subplots()
    plot_frame(df_pos, x="x", y="y", kind="line", ax=ax7, logx=True)
    assert "<path" in fig7.to_svg()

    # 7. Invalid kind raises ValueError
    with pytest.raises(ValueError, match="hexbin_unknown"):
        plot_frame(df, kind="hexbin_unknown")
