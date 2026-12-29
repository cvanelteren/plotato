"""Wave 1 behavioral tests for pandas backend frame helpers and xarray accessor/CF units."""

from __future__ import annotations

from types import SimpleNamespace

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import plotato as plt
from plotato._pandas_backend_frame import (
    _apply_common_formatting,
    _extract_x_values,
    _is_non_numeric_labels,
    _plot_single_axes,
    _resolve_color_for_col,
    _resolve_layout,
    _select_df_columns,
)
from plotato._xarray_accessor_plot import (
    _SimpleDataArray,
    _coord_values,
    _fmt_facet_val,
    _select_dim,
    xarray_plot,
)
from plotato._xarray_cf_units import (
    _cftime_to_fractional_year,
    _clean_cf_units,
    _detect_coord_role,
    _extract_epsg_from_crs,
    _extract_grid_mapping,
    _format_cftime_label,
    _is_cftime_scalar,
    _is_leap_year,
    _month_lengths,
    format_cf_label,
)


class TestPandasBackendFrame:
    def test_layout_color_column_selection_and_formatting(self) -> None:
        assert _resolve_layout(4, None) == (4, 1)
        assert _resolve_layout(5, (-1, 2)) == (3, 2)
        assert _resolve_layout(5, (2, -1)) == (2, 3)
        assert _resolve_layout(4, (2, 2)) == (2, 2)
        for bad in [(1,), (-1, -1), (-1, 0), (0, -1), (0, 2)]:
            with pytest.raises(ValueError):
                _resolve_layout(4, bad)  # type: ignore[arg-type]

        assert _resolve_color_for_col(None, "a", 0) is None
        assert _resolve_color_for_col("#ff0000", "a", 0) == "#ff0000"
        assert _resolve_color_for_col({"a": "#00ff00"}, "a", 0) == "#00ff00"
        assert _resolve_color_for_col({"1": "#0000ff"}, 1, 0) == "#0000ff"
        assert _resolve_color_for_col({"other": "#111"}, "a", 0) is None
        assert _resolve_color_for_col([], "a", 0) is None
        assert _resolve_color_for_col(["#111", "#222"], "a", 3) == "#222"

        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0],
                "y1": [4.0, 5.0, 6.0],
                "y2": [7.0, 8.0, 9.0],
                "tag": ["a", "b", "c"],
            }
        )
        assert _select_df_columns(df, x="x") == ["y1", "y2"]
        assert _select_df_columns(df, y="y1") == ["y1"]
        assert _select_df_columns(df, y=1) == ["y1"]
        assert _select_df_columns(df, y=["y1", 2]) == ["y1", "y2"]
        with pytest.raises(KeyError):
            _select_df_columns(df, y="nope")
        with pytest.raises(KeyError):
            _select_df_columns(df, y=["y1", "nope"])

        xv, xname = _extract_x_values(df, x="x")
        assert xname == "x" and np.allclose(xv, [1.0, 2.0, 3.0])
        xv2, xname2 = _extract_x_values(df, x=0)
        assert xname2 == "x" and xv2.size == 3
        with pytest.raises(KeyError):
            _extract_x_values(df, x="nope")
        xv_s, _ = _extract_x_values(
            pd.Series([1.0, 2.0], index=pd.Index([10, 20], name="t"))
        )
        assert np.allclose(xv_s, [10, 20])
        xv_raw, _ = _extract_x_values(np.array([5.0, 6.0]))
        assert np.allclose(xv_raw, [0.0, 1.0])

        assert _is_non_numeric_labels(np.array(["a", "b"])) is True
        assert _is_non_numeric_labels(np.array([None, "a"], dtype=object)) is True
        assert _is_non_numeric_labels(np.array([1, 2], dtype=object)) is False

        fig, ax = plt.subplots()
        ax.plot([1.0, 2.0, 3.0], [1.0, 4.0, 9.0], label="S")
        _apply_common_formatting(
            ax,
            title="T",
            xlabel="X",
            ylabel="Y",
            xlim=(0.5, 3.5),
            ylim=(0.5, 10.0),
            legend="ul",
            grid=True,
            loglog=True,
            xticks=[1.0, 2.0, 3.0],
            yticks=[1.0, 5.0, 10.0],
            rot=30.0,
        )
        assert "T" in fig.to_svg()

    def test_plot_single_axes_all_kinds(self) -> None:
        x_cat = np.array(["A", "B", "C"])
        s1 = ("S1", np.array([2.0, -1.0, 3.0]))
        s2 = ("S2", np.array([1.0, 2.0, -1.5]))

        # line, bar (single, stacked, dodged), barh (stacked, dodged)
        for kind, stacked, items in [
            ("line", False, [s1, s2]),
            ("bar", False, [s1]),
            ("bar", True, [s1, s2]),
            ("bar", False, [s1, s2]),
            ("barh", True, [s1, s2]),
            ("barh", False, [s1, s2]),
        ]:
            fig, ax = plt.subplots()
            show_leg = _plot_single_axes(
                ax,
                kind,
                items,
                x_cat,
                color=["#2563eb", "#dc2626"],
                alpha=0.8,
                stacked=stacked,
                extra={"lw": 1.5},
            )
            assert show_leg == (len(items) > 1)
            assert "<svg" in fig.to_svg()

        # hist (single, multi unstacked with colors, multi stacked with colors), box, kde
        rng = np.random.default_rng(7)
        h1 = ("H1", rng.normal(0.0, 1.0, 40))
        h2 = ("H2", rng.normal(1.5, 1.0, 40))
        for kind, stacked, items, col in [
            ("hist", False, [h1], "#2563eb"),
            ("hist", False, [h1, h2], ["#2563eb", "#dc2626"]),
            ("hist", True, [h1, h2], ["#2563eb", None]),
            ("box", False, [h1, h2], "#0f766e"),
            ("kde", False, [h1, h2], ["#2563eb", "#dc2626"]),
        ]:
            fig, ax = plt.subplots()
            _plot_single_axes(
                ax,
                kind,
                items,
                np.arange(40, dtype=np.float64),
                color=col,
                stacked=stacked,
                bins=8,
                extra={"bw_method": 0.4},
            )
            assert "<svg" in fig.to_svg()


class TestXarrayAccessorAndCfUnits:
    def test_xarray_plot_single_dataset_and_facets(self) -> None:
        # Duck-typed _SimpleDataArray & helpers
        sda = _SimpleDataArray(
            np.arange(12.0).reshape(3, 4),
            dims=("row", "x"),
            coords={"row": np.array([1.0, 2.0, 3.0]), "x": np.arange(4.0)},
            attrs={"long_name": "Signal", "units": "mV"},
            name="sig",
        )
        assert sda.ndim == 2 and sda.shape == (3, 4)
        assert _coord_values(sda, "row") == [1.0, 2.0, 3.0]
        assert _select_dim(sda, {"row": 1}).shape == (4,)
        with pytest.raises(KeyError):
            _coord_values(sda, "missing")
        assert _fmt_facet_val(2.5) == "2.5"
        assert _fmt_facet_val(np.datetime64("2025-03-04")) == "2025-03-04"

        # 1D, 2D, 3D DataArray kinds
        da1 = xr.DataArray(
            [1.0, 3.0, 2.0],
            dims=("t",),
            coords={"t": [0.0, 1.0, 2.0]},
            attrs={"long_name": "Flux", "units": "W m-2"},
        )
        da2 = xr.DataArray(
            np.arange(12.0).reshape(3, 4),
            dims=("y", "x"),
            coords={"y": [0.0, 1.0, 2.0], "x": [0.0, 1.0, 2.0, 3.0]},
            attrs={"long_name": "Field", "units": "K"},
        )
        da3 = xr.DataArray(
            np.arange(24.0).reshape(3, 2, 4),
            dims=("panel", "y", "x"),
            coords={
                "panel": ["P1", "P2", "P3"],
                "y": [0.0, 1.0],
                "x": [0.0, 1.0, 2.0, 3.0],
            },
            attrs={"long_name": "Temp", "units": "K"},
        )

        fig1, ax1 = plt.subplots()
        xarray_plot(da1, kind="scatter", ax=ax1)
        xarray_plot(da1, kind="hist", ax=ax1)
        assert "<svg" in fig1.to_svg()

        for kind in ("imshow", "contour", "contourf", "pcolormesh"):
            fig2, ax2 = plt.subplots()
            m = xarray_plot(da2, kind=kind, ax=ax2)
            assert m is not None and "<svg" in fig2.to_svg()

        with pytest.raises(ValueError):
            xarray_plot(da2, kind="invalid_kind", ax=ax1)
        with pytest.raises(TypeError):
            xarray_plot([1, 2, 3])

        # Faceted with col_wrap (3 panels -> 2x2 with 1 blank hidden cell)
        fig_f, axs_f = xarray_plot(da3, col="panel", col_wrap=2, figsize=(6.0, 4.0))
        assert "<svg" in fig_f.to_svg() and len(axs_f) == 4

        # Dataset plotting (default var, explicit y, explicit x+y line/scatter, empty error, bad kind error)
        ds = xr.Dataset(
            {
                "temp": (("t",), [10.0, 12.0, 15.0]),
                "pres": (("t",), [1000.0, 1005.0, 1010.0]),
            },
            coords={"t": [0.0, 1.0, 2.0]},
        )
        fig_ds, ax_ds = plt.subplots()
        xarray_plot(ds, ax=ax_ds)
        xarray_plot(ds, y="pres", ax=ax_ds)
        xarray_plot(ds, x="temp", y="pres", kind="line", ax=ax_ds)
        xarray_plot(ds, x="temp", y="pres", kind="scatter", ax=ax_ds)
        assert "<svg" in fig_ds.to_svg()
        with pytest.raises(ValueError):
            xarray_plot(xr.Dataset())
        with pytest.raises(ValueError):
            xarray_plot(ds, x="temp", y="pres", kind="contour", ax=ax_ds)

    def test_cf_units_cftime_and_grid_mapping_helpers(self) -> None:
        assert _clean_cf_units(None) is None
        assert _clean_cf_units("1") is None
        assert _clean_cf_units("W\u00b7m-2") == "W m-2"
        assert (
            format_cf_label({"standard_name": "air_temperature", "units": "K"})
            == "Air temperature (K)"
        )
        assert format_cf_label({"units": "m s-1"}) == "(m s-1)"
        assert format_cf_label({}) is None

        # cftime calendar helpers
        cf = cftime.Datetime360Day(2024, 6, 15, 12, 0, 0)
        assert _is_cftime_scalar(cf) is True
        assert _is_cftime_scalar(123) is False
        assert _is_leap_year(2024, "noleap") is False
        assert _is_leap_year(2023, "all_leap") is True
        assert _is_leap_year(2024, "360_day") is False
        assert _is_leap_year(1900, "julian") is True
        assert _is_leap_year(2000, "standard") is True
        assert (
            len(_month_lengths(2024, "360_day")) == 12
            and sum(_month_lengths(2024, "360_day")) == 360
        )
        fy = _cftime_to_fractional_year(cf, "360_day")
        assert 2024.4 < fy < 2024.5
        assert _format_cftime_label(cf, show_day=True) == "2024-06-15"
        assert _format_cftime_label(cf, show_day=False) == "2024-06"

        # _detect_coord_role
        assert _detect_coord_role("x", SimpleNamespace(attrs={"axis": "X"})) == "lon"
        assert _detect_coord_role("y", SimpleNamespace(attrs={"axis": "Y"})) == "lat"
        assert _detect_coord_role("t", SimpleNamespace(attrs={"axis": "T"})) == "time"
        assert (
            _detect_coord_role("z", SimpleNamespace(attrs={"axis": "Z"})) == "vertical"
        )
        assert (
            _detect_coord_role(
                "c1", SimpleNamespace(attrs={"units": "days since 2000-01-01"})
            )
            == "time"
        )
        assert _detect_coord_role("plev", SimpleNamespace(attrs={})) == "vertical"

        # _extract_epsg_from_crs & _extract_grid_mapping
        assert _extract_epsg_from_crs(4326) == 4326
        assert (
            _extract_epsg_from_crs('PROJCS["UTM",AUTHORITY["EPSG","32631"]]') == 32631
        )
        assert _extract_epsg_from_crs({"epsg": "EPSG:3857"}) == 3857
        assert (
            _extract_epsg_from_crs(
                None,
                {
                    "grid_mapping_name": "polar_stereographic",
                    "latitude_of_projection_origin": 90.0,
                    "straight_vertical_longitude_from_pole": -45.0,
                    "standard_parallel": 70.0,
                },
            )
            == 3413
        )
        assert (
            _extract_epsg_from_crs(
                None,
                {
                    "grid_mapping_name": "polar_stereographic",
                    "latitude_of_projection_origin": -90.0,
                    "straight_vertical_longitude_from_pole": 0.0,
                    "standard_parallel": -71.0,
                },
            )
            == 3031
        )

        da_ps = xr.DataArray(
            np.zeros((2, 2)),
            dims=("y", "x"),
            attrs={"grid_mapping": "polar_stereo"},
        )
        ds_ps = xr.Dataset(
            {"ice": da_ps},
            coords={
                "polar_stereo": xr.DataArray(
                    0,
                    attrs={
                        "grid_mapping_name": "polar_stereographic",
                        "latitude_of_projection_origin": 90.0,
                        "straight_vertical_longitude_from_pole": -45.0,
                        "standard_parallel": 70.0,
                    },
                )
            },
        )
        gm_name, _, epsg, proj_hint, proj_kw = _extract_grid_mapping(
            da_ps, dataset=ds_ps
        )
        assert (
            gm_name == "polar_stereographic" and epsg == 3413 and proj_hint == "npstere"
        )
        assert proj_kw["lon_0"] == -45.0
