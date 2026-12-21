"""Tests for xarray ergonomics: auto colorbar labels, descending coords, accessor & FacetGrid."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

import plotato as pt


class _MockCoord:
    def __init__(
        self,
        values: Any,
        *,
        attrs: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> None:
        self.values = np.asarray(values)
        self.attrs = attrs or {}
        self.name = name


class _MockDataArray:
    def __init__(
        self,
        values: Any,
        *,
        dims: tuple[str, ...],
        coords: dict[str, Any],
        attrs: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.dims = tuple(dims)
        self.coords = coords
        self.attrs = attrs or {}
        self.name = name

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


def _make_pressure_temp_da() -> _MockDataArray:
    # Atmospheric cross-section: strictly decreasing pressure [1000..100 hPa] vs latitude
    plev = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 100.0])
    lat = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
    xx, yy = np.meshgrid(lat, plev)
    temp = 220.0 + 60.0 * (yy / 1000.0) * np.cos(np.deg2rad(xx))
    return _MockDataArray(
        temp,
        dims=("plev", "lat"),
        coords={
            "plev": _MockCoord(
                plev, attrs={"long_name": "Pressure", "units": "hPa"}, name="plev"
            ),
            "lat": _MockCoord(
                lat, attrs={"long_name": "Latitude", "units": "degN"}, name="lat"
            ),
        },
        attrs={"long_name": "Temperature", "units": "K"},
        name="T",
    )


def test_2d_dataarray_auto_colorbar_label_and_descending_coord_inversion() -> None:
    da = _make_pressure_temp_da()

    for method in ("pcolormesh", "contourf", "contour", "imshow"):
        fig, ax = pt.subplots()
        m = getattr(ax, method)(da, colorbar="r")
        assert m.cbar_label == "Temperature [K]"

        spec = json.loads(fig.to_json())
        ax_cfg = spec["axes"][0]["config"]
        assert ax_cfg["invert_y"] is True, (
            f"{method} should auto-invert decreasing plev"
        )
        assert ax_cfg["invert_x"] is False
        assert ax_cfg["xlabel"] == "Latitude [degN]"
        assert ax_cfg["ylabel"] == "Pressure [hPa]"

        cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
        assert len(cb_guides) == 1
        assert cb_guides[0]["label"] == "Temperature [K]"

        svg = fig.to_svg()
        assert "Temperature [K]" in svg


def test_explicit_colorbar_inherits_dataarray_label_and_respects_override_and_autoformat_false() -> (
    None
):
    da = _make_pressure_temp_da()

    # 1. Explicit ax.colorbar(m) inherits m.cbar_label
    fig, ax = pt.subplots()
    m = ax.contourf(da)
    ax.colorbar(m, loc="r")
    spec = json.loads(fig.to_json())
    cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert cb_guides[0]["label"] == "Temperature [K]"

    # 2. Explicit fig.colorbar(m, label="Custom") overrides m.cbar_label
    fig2, ax2 = pt.subplots()
    m2 = ax2.pcolormesh(da)
    fig2.colorbar(m2, loc="r", label="Custom Label")
    spec2 = json.loads(fig2.to_json())
    cb_guides2 = [g["Colorbar"] for g in spec2["guides"] if "Colorbar" in g]
    assert cb_guides2[0]["label"] == "Custom Label"

    # 3. autoformat=False suppresses auto colorbar label AND auto inversion
    fig3, ax3 = pt.subplots()
    m3 = ax3.pcolormesh(da, autoformat=False, colorbar="r")
    assert m3.cbar_label is None
    spec3 = json.loads(fig3.to_json())
    assert spec3["axes"][0]["config"]["invert_y"] is False
    cb_guides3 = [g["Colorbar"] for g in spec3["guides"] if "Colorbar" in g]
    assert cb_guides3[0]["label"] is None


def test_xarray_plot_1d_2d_and_facetgrid() -> None:
    # 1D DataArray
    z = np.array([1000.0, 800.0, 500.0, 200.0])
    da1 = _MockDataArray(
        np.array([290.0, 275.0, 250.0, 215.0]),
        dims=("plev",),
        coords={"plev": _MockCoord(z, attrs={"long_name": "Pressure", "units": "hPa"})},
        attrs={"long_name": "Temperature", "units": "K"},
    )
    fig1, ax1 = pt.subplots()
    pt.xarray_plot(da1, ax=ax1)
    spec1 = json.loads(fig1.to_json())
    assert spec1["axes"][0]["config"]["invert_x"] is True
    assert spec1["axes"][0]["config"]["xlabel"] == "Pressure [hPa]"
    assert spec1["axes"][0]["config"]["ylabel"] == "Temperature [K]"

    # 3D DataArray -> FacetGrid via col= and col_wrap=2
    times = np.array(["2024-01", "2024-04", "2024-07"])
    plev = np.array([1000.0, 700.0, 400.0, 150.0])
    lat = np.array([-45.0, 0.0, 45.0])
    cube = np.stack(
        [
            240.0 + 10.0 * k + np.outer(plev / 100.0, np.cos(np.deg2rad(lat)))
            for k in range(3)
        ],
        axis=0,
    )
    da3 = _MockDataArray(
        cube,
        dims=("season", "plev", "lat"),
        coords={
            "season": _MockCoord(times, name="season"),
            "plev": _MockCoord(plev, attrs={"long_name": "Pressure", "units": "hPa"}),
            "lat": _MockCoord(lat, attrs={"long_name": "Latitude", "units": "degN"}),
        },
        attrs={"long_name": "Temperature", "units": "K"},
    )
    fig_fg, axs_fg = pt.xarray_plot(da3, col="season", col_wrap=2, kind="contourf")
    spec_fg = json.loads(fig_fg.to_json())
    assert len(spec_fg["axes"]) == 4  # 2x2 grid with 1 trailing blank cell
    titles = [a["config"]["title"] for a in spec_fg["axes"][:3]]
    assert titles == ["season = 2024-01", "season = 2024-04", "season = 2024-07"]
    cb_guides = [g["Colorbar"] for g in spec_fg["guides"] if "Colorbar" in g]
    assert len(cb_guides) == 1
    assert cb_guides[0]["label"] == "Temperature [K]"
    svg_fg = fig_fg.to_svg()
    assert "<svg" in svg_fg and "Temperature [K]" in svg_fg


def test_real_xarray_accessor_if_installed() -> None:
    xr = pytest.importorskip("xarray")
    assert pt.register_xarray_accessor() is True

    plev = np.array([1000.0, 700.0, 400.0, 100.0])
    lat = np.array([-60.0, -20.0, 20.0, 60.0])
    da = xr.DataArray(
        np.outer(plev / 100.0, np.cos(np.deg2rad(lat))),
        dims=("plev", "lat"),
        coords={
            "plev": ("plev", plev, {"long_name": "Pressure", "units": "hPa"}),
            "lat": ("lat", lat, {"long_name": "Latitude", "units": "degN"}),
        },
        attrs={"long_name": "Wind Speed", "units": "m/s"},
    )
    fig, ax = pt.subplots()
    m = da.plotato.contourf(ax=ax)
    assert m.cbar_label == "Wind Speed [m/s]"
    svg = fig.to_svg()
    assert "Wind Speed [m/s]" in svg
    assert json.loads(fig.to_json())["axes"][0]["config"]["invert_y"] is True

    # Dataset accessor
    ds = xr.Dataset({"u": da, "v": da * 0.5})
    fig_ds, ax_ds = pt.subplots()
    ds.plotato.pcolormesh(y="u", ax=ax_ds)
    assert "Wind Speed [m/s]" in fig_ds.to_svg()
