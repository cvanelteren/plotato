"""Comprehensive tests for Plotato v0.9 additive `+` Grammar and xarray CF auto-mapping."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import plotato as plt
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_table() -> dict[str, Any]:
    ts, ys, ymins, ymaxs, grps, panels, doses, weights = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for di, dose in enumerate(("Low", "High")):
        for pi, panel in enumerate(("North", "South", "West")):
            for gi, grp in enumerate(("Control", "Treated")):
                for step in range(1, 9):
                    tv = float(step)
                    yv = 1.5 + 1.1 * di + (0.45 + 0.25 * gi + 0.1 * pi) * tv
                    ts.append(tv)
                    ys.append(yv)
                    ymins.append(yv - 0.3)
                    ymaxs.append(yv + 0.3)
                    grps.append(grp)
                    panels.append(panel)
                    doses.append(dose)
                    weights.append(float((step % 4) + 1))
    return {
        "t": np.asarray(ts, dtype=np.float64),
        "y": np.asarray(ys, dtype=np.float64),
        "ymin": np.asarray(ymins, dtype=np.float64),
        "ymax": np.asarray(ymaxs, dtype=np.float64),
        "grp": grps,
        "panel": panels,
        "dose": doses,
        "weight": np.asarray(weights, dtype=np.float64),
    }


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
        encoding: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.dims = tuple(dims)
        self.coords = coords
        self.attrs = attrs or {}
        self.encoding = encoding or {}
        self.name = name

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


class _MockCFDatetime:
    """Lightweight duck-typed cftime scalar supporting noleap, 360_day, and all_leap."""

    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        *,
        calendar: str = "noleap",
        hour: int = 0,
    ) -> None:
        self.year = year
        self.month = month
        self.day = day
        self.hour = hour
        self.minute = 0
        self.second = 0
        self.calendar = calendar


def _make_global_sst_da(
    *,
    cyclic_0_360: bool = True,
    anomaly: bool = False,
    transpose: bool = False,
) -> _MockDataArray:
    lon = (
        np.linspace(0.0, 355.0, 72) if cyclic_0_360 else np.linspace(-180.0, 175.0, 72)
    )
    lat = np.linspace(-85.0, 85.0, 35)
    lon2d, lat2d = np.meshgrid(lon, lat)
    if anomaly:
        field = 2.5 * np.cos(np.deg2rad(lat2d) * 2.0) * np.sin(np.deg2rad(lon2d) * 2.0)
        attrs = {
            "long_name": "Surface temperature anomaly",
            "standard_name": "surface_temperature_anomaly",
            "units": "K",
        }
        name = "ts_anom"
    else:
        field = (
            275.0 + 25.0 * np.cos(np.deg2rad(lat2d)) + 4.0 * np.sin(np.deg2rad(lon2d))
        )
        attrs = {
            "long_name": "Surface temperature",
            "standard_name": "surface_temperature",
            "units": "K",
        }
        name = "ts"

    lon_c = _MockCoord(
        lon,
        attrs={"standard_name": "longitude", "axis": "X", "units": "degrees_east"},
        name="lon",
    )
    lat_c = _MockCoord(
        lat,
        attrs={"standard_name": "latitude", "axis": "Y", "units": "degrees_north"},
        name="lat",
    )
    if transpose:
        return _MockDataArray(
            field.T,
            dims=("lon", "lat"),
            coords={"lon": lon_c, "lat": lat_c},
            attrs=attrs,
            name=name,
        )
    return _MockDataArray(
        field,
        dims=("lat", "lon"),
        coords={"lat": lat_c, "lon": lon_c},
        attrs=attrs,
        name=name,
    )


# ---------------------------------------------------------------------------
# Part 1: Additive `+` Grammar of Graphics (`ggplot` + `geom_*` + ...)
# ---------------------------------------------------------------------------


def test_ggplot_immutability_exports_and_jupyter_reprs(tmp_path) -> None:
    data = _sample_table()
    base = plt.ggplot(data, plt.aes(x="t", y="y", color="grp"))
    assert isinstance(base, plt.Grammar)
    assert len(base.to_spec_dict()["layers"]) == 0

    p = (
        base
        + plt.geom_line()
        + plt.geom_point(alpha=0.85)
        + plt.geom_hline(5.0)
        + plt.geom_vline(4.5)
        + plt.facet_wrap("panel", ncol=2)
        + plt.labs(
            title="Additive Grammar Export",
            x="Time ($t$)",
            y="Response ($y$)",
            color="Group",
        )
        + plt.lims(x=(0.0, 9.0), y=(0.0, 12.0))
        + plt.theme_plotato("publication", abc="(a)")
    )
    # Immutability check: base must remain untouched
    assert len(base.to_spec_dict()["layers"]) == 0
    spec_d = p.to_spec_dict()
    assert len(spec_d["layers"]) == 4
    assert spec_d["scales"]["xlim"] == [0.0, 9.0]
    assert spec_d["scales"]["ylim"] == [0.0, 12.0]
    assert spec_d["labels"]["title"] == "Additive Grammar Export"
    assert spec_d["labels"]["xlabel"] == "Time ($t$)"
    assert spec_d["labels"]["ylabel"] == "Response ($y$)"

    fig = p.render()
    fig_spec = json.loads(fig.to_json())
    assert len(fig.axes) == 3
    assert fig_spec["suptitle"] == "Additive Grammar Export"

    # Jupyter inline reprs
    svg = p._repr_svg_()
    assert svg.startswith("<svg")
    assert "Additive Grammar Export" in svg
    png_bytes = p._repr_png_()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # Save to PNG, PDF, SVG, TIFF
    for ext, magic in (
        ("out.svg", b"<svg"),
        ("out.pdf", b"%PDF-"),
        ("out.png", b"\x89PNG\r\n\x1a\n"),
        ("out.tiff", b"II*\x00"),
    ):
        target = tmp_path / ext
        p.save(target)
        raw = target.read_bytes()
        if ext == "out.tiff":
            assert raw[:4] in (b"II*\x00", b"MM\x00*")
        else:
            assert raw.startswith(magic), f"unexpected header for {ext}"


def test_ggplot_aes_shorthand_list_add_and_error_handling() -> None:
    data = _sample_table()

    # Shorthand kwargs + list addition
    p1 = plt.ggplot(data, x="t", y="y", fill="grp") + [
        plt.geom_point(size=30.0),
        plt.labs(title="List Add"),
    ]
    assert p1.to_spec_dict()["aes"]["color"] == "grp"
    assert "List Add" in p1.to_svg()

    # Adding aes(...) after ggplot(data)
    p2 = (
        plt.ggplot(data) + plt.aes("t", "y", color="grp", alpha=0.65) + plt.geom_point()
    )
    assert p2.to_spec_dict()["layers"][0]["alpha"] == pytest.approx(0.65)
    assert p2.to_svg().startswith("<svg")

    # Mixing legacy plt.grammar(...) fluent API with `+`
    p3 = (
        plt.grammar(data, x="t", y="y", color="grp")
        + plt.geom_line()
        + plt.labs(title="Mixed")
    )
    assert "Mixed" in p3.to_svg()

    with pytest.raises(TypeError):
        _ = p1 + 42

    with pytest.raises(TypeError):
        plt.ggplot(data, bogus_channel="t")


def test_ggplot_all_geoms_scales_and_facets() -> None:
    data = _sample_table()

    # Ribbon + line + facet_grid formula
    p_rib = (
        plt.ggplot(data, plt.aes(x="t", y="y", ymin="ymin", ymax="ymax", color="grp"))
        + plt.geom_ribbon(alpha=0.25)
        + plt.geom_line()
        + plt.facet_grid("dose ~ panel", scales="free_y")
        + plt.theme_plotato("ultraplot", legend_position="bottom")
    )
    fig_rib = p_rib.render()
    assert len(fig_rib.axes) == 6
    assert fig_rib.to_svg().startswith("<svg")

    # Bar (counts when y omitted) & Col (explicit y)
    p_bar = plt.ggplot(data, plt.aes(x="panel", fill="grp")) + plt.geom_bar(
        position="stack"
    )
    assert p_bar.to_svg().startswith("<svg")

    agg = {
        "cat": ["A", "B", "C", "A", "B", "C"],
        "val": [4.0, 7.0, 5.5, 6.0, 5.0, 8.0],
        "grp": ["X", "X", "X", "Y", "Y", "Y"],
    }
    p_col = (
        plt.ggplot(agg, plt.aes(x="cat", y="val", fill="grp"))
        + plt.geom_col(position="dodge")
        + plt.scale_color_cmap("okabe_ito")
    )
    assert p_col.to_svg().startswith("<svg")

    # Area + smooth (ols, loess, rolling) + log scales
    p_area = (
        plt.ggplot(data, plt.aes(x="t", y="y", color="grp"))
        + plt.geom_area(position="stack", alpha=0.35)
        + plt.geom_smooth(method="loess", span=0.75, se=True)
        + plt.scale_x_log10()
        + plt.scale_y_log10()
        + plt.lims(x=(1.0, 10.0), y=(1.0, 20.0))
    )
    spec_area = p_area.to_spec_dict()
    assert spec_area["scales"]["x"]["kind"] == "log"
    assert spec_area["scales"]["y"]["kind"] == "log"
    assert spec_area["scales"]["xlim"] == [1.0, 10.0]
    assert spec_area["scales"]["ylim"] == [1.0, 20.0]
    assert p_area.to_svg().startswith("<svg")

    # Histogram with binwidth
    p_hist = (
        plt.ggplot(data, plt.aes(x="y", fill="grp"))
        + plt.geom_histogram(binwidth=1.0, density=True)
        + plt.facet_wrap("~dose", ncol=2)
    )
    assert p_hist.to_spec_dict()["layers"][0]["bins"] > 0
    assert p_hist.to_svg().startswith("<svg")

    # Density standalone (compiled directly through Rust Area) + facet_wrap
    p_dens = (
        plt.ggplot(data, plt.aes(x="y", fill="grp"))
        + plt.geom_density(bw_adjust=1.1, alpha=0.35)
        + plt.geom_vline([3.0, 6.0])
        + plt.facet_wrap("dose", ncol=2)
        + plt.labs(title="Density Facets")
    )
    svg_dens = p_dens.to_svg()
    assert svg_dens.startswith("<svg")
    assert "Density Facets" in svg_dens
    assert "Density" in svg_dens

    # Combined histogram + density overlay
    p_hist_dens = (
        plt.ggplot(data, plt.aes(x="y", color="grp"))
        + plt.geom_histogram(bins=10, density=True, alpha=0.35)
        + plt.geom_density(alpha=0.25)
    )
    assert p_hist_dens.to_svg().startswith("<svg")

    # Boxplot & Violin
    p_box = (
        plt.ggplot(data, plt.aes(x="panel", y="y", fill="grp"))
        + plt.geom_boxplot(show_means=True, outliers=False)
        + plt.theme_plotato("nature", legend_position="none")
    )
    assert p_box.to_spec_dict()["theme"]["show_legend"] is False
    assert p_box.to_svg().startswith("<svg")

    p_vio = plt.ggplot(data, plt.aes(x="panel", y="y", fill="grp")) + plt.geom_violin(
        show_box=True, show_median=True
    )
    assert p_vio.to_svg().startswith("<svg")


def test_ggplot_pandas_pyarrow_polars_duckdb_backends() -> None:
    data = _sample_table()

    # pandas
    pd = pytest.importorskip("pandas")
    df_pd = pd.DataFrame(data)
    svg_pd = (
        plt.ggplot(df_pd, plt.aes(x="t", y="y", color="grp"))
        + plt.geom_line()
        + plt.geom_point()
        + plt.labs(title="Pandas Backend")
    ).to_svg()
    assert "Pandas Backend" in svg_pd

    # PyArrow Table (zero-copy Arrow C Stream)
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table(data)
    svg_pa = (
        plt.ggplot(tbl, plt.aes(x="t", y="y", color="weight", shape="grp"))
        + plt.geom_point()
        + plt.scale_color_cmap("Viridis", discrete=False)
        + plt.labs(title="PyArrow Backend")
    ).to_svg()
    assert "PyArrow Backend" in svg_pa

    # Polars (real or duck-typed Arrow C Stream)
    try:
        import polars as pl

        df_pl: Any = pl.DataFrame(data)
    except ImportError:

        class _DuckPolars:
            __module__ = "polars.dataframe.frame"

            def __init__(self, d: dict[str, Any]) -> None:
                self._d = d
                self.columns = list(d.keys())

            def get_column(self, name: str) -> Any:
                return self._d[name]

            def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
                return pa.table(self._d).__arrow_c_stream__(requested_schema)

        df_pl = _DuckPolars(data)

    svg_pl = (
        plt.ggplot(df_pl, plt.aes(x="y", fill="grp"))
        + plt.geom_density()
        + plt.labs(title="Polars Density")
    ).to_svg()
    assert "Polars Density" in svg_pl

    # DuckDB relation (optional dependency)
    try:
        import duckdb

        rel = duckdb.sql("SELECT t, y, grp, panel FROM df_pd")
        svg_ddb = (
            plt.ggplot(rel, plt.aes(x="t", y="y", color="grp"))
            + plt.geom_point()
            + plt.facet_wrap("panel", ncol=3)
            + plt.labs(title="DuckDB Backend")
        ).to_svg()
        assert "DuckDB Backend" in svg_ddb
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Part 2: xarray CF-Conventions Auto-Mapping (`xarray_cf` + `geo_*` + `cf_plot`)
# ---------------------------------------------------------------------------


def test_extract_cf_metadata_coords_cyclic_and_labels() -> None:
    # 1. standard_name detection even with unconventional dim names
    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-80.0, 80.0, 33)
    da = _MockDataArray(
        np.ones((33, 72)) * 288.0,
        dims=("yc", "xc"),
        coords={
            "xc": _MockCoord(lon, attrs={"standard_name": "longitude"}),
            "yc": _MockCoord(lat, attrs={"standard_name": "latitude"}),
        },
        attrs={"long_name": "Surface temperature", "units": "K"},
    )
    meta = plt.extract_cf_metadata(da)
    assert meta.is_geo is True
    assert meta.lon_name == "xc"
    assert meta.lat_name == "yc"
    assert meta.lon_convention == "0_360"
    assert meta.is_cyclic_lon is True
    assert meta.needs_cyclic_wrap is True
    assert meta.colorbar_label == "Surface temperature (K)"
    assert meta.title == "Surface temperature"
    assert meta.is_diverging is False

    # 2. units containing degrees_east / degrees_north & already-wrapped [0, 360]
    lon_wrapped = np.linspace(0.0, 360.0, 73)
    da_w = _MockDataArray(
        np.zeros((19, 73)),
        dims=("yy", "xx"),
        coords={
            "xx": _MockCoord(lon_wrapped, attrs={"units": "degrees_east"}),
            "yy": _MockCoord(
                np.linspace(-90.0, 90.0, 19), attrs={"units": "degrees_north"}
            ),
        },
        attrs={
            "standard_name": "surface_upward_sensible_heat_flux",
            "units": "W\u00b7m-2",
        },
    )
    meta_w = plt.extract_cf_metadata(da_w)
    assert meta_w.is_geo is True
    assert meta_w.is_cyclic_lon is True
    assert meta_w.needs_cyclic_wrap is False
    assert meta_w.colorbar_label == "Surface upward sensible heat flux (W m-2)"
    for dot in ("\u00b7", "\u2022", "\u25cf", "\u2219"):
        assert dot not in (meta_w.colorbar_label or "")

    # 3. axis == "X" / "Y" & dimensionless units
    da_axis = _MockDataArray(
        np.full((10, 12), 0.5),
        dims=("j", "i"),
        coords={
            "i": _MockCoord(np.linspace(5.0, 27.0, 12), attrs={"axis": "X"}),
            "j": _MockCoord(np.linspace(40.0, 58.0, 10), attrs={"axis": "Y"}),
        },
        attrs={"long_name": "Cloud fraction", "units": "1"},
    )
    meta_ax = plt.extract_cf_metadata(da_axis)
    assert meta_ax.is_geo is True
    assert meta_ax.lon_convention == "regional"
    assert meta_ax.is_cyclic_lon is False
    assert meta_ax.colorbar_label == "Cloud fraction"
    assert meta_ax.projection_hint == "plate_carree"


def test_extract_cf_metadata_grid_mapping_and_diverging() -> None:
    lon = np.linspace(-10.0, 30.0, 21)
    lat = np.linspace(35.0, 65.0, 16)
    vals = np.linspace(-3.0, 2.2, 16 * 21).reshape(16, 21)

    # External dataset grid_mapping variable (Lambert Conformal Conic)
    class _MockDataset:
        def __init__(self, coords_map: dict[str, Any]) -> None:
            self.coords = coords_map
            self.data_vars: dict[str, Any] = {}

    gm_coord = _MockCoord(
        0,
        attrs={
            "grid_mapping_name": "lambert_conformal_conic",
            "longitude_of_central_meridian": 10.0,
            "latitude_of_projection_origin": 50.0,
            "standard_parallel": [40.0, 60.0],
        },
        name="lambert_conformal",
    )
    ds = _MockDataset({"lambert_conformal": gm_coord})
    da_lcc = _MockDataArray(
        vals,
        dims=("lat", "lon"),
        coords={"lat": _MockCoord(lat), "lon": _MockCoord(lon)},
        attrs={
            "long_name": "Precipitation bias",
            "units": "mm day-1",
            "grid_mapping": "lambert_conformal",
        },
    )
    meta_lcc = plt.extract_cf_metadata(da_lcc, dataset=ds)
    assert meta_lcc.grid_mapping_name == "lambert_conformal_conic"
    assert meta_lcc.projection_hint == "lcc"
    assert meta_lcc.projection_kw["lon_0"] == pytest.approx(10.0)
    assert meta_lcc.projection_kw["lat_0"] == pytest.approx(50.0)
    assert meta_lcc.projection_kw["standard_parallels"] == (40.0, 60.0)
    assert meta_lcc.is_diverging is True
    assert meta_lcc.recommended_cmap == "wada_terra"
    assert meta_lcc.recommended_vmin == pytest.approx(-3.0)
    assert meta_lcc.recommended_vmax == pytest.approx(3.0)
    assert meta_lcc.recommended_vcenter == pytest.approx(0.0)

    # Polar stereographic (NSIDC EPSG:3413)
    da_ps = _MockDataArray(
        np.ones((8, 8)),
        dims=("lat", "lon"),
        coords={
            "lat": _MockCoord(np.linspace(60.0, 88.0, 8)),
            "lon": _MockCoord(np.linspace(-60.0, 20.0, 8)),
            "polar_stereo": _MockCoord(
                0,
                attrs={
                    "grid_mapping_name": "polar_stereographic",
                    "latitude_of_projection_origin": 90.0,
                    "straight_vertical_longitude_from_pole": -45.0,
                    "standard_parallel": 70.0,
                },
            ),
        },
        attrs={"grid_mapping": "polar_stereo", "long_name": "Sea ice concentration"},
    )
    meta_ps = plt.extract_cf_metadata(da_ps)
    assert meta_ps.projection_hint == "npstere"
    assert meta_ps.epsg == 3413
    assert meta_ps.projection_kw["lon_0"] == pytest.approx(-45.0)

    # Direct crs attr (EPSG:4326) + symmetric range diverging detection without keyword
    sym_vals = np.linspace(-4.0, 4.0, 64).reshape(8, 8)
    da_sym = _MockDataArray(
        sym_vals,
        dims=("lat", "lon"),
        coords={
            "lat": _MockCoord(np.linspace(-30.0, 30.0, 8)),
            "lon": _MockCoord(np.linspace(-40.0, 40.0, 8)),
        },
        attrs={"crs": "EPSG:4326", "long_name": "Meridional wind", "units": "m s-1"},
    )
    meta_sym = plt.extract_cf_metadata(da_sym)
    assert meta_sym.epsg == 4326
    assert meta_sym.is_diverging is True
    assert meta_sym.recommended_vmin == pytest.approx(-4.0)
    assert meta_sym.recommended_vmax == pytest.approx(4.0)
    assert isinstance(meta_sym.to_dict(), dict)


def test_geo_contourf_pcolormesh_contour_and_cf_plot_1line() -> None:
    # 1. Global [0, 360) anomaly DataArray -> 1-line plt.cf_plot(da)
    da_anom = _make_global_sst_da(cyclic_0_360=True, anomaly=True)
    fig, _ax = plt.cf_plot(da_anom)
    spec = json.loads(fig.to_json())
    ax_cfg = spec["axes"][0]["config"]
    assert ax_cfg["title"] == "Surface temperature anomaly"
    assert spec["axes"][0]["projection"]["Geo"]["show_coastlines"] is True
    cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert len(cb_guides) == 1
    assert cb_guides[0]["label"] == "Surface temperature anomaly (K)"
    assert cb_guides[0]["colormap"] == "wada_terra"
    assert cb_guides[0]["vmin"] == pytest.approx(-cb_guides[0]["vmax"])
    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "Surface temperature anomaly (K)" in svg

    # 2. Explicit overrides on plt.cf_plot(da)
    fig_ov, _ax_ov = plt.cf_plot(
        da_anom,
        kind="pcolormesh",
        proj="moll",
        cmap="Viridis",
        vmin=-1.0,
        vmax=4.0,
        coast=False,
        title="Custom Override",
        colorbar_kw={"label": "Custom CB"},
    )
    spec_ov = json.loads(fig_ov.to_json())
    assert spec_ov["axes"][0]["config"]["title"] == "Custom Override"
    assert spec_ov["axes"][0]["projection"]["Geo"]["show_coastlines"] is False
    cb_ov = [g["Colorbar"] for g in spec_ov["guides"] if "Colorbar" in g]
    assert cb_ov[0]["label"] == "Custom CB"
    assert cb_ov[0]["vmin"] == pytest.approx(-1.0)
    assert cb_ov[0]["vmax"] == pytest.approx(4.0)

    # 3. Direct Axes methods: geo_contourf, geo_pcolormesh, geo_contour (including transposed dims)
    da_t = _make_global_sst_da(cyclic_0_360=True, anomaly=False, transpose=True)
    fig1, ax1 = plt.subplots()
    m1 = ax1.geo_contourf(da_t, colorbar="b")
    assert m1.cbar_label == "Surface temperature (K)"
    assert fig1.to_svg().startswith("<svg")

    fig2, ax2 = plt.subplots()
    m2 = ax2.geo_pcolormesh(da_anom, colorbar="r")
    assert m2.cbar_label == "Surface temperature anomaly (K)"
    assert m2.colormap == "wada_terra"
    assert fig2.to_svg().startswith("<svg")

    fig3, ax3 = plt.subplots(proj="plate_carree")
    m3 = ax3.geo_contour(da_anom, levels=7)
    assert m3.cbar_label == "Surface temperature anomaly (K)"
    assert fig3.to_svg().startswith("<svg")


def test_cftime_calendars_timeseries_and_hovmoller() -> None:
    for cal in ("noleap", "360_day", "all_leap"):
        times = np.array(
            [_MockCFDatetime(2050, m, 15, calendar=cal) for m in range(1, 13)],
            dtype=object,
        )
        vals = np.sin(np.linspace(0.0, 2.0 * np.pi, 12)) * 2.0 + 288.0
        da_1d = _MockDataArray(
            vals,
            dims=("time",),
            coords={
                "time": _MockCoord(times, attrs={"calendar": cal, "long_name": "Time"})
            },
            attrs={"long_name": "Global mean temperature", "units": "K"},
        )
        meta = plt.extract_cf_metadata(da_1d)
        assert meta.is_cftime is True
        assert meta.calendar == cal
        assert meta.time_numeric is not None
        assert np.all(np.diff(meta.time_numeric) > 0.0)
        assert meta.time_labels is not None
        assert meta.time_labels[0] == "2050-01-15"

        fig_ts, _ = plt.cf_plot(da_1d)
        svg_ts = fig_ts.to_svg()
        assert svg_ts.startswith("<svg")
        assert "Global mean temperature (K)" in svg_ts

    # 2D Hovmoeller (time x lon) with 360_day calendar and anomaly field
    times_360 = np.array(
        [_MockCFDatetime(2080, m, 15, calendar="360_day") for m in range(1, 13)],
        dtype=object,
    )
    lon = np.linspace(120.0, 280.0, 25)
    tt, xx = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 12), lon, indexing="ij")
    enso = 2.2 * np.sin(tt - np.deg2rad(xx - 120.0))
    da_hov = _MockDataArray(
        enso,
        dims=("time", "lon"),
        coords={
            "time": _MockCoord(
                times_360, attrs={"calendar": "360_day", "long_name": "Time"}
            ),
            "lon": _MockCoord(
                lon, attrs={"long_name": "Longitude", "units": "degrees_east"}
            ),
        },
        attrs={"long_name": "Equatorial SST anomaly", "units": "K"},
    )
    meta_hov = plt.extract_cf_metadata(da_hov)
    assert meta_hov.is_cftime is True
    assert meta_hov.calendar == "360_day"
    assert meta_hov.is_geo is False
    assert meta_hov.is_diverging is True

    fig_hov, _ = plt.cf_plot(da_hov)
    spec_hov = json.loads(fig_hov.to_json())
    cb_hov = [g["Colorbar"] for g in spec_hov["guides"] if "Colorbar" in g]
    assert cb_hov[0]["label"] == "Equatorial SST anomaly (K)"
    assert cb_hov[0]["colormap"] == "wada_terra"
    assert fig_hov.to_svg().startswith("<svg")


def test_real_xarray_cf_integration_if_installed() -> None:
    xr = pytest.importorskip("xarray")
    lon = np.linspace(0.0, 355.0, 72)
    lat = np.linspace(-85.0, 85.0, 35)
    lon2d, lat2d = np.meshgrid(lon, lat)
    field = 3.0 * np.cos(np.deg2rad(lat2d) * 2.0) * np.sin(np.deg2rad(lon2d))

    da = xr.DataArray(
        field,
        dims=("lat", "lon"),
        coords={
            "lat": (
                "lat",
                lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon": (
                "lon",
                lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        },
        attrs={"long_name": "Surface temperature anomaly", "units": "K"},
        name="tas_anom",
    )
    meta = plt.extract_cf_metadata(da)
    assert meta.is_geo is True
    assert meta.needs_cyclic_wrap is True
    assert meta.is_diverging is True
    assert meta.colorbar_label == "Surface temperature anomaly (K)"

    fig, _ = plt.cf_plot(da)
    assert "Surface temperature anomaly (K)" in fig.to_svg()
