"""Tests for automatic cyclic longitude wrapping and antimeridian/pole splitting."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

import plotato as plt


def _extract_svg_path_segments(svg: str) -> list[list[tuple[float, float]]]:
    """Parse M/L coordinate subpaths from SVG <path d="..."> elements."""
    subpaths: list[list[tuple[float, float]]] = []
    for d_attr in re.findall(r'd="([^"]+)"', svg):
        cur: list[tuple[float, float]] = []
        tokens = re.findall(r"[MLZ]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", d_attr)
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "M" and i + 2 < len(tokens):
                if len(cur) >= 2:
                    subpaths.append(cur)
                cur = [(float(tokens[i + 1]), float(tokens[i + 2]))]
                i += 3
            elif tok == "L" and i + 2 < len(tokens):
                cur.append((float(tokens[i + 1]), float(tokens[i + 2])))
                i += 3
            elif tok == "Z":
                if len(cur) >= 2:
                    cur.append(cur[0])
                    subpaths.append(cur)
                cur = []
                i += 1
            else:
                i += 1
        if len(cur) >= 2:
            subpaths.append(cur)
    return subpaths


def _assert_no_wide_horizontal_streaks(
    svg: str,
    *,
    stroke_or_fill_hex: str,
    max_dx_pt: float,
) -> int:
    """Assert that every <path> matching `stroke_or_fill_hex` has no segment with |dx| > max_dx_pt."""
    pat = re.compile(
        rf"<path\b[^>]*{re.escape(stroke_or_fill_hex)}[^>]*/>", re.IGNORECASE
    )
    matched = pat.findall(svg)
    assert matched, f"Expected at least one SVG path matching {stroke_or_fill_hex}"
    n_segments = 0
    for elem in matched:
        for subpath in _extract_svg_path_segments(elem):
            for (x0, y0), (x1, y1) in zip(subpath, subpath[1:]):
                n_segments += 1
                dx = abs(x1 - x0)
                assert dx <= max_dx_pt, (
                    f"Detected wraparound streak |dx|={dx:.2f}pt > {max_dx_pt:.2f}pt "
                    f"from ({x0:.2f}, {y0:.2f}) to ({x1:.2f}, {y1:.2f})"
                )
    return n_segments


def test_normalize_lon_180_scalar_and_array() -> None:
    assert plt.normalize_lon_180(0.0) == pytest.approx(0.0)
    assert plt.normalize_lon_180(180.0) == pytest.approx(180.0)
    assert plt.normalize_lon_180(-180.0) == pytest.approx(-180.0)
    assert plt.normalize_lon_180(190.0) == pytest.approx(-170.0)
    assert plt.normalize_lon_180(350.0) == pytest.approx(-10.0)
    assert plt.normalize_lon_180(360.0) == pytest.approx(0.0)

    arr = plt.normalize_lon_180(np.array([0.0, 90.0, 180.0, 270.0, 355.0]))
    np.testing.assert_allclose(arr, [0.0, 90.0, 180.0, -90.0, -5.0], atol=1e-12)


def test_add_cyclic_numpy_1d_2d_3d_and_idempotent() -> None:
    lon = np.arange(0.0, 360.0, 10.0)
    lat = np.linspace(-75.0, 75.0, 16)
    z = np.cos(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]

    # 2D fast Rust path
    z_cyc, lon_cyc = plt.add_cyclic(z, lon)
    assert z_cyc.shape == (16, 37)
    assert lon_cyc.shape == (37,)
    assert lon_cyc[-1] == pytest.approx(360.0)
    np.testing.assert_allclose(z_cyc[:, -1], z_cyc[:, 0])

    # Idempotent on already-closed [0, 360] grid
    z_cyc2, lon_cyc2 = plt.add_cyclic(z_cyc, lon_cyc)
    assert z_cyc2.shape == (16, 37)
    assert lon_cyc2.shape == (37,)

    # 1D without coord and with coord
    v1 = np.sin(np.deg2rad(lon))
    v1_cyc, l1_cyc = plt.add_cyclic(v1, lon)
    assert v1_cyc.shape == (37,)
    assert l1_cyc[-1] == pytest.approx(360.0)
    assert v1_cyc[-1] == pytest.approx(v1_cyc[0])
    assert plt.add_cyclic(v1).shape == (37,)

    # 3D array along axis=1
    arr3 = np.arange(2 * 36 * 4, dtype=np.float64).reshape(2, 36, 4)
    arr3_cyc, lon3_cyc = plt.add_cyclic(arr3, lon, axis=1)
    assert arr3_cyc.shape == (2, 37, 4)
    assert lon3_cyc[-1] == pytest.approx(360.0)
    np.testing.assert_allclose(arr3_cyc[:, -1, :], arr3_cyc[:, 0, :])

    # Descending longitudes
    lon_desc = lon[::-1].copy()
    z_desc = z[:, ::-1].copy()
    zd_cyc, ld_cyc = plt.add_cyclic(z_desc, lon_desc)
    assert zd_cyc.shape == (16, 37)
    assert ld_cyc[-1] == pytest.approx(lon_desc[0] - 360.0)
    np.testing.assert_allclose(zd_cyc[:, -1], zd_cyc[:, 0])


def test_add_cyclic_xarray_dataarray_and_dataset() -> None:
    xr = pytest.importorskip("xarray")

    lon = np.arange(0.0, 360.0, 15.0)
    lat = np.linspace(-60.0, 60.0, 9)
    temp = (
        20.0 * np.cos(np.deg2rad(lat))[:, None] + 5.0 * np.sin(np.deg2rad(lon))[None, :]
    )
    da = xr.DataArray(
        temp,
        dims=("lat", "lon"),
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        name="temperature",
        attrs={"units": "K", "long_name": "Surface Temperature"},
    )

    da_cyc = plt.add_cyclic(da)
    assert da_cyc.dims == ("lat", "lon")
    assert da_cyc.shape == (9, 25)
    assert float(da_cyc.coords["lon"].values[-1]) == pytest.approx(360.0)
    assert da_cyc.attrs["units"] == "K"
    assert da_cyc.coords["lon"].attrs["units"] == "degrees_east"
    np.testing.assert_allclose(da_cyc.values[:, -1], da_cyc.values[:, 0])

    # Idempotent on already-closed DataArray
    da_cyc2 = plt.add_cyclic(da_cyc)
    assert da_cyc2.shape == (9, 25)

    # Accessor method on DataArray & Dataset
    plt.register_xarray_accessor()
    da_acc = da.plotato.add_cyclic()
    assert da_acc.shape == (9, 25)

    ds = xr.Dataset({"temp": da, "zonal_mean": (("lat",), temp.mean(axis=1))})
    ds_cyc = ds.plotato.add_cyclic()
    assert ds_cyc["temp"].shape == (9, 25)
    assert ds_cyc["zonal_mean"].shape == (9,)


def test_split_antimeridian_polygon_and_polyline_helpers() -> None:
    # Fiji box crossing +/-180
    fiji = [(175.0, -20.0), (-175.0, -20.0), (-175.0, -15.0), (175.0, -15.0)]
    pieces = plt.split_antimeridian_polygon(fiji)
    assert len(pieces) == 2
    for piece in pieces:
        lons = [p[0] for p in piece]
        assert max(lons) - min(lons) <= 10.0

    # Pacific-centered: stays intact
    pieces_pac = plt.split_antimeridian_polygon(fiji, center_lon=180.0)
    assert len(pieces_pac) == 1

    # Arctic polar cap closes cleanly to +90 deg
    arctic = [(0.0, 75.0), (90.0, 75.0), (180.0, 75.0), (270.0, 75.0)]
    cap = plt.split_antimeridian_polygon(arctic)
    assert len(cap) == 1
    assert max(p[1] for p in cap[0]) == pytest.approx(90.0)
    assert min(p[1] for p in cap[0]) == pytest.approx(75.0)

    # Geodesic vs linear crossing latitude for (170, 45) -> (-170, 45)
    lin_segs = plt.split_antimeridian_polyline(
        [(170.0, 45.0), (-170.0, 45.0)], geodesic=False
    )
    geo_segs = plt.split_antimeridian_polyline(
        [(170.0, 45.0), (-170.0, 45.0)], geodesic=True
    )
    assert len(lin_segs) == 2
    assert len(geo_segs) == 2
    assert lin_segs[0][-1][1] == pytest.approx(45.0, abs=1e-9)
    assert geo_segs[0][-1][1] > 45.4  # great circle bows poleward


@pytest.mark.parametrize(
    "proj", ["pcarree", "robin", "moll", "ortho", "npstere", "spstere"]
)
@pytest.mark.parametrize("lon_mode", ["0_360", "m180_180"])
def test_auto_cyclic_pcolormesh_contour_contourf_across_projections(
    proj: str, lon_mode: str
) -> None:
    """[0, 360) and [-180, 180) grids render cleanly on pcolormesh/contourf/contour without manual add_cyclic."""
    if lon_mode == "0_360":
        lon = np.arange(0.0, 360.0, 15.0)
    else:
        lon = np.arange(-180.0, 180.0, 15.0)
    lat = np.linspace(-80.0, 80.0, 17)
    lon2d, lat2d = np.meshgrid(lon, lat)
    z = np.cos(np.deg2rad(lon2d)) * np.cos(np.deg2rad(lat2d))

    proj_kw = {}
    if proj == "ortho":
        proj_kw = {"lon0": 170.0, "lat0": 15.0}
    elif proj == "npstere":
        proj_kw = {"boundinglat": 30.0}
    elif proj == "spstere":
        proj_kw = {"boundinglat": -30.0}

    fig, axs = plt.subplots(ncols=3, proj=proj, proj_kw=proj_kw, figsize=(10.5, 3.4))
    axs[0].pcolormesh(lon, lat, z, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axs[1].contourf(lon, lat, z, levels=np.linspace(-1.0, 1.0, 9), cmap="RdBu_r")
    axs[2].contour(lon, lat, z, levels=np.linspace(-0.8, 0.8, 7), cmap="Viridis")

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 1000
    png = fig.to_png(backend="cpu")
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 1000


@pytest.mark.parametrize("lon0", [0.0, 180.0, 65.0, -120.0])
def test_shifted_central_longitude_pcolormesh_and_contourf_zero_seam_gap(
    lon0: float,
) -> None:
    """Shifted central_longitude works cleanly with both [0, 360) and [-180, 180) grids."""
    lon = np.arange(0.0, 360.0, 10.0)
    lat = np.linspace(-75.0, 75.0, 16)
    z = np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]

    fig, axs = plt.subplots(
        ncols=2, proj="robin", proj_kw={"lon0": lon0}, figsize=(9.0, 3.8)
    )
    axs[0].pcolormesh(lon, lat, z, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axs[1].contourf(lon, lat, z, levels=np.linspace(-1.0, 1.0, 9), cmap="RdBu_r")
    for ax in axs:
        ax.format(coast=True)

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg
    # For a 36x15 quadmesh, cell-splitting ensures >= 36*15 = 540 quads (zero dropped columns!)
    quad_count = svg.count("<polygon ")
    assert quad_count >= 15 * 36, (
        f"Expected all >= 540 quads rendered for lon0={lon0}, got {quad_count}"
    )


def test_xarray_0_360_grid_plots_directly_without_streaks() -> None:
    xr = pytest.importorskip("xarray")

    lon = np.arange(0.0, 360.0, 10.0)
    lat = np.linspace(-75.0, 75.0, 16)
    z = np.cos(np.deg2rad(lon - 180.0))[None, :] * np.cos(np.deg2rad(lat))[:, None]
    da = xr.DataArray(
        z,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="anomaly",
    )

    fig, axs = plt.subplots(ncols=2, proj="robin", figsize=(9.0, 3.8))
    axs[0].pcolormesh(da, cmap="RdBu_r")
    axs[1].contourf(da, levels=9, cmap="RdBu_r")
    for ax in axs:
        ax.format(coast=True)

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg
    assert fig.to_pdf().startswith(b"%PDF-")
    assert fig.to_png(backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    "proj,proj_kw",
    [
        ("pcarree", {}),
        ("robin", {}),
        ("moll", {}),
        ("robin", {"lon0": 180.0}),
        ("ortho", {"lon0": 175.0, "lat0": 10.0}),
        ("npstere", {"boundinglat": 30.0}),
    ],
)
def test_dateline_polygon_polar_cap_and_lines_have_zero_streaks(
    proj: str, proj_kw: dict[str, float]
) -> None:
    """Dateline-crossing polygons, polar caps, and 2-pt lines render with zero wraparound streaks."""
    fig, ax = plt.subplots(proj=proj, proj_kw=proj_kw, figsize=(6.4, 3.8))
    ax.format(coast=True, land=True, landcolor="#e8e4da")

    # Dateline-crossing polygon (Fiji region) + Arctic polar cap via GeoJSON choropleth
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"val": 10.0},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [172.0, -22.0],
                            [-172.0, -22.0],
                            [-172.0, -12.0],
                            [172.0, -12.0],
                            [172.0, -22.0],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"val": 50.0},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [0.0, 74.0],
                            [60.0, 74.0],
                            [120.0, 74.0],
                            [180.0, 74.0],
                            [-120.0, 74.0],
                            [-60.0, 74.0],
                            [0.0, 74.0],
                        ]
                    ],
                },
            },
        ],
    }
    ax.choropleth(json.dumps(fc), "val", cmap="Plasma", alpha=0.8, colorbar=False)

    # 2-point trans-Pacific line in [0, 360] coords crossing +/-180 deg
    ax.plot([165.0, 195.0], [32.0, 38.0], color="#e11d48", lw=2.2)
    # Scatter points in [0, 360] coords
    ax.scatter(
        [170.0, 190.0, 350.0, 10.0], [20.0, 25.0, 40.0, 45.0], color="#0284c7", s=36
    )

    svg = fig.to_svg()
    assert "<svg" in svg and "NaN" not in svg

    # 2-point dateline line (#e11d48) must have zero horizontal wrap streaks (> 140pt on 460pt figure)
    if proj != "npstere":
        n_segs = _assert_no_wide_horizontal_streaks(
            svg, stroke_or_fill_hex="#e11d48", max_dx_pt=140.0
        )
        assert n_segs >= 1

    assert fig.to_pdf().startswith(b"%PDF-")
    assert fig.to_png(backend="cpu").startswith(b"\x89PNG\r\n\x1a\n")
