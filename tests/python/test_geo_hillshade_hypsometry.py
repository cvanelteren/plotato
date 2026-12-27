"""Tests for pure-Rust terrain hillshading, sea-level hypsometric colormaps, and 3D draped relief."""

from __future__ import annotations

import math

import numpy as np
import pytest

import plotato as plt


def _synthetic_island(nrows: int = 36, ncols: int = 48) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, nrows)
    x = np.linspace(-1.0, 1.0, ncols)
    X, Y = np.meshgrid(x, y)
    peak1 = 6200.0 * np.exp(-((X + 0.15) ** 2 + (Y - 0.1) ** 2) / 0.14)
    peak2 = 4100.0 * np.exp(-((X - 0.35) ** 2 + (Y + 0.25) ** 2) / 0.09)
    ridge = 1400.0 * np.sin(X * 4.5) * np.cos(Y * 3.5) * np.exp(-(X**2 + Y**2))
    return -3200.0 + peak1 + peak2 + ridge


class TestHornHillshadeAndLightSource:
    def test_horn_gradient_exact_on_tilted_plane(self) -> None:
        nrows, ncols = 12, 16
        dx, dy = 2.5, 4.0
        sx, sy = 0.6, -0.8
        # North-up grid (origin="upper"): row 0 is highest Y
        xs = np.arange(ncols, dtype=np.float64) * dx
        ys = np.arange(nrows - 1, -1, -1, dtype=np.float64) * dy
        X, Y = np.meshgrid(xs, ys)
        Z = sx * X + sy * Y + 50.0

        ls = plt.LightSource(azdeg=315.0, altdeg=45.0)
        dz_dx, dz_dy, slope, aspect = ls.gradient(Z, dx=dx, dy=dy, origin="upper")

        assert dz_dx.shape == (nrows, ncols)
        np.testing.assert_allclose(dz_dx, sx, atol=1e-11)
        np.testing.assert_allclose(dz_dy, sy, atol=1e-11)
        np.testing.assert_allclose(slope, math.atan(math.hypot(sx, sy)), atol=1e-11)
        expected_aspect = math.atan2(-sx, -sy) % (2.0 * math.pi)
        np.testing.assert_allclose(aspect, expected_aspect, atol=1e-11)

        # South-up grid (origin="lower")
        ys_low = np.arange(nrows, dtype=np.float64) * dy
        X_l, Y_l = np.meshgrid(xs, ys_low)
        Z_l = sx * X_l + sy * Y_l
        dz_dx_l, dz_dy_l, _, _ = ls.gradient(Z_l, dx=dx, dy=dy, origin="lower")
        np.testing.assert_allclose(dz_dx_l, sx, atol=1e-11)
        np.testing.assert_allclose(dz_dy_l, sy, atol=1e-11)

    def test_single_source_analytical_lambert_plane(self) -> None:
        # Plane rising East at 45 deg (dz/dx = 1, dz/dy = 0): normal faces West (270 deg)
        Z = np.broadcast_to(np.arange(10, dtype=np.float64)[None, :], (10, 10)).copy()

        # Sun from West at 45 deg -> perpendicular incidence -> intensity == 1.0
        hs_west = plt.LightSource(azdeg=270.0, altdeg=45.0).hillshade(Z)
        np.testing.assert_allclose(hs_west, 1.0, atol=1e-12)

        # Sun from East at 45 deg -> grazing -> intensity == 0.0
        hs_east = plt.LightSource(azdeg=90.0, altdeg=45.0).hillshade(Z)
        np.testing.assert_allclose(hs_east, 0.0, atol=1e-12)

        # Zenith sun + vert_exag=2 -> 1 / sqrt(1 + 4) = 1 / sqrt(5)
        hs_z = plt.LightSource(azdeg=0.0, altdeg=90.0).hillshade(Z, vert_exag=2.0)
        np.testing.assert_allclose(hs_z, 1.0 / math.sqrt(5.0), atol=1e-12)

    def test_gaussian_peak_swiss_multidirectional_and_custom_lights(self) -> None:
        n = 41
        c = np.linspace(-20.0, 20.0, n)
        X, Y = np.meshgrid(c, c[::-1])  # north-up
        Z = 100.0 * np.exp(-(X**2 + Y**2) / (2.0 * 7.0**2))

        ls_single = plt.LightSource(azdeg=315.0, altdeg=45.0, multidirectional=False)
        ls_swiss = plt.LightSource.swiss(azdeg=315.0, altdeg=45.0)
        hs_single = ls_single.hillshade(Z)
        hs_swiss = ls_swiss.hillshade(Z)

        assert np.all((hs_single >= 0.0) & (hs_single <= 1.0))
        assert np.all((hs_swiss >= 0.0) & (hs_swiss <= 1.0))

        # Summit pixel is locally flat -> intensity == sin(45 deg)
        flat = math.sin(math.radians(45.0))
        assert abs(hs_single[20, 20] - flat) < 1e-10
        assert abs(hs_swiss[20, 20] - flat) < 1e-10

        # NW flank brighter than SE flank
        assert hs_single[15, 15] > hs_single[25, 25] + 0.3
        assert hs_swiss[15, 15] > hs_swiss[25, 25] + 0.2

        # Swiss relief breaks NE/SW symmetry present in single NW light
        assert abs(hs_single[15, 25] - hs_single[25, 15]) < 1e-9
        assert abs(hs_swiss[15, 25] - hs_swiss[25, 15]) > 0.02

        # Custom weighted lights blend accurately
        ls_custom = plt.LightSource(lights=[(270.0, 45.0, 0.75), (90.0, 45.0, 0.25)])
        ramp = np.broadcast_to(np.arange(8, dtype=np.float64)[None, :], (8, 8)).copy()
        np.testing.assert_allclose(ls_custom.hillshade(ramp), 0.75, atol=1e-12)

    @pytest.mark.parametrize("blend_mode", ["hsv", "overlay", "soft", "multiply"])
    def test_shade_and_blend_modes(self, blend_mode: str) -> None:
        Z = _synthetic_island(24, 32)
        Z[0, 0] = np.nan
        ls = plt.LightSource.swiss(315.0, 45.0)

        rgba = ls.shade(Z, cmap="topo_hypsometric", blend_mode=blend_mode)
        assert rgba.shape == (24, 32, 4)
        assert rgba.dtype == np.float64
        assert np.all((rgba >= 0.0) & (rgba <= 1.0))
        # NaN cell is fully transparent
        assert rgba[0, 0, 3] == 0.0
        # Finite cells are opaque
        assert rgba[12, 16, 3] == 1.0

        # Direct shade_rgb on float RGB input
        rgb = np.full((24, 32, 3), 0.5, dtype=np.float64)
        shaded_rgb = ls.shade_rgb(rgb, Z, blend_mode=blend_mode, fraction=0.8)
        assert shaded_rgb.shape == (24, 32, 4)
        assert shaded_rgb[0, 0, 3] == 0.0

        # Fraction=0 preserves base RGB cleanly
        unshaded = ls.shade_rgb(rgb, Z, blend_mode=blend_mode, fraction=0.0)
        np.testing.assert_allclose(unshaded[12, 16, :3], 0.5, atol=0.01)


class TestHypsometricColormapsAndSeaLevelNorm:
    def test_curated_colormaps_registered_and_split_at_sea_level(self) -> None:
        expected = {
            "topo_hypsometric",
            "swiss_relief",
            "ocean_bathy",
            "etopo_editorial",
        }
        assert expected.issubset(set(plt.hypsometric_colormaps()))
        avail = {c.lower() for c in plt.available_colormaps()}
        assert expected.issubset(avail)

        norm = plt.SeaLevelNorm(0.0, vmin=-6000.0, vmax=4000.0)
        assert norm(-6000.0) == pytest.approx(0.0)
        assert norm(-0.001) <= 127.0 / 255.0 + 1e-12
        assert norm(0.0) == pytest.approx(128.0 / 255.0)
        assert norm(4000.0) == pytest.approx(1.0)
        assert math.isnan(norm(float("nan")))
        assert norm.to_plotato_spec()["kind"] == "sealevel"
        assert isinstance(plt.Norm("sealevel"), plt.SeaLevelNorm)

        for name in sorted(expected):
            cm = plt.Colormap(name)
            lut = cm.to_lut(256)
            assert len(lut) == 256
            ocean_edge = lut[127]
            land_edge = lut[128]
            # Shallow ocean is blue-dominant; crisp color jump across 127 -> 128
            assert ocean_edge[2] > ocean_edge[0]
            l1 = sum(abs(ocean_edge[i] - land_edge[i]) for i in range(3))
            assert l1 >= 80, f"{name}: weak shoreline jump L1={l1}"
            # Reversed variant also resolves
            cm_r = plt.Colormap(f"{name}_r")
            assert len(cm_r.to_lut(256)) == 256

        # Custom Colormap instance works in LightSource.shade
        custom_cm = plt.Colormap(["#123456", "#abcdef"])
        ls = plt.LightSource.swiss(315.0, 45.0)
        shaded_custom = ls.shade(_synthetic_island(16, 20), cmap=custom_cm)
        assert shaded_custom.shape == (16, 20, 4)


class TestAxesHillshadeAndDrapeTerrain:
    def test_axes_hillshade_2d_and_geo_axes(self) -> None:
        Z = _synthetic_island(32, 48)
        Z[2, 2] = -9999.0

        fig, axs = plt.subplots(1, 2, proj=(None, "robinson"), figsize=(9.0, 4.0))
        m0 = axs[0].hillshade(
            Z,
            cmap="topo_hypsometric",
            blend_mode="soft",
            vert_exag=2.0,
            dx=200.0,
            dy=200.0,
            extent=(0.0, 10.0, 0.0, 6.0),
            nodata=-9999.0,
            colorbar=True,
            colorbar_kw={"label": "Elevation (m)"},
        )
        assert isinstance(m0.norm, plt.SeaLevelNorm)
        assert m0.vmin < 0.0 < m0.vmax
        axs[0].format(title="2D Hillshade", xlabel="X (km)", ylabel="Y (km)")

        m1 = axs[1].hillshade(
            Z,
            cmap="etopo_editorial",
            lightsource=plt.LightSource.swiss(315.0, 40.0),
            blend_mode="hsv",
            vert_exag=1.5,
            dx=200.0,
            dy=200.0,
            nodata=-9999.0,
            out_shape=(96, 192),
            colorbar=True,
        )
        assert m1.colormap == "etopo_editorial"
        axs[1].format(title="Robinson Relief", coast=True)

        svg = fig.to_svg()
        assert svg.startswith("<svg")
        assert "data:image/png;base64," in svg
        pdf = fig.to_pdf()
        assert pdf.startswith(b"%PDF-")
        png = fig.to_png(dpi=96, backend="cpu")
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

    def test_axes_hillshade_monochrome_and_xarray(self) -> None:
        xr = pytest.importorskip("xarray")
        Z = _synthetic_island(20, 30)
        da = xr.DataArray(
            Z,
            dims=("lat", "lon"),
            coords={
                "lat": np.linspace(60.0, 30.0, 20),
                "lon": np.linspace(-10.0, 20.0, 30),
            },
            name="elevation",
            attrs={"units": "m"},
        )
        fig, axs = plt.subplots(1, 2, proj=(None, "merc"), figsize=(8.0, 3.8))
        axs[0].hillshade(Z, cmap=None, multidirectional=False, azdeg=315.0, altdeg=45.0)
        m = axs[1].hillshade(da, cmap="ocean_bathy", out_shape=(64, 96), colorbar=True)
        assert m.cbar_label is not None and "elevation" in m.cbar_label.lower()
        assert fig.to_svg().startswith("<svg")

    def test_drape_terrain_and_plot_surface_shaded_draping(self) -> None:
        nrows, ncols = 24, 24
        x = np.linspace(-5.0, 5.0, ncols)
        y = np.linspace(-5.0, 5.0, nrows)
        X, Y = np.meshgrid(x, y)
        Z = _synthetic_island(nrows, ncols)

        fig, axs = plt.subplots(1, 2, proj="3d", figsize=(9.5, 4.4))
        m0 = axs[0].drape_terrain(
            X,
            Y,
            Z,
            cmap="swiss_relief",
            vert_exag=0.002,
            blend_mode="soft",
            colorbar=True,
            colorbar_kw={"label": "Elevation (m)"},
        )
        assert isinstance(m0.norm, plt.SeaLevelNorm)
        axs[0].format(title="drape_terrain")

        # plot_surface with explicit LightSource draping & with explicit facecolors
        ls = plt.LightSource.swiss(315.0, 40.0)
        fc = ls.shade(Z, cmap="topo_hypsometric", vert_exag=0.002, blend_mode="hsv")
        axs[1].plot_surface(X, Y, Z, facecolors=fc, wireframe=False)
        axs[1].format(title="plot_surface facecolors")

        svg = fig.to_svg()
        assert svg.startswith("<svg")
        assert "<polygon " in svg
        pdf = fig.to_pdf()
        assert pdf.startswith(b"%PDF-")
        png = fig.to_png(dpi=96, backend="cpu")
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

        # plot_surface with lightsource= directly delegates to pure-Rust draping
        fig2, ax2 = plt.subplots(proj="3d")
        m2 = ax2.plot_surface(
            X, Y, Z, cmap="etopo_editorial", lightsource=ls, vert_exag=0.002
        )
        assert m2.colormap == "etopo_editorial"
        assert fig2.to_svg().startswith("<svg")
