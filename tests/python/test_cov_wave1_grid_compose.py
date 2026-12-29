"""Wave 1 behavioral tests for AxesGrid, projections, GridSpec, and compose."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

import plotato as plt
from plotato._figure_grid_axes import AxesGrid, Proj
from plotato._figure_grid_proj import (
    _coerce_f64_pair,
    _extract_astropy_wcs_params,
    _extract_cartopy_crs_params,
    _parse_mosaic_array,
    _parse_polar_rscale,
    _parse_polar_theta0,
    _parse_polar_thetadir,
    _parse_taylor_quadrant,
)
from plotato.compose import ComposeGroup, compose, spacer
from plotato.gridspec import GridSpec, SubplotSpec


class TestProjAndAxesGrid:
    def test_proj_clone_eq_repr_and_errors(self) -> None:
        p1 = Proj("robinson", lon_0=15.0)
        p2 = Proj(p1, lat_0=10.0)
        assert p2.name == "robinson"
        assert p2.to_dict() == {"name": "robinson", "lon_0": 15.0, "lat_0": 10.0}
        assert p1 == Proj("robinson", lon_0=15.0)
        assert (p1 == "robinson") is False
        assert "robinson" in repr(p1) and "lon_0=15.0" in repr(p1)
        assert repr(Proj("polar")) == "Proj('polar')"
        with pytest.raises(TypeError):
            Proj(123)  # type: ignore[arg-type]

    def test_axes_grid_indexing_insert_broadcast_and_detached_format(self) -> None:
        fig, axs = plt.subplots(nrows=2, ncols=2)
        assert axs.shape == (2, 2)
        assert len(axs.flat) == 4
        assert axs.figure is fig
        assert axs.gridspec == fig.gridspec
        assert axs == list(axs)
        assert (axs == 42) is False
        assert "shape=(2, 2)" in repr(axs)

        # Negative and np.integer indexing, slicing, boolean mask, invalid indices
        assert axs[-1] is axs[3]
        assert axs[np.int64(1), np.int64(0)] is axs[1, 0]
        sub_slice = axs[0, :]
        assert isinstance(sub_slice, AxesGrid) and len(sub_slice) == 2
        sub_seq = axs[[0, 3]]
        assert isinstance(sub_seq, AxesGrid) and len(sub_seq) == 2
        with pytest.raises(IndexError):
            _ = axs[99]
        with pytest.raises(IndexError):
            _ = axs[0, 1, 2]  # type: ignore[index]
        with pytest.raises(IndexError):
            _ = axs[5, 0]
        with pytest.raises(TypeError):
            _ = axs["bad"]  # type: ignore[index]

        # Column-vector grid preserves (N, 1) shape on 1D slice/sequence
        _, col_axs = plt.subplots(nrows=3, ncols=1)
        assert col_axs[:2].shape == (2, 1)
        assert col_axs[[0, 2]].shape == (2, 1)

        # Broadcast property getter, callable returning self, callable returning Axes
        assert len(axs.xaxis) == 4
        twins = axs.twinx()
        assert isinstance(twins, AxesGrid) and len(twins) == 4
        twins_y = axs.twiny()
        assert isinstance(twins_y, AxesGrid) and len(twins_y) == 4
        duals_x = axs.dualx((lambda v: v * 2.0, lambda v: v / 2.0))
        duals_y = axs.dualy((lambda v: v + 1.0, lambda v: v - 1.0))
        assert len(duals_x) == 4 and len(duals_y) == 4
        panels = axs.panel("r", width="0.4in")
        insets = axs.inset([0.5, 0.5, 0.4, 0.4])
        assert len(panels) == 4 and len(insets) == 4
        assert axs.share_labels(axis="both") is axs
        with pytest.raises(ValueError):
            axs.share_labels(axis="z")

        with pytest.raises(AttributeError):
            _ = axs._nonexistent_private

        # Empty grid attribute error
        empty_grid = AxesGrid([], 0, 0)
        with pytest.raises(AttributeError):
            _ = empty_grid.plot

        # Validation errors on AxesGrid init
        with pytest.raises(ValueError):
            AxesGrid([axs[0]], 2, 2)
        with pytest.raises(ValueError):
            AxesGrid([axs[0]], 2, 2, cells=[(0, 0, 1, 1), (0, 1, 1, 1)])

        # Mosaic indexing including empty cell error & slice deduplication
        fig_m, m_axs = plt.subplots(array=[[1, 1], [2, 0]])
        assert "mosaic=(2, 2)" in repr(m_axs)
        assert m_axs[0, 0] is m_axs[0, 1]
        assert len(m_axs[0, :]) == 1  # deduplicates spanning axis
        with pytest.raises(IndexError, match="empty"):
            _ = m_axs[1, 1]
        with pytest.raises(IndexError, match="empty"):
            _ = m_axs[np.int64(1), np.int64(1)]

        # Detached grid (_figure=None) gridspec, insert branches, and format fallback
        detached_row = AxesGrid([axs[0]], 1, 1, figure=None)
        detached_row._figure = None
        assert detached_row.gridspec.get_geometry() == (1, 1)
        detached_row.format(
            suptitle="Detached Title",
            text_mode="mathtext",
            abc=True,
            abcloc="ul",
            leftlabels="L1",
        )
        detached_row.format(abc=False)
        detached_row.format(abc="(A)")
        detached_row.insert(1, axs[1])
        assert detached_row.shape == (1, 2)

        detached_col = AxesGrid([axs[0]], 1, 1, figure=None)
        detached_col._nrows = 2
        detached_col._ncols = 1
        detached_col.insert(1, axs[1])
        assert detached_col.shape == (2, 1)
        detached_col.insert(2, axs[2])
        assert detached_col.shape == (3, 1)

        detached_rect = AxesGrid([axs[0], axs[1], axs[2], axs[3]], 2, 2, figure=None)
        detached_rect.insert(4, axs[0])
        assert detached_rect._is_mosaic is True
        detached_rect.insert(5, axs[1])  # early return when already mosaic
        assert len(detached_rect) == 6


class TestProjectionsAndMosaicParsing:
    def test_mosaic_polar_taylor_and_pair_parsers(self) -> None:
        nr, nc, cells, ids = _parse_mosaic_array([["A", "A"], [b"B", "."]])
        assert (nr, nc) == (2, 2) and ids == [1, 2]
        assert cells == [(0, 0, 1, 2), (1, 0, 1, 1)]

        nr1, nc1, cells1, ids1 = _parse_mosaic_array([1, 2])
        assert (nr1, nc1) == (1, 2) and ids1 == [1, 2]

        nr_o, nc_o, _, ids_o = _parse_mosaic_array(
            np.array([[1, None], [2, ""]], dtype=object)
        )
        assert (nr_o, nc_o) == (2, 2) and ids_o == [1, 2]

        with pytest.raises(ValueError):
            _parse_mosaic_array([])
        with pytest.raises(ValueError):
            _parse_mosaic_array([[0, 0]])
        with pytest.raises(ValueError):
            _parse_mosaic_array([[1, 2], [2, 1]])  # non-rectangular
        with pytest.raises(ValueError):
            _parse_mosaic_array([[-1, 1]])
        with pytest.raises(ValueError):
            _parse_mosaic_array(np.array([[-1, None]], dtype=object))
        with pytest.raises(TypeError):
            _parse_mosaic_array([[1.5, 2.5]])
        with pytest.raises(TypeError):
            _parse_mosaic_array(np.array([[object(), 1]], dtype=object))

        assert _parse_taylor_quadrant(2) == 2
        assert _parse_taylor_quadrant("semicircle") == 2
        with pytest.raises(TypeError):
            _parse_taylor_quadrant(True)
        with pytest.raises(ValueError):
            _parse_taylor_quadrant(5)
        with pytest.raises(ValueError):
            _parse_taylor_quadrant("bad_q")
        with pytest.raises(TypeError):
            _parse_taylor_quadrant(1.5)

        assert _parse_polar_theta0("N") == 90.0
        assert _parse_polar_theta0(45) == 45.0
        assert _parse_polar_thetadir("cw") == -1.0
        assert _parse_polar_thetadir("ccw") == 1.0
        assert _parse_polar_thetadir(-1) == -1.0
        with pytest.raises(ValueError):
            _parse_polar_thetadir("sideways")

        assert _parse_polar_rscale("log") is True
        assert _parse_polar_rscale("linear") is False
        assert _parse_polar_rscale(1) is True
        with pytest.raises(ValueError):
            _parse_polar_rscale("sqrt")

        assert _coerce_f64_pair((1, 2), "lim") == (1.0, 2.0)
        with pytest.raises(ValueError):
            _coerce_f64_pair("12", "lim")

    def test_astropy_wcs_and_cartopy_crs_extraction_and_apply(self) -> None:
        # Duck-typed Astropy WCS with PC+CDELT, Galactic, Ecliptic, CD, and SIP
        sip = SimpleNamespace(
            a=[[0.0, 1e-4], [1e-4, 0.0]], b=[[0.0, 0.0], [0.0, 0.0]], ap=None, bp=None
        )
        wcs_gal = SimpleNamespace(
            wcs=SimpleNamespace(
                ctype=["GLON-TAN-SIP", "GLAT-TAN-SIP"],
                crpix=[64.0, 64.0],
                crval=[120.0, 30.0],
                has_cd=lambda: True,
                cd=np.array([[-0.01, 0.0], [0.0, 0.01]]),
            ),
            sip=sip,
        )
        params_gal = _extract_astropy_wcs_params(wcs_gal)
        assert params_gal is not None
        assert params_gal["frame"] == "GALACTIC" and params_gal["projection"] == "TAN"
        assert params_gal["sip_a"] is not None

        wcs_ecl = SimpleNamespace(
            wcs=SimpleNamespace(
                ctype=["ELON-SIN", "ELAT-SIN"],
                crpix=[32.0, 32.0],
                crval=[10.0, 20.0],
                has_cd=lambda: False,
                get_pc=lambda: np.eye(2),
                cdelt=[-0.02, 0.02],
            ),
        )
        params_ecl = _extract_astropy_wcs_params(wcs_ecl)
        assert params_ecl is not None and params_ecl["frame"] == "ECLIPTIC"

        # Invalid WCS cases
        assert (
            _extract_astropy_wcs_params(
                SimpleNamespace(wcs=SimpleNamespace(ctype=["ONLY1"]))
            )
            is None
        )
        assert (
            _extract_astropy_wcs_params(
                SimpleNamespace(wcs=SimpleNamespace(ctype=["RA---ZZZ", "DEC--ZZZ"]))
            )
            is None
        )

        # Apply duck-typed Galactic and Ecliptic WCS via subplots
        fig_w1, ax_w1 = plt.subplots(proj=wcs_gal)
        svg_w1 = fig_w1.to_svg()
        assert ax_w1._wcs_frame == "GALACTIC" and "<svg" in svg_w1
        assert len(re.findall(r"<(path|line)\b", svg_w1)) >= 2
        fig_w2, ax_w2 = plt.subplots(
            proj="wcs", proj_kw={"frame": "ECLIPTIC", "cdelt": (-0.01, 0.01)}
        )
        svg_w2 = fig_w2.to_svg()
        assert ax_w2._wcs_frame == "ECLIPTIC" and "<svg" in svg_w2
        assert len(re.findall(r"<(path|line)\b", svg_w2)) >= 2
        fig_w3, ax_w3 = plt.subplots(proj="wcs", proj_kw={"wcs": wcs_ecl})
        svg_w3 = fig_w3.to_svg()
        assert ax_w3._wcs_frame == "ECLIPTIC" and "<svg" in svg_w3
        assert len(re.findall(r"<(path|line)\b", svg_w3)) >= 2

        # Duck-typed Cartopy CRS with rich proj4_params
        fake_crs = SimpleNamespace(
            proj4_params={
                "proj": "lcc",
                "lon_0": -95.0,
                "lat_0": 40.0,
                "lat_1": 33.0,
                "lat_2": 45.0,
                "lat_ts": 35.0,
                "h": 35785831.0,
                "zone": 15,
                "south": True,
                "o_lon_p": 10.0,
                "o_lat_p": 50.0,
            }
        )
        parsed_crs = _extract_cartopy_crs_params(fake_crs)
        assert parsed_crs is not None
        pname, pkw = parsed_crs
        assert pname == "lcc"
        assert pkw["center_lon"] == -95.0
        assert pkw["std_parallels"] == (33.0, 45.0)
        assert pkw["southern"] is True

    def test_cartopy_robinson_projection_renders(self) -> None:
        ccrs = pytest.importorskip("cartopy.crs")
        fig_cc, _ = plt.subplots(proj=ccrs.Robinson(central_longitude=20.0))
        svg_cc = fig_cc.to_svg()
        assert "<svg" in svg_cc
        assert len(re.findall(r"<path\b", svg_cc)) >= 3
        assert len(svg_cc) > 1000

    def test_apply_projection_polar_taylor_geo_globe_and_errors(self) -> None:
        # Polar with full keyword surface
        fig_p, ax_p = plt.subplots(
            proj="polar",
            proj_kw={
                "theta0": "N",
                "thetadir": "cw",
                "thetalim": (0, 180),
                "r0": 0.1,
                "rlabelpos": 45.0,
                "rborder": True,
                "rscale": "linear",
                "thetastep": 30.0,
                "thetalabel": "Azimuth",
                "rlabel": "Radius",
            },
        )
        ax_p.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5])
        svg_p = fig_p.to_svg()
        assert "<svg" in svg_p
        assert len(re.findall(r"<path\b", svg_p)) >= 5
        assert "Azimuth" in svg_p and "Radius" in svg_p

        # Taylor with rlim fallback, corr_ticks, theta_unit, corr_label
        fig_t, _ = plt.subplots(
            proj="taylor",
            proj_kw={
                "quadrant": "half",
                "rlim": (0.0, 2.5),
                "ref_std": 1.0,
                "corr_ticks": [0.0, 0.5, 0.9],
                "theta_unit": "corr",
                "corr_label": "Correlation ($r$)",
            },
        )
        svg_t = fig_t.to_svg()
        assert "<svg" in svg_t
        assert len(re.findall(r"<path\b", svg_t)) >= 3
        assert "Correlation" in svg_t

        # Geo with rich kwargs + geo map_projection wrapper
        fig_g, _ = plt.subplots(
            proj="geo",
            proj_kw={
                "map_projection": "lcc",
                "lat_1": 30.0,
                "lat_2": 60.0,
                "lonlim": (-130.0, -60.0),
                "latlim": (20.0, 55.0),
                "lonlines": 15.0,
                "latlines": [25.0, 40.0, 50.0],
                "labels": "bl",
                "rotatelabels": True,
                "dms": True,
                "lakes": True,
                "round": False,
                "show_minor_graticules": True,
                "coast_color": "#333333",
                "border_color": "#666666",
                "river_color": "#3b82f6",
                "lake_color": "#93c5fd",
                "innerborders": "#999999",
            },
        )
        svg_g = fig_g.to_svg()
        assert "<svg" in svg_g
        assert len(re.findall(r"<path\b", svg_g)) >= 5
        assert "\u00b0" in svg_g

        # Geo innerborders="none" and globe3d
        fig_g2, _ = plt.subplots(
            proj="merc",
            proj_kw={"innerborders": "none", "lon_step": 30.0, "lat_step": 20.0},
        )
        svg_g2 = fig_g2.to_svg()
        assert "<svg" in svg_g2
        assert len(re.findall(r"<path\b", svg_g2)) >= 3
        assert len(svg_g2) > 500
        fig_gl, _ = plt.subplots(
            proj="globe3d", proj_kw={"coastlines": True, "graticules": True}
        )
        svg_gl = fig_gl.to_svg()
        assert "<svg" in svg_gl
        assert len(re.findall(r"<path\b", svg_gl)) >= 1
        assert len(re.findall(r"<(circle|ellipse)\b", svg_gl)) >= 1

        # Errors
        with pytest.raises(TypeError):
            plt.subplots(proj=12345)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown projection"):
            plt.subplots(proj="nonexistent_proj_xyz")


class TestGridSpecAndCompose:
    def test_gridspec_and_subplotspec_full_api(self) -> None:
        gs = GridSpec(
            2,
            3,
            width_ratios=[1.0, 2.0, 1.0],
            height_ratios=[1.5, 1.0],
            wspace=0.3,
            hspace=0.4,
            left=0.1,
            right=0.95,
            top=0.9,
            bottom=0.1,
        )
        assert gs.get_geometry() == (2, 3)
        assert gs.wratios == [1.0, 2.0, 1.0]
        assert gs.hratios == [1.5, 1.0]
        assert gs.get_width_ratios() == [1.0, 2.0, 1.0]
        assert gs.get_height_ratios() == [1.5, 1.0]
        assert (gs.wspace, gs.hspace, gs.left, gs.right, gs.top, gs.bottom) == (
            0.3,
            0.4,
            0.1,
            0.95,
            0.9,
            0.1,
        )
        assert len(gs) == 6
        assert len(list(gs)) == 6
        assert "GridSpec(2, 3" in repr(gs)

        sp = gs[0, 1:]
        assert sp.get_gridspec() is gs
        assert sp.row_slice == slice(0, 1) and sp.col_slice == slice(1, 3)
        assert list(sp.rowspan) == [0] and list(sp.colspan) == [1, 2]
        assert sp.get_geometry() == (2, 3, 1, 2)
        assert sp.get_rows_columns() == (2, 3, 0, 0, 1, 2)
        assert sp.is_first_row() is True and sp.is_last_row() is False
        assert sp.is_first_col() is False and sp.is_last_col() is True
        assert sp.get_topmost_subplotspec() is sp
        assert sp == gs[0, 1:] and (sp == "other") is False
        assert "SubplotSpec" in repr(sp)

        # Nested subgridspec fraction resolution
        sub_gs = sp.subgridspec(2, 1, height_ratios=[1.0, 3.0])
        sub_sp = sub_gs[1, 0]
        assert sub_sp.get_topmost_subplotspec() is sp
        left, bottom, width, height = sub_sp.resolve_nested_fraction()
        assert left == pytest.approx(0.25)
        assert width == pytest.approx(0.75)
        assert height == pytest.approx((1.5 / 2.5) * 0.75)
        assert 0.0 < bottom < 1.0

        # GridSpec.subgridspec inherits spacing, copy & update work
        sub2 = gs.subgridspec(1, 2)
        assert sub2.wspace == 0.3 and sub2.hspace == 0.4
        cloned = gs.copy(
            wratios=[2.0, 2.0, 2.0], hratios=[1.0, 1.0], space=0.5, left=0.2
        )
        assert cloned.width_ratios == [2.0, 2.0, 2.0]
        assert cloned.wspace == 0.5 and cloned.hspace == 0.5 and cloned.left == 0.2
        assert cloned != gs and (cloned == "other") is False
        kw = cloned.to_subplots_kwargs()
        assert kw["nrows"] == 2 and kw["ncols"] == 3 and kw["left"] == 0.2

        # Flat indexing & flat slice
        assert gs[-1].to_grid_span() == (1, 2, 2, 3)
        assert gs[0:2].to_grid_span() == (0, 1, 0, 2)

        # Validation errors
        with pytest.raises(ValueError):
            GridSpec(0, 2)
        with pytest.raises(ValueError):
            GridSpec(2, 2, width_ratios=[1.0], wratios=[1.0])
        with pytest.raises(ValueError):
            GridSpec(2, 2, height_ratios=[1.0], hratios=[1.0])
        with pytest.raises(ValueError):
            GridSpec(2, 2, width_ratios=[1.0, -1.0])
        with pytest.raises(ValueError):
            GridSpec(2, 2, width_ratios=[1.0, 1.0, 1.0])
        with pytest.raises(TypeError):
            SubplotSpec("bad", 0, 0)  # type: ignore[arg-type]
        with pytest.raises(IndexError):
            _ = gs[0, 1, 2]  # type: ignore[index]
        with pytest.raises(IndexError):
            _ = gs[99]
        with pytest.raises(IndexError):
            _ = gs[0:4:2]
        with pytest.raises(IndexError):
            _ = gs[3:1]
        with pytest.raises(IndexError):
            _ = gs[0, 0:2:2]
        with pytest.raises(IndexError):
            _ = gs[0, 2:1]
        with pytest.raises(TypeError):
            _ = gs["bad"]  # type: ignore[index]
        with pytest.raises(ValueError):
            cloned.update(width_ratios=[1, 1, 1], wratios=[1, 1, 1])
        with pytest.raises(ValueError):
            cloned.update(height_ratios=[1, 1], hratios=[1, 1])
        with pytest.raises(TypeError):
            cloned.update(unknown_key=1)

    def test_compose_spacer_group_operators_and_errors(self) -> None:
        fig_a, ax_a = plt.subplots()
        ax_a.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5], label="A")
        ax_a.annotate(
            "peak",
            xy=(1.0, 1.0),
            xytext=(0.5, 0.8),
            xycoords="data",
            textcoords="axes fraction",
        )

        fig_b, ax_b = plt.subplots()
        ax_b.plot([0.0, 1.0, 2.0], [1.0, 0.2, 0.8], label="B")

        sp = spacer()
        assert repr(sp) == "Spacer()"
        grp_sp = sp | None
        assert isinstance(grp_sp, ComposeGroup) and grp_sp.kind == "h"
        assert "ComposeGroup" in repr(grp_sp)
        grp_v = sp / None
        assert isinstance(grp_v, ComposeGroup) and grp_v.kind == "v"

        # Spacer & ComposeGroup operators with Figure
        plate1 = sp | fig_a
        plate2 = fig_a | sp
        plate3 = sp / fig_b
        plate4 = fig_b / sp
        plate5 = grp_sp | fig_a
        plate6 = fig_b / grp_v
        for p in (plate1, plate2, plate3, plate4, plate5, plate6):
            assert "<svg" in p.to_svg()

        # NotImplemented returns for unsupported operands
        assert sp.__or__(123) is NotImplemented
        assert sp.__ror__(123) is NotImplemented
        assert sp.__truediv__(123) is NotImplemented
        assert sp.__rtruediv__(123) is NotImplemented
        assert grp_sp.__or__(123) is NotImplemented
        assert grp_sp.__ror__(123) is NotImplemented
        assert grp_sp.__truediv__(123) is NotImplemented
        assert grp_sp.__rtruediv__(123) is NotImplemented

        # Compose single figure, ComposeGroup with ratios, jagged 2D layout, and options
        single = compose(
            fig_a,
            width_ratios=[1.0],
            height_ratios=[1.0],
            abc=True,
            collect_legends=True,
            figsize=(5.0, 3.0),
        )
        assert "<svg" in single.to_svg()

        grp_h = ComposeGroup("horizontal", [fig_a, fig_b])
        p_grp = compose(grp_h, width_ratios=[2.0, 1.0], height_ratios=[1.0])
        assert "<svg" in p_grp.to_svg()

        jagged = compose(
            [[fig_a, fig_b], [fig_b]],
            width_ratios=[1.5, 1.0],
            height_ratios=[1.0, 1.2],
            wspace="1em",
            hspace="1em",
        )
        assert len(jagged.axes) == 3 and "<svg" in jagged.to_svg()

        row_1d = compose(
            [fig_a, fig_b],
            height_ratios=[1.0],
            abc="(a)",
            abcloc="ul",
            suptitle="Plate",
        )
        assert "<svg" in row_1d.to_svg()

        # Validation errors
        with pytest.raises(ValueError):
            ComposeGroup("diagonal", [fig_a])
        with pytest.raises(ValueError):
            ComposeGroup("h", [fig_a, fig_b], ratios=[1.0])
        with pytest.raises(TypeError):
            ComposeGroup("h", [fig_a], ratios="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ComposeGroup("h", [fig_a], ratios=[0.0])
        with pytest.raises(ValueError):
            compose(None)
        with pytest.raises(ValueError):
            compose([])
        with pytest.raises(ValueError):
            compose([[fig_a], []])
        with pytest.raises(ValueError):
            compose(fig_a, width_ratios=[1.0, 2.0])
        with pytest.raises(ValueError):
            compose(fig_a, height_ratios=[1.0, 2.0])
        with pytest.raises(ValueError):
            compose(ComposeGroup("v", [fig_a, fig_b]), width_ratios=[1.0, 2.0])
        with pytest.raises(ValueError):
            compose(ComposeGroup("h", [fig_a, fig_b]), height_ratios=[1.0, 2.0])
        with pytest.raises(ValueError):
            compose([fig_a, fig_b], height_ratios=[1.0, 2.0])
        with pytest.raises(ValueError):
            compose([[fig_a, fig_b]], width_ratios=[1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            compose([[fig_a, fig_b, fig_a], [fig_a, fig_b]], width_ratios=[1.0, 2.0])
        with pytest.raises(ValueError):
            compose(fig_a, figsize=(5.0,))
        with pytest.raises(TypeError):
            compose(12345)
        with pytest.raises(TypeError):
            compose([12345])
