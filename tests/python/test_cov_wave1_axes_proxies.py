"""Wave 1 behavioral tests for Axis/Artist/Spine proxies, geo/polar helpers, and layout."""

from __future__ import annotations

import numpy as np
import pytest

import plotato as plt
from plotato._axes_helpers_artists import _ArtistHandle, _ArtistList
from plotato._axes_helpers_axis_proxy import (
    _ExternalContext,
    _GeoFormatterProxy,
    _GeoModuleProxy,
    _GridlinerProxy,
)
from plotato._axes_helpers_geo_polar import (
    _coerce_geo_lines,
    _coerce_step_deg,
    _compute_nice_level_edges,
    _contiguous_true_runs,
    _extract_formatter_spec,
    _extract_locator_spec,
    _normalize_geo_side_spec,
    _parse_geo_label_sides,
    _parse_geo_labels,
    _parse_pctile_spec,
    _parse_polar_rscale,
    _parse_polar_theta0,
    _parse_polar_thetadir,
    _parse_std_spec,
    _parse_taylor_corr_ticks,
    _parse_taylor_quadrant,
    _prefix_alt_kwargs,
    _wrap_globe_grid,
)
from plotato.tickers import MultipleLocator


class TestAxisAndGeoProxies:
    def test_geo_formatter_gridliner_module_and_external_context(self) -> None:
        lon_fmt = _GeoFormatterProxy("lon", dms=True)
        assert lon_fmt(0.0) == "0\u00b0"
        assert lon_fmt(180.0) == "180\u00b0"
        assert lon_fmt(200.0) == "160\u00b0W"
        assert lon_fmt(-200.0) == "160\u00b0E"
        assert lon_fmt(12.5) == "12\u00b030\u2032E"
        assert lon_fmt(12.505) == "12\u00b030\u203218\u2033E"
        assert lon_fmt(np.array([-10.0])) == "10\u00b0W"
        assert lon_fmt(float("nan")) == ""

        lat_fmt = _GeoFormatterProxy("lat", dms=True)
        assert lat_fmt(0.0) == "0\u00b0"
        assert lat_fmt(45.0) == "45\u00b0N"
        assert lat_fmt(-30.0) == "30\u00b0S"
        # Rounding carry: 59'59.9" -> 1 deg
        assert lat_fmt(59.9999 / 60.0) == "1\u00b0N"

        fig, ax = plt.subplots()
        gl = _GridlinerProxy(ax, minor=True)
        assert gl._minor is True and gl.xformatter(30.0) == "30\u00b0E"

        gm = _GeoModuleProxy()
        assert hasattr(gm.ccrs, "PlateCarree")

        assert ax._external is False
        with _ExternalContext(ax) as entered:
            assert entered is ax and ax._external is True
        assert ax._external is False

    def test_axis_proxy_full_surface(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0, 2.0], [10.0, 20.0, 30.0])

        for axis_proxy in (ax.xaxis, ax.yaxis):
            assert axis_proxy.get_label() is not None
            axis_proxy.grid(True, which="major")
            ticks = axis_proxy.set_ticks([0.0, 1.0, 2.0], labels=["a", "b", "c"])
            assert len(ticks) == 3
            assert ticks[0].get_loc() == 0.0
            assert ticks[0].label1.get_text() == "a"
            ticks[0].label1.set_text("A")
            assert ticks[0].label1.get_text() == "A"
            assert ticks[0].label1.get_window_extent().width >= 6.0
            assert ticks[0].label1.get_size() == 8.5
            assert ticks[0].label1.get_fontsize() == 8.5
            assert ticks[0].label1.get_rotation() == 0.0
            ticks[0].label1.set_rotation(45.0)
            assert ticks[0].label1.get_visible() is True

            lbls = axis_proxy.set_ticklabels(["x", "y", "z"])
            assert lbls == ["x", "y", "z"]

            # Categorical unit registration & conversion
            assert axis_proxy.update_units("cat0") is True
            assert axis_proxy.update_units(["cat1", "cat2", None]) is True
            assert axis_proxy.convert_units("cat0") == 0.0
            assert axis_proxy.convert_units("cat3") == 3.0
            arr_conv = axis_proxy.convert_units(
                np.array(["cat0", None, "cat4"], dtype=object)
            )
            assert (
                isinstance(arr_conv, np.ndarray)
                and arr_conv[0] == 0.0
                and np.isnan(arr_conv[1])
            )
            assert axis_proxy.convert_units([1.0, 2.0]) == [1.0, 2.0]

            assert axis_proxy.have_units() is False
            axis_proxy.set_units("meters")
            assert (
                axis_proxy.have_units() is True and axis_proxy.get_units() == "meters"
            )

            axis_proxy.set_scale("linear")
            assert axis_proxy.get_scale() == "linear"
            axis_proxy.set_major_locator(MultipleLocator(1.0))
            axis_proxy.set_minor_locator(MultipleLocator(0.5))
            axis_proxy.set_major_formatter("simple")
            axis_proxy.set_minor_formatter("null")
            assert axis_proxy.get_major_locator() is not None
            assert axis_proxy.get_minor_locator() is not None
            assert axis_proxy.get_major_formatter() == "simple"
            assert axis_proxy.get_minor_formatter() == "null"

            axis_proxy.set_view_interval(0.0, 5.0)
            assert axis_proxy.get_view_interval() == pytest.approx((0.0, 5.0))
            axis_proxy.set_inverted(True)
            assert axis_proxy.get_inverted() is True
            axis_proxy.set_inverted(False)

            tf = axis_proxy.get_transform()
            assert np.allclose(tf.transform([1.0, 2.0]), [1.0, 2.0])
            assert tf.inverted() is tf

            axis_proxy.set_label_text("AxisLabel")
            assert axis_proxy.get_label_text() == "AxisLabel"
            assert isinstance(axis_proxy.get_ticklocs(), np.ndarray)
            assert isinstance(axis_proxy.get_major_ticks(), list)
            assert axis_proxy.get_minor_ticks() == []
            assert isinstance(axis_proxy.get_ticklabels(), list)

            pos_target = "top" if axis_proxy._which == "x" else "right"
            assert axis_proxy.ticks_position(pos_target) == pos_target
            assert axis_proxy.get_ticks_position() == pos_target
            axis_proxy.set_label_position(pos_target)
            assert axis_proxy.get_label_position() == pos_target


class TestArtistsSpinesAndLayout:
    def test_artist_handle_list_and_spine_proxies(self) -> None:
        fig, ax = plt.subplots()
        sc = ax.scatter(
            [0.0, 1.0, 2.0], [1.0, 2.0, 3.0], s=[20.0, 30.0, 40.0], label="pts"
        )
        assert isinstance(sc, _ArtistHandle)

        # Sticky edges, draw hook, getters & setters
        sc.sticky_edges.x.append(0.0)
        assert sc.sticky_edges.x == [0.0]
        hook_called = []
        sc.draw = lambda r: hook_called.append(r)  # type: ignore[method-assign]
        assert len(hook_called) == 1

        sc.set_label("renamed")
        assert sc.get_label() == "renamed"
        sc.set_color("#2563eb")
        assert sc.get_color() == "#2563eb" and sc._color == "#2563eb"
        sc.set_facecolor("#16a34a")
        assert sc.get_facecolor() == "#16a34a"
        sc.set_facecolors(
            np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
        )
        assert sc.get_facecolors().shape == (3, 4)

        sc.set_edgecolor("#111111")
        assert sc.get_edgecolor() == "#111111"
        assert sc.get_edgecolors().shape == (1, 4)
        sc.set_edgecolors([[0.2, 0.2, 0.2, 1.0]])
        assert sc.get_edgecolors().shape == (1, 4)

        sc.set_alpha(0.7)
        assert sc.get_alpha() == pytest.approx(0.7)
        sc.set_linewidth(2.0)
        assert np.allclose(sc.get_linewidth(), [2.0])
        sc.set_linewidths([1.5, 2.5])
        assert np.allclose(sc.get_linewidths(), [1.5])
        sc.set_linewidths(None)
        assert sc.linewidth is None

        sc.set_linestyle("--")
        assert sc.get_linestyle() == "--" and sc.is_dashed() is True
        sc.set_mfc("#ff0000")
        sc.set_mec("#000000")
        sc.set_mew(1.2)
        assert (sc.get_mfc(), sc.get_mec(), sc.get_mew()) == ("#ff0000", "#000000", 1.2)

        sc.set_sizes([15.0, 25.0, 35.0])
        assert np.allclose(sc.get_sizes(), [15.0, 25.0, 35.0])
        sc.set_offsets(np.array([[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]]))
        assert sc.get_offsets().shape == (3, 2)
        bbox = sc.get_datalim()
        assert bbox.xmin == pytest.approx(0.5) and bbox.ymax == pytest.approx(3.5)

        # _ArtistHandle.set_zorder/get_zorder is an intentional compatibility stub returning 1.0.
        sc.set_zorder(5)
        sc.set_visible(True)
        assert sc.get_visible() is True and sc.get_zorder() == 1.0
        assert sc.get_solid_capstyle() == "projecting"
        assert sc.get_solid_joinstyle() == "round"
        assert sc.get_dash_capstyle() == "butt"
        assert sc.get_dash_joinstyle() == "round"
        assert len(sc.get_data()) == 2 and sc.get_children() == []
        assert sc.get_paths() and sc.get_hatch() is None
        sc.set_path_effects(["fx"])
        assert sc.get_path_effects() == ["fx"]
        assert sc.format(title="ArtistTitle") is ax
        assert sc.remove() is None

        # Line drawstyle sync + _ArtistList
        lines = ax.plot([0.0, 1.0], [0.0, 1.0], color="#dc2626")
        assert isinstance(lines, _ArtistList)
        lines[0].set_drawstyle("steps-post")
        assert lines[0].get_drawstyle() == "steps-post"
        lines.set_path_effects(["pe1"])
        assert lines[0].get_path_effects() == ["pe1"]
        assert lines.format(xlabel="X") is ax

        # Spine proxies across all 4 sides
        for side in ("bottom", "top", "left", "right"):
            sp = ax.spines[side]
            sp.set_visible(True)
            assert sp.get_visible() is True
            sp.set_color("#334155")
            assert sp.get_color() == "#334155"
            sp.set_linewidth(1.25)
            assert sp.get_linewidth() == pytest.approx(1.25)
        ax.spines["bottom"].set_position(("axes", 0.5))
        ax.spines["left"].set_position(("outward", 5.0))
        ax.spines["top"].set_visible(False)
        assert "<svg" in fig.to_svg()

    def test_geo_polar_helpers_and_axes_core_layout(self) -> None:
        assert _coerce_step_deg(None) is None
        assert _coerce_step_deg(True) is None
        assert _coerce_step_deg(15) == 15.0
        assert _coerce_step_deg([0.0, 30.0, 60.0]) == 30.0
        assert _coerce_step_deg([45.0]) == 45.0
        assert _coerce_step_deg([]) is None

        assert _coerce_geo_lines(None) == (None, None)
        assert _coerce_geo_lines(30) == (30.0, None)
        assert _coerce_geo_lines([-60.0, 0.0, 60.0]) == (None, [-60.0, 0.0, 60.0])
        assert _coerce_geo_lines([float("nan")]) == (None, None)

        assert _normalize_geo_side_spec(True, is_lon=True) == (True, "default")
        assert _normalize_geo_side_spec(False, is_lon=True) == (False, "")
        assert _normalize_geo_side_spec("both", is_lon=True) == (True, "bt")
        assert _normalize_geo_side_spec("both", is_lon=False) == (True, "lr")
        assert _normalize_geo_side_spec("all", is_lon=True) == (True, "lrtb")
        assert _normalize_geo_side_spec("none", is_lon=True) == (False, "")
        assert _normalize_geo_side_spec("on", is_lon=True) == (True, "default")
        assert _normalize_geo_side_spec("top", is_lon=True) == (True, "t")
        assert _normalize_geo_side_spec((True, False), is_lon=True) == (True, "b")
        assert _normalize_geo_side_spec((False, True), is_lon=False) == (True, "r")
        assert _normalize_geo_side_spec((True, False, True, False), is_lon=True) == (
            True,
            "bl",
        )

        assert _parse_geo_label_sides(True, None, None)[:3] == (True, None, None)
        assert _parse_geo_label_sides(False, None, None)[:3] == (False, None, None)
        assert _parse_geo_label_sides("none", None, None)[0] is False
        assert _parse_geo_label_sides("on", None, None)[0] is True
        assert _parse_geo_label_sides("all", None, None)[3:] == ("bt", "lr")
        assert _parse_geo_label_sides("tr", None, None)[3:] == ("t", "r")
        assert _parse_geo_label_sides((True, False, True, False), None, None)[3:] == (
            "b",
            "l",
        )
        assert _parse_geo_label_sides([True, False], "b", "l")[0] is True
        assert len(_parse_geo_labels("bl", "b", "l")) == 3

        assert _parse_polar_theta0("north") == 90.0
        assert _parse_polar_theta0("45") == 45.0
        assert _parse_polar_thetadir("ccw") == 1.0
        assert _parse_polar_thetadir("cw") == -1.0
        with pytest.raises(ValueError):
            _parse_polar_thetadir("invalid")
        assert _parse_polar_rscale("log") is True
        assert _parse_polar_rscale("linear") is False
        with pytest.raises(ValueError):
            _parse_polar_rscale("sqrt")

        assert _parse_taylor_quadrant("ul") == 2
        assert _parse_taylor_quadrant("3") == 3
        assert _parse_taylor_corr_ticks(MultipleLocator(0.5)) == [
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
        ]
        assert _parse_taylor_corr_ticks([0.0, 0.8]) == [0.0, 0.8]

        pref = _prefix_alt_kwargs(
            {"loc": "top", "label": "T", "ticklabelcolor": "red", "title": "Main"}, "x"
        )
        assert pref == {
            "xloc": "top",
            "xlabel": "T",
            "xticklabelcolor": "red",
            "title": "Main",
        }

        lon_w, lat_w, z_w = _wrap_globe_grid(
            np.array([0.0, 120.0, 240.0]),
            np.array([60.0, 0.0, -60.0]),
            np.arange(9.0).reshape(3, 3),
        )
        assert (
            lon_w.size == 5
            and lat_w[0] == -90.0
            and lat_w[-1] == 90.0
            and z_w.shape == (5, 5)
        )

        assert _extract_locator_spec({"kind": "auto"}) == ({"kind": "auto"}, None)
        assert _extract_locator_spec(("multiple", 2.0))[0]["kind"] == "multiple"
        assert _extract_locator_spec("unknown_loc_xyz") == (None, None)
        assert _extract_formatter_spec({"kind": "simple"}) == ({"kind": "simple"}, None)
        assert _extract_formatter_spec(("sigfig", 3))[0] is not None
        assert _extract_formatter_spec("unknown_fmt_xyz") == (None, None)

        assert _contiguous_true_runs(np.array([False, True, True, False, True])) == [
            (1, 3),
            (4, 5),
        ]
        assert _contiguous_true_runs(np.array([False, False])) == []
        edges = _compute_nice_level_edges(0.0, 10.0, 5)
        assert edges[0] <= 0.0 and edges[-1] >= 10.0
        assert _parse_std_spec(True, (-1.0, 1.0)) == (-1.0, 1.0)
        assert _parse_std_spec(2.0, (-1.0, 1.0)) == (-2.0, 2.0)
        assert _parse_std_spec((-1.5, 2.5), (-1.0, 1.0)) == (-1.5, 2.5)
        assert _parse_pctile_spec(True, (25.0, 75.0)) == (25.0, 75.0)
        assert _parse_pctile_spec(90.0, (25.0, 75.0)) == (5.0, 95.0)
        assert _parse_pctile_spec((10.0, 90.0), (25.0, 75.0)) == (10.0, 90.0)

        # Axes core layout: border flags, size inches, ticklabel visibility, gridliner toggle, draw label sharing
        fig2, axs2 = plt.subplots(nrows=2, ncols=2, share="labels")
        for a in axs2:
            a.plot([0.0, 1.0], [0.0, 1.0])
        axs2[0, 0].set_xlabel("Col0")
        axs2[0, 1].set_ylabel("Row0")
        bf_tl = axs2[0, 0]._border_flags()
        bf_br = axs2[1, 1]._border_flags()
        assert bf_tl == {"top": True, "bottom": False, "left": True, "right": False}
        assert bf_br == {"top": False, "bottom": True, "left": False, "right": True}
        w_in, h_in = axs2[0, 0]._get_size_inches()
        assert w_in > 0.0 and h_in > 0.0
        assert axs2[1, 0]._is_ticklabel_on("bottom") is True
        axs2[0, 0].format(xtickloc="top", ytickloc="both")
        assert axs2[0, 0]._is_ticklabel_on("top") is True
        assert axs2[0, 0]._is_ticklabel_on("right") is False
        axs2[0, 0].draw()
        axs2[0, 1].draw()
        assert axs2[1, 0].get_xlabel() == "Col0"
        assert axs2[0, 0].get_ylabel() == "Row0"

        # Geo gridliner toggle
        fig_g, ax_g = plt.subplots(proj="platecarree")
        ax_g._toggle_gridliner_labels(left=True, right=False, top=True, bottom=False)
        assert ax_g._is_ticklabel_on("left") is True
        assert ax_g._is_ticklabel_on("right") is False
