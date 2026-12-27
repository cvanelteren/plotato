"""UltraPlot public behavioral compatibility suite for colors, scales, tickers, config, backends, projections, demos, and animations."""

from __future__ import annotations

import io
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from PIL import Image

import plotato as uplt


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _assert_nonblank_svg(fig: uplt.Figure) -> str:
    svg = fig.to_svg()
    assert isinstance(svg, str)
    assert svg.lstrip().startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    primitives = (
        "path",
        "rect",
        "circle",
        "ellipse",
        "line",
        "polygon",
        "polyline",
        "text",
        "image",
    )
    has_geom = any(
        any(elem.tag.endswith(tag) for tag in primitives) for elem in root.iter()
    )
    assert has_geom, "Rendered SVG has no visible geometric or text elements"
    return svg


def _assert_nonblank_png(fig: uplt.Figure, *, dpi: int = 72) -> bytes:
    png = fig.to_png(dpi=dpi)
    assert isinstance(png, bytes)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 500
    rgba = np.asarray(fig.to_rgba(dpi=dpi))
    assert rgba.ndim == 3 and rgba.shape[2] == 4
    assert float(rgba[..., :3].std()) > 0.5, "Rendered RGBA image appears uniform/blank"
    return png


def _assert_nonblank_pdf(fig: uplt.Figure) -> bytes:
    pdf = fig.to_pdf()
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500
    return pdf


def _assert_all_outputs(fig: uplt.Figure, *, dpi: int = 72) -> tuple[str, bytes, bytes]:
    svg = _assert_nonblank_svg(fig)
    png = _assert_nonblank_png(fig, dpi=dpi)
    pdf = _assert_nonblank_pdf(fig)
    return svg, png, pdf


@pytest.fixture(autouse=True)
def _restore_rc_and_backend():
    prev_backend = uplt.get_backend()
    uplt.rc.reset()
    uplt.set_backend("wgpu")
    uplt.rc._explicit.discard("backend")
    try:
        yield
    finally:
        uplt.rc.reset()
        if prev_backend in uplt.list_backends():
            uplt.set_backend(prev_backend)
        else:
            uplt.set_backend("wgpu")
        uplt.rc._explicit.discard("backend")


# ---------------------------------------------------------------------------
# 1. Colors, Colormaps & Cycles
# ---------------------------------------------------------------------------


def test_color_conversions_and_perceptual_adjustments() -> None:
    rgb = uplt.to_rgb("#2b5b84")
    assert len(rgb) == 3
    assert all(0.0 <= c <= 1.0 for c in rgb)

    rgba = uplt.to_rgba("red", alpha=0.4)
    assert len(rgba) == 4
    assert rgba[3] == pytest.approx(0.4)
    assert uplt.to_hex(rgba, keep_alpha=True).endswith("66")

    shifted = uplt.shift_hue("#2b5b84", 60.0)
    assert shifted.startswith("#") and shifted.lower() != "#2b5b84"

    brighter = uplt.scale_luminance("#2b5b84", 1.3)
    darker = uplt.scale_luminance("#2b5b84", 0.6)
    assert uplt.relative_luminance(brighter) > uplt.relative_luminance(darker)

    muted = uplt.scale_saturation("#cc3311", 0.4)
    vivid = uplt.scale_saturation("#cc3311", 1.2)
    assert muted.startswith("#") and vivid.startswith("#") and muted != vivid

    alpha_hex = uplt.set_alpha("#2b5b84", 0.25)
    assert uplt.to_rgba(alpha_hex)[3] == pytest.approx(0.25, abs=0.02)


def test_opencolor_and_xkcd_named_colors_render() -> None:
    assert uplt.to_hex("indigo9").startswith("#")
    assert uplt.to_hex("blue5").startswith("#")
    assert uplt.to_hex("gray8").startswith("#")
    assert uplt.to_hex("xkcd:sky blue").startswith("#")
    assert uplt.to_hex("xkcd:coral").startswith("#")
    assert uplt.to_hex(("Viridis", 0.5)).startswith("#")
    assert uplt.to_hex(("colorblind", 1)).startswith("#")

    fig, ax = uplt.subplots()
    x = np.linspace(0.0, 2.0 * np.pi, 40)
    ax.plot(x, np.sin(x), color="indigo9", label="OpenColor")
    ax.plot(x, np.cos(x), color="xkcd:sky blue", label="XKCD")
    ax.legend(loc="ur")
    svg, _, _ = _assert_all_outputs(fig)
    assert uplt.to_hex("indigo9").lower() in svg.lower()


def test_colormap_builtin_catalog_lookup_and_reversal() -> None:
    builtins = uplt.available_colormaps()
    assert len(builtins) == 223
    assert len(uplt.colormaps) >= 223

    assert "fire" in uplt.colormaps
    assert "Fire" in uplt.colormaps
    assert "fire_r" in uplt.colormaps
    assert "fire_s" in uplt.colormaps
    assert "should_not_exist" not in uplt.colormaps
    with pytest.raises(KeyError):
        _ = uplt.colormaps["should_not_exist"]

    cmap = uplt.Colormap("rainbow")
    cmap_r = cmap.reversed()
    assert np.allclose(uplt.to_rgba(cmap.sample(0.0)), uplt.to_rgba(cmap_r.sample(1.0)))
    assert np.allclose(uplt.to_rgba(cmap.sample(1.0)), uplt.to_rgba(cmap_r.sample(0.0)))

    cmap_suffix_r = uplt.Colormap("Viridis_r")
    cmap_orig = uplt.Colormap("Viridis")
    assert np.allclose(
        uplt.to_rgba(cmap_orig.sample(0.15)),
        uplt.to_rgba(cmap_suffix_r.sample(0.85)),
        atol=0.03,
    )


def test_colormap_slicing_cut_and_shift() -> None:
    base = uplt.Colormap("Viridis")
    sliced = uplt.Colormap("Viridis", left=0.2, right=0.8)
    assert np.allclose(
        uplt.to_rgba(sliced.sample(0.0)),
        uplt.to_rgba(base.sample(0.2)),
        atol=0.02,
    )
    assert np.allclose(
        uplt.to_rgba(sliced.sample(1.0)),
        uplt.to_rgba(base.sample(0.8)),
        atol=0.02,
    )

    cut_cm = uplt.Colormap("RdBu").cut(0.2)
    assert cut_cm.sample(0.5) != base.sample(0.0)

    shifted = uplt.Colormap("twilight").shifted(90.0)
    assert shifted.sample(0.0) != uplt.Colormap("twilight").sample(0.0)

    z = np.outer(np.linspace(-1.0, 1.0, 16), np.linspace(0.0, 1.0, 16))
    fig, axs = uplt.subplots(ncols=3, share=False)
    for ax, cm, title in zip(
        axs, (sliced, cut_cm, shifted), ("Sliced", "Cut", "Shifted")
    ):
        ax.imshow(z, cmap=cm, colorbar="b")
        ax.format(title=title)
    _assert_all_outputs(fig)


def test_colormap_merging_listmode_cycle_and_single_color_ramp() -> None:
    merged = uplt.Colormap("Blues_r", "Reds")
    assert merged.sample(0.0) != merged.sample(1.0)

    disc_list = uplt.Colormap(["r", "b", "g"], listmode="discrete")
    assert len(disc_list.colors()) == 3
    assert disc_list.colors()[0].lower() == uplt.to_hex("r").lower()

    cb_cmap = uplt.Colormap("colorblind")
    s3_cmap = uplt.Colormap("set3")
    assert len(cb_cmap.colors()) >= 6
    assert len(s3_cmap.colors()) >= 8

    ramp = uplt.Colormap("indigo9")
    assert uplt.relative_luminance(ramp.sample(0.0)) > uplt.relative_luminance(
        ramp.sample(1.0)
    )

    dc = uplt.DiscreteColormap(["#ff0000", "#0000ff"], N=3, alpha=0.5)
    assert dc.N == 3
    assert [uplt.to_hex(c, keep_alpha=True) for c in dc.colors()] == [
        "#ff000080",
        "#0000ff80",
        "#ff000080",
    ]
    dc_named = uplt.DiscreteColormap(["red", "blue"], N=3, alpha=0.5)
    assert [uplt.to_hex(c, keep_alpha=True) for c in dc_named.colors()] == [
        uplt.to_hex(uplt.set_alpha(c, 0.5), keep_alpha=True)
        for c in ("red", "blue", "red")
    ]
    assert uplt.DiscreteColormap(["red", "red"]).monochrome is True
    assert uplt.DiscreteColormap(["red", "blue"]).monochrome is False

    z = np.arange(16, dtype=float).reshape(4, 4)
    fig, axs = uplt.subplots(ncols=4, share=False)
    for ax, cm in zip(axs, (merged, disc_list, cb_cmap, ramp)):
        ax.imshow(z, cmap=cm, colorbar="b")
    _assert_all_outputs(fig)


def test_cycle_builtins_n_sampling_and_multi_arg_lists() -> None:
    cycles = uplt.available_cycles()
    assert len(cycles) == 47
    for expected in (
        "colorblind",
        "okabe_ito",
        "nature_minimal",
        "FlatUI",
        "Set3",
        "wada_kyoto",
        "editorial_classic",
    ):
        assert expected in cycles

    c10 = uplt.Cycle("algae", N=10)
    assert len(c10) == 10
    assert len(c10.colors) == 10

    c5 = uplt.Cycle("colorblind", N=5)
    assert len(c5) == 5

    multi = uplt.Cycle(["r", "b"], ["g", "y"])
    assert len(multi) == 4
    assert [c.lower() for c in multi.colors] == [
        uplt.to_hex(k).lower() for k in ("r", "b", "g", "y")
    ]


def test_cycle_multi_property_and_axes_set_prop_cycle() -> None:
    cyc = uplt.Cycle(
        ["red", "green", "black"],
        marker=["X", "o"],
        linestyle=["-", "--"],
    )
    first = cyc.get_next()
    assert first["color"] == uplt.to_hex("red")
    assert first["marker"] == "X"
    assert first["linestyle"] == "-"

    for idx in range(len(cyc)):
        nxt = cyc.get_next()
        if idx < len(cyc) - 1:
            assert nxt != first
        else:
            assert nxt == first

    empty = uplt.Cycle()
    assert empty.get_next() == {"color": "#000000"}

    fig, ax = uplt.subplots()
    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    ax.set_prop_cycle(uplt.Cycle(colors))
    for i in range(3):
        ax.plot([0.0, 1.0], [i, i + 1], label=f"L{i}")
    spec = json.loads(fig.to_json())
    line_hexes = [
        uplt.to_hex(
            (s["Line"]["color"]["r"], s["Line"]["color"]["g"], s["Line"]["color"]["b"])
        ).lower()
        for s in spec["axes"][0]["series"]
    ]
    assert line_hexes == colors
    _assert_all_outputs(fig)


def test_register_cmaps_cycles_and_colors() -> None:
    custom_cc = uplt.ContinuousColormap.from_list("compat_cc", ["#102030", "#f0e0d0"])
    uplt.register_cmaps({"compat_cc": custom_cc})
    uplt.register_cycles({"compat_cyc": ["#112233", "#445566", "#778899"]})
    uplt.register_colors({"compat_teal": "#12807a"})

    assert uplt.Colormap("compat_cc").sample(0.5) == custom_cc.sample(0.5)
    assert uplt.Cycle("compat_cyc").color_at(1).lower() == "#445566"
    assert uplt.to_hex("compat_teal").lower() == "#12807a"

    fig, ax = uplt.subplots()
    z = np.linspace(0.0, 1.0, 25).reshape(5, 5)
    m = ax.imshow(z, cmap="compat_cc")
    ax.colorbar(m, loc="r")
    ax.plot([0.0, 4.0], [0.0, 4.0], color=uplt.to_hex("compat_teal"), linewidth=2.5)
    _assert_all_outputs(fig)


def test_register_colors_direct_name_in_plot() -> None:
    uplt.register_colors({"compat_teal_xfail": "#12807a"})
    fig, ax = uplt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0], color="compat_teal_xfail")


# ---------------------------------------------------------------------------
# 2. Norms, Scales & Tickers
# ---------------------------------------------------------------------------


def test_basic_norms_linear_log_power_symlog_centered() -> None:
    lin = uplt.LinearNorm(vmin=0.0, vmax=10.0, clip=True)
    assert lin(5.0) == pytest.approx(0.5)
    assert lin(15.0) == pytest.approx(1.0)

    logn = uplt.LogNorm(vmin=1.0, vmax=100.0)
    assert logn(10.0) == pytest.approx(0.5)

    pown = uplt.PowerNorm(gamma=0.5, vmin=0.0, vmax=16.0)
    assert pown(4.0) == pytest.approx(0.5)

    symn = uplt.SymLogNorm(linthresh=1.0, vmin=-100.0, vmax=100.0)
    assert symn(0.0) == pytest.approx(0.5)
    assert symn(10.0) > 0.5 and symn(-10.0) < 0.5

    cent = uplt.CenteredNorm(vcenter=5.0, halfrange=5.0)
    assert cent(5.0) == pytest.approx(0.5)
    assert cent(0.0) == pytest.approx(0.0)
    assert cent(10.0) == pytest.approx(1.0)

    pos_grid = np.geomspace(1.0, 100.0, 25).reshape(5, 5)
    signed_grid = np.linspace(-20.0, 20.0, 25).reshape(5, 5)
    fig, axs = uplt.subplots(ncols=4, share=False)
    for ax, arr, nm in (
        (axs[0], pos_grid, lin),
        (axs[1], pos_grid, logn),
        (axs[2], pos_grid, pown),
        (axs[3], signed_grid, symn),
    ):
        m = ax.imshow(arr, cmap="Viridis", norm=nm)
        ax.colorbar(m, loc="b")
    _assert_all_outputs(fig)


def test_twoslope_and_diverging_norms() -> None:
    ts = uplt.TwoSlopeNorm(vcenter=0.0, vmin=-2.0, vmax=8.0)
    assert ts(-2.0) == pytest.approx(0.0)
    assert ts(0.0) == pytest.approx(0.5)
    assert ts(4.0) == pytest.approx(0.75)

    div_fair = uplt.DivergingNorm(vcenter=0.0, vmin=-2.0, vmax=8.0, fair=True)
    div_unfair = uplt.DivergingNorm(vcenter=0.0, vmin=-2.0, vmax=8.0, fair=False)
    assert div_fair(0.0) == pytest.approx(0.5)
    assert div_unfair(0.0) == pytest.approx(0.5)
    # With fair=True, -2 is closer to center than +8 so it maps above 0.0
    assert div_fair(-2.0) > 0.0
    assert div_unfair(-2.0) == pytest.approx(0.0)

    z = np.outer(np.linspace(-2.0, 8.0, 12), np.linspace(0.5, 1.5, 12))
    fig, axs = uplt.subplots(ncols=2, share=False)
    for ax, nm, title in zip(axs, (div_fair, ts), ("Diverging Fair", "TwoSlope")):
        m = ax.pcolormesh(z, cmap="RdBu_r", norm=nm)
        ax.colorbar(m, loc="r")
        ax.format(title=title)
    _assert_all_outputs(fig)


def test_segmented_and_discrete_norms_including_mpl_and_reversed() -> None:
    seg_fair = uplt.SegmentedNorm([0.0, 1.0, 5.0, 20.0], vcenter=1.0, fair=True)
    assert seg_fair(1.0) == pytest.approx(0.5)
    assert seg_fair(0.0) > 0.0
    assert seg_fair(20.0) == pytest.approx(1.0)

    seg_unfair = uplt.SegmentedNorm([0.0, 1.0, 5.0, 20.0], vcenter=1.0, fair=False)
    assert seg_unfair(0.0) == pytest.approx(0.0)
    assert seg_unfair(1.0) == pytest.approx(0.5)
    assert seg_unfair(20.0) == pytest.approx(1.0)

    # DiscreteNorm wrapping matplotlib.colors.Normalize with reversed levels
    dn_rev = uplt.DiscreteNorm([10.0, 5.0, 2.0, 0.0], norm=mcolors.Normalize(0.0, 10.0))
    assert dn_rev.descending is True
    assert dn_rev.levels == [0.0, 2.0, 5.0, 10.0]
    assert dn_rev(1.0) > dn_rev(8.0)

    dn_log = uplt.DiscreteNorm(
        [1.0, 10.0, 100.0, 1000.0], norm=mcolors.LogNorm(1.0, 1000.0)
    )
    assert dn_log.kind == "discrete"

    z = np.geomspace(1.0, 500.0, 36).reshape(6, 6)
    fig, axs = uplt.subplots(ncols=2, share=False)
    m0 = axs[0].pcolormesh(z, cmap="vik", norm=seg_fair)
    axs[0].colorbar(m0, loc="r")
    m1 = axs[1].pcolormesh(z, cmap="Viridis", norm=dn_log)
    axs[1].colorbar(m1, loc="r")
    _assert_all_outputs(fig)


@pytest.mark.parametrize(
    ("spec", "x_vals"),
    [
        ("linear", np.linspace(0.0, 10.0, 15)),
        ("log", np.geomspace(1.0, 1000.0, 15)),
        ("symlog", np.linspace(-20.0, 20.0, 15)),
        ("logit", np.linspace(0.05, 0.95, 15)),
        ("power", np.linspace(0.5, 9.0, 15)),
        ("exp", np.linspace(0.1, 3.0, 15)),
        ("inverse", np.linspace(1.0, 10.0, 15)),
        (("cutoff", 0, 2), np.linspace(-2.0, 6.0, 15)),
        ("asinh", np.linspace(-10.0, 10.0, 15)),
        ("mercator", np.linspace(-70.0, 70.0, 15)),
        ("sine", np.linspace(-80.0, 80.0, 15)),
    ],
)
def test_scales_all_named_and_tuple_specs_render(spec, x_vals: np.ndarray) -> None:
    scale_obj = uplt.Scale(spec)
    assert isinstance(scale_obj, uplt.BaseScale)
    y_vals = np.linspace(1.0, 5.0, x_vals.size)
    fig, ax = uplt.subplots(size_in=(3.0, 2.2))
    ax.plot(x_vals, y_vals)
    ax.format(xscale=spec)
    _assert_all_outputs(fig)


def test_scale_transforms_positive_latitude_and_cutoff() -> None:
    for scale_obj, vals, expected in (
        (uplt.PowerScale(2.0), np.array([1.0, 2.0, 3.0]), np.array([1.0, 4.0, 9.0])),
        (
            uplt.ExpScale(a=2.0, b=2.0, c=3.0),
            np.array([0.0, 1.0]),
            np.array([3.0, 12.0]),
        ),
        (uplt.InverseScale(), np.array([2.0, 4.0]), np.array([0.5, 0.25])),
    ):
        fwd = scale_obj.forward(vals)
        assert np.allclose(fwd, expected)
        assert np.allclose(scale_obj.inverse(fwd), vals)

    with pytest.raises(ValueError):
        uplt.MercatorLatitudeScale(thresh=90.0)
    merc = uplt.MercatorLatitudeScale(thresh=80.0)
    lats = np.array([-45.0, 0.0, 30.0])
    assert np.allclose(merc.inverse(merc.forward(lats)), lats)

    sine = uplt.SineLatitudeScale()
    assert np.allclose(
        sine.inverse(sine.forward(np.array([-60.0, 30.0]))), [-60.0, 30.0]
    )

    cutoff = uplt.CutoffScale(10.0, 2.0, 20.0)
    cvals = np.array([0.0, 10.0, 15.0, 25.0])
    assert np.allclose(cutoff.inverse(cutoff.forward(cvals)), cvals)


def test_func_scale_roundtrip_and_validation() -> None:
    fs = uplt.FuncScale((lambda v: v * 2.0 + 1.0, lambda v: (v - 1.0) / 2.0))
    arr = np.array([1.0, 3.0, 7.0])
    assert np.allclose(fs.forward(arr), np.array([3.0, 7.0, 15.0]))
    assert np.allclose(fs.inverse(fs.forward(arr)), arr)

    with pytest.raises(ValueError):
        uplt.FuncScale((lambda v: v,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        uplt.FuncScale(("not_callable", lambda v: v))  # type: ignore[arg-type]


def test_locators_multiple_fixed_auto_log_index() -> None:
    mult = uplt.Locator("multiple", base=0.5)
    assert np.allclose(mult.tick_values(0.0, 2.0), [0.0, 0.5, 1.0, 1.5, 2.0])

    fixed = uplt.Locator("fixed", [0.0, 0.3, 0.9])
    assert fixed.tick_values(0.0, 1.0) == [0.0, 0.3, 0.9]

    auto = uplt.Locator("auto")
    auto_ticks = auto.tick_values(0.0, 10.0)
    assert len(auto_ticks) >= 3

    log_loc = uplt.Locator("log")
    assert np.allclose(log_loc.tick_values(1.0, 1000.0), [1.0, 10.0, 100.0, 1000.0])

    idx_loc = uplt.Locator("index", base=2, offset=1)
    assert np.allclose(idx_loc.tick_values(0.0, 10.0), [1.0, 3.0, 5.0, 7.0, 9.0])
    assert idx_loc.tick_values(5.0, 5.0) == [5.0]
    assert idx_loc.tick_values(-5.0, 5.0) == [1.0, 3.0, 5.0]

    fig, ax = uplt.subplots()
    ax.plot(np.linspace(0.0, 2.0, 20), np.linspace(1.0, 1000.0, 20))
    ax.format(xlocator=mult, yscale="log", ylocator=log_loc)
    _assert_all_outputs(fig)


def test_formatters_sci_sigfig_percent_log_and_tuples() -> None:
    sci = uplt.SciFormatter(precision=2)
    assert sci(12345.0) == "1.23×10⁴"
    assert sci(0.12345) == "1.23×10⁻¹"
    assert sci(0.0) == "0"

    sig = uplt.SigFigFormatter(sigfig=3)
    assert sig(12345.0) == "12300"
    assert sig(0.12345) == "0.123"
    assert uplt.SigFigFormatter(sigfig=2, base=5)(87.0) == "85"

    pct = uplt.PercentFormatter(xmax=1.0)
    assert pct(0.5) == "50%"

    logf = uplt.Formatter("log")
    assert logf(100.0) == "10²"

    frac = uplt.FracFormatter()
    assert frac(np.pi / 2.0) == "π/2"

    # Tuple specs via Formatter factory
    assert uplt.Formatter(("sci", 2))(12345.0) == "1.23×10⁴"
    assert uplt.Formatter(("sigfig", 3))(123.45) == "123"
    assert uplt.Formatter(("percent", 1.0))(0.25) == "25%"

    fig, ax = uplt.subplots()
    ax.plot(np.linspace(0.0, 1.0, 10), np.linspace(0.0, 12000.0, 10))
    ax.format(xlocator=0.25, xformatter=("percent", 1.0), yformatter=("sci", 2))
    svg, _, _ = _assert_all_outputs(fig)
    assert "50%" in svg


def test_top_level_logformatter_export() -> None:
    assert hasattr(uplt, "LogFormatter")
    assert uplt.LogFormatter()(100.0) == "10²"


def test_cfdatetime_formatter_cftime_object() -> None:
    cftime = pytest.importorskip("cftime")
    fmt = uplt.CFDatetimeFormatter("%Y-%m-%d", calendar="noleap")
    dt = cftime.datetime(2001, 2, 28, calendar="noleap")
    assert fmt(dt) == "2001-02-28"


def test_degree_lon_lat_locators_and_formatters() -> None:
    lon_loc = uplt.LongitudeLocator()
    lat_loc = uplt.LatitudeLocator()
    lon_ticks = lon_loc.tick_values(-200.0, 200.0)
    lat_ticks = lat_loc.tick_values(-100.0, 100.0)
    assert min(lon_ticks) >= -180.0 and max(lon_ticks) <= 180.0
    assert min(lat_ticks) >= -90.0 and max(lat_ticks) <= 90.0

    deg_f = uplt.DegreeFormatter()
    lon_f = uplt.LongitudeFormatter()
    lat_f = uplt.LatitudeFormatter()
    assert deg_f(45.0) == "45°"
    assert lon_f(-60.0) == "60°W"
    assert lon_f(60.0) == "60°E"
    assert lon_f(180.0) == "180°"
    assert lat_f(30.0) == "30°N"
    assert lat_f(-30.0) == "30°S"

    dms_lon = uplt.Formatter("dmslon")
    dms_lat = uplt.Formatter("dmslat")
    assert dms_lon(-12.5) == "12°30'W"
    assert dms_lat(45.25) == "45°15'N"


def test_cf_datetime_formatter_and_calendars() -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("cftime")

    fmt = uplt.CFDatetimeFormatter("%Y-%m-%d", units="days since 2000-01-01")
    assert fmt(31) == "2000-02-01"

    # Short range (days) & long range (centuries) + non-standard calendars
    for cal, periods, freq in (
        ("standard", 10, "D"),
        ("standard", 200, "YE"),
        ("noleap", 24, "MS"),
        ("360_day", 24, "MS"),
        ("all_leap", 24, "MS"),
        ("julian", 24, "MS"),
    ):
        times = xr.date_range("2000-01-01", periods=periods, freq=freq, calendar=cal)
        da = xr.DataArray(
            np.sin(np.linspace(0.0, 2.0 * np.pi, periods)),
            dims=("time",),
            coords={"time": times},
        )
        fig, ax = uplt.subplots(size_in=(3.2, 2.2))
        ax.plot(da)
        ax.format(title=f"cal:{cal}")
        _assert_all_outputs(fig)


# ---------------------------------------------------------------------------
# 3. Config & Backends
# ---------------------------------------------------------------------------


def test_rc_live_sync_views_and_context() -> None:
    assert "abc" in uplt.rc_ultraplot
    assert "abc" not in uplt.rc_matplotlib
    assert "axes.spines.top" in uplt.rc_matplotlib
    assert "axes.spines.top" not in uplt.rc_ultraplot

    uplt.rc_matplotlib["font.size"] = 14.0
    assert uplt.rc["font.size"] == 14.0

    uplt.rc_ultraplot["title.size"] = 16.0
    assert uplt.rc["title.size"] == 16.0
    assert uplt.rc_matplotlib["axes.titlesize"] == 16.0

    uplt.rc["facecolor"] = "#f2f4f8"
    assert uplt.rc_matplotlib["axes.facecolor"] == "#f2f4f8"

    with uplt.rc.context({"font.size": 19.0, "abc": "(a)"}):
        assert uplt.rc_matplotlib["font.size"] == 19.0
        assert uplt.rc_ultraplot["abc"] == "(a)"
    assert uplt.rc_matplotlib["font.size"] == 14.0
    assert uplt.rc_ultraplot["abc"] is False


def test_rc_helpers_find_category_changed_reset_save_load(tmp_path: Path) -> None:
    uplt.rc["font.size"] = 12.5
    uplt.rc["grid.alpha"] = 0.25
    assert uplt.rc.find("font.size") == 12.5
    assert "alpha" in uplt.rc.category("grid")
    assert "font.size" in uplt.rc.changed

    rc_file = tmp_path / "custom.ultraplotrc"
    uplt.rc.save(rc_file)
    assert rc_file.exists()

    uplt.rc.reset()
    assert uplt.rc["font.size"] == pytest.approx(9.0)
    assert uplt.rc.changed == {}

    load_file = tmp_path / "load.rc"
    load_file.write_text("cycle: colorblind\nfont.size: 13.0\n", encoding="utf-8")
    uplt.rc.load(str(load_file))
    assert uplt.rc["cycle"] == "colorblind"
    assert uplt.rc["font.size"] == pytest.approx(13.0)


@pytest.mark.parametrize("cycle_name", ["Qual1", "colorblind", "okabe_ito", "FlatUI"])
def test_rc_cycle_assignment_and_rendering(cycle_name: str) -> None:
    uplt.rc["cycle"] = cycle_name
    fig, ax = uplt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    _assert_all_outputs(fig)


def test_rc_cycle_non_string_and_invalid() -> None:
    with pytest.raises(ValueError):
        uplt.rc["cycle"] = 1234
    uplt.rc["cycle"] = ["#5790fc", "#f89c20", "#e42536"]
    fig, ax = uplt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])


def test_backends_registry_context_and_render_figure() -> None:
    available = uplt.backends.list_backends()
    for required in ("wgpu", "svg", "pdf", "typst", "html"):
        assert required in available

    fig, ax = uplt.subplots(size_in=(3.0, 2.0))
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.5, 0.5])

    png = uplt.backends.render_figure(fig, backend="wgpu")
    svg = uplt.backends.render_figure(fig, backend="svg")
    pdf = uplt.backends.render_figure(fig, backend="pdf")
    typ = uplt.backends.render_figure(fig, backend="typst")
    html = uplt.backends.render_figure(fig, backend="html")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert pdf.startswith(b"%PDF-")
    assert isinstance(typ, str) and len(typ) > 50
    assert isinstance(html, str) and "<html" in html.lower()

    with uplt.backends.backend_context("svg"):
        assert uplt.backends.get_backend() == "svg"
        ctx_out = uplt.backends.render_figure(fig)
        assert isinstance(ctx_out, str) and ctx_out.startswith("<svg")
    assert uplt.backends.get_backend() == "wgpu"


def test_top_level_get_backend_sync() -> None:
    fig, ax = uplt.subplots(size_in=(3.0, 2.0))
    ax.plot([0.0, 1.0], [0.0, 1.0])
    with uplt.backends.backend_context("svg"):
        assert uplt.get_backend() == "svg"

    uplt.backends.register_backend(
        "compat_echo",
        lambda f, **kw: f"compat:{len(f.to_svg())}",
        mime_type="text/plain",
        file_ext=".txt",
    )
    try:
        assert "compat_echo" in uplt.backends.list_backends()
        assert uplt.backends.render_figure(fig, backend="compat_echo").startswith(
            "compat:"
        )
    finally:
        uplt.backends.unregister_backend("compat_echo")


# ---------------------------------------------------------------------------
# 4. Projections: Geo, Polar, Taylor, 3D, WCS
# ---------------------------------------------------------------------------


def test_proj_constructors_and_cart_geo_aliases() -> None:
    p_lcc = uplt.Proj("lcc", lon_0=-95, lat_0=40)
    assert p_lcc.name == "lcc"

    for ctor in (
        uplt.Mollweide,
        uplt.Robinson,
        uplt.PlateCarree,
        uplt.NorthPolarStereo,
    ):
        fig, ax = uplt.subplots(proj=ctor(), size_in=(3.2, 2.0))
        ax.format(coast=True)
        _assert_all_outputs(fig)

    fig_aliases, axs = uplt.subplots(
        ncols=2,
        proj=("cart", "geo"),
        proj_kw={2: {"map_projection": uplt.Robinson()}},
    )
    axs[0].plot([0.0, 1.0], [0.0, 1.0])
    axs[1].format(coast=True)
    _assert_all_outputs(fig_aliases)


@pytest.mark.parametrize(
    "proj_name",
    [
        "robin",
        "moll",
        "ortho",
        "kav7",
        "lcc",
        "aea",
        "npstere",
        "rotpole",
        "igh",
        "utm",
        "nsper",
        "eck4",
        "cass",
        "poly",
        "behrmann",
        "gall",
    ],
)
def test_key_earth_projections_render_nonblank(proj_name: str) -> None:
    fig, ax = uplt.subplots(proj=proj_name, size_in=(3.2, 2.2))
    ax.format(coast=True)
    _assert_nonblank_svg(fig)
    _assert_nonblank_png(fig)


def test_geo_features_coast_land_ocean_borders_rivers_lakes_innerborders() -> None:
    fig_base, ax_base = uplt.subplots(proj="lcc", size_in=(4.0, 3.0))
    ax_base.format(lonlim=(-125, -65), latlim=(22, 52), coast=True)
    svg_base = _assert_nonblank_svg(fig_base)

    fig_full, ax_full = uplt.subplots(proj="lcc", size_in=(4.0, 3.0))
    ax_full.format(
        lonlim=(-125, -65),
        latlim=(22, 52),
        coast=True,
        land=True,
        ocean=True,
        borders=True,
        rivers=True,
        lakes=True,
        innerborders=True,
        coastcolor="gray8",
        lakecolor="blue2",
    )
    svg_full, _, _ = _assert_all_outputs(fig_full)
    assert len(svg_full) > len(svg_base)


def test_geo_globe_cyclic_wrapping() -> None:
    lon = np.linspace(0.0, 350.0, 24)
    lat = np.linspace(-80.0, 80.0, 12)
    lon2d, lat2d = np.meshgrid(lon, lat)
    field = np.cos(np.deg2rad(lat2d)) * np.sin(np.deg2rad(lon2d))

    fig, axs = uplt.subplots(ncols=2, proj="robin", size_in=(6.4, 2.6))
    axs.format(coast=True)
    m0 = axs[0].contourf(lon, lat, field, globe=True, levels=8, cmap="RdBu_r")
    m1 = axs[1].pcolormesh(lon, lat, field, globe=True, cmap="Viridis")
    axs[0].colorbar(m0, loc="b")
    axs[1].colorbar(m1, loc="b")
    _assert_all_outputs(fig)


def test_geo_regional_limits_boundinglat_and_dms_labels() -> None:
    fig, axs = uplt.subplots(
        ncols=3,
        proj={1: "lcc", 2: "npstere", 3: "merc"},
        size_in=(8.4, 2.8),
    )
    axs[0].format(
        lonlim=(-120.0, -70.0),
        latlim=(25.0, 55.0),
        coast=True,
        labels=True,
        dms=True,
    )
    axs[1].format(
        boundinglat=55.0,
        coast=True,
        round=True,
        lonlabels=True,
        latlabels=True,
    )
    axs[2].format(
        lonlim=(-20.0, 40.0),
        latlim=(30.0, 65.0),
        coast=True,
        lonlabels=True,
        latlabels=False,
    )
    _assert_all_outputs(fig)


def test_polar_projection_compass_sector_and_rlines() -> None:
    theta = np.linspace(0.0, 1.5 * np.pi, 60)
    r = 0.6 + 0.3 * np.sin(3.0 * theta)

    fig, ax = uplt.subplots(proj="polar", size_in=(3.5, 3.5))
    ax.plot(theta, r, color="blue6", linewidth=2.0)
    ax.format(
        theta0="N",
        thetadir=-1,
        thetalim=(0.0, 270.0),
        r0=0.0,
        rlim=(0.5, 1.0),
        rlines=0.25,
        rlabelpos=45.0,
        thetalabel="Azimuth",
        rlabel="Radius",
        title="Polar Sector",
    )
    svg, _, _ = _assert_all_outputs(fig)
    assert "Azimuth" in svg and "Radius" in svg


def test_taylor_projection_quadrants_q1_q2_q4_and_rmsd() -> None:
    fig, axs = uplt.subplots(
        ncols=3,
        proj="taylor",
        proj_kw={1: {"quadrant": 1}, 2: {"quadrant": 2}, 3: {"quadrant": 4}},
        size_in=(8.4, 2.8),
    )
    axs[0].scatter_corr([0.95, 0.75, 0.45], [0.9, 1.15, 1.3])
    axs[0].format(quadrant=1, rlim=(0.0, 1.6), corrlabel="Q1 Corr")

    axs[1].scatter_corr([0.85, -0.3, -0.8], [1.0, 0.9, 1.2])
    axs[1].format(quadrant=2, rlim=(0.0, 1.6), thetaunit="deg", corrlabel="Q2 Deg")

    axs[2].scatter_corr([0.9, 0.4, 0.2], [0.8, 1.1, 1.0])
    axs[2].format(quadrant=4, rlim=(0.0, 1.6), thetaunit="rad", corrlabel="Q4 Rad")

    spec = json.loads(fig.to_json())
    assert [a["projection"]["Taylor"]["quadrant"] for a in spec["axes"]] == [1, 2, 4]
    assert all(a["projection"]["Taylor"]["show_rmsd"] is True for a in spec["axes"])
    _assert_all_outputs(fig)


def test_3d_plot_surface_and_camera() -> None:
    g = np.linspace(-2.0, 2.0, 18)
    X, Y = np.meshgrid(g, g)
    Z = np.cos(X) * np.sin(Y)

    fig, axs = uplt.subplots(ncols=2, proj="3d", size_in=(7.0, 3.4))
    m = axs[0].plot_surface(X, Y, Z, cmap="Viridis")
    axs[0].view_init(elev=30.0, azim=-45.0)
    axs[0].colorbar(m, loc="r")
    axs[0].format(title="Surface")

    axs[1].plot_surface(X, Y, Z, wireframe=True, cmap="Plasma")
    axs[1].view_init(elev=40.0, azim=35.0)
    axs[1].format(title="Wireframe")
    _assert_all_outputs(fig)


def test_3d_bar3d_quiver3d_contour3d_and_voxels() -> None:
    fig, axs = uplt.subplots(nrows=2, ncols=2, proj="3d", size_in=(7.2, 6.4))

    # bar3d
    bx = np.array([0.0, 1.0, 0.0, 1.0])
    by = np.array([0.0, 0.0, 1.0, 1.0])
    bz = np.zeros(4)
    dz = np.array([1.0, 2.5, 1.7, 3.1])
    axs[0, 0].bar3d(bx, by, bz, 0.6, 0.6, dz, cmap="Viridis")
    axs[0, 0].format(title="Bar3D")

    # quiver3d
    xs = np.linspace(-1.0, 1.0, 3)
    QX, QY, QZ = np.meshgrid(xs, xs, xs)
    axs[0, 1].quiver3d(
        QX, QY, QZ, -QY, QX, 0.3 * np.ones_like(QZ), length=0.35, normalize=True
    )
    axs[0, 1].format(title="Quiver3D")

    # contour3d with wall projection
    cg = np.linspace(-2.0, 2.0, 18)
    CX, CY = np.meshgrid(cg, cg)
    CZ = np.exp(-(CX * CX + CY * CY))
    axs[1, 0].contour3d(CX, CY, CZ, levels=6, cmap="Viridis")
    axs[1, 0].contour3d(CX, CY, CZ, levels=5, cmap="Plasma", zdir="z", offset=-0.4)
    axs[1, 0].format(title="Contour3D")

    # voxels
    idx = np.indices((3, 3, 3))
    filled = (idx[0] + idx[1] + idx[2]) % 2 == 0
    axs[1, 1].voxels(filled, cmap="Fire")
    axs[1, 1].format(title="Voxels")

    _assert_all_outputs(fig)


def test_wcs_projection_slices_3d_and_4d() -> None:
    wcs_proj = uplt.Proj(
        "wcs",
        projection="TAN",
        crpix=(12.0, 9.0),
        crval=(266.405, -28.936),
        cdelt=(-0.05, 0.05),
        frame="ICRS",
    )
    cube3 = np.arange(4 * 18 * 24, dtype=np.float64).reshape(4, 18, 24)
    cube4 = np.linspace(0.0, 10.0, 2 * 3 * 18 * 24).reshape(2, 3, 18, 24)

    fig, axs = uplt.subplots(ncols=3, proj=wcs_proj, share=False, size_in=(8.4, 2.8))
    m0 = axs[0].imshow(cube3, slices=("x", "y", 2), cmap="Viridis")
    assert m0.vmin == pytest.approx(float(cube3[2].min()))
    assert m0.vmax == pytest.approx(float(cube3[2].max()))

    m1 = axs[1].pcolormesh(cube4, slices=("x", "y", 1, 0), cmap="Plasma")
    assert m1.vmin <= float(cube4[0, 1].min())
    assert m1.vmax >= float(cube4[0, 1].max())

    axs[2].contourf(cube3, slices=("x", "y", 1), levels=6, cmap="Fire")
    _assert_all_outputs(fig)


def test_wcs_coords_beam_and_scalebar() -> None:
    wcs_proj = uplt.Proj(
        "wcs",
        projection="TAN",
        crpix=(20.0, 20.0),
        crval=(180.0, 30.0),
        cdelt=(-0.05, 0.05),
        frame="ICRS",
    )
    fig, ax = uplt.subplots(proj=wcs_proj, size_in=(4.0, 3.6))
    img = np.outer(np.linspace(0.0, 1.0, 40), np.linspace(0.0, 1.0, 40))
    m = ax.imshow(img, cmap="Viridis")
    ax.colorbar(m, loc="r")
    ax.coords[0].set_axislabel("RA (J2000)")
    ax.coords[1].set_axislabel("Dec (J2000)")
    ax.coords[0].set_major_formatter("hh:mm:ss")
    ax.coords[0].set_ticks(number=5)
    ax.coords[1].set_ticks(values=[29.5, 30.0, 30.5])
    ax.add_beam(0.2, 0.1, pa=30.0, corner="bottom left")
    ax.add_scalebar(0.5, label="0.5 deg", corner="bottom right")
    svg, _, _ = _assert_all_outputs(fig)
    assert "0.5 deg" in svg


def test_wcs_frame_reprojection_galactic_fk5_ecliptic() -> None:
    wcs_proj = uplt.Proj(
        "wcs",
        projection="TAN",
        crpix=(18.0, 15.0),
        crval=(266.405, -28.936),
        cdelt=(-0.05, 0.05),
        frame="ICRS",
    )
    l_1d = np.linspace(-0.8, 0.8, 24)
    b_1d = np.linspace(-0.6, 0.6, 20)
    L, B = np.meshgrid(l_1d, b_1d)
    field = np.exp(-((L / 0.35) ** 2 + (B / 0.25) ** 2))

    fig, axs = uplt.subplots(ncols=2, proj=wcs_proj, share=False, size_in=(7.0, 3.2))
    m = axs[0].imshow(
        field,
        extent=[float(l_1d[0]), float(l_1d[-1]), float(b_1d[0]), float(b_1d[-1])],
        origin="lower",
        transform=axs[0].get_transform("galactic"),
        cmap="Fire",
    )
    assert m.vmax > 0.7
    axs[0].contour(
        L,
        B,
        field,
        levels=[0.3, 0.6],
        color="white",
        transform=axs[0].get_transform("galactic"),
    )

    ra_1d = np.linspace(265.8, 267.0, 16)
    dec_1d = np.linspace(-29.5, -28.3, 14)
    RA, DEC = np.meshgrid(ra_1d, dec_1d)
    z2 = np.sin((RA - 266.4) * 3.0) * np.cos((DEC + 28.9) * 3.0)
    axs[1].pcolormesh(
        RA, DEC, z2, transform=axs[1].get_transform("fk5"), cmap="Viridis"
    )
    axs[1].contourf(
        field, transform=axs[1].get_transform("ecliptic"), levels=4, alpha=0.4
    )
    _assert_all_outputs(fig)


# ---------------------------------------------------------------------------
# 5. Demos & Animations
# ---------------------------------------------------------------------------


def test_demo_show_cmaps_and_show_cycles() -> None:
    fig_cm, axs_cm = uplt.show_cmaps()
    assert fig_cm is not None and len(axs_cm) >= 190
    _assert_nonblank_svg(fig_cm)

    fig_cm_sub, axs_cm_sub = uplt.show_cmaps("Fire", "Viridis")
    assert len(axs_cm_sub) == 2
    _assert_all_outputs(fig_cm_sub)

    fig_cy, axs_cy = uplt.show_cycles()
    assert fig_cy is not None and len(axs_cy) >= 26
    _assert_all_outputs(fig_cy)


def test_demo_show_colors_and_show_fonts() -> None:
    fig_col, axs_col = uplt.show_colors(nhues=4)
    assert fig_col is not None and len(axs_col) >= 1
    _assert_all_outputs(fig_col)

    fig_fnt, axs_fnt = uplt.show_fonts()
    assert fig_fnt is not None and len(axs_fnt) >= 1
    _assert_nonblank_svg(fig_fnt)
    _assert_nonblank_png(fig_fnt)


def test_demo_show_channels_and_show_colorspaces() -> None:
    with pytest.raises(ValueError):
        uplt.show_channels()

    fig_ch, axs_ch = uplt.show_channels("viridis", N=16)
    assert fig_ch is not None and len(axs_ch) >= 3
    _assert_all_outputs(fig_ch)

    fig_cs, axs_cs = uplt.show_colorspaces()
    assert fig_cs is not None and len(axs_cs) == 3
    _assert_nonblank_svg(fig_cs)
    _assert_nonblank_png(fig_cs)


def test_func_animation_save_gif_and_to_html(tmp_path: Path) -> None:
    fig, ax = uplt.subplots(size_in=(2.8, 2.2))
    x = np.linspace(0.0, 2.0 * np.pi, 40)

    def update(frame: int) -> None:
        ax.clear()
        ax.plot(x, np.sin(x + 0.5 * frame), color="blue6")
        ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2), title=f"Frame {frame}")

    anim = uplt.FuncAnimation(fig, update, frames=3, interval=60)
    gif_path = tmp_path / "wave.gif"
    out_path = anim.save_gif(gif_path, fps=10, dpi=72)
    assert out_path == gif_path
    assert gif_path.exists() and gif_path.stat().st_size > 200
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 3

    html = anim.to_html(dpi=72)
    assert isinstance(html, str)
    assert "<img" in html or "<canvas" in html
    assert len(html) > 1000

    with pytest.raises(ValueError):
        anim.save(tmp_path / "bad.gif", writer="unknown_writer")


def test_artist_animation_gif_and_html(tmp_path: Path) -> None:
    fig, ax = uplt.subplots(size_in=(2.6, 2.0))
    frames = []
    for k in range(3):
        ax.clear()
        ax.plot([0.0, 1.0, 2.0], [0.0, 0.5 * (k + 1), 1.0], color="red6")
        frames.append(fig.to_rgba(dpi=72))

    aa = uplt.ArtistAnimation(fig, frames, interval=80)
    gif_path = tmp_path / "artist.gif"
    aa.save_gif(gif_path, fps=8, dpi=72)
    assert gif_path.exists() and gif_path.stat().st_size > 200
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 3

    html = aa.to_html()
    assert "<img" in html or "<canvas" in html
    repr_html = aa._repr_html_()
    assert "<img" in repr_html or "<canvas" in repr_html

    empty_aa = uplt.ArtistAnimation(fig, [])
    with pytest.raises(ValueError):
        empty_aa.save_gif(tmp_path / "empty.gif")
