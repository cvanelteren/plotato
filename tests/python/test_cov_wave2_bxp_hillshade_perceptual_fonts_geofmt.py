"""Wave 2 behavioral coverage for bxp/spy, geo_hillshade, PerceptualColormap, show_fonts, and geo formatters."""

from __future__ import annotations

import types
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._colors_perceptual import PerceptualColormap
from plotato._demos_fonts import _filter_fonts_by_family, show_fonts
from plotato._extra_stats_bxp import bxp, spy
from plotato._tickers_geo_fmt import (
    DegreeFormatter,
    FracFormatter,
    LatitudeFormatter,
    LongitudeFormatter,
    _format_dms,
)


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_bxp_horizontal_errors_and_sparse_spy() -> None:
    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    stats = [
        {
            "whislo": 1.0,
            "q1": 2.0,
            "med": 3.0,
            "q3": 4.0,
            "whishi": 5.0,
            "fliers": [0.2, 6.1],
        },
        {
            "label": "Group B",
            "whislo": 1.5,
            "q1": 2.5,
            "med": 3.5,
            "q3": 4.5,
            "whishi": 5.5,
            "fliers": [6.4],
        },
    ]
    # Horizontal bxp with per-box widths + fliers + default numeric label
    bxp(
        axs[0],
        stats,
        vert=False,
        widths=[0.4, 0.6],
        showfliers=True,
        color=["#2563eb", "#dc2626"],
    )
    # Empty bxpstats returns axes cleanly
    assert bxp(axs[0], []) is axs[0]
    with pytest.raises(ValueError, match="positions length"):
        bxp(axs[0], stats, positions=[1.0])

    # spy() on duck-typed sparse COO object + invalid 1D array
    class _SparseDuck:
        def tocoo(self):
            return types.SimpleNamespace(
                shape=(6, 6),
                row=np.array([0, 1, 2, 3, 4, 5]),
                col=np.array([0, 1, 2, 3, 4, 5]),
                data=np.array([1.0, 0.0, 2.0, 3.0, 0.0, 4.0]),
            )

    spy(axs[1], _SparseDuck(), precision=0.1, markersize=5.0, color="#16a34a")
    with pytest.raises(ValueError, match="2D matrix"):
        spy(axs[1], np.array([1.0, 2.0, 3.0]))

    svg = fig.to_svg()
    assert "Group B" in svg and "#2563eb" in svg and "#16a34a" in svg


def test_geo_hillshade_descending_lon_ascending_lat_and_errors() -> None:
    fig, ax = plt.subplots(proj="plate_carree", figsize=(4.5, 2.8))
    lon_desc = np.linspace(40.0, -40.0, 12)
    lat_asc = np.linspace(-30.0, 30.0, 10)
    dem = 500.0 + 400.0 * np.outer(
        np.cos(np.deg2rad(lat_asc)), np.sin(np.deg2rad(lon_desc))
    )
    m = ax.hillshade(dem, lon=lon_desc, lat=lat_asc, cmap="terrain")
    assert m is not None and "<image" in fig.to_svg()

    with pytest.raises(ValueError, match="at least 2"):
        ax.hillshade(dem, lon=np.array([0.0]), lat=lat_asc)
    with pytest.raises(ValueError):
        ax.hillshade(dem, affine=(1.0, 2.0))


def test_perceptual_colormap_show_fonts_and_geo_formatters() -> None:
    # PerceptualColormap edge paths: from_list, single color, alpha, from_hsl, errors
    pc1 = PerceptualColormap(["#2563eb"], name="single_blue", N=16, alpha=0.75)
    assert len(pc1._stops) == 16 and pc1._stops[0][3] == pytest.approx(0.75)
    pc_list = PerceptualColormap.from_list(["#2563eb", "#f59e0b"], N=16)
    assert pc_list.name == "custom"
    pc_hcl = PerceptualColormap.from_hsl(
        "ramp_hcl",
        hue=(240.0, 20.0),
        saturation=(70.0, 85.0),
        luminance=(90.0, 30.0),
        space="hcl",
        N=16,
    )
    assert len(pc_hcl._stops) == 16
    with pytest.raises(ValueError, match="N must be >= 2"):
        PerceptualColormap(["#2563eb", "#dc2626"], N=1)
    with pytest.raises(ValueError, match="at least 1"):
        PerceptualColormap([])
    with pytest.raises(ValueError, match="left and right"):
        PerceptualColormap(["#2563eb", "#dc2626"], left=0.8, right=0.2)
    with pytest.raises(TypeError):
        PerceptualColormap(12345)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="missing required"):
        PerceptualColormap.from_list("only_name")

    # _demos_fonts: family filtering & nested font sequences
    sample_fonts = [
        "DejaVu Sans",
        "DejaVu Serif",
        "DejaVu Sans Mono",
        "Liberation Mono",
    ]
    assert "DejaVu Serif" in _filter_fonts_by_family(sample_fonts, "serif")
    assert "DejaVu Sans Mono" in _filter_fonts_by_family(sample_fonts, "monospace")
    assert "DejaVu Sans" in _filter_fonts_by_family(sample_fonts, "sans")
    fig_f1, _ = show_fonts(family="serif")
    assert "<text" in fig_f1.to_svg()
    fig_f2, _ = show_fonts(family="nonexistent_font_family_xyz")
    assert "<text" in fig_f2.to_svg()
    fig_f3, _ = show_fonts(["DejaVu Sans", ["DejaVu Serif"]])
    assert "DejaVu Sans" in fig_f3.to_svg()

    # _tickers_geo_fmt: FracFormatter, _format_dms rollover, DegreeFormatter, Lon/Lat dms
    with pytest.raises(ValueError, match="finite and non-zero"):
        FracFormatter(number=0.0)
    ff = FracFormatter(symbol="pi", number=np.pi)
    assert ff.format_data(float("nan")) == ""
    assert ff.format_data(0.0) == "0"
    assert ff.format_data(0.1234567) != ""
    assert ff.to_plotato_spec()["kind"] == "frac"

    assert _format_dms(12.0) == "12°"
    assert _format_dms(12.5) == "12°30'"
    assert "12°30'15\"" == _format_dms(12.0 + 30.0 / 60.0 + 15.0 / 3600.0)
    # Rollover: 59m 59.9999s -> +1 degree
    assert _format_dms(10.0 + 59.0 / 60.0 + 59.9999 / 3600.0) == "11°"

    dfmt = DegreeFormatter(dms=True)
    assert dfmt.format_data(float("nan")) == ""
    assert dfmt.format_data(0.0) == "0°"
    assert dfmt.format_data(-45.5) == "-45°30'"
    assert dfmt.to_plotato_spec() == {"kind": "deg", "dms": True}

    lon_dms = LongitudeFormatter(dms=True)
    lat_dms = LatitudeFormatter(dms=True)
    assert lon_dms.to_plotato_spec() == "dmslon"
    assert lat_dms.to_plotato_spec() == "dmslat"
    assert "W" in lon_dms.format_data(-30.5)
    assert "S" in lat_dms.format_data(-15.5)
