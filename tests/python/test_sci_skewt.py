"""Tests for pure-Rust Skew-T log-P thermodynamic diagrams (grid, adiabats, sounding, CAPE/CIN)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import plotato as plt
from plotato.sci_proj import (
    inv_skew_x,
    skew_x,
    skewt_grid,
    skewt_sounding,
)


def _assert_valid_svg(svg: str) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 500


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def _assert_no_circular_dots(text: str) -> None:
    for dot in ("\u00b7", "\u2022", "\u25cf"):
        assert dot not in text


def _sample_convective_sounding() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pressure_hpa, temp_c, dewpoint_c) with boundary-layer CIN and deep CAPE."""
    pressure = np.array(
        [
            1000.0,
            950.0,
            900.0,
            850.0,
            700.0,
            500.0,
            400.0,
            300.0,
            250.0,
            200.0,
            150.0,
            100.0,
        ]
    )
    temp_c = np.array(
        [30.0, 26.5, 25.0, 21.0, 8.0, -12.0, -24.0, -40.0, -50.0, -58.0, -60.0, -58.0]
    )
    dewpoint_c = np.array(
        [22.0, 20.0, 17.0, 12.0, 0.0, -22.0, -34.0, -50.0, -60.0, -68.0, -72.0, -74.0]
    )
    return pressure, temp_c, dewpoint_c


def test_skew_x_and_inv_skew_x_geometry_and_edge_cases() -> None:
    """Skew coordinate transform is exact at p_ref, shifts right aloft, and round-trips."""
    assert float(skew_x(15.0, 1000.0, p_ref=1000.0, skew_deg=45.0)) == pytest.approx(
        15.0, abs=1e-12
    )
    assert float(skew_x(15.0, 500.0, p_ref=1000.0, skew_deg=0.0)) == pytest.approx(
        15.0, abs=1e-12
    )

    pressures = np.array([1000.0, 850.0, 700.0, 500.0, 250.0, 100.0])
    temps = np.array([25.0, 15.0, 4.0, -16.0, -48.0, -62.0])
    xs = skew_x(temps, pressures, p_ref=1000.0, skew_deg=45.0)
    assert np.all(np.isfinite(xs))
    # Zero isotherm shifts strictly right as pressure decreases.
    zero_xs = skew_x(0.0, pressures, p_ref=1000.0, skew_deg=45.0)
    assert np.all(np.diff(zero_xs) > 0.0)

    recovered = inv_skew_x(xs, pressures, p_ref=1000.0, skew_deg=45.0)
    np.testing.assert_allclose(recovered, temps, atol=1e-12)

    # Non-positive pressure/p_ref and non-finite inputs safely produce NaN.
    bad_x = skew_x([10.0, 10.0, math.nan], [0.0, -50.0, 500.0])
    assert np.all(np.isnan(bad_x))
    assert math.isnan(float(skew_x(10.0, 500.0, p_ref=-1.0)))
    assert math.isnan(float(inv_skew_x(10.0, 0.0)))
    assert math.isnan(float(inv_skew_x(10.0, 500.0, skew_deg=math.nan)))


def test_skewt_grid_axes_config_ticks_and_reference_layers() -> None:
    """skewt_grid configures inverted log-P axes, math-in-parens labels, and reference lines."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.0))

    ret0 = axs[0].skewt()
    assert ret0 is axs[0]
    assert axs[0]._skewt_cfg == {
        "p_min": 100.0,
        "p_max": 1050.0,
        "p_ref": 1000.0,
        "skew_deg": 45.0,
        "tlim": (-40.0, 50.0),
    }

    ret1 = skewt_grid(
        axs[1],
        p_min=150.0,
        p_max=1000.0,
        p_ref=1000.0,
        skew_deg=40.0,
        tlim=(-30.0, 40.0),
        pressure_levels=[1000.0, 850.0, 700.0, 500.0, 300.0, 150.0],
        show_labels=True,
    )
    assert ret1 is axs[1]

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    cfg0 = ax0["config"]
    assert cfg0["xscale"] == "Linear"
    assert cfg0["yscale"] == {"Log": {"base": 10.0}}
    assert cfg0["invert_y"] is True
    assert cfg0["xlim"] == pytest.approx([-40.0, 50.0])
    assert cfg0["ylim"] == pytest.approx([100.0, 1050.0])
    assert cfg0["xlabel"] == "Temperature ($T$, °C)"
    assert cfg0["ylabel"] == "Pressure ($p$, hPa)"
    assert cfg0["yticks"] == pytest.approx(
        [1000.0, 850.0, 700.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0]
    )
    assert cfg0["xticks"] == pytest.approx(
        [-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    )

    # Every reference layer emits at least one Line series at its documented z-order.
    zorders = {s["Line"]["zorder"] for s in ax0["series"] if "Line" in s}
    assert {-20, -18, -17, -16, -15, -14}.issubset(zorders)
    assert len(ax0["annotations"]) > 0
    for ann in ax0["annotations"]:
        _assert_no_circular_dots(ann["text"])

    ax1 = spec["axes"][1]
    assert ax1["config"]["ylim"] == pytest.approx([150.0, 1000.0])
    assert ax1["config"]["xlim"] == pytest.approx([-30.0, 40.0])
    assert ax1["config"]["yticks"] == pytest.approx(
        [1000.0, 850.0, 700.0, 500.0, 300.0, 150.0]
    )


def test_skewt_dry_and_moist_adiabats_physics_and_isolation() -> None:
    """Dry adiabats follow Poisson cooling and moist adiabats stay warmer via latent heat."""
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.8))

    # Left panel: isolate dry adiabats at skew_deg=0 so x equals T directly.
    axs[0].skewt(
        p_min=100.0,
        p_max=1000.0,
        skew_deg=0.0,
        tlim=(-130.0, 45.0),
        dry_adiabats=[20.0],
        show_isobars=False,
        show_isotherms=False,
        show_dry_adiabats=True,
        show_moist_adiabats=False,
        show_mixing_ratios=False,
        show_labels=False,
        curve_steps=60,
        dry_adiabat_color="#c2410c",
    )

    # Right panel: isolate moist pseudoadiabats at skew_deg=0 anchored at 20 °C at 1000 hPa.
    axs[1].skewt(
        p_min=100.0,
        p_max=1000.0,
        skew_deg=0.0,
        tlim=(-130.0, 45.0),
        moist_adiabats=[20.0],
        show_isobars=False,
        show_isotherms=False,
        show_dry_adiabats=False,
        show_moist_adiabats=True,
        show_mixing_ratios=False,
        show_labels=False,
        curve_steps=60,
        moist_adiabat_color="#15803d",
    )

    spec = json.loads(fig.to_json())
    dry_lines = [s["Line"] for s in spec["axes"][0]["series"] if "Line" in s]
    moist_lines = [s["Line"] for s in spec["axes"][1]["series"] if "Line" in s]
    assert len(dry_lines) == 1
    assert len(moist_lines) == 1
    assert spec["axes"][0]["annotations"] == []
    assert spec["axes"][1]["annotations"] == []

    dry_t = np.asarray(dry_lines[0]["x"], dtype=np.float64)
    dry_p = np.asarray(dry_lines[0]["y"], dtype=np.float64)
    assert dry_lines[0]["linestyle"] == "Solid"
    assert dry_lines[0]["zorder"] == -16
    assert np.all(np.diff(dry_p) < 0.0)
    assert np.all(np.diff(dry_t) < 0.0)
    # Verify Poisson law T(p) = (20 + 273.15) * (p / 1000)^0.2854 - 273.15.
    expected_dry = (20.0 + 273.15) * np.power(dry_p / 1000.0, 0.2854) - 273.15
    np.testing.assert_allclose(dry_t, expected_dry, atol=1e-6)

    moist_t = np.asarray(moist_lines[0]["x"], dtype=np.float64)
    moist_p = np.asarray(moist_lines[0]["y"], dtype=np.float64)
    assert moist_lines[0]["linestyle"] == "Dashed"
    assert moist_lines[0]["zorder"] == -15
    assert np.all(np.diff(moist_p) < 0.0)
    assert np.all(np.diff(moist_t) < 0.0)
    # Moist adiabat must stay strictly warmer aloft than dry adiabat from same 1000 hPa anchor.
    dry_at_moist_p = (20.0 + 273.15) * np.power(moist_p / 1000.0, 0.2854) - 273.15
    assert moist_t[0] == pytest.approx(20.0, abs=1e-6)
    assert np.all(moist_t[1:] > dry_at_moist_p[1:])


def test_skewt_sounding_profiles_lcl_and_cape_cin_shading() -> None:
    """skewt_sounding plots T, Td, lifted parcel, LCL marker, and CAPE/CIN polygons."""
    p, t, td = _sample_convective_sounding()
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.skewt(p_min=100.0, p_max=1050.0, skew_deg=45.0)

    summary = ax.skewt_sounding(
        p,
        t,
        td,
        parcel=True,
        shade_cape=True,
        shade_cin=True,
        lcl_marker=True,
        cape_alpha=0.28,
        cin_alpha=0.20,
        legend="ur",
    )

    assert summary["n_valid_levels"] == len(p)
    assert summary["cape_j_kg"] > 500.0
    assert summary["cin_j_kg"] < 0.0
    assert summary["lcl_pressure_hpa"] is not None
    assert summary["lcl_temp_c"] is not None
    assert summary["lfc_pressure_hpa"] is not None
    assert summary["el_pressure_hpa"] is not None
    assert (
        1000.0
        >= summary["lcl_pressure_hpa"]
        >= summary["lfc_pressure_hpa"]
        > summary["el_pressure_hpa"]
        >= 100.0
    )

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    sounding_series = [
        s
        for s in ax_spec["series"]
        if ("Line" in s and s["Line"]["zorder"] >= 10)
        or ("Scatter" in s and s["Scatter"]["zorder"] >= 10)
    ]
    labels = {
        s["Line"]["label"]
        for s in sounding_series
        if "Line" in s and s["Line"]["label"] is not None
    }
    assert labels == {"Temperature ($T$)", "Dewpoint ($T_d$)", "Parcel profile"}

    # Verify T and Td line geometry matches skew_x exactly.
    t_line = next(
        s["Line"]
        for s in sounding_series
        if "Line" in s and s["Line"]["label"] == "Temperature ($T$)"
    )
    td_line = next(
        s["Line"]
        for s in sounding_series
        if "Line" in s and s["Line"]["label"] == "Dewpoint ($T_d$)"
    )
    np.testing.assert_allclose(
        t_line["x"], skew_x(t, p, p_ref=1000.0, skew_deg=45.0), atol=1e-9
    )
    np.testing.assert_allclose(
        td_line["x"], skew_x(td, p, p_ref=1000.0, skew_deg=45.0), atol=1e-9
    )

    # Verify LCL diamond marker and label.
    lcl_scatters = [s["Scatter"] for s in sounding_series if "Scatter" in s]
    assert len(lcl_scatters) == 1
    assert lcl_scatters[0]["marker"] == "Diamond"
    assert any(a["text"].startswith("LCL (") for a in ax_spec["annotations"])

    # Verify CAPE and CIN Polygon patches with requested alpha values.
    polygons = [patch["Polygon"] for patch in ax_spec["patches"] if "Polygon" in patch]
    assert len(polygons) >= 2
    alphas = {round(float(poly["alpha"]), 2) for poly in polygons}
    assert 0.28 in alphas
    assert 0.20 in alphas
    for poly in polygons:
        assert len(poly["points"]) >= 3


def test_skewt_sounding_tabular_unsorted_and_edge_cases() -> None:
    """Sounding sorts unordered levels, skips NaN/Inf/non-positive p, and reads DataFrames."""
    p, t, td = _sample_convective_sounding()

    # 1. Unsorted (top-to-bottom) + dirty entries + direct skewt_sounding function call.
    fig1, ax1 = plt.subplots()
    ax1.skewt()
    dirty_p = np.concatenate([[math.nan, -10.0, 0.0], p[::-1], [math.inf]])
    dirty_t = np.concatenate([[10.0, 12.0, 15.0], t[::-1], [0.0]])
    dirty_td = np.concatenate([[5.0, math.nan, 10.0], td[::-1], [math.nan]])

    summary_dirty = skewt_sounding(
        ax1,
        dirty_p,
        dirty_t,
        dirty_td,
        parcel=True,
        shade_cape=True,
        shade_cin=True,
        show_legend=False,
    )
    assert summary_dirty["n_valid_levels"] == len(p)
    assert summary_dirty["cape_j_kg"] > 500.0

    # Verify sorted descending pressure order on emitted T curve.
    spec1 = json.loads(fig1.to_json())
    t_curves = [
        s["Line"]
        for s in spec1["axes"][0]["series"]
        if "Line" in s and s["Line"]["zorder"] == 12
    ]
    assert len(t_curves) == 1
    assert np.all(np.diff(t_curves[0]["y"]) < 0.0)

    # 2. T-only sounding (no dewpoint) dry-lifts without error.
    fig2, ax2 = plt.subplots()
    ax2.skewt()
    dry_summary = ax2.skewt_sounding(p, t, dewpoint=None, parcel=True, shade_cape=False)
    assert dry_summary["n_valid_levels"] == len(p)
    assert dry_summary["lcl_pressure_hpa"] is None

    # 3. Empty inputs and mismatched lengths.
    empty_summary = ax2.skewt_sounding([], [], [])
    assert empty_summary["n_valid_levels"] == 0
    assert empty_summary["cape_j_kg"] == pytest.approx(0.0)

    with pytest.raises(ValueError):
        ax2.skewt_sounding([1000.0, 850.0], [20.0])
    with pytest.raises(ValueError):
        ax2.skewt(tlim=(10.0,))

    # 4. Dict and Pandas DataFrame column lookup.
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"p": p, "T": t, "Td": td})
    fig3, ax3 = plt.subplots()
    ax3.skewt()
    df_summary = ax3.skewt_sounding(
        "p", "T", "Td", data=df, parcel=True, shade_cape=True
    )
    assert df_summary["n_valid_levels"] == len(p)
    assert df_summary["cape_j_kg"] == pytest.approx(
        summary_dirty["cape_j_kg"], rel=1e-9
    )


def test_skewt_dark_theme_and_svg_pdf_png_exports() -> None:
    """Full Skew-T sounding with CAPE/CIN shading renders cleanly across SVG, PDF, and PNG."""
    p, t, td = _sample_convective_sounding()

    for theme in (None, "dark"):
        kwargs = {"theme": theme} if theme is not None else {}
        fig, ax = plt.subplots(figsize=(6.4, 6.4), **kwargs)
        ax.skewt(p_min=100.0, p_max=1050.0, skew_deg=45.0)
        ax.skewt_sounding(
            p,
            t,
            td,
            parcel=True,
            shade_cape=True,
            shade_cin=True,
            lcl_marker=True,
            legend="ur",
        )
        ax.format(title="Atmospheric Sounding (Skew-T log-P)")

        svg = fig.to_svg()
        _assert_valid_svg(svg)
        _assert_no_circular_dots(svg)
        assert "Atmospheric Sounding (Skew-T log-P)" in svg
        assert "Temperature" in svg
        assert "Pressure" in svg
        assert "Dewpoint" in svg
        assert "Parcel profile" in svg
        assert "LCL" in svg

        pdf_bytes = fig.to_pdf()
        _assert_valid_pdf(pdf_bytes)

        png_bytes = fig.to_png(dpi=96.0, backend="cpu")
        _assert_valid_png(png_bytes)
