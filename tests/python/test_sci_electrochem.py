"""Tests for pure-Rust electrochemistry and kinetics primitives (CV, Nyquist, Bode, Arrhenius)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import plotato as plt
from plotato.chem import arrhenius, bode, cyclic_voltammetry, nyquist

GAS_CONSTANT_R = 8.314_462_618_153_24
BOLTZMANN_KB = 1.380_649e-23
PLANCK_H = 6.626_070_15e-34
KELVIN_OFFSET = 273.15


def _assert_all_backends(
    fig: plt.Figure, expected_svg_substrings: tuple[str, ...] = ()
) -> None:
    """Render a figure to SVG, PDF, and PNG and assert valid output."""
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")

    assert "<svg" in svg and "</svg>" in svg
    for snippet in expected_svg_substrings:
        assert snippet in svg
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 200
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 200


def _synthetic_cv(
    e_pa: float = 0.35,
    e_pc: float = 0.25,
    n_half: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a reversible single-cycle CV loop with known peak potentials."""
    e_fwd = np.linspace(-0.2, 0.8, n_half + 1)
    i_fwd = 2.5 * np.exp(-(((e_fwd - e_pa) / 0.08) ** 2)) + 0.4 / (
        1.0 + np.exp(-12.0 * (e_fwd - e_pa))
    )

    e_rev = np.linspace(0.8, -0.2, n_half + 1)[1:]
    i_rev = -2.4 * np.exp(-(((e_rev - e_pc) / 0.08) ** 2)) - 0.35 / (
        1.0 + np.exp(12.0 * (e_rev - e_pc))
    )

    return np.concatenate([e_fwd, e_rev]), np.concatenate([i_fwd, i_rev])


def _synthetic_randles(
    r_s: float = 12.5,
    r_ct: float = 85.0,
    c_dl: float = 25e-6,
    log_f_max: float = 5.0,
    log_f_min: float = -1.0,
    n: int = 61,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize complex impedance Z(f) = R_s + R_ct / (1 + j * w * R_ct * C_dl)."""
    freqs = np.logspace(log_f_max, log_f_min, n)
    omega = 2.0 * np.pi * freqs
    z = r_s + r_ct / (1.0 + 1j * omega * r_ct * c_dl)
    return freqs, z.real, z.imag


# ============================================================================
# 1. Cyclic Voltammetry (CV): IUPAC & US Conventions, Scan Arrows, Peaks
# ============================================================================


def test_cv_iupac_vs_us_conventions_scan_arrows_and_peaks() -> None:
    e, i = _synthetic_cv(e_pa=0.35, e_pc=0.25)

    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.2))

    res_iupac = axs[0].cyclic_voltammetry(
        e,
        i,
        convention="iupac",
        arrows=True,
        annotate_peaks=True,
        reference_electrode="vs. Ag/AgCl",
        label="Ferrocene (IUPAC)",
        legend="lr",
    )
    axs[0].format(title="CV (IUPAC Convention)")

    res_us = cyclic_voltammetry(
        axs[1],
        e,
        i,
        convention="us",
        n_arrows_per_sweep=3,
        arrow_size=8.0,
        annotate_peaks=True,
        color="#c43e2b",
        label="Ferrocene (US)",
        legend="ul",
    )
    axs[1].format(title="CV (US Convention)")

    # Peak detection and analytical metrics match across both conventions
    for res in (res_iupac, res_us):
        pa = res["anodic_peak"]
        pc = res["cathodic_peak"]
        assert pa is not None and pc is not None
        assert pa["potential"] == pytest.approx(0.35, abs=0.015)
        assert pc["potential"] == pytest.approx(0.25, abs=0.015)
        assert pa["current"] > 2.0
        assert pc["current"] < -2.0
        assert res["delta_ep"] == pytest.approx(
            abs(pa["potential"] - pc["potential"]), abs=1e-12
        )
        assert res["e_half"] == pytest.approx(
            0.5 * (pa["potential"] + pc["potential"]), abs=1e-12
        )
        assert res["peak_current_ratio"] == pytest.approx(
            abs(pa["current"] / pc["current"]), abs=1e-12
        )

    assert res_iupac["convention"] == "iupac"
    assert res_us["convention"] == "us"
    assert res_iupac["arrows_emitted"] == 4  # 2 per sweep * 2 sweeps
    assert res_us["arrows_emitted"] == 6  # 3 per sweep * 2 sweeps

    spec = json.loads(fig.to_json())
    ax_iupac = spec["axes"][0]
    ax_us = spec["axes"][1]

    # IUPAC: positive potential right, anodic current up
    assert ax_iupac["config"]["invert_x"] is False
    assert ax_iupac["config"]["invert_y"] is False
    assert ax_iupac["config"]["xlabel"] == "Potential ($E$, V vs. Ag/AgCl)"
    assert ax_iupac["config"]["ylabel"] == "Current ($I$, mA)"

    # US: negative potential right; y-axis stays uninverted while plotted current is flipped
    # so cathodic current is positive upward without inverted tick labels
    assert ax_us["config"]["invert_x"] is True
    assert ax_us["config"]["invert_y"] is False
    assert axs[1]._invert_x is True
    assert axs[1]._invert_y is False
    us_scatters = [s["Scatter"]["y"][0] for s in ax_us["series"] if "Scatter" in s]
    assert len(us_scatters) == 2
    assert us_scatters[0] < -2.0 and us_scatters[1] > 2.0

    # Shaftless directional arrows (linewidth == 0.0) + HLine(0) + VLine(E_1/2)
    iupac_arrows = [
        p["Arrow"]
        for p in ax_iupac["patches"]
        if "Arrow" in p and p["Arrow"]["linewidth"] == 0.0
    ]
    us_arrows = [
        p["Arrow"]
        for p in ax_us["patches"]
        if "Arrow" in p and p["Arrow"]["linewidth"] == 0.0
    ]
    assert len(iupac_arrows) == 4
    assert len(us_arrows) == 6
    assert all(a["head_length"] == pytest.approx(8.0) for a in us_arrows)
    assert any("VLine" in p for p in ax_iupac["patches"])
    assert any("HLine" in p for p in ax_iupac["patches"])

    # Peak markers (2 Scatter series) + peak/summary annotations
    iupac_scatters = [s for s in ax_iupac["series"] if "Scatter" in s]
    assert len(iupac_scatters) == 2
    ann_texts = [a["text"] for a in ax_iupac["annotations"]]
    assert any("E_{\\mathrm{pa}}" in t for t in ann_texts)
    assert any("E_{\\mathrm{pc}}" in t for t in ann_texts)
    assert any("IUPAC" in t for t in ann_texts)

    _assert_all_backends(
        fig,
        ("CV (IUPAC Convention)", "CV (US Convention)", "IUPAC", "US"),
    )


def test_cv_arrow_options_cathodic_positive_and_nan_splitting() -> None:
    e, i = _synthetic_cv(e_pa=0.30, e_pc=0.20)
    # Insert a NaN gap mid-sweep and flip sign convention for cathodic_positive=True
    e_nan = np.insert(e, 150, np.nan)
    i_nan = np.insert(-i, 150, np.nan)

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.8), theme="dark")

    # Explicit arrow fractions and cathodic_positive=True under IUPAC & US
    res_no_peaks = axs[0].cyclic_voltammetry(
        "E",
        "I",
        data={"E": e_nan, "I": i_nan},
        convention="iupac",
        cathodic_positive=True,
        arrow_positions=[0.25, 0.50, 0.75],
        annotate_peaks=False,
    )

    res_no_arrows = axs[1].cyclic_voltammetry(
        e,
        -i,
        convention="us",
        cathodic_positive=True,
        arrows=False,
        show_summary_badge=False,
    )

    assert res_no_peaks["arrows_emitted"] >= 6
    assert res_no_peaks["anodic_peak"] is not None
    assert res_no_arrows["arrows_emitted"] == 0

    spec = json.loads(fig.to_json())
    # NaN splitting produces at least 2 Line segments; annotate_peaks=False omits peak scatters
    ax0_lines = [s for s in spec["axes"][0]["series"] if "Line" in s]
    ax0_scatters = [s for s in spec["axes"][0]["series"] if "Scatter" in s]
    assert len(ax0_lines) >= 2
    assert ax0_scatters == []
    assert spec["axes"][0]["annotations"] == []
    assert spec["axes"][0]["config"]["invert_y"] is False
    assert spec["axes"][1]["config"]["invert_x"] is True
    assert spec["axes"][1]["config"]["invert_y"] is False
    # IUPAC + cathodic_positive=True negates plotted current so anodic peak is positive upward
    ax0_y_max = max(max(s["Line"]["y"]) for s in ax0_lines)
    assert ax0_y_max > 2.0

    _assert_all_backends(fig)


# ============================================================================
# 2. EIS Nyquist: Equal Aspect, Decade Frequency Labels, Randles Fit
# ============================================================================


def test_nyquist_equal_aspect_decade_labels_and_randles_fit() -> None:
    freqs, zr, zi = _synthetic_randles(r_s=12.5, r_ct=85.0, c_dl=25e-6)
    z_complex = zr + 1j * zi

    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.4))

    # Panel 0: complex impedance input + decade labels + Randles fit
    res0 = axs[0].nyquist(
        z_complex,
        freqs=freqs,
        label_decades=True,
        fit_randles=True,
        label="RC data",
        legend="ul",
    )
    axs[0].format(title="Nyquist with Randles Fit")

    # Panel 1: separate (z_real, z_imag) + Warburg tail + no decade labels
    w_tail = np.linspace(4.0, 28.0, 8)
    zr_w = np.concatenate([zr, 12.5 + 85.0 + w_tail])
    zi_w = np.concatenate([zi, -w_tail])
    res1 = nyquist(
        axs[1],
        "zr",
        "zi",
        data={"zr": zr_w, "zi": zi_w},
        label_decades=False,
        fit_randles=True,
        show_fit_badge=False,
    )
    axs[1].format(title="Nyquist with Warburg Tail")

    # Exact Randles parameter recovery
    fit0 = res0["randles_fit"]
    assert fit0 is not None
    assert fit0["r_s"] == pytest.approx(12.5, abs=1e-5)
    assert fit0["r_ct"] == pytest.approx(85.0, abs=1e-5)
    assert fit0["c_dl"] == pytest.approx(25e-6, rel=1e-5)
    assert fit0["r_squared"] == pytest.approx(1.0, abs=1e-9)

    fit1 = res1["randles_fit"]
    assert fit1 is not None
    assert fit1["r_s"] == pytest.approx(12.5, abs=1e-2)
    assert fit1["r_ct"] == pytest.approx(85.0, abs=1e-2)

    # Decade-spaced frequency callout labels
    callouts = res0["frequency_callouts"]
    assert len(callouts) >= 4
    callout_labels = {c["label"] for c in callouts}
    assert {"100 kHz", "1 kHz", "10 Hz", "0.1 Hz"}.issubset(callout_labels)
    assert res1["frequency_callouts"] == []

    spec = json.loads(fig.to_json())
    for ax_spec in spec["axes"]:
        assert ax_spec["config"]["aspect"] == pytest.approx(1.0)
        assert ax_spec["config"]["xlabel"] == "Real impedance ($Z'$, $\\Omega$)"
    # Panel 0 owns the shared y-axis label in a 1x2 subplot grid
    assert (
        spec["axes"][0]["config"]["ylabel"]
        == "Negative imaginary impedance ($-Z''$, $\\Omega$)"
    )

    ax0_ann = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert "100 kHz" in ax0_ann
    assert "1 kHz" in ax0_ann
    assert "0.1 Hz" in ax0_ann
    assert any("R_{\\mathrm{ct}}" in t for t in ax0_ann)
    assert spec["axes"][1]["annotations"] == []

    _assert_all_backends(
        fig,
        ("Nyquist with Randles Fit", "100 kHz", "1 kHz", "0.1 Hz"),
    )


def test_nyquist_nan_splitting_and_negate_imag_false() -> None:
    freqs, zr, zi = _synthetic_randles(n=31)
    zr_nan = np.insert(zr, 15, np.nan)
    zi_nan = np.insert(-zi, 15, np.nan)  # pre-negated -Z''
    freqs_nan = np.insert(freqs, 15, np.nan)

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    res = ax.nyquist(
        zr_nan,
        zi_nan,
        freqs=freqs_nan,
        negate_imag=False,
        max_frequency_labels=4,
    )

    assert len(res["frequency_callouts"]) <= 4
    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["aspect"] == pytest.approx(1.0)
    lines = [s for s in ax_spec["series"] if "Line" in s]
    assert len(lines) == 2
    assert all(y >= -1e-12 for ln in lines for y in ln["Line"]["y"])

    _assert_all_backends(fig)


# ============================================================================
# 3. EIS Bode: Log-Log Magnitude & Semi-Log Phase Panels
# ============================================================================


def test_bode_dual_panel_exact_values_overlay_and_backends() -> None:
    freqs1, zr1, zi1 = _synthetic_randles(r_s=10.0, r_ct=100.0, c_dl=20e-6, n=41)
    z1 = zr1 + 1j * zi1

    res = bode(
        freqs1,
        z1,
        color="#1f6fa8",
        label="Fresh cell",
        show_45deg_line=True,
        title="EIS Bode Diagram",
        legend="ll",
    )

    # Unpacking and mapping interface
    fig, (ax_mag, ax_phase) = res
    assert fig is res.fig
    assert ax_mag is res.ax_mag
    assert ax_phase is res.ax_phase
    assert res["min_magnitude"] == pytest.approx(float(np.min(np.abs(z1))), rel=1e-12)
    assert res["max_magnitude"] == pytest.approx(float(np.max(np.abs(z1))), rel=1e-12)

    expected_mag = np.abs(z1)
    expected_phase = -np.degrees(np.angle(z1))
    assert np.allclose(res.magnitudes, expected_mag, rtol=1e-12)
    assert np.allclose(res.phase_deg, expected_phase, atol=1e-12)
    assert res.peak_phase_deg == pytest.approx(
        float(expected_phase[np.argmax(np.abs(expected_phase))]), abs=1e-12
    )

    # Overlay second curve onto existing Bode figure
    freqs2, zr2, zi2 = _synthetic_randles(r_s=15.0, r_ct=220.0, c_dl=20e-6, n=41)
    res2 = plt.bode(
        freqs2,
        zr2,
        z_imag=zi2,
        fig=fig,
        color="#d95f2b",
        linestyle="--",
        label="Aged cell",
        legend="ll",
    )
    assert res2.fig is fig
    assert res2.ax_mag is ax_mag
    assert res2.ax_phase is ax_phase

    spec = json.loads(fig.to_json())
    assert len(spec["axes"]) == 2
    mag_spec, phase_spec = spec["axes"]

    assert mag_spec["config"]["xscale"] == {"Log": {"base": 10.0}}
    assert mag_spec["config"]["yscale"] == {"Log": {"base": 10.0}}
    assert phase_spec["config"]["xscale"] == {"Log": {"base": 10.0}}
    assert phase_spec["config"]["yscale"] == "Linear"

    assert len(mag_spec["series"]) == 2
    assert len(phase_spec["series"]) == 2
    assert any(
        "HLine" in p and p["HLine"]["y"] == pytest.approx(45.0)
        for p in phase_spec["patches"]
    )
    # Top panel suppresses shared x-axis label; bottom panel displays frequency xlabel
    assert phase_spec["config"]["xlabel"] == "Frequency ($f$, Hz)"
    assert mag_spec["config"]["ylabel"] == "Impedance magnitude ($|Z|$, $\\Omega$)"
    assert phase_spec["config"]["ylabel"] == "Phase angle ($-\\phi$, deg)"

    _assert_all_backends(fig, ("EIS Bode Diagram", "Fresh cell", "Aged cell"))


def test_bode_custom_axes_negate_phase_false_and_nan_filtering() -> None:
    freqs = np.array([0.0, -5.0, 1.0, 10.0, np.nan, 100.0, 1000.0])
    zr = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    zi = np.array([-100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0])

    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(5.6, 5.0))
    res = bode(
        "f",
        np.column_stack([zr, zi]),
        data={"f": freqs},
        axes=(axs[0], axs[1]),
        negate_phase=False,
        show_45deg_line=True,
    )

    assert res.frequencies == [1.0, 10.0, 100.0, 1000.0]
    assert np.allclose(res.magnitudes, 100.0 * math.sqrt(2.0), rtol=1e-12)
    assert np.allclose(res.phase_deg, -45.0, atol=1e-12)

    spec = json.loads(fig.to_json())
    assert spec["axes"][1]["config"]["ylabel"] == "Phase angle ($\\phi$, deg)"
    assert any(
        "HLine" in p and p["HLine"]["y"] == pytest.approx(-45.0)
        for p in spec["axes"][1]["patches"]
    )

    _assert_all_backends(fig)


# ============================================================================
# 4. Arrhenius & Eyring Kinetics: Ea Accuracy, Top Celsius Axis, CI Band
# ============================================================================


@pytest.mark.parametrize("mode", ["arrhenius_ln", "arrhenius_log10"])
def test_arrhenius_exact_ea_and_pre_exponential_accuracy(mode: str) -> None:
    true_ea_kj_mol = 64.75
    true_a = 3.25e11
    temps_k = np.array([280.0, 298.15, 315.0, 333.15, 353.15, 373.15])
    rates = true_a * np.exp(-(true_ea_kj_mol * 1000.0) / (GAS_CONSTANT_R * temps_k))

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    res = ax.arrhenius(
        temps_k,
        rates,
        mode=mode,
        data_label="Observed $k$",
        fit_label="Arrhenius OLS",
        legend="ll",
    )
    ax.format(title=f"Arrhenius Plot ({mode})")

    assert res["n_points"] == temps_k.size
    assert res["ea_kj_mol"] == pytest.approx(true_ea_kj_mol, abs=1e-6)
    assert res["pre_exponential"] == pytest.approx(true_a, rel=1e-6)
    assert res["r_squared"] == pytest.approx(1.0, abs=1e-12)
    assert res["delta_h_kj_mol"] is None
    assert res["delta_s_j_mol_k"] is None

    # Top Celsius secondary axis: strictly ascending x = 1000 / (T_C + 273.15)
    top_ticks = res["top_celsius_ticks"]
    assert len(top_ticks) >= 2
    for tick in top_ticks:
        assert tick["x_position"] == pytest.approx(
            1000.0 / (tick["temp_c"] + KELVIN_OFFSET), abs=1e-12
        )
    for t0, t1 in zip(top_ticks, top_ticks[1:]):
        assert t0["x_position"] < t1["x_position"]
        assert t0["temp_c"] > t1["temp_c"]

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert [next(iter(s.keys())) for s in ax_spec["series"]] == [
        "FillBetween",
        "Line",
        "Scatter",
    ]
    assert len(ax_spec["config"]["secondary_axes"]) == 1
    sec = ax_spec["config"]["secondary_axes"][0]
    assert sec["side"] == "Top"
    assert sec["label"] == "Temperature ($T$, $^{\\circ}$C)"
    assert ax_spec["config"]["xlabel"] == "Inverse temperature ($1000/T$, K$^{-1}$)"
    assert any("E_{\\mathrm{a}}" in a["text"] for a in ax_spec["annotations"])

    _assert_all_backends(fig, (f"Arrhenius Plot ({mode})", "64.75"))


def test_arrhenius_noisy_ols_eyring_and_options() -> None:
    temps_k = np.array([285.0, 295.0, 305.0, 315.0, 325.0, 335.0, 345.0])
    # Slightly perturbed observations to exercise SE, CI band, and R^2 < 1
    true_ea = 50.0
    rng = np.random.default_rng(42)
    log_noise = rng.normal(0.0, 0.03, size=temps_k.size)
    rates_noisy = 1.0e9 * np.exp(
        -(true_ea * 1000.0) / (GAS_CONSTANT_R * temps_k) + log_noise
    )

    # Independent OLS check in Python
    x_inv = 1000.0 / temps_k
    y_ln = np.log(rates_noisy)
    slope_ref, intercept_ref = np.polyfit(x_inv, y_ln, 1)
    ea_ref = -slope_ref * GAS_CONSTANT_R

    # Eyring data with exact dH‡ and dS‡
    true_dh = 52.4
    true_ds = -48.5
    rates_eyring = (BOLTZMANN_KB * temps_k / PLANCK_H) * np.exp(
        -(true_dh * 1000.0) / (GAS_CONSTANT_R * temps_k) + true_ds / GAS_CONSTANT_R
    )

    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4))

    res_noisy = axs[0].arrhenius(
        "T",
        "k",
        data={
            "T": np.append(temps_k, [np.nan, -10.0]),
            "k": np.append(rates_noisy, [1.0, 1.0]),
        },
        top_celsius_ticks=[20.0, 40.0, 60.0],
        confidence_level=0.95,
    )
    axs[0].format(title="Noisy Arrhenius OLS")

    res_eyring = arrhenius(
        axs[1],
        temps_k,
        rates_eyring,
        mode="eyring",
        top_celsius=False,
        show_ea=False,
        show_confidence_band=False,
    )
    axs[1].format(title="Eyring Transition State")

    assert res_noisy["n_points"] == temps_k.size
    assert res_noisy["ea_kj_mol"] == pytest.approx(ea_ref, abs=1e-10)
    assert res_noisy["pre_exponential"] == pytest.approx(
        math.exp(intercept_ref), rel=1e-10
    )
    assert res_noisy["ea_se_kj_mol"] is not None and res_noisy["ea_se_kj_mol"] > 0.0
    assert 0.9 < res_noisy["r_squared"] < 1.0
    assert [t["temp_c"] for t in res_noisy["top_celsius_ticks"]] == [60.0, 40.0, 20.0]

    assert res_eyring["delta_h_kj_mol"] == pytest.approx(true_dh, abs=1e-6)
    assert res_eyring["delta_s_j_mol_k"] == pytest.approx(true_ds, abs=1e-6)
    assert res_eyring["ea_kj_mol"] == pytest.approx(true_dh, abs=1e-6)

    spec = json.loads(fig.to_json())
    assert spec["axes"][1]["config"]["secondary_axes"] == []
    assert spec["axes"][1]["annotations"] == []
    assert [next(iter(s.keys())) for s in spec["axes"][1]["series"]] == [
        "Line",
        "Scatter",
    ]

    _assert_all_backends(fig, ("Noisy Arrhenius OLS", "Eyring Transition State"))


# ============================================================================
# 5. Input Validation & Edge Cases
# ============================================================================


def test_electrochem_input_validation_errors() -> None:
    _fig, ax = plt.subplots()

    # Cyclic voltammetry validation
    with pytest.raises(ValueError):
        ax.cyclic_voltammetry([0.0, 1.0], [0.0])
    with pytest.raises(ValueError):
        ax.cyclic_voltammetry([0.0, 1.0], [0.0, 1.0], convention="invalid")
    with pytest.raises(ValueError):
        ax.cyclic_voltammetry([0.0, 1.0], [0.0, 1.0], linewidth=0.0)

    # Nyquist validation
    with pytest.raises(ValueError):
        ax.nyquist([10.0, 20.0])  # real-only without z_imag
    with pytest.raises(ValueError):
        ax.nyquist([10.0, 20.0], [1.0])
    with pytest.raises(ValueError):
        ax.nyquist([10.0, 20.0], [-1.0, -2.0], freqs=[100.0])

    # Bode validation
    with pytest.raises(ValueError):
        bode([10.0, 100.0], [10.0 + 0j])
    with pytest.raises(ValueError):
        bode([10.0, 100.0], [10.0 + 0j, 20.0 + 0j], axes=[ax])

    # Arrhenius validation
    with pytest.raises(ValueError):
        ax.arrhenius([300.0, 310.0], [1.0])
    with pytest.raises(ValueError):
        ax.arrhenius([300.0], [1.0])  # fewer than 2 valid points
    with pytest.raises(ValueError):
        ax.arrhenius([300.0, 300.0], [1.0, 2.0])  # zero temperature variance
    with pytest.raises(ValueError):
        ax.arrhenius([300.0, 310.0], [1.0, 2.0], mode="bad_mode")
    with pytest.raises(ValueError):
        ax.arrhenius([300.0, 310.0], [1.0, 2.0], confidence_level=1.2)
