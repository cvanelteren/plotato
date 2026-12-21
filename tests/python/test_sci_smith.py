"""Tests for RF/microwave Smith chart grid, admittance overlay, VSWR circles, and trajectories."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.sci_proj import (
    DEFAULT_REACTANCE_ARCS,
    DEFAULT_RESISTANCE_CIRCLES,
    gamma_to_z,
    smith_grid,
    smith_impedance,
    vswr_from_gamma,
    y_to_gamma,
    z_to_gamma,
)


def _assert_valid_svg(svg: str, *, expected_tokens: tuple[str, ...] = ()) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 500
    for token in expected_tokens:
        assert token in svg


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def test_smith_math_transforms_roundtrip_duality_and_edge_cases() -> None:
    """Mobius transforms z_to_gamma, gamma_to_z, y_to_gamma, and vswr_from_gamma agree."""
    landmarks = np.array(
        [50.0 + 0j, 0.0 + 0j, 0.0 + 50.0j, 0.0 - 50.0j], dtype=np.complex128
    )
    gammas = z_to_gamma(landmarks, z0=50.0)
    expected = np.array(
        [0.0 + 0j, -1.0 + 0j, 0.0 + 1.0j, 0.0 - 1.0j], dtype=np.complex128
    )
    np.testing.assert_allclose(gammas.real, expected.real, atol=1e-14)
    np.testing.assert_allclose(gammas.imag, expected.imag, atol=1e-14)

    # Roundtrip z -> Gamma -> z across passive and reactive impedances
    z_sweep = np.array(
        [10.0 - 40.0j, 25.0 + 15.0j, 50.0 + 0.0j, 75.0 - 30.0j, 200.0 + 150.0j],
        dtype=np.complex128,
    )
    g_sweep = z_to_gamma(z_sweep, z0=50.0)
    z_back = gamma_to_z(g_sweep, z0=50.0)
    np.testing.assert_allclose(z_back.real, z_sweep.real, atol=1e-11)
    np.testing.assert_allclose(z_back.imag, z_sweep.imag, atol=1e-11)
    assert np.all(np.abs(g_sweep) <= 1.0 + 1e-12)

    # Admittance duality: y = 1 / z with y0 = 1 / z0 produces the same Gamma
    g_from_y = y_to_gamma(1.0 / z_sweep, y0=1.0 / 50.0)
    np.testing.assert_allclose(g_from_y.real, g_sweep.real, atol=1e-12)
    np.testing.assert_allclose(g_from_y.imag, g_sweep.imag, atol=1e-12)

    # VSWR values and singularities
    vswr = vswr_from_gamma(
        np.array([0.0 + 0j, 1.0 / 3.0 + 0j, 0.0 + 0.5j, 1.0 + 0j, np.nan])
    )
    assert vswr[0] == pytest.approx(1.0, abs=1e-14)
    assert vswr[1] == pytest.approx(2.0, abs=1e-12)
    assert vswr[2] == pytest.approx(3.0, abs=1e-12)
    assert math.isinf(float(vswr[3]))
    assert math.isnan(float(vswr[4]))

    # Poles, infinities, and large magnitudes are handled without overflow or exceptions
    g_edge = z_to_gamma(
        np.array([-50.0 + 0j, complex(np.inf, 0.0), 1e150 + 1e150j, np.nan]),
        z0=50.0,
    )
    assert np.isnan(g_edge[0].real) and np.isnan(g_edge[0].imag)
    assert g_edge[1] == pytest.approx(1.0 + 0.0j, abs=1e-14)
    assert g_edge[2] == pytest.approx(1.0 + 0.0j, abs=1e-12)
    assert np.isnan(g_edge[3].real) and np.isnan(g_edge[3].imag)

    z_open = gamma_to_z(np.array([1.0 + 0j, complex(np.nan, 0.0)]), z0=50.0)
    assert np.all(np.isnan(z_open.real)) and np.all(np.isnan(z_open.imag))

    with pytest.raises(ValueError):
        z_to_gamma(50.0, z0=0.0)
    with pytest.raises(ValueError):
        gamma_to_z(0.0, z0=-50.0)


def test_smith_grid_geometry_labels_and_hidden_cartesian_chrome() -> None:
    """Default and custom Smith grids emit equal-aspect unit-disk geometry and labels."""
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.5))

    ret = axs[0].smith()
    assert ret is axs[0]

    # Second panel omits labels and uses custom resistance/reactance subsets
    smith_grid(
        axs[1],
        resistance_circles=[0.5, 1.0, 2.0],
        reactance_arcs=[-1.0, 1.0],
        show_labels=False,
        border_color="#111827",
        grid_color="#64748b",
        curve_samples=72,
    )

    spec = json.loads(fig.to_json())
    ax0, ax1 = spec["axes"]

    # Equal aspect, hidden Cartesian spines, cleared ticks, and unit-circle bounds
    assert ax0["config"]["aspect"] == pytest.approx(1.0)
    assert ax0["config"]["xlim"] == pytest.approx([-1.24, 1.24])
    assert ax0["config"]["ylim"] == pytest.approx([-1.24, 1.24])
    assert ax0["config"]["grid_x"] is False
    assert ax0["config"]["grid_y"] is False
    assert ax0["config"]["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }
    assert ax0["config"]["xticks"] == []
    assert ax0["config"]["yticks"] == []

    # 1 real axis + 5 default R circles + 10 default X arcs + 1 outer border = 17
    expected_default_lines = (
        1 + len(DEFAULT_RESISTANCE_CIRCLES) + len(DEFAULT_REACTANCE_ARCS) + 1
    )
    assert len(ax0["series"]) == expected_default_lines

    for series in ax0["series"]:
        line = series["Line"]
        rads = np.hypot(line["x"], line["y"])
        assert np.all(rads <= 1.0 + 1e-9)

    texts = {ann["text"] for ann in ax0["annotations"]}
    for expected in (
        "0",
        "∞",
        "0.2",
        "0.5",
        "1",
        "2",
        "5",
        "+j0.2",
        "-j0.2",
        "+j1",
        "-j1",
        "+j5",
        "-j5",
    ):
        assert expected in texts

    # Custom grid without labels tightens limits and emits zero annotations
    assert ax1["config"]["xlim"] == pytest.approx([-1.08, 1.08])
    assert ax1["config"]["ylim"] == pytest.approx([-1.08, 1.08])
    assert ax1["annotations"] == []
    # 1 real axis + 3 R circles + 2 X arcs + 1 outer border = 7
    assert len(ax1["series"]) == 7


def test_smith_admittance_overlay_and_vswr_circles() -> None:
    """Admittance overlay rotates impedance grid by 180 deg and VSWR circles match radii."""
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.7))

    axs[0].smith(
        admittance=True,
        vswr=[1.5, 2.0, 3.0, 0.8, 1.0, float("nan"), float("inf")],
        admittance_color="#2563eb",
        admittance_linestyle=":",
        admittance_alpha=0.45,
        vswr_color="#d97706",
        vswr_linestyle="--",
    )
    axs[0].format(title="Dual Admittance and VSWR Circles")

    # Alias kwargs and suppressed VSWR labels
    axs[1].smith(
        admittance_grid=True,
        vswr_circles=2.5,
        show_vswr_labels=False,
    )
    axs[1].format(title="VSWR 2.5 (Unlabeled)")

    spec = json.loads(fig.to_json())
    ax0, ax1 = spec["axes"]

    lines0 = [s["Line"] for s in ax0["series"] if "Line" in s]
    adm_lines = [ln for ln in lines0 if ln["zorder"] == 1]
    imp_lines = [ln for ln in lines0 if ln["zorder"] == 2]
    vswr_lines = [ln for ln in lines0 if ln["zorder"] == 3]
    border_lines = [ln for ln in lines0 if ln["zorder"] == 5]

    # 5 conductance circles + 10 susceptance arcs = 15 admittance lines
    assert len(adm_lines) == 15
    assert all(ln["linestyle"] == "Dotted" for ln in adm_lines)
    # 1 real axis + 5 R circles + 10 X arcs = 16 primary impedance lines
    assert len(imp_lines) == 16
    assert len(border_lines) == 1

    # Admittance circles mirror impedance circles across the origin: (-cx, -cy)
    r1_imp = imp_lines[1 + 2]  # r = 1.0 circle is centered at (0.5, 0)
    g1_adm = adm_lines[2]  # g = 1.0 circle is centered at (-0.5, 0)
    assert np.mean(r1_imp["x"][:-1]) == pytest.approx(0.5, abs=1e-6)
    assert np.mean(g1_adm["x"][:-1]) == pytest.approx(-0.5, abs=1e-6)

    # Only valid VSWR > 1.0 values (1.5, 2.0, 3.0) emit circles and labels
    assert len(vswr_lines) == 3
    for s_val, v_line in zip((1.5, 2.0, 3.0), vswr_lines):
        expected_rho = (s_val - 1.0) / (s_val + 1.0)
        radii = np.hypot(v_line["x"], v_line["y"])
        np.testing.assert_allclose(radii, expected_rho, atol=1e-9)
        assert v_line["linestyle"] == "Dashed"

    ann0 = {a["text"] for a in ax0["annotations"]}
    assert {"VSWR 1.5", "VSWR 2", "VSWR 3"} <= ann0

    # show_vswr_labels=False keeps the circle but suppresses its text annotation
    vswr_lines1 = [
        s["Line"] for s in ax1["series"] if "Line" in s and s["Line"]["zorder"] == 3
    ]
    assert len(vswr_lines1) == 1
    ann1 = {a["text"] for a in ax1["annotations"]}
    assert not any(t.startswith("VSWR") for t in ann1)


def test_smith_impedance_trajectories_inputs_markers_and_nan_splitting() -> None:
    """Impedance sweeps accept complex/tabular inputs, frequency callouts, and NaN gaps."""
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.8))

    # Panel 1: Complex array with aligned frequency vector (auto SI callouts + legend)
    freqs_hz = np.linspace(0.5e9, 4.5e9, 9)
    z_rlc = (32.0 + 6.0 * np.linspace(0.0, 4.0, 9)) + 1j * np.linspace(-45.0, 55.0, 9)
    axs[0].smith(admittance=True, vswr=[2.0])
    gammas = axs[0].smith_impedance(
        z_rlc,
        z0=50.0,
        freqs=freqs_hz,
        max_freq_markers=2,
        color="#0f766e",
        lw=2.0,
        label="Antenna S11",
    )
    assert isinstance(gammas, np.ndarray)
    assert gammas.dtype == np.complex128
    assert gammas.shape == (9,)
    np.testing.assert_allclose(gammas, z_to_gamma(z_rlc, z0=50.0), atol=1e-12)

    # Second trace using a (z_real, z_imag) tuple with a NaN gap and explicit markers
    zr_gap = [20.0, 35.0, float("nan"), 60.0, 90.0]
    zi_gap = [-30.0, -10.0, 0.0, 20.0, 40.0]
    g_gap = axs[0].smith_impedance(
        (zr_gap, zi_gap),
        z0=50.0,
        freqs=[(1, "1.2 GHz"), (3, "3.6 GHz"), (99, "ignored")],
        ls="-.",
        color="#be123c",
        label="Matching Network",
        start_label="Start",
        end_label="End",
    )
    assert np.isnan(g_gap[2].real) and np.isnan(g_gap[2].imag)
    axs[0].legend(loc="ul")
    axs[0].format(title="Complex Impedance Trajectories ($Z_0 = 50\\ \\Omega$)")

    # Panel 2: Pandas DataFrame input with column-based frequency labels and custom unit
    df = pd.DataFrame(
        {
            "r": [15.0, 30.0, 50.0, 75.0, 110.0],
            "x": [-50.0, -18.0, 0.0, 22.0, 60.0],
            "freq": [1.0, 1.8, 2.4, 3.0, 3.8],
        }
    )
    smith_grid(axs[1], vswr=[1.5, 3.0])
    g_df = smith_impedance(
        axs[1],
        df,
        z0=50.0,
        freqs="freq",
        freq_unit="GHz",
        freq_markers=[2],
        label="Measured Sweep",
    )
    assert g_df.shape == (5,)
    assert g_df[2] == pytest.approx(0.0 + 0.0j, abs=1e-14)
    axs[1].legend(loc="ll")
    axs[1].format(title="Measured Reflection Sweep ($\\Gamma$)")

    spec = json.loads(fig.to_json())
    ax0_series = spec["axes"][0]["series"]

    # NaN-split second trace emits 2 Line segments at default zorder 12 with deduplicated label
    dashdot_lines = [
        s["Line"]
        for s in ax0_series
        if "Line" in s
        and s["Line"]["linestyle"] == "DashDot"
        and s["Line"]["zorder"] == 12
    ]
    assert len(dashdot_lines) == 2
    assert [ln["label"] for ln in dashdot_lines] == ["Matching Network", None]

    # Frequency annotations and endpoint labels appear without out-of-bounds marker
    ax0_texts = {a["text"] for a in spec["axes"][0]["annotations"]}
    assert {"500 MHz", "4.5 GHz", "1.2 GHz", "3.6 GHz", "Start", "End"} <= ax0_texts
    assert "ignored" not in ax0_texts

    ax1_texts = {a["text"] for a in spec["axes"][1]["annotations"]}
    assert "2.4 GHz" in ax1_texts


def test_smith_input_validation_and_edge_cases() -> None:
    """Empty sweeps succeed cleanly; invalid z0, linewidth, or mismatched lengths fail."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.smith()

    empty_g = ax.smith_impedance([], z0=50.0)
    assert empty_g.size == 0

    # Single-point trace with start/end markers disabled emits a single scatter point
    single_g = ax.smith_impedance(
        np.array([[75.0, 25.0]]),
        z0=50.0,
        show_start_marker=False,
        show_end_marker=False,
    )
    assert single_g.shape == (1,)

    with pytest.raises(ValueError):
        ax.smith_impedance(([50.0, 60.0], [0.0]), z0=50.0)
    with pytest.raises(ValueError):
        ax.smith_impedance([50.0, 60.0], z0=50.0, freqs=[1e9])
    with pytest.raises(ValueError):
        ax.smith_impedance([50.0], z0=0.0)
    with pytest.raises(ValueError):
        ax.smith_impedance([50.0], z0=float("nan"))
    with pytest.raises(ValueError):
        ax.smith_impedance([50.0, 75.0], z0=50.0, linewidth=-1.0)
    with pytest.raises(TypeError):
        smith_grid(object())


@pytest.mark.parametrize("theme", ["ultraplot", "dark"])
def test_smith_renders_across_svg_pdf_and_png(theme: str) -> None:
    """Full Smith chart with admittance, VSWR circles, and trajectory renders in SVG/PDF/PNG."""
    fig, ax = plt.subplots(figsize=(5.4, 5.0), theme=theme)
    ax.smith(admittance=True, vswr=[1.5, 2.0, 3.0])

    freqs = np.linspace(1.0e9, 5.0e9, 41)
    omega = 2.0 * np.pi * freqs
    z_series = 45.0 + 1j * (omega * 2.2e-9 - 1.0 / (omega * 1.4e-12))
    ax.smith_impedance(
        z_series,
        z0=50.0,
        freqs=freqs,
        max_freq_markers=3,
        lw=2.0,
        label="Series RLC",
    )
    ax.legend(loc="ul")
    ax.format(title=f"Smith Chart ({theme})")

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png_default = fig.to_png(dpi=96.0)
    png_cpu = fig.to_png(dpi=96.0, backend="cpu")

    _assert_valid_svg(
        svg,
        expected_tokens=(
            f"Smith Chart ({theme})",
            "Series RLC",
            "VSWR 1.5",
            "VSWR 2",
            "VSWR 3",
            "1 GHz",
            "5 GHz",
        ),
    )
    _assert_valid_pdf(pdf)
    _assert_valid_png(png_default)
    _assert_valid_png(png_cpu)
