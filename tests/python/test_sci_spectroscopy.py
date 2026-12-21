"""Tests for pure-Rust chemical spectroscopy plots (NMR, IR, MS/MS mirror) across SVG/PDF/PNG."""

from __future__ import annotations

import json

import numpy as np
import pytest

import plotato as plt
from plotato.chem import ir_spectrum, ms_mirror, nmr_spectrum, spectrum


def _assert_valid_svg(svg: str) -> None:
    assert isinstance(svg, str)
    assert "<svg" in svg
    assert "</svg>" in svg
    assert len(svg) > 400


def _assert_valid_pdf(pdf_bytes: bytes) -> None:
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def _assert_valid_png(png_bytes: bytes) -> None:
    assert isinstance(png_bytes, (bytes, bytearray))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500


def _lorentzian(
    x: np.ndarray, center: float, height: float, gamma: float
) -> np.ndarray:
    u = (x - center) / gamma
    return height / (1.0 + u * u)


def _synthetic_nmr_ethanol() -> tuple[np.ndarray, np.ndarray]:
    ppm = np.linspace(0.0, 8.0, 801)
    # Triplet ~1.25 ppm (3H, sum=1.50), singlet ~2.60 ppm (1H, sum=0.50), quartet ~3.70 ppm (2H, sum=1.00)
    intensity = (
        _lorentzian(ppm, 1.2325, 0.375, 0.012)
        + _lorentzian(ppm, 1.2500, 0.750, 0.012)
        + _lorentzian(ppm, 1.2675, 0.375, 0.012)
        + _lorentzian(ppm, 2.6000, 0.500, 0.012)
        + _lorentzian(ppm, 3.67375, 0.125, 0.012)
        + _lorentzian(ppm, 3.69125, 0.375, 0.012)
        + _lorentzian(ppm, 3.70875, 0.375, 0.012)
        + _lorentzian(ppm, 3.72625, 0.125, 0.012)
    )
    return ppm, intensity


def _synthetic_ir_transmittance() -> tuple[np.ndarray, np.ndarray]:
    wn = np.linspace(400.0, 4000.0, 721)
    trans = (
        96.0
        - _lorentzian(wn, 3350.0, 52.0, 85.0)  # O-H stretch
        - _lorentzian(wn, 2940.0, 38.0, 30.0)  # C-H stretch
        - _lorentzian(wn, 1720.0, 72.0, 24.0)  # C=O stretch
        - _lorentzian(wn, 1050.0, 48.0, 32.0)  # C-O fingerprint
    )
    return wn, trans


def test_nmr_spectrum_inverted_ppm_peaks_integrals_and_multiplets_across_backends() -> (
    None
):
    ppm, intensity = _synthetic_nmr_ethanol()

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    res = ax.nmr_spectrum(
        ppm,
        intensity,
        integrals=[
            (1.05, 1.45),
            (2.45, 2.75),
            (3.50, 3.90, "2H"),
        ],
        multiplets=[
            (3.70, [7.0, 7.0, 7.0], 400.0, "q, J = 7.0 Hz"),
            {
                "center_ppm": 1.25,
                "couplings_hz": [7.0, 7.0],
                "spectrometer_mhz": 400.0,
                "label": "t",
            },
        ],
        peak_min_distance_ppm=0.35,
        label="Ethanol 1H NMR",
    )
    ax.legend(loc="ul")
    ax.format(title="1H NMR Spectrum")

    # Analytical outputs: picked peaks & normalized integrals (~1 : 2 : 3)
    assert len(res["peak_indices"]) >= 3
    assert len(res["peak_label_ppm"]) == len(res["peak_indices"])
    peak_ppms = [float(ppm[i]) for i in res["peak_indices"]]
    assert any(abs(p - 1.25) < 0.05 for p in peak_ppms)
    assert any(abs(p - 2.60) < 0.05 for p in peak_ppms)
    assert any(abs(p - 3.70) < 0.05 for p in peak_ppms)

    integrals = res["integrals"]
    assert len(integrals) == 3
    norm_vals = [row[3] for row in integrals]
    assert min(norm_vals) == pytest.approx(1.0, rel=1e-5)
    # Regions ordered by input: 3H (~1.25), 1H (~2.60), 2H (~3.70)
    assert norm_vals[1] == pytest.approx(1.0, rel=1e-3)
    assert norm_vals[2] == pytest.approx(2.0, rel=0.1)
    assert norm_vals[0] == pytest.approx(3.0, rel=0.1)

    # Spec inspection: inverted x-axis, labels, integral curve, multiplet tree
    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["invert_x"] is True
    assert ax._invert_x is True
    assert ax_spec["config"]["xlabel"] == "Chemical shift ($\\delta$, ppm)"
    assert ax_spec["config"]["ylabel"] == "Intensity (arb. units)"

    line_series = [s["Line"] for s in ax_spec["series"] if "Line" in s]
    # Trace + peak leader lines + stepped integral curve + multiplet trees
    assert len(line_series) == 4
    assert any(ln["label"] == "Integral" for ln in line_series)
    assert any("HLine" in p for p in ax_spec["patches"])

    ann_texts = [a["text"] for a in ax_spec["annotations"]]
    assert "2H" in ann_texts
    assert "q, J = 7.0 Hz" in ann_texts
    assert "t" in ann_texts

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")
    _assert_valid_svg(svg)
    _assert_valid_pdf(pdf)
    _assert_valid_png(png)
    assert "Ethanol 1H NMR" in svg
    assert "2H" in svg


def test_nmr_spectrum_descending_ppm_reference_area_and_peak_controls() -> None:
    ppm_asc, int_asc = _synthetic_nmr_ethanol()
    ppm_desc = ppm_asc[::-1].copy()
    int_desc = int_asc[::-1].copy()

    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6))
    # Descending input + data mapping + explicit reference area
    res_desc = nmr_spectrum(
        axs[0],
        "shift",
        "sig",
        data={"shift": ppm_desc, "sig": int_desc},
        peaks=3,
        peak_min_distance_ppm=0.35,
        integrals=[{"lo": 1.05, "hi": 1.45}, {"lo_ppm": 2.45, "hi_ppm": 2.75}],
        integral_reference_area=1.0,
    )
    assert len(res_desc["peak_indices"]) == 3
    assert len(res_desc["integrals"]) == 2
    # With integral_reference_area=1.0, normalized value equals raw area
    for _lo, _hi, raw_area, norm_val in res_desc["integrals"]:
        assert norm_val == pytest.approx(raw_area, rel=1e-9)

    # Peaks disabled and non-inverted x
    res_no_peaks = nmr_spectrum(
        axs[1],
        ppm_asc,
        int_asc,
        peaks=False,
        invert_x=False,
        show_baseline=False,
    )
    assert res_no_peaks["peak_indices"] == []
    assert res_no_peaks["peak_label_ppm"] == []
    assert axs[1]._invert_x is False

    spec = json.loads(fig.to_json())
    assert spec["axes"][1]["config"]["invert_x"] is False
    assert len(spec["axes"][1]["series"]) == 1
    assert spec["axes"][1]["patches"] == []


def test_ir_spectrum_transmittance_and_split_scale_across_backends() -> None:
    wn, trans = _synthetic_ir_transmittance()

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    res = ax.ir_spectrum(
        wn,
        trans,
        mode="transmittance",
        split_scale=True,
        peak_min_distance_cm1=200.0,
        label="FTIR (%T)",
    )
    ax.format(title="IR Spectrum (Transmittance, Split Scale)")

    assert len(res["peak_indices"]) == 4
    picked_wn = sorted(float(wn[i]) for i in res["peak_indices"])
    for expected in (1050.0, 1720.0, 2940.0, 3350.0):
        assert any(abs(val - expected) <= 15.0 for val in picked_wn)
    assert len(res["peak_label_cm1"]) == 4

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["invert_x"] is True
    assert ax._invert_x is True
    assert ax_spec["config"]["xlabel"] == "Wavenumber ($\\tilde{\\nu}$, cm$^{-1}$)"
    assert ax_spec["config"]["ylabel"] == "Transmittance ($T$, %)"
    assert ax_spec["config"]["xscale"] == {
        "Cutoff": {
            "thresholds": [2000.0],
            "scales": [1.0, 0.5],
        }
    }

    # 4 default functional group VSpans + 1 split-scale VLine at 2000 cm^-1
    vspans = [p["VSpan"] for p in ax_spec["patches"] if "VSpan" in p]
    vlines = [p["VLine"] for p in ax_spec["patches"] if "VLine" in p]
    assert len(vspans) == 4
    assert any(vl["x"] == pytest.approx(2000.0) for vl in vlines)

    ann_texts = [a["text"] for a in ax_spec["annotations"]]
    assert "O-H / N-H" in ann_texts
    assert "C=O" in ann_texts
    assert "Fingerprint" in ann_texts

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")
    _assert_valid_svg(svg)
    _assert_valid_pdf(pdf)
    _assert_valid_png(png)
    assert "1720" in svg
    assert "C=O" in svg


def test_ir_spectrum_absorbance_custom_split_scale_and_regions() -> None:
    wn, trans = _synthetic_ir_transmittance()
    absorbance = np.log10(100.0 / np.clip(trans, 1.0, 100.0))

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), share=False)
    res_abs = ir_spectrum(
        axs[0],
        wn,
        absorbance,
        mode="absorbance",
        split_scale=(1800.0, 0.35),
        functional_groups=[
            (1650.0, 1780.0, "Carbonyl", "#e67e22"),
            {"lo_cm1": 3150.0, "hi_cm1": 3600.0, "label": "Hydroxyl"},
        ],
        peaks=3,
        peak_min_distance_cm1=200.0,
    )
    assert len(res_abs["peak_indices"]) == 3

    # Second panel: split_scale disabled, regions disabled
    res_plain = ir_spectrum(
        axs[1],
        wn,
        trans,
        mode="%T",
        split_scale=False,
        regions=False,
        peaks=False,
    )
    assert res_plain["peak_indices"] == []

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    ax1 = spec["axes"][1]
    assert ax0["config"]["ylabel"] == "Absorbance ($A$)"
    assert ax0["config"]["xscale"] == {
        "Cutoff": {
            "thresholds": [1800.0],
            "scales": [1.0, 0.35],
        }
    }
    assert len([p for p in ax0["patches"] if "VSpan" in p]) == 2
    assert any(
        "VLine" in p and p["VLine"]["x"] == pytest.approx(1800.0)
        for p in ax0["patches"]
    )

    assert ax1["config"]["ylabel"] == "Transmittance ($T$, %)"
    assert ax1["config"]["xscale"] == "Linear"
    assert ax1["patches"] == []

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def test_ms_mirror_cosine_score_fragments_and_neutral_losses_across_backends() -> None:
    q_mz = np.array([77.04, 105.03, 122.04, 140.05, 180.06])
    q_int = np.array([35.0, 100.0, 48.0, 15.0, 65.0])
    r_mz = np.array([77.04, 105.035, 122.04, 162.05, 180.06])
    r_int = np.array([38.0, 95.0, 50.0, 20.0, 62.0])

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    res = ax.ms_mirror(
        q_mz,
        q_int,
        r_mz,
        r_int,
        tolerance=0.02,
        losses=[
            (180.06, 122.04, "-C2H2O2 (58.02 Da)"),
            {"from_mz": 180.06, "to_mz": 162.05, "label": "-H2O", "on_query": False},
        ],
        query_label="Sample MS2",
        ref_label="Library MS2",
    )
    ax.legend(loc="ul")
    ax.format(title="MS/MS Mirror Comparison")

    assert res["n_query_peaks"] == 5
    assert res["n_ref_peaks"] == 5
    assert len(res["matched_peaks"]) == 4
    assert 0.94 < res["cosine_similarity"] < 1.0

    matched_q_mz = [m["query_mz"] for m in res["matched_peaks"]]
    assert matched_q_mz == pytest.approx([77.04, 105.03, 122.04, 180.06])
    # 105.03 vs 105.035 produces signed error -0.005
    err_105 = [
        m["mz_error"]
        for m in res["matched_peaks"]
        if abs(m["query_mz"] - 105.03) < 1e-6
    ][0]
    assert err_105 == pytest.approx(-0.005, abs=1e-9)

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["xlabel"] == "Mass-to-charge ratio ($m/z$)"
    assert ax_spec["config"]["ylabel"] == "Relative intensity (%)"
    assert ax_spec["config"]["yticks"] == [-100.0, -50.0, 0.0, 50.0, 100.0]
    assert ax_spec["config"]["yticklabels"] == ["100", "50", "0", "50", "100"]

    # Query sticks > 0 and reference sticks < 0 (JSON encodes NaN as None)
    lines = [s["Line"] for s in ax_spec["series"] if "Line" in s]
    assert any(
        any(y is not None and np.isfinite(y) and y > 50.0 for y in ln["y"])
        for ln in lines
    )
    assert any(
        any(y is not None and np.isfinite(y) and y < -50.0 for y in ln["y"])
        for ln in lines
    )

    # Central y=0 HLine and neutral-loss arrows
    assert any("HLine" in p and p["HLine"]["y"] == 0.0 for p in ax_spec["patches"])
    arrows = [p["Arrow"] for p in ax_spec["patches"] if "Arrow" in p]
    assert len(arrows) == 2

    # Cosine similarity badge and fragment labels
    ann_texts = [a["text"] for a in ax_spec["annotations"]]
    assert any("Cosine =" in t and "(4 matched)" in t for t in ann_texts)
    assert "-C2H2O2 (58.02 Da)" in ann_texts
    assert "-H2O" in ann_texts
    assert "105.03" in ann_texts

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")
    _assert_valid_svg(svg)
    _assert_valid_pdf(pdf)
    _assert_valid_png(png)
    assert "Cosine =" in svg
    assert "Sample MS2" in svg
    assert "Library MS2" in svg


def test_ms_mirror_cosine_exact_identities_and_tolerance() -> None:
    mz = [55.0, 91.05, 119.08, 149.02]
    inten = [25.0, 100.0, 60.0, 40.0]

    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.4))
    # Identical (with intensity scaling) -> cosine == 1.0
    res_same = ms_mirror(axs[0], mz, inten, mz, [v * 4.5 for v in inten])
    assert res_same["cosine_similarity"] == pytest.approx(1.0, abs=1e-12)
    assert len(res_same["matched_peaks"]) == 4

    # Disjoint -> cosine == 0.0
    res_disjoint = ms_mirror(
        axs[1], mz, inten, [70.0, 130.0, 210.0], [40.0, 80.0, 30.0]
    )
    assert res_disjoint["cosine_similarity"] == pytest.approx(0.0, abs=1e-12)
    assert res_disjoint["matched_peaks"] == []

    # Tight vs loose tolerance on shifted fragment at 91.05 -> 91.10 (delta 0.05)
    res_tight = ms_mirror(
        axs[2],
        [91.05, 149.02],
        [100.0, 50.0],
        [91.10, 149.02],
        [100.0, 50.0],
        tolerance=0.02,
        show_cosine=False,
    )
    assert len(res_tight["matched_peaks"]) == 1
    assert res_tight["cosine_similarity"] == pytest.approx(0.2, rel=1e-9)

    spec = json.loads(fig.to_json())
    assert not any("Cosine =" in a["text"] for a in spec["axes"][2]["annotations"])


def test_spectrum_dispatcher_multi_panel_exports() -> None:
    ppm, nmr_y = _synthetic_nmr_ethanol()
    wn, ir_y = _synthetic_ir_transmittance()
    mz_q = [77.04, 105.03, 180.06]
    int_q = [35.0, 100.0, 65.0]
    mz_r = [77.04, 105.03, 162.05, 180.06]
    int_r = [40.0, 95.0, 30.0, 60.0]

    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2))
    r_nmr = axs[0, 0].spectrum(
        ppm, nmr_y, kind="1h", integrals=[(1.05, 1.45), (3.50, 3.90)]
    )
    r_ir = axs[0, 1].spectrum(wn, ir_y, kind="ftir", split_scale=True)
    r_ms2 = axs[1, 0].spectrum(
        mz_q, int_q, kind="ms_mirror", mz_bot=mz_r, int_bot=int_r
    )
    r_ms1 = spectrum(axs[1, 1], mz_q, int_q, kind="ms")

    assert len(r_nmr["integrals"]) == 2
    assert len(r_ir["peak_indices"]) >= 3
    assert len(r_ms2["matched_peaks"]) == 3
    assert r_ms1["n_peaks"] == 3

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))


def test_spectroscopy_edge_cases_and_input_validation() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    # Empty and NaN/Inf inputs never panic and still render cleanly
    res_empty_nmr = ax.nmr_spectrum([], [])
    assert res_empty_nmr == {"peak_indices": [], "peak_label_ppm": [], "integrals": []}

    res_nan_ir = ax.ir_spectrum([np.nan, np.inf], [1.0, -np.inf], split_scale=True)
    assert res_nan_ir == {"peak_indices": [], "peak_label_cm1": []}

    res_empty_ms = ax.ms_mirror([np.nan, 100.0], [10.0, -5.0], [], [])
    assert res_empty_ms["cosine_similarity"] == 0.0
    assert res_empty_ms["n_query_peaks"] == 0
    assert res_empty_ms["n_ref_peaks"] == 0

    _assert_valid_svg(fig.to_svg())
    _assert_valid_pdf(fig.to_pdf())
    _assert_valid_png(fig.to_png(dpi=96.0, backend="cpu"))

    # Validation errors on bad arguments
    _fig2, ax2 = plt.subplots()
    with pytest.raises(ValueError):
        ax2.nmr_spectrum([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        ax2.ir_spectrum([400.0, 500.0], [90.0])
    with pytest.raises(ValueError):
        ax2.ir_spectrum([400.0, 500.0], [90.0, 80.0], mode="invalid")
    with pytest.raises(ValueError):
        ax2.ir_spectrum([400.0, 500.0], [90.0, 80.0], split_scale=-100.0)
    with pytest.raises(ValueError):
        ax2.ms_mirror([100.0, 200.0], [10.0], [100.0], [10.0])
    with pytest.raises(ValueError):
        ax2.ms_mirror([100.0], [10.0], [100.0], [10.0], tolerance=-0.1)
    with pytest.raises(ValueError):
        ax2.spectrum([1.0], [1.0], kind="ms_mirror")
    with pytest.raises(ValueError):
        ax2.spectrum([1.0], [1.0], kind="unknown_spectroscopy_kind")
