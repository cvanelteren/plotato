"""Tests for clinical oncology, structural biology, Circos, Logicle scale, and cytometry gates."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.bio import (
    circos,
    cytometry_gate,
    oncoprint,
    ramachandran,
    swimmer,
    waterfall,
)


def _assert_all_backends(
    fig: plt.Figure,
    expected_svg_substrings: tuple[str, ...] = (),
) -> None:
    """Render ``fig`` across SVG, PDF, and CPU PNG backends and assert valid output."""
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png(dpi=96.0, backend="cpu")

    assert isinstance(svg, str)
    assert "<svg" in svg and "</svg>" in svg
    for snippet in expected_svg_substrings:
        assert snippet in svg

    assert isinstance(pdf, (bytes, bytearray))
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 300

    assert isinstance(png, (bytes, bytearray))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 300


# ============================================================================
# 1. Waterfall Plot (Oncology RECIST)
# ============================================================================


def test_waterfall_recist_classification_sorting_and_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # Patient tumor changes spanning CR, PR, SD, and PD
    changes = [-100.0, -48.0, -30.0, -12.0, 10.0, 20.0, 52.0]
    patient_ids = ["PT-01", "PT-02", "PT-03", "PT-04", "PT-05", "PT-06", "PT-07"]
    res = axs[0].waterfall(
        changes,
        patient_ids=patient_ids,
        xlabel="Patient cohort ($i$)",
        ylabel="Best tumor change ($\\Delta$, %)",
        title="RECIST 1.1 Tumor Response",
        legend="ur",
    )

    assert res["cr_count"] == 1
    assert res["pr_count"] == 2  # -48.0 and -30.0 (<= -30%)
    assert res["sd_count"] == 2  # -12.0 and 10.0
    assert res["pd_count"] == 2  # 20.0 and 52.0 (>= +20%)
    assert res["orr_pct"] == pytest.approx(3.0 / 7.0 * 100.0, rel=1e-6)
    assert res["dcr_pct"] == pytest.approx(5.0 / 7.0 * 100.0, rel=1e-6)
    # Descending sort: largest positive growth on left to deepest shrinkage on right
    assert res["sorted_indices"] == [6, 5, 4, 3, 2, 1, 0]

    # DataFrame + explicit RECIST override + ascending sort + clamp_pct
    df = pd.DataFrame(
        {
            "patient_id": ["A1", "A2", "A3", "A4"],
            "change_pct": [145.0, -15.0, -60.0, -98.0],
            "category": ["PD", "SD", "PR", "CR"],
        }
    )
    res2 = waterfall(
        axs[1],
        df,
        sort_descending=False,
        clamp_pct=(-100.0, 100.0),
        recist_lines=False,
        colors={"CR": "#0f766e", "PR": "#0284c7", "SD": "#64748b", "PD": "#dc2626"},
        xlabel="Patient ($i$)",
        ylabel="Clamped change ($\\Delta$, %)",
        title="Ascending Clamped Waterfall",
    )
    assert res2["sorted_indices"] == [3, 2, 1, 0]
    assert res2["cr_count"] == 1
    assert res2["pr_count"] == 1
    assert res2["sd_count"] == 1
    assert res2["pd_count"] == 1
    assert res2["orr_pct"] == pytest.approx(50.0, rel=1e-6)
    assert res2["dcr_pct"] == pytest.approx(75.0, rel=1e-6)

    spec = json.loads(fig.to_json())
    ax0_ann = [a["text"] for a in spec["axes"][0]["annotations"]]
    assert any("+20" in t or "PD" in t for t in ax0_ann)
    assert any("-30" in t or "PR" in t for t in ax0_ann)

    _assert_all_backends(fig, ("RECIST 1.1 Tumor Response", "PT-01", "PT-07"))


def test_waterfall_mapping_nan_empty_and_validation() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), theme="dark")

    # Mapping with a NaN patient skipped cleanly
    res = axs[0].waterfall(
        {"S1": -55.0, "S2": float("nan"), "S3": 12.0, "S4": 34.0},
        xlabel="Sample ($i$)",
        ylabel="Tumor burden ($\\Delta$, %)",
    )
    assert len(res["sorted_indices"]) == 3
    assert res["pr_count"] == 1
    assert res["sd_count"] == 1
    assert res["pd_count"] == 1

    # Empty input must not panic
    res_empty = axs[1].waterfall([])
    assert res_empty["sorted_indices"] == []
    assert res_empty["orr_pct"] == 0.0

    _assert_all_backends(fig)

    with pytest.raises(ValueError):
        axs[0].waterfall([10.0, -20.0], patient_ids=["OnlyOne"])
    with pytest.raises(ValueError):
        axs[0].waterfall([10.0], clamp_pct=(50.0, 10.0))
    with pytest.raises(ValueError):
        axs[0].waterfall([10.0], categories=["UNKNOWN_RECIST"])


# ============================================================================
# 2. Swimmer Plot (Clinical Treatment Timelines)
# ============================================================================


def test_swimmer_timelines_milestones_ongoing_and_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.4))

    patients = [
        {
            "patient_id": "SUBJ-01",
            "duration": 18.5,
            "cohort": "Arm A",
            "ongoing": True,
            "events": [(3.0, "PR", "Partial resp."), (11.0, "CR", "Complete resp.")],
        },
        {
            "patient_id": "SUBJ-02",
            "duration": 12.0,
            "cohort": "Arm B",
            "ongoing": False,
            "events": [{"time": 4.0, "kind": "PR"}, {"time": 12.0, "kind": "PD"}],
        },
        {
            "patient_id": "SUBJ-03",
            "duration": 24.0,
            "cohort": "Arm A",
            "ongoing": True,
            "events": [(2.5, "SD"), (6.0, "PR"), (16.0, "CR")],
        },
    ]
    res = axs[0].swimmer(
        patients,
        colors={"Arm A": "#2563eb", "Arm B": "#f97316"},
        time_unit="months",
        ylabel="Subject ($i$)",
        title="Clinical Swimmer Lanes",
        legend="lr",
    )

    assert res["ongoing_count"] == 2
    assert res["max_end_time"] == pytest.approx(24.0)
    assert set(res["cohorts"]) == {"Arm A", "Arm B"}
    # Longest duration sorted to top (last lane index = longest)
    assert res["sorted_indices"][-1] == 2

    # Array + long-form DataFrame events + start_times
    events_df = pd.DataFrame(
        {
            "patient_id": ["P1", "P1", "P2"],
            "time": [2.0, 8.0, 5.0],
            "kind": ["PR", "CR", "PD"],
            "label": ["PR", None, "Relapse"],
        }
    )
    res2 = swimmer(
        axs[1],
        [10.0, 6.5],
        patient_ids=["P1", "P2"],
        start_times=[0.5, 0.0],
        ongoing=[True, False],
        categories=["Combo", "Mono"],
        events=events_df,
        sort_by_duration=False,
        time_unit="weeks",
        title="Start-Offset Swimmer",
    )
    assert res2["ongoing_count"] == 1
    assert res2["max_end_time"] == pytest.approx(10.5)
    assert res2["sorted_indices"] == [0, 1]

    spec = json.loads(fig.to_json())
    ax0_arrows = [p for p in spec["axes"][0]["patches"] if "Arrow" in p]
    assert len(ax0_arrows) == 2

    _assert_all_backends(fig, ("Clinical Swimmer Lanes", "SUBJ-01", "SUBJ-03"))


def test_swimmer_nan_empty_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))

    res_empty = ax.swimmer([])
    assert res_empty["sorted_indices"] == []
    assert res_empty["ongoing_count"] == 0

    # Non-finite duration skipped gracefully
    res_nan = ax.swimmer(
        [8.0, float("nan"), 14.0],
        patient_ids=["A", "B", "C"],
        ongoing=[False, True, True],
    )
    assert len(res_nan["sorted_indices"]) == 2
    assert res_nan["ongoing_count"] == 1

    _assert_all_backends(fig)

    with pytest.raises(ValueError):
        ax.swimmer([5.0, 8.0], patient_ids=["OnlyOne"])
    with pytest.raises(ValueError):
        ax.swimmer([{"patient_id": "MissingDuration"}])


# ============================================================================
# 3. OncoPrint / Comutation Matrix
# ============================================================================


def test_oncoprint_memosort_multi_alterations_and_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6), share=False)

    # Intentionally unsorted genes (BRCA1 25%, TP53 75%, KRAS 50%)
    genes = ["BRCA1", "TP53", "KRAS"]
    samples = ["S1", "S2", "S3", "S4"]
    alterations = [
        [None, None, "trunc", None],
        ["missense", "amp;trunc", ["del", "missense"], None],
        ["amp", None, "missense", None],
    ]
    res = axs[0].oncoprint(
        alterations,
        genes=genes,
        samples=samples,
        sort_genes_by_freq=True,
        sort_samples_memo=True,
        show_sample_labels=True,
        colors={"missense": "#16a34a", "amp": "#dc2626"},
        xlabel="Tumor sample ($j$)",
        ylabel="Driver gene ($g$)",
        title="Comutation OncoPrint",
    )

    # Sorted by gene frequency descending: TP53 (0.75), KRAS (0.50), BRCA1 (0.25)
    assert res["gene_order"] == [1, 2, 0]
    assert res["gene_frequencies"] == pytest.approx([0.75, 0.50, 0.25], abs=1e-9)
    assert res["altered_sample_fraction"] == pytest.approx(0.75, abs=1e-9)
    assert sorted(res["sample_order"]) == [0, 1, 2, 3]

    # Pandas DataFrame input with gene names as index and nested mapping equivalence
    df = pd.DataFrame(
        {
            "T1": ["amp", "missense"],
            "T2": [None, "trunc"],
            "T3": ["del;splice", None],
        },
        index=["EGFR", "PTEN"],
    )
    res_df = oncoprint(
        axs[1],
        df,
        sort_genes_by_freq=False,
        sort_samples_memo=False,
        show_frequency_labels=True,
        title="DataFrame OncoPrint",
    )
    assert res_df["gene_order"] == [0, 1]
    assert res_df["sample_order"] == [0, 1, 2]
    assert res_df["altered_sample_fraction"] == pytest.approx(1.0, abs=1e-9)

    spec = json.loads(fig.to_json())
    assert len(spec["axes"][0]["patches"]) >= 12
    assert any("75%" in a["text"] for a in spec["axes"][0]["annotations"])

    _assert_all_backends(fig, ("Comutation OncoPrint", "TP53", "EGFR"))


def test_oncoprint_nested_mapping_empty_and_validation() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.6))

    nested = {
        "PIK3CA": {"P1": "missense", "P2": None, "P3": "amp"},
        "RB1": {"P1": None, "P2": "del", "P3": None},
    }
    res_map = axs[0].oncoprint(nested, title="Mapping OncoPrint")
    assert len(res_map["gene_order"]) == 2
    assert len(res_map["sample_order"]) == 3

    res_empty = axs[1].oncoprint([])
    assert res_empty["gene_order"] == []
    assert res_empty["sample_order"] == []
    assert res_empty["altered_sample_fraction"] == 0.0

    _assert_all_backends(fig, ("PIK3CA", "RB1"))

    with pytest.raises(ValueError):
        axs[0].oncoprint(
            [["missense", "amp"], ["del"]], genes=["G1", "G2"], samples=["S1", "S2"]
        )
    with pytest.raises(ValueError):
        axs[0].oncoprint([["not_a_real_alteration"]], genes=["G1"], samples=["S1"])


# ============================================================================
# 4. Ramachandran Plot (Protein Backbone Torsion Angles)
# ============================================================================


def test_ramachandran_classification_wrapping_and_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.6))

    # Alpha-helix (-63, -43), Beta-sheet (-120, 130), Left-handed alpha (60, 40),
    # Allowed bridge (-90, 0), Outlier (0, 0), plus wrapped (297 -> -63, 317 -> -43)
    phi = np.array([-63.0, -120.0, 60.0, -90.0, 0.0, 297.0])
    psi = np.array([-43.0, 130.0, 40.0, 0.0, 0.0, 317.0])
    labels = ["ALA10", "VAL22", "GLY35", "ASP41", "PRO99", "LEU50"]

    res = axs[0].ramachandran(
        phi,
        psi,
        labels=labels,
        xlabel="Backbone torsion ($\\phi$, deg)",
        ylabel="Backbone torsion ($\\psi$, deg)",
        title="Ramachandran Torsion Map",
        legend="ur",
    )

    assert res["total_valid"] == 6
    assert res["favored_count"] >= 3
    assert res["outlier_count"] >= 1
    assert res["classifications"][4] == "outlier"
    assert res["classifications"][5] == "favored"
    assert res["favored_pct"] + res["allowed_pct"] + res[
        "outlier_pct"
    ] == pytest.approx(100.0, abs=1e-9)

    # DataFrame + (N, 2) inputs, without regions and without outlier highlighting
    df = pd.DataFrame(
        {
            "phi": [-60.0, -130.0, 10.0],
            "psi": [-45.0, 140.0, -10.0],
            "residue": ["R1", "R2", "R3"],
        }
    )
    res2 = ramachandran(
        axs[1],
        df,
        show_regions=False,
        highlight_outliers=False,
        show_crosshairs=False,
        xlabel="Torsion ($\\phi$, deg)",
        ylabel="Torsion ($\\psi$, deg)",
        title="Unshaded Ramachandran",
    )
    assert res2["total_valid"] == 3

    spec = json.loads(fig.to_json())
    ax0 = spec["axes"][0]
    assert any(a["text"] == "PRO99" for a in ax0["annotations"])
    assert any("Polygon" in p for p in ax0["patches"])
    assert ax0["config"]["aspect"] == pytest.approx(1.0)
    # Crosshair VLine/HLine patches at 0 deg
    assert any("VLine" in p for p in ax0["patches"])
    assert any("HLine" in p for p in ax0["patches"])

    _assert_all_backends(fig, ("Ramachandran Torsion Map", "PRO99"))


def test_ramachandran_2d_array_nan_empty_and_validation() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.0), theme="dark")

    pts = np.array([[-62.0, -41.0], [float("nan"), 10.0], [5.0, 5.0]])
    res = axs[0].ramachandran(pts)
    assert res["total_valid"] == 2
    assert res["classifications"][1] is None

    res_empty = axs[1].ramachandran([], [])
    assert res_empty["total_valid"] == 0
    assert res_empty["classifications"] == []

    _assert_all_backends(fig)

    with pytest.raises(ValueError):
        axs[0].ramachandran([10.0, 20.0], [30.0])
    with pytest.raises(ValueError):
        axs[0].ramachandran(np.zeros((4, 3)))


# ============================================================================
# 5. Circos Genomic Ideograms
# ============================================================================


def test_circos_ideograms_tracks_ribbons_and_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 5.0))

    chromosomes = [
        {
            "name": "chr1",
            "length": 100.0,
            "color": "#4e79a7",
            "bands": [(10.0, 35.0, "#1d3557"), (60.0, 85.0, "#a8dadc")],
        },
        ("chr2", 80.0, "#f28e2b"),
        ("chr3", 60.0, "#59a14f"),
    ]
    tracks = [
        {
            "kind": "bar",
            "r_inner": 0.72,
            "r_outer": 0.86,
            "vmin": 0.0,
            "vmax": 1.0,
            "color": "#2563eb",
            "label": "CNV depth",
            "points": [
                ("chr1", 15.0, 0.8),
                ("chr1", 50.0, 0.3),
                ("chr2", 40.0, 0.9),
                ("chr3", 30.0, 0.5),
            ],
        },
        {
            "kind": "scatter",
            "r_inner": 0.54,
            "r_outer": 0.68,
            "color": "#e11d48",
            "label": "Mutation score",
            "points": {
                "chr1": ([20.0, 75.0], [0.2, 0.95]),
                "chr2": ([25.0, 60.0], [0.6, 0.4]),
            },
        },
        {
            "kind": "line",
            "r_inner": 0.40,
            "r_outer": 0.50,
            "color": "#0d9488",
            "label": "GC content",
            "points": [
                (0, 10.0, 0.4),
                (0, 45.0, 0.7),
                (0, 90.0, 0.5),
                (1, 15.0, 0.3),
                (1, 65.0, 0.8),
            ],
        },
    ]
    ribbons = [
        ("chr1", 15.0, 32.0, "chr2", 20.0, 38.0, "#4e79a7", 0.45, False),
        {
            "src_chrom": "chr2",
            "src_start": 45.0,
            "src_end": 62.0,
            "dst_chrom": "chr3",
            "dst_start": 10.0,
            "dst_end": 28.0,
            "color": "#e15759",
            "inverted": True,
        },
    ]

    layout = axs[0].circos(
        chromosomes,
        tracks=tracks,
        ribbons=ribbons,
        legend=True,
    )
    axs[0].set_title("Genomic Circos Ideogram")

    assert len(layout["arcs"]) == 3
    assert [a["name"] for a in layout["arcs"]] == ["chr1", "chr2", "chr3"]
    assert layout["ribbon_count"] == 2
    assert layout["track_point_count"] == 13

    # Mapping + DataFrame track points via functional circos()
    track_df = pd.DataFrame(
        {
            "chrom": ["chrA", "chrA", "chrB"],
            "pos": [10.0, 40.0, 20.0],
            "value": [0.4, 0.9, 0.7],
        }
    )
    layout2 = circos(
        axs[1],
        {"chrA": 50.0, "chrB": 40.0},
        tracks=[{"kind": "bar", "points": track_df}],
        ribbons=[("chrA", 10.0, 25.0, "chrB", 15.0, 30.0)],
        show_ticks=False,
    )
    axs[1].set_title("Mapping Circos")
    assert len(layout2["arcs"]) == 2
    assert layout2["ribbon_count"] == 1

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["aspect"] == pytest.approx(1.0)
    assert any("Polygon" in p for p in spec["axes"][0]["patches"])
    assert any(a["text"] == "chr1" for a in spec["axes"][0]["annotations"])

    _assert_all_backends(fig, ("Genomic Circos Ideogram", "chr1", "chr2", "chr3"))


def test_circos_empty_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4.4))

    empty_layout = ax.circos([])
    assert empty_layout["arcs"] == []
    assert empty_layout["ribbon_count"] == 0
    assert empty_layout["track_point_count"] == 0

    _assert_all_backends(fig)

    with pytest.raises(TypeError):
        ax.circos([("chr1", 50.0)], tracks=["invalid_track"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        ax.circos([("chr1", 50.0)], ribbons=[("chr1", 0.0, 10.0)])


# ============================================================================
# 6. Logicle Scale (Parks / Moore / Roederer Biexponential)
# ============================================================================


def test_logicle_scale_math_roundtrip_and_validation() -> None:
    sc = plt.LogicleScale(t=262_144.0, w=0.5, m=4.5, a=0.0)
    assert sc.kind == "logicle"
    assert sc.to_plotato_spec() == {
        "kind": "logicle",
        "t": 262_144.0,
        "w": 0.5,
        "m": 4.5,
        "a": 0.0,
    }

    # Factory aliases
    for alias in ("logicle", "biexp", "biexponential"):
        alias_sc = plt.Scale(alias)
        assert isinstance(alias_sc, plt.LogicleScale)

    # Exact anchor invariants: f(0) = (w + a) / (m + a), f(t) = 1.0
    assert sc.forward(0.0) == pytest.approx((0.5 + 0.0) / 4.5, abs=1e-12)
    assert sc.forward(262_144.0) == pytest.approx(1.0, abs=1e-12)

    # Round-trip accuracy across negative, zero, linear, and logarithmic decades
    test_vals = np.array(
        [-400.0, -50.0, 0.0, 25.0, 300.0, 3_000.0, 50_000.0, 262_144.0]
    )
    fwd = sc.forward(test_vals)
    inv = sc.inverse(fwd)
    assert np.all(np.diff(fwd) > 0.0)
    assert np.allclose(inv, test_vals, rtol=1e-8, atol=1e-8)

    # Non-finite values stay NaN safely without raising
    non_finite = np.array([np.nan, np.inf, -np.inf, 100.0])
    out_nf = sc.forward(non_finite)
    assert np.isnan(out_nf[0])
    assert np.isnan(out_nf[1])
    assert np.isnan(out_nf[2])
    assert math.isfinite(float(out_nf[3]))

    # Invalid parameter validation
    for bad_kw in (
        {"t": -1.0},
        {"t": float("nan")},
        {"m": 0.0},
        {"w": -0.1},
        {"w": 4.5, "m": 4.5},
        {"w": 2.3, "m": 4.5, "a": 0.0},
        {"w": 0.5, "m": 4.5, "a": -0.6},
    ):
        with pytest.raises(ValueError):
            plt.LogicleScale(**bad_kw)


def test_logicle_scale_axes_rendering_across_backends() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0))

    x_vals = np.array([-250.0, -40.0, 0.0, 50.0, 400.0, 4_000.0, 40_000.0, 200_000.0])
    y_vals = np.array(
        [-100.0, 0.0, 120.0, 800.0, 6_000.0, 25_000.0, 90_000.0, 220_000.0]
    )

    axs[0].plot(x_vals, y_vals, marker="o", color="#2563eb", label="FITC vs PE")
    axs[0].set_xscale("logicle")
    axs[0].set_yscale(plt.LogicleScale(t=262_144.0, w=0.6, m=4.5, a=0.1))
    axs[0].format(
        title="Biexponential Logicle Axes",
        xlabel="FITC-A ($I$)",
        ylabel="PE-A ($I$)",
    )
    axs[0].legend(loc="ul")

    axs[1].scatter(x_vals, np.linspace(0.1, 1.0, x_vals.size), color="#0d9488")
    axs[1].format(
        xscale=("logicle", 262_144.0, 0.5, 4.5, 0.0),
        title="Logicle X / Linear Y",
        xlabel="APC-A ($I$)",
        ylabel="Normalized density ($\\rho$)",
    )

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["xscale"]["Logicle"]["t"] == pytest.approx(
        262_144.0
    )
    assert spec["axes"][0]["config"]["yscale"]["Logicle"]["w"] == pytest.approx(0.6)
    assert spec["axes"][0]["config"]["yscale"]["Logicle"]["a"] == pytest.approx(0.1)
    assert spec["axes"][1]["config"]["xscale"]["Logicle"]["w"] == pytest.approx(0.5)

    _assert_all_backends(fig, ("Biexponential Logicle Axes", "Logicle X / Linear Y"))


# ============================================================================
# 7. Flow Cytometry Polygon Gates
# ============================================================================


def test_cytometry_gate_scatter_logicle_hexbin_and_backends() -> None:
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # 6 events (4 inside raw gate, 2 outside) + 1 NaN
    raw_x = np.array([45_000.0, 75_000.0, 95_000.0, 120_000.0, 20.0, -80.0, np.nan])
    raw_y = np.array([40.0, 90.0, 220.0, 150.0, 65_000.0, 85_000.0, 100.0])
    gate_raw = np.array(
        [
            [15_000.0, -200.0],
            [200_000.0, -200.0],
            [200_000.0, 1_200.0],
            [15_000.0, 1_200.0],
        ]
    )

    # Panel 1: scatter + Logicle on both axes + transform_gate_vertices=True
    res_scatter = axs[0].cytometry_gate(
        raw_x,
        raw_y,
        gate_raw,
        label="CD4+ T cells",
        logicle=True,
        transform_gate_vertices=True,
        plot_mode="scatter",
        show_counts=True,
        xlabel="CD4-PE ($I$)",
        ylabel="CD8-APC ($I$)",
        title="Logicle Polygon Gate",
    )
    assert res_scatter["total_events"] == 6
    assert res_scatter["gated_events"] == 4
    assert res_scatter["gated_pct"] == pytest.approx(4.0 / 6.0 * 100.0, rel=1e-6)
    assert np.array_equal(
        res_scatter["inside_mask"],
        np.array([True, True, True, True, False, False, False]),
    )

    # Panel 2: asymmetric linear X (FSC-A) / Logicle Y + hexbin density mode
    rng = np.random.default_rng(42)
    fsc = np.concatenate(
        [rng.normal(120_000, 18_000, 120), rng.normal(40_000, 10_000, 60)]
    )
    cd3 = np.concatenate([rng.normal(35_000, 9_000, 120), rng.normal(60, 40, 60)])
    gate_df = pd.DataFrame(
        {
            "x": [75_000.0, 175_000.0, 175_000.0, 75_000.0],
            "y": [5_000.0, 5_000.0, 150_000.0, 150_000.0],
        }
    )
    res_hex = cytometry_gate(
        axs[1],
        fsc,
        cd3,
        gate_df,
        label="Lymphocytes",
        x_logicle=False,
        y_logicle={"t": 262_144.0, "w": 0.5, "m": 4.5, "a": 0.0},
        transform_gate_vertices=True,
        plot_mode="hexbin",
        hexbin_gridsize=24,
        hexbin_colormap="Viridis",
        xlabel="FSC-A ($A$)",
        ylabel="CD3-FITC ($I$)",
        title="Asymmetric Hexbin Gate",
    )
    assert res_hex["total_events"] == 180
    assert res_hex["gated_events"] > 80

    # Panel 3: overlay_only mode in display space with dict polygon
    res_overlay = axs[2].cytometry_gate(
        [0.2, 0.5, 0.8, 0.9],
        [0.3, 0.5, 0.7, 0.2],
        {"x": [0.1, 0.6, 0.6, 0.1], "y": [0.2, 0.2, 0.6, 0.6]},
        label="R1",
        plot_mode="overlay_only",
        gate_linestyle="--",
        xlabel="Marker X ($x$)",
        ylabel="Marker Y ($y$)",
        title="Overlay Gate Only",
    )
    assert res_overlay["total_events"] == 4
    assert res_overlay["gated_events"] == 2
    assert res_overlay["gated_pct"] == pytest.approx(50.0, abs=1e-9)

    spec = json.loads(fig.to_json())
    assert any(
        "CD4+ T cells" in a["text"] and "4/6" in a["text"]
        for a in spec["axes"][0]["annotations"]
    )
    assert any("Polygon" in p for p in spec["axes"][0]["patches"])
    assert any("50.0%" in a["text"] for a in spec["axes"][2]["annotations"])

    _assert_all_backends(
        fig,
        (
            "Logicle Polygon Gate",
            "Asymmetric Hexbin Gate",
            "Overlay Gate Only",
            "CD4+ T cells",
        ),
    )


def test_cytometry_gate_empty_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 4.0))

    gate = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
    res_empty = ax.cytometry_gate([], [], gate, label="Empty")
    assert res_empty["total_events"] == 0
    assert res_empty["gated_events"] == 0
    assert res_empty["gated_pct"] == 0.0
    assert res_empty["inside_mask"].size == 0

    _assert_all_backends(fig)

    with pytest.raises(ValueError):
        ax.cytometry_gate([0.5, 0.6], [0.5], gate)
    with pytest.raises(ValueError):
        ax.cytometry_gate([0.5], [0.5], [[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        ax.cytometry_gate([0.5], [0.5], gate, plot_mode="invalid_mode")
