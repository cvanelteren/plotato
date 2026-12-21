"""Tests for genomics and omics visualizations across SVG, PDF, and PNG backends.

Covers Manhattan, Miami, scRNA-seq dot plot, UpSet intersection panels,
gene/Sashimi track, and DNA/RNA/protein sequence logos.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotato as plt
import pytest
from plotato import bio


def _assert_svg_pdf_png(
    target: Any,
    *,
    expected_svg_texts: tuple[str, ...] = (),
    tmp_path: Path | None = None,
    stem: str = "genomics",
) -> tuple[str, bytes, bytes]:
    """Assert a Figure or UpSetResult renders cleanly to SVG, PDF, and PNG."""
    svg = target.to_svg()
    pdf = target.to_pdf()
    png = target.to_png(dpi=96.0, backend="cpu")

    assert isinstance(svg, str)
    assert "<svg" in svg and "</svg>" in svg
    for text in expected_svg_texts:
        assert text in svg

    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500

    assert isinstance(png, bytes)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 500

    if tmp_path is not None:
        svg_path = tmp_path / f"{stem}.svg"
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        target.save(svg_path)
        target.save(pdf_path)
        target.save(png_path)
        assert svg_path.read_text(encoding="utf-8").startswith(
            "<svg"
        ) or "<svg" in svg_path.read_text(encoding="utf-8")
        assert pdf_path.read_bytes().startswith(b"%PDF-")
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    return svg, pdf, png


# ---------------------------------------------------------------------------
# 1. Manhattan Plot
# ---------------------------------------------------------------------------


def test_manhattan_natural_order_thresholds_labels_and_backends(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.8))

    chroms = ["chr2", "chr1", "chr1", "chr1", "chrX", "chr10", "chr1"]
    positions = [1_000.0, 100.0, 200.0, 300.0, 500.0, 800.0, np.nan]
    pvalues = [1e-9, 0.5, 0.0, 1e-6, 1e-12, 0.2, 1e-8]
    labels = ["rs2", "rs1a", "rs_zero", "rs1b", "rsX", "rs10", "rs_nan"]

    ret = ax.manhattan(
        chroms,
        positions,
        pvalues,
        labels=labels,
        max_neg_log10_p=40.0,
        genome_wide_p=5e-8,
        suggestive_p=1e-5,
        colors=["#1f4e79", "#4f81bd"],
        highlight_color="#d92b2b",
        top_n_labels=5,
        title="GWAS Manhattan Plot",
        xlabel="Chromosome ($c$)",
        ylabel="Significance ($-\\log_{10} p$)",
        legend="ul",
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["xticklabels"] == ["chr1", "chr2", "chr10", "chrX"]
    xticks = ax_spec["config"]["xticks"]
    assert len(xticks) == 4
    assert all(b > a for a, b in pairwise(xticks))

    # Genome-wide + suggestive dashed HLines
    dashed_hlines = [
        p["HLine"]["y"]
        for p in ax_spec["patches"]
        if "HLine" in p and p["HLine"]["linestyle"] == "Dashed"
    ]
    assert len(dashed_hlines) == 2
    assert any(abs(y - (-np.log10(5e-8))) < 1e-6 for y in dashed_hlines)
    assert any(abs(y - 5.0) < 1e-6 for y in dashed_hlines)

    # Zero p-value clamped finitely to 40.0
    sig_series = next(
        s["Scatter"]
        for s in ax_spec["series"]
        if "Scatter" in s and s["Scatter"].get("label") == "Genome-wide significant"
    )
    assert all(np.isfinite(sig_series["y"]))
    assert any(abs(y - 40.0) < 1e-6 for y in sig_series["y"])

    ann_texts = {a["text"] for a in ax_spec["annotations"]}
    assert {"rs_zero", "rsX", "rs2"}.issubset(ann_texts)
    assert "rs_nan" not in ann_texts

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=("GWAS Manhattan Plot", "chr1", "chr10", "chrX", "rsX"),
        tmp_path=tmp_path,
        stem="manhattan",
    )


def test_manhattan_dataframe_custom_order_and_edge_cases() -> None:
    df = pd.DataFrame(
        {
            "chr": ["3", "1", "2", "1"],
            "bp": [120, 50, 200, 450],
            "pval": [1e-10, 0.25, 1e-4, np.inf],
            "rsid": ["rs3", "rs1", "rs2", "rs_inf"],
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6))
    bio.manhattan(
        axs[0],
        "chr",
        "bp",
        "pval",
        labels="rsid",
        data=df,
        chrom_order=["3", "2", "1"],
        show_thresholds=False,
    )
    # Empty inputs handled gracefully
    axs[1].manhattan([], [], [])

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["xticklabels"] == ["3", "2", "1"]
    assert not any("HLine" in p for p in spec["axes"][0]["patches"])
    _assert_svg_pdf_png(fig)

    with pytest.raises(ValueError):
        axs[0].manhattan(["1", "2"], [10.0], [0.1, 0.2])


# ---------------------------------------------------------------------------
# 2. Miami Plot
# ---------------------------------------------------------------------------


def test_miami_mirrored_traits_distinct_variants_and_backends(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.4))

    c_top = ["1", "1", "2", "2"]
    p_top = [100.0, 500.0, 200.0, 700.0]
    pv_top = [1e-11, 0.05, 1e-4, 1e-9]
    l_top = ["SNP_A1", "SNP_A2", "SNP_A3", "SNP_A4"]

    c_bot = ["1", "2", "3"]
    p_bot = [300.0, 600.0, 150.0]
    pv_bot = [1e-13, 0.2, 1e-10]
    l_bot = ["SNP_B1", "SNP_B2", "SNP_B3"]

    ret = ax.miami(
        c_top,
        p_top,
        pv_top,
        pv_bot,
        chroms_bottom=c_bot,
        positions_bottom=p_bot,
        labels_top=l_top,
        labels_bottom=l_bot,
        top_label="Discovery GWAS",
        bottom_label="Replication GWAS",
        top_colors=["#1b4f72", "#5499c7"],
        bottom_colors=["#7b241c", "#cd6155"],
        top_highlight_color="#e67e22",
        bottom_highlight_color="#8e44ad",
        title="Mirrored GWAS Miami Plot",
        xlabel="Chromosome ($c$)",
        ylabel="Significance ($|\\log_{10} p|$)",
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["xticklabels"] == ["1", "2", "3"]

    all_y = [v for s in ax_spec["series"] if "Scatter" in s for v in s["Scatter"]["y"]]
    assert any(v > 0.0 for v in all_y)
    assert any(v < 0.0 for v in all_y)

    # Solid baseline at y = 0 and non-negative mirrored y-tick labels
    assert any(
        "HLine" in p
        and p["HLine"]["linestyle"] == "Solid"
        and abs(p["HLine"]["y"]) < 1e-12
        for p in ax_spec["patches"]
    )
    yticklabels = ax_spec["config"]["yticklabels"]
    assert yticklabels
    assert all(not lbl.startswith("-") for lbl in yticklabels)

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "Mirrored GWAS Miami Plot",
            "Discovery GWAS",
            "Replication GWAS",
            "SNP_A1",
            "SNP_B1",
        ),
        tmp_path=tmp_path,
        stem="miami",
    )


def test_miami_shared_dataframe_and_edge_cases() -> None:
    df = pd.DataFrame(
        {
            "chrom": ["chr1", "chr2", "chr2"],
            "pos": [100.0, 200.0, np.nan],
            "p_disc": [1e-9, 0.01, 0.5],
            "p_rep": [1e-8, 0.3, 0.4],
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.0))
    bio.miami(axs[0], "chrom", "pos", "p_disc", "p_rep", data=df)
    axs[1].miami([], [], [], [])

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["xticklabels"] == ["chr1", "chr2"]
    _assert_svg_pdf_png(fig)

    with pytest.raises(ValueError):
        axs[0].miami(["1", "2"], [10.0, 20.0], [0.1], [0.1, 0.2])


# ---------------------------------------------------------------------------
# 3. scRNA-seq Dot Plot
# ---------------------------------------------------------------------------


def test_scrna_dotplot_dataframe_colorbar_and_backends(tmp_path: Path) -> None:
    groups = ["CD4 T", "B cells", "Monocytes"]
    genes = ["CD3D", "MS4A1", "LYZ", "NKG7"]
    pct_df = pd.DataFrame(
        [
            [92.0, 2.0, 5.0, 40.0],
            [1.0, 95.0, 3.0, np.nan],
            [4.0, 1.0, 98.0, 10.0],
        ],
        index=groups,
        columns=genes,
    )
    mean_df = pd.DataFrame(
        [
            [2.8, 0.1, 0.2, 1.1],
            [0.0, 3.1, 0.1, 0.5],
            [0.2, 0.0, 3.5, 0.3],
        ],
        index=groups,
        columns=genes,
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    mappable = ax.dotplot(
        pct_df,
        mean_df,
        cmap="Reds",
        norm="twoslope",
        min_pct_threshold=1.5,
        edgecolor="#222222",
        colorbar="r",
        cbar_label="Mean expression ($\\mu$)",
        title="PBMC Marker Dot Plot",
        xlabel="Marker gene ($g$)",
        ylabel="Cell cluster ($c$)",
    )
    assert ax._last_mappable is mappable
    assert mappable.colormap == "Reds"

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]
    assert ax_spec["config"]["xticklabels"] == genes
    # First group sits at top row -> reversed yticklabels
    assert ax_spec["config"]["yticklabels"] == ["Monocytes", "B cells", "CD4 T"]

    scatter = ax_spec["series"][0]["Scatter"]
    # 12 total - 1 NaN - 2 entries below 1.5% (B cells CD3D=1.0, Monocytes MS4A1=1.0) = 9 dots
    assert len(scatter["x"]) == 9
    assert len(scatter["sizes"]) == 9
    assert len(scatter["c_values"]) == 9
    assert scatter["sizes"][0] > scatter["sizes"][1]

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "PBMC Marker Dot Plot",
            "CD3D",
            "MS4A1",
            "CD4 T",
            "Monocytes",
        ),
        tmp_path=tmp_path,
        stem="dotplot",
    )


def test_scrna_dotplot_flat_arrays_and_validation() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
    mappable = bio.dotplot(
        axs[0],
        [80.0, 10.0, 15.0, 90.0],
        [2.2, 0.2, 0.4, 2.9],
        groups=["Cluster A", "Cluster B"],
        genes=["Gene1", "Gene2"],
        vmin=0.0,
        vmax=3.0,
        show_grid=False,
    )
    assert mappable.vmin == pytest.approx(0.0)
    assert mappable.vmax == pytest.approx(3.0)

    # Empty 2D matrix handled gracefully
    axs[1].dotplot(np.empty((0, 0)), np.empty((0, 0)))
    _assert_svg_pdf_png(fig)

    with pytest.raises(ValueError):
        axs[0].dotplot(np.ones((2, 2)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        axs[0].dotplot([10.0, 20.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# 4. UpSet Intersection Panels
# ---------------------------------------------------------------------------


def test_upset_dict_sync_panels_sorting_and_backends(tmp_path: Path) -> None:
    memberships = {
        "RNA-seq": ["g1", "g2", "g3", "g4", "g5", "g6"],
        "ATAC-seq": ["g2", "g3", "g4", "g7", "g8"],
        "ChIP-seq": ["g4", "g8", "g9"],
    }
    res = plt.upset(
        memberships,
        sort_by="cardinality",
        min_subset_size=1,
        min_degree=1,
        title="Multi-Omics Peak Overlap",
        bar_color="#2b5b84",
        set_size_color="#4c78a8",
        active_dot_color="#1e293b",
    )
    assert res.figure is res.fig
    assert res.set_names == ["RNA-seq", "ATAC-seq", "ChIP-seq"]
    assert res.set_sizes == [6, 5, 3]
    assert len(res.axes) == 3
    assert res.set_sizes_ax is not None
    assert sum(inter.count for inter in res.intersections) == 9
    # Sorted descending by cardinality
    counts = [inter.count for inter in res.intersections]
    assert counts == sorted(counts, reverse=True)

    spec = json.loads(res.to_json())
    bars_spec = spec["axes"][0]
    sizes_spec = spec["axes"][1]
    matrix_spec = spec["axes"][2]
    assert bars_spec["config"]["xlim"] == matrix_spec["config"]["xlim"]
    assert matrix_spec["config"]["ylim"] == sizes_spec["config"]["ylim"]
    assert any("HSpan" in p for p in matrix_spec["patches"])
    assert any("Line" in s for s in matrix_spec["series"])

    _assert_svg_pdf_png(
        res,
        expected_svg_texts=(
            "Multi-Omics Peak Overlap",
            "RNA-seq",
            "ATAC-seq",
            "ChIP-seq",
        ),
        tmp_path=tmp_path,
        stem="upset",
    )


def test_upset_input_variants_and_validation() -> None:
    # 1. Pandas indicator DataFrame with degree sort and hidden set sizes
    df = pd.DataFrame(
        {
            "SetA": [True, True, False, True, False],
            "SetB": [True, False, True, True, False],
            "SetC": [False, False, True, True, True],
        }
    )
    res_df = bio.upset(df, sort_by="degree", show_set_sizes=False, max_subsets=10)
    assert res_df.set_sizes_ax is None
    assert len(res_df.axes) == 2
    degrees = [inter.degree for inter in res_df.intersections]
    assert degrees == sorted(degrees)
    _assert_svg_pdf_png(res_df)

    # 2. Pandas MultiIndex Series (upsetplot style)
    idx = pd.MultiIndex.from_tuples(
        [(True, False), (True, True), (False, True)],
        names=["Alpha", "Beta"],
    )
    series = pd.Series([4, 3, 2], index=idx)
    res_mi = plt.upset(series, sort_by="degree_desc")
    assert res_mi.set_names == ["Alpha", "Beta"]
    assert res_mi.set_sizes == [7, 5]
    assert [i.degree for i in res_mi.intersections] == [2, 1, 1]
    _assert_svg_pdf_png(res_mi)

    # 3. 2D NumPy indicator array & bitmasks & empty input
    arr = np.array([[1, 0], [1, 1], [0, 1]], dtype=int)
    res_arr = plt.upset(arr, set_names=["S1", "S2"])
    assert res_arr.set_sizes == [2, 2]

    res_mask = plt.upset([0b01, 0b11, 0b11], set_names=["X", "Y"])
    assert res_mask.set_sizes == [3, 2]

    res_empty = plt.upset([], set_names=["A", "B"])
    assert res_empty.intersections == []
    _assert_svg_pdf_png(res_empty)

    with pytest.raises(ValueError):
        plt.upset({"A": [1]}, sort_by="invalid_sort")
    with pytest.raises(ValueError):
        plt.upset({f"S{i}": [i] for i in range(65)})


# ---------------------------------------------------------------------------
# 5. Gene / Sashimi Track
# ---------------------------------------------------------------------------


def test_gene_track_sashimi_cds_utr_coverage_and_backends(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))

    exons = [
        (100.0, 200.0, "utr"),
        (200.0, 450.0, "cds"),
        (900.0, 1200.0, "cds"),
        (1600.0, 1850.0, "cds"),
        (1850.0, 2000.0, "utr"),
    ]
    cov_pos = [100.0, 300.0, 450.0, 650.0, 900.0, 1100.0, 1400.0, 1750.0, 2000.0]
    cov_depth = [15.0, 82.0, 75.0, 2.0, 70.0, 95.0, 1.0, 60.0, 10.0]
    junctions = [
        (450.0, 900.0, 48),
        (1200.0, 1600.0, 32),
        (450.0, 1600.0, 7, "skip"),
        (450.0, 1600.0, 1),  # filtered out by min_junction_reads=3
    ]

    ret = ax.gene_track(
        exons,
        strand="+",
        coverage=(cov_pos, cov_depth),
        junctions=junctions,
        gene_name="BRCA1",
        min_junction_reads=3,
        arc_samples=40,
        title="Sashimi Splice Junction Track",
        xlabel="Genomic coordinate ($x$, bp)",
        ylabel="Read depth ($d$)",
    )
    assert ret is ax

    spec = json.loads(fig.to_json())
    ax_spec = spec["axes"][0]

    rects = [p["Rect"] for p in ax_spec["patches"] if "Rect" in p]
    assert len(rects) == 5
    cds_heights = [r["height"] for r in rects if r["width"] >= 240.0]
    utr_heights = [r["height"] for r in rects if r["width"] <= 160.0]
    assert len(cds_heights) == 3 and len(utr_heights) == 2
    assert cds_heights[0] > utr_heights[0] * 1.5

    assert any("FillBetween" in s for s in ax_spec["series"])
    arc_lines = [
        s["Line"]
        for s in ax_spec["series"]
        if "Line" in s and len(s["Line"]["x"]) == 41
    ]
    assert len(arc_lines) == 3  # 4th junction filtered by min_junction_reads=3
    chevrons = [
        s["Line"] for s in ax_spec["series"] if "Line" in s and len(s["Line"]["x"]) == 3
    ]
    assert len(chevrons) >= 2

    texts = {a["text"] for a in ax_spec["annotations"]}
    assert {"48", "32", "skip", "BRCA1 (+)"}.issubset(texts)

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "Sashimi Splice Junction Track",
            "BRCA1 (+)",
            "48",
            "32",
            "skip",
        ),
        tmp_path=tmp_path,
        stem="gene_track",
    )


def test_gene_track_dataframe_minus_strand_and_edge_cases() -> None:
    exons_df = pd.DataFrame(
        {
            "start": [100.0, 500.0],
            "end": [250.0, 750.0],
            "kind": ["cds", "utr"],
        }
    )
    junc_df = pd.DataFrame({"start": [250.0], "end": [500.0], "count": [19]})
    cov_df = pd.DataFrame({"pos": [100.0, 400.0, 750.0], "depth": [30.0, 5.0, 20.0]})

    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
    bio.gene_track(
        axs[0],
        exons_df,
        strand=-1,
        coverage=cov_df,
        junctions=junc_df,
        name="TP53",
    )
    # NaN exon interval does not panic
    axs[1].gene_track([(np.nan, 10.0)], strand=".", gene_name="EMPTY")

    spec = json.loads(fig.to_json())
    texts = {a["text"] for a in spec["axes"][0]["annotations"]}
    assert "TP53 (-)" in texts
    assert "19" in texts
    _assert_svg_pdf_png(fig)

    with pytest.raises(ValueError):
        axs[0].gene_track([(100.0, 200.0)], coverage_positions=[100.0, 200.0])


# ---------------------------------------------------------------------------
# 6. DNA / RNA / Protein Sequence Logos
# ---------------------------------------------------------------------------


def test_seqlogo_dna_rna_protein_and_backends(tmp_path: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))

    # DNA: pure A, uniform, 50/50 C/G, weighted A<C<T
    dna_pwm = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.5, 0.5, 0.0],
            [10.0, 30.0, 0.0, 60.0],
        ]
    )
    ret_dna = axs[0].seqlogo(
        dna_pwm,
        alphabet="dna",
        start_position=1,
        title="DNA Motif",
        xlabel="Position ($i$)",
        ylabel="Information ($R_i$, bits)",
    )
    assert ret_dna is axs[0]

    # RNA with position labels and small-sample correction
    rna_pwm = np.array(
        [
            [0.9, 0.05, 0.05, 0.0],
            [0.0, 0.0, 0.1, 0.9],
            [0.05, 0.85, 0.05, 0.05],
        ]
    )
    bio.seqlogo(
        axs[1],
        rna_pwm,
        alphabet="rna",
        position_labels=["-1", "0", "+1"],
        sample_size=25,
        title="RNA Motif",
        xlabel="Offset ($\\Delta i$)",
        ylabel="Information ($R_i$, bits)",
    )

    # Protein via DataFrame with shuffled columns and custom index
    aa_order = list("ACDEFGHIKLMNPQRSTVWY")
    shuffled_cols = list(reversed(aa_order))
    prot_data = np.zeros((3, 20), dtype=float)
    # Position 0: strong W and Y; Position 1: pure K; Position 2: mixed D/E/R
    prot_data[0, shuffled_cols.index("W")] = 0.7
    prot_data[0, shuffled_cols.index("Y")] = 0.3
    prot_data[1, shuffled_cols.index("K")] = 1.0
    prot_data[2, shuffled_cols.index("D")] = 0.4
    prot_data[2, shuffled_cols.index("E")] = 0.4
    prot_data[2, shuffled_cols.index("R")] = 0.2
    prot_df = pd.DataFrame(prot_data, index=["P1", "P2", "P3"], columns=shuffled_cols)

    axs[2].seqlogo(
        prot_df,
        alphabet="protein",
        custom_colors={"K": "#c0392b"},
        title="Protein Motif",
        xlabel="Residue ($r$)",
        ylabel="Information ($R_i$, bits)",
    )

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["xticks"] == [1.0, 2.0, 3.0, 4.0]
    assert spec["axes"][1]["config"]["xticklabels"] == ["-1", "0", "+1"]
    assert spec["axes"][2]["config"]["xticklabels"] == ["P1", "P2", "P3"]
    for ax_spec in spec["axes"]:
        polys = [p["Polygon"] for p in ax_spec["patches"] if "Polygon" in p]
        assert len(polys) >= 2
        for poly in polys:
            assert all(np.isfinite(x) and np.isfinite(y) for x, y in poly["points"])

    _assert_svg_pdf_png(
        fig,
        expected_svg_texts=(
            "DNA Motif",
            "RNA Motif",
            "Protein Motif",
            "P1",
            "P2",
            "P3",
        ),
        tmp_path=tmp_path,
        stem="seqlogo",
    )


def test_seqlogo_custom_alphabet_nan_and_validation() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.4))
    axs[0].seqlogo(
        [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]],
        alphabet=["A", "C", "G"],
        custom_colors={"A": "#1b9e77", "C": "#d95f02", "G": "#7570b3"},
    )
    # NaN / negative / Inf PWM values handled gracefully without panic
    axs[1].seqlogo(np.array([[np.nan, -1.0, np.inf, 0.0]]), alphabet="dna")
    _assert_svg_pdf_png(fig)

    with pytest.raises(ValueError):
        axs[0].seqlogo(np.ones((2, 3)), alphabet="dna")
