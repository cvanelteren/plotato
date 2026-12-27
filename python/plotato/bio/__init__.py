"""Biology, genomics, biostatistics, and clinical plotting for Plotato.

Re-exports statistical significance brackets, Kaplan-Meier survival curves,
4PL dose-response curves, Manhattan/Miami plots, single-cell dot plots, UpSet
plots, gene tracks, sequence logos, hierarchical clustermaps, phylogenetic
trees, clinical waterfall/swimmer/OncoPrint plots, Ramachandran plots, Circos
ideograms, and flow cytometry gating plots.

Examples
--------
>>> import numpy as np
>>> import plotato as plt
>>> from plotato import bio
>>> rng = np.random.default_rng(7)
>>> times = rng.exponential(scale=18.0, size=36)
>>> events = rng.random(36) > 0.25
>>> fig, ax = plt.subplots(refwidth=4.0)
>>> bio.kaplan_meier(ax, times, events, label="Treated", colors="#2563eb")
>>> ax.format(xlabel="Follow-up time ($t$, months)", ylabel="Survival probability ($S(t)$)")
>>> assert "<svg" in fig.to_svg()
"""

from __future__ import annotations

from .clinical import (
    OncoPrintResult,
    RamachandranClass,
    RamachandranResult,
    RecistCode,
    SwimmerEventDict,
    SwimmerPatientDict,
    SwimmerResult,
    WaterfallResult,
    oncoprint,
    ramachandran,
    swimmer,
    waterfall,
)
from .clustermap import (
    ClusterGrid,
    clustermap,
    hierarchical_cluster,
)
from .cytometry_circos import (
    CircosArcLayout,
    CircosLayout,
    CircosTrackKind,
    CytometryGateResult,
    CytometryPlotMode,
    LogicleParams,
    circos,
    cytometry_gate,
)
from .genomics import (
    UpSetIntersection,
    UpSetResult,
    dotplot,
    gene_track,
    manhattan,
    miami,
    seqlogo,
    upset,
)
from .phylogeny import (
    CladeHighlightDict,
    CladeHighlightItem,
    PhyloLayout,
    PhyloNodeDict,
    PhyloTreeDict,
    align_tip_matrix,
    align_tip_values,
    parse_newick,
    phylo_tree,
)
from .stat_brackets import (
    CorrectionMethod,
    PValueFormatName,
    StatBracketResult,
    StatTestName,
    adjust_pvalues,
    compute_pvalue,
    format_pvalue,
    mann_whitney_u,
    stat_annotate,
    welch_ttest,
)
from .survival_dose import (
    DoseResponseResult,
    HillFitResult,
    KaplanMeierResult,
    compute_kaplan_meier,
    compute_number_at_risk,
    dose_response,
    fit_hill_4pl,
    kaplan_meier,
    logrank_test,
)

__all__ = [
    # Clinical & structural biology
    "OncoPrintResult",
    "RamachandranClass",
    "RamachandranResult",
    "RecistCode",
    "SwimmerEventDict",
    "SwimmerPatientDict",
    "SwimmerResult",
    "WaterfallResult",
    "oncoprint",
    "ramachandran",
    "swimmer",
    "waterfall",
    # Hierarchical clustermaps
    "ClusterGrid",
    "clustermap",
    "hierarchical_cluster",
    # Circos & flow cytometry
    "CircosArcLayout",
    "CircosLayout",
    "CircosTrackKind",
    "CytometryGateResult",
    "CytometryPlotMode",
    "LogicleParams",
    "circos",
    "cytometry_gate",
    # Genomics & UpSet
    "UpSetIntersection",
    "UpSetResult",
    "dotplot",
    "gene_track",
    "manhattan",
    "miami",
    "seqlogo",
    "upset",
    # Phylogeny
    "CladeHighlightDict",
    "CladeHighlightItem",
    "PhyloLayout",
    "PhyloNodeDict",
    "PhyloTreeDict",
    "align_tip_matrix",
    "align_tip_values",
    "parse_newick",
    "phylo_tree",
    # Statistical significance brackets
    "CorrectionMethod",
    "PValueFormatName",
    "StatBracketResult",
    "StatTestName",
    "adjust_pvalues",
    "compute_pvalue",
    "format_pvalue",
    "mann_whitney_u",
    "stat_annotate",
    "welch_ttest",
    # Survival & dose-response
    "DoseResponseResult",
    "HillFitResult",
    "KaplanMeierResult",
    "compute_kaplan_meier",
    "compute_number_at_risk",
    "dose_response",
    "fit_hill_4pl",
    "kaplan_meier",
    "logrank_test",
]
