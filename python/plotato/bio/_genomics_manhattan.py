"""GWAS Manhattan and mirrored Miami plotting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from .._typing import ArrayLike, DataContainer, DataKeyOrArray, LabelLike

from .._bridge import axes_bridge
from ..axes import Axes
from ._common import (
    apply_axes_post,
    coerce_color_list,
    extract_col,
    opt_float,
    opt_str,
)
from ._common import (
    normalize_color_str as _coerce_color,
)
from ._genomics_common import _to_float_1d, _to_str_list


def manhattan(
    ax: Axes,
    chroms: ArrayLike,
    positions: DataKeyOrArray,
    pvalues: DataKeyOrArray,
    *,
    labels: LabelLike | None = None,
    data: ArrayLike | DataContainer | None = None,
    chrom_order: Sequence[str | int] | None = None,
    chrom_gap: float | None = None,
    chrom_gap_frac: float = 0.015,
    min_p_clamp: float = 1e-300,
    max_neg_log10_p: float | None = None,
    genome_wide_p: float = 5e-8,
    suggestive_p: float | None = 1e-5,
    show_thresholds: bool = True,
    colors: Sequence[object] | None = None,
    highlight_significant: bool = True,
    highlight_color: Any = None,
    marker_size: float = 12.0,
    sig_marker_size: float = 20.0,
    alpha: float = 0.85,
    top_n_labels: int = 10,
    label_p_thresh: float | None = None,
    clump_window_frac: float = 0.04,
    label_fontsize: float = 7.5,
    tick_rotation_x: float = 0.0,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> Axes:
    r"""Plot a GWAS Manhattan diagram of genomic association significance.

    Maps chromosomal positions onto a single contiguous genome coordinate axis,
    transforms association p-values to ``-log10(p)``, alternates colors across
    adjacent chromosomes, draws optional genome-wide and suggestive threshold
    lines, and greedily clumps lead variant labels to avoid text overlap.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the Manhattan diagram onto.
    chroms : sequence of str or int, 1D ndarray, or str
        Chromosome labels for each variant (for example ``"1"``..``"22"``, ``"X"``),
        or a column name in ``data`` when ``data`` is provided.
    positions : array-like of float or str
        Base-pair genomic coordinates along each chromosome (length ``N``),
        or a column name in ``data`` when ``data`` is provided.
    pvalues : array-like of float or str
        Two-sided association p-values in ``(0, 1]`` (length ``N``),
        or a column name in ``data`` when ``data`` is provided.
    labels : sequence of str, str, or None, optional
        Optional variant or gene labels (length ``N``) or column name in ``data``
        used when annotating top significant peaks.
    data : Mapping, pandas.DataFrame, polars.DataFrame, or None, optional
        Optional tabular container from which string column names passed to
        ``chroms``, ``positions``, ``pvalues``, and ``labels`` are extracted.
    chrom_order : sequence of str or int, optional
        Explicit chromosome display order along the x-axis. When ``None``,
        chromosomes are sorted naturally (1..22, X, Y, MT).
    chrom_gap : float, optional
        Fixed genomic coordinate gap inserted between adjacent chromosomes.
        Overrides ``chrom_gap_frac`` when specified.
    chrom_gap_frac : float, default 0.015
        Gap between adjacent chromosomes as a fraction of total genome span
        when ``chrom_gap`` is ``None``.
    min_p_clamp : float, default 1e-300
        Lower floor applied to p-values prior to computing ``-log10(p)`` so
        exact zeros remain finite.
    max_neg_log10_p : float, optional
        Optional upper ceiling applied to ``-log10(p)`` values to prevent
        extreme peaks from compressing secondary loci.
    genome_wide_p : float, default 5e-8
        Genome-wide significance threshold used for the primary horizontal
        reference line and significant-variant highlighting.
    suggestive_p : float or None, default 1e-5
        Optional secondary suggestive significance threshold line. Set to
        ``None`` to omit the suggestive line.
    show_thresholds : bool, default True
        Whether to draw horizontal dashed reference lines at ``genome_wide_p``
        and ``suggestive_p``.
    colors : sequence of color-like, optional
        Alternating chromosome palette (hex strings, named colors, or RGB/RGBA
        tuples). Defaults to a colorblind-safe alternating blue/slate pair.
    highlight_significant : bool, default True
        Whether to recolor and enlarge variants passing ``genome_wide_p``.
    highlight_color : color-like or None, optional
        Fill color for genome-wide significant points (hex string, named CSS
        color, or RGB/RGBA tuple). Uses the theme accent color when ``None``.
    marker_size : float, default 12.0
        Marker area in square points for background (non-significant) variants.
    sig_marker_size : float, default 20.0
        Marker area in square points for highlighted genome-wide significant variants.
    alpha : float, default 0.85
        Marker opacity in ``[0, 1]``.
    top_n_labels : int, default 10
        Maximum number of clumped lead-variant labels to annotate when
        ``labels`` is provided.
    label_p_thresh : float, optional
        Maximum p-value eligible for peak annotation. Defaults to
        ``genome_wide_p`` when ``None``.
    clump_window_frac : float, default 0.04
        Minimum fractional horizontal separation between annotated lead peaks
        to suppress overlapping annotations.
    label_fontsize : float, default 7.5
        Font size in points for annotated lead variant labels.
    tick_rotation_x : float, default 0.0
        Counter-clockwise rotation angle in degrees for chromosome x-tick labels.
    title : str, optional
        Axes title applied after plotting.
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    xlim : tuple of (float, float), optional
        Explicit horizontal axis limits ``(xmin, xmax)``.
    ylim : tuple of (float, float), optional
        Explicit vertical axis limits ``(ymin, ymax)``.
    legend : bool or str, optional
        Whether to add a legend, or a location string forwarded to ``ax.legend``.
    legend_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.legend``.

    Returns
    -------
    Axes
        The target axes with the Manhattan layers added.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> chroms = np.repeat([f"chr{i}" for i in range(1, 9)], 120)
    >>> positions = np.tile(np.linspace(1e5, 8e7, 120), 8)
    >>> pvalues = rng.uniform(1e-4, 1.0, size=chroms.size)
    >>> pvalues[180:186] = np.array([2e-9, 4e-11, 8e-13, 3e-10, 6e-9, 1e-8])
    >>> pvalues[650:654] = np.array([7e-9, 1e-10, 9e-9, 2e-8])
    >>> labels = [""] * chroms.size
    >>> labels[182] = "APOE"
    >>> labels[651] = "FTO"
    >>> fig, ax = plt.subplots(figsize=(7.6, 3.4))
    >>> plt.bio.manhattan(
    ...     ax,
    ...     chroms,
    ...     positions,
    ...     pvalues,
    ...     labels=labels,
    ...     title="Lipid Trait GWAS Summary",
    ...     xlabel="Chromosome",
    ...     ylabel=r"Association significance ($-\log_{10} p$)",
    ... )
    >>> fig.save("gwas_manhattan.svg")
    """
    axes_bridge(ax).call_axes(
        "add_manhattan",
        _to_str_list(extract_col(data, chroms)),
        _to_float_1d(extract_col(data, positions), "positions"),
        _to_float_1d(extract_col(data, pvalues), "pvalues"),
        labels=_to_str_list(extract_col(data, labels)) if labels is not None else None,
        chrom_order=[str(c) for c in chrom_order] if chrom_order is not None else None,
        chrom_gap=opt_float(chrom_gap),
        chrom_gap_frac=float(chrom_gap_frac),
        min_p_clamp=float(min_p_clamp),
        max_neg_log10_p=opt_float(max_neg_log10_p),
        genome_wide_p=float(genome_wide_p),
        suggestive_p=opt_float(suggestive_p),
        show_thresholds=bool(show_thresholds),
        colors=coerce_color_list(colors),
        highlight_significant=bool(highlight_significant),
        highlight_color=_coerce_color(highlight_color),
        marker_size=float(marker_size),
        sig_marker_size=float(sig_marker_size),
        alpha=float(alpha),
        top_n_labels=int(top_n_labels),
        label_p_thresh=opt_float(label_p_thresh),
        clump_window_frac=float(clump_window_frac),
        label_fontsize=float(label_fontsize),
        tick_rotation_x=float(tick_rotation_x),
    )
    apply_axes_post(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        xlim=xlim,
        ylim=ylim,
        legend=legend,
        legend_kw=legend_kw,
    )
    return ax


def miami(
    ax: Axes,
    chroms: ArrayLike,
    positions: DataKeyOrArray,
    p_top: object,
    p_bottom: object,
    *,
    chroms_bottom: object = None,
    positions_bottom: object = None,
    labels_top: object = None,
    labels_bottom: object = None,
    data: ArrayLike | DataContainer | None = None,
    chrom_order: Sequence[str | int] | None = None,
    chrom_gap: float | None = None,
    chrom_gap_frac: float = 0.015,
    min_p_clamp: float = 1e-300,
    max_neg_log10_p: float | None = None,
    genome_wide_p: float = 5e-8,
    suggestive_p: float | None = 1e-5,
    show_thresholds: bool = True,
    top_colors: Sequence[object] | None = None,
    bottom_colors: Sequence[object] | None = None,
    highlight_significant: bool = True,
    top_highlight_color: Any = None,
    bottom_highlight_color: Any = None,
    top_label: str | None = None,
    bottom_label: str | None = None,
    marker_size: float = 12.0,
    sig_marker_size: float = 20.0,
    alpha: float = 0.85,
    top_n_labels: int = 10,
    label_p_thresh: float | None = None,
    clump_window_frac: float = 0.04,
    label_fontsize: float = 7.5,
    tick_rotation_x: float = 0.0,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> Axes:
    r"""Plot a mirrored two-trait GWAS Miami diagram.

    Renders two GWAS association profiles back-to-back along a shared genomic
    coordinate axis: the upper panel displays ``+log10(1 / p_top)`` and the
    mirrored lower panel displays ``-log10(1 / p_bottom)``, enabling direct
    visual comparison of shared versus trait-specific loci.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the Miami diagram onto.
    chroms : sequence of str or int, 1D ndarray, or str
        Chromosome labels for the upper trait (or shared across both traits
        when ``chroms_bottom`` is ``None``), or a column name in ``data``.
    positions : array-like of float or str
        Base-pair coordinates for the upper trait (or shared across both traits
        when ``positions_bottom`` is ``None``), or a column name in ``data``.
    p_top : array-like of float or str
        Association p-values in ``(0, 1]`` for the upper trait, or a column
        name in ``data``.
    p_bottom : array-like of float or str
        Association p-values in ``(0, 1]`` for the mirrored lower trait, or a
        column name in ``data``.
    chroms_bottom : sequence of str or int, 1D ndarray, str, or None, optional
        Optional separate chromosome labels for the lower trait when its variant
        set differs from the upper trait; defaults to ``chroms``.
    positions_bottom : array-like of float, str, or None, optional
        Optional separate base-pair positions for the lower trait; defaults to
        ``positions``.
    labels_top : sequence of str, str, or None, optional
        Optional variant or gene labels for annotating significant peaks in the
        upper trait, or a column name in ``data``.
    labels_bottom : sequence of str, str, or None, optional
        Optional variant or gene labels for annotating significant peaks in the
        lower trait, or a column name in ``data``.
    data : Mapping, pandas.DataFrame, polars.DataFrame, or None, optional
        Optional tabular container used to resolve string column names passed
        to ``chroms``, ``positions``, ``p_top``, ``p_bottom``, and label arguments.
    chrom_order : sequence of str or int, optional
        Explicit ordered chromosome sequence along the x-axis.
    chrom_gap : float, optional
        Fixed genomic coordinate gap inserted between adjacent chromosomes.
    chrom_gap_frac : float, default 0.015
        Inter-chromosome gap as a fraction of total genome span when
        ``chrom_gap`` is ``None``.
    min_p_clamp : float, default 1e-300
        Minimum p-value floor applied before taking ``-log10(p)``.
    max_neg_log10_p : float, optional
        Optional symmetric ceiling applied to ``-log10(p)`` in both halves.
    genome_wide_p : float, default 5e-8
        Genome-wide significance threshold drawn in both upper and lower halves.
    suggestive_p : float or None, default 1e-5
        Optional suggestive significance threshold line; set ``None`` to hide.
    show_thresholds : bool, default True
        Whether to draw horizontal significance threshold lines in both halves.
    top_colors : sequence of color-like, optional
        Alternating chromosome palette for the upper trait.
    bottom_colors : sequence of color-like, optional
        Alternating chromosome palette for the lower trait.
    highlight_significant : bool, default True
        Whether to highlight variants reaching ``genome_wide_p``.
    top_highlight_color : color-like or None, optional
        Highlight color for significant upper-trait variants (hex string, named
        color, or RGB/RGBA tuple).
    bottom_highlight_color : color-like or None, optional
        Highlight color for significant lower-trait variants (hex string, named
        color, or RGB/RGBA tuple).
    top_label : str, optional
        Annotation label identifying the upper trait (for example ``"LDL-C"``).
    bottom_label : str, optional
        Annotation label identifying the lower trait (for example ``"HDL-C"``).
    marker_size : float, default 12.0
        Marker area in square points for background variants.
    sig_marker_size : float, default 20.0
        Marker area in square points for significant variants.
    alpha : float, default 0.85
        Marker opacity in ``[0, 1]``.
    top_n_labels : int, default 10
        Maximum number of clumped lead peaks labeled per half.
    label_p_thresh : float, optional
        Maximum p-value eligible for peak labeling; defaults to ``genome_wide_p``.
    clump_window_frac : float, default 0.04
        Fractional horizontal clumping window preventing overlapping peak labels.
    label_fontsize : float, default 7.5
        Font size in points for peak annotations.
    tick_rotation_x : float, default 0.0
        Counter-clockwise rotation angle in degrees for chromosome x-tick labels.
    title : str, optional
        Axes title applied after plotting.
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    xlim : tuple of (float, float), optional
        Explicit horizontal axis limits ``(xmin, xmax)``.
    ylim : tuple of (float, float), optional
        Explicit vertical axis limits ``(ymin, ymax)``.
    legend : bool or str, optional
        Whether to add a legend, or a location string forwarded to ``ax.legend``.
    legend_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.legend``.

    Returns
    -------
    Axes
        The target axes with both mirrored Miami halves added.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> chroms = np.repeat([f"chr{i}" for i in range(1, 7)], 100)
    >>> positions = np.tile(np.linspace(1e5, 6e7, 100), 6)
    >>> p_ldl = rng.uniform(1e-4, 1.0, size=chroms.size)
    >>> p_hdl = rng.uniform(1e-4, 1.0, size=chroms.size)
    >>> p_ldl[140:144] = np.array([3e-9, 1e-12, 4e-10, 8e-9])
    >>> p_hdl[140:144] = np.array([2e-8, 5e-11, 1e-9, 6e-9])
    >>> p_hdl[430:433] = np.array([1e-10, 4e-12, 2e-9])
    >>> labels_top = [""] * chroms.size
    >>> labels_bot = [""] * chroms.size
    >>> labels_top[141] = "PCSK9"
    >>> labels_bot[431] = "CETP"
    >>> fig, ax = plt.subplots(figsize=(7.6, 4.2))
    >>> plt.bio.miami(
    ...     ax,
    ...     chroms,
    ...     positions,
    ...     p_ldl,
    ...     p_hdl,
    ...     labels_top=labels_top,
    ...     labels_bottom=labels_bot,
    ...     top_label="LDL-C",
    ...     bottom_label="HDL-C",
    ...     title="Mirrored Lipid GWAS Comparison",
    ...     ylabel=r"Signed significance ($\pm\log_{10} p$)",
    ... )
    >>> fig.save("gwas_miami.svg")
    """
    ct_list = _to_str_list(extract_col(data, chroms))
    pt_arr = _to_float_1d(extract_col(data, positions), "positions")

    axes_bridge(ax).call_axes(
        "add_miami",
        ct_list,
        pt_arr,
        _to_float_1d(extract_col(data, p_top), "p_top"),
        _to_str_list(extract_col(data, chroms_bottom))
        if chroms_bottom is not None
        else ct_list,
        _to_float_1d(extract_col(data, positions_bottom), "positions_bottom")
        if positions_bottom is not None
        else pt_arr,
        _to_float_1d(extract_col(data, p_bottom), "p_bottom"),
        labels_top=_to_str_list(extract_col(data, labels_top))
        if labels_top is not None
        else None,
        labels_bottom=_to_str_list(extract_col(data, labels_bottom))
        if labels_bottom is not None
        else None,
        chrom_order=[str(c) for c in chrom_order] if chrom_order is not None else None,
        chrom_gap=opt_float(chrom_gap),
        chrom_gap_frac=float(chrom_gap_frac),
        min_p_clamp=float(min_p_clamp),
        max_neg_log10_p=opt_float(max_neg_log10_p),
        genome_wide_p=float(genome_wide_p),
        suggestive_p=opt_float(suggestive_p),
        show_thresholds=bool(show_thresholds),
        top_colors=coerce_color_list(top_colors),
        bottom_colors=coerce_color_list(bottom_colors),
        highlight_significant=bool(highlight_significant),
        top_highlight_color=_coerce_color(top_highlight_color),
        bottom_highlight_color=_coerce_color(bottom_highlight_color),
        top_label=opt_str(top_label),
        bottom_label=opt_str(bottom_label),
        marker_size=float(marker_size),
        sig_marker_size=float(sig_marker_size),
        alpha=float(alpha),
        top_n_labels=int(top_n_labels),
        label_p_thresh=opt_float(label_p_thresh),
        clump_window_frac=float(clump_window_frac),
        label_fontsize=float(label_fontsize),
        tick_rotation_x=float(tick_rotation_x),
    )
    apply_axes_post(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        xlim=xlim,
        ylim=ylim,
        legend=legend,
        legend_kw=legend_kw,
    )
    return ax
