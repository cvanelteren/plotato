"""Genomics and omics visualization helpers for Plotato.

Provides NumPy-, Pandas-, and Polars-friendly Python wrappers over the
pure-Rust genomics primitives in ``plotato._plotato`` and ``FigureHandle``:
:func:`manhattan`, :func:`miami`, :func:`dotplot`, :func:`upset`,
:func:`gene_track`, and :func:`seqlogo`.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..axes import Axes, Mappable
from ..colors import resolve_cmap_name
from ..data import _is_pandas_dataframe, _is_polars_dataframe
from ..figure import Figure, subplots
from ._common import (
    FigureResultMixin,
    apply_axes_post,
    coerce_color_list,
    column_to_list,
    extract_col,
    is_missing,
    normalize_color_str as _coerce_color,
    opt_float,
    opt_int,
    opt_str,
    pandas_non_range_index_labels,
    pick_col,
    to_float_1d as _common_to_float_1d,
    unwrap_container,
)

__all__ = [
    "UpSetIntersection",
    "UpSetResult",
    "dotplot",
    "gene_track",
    "manhattan",
    "miami",
    "seqlogo",
    "upset",
]

_UpSetSortInput = Literal[
    "cardinality",
    "frequency",
    "freq",
    "count",
    "size",
    "degree",
    "degree_asc",
    "asc",
    "degree_desc",
    "degreedesc",
    "desc",
]

_UPSET_SORT_MAP: dict[str, str] = {
    "cardinality": "frequency",
    "frequency": "frequency",
    "freq": "frequency",
    "count": "frequency",
    "size": "frequency",
    "degree": "degree",
    "degree_asc": "degree",
    "asc": "degree",
    "degree_desc": "degree_desc",
    "degreedesc": "degree_desc",
    "desc": "degree_desc",
}


@dataclass(frozen=True)
class UpSetIntersection:
    """Single exclusive set intersection entry from an UpSet decomposition.

    Parameters
    ----------
    mask : int
        Bitmask encoding active set membership, where bit ``i`` (``1 << i``)
        indicates inclusion in ``set_names[i]``.
    count : int
        Number of items belonging exclusively to this set combination.
    degree : int
        Number of sets participating in this intersection (popcount of ``mask``).
    member_sets : tuple of int
        Zero-based indices of the active sets in this intersection.
    set_names : tuple of str
        Names of the active sets corresponding to ``member_sets``.

    Examples
    --------
    >>> import plotato as plt
    >>> gene_sets = {
    ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "KRAS", "CDK2"},
    ...     "ATAC-seq Peaks": {"TP53", "MYC", "EGFR", "SOX2", "CDK2"},
    ...     "CRISPR Essential": {"TP53", "MYC", "CDK2", "RB1", "MDM2"},
    ... }
    >>> res = plt.upset(gene_sets, min_subset_size=1)
    >>> top = res.intersections[0]
    >>> assert top.count >= 1 and top.degree == len(top.set_names)
    """

    mask: int
    count: int
    degree: int
    member_sets: tuple[int, ...]
    set_names: tuple[str, ...]


@dataclass
class UpSetResult(FigureResultMixin):
    """Container returned by :func:`upset` holding the figure, axes, and intersection counts.

    Parameters
    ----------
    fig : Figure
        Parent Plotato figure containing the synchronized UpSet panels.
    bars_ax : Axes
        Top panel axes displaying exclusive intersection cardinality bars.
    matrix_ax : Axes
        Bottom-right axes displaying the set-membership dot matrix and connectors.
    set_sizes_ax : Axes or None
        Bottom-left horizontal bar axes showing total set sizes, or ``None``
        when ``show_set_sizes=False``.
    set_names : list of str
        Ordered list of set labels rendered along the matrix rows.
    set_sizes : list of int
        Total item count for each set in ``set_names``.
    intersections : list of UpSetIntersection
        Filtered and sorted exclusive intersections rendered as matrix columns.

    Examples
    --------
    >>> import plotato as plt
    >>> gene_sets = {
    ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "KRAS", "CDK2"},
    ...     "ATAC-seq Peaks": {"TP53", "MYC", "EGFR", "SOX2", "CDK2"},
    ...     "CRISPR Essential": {"TP53", "MYC", "CDK2", "RB1", "MDM2"},
    ... }
    >>> res = plt.upset(gene_sets, title="Multi-Omics Target Overlap")
    >>> res.format(suptitle="Multi-Omics Target Overlap (3 Assays)")
    >>> assert len(res.axes) == 3 and len(res.intersections) >= 1
    """

    fig: Figure
    bars_ax: Axes
    matrix_ax: Axes
    set_sizes_ax: Axes | None
    set_names: list[str]
    set_sizes: list[int]
    intersections: list[UpSetIntersection]

    @property
    def axes(self) -> tuple[Axes, ...]:
        """Active subplot axes in creation order (``bars_ax``, optional ``set_sizes_ax``, ``matrix_ax``)."""
        if self.set_sizes_ax is not None:
            return (self.bars_ax, self.set_sizes_ax, self.matrix_ax)
        return (self.bars_ax, self.matrix_ax)

    def format(self, **kwargs: Any) -> UpSetResult:
        """Forward figure-level formatting options to :attr:`fig`.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded directly to :meth:`Figure.format`, such as
            ``suptitle``, ``abc``, ``facecolor``, or spacing overrides.

        Returns
        -------
        UpSetResult
            This ``UpSetResult`` instance for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> assays = {
        ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "CDK2"},
        ...     "ATAC-seq": {"TP53", "MYC", "SOX2", "CDK2"},
        ...     "CRISPR": {"TP53", "MYC", "RB1", "CDK2"},
        ... }
        >>> res = plt.upset(assays).format(suptitle="Assay Intersection Summary")
        >>> res.fig.save("upset_formatted.svg")
        """
        self.fig.format(**kwargs)
        return self

    def to_json(self) -> str:
        """Serialize the underlying figure specification as a JSON string.

        Returns
        -------
        str
            Plotato scene-specification JSON for :attr:`fig`.

        Examples
        --------
        >>> import plotato as plt
        >>> assays = {
        ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "CDK2"},
        ...     "ATAC-seq": {"TP53", "MYC", "SOX2", "CDK2"},
        ...     "CRISPR": {"TP53", "MYC", "RB1", "CDK2"},
        ... }
        >>> res = plt.upset(assays)
        >>> spec_json = res.to_json()
        >>> assert '"axes"' in spec_json
        """
        return self.fig.to_json()

    def __repr__(self) -> str:
        return (
            f"UpSetResult(n_sets={len(self.set_names)}, "
            f"n_intersections={len(self.intersections)})"
        )


def _is_df(obj: Any) -> bool:
    return _is_pandas_dataframe(obj) or _is_polars_dataframe(obj)


def _to_float_1d(val: Any, name: str = "values") -> np.ndarray:
    return _common_to_float_1d(val, name=name, allow_none_empty=True)


def _to_str_list(val: Any) -> list[str]:
    obj = unwrap_container(val, unwrap_pint=True)
    if isinstance(obj, (str, bytes)):
        items: list[Any] = [obj]
    else:
        try:
            items = column_to_list(obj)
        except TypeError:
            items = np.atleast_1d(np.asarray(obj)).ravel().tolist()
    out: list[str] = []
    for item in items:
        if is_missing(item):
            out.append("")
        elif isinstance(item, bytes):
            out.append(item.decode("utf-8", errors="replace"))
        else:
            out.append(str(item))
    return out


def _to_float_2d_or_1d(val: Any, name: str = "matrix") -> np.ndarray:
    obj = unwrap_container(val, unwrap_pint=True)
    if hasattr(obj, "to_numpy") and callable(obj.to_numpy) and _is_df(obj):
        try:
            np_arr = np.asarray(obj.to_numpy())
        except TypeError:
            np_arr = np.asarray(obj.to_numpy(zero_copy_only=False))
    elif hasattr(obj, "values") and not isinstance(obj, Mapping):
        np_arr = np.asarray(obj.values)
    else:
        np_arr = np.asarray(obj)

    if np_arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be a 1D or 2D array, got {np_arr.ndim}D")
    if np_arr.size == 0:
        return np.empty(np_arr.shape, dtype=np.float64)
    if np.issubdtype(np_arr.dtype, np.number) or np_arr.dtype == np.bool_:
        return np.ascontiguousarray(np_arr, dtype=np.float64)

    flat = np_arr.ravel().tolist()
    cleaned = np.empty(len(flat), dtype=np.float64)
    for idx, item in enumerate(flat):
        if is_missing(item):
            cleaned[idx] = np.nan
        else:
            try:
                cleaned[idx] = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name}: non-numeric entry {item!r} at flat index {idx}"
                ) from exc
    return np.ascontiguousarray(cleaned.reshape(np_arr.shape), dtype=np.float64)


def _resolve_cmap(ax: Axes, cmap: Any, cmap_kw: Mapping[str, Any] | None = None) -> str:
    reg_fn = getattr(ax, "_register_cmap", None)
    if callable(reg_fn):
        return str(reg_fn(cmap, cmap_kw=dict(cmap_kw) if cmap_kw else None))
    return resolve_cmap_name(cmap) or "Viridis"


def _normalize_strand(strand: str | int) -> str:
    if isinstance(strand, (int, np.integer)) and not isinstance(strand, bool):
        val = int(strand)
        return "+" if val > 0 else ("-" if val < 0 else ".")
    return str(strand)


def _is_polars_string_dtype(dtype: Any) -> bool:
    s = str(dtype).lower()
    return any(tok in s for tok in ("str", "utf8", "categorical", "enum"))


# ---------------------------------------------------------------------------
# 1 & 2. Manhattan and Miami Plots
# ---------------------------------------------------------------------------


def manhattan(
    ax: Axes,
    chroms: Any,
    positions: Any,
    pvalues: Any,
    *,
    labels: Any = None,
    data: Any = None,
    chrom_order: Sequence[str | int] | None = None,
    chrom_gap: float | None = None,
    chrom_gap_frac: float = 0.015,
    min_p_clamp: float = 1e-300,
    max_neg_log10_p: float | None = None,
    genome_wide_p: float = 5e-8,
    suggestive_p: float | None = 1e-5,
    show_thresholds: bool = True,
    colors: Sequence[Any] | None = None,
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
    legend_kw: Mapping[str, Any] | None = None,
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
    ax._handle.add_manhattan(
        ax._id,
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
    chroms: Any,
    positions: Any,
    p_top: Any,
    p_bottom: Any,
    *,
    chroms_bottom: Any = None,
    positions_bottom: Any = None,
    labels_top: Any = None,
    labels_bottom: Any = None,
    data: Any = None,
    chrom_order: Sequence[str | int] | None = None,
    chrom_gap: float | None = None,
    chrom_gap_frac: float = 0.015,
    min_p_clamp: float = 1e-300,
    max_neg_log10_p: float | None = None,
    genome_wide_p: float = 5e-8,
    suggestive_p: float | None = 1e-5,
    show_thresholds: bool = True,
    top_colors: Sequence[Any] | None = None,
    bottom_colors: Sequence[Any] | None = None,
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
    legend_kw: Mapping[str, Any] | None = None,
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

    ax._handle.add_miami(
        ax._id,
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


# ---------------------------------------------------------------------------
# 3. Single-Cell RNA-seq Marker Dot Plot
# ---------------------------------------------------------------------------


def _extract_dotplot_matrix(
    obj: Any,
    name: str,
    groups: Sequence[str] | None,
    genes: Sequence[str] | None,
) -> tuple[np.ndarray, list[str] | None, list[str] | None]:
    raw = unwrap_container(obj, unwrap_pint=True)
    if _is_pandas_dataframe(raw):
        return (
            _to_float_2d_or_1d(raw, name),
            [str(g) for g in raw.index.tolist()] if groups is None else None,
            [str(g) for g in raw.columns.tolist()] if genes is None else None,
        )
    if _is_polars_dataframe(raw):
        cols = list(raw.columns)
        dtypes = getattr(raw, "dtypes", None)
        if (
            groups is None
            and len(cols) >= 2
            and dtypes is not None
            and _is_polars_string_dtype(dtypes[0])
        ):
            sub = raw.select(cols[1:]) if hasattr(raw, "select") else raw[:, 1:]
            return (
                _to_float_2d_or_1d(sub, name),
                _to_str_list(raw.get_column(cols[0])),
                [str(c) for c in cols[1:]] if genes is None else None,
            )
        return (
            _to_float_2d_or_1d(raw, name),
            None,
            [str(c) for c in cols] if genes is None else None,
        )
    return _to_float_2d_or_1d(raw, name), None, None


def dotplot(
    ax: Axes,
    pct_expressed: Any,
    mean_expr: Any,
    *,
    genes: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    cmap: Any = "Viridis",
    cmap_kw: Mapping[str, Any] | None = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    min_dot_size: float = 8.0,
    max_dot_size: float = 220.0,
    min_pct_threshold: float = 0.0,
    edgecolor: Any = None,
    edgewidth: float = 0.55,
    alpha: float = 0.95,
    show_grid: bool = True,
    gene_label_rotation: float = 45.0,
    label: str | None = None,
    colorbar: bool | str | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    cbar_label: str | None = "Mean expression",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> Mappable:
    r"""Plot a single-cell RNA-seq marker dot plot returning a :class:`Mappable`.

    Encodes the fraction of cells expressing each marker gene as dot area and
    the mean expression intensity as dot color across cell types or clusters.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the dot plot onto.
    pct_expressed : 2D ndarray, 1D ndarray, pandas.DataFrame, or polars.DataFrame
        Percentage of expressing cells in ``[0, 100]`` with shape
        ``(n_groups, n_genes)`` (or a flattened 1D array of length
        ``len(groups) * len(genes)``). For pandas DataFrames, row index labels
        supply ``groups`` and column names supply ``genes`` when omitted; for
        Polars DataFrames, a leading string column is interpreted as ``groups``.
    mean_expr : 2D ndarray, 1D ndarray, pandas.DataFrame, or polars.DataFrame
        Mean expression values matching the shape of ``pct_expressed``
        (``(n_groups, n_genes)`` or flattened 1D array), mapped to marker color.
    genes : sequence of str, optional
        Ordered marker gene names along the x-axis. Inferred from DataFrame
        columns when omitted, or generated as ``Gene 0``, ``Gene 1``, etc.
    groups : sequence of str, optional
        Ordered cell-type or cluster names along the y-axis. Inferred from
        DataFrame row index or leading string column when omitted.
    cmap : str or Colormap, default 'Viridis'
        Colormap name or Plotato colormap object mapping ``mean_expr`` to fill color.
    cmap_kw : Mapping of str to Any, optional
        Keyword arguments forwarded when constructing or registering ``cmap``.
    norm : Normalize or None, optional
        Optional Plotato color normalization object (for example
        ``CenteredNorm`` or ``DivergingNorm``) applied to ``mean_expr``.
    vmin : float, optional
        Lower data bound for color scaling. Defaults to the minimum finite
        displayed ``mean_expr`` value.
    vmax : float, optional
        Upper data bound for color scaling. Defaults to the maximum finite
        displayed ``mean_expr`` value.
    min_dot_size : float, default 8.0
        Minimum marker area in square points for dots at ``min_pct_threshold``.
    max_dot_size : float, default 220.0
        Maximum marker area in square points for dots at 100% expression.
    min_pct_threshold : float, default 0.0
        Minimum expression percentage required to draw a dot; entries below
        this threshold are suppressed.
    edgecolor : color-like or None, optional
        Marker outline color (hex string, named CSS color, or RGB/RGBA tuple).
    edgewidth : float, default 0.55
        Marker outline stroke width in points.
    alpha : float, default 0.95
        Marker fill opacity in ``[0, 1]``.
    show_grid : bool, default True
        Whether to display subtle alignment grid lines behind the dot matrix.
    gene_label_rotation : float, default 45.0
        Counter-clockwise rotation angle in degrees for gene labels along the x-axis.
    label : str, optional
        Series label registered for legend construction.
    colorbar : bool or str, optional
        Whether to attach a colorbar automatically, or a placement string
        (``'r'``, ``'b'``, ``'t'``, ``'l'``) forwarded as ``loc``.
    colorbar_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.colorbar``.
    cbar_label : str or None, default 'Mean expression'
        Default title applied to the attached colorbar.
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

    Returns
    -------
    Mappable
        Color-mapped handle referencing the rendered dot matrix, suitable for
        passing to ``ax.colorbar`` or ``fig.colorbar``.

    Raises
    ------
    ValueError
        If ``pct_expressed`` and ``mean_expr`` shapes disagree, or if ``groups``
        or ``genes`` lengths do not match the matrix dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(11)
    >>> cell_types = ["CD4 T", "CD8 T", "B cell", "NK", "Monocyte"]
    >>> markers = ["CD3D", "CD8A", "MS4A1", "NKG7", "LYZ", "HLA-DRA"]
    >>> pct = np.array([
    ...     [92, 12, 3, 8, 5, 18],
    ...     [88, 86, 2, 34, 4, 15],
    ...     [4, 2, 95, 3, 6, 91],
    ...     [15, 28, 2, 96, 7, 12],
    ...     [6, 3, 5, 9, 94, 88],
    ... ], dtype=float)
    >>> expr = np.clip(pct / 35.0 + rng.normal(0.0, 0.15, size=pct.shape), 0.0, 3.2)
    >>> fig, ax = plt.subplots(figsize=(6.4, 3.8))
    >>> plt.bio.dotplot(
    ...     ax,
    ...     pct,
    ...     expr,
    ...     genes=markers,
    ...     groups=cell_types,
    ...     cmap="Magma",
    ...     colorbar="r",
    ...     cbar_label=r"Mean $\log(1 + \mathrm{CPM})$",
    ...     title="PBMC Lineage Marker Expression",
    ... )
    >>> fig.save("scrna_dotplot.svg")
    """
    pct_arr, pct_groups, pct_genes = _extract_dotplot_matrix(
        pct_expressed, "pct_expressed", groups, genes
    )
    mean_arr, mean_groups, mean_genes = _extract_dotplot_matrix(
        mean_expr, "mean_expr", groups, genes
    )
    if pct_arr.shape != mean_arr.shape:
        raise ValueError(
            f"dotplot: pct_expressed shape {pct_arr.shape} != mean_expr shape {mean_arr.shape}"
        )

    eff_groups_src = (
        groups
        if groups is not None
        else (pct_groups if pct_groups is not None else mean_groups)
    )
    eff_genes_src = (
        genes
        if genes is not None
        else (pct_genes if pct_genes is not None else mean_genes)
    )

    if pct_arr.ndim == 2:
        n_groups, n_genes = pct_arr.shape
        eff_groups = (
            [str(g) for g in eff_groups_src]
            if eff_groups_src is not None
            else [f"Group {i}" for i in range(n_groups)]
        )
        eff_genes = (
            [str(g) for g in eff_genes_src]
            if eff_genes_src is not None
            else [f"Gene {j}" for j in range(n_genes)]
        )
        if len(eff_groups) != n_groups:
            raise ValueError(
                f"dotplot: groups length ({len(eff_groups)}) != matrix rows ({n_groups})"
            )
        if len(eff_genes) != n_genes:
            raise ValueError(
                f"dotplot: genes length ({len(eff_genes)}) != matrix cols ({n_genes})"
            )
    else:
        if eff_groups_src is None or eff_genes_src is None:
            raise ValueError(
                "dotplot: both 'groups' and 'genes' must be provided when passing 1D arrays"
            )
        eff_groups = [str(g) for g in eff_groups_src]
        eff_genes = [str(g) for g in eff_genes_src]
        expected = len(eff_groups) * len(eff_genes)
        if pct_arr.size != expected:
            raise ValueError(
                f"dotplot: flat array length ({pct_arr.size}) != len(groups)*len(genes) ({expected})"
            )

    resolved_cmap = _resolve_cmap(ax, cmap, cmap_kw=cmap_kw)
    eff_norm = norm.to_plotato_spec() if hasattr(norm, "to_plotato_spec") else norm

    ax._handle.add_scrna_dotplot(
        ax._id,
        eff_groups,
        eff_genes,
        pct_arr,
        mean_arr,
        colormap=resolved_cmap,
        color_norm=eff_norm,
        vmin=opt_float(vmin),
        vmax=opt_float(vmax),
        min_dot_size=float(min_dot_size),
        max_dot_size=float(max_dot_size),
        min_pct_threshold=float(min_pct_threshold),
        edgecolor=_coerce_color(edgecolor),
        edgewidth=float(edgewidth),
        alpha=float(alpha),
        show_grid=bool(show_grid),
        gene_label_rotation=float(gene_label_rotation),
        label=opt_str(label),
    )

    pct_flat, mean_flat = pct_arr.ravel(), mean_arr.ravel()
    valid = (
        np.isfinite(pct_flat)
        & np.isfinite(mean_flat)
        & (np.clip(pct_flat, 0.0, 100.0) >= float(min_pct_threshold))
    )
    if np.any(valid):
        vals = mean_flat[valid]
        eff_vmin = float(vmin) if vmin is not None else float(np.min(vals))
        eff_vmax = float(vmax) if vmax is not None else float(np.max(vals))
        if abs(eff_vmax - eff_vmin) < 1e-12:
            eff_vmax = eff_vmin + 1.0
    else:
        eff_vmin = float(vmin) if vmin is not None else 0.0
        eff_vmax = float(vmax) if vmax is not None else 1.0

    mappable = Mappable(
        colormap=resolved_cmap,
        vmin=eff_vmin,
        vmax=eff_vmax,
        axes_id=ax._id,
        norm=norm,
        cbar_label=cbar_label,
        array=mean_arr,
    )
    ax._last_mappable = mappable

    apply_axes_post(ax, title=title, xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim)

    want_cb = (
        (True if isinstance(colorbar, str) else bool(colorbar))
        if colorbar is not None
        else (colorbar_kw is not None)
    )
    if want_cb:
        cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
        if isinstance(colorbar, str):
            cb_kw.setdefault("loc", colorbar)
        if "label" not in cb_kw and cbar_label is not None:
            cb_kw["label"] = cbar_label
        ax.colorbar(mappable, **cb_kw)

    return mappable


# ---------------------------------------------------------------------------
# 4. UpSet Intersection Panels
# ---------------------------------------------------------------------------


def _indicator_matrix_to_masks(arr: np.ndarray) -> list[int]:
    n_rows, n_cols = arr.shape
    is_bool = arr.dtype == np.bool_
    masks = [0] * n_rows
    for r in range(n_rows):
        m = 0
        for c in range(n_cols):
            val = arr[r, c]
            if bool(val) if is_bool else (not is_missing(val) and bool(val)):
                m |= 1 << c
        masks[r] = m
    return masks


def _parse_upset_memberships(
    memberships: Any, set_names: Sequence[str] | None
) -> tuple[list[str], list[int] | None, list[list[str]] | None]:
    src = unwrap_container(memberships, unwrap_pint=True)

    if isinstance(src, Mapping):
        names = [str(k) for k in src]
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        item_masks: dict[Hashable, int] = {}
        for s_idx, elements in enumerate(src.values()):
            bit = 1 << s_idx
            for el in elements:
                if not is_missing(el):
                    item_masks[el] = item_masks.get(el, 0) | bit
        return names, list(item_masks.values()), None

    if _is_df(src):
        names = (
            [str(s) for s in set_names]
            if set_names is not None
            else [str(c) for c in src.columns]
        )
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        try:
            np_arr = np.asarray(src.to_numpy())
        except TypeError:
            np_arr = np.asarray(src.to_numpy(zero_copy_only=False))
        if np_arr.ndim != 2 or np_arr.shape[1] != len(names):
            raise ValueError(
                f"upset: indicator matrix shape {np_arr.shape} does not match {len(names)} set names"
            )
        return names, _indicator_matrix_to_masks(np_arr), None

    if hasattr(src, "index") and hasattr(getattr(src, "index", None), "levels"):
        idx = src.index
        names = (
            [str(s) for s in set_names]
            if set_names is not None
            else [
                str(n) if n is not None else f"Set {i}" for i, n in enumerate(idx.names)
            ]
        )
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        masks: list[int] = []
        for tup, val in zip(idx.tolist(), np.asarray(src.to_numpy()).tolist()):
            tup = tup if isinstance(tup, tuple) else (tup,)
            mask = sum(
                1 << bit_i
                for bit_i, flag in enumerate(tup)
                if not is_missing(flag) and bool(flag)
            )
            if is_missing(val) or isinstance(val, bool):
                rep = 1 if (not is_missing(val) and bool(val)) else 0
            else:
                rep = max(0, round(float(val)))
            masks.extend([mask] * rep)
        return names, masks, None

    if isinstance(src, np.ndarray) and src.ndim == 2:
        n_sets = src.shape[1]
        names = (
            [str(s) for s in set_names]
            if set_names is not None
            else [f"Set {i}" for i in range(n_sets)]
        )
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        if len(names) != n_sets:
            raise ValueError(
                f"upset: set_names length ({len(names)}) != indicator columns ({n_sets})"
            )
        return names, _indicator_matrix_to_masks(src), None

    seq = list(src) if not isinstance(src, (str, bytes)) else []
    if not seq:
        return ([str(s) for s in set_names] if set_names is not None else []), [], None

    if set_names is not None:
        names = [str(s) for s in set_names]
        if len(names) > 64:
            raise ValueError(f"upset supports at most 64 sets, got {len(names)}")
        if all(
            isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in seq
        ):
            return names, [int(x) for x in seq], None
        if len(seq) == len(names) and all(
            isinstance(x, Iterable) and not isinstance(x, (str, bytes)) for x in seq
        ):
            return (
                names,
                None,
                [[str(el) for el in grp if not is_missing(el)] for grp in seq],
            )

    seen_names: list[str] = []
    name_to_bit: dict[str, int] = {}
    if set_names is not None:
        for nm in set_names:
            s_nm = str(nm)
            if s_nm not in name_to_bit:
                name_to_bit[s_nm] = len(seen_names)
                seen_names.append(s_nm)

    masks_out: list[int] = []
    for entry in seq:
        if entry is None:
            masks_out.append(0)
            continue
        if isinstance(entry, (str, bytes)):
            entry_items: Iterable[Any] = [entry]
        elif isinstance(entry, Iterable):
            entry_items = entry
        else:
            raise TypeError(
                f"upset: each membership entry must be an iterable of set names, got {type(entry).__name__}"
            )
        mask = 0
        for raw_nm in entry_items:
            if is_missing(raw_nm):
                continue
            s_nm = (
                raw_nm.decode("utf-8", errors="replace")
                if isinstance(raw_nm, bytes)
                else str(raw_nm)
            )
            if not s_nm:
                continue
            if s_nm not in name_to_bit:
                if set_names is not None:
                    continue
                if len(seen_names) >= 64:
                    raise ValueError("upset supports at most 64 distinct sets")
                name_to_bit[s_nm] = len(seen_names)
                seen_names.append(s_nm)
            mask |= 1 << name_to_bit[s_nm]
        masks_out.append(mask)

    return seen_names, masks_out, None


def upset(
    memberships: Any,
    *,
    set_names: Sequence[str] | None = None,
    sort_by: _UpSetSortInput = "cardinality",
    min_subset_size: int = 1,
    min_degree: int = 1,
    max_subsets: int | None = 20,
    figsize: tuple[float, float] | None = None,
    fig: Figure | None = None,
    theme: str | None = None,
    dpi: float | None = None,
    show_set_sizes: bool = True,
    width_ratios: tuple[float, float] | Sequence[float] | None = None,
    height_ratios: tuple[float, float] | Sequence[float] | None = None,
    wspace: float | str | None = None,
    hspace: float | str | None = 0.5,
    bar_color: Any = None,
    set_size_color: Any = None,
    active_dot_color: Any = None,
    inactive_dot_color: Any = None,
    stripe_color: Any = None,
    stripe_alpha: float = 0.08,
    dot_size: float = 52.0,
    connector_linewidth: float = 2.0,
    bar_width: float = 0.62,
    show_counts: bool = True,
    count_fontsize: float = 7.5,
    invert_set_size_x: bool = True,
    show_set_labels_on_matrix: bool = True,
    show_set_labels_on_bars: bool = False,
    title: str | None = None,
) -> UpSetResult:
    """Create a synchronized multi-panel UpSet set-intersection diagram.

    Plots exclusive intersection cardinalities (top bar panel), a binary
    set-membership dot matrix with vertical connectors (bottom-right), and
    optional horizontal set-size bars (bottom-left) aligned on shared
    categorical coordinates.

    Parameters
    ----------
    memberships : dict, DataFrame, Series, ndarray, or sequence
        Set-membership data in any of 7 supported formats (capped at 64 sets):

        1. ``Mapping[str, Iterable[Hashable]]`` mapping each set name to its
           collection of elements, for example
           ``{"RNA-seq": {"TP53", "BRCA1"}, "ATAC-seq": {"TP53", "MYC"}}``.
        2. 2D boolean or 0/1 DataFrame (pandas or Polars) of shape
           ``(n_items, n_sets)``; column names supply set labels unless
           ``set_names`` is provided.
        3. MultiIndex-indexed Series of intersection counts (``upsetplot``
           convention), where boolean MultiIndex levels indicate set membership
           and Series values give non-negative intersection counts.
        4. 2D NumPy ``ndarray`` of shape ``(n_items, n_sets)`` with boolean or
           0/1 entries (uses ``set_names`` or defaults to ``"Set 0"``, ...).
        5. 1D sequence of integer bitmasks where bit ``i`` (``1 << i``) marks
           membership in ``set_names[i]``; requires ``set_names``.
        6. Sequence of per-set element iterables aligned with ``set_names``
           (``len(memberships) == len(set_names)``); requires ``set_names``.
        7. Sequence of per-item set-name iterables, for example
           ``[["RNA-seq", "ATAC-seq"], ["ATAC-seq"], None]`` where ``None`` or
           an empty iterable denotes an element in zero sets.
    set_names : sequence of str, optional
        Explicit ordered set labels. Required for integer bitmask and
        per-set-iterable inputs; overrides DataFrame column names or MultiIndex
        level names when provided.
    sort_by : {'cardinality', 'frequency', 'degree', 'degree_desc'}, default 'cardinality'
        Ordering rule for intersection columns along the x-axis. Aliases
        ``'freq'``, ``'count'``, ``'size'`` map to ``'frequency'`` (descending
        intersection count); ``'degree_asc'``/``'asc'`` map to ``'degree'``;
        ``'degreedesc'``/``'desc'`` map to ``'degree_desc'``.
    min_subset_size : int, default 1
        Drop exclusive intersections containing fewer than this many elements.
    min_degree : int, default 1
        Minimum number of active sets required for an intersection column to
        be displayed.
    max_subsets : int or None, default 20
        Maximum number of intersection columns to render after sorting
        (``None`` displays every qualifying intersection).
    figsize : tuple of (float, float), optional
        Figure width and height in inches. Defaults to ``(8.4, 4.8)`` when
        ``show_set_sizes=True`` and ``(6.8, 4.8)`` otherwise.
    fig : Figure, optional
        Existing Plotato :class:`Figure` to populate instead of creating a new
        figure.
    theme : str, optional
        Named Plotato theme applied to the newly created figure.
    dpi : float, optional
        Resolution in dots per inch for raster exports of the created figure.
    show_set_sizes : bool, default True
        Whether to include the bottom-left horizontal bar panel showing total
        cardinality of each set.
    width_ratios : sequence of float, optional
        Two-element horizontal panel ratio ``(set_sizes_width, matrix_width)``
        when ``show_set_sizes=True``. Defaults to ``[1.0, 2.7]``.
    height_ratios : sequence of float, optional
        Two-element vertical panel ratio ``(bars_height, matrix_height)``.
        Defaults to ``[1.65, 1.0]``.
    wspace : float or str, optional
        Horizontal spacing between the set-sizes panel and matrix panel.
    hspace : float or str, default 0.5
        Vertical spacing between the intersection bar panel and dot matrix.
    bar_color : color-like or None, optional
        Fill color for intersection cardinality bars (hex string, named CSS
        color, or RGB/RGBA tuple).
    set_size_color : color-like or None, optional
        Fill color for horizontal set-size bars (hex string, named CSS color,
        or RGB/RGBA tuple).
    active_dot_color : color-like or None, optional
        Fill color for active membership dots and vertical connector segments
        (hex string, named CSS color, or RGB/RGBA tuple).
    inactive_dot_color : color-like or None, optional
        Fill color for inactive (unselected) matrix dots (hex string, named CSS
        color, or RGB/RGBA tuple).
    stripe_color : color-like or None, optional
        Alternating row-shading color behind the dot matrix (hex string, named
        CSS color, or RGB/RGBA tuple).
    stripe_alpha : float, default 0.08
        Opacity in ``[0, 1]`` for alternating row stripes in the dot matrix.
    dot_size : float, default 52.0
        Area in square points of matrix membership dots.
    connector_linewidth : float, default 2.0
        Stroke width in points of vertical lines connecting active dots in each
        intersection column.
    bar_width : float, default 0.62
        Relative bar width in ``(0, 1]`` for both intersection and set-size bars.
    show_counts : bool, default True
        Whether to print numeric cardinality labels above each intersection bar.
    count_fontsize : float, default 7.5
        Font size in points for cardinality bar annotations.
    invert_set_size_x : bool, default True
        Whether to point set-size bars leftward toward the dot matrix (classic
        UpSet orientation).
    show_set_labels_on_matrix : bool, default True
        Whether to show set names along the dot-matrix y-axis.
    show_set_labels_on_bars : bool, default False
        Whether to show set names along the horizontal set-size bar y-axis.
    title : str, optional
        Figure suptitle placed above the UpSet panels.

    Returns
    -------
    UpSetResult
        Result container exposing ``fig``, ``bars_ax``, ``matrix_ax``,
        ``set_sizes_ax``, ``set_names``, ``set_sizes``, and ``intersections``.

    Raises
    ------
    ValueError
        If ``sort_by`` is unrecognized, more than 64 sets are provided, or
        matrix dimensions do not match ``set_names``.
    TypeError
        If a per-item membership sequence contains non-iterable entries.

    Examples
    --------
    >>> import plotato as plt
    >>> gene_sets = {
    ...     "RNA-seq DE": {"TP53", "BRCA1", "MYC", "EGFR", "KRAS", "CDK2", "MDM2", "RB1"},
    ...     "ATAC-seq Peaks": {"TP53", "MYC", "EGFR", "SOX2", "NANOG", "CDK2", "KLF4"},
    ...     "ChIP-seq H3K27ac": {"TP53", "MYC", "SOX2", "NANOG", "BRCA1", "EP300"},
    ...     "CRISPR Essential": {"TP53", "MYC", "CDK2", "RB1", "MDM2", "AURKA"},
    ... }
    >>> res = plt.upset(
    ...     gene_sets,
    ...     sort_by="cardinality",
    ...     min_subset_size=1,
    ...     show_set_sizes=True,
    ...     title="Multi-Omics Target Overlap (4 Assays)",
    ... )
    >>> res.fig.save("multiomics_upset.svg")
    """
    eff_sort = _UPSET_SORT_MAP.get(str(sort_by).strip().lower())
    if eff_sort is None:
        raise ValueError(
            f"Unknown sort_by={sort_by!r}; expected 'cardinality', 'frequency', 'degree', or 'degree_desc'"
        )

    names, masks, sets = _parse_upset_memberships(memberships, set_names)
    sub_kw: dict[str, Any] = {
        "figsize": figsize
        if figsize is not None
        else (8.4 if show_set_sizes else 6.8, 4.8),
        "share": False,
        "hspace": hspace,
        "height_ratios": list(height_ratios)
        if height_ratios is not None
        else [1.65, 1.0],
        "array": [[0, 1], [2, 3]] if show_set_sizes else [[1], [2]],
    }
    if show_set_sizes:
        sub_kw["width_ratios"] = (
            list(width_ratios) if width_ratios is not None else [1.0, 2.7]
        )
    if wspace is not None:
        sub_kw["wspace"] = wspace
    if theme is not None:
        sub_kw["theme"] = theme
    if dpi is not None:
        sub_kw["dpi"] = float(dpi)

    if fig is None:
        out_fig, axs = subplots(**sub_kw)
    else:
        out_fig, axs = fig, fig.subplots(**sub_kw)

    bars_ax, set_sizes_ax, matrix_ax = (
        (axs[0], axs[1], axs[2]) if show_set_sizes else (axs[0], None, axs[1])
    )

    raw_res = out_fig._handle.add_upset_panels(
        bars_ax._id,
        matrix_ax._id,
        names,
        masks=masks,
        sets=sets,
        set_sizes_axes_id=set_sizes_ax._id if set_sizes_ax is not None else None,
        sort_by=eff_sort,
        min_count=max(0, int(min_subset_size)),
        min_degree=max(0, int(min_degree)),
        max_intersections=max(0, int(max_subsets)) if max_subsets is not None else None,
        bar_color=_coerce_color(bar_color),
        set_size_color=_coerce_color(set_size_color),
        active_dot_color=_coerce_color(active_dot_color),
        inactive_dot_color=_coerce_color(inactive_dot_color),
        stripe_color=_coerce_color(stripe_color),
        stripe_alpha=float(stripe_alpha),
        dot_size=float(dot_size),
        connector_linewidth=float(connector_linewidth),
        bar_width=float(bar_width),
        show_counts=bool(show_counts),
        count_fontsize=float(count_fontsize),
        invert_set_size_x=bool(invert_set_size_x),
        show_set_labels_on_matrix=bool(show_set_labels_on_matrix),
        show_set_labels_on_bars=bool(show_set_labels_on_bars),
    )

    if title is not None:
        out_fig.format(suptitle=title)

    res_names = [str(s) for s in raw_res["set_names"]]
    return UpSetResult(
        fig=out_fig,
        bars_ax=bars_ax,
        matrix_ax=matrix_ax,
        set_sizes_ax=set_sizes_ax,
        set_names=res_names,
        set_sizes=[int(v) for v in raw_res["set_sizes"]],
        intersections=[
            UpSetIntersection(
                mask=int(item["mask"]),
                count=int(item["count"]),
                degree=int(item["degree"]),
                member_sets=tuple(int(idx) for idx in item["member_sets"]),
                set_names=tuple(res_names[int(idx)] for idx in item["member_sets"]),
            )
            for item in raw_res["intersections"]
        ],
    )


# ---------------------------------------------------------------------------
# 5. Gene / Sashimi Track
# ---------------------------------------------------------------------------


def _normalize_exons(exons: Any) -> list[tuple[float, float, str]]:
    raw = unwrap_container(exons, unwrap_pint=True)
    if _is_df(raw):
        cols = list(raw.columns)
        start_col = pick_col(cols, ("start", "txStart", "x0"), case_insensitive=False)
        end_col = pick_col(cols, ("end", "txEnd", "x1"), case_insensitive=False)
        if start_col is None or end_col is None:
            if len(cols) >= 2:
                start_col, end_col = cols[0], cols[1]
            else:
                raise ValueError(
                    "gene_track: exons DataFrame must contain 'start' and 'end'"
                )
        kind_col = pick_col(
            cols, ("kind", "feature", "type", "exon_kind"), case_insensitive=False
        )
        starts = _to_float_1d(extract_col(raw, start_col), "exons.start")
        ends = _to_float_1d(extract_col(raw, end_col), "exons.end")
        kinds = (
            _to_str_list(extract_col(raw, kind_col))
            if kind_col is not None
            else ["cds"] * len(starts)
        )
        return [
            (float(s), float(e), k or "cds") for s, e, k in zip(starts, ends, kinds)
        ]

    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return []
        if raw.ndim != 2 or raw.shape[1] < 2:
            raise ValueError(
                f"gene_track: 2D exons array must have shape (N, >=2), got {raw.shape}"
            )
        return [(float(r[0]), float(r[1]), "cds") for r in raw]

    out: list[tuple[float, float, str]] = []
    for item in raw:
        if isinstance(item, Mapping):
            out.append(
                (
                    float(item["start"]),
                    float(item["end"]),
                    str(item.get("kind", item.get("type", "cds")) or "cds"),
                )
            )
        else:
            seq = list(item)
            if len(seq) < 2:
                raise ValueError(
                    f"gene_track: each exon must have 2 or 3 items, got {item!r}"
                )
            k = "cds" if (len(seq) == 2 or is_missing(seq[2])) else str(seq[2])
            out.append((float(seq[0]), float(seq[1]), k))
    return out


def _normalize_junctions(
    junctions: Any,
) -> list[tuple[float, float, int, str | None]] | None:
    if junctions is None:
        return None
    raw = unwrap_container(junctions, unwrap_pint=True)
    out: list[tuple[float, float, int, str | None]] = []

    if _is_df(raw):
        cols = list(raw.columns)
        start_col = pick_col(cols, ("start", "x0"), case_insensitive=False)
        end_col = pick_col(cols, ("end", "x1"), case_insensitive=False)
        count_col = pick_col(cols, ("count", "reads", "score"), case_insensitive=False)
        if None in (start_col, end_col, count_col):
            if len(cols) >= 3:
                start_col, end_col, count_col = cols[0], cols[1], cols[2]
            else:
                raise ValueError(
                    "gene_track: junctions DataFrame must contain 'start', 'end', and 'count'"
                )
        label_col = pick_col(cols, ("label", "name"), case_insensitive=False)
        starts = _to_float_1d(extract_col(raw, start_col), "junctions.start")
        ends = _to_float_1d(extract_col(raw, end_col), "junctions.end")
        counts = _to_float_1d(extract_col(raw, count_col), "junctions.count")
        labels = (
            _to_str_list(extract_col(raw, label_col))
            if label_col is not None
            else [None] * len(starts)
        )
        for s, e, c, lbl in zip(starts, ends, counts, labels):
            if math.isfinite(c) and c >= 0.0:
                out.append(
                    (
                        float(s),
                        float(e),
                        round(c),
                        lbl if (isinstance(lbl, str) and lbl.strip()) else None,
                    )
                )
        return out

    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return []
        if raw.ndim != 2 or raw.shape[1] < 3:
            raise ValueError(
                f"gene_track: 2D junctions array must have shape (M, >=3), got {raw.shape}"
            )
        return [
            (float(r[0]), float(r[1]), round(float(r[2])), None)
            for r in raw
            if math.isfinite(float(r[2])) and float(r[2]) >= 0.0
        ]

    for item in raw:
        if isinstance(item, Mapping):
            s_raw, e_raw, c_raw, lbl_raw = (
                item["start"],
                item["end"],
                item["count"],
                item.get("label"),
            )
        else:
            seq = list(item)
            if len(seq) < 3:
                raise ValueError(
                    f"gene_track: each junction must have at least 3 items, got {item!r}"
                )
            s_raw, e_raw, c_raw = seq[0], seq[1], seq[2]
            lbl_raw = seq[3] if len(seq) >= 4 else None
        if is_missing(c_raw):
            continue
        c_val = float(c_raw)
        if math.isfinite(c_val) and c_val >= 0.0:
            out.append(
                (
                    float(s_raw),
                    float(e_raw),
                    round(c_val),
                    None if is_missing(lbl_raw) else str(lbl_raw),
                )
            )
    return out


def _normalize_coverage(
    coverage: Any, coverage_positions: Any, coverage_depth: Any
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if coverage_positions is not None or coverage_depth is not None:
        if coverage_positions is None or coverage_depth is None:
            raise ValueError(
                "gene_track: coverage_positions and coverage_depth must both be provided"
            )
        return (
            _to_float_1d(coverage_positions, "coverage_positions"),
            _to_float_1d(coverage_depth, "coverage_depth"),
        )
    if coverage is None:
        return None, None

    raw = unwrap_container(coverage, unwrap_pint=True)
    if isinstance(raw, Mapping):
        pos_key = pick_col(
            list(raw), ("positions", "position", "pos", "x"), case_insensitive=False
        )
        dep_key = pick_col(
            list(raw),
            ("depth", "coverage", "cov", "values", "y"),
            case_insensitive=False,
        )
        if pos_key is None or dep_key is None:
            raise ValueError(
                "gene_track: coverage mapping must contain position and depth keys"
            )
        return (
            _to_float_1d(raw[pos_key], "coverage.positions"),
            _to_float_1d(raw[dep_key], "coverage.depth"),
        )

    if _is_df(raw):
        cols = list(raw.columns)
        pos_col = pick_col(
            cols, ("positions", "position", "pos", "x"), case_insensitive=False
        )
        dep_col = pick_col(
            cols, ("depth", "coverage", "cov", "values", "y"), case_insensitive=False
        )
        if pos_col is None or dep_col is None:
            if len(cols) >= 2:
                pos_col, dep_col = cols[0], cols[1]
            else:
                raise ValueError(
                    "gene_track: coverage DataFrame must have at least 2 columns"
                )
        return (
            _to_float_1d(extract_col(raw, pos_col), "coverage.positions"),
            _to_float_1d(extract_col(raw, dep_col), "coverage.depth"),
        )

    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty
        if raw.ndim == 2 and raw.shape[1] == 2:
            return (
                np.ascontiguousarray(raw[:, 0], dtype=np.float64),
                np.ascontiguousarray(raw[:, 1], dtype=np.float64),
            )
        if raw.ndim == 2 and raw.shape[0] == 2:
            return (
                np.ascontiguousarray(raw[0], dtype=np.float64),
                np.ascontiguousarray(raw[1], dtype=np.float64),
            )
        raise ValueError(
            f"gene_track: 2D coverage array must have shape (N, 2) or (2, N), got {raw.shape}"
        )

    seq = list(raw)
    if len(seq) == 2:
        return (
            _to_float_1d(seq[0], "coverage.positions"),
            _to_float_1d(seq[1], "coverage.depth"),
        )
    raise ValueError(
        "gene_track: coverage must be (positions, depth), a dict, DataFrame, or (N, 2) array"
    )


def gene_track(
    ax: Axes,
    exons: Any,
    *,
    strand: str | int = "+",
    junctions: Any = None,
    coverage: Any = None,
    coverage_positions: Any = None,
    coverage_depth: Any = None,
    gene_name: str = "",
    name: str | None = None,
    exon_color: Any = None,
    utr_color: Any = None,
    intron_color: Any = None,
    coverage_color: Any = None,
    coverage_alpha: float = 0.40,
    junction_color: Any = None,
    junction_alpha: float = 0.88,
    min_junction_reads: int = 1,
    min_arc_linewidth: float = 0.9,
    max_arc_linewidth: float = 3.4,
    arc_samples: int = 40,
    chevron_spacing_frac: float = 0.065,
    show_junction_labels: bool = True,
    show_gene_name: bool = True,
    label_fontsize: float = 7.5,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, Any] | None = None,
) -> Axes:
    """Plot an exon-intron transcript track with optional coverage and splice junctions.

    Draws coding (CDS) and untranslated (UTR) exon blocks joined by directional
    intron chevrons, optionally overlaid with an RNA-seq read-depth coverage
    profile and Sashimi splice-junction arcs scaled by read support.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the transcript model onto.
    exons : sequence, 2D ndarray, pandas.DataFrame, or polars.DataFrame
        Exon interval definitions in any of these formats:

        - Sequence of ``(start, end)`` or ``(start, end, kind)`` tuples where
          ``kind`` is ``'cds'``, ``'utr'``, ``'5utr'``, or ``'3utr'``.
        - Sequence of mappings with ``'start'``, ``'end'``, and optional
          ``'kind'``/``'type'`` keys.
        - 2D NumPy array of shape ``(N, >=2)`` giving ``(start, end)`` pairs.
        - DataFrame with ``start``/``txStart``/``x0``, ``end``/``txEnd``/``x1``,
          and optional ``kind``/``feature``/``type`` columns.
    strand : {'+', '-', '.', 1, -1, 0}, default '+'
        Transcription strand controlling intron chevron direction (positive
        integers map to ``'+'``, negative integers to ``'-'``).
    junctions : sequence, 2D ndarray, DataFrame, or None, optional
        Optional splice junctions rendered as Sashimi arcs: sequence of
        ``(start, end, count[, label])`` tuples, mappings with ``'start'``,
        ``'end'``, ``'count'``, and optional ``'label'``, a 2D array of shape
        ``(M, >=3)``, or a DataFrame with ``start``, ``end``, ``count``, and
        optional ``label`` columns.
    coverage : tuple, Mapping, 2D ndarray, DataFrame, or None, optional
        Optional RNA-seq coverage track supplied as ``(positions, depth)``, a
        mapping with ``positions``/``pos``/``x`` and ``depth``/``coverage``/``y``
        keys, a DataFrame with at least two columns, or a ``(N, 2)``/``(2, N)``
        NumPy array.
    coverage_positions : array-like of float, optional
        Explicit 1D genomic coordinates for the coverage profile; must be
        paired with ``coverage_depth``.
    coverage_depth : array-like of float, optional
        Explicit 1D read-depth values aligned with ``coverage_positions``.
    gene_name : str, default ''
        Transcript or gene symbol displayed alongside the track when
        ``show_gene_name=True``.
    name : str, optional
        Alias for ``gene_name``; overrides ``gene_name`` when provided.
    exon_color : color-like or None, optional
        Fill color for coding (CDS) exon rectangles (hex string, named CSS
        color, or RGB/RGBA tuple).
    utr_color : color-like or None, optional
        Fill color for UTR exon rectangles (hex string, named CSS color, or
        RGB/RGBA tuple).
    intron_color : color-like or None, optional
        Stroke color for intron backbone lines and strand chevrons (hex string,
        named CSS color, or RGB/RGBA tuple).
    coverage_color : color-like or None, optional
        Fill and stroke color for the RNA-seq coverage polygon (hex string,
        named CSS color, or RGB/RGBA tuple).
    coverage_alpha : float, default 0.40
        Fill opacity in ``[0, 1]`` for the coverage profile.
    junction_color : color-like or None, optional
        Stroke color for Sashimi splice-junction arcs (hex string, named CSS
        color, or RGB/RGBA tuple).
    junction_alpha : float, default 0.88
        Opacity in ``[0, 1]`` for splice-junction arcs.
    min_junction_reads : int, default 1
        Minimum read count required to display a splice-junction arc.
    min_arc_linewidth : float, default 0.9
        Minimum stroke width in points for the weakest displayed splice arc.
    max_arc_linewidth : float, default 3.4
        Maximum stroke width in points for the strongest displayed splice arc.
    arc_samples : int, default 40
        Number of polyline segments used to discretize each Bezier splice arc.
    chevron_spacing_frac : float, default 0.065
        Horizontal spacing between directional intron chevrons as a fraction of
        the displayed genomic span.
    show_junction_labels : bool, default True
        Whether to label each splice arc with its read count or custom label.
    show_gene_name : bool, default True
        Whether to display ``gene_name`` (or ``name``) on the track.
    label_fontsize : float, default 7.5
        Font size in points for gene and splice-junction annotations.
    title : str, optional
        Axes title applied after plotting.
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    xlim : tuple of (float, float), optional
        Explicit horizontal genomic coordinate limits ``(xmin, xmax)``.
    ylim : tuple of (float, float), optional
        Explicit vertical axis limits ``(ymin, ymax)``.
    legend : bool or str, optional
        Whether to add a legend, or a location string forwarded to ``ax.legend``.
    legend_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.legend``.

    Returns
    -------
    Axes
        The target axes with the gene model, coverage, and splice arcs added.

    Raises
    ------
    ValueError
        If ``exons``, ``junctions``, or ``coverage`` have incompatible shapes
        or missing required columns.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> exons = [
    ...     (1000, 1350, "utr"),
    ...     (1350, 1900, "cds"),
    ...     (2800, 3400, "cds"),
    ...     (4600, 5200, "cds"),
    ...     (5200, 5600, "utr"),
    ... ]
    >>> junctions = [(1900, 2800, 84), (3400, 4600, 76), (1900, 4600, 19)]
    >>> pos = np.linspace(900, 5700, 240)
    >>> depth = np.zeros_like(pos)
    >>> for start, end, _ in exons:
    ...     mask = (pos >= start) & (pos <= end)
    ...     depth[mask] = 45.0 + 18.0 * np.sin(np.pi * (pos[mask] - start) / (end - start))
    >>> fig, ax = plt.subplots(figsize=(7.2, 3.0))
    >>> plt.bio.gene_track(
    ...     ax,
    ...     exons,
    ...     strand="+",
    ...     junctions=junctions,
    ...     coverage=(pos, depth),
    ...     gene_name="TP53-201",
    ...     title="Alternative Exon-Skipping Sashimi Track",
    ...     xlabel="Genomic coordinate (bp)",
    ...     ylabel="Read depth (reads)",
    ... )
    >>> fig.save("gene_sashimi.svg")
    """
    cov_pos, cov_depth = _normalize_coverage(
        coverage, coverage_positions, coverage_depth
    )
    ax._handle.add_gene_track(
        ax._id,
        str(name) if name is not None else str(gene_name),
        _normalize_exons(exons),
        strand=_normalize_strand(strand),
        coverage_positions=cov_pos,
        coverage_depth=cov_depth,
        junctions=_normalize_junctions(junctions),
        exon_color=_coerce_color(exon_color),
        utr_color=_coerce_color(utr_color),
        intron_color=_coerce_color(intron_color),
        coverage_color=_coerce_color(coverage_color),
        coverage_alpha=float(coverage_alpha),
        junction_color=_coerce_color(junction_color),
        junction_alpha=float(junction_alpha),
        min_junction_reads=int(min_junction_reads),
        min_arc_linewidth=float(min_arc_linewidth),
        max_arc_linewidth=float(max_arc_linewidth),
        arc_samples=int(arc_samples),
        chevron_spacing_frac=float(chevron_spacing_frac),
        show_junction_labels=bool(show_junction_labels),
        show_gene_name=bool(show_gene_name),
        label_fontsize=float(label_fontsize),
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


# ---------------------------------------------------------------------------
# 6. Sequence Logos
# ---------------------------------------------------------------------------


def _alphabet_symbols(alphabet: str | Sequence[str]) -> list[str]:
    if isinstance(alphabet, str):
        key = alphabet.strip().lower()
        if key == "dna":
            return ["A", "C", "G", "T"]
        if key == "rna":
            return ["A", "C", "G", "U"]
        if key in ("protein", "aa", "amino", "amino_acid"):
            return list("ACDEFGHIKLMNPQRSTVWY")
        return list(alphabet)
    return [str(s) for s in alphabet]


def seqlogo(
    ax: Axes,
    matrix: Any,
    *,
    alphabet: str | Sequence[str] = "dna",
    column_width: float = 0.86,
    start_position: int = 1,
    position_labels: Sequence[str] | None = None,
    sample_size: int | None = None,
    min_letter_height: float = 0.015,
    custom_colors: Mapping[str, Any] | None = None,
    alpha: float = 0.96,
    show_grid: bool = False,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> Axes:
    r"""Plot a Shannon information content sequence logo.

    Computes per-position information content in bits from a symbol frequency
    or count matrix (with optional small-sample finite-size correction) and
    stacks vector letter glyphs proportional to each residue's bit contribution.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the sequence logo onto.
    matrix : 2D ndarray, pandas.DataFrame, or polars.DataFrame
        Symbol counts, probabilities, or weights of shape
        ``(n_positions, n_symbols)``. When a DataFrame whose column names match
        the requested ``alphabet`` is passed, columns are automatically
        reordered to match the canonical alphabet order, and a non-range pandas
        index supplies default ``position_labels``.
    alphabet : {'dna', 'rna', 'protein'} or sequence of str, default 'dna'
        Symbol alphabet defining column semantics and default residue coloring.
        String presets ``'dna'`` (A, C, G, T), ``'rna'`` (A, C, G, U), and
        ``'protein'`` (aliases ``'aa'``, ``'amino'``, ``'amino_acid'``) are
        recognized; any other string or sequence is treated as explicit symbols.
    column_width : float, default 0.86
        Horizontal width of each letter stack in position-index units ``(0, 1]``.
    start_position : int, default 1
        Starting integer coordinate for default position tick labels when
        ``position_labels`` is ``None``.
    position_labels : sequence of str, optional
        Explicit tick labels for each motif position (length ``n_positions``).
    sample_size : int, optional
        Number of aligned sequences ``n`` used to apply the Schneider-Stephens
        small-sample entropy correction ``e(n) = (s - 1) / (2 * ln(2) * n)``.
    min_letter_height : float, default 0.015
        Minimum letter height in bits required to render a glyph (suppresses
        visually illegible slivers).
    custom_colors : Mapping of str to color-like, optional
        Per-symbol color overrides mapping residue characters (for example
        ``{"A": "#1b9e77", "T": "#d95f02"}``) to hex strings, named colors, or
        RGB/RGBA tuples.
    alpha : float, default 0.96
        Glyph fill opacity in ``[0, 1]``.
    show_grid : bool, default False
        Whether to show background coordinate grid lines behind the logo.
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

    Returns
    -------
    Axes
        The target axes with the sequence logo glyphs added.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> # Position probability matrix (A, C, G, T) for a canonical TATA-box motif
    >>> ppm = np.array([
    ...     [0.10, 0.35, 0.35, 0.20],
    ...     [0.03, 0.02, 0.02, 0.93],
    ...     [0.94, 0.02, 0.02, 0.02],
    ...     [0.04, 0.02, 0.02, 0.92],
    ...     [0.88, 0.02, 0.02, 0.08],
    ...     [0.62, 0.03, 0.03, 0.32],
    ...     [0.91, 0.03, 0.03, 0.03],
    ...     [0.52, 0.05, 0.05, 0.38],
    ... ])
    >>> fig, ax = plt.subplots(figsize=(6.2, 2.6))
    >>> plt.bio.seqlogo(
    ...     ax,
    ...     ppm,
    ...     alphabet="dna",
    ...     start_position=-31,
    ...     sample_size=120,
    ...     title="Core Promoter TATA-Box Motif",
    ...     xlabel="Position relative to TSS (bp)",
    ...     ylabel=r"Information content ($I$, bits)",
    ... )
    >>> fig.save("tata_seqlogo.svg")
    """
    raw = unwrap_container(matrix, unwrap_pint=True)
    eff_pos_labels = (
        [str(lbl) for lbl in position_labels] if position_labels is not None else None
    )

    if _is_df(raw):
        expected_syms = _alphabet_symbols(alphabet)
        cols = [str(c) for c in raw.columns]
        if len(cols) == len(expected_syms):
            upper_map = {c.upper(): c for c in cols}
            if all(sym.upper() in upper_map for sym in expected_syms):
                ordered_cols = [upper_map[sym.upper()] for sym in expected_syms]
                if ordered_cols != cols:
                    raw = (
                        raw.select(ordered_cols)
                        if _is_polars_dataframe(raw) and hasattr(raw, "select")
                        else raw[ordered_cols]
                    )
        if eff_pos_labels is None and _is_pandas_dataframe(raw):
            eff_pos_labels = pandas_non_range_index_labels(raw)

    eff_custom_colors = (
        {
            str(sym): c
            for sym, col in custom_colors.items()
            if (c := _coerce_color(col)) is not None
        }
        if custom_colors is not None
        else None
    )

    ax._handle.add_seqlogo(
        ax._id,
        _to_float_2d_or_1d(raw, "matrix"),
        alphabet=alphabet if isinstance(alphabet, str) else list(alphabet),
        column_width=float(column_width),
        start_position=int(start_position),
        position_labels=eff_pos_labels,
        sample_size=opt_int(sample_size),
        min_letter_height=float(min_letter_height),
        custom_colors=eff_custom_colors,
        alpha=float(alpha),
        show_grid=bool(show_grid),
    )
    apply_axes_post(ax, title=title, xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim)
    return ax
