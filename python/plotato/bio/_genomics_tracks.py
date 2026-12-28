"""Genome browser exon/junction tracks and sequence logo plotting helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from .._typing import ArrayLike

import numpy as np

from .._bridge import axes_bridge
from ..axes import Axes
from ..data import _is_pandas_dataframe, _is_polars_dataframe
from ._common import (
    apply_axes_post,
    extract_col,
    is_missing,
    opt_int,
    pandas_non_range_index_labels,
    pick_col,
    unwrap_container,
)
from ._common import (
    normalize_color_str as _coerce_color,
)
from ._genomics_common import (
    _is_df,
    _normalize_strand,
    _to_float_1d,
    _to_float_2d_or_1d,
    _to_str_list,
)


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
    coverage: Any, coverage_positions: object, coverage_depth: object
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
    exons: object,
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
    legend_kw: Mapping[str, object] | None = None,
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
    axes_bridge(ax).call_axes(
        "add_gene_track",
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
    matrix: ArrayLike,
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

    axes_bridge(ax).call_axes(
        "add_seqlogo",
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
