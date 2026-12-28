"""OncoPrint genomic alteration matrices and Ramachandran protein plots."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TYPE_CHECKING
from .._typing import ArrayLike, DataContainer, GuidePlacement, LabelLike

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np

from ..data import _is_pandas_dataframe
from ._clinical_common import (
    _ONCOPRINT_GENE_COLS,
    _RAMA_BASIN_LABELS,
    _RAMA_LABEL_COLS,
    _RAMA_PHI_COLS,
    _RAMA_PSI_COLS,
    OncoPrintResult,
    RamachandranResult,
    _table_column_values,
    _to_float_1d,
)
from ._common import (
    apply_axes_post,
    column_to_list,
    is_dark_axes,
    is_missing,
    is_tabular,
    opt_int,
    pandas_non_range_index_labels,
    pick_col,
    table_columns,
    to_str_list,
    to_str_opt_list,
    unwrap_axes,
    unwrap_container,
)
from ._common import (
    coerce_palette_color as _coerce_color,
)


def _normalize_oncoprint_cell(cell: Any) -> str | list[str] | None:
    if is_missing(cell):
        return None
    if isinstance(cell, str):
        return cell.strip() or None
    if isinstance(cell, (bytes, bytearray)):
        return cell.decode("utf-8").strip() or None
    if isinstance(cell, np.ndarray):
        items = cell.ravel().tolist()
    elif isinstance(cell, Iterable):
        items = list(cell)
    else:
        return str(cell).strip() or None
    tokens = [str(x).strip() for x in items if not is_missing(x) and str(x).strip()]
    return tokens or None


def oncoprint(
    ax: Axes,
    alterations: Any,
    *,
    genes: Sequence[str] | Any = None,
    samples: Sequence[str] | Any = None,
    sort_genes_by_freq: bool = True,
    sort_samples_memo: bool = True,
    col_gap: float = 0.14,
    row_gap: float = 0.18,
    mutation_height_frac: float = 0.42,
    background_color: Any = None,
    show_frequency_labels: bool = True,
    frequency_fontsize: float = 8.2,
    show_sample_labels: bool = False,
    show_legend: bool = True,
    colors: Mapping[str, Any] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, Any] | None = None,
) -> OncoPrintResult:
    """Plot a cBioPortal-style OncoPrint / comutation genomic alteration matrix.

    Renders a multi-layer gene-by-sample alteration grid supporting co-occurring
    copy-number alterations (amplification, deep deletion) and layered mutation
    glyphs (missense, truncating, splice, inframe, fusion), with automatic
    frequency sorting and memo-sort sample ordering.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the OncoPrint grid is drawn.
    alterations : 2D sequence, 2D ndarray, Mapping, or DataFrame
        Gene-by-sample alteration matrix in any of these formats:

        - 2D sequence or 2D NumPy array of shape ``(n_genes, n_samples)`` where
          each cell is ``None``/empty, a single alteration string (for example
          ``'missense'``, ``'truncating'``, ``'amp'``, ``'homdel'``), a
          semicolon-delimited string, or a list of co-occurring alteration strings.
        - Mapping ``{gene: [sample_cells...]}`` or nested
          ``{gene: {sample_id: cell}}``.
        - pandas or Polars DataFrame with sample columns and either a gene name
          column (``'gene'``, ``'hugo_symbol'``, ``'symbol'``) or pandas index.
    genes : sequence of str, optional
        Explicit gene labels along the y-axis (length ``n_genes``). Inferred
        from mapping keys, DataFrame gene column/index, or generated as
        ``Gene1``, ``Gene2``, ... when omitted.
    samples : sequence of str, optional
        Explicit sample identifiers along the x-axis (length ``n_samples``).
        Inferred from nested mapping keys or DataFrame columns when omitted.
    sort_genes_by_freq : bool, default True
        Whether to sort gene rows from highest to lowest alteration frequency.
    sort_samples_memo : bool, default True
        Whether to apply mutual-exclusivity (memo) sorting across sample columns.
    col_gap : float, default 0.14
        Horizontal gap between adjacent sample columns in cell-width units.
    row_gap : float, default 0.18
        Vertical gap between adjacent gene rows in cell-height units.
    mutation_height_frac : float, default 0.42
        Vertical height of central point-mutation glyphs relative to full-height
        copy-number alteration bars.
    background_color : color-like or None, optional
        Fill color for unaltered background tiles (hex string, named CSS color,
        or RGB/RGBA tuple).
    show_frequency_labels : bool, default True
        Whether to print each gene's percent-altered frequency beside the grid.
    frequency_fontsize : float, default 8.2
        Font size in points for per-gene alteration frequency percentages.
    show_sample_labels : bool, default False
        Whether to display individual sample labels along the x-axis.
    show_legend : bool, default True
        Whether to add the alteration-type legend automatically.
    colors : Mapping of str to color-like, optional
        Custom color mapping keyed by alteration type name (for example
        ``{"missense": "#009E73", "amp": "#D55E00"}``).
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    title : str, optional
        Axes title applied after plotting.
    legend : bool, str, or None, optional
        Optional post-plot legend placement override forwarded to ``ax.legend``.
    legend_kw : dict of str to Any, optional
        Additional keyword arguments forwarded to ``ax.legend``.

    Returns
    -------
    OncoPrintResult
        TypedDict containing ``gene_order``, ``sample_order``,
        ``gene_frequencies``, and ``altered_sample_fraction``.

    Raises
    ------
    ValueError
        If rows have ragged column counts or ``genes``/``samples`` lengths do
        not match ``alterations``.
    TypeError
        If ``alterations`` is not a 2D sequence, ndarray, Mapping, or DataFrame.

    Examples
    --------
    >>> import plotato as plt
    >>> cohort = {
    ...     "TP53": ["missense", "truncating", ["missense", "homdel"], "missense", None, "truncating", None, "missense"],
    ...     "KRAS": ["missense", "missense", None, ["amp", "missense"], "missense", None, None, None],
    ...     "PIK3CA": [None, "amp", "missense", None, "amp", None, "missense", None],
    ...     "CDKN2A": ["homdel", None, "homdel", None, None, "truncating", None, None],
    ... }
    >>> samples = [f"TCGA-{i + 1:02d}" for i in range(8)]
    >>> fig, ax = plt.subplots(figsize=(7.2, 3.2))
    >>> res = plt.bio.oncoprint(
    ...     ax,
    ...     cohort,
    ...     samples=samples,
    ...     show_sample_labels=True,
    ...     title="Driver Alteration Landscape (OncoPrint)",
    ... )
    >>> fig.save("oncoprint_drivers.svg")
    """
    handle, axes_id = unwrap_axes(ax, required_method="add_oncoprint")
    unwrapped = unwrap_container(alterations, unwrap_pint=False)

    if is_tabular(unwrapped):
        cols = table_columns(unwrapped)
        gene_col = pick_col(cols, _ONCOPRINT_GENE_COLS) if genes is None else None
        if gene_col is not None:
            resolved_genes = to_str_list(gene_col, data=unwrapped, prefix="Gene")
            sample_cols = [c for c in cols if c != gene_col]
        else:
            sample_cols = cols
            if genes is not None:
                resolved_genes = to_str_list(genes, prefix="Gene")
            elif _is_pandas_dataframe(unwrapped):
                resolved_genes = pandas_non_range_index_labels(unwrapped) or [
                    f"Gene{i + 1}" for i in range(len(unwrapped))
                ]
            else:
                n_rows = int(
                    getattr(unwrapped, "height", getattr(unwrapped, "num_rows", 0))
                )
                resolved_genes = [f"Gene{i + 1}" for i in range(n_rows)]

        resolved_samples = (
            to_str_list(samples, prefix="S")
            if samples is not None
            else [str(c) for c in sample_cols]
        )
        col_lists = [_table_column_values(unwrapped, c) for c in sample_cols]
        matrix = [
            [
                _normalize_oncoprint_cell(col_lists[s][g])
                for s in range(len(sample_cols))
            ]
            for g in range(len(resolved_genes))
        ]
    elif isinstance(unwrapped, Mapping):
        resolved_genes = (
            to_str_list(genes, prefix="Gene")
            if genes is not None
            else [str(k) for k in unwrapped]
        )
        values = list(unwrapped.values())
        if values and all(isinstance(v, Mapping) for v in values):
            resolved_samples = (
                to_str_list(samples, prefix="S")
                if samples is not None
                else list(dict.fromkeys(str(sk) for rm in values for sk in rm))
            )
            matrix = [
                [
                    _normalize_oncoprint_cell(
                        {str(k): v for k, v in rm.items()}.get(sname)
                    )
                    for sname in resolved_samples
                ]
                for rm in values
            ]
        else:
            matrix = [
                [_normalize_oncoprint_cell(c) for c in column_to_list(row)]
                for row in values
            ]
            n_cols = len(matrix[0]) if matrix else 0
            resolved_samples = (
                to_str_list(samples, prefix="S")
                if samples is not None
                else [f"S{i + 1}" for i in range(n_cols)]
            )
    else:
        if isinstance(unwrapped, np.ndarray):
            if unwrapped.ndim == 0 or unwrapped.size == 0:
                rows_raw: list[list[Any]] = []
            elif unwrapped.ndim == 2:
                rows_raw = unwrapped.tolist()
            else:
                raise ValueError(
                    f"alterations ndarray must be 2D, got ndim={unwrapped.ndim}"
                )
        elif isinstance(unwrapped, Sequence) and not isinstance(
            unwrapped, (str, bytes)
        ):
            rows_raw = [
                row if isinstance(row, list) else column_to_list(row)
                for row in unwrapped
            ]
        else:
            raise TypeError(
                f"alterations must be a 2D sequence, ndarray, Mapping, or DataFrame, got {type(alterations).__name__}"
            )

        matrix = [[_normalize_oncoprint_cell(c) for c in row] for row in rows_raw]
        n_rows = len(matrix)
        n_cols = len(matrix[0]) if n_rows > 0 else 0
        resolved_genes = (
            to_str_list(genes, prefix="Gene")
            if genes is not None
            else [f"Gene{i + 1}" for i in range(n_rows)]
        )
        resolved_samples = (
            to_str_list(samples, prefix="S")
            if samples is not None
            else [f"S{i + 1}" for i in range(n_cols)]
        )

    if matrix:
        expected_cols = len(matrix[0])
        for g_idx, row in enumerate(matrix):
            if len(row) != expected_cols:
                raise ValueError(
                    f"alterations row {g_idx} length ({len(row)}) != expected column count ({expected_cols})"
                )
        if expected_cols > 0 and len(resolved_samples) != expected_cols:
            raise ValueError(
                f"samples length ({len(resolved_samples)}) != alteration column count ({expected_cols})"
            )
    if len(resolved_genes) != len(matrix):
        raise ValueError(
            f"genes length ({len(resolved_genes)}) != alteration row count ({len(matrix)})"
        )

    eff_custom_colors = (
        {str(k): c for k, v in colors.items() if (c := _coerce_color(v)) is not None}
        or None
        if colors is not None
        else None
    )

    res = handle.add_oncoprint(
        axes_id,
        resolved_genes,
        resolved_samples if matrix and len(matrix[0]) > 0 else [],
        matrix,
        sort_genes_by_freq=bool(sort_genes_by_freq),
        sort_samples_memo=bool(sort_samples_memo),
        col_gap=float(col_gap),
        row_gap=float(row_gap),
        mutation_height_frac=float(mutation_height_frac),
        background_color=_coerce_color(background_color),
        show_frequency_labels=bool(show_frequency_labels),
        frequency_fontsize=float(frequency_fontsize),
        show_sample_labels=bool(show_sample_labels),
        show_legend=bool(show_legend),
        custom_colors=eff_custom_colors,
    )

    apply_axes_post(
        ax,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend=legend,
        legend_kw=legend_kw,
    )
    return {
        "gene_order": [int(i) for i in res["gene_order"]],
        "sample_order": [int(i) for i in res["sample_order"]],
        "gene_frequencies": [float(f) for f in res["gene_frequencies"]],
        "altered_sample_fraction": float(res["altered_sample_fraction"]),
    }


# ---------------------------------------------------------------------------
# 4. Ramachandran Plot (Protein Backbone Torsion Angles)
# ---------------------------------------------------------------------------


def _emit_ramachandran_region_labels(
    handle: Any,
    axes_id: int,
    *,
    dark: bool,
) -> None:
    """Place crisp, haloed basin labels above scatter dots and offset from dense centroids."""
    lbl_color = "#ebf8ff" if dark else "#1a365d"
    bbox_fc = "#0f172ae6" if dark else "#ffffffe6"
    bbox_ec = "#63b3ed66" if dark else "#2b6cb055"
    for text, lx, ly in _RAMA_BASIN_LABELS:
        handle.add_annotation(
            axes_id,
            text,
            lx,
            ly,
            color=lbl_color,
            font_size=10.5,
            align="center",
            valign="center",
            font_weight="bold",
            bbox_facecolor=bbox_fc,
            bbox_edgecolor=bbox_ec,
            bbox_pad=2.2,
        )


def ramachandran(
    ax: Axes,
    phi: ArrayLike,
    psi: Any = None,
    *,
    labels: LabelLike | None = None,
    data: ArrayLike | DataContainer | None = None,
    show_regions: bool = True,
    highlight_outliers: bool = True,
    favored_region_color: Any = None,
    favored_region_alpha: float = 0.36,
    allowed_region_color: Any = None,
    allowed_region_alpha: float = 0.20,
    favored_point_color: Any = None,
    allowed_point_color: Any = None,
    outlier_point_color: Any = None,
    marker_size: float = 18.0,
    outlier_marker_size: float | None = None,
    point_alpha: float = 0.82,
    show_crosshairs: bool = True,
    show_region_labels: bool | None = None,
    label_outliers: bool | None = None,
    show_legend: bool = True,
    zorder: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, Any] | None = None,
) -> RamachandranResult:
    r"""Plot protein backbone torsion angles ``($\phi$, $\psi$)`` onto ``ax``.

    Overlays residue ``(phi, psi)`` coordinates in degrees on ``[-180, 180]``
    against canonical favored and additionally allowed conformational regions
    (beta-sheet, right-handed alpha-helix, and left-handed alpha-helix),
    classifying and optionally labeling conformational outliers.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the Ramachandran regions and residues are drawn.
    phi : array-like of float, 2D ndarray, DataFrame, or str
        Backbone torsion angles :math:`\phi` in degrees (length ``N``), a 2D
        array of shape ``(N, 2)`` containing ``(phi, psi)`` pairs when ``psi``
        is ``None``, a pandas/Polars DataFrame with ``phi`` and ``psi`` columns,
        or a column name in ``data``.
    psi : array-like of float, str, or None, optional
        Backbone torsion angles :math:`\psi` in degrees aligned with ``phi``
        (or column name in ``data``). Required unless ``phi`` is a DataFrame or
        ``(N, 2)`` array.
    labels : sequence of str, str, or None, optional
        Optional residue identifiers (for example ``'Gly42'``, ``'Ala108'``) or
        column name in ``data`` used when annotating conformational outliers.
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container from which string column names passed to
        ``phi``, ``psi``, and ``labels`` are extracted.
    show_regions : bool, default True
        Whether to draw shaded favored and allowed conformational density basins.
    highlight_outliers : bool, default True
        Whether to visually enlarge, recolor, and label residues falling outside
        allowed conformational regions.
    favored_region_color : color-like or None, optional
        Fill color for favored conformational basins (hex, named color, or RGB/RGBA).
    favored_region_alpha : float, default 0.36
        Fill opacity in ``[0, 1]`` for favored basins when ``show_regions=True``.
    allowed_region_color : color-like or None, optional
        Fill color for additionally allowed conformational basins (hex, named
        color, or RGB/RGBA).
    allowed_region_alpha : float, default 0.20
        Fill opacity in ``[0, 1]`` for allowed basins when ``show_regions=True``.
    favored_point_color : color-like or None, optional
        Scatter color for residues inside favored regions (hex, named, or RGB/RGBA).
    allowed_point_color : color-like or None, optional
        Scatter color for residues inside allowed regions (hex, named, or RGB/RGBA).
    outlier_point_color : color-like or None, optional
        Scatter color for conformational outliers (hex, named, or RGB/RGBA).
    marker_size : float, default 18.0
        Marker area in square points for favored and allowed residues.
    outlier_marker_size : float, optional
        Marker area in square points for outlier residues (defaults to ``32.0``
        when ``highlight_outliers=True``, else ``marker_size``).
    point_alpha : float, default 0.82
        Scatter marker opacity in ``[0, 1]``.
    show_crosshairs : bool, default True
        Whether to draw subtle dashed reference axes at ``phi = 0`` and ``psi = 0``.
    show_region_labels : bool or None, optional
        Whether to annotate the ``beta``, ``alpha_R``, and ``alpha_L`` basins.
        Defaults to ``show_regions``.
    label_outliers : bool or None, optional
        Whether to annotate outlier points using ``labels``. Defaults to
        ``highlight_outliers``.
    show_legend : bool, default True
        Whether to show a legend distinguishing favored, allowed, and outlier residues.
    zorder : int, optional
        Drawing layer order for the Ramachandran layers.
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    title : str, optional
        Axes title applied after plotting.
    legend : bool, str, or None, optional
        Optional post-plot legend placement override forwarded to ``ax.legend``.
    legend_kw : dict of str to Any, optional
        Additional keyword arguments forwarded to ``ax.legend``.

    Returns
    -------
    RamachandranResult
        TypedDict containing ``favored_count``, ``allowed_count``, ``outlier_count``,
        ``total_valid``, ``favored_pct``, ``allowed_pct``, ``outlier_pct``, and
        per-residue ``classifications``.

    Raises
    ------
    ValueError
        If ``psi`` is omitted for 1D ``phi``, array lengths mismatch, or a 2D
        ``phi`` array does not have shape ``(N, 2)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(8)
    >>> phi = np.concatenate([
    ...     rng.normal(-63.0, 10.0, 45),
    ...     rng.normal(-122.0, 16.0, 35),
    ...     rng.normal(58.0, 9.0, 8),
    ...     np.array([115.0, -25.0]),
    ... ])
    >>> psi = np.concatenate([
    ...     rng.normal(-42.0, 10.0, 45),
    ...     rng.normal(135.0, 16.0, 35),
    ...     rng.normal(40.0, 9.0, 8),
    ...     np.array([-135.0, 155.0]),
    ... ])
    >>> res_labels = [f"Res{i + 1}" for i in range(phi.size)]
    >>> fig, ax = plt.subplots(figsize=(4.8, 4.8))
    >>> res = plt.bio.ramachandran(
    ...     ax,
    ...     phi,
    ...     psi,
    ...     labels=res_labels,
    ...     title="Kinase Domain Backbone Geometry",
    ...     xlabel=r"Torsion angle ($\phi$, deg)",
    ...     ylabel=r"Torsion angle ($\psi$, deg)",
    ... )
    >>> fig.save("ramachandran_kinase.svg")
    """
    handle, axes_id = unwrap_axes(ax, required_method="add_ramachandran")

    unwrapped_phi = unwrap_container(phi, unwrap_pint=False)
    resolved_labels: list[str | None] | None = None

    if psi is None and data is None and is_tabular(unwrapped_phi):
        cols = table_columns(unwrapped_phi)
        phi_col = pick_col(cols, _RAMA_PHI_COLS)
        psi_col = pick_col(cols, _RAMA_PSI_COLS)
        if phi_col is None or psi_col is None:
            raise ValueError(
                f"Could not infer 'phi' and 'psi' columns from table columns {cols!r}"
            )
        phi_arr = _to_float_1d(phi_col, data=unwrapped_phi, name="phi")
        psi_arr = _to_float_1d(psi_col, data=unwrapped_phi, name="psi")
        lbl_src = labels if labels is not None else pick_col(cols, _RAMA_LABEL_COLS)
        if lbl_src is not None:
            resolved_labels = to_str_opt_list(lbl_src, data=unwrapped_phi)
    elif (
        psi is None
        and isinstance(unwrapped_phi, np.ndarray)
        and unwrapped_phi.ndim == 2
    ):
        if unwrapped_phi.shape[1] != 2:
            raise ValueError(
                f"2D phi array must have shape (N, 2), got {unwrapped_phi.shape}"
            )
        phi_arr = np.ascontiguousarray(unwrapped_phi[:, 0], dtype=np.float64)
        psi_arr = np.ascontiguousarray(unwrapped_phi[:, 1], dtype=np.float64)
        if labels is not None:
            resolved_labels = to_str_opt_list(labels, data=data)
    else:
        if psi is None:
            raise ValueError("'psi' must be provided when 'phi' is 1D")
        phi_arr = _to_float_1d(unwrapped_phi, data=data, name="phi")
        psi_arr = _to_float_1d(psi, data=data, name="psi")
        if labels is not None:
            resolved_labels = to_str_opt_list(labels, data=data)

    if phi_arr.size != psi_arr.size:
        raise ValueError(
            f"phi length ({phi_arr.size}) must match psi length ({psi_arr.size})"
        )
    if resolved_labels is not None and len(resolved_labels) != phi_arr.size:
        raise ValueError(
            f"labels length ({len(resolved_labels)}) must match phi length ({phi_arr.size})"
        )

    eff_marker_size = float(marker_size)
    dark = is_dark_axes(ax)
    if highlight_outliers:
        eff_outlier_size = (
            32.0 if outlier_marker_size is None else float(outlier_marker_size)
        )
        eff_label_outliers = True if label_outliers is None else bool(label_outliers)
        eff_outlier_color = _coerce_color(outlier_point_color)
    else:
        eff_outlier_size = (
            eff_marker_size
            if outlier_marker_size is None
            else float(outlier_marker_size)
        )
        eff_label_outliers = False if label_outliers is None else bool(label_outliers)
        eff_outlier_color = _coerce_color(
            outlier_point_color
            if outlier_point_color is not None
            else favored_point_color
        ) or ("#90cdf4" if dark else "#1e3a5f")

    eff_show_region_labels = (
        bool(show_regions) if show_region_labels is None else bool(show_region_labels)
    )

    res = handle.add_ramachandran(
        axes_id,
        phi_arr,
        psi_arr,
        labels=resolved_labels,
        favored_region_color=_coerce_color(favored_region_color),
        favored_region_alpha=float(favored_region_alpha) if show_regions else 0.0,
        allowed_region_color=_coerce_color(allowed_region_color),
        allowed_region_alpha=float(allowed_region_alpha) if show_regions else 0.0,
        favored_point_color=_coerce_color(favored_point_color),
        allowed_point_color=_coerce_color(allowed_point_color),
        outlier_point_color=eff_outlier_color,
        marker_size=eff_marker_size,
        outlier_marker_size=eff_outlier_size,
        point_alpha=float(point_alpha),
        show_crosshairs=bool(show_crosshairs),
        show_region_labels=False,
        label_outliers=eff_label_outliers,
        show_legend=bool(show_legend),
        zorder=opt_int(zorder),
    )

    if eff_show_region_labels:
        _emit_ramachandran_region_labels(handle, axes_id, dark=dark)

    apply_axes_post(
        ax,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend=legend,
        legend_kw=legend_kw,
    )
    return {
        "favored_count": int(res["favored_count"]),
        "allowed_count": int(res["allowed_count"]),
        "outlier_count": int(res["outlier_count"]),
        "total_valid": int(res["total_valid"]),
        "favored_pct": float(res["favored_pct"]),
        "allowed_pct": float(res["allowed_pct"]),
        "outlier_pct": float(res["outlier_pct"]),
        "classifications": list(res["classifications"]),
    }
