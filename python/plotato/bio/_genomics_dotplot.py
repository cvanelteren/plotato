"""Single-cell gene expression dot-plot helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from .._typing import ColorLike, ColorSequence, ColormapLike, NormLike

import numpy as np

from .._bridge import axes_bridge
from ..axes import Axes, Mappable
from ..data import _is_pandas_dataframe, _is_polars_dataframe
from ._common import (
    apply_axes_post,
    opt_float,
    opt_str,
    unwrap_container,
)
from ._common import (
    normalize_color_str as _coerce_color,
)
from ._genomics_common import (
    _is_polars_string_dtype,
    _resolve_cmap,
    _to_float_2d_or_1d,
    _to_str_list,
)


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
    pct_expressed: object,
    mean_expr: Any,
    *,
    genes: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    cmap: ColormapLike = "Viridis",
    cmap_kw: Mapping[str, Any] | None = None,
    norm: NormLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    min_dot_size: float = 8.0,
    max_dot_size: float = 220.0,
    min_pct_threshold: float = 0.0,
    edgecolor: ColorLike | ColorSequence | None = None,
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
    eff_norm = (
        getattr(norm, "to_plotato_spec")() if hasattr(norm, "to_plotato_spec") else norm
    )

    axes_bridge(ax).call_axes(
        "add_scrna_dotplot",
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
