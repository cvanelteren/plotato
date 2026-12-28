"""Public :func:`clustermap` entrypoint orchestrating clustering, layout, and drawing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal
from .._typing import ArrayLike, ColormapLike, DataContainer, NormLike

from ._clustermap_data import ClusterGrid, _AxisSpec
from ._clustermap_render import (
    _build_clustermap_figure,
    _draw_clustermap_heatmap,
    _prepare_clustermap_inputs,
)


def clustermap(
    data: ArrayLike | DataContainer,
    *,
    metric: str = "euclidean",
    method: str = "ward",
    row_cluster: bool = True,
    col_cluster: bool = True,
    row_colors: Any = None,
    col_colors: Any = None,
    z_score: _AxisSpec | None = None,
    standard_scale: _AxisSpec | None = None,
    cmap: ColormapLike = "RdBu_r",
    figsize: tuple[float, float] | None = None,
    center: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    robust: bool = False,
    annot: bool | Any = False,
    fmt: str | None = None,
    annot_fontsize: float = 7.5,
    annot_kws: Mapping[str, object] | None = None,
    cbar: bool = True,
    cbar_label: str | None = None,
    cbar_loc: str = "r",
    cbar_kw: Mapping[str, object] | None = None,
    dendrogram_ratio: float | tuple[float, float] = 0.2,
    colors_ratio: float | tuple[float, float] = 0.035,
    wspace: float | None = None,
    hspace: float | None = None,
    dendrogram_color: str | None = None,
    dendrogram_linewidth: float = 1.0,
    xticklabels: bool | int | Sequence[str] | Literal["auto"] = "auto",
    yticklabels: bool | int | Sequence[str] | Literal["auto"] = "auto",
    xlabel: str | None = None,
    ylabel: str | None = None,
    xrotation: float | None = None,
    yrotation: float | None = None,
    title: str | None = None,
    row_color_labels: Sequence[str] | None = None,
    col_color_labels: Sequence[str] | None = None,
    row_color_edgecolor: str = "none",
    col_color_edgecolor: str = "none",
    mask: Any = None,
    norm: NormLike | None = None,
    linewidths: float = 0.0,
    linecolor: str = "white",
    theme: str | None = None,
    dpi: float | None = None,
    tree_kws: Mapping[str, object] | None = None,
    **heatmap_kwargs: Any,
) -> ClusterGrid:
    r"""Plot a hierarchically clustered matrix heatmap with aligned dendrograms and color tracks.

    Clusters rows and/or columns using pure-Rust Lance-Williams agglomerative
    clustering, optionally standardizes rows or columns via z-score or min-max
    scaling, and arranges dendrograms, categorical or color annotation strips,
    and the reordered heatmap in a synchronized :class:`GridSpec` layout.

    Parameters
    ----------
    data : 2D ndarray, pandas.DataFrame, polars.DataFrame, or xarray.DataArray
        Two-dimensional numeric matrix of shape ``(n_rows, n_cols)``. Pandas
        index/column labels, Polars leading string ID columns and column names,
        and xarray dimension coordinates are automatically used for tick labels
        and default axis titles.
    metric : str, default 'euclidean'
        Pairwise distance metric for hierarchical clustering (``'euclidean'``,
        ``'correlation'``/``'pearson'``, ``'cosine'``, ``'manhattan'``/``'cityblock'``).
    method : str, default 'ward'
        Linkage criterion (``'ward'``, ``'average'``, ``'complete'``, or
        ``'single'``). ``'ward'`` requires ``metric='euclidean'``.
    row_cluster : bool, default True
        Whether to hierarchically cluster rows and display the left dendrogram.
    col_cluster : bool, default True
        Whether to hierarchically cluster columns and display the top dendrogram.
    row_colors : sequence, Mapping, pandas.Series, pandas.DataFrame, or None, optional
        One or more side color/category annotation tracks aligned with matrix rows.
        Accepts raw color strings/RGB tuples (length ``n_rows``), categorical labels
        auto-mapped to a colorblind-safe palette, a sequence of tracks, a dict of
        ``{track_name: values}``, or a pandas Series/DataFrame aligned by index.
    col_colors : sequence, Mapping, pandas.Series, pandas.DataFrame, or None, optional
        One or more top color/category annotation tracks aligned with matrix columns,
        accepting the same formats as ``row_colors``.
    z_score : {0, 1, 'row', 'rows', 'col', 'cols', 'column', 'columns'} or None, optional
        Axis along which to apply mean-zero unit-variance z-score standardization
        before clustering. Mutually exclusive with ``standard_scale``.
    standard_scale : {0, 1, 'row', 'rows', 'col', 'cols', 'column', 'columns'} or None, optional
        Axis along which to linearly rescale values to ``[0, 1]`` before
        clustering. Mutually exclusive with ``z_score``.
    cmap : str or Colormap, default 'RdBu_r'
        Colormap name or Plotato :class:`Colormap` instance for the heatmap cells.
    figsize : tuple of (float, float), optional
        Explicit figure width and height in inches. Auto-sized from matrix
        dimensions, dendrograms, color tracks, and colorbar when ``None``.
    center : float, optional
        Data value at which to center a diverging color scale (for example ``0.0``).
    vmin : float, optional
        Lower bound of the heatmap color normalization.
    vmax : float, optional
        Upper bound of the heatmap color normalization.
    robust : bool, default False
        When ``True`` and ``vmin``/``vmax`` are omitted, compute robust color
        limits from the 2nd and 98th percentiles of finite heatmap values.
    annot : bool or 2D array-like, default False
        If ``True``, annotate every finite cell with its formatted numeric value.
        If a 2D array of shape ``(n_rows, n_cols)`` is passed, display those custom
        strings/values in the reordered cells.
    fmt : str, optional
        Python format specifier (for example ``'.2f'`` or ``'.1e'``) used when
        ``annot=True``.
    annot_fontsize : float, default 7.5
        Font size in points for cell text annotations.
    annot_kws : Mapping of str to Any, optional
        Extra keyword arguments forwarded to ``ax_heatmap.text`` for cell labels.
    cbar : bool, default True
        Whether to attach a colorbar to the heatmap axes.
    cbar_label : str, optional
        Title label displayed on the heatmap colorbar.
    cbar_loc : str, default 'r'
        Colorbar placement side (``'r'``, ``'l'``, ``'t'``, or ``'b'``).
    cbar_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax_heatmap.colorbar``.
    dendrogram_ratio : float or tuple of (float, float), default 0.2
        Relative size of the dendrogram panels versus the heatmap, either as a
        single scalar or ``(row_dendrogram_ratio, col_dendrogram_ratio)``.
    colors_ratio : float or tuple of (float, float), default 0.035
        Relative thickness per annotation color track versus the heatmap, either
        as a scalar or ``(row_colors_ratio, col_colors_ratio)``.
    wspace : float, optional
        Horizontal GridSpec spacing between left panels and the heatmap
        (defaults to ``0.04``).
    hspace : float, optional
        Vertical GridSpec spacing between top panels and the heatmap
        (defaults to ``0.04``).
    dendrogram_color : str, optional
        Line color applied to both row and column dendrogram branches.
    dendrogram_linewidth : float, default 1.0
        Line width in points for dendrogram branches.
    xticklabels : bool, int, sequence of str, or 'auto', default 'auto'
        Controls column tick labels: ``'auto'`` shows labels when legible,
        ``True``/``False`` forces all or none, an integer ``k`` labels every
        ``k``-th column, or a sequence supplies custom labels.
    yticklabels : bool, int, sequence of str, or 'auto', default 'auto'
        Controls row tick labels with the same options as ``xticklabels``.
    xlabel : str, optional
        X-axis title for the heatmap (overrides DataFrame/xarray column name).
    ylabel : str, optional
        Y-axis title for the heatmap (overrides DataFrame/xarray row name).
    xrotation : float, optional
        Counter-clockwise rotation angle in degrees for column tick labels.
    yrotation : float, optional
        Counter-clockwise rotation angle in degrees for row tick labels.
    title : str, optional
        Figure suptitle placed above the clustermap.
    row_color_labels : sequence of str, optional
        Explicit names for ``row_colors`` tracks when passing unlabeled sequences.
    col_color_labels : sequence of str, optional
        Explicit names for ``col_colors`` tracks when passing unlabeled sequences.
    row_color_edgecolor : str, default 'none'
        Cell border color drawn around ``row_colors`` rectangles.
    col_color_edgecolor : str, default 'none'
        Cell border color drawn around ``col_colors`` rectangles.
    mask : 2D array-like of bool or None, optional
        Boolean array of shape ``(n_rows, n_cols)`` where ``True`` entries are
        masked to ``NaN`` in the displayed heatmap (after clustering).
    norm : Normalize or None, optional
        Optional Plotato color normalization object (for example ``DivergingNorm``)
        passed through to the heatmap renderer.
    linewidths : float, default 0.0
        Gridline stroke width separating adjacent heatmap cells.
    linecolor : str, default 'white'
        Stroke color for cell-separating gridlines when ``linewidths > 0``.
    theme : str, optional
        Named Plotato theme applied to the created figure.
    dpi : float, optional
        Figure resolution in dots per inch for raster exports.
    tree_kws : Mapping of str to Any, optional
        Additional keyword arguments forwarded to the dendrogram renderer.
    **heatmap_kwargs : Any
        Additional keyword arguments forwarded to ``ax_heatmap.heatmap`` (note
        that fixed ``aspect``, ``extent``, and ``transpose=True`` are rejected
        to preserve dendrogram alignment).

    Returns
    -------
    ClusterGrid
        Result object exposing ``fig``, ``ax_heatmap``, dendrogram/color-track
        axes, ``row_order``, ``col_order``, ``data2d``, and category palettes.

    Raises
    ------
    ValueError
        If both ``z_score`` and ``standard_scale`` are set, ``method='ward'``
        is paired with a non-Euclidean ``metric``, or array/mask/color-track
        shapes disagree with ``data``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(21)
    >>> genes = [f"GENE{i + 1}" for i in range(12)]
    >>> samples = [f"S{j + 1}" for j in range(10)]
    >>> base = rng.normal(0.0, 0.5, size=(12, 10))
    >>> base[:6, :5] += 2.2
    >>> base[6:, 5:] += 2.0
    >>> cohorts = ["Responder"] * 5 + ["Non-responder"] * 5
    >>> grid = plt.clustermap(
    ...     base,
    ...     z_score="row",
    ...     cmap="RdBu_r",
    ...     center=0.0,
    ...     col_colors={"Response": cohorts},
    ...     xticklabels=samples,
    ...     yticklabels=genes,
    ...     cbar_label=r"Expression ($z$-score)",
    ...     title="Differential Gene Module Clustermap",
    ... )
    >>> grid.fig.save("gene_clustermap.svg")
    """
    if z_score is not None and standard_scale is not None:
        raise ValueError("Cannot specify both 'z_score' and 'standard_scale'")
    prep = _prepare_clustermap_inputs(
        data,
        metric=metric,
        method=method,
        row_cluster=row_cluster,
        col_cluster=col_cluster,
        row_colors=row_colors,
        col_colors=col_colors,
        z_score=z_score,
        standard_scale=standard_scale,
        center=center,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        row_color_labels=row_color_labels,
        col_color_labels=col_color_labels,
        mask=mask,
        heatmap_kwargs=heatmap_kwargs,
    )
    panels = _build_clustermap_figure(
        prep,
        metric=metric,
        method=method,
        row_cluster=row_cluster,
        col_cluster=col_cluster,
        figsize=figsize,
        cbar=cbar,
        dendrogram_ratio=dendrogram_ratio,
        colors_ratio=colors_ratio,
        wspace=wspace,
        hspace=hspace,
        dendrogram_color=dendrogram_color,
        dendrogram_linewidth=dendrogram_linewidth,
        title=title,
        theme=theme,
        dpi=dpi,
        tree_kws=tree_kws,
    )
    mappable, row_palettes, col_palettes = _draw_clustermap_heatmap(
        prep,
        panels,
        row_cluster=row_cluster,
        z_score=z_score,
        standard_scale=standard_scale,
        cmap=cmap,
        robust=robust,
        fmt=fmt,
        annot_fontsize=annot_fontsize,
        annot_kws=annot_kws,
        cbar=cbar,
        cbar_label=cbar_label,
        cbar_loc=cbar_loc,
        cbar_kw=cbar_kw,
        xticklabels=xticklabels,
        yticklabels=yticklabels,
        xlabel=xlabel,
        ylabel=ylabel,
        xrotation=xrotation,
        yrotation=yrotation,
        row_color_edgecolor=row_color_edgecolor,
        col_color_edgecolor=col_color_edgecolor,
        norm=norm,
        linewidths=linewidths,
        linecolor=linecolor,
    )

    return ClusterGrid(
        fig=panels.fig,
        ax_heatmap=panels.ax_heatmap,
        ax_row_dendrogram=panels.ax_row_dendrogram,
        ax_col_dendrogram=panels.ax_col_dendrogram,
        ax_row_colors=panels.ax_row_colors,
        ax_col_colors=panels.ax_col_colors,
        row_order=prep.row_order,
        col_order=prep.col_order,
        mappable=mappable,
        data=prep.processed,
        data2d=prep.data2d,
        row_labels=[prep.extracted.row_labels[i] for i in prep.row_order],
        col_labels=[prep.extracted.col_labels[j] for j in prep.col_order],
        row_linkage=prep.row_linkage,
        col_linkage=prep.col_linkage,
        row_color_palettes=row_palettes,
        col_color_palettes=col_palettes,
    )
