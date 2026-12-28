"""Top-level ``subplots`` entrypoint and static overloads for Plotato."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._figure_grid_axes import SubplotGrid, _MultiPanelCount
from ._figure_grid_subplots_config import _configure_subplots_figure
from ._figure_grid_subplots_layout import _resolve_subplots_layout
from ._typing import (
    AbcLoc,
    ArrayLike,
    BackendName,
    BasemapName,
    ColorLike,
    LabelLike,
    ProjectionName,
    TransformLike,
)
from .axes import Axes

if TYPE_CHECKING:
    from .figure import Figure
    from .gridspec import GridSpec


@overload
def subplots(
    nrows: Literal[1] = 1,
    ncols: Literal[1] = 1,
    *,
    array: None = None,
    squeeze: Literal[True] = True,
    **kwargs: Any,
) -> tuple[Figure, Axes]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: Literal[False],
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Sequence[object] | np.ndarray[Any, Any],
    squeeze: bool = True,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Sequence[object] | np.ndarray[Any, Any] | GridSpec,
    ncols: int = 1,
    *,
    array: None = None,
    squeeze: bool = True,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: _MultiPanelCount,
    ncols: int = 1,
    *,
    array: None = None,
    squeeze: bool = True,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: int,
    ncols: _MultiPanelCount,
    *,
    array: None = None,
    squeeze: bool = True,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    *,
    nrows: int = 1,
    ncols: _MultiPanelCount,
    array: None = None,
    squeeze: bool = True,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: bool = True,
    **kwargs: Any,
) -> tuple[Figure, Axes | SubplotGrid]: ...


def subplots(
    nrows: int | ArrayLike | GridSpec = 1,
    ncols: int = 1,
    *,
    array: ArrayLike | None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: float | str | Sequence[float | str] | None = None,
    hspace: float | str | Sequence[float | str] | None = None,
    space: float | str | Sequence[float | str] | None = None,
    left: float | str | None = None,
    right: float | str | None = None,
    top: float | str | None = None,
    bottom: float | str | None = None,
    leftlabels: LabelLike | None = None,
    rightlabels: LabelLike | None = None,
    toplabels: LabelLike | None = None,
    bottomlabels: LabelLike | None = None,
    collabels: LabelLike | None = None,
    rowlabels: LabelLike | None = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: bool | int | str | None = None,
    sharexlabels: bool | int | str | None = None,
    sharexticklabels: bool | int | str | None = None,
    shareylimits: bool | int | str | None = None,
    shareylabels: bool | int | str | None = None,
    shareyticklabels: bool | int | str | None = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[float | str, float | str] | None = None,
    size_in: tuple[float | str, float | str] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: ColorLike | None = None,
    backend: BackendName | str | None = None,
    proj: ProjectionName
    | TransformLike
    | Sequence[ProjectionName | TransformLike | None]
    | dict[Any, Any]
    | None = None,
    projection: ProjectionName
    | TransformLike
    | Sequence[ProjectionName | TransformLike | None]
    | dict[Any, Any]
    | None = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: BasemapName | str | None = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: float | str | None = None,
    abc: bool | int | str | None = None,
    abcloc: AbcLoc | str | None = None,
    abc_loc: AbcLoc | str | None = None,
    align_row_titles: bool = False,
    outerpad: float | str | None = None,
    innerpad: float | str | None = None,
    panelpad: float | str | None = None,
    pad: float | str | None = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: object,
) -> tuple[Figure, Axes | SubplotGrid]:
    """Create a figure and a grid (or mosaic array) of subplots with UltraPlot defaults.

    Parameters
    ----------
    nrows : int, 2D sequence, or GridSpec, default 1
        Number of grid rows, a 2D integer/string mosaic array (e.g. ``[[1, 1], [2, 3]]``),
        or a :class:`GridSpec` instance.
    ncols : int, default 1
        Number of grid columns (ignored when ``nrows`` or ``array`` is a mosaic or ``GridSpec``).
    array : 2D sequence of (int or str), optional
        Explicit mosaic specification where repeated positive integers or labels span
        multiple grid cells and ``0`` / ``"."`` leaves an empty slot.
    squeeze : bool, default True
        When ``True``, a single subplot returns ``(fig, ax)``; when ``False``,
        always returns ``(fig, SubplotGrid)``.
    width_ratios : sequence of float, optional
        Relative column widths of length ``ncols``.
    wratios : sequence of float, optional
        UltraPlot alias for ``width_ratios``.
    height_ratios : sequence of float, optional
        Relative row heights of length ``nrows``.
    hratios : sequence of float, optional
        UltraPlot alias for ``height_ratios``.
    refwidth : float or str, optional
        Target width of the reference subplot in inches or unit string (e.g. ``"8cm"``).
    ref_width_in : float or str, optional
        Snake-case alias for ``refwidth`` in inches.
    axwidth : float or str, optional
        UltraPlot alias for ``refwidth``.
    refheight : float or str, optional
        Target height of the reference subplot in inches or unit string.
    axheight : float or str, optional
        UltraPlot alias for ``refheight``.
    refaspect : float, optional
        Target width-to-height aspect ratio of the reference subplot.
    ref_aspect : float, optional
        Snake-case alias for ``refaspect``.
    aspect : float, optional
        Shorthand alias for ``refaspect`` (or figure aspect when ``journal`` is set).
    refnum : int, optional
        One-based index of the reference subplot used with ``refwidth`` / ``refheight``.
    ref : int, optional
        Shorthand alias for ``refnum``.
    journal : str, optional
        Publication journal width/typography preset (e.g. ``"nature"``, ``"nat1"``,
        ``"nat2"``, ``"science"``, ``"pnas"``, ``"ieee"``, ``"aps"``, ``"cell"``).
    columns : float, default 1.0
        Column span multiplier (typically ``1``, ``1.5``, or ``2``) applied with ``journal``.
    figwidth : float or str, optional
        Explicit overall figure width in inches or unit string.
    figheight : float or str, optional
        Explicit overall figure height in inches or unit string.
    wspace : float, str, or sequence, optional
        Horizontal spacing between subplot columns (inches, unit string, or per-gap list).
    hspace : float, str, or sequence, optional
        Vertical spacing between subplot rows (inches, unit string, or per-gap list).
    space : float or str, optional
        Uniform spacing fallback applied to both ``wspace`` and ``hspace`` when unset.
    left : float or str, optional
        Left outer figure margin in inches or unit string.
    right : float or str, optional
        Right outer figure margin in inches or unit string.
    top : float or str, optional
        Top outer figure margin in inches or unit string.
    bottom : float or str, optional
        Bottom outer figure margin in inches or unit string.
    leftlabels : sequence of str, optional
        Row super-labels placed along the left side of the grid.
    rightlabels : sequence of str, optional
        Row super-labels placed along the right side of the grid.
    toplabels : sequence of str, optional
        Column super-labels placed across the top of the grid.
    bottomlabels : sequence of str, optional
        Column super-labels placed across the bottom of the grid.
    collabels : sequence of str, optional
        UltraPlot alias for ``toplabels`` placing column super-labels across the top edge.
    rowlabels : sequence of str, optional
        UltraPlot alias for ``leftlabels`` placing row super-labels along the left edge.
    share : bool, int, or str, optional
        Axis sharing level across rows and columns (``False``/``0`` through ``4``/``"all"``,
        ``"labels"``, ``"limits"``, ``"auto"``, ``"row"``, ``"col"``).
    sharex : bool, int, or str, optional
        Horizontal axis sharing level overriding ``share``.
    sharey : bool, int, or str, optional
        Vertical axis sharing level overriding ``share``.
    share_x : bool, int, or str, optional
        Snake-case alias for ``sharex``.
    share_y : bool, int, or str, optional
        Snake-case alias for ``sharey``.
    sharexlimits : bool, optional
        Fine-grained toggle controlling whether x-axis limits are shared across columns.
    sharexlabels : bool, optional
        Fine-grained toggle controlling whether x-axis labels are shared across columns.
    sharexticklabels : bool, optional
        Fine-grained toggle controlling whether interior x-axis tick labels are hidden.
    shareylimits : bool, optional
        Fine-grained toggle controlling whether y-axis limits are shared across rows.
    shareylabels : bool, optional
        Fine-grained toggle controlling whether y-axis labels are shared across rows.
    shareyticklabels : bool, optional
        Fine-grained toggle controlling whether interior y-axis tick labels are hidden.
    span : bool or int, optional
        Combine identical x/y axis labels into centered spanning labels across the grid
        (defaults to ``rc["subplots.span"]``, which is ``False``).
    spanx : bool or int, optional
        Override label spanning for x-axis labels only.
    spany : bool or int, optional
        Override label spanning for y-axis labels only.
    span_x : bool or int, optional
        Snake-case alias for ``spanx``.
    span_y : bool or int, optional
        Snake-case alias for ``spany``.
    figsize : tuple of (float or str, float or str), optional
        Explicit overall ``(width, height)`` in inches or unit strings.
    size_in : tuple of (float or str, float or str), optional
        Alias for ``figsize`` specifying ``(width, height)`` in inches.
    dpi : float, optional
        Default figure raster resolution in dots per inch.
    theme : str, optional
        Named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"publication"``, ``"nature"``).
    facecolor : str, tuple, or None, optional
        Figure background color as CSS/hex string, RGBA tuple, or ``"none"``/``"transparent"``.
    backend : BackendName or str, optional
        Default rendering backend for this figure (``"auto"``, ``"wgpu"``, ``"cpu"``,
        ``"svg"``, ``"pdf"``, ``"html"``, ``"typst"``).
    proj : str, Proj, dict, or sequence, optional
        Subplot projection(s) such as ``"cartesian"``, ``"polar"``, ``"3d"``, ``"globe"``,
        ``"ternary"``, ``"robinson"``, ``"mercator"``, ``"ortho"``, ``"lcc"``, or a
        per-subplot sequence/mapping indexed by 1-based subplot number.
    projection : str, Proj, dict, or sequence, optional
        Matplotlib-compatible alias for ``proj``.
    proj_kw : dict or sequence of dict, optional
        Projection keyword arguments (such as ``central_longitude`` or ``lat_0``), either
        applied to all subplots or mapped per subplot.
    subplot_kw : dict, optional
        Matplotlib-compatible dictionary of subplot creation keywords (e.g. ``projection``).
    gridspec_kw : dict, optional
        Matplotlib-compatible dictionary of grid geometry overrides (``width_ratios``,
        ``height_ratios``, ``wspace``, ``hspace``, ``left``, ``right``, ``top``, ``bottom``).
    subplotpars : Any, optional
        Optional Matplotlib ``SubplotParams``-like object supplying ``left``, ``right``,
        ``top``, ``bottom``, ``wspace``, and ``hspace`` attributes.
    basemap : str or dict, optional
        Optional slippy-tile basemap preset name (such as ``"osm"`` or ``"carto_positron"``)
        or configuration mapping applied to geographic subplots.
    elev : float, optional
        Initial 3D camera elevation angle in degrees for ``"3d"`` / ``"globe"`` subplots.
    azim : float, optional
        Initial 3D camera azimuth angle in degrees for ``"3d"`` / ``"globe"`` subplots.
    distance : float, optional
        Initial 3D camera distance multiplier for ``"3d"`` / ``"globe"`` subplots.
    fov : float, optional
        Perspective camera vertical field of view in degrees for 3D subplots.
    orthographic : bool, optional
        When ``True``, use orthographic rather than perspective projection on 3D subplots.
    suptitle : str, optional
        Centered super-title displayed above the entire subplot grid.
    figtitle : str, optional
        UltraPlot alias for ``suptitle``.
    suptitlesize : float or str, optional
        Font size in points or named size for the figure suptitle.
    abc : bool, int, or str, optional
        Automatic subplot panel labeling format (e.g. ``True``, ``"a."``, ``"(a)"``, ``"A"``).
    abcloc : str, optional
        Anchor corner or edge for automatic panel labels (e.g. ``"ul"``, ``"ur"``, ``"l"``).
    abc_loc : str, optional
        Snake-case alias for ``abcloc``.
    align_row_titles : bool, default False
        When ``True``, align panel titles horizontally across each grid row.
    outerpad : float or str, optional
        Outer padding around the entire grid in points or unit string.
    innerpad : float or str, optional
        Minimum padding between adjacent subplot bounding boxes in points or unit string.
    panelpad : float or str, optional
        Spacing between a host subplot and attached side panels/colorbars.
    pad : float or str, optional
        Shorthand alias for ``innerpad`` specifying minimum padding between adjacent subplots.
    wequal : bool, optional
        When ``True``, enforce equal column spacing across all vertical gaps.
    hequal : bool, optional
        When ``True``, enforce equal row spacing across all horizontal gaps.
    tight : bool, optional
        Enable or disable Plotato's automatic tight-layout spacing pass.
    align : bool or int, optional
        Align x and y axis labels across rows and columns.
    alignx : bool or int, optional
        Align x-axis labels along grid rows.
    aligny : bool or int, optional
        Align y-axis labels along grid columns.
    includepanels : bool, optional
        Include attached side panels when computing equal subplot grid sizing.
    order : {'C', 'F'}, optional
        Subplot numbering order: row-major ``"C"`` (default) or column-major ``"F"``.
    text_mode : {'mathtext', 'typst', 'plain'}, optional
        Text interpretation mode for titles, labels, and annotations on this figure.
    typst_preamble : str, optional
        Optional Typst preamble injected when exporting with ``text_mode="typst"``.
    **kwargs : Any
        Additional figure or axes formatting options forwarded to :meth:`Figure.format`.

    Returns
    -------
    tuple[Figure, Axes] or tuple[Figure, SubplotGrid]
        ``(fig, ax)`` for a single subplot when ``squeeze=True``, otherwise ``(fig, axs)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> t = np.linspace(0.0, 10.0, 160)
    >>> fig, axs = plt.subplots(nrows=1, ncols=2, share=True, abc="a.", figsize=(7.0, 3.0))
    >>> axs[0].plot(t, np.sin(t) + 0.1 * rng.normal(size=t.size), color="#2563eb")
    >>> axs[1].plot(t, np.cos(t) + 0.1 * rng.normal(size=t.size), color="#dc2626")
    >>> axs.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)")
    >>> assert len(axs) == 2
    """
    fig, handle, ctx = _resolve_subplots_layout(
        nrows=nrows,
        ncols=ncols,
        array=array,
        width_ratios=width_ratios,
        wratios=wratios,
        height_ratios=height_ratios,
        hratios=hratios,
        refwidth=refwidth,
        ref_width_in=ref_width_in,
        axwidth=axwidth,
        refheight=refheight,
        axheight=axheight,
        refaspect=refaspect,
        ref_aspect=ref_aspect,
        aspect=aspect,
        refnum=refnum,
        ref=ref,
        journal=journal,
        columns=columns,
        figwidth=figwidth,
        figheight=figheight,
        wspace=wspace,
        hspace=hspace,
        space=space,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        leftlabels=leftlabels,
        toplabels=toplabels,
        collabels=collabels,
        rowlabels=rowlabels,
        share=share,
        sharex=sharex,
        sharey=sharey,
        share_x=share_x,
        share_y=share_y,
        span=span,
        spanx=spanx,
        spany=spany,
        span_x=span_x,
        span_y=span_y,
        figsize=figsize,
        size_in=size_in,
        dpi=dpi,
        theme=theme,
        facecolor=facecolor,
        backend=backend,
        proj=proj,
        projection=projection,
        subplot_kw=subplot_kw,
        gridspec_kw=gridspec_kw,
        suptitle=suptitle,
        figtitle=figtitle,
        abc=abc,
        abcloc=abcloc,
        abc_loc=abc_loc,
        align_row_titles=align_row_titles,
        innerpad=innerpad,
        pad=pad,
        align=align,
        alignx=alignx,
        aligny=aligny,
    )
    return _configure_subplots_figure(
        fig,
        handle,
        ctx,
        squeeze=squeeze,
        size_in=size_in,
        figsize=figsize,
        figwidth=figwidth,
        figheight=figheight,
        dpi=dpi,
        theme=theme,
        text_mode=text_mode,
        typst_preamble=typst_preamble,
        outerpad=outerpad,
        panelpad=panelpad,
        pad=pad,
        wequal=wequal,
        hequal=hequal,
        tight=tight,
        includepanels=includepanels,
        order=order,
        space=space,
        rightlabels=rightlabels,
        bottomlabels=bottomlabels,
        proj=proj,
        projection=projection,
        proj_kw=proj_kw,
        subplot_kw=subplot_kw,
        elev=elev,
        azim=azim,
        distance=distance,
        fov=fov,
        orthographic=orthographic,
        kwargs=kwargs,
    )
