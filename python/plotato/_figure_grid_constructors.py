"""Top-level ``figure`` and ``subplot`` constructors for Plotato."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence, LabelLike

from ._figure_grid_subplots import subplots
from ._figure_helpers import _normalize_figure_facecolor
from ._typing import BackendName
from .axes import Axes

if TYPE_CHECKING:
    from .figure import Figure


def figure(
    *,
    figsize: tuple[object, object] | None = None,
    size_in: tuple[object, object] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: ColorLike | ColorSequence | None = None,
    backend: BackendName | str | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: object = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    ref: int | None = None,
    refnum: int | None = None,
    wratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | str | Sequence[float | str] | None = None,
    hspace: float | str | Sequence[float | str] | None = None,
    space: float | str | Sequence[float | str] | None = None,
    left: object = None,
    right: object = None,
    top: object = None,
    bottom: object = None,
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
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    tight: bool | None = None,
    outerpad: object = None,
    innerpad: object = None,
    panelpad: object = None,
    pad: object = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: object,
) -> Figure:
    """Create a standalone :class:`Figure` storing UltraPlot layout defaults for later subplots.

    Parameters
    ----------
    figsize : tuple of (float or str, float or str), optional
        Explicit overall figure ``(width, height)`` in inches or unit strings.
    size_in : tuple of (float or str, float or str), optional
        Alias for ``figsize`` specifying ``(width, height)`` in inches.
    dpi : float, optional
        Default output raster resolution in dots per inch.
    theme : str, optional
        Named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"nature"``).
    facecolor : str, tuple, or None, optional
        Figure background color as CSS/hex string, RGBA tuple, or ``"none"``/``"transparent"``.
    backend : BackendName or str, optional
        Default rendering backend for this figure.
    suptitle : str, optional
        Centered figure super-title.
    figtitle : str, optional
        UltraPlot alias for ``suptitle``.
    suptitlesize : float or str, optional
        Font size in points or named size for the figure suptitle.
    journal : str, optional
        Publication journal sizing/typography preset (e.g. ``"nature"``, ``"nat1"``, ``"science"``).
    columns : float, default 1.0
        Column span multiplier used with ``journal``.
    figwidth : float or str, optional
        Explicit overall figure width in inches or unit string.
    figheight : float or str, optional
        Explicit overall figure height in inches or unit string.
    refwidth : float or str, optional
        Target reference subplot width in inches or unit string.
    ref_width_in : float or str, optional
        Snake-case alias for ``refwidth``.
    axwidth : float or str, optional
        UltraPlot alias for ``refwidth``.
    refheight : float or str, optional
        Target reference subplot height in inches or unit string.
    axheight : float or str, optional
        UltraPlot alias for ``refheight``.
    refaspect : float, optional
        Target width-to-height aspect ratio of the reference subplot.
    ref_aspect : float, optional
        Snake-case alias for ``refaspect``.
    aspect : float, optional
        Shorthand alias for ``refaspect``.
    ref : int, optional
        One-based reference subplot index (alias for ``refnum``).
    refnum : int, optional
        One-based reference subplot index applied to later :meth:`Figure.subplots` calls.
    wratios : sequence of float, optional
        Default relative column widths (UltraPlot alias for ``width_ratios``).
    hratios : sequence of float, optional
        Default relative row heights (UltraPlot alias for ``height_ratios``).
    width_ratios : sequence of float, optional
        Default relative column widths forwarded to :meth:`Figure.subplots`.
    height_ratios : sequence of float, optional
        Default relative row heights forwarded to :meth:`Figure.subplots`.
    wspace : float, str, or sequence, optional
        Default horizontal inter-subplot spacing.
    hspace : float, str, or sequence, optional
        Default vertical inter-subplot spacing in inches, unit string, or per-gap list.
    space : float or str, optional
        Uniform fallback spacing applied to both ``wspace`` and ``hspace``.
    left : float or str, optional
        Left outer margin override in inches or unit string.
    right : float or str, optional
        Right outer margin override in inches or unit string.
    top : float or str, optional
        Top outer margin override in inches or unit string.
    bottom : float or str, optional
        Bottom outer margin override in inches or unit string.
    leftlabels : sequence of str, optional
        Default row super-labels placed along the left side of the subplot grid.
    rightlabels : sequence of str, optional
        Default row super-labels placed along the right side of the subplot grid.
    toplabels : sequence of str, optional
        Default column super-labels placed across the top of the subplot grid.
    bottomlabels : sequence of str, optional
        Default column super-labels placed across the bottom of the subplot grid.
    collabels : sequence of str, optional
        UltraPlot alias for ``toplabels`` placing column super-labels across the top edge.
    rowlabels : sequence of str, optional
        UltraPlot alias for ``leftlabels`` placing row super-labels along the left edge.
    share : bool, int, or str, optional
        Default axis sharing level for subplots created on this figure.
    sharex : bool, int, or str, optional
        Default horizontal axis sharing level.
    sharey : bool, int, or str, optional
        Default vertical axis sharing level.
    share_x : bool, int, or str, optional
        Snake-case alias for ``sharex``.
    share_y : bool, int, or str, optional
        Snake-case alias for ``sharey``.
    span : bool or int, optional
        Default spanning-label setting for identical x/y labels across the grid.
    spanx : bool or int, optional
        Default spanning-label override for x-axis labels.
    spany : bool or int, optional
        Default spanning-label override for y-axis labels.
    span_x : bool or int, optional
        Snake-case alias for ``spanx``.
    span_y : bool or int, optional
        Snake-case alias for ``spany``.
    align : bool or int, optional
        Align axis labels along grid rows and columns.
    alignx : bool or int, optional
        Align x-axis labels along grid rows.
    aligny : bool or int, optional
        Align y-axis labels along grid columns.
    includepanels : bool, optional
        Include attached side panels when computing equal subplot sizing.
    tight : bool, optional
        Enable or disable automatic tight layout spacing.
    outerpad : float or str, optional
        Outer padding around the figure grid in points or unit string.
    innerpad : float or str, optional
        Minimum spacing between subplot bounding boxes in points or unit string.
    panelpad : float or str, optional
        Spacing between host subplots and attached side panels.
    pad : float or str, optional
        Shorthand alias for ``innerpad`` specifying minimum padding between adjacent subplots.
    wequal : bool, optional
        Enforce equal horizontal gaps across all columns.
    hequal : bool, optional
        Enforce equal vertical gaps across all rows.
    abc : bool, int, or str, optional
        Automatic subplot panel label format (e.g. ``True``, ``"a."``, ``"(a)"``).
    abcloc : str, optional
        Anchor corner or edge for automatic panel labels.
    abc_loc : str, optional
        Snake-case alias for ``abcloc``.
    align_row_titles : bool, default False
        Align subplot titles horizontally across each grid row.
    text_mode : {'mathtext', 'typst', 'plain'}, optional
        Text interpretation mode for all text rendered on this figure.
    typst_preamble : str, optional
        Optional Typst preamble emitted during Typst exports.
    **kwargs : Any
        Additional default keyword arguments saved for subsequent ``fig.subplots()`` calls.

    Returns
    -------
    Figure
        Configured figure ready for ``fig.subplots(...)`` or ``fig.add_subplot(...)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 100)
    >>> fig = plt.figure(refwidth=2.8, share=True, abc="a.")
    >>> axs = fig.subplots(1, 2)
    >>> axs[0].plot(x, np.exp(-0.5 * x), color="#2563eb")
    >>> axs[1].plot(x, 1.0 - np.exp(-0.5 * x), color="#0f766e")
    >>> axs.format(xlabel="Time ($t$, s)", ylabel="Fraction ($f$)")
    >>> assert len(axs) == 2
    """
    eff_refnum = refnum if refnum is not None else ref
    eff_refwidth = refwidth if refwidth is not None else axwidth
    eff_refheight = refheight if refheight is not None else axheight
    eff_suptitle = suptitle if suptitle is not None else figtitle
    eff_toplabels = toplabels if toplabels is not None else collabels
    eff_leftlabels = leftlabels if leftlabels is not None else rowlabels
    norm_facecolor = (
        _normalize_figure_facecolor(facecolor) if facecolor is not None else None
    )

    stored_defaults: dict[str, object] = {}
    candidate_defaults: dict[str, object] = {
        "figsize": figsize,
        "size_in": size_in,
        "dpi": dpi,
        "theme": theme,
        "facecolor": norm_facecolor,
        "backend": backend,
        "suptitle": eff_suptitle,
        "suptitlesize": suptitlesize,
        "journal": journal,
        "columns": columns if journal is not None else None,
        "figwidth": figwidth,
        "figheight": figheight,
        "refwidth": eff_refwidth,
        "ref_width_in": ref_width_in,
        "refheight": eff_refheight,
        "refaspect": refaspect,
        "ref_aspect": ref_aspect,
        "aspect": aspect,
        "refnum": eff_refnum,
        "width_ratios": width_ratios if width_ratios is not None else wratios,
        "height_ratios": height_ratios if height_ratios is not None else hratios,
        "wspace": wspace,
        "hspace": hspace,
        "space": space,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "leftlabels": eff_leftlabels,
        "rightlabels": rightlabels,
        "toplabels": eff_toplabels,
        "bottomlabels": bottomlabels,
        "share": share,
        "sharex": sharex,
        "sharey": sharey,
        "share_x": share_x,
        "share_y": share_y,
        "span": span,
        "spanx": spanx,
        "spany": spany,
        "span_x": span_x,
        "span_y": span_y,
        "align": align,
        "alignx": alignx,
        "aligny": aligny,
        "includepanels": includepanels,
        "tight": tight,
        "outerpad": outerpad,
        "innerpad": innerpad,
        "panelpad": panelpad,
        "pad": pad,
        "wequal": wequal,
        "hequal": hequal,
        "abc": abc,
        "abcloc": abcloc,
        "abc_loc": abc_loc,
        "align_row_titles": align_row_titles if align_row_titles else None,
        "text_mode": text_mode,
        "typst_preamble": typst_preamble,
    }
    for k, v in candidate_defaults.items():
        if v is not None:
            stored_defaults[k] = v

    # Create the initial 1x1 canvas using only 1x1-safe kwargs (deferring multi-cell
    # refnum / width_ratios / height_ratios to fig.subplots() / fig.add_subplot()).
    fig, _ = subplots(
        nrows=1,
        ncols=1,
        figsize=figsize,
        size_in=size_in,
        dpi=dpi,
        theme=theme,
        facecolor=norm_facecolor,
        backend=backend,
        suptitle=eff_suptitle,
        suptitlesize=suptitlesize,
        journal=journal,
        columns=columns,
        figwidth=figwidth,
        figheight=figheight,
        refwidth=eff_refwidth,
        ref_width_in=ref_width_in,
        refheight=eff_refheight,
        refaspect=refaspect,
        ref_aspect=ref_aspect,
        aspect=aspect,
        wspace=wspace,
        hspace=hspace,
        space=space,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        leftlabels=eff_leftlabels,
        rightlabels=rightlabels,
        toplabels=eff_toplabels,
        bottomlabels=bottomlabels,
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
        align=align,
        alignx=alignx,
        aligny=aligny,
        includepanels=includepanels,
        tight=tight,
        outerpad=outerpad,
        innerpad=innerpad,
        panelpad=panelpad,
        pad=pad,
        wequal=wequal,
        hequal=hequal,
        abc=abc,
        abcloc=abcloc,
        abc_loc=abc_loc,
        align_row_titles=align_row_titles,
        text_mode=text_mode,
        typst_preamble=typst_preamble,
    )
    fig._figure_defaults = stored_defaults
    fig._is_fresh_figure = True
    if eff_refnum is not None:
        fig._refnum = int(eff_refnum)
    if kwargs:
        fig._figure_defaults.update(kwargs)
    return fig


def subplot(*args: Any, **kwargs: Any) -> Axes | tuple[Figure, Axes]:
    """Create a figure/grid and return ``(fig, ax)`` or a specific 1-based subplot :class:`Axes`.

    Parameters
    ----------
    *args : int
        Either omitted (returns ``(fig, ax)`` for a 1x1 figure), a single 3-digit
        Matplotlib shorthand integer such as ``221``, or three integers
        ``(nrows, ncols, index)`` with 1-based ``index``.
    **kwargs : Any
        Additional figure and grid options forwarded directly to :func:`subplots`.

    Returns
    -------
    Axes or tuple[Figure, Axes]
        ``(fig, ax)`` when called with no positional arguments, otherwise the requested
        1-based :class:`Axes` instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
    >>> fig, ax = plt.subplot()
    >>> ax.plot(x, np.sin(x), color="#2563eb")
    >>> ax.format(xlabel="Angle ($\\theta$, rad)", ylabel="Response ($y$)")
    >>> assert len(fig.axes) == 1
    """
    if not args:
        fig, ax = subplots(nrows=1, ncols=1, **kwargs)
        assert isinstance(ax, Axes)
        return fig, ax
    if len(args) == 1:
        pos = int(args[0])
        if 100 <= pos <= 999:
            nrows = pos // 100
            ncols = (pos // 10) % 10
            index = pos % 10
        else:
            nrows, ncols, index = 1, max(1, pos), pos
    elif len(args) == 3:
        nrows, ncols, index = int(args[0]), int(args[1]), int(args[2])
    else:
        raise TypeError(
            f"subplot() expected 0, 1, or 3 positional arguments, got {len(args)}"
        )

    if nrows < 1 or ncols < 1 or not (1 <= index <= nrows * ncols):
        raise ValueError(f"Invalid subplot specification ({nrows}, {ncols}, {index})")

    _, out = subplots(nrows=nrows, ncols=ncols, **kwargs)
    if isinstance(out, Axes):
        return out
    return out.flat[index - 1]
