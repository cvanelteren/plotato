"""Facet, label, limit, scale, and theme components for Grammar+."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ._grammar import Grammar
from ._grammar_plus_core import GrammarComponent


@dataclass(frozen=True)
class FacetWrap(GrammarComponent):
    """Immutable 1D wrapped faceting component for `ggplot(...) + facet_wrap(...)`."""

    by: str
    ncol: int | None = None
    scales: str = "fixed"
    order: tuple[str, ...] | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.facet_wrap(
            self.by,
            ncol=self.ncol,
            scales=self.scales,
            order=self.order,
        )


def facet_wrap(
    facets: str,
    *,
    ncol: int | None = None,
    scales: str = "fixed",
    order: Sequence[Any] | None = None,
) -> FacetWrap:
    """Wrap 1D facet panels across `ncol` columns.

    Accepts either a bare column name (e.g. `"panel"`) or ggplot2 formula
    syntax (e.g. `"~panel"`).

    Parameters
    ----------
    facets : str
        Column name to facet by (leading `~` is stripped automatically).
    ncol : int, optional
        Number of panel columns.
    scales : {"fixed", "free", "free_x", "free_y"}, default "fixed"
        Axis sharing behavior across panels.
    order : sequence, optional
        Explicit panel ordering.

    Returns
    -------
    FacetWrap
        Immutable faceting component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 30)
    >>> data = {"x": np.tile(x, 3), "y": np.concatenate([np.sin(x), np.cos(x), np.exp(-0.4 * x)]), "mode": ["A"] * 30 + ["B"] * 30 + ["C"] * 30}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_line() + plt.facet_wrap("mode", ncol=2)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    col = str(facets).strip()
    if col.startswith("~"):
        col = col[1:].strip()
    if not col:
        raise ValueError("facet_wrap() requires a non-empty column name")
    return FacetWrap(
        by=col,
        ncol=int(ncol) if ncol is not None else None,
        scales=str(scales).strip().lower(),
        order=tuple(str(v) for v in order) if order is not None else None,
    )


@dataclass(frozen=True)
class FacetGrid(GrammarComponent):
    """Immutable 2D grid faceting component for `ggplot(...) + facet_grid(...)`."""

    rows: str | None = None
    cols: str | None = None
    share_x: bool = True
    share_y: bool = True
    row_order: tuple[str, ...] | None = None
    col_order: tuple[str, ...] | None = None
    margin_titles: bool | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.facet_grid(
            rows=self.rows,
            cols=self.cols,
            share_x=self.share_x,
            share_y=self.share_y,
            row_order=self.row_order,
            col_order=self.col_order,
            margin_titles=self.margin_titles,
        )


def facet_grid(
    rows: str | None = None,
    cols: str | None = None,
    *,
    scales: str = "fixed",
    share_x: bool | None = None,
    share_y: bool | None = None,
    row_order: Sequence[Any] | None = None,
    col_order: Sequence[Any] | None = None,
    margin_titles: bool | None = None,
) -> FacetGrid:
    """Arrange panels in a 2D matrix conditioned on `rows` and/or `cols`.

    Supports both keyword/positional column names (`facet_grid("dose", "cohort")`)
    and ggplot2 formula strings (`facet_grid("dose ~ cohort")`, `facet_grid(". ~ cohort")`).

    Parameters
    ----------
    rows : str, optional
        Row faceting column name or `"row_col ~ col_col"` formula string.
    cols : str, optional
        Column faceting column name.
    scales : {"fixed", "free", "free_x", "free_y"}, default "fixed"
        Axis sharing preset when `share_x`/`share_y` are omitted.
    share_x, share_y : bool, optional
        Explicit axis sharing flags overriding `scales`.
    row_order, col_order : sequence, optional
        Explicit row or column facet level ordering.
    margin_titles : bool, optional
        Place facet strip labels on the outer top/right margins.

    Returns
    -------
    FacetGrid
        Immutable grid faceting component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0, 20)
    >>> data = {
    ...     "x": np.tile(x, 4),
    ...     "y": np.concatenate([x, 2 * x, x ** 2, np.sqrt(x)]),
    ...     "dose": ["Low"] * 40 + ["High"] * 40,
    ...     "cohort": (["Ctrl"] * 20 + ["Drug"] * 20) * 2,
    ... }
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_line() + plt.facet_grid("dose ~ cohort")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_rows = rows
    eff_cols = cols
    if isinstance(rows, str) and "~" in rows and cols is None:
        lhs, rhs = rows.split("~", 1)
        lhs_s = lhs.strip()
        rhs_s = rhs.strip()
        eff_rows = None if lhs_s in ("", ".") else lhs_s
        eff_cols = None if rhs_s in ("", ".") else rhs_s

    sc = str(scales).strip().lower()
    if sc not in ("fixed", "free", "free_x", "free_y"):
        raise ValueError(
            f"Unknown facet_grid scales {scales!r}; expected 'fixed', 'free', 'free_x', or 'free_y'"
        )
    sx = (sc in ("fixed", "free_y")) if share_x is None else bool(share_x)
    sy = (sc in ("fixed", "free_x")) if share_y is None else bool(share_y)
    return FacetGrid(
        rows=str(eff_rows) if eff_rows is not None else None,
        cols=str(eff_cols) if eff_cols is not None else None,
        share_x=sx,
        share_y=sy,
        row_order=tuple(str(v) for v in row_order) if row_order is not None else None,
        col_order=tuple(str(v) for v in col_order) if col_order is not None else None,
        margin_titles=margin_titles,
    )


@dataclass(frozen=True)
class Labs(GrammarComponent):
    """Immutable label configuration component for `ggplot(...) + labs(...)`."""

    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    color: str | None = None
    shape: str | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.labs(
            title=self.title,
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            color=self.color,
            shape=self.shape,
        )


def labs(
    *,
    title: str | None = None,
    x: str | None = None,
    y: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    color: str | None = None,
    colour: str | None = None,
    fill: str | None = None,
    shape: str | None = None,
) -> Labs:
    """Configure figure title, axis labels, and legend/colorbar titles.

    Parameters
    ----------
    title : str, optional
        Figure suptitle.
    x, xlabel : str, optional
        Horizontal axis label.
    y, ylabel : str, optional
        Vertical axis label.
    color, colour, fill : str, optional
        Color legend or colorbar title.
    shape : str, optional
        Shape legend title.

    Returns
    -------
    Labs
        Immutable labels component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 6.0, 50)
    >>> data = {"t": t, "v": np.exp(-0.4 * t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "v")) + plt.geom_line() + plt.labs(title="Decay", x="Time ($t$, s)", y="Voltage ($V$)")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_x = x if x is not None else xlabel
    eff_y = y if y is not None else ylabel
    eff_c = color if color is not None else (colour if colour is not None else fill)
    return Labs(
        title=str(title) if title is not None else None,
        xlabel=str(eff_x) if eff_x is not None else None,
        ylabel=str(eff_y) if eff_y is not None else None,
        color=str(eff_c) if eff_c is not None else None,
        shape=str(shape) if shape is not None else None,
    )


@dataclass(frozen=True)
class Lims(GrammarComponent):
    """Immutable axis limit component for `ggplot(...) + lims(...)`."""

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.lims(x=self.xlim, y=self.ylim)


def _validate_lim_pair(
    pair: Sequence[float] | None, name: str
) -> tuple[float, float] | None:
    if pair is None:
        return None
    vals = [float(v) for v in pair]
    if len(vals) != 2 or not all(math.isfinite(v) for v in vals):
        raise ValueError(
            f"{name} must be a 2-tuple of finite numbers (min, max), got {pair!r}"
        )
    return (vals[0], vals[1])


def lims(
    *,
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
    xlim: Sequence[float] | None = None,
    ylim: Sequence[float] | None = None,
) -> Lims:
    """Set explicit x-axis and/or y-axis limits for `ggplot(...) + lims(...)`.

    Parameters
    ----------
    x, xlim : tuple of (float, float), optional
        Lower and upper horizontal axis limits.
    y, ylim : tuple of (float, float), optional
        Lower and upper vertical axis limits.

    Returns
    -------
    Lims
        Immutable axis-limits component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 60)
    >>> data = {"t": t, "y": np.sin(t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "y")) + plt.geom_line() + plt.lims(x=(0.0, 6.0), y=(-1.2, 1.2))).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_x = _validate_lim_pair(x if x is not None else xlim, "x")
    eff_y = _validate_lim_pair(y if y is not None else ylim, "y")
    return Lims(xlim=eff_x, ylim=eff_y)


@dataclass(frozen=True)
class ScaleAxis(GrammarComponent):
    """Immutable x- or y-axis scale component."""

    axis: str
    kind: str = "linear"
    base: float = 10.0
    linthresh: float = 1.0
    linscale: float = 1.0
    linear_width: float = 1.0
    limits: tuple[float, float] | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        if self.axis == "x":
            return plot.scale_x(
                self.kind,
                base=self.base,
                linthresh=self.linthresh,
                linscale=self.linscale,
                linear_width=self.linear_width,
                limits=self.limits,
            )
        return plot.scale_y(
            self.kind,
            base=self.base,
            linthresh=self.linthresh,
            linscale=self.linscale,
            linear_width=self.linear_width,
            limits=self.limits,
        )


def scale_x_log10(
    *,
    base: float = 10.0,
    limits: Sequence[float] | None = None,
) -> ScaleAxis:
    """Configure a base-10 logarithmic x-axis scale for `ggplot(...) + scale_x_log10()`.

    Parameters
    ----------
    base : float, default 10.0
        Logarithm base.
    limits : tuple of (float, float), optional
        Optional x-axis limits.

    Returns
    -------
    ScaleAxis
        Immutable x-scale component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> freq = np.geomspace(1.0, 1e4, 60)
    >>> data = {"freq": freq, "gain": 1.0 / np.sqrt(1.0 + (freq / 100.0) ** 2)}
    >>> fig = (plt.ggplot(data, plt.aes("freq", "gain")) + plt.geom_line() + plt.scale_x_log10()).render()
    >>> assert len(fig.to_svg()) > 0
    """
    return ScaleAxis(
        axis="x",
        kind="log",
        base=float(base),
        limits=_validate_lim_pair(limits, "limits"),
    )


def scale_y_log10(
    *,
    base: float = 10.0,
    limits: Sequence[float] | None = None,
) -> ScaleAxis:
    """Configure a base-10 logarithmic y-axis scale for `ggplot(...) + scale_y_log10()`.

    Parameters
    ----------
    base : float, default 10.0
        Logarithm base.
    limits : tuple of (float, float), optional
        Optional y-axis limits.

    Returns
    -------
    ScaleAxis
        Immutable y-scale component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 60)
    >>> data = {"t": t, "counts": 1e4 * np.exp(-0.5 * t)}
    >>> fig = (plt.ggplot(data, plt.aes("t", "counts")) + plt.geom_line() + plt.scale_y_log10()).render()
    >>> assert len(fig.to_svg()) > 0
    """
    return ScaleAxis(
        axis="y",
        kind="log",
        base=float(base),
        limits=_validate_lim_pair(limits, "limits"),
    )


@dataclass(frozen=True)
class ScaleColorCmap(GrammarComponent):
    """Immutable color palette / colormap scale component."""

    palette: str | None = None
    colors: tuple[str, ...] | None = None
    order: tuple[str, ...] | None = None
    limits: tuple[float, float] | None = None
    discrete: bool | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.scale_color(
            palette=self.palette,
            colors=self.colors,
            order=self.order,
            limits=self.limits,
            discrete=self.discrete,
        )


def scale_color_cmap(
    cmap: str | None = None,
    *,
    palette: str | None = None,
    colors: Sequence[str] | None = None,
    order: Sequence[Any] | None = None,
    limits: Sequence[float] | None = None,
    discrete: bool | None = None,
) -> ScaleColorCmap:
    """Configure a Plotato colormap or palette scale for `ggplot(...) + scale_color_cmap(...)`.

    Parameters
    ----------
    cmap : str, optional
        Named Plotato colormap or color cycle (e.g. `"Viridis"`, `"wada_terra"`, `"okabe_ito"`).
    palette : str, optional
        Alias for `cmap`.
    colors : sequence of str, optional
        Explicit list of hex/CSS colors for categorical levels.
    order : sequence, optional
        Explicit categorical level ordering.
    limits : tuple of (float, float), optional
        Explicit `(vmin, vmax)` bounds for continuous color scales.
    discrete : bool, optional
        Force discrete or continuous color interpretation.

    Returns
    -------
    ScaleColorCmap
        Immutable color-scale component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 40)
    >>> data = {"x": np.concatenate([x, x]), "y": np.concatenate([np.sin(x), np.cos(x)]), "grp": ["A"] * 40 + ["B"] * 40}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y", color="grp")) + plt.geom_line() + plt.scale_color_cmap("okabe_ito")).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_pal = cmap if cmap is not None else palette
    return ScaleColorCmap(
        palette=str(eff_pal) if eff_pal is not None else None,
        colors=tuple(str(c) for c in colors) if colors is not None else None,
        order=tuple(str(v) for v in order) if order is not None else None,
        limits=_validate_lim_pair(limits, "limits"),
        discrete=discrete,
    )


@dataclass(frozen=True)
class ThemePlotato(GrammarComponent):
    """Immutable Plotato theme and layout component."""

    name: str | None = None
    grid: bool | None = None
    figsize: tuple[float, float] | None = None
    refwidth: float | None = None
    aspect: float | None = None
    dpi: float | None = None
    legend_loc: str | None = None
    show_legend: bool | None = None
    abc: str | None = None

    def _apply_to(self, plot: Grammar) -> Grammar:
        return plot.theme(
            self.name,
            grid=self.grid,
            figsize=self.figsize,
            refwidth=self.refwidth,
            aspect=self.aspect,
            dpi=self.dpi,
            legend_loc=self.legend_loc,
            show_legend=self.show_legend,
            abc=self.abc,
        )


def theme_plotato(
    name: str | None = None,
    *,
    grid: bool | None = None,
    figsize: tuple[float, float] | None = None,
    refwidth: float | None = None,
    aspect: float | None = None,
    dpi: float | None = None,
    legend_loc: str | None = None,
    legend_position: str | None = None,
    show_legend: bool | None = None,
    abc: str | None = None,
) -> ThemePlotato:
    """Configure Plotato theme, layout sizing, legend placement, and panel lettering.

    Parameters
    ----------
    name : {"ultraplot", "publication", "nature", "dark"}, optional
        Built-in Plotato theme preset.
    grid : bool, optional
        Enable or disable panel gridlines.
    figsize : tuple of (float, float), optional
        Explicit figure `(width, height)` in inches.
    refwidth : float, optional
        Reference panel width in inches.
    aspect : float, optional
        Reference panel width/height aspect ratio.
    dpi : float, optional
        Output raster DPI.
    legend_loc, legend_position : str, optional
        Legend placement (`"right"`, `"bottom"`, `"top"`, `"left"`, or `"none"` to hide).
    show_legend : bool, optional
        Explicitly show or hide unified figure legends and colorbars.
    abc : str, optional
        Automatic panel lettering format (e.g. `"(a)"`, `"A."`).

    Returns
    -------
    ThemePlotato
        Immutable theme component composable via ``+``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 50)
    >>> data = {"x": x, "y": np.sin(x) * np.exp(-0.2 * x)}
    >>> fig = (plt.ggplot(data, plt.aes("x", "y")) + plt.geom_line() + plt.theme_plotato("publication", grid=True)).render()
    >>> assert len(fig.to_svg()) > 0
    """
    eff_loc = legend_loc
    eff_show = show_legend
    if legend_position is not None:
        lp = str(legend_position).strip().lower()
        if lp == "none":
            eff_show = False
        else:
            eff_loc = lp
    eff_size = (float(figsize[0]), float(figsize[1])) if figsize is not None else None
    return ThemePlotato(
        name=str(name) if name is not None else None,
        grid=grid,
        figsize=eff_size,
        refwidth=float(refwidth) if refwidth is not None else None,
        aspect=float(aspect) if aspect is not None else None,
        dpi=float(dpi) if dpi is not None else None,
        legend_loc=eff_loc,
        show_legend=eff_show,
        abc=str(abc) if abc is not None else None,
    )
