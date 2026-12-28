"""Facet, scale, label, and theme methods for Plotato Grammar."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ._grammar_data import _build_axis_scale

if TYPE_CHECKING:
    from ._grammar import Grammar


if TYPE_CHECKING:
    from ._typing_hosts import _GrammarMixinHost as _MixinBase
else:
    _MixinBase = object


class _GrammarScalesMixin(_MixinBase):
    """Mixin providing methods for ``Grammar``."""

    def facet_grid(
        self,
        rows: str | None = None,
        cols: str | None = None,
        *,
        share_x: bool = True,
        share_y: bool = True,
        row_order: Sequence[object] | None = None,
        col_order: Sequence[object] | None = None,
        margin_titles: bool | None = None,
    ) -> Grammar:
        """Facet into a 2D matrix of panels conditioned on ``rows`` and/or ``cols``.

        Parameters
        ----------
        rows : str, optional
            Column name partitioning panels across grid rows.
        cols : str, optional
            Column name partitioning panels across grid columns.
        share_x : bool, default True
            Share horizontal axis limits across columns.
        share_y : bool, default True
            Share vertical axis limits across rows.
        row_order : sequence of Any, optional
            Explicit ordered sequence of row facet levels.
        col_order : sequence of Any, optional
            Explicit ordered sequence of column facet levels.
        margin_titles : bool, optional
            Place facet labels on outer top/right margins (defaults to ``True`` when both
            ``rows`` and ``cols`` are specified).

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with 2D grid faceting configured.
        """
        out = self._clone()
        mt = (
            (rows is not None and cols is not None)
            if margin_titles is None
            else bool(margin_titles)
        )
        facet: dict[str, object] = {
            "kind": "grid",
            "share_x": bool(share_x),
            "share_y": bool(share_y),
            "margin_titles": mt,
        }
        if rows is not None:
            facet["rows"] = str(rows)
        if cols is not None:
            facet["cols"] = str(cols)
        if row_order is not None:
            facet["row_order"] = [str(v) for v in row_order]
        if col_order is not None:
            facet["col_order"] = [str(v) for v in col_order]
        out._spec["facet"] = facet
        return out

    def facet_wrap(
        self,
        by: str,
        *,
        ncol: int | None = None,
        scales: str = "fixed",
        order: Sequence[object] | None = None,
    ) -> Grammar:
        """Facet into a 1D ribbon wrapped across ``ncol`` columns.

        Parameters
        ----------
        by : str
            Column name defining the facet panels.
        ncol : int, optional
            Maximum number of panel columns per row.
        scales : {'fixed', 'free', 'free_x', 'free_y'}, default 'fixed'
            Axis limit sharing mode across wrapped panels.
        order : sequence of Any, optional
            Explicit ordered sequence of facet levels.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with wrapped faceting configured.
        """
        out = self._clone()
        facet: dict[str, object] = {
            "kind": "wrap",
            "by": str(by),
            "scales": str(scales).strip().lower(),
        }
        if ncol is not None:
            facet["ncol"] = int(ncol)
        if order is not None:
            facet["order"] = [str(v) for v in order]
        out._spec["facet"] = facet
        return out

    def scale_x(
        self,
        kind: str = "linear",
        *,
        base: float = 10.0,
        linthresh: float = 1.0,
        linscale: float = 1.0,
        linear_width: float = 1.0,
        limits: tuple[float, float] | None = None,
    ) -> Grammar:
        """Configure the x-axis scale transform and optional limits.

        Parameters
        ----------
        kind : {'linear', 'log', 'symlog', 'sqrt', 'asinh'}, default 'linear'
            Axis scale transformation kind.
        base : float, default 10.0
            Logarithm base for ``"log"`` and ``"symlog"`` scales.
        linthresh : float, default 1.0
            Linear region half-width around zero for ``"symlog"``.
        linscale : float, default 1.0
            Relative visual compression of the linear zone for ``"symlog"``.
        linear_width : float, default 1.0
            Scale parameter for ``"asinh"``.
        limits : tuple of (float, float), optional
            Optional explicit ``(xmin, xmax)`` x-axis bounds.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated x-scale specification.
        """
        out = self._clone()
        out._spec["scales"]["x"] = _build_axis_scale(
            kind,
            base=base,
            linthresh=linthresh,
            linscale=linscale,
            linear_width=linear_width,
        )
        if limits is not None:
            out._spec["scales"]["xlim"] = [float(limits[0]), float(limits[1])]
        return out

    def scale_y(
        self,
        kind: str = "linear",
        *,
        base: float = 10.0,
        linthresh: float = 1.0,
        linscale: float = 1.0,
        linear_width: float = 1.0,
        limits: tuple[float, float] | None = None,
    ) -> Grammar:
        """Configure the y-axis scale transform and optional limits.

        Parameters
        ----------
        kind : {'linear', 'log', 'symlog', 'sqrt', 'asinh'}, default 'linear'
            Axis scale transformation kind.
        base : float, default 10.0
            Logarithm base for ``"log"`` and ``"symlog"`` scales.
        linthresh : float, default 1.0
            Linear region half-width around zero for ``"symlog"``.
        linscale : float, default 1.0
            Relative visual compression of the linear zone for ``"symlog"``.
        linear_width : float, default 1.0
            Scale parameter for ``"asinh"``.
        limits : tuple of (float, float), optional
            Optional explicit ``(ymin, ymax)`` y-axis bounds.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated y-scale specification.
        """
        out = self._clone()
        out._spec["scales"]["y"] = _build_axis_scale(
            kind,
            base=base,
            linthresh=linthresh,
            linscale=linscale,
            linear_width=linear_width,
        )
        if limits is not None:
            out._spec["scales"]["ylim"] = [float(limits[0]), float(limits[1])]
        return out

    def scale_color(
        self,
        *,
        palette: str | None = None,
        colors: Sequence[str] | None = None,
        order: Sequence[object] | None = None,
        limits: tuple[float, float] | None = None,
        discrete: bool | None = None,
    ) -> Grammar:
        """Configure categorical or continuous color scaling.

        Parameters
        ----------
        palette : str, optional
            Named Plotato colormap or palette cycle (e.g. ``"Viridis"``, ``"okabe_ito"``).
        colors : sequence of str, optional
            Explicit ordered sequence of CSS/hex colors for categorical levels.
        order : sequence of Any, optional
            Explicit ordering for categorical color levels.
        limits : tuple of (float, float), optional
            Explicit ``(vmin, vmax)`` bounds for continuous color scales.
        discrete : bool, optional
            Force discrete (``True``) or continuous (``False``) color mapping.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated color scale specification.
        """
        out = self._clone()
        cs: dict[str, object] = {}
        if palette is not None:
            cs["palette"] = str(palette)
        if colors is not None:
            cs["colors"] = [str(c) for c in colors]
        if order is not None:
            cs["order"] = [str(v) for v in order]
        if limits is not None:
            cs["limits"] = [float(limits[0]), float(limits[1])]
        if discrete is not None:
            cs["discrete"] = bool(discrete)
        out._spec["scales"]["color"] = cs
        return out

    def scale_size(self, min_area: float, max_area: float) -> Grammar:
        """Set output marker area range ``(min_area, max_area)`` in square points.

        Parameters
        ----------
        min_area : float
            Minimum mapped marker area in square points.
        max_area : float
            Maximum mapped marker area in square points.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated size scale bounds.
        """
        out = self._clone()
        out._spec["scales"]["size_range"] = [float(min_area), float(max_area)]
        return out

    def lims(
        self,
        *,
        x: Sequence[float] | None = None,
        y: Sequence[float] | None = None,
    ) -> Grammar:
        """Set explicit x-axis and/or y-axis limits ``(min, max)``.

        Parameters
        ----------
        x : sequence of 2 float, optional
            Explicit ``(xmin, xmax)`` horizontal axis limits.
        y : sequence of 2 float, optional
            Explicit ``(ymin, ymax)`` vertical axis limits.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated axis limits.
        """
        out = self._clone()
        if x is not None:
            xv = [float(v) for v in x]
            if len(xv) != 2:
                raise ValueError(f"x limits must have 2 values, got {x!r}")
            out._spec["scales"]["xlim"] = xv
        if y is not None:
            yv = [float(v) for v in y]
            if len(yv) != 2:
                raise ValueError(f"y limits must have 2 values, got {y!r}")
            out._spec["scales"]["ylim"] = yv
        return out

    def labs(
        self,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        color: str | None = None,
        shape: str | None = None,
    ) -> Grammar:
        """Set figure title, axis labels, and legend/colorbar titles.

        Parameters
        ----------
        title : str, optional
            Figure super-title string.
        xlabel : str, optional
            Horizontal x-axis label string.
        ylabel : str, optional
            Vertical y-axis label string.
        color : str, optional
            Title for the color legend or colorbar.
        shape : str, optional
            Title for the marker-shape legend.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated labels.
        """
        out = self._clone()
        lbl = out._spec["labels"]
        if title is not None:
            lbl["title"] = str(title)
        if xlabel is not None:
            lbl["xlabel"] = str(xlabel)
        if ylabel is not None:
            lbl["ylabel"] = str(ylabel)
        if color is not None:
            lbl["color"] = str(color)
        if shape is not None:
            lbl["shape"] = str(shape)
        return out

    def title(self, text: str) -> Grammar:
        """Set the figure super-title.

        Parameters
        ----------
        text : str
            Super-title text string.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with ``title`` updated.
        """
        return self.labs(title=text)

    def xlabel(self, text: str) -> Grammar:
        """Set the horizontal x-axis label.

        Parameters
        ----------
        text : str
            Horizontal axis label string.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with ``xlabel`` updated.
        """
        return self.labs(xlabel=text)

    def ylabel(self, text: str) -> Grammar:
        """Set the vertical y-axis label.

        Parameters
        ----------
        text : str
            Vertical axis label string.

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with ``ylabel`` updated.
        """
        return self.labs(ylabel=text)

    def theme(
        self,
        name: str | None = None,
        *,
        grid: bool | None = None,
        figsize: tuple[float, float] | None = None,
        refwidth: float | None = None,
        aspect: float | None = None,
        dpi: float | None = None,
        legend_loc: str | None = None,
        show_legend: bool | None = None,
        abc: str | None = None,
    ) -> Grammar:
        """Configure Plotato theme, layout sizing, legend placement, and panel lettering.

        Parameters
        ----------
        name : {'ultraplot', 'publication', 'nature', 'dark'}, optional
            Built-in Plotato theme preset name.
        grid : bool, optional
            Enable or disable background gridlines across panels.
        figsize : tuple of (float, float), optional
            Explicit overall figure ``(width, height)`` in inches.
        refwidth : float, optional
            Target reference subplot width in inches.
        aspect : float, optional
            Reference subplot width-to-height aspect ratio.
        dpi : float, optional
            Output raster resolution in dots per inch.
        legend_loc : str, optional
            Outer legend placement (``"right"``, ``"bottom"``, ``"top"``, ``"left"``).
        show_legend : bool, optional
            Explicitly show or hide unified legends and colorbars.
        abc : str, optional
            Automatic panel lettering template (e.g. ``"(a)"``, ``"a."``).

        Returns
        -------
        Grammar
            New immutable ``Grammar`` with updated theme settings.
        """
        out = self._clone()
        th = out._spec["theme"]
        if name is not None:
            th["name"] = str(name)
        if grid is not None:
            th["grid"] = bool(grid)
        if figsize is not None:
            th["size_in"] = [float(figsize[0]), float(figsize[1])]
        if refwidth is not None:
            th["ref_width_in"] = float(refwidth)
        if aspect is not None:
            th["ref_aspect"] = float(aspect)
        if dpi is not None:
            th["dpi"] = float(dpi)
        if legend_loc is not None:
            th["legend_loc"] = str(legend_loc)
        if show_legend is not None:
            th["show_legend"] = bool(show_legend)
        if abc is not None:
            th["abc"] = str(abc)
        return out
