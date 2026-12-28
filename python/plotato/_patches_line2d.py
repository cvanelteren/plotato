"""Matplotlib-compatible Line2D artist class for Plotato."""

from __future__ import annotations

from collections.abc import Sequence
from ._typing import ColorLike, ColorSequence, LabelLike, LineStyleLike, TransformLike

import numpy as np


class Line2D:
    """Matplotlib-compatible 2D line artist for direct addition via ``ax.add_line`` or ``ax.add_artist``.

    Parameters
    ----------
    xdata : Sequence[float] or numpy.ndarray
        1D sequence of x-coordinates.
    ydata : Sequence[float] or numpy.ndarray
        1D sequence of y-coordinates matching ``xdata``.
    color : str or tuple[float, ...], optional
        Line stroke color (and default marker color).
    c : str or tuple[float, ...], optional
        Shorthand alias for ``color``.
    linewidth : float, optional
        Line stroke width in points.
    lw : float, optional
        Shorthand alias for ``linewidth``.
    linestyle : str or tuple, optional
        Line dash style (``"-"``, ``"--"``, ``":"``, ``"-."``, ``"none"``).
    ls : str or tuple, optional
        Shorthand alias for ``linestyle``.
    marker : str, optional
        Marker glyph drawn at each vertex (for example ``"o"``, ``"s"``, ``"^"``).
    markersize : float, optional
        Marker size in points.
    ms : float, optional
        Shorthand alias for ``markersize``.
    markerfacecolor : str or tuple[float, ...], optional
        Marker interior fill color.
    mfc : str or tuple[float, ...], optional
        Shorthand alias for ``markerfacecolor``.
    markeredgecolor : str or tuple[float, ...], optional
        Marker outline color.
    mec : str or tuple[float, ...], optional
        Shorthand alias for ``markeredgecolor``.
    markeredgewidth : float, optional
        Marker outline width in points.
    mew : float, optional
        Shorthand alias for ``markeredgewidth``.
    drawstyle : {"default", "steps", "steps-pre", "steps-mid", "steps-post"}, optional
        Interpolation style connecting consecutive vertices.
    ds : str, optional
        Shorthand alias for ``drawstyle``.
    alpha : float, optional
        Opacity in ``[0.0, 1.0]`` (defaults to ``1.0``).
    label : str, optional
        Legend label string.
    zorder : float, optional
        Drawing layer priority (defaults to ``2.0``).
    transform : Any, optional
        Optional coordinate transform proxy (defaults to data coordinates).
    visible : bool, default: True
        Whether the line artist is rendered.
    **extra_kwargs : Any
        Additional Matplotlib-compatible artist attributes preserved on the
        instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0 * np.pi, 80)
    >>> y = np.sin(x) * np.exp(-0.12 * x)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> line = plt.Line2D(x, y, color="#0f766e", linewidth=1.8, marker="o", markersize=3.5, label="Damped wave")
    >>> ax.add_line(line)
    >>> ax.format(xlabel="Phase ($t$, rad)", ylabel="Amplitude ($A$)", title="Explicit Line2D Artist")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xdata: Sequence[float] | np.ndarray,
        ydata: Sequence[float] | np.ndarray,
        *,
        color: ColorLike | ColorSequence | None = None,
        c: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: LineStyleLike | None = None,
        ls: LineStyleLike | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        markerfacecolor: ColorLike | None = None,
        mfc: ColorLike | None = None,
        markeredgecolor: ColorLike | None = None,
        mec: ColorLike | None = None,
        markeredgewidth: float | None = None,
        mew: float | None = None,
        drawstyle: str | None = None,
        ds: str | None = None,
        alpha: float | None = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        transform: TransformLike | None = None,
        visible: bool = True,
        **extra_kwargs: object,
    ) -> None:
        if color is None and c is not None:
            color = c
        if linewidth is None and lw is not None:
            linewidth = lw
        if linestyle is None and ls is not None:
            linestyle = ls
        if markersize is None and ms is not None:
            markersize = ms
        if markerfacecolor is None and mfc is not None:
            markerfacecolor = mfc
        if markeredgecolor is None and mec is not None:
            markeredgecolor = mec
        if markeredgewidth is None and mew is not None:
            markeredgewidth = mew
        if drawstyle is None and ds is not None:
            drawstyle = ds

        self._xdata: np.ndarray = np.asarray(xdata, dtype=np.float64).ravel()
        self._ydata: np.ndarray = np.asarray(ydata, dtype=np.float64).ravel()
        self._color: object = color
        self._linewidth: float | None = None if linewidth is None else float(linewidth)
        self._linestyle: object = linestyle
        self._marker: str | None = marker
        self._markersize: float | None = (
            None if markersize is None else float(markersize)
        )
        self._markerfacecolor: object = markerfacecolor
        self._markeredgecolor: object = markeredgecolor
        self._markeredgewidth: float | None = (
            None if markeredgewidth is None else float(markeredgewidth)
        )
        self._drawstyle: str | None = drawstyle
        self._alpha: float | None = None if alpha is None else float(alpha)
        self._label: str = "" if label is None else str(label)
        self._zorder: float | None = 2.0 if zorder is None else float(zorder)
        self._transform: object = transform
        self._visible: bool = bool(visible)
        self._extra_kwargs: dict[str, object] = dict(extra_kwargs)

    def get_xdata(self) -> np.ndarray:
        """Return a copy of the 1D x-coordinate array.

        Returns
        -------
        numpy.ndarray
            1D ``float64`` x-coordinate array.
        """
        return self._xdata.copy()

    def set_xdata(self, xdata: Sequence[float] | np.ndarray) -> None:
        """Replace the 1D x-coordinate array.

        Parameters
        ----------
        xdata : Sequence[float] or numpy.ndarray
            New x-coordinate values (flattened to 1D ``float64``).
        """
        self._xdata = np.asarray(xdata, dtype=np.float64).ravel()

    def get_ydata(self) -> np.ndarray:
        """Return a copy of the 1D y-coordinate array.

        Returns
        -------
        numpy.ndarray
            1D ``float64`` y-coordinate array.
        """
        return self._ydata.copy()

    def set_ydata(self, ydata: Sequence[float] | np.ndarray) -> None:
        """Replace the 1D y-coordinate array.

        Parameters
        ----------
        ydata : Sequence[float] or numpy.ndarray
            New y-coordinate values (flattened to 1D ``float64``).
        """
        self._ydata = np.asarray(ydata, dtype=np.float64).ravel()

    def get_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Return copies of both ``(xdata, ydata)`` coordinate arrays.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Pair ``(xdata, ydata)`` of 1D ``float64`` arrays.
        """
        return (self.get_xdata(), self.get_ydata())

    def set_data(
        self,
        xdata: Sequence[float] | np.ndarray,
        ydata: Sequence[float] | np.ndarray,
    ) -> None:
        """Replace both ``xdata`` and ``ydata`` coordinate arrays.

        Parameters
        ----------
        xdata : Sequence[float] or numpy.ndarray
            New x-coordinate values.
        ydata : Sequence[float] or numpy.ndarray
            New y-coordinate values.
        """
        self.set_xdata(xdata)
        self.set_ydata(ydata)

    def get_color(self) -> object:
        """Return the line stroke color specification.

        Returns
        -------
        Any
            Configured line color (string, tuple, or ``None``).
        """
        return self._color

    def set_color(self, color: ColorLike | ColorSequence) -> None:
        """Set the line stroke color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New line stroke color specification (hex string, named color, RGBA tuple, or ``None``).
        """
        self._color = color

    def get_linewidth(self) -> float | None:
        """Return the line stroke width in points.

        Returns
        -------
        float or None
            Line width in points.
        """
        return self._linewidth

    def set_linewidth(self, lw: float | None) -> None:
        """Set the line stroke width in points.

        Parameters
        ----------
        lw : float or None
            Line width in points (or ``None`` for default).
        """
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linestyle(self) -> object:
        """Return the line dash style specification.

        Returns
        -------
        Any
            Configured linestyle (string, dash tuple, or ``None``).
        """
        return self._linestyle

    def set_linestyle(self, ls: LineStyleLike) -> None:
        """Set the line dash style specification.

        Parameters
        ----------
        ls : str, tuple, or None
            Dash style string or Matplotlib dash tuple.
        """
        self._linestyle = ls

    set_ls = set_linestyle

    def get_marker(self) -> str | None:
        """Return the vertex marker symbol, or ``None``.

        Returns
        -------
        str or None
            Marker symbol string.
        """
        return self._marker

    def set_marker(self, marker: str | None) -> None:
        """Set the vertex marker symbol.

        Parameters
        ----------
        marker : str or None
            Marker glyph code (for example ``"o"``, ``"s"``, ``"^"``) or ``None``.
        """
        self._marker = marker

    def get_markersize(self) -> float | None:
        """Return the marker size in points.

        Returns
        -------
        float or None
            Marker diameter in points.
        """
        return self._markersize

    def set_markersize(self, ms: float | None) -> None:
        """Set the marker size in points.

        Parameters
        ----------
        ms : float or None
            Marker diameter in points, or ``None`` for default.
        """
        self._markersize = None if ms is None else float(ms)

    set_ms = set_markersize

    def get_markerfacecolor(self) -> object:
        """Return the marker interior fill color specification.

        Returns
        -------
        Any
            Configured marker fill color or ``None``.
        """
        return self._markerfacecolor

    def set_markerfacecolor(self, color: ColorLike | ColorSequence) -> None:
        """Set the marker interior fill color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New marker face color specification (hex string, named color, RGBA tuple, or ``None``).
        """
        self._markerfacecolor = color

    get_mfc = get_markerfacecolor
    set_mfc = set_markerfacecolor

    def get_markeredgecolor(self) -> object:
        """Return the marker outline color specification.

        Returns
        -------
        Any
            Configured marker edge color or ``None``.
        """
        return self._markeredgecolor

    def set_markeredgecolor(self, color: ColorLike | ColorSequence) -> None:
        """Set the marker outline color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New marker edge color specification (hex string, named color, RGBA tuple, or ``None``).
        """
        self._markeredgecolor = color

    get_mec = get_markeredgecolor
    set_mec = set_markeredgecolor

    def get_markeredgewidth(self) -> float | None:
        """Return the marker outline stroke width in points.

        Returns
        -------
        float or None
            Marker edge width in points.
        """
        return self._markeredgewidth

    def set_markeredgewidth(self, ew: float | None) -> None:
        """Set the marker outline stroke width in points.

        Parameters
        ----------
        ew : float or None
            Marker edge width in points, or ``None`` for default.
        """
        self._markeredgewidth = None if ew is None else float(ew)

    get_mew = get_markeredgewidth
    set_mew = set_markeredgewidth

    def get_drawstyle(self) -> str | None:
        """Return the line connection drawstyle.

        Returns
        -------
        str or None
            Configured drawstyle string (for example ``"steps-post"``).
        """
        return self._drawstyle

    def set_drawstyle(self, drawstyle: str | None) -> None:
        """Set the line connection drawstyle.

        Parameters
        ----------
        drawstyle : str or None
            Interpolation mode (``"default"``, ``"steps"``, ``"steps-pre"``,
            ``"steps-mid"``, ``"steps-post"``).
        """
        self._drawstyle = drawstyle

    get_ds = get_drawstyle
    set_ds = set_drawstyle

    def get_alpha(self) -> float | None:
        """Return the line opacity in ``[0.0, 1.0]``.

        Returns
        -------
        float or None
            Opacity factor.
        """
        return self._alpha

    def set_alpha(self, alpha: float | None) -> None:
        """Set the line opacity in ``[0.0, 1.0]``.

        Parameters
        ----------
        alpha : float or None
            Opacity value in ``[0.0, 1.0]``, or ``None``.
        """
        self._alpha = None if alpha is None else float(alpha)

    def get_label(self) -> str:
        """Return the legend label string attached to this line.

        Returns
        -------
        str
            Legend label string (``""`` if unlabeled).
        """
        return self._label

    def set_label(self, label: LabelLike) -> None:
        """Set the legend label string for this line.

        Parameters
        ----------
        label : Any
            Legend label value (converted to ``str``, or ``""`` when ``None``).
        """
        self._label = "" if label is None else str(label)

    def get_zorder(self) -> float | None:
        """Return the drawing layer ``zorder`` of this line.

        Returns
        -------
        float or None
            Layer priority (defaults to ``2.0``).
        """
        return self._zorder

    def set_zorder(self, zorder: float | None) -> None:
        """Set the drawing layer ``zorder`` of this line.

        Parameters
        ----------
        zorder : float or None
            Numeric drawing layer order.
        """
        self._zorder = None if zorder is None else float(zorder)

    def get_transform(self) -> object:
        """Return the coordinate transform associated with this line.

        Returns
        -------
        Any
            Transform proxy or ``None`` for data coordinates.
        """
        return self._transform

    def set_transform(self, transform: TransformLike) -> None:
        """Set the coordinate transform used when rendering this line.

        Parameters
        ----------
        transform : Any
            Plotato transform proxy, custom transform, or ``None``.
        """
        self._transform = transform

    def get_visible(self) -> bool:
        """Return whether this line artist is visible when drawn.

        Returns
        -------
        bool
            ``True`` if rendered, ``False`` if hidden.
        """
        return self._visible

    def set_visible(self, visible: bool) -> None:
        """Set visibility of this line artist.

        Parameters
        ----------
        visible : bool
            ``True`` to render the line, ``False`` to suppress it.
        """
        self._visible = bool(visible)

    def set(self, **kwargs: object) -> None:
        """Apply multiple property setters via ``set_<key>(val)``.

        Parameters
        ----------
        **kwargs : Any
            Property name-value pairs dispatched to ``self.set_<key>(val)``
            when available, or assigned directly via ``setattr``.
        """
        for key, val in kwargs.items():
            setter = getattr(self, f"set_{key}", None)
            if callable(setter):
                setter(val)
            else:
                setattr(self, key, val)
