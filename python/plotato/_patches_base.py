"""Base Patch and Rectangle artist classes for Plotato."""

from __future__ import annotations

import math
from typing import Any
from ._typing import ColorLike, ColorSequence, LabelLike, LineStyleLike, TransformLike

# ---------------------------------------------------------------------------
# Patch & Line2D classes
# ---------------------------------------------------------------------------


class Patch:
    """Base Matplotlib-compatible patch artist with common styling getters and setters.

    Defaults to Matplotlib's ``zorder=1``; numeric ``zorder`` values are rounded
    to the nearest integer layer when serialized to the Rust rendering backends.

    Parameters
    ----------
    facecolor : str or tuple[float, ...], optional
        Interior fill color (hex string, named color, ``"none"``, or RGB/RGBA
        tuple).
    fc : str or tuple[float, ...], optional
        Shorthand alias for ``facecolor``.
    edgecolor : str or tuple[float, ...], optional
        Border stroke color.
    ec : str or tuple[float, ...], optional
        Shorthand alias for ``edgecolor``.
    color : str or tuple[float, ...], optional
        Convenience color setting both ``facecolor`` and ``edgecolor`` when
        either is unset.
    linewidth : float, optional
        Border stroke width in points.
    lw : float, optional
        Shorthand alias for ``linewidth``.
    linestyle : str or tuple, optional
        Border dash pattern (for example ``"-"``, ``"--"``, ``":"``, ``"-."``).
    ls : str or tuple, optional
        Shorthand alias for ``linestyle``.
    alpha : float, optional
        Opacity in ``[0.0, 1.0]``.
    hatch : str, optional
        Fill hatch pattern string (for example ``"//"``, ``"xx"``, ``".."``).
    fill : bool, default: True
        Whether to fill the patch interior.
    label : str, optional
        Legend label associated with the patch when drawn on an ``Axes``.
    zorder : float, optional
        Drawing layer order (defaults to ``1.0``).
    transform : Any, optional
        Optional coordinate transform (such as ``ax.transAxes`` or
        ``ax.get_xaxis_transform()``). Defaults to data coordinates.
    visible : bool, default: True
        Whether the patch is rendered.
    **extra_kwargs : Any
        Additional Matplotlib-compatible artist attributes preserved on the
        patch instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 10.0, 120)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(x, np.sin(x))
    >>> patch = plt.Rectangle((2.0, -0.8), 3.0, 1.6, facecolor="#4c78a8", edgecolor="#1f2937", alpha=0.28, label="ROI")
    >>> ax.add_patch(patch)
    >>> ax.format(xlabel="Position ($x$, mm)", ylabel="Signal ($y$)")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        *,
        facecolor: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        color: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: LineStyleLike | None = None,
        ls: LineStyleLike | None = None,
        alpha: float | None = None,
        hatch: str | None = None,
        fill: bool = True,
        label: str | None = None,
        zorder: float | None = None,
        transform: TransformLike | None = None,
        visible: bool = True,
        **extra_kwargs: object,
    ) -> None:
        if facecolor is None and fc is not None:
            facecolor = fc
        if edgecolor is None and ec is not None:
            edgecolor = ec
        if color is not None:
            if facecolor is None:
                facecolor = color
            if edgecolor is None:
                edgecolor = color
        if linewidth is None and lw is not None:
            linewidth = lw
        if linestyle is None and ls is not None:
            linestyle = ls

        self._facecolor: object = facecolor
        self._edgecolor: object = edgecolor
        self._linewidth: float | None = None if linewidth is None else float(linewidth)
        self._linestyle: object = linestyle
        self._alpha: float | None = None if alpha is None else float(alpha)
        self._hatch: str | None = hatch
        self._fill: bool = bool(fill)
        self._label: str = "" if label is None else str(label)
        self._zorder: float | None = 1.0 if zorder is None else float(zorder)
        self._transform: object = transform
        self._visible: bool = bool(visible)
        self._extra_kwargs: dict[str, object] = dict(extra_kwargs)

    # Getters / setters -----------------------------------------------------

    def get_facecolor(self) -> Any:
        """Return the interior fill color specification.

        Returns
        -------
        Any
            Configured facecolor (color string, tuple, or ``None``).
        """
        return self._facecolor

    def set_facecolor(self, color: ColorLike | ColorSequence) -> None:
        """Set the interior fill color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New fill color specification (hex, named color, RGBA tuple, or ``None``).
        """
        self._facecolor = color

    set_fc = set_facecolor

    def get_edgecolor(self) -> object:
        """Return the border stroke color specification.

        Returns
        -------
        Any
            Configured edgecolor (color string, tuple, or ``None``).
        """
        return self._edgecolor

    def set_edgecolor(self, color: ColorLike | ColorSequence) -> None:
        """Set the border stroke color specification.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            New edge color specification (hex, named color, RGBA tuple, or ``None``).
        """
        self._edgecolor = color

    set_ec = set_edgecolor

    def set_color(self, color: ColorLike | ColorSequence) -> None:
        """Set both interior ``facecolor`` and border ``edgecolor`` simultaneously.

        Parameters
        ----------
        color : str, tuple[float, ...], or None
            Color specification applied to both fill and stroke.
        """
        self._facecolor = color
        self._edgecolor = color

    def get_linewidth(self) -> float | None:
        """Return the border stroke width in points, or ``None`` if default.

        Returns
        -------
        float or None
            Line width in points.
        """
        return self._linewidth

    def set_linewidth(self, lw: float | None) -> None:
        """Set the border stroke width in points.

        Parameters
        ----------
        lw : float or None
            Stroke width in points (or ``None`` to use the theme default).
        """
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linestyle(self) -> object:
        """Return the border line dash style specification.

        Returns
        -------
        Any
            Configured linestyle (string, dash tuple, or ``None``).
        """
        return self._linestyle

    def set_linestyle(self, ls: LineStyleLike) -> None:
        """Set the border line dash style specification.

        Parameters
        ----------
        ls : str, tuple, or None
            Line style string (``"-"``, ``"--"``, ``":"``, ``"-."``, ``"none"``)
            or Matplotlib dash tuple.
        """
        self._linestyle = ls

    set_ls = set_linestyle

    def get_alpha(self) -> float | None:
        """Return the patch opacity in ``[0.0, 1.0]``, or ``None``.

        Returns
        -------
        float or None
            Opacity factor.
        """
        return self._alpha

    def set_alpha(self, alpha: float | None) -> None:
        """Set the patch opacity in ``[0.0, 1.0]``.

        Parameters
        ----------
        alpha : float or None
            Opacity value in ``[0.0, 1.0]``, or ``None`` for opaque default.
        """
        self._alpha = None if alpha is None else float(alpha)

    def get_hatch(self) -> str | None:
        """Return the hatch pattern string, or ``None``.

        Returns
        -------
        str or None
            Configured hatch pattern string.
        """
        return self._hatch

    def set_hatch(self, hatch: str | None) -> None:
        """Set the interior hatch pattern string.

        Parameters
        ----------
        hatch : str or None
            Hatch pattern using ``/``, ``\\``, ``x``, ``+``, ``-``, ``|``,
            ``.``, ``o``, or ``None`` to disable hatching.
        """
        self._hatch = hatch

    def get_fill(self) -> bool:
        """Return whether the patch interior is filled.

        Returns
        -------
        bool
            ``True`` when filled, ``False`` for outline-only rendering.
        """
        return self._fill

    def set_fill(self, fill: bool) -> None:
        """Enable or disable interior fill rendering.

        Parameters
        ----------
        fill : bool
            ``True`` to fill the interior; ``False`` to stroke outline only.
        """
        self._fill = bool(fill)

    def get_label(self) -> str:
        """Return the legend label string attached to this patch.

        Returns
        -------
        str
            Legend label string (``""`` if unlabeled).
        """
        return self._label

    def set_label(self, label: LabelLike) -> None:
        """Set the legend label string for this patch.

        Parameters
        ----------
        label : Any
            Legend label value (converted to ``str``, or ``""`` when ``None``).
        """
        self._label = "" if label is None else str(label)

    def get_zorder(self) -> float | None:
        """Return the drawing layer ``zorder`` of this patch.

        Returns
        -------
        float or None
            Layer priority (higher values render on top).
        """
        return self._zorder

    def set_zorder(self, zorder: float | None) -> None:
        """Set the drawing layer ``zorder`` of this patch.

        Parameters
        ----------
        zorder : float or None
            Numeric drawing layer order (rounded to integer layer in Rust).
        """
        self._zorder = None if zorder is None else float(zorder)

    def get_transform(self) -> object:
        """Return the coordinate transform associated with this patch.

        Returns
        -------
        Any
            Transform object (such as ``ax.transAxes``) or ``None`` for data space.
        """
        return self._transform

    def set_transform(self, transform: TransformLike) -> None:
        """Set the coordinate transform used when rendering this patch.

        Parameters
        ----------
        transform : Any
            Plotato transform proxy (for example ``ax.transAxes`` or
            ``ax.get_xaxis_transform()``), custom transform, or ``None``.
        """
        self._transform = transform

    def get_visible(self) -> bool:
        """Return whether this patch is visible when drawn.

        Returns
        -------
        bool
            ``True`` if rendered, ``False`` if hidden.
        """
        return self._visible

    def set_visible(self, visible: bool) -> None:
        """Set visibility of this patch.

        Parameters
        ----------
        visible : bool
            ``True`` to render the patch, ``False`` to suppress it.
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


class Rectangle(Patch):
    """Axis-aligned or rotated rectangle patch anchored at lower-left corner ``xy``.

    Parameters
    ----------
    xy : tuple[float, float]
        Anchor corner ``(x, y)`` (bottom-left before rotation).
    width : float
        Horizontal extent of the rectangle in data or transformed coordinates.
    height : float
        Vertical extent of the rectangle.
    angle : float, default: 0.0
        Counter-clockwise rotation angle in degrees around ``rotation_point``.
    rotation_point : {"xy", "center"} or tuple[float, float], default: "xy"
        Pivot point for rotation: ``"xy"`` (anchor corner), ``"center"``
        (rectangle midpoint), or an explicit ``(rx, ry)`` coordinate pair.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 24.0, 180)
    >>> signal = 1.0 + 0.6 * np.sin(2.0 * np.pi * t / 12.0) + 0.4 * np.exp(-((t - 15.0) / 1.8) ** 2)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> ax.plot(t, signal, color="#1f77b4")
    >>> ax.add_patch(plt.Rectangle((12.5, 0.2), 5.0, 1.8, facecolor="#f59e0b", alpha=0.22, edgecolor="#b45309", label="Stimulus window"))
    >>> ax.format(xlabel="Time ($t$, h)", ylabel="Response ($R$)", title="Highlighted Event Window")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        angle: float = 0.0,
        rotation_point: str | tuple[float, float] = "xy",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._x0: float = float(xy[0])
        self._y0: float = float(xy[1])
        self._width: float = float(width)
        self._height: float = float(height)
        self._angle: float = float(angle)
        self.rotation_point: str | tuple[float, float] = rotation_point

    @property
    def xy(self) -> tuple[float, float]:
        """Anchor corner ``(x, y)`` of the rectangle."""
        return (self._x0, self._y0)

    @xy.setter
    def xy(self, value: tuple[float, float]) -> None:
        self._x0 = float(value[0])
        self._y0 = float(value[1])

    def get_xy(self) -> tuple[float, float]:
        """Return the rectangle anchor corner ``(x, y)``.

        Returns
        -------
        tuple[float, float]
            Lower-left corner coordinates ``(x, y)``.
        """
        return (self._x0, self._y0)

    def set_xy(self, xy: tuple[float, float]) -> None:
        """Set the rectangle anchor corner ``(x, y)``.

        Parameters
        ----------
        xy : tuple[float, float]
            New anchor corner coordinates ``(x, y)``.
        """
        self.xy = xy

    def get_x(self) -> float:
        """Return the x-coordinate of the rectangle anchor corner.

        Returns
        -------
        float
            Lower-left x-coordinate.
        """
        return self._x0

    def set_x(self, x: float) -> None:
        """Set the x-coordinate of the rectangle anchor corner.

        Parameters
        ----------
        x : float
            New lower-left x-coordinate.
        """
        self._x0 = float(x)

    def get_y(self) -> float:
        """Return the y-coordinate of the rectangle anchor corner.

        Returns
        -------
        float
            Lower-left y-coordinate.
        """
        return self._y0

    def set_y(self, y: float) -> None:
        """Set the y-coordinate of the rectangle anchor corner.

        Parameters
        ----------
        y : float
            New lower-left y-coordinate.
        """
        self._y0 = float(y)

    def get_width(self) -> float:
        """Return the rectangle width.

        Returns
        -------
        float
            Horizontal extent.
        """
        return self._width

    def set_width(self, width: float) -> None:
        """Set the rectangle width.

        Parameters
        ----------
        width : float
            New horizontal extent.
        """
        self._width = float(width)

    def get_height(self) -> float:
        """Return the rectangle height.

        Returns
        -------
        float
            Vertical extent.
        """
        return self._height

    def set_height(self, height: float) -> None:
        """Set the rectangle height.

        Parameters
        ----------
        height : float
            New vertical extent.
        """
        self._height = float(height)

    def get_angle(self) -> float:
        """Return the counter-clockwise rotation angle in degrees.

        Returns
        -------
        float
            Rotation angle in degrees.
        """
        return self._angle

    def set_angle(self, angle: float) -> None:
        """Set the counter-clockwise rotation angle in degrees.

        Parameters
        ----------
        angle : float
            New rotation angle in degrees.
        """
        self._angle = float(angle)

    def get_corners(self) -> list[tuple[float, float]]:
        """Return the four corner coordinates ``[(x, y), ...]`` after rotation.

        Returns
        -------
        list[tuple[float, float]]
            Four counter-clockwise corner points incorporating ``angle`` and
            ``rotation_point``.
        """
        x0, y0 = self._x0, self._y0
        w, h = self._width, self._height
        pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        if abs(self._angle % 360.0) <= 1e-12:
            return pts
        if self.rotation_point == "center":
            rx, ry = x0 + 0.5 * w, y0 + 0.5 * h
        elif isinstance(self.rotation_point, (tuple, list)):
            rx, ry = float(self.rotation_point[0]), float(self.rotation_point[1])
        else:
            rx, ry = x0, y0
        rad = math.radians(self._angle)
        ca, sa = math.cos(rad), math.sin(rad)
        return [
            (rx + (px - rx) * ca - (py - ry) * sa, ry + (px - rx) * sa + (py - ry) * ca)
            for px, py in pts
        ]
