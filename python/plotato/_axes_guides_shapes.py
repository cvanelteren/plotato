"""Rectangle, circle, and polygon patch methods for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
import numpy as np

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGuidesShapesMixin(_MixinBase):
    """Rectangle, circle, and polygon patch methods for Plotato Axes."""

    def add_rect(
        self,
        x_or_xy: float | tuple[float, float],
        y_or_width: float,
        width_or_height: float,
        height: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a rectangle patch in data coordinates.

        Accepts either ``add_rect((x, y), width, height)`` or ``add_rect(x, y, width, height)``.

        Parameters
        ----------
        x_or_xy : float or tuple of (float, float)
            Lower-left x-coordinate, or a 2-element ``(x, y)`` anchor tuple.
        y_or_width : float
            Lower-left y-coordinate (when 4 positional args are given) or rectangle width
            (when ``x_or_xy`` is a 2-tuple).
        width_or_height : float
            Rectangle width (4-arg form) or rectangle height (3-arg form).
        height : float, optional
            Rectangle height when calling the 4-argument form ``(x, y, width, height)``.
        facecolor : str, optional
            Interior fill color as a CSS/hex string or named color.
        color : str, optional
            Shorthand alias for ``facecolor``.
        edgecolor : str, optional
            Border stroke color as a CSS/hex string or named color.
        edgewidth : float, optional
            Border stroke width in points.
        linewidth : float, optional
            Alias for ``edgewidth``.
        alpha : float, default 1.0
            Opacity in ``[0, 1]`` for the rectangle fill and edge.
        hatch : str, optional
            Hatch pattern string (e.g. ``"/"``, ``"\\\\"``, ``"x"``, ``"."``).
        zorder : int or float, optional
            Drawing stack order relative to other series and patches.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.sin(t), color="#2563eb")
        >>> ax.add_rect(2.0, -0.8, 3.0, 1.6, facecolor="#f59e0b", edgecolor="#b45309", alpha=0.25)
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(x_or_xy, (tuple, list, np.ndarray)):
            rx, ry = float(x_or_xy[0]), float(x_or_xy[1])
            rw, rh = float(y_or_width), float(width_or_height)
        else:
            if height is None:
                raise TypeError(
                    "add_rect(x, y, width, height) requires 4 positional arguments"
                )
            rx, ry = float(x_or_xy), float(y_or_width)
            rw, rh = float(width_or_height), float(height)
        self._handle.add_rect(
            self._id,
            rx,
            ry,
            rw,
            rh,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return cast("Axes", self)

    def add_circle(
        self,
        cx_or_xy: float | tuple[float, float],
        cy_or_radius: float,
        radius: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a circle patch in data coordinates.

        Accepts either ``add_circle((cx, cy), radius)`` or ``add_circle(cx, cy, radius)``.

        Parameters
        ----------
        cx_or_xy : float or tuple of (float, float)
            Center x-coordinate, or a 2-element ``(cx, cy)`` center tuple.
        cy_or_radius : float
            Center y-coordinate (3-arg form) or circle radius (2-arg tuple form).
        radius : float, optional
            Circle radius in data units when calling the 3-argument form ``(cx, cy, radius)``.
        facecolor : str, optional
            Interior fill color as a CSS/hex string or named color.
        color : str, optional
            Shorthand alias for ``facecolor``.
        edgecolor : str, optional
            Border stroke color as a CSS/hex string or named color.
        edgewidth : float, optional
            Border stroke width in points.
        linewidth : float, optional
            Alias for ``edgewidth``.
        alpha : float, default 1.0
            Opacity in ``[0, 1]`` for the circle patch.
        hatch : str, optional
            Optional hatch pattern string (e.g. ``"/"``, ``"x"``).
        zorder : int or float, optional
            Drawing stack order relative to other artists.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(5)
        >>> pts = rng.normal(0.0, 0.4, size=(40, 2))
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(pts[:, 0], pts[:, 1], s=18, color="#2563eb")
        >>> ax.add_circle((0.0, 0.0), 1.0, facecolor="none", edgecolor="#dc2626", linewidth=1.2)
        >>> ax.axis("equal")
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(cx_or_xy, (tuple, list, np.ndarray)):
            cx, cy = float(cx_or_xy[0]), float(cx_or_xy[1])
            rad = float(cy_or_radius)
        else:
            if radius is None:
                raise TypeError(
                    "add_circle(cx, cy, radius) requires 3 positional arguments"
                )
            cx, cy = float(cx_or_xy), float(cy_or_radius)
            rad = float(radius)
        self._handle.add_circle(
            self._id,
            cx,
            cy,
            rad,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return cast("Axes", self)

    def add_polygon(
        self,
        points: Any,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a closed polygon patch from ``(N, 2)`` vertex coordinates in data space.

        Parameters
        ----------
        points : array-like of shape (N, 2)
            Sequence or 2D NumPy array of ``(x, y)`` polygon vertices in data coordinates
            (automatically closed between the last and first vertex).
        facecolor : str, optional
            Interior fill color as a CSS/hex string or named color.
        color : str, optional
            Shorthand alias for ``facecolor``.
        edgecolor : str, optional
            Border stroke color as a CSS/hex string or named color.
        edgewidth : float, optional
            Border stroke width in points.
        linewidth : float, optional
            Alias for ``edgewidth``.
        alpha : float, default 1.0
            Opacity in ``[0, 1]`` for the polygon fill and edge.
        hatch : str, optional
            Optional hatch pattern string (e.g. ``"/"``, ``"+"``).
        zorder : int or float, optional
            Drawing stack order relative to other artists.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> angles = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
        >>> hex_pts = np.column_stack([np.cos(angles), np.sin(angles)])
        >>> fig, ax = plt.subplots()
        >>> ax.add_polygon(hex_pts, facecolor="#0f766e", edgecolor="#134e4a", alpha=0.35)
        >>> ax.format(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
        >>> assert len(fig.to_svg()) > 0
        """
        pts = np.asarray(points, dtype=np.float64)
        self._handle.add_polygon(
            self._id,
            pts,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return cast("Axes", self)
