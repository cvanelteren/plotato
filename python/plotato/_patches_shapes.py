"""Circle, Ellipse, Polygon, RegularPolygon, Wedge, and Arc patch classes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._patches_base import Patch
from ._patches_curves import _ellipse_points, _wedge_vertices


class Circle(Patch):
    """Circle patch centered at ``xy`` with radius ``radius``.

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)``.
    radius : float, default: 5.0
        Circle radius in data or transformed coordinates.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> x = rng.normal(0.0, 0.8, 120)
    >>> y = rng.normal(0.0, 0.8, 120)
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.scatter(x, y, s=14, alpha=0.6)
    >>> ax.add_patch(plt.Circle((0.0, 0.0), radius=1.6, fill=False, edgecolor="#dc2626", linewidth=1.6, linestyle="--"))
    >>> ax.format(aspect=1.0, xlabel="Offset ($x$, mm)", ylabel="Offset ($y$, mm)", title="Beam Aperture Ring")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        radius: float = 5.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._center: tuple[float, float] = (float(xy[0]), float(xy[1]))
        self._radius: float = float(radius)

    @property
    def center(self) -> tuple[float, float]:
        """Center coordinates ``(cx, cy)`` of the circle."""
        return self._center

    @center.setter
    def center(self, xy: tuple[float, float]) -> None:
        self._center = (float(xy[0]), float(xy[1]))

    @property
    def radius(self) -> float:
        """Radius of the circle."""
        return self._radius

    @radius.setter
    def radius(self, radius: float) -> None:
        self._radius = float(radius)

    def get_center(self) -> tuple[float, float]:
        """Return the circle center ``(cx, cy)``.

        Returns
        -------
        tuple[float, float]
            Center coordinates.
        """
        return self._center

    def set_center(self, xy: tuple[float, float]) -> None:
        """Set the circle center ``(cx, cy)``.

        Parameters
        ----------
        xy : tuple[float, float]
            New center coordinates ``(cx, cy)``.
        """
        self.center = xy

    def get_radius(self) -> float:
        """Return the circle radius.

        Returns
        -------
        float
            Circle radius.
        """
        return self._radius

    def set_radius(self, radius: float) -> None:
        """Set the circle radius.

        Parameters
        ----------
        radius : float
            New circle radius.
        """
        self.radius = radius


class Ellipse(Patch):
    """Ellipse patch centered at ``xy`` with total ``width``, ``height``, and ``angle`` (degrees).

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)``.
    width : float
        Total length of the horizontal axis (2 * semi-major/minor x-radius).
    height : float
        Total length of the vertical axis (2 * semi-major/minor y-radius).
    angle : float, default: 0.0
        Counter-clockwise rotation angle in degrees.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(11)
    >>> cov = np.array([[1.4, 0.75], [0.75, 0.8]])
    >>> pts = rng.multivariate_normal([1.0, 2.0], cov, size=150)
    >>> fig, ax = plt.subplots(refwidth=3.5)
    >>> ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.55)
    >>> ax.add_patch(plt.Ellipse((1.0, 2.0), width=4.8, height=2.2, angle=32.0, facecolor="#2563eb", alpha=0.18, edgecolor="#1d4ed8", linewidth=1.4))
    >>> ax.format(xlabel="Feature ($x_1$)", ylabel="Feature ($x_2$)", title="Covariance Confidence Ellipse")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        angle: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._center: tuple[float, float] = (float(xy[0]), float(xy[1]))
        self._width: float = float(width)
        self._height: float = float(height)
        self._angle: float = float(angle)

    @property
    def center(self) -> tuple[float, float]:
        """Center coordinates ``(cx, cy)`` of the ellipse."""
        return self._center

    @center.setter
    def center(self, xy: tuple[float, float]) -> None:
        self._center = (float(xy[0]), float(xy[1]))

    @property
    def width(self) -> float:
        """Total horizontal axis length of the ellipse."""
        return self._width

    @width.setter
    def width(self, width: float) -> None:
        self._width = float(width)

    @property
    def height(self) -> float:
        """Total vertical axis length of the ellipse."""
        return self._height

    @height.setter
    def height(self, height: float) -> None:
        self._height = float(height)

    @property
    def angle(self) -> float:
        """Counter-clockwise rotation angle in degrees."""
        return self._angle

    @angle.setter
    def angle(self, angle: float) -> None:
        self._angle = float(angle)

    def get_center(self) -> tuple[float, float]:
        """Return the ellipse center ``(cx, cy)``.

        Returns
        -------
        tuple[float, float]
            Center coordinates.
        """
        return self._center

    def set_center(self, xy: tuple[float, float]) -> None:
        """Set the ellipse center ``(cx, cy)``.

        Parameters
        ----------
        xy : tuple[float, float]
            New center coordinates ``(cx, cy)``.
        """
        self.center = xy

    def get_width(self) -> float:
        """Return the total horizontal axis length of the ellipse.

        Returns
        -------
        float
            Ellipse width.
        """
        return self._width

    def set_width(self, width: float) -> None:
        """Set the total horizontal axis length of the ellipse.

        Parameters
        ----------
        width : float
            New ellipse width.
        """
        self.width = width

    def get_height(self) -> float:
        """Return the total vertical axis length of the ellipse.

        Returns
        -------
        float
            Ellipse height.
        """
        return self._height

    def set_height(self, height: float) -> None:
        """Set the total vertical axis length of the ellipse.

        Parameters
        ----------
        height : float
            New ellipse height.
        """
        self.height = height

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
        self.angle = angle


class Polygon(Patch):
    """General closed or open polygon patch defined by ``xy`` vertices.

    Parameters
    ----------
    xy : Sequence[Sequence[float]] or numpy.ndarray
        Array-like of shape ``(N, 2)`` containing ordered ``(x, y)`` polygon
        vertices.
    closed : bool, default: True
        If ``True``, connect the last vertex back to the first to form a closed
        polygon; if ``False``, render as an open polyline.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> hull = np.array([[0.5, 0.4], [2.8, 0.9], [3.6, 2.7], [1.9, 3.4], [0.2, 1.8]])
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.Polygon(hull, closed=True, facecolor="#10b981", alpha=0.28, edgecolor="#047857", linewidth=1.6))
    >>> ax.scatter(hull[:, 0], hull[:, 1], color="#047857", s=24)
    >>> ax.format(xlim=(-0.2, 4.0), ylim=(0.0, 3.8), xlabel="East ($x$, km)", ylabel="North ($y$, km)", title="Survey Convex Hull")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: Sequence[Sequence[float]] | np.ndarray,
        *,
        closed: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._xy: np.ndarray = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        self._closed: bool = bool(closed)

    def get_xy(self) -> np.ndarray:
        """Return a copy of the ``(N, 2)`` polygon vertex array.

        Returns
        -------
        numpy.ndarray
            ``float64`` array of shape ``(N, 2)`` holding ``(x, y)`` vertices.
        """
        return self._xy.copy()

    def set_xy(self, xy: Sequence[Sequence[float]] | np.ndarray) -> None:
        """Replace the polygon vertices with a new ``(N, 2)`` sequence or array.

        Parameters
        ----------
        xy : Sequence[Sequence[float]] or numpy.ndarray
            Vertex coordinates reshaped to ``(-1, 2)``.
        """
        self._xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)

    def get_closed(self) -> bool:
        """Return whether the polygon closes its last vertex back to the first.

        Returns
        -------
        bool
            ``True`` if closed, ``False`` if open.
        """
        return self._closed

    def set_closed(self, closed: bool) -> None:
        """Set whether the polygon is closed or open.

        Parameters
        ----------
        closed : bool
            ``True`` for a closed polygon, ``False`` for an open polyline.
        """
        self._closed = bool(closed)


class RegularPolygon(Patch):
    """Regular ``numVertices``-gon patch centered at ``xy`` with ``radius`` and ``orientation`` (rad).

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)`` of the regular polygon.
    numVertices : int
        Number of polygon sides/vertices (clamped to ``>= 3``).
    radius : float, default: 5.0
        Circumradius from ``xy`` to each vertex.
    orientation : float, default: 0.0
        Counter-clockwise rotation offset in radians (``0.0`` places the first
        vertex pointing straight up along ``+y``).
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.RegularPolygon((0.0, 0.0), numVertices=6, radius=1.2, facecolor="#6366f1", alpha=0.35, edgecolor="#3730a3", linewidth=1.6))
    >>> ax.format(xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect=1.0, xlabel="Lattice ($x$, A)", ylabel="Lattice ($y$, A)", title="Hexagonal Wigner-Seitz Cell")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        numVertices: int,
        *,
        radius: float = 5.0,
        orientation: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.xy: tuple[float, float] = (float(xy[0]), float(xy[1]))
        self.numVertices: int = max(3, int(numVertices))
        self.radius: float = float(radius)
        self.orientation: float = float(orientation)

    def get_verts(self) -> list[tuple[float, float]]:
        """Compute the ``numVertices`` counter-clockwise perimeter vertices.

        Returns
        -------
        list[tuple[float, float]]
            Ordered ``(x, y)`` coordinates of all polygon vertices.
        """
        cx, cy = self.xy
        n = self.numVertices
        r = self.radius
        base = 0.5 * math.pi + self.orientation
        step = 2.0 * math.pi / n
        return [
            (cx + r * math.cos(base + k * step), cy + r * math.sin(base + k * step))
            for k in range(n)
        ]


class Wedge(Patch):
    """Circular sector or annular ring wedge from ``theta1`` to ``theta2`` (degrees).

    Parameters
    ----------
    center : tuple[float, float]
        Center coordinates ``(cx, cy)`` of the circular sector.
    r : float
        Outer radius of the wedge.
    theta1 : float
        Starting angle in degrees measured counter-clockwise from ``+x``.
    theta2 : float
        Ending angle in degrees measured counter-clockwise from ``+x``.
    width : float, optional
        Optional radial thickness creating an annular ring sector spanning
        ``[r - width, r]`` when ``0 < width < r``. When ``None``, draws a full
        pie wedge meeting at ``center``.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.Wedge((0.0, 0.0), r=1.5, theta1=15.0, theta2=135.0, width=0.55, facecolor="#0ea5e9", alpha=0.55, edgecolor="#0369a1", linewidth=1.4))
    >>> ax.add_patch(plt.Wedge((0.0, 0.0), r=1.5, theta1=135.0, theta2=280.0, width=0.55, facecolor="#f97316", alpha=0.55, edgecolor="#c2410c", linewidth=1.4))
    >>> ax.format(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect=1.0, xlabel="East ($x$, km)", ylabel="North ($y$, km)", title="Radar Sweep Sectors")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        center: tuple[float, float],
        r: float,
        theta1: float,
        theta2: float,
        *,
        width: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.center: tuple[float, float] = (float(center[0]), float(center[1]))
        self.r: float = float(r)
        self.theta1: float = float(theta1)
        self.theta2: float = float(theta2)
        self.width: float | None = None if width is None else float(width)

    def get_center(self) -> tuple[float, float]:
        """Return the wedge center ``(cx, cy)``.

        Returns
        -------
        tuple[float, float]
            Center coordinates.
        """
        return self.center

    def set_center(self, center: tuple[float, float]) -> None:
        """Set the wedge center ``(cx, cy)``.

        Parameters
        ----------
        center : tuple[float, float]
            New center coordinates ``(cx, cy)``.
        """
        self.center = (float(center[0]), float(center[1]))

    def set_radius(self, r: float) -> None:
        """Set the outer radius of the wedge.

        Parameters
        ----------
        r : float
            New outer radius.
        """
        self.r = float(r)

    def set_theta1(self, theta1: float) -> None:
        """Set the starting angle ``theta1`` in degrees.

        Parameters
        ----------
        theta1 : float
            New start angle in degrees.
        """
        self.theta1 = float(theta1)

    def set_theta2(self, theta2: float) -> None:
        """Set the ending angle ``theta2`` in degrees.

        Parameters
        ----------
        theta2 : float
            New end angle in degrees.
        """
        self.theta2 = float(theta2)

    def set_width(self, width: float | None) -> None:
        """Set the annular ring thickness (or ``None`` for a full sector).

        Parameters
        ----------
        width : float or None
            Radial band width, or ``None`` for a solid wedge from the center.
        """
        self.width = None if width is None else float(width)

    def get_verts(self) -> list[tuple[float, float]]:
        """Compute polygon vertices approximating the wedge or annular sector.

        Returns
        -------
        list[tuple[float, float]]
            Ordered ``(x, y)`` vertices along the wedge boundary.
        """
        return _wedge_vertices(
            self.center[0],
            self.center[1],
            self.r,
            self.theta1,
            self.theta2,
            width=self.width,
        )


class Arc(Ellipse):
    """Open stroked elliptical arc from ``theta1`` to ``theta2`` (degrees).

    Parameters
    ----------
    xy : tuple[float, float]
        Center coordinates ``(cx, cy)`` of the underlying ellipse.
    width : float
        Total horizontal axis length of the ellipse.
    height : float
        Total vertical axis length of the ellipse.
    angle : float, default: 0.0
        Counter-clockwise ellipse rotation angle in degrees.
    theta1 : float, default: 0.0
        Starting arc angle in degrees.
    theta2 : float, default: 360.0
        Ending arc angle in degrees.
    **kwargs : Any
        Common ``Patch`` styling options (defaults to ``fill=False`` and
        ``edgecolor="#000000"`` when no stroke color is given).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.4)
    >>> ax.add_patch(plt.Arc((0.0, 0.0), width=3.0, height=2.0, angle=20.0, theta1=15.0, theta2=210.0, edgecolor="#2563eb", linewidth=2.0))
    >>> ax.format(xlim=(-2.0, 2.0), ylim=(-1.6, 1.6), aspect=1.0, xlabel="Axis ($x$)", ylabel="Axis ($y$)", title="Elliptical Orbital Arc")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        angle: float = 0.0,
        theta1: float = 0.0,
        theta2: float = 360.0,
        **kwargs: object,
    ) -> None:
        kwargs.setdefault("fill", False)
        if (
            kwargs.get("edgecolor") is None
            and kwargs.get("ec") is None
            and kwargs.get("color") is None
        ):
            kwargs["edgecolor"] = "#000000"
        super().__init__(xy, width, height, angle=angle, **kwargs)
        self.theta1: float = float(theta1)
        self.theta2: float = float(theta2)

    def get_verts(self) -> list[tuple[float, float]]:
        """Sample open polyline vertices along the elliptical arc from ``theta1`` to ``theta2``.

        Returns
        -------
        list[tuple[float, float]]
            Ordered ``(x, y)`` sample points along the arc.
        """
        return _ellipse_points(
            self._center[0],
            self._center[1],
            self._width,
            self._height,
            angle=self._angle,
            theta1=self.theta1,
            theta2=self.theta2,
            closed_full=False,
        )
