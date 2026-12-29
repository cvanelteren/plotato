"""FancyBboxPatch and FancyArrowPatch artist classes."""

from __future__ import annotations

from typing import Any

from ._patches_base import Patch
from ._patches_curves import _fancy_bbox_vertices


class FancyBboxPatch(Patch):
    """Styled bounding-box patch supporting ``round``, ``square``, ``rarrow``, ``larrow``, ``darrow``, and ``circle``.

    Parameters
    ----------
    xy : tuple[float, float]
        Lower-left corner ``(x, y)`` of the inner unpadded box.
    width : float
        Inner box width before boxstyle padding.
    height : float
        Inner box height before boxstyle padding.
    boxstyle : str or BoxStyle, default: "round,pad=0.04,rounding_size=0.08"
        Box style specification string (for example ``"round,pad=0.1"``,
        ``"square"``, ``"rarrow"``, ``"larrow"``, ``"darrow"``, ``"circle"``)
        or duck-typed Matplotlib ``BoxStyle`` object.
    mutation_scale : float, default: 1.0
        Global scale multiplier applied to ``pad`` and ``rounding_size``.
    mutation_aspect : float, default: 1.0
        Vertical-to-horizontal scaling aspect ratio for padding and corner arcs.
    **kwargs : Any
        Common ``Patch`` styling options (``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``hatch``, ``fill``, ``label``,
        ``zorder``, ``transform``).

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.add_patch(plt.FancyBboxPatch((0.2, 0.3), 1.4, 0.5, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor="#dbeafe", edgecolor="#1d4ed8", linewidth=1.4))
    >>> ax.text(0.9, 0.55, "Encoder", ha="center", va="center")
    >>> ax.format(xlim=(0.0, 2.0), ylim=(0.0, 1.1), xlabel="Stage ($x$)", ylabel="Layer ($y$)", title="Rounded Module Box")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        *,
        boxstyle: str = "round,pad=0.04,rounding_size=0.08",
        mutation_scale: float = 1.0,
        mutation_aspect: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._x0: float = float(xy[0])
        self._y0: float = float(xy[1])
        self._width: float = float(width)
        self._height: float = float(height)
        self._boxstyle: object = boxstyle
        self._mutation_scale: float = float(mutation_scale)
        self._mutation_aspect: float = float(mutation_aspect)

    def get_x(self) -> float:
        """Return the inner box lower-left x-coordinate.

        Returns
        -------
        float
            Lower-left x-coordinate.
        """
        return self._x0

    def set_x(self, x: float) -> None:
        """Set the inner box lower-left x-coordinate.

        Parameters
        ----------
        x : float
            New lower-left x-coordinate.
        """
        self._x0 = float(x)

    def get_y(self) -> float:
        """Return the inner box lower-left y-coordinate.

        Returns
        -------
        float
            Lower-left y-coordinate.
        """
        return self._y0

    def set_y(self, y: float) -> None:
        """Set the inner box lower-left y-coordinate.

        Parameters
        ----------
        y : float
            New lower-left y-coordinate.
        """
        self._y0 = float(y)

    def get_width(self) -> float:
        """Return the inner box width.

        Returns
        -------
        float
            Inner box width.
        """
        return self._width

    def set_width(self, width: float) -> None:
        """Set the inner box width.

        Parameters
        ----------
        width : float
            New inner box width.
        """
        self._width = float(width)

    def get_height(self) -> float:
        """Return the inner box height.

        Returns
        -------
        float
            Inner box height.
        """
        return self._height

    def set_height(self, height: float) -> None:
        """Set the inner box height.

        Parameters
        ----------
        height : float
            New inner box height.
        """
        self._height = float(height)

    def get_boxstyle(self) -> Any:
        """Return the box style specification string or object.

        Returns
        -------
        Any
            Configured boxstyle specification.
        """
        return self._boxstyle

    def set_boxstyle(self, boxstyle: object) -> None:
        """Set the box style specification string or object.

        Parameters
        ----------
        boxstyle : str or BoxStyle
            New boxstyle specification (for example ``"round,pad=0.1"``).
        """
        self._boxstyle = boxstyle

    def get_mutation_scale(self) -> float:
        """Return the mutation scale multiplier for padding and rounding.

        Returns
        -------
        float
            Mutation scale factor.
        """
        return self._mutation_scale

    def set_mutation_scale(self, scale: float) -> None:
        """Set the mutation scale multiplier for padding and rounding.

        Parameters
        ----------
        scale : float
            New mutation scale factor.
        """
        self._mutation_scale = float(scale)

    def get_mutation_aspect(self) -> float:
        """Return the vertical-to-horizontal mutation aspect ratio.

        Returns
        -------
        float
            Mutation aspect ratio.
        """
        return self._mutation_aspect

    def set_mutation_aspect(self, aspect: float) -> None:
        """Set the vertical-to-horizontal mutation aspect ratio.

        Parameters
        ----------
        aspect : float
            New mutation aspect ratio.
        """
        self._mutation_aspect = float(aspect)

    def get_verts(self) -> list[tuple[float, float]]:
        """Compute polygon vertices for the styled bounding box.

        Returns
        -------
        list[tuple[float, float]]
            Counter-clockwise ``(x, y)`` outline vertices.
        """
        return _fancy_bbox_vertices(
            self._x0,
            self._y0,
            self._width,
            self._height,
            self._boxstyle,
            mutation_scale=self._mutation_scale,
            mutation_aspect=self._mutation_aspect,
        )


class FancyArrowPatch(Patch):
    """Straight or quadratic-Bezier curved arrow patch from ``posA`` to ``posB``.

    Parameters
    ----------
    posA : tuple[float, float], optional
        Start point ``(xA, yA)`` of the arrow (required unless ``path`` is given).
    posB : tuple[float, float], optional
        End point ``(xB, yB)`` of the arrow (required unless ``path`` is given).
    path : Path, optional
        Explicit Matplotlib-compatible path (exposing ``vertices`` and optional
        ``codes``) used instead of ``(posA, posB)``.
    arrowstyle : str or ArrowStyle, default: "->"
        Arrowhead style (for example ``"->"``, ``"<-"``, ``"<->"``, ``"-|>"``,
        ``"<|-"``, ``"<|-|>"``, ``"-"``, ``"simple"``, ``"fancy"``, ``"wedge"``)
        with optional comma-separated ``head_length``/``head_width`` parameters.
    connectionstyle : str or ConnectionStyle, default: "arc3,rad=0.0"
        Shaft connection path (for example ``"arc3,rad=0.25"`` for a curved
        quadratic Bezier connector).
    mutation_scale : float, default: 1.0
        Scale factor in points multiplying ``head_length`` and ``head_width``.
    shrinkA : float, default: 0.0
        Arc-length trim in points at start point ``posA``.
    shrinkB : float, default: 0.0
        Arc-length trim in points at end point ``posB``.
    **kwargs : Any
        Common ``Patch`` styling options (``color``, ``facecolor``, ``edgecolor``,
        ``linewidth``, ``linestyle``, ``alpha``, ``label``, ``zorder``,
        ``transform``).

    Notes
    -----
    - ``mutation_scale`` defaults to ``1.0`` (matching Matplotlib). For curve
      arrow styles (``"->"``, ``"-|>"``, ``"<->"``, etc.), ``head_length`` and
      ``head_width`` are multiplied by ``mutation_scale`` in typographic points
      (with ``head_width`` as half-width on each side of the shaft).
    - ``simple``, ``fancy``, and ``wedge`` styles are approximated as filled
      triangular arrowheads scaled by ``mutation_scale``.
    - ``shrinkA`` and ``shrinkB`` default to ``0.0`` points (Matplotlib defaults
      to ``2`` points); when nonzero, endpoints are trimmed by exact arc length
      in points (capped at 85% of total path length), including for explicit
      ``path=...`` arrows where Plotato honors requested shrink values.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.scatter([0.5, 2.5], [0.8, 2.1], s=48, color="#1d4ed8")
    >>> arrow = plt.FancyArrowPatch((0.5, 0.8), (2.5, 2.1), arrowstyle="-|>", connectionstyle="arc3,rad=0.22", mutation_scale=14.0, shrinkA=6.0, shrinkB=6.0, color="#dc2626", linewidth=1.6)
    >>> ax.add_patch(arrow)
    >>> ax.format(xlim=(0.0, 3.0), ylim=(0.0, 2.8), xlabel="State ($x$)", ylabel="Energy ($E$, eV)", title="Curved Transition Arrow")
    >>> svg = fig.to_svg()
    """

    def __init__(
        self,
        posA: tuple[float, float] | None = None,
        posB: tuple[float, float] | None = None,
        *,
        path: object | None = None,
        arrowstyle: str = "->",
        connectionstyle: str = "arc3,rad=0.0",
        mutation_scale: float = 1.0,
        shrinkA: float = 0.0,
        shrinkB: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        has_pos = posA is not None or posB is not None
        if path is not None and has_pos:
            raise ValueError(
                "FancyArrowPatch accepts either (posA, posB) or path=..., not both"
            )
        if path is None and (posA is None or posB is None):
            raise ValueError(
                "FancyArrowPatch requires either both (posA, posB) or path=..."
            )
        self._path_original: object | None = path
        if posA is not None and posB is not None:
            self._posA: tuple[float, float] | None = (float(posA[0]), float(posA[1]))
            self._posB: tuple[float, float] | None = (float(posB[0]), float(posB[1]))
            self._posA_posB: tuple[tuple[float, float], tuple[float, float]] | None = (
                self._posA,
                self._posB,
            )
        else:
            self._posA = None
            self._posB = None
            self._posA_posB = None
        self._arrowstyle: object = arrowstyle
        self._connectionstyle: object = connectionstyle
        self._mutation_scale: float = float(mutation_scale)
        self.shrinkA: float = float(shrinkA)
        self.shrinkB: float = float(shrinkB)

    def set_positions(
        self,
        posA: tuple[float, float] | None,
        posB: tuple[float, float] | None,
    ) -> None:
        """Update the start point ``posA`` and/or end point ``posB``.

        Parameters
        ----------
        posA : tuple[float, float] or None
            New start coordinates ``(xA, yA)``, or ``None`` to keep unchanged.
        posB : tuple[float, float] or None
            New end coordinates ``(xB, yB)``, or ``None`` to keep unchanged.
        """
        if posA is not None:
            self._posA = (float(posA[0]), float(posA[1]))
        if posB is not None:
            self._posB = (float(posB[0]), float(posB[1]))
        if self._posA is not None and self._posB is not None:
            self._posA_posB = (self._posA, self._posB)

    def get_arrowstyle(self) -> Any:
        """Return the configured arrowhead style specification.

        Returns
        -------
        Any
            Arrowstyle string or object.
        """
        return self._arrowstyle

    def set_arrowstyle(self, arrowstyle: object) -> None:
        """Set the arrowhead style specification.

        Parameters
        ----------
        arrowstyle : str or ArrowStyle
            New arrowstyle string (for example ``"-|>"``) or style object.
        """
        self._arrowstyle = arrowstyle

    def get_connectionstyle(self) -> Any:
        """Return the configured shaft connection style specification.

        Returns
        -------
        Any
            Connectionstyle string or object.
        """
        return self._connectionstyle

    def set_connectionstyle(self, connectionstyle: object) -> None:
        """Set the shaft connection style specification.

        Parameters
        ----------
        connectionstyle : str or ConnectionStyle
            New connectionstyle string (for example ``"arc3,rad=0.2"``) or object.
        """
        self._connectionstyle = connectionstyle

    def get_mutation_scale(self) -> float:
        """Return the arrowhead mutation scale in points.

        Returns
        -------
        float
            Mutation scale factor.
        """
        return self._mutation_scale

    def set_mutation_scale(self, scale: float) -> None:
        """Set the arrowhead mutation scale in points.

        Parameters
        ----------
        scale : float
            New mutation scale factor.
        """
        self._mutation_scale = float(scale)
