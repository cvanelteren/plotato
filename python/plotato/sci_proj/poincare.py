"""Poincare disk hyperbolic geometry helpers for Plotato.

Wraps Plotato's native Rust Poincare disk primitives (``add_poincare_grid``,
``add_poincare_geodesics``, and ``add_poincare_nodes``) for NumPy, Pandas,
Polars, PyArrow, and Python sequences.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast
from .._typing import GuidePlacement

import numpy as np
import numpy.typing as npt

from .._bridge import axes_bridge
from ._common import (
    coerce_single_color_str as _coerce_color,
)
from ._common import (
    first_not_none,
    mark_user_bounds,
    maybe_add_guides,
)
from ._poincare_coerce import (
    ArrayLike1D,
    ColorLike,
    ColorSequenceLike,
    EdgeLike,  # noqa: F401
    EdgesLike,
    HorocycleLike,
    HyperbolicTilingSpec,
    LabelsLike,
    Point2DLike,
    Points2DLike,
    TilingLike,
    _coerce_1d_float64,
    _coerce_color_sequence,
    _coerce_edges,
    _coerce_horocycles,
    _coerce_labels,
    _coerce_origin,
    _coerce_points_2d,
    _coerce_tiling,
    _extract_named_columns,  # noqa: F401
    _has_column,  # noqa: F401
    _is_df,  # noqa: F401
    _is_numeric_rgb_tuple,  # noqa: F401
    _iter_1d_items,  # noqa: F401
    _resolve_axes,
)

if TYPE_CHECKING:
    from ..axes import Axes


def poincare_grid(
    ax: Axes,
    distance_rings: ArrayLike1D | None = None,
    *,
    n_radial_rays: int = 12,
    show_ring_labels: bool = True,
    ring_label_angle_deg: float = 45.0,
    disk_facecolor: ColorLike | None = None,
    fc: ColorLike | None = None,
    disk_face_alpha: float = 0.12,
    boundary_color: ColorLike | None = None,
    boundary_linewidth: float = 1.4,
    grid_color: ColorLike | None = None,
    grid_linewidth: float = 0.65,
    grid_alpha: float = 0.38,
    grid_linestyle: str = "--",
    horocycles: Sequence[HorocycleLike]
    | Mapping[str, object]
    | npt.NDArray[Any]
    | Any
    | None = None,
    horocycle_color: ColorLike | None = None,
    horocycle_linewidth: float = 0.85,
    horocycle_alpha: float = 0.55,
    tiling: TilingLike | None = None,
    origin: Point2DLike | None = None,
    pad: float = 0.08,
    n_circle_pts: int = 180,
) -> Axes:
    """Configure an ``Axes`` as a Poincare disk and draw its hyperbolic reference grid.

    Draws the unit ideal boundary circle ``|z| = 1`` of the Poincare disk model
    of hyperbolic space ``H^2``, concentric hyperbolic geodesic distance rings
    (Euclidean radius ``r = tanh(d / 2)``), radial geodesic rays, optional
    horocycles tangent to the ideal boundary, optional regular ``{p, q}``
    hyperbolic tilings, and optional Mobius origin recentering.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (or 1x1 :class:`AxesGrid`) to
        configure as a Poincare disk.
    distance_rings : array-like of float or None, optional
        Hyperbolic geodesic distances ``d > 0`` at which to draw concentric
        distance rings (mapped to Euclidean radius ``tanh(d / 2)``). Defaults
        to standard unit hyperbolic distance rings when ``None``.
    n_radial_rays : int, default 12
        Number of evenly spaced radial geodesic rays emanating from the disk
        center (set to ``0`` to hide rays).
    show_ring_labels : bool, default True
        Whether to annotate hyperbolic distance values along the distance rings.
    ring_label_angle_deg : float, default 45.0
        Polar angle in degrees along which distance-ring labels are placed.
    disk_facecolor : str, sequence of float, or None, optional
        Background fill color inside the unit Poincare disk.
    fc : str, sequence of float, or None, optional
        Short alias for ``disk_facecolor``; takes precedence when provided.
    disk_face_alpha : float, default 0.12
        Fill opacity in ``[0, 1]`` for the disk interior.
    boundary_color : str, sequence of float, or None, optional
        Stroke color for the unit ideal boundary circle ``|z| = 1``.
    boundary_linewidth : float, default 1.4
        Stroke width in points for the unit ideal boundary circle.
    grid_color : str, sequence of float, or None, optional
        Stroke color for hyperbolic distance rings and radial rays.
    grid_linewidth : float, default 0.65
        Stroke width in points for hyperbolic distance rings and rays.
    grid_alpha : float, default 0.38
        Opacity in ``[0, 1]`` for hyperbolic distance rings and rays.
    grid_linestyle : str, default '--'
        Dash pattern for hyperbolic distance rings and rays.
    horocycles : sequence, Mapping, ndarray, DataFrame, or None, optional
        Horocycles tangent to the ideal boundary, specified as ``(angle_rad, radius)``
        tuples, a ``(K, 2)`` NumPy array, dicts/DataFrame with
        ``('angle_rad', 'radius')`` or ``('angle', 'radius')``.
    horocycle_color : str, sequence of float, or None, optional
        Stroke color for optional horocycles.
    horocycle_linewidth : float, default 0.85
        Stroke width in points for optional horocycles.
    horocycle_alpha : float, default 0.55
        Opacity in ``[0, 1]`` for optional horocycles.
    tiling : tuple of (int, int, int), HyperbolicTilingSpec, or None, optional
        Optional regular ``{p, q}`` hyperbolic tessellation given as a 3-tuple
        ``(p, q, depth)`` (e.g. ``(7, 3, 3)``) or a :class:`HyperbolicTilingSpec`
        dict with keys ``p``, ``q``, ``depth``, ``rotation_rad``, ``color``,
        ``linewidth``, ``alpha``.
    origin : sequence of 2 floats, Mapping, or None, optional
        Optional Mobius recentering point ``(x, y)`` (or dict with
        ``('x', 'y')``/``('re', 'im')``) with ``|origin| < 1`` mapped to the
        visual center of the disk.
    pad : float, default 0.08
        Extra coordinate margin outside the unit circle (sets limits to
        ``[-1 - pad, 1 + pad]``).
    n_circle_pts : int, default 180
        Number of polyline vertices used to draw the disk boundary and rings
        (clamped to ``>= 24``).

    Returns
    -------
    Axes
        The configured Poincare disk :class:`Axes` instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import poincare_geodesics, poincare_grid, poincare_nodes
    >>> angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    >>> pts = np.column_stack([0.62 * np.cos(angles), 0.62 * np.sin(angles)])
    >>> edges = [(pts[i], pts[(i + 1) % 6]) for i in range(6)]
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> poincare_grid(ax, distance_rings=[1.0, 2.0, 3.0], tiling=(7, 3, 2))
    >>> poincare_geodesics(ax, edges, color="#1d4ed8", linewidth=1.6)
    >>> poincare_nodes(ax, pts, labels=[f"v{i}" for i in range(6)], s=48)
    >>> fig.save("poincare_grid_tiling.svg")
    """
    target = _resolve_axes(ax)
    eff_origin = _coerce_origin(origin)
    eff_pad = float(pad)

    axes_bridge(target).call_axes(
        "add_poincare_grid",
        distance_rings=(
            _coerce_1d_float64(distance_rings, name="distance_rings")
            if distance_rings is not None
            else None
        ),
        n_radial_rays=max(0, int(n_radial_rays)),
        show_ring_labels=bool(show_ring_labels),
        ring_label_angle_deg=float(ring_label_angle_deg),
        disk_facecolor=_coerce_color(first_not_none(fc, disk_facecolor)),
        disk_face_alpha=float(disk_face_alpha),
        boundary_color=_coerce_color(boundary_color),
        boundary_linewidth=float(boundary_linewidth),
        grid_color=_coerce_color(grid_color),
        grid_linewidth=float(grid_linewidth),
        grid_alpha=float(grid_alpha),
        grid_linestyle=str(grid_linestyle),
        horocycles=_coerce_horocycles(horocycles),
        horocycle_color=_coerce_color(horocycle_color),
        horocycle_linewidth=float(horocycle_linewidth),
        horocycle_alpha=float(horocycle_alpha),
        tiling=_coerce_tiling(tiling),
        origin=eff_origin,
        pad=eff_pad,
        n_circle_pts=max(24, int(n_circle_pts)),
    )

    target._poincare_cfg = {"origin": eff_origin, "pad": eff_pad}
    mark_user_bounds(target, aspect=True)
    return target


def poincare_geodesics(
    ax: Axes,
    edges: EdgesLike,
    *,
    color: ColorLike | None = None,
    colors: ColorSequenceLike | None = None,
    linewidth: float = 1.2,
    lw: float | None = None,
    linestyle: str = "-",
    ls: str | None = None,
    alpha: float = 0.82,
    n_pts: int = 48,
    origin: Point2DLike | None = None,
    label: str | None = None,
    zorder: int = 10,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, Any] | None = None,
) -> Axes:
    """Plot hyperbolic geodesic arcs between point pairs in the Poincare disk.

    Each geodesic in the Poincare disk is rendered as the exact circular arc
    orthogonal to the unit boundary circle ``|z| = 1`` (or a straight diameter
    when collinear with the origin).

    Parameters
    ----------
    ax : Axes
        Target Poincare disk :class:`Axes` instance (typically configured with
        :func:`poincare_grid`).
    edges : sequence, ndarray, Mapping, or DataFrame
        Hyperbolic edge endpoints inside ``|z| < 1``, accepted in any of:

        - Sequence of ``((u0, u1), (v0, v1))`` endpoint pairs or flat
          4-tuples ``(u0, u1, v0, v1)``.
        - NumPy array of shape ``(M, 4)`` or ``(M, 2, 2)``.
        - Sequence of dicts with ``'u'`` and ``'v'`` (or ``'start'``, ``'end'``).
        - Columnar dict or pandas/Polars DataFrame with 4 coordinate columns
          such as ``('u0', 'u1', 'v0', 'v1')``, ``('x0', 'y0', 'x1', 'y1')``,
          or ``('src_x', 'src_y', 'dst_x', 'dst_y')``.
    color : str, sequence of float, or None, optional
        Uniform geodesic stroke color (hex string, named color, or RGB/RGBA
        tuple).
    colors : sequence of colors, Colormap, str, or None, optional
        Per-edge colors (sequence, RGB/RGBA array, :class:`Colormap`, or a
        column name in a tabular ``edges`` container).
    linewidth : float, default 1.2
        Geodesic arc stroke width in points.
    lw : float or None, optional
        Short alias for ``linewidth``; takes precedence when provided.
    linestyle : str, default '-'
        Geodesic arc dash pattern (e.g. ``'-'``, ``'--'``, ``':'``).
    ls : str or None, optional
        Short alias for ``linestyle``; takes precedence when provided.
    alpha : float, default 0.82
        Geodesic arc opacity in ``[0, 1]``.
    n_pts : int, default 48
        Number of polyline vertices discretizing each geodesic circular arc
        (clamped to ``>= 2``).
    origin : sequence of 2 floats, Mapping, or None, optional
        Optional Mobius recentering point ``(x, y)`` (with ``|origin| < 1``)
        applied to all endpoints prior to rendering.
    label : str or None, optional
        Legend label for this geodesic edge layer.
    zorder : int, default 10
        Drawing order for the geodesic arcs.
    legend : bool, str, or None, optional
        Optional Plotato legend placement (``True``, ``False``, or location
        string).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    Axes
        The target :class:`Axes` instance with the geodesic arcs added.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import poincare_geodesics, poincare_grid
    >>> rng = np.random.default_rng(31)
    >>> root = np.array([0.0, 0.0])
    >>> lvl1_ang = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    >>> lvl1 = np.column_stack([0.42 * np.cos(lvl1_ang), 0.42 * np.sin(lvl1_ang)])
    >>> edges = [(root, p) for p in lvl1]
    >>> for i, p in enumerate(lvl1):
    ...     for da in (-0.32, 0.32):
    ...         ang = lvl1_ang[i] + da
    ...         edges.append((p, np.array([0.78 * np.cos(ang), 0.78 * np.sin(ang)])))
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> poincare_grid(ax, distance_rings=[1.0, 2.0, 3.0])
    >>> poincare_geodesics(ax, edges, color="#0f766e", linewidth=1.4, label="Tree edges")
    >>> fig.save("poincare_geodesics.svg")
    """
    target = _resolve_axes(ax)
    edge_arr = _coerce_edges(edges)
    if edge_arr.shape[0] == 0:
        return target

    axes_bridge(target).call_axes(
        "add_poincare_geodesics",
        edge_arr,
        color=_coerce_color(color),
        colors=_coerce_color_sequence(colors, count=edge_arr.shape[0], source=edges),
        linewidth=float(first_not_none(lw, linewidth)),
        linestyle=str(first_not_none(ls, linestyle)),
        alpha=float(alpha),
        n_pts=max(2, int(n_pts)),
        origin=_coerce_origin(origin),
        label=str(label) if label is not None else None,
        zorder=int(zorder),
    )

    if legend is not None and legend is not False:
        maybe_add_guides(target, None, legend=legend, legend_kw=legend_kw)
    return target


def poincare_nodes(
    ax: Axes,
    points: Points2DLike,
    labels: LabelsLike | None = None,
    *,
    color: ColorLike | ColorSequenceLike | None = None,
    colors: ColorSequenceLike | None = None,
    marker: str = "o",
    marker_size: float = 42.0,
    s: float | Sequence[float] | np.ndarray | None = None,
    scale_by_conformal_factor: bool = False,
    min_marker_size: float = 6.0,
    edgecolor: ColorLike | None = None,
    ec: ColorLike | None = None,
    edgewidth: float = 0.8,
    ew: float | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    alpha: float = 0.95,
    label: str | None = None,
    show_labels: bool = True,
    label_fontsize: float = 8.0,
    label_color: ColorLike | None = None,
    label_offset: float = 0.045,
    origin: Point2DLike | None = None,
    zorder: int = 15,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, Any] | None = None,
) -> Axes:
    """Plot hyperbolic nodes and optional annotations in the Poincare disk.

    Renders embedded tree, taxonomy, or representation-learning points inside
    the unit disk ``|z| < 1``, with optional conformal-metric size scaling
    proportional to ``(1 - |z|^2)^2`` so peripheral nodes shrink naturally near
    the ideal boundary.

    Parameters
    ----------
    ax : Axes
        Target Poincare disk :class:`Axes` instance (typically configured with
        :func:`poincare_grid`).
    points : array-like, Mapping, or DataFrame
        2D coordinates inside ``|z| < 1``, accepted as an ``(N, 2)`` NumPy
        array or sequence of ``(x, y)`` pairs, or a columnar dict /
        pandas/Polars DataFrame with columns ``('x', 'y')``, ``('u', 'v')``,
        ``('x0', 'x1')``, ``('dim0', 'dim1')``, or any 2 numeric columns.
    labels : sequence of str, str, or None, optional
        Optional per-node text labels (sequence of length ``N``, or a column
        name in a tabular ``points`` container).
    color : str, sequence of float, sequence of colors, or None, optional
        Uniform node fill color (hex string, named color, or RGB/RGBA tuple) or
        per-node color sequence (forwarded to ``colors`` when ``colors`` is ``None``).
    colors : sequence of colors, Colormap, str, or None, optional
        Per-node colors (sequence, RGB/RGBA array, :class:`Colormap`, or a
        column name in a tabular ``points`` container).
    marker : str, default 'o'
        Scatter marker glyph (e.g. ``'o'``, ``'s'``, ``'D'``).
    marker_size : float, default 42.0
        Base marker area in points^2 at the disk origin.
    s : float, sequence of float, or None, optional
        Short alias for ``marker_size`` accepting a scalar or per-node sequence
        of marker areas in points^2; takes precedence when provided.
    scale_by_conformal_factor : bool, default False
        When ``True``, scale each node's visual area by the Poincare conformal
        factor ``(1 - r^2)^2`` (clamped below by ``min_marker_size``) so
        nodes closer to the boundary appear smaller in hyperbolic perspective.
    min_marker_size : float, default 6.0
        Minimum marker area in points^2 when ``scale_by_conformal_factor=True``.
    edgecolor : str, sequence of float, or None, optional
        Node marker outline color.
    ec : str, sequence of float, or None, optional
        Short alias for ``edgecolor``; takes precedence when provided.
    edgewidth : float, default 0.8
        Node marker outline stroke width in points.
    ew : float or None, optional
        Short alias for ``edgewidth``; takes precedence when provided.
    linewidth : float or None, optional
        Matplotlib-compatible alias for ``edgewidth`` in points.
    lw : float or None, optional
        Short Matplotlib-compatible alias for ``edgewidth`` in points.
    alpha : float, default 0.95
        Node marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for this node layer.
    show_labels : bool, default True
        Whether to display ``labels`` next to nodes.
    label_fontsize : float, default 8.0
        Font size in points for node text labels.
    label_color : str, sequence of float, or None, optional
        Text color for node labels.
    label_offset : float, default 0.045
        Radial/Cartesian offset of node text labels from marker centers in disk
        units.
    origin : sequence of 2 floats, Mapping, or None, optional
        Optional Mobius recentering point ``(x, y)`` (with ``|origin| < 1``).
    zorder : int, default 15
        Drawing order for the node markers and labels.
    legend : bool, str, or None, optional
        Optional Plotato legend placement (``True``, ``False``, or location
        string).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    Axes
        The target :class:`Axes` instance with the hyperbolic nodes added.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import poincare_grid, poincare_nodes
    >>> rng = np.random.default_rng(14)
    >>> radii = np.concatenate([[0.0], np.full(5, 0.45), rng.uniform(0.68, 0.86, 15)])
    >>> theta = np.concatenate([[0.0], np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False), rng.uniform(0.0, 2.0 * np.pi, 15)])
    >>> pts = np.column_stack([radii * np.cos(theta), radii * np.sin(theta)])
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> poincare_grid(ax, distance_rings=[1.0, 2.0, 3.0])
    >>> poincare_nodes(
    ...     ax,
    ...     pts,
    ...     color="#7c3aed",
    ...     s=60.0,
    ...     scale_by_conformal_factor=True,
    ...     label="Hyperbolic embedding",
    ... )
    >>> fig.save("poincare_nodes.svg")
    """
    target = _resolve_axes(ax)
    pts = _coerce_points_2d(points)
    if pts.shape[0] == 0:
        return target

    eff_color_single = color
    eff_colors_seq = colors
    if eff_colors_seq is None and isinstance(color, (list, tuple, np.ndarray)):
        is_single_rgba = (
            (not isinstance(color, np.ndarray) or color.ndim == 1)
            and len(color) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in color)
        )
        if not is_single_rgba:
            eff_colors_seq = color
            eff_color_single = None

    eff_marker_size = float(marker_size)
    eff_marker_sizes: np.ndarray | None = None
    if s is not None:
        if isinstance(s, (int, float, np.number)):
            eff_marker_size = float(s)
        else:
            s_arr = np.asarray(s, dtype=np.float64).ravel()
            if s_arr.size == 1:
                eff_marker_size = float(s_arr[0])
            elif s_arr.size == pts.shape[0]:
                eff_marker_sizes = s_arr
                finite_s = s_arr[np.isfinite(s_arr)]
                if finite_s.size > 0:
                    eff_marker_size = float(np.mean(finite_s))
            else:
                raise ValueError(
                    f"poincare_nodes() s length ({s_arr.size}) != number of points ({pts.shape[0]})"
                )

    axes_bridge(target).call_axes(
        "add_poincare_nodes",
        pts,
        labels=_coerce_labels(labels, source=points),
        color=_coerce_color(cast("ColorLike | None", eff_color_single)),
        colors=_coerce_color_sequence(
            eff_colors_seq, count=pts.shape[0], source=points
        ),
        marker=str(marker),
        marker_size=eff_marker_size,
        scale_by_conformal_factor=bool(scale_by_conformal_factor),
        min_marker_size=float(min_marker_size),
        edgecolor=_coerce_color(first_not_none(ec, edgecolor)),
        edgewidth=float(first_not_none(ew, linewidth, lw, edgewidth)),
        alpha=float(alpha),
        label=str(label) if label is not None else None,
        show_labels=bool(show_labels),
        label_fontsize=float(label_fontsize),
        label_color=_coerce_color(label_color),
        label_offset=float(label_offset),
        origin=_coerce_origin(origin),
        zorder=int(zorder),
        marker_sizes=eff_marker_sizes,
    )

    if legend is not None and legend is not False:
        maybe_add_guides(target, None, legend=legend, legend_kw=legend_kw)
    return target


__all__ = [
    "HyperbolicTilingSpec",
    "poincare_geodesics",
    "poincare_grid",
    "poincare_nodes",
]
