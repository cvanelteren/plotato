"""Stereonet poles, small circles, and cubic IPF triangle plotting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from .._typing import ArrayLike, ColorSequence, DataContainer

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np
from numpy.typing import NDArray

from ..axes import Mappable
from ..data import _get_column
from ._common import (
    first_not_none,
    resolve_colormap,
)
from ._common import (
    normalize_color_str as _normalize_color,
)
from ._common import (
    unwrap_axes as _resolve_axes,
)
from ._common import (
    validate_int_min as _validate_positive_int,
)
from ._stereonet_planes import (
    ColorLike,
    StereonetKind,
    _extract_angle_pair,
    _extract_directions_3d,
    _is_single_color_value,
    _normalize_kind,
    _normalize_point_labels,
    _resolve_kind,
    _to_float64_1d,
)


def stereonet_poles(
    ax: Axes,
    trends_or_strikes: Any,
    plunges_or_dips: Any = None,
    from_planes: bool = False,
    *,
    kind: StereonetKind | str | None = None,
    color: ColorLike | None = None,
    c_values: ArrayLike | None = None,
    c: ColorLike | ColorSequence | None = None,
    colormap: str | Any | None = None,
    cmap: str | Any | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    marker: str = "o",
    markersize: float | None = None,
    s: float | None = None,
    edgecolor: ColorLike | None = None,
    ec: ColorLike | None = None,
    edgewidth: float = 0.75,
    alpha: float = 0.95,
    label: str | None = None,
    point_labels: Sequence[object] | Any | None = None,
    label_fontsize: float = 8.0,
    zorder: int = 10,
    data: ArrayLike | DataContainer | None = None,
    colorbar: bool | str = False,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Plot lower-hemisphere lineations or plane normal poles on a stereonet.

    Plots linear structural features given by ``(trend, plunge)`` in degrees
    (with ``from_planes=False``), or computes and plots lower-hemisphere normal
    poles to right-hand-rule planes given by ``(strike, dip)`` in degrees (with
    ``from_planes=True``). Supports continuous scalar colormapping and
    per-point annotations.

    Parameters
    ----------
    ax : Axes
        Target stereonet :class:`Axes` instance (typically initialized with
        :func:`stereonet_grid`).
    trends_or_strikes : array-like, ndarray, DataFrame, or str
        Lineation trend azimuths (when ``from_planes=False``) or plane strike
        azimuths (when ``from_planes=True``), in degrees clockwise from North.
        Also accepts an ``(N, 2)`` array, a 2-column DataFrame, or a column
        name in ``data``.
    plunges_or_dips : array-like, str, or None, optional
        Lineation plunges (0 to 90 deg below horizontal) or plane dips (0 to
        90 deg) matching ``trends_or_strikes``. Omit only when passing an
        ``(N, 2)`` array or 2-column DataFrame in ``trends_or_strikes``.
    from_planes : bool, default False
        When ``True``, interpret inputs as right-hand-rule ``(strike, dip)``
        planes and plot their lower-hemisphere normal poles
        ``(strike - 90 deg, 90 - dip)`` instead of direct ``(trend, plunge)``.
    kind : StereonetKind or None, optional
        Stereonet projection (``'schmidt'`` or ``'wulff'``). Inherits the
        projection configured on ``ax`` when ``None``.
    color : str, sequence of float, or None, optional
        Uniform marker face color (hex string, named color, or RGB/RGBA tuple).
    c_values : array-like, str, or None, optional
        1D scalar numeric values matching coordinate length (or a column name
        in ``data``) mapped through ``cmap``/``colormap`` to color each pole.
    c : str, sequence, array-like, or None, optional
        Matplotlib-style shorthand accepting either a single color or scalar
        array/column name for colormapping when ``c_values`` is ``None``.
    colormap : str, Colormap, or None, optional
        Colormap name or :class:`Colormap` for scalar ``c_values``.
    cmap : str, Colormap, or None, optional
        Short alias for ``colormap`` (used when ``colormap`` is ``None``).
    vmin : float or None, optional
        Lower normalization bound for colormapping ``c_values``.
    vmax : float or None, optional
        Upper normalization bound for colormapping ``c_values``.
    marker : str, default 'o'
        Scatter marker glyph (e.g. ``'o'``, ``'^'``, ``'s'``, ``'D'``).
    markersize : float or None, optional
        Marker area in points^2 (default ``36.0``).
    s : float or None, optional
        Short alias for ``markersize`` (used when ``markersize`` is ``None``).
    edgecolor : str, sequence of float, or None, optional
        Marker outline stroke color.
    ec : str, sequence of float, or None, optional
        Short alias for ``edgecolor`` (used when ``edgecolor`` is ``None``).
    edgewidth : float, default 0.75
        Marker outline stroke width in points.
    alpha : float, default 0.95
        Marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label (or default colorbar label when ``colorbar`` is enabled).
    point_labels : sequence of str, str, or None, optional
        Optional per-point text annotations matching coordinate length (or a
        column name resolved against ``data``).
    label_fontsize : float, default 8.0
        Font size in points for ``point_labels``.
    zorder : int, default 10
        Drawing order for the plotted markers.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame or column dict)
        used when coordinates, ``c_values``, or ``point_labels`` are column
        names.
    colorbar : bool or str, default False
        When ``True`` or a location string (e.g. ``'right'``) and colormapping
        is active, attach a colorbar to ``ax``.
    colorbar_kw : Mapping or None, optional
        Additional keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Mappable or Axes
        Returns a :class:`Mappable` when scalar colormapping (``c_values``/``c``)
        is used, otherwise returns the target :class:`Axes` instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import stereonet_grid, stereonet_poles
    >>> rng = np.random.default_rng(17)
    >>> strikes = rng.normal(135.0, 14.0, size=40) % 360.0
    >>> dips = np.clip(rng.normal(52.0, 9.0, size=40), 5.0, 88.0)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> stereonet_grid(ax, kind="schmidt")
    >>> m = stereonet_poles(
    ...     ax,
    ...     strikes,
    ...     dips,
    ...     from_planes=True,
    ...     c_values=dips,
    ...     cmap="viridis",
    ...     colorbar="right",
    ...     label=r"Dip angle ($\delta$, deg)",
    ... )
    >>> fig.save("stereonet_poles.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    first_arr, second_arr = _extract_angle_pair(
        trends_or_strikes,
        plunges_or_dips,
        data=data,
        first_name="strikes" if from_planes else "trends",
        second_name="dips" if from_planes else "plunges",
    )
    n_pts = first_arr.shape[0]

    eff_color, raw_c = color, c_values
    if raw_c is None and c is not None:
        if data is not None and isinstance(c, str):
            try:
                raw_c = _get_column(data, c)
            except (KeyError, IndexError, TypeError):
                if _is_single_color_value(c) and eff_color is None:
                    eff_color = c
                else:
                    raise
        elif _is_single_color_value(c) and eff_color is None:
            eff_color = c
        else:
            raw_c = c

    c_arr: NDArray[np.float64] | None = None
    cmap_name: str | None = None
    if raw_c is not None:
        c_src = (
            _get_column(data, raw_c)
            if (data is not None and isinstance(raw_c, str))
            else raw_c
        )
        c_arr = _to_float64_1d(c_src)
        if c_arr.shape[0] != n_pts:
            raise ValueError(
                f"c_values length ({c_arr.shape[0]}) must match coordinate length ({n_pts})"
            )
        cmap_name = resolve_colormap(ax, first_not_none(colormap, cmap))

    eff_ms = float(first_not_none(markersize, s, default=36.0))
    handle.add_stereonet_poles(
        axes_id,
        first_arr,
        second_arr,
        kind=_resolve_kind(ax, kind),
        color=_normalize_color(eff_color),
        c_values=c_arr,
        colormap=cmap_name,
        vmin=float(vmin) if vmin is not None else None,
        vmax=float(vmax) if vmax is not None else None,
        marker=str(marker),
        markersize=eff_ms,
        edgecolor=_normalize_color(first_not_none(edgecolor, ec)),
        edgewidth=float(edgewidth),
        alpha=float(alpha),
        label=str(label) if label is not None else None,
        point_labels=_normalize_point_labels(point_labels, n_pts, data=data),
        label_fontsize=float(label_fontsize),
        zorder=int(zorder),
        from_strike_dip=bool(from_planes),
    )

    if c_arr is not None and cmap_name is not None:
        finite_c = c_arr[np.isfinite(c_arr)]
        lo = (
            float(vmin)
            if vmin is not None
            else (float(np.min(finite_c)) if finite_c.size else 0.0)
        )
        hi = (
            float(vmax)
            if vmax is not None
            else (float(np.max(finite_c)) if finite_c.size else 1.0)
        )
        mappable = Mappable(
            cmap_name,
            lo,
            hi,
            axes_id,
            array=c_arr,
            sizes=np.full(n_pts, eff_ms, dtype=np.float64),
        )
        ax._last_mappable = mappable
        if (colorbar is not False and bool(colorbar)) or colorbar_kw is not None:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str) and "loc" not in cb_kw:
                cb_kw["loc"] = colorbar
            if label is not None and "label" not in cb_kw:
                cb_kw["label"] = label
            ax.colorbar(mappable, **cb_kw)
        return mappable
    return ax


def stereonet_small_circle(
    ax: Axes,
    trend: float,
    plunge: float,
    half_angle: float,
    *,
    kind: StereonetKind | str | None = None,
    n_pts: int = 121,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    linestyle: str | None = None,
    ls: str | None = None,
    alpha: float = 0.92,
    label: str | None = None,
    zorder: int = 8,
) -> Any:
    r"""Plot a conical small circle around ``(trend, plunge)`` with angular radius ``half_angle``.

    Useful for drawing Fisher confidence cones (alpha_95) in paleomagnetism,
    conical fold hinges, and angular tolerance cones around a principal stress
    or crystallographic axis.

    Parameters
    ----------
    ax : Axes
        Target stereonet :class:`Axes` instance (typically initialized with
        :func:`stereonet_grid`).
    trend : float
        Azimuth of the cone axis in degrees clockwise from North (``0`` to
        ``360`` deg).
    plunge : float
        Plunge of the cone axis in degrees below horizontal (``0`` to ``90`` deg).
    half_angle : float
        Half-apex angular radius of the small circle in degrees (``0`` to
        ``90`` deg).
    kind : StereonetKind or None, optional
        Stereonet projection (``'schmidt'`` or ``'wulff'``). Inherits the
        projection configured on ``ax`` when ``None``.
    n_pts : int, default 121
        Number of polyline vertices along the small-circle curve (must be >= 2).
    color : str, sequence of float, or None, optional
        Stroke color for the small-circle cone.
    linewidth : float or None, optional
        Stroke width in points (default ``1.35``).
    lw : float or None, optional
        Short alias for ``linewidth`` (used when ``linewidth`` is ``None``).
    linestyle : str or None, optional
        Stroke dash pattern (default ``'--'``).
    ls : str or None, optional
        Short alias for ``linestyle`` (used when ``linestyle`` is ``None``).
    alpha : float, default 0.92
        Stroke opacity in ``[0, 1]``.
    label : str or None, optional
        Optional legend label for the small-circle cone.
    zorder : int, default 8
        Drawing order for the small-circle curve.

    Returns
    -------
    Axes
        The target :class:`Axes` instance with the small circle added.

    Examples
    --------
    >>> import plotato as plt
    >>> from plotato.sci_proj import stereonet_grid, stereonet_poles, stereonet_small_circle
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> stereonet_grid(ax, kind="wulff")
    >>> stereonet_poles(ax, [142.0], [36.0], color="#dc2626", s=55, label="Mean paleopole")
    >>> stereonet_small_circle(
    ...     ax,
    ...     trend=142.0,
    ...     plunge=36.0,
    ...     half_angle=18.0,
    ...     color="#dc2626",
    ...     linestyle="--",
    ...     label=r"$\alpha_{95} = 18^\circ$",
    ... )
    >>> fig.save("stereonet_small_circle.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    handle.add_stereonet_small_circle(
        axes_id,
        float(trend),
        float(plunge),
        float(half_angle),
        kind=_resolve_kind(ax, kind),
        n_pts=_validate_positive_int(n_pts, "n_pts", minimum=2),
        color=_normalize_color(color),
        linewidth=float(first_not_none(linewidth, lw, default=1.35)),
        linestyle=str(first_not_none(linestyle, ls, default="--")),
        alpha=float(alpha),
        label=str(label) if label is not None else None,
        zorder=int(zorder),
    )
    return ax


def ipf_triangle(
    ax: Axes,
    orientations: object = None,
    *,
    kind: StereonetKind | str = "wulff",
    show_grid: bool = True,
    grid_spacing_deg: float = 15.0,
    show_vertex_labels: bool = True,
    label_001: str = "[001]",
    label_101: str = "[101]",
    label_111: str = "[111]",
    n_arc_pts: int = 96,
    edge_color: ColorLike | None = None,
    edge_linewidth: float | None = None,
    lw: float | None = None,
    grid_color: ColorLike | None = None,
    grid_alpha: float = 0.34,
    facecolor: ColorLike | None = None,
    fc: ColorLike | None = None,
    vertex_fontsize: float = 10.0,
    color_by_ipf: bool = True,
    color: ColorLike | None = None,
    marker: str = "o",
    markersize: float | None = None,
    s: float | None = None,
    edgecolor: ColorLike | None = None,
    ec: ColorLike | None = None,
    edgewidth: float = 0.75,
    alpha: float = 0.95,
    label: str | None = None,
    direction_labels: Sequence[object] | Any | None = None,
    label_fontsize: float = 8.0,
    zorder: int = 4,
) -> Any:
    """Configure a cubic ``[001]-[101]-[111]`` inverse pole figure (IPF) triangle.

    Draws the fundamental stereographic triangle of cubic crystal symmetry
    (``m-3m``), optionally folds 3D crystal direction vectors ``[u, v, w]``
    into the asymmetric unit, and colors each orientation using the standard
    EBSD IPF RGB key (red = ``[001]``, green = ``[101]``, blue = ``[111]``).

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance to configure as a cubic IPF
        triangle.
    orientations : array-like, DataFrame, Mapping, or None, optional
        3D crystal direction vectors ``[u, v, w]`` to fold into the cubic
        fundamental triangle and plot. Accepts an ``(N, 3)`` or ``(3,)`` NumPy
        array, a sequence of 3-element vectors, a 3-column pandas/Polars
        DataFrame, or a 3-column dict. Pass ``None`` to draw only the empty IPF
        frame.
    kind : StereonetKind, default 'wulff'
        Projection law (``'wulff'`` equal-angle is standard in EBSD;
        ``'schmidt'`` equal-area is also supported).
    show_grid : bool, default True
        Whether to draw angular polar/azimuthal gridlines inside the triangle.
    grid_spacing_deg : float, default 15.0
        Angular spacing in degrees for internal IPF gridlines.
    show_vertex_labels : bool, default True
        Whether to label the three fundamental cubic corners.
    label_001 : str, default '[001]'
        Label text at the ``[001]`` bottom-left vertex.
    label_101 : str, default '[101]'
        Label text at the ``[101]`` bottom-right vertex.
    label_111 : str, default '[111]'
        Label text at the ``[111]`` top-right vertex.
    n_arc_pts : int, default 96
        Number of vertices discretizing the curved ``[101]-[111]`` great-circle
        edge (must be >= 8).
    edge_color : str, sequence of float, or None, optional
        Stroke color for the outer IPF triangle border.
    edge_linewidth : float or None, optional
        Outer border stroke width in points (default ``1.35``).
    lw : float or None, optional
        Short alias for ``edge_linewidth`` (used when ``edge_linewidth`` is
        ``None``).
    grid_color : str, sequence of float, or None, optional
        Stroke color for internal IPF grid curves.
    grid_alpha : float, default 0.34
        Opacity in ``[0, 1]`` for internal IPF grid curves.
    facecolor : str, sequence of float, or None, optional
        Optional fill color inside the IPF triangle.
    fc : str, sequence of float, or None, optional
        Short alias for ``facecolor`` (used when ``facecolor`` is ``None``).
    vertex_fontsize : float, default 10.0
        Font size in points for corner labels (``[001]``, ``[101]``, ``[111]``).
    color_by_ipf : bool, default True
        When ``True``, color each plotted crystal direction with its standard
        EBSD IPF RGB key color. Set ``False`` to use uniform ``color``.
    color : str, sequence of float, or None, optional
        Uniform marker color used when ``color_by_ipf=False``.
    marker : str, default 'o'
        Scatter marker glyph for plotted grain orientations.
    markersize : float or None, optional
        Marker area in points^2 (default ``38.0``).
    s : float or None, optional
        Short alias for ``markersize`` (used when ``markersize`` is ``None``).
    edgecolor : str, sequence of float, or None, optional
        Marker outline color.
    ec : str, sequence of float, or None, optional
        Short alias for ``edgecolor`` (used when ``edgecolor`` is ``None``).
    edgewidth : float, default 0.75
        Marker outline stroke width in points.
    alpha : float, default 0.95
        Marker opacity in ``[0, 1]``.
    label : str or None, optional
        Optional legend label for the orientation dataset.
    direction_labels : sequence of str or None, optional
        Optional per-direction annotation labels matching the number of rows in
        ``orientations``.
    label_fontsize : float, default 8.0
        Font size in points for ``direction_labels``.
    zorder : int, default 4
        Drawing order for the IPF triangle and orientation markers.

    Returns
    -------
    Axes
        The configured IPF triangle :class:`Axes` instance.

    Raises
    ------
    ValueError
        If ``direction_labels`` is supplied when ``orientations`` is ``None``
        or empty, or if ``orientations`` does not have 3 components per vector.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import ipf_triangle
    >>> rng = np.random.default_rng(23)
    >>> grain_dirs = rng.normal(size=(60, 3))
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ipf_triangle(
    ...     ax,
    ...     grain_dirs,
    ...     kind="wulff",
    ...     color_by_ipf=True,
    ...     s=42,
    ...     edgecolor="#111827",
    ... )
    >>> fig.save("cubic_ipf_triangle.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    dirs = _extract_directions_3d(orientations)

    norm_dir_labels: list[str] | None = None
    if direction_labels is not None:
        if dirs is None:
            raise ValueError(
                "direction_labels cannot be provided when orientations is empty or None"
            )
        norm_dir_labels = _normalize_point_labels(
            direction_labels, dirs.shape[0], name="direction_labels"
        )

    handle.add_ipf_triangle(
        axes_id,
        directions=dirs,
        kind=_normalize_kind(kind),
        show_grid=bool(show_grid),
        grid_spacing_deg=float(grid_spacing_deg),
        show_vertex_labels=bool(show_vertex_labels),
        label_001=str(label_001),
        label_101=str(label_101),
        label_111=str(label_111),
        n_arc_pts=_validate_positive_int(n_arc_pts, "n_arc_pts", minimum=8),
        edge_color=_normalize_color(edge_color),
        edge_linewidth=float(first_not_none(edge_linewidth, lw, default=1.35)),
        grid_color=_normalize_color(grid_color),
        grid_alpha=float(grid_alpha),
        facecolor=_normalize_color(first_not_none(facecolor, fc)),
        vertex_fontsize=float(vertex_fontsize),
        color_by_ipf=bool(color_by_ipf),
        color=_normalize_color(color),
        marker=str(marker),
        markersize=float(first_not_none(markersize, s, default=38.0)),
        edgecolor=_normalize_color(first_not_none(edgecolor, ec)),
        edgewidth=float(edgewidth),
        alpha=float(alpha),
        label=str(label) if label is not None else None,
        direction_labels=norm_dir_labels,
        label_fontsize=float(label_fontsize),
        zorder=int(zorder),
    )
    return ax
