"""4-component quaternary tetrahedral phase and mixture diagram helpers for Plotato.

Wraps Plotato's native Rust quaternary primitives (``add_quaternary_frame``,
``add_quaternary_scatter``, and ``add_quaternary_line``) with pure-NumPy
4-component barycentric projection helpers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

from ..axes import Mappable, _ArtistHandle
from ._common import (
    coerce_1d_float64 as _coerce_1d_float64,
    coerce_single_color_str as _coerce_color,
    first_not_none,
    mark_user_bounds,
    maybe_add_guides,
    resolve_colormap,
    unwrap_axes,
)

if TYPE_CHECKING:
    from ..axes import Axes

ArrayLike1D: TypeAlias = Sequence[float | int | None] | npt.NDArray[Any] | Any
ArrayOrColumn: TypeAlias = ArrayLike1D | str
ColorLike: TypeAlias = str | Sequence[float] | npt.NDArray[Any]

_DEFAULT_AZIM_DEG: float = 35.0
_DEFAULT_ELEV_DEG: float = 22.0

_TET_HEIGHT: float = math.sqrt(2.0 / 3.0)
_TET_BASE_Z: float = -0.25 * _TET_HEIGHT
_TET_APEX_Z: float = 0.75 * _TET_HEIGHT
_SQRT3_OVER_6: float = math.sqrt(3.0) / 6.0

_TET_VERTICES = (
    (-0.5, -_SQRT3_OVER_6, _TET_BASE_Z),
    (0.5, -_SQRT3_OVER_6, _TET_BASE_Z),
    (0.0, 2.0 * _SQRT3_OVER_6, _TET_BASE_Z),
    (0.0, 0.0, _TET_APEX_Z),
)


def _coerce_labels4(labels: Sequence[str] | None) -> list[str]:
    if labels is None:
        return ["", "", "", ""]
    if isinstance(labels, (str, bytes)):
        raise TypeError(
            "labels must be a 4-element sequence of strings (A, B, C, D) or None, not a single string"
        )
    items = list(labels)
    if len(items) != 4:
        raise ValueError(
            f"labels must contain exactly 4 vertex labels (A, B, C, D), got {len(items)}"
        )
    return ["" if item is None else str(item) for item in items]


def _sanitize_camera(azim: float, elev: float) -> tuple[float, float]:
    az, el = float(azim), float(elev)
    return (
        az if math.isfinite(az) else _DEFAULT_AZIM_DEG,
        el if math.isfinite(el) else _DEFAULT_ELEV_DEG,
    )


def _resolve_camera(
    ax: Any, azim: float | None, elev: float | None
) -> tuple[float, float]:
    cfg = getattr(ax, "_quaternary_cfg", None)
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    return _sanitize_camera(
        first_not_none(azim, cfg_map.get("azim"), default=_DEFAULT_AZIM_DEG),
        first_not_none(elev, cfg_map.get("elev"), default=_DEFAULT_ELEV_DEG),
    )


def _coerce_4_coords(
    a: Any, b: Any, c: Any, d: Any, data: Any
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    return (
        _coerce_1d_float64(a, data=data, name="a"),
        _coerce_1d_float64(b, data=data, name="b"),
        _coerce_1d_float64(c, data=data, name="c"),
        _coerce_1d_float64(d, data=data, name="d"),
    )


def _record_mappable(
    ax: Any,
    values: npt.NDArray[np.float64],
    colormap: str,
    vmin: float | None,
    vmax: float | None,
) -> Mappable:
    rec = getattr(ax, "_record_mappable", None)
    if callable(rec):
        return rec(values, colormap, vmin, vmax)
    finite = values[np.isfinite(values)]
    rmin = (
        float(vmin)
        if vmin is not None
        else (float(np.min(finite)) if finite.size else 0.0)
    )
    rmax = (
        float(vmax)
        if vmax is not None
        else (float(np.max(finite)) if finite.size else 1.0)
    )
    mappable = Mappable(colormap, rmin, rmax, int(getattr(ax, "_id", 0)))
    ax._last_mappable = mappable
    return mappable


def barycentric4_to_3d(
    a: Any,
    b: Any,
    c: Any,
    d: Any,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert 4-component barycentric coordinates ``(a, b, c, d)`` to 3D tetrahedral ``(x, y, z)``.

    Maps normalized 4-component compositions onto a regular unit-edge
    tetrahedron centered at the origin with base vertices A, B, C at
    ``z = -sqrt(2/3) / 4`` and apex vertex D at ``z = +3 * sqrt(2/3) / 4``.

    Parameters
    ----------
    a : float or array-like
        First compositional component (vertex A). Accepts a scalar float or any
        NumPy-compatible array broadcastable with ``b``, ``c``, and ``d``.
    b : float or array-like
        Second compositional component (vertex B). Accepts a scalar float or
        array broadcastable with ``a``, ``c``, and ``d``.
    c : float or array-like
        Third compositional component (vertex C). Accepts a scalar float or
        array broadcastable with ``a``, ``b``, and ``d``.
    d : float or array-like
        Fourth (apex) compositional component (vertex D). Accepts a scalar
        float or array broadcastable with ``a``, ``b``, and ``c``.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        3D Cartesian coordinates ``(x, y, z)`` inside the unit-edge regular
        tetrahedron. Points are automatically normalized by ``a + b + c + d``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import barycentric4_to_3d
    >>> rng = np.random.default_rng(5)
    >>> comps = rng.dirichlet([2.0, 2.0, 2.0, 2.0], size=40)
    >>> x, y, z = barycentric4_to_3d(comps[:, 0], comps[:, 1], comps[:, 2], comps[:, 3])
    >>> fig, ax = plt.subplots(refwidth=3.8, projection="3d")
    >>> ax.scatter3d(x, y, z, color="#0f766e", s=28)
    >>> ax.format(xlabel="Tetrahedral ($x$)", ylabel="Tetrahedral ($y$)", zlabel="Tetrahedral ($z$)")
    >>> fig.save("quaternary_barycentric4_to_3d.svg")
    """
    aa, ba, ca, da = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(c, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
    )
    total = aa + ba + ca + da
    finite = (
        np.isfinite(aa)
        & np.isfinite(ba)
        & np.isfinite(ca)
        & np.isfinite(da)
        & np.isfinite(total)
    )
    zero_sum = finite & (np.abs(total) <= 1e-12)
    nonzero = finite & ~zero_sum

    x = np.full(aa.shape, np.nan, dtype=np.float64)
    y = np.full(aa.shape, np.nan, dtype=np.float64)
    z = np.full(aa.shape, np.nan, dtype=np.float64)
    if np.any(zero_sum):
        x[zero_sum] = y[zero_sum] = z[zero_sum] = 0.0
    if np.any(nonzero):
        inv = 1.0 / total[nonzero]
        na, nb, nc, nd = (
            aa[nonzero] * inv,
            ba[nonzero] * inv,
            ca[nonzero] * inv,
            da[nonzero] * inv,
        )
        va, vb, vc, vd = _TET_VERTICES
        x[nonzero] = na * va[0] + nb * vb[0] + nc * vc[0] + nd * vd[0]
        y[nonzero] = na * va[1] + nb * vb[1] + nc * vc[1] + nd * vd[1]
        z[nonzero] = na * va[2] + nb * vb[2] + nc * vc[2] + nd * vd[2]
    return x, y, z


def project_quaternary(
    a: Any,
    b: Any,
    c: Any,
    d: Any,
    *,
    azim: float = _DEFAULT_AZIM_DEG,
    elev: float = _DEFAULT_ELEV_DEG,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Project 4-component compositions ``(a, b, c, d)`` to 2D screen coordinates and depth.

    Applies :func:`barycentric4_to_3d` followed by orthographic camera
    projection at ``(azim, elev)`` matching :func:`quaternary_frame`.

    Parameters
    ----------
    a : float or array-like
        First compositional component (vertex A), broadcastable with ``b``,
        ``c``, and ``d``.
    b : float or array-like
        Second compositional component (vertex B), broadcastable with ``a``,
        ``c``, and ``d``.
    c : float or array-like
        Third compositional component (vertex C), broadcastable with ``a``,
        ``b``, and ``d``.
    d : float or array-like
        Fourth (apex) compositional component (vertex D), broadcastable with
        ``a``, ``b``, and ``c``.
    azim : float, default 35.0
        Camera azimuth viewing angle in degrees.
    elev : float, default 22.0
        Camera elevation viewing angle in degrees.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        Projected 2D coordinates ``(u, v)`` in the quaternary axes frame plus
        signed camera ``depth`` (larger values are closer to the viewer).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import project_quaternary, quaternary_frame
    >>> a = np.array([0.55, 0.25, 0.15, 0.25])
    >>> b = np.array([0.15, 0.50, 0.20, 0.25])
    >>> c = np.array([0.15, 0.15, 0.45, 0.25])
    >>> d = np.array([0.15, 0.10, 0.20, 0.25])
    >>> u, v, depth = project_quaternary(a, b, c, d, azim=35.0, elev=22.0)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> quaternary_frame(ax, labels=("Fe", "Cr", "Ni", "Co"), azim=35.0, elev=22.0)
    >>> ax.scatter(u, v, s=55, color="#dc2626")
    >>> fig.save("quaternary_project_overlay.svg")
    """
    x, y, z = barycentric4_to_3d(a, b, c, d)
    az, el = _sanitize_camera(azim, elev)
    sin_a, cos_a = math.sin(math.radians(az)), math.cos(math.radians(az))
    sin_e, cos_e = math.sin(math.radians(el)), math.cos(math.radians(el))
    u = -sin_a * x + cos_a * y
    v = -sin_e * cos_a * x - sin_e * sin_a * y + cos_e * z
    depth = cos_e * cos_a * x + cos_e * sin_a * y + sin_e * z
    return u, v, depth


def quaternary_frame(
    ax: Axes,
    labels: Sequence[str] | None = ("A", "B", "C", "D"),
    azim: float = _DEFAULT_AZIM_DEG,
    elev: float = _DEFAULT_ELEV_DEG,
    *,
    show_grid: bool = True,
    grid_steps: int = 5,
    edge_color: ColorLike | None = None,
    front_edge_width: float = 1.25,
    back_edge_width: float = 0.95,
    back_edge_alpha: float = 0.55,
    grid_color: ColorLike | None = None,
    grid_width: float = 0.55,
    grid_alpha: float = 0.24,
    label_color: ColorLike | None = None,
    label_fontsize: float = 9.5,
    pad_frac: float = 0.22,
) -> Axes:
    """Configure an ``Axes`` as a 4-component quaternary tetrahedral diagram.

    Draws an orthographically projected regular tetrahedron with depth-aware
    solid front edges and subtle back edges, optional ternary gridlines on the
    back faces, and corner component labels, storing ``(azim, elev)`` on ``ax``
    for subsequent :func:`quaternary_scatter` and :func:`quaternary_line` calls.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance to configure as a quaternary
        tetrahedral diagram.
    labels : sequence of 4 str or None, default ('A', 'B', 'C', 'D')
        Vertex labels for the four compositional components ``(A, B, C, D)``
        where ``A``, ``B``, ``C`` form the base triangle and ``D`` is the apex.
        Pass ``None`` to omit vertex labels.
    azim : float, default 35.0
        Camera azimuth angle in degrees around the vertical tetrahedron axis.
    elev : float, default 22.0
        Camera elevation angle in degrees above the base plane.
    show_grid : bool, default True
        Whether to draw ternary compositional gridlines on the rear tetrahedral
        faces.
    grid_steps : int, default 5
        Number of grid intervals along each tetrahedral edge (clamped to >= 2).
    edge_color : str, sequence of float, or None, optional
        Stroke color for the six tetrahedral wireframe edges.
    front_edge_width : float, default 1.25
        Stroke width in points for front-facing tetrahedral edges.
    back_edge_width : float, default 0.95
        Stroke width in points for occluded rear tetrahedral edges.
    back_edge_alpha : float, default 0.55
        Opacity in ``[0, 1]`` for rear tetrahedral edges.
    grid_color : str, sequence of float, or None, optional
        Stroke color for rear-face ternary gridlines.
    grid_width : float, default 0.55
        Stroke width in points for rear-face gridlines.
    grid_alpha : float, default 0.24
        Opacity in ``[0, 1]`` for rear-face gridlines.
    label_color : str, sequence of float, or None, optional
        Text color for the four vertex labels.
    label_fontsize : float, default 9.5
        Font size in points for the four vertex labels.
    pad_frac : float, default 0.22
        Fractional whitespace margin around the projected tetrahedron for
        vertex labels.

    Returns
    -------
    Axes
        The configured quaternary :class:`Axes` instance.

    Raises
    ------
    TypeError
        If ``labels`` is passed as a single string instead of a 4-element
        sequence.
    ValueError
        If ``labels`` does not contain exactly 4 entries.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import quaternary_frame, quaternary_scatter
    >>> rng = np.random.default_rng(12)
    >>> alloy = rng.dirichlet([3.0, 2.5, 2.0, 1.5], size=60)
    >>> hardness = 320.0 + 180.0 * alloy[:, 3] - 90.0 * alloy[:, 1]
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> quaternary_frame(ax, labels=("Fe", "Cr", "Ni", "Mo"), azim=38.0, elev=24.0)
    >>> quaternary_scatter(
    ...     ax,
    ...     alloy[:, 0],
    ...     alloy[:, 1],
    ...     alloy[:, 2],
    ...     alloy[:, 3],
    ...     c_values=hardness,
    ...     cmap="plasma",
    ...     colorbar="right",
    ... )
    >>> fig.save("quaternary_hea_frame.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    eff_azim, eff_elev = _sanitize_camera(azim, elev)
    resolved_labels = _coerce_labels4(labels)

    handle.add_quaternary_frame(
        axes_id,
        azim_deg=eff_azim,
        elev_deg=eff_elev,
        labels=resolved_labels,
        show_grid=bool(show_grid),
        grid_steps=max(2, int(grid_steps)),
        edge_color=_coerce_color(edge_color),
        front_edge_width=float(front_edge_width),
        back_edge_width=float(back_edge_width),
        back_edge_alpha=float(back_edge_alpha),
        grid_color=_coerce_color(grid_color),
        grid_width=float(grid_width),
        grid_alpha=float(grid_alpha),
        label_color=_coerce_color(label_color),
        label_fontsize=float(label_fontsize),
        pad_frac=float(pad_frac),
    )

    ax._is_quaternary = True
    ax._quaternary_cfg = {
        "azim": eff_azim,
        "elev": eff_elev,
        "labels": tuple(resolved_labels),
    }
    mark_user_bounds(ax)
    return ax


def quaternary_scatter(
    ax: Axes,
    a: ArrayOrColumn,
    b: ArrayOrColumn,
    c: ArrayOrColumn,
    d: ArrayOrColumn,
    *,
    data: Any = None,
    azim: float | None = None,
    elev: float | None = None,
    color: ColorLike | None = None,
    c_values: ArrayOrColumn | None = None,
    cmap: Any = None,
    colormap: Any = None,
    cmap_kw: dict[str, Any] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    s: ArrayOrColumn | float | None = None,
    sizes: ArrayOrColumn | float | None = None,
    marker_size: float = 36.0,
    marker: str | None = "o",
    edgecolor: ColorLike | None = None,
    ec: ColorLike | None = None,
    edgewidth: float = 0.6,
    alpha: float = 0.9,
    label: str | None = None,
    drop_lines: bool = False,
    drop_line_color: ColorLike | None = None,
    drop_line_width: float = 0.7,
    drop_line_style: str | None = ":",
    drop_line_alpha: float = 0.45,
    depth_size_scale: float = 0.0,
    zorder: int | None = None,
    colorbar: Any = None,
    colorbar_kw: dict[str, Any] | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> Mappable | _ArtistHandle:
    r"""Plot 4-component quaternary compositions ``(a, b, c, d)`` as depth-sorted scatter points.

    Automatically normalizes each point by ``a + b + c + d``, projects into the
    tetrahedron using the camera configured by :func:`quaternary_frame` (or
    explicit ``azim``/``elev``), sorts markers back-to-front by camera depth,
    and optionally draws vertical drop-lines to the ABC basal plane.

    Parameters
    ----------
    ax : Axes
        Target quaternary :class:`Axes` instance (typically initialized with
        :func:`quaternary_frame`).
    a : array-like or str
        1D component A fractions/percentages (or a column name in ``data``).
    b : array-like or str
        1D component B fractions/percentages matching ``a`` (or column name in
        ``data``).
    c : array-like or str
        1D component C fractions/percentages matching ``a`` (or column name in
        ``data``).
    d : array-like or str
        1D apex component D fractions/percentages matching ``a`` (or column
        name in ``data``).
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when coordinates, ``c_values``, or ``s`` are column
        names.
    azim : float or None, optional
        Camera azimuth angle in degrees. Inherits :func:`quaternary_frame`'s
        ``azim`` when ``None``.
    elev : float or None, optional
        Camera elevation angle in degrees. Inherits :func:`quaternary_frame`'s
        ``elev`` when ``None``.
    color : str, sequence of float, or None, optional
        Uniform marker face color when ``c_values`` is not provided.
    c_values : array-like, str, or None, optional
        1D numeric scalar property (e.g. liquidus temperature, hardness, or
        ionic conductivity) mapped through ``cmap``/``colormap``.
    cmap : str, Colormap, or None, optional
        Colormap name or :class:`Colormap` instance for ``c_values``.
    colormap : str, Colormap, or None, optional
        Long alias for ``cmap`` (used when ``cmap`` is ``None``).
    cmap_kw : dict or None, optional
        Optional keyword arguments forwarded to Plotato's colormap constructor
        (e.g. ``{'left': 0.1, 'right': 0.9}``).
    vmin : float or None, optional
        Lower normalization bound for colormapping ``c_values``.
    vmax : float or None, optional
        Upper normalization bound for colormapping ``c_values``.
    s : float, array-like, str, or None, optional
        Scalar marker area or per-point marker areas in points^2 (or column
        name in ``data``). Mutually exclusive with ``sizes``.
    sizes : float, array-like, str, or None, optional
        Long alias for ``s``. Mutually exclusive with ``s``.
    marker_size : float, default 36.0
        Default marker area in points^2 when neither ``s`` nor ``sizes`` is
        given.
    marker : str or None, default 'o'
        Scatter marker glyph (e.g. ``'o'``, ``'s'``, ``'^'``, ``'D'``).
    edgecolor : str, sequence of float, or None, optional
        Marker outline color.
    ec : str, sequence of float, or None, optional
        Short alias for ``edgecolor`` (used when ``edgecolor`` is ``None``).
    edgewidth : float, default 0.6
        Marker outline stroke width in points.
    alpha : float, default 0.9
        Marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for this scatter series.
    drop_lines : bool, default False
        When ``True``, draw vertical drop-lines from each point straight down
        to its ``d = 0`` projection on the ABC basal triangle for 3D depth
        clarity.
    drop_line_color : str, sequence of float, or None, optional
        Stroke color for basal drop-lines.
    drop_line_width : float, default 0.7
        Stroke width in points for basal drop-lines.
    drop_line_style : str or None, default ':'
        Dash pattern for basal drop-lines.
    drop_line_alpha : float, default 0.45
        Opacity in ``[0, 1]`` for basal drop-lines.
    depth_size_scale : float, default 0.0
        Perspective marker-size scaling factor with camera depth (``0.0``
        disables depth scaling; positive values enlarge nearer points).
    zorder : int or None, optional
        Drawing order for the scatter markers and drop-lines.
    colorbar : bool, str, or None, optional
        When truthy (or a location string such as ``'right'``) and ``c_values``
        is given, attach a colorbar to ``ax``.
    colorbar_kw : dict or None, optional
        Additional keyword arguments forwarded to ``ax.colorbar()`` (such as
        ``{'label': 'Liquidus ($T$, K)'}``).
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    Mappable or _ArtistHandle
        Returns a :class:`Mappable` when ``c_values`` is colormapped, otherwise
        an internal artist handle for legend tracking.

    Raises
    ------
    TypeError
        If both ``s`` and ``sizes`` are provided.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import quaternary_frame, quaternary_scatter
    >>> rng = np.random.default_rng(29)
    >>> comps = rng.dirichlet([2.2, 2.2, 2.2, 1.8], size=50)
    >>> conductivity = 10.0 * comps[:, 0] + 4.0 * comps[:, 3] + rng.normal(0.0, 0.3, 50)
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> quaternary_frame(ax, labels=("Li2O", "La2O3", "ZrO2", "Al2O3"))
    >>> m = quaternary_scatter(
    ...     ax,
    ...     comps[:, 0],
    ...     comps[:, 1],
    ...     comps[:, 2],
    ...     comps[:, 3],
    ...     c_values=conductivity,
    ...     cmap="viridis",
    ...     drop_lines=True,
    ...     depth_size_scale=0.35,
    ...     colorbar="right",
    ...     colorbar_kw={"label": r"Conductivity ($\sigma$, mS/cm)"},
    ... )
    >>> fig.save("quaternary_scatter.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    eff_azim, eff_elev = _resolve_camera(ax, azim, elev)
    a_arr, b_arr, c_arr, d_arr = _coerce_4_coords(a, b, c, d, data)

    if s is not None and sizes is not None:
        raise TypeError("Specify at most one of 's' or 'sizes'")
    raw_size = first_not_none(s, sizes)

    sizes_arr: npt.NDArray[np.float64] | None = None
    eff_marker_size = float(marker_size)
    if raw_size is not None:
        if not (data is not None and isinstance(raw_size, str)) and (
            isinstance(raw_size, (int, float, np.number))
            or (isinstance(raw_size, np.ndarray) and raw_size.ndim == 0)
        ):
            eff_marker_size = float(raw_size)
        else:
            sizes_arr = _coerce_1d_float64(raw_size, data=data, name="s")

    c_vals_arr: npt.NDArray[np.float64] | None = None
    resolved_cmap: str | None = None
    if c_values is not None:
        c_vals_arr = _coerce_1d_float64(c_values, data=data, name="c_values")
        resolved_cmap = resolve_colormap(
            ax, first_not_none(cmap, colormap), cmap_kw=cmap_kw, default=None
        )

    resolved_color = _coerce_color(color)
    resolved_ec = _coerce_color(first_not_none(edgecolor, ec))
    eff_marker = "o" if marker is None else str(marker)
    eff_alpha = float(alpha)
    eff_label = str(label) if label is not None else None

    handle.add_quaternary_scatter(
        axes_id,
        a_arr,
        b_arr,
        c_arr,
        d_arr,
        azim_deg=eff_azim,
        elev_deg=eff_elev,
        color=resolved_color,
        c_values=c_vals_arr,
        colormap=resolved_cmap,
        vmin=float(vmin) if vmin is not None else None,
        vmax=float(vmax) if vmax is not None else None,
        sizes=sizes_arr,
        marker_size=eff_marker_size,
        marker=eff_marker,
        edgecolor=resolved_ec,
        edgewidth=float(edgewidth),
        alpha=eff_alpha,
        label=eff_label,
        drop_lines=bool(drop_lines),
        drop_line_color=_coerce_color(drop_line_color),
        drop_line_width=float(drop_line_width),
        drop_line_style=":" if drop_line_style is None else str(drop_line_style),
        drop_line_alpha=float(drop_line_alpha),
        depth_size_scale=float(depth_size_scale),
        zorder=int(zorder) if zorder is not None else None,
    )

    mappable: Mappable | None = (
        _record_mappable(
            ax,
            c_vals_arr,
            resolved_cmap,
            float(vmin) if vmin is not None else None,
            float(vmax) if vmax is not None else None,
        )
        if (c_vals_arr is not None and resolved_cmap is not None)
        else None
    )
    maybe_add_guides(
        ax,
        mappable,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
        legend=legend,
        legend_kw=legend_kw,
    )
    if mappable is not None:
        return mappable

    return _ArtistHandle(
        ax,
        kind="scatter",
        label=eff_label,
        color=resolved_color,
        edgecolor=resolved_ec,
        marker=eff_marker,
        alpha=eff_alpha,
        sizes=sizes_arr if sizes_arr is not None else [eff_marker_size],
    )


def quaternary_line(
    ax: Axes,
    a: ArrayOrColumn,
    b: ArrayOrColumn,
    c: ArrayOrColumn,
    d: ArrayOrColumn,
    *,
    data: Any = None,
    azim: float | None = None,
    elev: float | None = None,
    color: ColorLike | None = None,
    linewidth: float = 1.5,
    lw: float | None = None,
    linestyle: str | None = "-",
    ls: str | None = None,
    marker: str | None = "none",
    markersize: float = 4.5,
    ms: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: int | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> _ArtistHandle:
    """Plot a 4-component quaternary composition path ``(a, b, c, d)`` inside the tetrahedron.

    Ideal for liquidus cotectic boundaries, crystallization trajectories,
    reaction pathways, or distillation curves in 4-component phase space.

    Parameters
    ----------
    ax : Axes
        Target quaternary :class:`Axes` instance (typically initialized with
        :func:`quaternary_frame`).
    a : array-like or str
        Ordered 1D component A fractions/percentages (or column name in ``data``).
    b : array-like or str
        Ordered 1D component B fractions/percentages matching ``a``.
    c : array-like or str
        Ordered 1D component C fractions/percentages matching ``a``.
    d : array-like or str
        Ordered 1D apex component D fractions/percentages matching ``a``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``a``, ``b``, ``c``, ``d`` are column names.
    azim : float or None, optional
        Camera azimuth angle in degrees. Inherits :func:`quaternary_frame`'s
        ``azim`` when ``None``.
    elev : float or None, optional
        Camera elevation angle in degrees. Inherits :func:`quaternary_frame`'s
        ``elev`` when ``None``.
    color : str, sequence of float, or None, optional
        Trajectory stroke and marker color.
    linewidth : float, default 1.5
        Trajectory stroke width in points.
    lw : float or None, optional
        Short alias for ``linewidth``; takes precedence when provided.
    linestyle : str or None, default '-'
        Stroke dash pattern (``'-'``, ``'--'``, ``':'``, ``'-.'``, or ``None``).
    ls : str or None, optional
        Short alias for ``linestyle``; takes precedence when provided.
    marker : str or None, default 'none'
        Optional marker glyph placed at each trajectory vertex.
    markersize : float, default 4.5
        Marker size in points when ``marker`` is enabled.
    ms : float or None, optional
        Short alias for ``markersize``; takes precedence when provided.
    alpha : float, default 1.0
        Stroke and marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for this composition trajectory.
    zorder : int or None, optional
        Drawing order for the trajectory line.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    _ArtistHandle
        Artist handle describing the plotted trajectory for legend integration.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import quaternary_frame, quaternary_line
    >>> t = np.linspace(0.0, 1.0, 40)
    >>> a = 0.65 * (1.0 - t) + 0.10 * t
    >>> b = 0.15 + 0.25 * np.sin(np.pi * t)
    >>> c = 0.10 + 0.30 * t
    >>> d = np.maximum(0.05, 1.0 - (a + b + c))
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> quaternary_frame(ax, labels=("SiO2", "Al2O3", "CaO", "MgO"))
    >>> quaternary_line(
    ...     ax,
    ...     a,
    ...     b,
    ...     c,
    ...     d,
    ...     color="#b45309",
    ...     linewidth=2.0,
    ...     marker="o",
    ...     markersize=3.0,
    ...     label="Cotectic melt path",
    ...     legend="upper right",
    ... )
    >>> fig.save("quaternary_cotectic_path.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    eff_azim, eff_elev = _resolve_camera(ax, azim, elev)
    a_arr, b_arr, c_arr, d_arr = _coerce_4_coords(a, b, c, d, data)

    resolved_color = _coerce_color(color)
    eff_lw = float(first_not_none(lw, linewidth))
    raw_ls = first_not_none(ls, linestyle)
    eff_ls = "none" if raw_ls is None else str(raw_ls)
    eff_marker = "none" if marker is None else str(marker)
    eff_ms = float(first_not_none(ms, markersize))
    eff_alpha = float(alpha)
    eff_label = str(label) if label is not None else None

    handle.add_quaternary_line(
        axes_id,
        a_arr,
        b_arr,
        c_arr,
        d_arr,
        azim_deg=eff_azim,
        elev_deg=eff_elev,
        color=resolved_color,
        linewidth=eff_lw,
        linestyle=eff_ls,
        marker=eff_marker,
        markersize=eff_ms,
        alpha=eff_alpha,
        label=eff_label,
        zorder=int(zorder) if zorder is not None else None,
    )
    maybe_add_guides(ax, None, legend=legend, legend_kw=legend_kw)

    return _ArtistHandle(
        ax,
        kind="line",
        label=eff_label,
        color=resolved_color,
        linewidth=eff_lw,
        linestyle=eff_ls,
        marker=eff_marker,
        markersize=eff_ms,
        alpha=eff_alpha,
    )


__all__ = [
    "barycentric4_to_3d",
    "project_quaternary",
    "quaternary_frame",
    "quaternary_line",
    "quaternary_scatter",
]
