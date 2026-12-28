"""Quaternary tetrahedral barycentric geometry, camera projection, and frame setup helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, cast
from .._typing import ArrayLike, ColorLike, ColorSequence, DataContainer

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost

import numpy as np
import numpy.typing as npt

from ..axes import Mappable
from ._common import (
    coerce_1d_float64 as _coerce_1d_float64,
)
from ._common import (
    coerce_single_color_str as _coerce_color,
)
from ._common import (
    first_not_none,
    mark_user_bounds,
    unwrap_axes,
)

if TYPE_CHECKING:
    from ..axes import Axes

ArrayLike1D: TypeAlias = Sequence[float | int | None] | np.ndarray | Any
ArrayOrColumn: TypeAlias = ArrayLike1D | str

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
    ax: Axes | _AxesMixinHost, azim: float | None, elev: float | None
) -> tuple[float, float]:
    cfg = getattr(ax, "_quaternary_cfg", None)
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    return _sanitize_camera(
        first_not_none(azim, cfg_map.get("azim"), default=_DEFAULT_AZIM_DEG),
        first_not_none(elev, cfg_map.get("elev"), default=_DEFAULT_ELEV_DEG),
    )


def _coerce_4_coords(
    a: ArrayLike,
    b: ArrayLike,
    c: ColorLike | ColorSequence,
    d: object,
    data: ArrayLike | DataContainer | None,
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
    ax: Axes | _AxesMixinHost,
    values: npt.NDArray[np.float64],
    colormap: str,
    vmin: float | None,
    vmax: float | None,
) -> Mappable:
    rec = getattr(ax, "_record_mappable", None)
    if callable(rec):
        return cast(Mappable, rec(values, colormap, vmin, vmax))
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
    a: ArrayLike,
    b: ArrayLike,
    c: ColorLike | ColorSequence,
    d: object,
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
    a: ArrayLike,
    b: ArrayLike,
    c: ColorLike | ColorSequence,
    d: object,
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

    ax_any: Any = ax
    ax_any._is_quaternary = True
    ax_any._quaternary_cfg = {
        "azim": eff_azim,
        "elev": eff_elev,
        "labels": tuple(resolved_labels),
    }
    mark_user_bounds(ax)
    return ax
