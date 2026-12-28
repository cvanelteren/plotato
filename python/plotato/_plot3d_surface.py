"""3D bar and quiver plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Sequence

import math
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, LevelsLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from .axes import Mappable
from .colors import Colormap, Cycle, parse_color_rgba, rgba_to_hex
from .rc import rc

_LIGHT_DIR: tuple[float, float, float] = (0.4242640687, 0.3636549160, 0.8287495787)


# Each entry: (outward_normal, 4 corner offsets in (dx, dy, dz) in CCW order from outside)
_BOX_FACES: tuple[
    tuple[tuple[float, float, float], tuple[tuple[int, int, int], ...]], ...
] = (
    ((0.0, 0.0, -1.0), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    ((0.0, 0.0, 1.0), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((0.0, -1.0, 0.0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0.0, 1.0, 0.0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((-1.0, 0.0, 0.0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((1.0, 0.0, 0.0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
)


def _is_single_color(color: ColorLike | ColorSequence) -> bool:
    if isinstance(color, str):
        return True
    if isinstance(color, (tuple, list, np.ndarray)):
        arr = np.asarray(color, dtype=object)
        if arr.ndim == 1 and arr.size in (3, 4):
            return all(isinstance(v, (int, float, np.number)) for v in color)
    return False


def _shade_rgba(
    rgba: tuple[float, float, float, float],
    normal: tuple[float, float, float],
    shade: bool,
) -> tuple[float, float, float, float]:
    if not shade:
        return rgba
    ndotl = max(
        0.0,
        normal[0] * _LIGHT_DIR[0]
        + normal[1] * _LIGHT_DIR[1]
        + normal[2] * _LIGHT_DIR[2],
    )
    fac = 0.58 + 0.42 * ndotl
    return (
        min(1.0, max(0.0, rgba[0] * fac)),
        min(1.0, max(0.0, rgba[1] * fac)),
        min(1.0, max(0.0, rgba[2] * fac)),
        rgba[3],
    )


def _record_or_make_mappable(
    ax: Axes | _AxesMixinHost,
    values: LevelsLike,
    cmap: ColormapLike | None,
    vmin: float | None = None,
    vmax: float | None = None,
    *,
    levels: list[float] | None = None,
) -> tuple[Mappable, Colormap]:
    cm = (
        cmap
        if isinstance(cmap, Colormap)
        else Colormap(cmap if cmap is not None else rc["cmap"])
    )
    if hasattr(ax, "_record_mappable"):
        mappable = ax._record_mappable(
            values, cm.to_plotato_name(), vmin, vmax, levels=levels
        )
    else:
        arr = np.asarray(values, dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        dmin = float(np.min(fin)) if fin.size > 0 else 0.0
        dmax = float(np.max(fin)) if fin.size > 0 else 1.0
        rmin = float(vmin) if vmin is not None else dmin
        rmax = float(vmax) if vmax is not None else dmax
        mappable = Mappable(
            cm.to_plotato_name(), rmin, rmax, getattr(ax, "_id", 0), levels=levels
        )
        ax._last_mappable = mappable
    return mappable, cm


def _append_box(
    verts_out: list[list[float]],
    tris_out: list[list[int]],
    vcols_out: list[tuple[float, float, float, float]],
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    rgba: tuple[float, float, float, float],
    shade: bool,
) -> None:
    xs = (x0, x1)
    ys = (y0, y1)
    zs = (z0, z1)
    for normal, corners in _BOX_FACES:
        base = len(verts_out)
        col = _shade_rgba(rgba, normal, shade)
        for cx, cy, cz in corners:
            verts_out.append([xs[cx], ys[cy], zs[cz]])
            vcols_out.append(col)
        tris_out.append([base, base + 1, base + 2])
        tris_out.append([base, base + 2, base + 3])


def bar3d(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    dx: Any,
    dy: Any,
    dz: Any,
    *,
    color: ColorLike | ColorSequence | None = None,
    shade: bool = True,
    alpha: float = 1.0,
    cmap: ColormapLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    label: str | None = None,
) -> Mappable | Any:
    """Render 3D rectangular bars (12 triangles per watertight prism) via ``ax.plot_trisurf``.

    Constructs axis-aligned 3D prisms from anchor corners ``(x, y, z)`` and
    extents ``(dx, dy, dz)``, applies directional Lambertian face shading when
    ``shade=True``, and submits a single batched triangle mesh to Plotato's
    native 3D engine.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (automatically promoted to 3D
        mode if not already configured with ``projection='3d'``).
    x : float or array-like
        Anchor x-coordinate(s) of the bar bases. Broadcastable with ``y``,
        ``z``, ``dx``, ``dy``, and ``dz`` (scalar, 1D, or 2D grid).
    y : float or array-like
        Anchor y-coordinate(s) of the bar bases. Broadcastable with ``x``,
        ``z``, ``dx``, ``dy``, and ``dz``.
    z : float or array-like
        Anchor z-coordinate(s) of the bar bases (commonly ``0.0``).
        Broadcastable with ``x``, ``y``, ``dx``, ``dy``, and ``dz``.
    dx : float or array-like
        Bar width(s) along the x-axis (scalar or array broadcastable with
        ``x``). Negative extents are flipped automatically.
    dy : float or array-like
        Bar depth(s) along the y-axis (scalar or array broadcastable with
        ``y``). Negative extents are flipped automatically.
    dz : float or array-like
        Bar height(s) along the z-axis (scalar or array broadcastable with
        ``z``). Also serves as the default scalar field when ``cmap`` is set.
    color : str, tuple, sequence, or array-like, optional
        Single CSS/hex/RGB/RGBA color for all bars, an ``(N, 3)``/``(N, 4)``
        array or sequence of per-bar colors, or a 1D numeric scalar array of
        length ``N`` mapped through ``cmap`` (or the default colormap).
    shade : bool, default True
        Whether to apply directional diffuse Lambertian shading per box face
        for clear 3D depth perception.
    alpha : float, default 1.0
        Opacity in ``[0, 1]`` for all bar faces.
    cmap : str, Colormap, or None, optional
        Colormap name or :class:`Colormap` instance used to color bars by
        ``dz`` (or numeric ``color`` values) and return a :class:`Mappable`
        compatible with ``ax.colorbar()``.
    vmin : float or None, optional
        Lower normalization bound for colormapping. Defaults to the minimum
        finite colormapped value.
    vmax : float or None, optional
        Upper normalization bound for colormapping. Defaults to the maximum
        finite colormapped value.
    label : str or None, optional
        Optional legend label for the 3D bar collection.

    Returns
    -------
    Mappable or Axes
        A :class:`Mappable` when colormapping is active (for ``colorbar``),
        otherwise the target :class:`Axes` instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.plot3d import bar3d
    >>> rng = np.random.default_rng(42)
    >>> gx, gy = np.meshgrid(np.arange(5, dtype=float), np.arange(4, dtype=float))
    >>> heights = 1.5 + 3.0 * np.exp(-0.25 * ((gx - 2.0) ** 2 + (gy - 1.5) ** 2)) + rng.uniform(0.0, 0.5, gx.shape)
    >>> fig, ax = plt.subplots(refwidth=4.2, projection="3d")
    >>> m = bar3d(ax, gx, gy, 0.0, 0.72, 0.72, heights, cmap="viridis", shade=True)
    >>> ax.format(xlabel="Channel ($x$)", ylabel="Band ($y$)", zlabel="Power ($P$, dB)")
    >>> fig.save("plot3d_bar3d.svg")
    """
    ax._is_3d = True
    xb, yb, zb, dxb, dyb, dzb = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
        np.asarray(dx, dtype=np.float64),
        np.asarray(dy, dtype=np.float64),
        np.asarray(dz, dtype=np.float64),
    )
    xa, ya, za = xb.ravel(), yb.ravel(), zb.ravel()
    dxa, dya, dza = dxb.ravel(), dyb.ravel(), dzb.ravel()

    valid = (
        np.isfinite(xa)
        & np.isfinite(ya)
        & np.isfinite(za)
        & np.isfinite(dxa)
        & np.isfinite(dya)
        & np.isfinite(dza)
    )
    n_raw = xa.size
    if not np.any(valid):
        return ax

    xv, yv, zv = xa[valid], ya[valid], za[valid]
    dxv, dyv, dzv = dxa[valid], dya[valid], dza[valid]
    n = xv.size

    mappable: Mappable | None = None
    bar_rgbas: list[tuple[float, float, float, float]]

    if cmap is not None:
        c_vals = dzv
        if color is not None and not _is_single_color(color):
            c_raw = np.asarray(color, dtype=np.float64).ravel()
            if c_raw.size == n_raw:
                c_vals = c_raw[valid]
        mappable, cm = _record_or_make_mappable(ax, c_vals, cmap, vmin, vmax)
        span = mappable.vmax - mappable.vmin
        if span <= 1e-12:
            norm_vals = np.full(n, 0.5, dtype=np.float64)
        else:
            norm_vals = np.clip((c_vals - mappable.vmin) / span, 0.0, 1.0)
        bar_rgbas = [parse_color_rgba(cm.sample(float(t))) for t in norm_vals]
    elif color is None:
        default_rgba = parse_color_rgba(Cycle(rc["cycle"]).color_at(0))
        bar_rgbas = [default_rgba] * n
    elif _is_single_color(color):
        single_rgba = parse_color_rgba(color)
        bar_rgbas = [single_rgba] * n
    else:
        col_arr = np.asarray(color, dtype=object)
        if (
            col_arr.ndim == 2
            and col_arr.shape[0] == n_raw
            and col_arr.shape[1] in (3, 4)
        ):
            bar_rgbas = [
                parse_color_rgba(tuple(float(v) for v in col_arr[idx]))
                for idx in np.flatnonzero(valid)
            ]
        elif (
            col_arr.ndim == 1
            and col_arr.size == n_raw
            and isinstance(col_arr[0], (int, float, np.number))
        ):
            c_vals = np.asarray(color, dtype=np.float64).ravel()[valid]
            mappable, cm = _record_or_make_mappable(ax, c_vals, rc["cmap"], vmin, vmax)
            span = mappable.vmax - mappable.vmin
            norm_vals = (
                np.full(n, 0.5, dtype=np.float64)
                if span <= 1e-12
                else np.clip((c_vals - mappable.vmin) / span, 0.0, 1.0)
            )
            bar_rgbas = [parse_color_rgba(cm.sample(float(t))) for t in norm_vals]
        else:
            seq = (
                list(color)
                if isinstance(color, Sequence)
                else np.asarray(color, dtype=object).ravel().tolist()
            )
            if not seq:
                default_rgba = parse_color_rgba(Cycle(rc["cycle"]).color_at(0))
                bar_rgbas = [default_rgba] * n
            else:
                idxs = np.flatnonzero(valid)
                bar_rgbas = [parse_color_rgba(seq[int(idx) % len(seq)]) for idx in idxs]

    verts_out: list[list[float]] = []
    tris_out: list[list[int]] = []
    vcols_out: list[tuple[float, float, float, float]] = []

    for i in range(n):
        x0, x1 = (float(xv[i]), float(xv[i] + dxv[i]))
        if x0 > x1:
            x0, x1 = x1, x0
        y0, y1 = (float(yv[i]), float(yv[i] + dyv[i]))
        if y0 > y1:
            y0, y1 = y1, y0
        z0, z1 = (float(zv[i]), float(zv[i] + dzv[i]))
        if z0 > z1:
            z0, z1 = z1, z0
        _append_box(
            verts_out, tris_out, vcols_out, x0, y0, z0, x1, y1, z1, bar_rgbas[i], shade
        )

    verts = np.asarray(verts_out, dtype=np.float64)
    tris = np.asarray(tris_out, dtype=np.int64)
    vcols = np.asarray(vcols_out, dtype=np.float64)
    rep_hex = rgba_to_hex(bar_rgbas[0])

    ax.plot_trisurf(
        verts,
        tris,
        vertex_colors=vcols,
        face_color=rep_hex,
        alpha=float(alpha),
        label=label,
    )
    return mappable if mappable is not None else ax


def quiver3d(
    ax: Axes,
    X: ArrayLike,
    Y: ArrayLike,
    Z: ArrayLike,
    U: object,
    V: object,
    W: object,
    *,
    length: float = 1.0,
    normalize: bool = False,
    arrow_length_ratio: float = 0.3,
    color: ColorLike | ColorSequence | None = None,
    linewidth: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
) -> object:
    """Draw 3D vector shafts and symmetric arrowhead barbs via ``ax.plot3d``.

    Broadcasts tail positions ``(X, Y, Z)`` and vector components ``(U, V, W)``,
    omits zero-length or non-finite vectors, and renders shafts with symmetric
    24-degree 3D arrowhead barbs.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (automatically promoted to 3D
        mode if not already configured with ``projection='3d'``).
    X : float or array-like
        x-coordinates of vector arrow tails; broadcastable with ``Y``, ``Z``,
        ``U``, ``V``, and ``W``.
    Y : float or array-like
        y-coordinates of vector arrow tails; broadcastable with ``X``, ``Z``,
        ``U``, ``V``, and ``W``.
    Z : float or array-like
        z-coordinates of vector arrow tails; broadcastable with ``X``, ``Y``,
        ``U``, ``V``, and ``W``.
    U : float or array-like
        x-components of the 3D vector field at ``(X, Y, Z)``.
    V : float or array-like
        y-components of the 3D vector field at ``(X, Y, Z)``.
    W : float or array-like
        z-components of the 3D vector field at ``(X, Y, Z)``.
    length : float, default 1.0
        Multiplicative arrow length scale in data units (exact arrow length
        when ``normalize=True``).
    normalize : bool, default False
        When ``True``, normalize every non-zero vector to unit direction before
        scaling by ``length`` so all arrows share equal length.
    arrow_length_ratio : float, default 0.3
        Length of each arrowhead barb as a fraction of the rendered shaft
        length. Set to ``0.0`` to draw plain vector sticks without heads.
    color : str, tuple, sequence of colors, or None, optional
        Uniform CSS/hex/RGB/RGBA color for all vectors, or a sequence of
        per-vector colors cycled across arrows. Defaults to the active palette.
    linewidth : float, default 1.2
        Arrow shaft and barb stroke width in points.
    alpha : float, default 1.0
        Stroke opacity in ``[0, 1]``.
    label : str or None, optional
        Optional legend label for the 3D vector field.

    Returns
    -------
    Axes
        The target :class:`Axes` instance with the 3D vector field added.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.plot3d import quiver3d
    >>> grid = np.linspace(-1.2, 1.2, 4)
    >>> X, Y, Z = np.meshgrid(grid, grid, grid)
    >>> U, V, W = -Y, X, 0.35 * np.ones_like(Z)
    >>> fig, ax = plt.subplots(refwidth=4.2, projection="3d")
    >>> quiver3d(ax, X, Y, Z, U, V, W, length=0.45, normalize=True, color="#0284c7")
    >>> ax.format(xlabel="Position ($x$)", ylabel="Position ($y$)", zlabel="Height ($z$)")
    >>> fig.save("plot3d_quiver3d.svg")
    """
    ax._is_3d = True
    xb, yb, zb, ub, vb, wb = np.broadcast_arrays(
        np.asarray(X, dtype=np.float64),
        np.asarray(Y, dtype=np.float64),
        np.asarray(Z, dtype=np.float64),
        np.asarray(U, dtype=np.float64),
        np.asarray(V, dtype=np.float64),
        np.asarray(W, dtype=np.float64),
    )
    xa, ya, za = xb.ravel(), yb.ravel(), zb.ravel()
    ua, va, wa = ub.ravel(), vb.ravel(), wb.ravel()

    valid = (
        np.isfinite(xa)
        & np.isfinite(ya)
        & np.isfinite(za)
        & np.isfinite(ua)
        & np.isfinite(va)
        & np.isfinite(wa)
    )
    if not np.any(valid):
        return ax

    n_raw = xa.size
    ratio = max(0.0, float(arrow_length_ratio))
    cos_a = 0.9135454576426009  # cos(24 deg)
    sin_a = 0.4067366430758002  # sin(24 deg)

    per_vec_colors: list[str] | None = None
    uniform_color: str
    if color is None:
        uniform_color = Cycle(rc["cycle"]).color_at(0)
    elif _is_single_color(color):
        uniform_color = (
            color if isinstance(color, str) else rgba_to_hex(parse_color_rgba(color))
        )
    else:
        seq = (
            list(color)
            if isinstance(color, Sequence)
            else np.asarray(color, dtype=object).ravel().tolist()
        )
        if not seq:
            uniform_color = Cycle(rc["cycle"]).color_at(0)
        else:
            per_vec_colors = [
                (item if isinstance(item, str) else rgba_to_hex(parse_color_rgba(item)))
                for item in (seq[i % len(seq)] for i in range(n_raw))
            ]
            uniform_color = per_vec_colors[0]

    nan = float("nan")
    batched_x: list[float] = []
    batched_y: list[float] = []
    batched_z: list[float] = []
    labeled = False

    for idx in np.flatnonzero(valid):
        x0, y0, z0 = float(xa[idx]), float(ya[idx]), float(za[idx])
        u0, v0, w0 = float(ua[idx]), float(va[idx]), float(wa[idx])
        mag = math.sqrt(u0 * u0 + v0 * v0 + w0 * w0)
        if mag <= 1e-15:
            continue
        dx, dy, dz = u0 / mag, v0 / mag, w0 / mag
        vec_len = float(length) if normalize else float(length) * mag
        if abs(vec_len) <= 1e-15:
            continue

        tx = x0 + vec_len * dx
        ty = y0 + vec_len * dy
        tz = z0 + vec_len * dz

        seg_x = [x0, tx, nan]
        seg_y = [y0, ty, nan]
        seg_z = [z0, tz, nan]

        if ratio > 0.0:
            barb_len = ratio * abs(vec_len)
            sign_l = 1.0 if vec_len >= 0.0 else -1.0
            rx, ry, rz = (0.0, 0.0, 1.0) if abs(dz) < 0.9 else (1.0, 0.0, 0.0)
            px = dy * rz - dz * ry
            py = dz * rx - dx * rz
            pz = dx * ry - dy * rx
            pn = math.sqrt(px * px + py * py + pz * pz)
            px, py, pz = px / pn, py / pn, pz / pn

            b1x = tx - barb_len * (sign_l * cos_a * dx + sin_a * px)
            b1y = ty - barb_len * (sign_l * cos_a * dy + sin_a * py)
            b1z = tz - barb_len * (sign_l * cos_a * dz + sin_a * pz)
            b2x = tx - barb_len * (sign_l * cos_a * dx - sin_a * px)
            b2y = ty - barb_len * (sign_l * cos_a * dy - sin_a * py)
            b2z = tz - barb_len * (sign_l * cos_a * dz - sin_a * pz)

            seg_x.extend([b1x, tx, b2x, nan])
            seg_y.extend([b1y, ty, b2y, nan])
            seg_z.extend([b1z, tz, b2z, nan])

        if per_vec_colors is not None:
            ax.plot3d(
                seg_x[:-1],
                seg_y[:-1],
                seg_z[:-1],
                color=per_vec_colors[int(idx)],
                linewidth=float(linewidth),
                alpha=float(alpha),
                label=label if not labeled else None,
            )
            labeled = True
        else:
            batched_x.extend(seg_x)
            batched_y.extend(seg_y)
            batched_z.extend(seg_z)

    if per_vec_colors is None and batched_x:
        ax.plot3d(
            batched_x[:-1],
            batched_y[:-1],
            batched_z[:-1],
            color=uniform_color,
            linewidth=float(linewidth),
            alpha=float(alpha),
            label=label,
        )

    return ax
