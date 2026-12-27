"""3D specialized plot helpers for Plotato (`bar3d`, `quiver3d`, `contour3d`, `voxels`).

Each function takes `ax` as its first argument and renders through Plotato's
native 3D primitives (`ax.plot_trisurf`, `ax.plot3d`) with zero Matplotlib dependency.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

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


def _is_single_color(color: Any) -> bool:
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
    ax: Any,
    values: Any,
    cmap: Any,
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
    ax: Any,
    x: Any,
    y: Any,
    z: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    *,
    color: Any = None,
    shade: bool = True,
    alpha: float = 1.0,
    cmap: Any = None,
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
            seq = list(color)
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
    ax: Any,
    X: Any,
    Y: Any,
    Z: Any,
    U: Any,
    V: Any,
    W: Any,
    *,
    length: float = 1.0,
    normalize: bool = False,
    arrow_length_ratio: float = 0.3,
    color: Any = None,
    linewidth: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
) -> Any:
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
        seq = list(color)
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


def _marching_squares(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    level: float,
) -> list[np.ndarray]:
    """Extract stitched 2D contour polylines at `level` via marching squares."""
    ny, nx = Z.shape
    if ny < 2 or nx < 2:
        return []

    def _edge_key(r: int, c: int, edge_id: int) -> tuple[str, int, int]:
        if edge_id == 0:
            return ("h", r, c)
        if edge_id == 1:
            return ("v", r, c + 1)
        if edge_id == 2:
            return ("h", r + 1, c)
        return ("v", r, c)

    def _edge_pt(r: int, c: int, edge_id: int) -> tuple[float, float]:
        if edge_id == 0:
            x0, y0, v0 = X[r, c], Y[r, c], Z[r, c]
            x1, y1, v1 = X[r, c + 1], Y[r, c + 1], Z[r, c + 1]
        elif edge_id == 1:
            x0, y0, v0 = X[r, c + 1], Y[r, c + 1], Z[r, c + 1]
            x1, y1, v1 = X[r + 1, c + 1], Y[r + 1, c + 1], Z[r + 1, c + 1]
        elif edge_id == 2:
            x0, y0, v0 = X[r + 1, c + 1], Y[r + 1, c + 1], Z[r + 1, c + 1]
            x1, y1, v1 = X[r + 1, c], Y[r + 1, c], Z[r + 1, c]
        else:
            x0, y0, v0 = X[r + 1, c], Y[r + 1, c], Z[r + 1, c]
            x1, y1, v1 = X[r, c], Y[r, c], Z[r, c]
        dv = v1 - v0
        t = 0.5 if abs(dv) <= 1e-15 else min(1.0, max(0.0, (level - v0) / dv))
        return (float(x0 + t * (x1 - x0)), float(y0 + t * (y1 - y0)))

    # Standard 4-bit marching squares table (cases 5 and 10 disambiguated below).
    _CASE_TABLE: dict[int, list[tuple[int, int]]] = {
        1: [(3, 0)],
        2: [(0, 1)],
        3: [(3, 1)],
        4: [(1, 2)],
        6: [(0, 2)],
        7: [(3, 2)],
        8: [(2, 3)],
        9: [(0, 2)],
        11: [(1, 2)],
        12: [(1, 3)],
        13: [(0, 1)],
        14: [(3, 0)],
    }

    edge_pts: dict[tuple[str, int, int], tuple[float, float]] = {}
    segments: list[tuple[tuple[str, int, int], tuple[str, int, int]]] = []

    for r in range(ny - 1):
        for c in range(nx - 1):
            v0 = Z[r, c]
            v1 = Z[r, c + 1]
            v2 = Z[r + 1, c + 1]
            v3 = Z[r + 1, c]
            if not (
                math.isfinite(v0)
                and math.isfinite(v1)
                and math.isfinite(v2)
                and math.isfinite(v3)
            ):
                continue
            b0 = 1 if v0 >= level else 0
            b1 = 2 if v1 >= level else 0
            b2 = 4 if v2 >= level else 0
            b3 = 8 if v3 >= level else 0
            case = b0 | b1 | b2 | b3
            if case == 0 or case == 15:
                continue

            if case == 5:
                vc = 0.25 * (v0 + v1 + v2 + v3)
                pairs = [(3, 2), (0, 1)] if vc >= level else [(3, 0), (1, 2)]
            elif case == 10:
                vc = 0.25 * (v0 + v1 + v2 + v3)
                pairs = [(0, 3), (1, 2)] if vc >= level else [(0, 1), (2, 3)]
            else:
                pairs = _CASE_TABLE[case]

            for e_a, e_b in pairs:
                ka = _edge_key(r, c, e_a)
                kb = _edge_key(r, c, e_b)
                if ka not in edge_pts:
                    edge_pts[ka] = _edge_pt(r, c, e_a)
                if kb not in edge_pts:
                    edge_pts[kb] = _edge_pt(r, c, e_b)
                segments.append((ka, kb))

    if not segments:
        return []

    adj: dict[tuple[str, int, int], list[int]] = {}
    for seg_idx, (ka, kb) in enumerate(segments):
        adj.setdefault(ka, []).append(seg_idx)
        adj.setdefault(kb, []).append(seg_idx)

    used = [False] * len(segments)
    polylines: list[np.ndarray] = []

    def _walk(start_seg: int) -> list[tuple[str, int, int]]:
        used[start_seg] = True
        ka, kb = segments[start_seg]
        chain = [ka, kb]
        # Extend forward from kb
        cur = kb
        while True:
            nxt_seg = next((si for si in adj.get(cur, ()) if not used[si]), None)
            if nxt_seg is None:
                break
            used[nxt_seg] = True
            sa, sb = segments[nxt_seg]
            cur = sb if sa == cur else sa
            chain.append(cur)
        # Extend backward from ka
        cur = ka
        prefix: list[tuple[str, int, int]] = []
        while True:
            nxt_seg = next((si for si in adj.get(cur, ()) if not used[si]), None)
            if nxt_seg is None:
                break
            used[nxt_seg] = True
            sa, sb = segments[nxt_seg]
            cur = sb if sa == cur else sa
            prefix.append(cur)
        if prefix:
            prefix.reverse()
            chain = prefix + chain
        return chain

    # Walk open chains first (degree == 1), then closed loops.
    for key, seg_list in adj.items():
        if len(seg_list) == 1:
            si = seg_list[0]
            if not used[si]:
                chain = _walk(si)
                polylines.append(
                    np.asarray([edge_pts[k] for k in chain], dtype=np.float64)
                )

    for si in range(len(segments)):
        if not used[si]:
            chain = _walk(si)
            polylines.append(np.asarray([edge_pts[k] for k in chain], dtype=np.float64))

    return polylines


def contour3d(
    ax: Any,
    X: Any,
    Y: Any,
    Z: Any,
    *,
    levels: int | Sequence[float] = 10,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    linewidth: float = 1.2,
    alpha: float = 1.0,
    zdir: str = "z",
    offset: float | None = None,
) -> Mappable:
    """Compute 2D marching-squares contour polylines and render them in 3D via ``ax.plot3d``.

    Extracts stitched iso-contour curves from a 2D scalar surface ``Z(X, Y)``
    and places each contour level either at its own elevation or projected onto
    a constant plane perpendicular to ``zdir`` at ``offset``.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (automatically promoted to 3D
        mode if not already configured with ``projection='3d'``).
    X : array-like
        1D x-axis coordinates of length ``nx`` or 2D meshgrid array matching
        ``Z`` shape ``(ny, nx)``.
    Y : array-like
        1D y-axis coordinates of length ``ny`` or 2D meshgrid array matching
        ``Z`` shape ``(ny, nx)``.
    Z : array-like
        2D scalar height/field array of shape ``(ny, nx)`` with ``ny >= 2`` and
        ``nx >= 2``. Non-finite cells are skipped gracefully.
    levels : int or sequence of float, default 10
        Number of evenly spaced interior contour levels (when an ``int``) or
        explicit sorted/unsorted sequence of scalar contour values.
    cmap : str, Colormap, or None, optional
        Colormap name or :class:`Colormap` used to color each contour level by
        its scalar value. Defaults to ``rc['cmap']``.
    vmin : float or None, optional
        Lower normalization bound for colormapping contour levels.
    vmax : float or None, optional
        Upper normalization bound for colormapping contour levels.
    linewidth : float, default 1.2
        Contour polyline stroke width in points.
    alpha : float, default 1.0
        Contour stroke opacity in ``[0, 1]``.
    zdir : {'x', 'y', 'z'}, default 'z'
        Axis perpendicular to the contour planes: ``'z'`` places contours in
        horizontal xy-planes; ``'x'`` or ``'y'`` projects them onto side walls.
    offset : float or None, optional
        Constant coordinate along ``zdir`` onto which all contour levels are
        projected (useful for floor/wall shadow contours below a 3D surface).
        When ``None``, each level is drawn at its own value along ``zdir``.

    Returns
    -------
    Mappable
        :class:`Mappable` encoding the contour colormap, normalization bounds,
        and extracted level list for ``ax.colorbar()``.

    Raises
    ------
    ValueError
        If ``Z`` is not a 2D array of shape ``>= (2, 2)``, if ``X``/``Y``
        shapes do not match ``Z``, or if ``zdir`` is not ``'x'``, ``'y'``, or
        ``'z'``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.plot3d import contour3d
    >>> xs = np.linspace(-3.0, 3.0, 50)
    >>> ys = np.linspace(-3.0, 3.0, 50)
    >>> X, Y = np.meshgrid(xs, ys)
    >>> R = np.sqrt(X**2 + Y**2)
    >>> Z = np.cos(1.6 * R) * np.exp(-0.22 * R**2)
    >>> fig, ax = plt.subplots(refwidth=4.2, projection="3d")
    >>> m = contour3d(ax, X, Y, Z, levels=12, cmap="plasma", linewidth=1.3)
    >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)", zlabel="Potential ($V$)")
    >>> fig.save("plot3d_contour3d.svg")
    """
    ax._is_3d = True
    z_arr = np.asarray(Z, dtype=np.float64)
    if z_arr.ndim != 2 or z_arr.shape[0] < 2 or z_arr.shape[1] < 2:
        raise ValueError(
            f"contour3d() requires a 2D Z array (>= 2x2), got shape {z_arr.shape}"
        )
    ny, nx = z_arr.shape

    x_raw = np.asarray(X, dtype=np.float64)
    y_raw = np.asarray(Y, dtype=np.float64)
    if x_raw.ndim == 1 and y_raw.ndim == 1:
        if x_raw.size != nx or y_raw.size != ny:
            raise ValueError(
                f"contour3d() 1D X ({x_raw.size}), Y ({y_raw.size}) do not match Z shape {z_arr.shape}"
            )
        x_arr, y_arr = np.meshgrid(x_raw, y_raw)
    else:
        x_arr, y_arr = np.broadcast_arrays(x_raw, y_raw)
        if x_arr.shape != z_arr.shape or y_arr.shape != z_arr.shape:
            raise ValueError(
                f"contour3d() X {x_arr.shape}, Y {y_arr.shape} must match Z {z_arr.shape}"
            )

    fin = z_arr[np.isfinite(z_arr)]
    dmin = float(np.min(fin)) if fin.size > 0 else 0.0
    dmax = float(np.max(fin)) if fin.size > 0 else 1.0
    eff_vmin = float(vmin) if vmin is not None else dmin
    eff_vmax = float(vmax) if vmax is not None else dmax

    if isinstance(levels, (int, np.integer)):
        n_lvl = max(1, int(levels))
        if eff_vmax > eff_vmin:
            level_vals = np.linspace(eff_vmin, eff_vmax, n_lvl + 2)[1:-1]
        else:
            level_vals = np.array([eff_vmin], dtype=np.float64)
    else:
        lvl_seq = np.asarray(levels, dtype=np.float64).ravel()
        level_vals = lvl_seq[np.isfinite(lvl_seq)]
        if level_vals.size > 0:
            if vmin is None:
                eff_vmin = min(eff_vmin, float(np.min(level_vals)))
            if vmax is None:
                eff_vmax = max(eff_vmax, float(np.max(level_vals)))

    zdir_norm = str(zdir).strip().lower()
    if zdir_norm not in ("x", "y", "z"):
        raise ValueError(f"zdir must be 'x', 'y', or 'z', got {zdir!r}")

    level_list = [float(v) for v in level_vals]
    mappable, cm = _record_or_make_mappable(
        ax, z_arr, cmap, eff_vmin, eff_vmax, levels=level_list
    )

    span = mappable.vmax - mappable.vmin
    nan = float("nan")

    for lvl in level_list:
        polys = _marching_squares(x_arr, y_arr, z_arr, lvl)
        if not polys:
            continue
        t = 0.5 if span <= 1e-12 else min(1.0, max(0.0, (lvl - mappable.vmin) / span))
        col_hex = cm.sample(t)
        plane_c = float(offset) if offset is not None else lvl

        cx_parts: list[float] = []
        cy_parts: list[float] = []
        for idx_p, poly in enumerate(polys):
            if idx_p > 0:
                cx_parts.append(nan)
                cy_parts.append(nan)
            cx_parts.extend(poly[:, 0].tolist())
            cy_parts.extend(poly[:, 1].tolist())

        cx = np.asarray(cx_parts, dtype=np.float64)
        cy = np.asarray(cy_parts, dtype=np.float64)
        cz = np.where(np.isfinite(cx), plane_c, nan)

        if zdir_norm == "z":
            px, py, pz = cx, cy, cz
        elif zdir_norm == "x":
            px, py, pz = cz, cx, cy
        else:
            px, py, pz = cx, cz, cy

        ax.plot3d(
            px,
            py,
            pz,
            color=col_hex,
            linewidth=float(linewidth),
            alpha=float(alpha),
        )

    return mappable


def voxels(
    ax: Any,
    filled: Any,
    *,
    facecolors: Any = None,
    color: Any = None,
    alpha: float = 0.9,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Mappable | Any:
    """Render exposed exterior faces of a 3D boolean voxel grid via ``ax.plot_trisurf``.

    Culls shared interior faces between adjacent occupied cells so only the
    visible outer surface is triangulated, with directional face shading and
    optional per-voxel colormapping.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance (automatically promoted to 3D
        mode if not already configured with ``projection='3d'``).
    filled : array-like of bool
        3D boolean occupancy grid of shape ``(nx, ny, nz)`` where ``True``
        indicates an occupied unit cube spanning ``[i, i+1] x [j, j+1] x [k, k+1]``.
    facecolors : str, tuple, or ndarray, optional
        Voxel coloring specification: a single CSS/hex/RGB/RGBA color, an
        ``(nx, ny, nz, 3)`` or ``(nx, ny, nz, 4)`` float RGB/RGBA array in
        ``[0, 1]``, an ``(nx, ny, nz)`` object/string array of color names, or
        an ``(nx, ny, nz)`` numeric scalar field mapped via ``cmap``.
    color : str, tuple of float, or None, optional
        Fallback uniform color when both ``facecolors`` and ``cmap`` are
        ``None``. Defaults to the first color of the active palette cycle.
    alpha : float, default 0.9
        Global face opacity multiplier in ``[0, 1]``.
    cmap : str, Colormap, or None, optional
        Colormap name or :class:`Colormap` applied to numeric 3D ``facecolors``
        (or to voxel z-index ``k`` when ``facecolors`` is ``None``).
    vmin : float or None, optional
        Lower normalization bound for colormapping.
    vmax : float or None, optional
        Upper normalization bound for colormapping.

    Returns
    -------
    Mappable or Axes
        A :class:`Mappable` when colormapping is used, otherwise the target
        :class:`Axes` instance.

    Raises
    ------
    ValueError
        If ``filled`` is not a 3D array or if ``facecolors`` has an
        incompatible shape.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.plot3d import voxels
    >>> i, j, k = np.indices((7, 7, 7))
    >>> sphere = ((i - 3) ** 2 + (j - 3) ** 2 + (k - 3) ** 2) <= 9
    >>> cutaway = sphere & ~((i >= 4) & (j >= 4) & (k >= 4))
    >>> fig, ax = plt.subplots(refwidth=4.2, projection="3d")
    >>> m = voxels(ax, cutaway, cmap="viridis", alpha=0.92)
    >>> ax.format(xlabel="Lattice ($i$)", ylabel="Lattice ($j$)", zlabel="Layer ($k$)")
    >>> fig.save("plot3d_voxels.svg")
    """
    ax._is_3d = True
    filled_arr = np.asarray(filled, dtype=bool)
    if filled_arr.ndim != 3:
        raise ValueError(
            f"voxels() requires a 3D boolean array, got {filled_arr.ndim}D"
        )
    nx, ny, nz = filled_arr.shape
    if not np.any(filled_arr):
        return ax

    mappable: Mappable | None = None
    voxel_rgba = np.zeros((nx, ny, nz, 4), dtype=np.float64)

    if facecolors is not None:
        if _is_single_color(facecolors):
            voxel_rgba[:, :, :] = parse_color_rgba(facecolors)
        else:
            fc_arr = np.asarray(facecolors, dtype=object)
            if (
                fc_arr.ndim == 4
                and fc_arr.shape[:3] == (nx, ny, nz)
                and fc_arr.shape[3] in (3, 4)
            ):
                num = np.asarray(facecolors, dtype=np.float64)
                voxel_rgba[:, :, :, :3] = np.clip(num[:, :, :, :3], 0.0, 1.0)
                voxel_rgba[:, :, :, 3] = (
                    np.clip(num[:, :, :, 3], 0.0, 1.0) if fc_arr.shape[3] == 4 else 1.0
                )
            elif fc_arr.ndim == 3 and fc_arr.shape == (nx, ny, nz):
                if np.issubdtype(np.asarray(facecolors).dtype, np.number):
                    num = np.asarray(facecolors, dtype=np.float64)
                    mappable, cm = _record_or_make_mappable(
                        ax, num[filled_arr], cmap, vmin, vmax
                    )
                    span = mappable.vmax - mappable.vmin
                    for i, j, k in zip(*np.nonzero(filled_arr)):
                        t = (
                            0.5
                            if span <= 1e-12
                            else min(
                                1.0,
                                max(0.0, (float(num[i, j, k]) - mappable.vmin) / span),
                            )
                        )
                        voxel_rgba[i, j, k] = parse_color_rgba(cm.sample(t))
                else:
                    for i, j, k in zip(*np.nonzero(filled_arr)):
                        voxel_rgba[i, j, k] = parse_color_rgba(fc_arr[i, j, k])
            else:
                raise ValueError(
                    f"facecolors shape {fc_arr.shape} incompatible with filled shape {filled_arr.shape}"
                )
    elif cmap is not None:
        _, _, kk = np.meshgrid(
            np.arange(nx, dtype=np.float64),
            np.arange(ny, dtype=np.float64),
            np.arange(nz, dtype=np.float64),
            indexing="ij",
        )
        mappable, cm = _record_or_make_mappable(ax, kk[filled_arr], cmap, vmin, vmax)
        span = mappable.vmax - mappable.vmin
        for i, j, k in zip(*np.nonzero(filled_arr)):
            t = (
                0.5
                if span <= 1e-12
                else min(1.0, max(0.0, (float(k) - mappable.vmin) / span))
            )
            voxel_rgba[i, j, k] = parse_color_rgba(cm.sample(t))
    else:
        base_c = color if color is not None else Cycle(rc["cycle"]).color_at(0)
        voxel_rgba[:, :, :] = parse_color_rgba(base_c)

    # Cull shared interior faces between adjacent filled voxels.
    exposed_masks: list[
        tuple[np.ndarray, tuple[float, float, float], tuple[tuple[int, int, int], ...]]
    ] = []

    exp_nz = filled_arr.copy()
    exp_nz[:, :, 1:] &= ~filled_arr[:, :, :-1]
    exposed_masks.append((exp_nz, _BOX_FACES[0][0], _BOX_FACES[0][1]))

    exp_pz = filled_arr.copy()
    exp_pz[:, :, :-1] &= ~filled_arr[:, :, 1:]
    exposed_masks.append((exp_pz, _BOX_FACES[1][0], _BOX_FACES[1][1]))

    exp_ny = filled_arr.copy()
    exp_ny[:, 1:, :] &= ~filled_arr[:, :-1, :]
    exposed_masks.append((exp_ny, _BOX_FACES[2][0], _BOX_FACES[2][1]))

    exp_py = filled_arr.copy()
    exp_py[:, :-1, :] &= ~filled_arr[:, 1:, :]
    exposed_masks.append((exp_py, _BOX_FACES[3][0], _BOX_FACES[3][1]))

    exp_nx = filled_arr.copy()
    exp_nx[1:, :, :] &= ~filled_arr[:-1, :, :]
    exposed_masks.append((exp_nx, _BOX_FACES[4][0], _BOX_FACES[4][1]))

    exp_px = filled_arr.copy()
    exp_px[:-1, :, :] &= ~filled_arr[1:, :, :]
    exposed_masks.append((exp_px, _BOX_FACES[5][0], _BOX_FACES[5][1]))

    verts_out: list[list[float]] = []
    tris_out: list[list[int]] = []
    vcols_out: list[tuple[float, float, float, float]] = []
    rep_rgba: tuple[float, float, float, float] | None = None

    for mask, normal, corners in exposed_masks:
        iis, jjs, kks = np.nonzero(mask)
        for idx_f in range(iis.size):
            i, j, k = int(iis[idx_f]), int(jjs[idx_f]), int(kks[idx_f])
            c_raw = tuple(float(v) for v in voxel_rgba[i, j, k])
            rgba: tuple[float, float, float, float] = (
                c_raw[0],
                c_raw[1],
                c_raw[2],
                c_raw[3],
            )
            if rep_rgba is None:
                rep_rgba = rgba
            shaded = _shade_rgba(rgba, normal, shade=True)
            base = len(verts_out)
            for cx, cy, cz in corners:
                verts_out.append([float(i + cx), float(j + cy), float(k + cz)])
                vcols_out.append(shaded)
            tris_out.append([base, base + 1, base + 2])
            tris_out.append([base, base + 2, base + 3])

    if not verts_out:
        return mappable if mappable is not None else ax

    verts = np.asarray(verts_out, dtype=np.float64)
    tris = np.asarray(tris_out, dtype=np.int64)
    vcols = np.asarray(vcols_out, dtype=np.float64)
    rep_hex = rgba_to_hex(rep_rgba if rep_rgba is not None else (0.2, 0.4, 0.6, 1.0))

    ax.plot_trisurf(
        verts,
        tris,
        vertex_colors=vcols,
        face_color=rep_hex,
        alpha=float(alpha),
    )
    return mappable if mappable is not None else ax


__all__ = [
    "bar3d",
    "quiver3d",
    "contour3d",
    "voxels",
]
