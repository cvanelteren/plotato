"""3D contour and voxel plotting helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._plot3d_surface import (
    _BOX_FACES,
    _is_single_color,
    _record_or_make_mappable,
    _shade_rgba,
)
from .axes import Mappable
from .colors import Cycle, parse_color_rgba, rgba_to_hex
from .rc import rc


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
    ax: Axes,
    X: ArrayLike,
    Y: ArrayLike,
    Z: ArrayLike,
    *,
    levels: int | Sequence[float] = 10,
    cmap: ColormapLike | None = None,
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
    ax: Axes,
    filled: object,
    *,
    facecolors: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
    alpha: float = 0.9,
    cmap: ColormapLike | None = None,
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
