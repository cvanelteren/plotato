"""Seismology focal-mechanism beachballs and stratigraphic column re-exports.

Provides publication-grade vector geophysical recipes built on native Plotato
primitives (SVG, PDF, PNG, TIFF, WGPU with zero rasterization blur):

- `moment_tensor_from_sdr`: Exact Aki & Richards (2002) conversion from
  `(strike, dip, rake)` double-couple angles to the 6-component Harvard/GCMT
  moment tensor `[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]`.
- `beachball` / `beachballs`: Lower-hemisphere equal-area (Schmidt) and
  stereographic (Wulff) seismic focal-mechanism beachballs supporting both
  `(strike, dip, rake)` double-couples and full 6-component moment tensors on
  regular 2D `Axes` and geographic `GeoAxes`.
- `stratigraphic_column` & `LITHOLOGY_STYLES`: Geological lithology column log
  re-exported from `._geo_strat`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._geo_strat import LITHOLOGY_STYLES, stratigraphic_column

# Marching squares directed segment table (4-bit case: bl=1, br=2, tr=4, tl=8),
# keeping `field >= 0` on the LEFT of every segment (0=bot, 1=right, 2=top, 3=left)
# so compressional loops are CCW (signed_area > 0) and inner holes are CW (< 0).
_MS_TABLE: dict[int, tuple[tuple[int, int], ...]] = {
    0: (),
    1: ((0, 3),),
    2: ((1, 0),),
    3: ((1, 3),),
    4: ((2, 1),),
    5: ((2, 3), (0, 1)),
    6: ((2, 0),),
    7: ((2, 3),),
    8: ((3, 2),),
    9: ((0, 2),),
    10: ((3, 0), (1, 2)),
    11: ((1, 2),),
    12: ((3, 1),),
    13: ((0, 1),),
    14: ((3, 0),),
    15: (),
}


def moment_tensor_from_sdr(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
) -> tuple[float, float, float, float, float, float]:
    """Convert `(strike, dip, rake)` angles in degrees to a Harvard/GCMT moment tensor.

    Uses the Aki & Richards (2002) Box 4.4 / Eq. 4.91 convention in spherical
    Up-South-East `(r, theta, phi)` coordinates, producing a unit-norm symmetric
    double-couple moment tensor ``(Mrr, Mtt, Mpp, Mrt, Mrp, Mtp)``.

    Parameters
    ----------
    strike_deg : float
        Fault strike angle in degrees clockwise from North (`0` to `360`).
    dip_deg : float
        Fault dip angle in degrees downward from horizontal (`0` to `90`).
    rake_deg : float
        Slip rake angle in degrees (`-180` to `180`; `0` = left-lateral
        strike-slip, `+90` = reverse/thrust, `-90` = normal).

    Returns
    -------
    tuple[float, float, float, float, float, float]
        Symmetric moment tensor components ``(Mrr, Mtt, Mpp, Mrt, Mrp, Mtp)``.

    Examples
    --------
    >>> import plotato as plt
    >>> m_thrust = plt.moment_tensor_from_sdr(0.0, 45.0, 90.0)
    >>> m_strike = plt.moment_tensor_from_sdr(15.0, 88.0, 5.0)
    >>> fig, ax = plt.subplots()
    >>> ax.beachball(m_thrust, xy=(0.0, 0.0), radius=0.9, facecolor="#DC2626")
    >>> ax.beachball(m_strike, xy=(2.4, 0.0), radius=0.9, facecolor="#1D4ED8")
    >>> ax.format(xlim=(-1.4, 3.8), ylim=(-1.4, 1.4), aspect=1.0)
    """
    phi = math.radians(float(strike_deg))
    delta = math.radians(float(dip_deg))
    lam = math.radians(float(rake_deg))

    sin_d, cos_d = math.sin(delta), math.cos(delta)
    sin_2d, cos_2d = math.sin(2.0 * delta), math.cos(2.0 * delta)
    sin_l, cos_l = math.sin(lam), math.cos(lam)
    sin_p, cos_p = math.sin(phi), math.cos(phi)
    sin_2p, cos_2p = math.sin(2.0 * phi), math.cos(2.0 * phi)

    return (
        sin_2d * sin_l,
        -(sin_d * cos_l * sin_2p + sin_2d * sin_l * sin_p * sin_p),
        sin_d * cos_l * sin_2p - sin_2d * sin_l * cos_p * cos_p,
        -(cos_d * cos_l * cos_p + cos_2d * sin_l * sin_p),
        cos_d * cos_l * sin_p - cos_2d * sin_l * cos_p,
        -(sin_d * cos_l * cos_2p + 0.5 * sin_2d * sin_l * sin_2p),
    )


def _coerce_moment_tensor(focal_mechanism: object) -> np.ndarray:
    arr = np.asarray(focal_mechanism, dtype=np.float64)
    if arr.shape == (3, 3):
        return 0.5 * (arr + arr.T)
    flat = arr.ravel()
    if flat.size == 3:
        m_rr, m_tt, m_pp, m_rt, m_rp, m_tp = moment_tensor_from_sdr(
            float(flat[0]), float(flat[1]), float(flat[2])
        )
    elif flat.size == 6:
        m_rr, m_tt, m_pp, m_rt, m_rp, m_tp = (float(v) for v in flat)
    else:
        raise ValueError(
            "focal_mechanism must be a 3-tuple (strike, dip, rake), a 6-element "
            "[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp] moment tensor, or a 3x3 symmetric matrix; "
            f"got shape {arr.shape}"
        )
    return np.array(
        [[m_rr, m_rt, m_rp], [m_rt, m_tt, m_tp], [m_rp, m_tp, m_pp]],
        dtype=np.float64,
    )


def _eval_beachball_polarity(
    mt: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    projection: str,
) -> np.ndarray:
    rp_clip = np.minimum(np.hypot(u, v), 1.0)
    proj_key = str(projection).strip().lower()
    if proj_key in ("schmidt", "equal_area", "equal-area", "lambert"):
        iota = 2.0 * np.arcsin(np.clip(rp_clip / math.sqrt(2.0), 0.0, 1.0))
    elif proj_key in ("wulff", "stereographic", "equal_angle", "equal-angle"):
        iota = 2.0 * np.arctan(rp_clip)
    else:
        raise ValueError(
            f"beachball projection must be 'schmidt' or 'wulff', got {projection!r}"
        )

    az = np.arctan2(u, v)
    sin_i = np.sin(iota)
    gr, gt, gp = -np.cos(iota), -sin_i * np.cos(az), sin_i * np.sin(az)
    return (
        mt[0, 0] * gr * gr
        + mt[1, 1] * gt * gt
        + mt[2, 2] * gp * gp
        + 2.0 * mt[0, 1] * gr * gt
        + 2.0 * mt[0, 2] * gr * gp
        + 2.0 * mt[1, 2] * gt * gp
    )


def _marching_squares_loops(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    field: np.ndarray,
) -> list[tuple[float, np.ndarray]]:
    ny, nx = field.shape

    def _edge_key(i: int, j: int, edge: int) -> tuple[int, int, int]:
        if edge == 0:
            return (0, i, j)
        if edge == 1:
            return (1, i, j + 1)
        if edge == 2:
            return (0, i + 1, j)
        return (1, i, j)

    def _interp_pt(i: int, j: int, edge: int) -> tuple[float, float]:
        if edge == 0:
            a, b = float(field[i, j]), float(field[i, j + 1])
            t = a / (a - b) if abs(a - b) > 1e-15 else 0.5
            return (
                float(grid_x[j] + t * (grid_x[j + 1] - grid_x[j])),
                float(grid_y[i]),
            )
        if edge == 1:
            a, b = float(field[i, j + 1]), float(field[i + 1, j + 1])
            t = a / (a - b) if abs(a - b) > 1e-15 else 0.5
            return (
                float(grid_x[j + 1]),
                float(grid_y[i] + t * (grid_y[i + 1] - grid_y[i])),
            )
        if edge == 2:
            a, b = float(field[i + 1, j]), float(field[i + 1, j + 1])
            t = a / (a - b) if abs(a - b) > 1e-15 else 0.5
            return (
                float(grid_x[j] + t * (grid_x[j + 1] - grid_x[j])),
                float(grid_y[i + 1]),
            )
        a, b = float(field[i, j]), float(field[i + 1, j])
        t = a / (a - b) if abs(a - b) > 1e-15 else 0.5
        return (float(grid_x[j]), float(grid_y[i] + t * (grid_y[i + 1] - grid_y[i])))

    next_map: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    pt_map: dict[tuple[int, int, int], tuple[float, float]] = {}

    for i in range(ny - 1):
        for j in range(nx - 1):
            v0, v1, v2, v3 = (
                float(field[i, j]),
                float(field[i, j + 1]),
                float(field[i + 1, j + 1]),
                float(field[i + 1, j]),
            )
            case = (
                (1 if v0 >= 0.0 else 0)
                | (2 if v1 >= 0.0 else 0)
                | (4 if v2 >= 0.0 else 0)
                | (8 if v3 >= 0.0 else 0)
            )
            if case in (0, 15):
                continue
            segs = _MS_TABLE[case]
            if case in (5, 10) and 0.25 * (v0 + v1 + v2 + v3) < 0.0:
                segs = ((0, 3), (2, 1)) if case == 5 else ((1, 0), (3, 2))
            for e_start, e_end in segs:
                ks, ke = _edge_key(i, j, e_start), _edge_key(i, j, e_end)
                if ks not in pt_map:
                    pt_map[ks] = _interp_pt(i, j, e_start)
                if ke not in pt_map:
                    pt_map[ke] = _interp_pt(i, j, e_end)
                next_map.setdefault(ks, []).append(ke)

    loops: list[tuple[float, np.ndarray]] = []
    while next_map:
        start_k = cur_k = next(iter(next_map))
        poly_pts: list[tuple[float, float]] = []
        for _ in range(nx * ny * 4):
            if cur_k not in next_map:
                break
            poly_pts.append(pt_map[cur_k])
            targets = next_map[cur_k]
            nxt_k = targets.pop()
            if not targets:
                del next_map[cur_k]
            cur_k = nxt_k
            if cur_k == start_k:
                break
        if len(poly_pts) >= 3:
            pts = np.asarray(poly_pts, dtype=np.float64)
            radii = np.hypot(pts[:, 0], pts[:, 1])
            over = radii > 1.0
            if np.any(over):
                pts[over, 0] /= radii[over]
                pts[over, 1] /= radii[over]
            x_p, y_p = pts[:, 0], pts[:, 1]
            signed_area = 0.5 * float(
                np.sum(x_p * np.roll(y_p, -1) - np.roll(x_p, -1) * y_p)
            )
            if abs(signed_area) > 1e-6:
                loops.append((signed_area, pts))

    loops.sort(key=lambda item: abs(item[0]), reverse=True)
    return loops


def _extract_beachball_polygons(
    mt: np.ndarray,
    *,
    projection: str,
    resolution: int,
) -> list[tuple[bool, np.ndarray]]:
    coords = np.linspace(-1.04, 1.04, max(32, int(resolution)))
    uu, vv = np.meshgrid(coords, coords)
    polarity = _eval_beachball_polarity(mt, uu, vv, projection)
    scale = float(np.max(np.abs(polarity)))
    if scale <= 1e-15:
        return []
    combined = np.minimum(polarity / scale, 1.0 - (uu * uu + vv * vv))
    return [
        (area > 0.0, pts)
        for area, pts in _marching_squares_loops(coords, coords, combined)
    ]


def _resolve_beachball_radii(
    ax: Axes | _AxesMixinHost,
    xy: tuple[float, float],
    *,
    radius: float,
    width_pt: float | None,
    aspect_corr: float | None,
) -> tuple[float, float]:
    eff_ry = float(radius)
    if width_pt is not None:
        try:
            layout = axes_bridge(ax).layout()
            ax_entry = next(
                (it for it in layout.get("axes", []) if it.get("id") == ax._id), None
            )
            if ax_entry is not None:
                y_bounds = ax_entry.get("y_bounds")
                rect = ax_entry.get("plot_rect") or ax_entry.get("rect")
                if y_bounds and rect and float(rect[3]) > 1e-6:
                    eff_ry = (
                        0.5
                        * float(width_pt)
                        * (
                            abs(float(y_bounds[1]) - float(y_bounds[0]))
                            / float(rect[3])
                        )
                    )
        except (KeyError, TypeError, ValueError, RuntimeError):
            eff_ry = float(radius)

    if aspect_corr is not None:
        rx = eff_ry * float(aspect_corr)
    elif bool(ax._is_geo_projection()):
        rx = eff_ry / max(math.cos(math.radians(float(xy[1]))), 0.15)
    else:
        rx = eff_ry
    return rx, eff_ry


def beachball(
    ax: Axes,
    focal_mechanism: Sequence[float] | np.ndarray,
    *,
    xy: tuple[float, float] = (0.0, 0.0),
    radius: float = 1.0,
    width_pt: float | None = None,
    projection: str = "schmidt",
    facecolor: str = "#1F2937",
    bgcolor: str = "#FFFFFF",
    edgecolor: str = "#111111",
    linewidth: float = 1.0,
    alpha: float = 1.0,
    resolution: int = 72,
    aspect_corr: float | None = None,
    zorder: float | None = None,
    label: str | None = None,
) -> dict[str, object]:
    """Render a lower-hemisphere seismic focal-mechanism beachball on `ax`.

    Supports both double-couple `(strike_deg, dip_deg, rake_deg)` focal
    mechanisms and full 6-component symmetric Harvard/GCMT moment tensors
    `[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]` (including non-double-couple CLVD and
    isotropic components). Works cleanly on both regular 2D `Axes` and geographic
    `GeoAxes` (with automatic `cos(lat)` scaling at earthquake epicenters).

    Parameters
    ----------
    ax : Axes
        Target Plotato Cartesian `Axes` or geographic `GeoAxes` receiving the beachball patches.
    focal_mechanism : sequence of 3 or 6 floats, or (3, 3) ndarray
        Either `(strike_deg, dip_deg, rake_deg)` double-couple angles in degrees
        or a 6-component symmetric moment tensor `[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]`
        in Up-South-East (Harvard/GCMT) coordinates, or a `3x3` symmetric matrix.
    xy : tuple[float, float], default (0.0, 0.0)
        Center coordinates `(x, y)` or `(lon, lat)` in axes data units.
    radius : float, default 1.0
        Beachball radius in vertical data units (degrees latitude on `GeoAxes`).
    width_pt : float, optional
        Optional target diameter in typographic points (overrides `radius` when
        axes bounds are solved).
    projection : {"schmidt", "wulff"}, default "schmidt"
        Lower-hemisphere projection: `"schmidt"` (equal-area) or `"wulff"` (stereographic).
    facecolor : str, default "#1F2937"
        Fill color for compressional (`P > 0`) quadrants.
    bgcolor : str, default "#FFFFFF"
        Fill color for dilatational (`P < 0`) quadrants.
    edgecolor : str, default "#111111"
        Outer beachball rim stroke color.
    linewidth : float, default 1.0
        Outer rim stroke width in points.
    alpha : float, default 1.0
        Opacity in `[0, 1]` for all beachball polygons and outline.
    resolution : int, default 72
        Contour grid resolution for nodal-surface extraction and circle outline.
    aspect_corr : float, optional
        Explicit horizontal-to-vertical radius ratio `rx / ry`.
    zorder : int or float, optional
        Base drawing order layer for the beachball.
    label : str, optional
        Optional legend label represented by a marker swatch.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys `"ax"`, `"moment_tensor"`, `"xy"`, `"radius"`,
        `"n_patches"`, and `"compressional_fraction"`.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> ax.beachball((0.0, 90.0, 0.0), xy=(0.0, 0.0), radius=0.9, facecolor="#1D4ED8")
    >>> ax.beachball([1.0, -0.4, -0.6, 0.2, -0.3, 0.5], xy=(2.4, 0.0), radius=0.9, facecolor="#DC2626")
    >>> ax.format(xlim=(-1.4, 3.8), ylim=(-1.4, 1.4), aspect=1.0, xlabel="Easting ($x$, km)", ylabel="Northing ($y$, km)")
    """
    mt = _coerce_moment_tensor(focal_mechanism)
    cx, cy = float(xy[0]), float(xy[1])
    rx, ry = _resolve_beachball_radii(
        ax, (cx, cy), radius=radius, width_pt=width_pt, aspect_corr=aspect_corr
    )

    theta = np.linspace(0.0, 2.0 * math.pi, max(48, int(resolution)), endpoint=False)
    rim_pts = np.column_stack([cx + rx * np.cos(theta), cy + ry * np.sin(theta)])
    base_z = round(float(zorder)) if zorder is not None else None
    ax.add_polygon(
        rim_pts,
        facecolor=bgcolor,
        edgecolor="none",
        edgewidth=0.0,
        alpha=float(alpha),
        zorder=base_z,
    )

    patches = _extract_beachball_polygons(
        mt, projection=projection, resolution=resolution
    )
    comp_area = 0.0
    for is_comp, unit_pts in patches:
        scaled = np.column_stack([cx + rx * unit_pts[:, 0], cy + ry * unit_pts[:, 1]])
        x_p, y_p = unit_pts[:, 0], unit_pts[:, 1]
        comp_area += 0.5 * float(
            np.sum(x_p * np.roll(y_p, -1) - np.roll(x_p, -1) * y_p)
        )
        ax.add_polygon(
            scaled,
            facecolor=facecolor if is_comp else bgcolor,
            edgecolor="none",
            edgewidth=0.0,
            alpha=float(alpha),
            zorder=base_z,
        )

    rim_closed = np.vstack([rim_pts, rim_pts[0:1]])
    ax.plot(
        rim_closed[:, 0],
        rim_closed[:, 1],
        color=edgecolor,
        linewidth=float(linewidth),
        alpha=float(alpha),
        zorder=base_z,
    )
    if label is not None:
        ax.scatter([cx], [cy], s=0.0, color=facecolor, label=str(label), zorder=base_z)

    return {
        "ax": ax,
        "moment_tensor": mt,
        "xy": (cx, cy),
        "radius": (rx, ry),
        "n_patches": len(patches),
        "compressional_fraction": float(np.clip(comp_area / math.pi, 0.0, 1.0)),
    }


def beachballs(
    ax: Axes,
    focal_mechanisms: Sequence[Sequence[float] | np.ndarray],
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    *,
    radii: float | Sequence[float] = 1.0,
    facecolors: str | Sequence[str] = "#1F2937",
    **kwargs: Any,
) -> list[dict[str, object]]:
    """Render multiple seismic focal-mechanism beachballs at `(xs, ys)` locations.

    Convenience vectorized wrapper around `beachball(...)` for plotting earthquake
    catalogs on 2D cross-sections or geographic `GeoAxes` maps with per-event
    magnitude-scaled radii and depth-colored quadrants.

    Parameters
    ----------
    ax : Axes
        Target Plotato Cartesian `Axes` or geographic `GeoAxes` receiving the earthquake catalog beachballs.
    focal_mechanisms : sequence of focal mechanisms
        Sequence of `N` focal mechanisms, each a 3-tuple `(strike, dip, rake)` or
        6-element moment tensor `[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]`.
    xs, ys : 1D array-like
        Horizontal and vertical (or longitude and latitude) center coordinates.
    radii : float or sequence of float, default 1.0
        Uniform radius or per-event radii of length `N`.
    facecolors : str or sequence of str, default "#1F2937"
        Uniform compressional quadrant color or per-event colors of length `N`.
    **kwargs : Any
        Additional keyword arguments forwarded to each `beachball(...)` call.

    Returns
    -------
    list[dict[str, Any]]
        List of result dictionaries returned by each `beachball(...)` call.

    Examples
    --------
    >>> import plotato as plt
    >>> fms = [(10.0, 85.0, 5.0), (140.0, 40.0, 90.0), (210.0, 55.0, -80.0)]
    >>> lons, lats = [138.0, 141.5, 143.0], [35.5, 37.8, 39.2]
    >>> fig, ax = plt.subplots(proj="merc")
    >>> ax.format(lonlim=(132, 148), latlim=(32, 43), coast=True)
    >>> res = ax.beachballs(fms, lons, lats, radii=[0.7, 1.0, 0.85], facecolors=["#1D4ED8", "#DC2626", "#059669"])
    """
    x_arr = np.asarray(xs, dtype=np.float64).ravel()
    y_arr = np.asarray(ys, dtype=np.float64).ravel()
    n = len(focal_mechanisms)
    if x_arr.size != n or y_arr.size != n:
        raise ValueError(
            f"beachballs() length mismatch: {n} mechanisms, {x_arr.size} xs, {y_arr.size} ys"
        )
    rad_list = (
        [float(radii)] * n
        if isinstance(radii, (int, float, np.number))
        else [float(r) for r in radii]
    )
    col_list = (
        [str(facecolors)] * n
        if isinstance(facecolors, str)
        else [str(c) for c in facecolors]
    )
    if len(rad_list) != n or len(col_list) != n:
        raise ValueError(
            "radii and facecolors sequences must match length of focal_mechanisms"
        )
    return [
        beachball(ax, fm, xy=(float(xv), float(yv)), radius=rv, facecolor=cv, **kwargs)
        for fm, xv, yv, rv, cv in zip(
            focal_mechanisms, x_arr, y_arr, rad_list, col_list
        )
    ]


__all__ = [
    "LITHOLOGY_STYLES",
    "beachball",
    "beachballs",
    "moment_tensor_from_sdr",
    "stratigraphic_column",
]
