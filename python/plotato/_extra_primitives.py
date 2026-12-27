"""Matplotlib-parity primitives, annotations, and signal/spectral plot helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._extra_bio_geo import _emit_curved_text_item, _find_axes_display_scale
from ._extra_helpers import (
    _find_axes_bounds_from_layout,
    _is_color_sequence,
    _pick_colors,
)
from ._extra_stats import hlines, vlines
from .axes import Mappable
from .colors import Cycle, contrasting_text_color
from .data import finite_runs as _finite_runs
from .data import is_sequence_of_sequences, to_numeric_or_categorical
from .rc import rc

# ---------------------------------------------------------------------------
# 3. Scientific Helpers: stairs, ecdf, triplot, bar_label
# ---------------------------------------------------------------------------


def stairs(
    ax: Any,
    values: Any,
    edges: Any = None,
    *,
    orientation: str = "vertical",
    baseline: Any = 0.0,
    fill: bool = False,
    color: str | None = None,
    linewidth: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot a staircase step function defined by `values` of length `N` and `edges` of length `N+1`."""
    is_horiz = str(orientation).strip().lower().startswith("h")
    vals = np.asarray(values, dtype=np.float64).ravel()
    n = int(vals.size)
    if n == 0:
        return ax

    if edges is None:
        edge_arr = np.arange(n + 1, dtype=np.float64)
    else:
        edge_arr = np.asarray(edges, dtype=np.float64).ravel()
        if edge_arr.size != n + 1:
            raise ValueError(
                f"stairs() edges length ({edge_arr.size}) must equal values length + 1 ({n + 1})"
            )

    col = (
        color if color is not None else kwargs.pop("c", Cycle(rc["cycle"]).color_at(0))
    )
    if "lw" in kwargs and linewidth is None:
        linewidth = kwargs.pop("lw")
    edgecolor = kwargs.pop("edgecolor", kwargs.pop("ec", None))
    edgewidth = kwargs.pop("edgewidth", None)
    hatch = kwargs.pop("hatch", None)

    if baseline is None:
        base_arr = np.full(n, 0.0, dtype=np.float64)
        has_baseline = False
    else:
        base_arr = np.broadcast_to(np.asarray(baseline, dtype=np.float64), (n,)).ravel()
        has_baseline = True

    valid = np.isfinite(vals) & np.isfinite(edge_arr[:-1]) & np.isfinite(edge_arr[1:])
    if has_baseline:
        valid = valid & np.isfinite(base_arr)

    labeled = False
    for s_idx, e_idx in _finite_runs(valid):
        v_run = vals[s_idx:e_idx]
        e_run = edge_arr[s_idx : e_idx + 1]
        b_run = base_arr[s_idx:e_idx]
        m = int(v_run.size)

        sx = np.repeat(e_run, 2)
        sy = np.empty(2 * m + 2, dtype=np.float64)
        sy[1:-1:2] = v_run
        sy[2:-1:2] = v_run

        if fill:
            sb = np.empty(2 * m + 2, dtype=np.float64)
            sb[0] = b_run[0]
            sb[1:-1:2] = b_run
            sb[2:-1:2] = b_run
            sb[-1] = b_run[-1]
            sy[0] = b_run[0]
            sy[-1] = b_run[-1]
            ec = edgecolor if edgecolor is not None else "none"
            ew = (
                float(edgewidth)
                if edgewidth is not None
                else (
                    float(linewidth)
                    if linewidth is not None
                    else (0.0 if ec == "none" else 0.8)
                )
            )
            poly = np.vstack(
                [
                    np.column_stack([sx, sy]),
                    np.column_stack([sx[::-1], sb[::-1]]),
                ]
            )
            ax.add_polygon(
                poly,
                facecolor=col,
                edgecolor=ec,
                edgewidth=ew,
                alpha=float(alpha),
                hatch=hatch,
            )
            if label is not None and not labeled:
                if ec != "none" and ew > 0.0:
                    ax.plot(
                        sx, sy, color=ec, linewidth=ew, alpha=float(alpha), label=label
                    )
                else:
                    ax.plot(
                        sx[:1], sy[:1], color=col, linewidth=0.0, alpha=0.0, label=label
                    )
                labeled = True
        else:
            if has_baseline:
                sy[0] = b_run[0]
                sy[-1] = b_run[-1]
                px, py = (sy, sx) if is_horiz else (sx, sy)
            else:
                px, py = (sy[1:-1], sx[1:-1]) if is_horiz else (sx[1:-1], sy[1:-1])
            ax.plot(
                px,
                py,
                color=col,
                linewidth=float(linewidth) if linewidth is not None else 1.4,
                alpha=float(alpha),
                label=label if not labeled else None,
                **kwargs,
            )
            labeled = True
    return ax


def ecdf(
    ax: Any,
    data: Any,
    *,
    complementary: bool = False,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot an empirical cumulative distribution function (or complementary CCDF)."""
    vals = np.asarray(data, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return ax

    vals.sort(kind="mergesort")
    n = float(vals.size)
    uniq, counts = np.unique(vals, return_counts=True)
    cum = np.cumsum(counts) / n
    if complementary:
        probs = 1.0 - cum
        start_y = 1.0
    else:
        probs = cum
        start_y = 0.0

    xs = np.repeat(uniq, 2)
    ys = np.empty(2 * uniq.size, dtype=np.float64)
    ys[0] = start_y
    if uniq.size > 1:
        ys[1:-1:2] = probs[:-1]
        ys[2::2] = probs[:-1]
    ys[-1] = probs[-1]

    col = (
        color if color is not None else kwargs.pop("c", Cycle(rc["cycle"]).color_at(0))
    )
    if "lw" in kwargs and linewidth is None:
        linewidth = kwargs.pop("lw")
    lw = float(linewidth) if linewidth is not None else 1.5
    ax.plot(xs, ys, color=col, linewidth=lw, label=label, **kwargs)
    return ax


def _circumcircle_contains(
    ax_: float,
    ay_: float,
    bx_: float,
    by_: float,
    cx_: float,
    cy_: float,
    px_: float,
    py_: float,
) -> bool:
    orient = (bx_ - ax_) * (cy_ - ay_) - (by_ - ay_) * (cx_ - ax_)
    dx_a, dy_a = ax_ - px_, ay_ - py_
    dx_b, dy_b = bx_ - px_, by_ - py_
    dx_c, dy_c = cx_ - px_, cy_ - py_
    det = (
        (dx_a * dx_a + dy_a * dy_a) * (dx_b * dy_c - dx_c * dy_b)
        - (dx_b * dx_b + dy_b * dy_b) * (dx_a * dy_c - dx_c * dy_a)
        + (dx_c * dx_c + dy_c * dy_c) * (dx_a * dy_b - dx_b * dy_a)
    )
    return det > 1e-14 if orient > 0.0 else det < -1e-14


def _delaunay_2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pure-Python/NumPy Bowyer-Watson 2D Delaunay triangulation for finite `(x, y)` points."""
    n = int(x.size)
    if n < 3:
        return np.empty((0, 3), dtype=np.int64)

    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    xspan = xmax - xmin
    yspan = ymax - ymin
    span = max(xspan, yspan)
    if span <= 1e-15:
        return np.empty((0, 3), dtype=np.int64)

    xn = (x - xmin) / span
    yn = (y - ymin) / span
    pts_x = xn.tolist() + [-10.0, 20.0, -10.0]
    pts_y = yn.tolist() + [-10.0, -10.0, 20.0]
    s0, s1, s2 = n, n + 1, n + 2
    tris: list[tuple[int, int, int]] = [(s0, s1, s2)]

    seen: set[tuple[float, float]] = set()
    for p_idx in range(n):
        px, py = pts_x[p_idx], pts_y[p_idx]
        key = (round(px, 12), round(py, 12))
        if key in seen:
            continue
        seen.add(key)

        bad: list[tuple[int, int, int]] = []
        keep: list[tuple[int, int, int]] = []
        for tri in tris:
            i0, i1, i2 = tri
            if _circumcircle_contains(
                pts_x[i0], pts_y[i0], pts_x[i1], pts_y[i1], pts_x[i2], pts_y[i2], px, py
            ):
                bad.append(tri)
            else:
                keep.append(tri)

        edge_counts: dict[tuple[int, int], tuple[int, int, int]] = {}
        for i0, i1, i2 in bad:
            for u, v in ((i0, i1), (i1, i2), (i2, i0)):
                ek = (u, v) if u < v else (v, u)
                if ek in edge_counts:
                    edge_counts[ek] = (edge_counts[ek][0] + 1, u, v)
                else:
                    edge_counts[ek] = (1, u, v)

        tris = keep
        for cnt, u, v in edge_counts.values():
            if cnt == 1:
                tris.append((u, v, p_idx))

    out: list[tuple[int, int, int]] = []
    for i0, i1, i2 in tris:
        if i0 < n and i1 < n and i2 < n:
            area2 = abs(
                (pts_x[i1] - pts_x[i0]) * (pts_y[i2] - pts_y[i0])
                - (pts_y[i1] - pts_y[i0]) * (pts_x[i2] - pts_x[i0])
            )
            if area2 > 1e-13:
                out.append((i0, i1, i2))
    return np.asarray(out, dtype=np.int64) if out else np.empty((0, 3), dtype=np.int64)


def triplot(
    ax: Any,
    x: Any,
    y: Any,
    triangles: Any = None,
    *,
    color: str | None = None,
    linewidth: float = 0.6,
    alpha: float = 0.8,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot an unstructured triangular mesh wireframe (`triangles` or auto-Delaunay)."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"triplot() x length ({x_arr.size}) != y length ({y_arr.size})"
        )

    if triangles is None:
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size < 3:
            return ax
        local_tris = _delaunay_2d(x_arr[valid_idx], y_arr[valid_idx])
        tri_arr = (
            valid_idx[local_tris]
            if local_tris.size > 0
            else np.empty((0, 3), dtype=np.int64)
        )
    else:
        tri_arr = np.asarray(triangles, dtype=np.int64)
        if tri_arr.ndim != 2 or tri_arr.shape[1] != 3:
            raise ValueError(
                f"triplot() triangles must have shape (M, 3), got {tri_arr.shape}"
            )

    if tri_arr.size == 0:
        return ax

    edges_set: set[tuple[int, int]] = set()
    for a, b, c in tri_arr:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            ek = (u, v) if u < v else (v, u)
            edges_set.add(ek)

    if not edges_set:
        return ax

    edge_pairs = np.asarray(sorted(edges_set), dtype=np.int64)
    m = edge_pairs.shape[0]
    ex = np.full(3 * m, np.nan, dtype=np.float64)
    ey = np.full(3 * m, np.nan, dtype=np.float64)
    ex[0::3] = x_arr[edge_pairs[:, 0]]
    ex[1::3] = x_arr[edge_pairs[:, 1]]
    ey[0::3] = y_arr[edge_pairs[:, 0]]
    ey[1::3] = y_arr[edge_pairs[:, 1]]

    col = (
        color if color is not None else kwargs.pop("c", Cycle(rc["cycle"]).color_at(0))
    )
    if "lw" in kwargs:
        linewidth = float(kwargs.pop("lw"))
    ax.plot(
        ex,
        ey,
        color=col,
        linewidth=float(linewidth),
        alpha=float(alpha),
        label=label,
        **kwargs,
    )
    return ax


def _format_bar_value(val: float, fmt: Any) -> str:
    clean = 0.0 if abs(val) < 1e-12 else float(val)
    if fmt is None:
        from .tickers import SimpleFormatter

        return SimpleFormatter(precision=2, zerotrim=True)(clean)
    if callable(fmt):
        return str(fmt(clean))
    if isinstance(fmt, str):
        if "{" in fmt:
            return fmt.format(clean)
        if "%" in fmt:
            return fmt % clean
        return format(clean, fmt)
    raise TypeError(f"fmt must be None, str, or callable, got {type(fmt).__name__}")


def bar_label(
    ax: Any,
    xs: Any,
    heights: Any,
    *,
    fmt: Any = None,
    padding: float | None = None,
    fontsize: float = 7.5,
    color: str | None = None,
    horizontal: bool = False,
) -> Any:
    """Place formatted value annotations just outside each vertical or horizontal bar."""
    pos_num, _, _ = to_numeric_or_categorical(xs)
    pos_arr = np.asarray(pos_num, dtype=np.float64).ravel()
    h_arr = np.asarray(heights, dtype=np.float64).ravel()
    if pos_arr.size != h_arr.size:
        raise ValueError(
            f"bar_label() xs length ({pos_arr.size}) != heights length ({h_arr.size})"
        )
    if pos_arr.size == 0:
        return ax

    finite_h = h_arr[np.isfinite(h_arr)]
    if finite_h.size == 0:
        return ax
    max_abs = float(np.max(np.abs(finite_h)))
    span = max(float(np.ptp(finite_h)), 0.5 * max_abs)
    if span <= 1e-12:
        span = max(1.0, max_abs)
    eff_pad = (0.03 if horizontal else 0.055) if padding is None else float(padding)
    offset = eff_pad * span
    txt_col = str(color) if color is not None else "#22252A"
    fs = float(fontsize)

    for p_i, h_i in zip(pos_arr, h_arr):
        pf, hf = float(p_i), float(h_i)
        if not (math.isfinite(pf) and math.isfinite(hf)):
            continue
        lbl = _format_bar_value(hf, fmt)
        sign = 1.0 if hf >= 0.0 else -1.0
        if horizontal:
            ax.text(
                hf + sign * offset,
                pf,
                lbl,
                fontsize=fs,
                color=txt_col,
                ha="left" if sign > 0.0 else "right",
            )
        else:
            ax.text(
                pf,
                hf + sign * offset,
                lbl,
                fontsize=fs,
                color=txt_col,
                ha="center",
            )

    # Pad value axis limit so outer bar labels never clip against the spine
    min_h = float(np.min(finite_h))
    max_h = float(np.max(finite_h))
    if horizontal:
        if not getattr(ax, "_user_xlim", False):
            cur_lo = min(0.0, min_h)
            cur_hi = max(0.0, max_h)
            pad_lo = cur_lo - (0.18 * span if min_h < 0.0 else 0.0)
            pad_hi = cur_hi + (0.18 * span if max_h > 0.0 else 0.0)
            if pad_hi > pad_lo:
                ax._handle.format_axes(ax._id, xlim=(pad_lo, pad_hi))
    else:
        if not getattr(ax, "_user_ylim", False):
            cur_lo = min(0.0, min_h)
            cur_hi = max(0.0, max_h)
            pad_lo = cur_lo - (0.15 * span if min_h < 0.0 else 0.0)
            pad_hi = cur_hi + (0.15 * span if max_h > 0.0 else 0.0)
            if pad_hi > pad_lo:
                ax._handle.format_axes(ax._id, ylim=(pad_lo, pad_hi))
    return ax


# ---------------------------------------------------------------------------
# 6. Scientific Annotations, Geometry & Signal / Spectral Plots
# ---------------------------------------------------------------------------


def _find_axes_series_in_json(ax: Any) -> list[dict[str, Any]]:
    from ._spec_tree import find_axes_spec

    try:
        spec = json.loads(ax._handle.to_json())
    except Exception:
        return []
    entry = find_axes_spec(spec, int(ax._id))
    return list(entry.get("series", ())) if entry is not None else []


def _contour_polylines(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_2d: np.ndarray,
    level: float,
) -> list[np.ndarray]:
    """Extract stitched isoline polylines at `level` via Marching Squares."""
    nrows, ncols = z_2d.shape
    if nrows < 2 or ncols < 2:
        return []
    if x_grid.ndim == 1 and y_grid.ndim == 1:
        x_2d, y_2d = np.meshgrid(x_grid, y_grid)
    else:
        x_2d, y_2d = x_grid, y_grid

    def _interp(
        p1: tuple[float, float], p2: tuple[float, float], v1: float, v2: float
    ) -> tuple[float, float]:
        dv = v2 - v1
        t = (level - v1) / dv if abs(dv) > 1e-15 else 0.5
        t = max(0.0, min(1.0, t))
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    # Edge table for Marching Squares cases 0..15 (edges 0=bottom, 1=right, 2=top, 3=left)
    case_edges: dict[int, list[tuple[int, int]]] = {
        1: [(3, 0)],
        2: [(0, 1)],
        3: [(3, 1)],
        4: [(1, 2)],
        6: [(0, 2)],
        7: [(3, 2)],
        8: [(2, 3)],
        9: [(2, 0)],
        11: [(2, 1)],
        12: [(1, 3)],
        13: [(1, 0)],
        14: [(0, 3)],
    }

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for r in range(nrows - 1):
        for c in range(ncols - 1):
            p_bl = (float(x_2d[r, c]), float(y_2d[r, c]))
            p_br = (float(x_2d[r, c + 1]), float(y_2d[r, c + 1]))
            p_tr = (float(x_2d[r + 1, c + 1]), float(y_2d[r + 1, c + 1]))
            p_tl = (float(x_2d[r + 1, c]), float(y_2d[r + 1, c]))
            z0 = float(z_2d[r, c])
            z1 = float(z_2d[r, c + 1])
            z2 = float(z_2d[r + 1, c + 1])
            z3 = float(z_2d[r + 1, c])
            if not (
                math.isfinite(z0)
                and math.isfinite(z1)
                and math.isfinite(z2)
                and math.isfinite(z3)
            ):
                continue
            mask = (
                (1 if z0 >= level else 0)
                | (2 if z1 >= level else 0)
                | (4 if z2 >= level else 0)
                | (8 if z3 >= level else 0)
            )
            if mask == 0 or mask == 15:
                continue

            edge_pts: dict[int, tuple[float, float]] = {}

            def _ept(edge_id: int) -> tuple[float, float]:
                if edge_id not in edge_pts:
                    if edge_id == 0:
                        edge_pts[0] = _interp(p_bl, p_br, z0, z1)
                    elif edge_id == 1:
                        edge_pts[1] = _interp(p_br, p_tr, z1, z2)
                    elif edge_id == 2:
                        edge_pts[2] = _interp(p_tr, p_tl, z2, z3)
                    else:
                        edge_pts[3] = _interp(p_tl, p_bl, z3, z0)
                return edge_pts[edge_id]

            if mask == 5:
                avg = 0.25 * (z0 + z1 + z2 + z3)
                pairs = [(3, 2), (0, 1)] if avg >= level else [(3, 0), (1, 2)]
            elif mask == 10:
                avg = 0.25 * (z0 + z1 + z2 + z3)
                pairs = [(0, 3), (1, 2)] if avg >= level else [(0, 1), (2, 3)]
            else:
                pairs = case_edges[mask]

            for ea, eb in pairs:
                pa, pb = _ept(ea), _ept(eb)
                if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) > 1e-12:
                    segments.append((pa, pb))

    if not segments:
        return []

    def _key(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 1e7)), int(round(pt[1] * 1e7)))

    adj: dict[tuple[int, int], list[int]] = {}
    for idx, (pa, pb) in enumerate(segments):
        adj.setdefault(_key(pa), []).append(idx)
        adj.setdefault(_key(pb), []).append(idx)

    used = [False] * len(segments)
    polylines: list[np.ndarray] = []

    for start_idx in range(len(segments)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        pa, pb = segments[start_idx]
        chain = [pa, pb]

        # Extend forward
        while True:
            k_end = _key(chain[-1])
            nxt = next((si for si in adj.get(k_end, ()) if not used[si]), None)
            if nxt is None:
                break
            used[nxt] = True
            sa, sb = segments[nxt]
            chain.append(sb if _key(sa) == k_end else sa)

        # Extend backward
        while True:
            k_start = _key(chain[0])
            prv = next((si for si in adj.get(k_start, ()) if not used[si]), None)
            if prv is None:
                break
            used[prv] = True
            sa, sb = segments[prv]
            chain.insert(0, sb if _key(sa) == k_start else sa)

        if len(chain) >= 2:
            polylines.append(np.asarray(chain, dtype=np.float64))

    return polylines


_NAMED_FONT_SIZES: dict[str, float] = {
    "xx-small": 5.5,
    "x-small": 6.5,
    "small": 7.5,
    "medium": 8.5,
    "large": 9.5,
    "x-large": 11.0,
    "xx-large": 13.0,
}


def _coerce_fontsize_pt(val: Any, default: float = 7.5) -> float:
    if val is None:
        return float(default)
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _NAMED_FONT_SIZES:
            return _NAMED_FONT_SIZES[key]
        try:
            return float(key)
        except ValueError:
            return float(default)
    return float(val)


def clabel(
    ax: Any,
    cs_or_data: Any = None,
    *,
    levels: Any = None,
    fmt: Any = None,
    fontsize: float | str = 7.5,
    size: float | str | None = None,
    colors: Any = None,
    color: Any = None,
    inline_spacing: float = 5.0,
    border: bool = True,
) -> Any:
    """Place crisp haloed inline contour labels along computed contour isolines."""
    eff_fontsize = _coerce_fontsize_pt(
        size if size is not None else fontsize, default=7.5
    )
    if colors is None and color is not None:
        colors = color
    x_1d: np.ndarray | None = None
    y_1d: np.ndarray | None = None
    z_2d: np.ndarray | None = None
    inferred_levels: list[float] | None = None

    if cs_or_data is None or isinstance(cs_or_data, Mappable):
        series_list = _find_axes_series_in_json(ax)
        contour_dicts = [
            s["Contour"]
            for s in series_list
            if isinstance(s, Mapping) and "Contour" in s
        ]
        if not contour_dicts:
            tri_data = getattr(cs_or_data, "_tricontour_data", None) or getattr(
                ax, "_last_tricontour_data", None
            )
            if isinstance(tri_data, Mapping):
                tx = np.asarray(tri_data["x"], dtype=np.float64).ravel()
                ty = np.asarray(tri_data["y"], dtype=np.float64).ravel()
                tz = np.asarray(tri_data["z"], dtype=np.float64).ravel()
                tri_lvls = levels if levels is not None else tri_data.get("levels")
                if tri_lvls is not None and tx.size > 0:
                    lvl_seq = [
                        float(v) for v in np.asarray(tri_lvls, dtype=np.float64).ravel()
                    ]
                    lbl_col = colors if isinstance(colors, str) else "#111111"
                    for lvl in lvl_seq:
                        idx_near = int(np.argmin(np.abs(tz - lvl)))
                        if np.isfinite(tx[idx_near]) and np.isfinite(ty[idx_near]):
                            txt = (
                                fmt(lvl)
                                if callable(fmt)
                                else (
                                    fmt % lvl
                                    if isinstance(fmt, str) and "%" in fmt
                                    else (
                                        fmt.format(lvl)
                                        if isinstance(fmt, str) and "{" in fmt
                                        else f"{lvl:g}"
                                    )
                                )
                            )
                            ax.text(
                                float(tx[idx_near]),
                                float(ty[idx_near]),
                                str(txt),
                                fontsize=eff_fontsize,
                                color=lbl_col,
                                ha="center",
                                va="center",
                                border=border,
                            )
                return ax
            raise ValueError(
                "clabel() found no contour series on axes; pass cs_or_data=(X, Y, Z) or call contour() first"
            )
        chosen = contour_dicts[-1]
        if isinstance(cs_or_data, Mappable) and cs_or_data.levels is not None:
            for cd in reversed(contour_dicts):
                if cd.get("levels") == cs_or_data.levels:
                    chosen = cd
                    break
        nrows = int(chosen["nrows"])
        ncols = int(chosen["ncols"])
        x_raw = np.asarray(chosen["x"], dtype=np.float64).ravel()
        y_raw = np.asarray(chosen["y"], dtype=np.float64).ravel()
        z_2d = np.asarray(chosen["z"], dtype=np.float64).reshape(nrows, ncols)
        x_1d = x_raw.reshape(nrows, ncols) if x_raw.size == nrows * ncols else x_raw
        y_1d = y_raw.reshape(nrows, ncols) if y_raw.size == nrows * ncols else y_raw
        raw_lvl = chosen.get("levels")
        if raw_lvl is not None:
            inferred_levels = [float(v) for v in raw_lvl]
    elif isinstance(cs_or_data, Mapping):
        x_raw = np.asarray(cs_or_data["x"], dtype=np.float64)
        y_raw = np.asarray(cs_or_data["y"], dtype=np.float64)
        z_2d = np.asarray(cs_or_data["z"], dtype=np.float64)
        x_1d = x_raw if x_raw.ndim == 2 else x_raw.ravel()
        y_1d = y_raw if y_raw.ndim == 2 else y_raw.ravel()
        if "levels" in cs_or_data and cs_or_data["levels"] is not None:
            inferred_levels = [float(v) for v in cs_or_data["levels"]]
    elif (
        isinstance(cs_or_data, (tuple, list))
        and len(cs_or_data) in (3, 4)
        and not isinstance(cs_or_data[0], (int, float, np.number))
    ):
        x_raw = np.asarray(cs_or_data[0], dtype=np.float64)
        y_raw = np.asarray(cs_or_data[1], dtype=np.float64)
        z_2d = np.asarray(cs_or_data[2], dtype=np.float64)
        x_1d = x_raw if x_raw.ndim == 2 else x_raw.ravel()
        y_1d = y_raw if y_raw.ndim == 2 else y_raw.ravel()
        if len(cs_or_data) == 4 and cs_or_data[3] is not None:
            inferred_levels = [
                float(v) for v in np.asarray(cs_or_data[3], dtype=np.float64).ravel()
            ]
    else:
        z_2d = np.asarray(cs_or_data, dtype=np.float64)
        if z_2d.ndim != 2:
            raise ValueError(
                f"clabel() expected 2D array or (X, Y, Z), got {z_2d.ndim}D"
            )
        x_1d = np.arange(z_2d.shape[1], dtype=np.float64)
        y_1d = np.arange(z_2d.shape[0], dtype=np.float64)

    assert x_1d is not None and y_1d is not None and z_2d is not None
    x_ok = (x_1d.ndim == 1 and x_1d.size == z_2d.shape[1]) or (x_1d.shape == z_2d.shape)
    y_ok = (y_1d.ndim == 1 and y_1d.size == z_2d.shape[0]) or (y_1d.shape == z_2d.shape)
    if not (x_ok and y_ok):
        raise ValueError("clabel() grid coordinates do not match Z shape")

    finite_z = z_2d[np.isfinite(z_2d)]
    if finite_z.size == 0:
        return ax
    zmin, zmax = float(np.min(finite_z)), float(np.max(finite_z))

    if levels is not None:
        if isinstance(levels, (int, np.integer)):
            lvl_list = np.linspace(zmin, zmax, max(1, int(levels)) + 2)[1:-1].tolist()
        else:
            lvl_list = [float(v) for v in np.asarray(levels, dtype=np.float64).ravel()]
    elif inferred_levels is not None:
        lvl_list = inferred_levels
    else:
        lvl_list = np.linspace(zmin, zmax, 7)[1:-1].tolist()

    sx, sy = _find_axes_display_scale(ax, x_1d, y_1d)
    x_span = max(1e-12, float(np.max(x_1d) - np.min(x_1d)))
    y_span = max(1e-12, float(np.max(y_1d) - np.min(y_1d)))
    min_sep = max(0.06, 0.015 * float(inline_spacing)) * math.hypot(x_span, y_span)

    placed_pts: list[tuple[float, float]] = []
    color_seq: list[str] | None = None
    fixed_color: str | None = None
    if isinstance(colors, str):
        fixed_color = colors
    elif _is_color_sequence(colors):
        color_seq = [str(c) for c in colors]

    for idx, lvl in enumerate(lvl_list):
        polylines = _contour_polylines(x_1d, y_1d, z_2d, float(lvl))
        if not polylines:
            continue
        # Sort longest polylines first
        polylines.sort(
            key=lambda p: float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))),
            reverse=True,
        )

        chosen_poly = polylines[0]
        if chosen_poly.shape[0] < 2:
            continue

        seg_lens = np.hypot(np.diff(chosen_poly[:, 0]), np.diff(chosen_poly[:, 1]))
        total_len = float(np.sum(seg_lens))
        if total_len < 0.03 * math.hypot(x_span, y_span):
            continue

        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        # Pick midpoint along arc length, shifted slightly if too close to previous labels
        best_frac = 0.5
        for cand_f in (0.5, 0.35, 0.65, 0.25, 0.75):
            target_s = cand_f * total_len
            seg_i = int(np.searchsorted(cum, target_s, side="right")) - 1
            seg_i = max(0, min(chosen_poly.shape[0] - 2, seg_i))
            denom_s = max(1e-12, float(seg_lens[seg_i]))
            u = (target_s - float(cum[seg_i])) / denom_s
            cand_x = float(
                chosen_poly[seg_i, 0]
                + u * (chosen_poly[seg_i + 1, 0] - chosen_poly[seg_i, 0])
            )
            cand_y = float(
                chosen_poly[seg_i, 1]
                + u * (chosen_poly[seg_i + 1, 1] - chosen_poly[seg_i, 1])
            )
            if all(
                math.hypot(cand_x - px, cand_y - py) >= min_sep for px, py in placed_pts
            ):
                best_frac = cand_f
                break

        target_s = best_frac * total_len
        seg_i = int(np.searchsorted(cum, target_s, side="right")) - 1
        seg_i = max(0, min(chosen_poly.shape[0] - 2, seg_i))
        denom_s = max(1e-12, float(seg_lens[seg_i]))
        u = (target_s - float(cum[seg_i])) / denom_s
        px = float(
            chosen_poly[seg_i, 0]
            + u * (chosen_poly[seg_i + 1, 0] - chosen_poly[seg_i, 0])
        )
        py = float(
            chosen_poly[seg_i, 1]
            + u * (chosen_poly[seg_i + 1, 1] - chosen_poly[seg_i, 1])
        )

        dx = float(chosen_poly[seg_i + 1, 0] - chosen_poly[seg_i, 0]) * sx
        dy = float(chosen_poly[seg_i + 1, 1] - chosen_poly[seg_i, 1]) * sy
        ang = math.degrees(math.atan2(-dy, dx))
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0

        lbl_str = _format_bar_value(float(lvl), fmt)
        if fixed_color is not None:
            col = fixed_color
        elif color_seq is not None and color_seq:
            col = color_seq[idx % len(color_seq)]
        else:
            col = "#1E2025"

        _emit_curved_text_item(
            ax,
            px,
            py,
            lbl_str,
            eff_fontsize,
            col,
            ang,
            bool(border),
            "#FFFFFF",
            2.4,
        )
        placed_pts.append((px, py))

    return ax


def quiverkey(
    ax: Any,
    X: float,
    Y: float,
    U: float,
    label: str,
    *,
    coordinates: str = "axes",
    color: str = "k",
    angle: float = 0.0,
    labelpos: str = "E",
    fontproperties: Mapping[str, Any] | None = None,
    scale: float | None = None,
) -> Any:
    """Draw a reference quiver arrow and label key on the axes."""
    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (x0, x1), (y0, y1) = bounds
    else:
        x0, x1, y0, y1 = 0.0, 1.0, 0.0, 1.0
    x_span = max(1e-12, x1 - x0)
    y_span = max(1e-12, y1 - y0)

    coord_norm = str(coordinates).strip().lower()
    if coord_norm in ("axes", "figure"):
        cx = x0 + float(X) * x_span
        cy = y0 + float(Y) * y_span
    elif coord_norm == "data":
        cx = float(X)
        cy = float(Y)
    else:
        raise ValueError(
            f"Unknown coordinates {coordinates!r}; expected 'axes', 'figure', or 'data'"
        )

    if scale is not None and float(scale) > 0.0:
        len_frac = max(0.02, min(0.35, abs(float(U)) / float(scale)))
    else:
        len_frac = 0.09
    rad = math.radians(float(angle))
    dx = len_frac * x_span * math.cos(rad)
    dy = len_frac * y_span * math.sin(rad)
    ax0, ay0 = cx - 0.5 * dx, cy - 0.5 * dy
    ax1, ay1 = cx + 0.5 * dx, cy + 0.5 * dy

    col = "#111111" if str(color).strip().lower() == "k" else str(color)
    ax.plot([ax0, ax1], [ay0, ay1], color=col, linewidth=1.6)

    # Crisp arrowhead triangle
    head_l = 0.022 * math.hypot(x_span, y_span)
    head_w = 0.45 * head_l
    ux, uy = math.cos(rad), math.sin(rad)
    nx, ny = -uy, ux
    tip = np.array([ax1 + 0.25 * head_l * ux, ay1 + 0.25 * head_l * uy])
    base = np.array([tip[0] - head_l * ux, tip[1] - head_l * uy])
    p1 = np.array([base[0] + head_w * nx, base[1] + head_w * ny])
    p2 = np.array([base[0] - head_w * nx, base[1] - head_w * ny])
    ax.add_polygon(
        np.vstack([tip, p1, p2]), facecolor=col, edgecolor=col, edgewidth=0.0
    )

    fp = dict(fontproperties) if fontproperties is not None else {}
    fs = float(fp.get("size", fp.get("fontsize", 8.5)))
    lp = str(labelpos).strip().upper()
    pad_x = 0.018 * x_span
    pad_y = 0.025 * y_span
    if lp == "E":
        tx, ty, ha = max(ax0, ax1) + pad_x, cy, "left"
    elif lp == "W":
        tx, ty, ha = min(ax0, ax1) - pad_x, cy, "right"
    elif lp == "N":
        tx, ty, ha = cx, max(ay0, ay1) + pad_y, "center"
    else:
        tx, ty, ha = cx, min(ay0, ay1) - pad_y, "center"

    ax.text(
        tx,
        ty,
        str(label),
        fontsize=fs,
        color=col,
        ha=ha,
        border=True,
        bordercolor="#FFFFFF",
        borderwidth=2.0,
    )
    return ax


def broken_barh(
    ax: Any,
    xranges: Sequence[tuple[float, float]],
    yrange: tuple[float, float],
    *,
    facecolors: Any = None,
    color: Any = None,
    edgecolor: str = "none",
    alpha: float = 0.9,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot a horizontal sequence of rectangles across `(x_start, x_width)` intervals."""
    ranges = [(float(x0), float(w)) for x0, w in xranges]
    if not ranges:
        return ax
    ymin, yheight = float(yrange[0]), float(yrange[1])
    raw_colors = facecolors if facecolors is not None else color
    if raw_colors is None:
        palette = _pick_colors(len(ranges))
    elif isinstance(raw_colors, str):
        palette = [raw_colors] * len(ranges)
    elif _is_color_sequence(raw_colors):
        seq = [str(c) for c in raw_colors]
        palette = [seq[i % len(seq)] for i in range(len(ranges))]
    else:
        palette = _pick_colors(len(ranges), colors=raw_colors)

    ew = float(
        kwargs.get(
            "edgewidth", kwargs.get("linewidth", 0.0 if edgecolor == "none" else 0.6)
        )
    )
    ec = "none" if edgecolor == "none" else str(edgecolor)
    hatch = kwargs.get("hatch")

    for (x0, w), col in zip(ranges, palette):
        if w <= 0.0:
            continue
        ax.add_rect(
            x0,
            ymin,
            w,
            yheight,
            facecolor=col,
            edgecolor=ec,
            edgewidth=ew,
            alpha=float(alpha),
            hatch=hatch,
        )

    if label is not None:
        ax.plot(
            [ranges[0][0], ranges[0][0]],
            [ymin + 0.5 * yheight, ymin + 0.5 * yheight],
            color=palette[0],
            linewidth=4.0,
            alpha=float(alpha),
            label=str(label),
        )
    return ax


def eventplot(
    ax: Any,
    positions: Any,
    *,
    orientation: str = "horizontal",
    lineoffsets: float | Sequence[float] = 1.0,
    linelengths: float | Sequence[float] = 1.0,
    linewidths: float | Sequence[float] = 1.0,
    colors: Any = None,
    color: Any = None,
    linestyles: str | Sequence[str] = "solid",
    alpha: float = 1.0,
    label: str | Sequence[str] | None = None,
) -> Any:
    """Plot identical parallel event lines at the given positions."""
    if is_sequence_of_sequences(positions) or (
        isinstance(positions, np.ndarray) and positions.ndim == 2
    ):
        series_list = [np.asarray(p, dtype=np.float64).ravel() for p in positions]
    else:
        series_list = [np.asarray(positions, dtype=np.float64).ravel()]

    n_series = len(series_list)
    if n_series == 0:
        return ax

    def _expand(val: Any, default_fn: Any = None) -> list[Any]:
        if isinstance(val, (Sequence, np.ndarray)) and not isinstance(
            val, (str, bytes)
        ):
            seq = list(val)
            return [seq[i % len(seq)] for i in range(n_series)]
        if default_fn is not None:
            return [default_fn(i, val) for i in range(n_series)]
        return [val] * n_series

    if isinstance(lineoffsets, (Sequence, np.ndarray)) and not isinstance(
        lineoffsets, (str, bytes)
    ):
        offsets = [float(v) for v in _expand(lineoffsets)]
    else:
        base_off = float(lineoffsets)
        offsets = (
            [base_off + float(i) for i in range(n_series)]
            if n_series > 1 and base_off == 1.0
            else [base_off] * n_series
        )

    lengths = [float(v) for v in _expand(linelengths)]
    lws = [float(v) for v in _expand(linewidths)]
    ls_raw = _expand(linestyles)
    ls_map = {"solid": "-", "dashed": "--", "dashdot": "-.", "dotted": ":"}
    lss = [ls_map.get(str(s).strip().lower(), str(s)) for s in ls_raw]

    raw_col = colors if colors is not None else color
    if raw_col is None:
        palette = _pick_colors(n_series)
    elif isinstance(raw_col, str):
        palette = [raw_col] * n_series
    elif _is_color_sequence(raw_col):
        seq = [str(c) for c in raw_col]
        palette = [seq[i % len(seq)] for i in range(n_series)]
    else:
        palette = _pick_colors(n_series, colors=raw_col)

    if isinstance(label, (Sequence, np.ndarray)) and not isinstance(
        label, (str, bytes)
    ):
        lbls: list[str | None] = [str(v) for v in label]
    else:
        lbls = [
            str(label) if (label is not None and i == 0) else None
            for i in range(n_series)
        ]

    is_horiz = str(orientation).strip().lower().startswith("h")
    for idx, (pts, off, ln, lw_i, ls_i, col_i) in enumerate(
        zip(series_list, offsets, lengths, lws, lss, palette)
    ):
        pts_fin = pts[np.isfinite(pts)]
        if pts_fin.size == 0:
            continue
        half = 0.5 * ln
        lbl_i = lbls[idx] if idx < len(lbls) else None
        if is_horiz:
            vlines(
                ax,
                pts_fin,
                off - half,
                off + half,
                colors=col_i,
                linestyles=ls_i,
                linewidth=lw_i,
                alpha=float(alpha),
                label=lbl_i,
            )
        else:
            hlines(
                ax,
                pts_fin,
                off - half,
                off + half,
                colors=col_i,
                linestyles=ls_i,
                linewidth=lw_i,
                alpha=float(alpha),
                label=lbl_i,
            )
    return ax


def axline(
    ax: Any,
    xy1: Sequence[float],
    xy2: Sequence[float] | None = None,
    *,
    slope: float | None = None,
    color: str | None = None,
    linewidth: float | None = None,
    linestyle: str | None = None,
    alpha: float = 1.0,
    label: str | None = None,
) -> Any:
    """Add an infinitely extended straight line passing through `xy1` and `xy2` or with `slope`."""
    x1, y1 = float(xy1[0]), float(xy1[1])
    if xy2 is not None and slope is not None:
        raise ValueError("axline() accepts either xy2 or slope, not both")
    if xy2 is None and slope is None:
        raise ValueError("axline() requires either xy2 or slope")

    if xy2 is not None:
        x2, y2 = float(xy2[0]), float(xy2[1])
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 1e-15 and abs(dy) < 1e-15:
            raise ValueError("axline() xy1 and xy2 must be distinct points")
    else:
        assert slope is not None
        m = float(slope)
        if not math.isfinite(m):
            dx, dy = 0.0, 1.0
        else:
            dx, dy = 1.0, m

    if abs(dx) < 1e-15:
        return ax.axvline(
            x1,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=float(alpha),
            label=label,
        )
    if abs(dy) < 1e-15:
        return ax.axhline(
            y1,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=float(alpha),
            label=label,
        )

    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (bx0, bx1), (by0, by1) = bounds
        # Clip line p(t) = (x1 + t*dx, y1 + t*dy) to [bx0, bx1] x [by0, by1]
        t_min, t_max = -float("inf"), float("inf")
        for p0, d_axis, lo, hi in ((x1, dx, bx0, bx1), (y1, dy, by0, by1)):
            t1 = (lo - p0) / d_axis
            t2 = (hi - p0) / d_axis
            t_lo, t_hi = (t1, t2) if t1 <= t2 else (t2, t1)
            t_min = max(t_min, t_lo)
            t_max = min(t_max, t_hi)
        if t_min <= t_max and math.isfinite(t_min) and math.isfinite(t_max):
            px = [x1 + t_min * dx, x1 + t_max * dx]
            py = [y1 + t_min * dy, y1 + t_max * dy]
            return ax.plot(
                px,
                py,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                alpha=float(alpha),
                label=label,
            )

    px = [x1 - dx, x1 + dx] if xy2 is None else [x1, x1 + dx]
    py = [y1 - dy, y1 + dy] if xy2 is None else [y1, y1 + dy]
    return ax.plot(
        px,
        py,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=float(alpha),
        label=label,
    )


def arrow(
    ax: Any,
    x: float,
    y: float,
    dx: float,
    dy: float,
    *,
    color: str | None = None,
    width: float | None = None,
    head_width: float | None = None,
    head_length: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
) -> Any:
    """Draw an arrow from `(x, y)` to `(x + dx, y + dy)`."""
    x0, y0 = float(x), float(y)
    x1, y1 = x0 + float(dx), y0 + float(dy)
    col = str(color) if color is not None else _pick_colors(1)[0]
    lw = float(width) if width is not None else 1.5
    hw = float(head_width) if head_width is not None else 4.5
    hl = float(head_length) if head_length is not None else 6.5

    ax._handle.add_arrow(
        ax._id,
        x1,
        y1,
        [x0, y0],
        text=None,
        color=col,
        linewidth=lw,
        head_length=hl,
        head_width=hw,
        font_size=None,
    )
    if label is not None:
        ax.plot(
            [x0, x1],
            [y0, y1],
            color=col,
            linewidth=lw,
            alpha=float(alpha),
            label=str(label),
        )
    return ax


def fill(
    ax: Any,
    *args: Any,
    color: str | None = None,
    facecolor: str | None = None,
    fc: str | None = None,
    edgecolor: str | None = None,
    ec: str | None = None,
    alpha: float = 0.85,
    label: str | None = None,
    zorder: int | float | None = None,
    **kwargs: Any,
) -> Any:
    """Plot filled polygon(s) from `(x, y, [color], ...)` positional groups.

    Parameters
    ----------
    ax : Axes
        Target Plotato `Axes` receiving the filled polygon patches.
    *args : array-like or str
        One or more `(x, y)` coordinate groups, each optionally followed by a color string.
    color : str, optional
        Default polygon fill color when neither `facecolor` nor `fc` is specified.
    facecolor : str, optional
        Explicit polygon fill color overriding `color` and positional color strings.
    fc : str, optional
        Shorthand alias for `facecolor` controlling polygon interior fill color.
    edgecolor : str, optional
        Polygon outline stroke color (defaults to `"none"` for borderless fills).
    ec : str, optional
        Shorthand alias for `edgecolor` controlling polygon outline stroke color.
    alpha : float, default 0.85
        Polygon fill and outline opacity in `[0, 1]`.
    label : str, optional
        Optional legend entry label attached to the first polygon group.
    zorder : int or float, optional
        Drawing layer order forwarded to the polygon patch and legend proxy.
    **kwargs : Any
        Optional stroke width (`linewidth`, `lw`, `edgewidth`) and `hatch` pattern.

    Returns
    -------
    Axes
        Target axes for method chaining.
    """
    if not args:
        raise TypeError("fill() requires at least (x, y) coordinates")

    groups: list[tuple[np.ndarray, np.ndarray, str | None]] = []
    i = 0
    n = len(args)
    while i < n:
        if i + 1 >= n:
            raise TypeError("fill() positional arguments must contain (x, y) pairs")
        xa = np.asarray(args[i], dtype=np.float64).ravel()
        ya = np.asarray(args[i + 1], dtype=np.float64).ravel()
        i += 2
        col_i: str | None = None
        if i < n and isinstance(args[i], str):
            col_i = args[i]
            i += 1
        groups.append((xa, ya, col_i))

    auto_cols = _pick_colors(len(groups))
    eff_ec = edgecolor if edgecolor is not None else (ec if ec is not None else "none")
    eff_lw = kwargs.get(
        "linewidth",
        kwargs.get(
            "lw",
            kwargs.get("edgewidth", 0.6 if eff_ec != "none" else 0.0),
        ),
    )
    ew = float(eff_lw)
    eff_fc_override = (
        facecolor if facecolor is not None else (fc if fc is not None else color)
    )

    for idx, (xa, ya, col_arg) in enumerate(groups):
        if xa.size != ya.size:
            raise ValueError(f"fill() x length ({xa.size}) != y length ({ya.size})")
        if xa.size < 3:
            continue
        resolved_fc = (
            eff_fc_override
            if eff_fc_override is not None
            else (col_arg if col_arg is not None else auto_cols[idx])
        )
        ax.add_polygon(
            np.column_stack([xa, ya]),
            facecolor=resolved_fc,
            edgecolor=eff_ec,
            edgewidth=ew,
            alpha=float(alpha),
            hatch=kwargs.get("hatch"),
            zorder=zorder,
        )
        if label is not None and idx == 0:
            ax.plot(
                [xa[0], xa[0]],
                [ya[0], ya[0]],
                color=resolved_fc,
                linewidth=4.0,
                alpha=float(alpha),
                label=str(label),
                zorder=zorder,
            )
    return ax


def table(
    ax: Any,
    cellText: Sequence[Sequence[Any]] | None = None,
    *,
    rowLabels: Sequence[str] | None = None,
    colLabels: Sequence[str] | None = None,
    cellColours: Sequence[Sequence[str]] | None = None,
    loc: str = "bottom",
    fontsize: float = 8.0,
) -> Any:
    """Render a clean tabular grid on `ax` or in an attached bottom/top panel."""
    if cellText is None:
        return ax
    rows = [list(r) for r in cellText]
    n_rows = len(rows)
    if n_rows == 0:
        return ax
    n_cols = max(len(r) for r in rows)

    has_series = len(_find_axes_series_in_json(ax)) > 0
    loc_key = str(loc).strip().lower()
    if has_series and loc_key in ("bottom", "b", "top", "t"):
        side = "b" if loc_key in ("bottom", "b") else "t"
        target_ax = ax.panel(
            side, width=min(1.4, 0.22 * (n_rows + (1 if colLabels is not None else 0)))
        )
    else:
        target_ax = ax

    has_row_lbl = rowLabels is not None
    has_col_lbl = colLabels is not None
    total_cols = n_cols + (1 if has_row_lbl else 0)
    total_rows = n_rows + (1 if has_col_lbl else 0)

    cw = 1.0 / max(1, total_cols)
    ch = 1.0 / max(1, total_rows)
    c_off = 1 if has_row_lbl else 0

    if has_col_lbl:
        assert colLabels is not None
        for j in range(min(n_cols, len(colLabels))):
            x0 = (j + c_off) * cw
            y0 = 1.0 - ch
            target_ax.add_rect(
                x0, y0, cw, ch, facecolor="#E5E7EB", edgecolor="#9CA3AF", edgewidth=0.6
            )
            target_ax.text(
                x0 + 0.5 * cw,
                y0 + 0.5 * ch,
                str(colLabels[j]),
                fontsize=float(fontsize),
                ha="center",
                color="#111827",
            )

    for i in range(n_rows):
        y0 = 1.0 - (i + 1 + (1 if has_col_lbl else 0)) * ch
        if has_row_lbl:
            assert rowLabels is not None
            rl = str(rowLabels[i]) if i < len(rowLabels) else ""
            target_ax.add_rect(
                0.0, y0, cw, ch, facecolor="#F3F4F6", edgecolor="#9CA3AF", edgewidth=0.6
            )
            target_ax.text(
                0.5 * cw,
                y0 + 0.5 * ch,
                rl,
                fontsize=float(fontsize),
                ha="center",
                color="#111827",
            )
        for j in range(len(rows[i])):
            x0 = (j + c_off) * cw
            fc = (
                str(cellColours[i][j])
                if (
                    cellColours is not None
                    and i < len(cellColours)
                    and j < len(cellColours[i])
                )
                else "#FFFFFF"
            )
            tc = contrasting_text_color(fc)
            target_ax.add_rect(
                x0, y0, cw, ch, facecolor=fc, edgecolor="#9CA3AF", edgewidth=0.6
            )
            target_ax.text(
                x0 + 0.5 * cw,
                y0 + 0.5 * ch,
                str(rows[i][j]),
                fontsize=float(fontsize),
                ha="center",
                color=tc,
            )

    target_ax.format(
        xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False, spines=False, xticks=[], yticks=[]
    )
    return target_ax


def _build_window(nfft: int, window: Any = None) -> np.ndarray:
    if window is None:
        if nfft <= 1:
            return np.ones(nfft, dtype=np.float64)
        return 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(nfft, dtype=np.float64) / float(nfft - 1)
        )
    if callable(window):
        w = np.asarray(window(nfft), dtype=np.float64).ravel()
    else:
        w = np.asarray(window, dtype=np.float64).ravel()
    if w.size != nfft:
        raise ValueError(f"Window length ({w.size}) != NFFT ({nfft})")
    return w


def _welch_csd(
    x: Any,
    y: Any,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: Any = None,
    scale_by_freq: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n = min(xa.size, ya.size)
    if n == 0:
        raise ValueError("Input signal must be non-empty")
    xa = xa[:n] - np.mean(xa[:n])
    ya = ya[:n] - np.mean(ya[:n])

    nfft = max(4, int(NFFT))
    if n < nfft:
        xa = np.pad(xa, (0, nfft - n))
        ya = np.pad(ya, (0, nfft - n))
        n = nfft

    ov = max(0, min(nfft - 1, int(noverlap)))
    step = max(1, nfft - ov)
    win = _build_window(nfft, window)
    win_norm = float(np.sum(win * win))
    if win_norm <= 0.0:
        win_norm = float(nfft)

    starts = list(range(0, n - nfft + 1, step))
    if not starts:
        starts = [0]

    acc = np.zeros(nfft // 2 + 1, dtype=np.complex128)
    for st in starts:
        sx = np.fft.rfft(xa[st : st + nfft] * win)
        sy = np.fft.rfft(ya[st : st + nfft] * win)
        acc += np.conj(sx) * sy
    pxy = acc / float(len(starts))

    if scale_by_freq:
        pxy = pxy / (float(Fs) * win_norm)
    else:
        pxy = pxy / (float(np.sum(win)) ** 2)

    if nfft % 2 == 0:
        pxy[1:-1] *= 2.0
    else:
        pxy[1:] *= 2.0

    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(Fs))
    return freqs, pxy


def specgram(
    ax: Any,
    x: Any,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 128,
    window: Any = None,
    cmap: Any = "Viridis",
    mode: str = "psd",
    scale: str = "dB",
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool = True,
    **kwargs: Any,
) -> Mappable:
    """Compute and plot a pure-NumPy STFT spectrogram."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    if xa.size == 0:
        raise ValueError("specgram() requires non-empty input signal")
    nfft = max(4, int(NFFT))
    if xa.size < nfft:
        xa = np.pad(xa, (0, nfft - xa.size))
    ov = max(0, min(nfft - 1, int(noverlap)))
    step = max(1, nfft - ov)
    win = _build_window(nfft, window)
    win_norm = float(np.sum(win * win)) or float(nfft)

    starts = list(range(0, xa.size - nfft + 1, step))
    if not starts:
        starts = [0]

    cols: list[np.ndarray] = []
    for st in starts:
        seg = xa[st : st + nfft] * win
        spec = np.fft.rfft(seg)
        cols.append(spec)
    stft = np.column_stack(cols)

    m_key = str(mode).strip().lower()
    if m_key == "psd":
        mag = (np.abs(stft) ** 2) / (float(Fs) * win_norm)
        if nfft % 2 == 0:
            mag[1:-1, :] *= 2.0
        else:
            mag[1:, :] *= 2.0
        pow_exp = 10.0
    elif m_key == "magnitude":
        mag = np.abs(stft) / max(1e-12, float(np.sum(win)))
        pow_exp = 20.0
    elif m_key == "angle":
        mag = np.angle(stft)
        pow_exp = 0.0
    elif m_key == "phase":
        mag = np.unwrap(np.angle(stft), axis=0)
        pow_exp = 0.0
    else:
        raise ValueError(f"Unknown specgram mode {mode!r}")

    if str(scale).strip().lower() == "db" and pow_exp > 0.0:
        data_2d = pow_exp * np.log10(np.maximum(mag, 1e-18))
    else:
        data_2d = mag

    t_centers = (np.asarray(starts, dtype=np.float64) + 0.5 * nfft) / float(Fs)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(Fs))
    if t_centers.size == 1:
        t_edges = np.array([0.0, float(nfft) / float(Fs)], dtype=np.float64)
    else:
        dt = float(step) / float(Fs)
        t_edges = np.concatenate(
            (
                [t_centers[0] - 0.5 * dt],
                0.5 * (t_centers[:-1] + t_centers[1:]),
                [t_centers[-1] + 0.5 * dt],
            )
        )
    df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
    f_edges = np.concatenate(
        ([freqs[0] - 0.5 * df], 0.5 * (freqs[:-1] + freqs[1:]), [freqs[-1] + 0.5 * df])
    )

    mappable = ax.pcolormesh(
        t_edges,
        f_edges,
        data_2d,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        colorbar=colorbar,
        **kwargs,
    )
    ax.format(xlabel="Time", ylabel="Frequency")
    return mappable


def psd(
    ax: Any,
    x: Any,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: Any = None,
    scale_by_freq: bool = True,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the Welch power spectral density (dB) of `x`."""
    freqs, pxx = _welch_csd(
        x,
        x,
        NFFT=NFFT,
        Fs=Fs,
        noverlap=noverlap,
        window=window,
        scale_by_freq=scale_by_freq,
    )
    pxx_db = 10.0 * np.log10(np.maximum(np.real(pxx), 1e-18))
    ax.plot(freqs, pxx_db, color=color, linewidth=linewidth, label=label, **kwargs)
    ax.format(xlabel="Frequency", ylabel="Power Spectral Density (dB/Hz)")
    return ax


def csd(
    ax: Any,
    x: Any,
    y: Any,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: Any = None,
    scale_by_freq: bool = True,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the Welch cross-spectral density magnitude (dB) between `x` and `y`."""
    freqs, pxy = _welch_csd(
        x,
        y,
        NFFT=NFFT,
        Fs=Fs,
        noverlap=noverlap,
        window=window,
        scale_by_freq=scale_by_freq,
    )
    pxy_db = 10.0 * np.log10(np.maximum(np.abs(pxy), 1e-18))
    ax.plot(freqs, pxy_db, color=color, linewidth=linewidth, label=label, **kwargs)
    ax.format(xlabel="Frequency", ylabel="Cross Spectral Density (dB)")
    return ax


def cohere(
    ax: Any,
    x: Any,
    y: Any,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: Any = None,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the magnitude-squared coherence `|Pxy|^2 / (Pxx * Pyy)` between `x` and `y`."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    nfft_eff = (
        min(int(NFFT), max(8, xa.size // 4)) if xa.size <= int(NFFT) else int(NFFT)
    )
    ov_eff = min(int(noverlap), nfft_eff // 2)
    freqs, pxy = _welch_csd(x, y, NFFT=nfft_eff, Fs=Fs, noverlap=ov_eff, window=window)
    _, pxx = _welch_csd(x, x, NFFT=nfft_eff, Fs=Fs, noverlap=ov_eff, window=window)
    _, pyy = _welch_csd(y, y, NFFT=nfft_eff, Fs=Fs, noverlap=ov_eff, window=window)
    denom = np.maximum(np.real(pxx) * np.real(pyy), 1e-18)
    coh = np.clip((np.abs(pxy) ** 2) / denom, 0.0, 1.0)
    ax.plot(freqs, coh, color=color, linewidth=linewidth, label=label, **kwargs)
    ax.format(xlabel="Frequency", ylabel="Coherence", ylim=(0.0, 1.05))
    return ax


def _corr_impl(
    ax: Any,
    x: Any,
    y: Any,
    *,
    normed: bool = True,
    detrend: Any = None,
    usevlines: bool = True,
    maxlags: int | None = 10,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
) -> Any:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise ValueError(
            f"Correlation inputs must have equal length ({xa.size} != {ya.size})"
        )
    if xa.size == 0:
        raise ValueError("Correlation input must be non-empty")
    if callable(detrend):
        xa = np.asarray(detrend(xa), dtype=np.float64)
        ya = np.asarray(detrend(ya), dtype=np.float64)
    elif detrend == "mean":
        xa = xa - np.mean(xa)
        ya = ya - np.mean(ya)

    corr = np.correlate(xa, ya, mode="full")
    if normed:
        denom = math.sqrt(float(np.sum(xa * xa) * np.sum(ya * ya)))
        if denom > 0.0:
            corr = corr / denom

    n = xa.size
    ml = n - 1 if maxlags is None else min(n - 1, max(0, int(maxlags)))
    lags = np.arange(-ml, ml + 1, dtype=np.float64)
    center = n - 1
    c_slice = corr[center - ml : center + ml + 1]

    col = str(color) if color is not None else _pick_colors(1)[0]
    lw = float(linewidth) if linewidth is not None else 1.4
    if usevlines:
        ax.axhline(0.0, color="#6B7280", linewidth=0.8)
        vlines(ax, lags, 0.0, c_slice, colors=col, linewidth=lw, label=label)
        ax.scatter(lags, c_slice, s=16.0, color=col)
    else:
        ax.plot(lags, c_slice, color=col, linewidth=lw, label=label)
    ax.format(xlabel="Lag", ylabel="Correlation")
    return ax


def acorr(
    ax: Any,
    x: Any,
    *,
    normed: bool = True,
    detrend: Any = None,
    usevlines: bool = True,
    maxlags: int | None = 10,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
) -> Any:
    """Plot the autocorrelation of `x` across `[-maxlags, +maxlags]`."""
    return _corr_impl(
        ax,
        x,
        x,
        normed=normed,
        detrend=detrend,
        usevlines=usevlines,
        maxlags=maxlags,
        color=color,
        linewidth=linewidth,
        label=label,
    )


def xcorr(
    ax: Any,
    x: Any,
    y: Any,
    *,
    normed: bool = True,
    detrend: Any = None,
    usevlines: bool = True,
    maxlags: int | None = 10,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
) -> Any:
    """Plot the cross-correlation between `x` and `y` across `[-maxlags, +maxlags]`."""
    return _corr_impl(
        ax,
        x,
        y,
        normed=normed,
        detrend=detrend,
        usevlines=usevlines,
        maxlags=maxlags,
        color=color,
        linewidth=linewidth,
        label=label,
    )


def _spectrum_fft(
    x: Any,
    *,
    Fs: float = 2.0,
    window: Any = None,
    pad_to: int | None = None,
    sides: str = "default",
) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64).ravel()
    if xa.size == 0:
        raise ValueError("Spectrum input must be non-empty")
    win = _build_window(xa.size, window)
    xw = xa * win
    nfft = int(pad_to) if pad_to is not None and int(pad_to) >= xa.size else xa.size
    win_sum = float(np.sum(win)) or float(xa.size)

    side_key = str(sides).strip().lower()
    if side_key in ("default", "onesided") and np.isrealobj(xa):
        spec = np.fft.rfft(xw, n=nfft) / win_sum
        if nfft % 2 == 0:
            spec[1:-1] *= 2.0
        else:
            spec[1:] *= 2.0
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(Fs))
    else:
        spec = np.fft.fftshift(np.fft.fft(xw, n=nfft)) / win_sum
        freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / float(Fs)))
    return freqs, spec


def magnitude_spectrum(
    ax: Any,
    x: Any,
    *,
    Fs: float = 2.0,
    window: Any = None,
    pad_to: int | None = None,
    sides: str = "default",
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the FFT magnitude spectrum of `x`."""
    freqs, spec = _spectrum_fft(x, Fs=Fs, window=window, pad_to=pad_to, sides=sides)
    ax.plot(
        freqs, np.abs(spec), color=color, linewidth=linewidth, label=label, **kwargs
    )
    ax.format(xlabel="Frequency", ylabel="Magnitude")
    return ax


def phase_spectrum(
    ax: Any,
    x: Any,
    *,
    Fs: float = 2.0,
    window: Any = None,
    pad_to: int | None = None,
    sides: str = "default",
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the unwrapped FFT phase spectrum (radians) of `x`."""
    freqs, spec = _spectrum_fft(x, Fs=Fs, window=window, pad_to=pad_to, sides=sides)
    ax.plot(
        freqs,
        np.unwrap(np.angle(spec)),
        color=color,
        linewidth=linewidth,
        label=label,
        **kwargs,
    )
    ax.format(xlabel="Frequency", ylabel="Phase (radians)")
    return ax


def angle_spectrum(
    ax: Any,
    x: Any,
    *,
    Fs: float = 2.0,
    window: Any = None,
    pad_to: int | None = None,
    sides: str = "default",
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the wrapped FFT angle spectrum (radians in `[-pi, pi]`) of `x`."""
    freqs, spec = _spectrum_fft(x, Fs=Fs, window=window, pad_to=pad_to, sides=sides)
    ax.plot(
        freqs, np.angle(spec), color=color, linewidth=linewidth, label=label, **kwargs
    )
    ax.format(xlabel="Frequency", ylabel="Angle (radians)")
    return ax
