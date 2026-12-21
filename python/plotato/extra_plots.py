"""Specialized UltraPlot 2.7, statistical, network, bio, and geo plot helpers for Plotato.

Every function accepts `(ax, ...)` as its first argument and renders exclusively
through Plotato's native `Axes` primitives and pure NumPy/math (zero Matplotlib dependency).
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from . import _plotato as _native
except Exception:  # pragma: no cover - fallback when native extension is unavailable
    _native = None

from .axes import Mappable
from .colors import Colormap, Cycle, contrasting_text_color, resolve_cmap_name, to_hex
from .data import (
    compute_dodged_offsets,
    finite_runs as _finite_runs,
    is_sequence_of_sequences,
    split_negpos_runs as _split_negpos_runs,
    to_numeric_or_categorical,
)
from .rc import rc

try:
    from . import _plotato as _native
except Exception:  # pragma: no cover - fallback when native extension is unavailable
    _native = None

_GEO_PROJECTION_ALIASES: dict[str, str] = {
    "pcarree": "platecarree",
    "cyl": "platecarree",
    "platecarree": "platecarree",
    "plate_carree": "platecarree",
    "plate-carree": "platecarree",
    "equirectangular": "platecarree",
    "merc": "mercator",
    "mercator": "mercator",
    "robin": "robinson",
    "robinson": "robinson",
    "moll": "mollweide",
    "mollweide": "mollweide",
    "ortho": "orthographic",
    "orthographic": "orthographic",
    "eqearth": "equal_earth",
    "equal_earth": "equal_earth",
    "equalearth": "equal_earth",
    "equal-earth": "equal_earth",
    "hammer": "hammer",
    "aitoff": "aitoff",
    "sinu": "sinusoidal",
    "sinusoidal": "sinusoidal",
    "eck4": "eckert4",
    "eckert4": "eckert4",
    "eckert_iv": "eckert4",
    "npstere": "npstere",
    "spstere": "spstere",
    "globe": "globe",
}


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _pick_colors(n: int, colors: Any = None, cmap: Any = None) -> list[str]:
    if n <= 0:
        return []
    if colors is not None:
        if isinstance(colors, str):
            return [colors] * n
        if (
            isinstance(colors, np.ndarray)
            and colors.ndim == 2
            and colors.shape[1] in (3, 4)
        ):
            hexes = [to_hex(tuple(float(v) for v in row)) for row in colors]
            return [hexes[i % len(hexes)] for i in range(n)]
        if (
            isinstance(colors, (tuple, list))
            and len(colors) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in colors)
        ):
            return [to_hex(tuple(float(v) for v in colors))] * n
        cyc = Cycle(colors)
        return [cyc.color_at(i) for i in range(n)]
    if cmap is not None:
        cm = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
        return cm.colors(n)
    cyc = Cycle(rc["cycle"])
    return [cyc.color_at(i) for i in range(n)]


def _is_color_sequence(obj: Any) -> bool:
    if obj is None or isinstance(obj, str):
        return False
    if isinstance(obj, (tuple, list, np.ndarray)):
        if len(obj) == 0:
            return False
        if len(obj) in (3, 4) and all(
            isinstance(v, (int, float, np.number)) for v in obj
        ):
            return False
        return True
    return False


def _normalize_groups(dataset: Any) -> tuple[list[np.ndarray], list[str] | None]:
    if hasattr(dataset, "columns") and hasattr(dataset, "to_numpy"):
        labels = [str(c) for c in dataset.columns]
        arr = np.asarray(dataset.to_numpy(), dtype=np.float64)
        if arr.ndim == 2:
            return [arr[:, i].ravel() for i in range(arr.shape[1])], labels
        return [arr.ravel()], labels
    if isinstance(dataset, Mapping):
        labels = [str(k) for k in dataset.keys()]
        groups = [np.asarray(v, dtype=np.float64).ravel() for v in dataset.values()]
        return groups, labels
    if isinstance(dataset, np.ndarray) and dataset.ndim == 2:
        return [
            np.asarray(dataset[:, i], dtype=np.float64).ravel()
            for i in range(dataset.shape[1])
        ], None
    if is_sequence_of_sequences(dataset):
        return [np.asarray(g, dtype=np.float64).ravel() for g in dataset], None
    return [np.asarray(dataset, dtype=np.float64).ravel()], None


def _gaussian_kde(
    values: np.ndarray,
    grid: np.ndarray,
    bandwidth: float | str | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-NumPy Gaussian KDE with Silverman/Scott bandwidth and optional weights."""
    raw = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(raw)
    arr = raw[mask]
    n = arr.size
    if n == 0 or grid.size == 0:
        return np.zeros_like(grid, dtype=np.float64)

    if weights is not None:
        w_raw = np.asarray(weights, dtype=np.float64).ravel()
        if w_raw.size != raw.size:
            raise ValueError(
                f"weights length ({w_raw.size}) != values length ({raw.size})"
            )
        w = np.maximum(0.0, w_raw[mask])
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            w = np.full(n, 1.0 / float(n), dtype=np.float64)
        else:
            w = w / w_sum
        n_eff = float(1.0 / max(1e-12, float(np.sum(w * w))))
    else:
        w = None
        n_eff = float(n)

    if n == 1:
        bw = (
            float(bandwidth)
            if isinstance(bandwidth, (int, float, np.number)) and bandwidth > 0.0
            else 1.0
        )
        z = (grid - arr[0]) / bw
        return np.exp(-0.5 * z * z) / (bw * math.sqrt(2.0 * math.pi))

    if w is not None:
        mean = float(np.sum(w * arr))
        var = float(np.sum(w * (arr - mean) ** 2))
        std = math.sqrt(max(0.0, var))
    else:
        std = float(np.std(arr, ddof=1))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr = float(q75 - q25) / 1.34
    scale = min(std, iqr) if (iqr > 0.0 and std > 0.0) else max(std, iqr)
    if scale <= 1e-12:
        span = max(1e-3, float(np.ptp(arr)))
        scale = span * 0.25

    if isinstance(bandwidth, str):
        kind = bandwidth.strip().lower()
        if kind == "scott":
            bw = max(1e-6, (std if std > 1e-12 else scale) * (n_eff**-0.2))
        elif kind == "silverman":
            bw = max(1e-6, 0.9 * scale * (n_eff**-0.2))
        else:
            raise ValueError(
                f"Unknown bw_method {bandwidth!r}; expected 'scott', 'silverman', or float"
            )
    elif bandwidth is not None:
        bw_num = float(bandwidth)
        if bw_num <= 0.0:
            raise ValueError(f"bw_method must be positive, got {bandwidth!r}")
        bw = max(1e-6, bw_num * (std if std > 1e-12 else scale))
    else:
        bw = max(1e-6, 0.9 * scale * (n_eff**-0.2))

    density = np.zeros(grid.size, dtype=np.float64)
    norm_factor = 1.0 / (bw * math.sqrt(2.0 * math.pi))
    chunk_size = 4096
    for start in range(0, n, chunk_size):
        chunk = arr[start : start + chunk_size]
        diff = (grid[:, None] - chunk[None, :]) / bw
        kern = np.exp(-0.5 * diff * diff)
        if w is not None:
            density += kern @ w[start : start + chunk_size]
        else:
            density += np.sum(kern, axis=1) / float(n)
    return density * norm_factor


def _step_vertices(
    a: np.ndarray, b: np.ndarray, where: str
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact polyline vertices for `'pre'`, `'mid'`, or `'post'` step curves."""
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n == 1:
        return a.copy(), b.copy()

    mode = str(where).strip().lower()
    if mode in ("pre", "steps-pre"):
        sa = np.repeat(a, 2)[:-1]
        sb = np.empty(2 * n - 1, dtype=np.float64)
        sb[0::2] = b
        sb[1::2] = b[1:]
        return sa, sb
    if mode in ("post", "steps-post", "steps"):
        sa = np.empty(2 * n - 1, dtype=np.float64)
        sa[0::2] = a
        sa[1::2] = a[1:]
        sb = np.repeat(b, 2)[:-1]
        return sa, sb
    if mode in ("mid", "steps-mid"):
        mids = 0.5 * (a[:-1] + a[1:])
        sa = np.empty(2 * n, dtype=np.float64)
        sa[0] = a[0]
        sa[1:-1:2] = mids
        sa[2:-1:2] = mids
        sa[-1] = a[-1]
        sb = np.repeat(b, 2)
        return sa, sb
    raise ValueError(f"where must be 'pre', 'mid', or 'post', got {where!r}")


def _quad_bezier_pts(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 24,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(4, int(steps)))
    omt = 1.0 - t
    xs = omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0]
    ys = omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1]
    return np.column_stack([xs, ys])


def _arc_pts(r: float, theta0: float, theta1: float, min_steps: int = 8) -> np.ndarray:
    span = abs(theta1 - theta0)
    steps = max(int(min_steps), int(math.ceil(span / 0.06)) + 1)
    th = np.linspace(theta0, theta1, steps)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def _annular_sector_poly(
    r_inner: float,
    r_outer: float,
    theta0: float,
    theta1: float,
    min_steps: int = 8,
) -> np.ndarray:
    outer = _arc_pts(r_outer, theta0, theta1, min_steps=min_steps)
    inner = _arc_pts(r_inner, theta1, theta0, min_steps=min_steps)
    return np.vstack([outer, inner])


def _normalize_twin_layout_entry(
    host: Mapping[str, Any],
    twin: Mapping[str, Any],
    default_kind: str,
) -> dict[str, Any]:
    """Build an AxesLayout-compatible dict for a `TwinAxisLayout` entry."""
    if twin.get("x_bounds") is not None and twin.get("y_bounds") is not None:
        out = dict(twin)
        if out.get("plot_box") is None and host.get("plot_box") is not None:
            out["plot_box"] = host["plot_box"]
        return out

    kind_raw = str(twin.get("kind") or default_kind).strip().lower()
    side_raw = str(twin.get("side") or "").strip().lower()
    is_twin_y = kind_raw in ("twiny", "twin_y", "y") or (
        kind_raw == "" and side_raw in ("top", "bottom")
    )
    twin_bounds = twin.get("bounds")
    host_xb = host.get("x_bounds")
    host_yb = host.get("y_bounds")
    if is_twin_y:
        xb = twin_bounds if twin_bounds is not None else host_xb
        yb = host_yb
    else:
        xb = host_xb
        yb = twin_bounds if twin_bounds is not None else host_yb
    return {
        "axes_id": twin.get("axes_id"),
        "plot_box": twin.get("plot_box") or host.get("plot_box"),
        "x_bounds": xb,
        "y_bounds": yb,
    }


def _find_axes_layout_entry(ax: Any) -> dict[str, Any] | None:
    """Locate the layout entry for `ax` across top-level axes, twins, panels, and insets."""
    try:
        layout = json.loads(ax._handle.layout_json())
    except Exception:
        return None

    target_id = int(ax._id)

    def _search(entry: Mapping[str, Any]) -> dict[str, Any] | None:
        if int(entry.get("axes_id", -1)) == target_id:
            return dict(entry)
        for key, default_kind in (("twin_x", "TwinX"), ("twin_y", "TwinY")):
            twin = entry.get(key)
            if isinstance(twin, Mapping):
                if int(twin.get("axes_id", -1)) == target_id:
                    return _normalize_twin_layout_entry(entry, twin, default_kind)
                found = _search(twin)
                if found is not None:
                    return found
        for twin in entry.get("extra_twins") or ():
            if isinstance(twin, Mapping):
                if int(twin.get("axes_id", -1)) == target_id:
                    return _normalize_twin_layout_entry(entry, twin, "TwinX")
                found = _search(twin)
                if found is not None:
                    return found
        for key in ("panels", "insets"):
            for child in entry.get(key) or ():
                if isinstance(child, Mapping):
                    sub = child.get("axes", child)
                    if isinstance(sub, Mapping):
                        found = _search(sub)
                        if found is not None:
                            return found
        return None

    for entry in layout.get("axes") or ():
        if isinstance(entry, Mapping):
            found = _search(entry)
            if found is not None:
                return found
    return None


def _find_axes_bounds_from_layout(
    ax: Any,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    found = _find_axes_layout_entry(ax)
    if found is None:
        return None
    xb = found.get("x_bounds")
    yb = found.get("y_bounds")
    if xb is not None and yb is not None:
        return (float(xb[0]), float(xb[1])), (float(yb[0]), float(yb[1]))
    return None


def _normalize_positions(coords: np.ndarray, target_radius: float = 0.85) -> np.ndarray:
    if coords.shape[0] == 0:
        return coords
    if coords.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float64)
    c = coords.astype(np.float64, copy=True)
    center = 0.5 * (np.min(c, axis=0) + np.max(c, axis=0))
    c -= center
    max_abs = float(np.max(np.abs(c)))
    if max_abs > 1e-12:
        c *= target_radius / max_abs
    return c


# ---------------------------------------------------------------------------
# 1. 1D/2D Axis-Swapped & Statistical Variants
# ---------------------------------------------------------------------------


def step(
    ax: Any,
    x: Any,
    y: Any = None,
    where: str = "pre",
    **kwargs: Any,
) -> Any:
    """Plot a step line with exact `'pre'`, `'mid'`, or `'post'` vertices."""
    if y is None:
        y_arr = np.asarray(x, dtype=np.float64).ravel()
        x_arr = np.arange(y_arr.size, dtype=np.float64)
    else:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"step() x length ({x_arr.size}) != y length ({y_arr.size})")
    if x_arr.size == 0:
        return ax

    kwargs.pop("step", None)
    kwargs.pop("drawstyle", None)
    label = kwargs.pop("label", None)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    first = True
    for s_idx, e_idx in _finite_runs(valid):
        sx, sy = _step_vertices(x_arr[s_idx:e_idx], y_arr[s_idx:e_idx], where)
        ax.plot(sx, sy, label=label if first else None, **kwargs)
        first = False
    return ax


def stepx(
    ax: Any,
    y: Any,
    x: Any = None,
    where: str = "pre",
    **kwargs: Any,
) -> Any:
    """Plot an axis-swapped step line with steps along `y` (`'pre'`, `'mid'`, `'post'`)."""
    if x is None:
        x_arr = np.asarray(y, dtype=np.float64).ravel()
        y_arr = np.arange(x_arr.size, dtype=np.float64)
    else:
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        x_arr = np.asarray(x, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"stepx() y length ({y_arr.size}) != x length ({x_arr.size})")
    if y_arr.size == 0:
        return ax

    kwargs.pop("step", None)
    kwargs.pop("drawstyle", None)
    label = kwargs.pop("label", None)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    first = True
    for s_idx, e_idx in _finite_runs(valid):
        sy, sx = _step_vertices(y_arr[s_idx:e_idx], x_arr[s_idx:e_idx], where)
        ax.plot(sx, sy, label=label if first else None, **kwargs)
        first = False
    return ax


def fill_betweenx(
    ax: Any,
    y: Any,
    x1: Any,
    x2: Any = 0.0,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    **kwargs: Any,
) -> Any:
    """Fill the horizontal area between curves `(x1, y)` and `(x2, y)`, skipping NaNs."""
    y_raw = np.asarray(y, dtype=np.float64).ravel()
    if y_raw.size == 0:
        return ax
    x1_b, x2_b, y_b = np.broadcast_arrays(
        np.asarray(x1, dtype=np.float64),
        np.asarray(x2, dtype=np.float64),
        y_raw,
    )
    x1_arr = x1_b.ravel()
    x2_arr = x2_b.ravel()
    y_arr = y_b.ravel()

    color = kwargs.pop("color", None)
    facecolor = kwargs.pop("facecolor", None)
    edgecolor = kwargs.pop("edgecolor", None)
    edgewidth = kwargs.pop("edgewidth", kwargs.pop("linewidth", kwargs.pop("lw", None)))
    alpha = float(kwargs.pop("alpha", 0.35))
    label = kwargs.pop("label", None)
    hatch = kwargs.pop("hatch", None)

    fill_col = (
        facecolor
        if facecolor is not None
        else (color if color is not None else Cycle(rc["cycle"]).color_at(0))
    )
    ec = edgecolor if edgecolor is not None else "none"
    ew = float(edgewidth) if edgewidth is not None else (0.0 if ec == "none" else 0.8)

    valid = np.isfinite(y_arr) & np.isfinite(x1_arr) & np.isfinite(x2_arr)
    if where is not None:
        w_mask = np.broadcast_to(np.asarray(where, dtype=bool), y_b.shape).ravel()
        valid = valid & w_mask

    runs = _finite_runs(valid)
    labeled = False

    def _emit_poly(yr: np.ndarray, x1r: np.ndarray, x2r: np.ndarray, col: str) -> None:
        nonlocal labeled
        poly = np.vstack(
            [
                np.column_stack([x1r, yr]),
                np.column_stack([x2r[::-1], yr[::-1]]),
            ]
        )
        ax.add_polygon(
            poly,
            facecolor=col,
            edgecolor=ec,
            edgewidth=ew,
            alpha=alpha,
            hatch=hatch,
        )
        if label is not None and not labeled:
            if ec != "none" and ew > 0.0:
                ax.plot(x1r, yr, color=ec, linewidth=ew, alpha=alpha, label=label)
            else:
                ax.plot(
                    x1r[:1], yr[:1], color=col, linewidth=0.0, alpha=0.0, label=label
                )
            labeled = True

    if negpos:
        pos_col = str(poscolor) if poscolor is not None else "#d62728"
        neg_col = str(negcolor) if negcolor is not None else "#1f77b4"
        for s_idx, e_idx in runs:
            if e_idx - s_idx < 2:
                continue
            pos_segs, neg_segs = _split_negpos_runs(
                y_arr[s_idx:e_idx], x1_arr[s_idx:e_idx], x2_arr[s_idx:e_idx]
            )
            for yr, x1r, x2r in pos_segs:
                _emit_poly(yr, x1r, x2r, pos_col)
            for yr, x1r, x2r in neg_segs:
                _emit_poly(yr, x1r, x2r, neg_col)
    else:
        for s_idx, e_idx in runs:
            if e_idx - s_idx < 2:
                continue
            _emit_poly(
                y_arr[s_idx:e_idx], x1_arr[s_idx:e_idx], x2_arr[s_idx:e_idx], fill_col
            )
    return ax


def hlines(
    ax: Any,
    y: Any,
    xmin: Any,
    xmax: Any,
    colors: Any = None,
    color: Any = None,
    linestyles: str | Sequence[str] = "solid",
    lw: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    linewidth: float | None = None,
    linestyle: str | Sequence[str] | None = None,
    ls: str | Sequence[str] | None = None,
) -> Any:
    """Plot horizontal line segments at each `y` from `xmin` to `xmax`."""
    yb, x0b, x1b = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64),
        np.asarray(xmin, dtype=np.float64),
        np.asarray(xmax, dtype=np.float64),
    )
    y_arr, x0_arr, x1_arr = yb.ravel(), x0b.ravel(), x1b.ravel()
    n = y_arr.size
    if n == 0:
        return ax

    where_mask = (
        np.broadcast_to(np.asarray(where, dtype=bool), yb.shape).ravel()
        if where is not None
        else None
    )

    if negpos:
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"
        if np.any(x1_arr < x0_arr):
            is_neg = x1_arr < x0_arr
        elif np.ptp(x0_arr) == 0.0 and np.ptp(x1_arr) == 0.0 and np.any(y_arr < 0.0):
            is_neg = y_arr < 0.0
        else:
            is_neg = np.zeros(n, dtype=bool)
        col_list = [neg_c if bool(is_neg[i]) else pos_c for i in range(n)]
    elif _is_color_sequence(colors):
        col_list = _pick_colors(n, colors=colors)
    else:
        single = (
            colors
            if colors is not None
            else (color if color is not None else Cycle(rc["cycle"]).color_at(0))
        )
        col_list = [str(single)] * n

    eff_ls = (
        linestyle if linestyle is not None else (ls if ls is not None else linestyles)
    )
    if isinstance(eff_ls, str):
        ls_list = [eff_ls] * n
    else:
        seq = list(eff_ls)
        ls_list = [str(seq[i % len(seq)]) for i in range(n)] if seq else ["solid"] * n
    eff_lw = float(linewidth) if linewidth is not None else float(lw)

    first = True
    for i in range(n):
        if where_mask is not None and not bool(where_mask[i]):
            continue
        yi, x0, x1 = float(y_arr[i]), float(x0_arr[i]), float(x1_arr[i])
        if not (math.isfinite(yi) and math.isfinite(x0) and math.isfinite(x1)):
            continue
        ax.plot(
            [x0, x1],
            [yi, yi],
            color=col_list[i],
            linestyle=ls_list[i],
            linewidth=eff_lw,
            alpha=float(alpha),
            label=label if first else None,
        )
        first = False
    return ax


def vlines(
    ax: Any,
    x: Any,
    ymin: Any,
    ymax: Any,
    colors: Any = None,
    color: Any = None,
    linestyles: str | Sequence[str] = "solid",
    lw: float = 1.2,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    linewidth: float | None = None,
    linestyle: str | Sequence[str] | None = None,
    ls: str | Sequence[str] | None = None,
) -> Any:
    """Plot vertical line segments at each `x` from `ymin` to `ymax`."""
    xb, y0b, y1b = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(ymin, dtype=np.float64),
        np.asarray(ymax, dtype=np.float64),
    )
    x_arr, y0_arr, y1_arr = xb.ravel(), y0b.ravel(), y1b.ravel()
    n = x_arr.size
    if n == 0:
        return ax

    where_mask = (
        np.broadcast_to(np.asarray(where, dtype=bool), xb.shape).ravel()
        if where is not None
        else None
    )

    if negpos:
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"
        if np.any(y1_arr < y0_arr):
            is_neg = y1_arr < y0_arr
        elif np.ptp(y0_arr) == 0.0 and np.ptp(y1_arr) == 0.0 and np.any(x_arr < 0.0):
            is_neg = x_arr < 0.0
        else:
            is_neg = np.zeros(n, dtype=bool)
        col_list = [neg_c if bool(is_neg[i]) else pos_c for i in range(n)]
    elif _is_color_sequence(colors):
        col_list = _pick_colors(n, colors=colors)
    else:
        single = (
            colors
            if colors is not None
            else (color if color is not None else Cycle(rc["cycle"]).color_at(0))
        )
        col_list = [str(single)] * n

    eff_ls = (
        linestyle if linestyle is not None else (ls if ls is not None else linestyles)
    )
    if isinstance(eff_ls, str):
        ls_list = [eff_ls] * n
    else:
        seq = list(eff_ls)
        ls_list = [str(seq[i % len(seq)]) for i in range(n)] if seq else ["solid"] * n
    eff_lw = float(linewidth) if linewidth is not None else float(lw)

    first = True
    for i in range(n):
        if where_mask is not None and not bool(where_mask[i]):
            continue
        xi, y0, y1 = float(x_arr[i]), float(y0_arr[i]), float(y1_arr[i])
        if not (math.isfinite(xi) and math.isfinite(y0) and math.isfinite(y1)):
            continue
        ax.plot(
            [xi, xi],
            [y0, y1],
            color=col_list[i],
            linestyle=ls_list[i],
            linewidth=eff_lw,
            alpha=float(alpha),
            label=label if first else None,
        )
        first = False
    return ax


def lollipop(
    ax: Any,
    x: Any,
    y: Any = None,
    baseline: float = 0.0,
    color: Any = None,
    linecolor: str | None = "#22252A",
    marker: str = "o",
    markersize: float = 5.6,
    linewidth: float = 0.95,
    label: Any = None,
    horizontal: bool = False,
    *,
    stemcolor: str | None = None,
    stemwidth: float | None = None,
    edgecolor: str | None = None,
    ec: str | None = None,
    edgewidth: float | None = None,
    linestyle: str = "solid",
    ls: str | None = None,
    width: float = 0.72,
) -> Any:
    """Plot a lollipop chart (crisp stems from `baseline` + head markers), supporting 1D, 2D, and DataFrames."""
    eff_lw = float(stemwidth) if stemwidth is not None else float(linewidth)
    eff_ls = str(ls) if ls is not None else str(linestyle)
    eff_ec = edgecolor if edgecolor is not None else ec
    eff_ew = (
        float(edgewidth)
        if edgewidth is not None
        else (
            0.8
            if (eff_ec is not None and str(eff_ec).strip().lower() != "none")
            else 0.0
        )
    )
    explicit_stem_col = stemcolor if stemcolor is not None else linecolor
    base = float(baseline)
    ms_area = float(markersize) ** 2

    def _next_cycle_spec() -> str:
        idx = int(getattr(ax, "_lollipop_cycle_idx", 0))
        ax._lollipop_cycle_idx = idx + 1
        return f"C{idx}"

    def _emit_single(
        pos_arr: np.ndarray,
        val_arr: np.ndarray,
        m_col: str | None,
        s_lbl: str | None,
        draw_base: bool,
    ) -> None:
        mask = np.isfinite(pos_arr) & np.isfinite(val_arr)
        p = pos_arr[mask]
        v = val_arr[mask]
        if p.size == 0:
            return
        head_col = m_col if m_col is not None else _next_cycle_spec()
        stem_col = explicit_stem_col if explicit_stem_col is not None else head_col
        if horizontal:
            if draw_base and math.isfinite(base) and base != 0.0:
                ax.axvline(base, color="#7a8288", linewidth=0.75, alpha=0.65)
            hlines(ax, p, base, v, color=stem_col, lw=eff_lw, linestyle=eff_ls)
            ax.scatter(
                v,
                p,
                s=ms_area,
                color=head_col,
                marker=marker,
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=s_lbl,
            )
        else:
            if draw_base and math.isfinite(base) and base != 0.0:
                ax.axhline(base, color="#7a8288", linewidth=0.75, alpha=0.65)
            vlines(ax, p, base, v, color=stem_col, lw=eff_lw, linestyle=eff_ls)
            ax.scatter(
                p,
                v,
                s=ms_area,
                color=head_col,
                marker=marker,
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=s_lbl,
            )

    tick_labels: list[str] | None = None
    axis_label: str | None = None
    col_labels: list[str | None] | None = None
    arr_2d: np.ndarray | None = None
    base_pos: np.ndarray | None = None

    if y is None:
        if hasattr(x, "columns") and hasattr(x, "to_numpy"):
            arr_2d = np.asarray(x.to_numpy(), dtype=np.float64)
            if arr_2d.ndim == 1:
                arr_2d = arr_2d[:, None]
            idx_obj = getattr(x, "index", None)
            if idx_obj is not None:
                base_pos_raw, cat_lbls, _ = to_numeric_or_categorical(idx_obj)
                base_pos = np.asarray(base_pos_raw, dtype=np.float64).ravel()
                if cat_lbls is not None:
                    tick_labels = [str(lbl) for lbl in cat_lbls]
                idx_name = getattr(idx_obj, "name", None)
                if idx_name is not None and str(idx_name) != "":
                    axis_label = str(idx_name)
            else:
                base_pos = np.arange(arr_2d.shape[0], dtype=np.float64)
            col_labels = [str(c) for c in x.columns]
        elif hasattr(x, "index") and hasattr(x, "to_numpy"):
            vals = np.asarray(x.to_numpy(), dtype=np.float64).ravel()
            base_pos_raw, cat_lbls, _ = to_numeric_or_categorical(x.index)
            pos = np.asarray(base_pos_raw, dtype=np.float64).ravel()
            if cat_lbls is not None:
                tick_labels = [str(lbl) for lbl in cat_lbls]
            idx_name = getattr(x.index, "name", None)
            if idx_name is not None and str(idx_name) != "":
                axis_label = str(idx_name)
            _emit_single(
                pos,
                vals,
                str(color) if isinstance(color, str) else None,
                str(label) if label is not None else None,
                True,
            )
            if tick_labels is not None:
                if horizontal:
                    ax.format(yticks=pos.tolist(), yticklabels=tick_labels)
                else:
                    ax.format(xticks=pos.tolist(), xticklabels=tick_labels)
            if axis_label is not None:
                if horizontal:
                    ax.format(ylabel=axis_label)
                else:
                    ax.format(xlabel=axis_label)
            return ax
        else:
            raw_arr = np.asarray(x, dtype=np.float64)
            if raw_arr.ndim == 2:
                arr_2d = raw_arr
                base_pos = np.arange(arr_2d.shape[0], dtype=np.float64)
            else:
                vals = raw_arr.ravel()
                pos = np.arange(vals.size, dtype=np.float64)
                _emit_single(
                    pos,
                    vals,
                    str(color) if isinstance(color, str) else None,
                    str(label) if label is not None else None,
                    True,
                )
                return ax
    else:
        y_is_df = hasattr(y, "columns") and hasattr(y, "to_numpy")
        y_arr = np.asarray(y.to_numpy() if y_is_df else y, dtype=np.float64)
        pos_raw, cat_lbls, _ = to_numeric_or_categorical(x)
        pos = np.asarray(pos_raw, dtype=np.float64).ravel()
        if cat_lbls is not None:
            tick_labels = [str(lbl) for lbl in cat_lbls]
        if y_arr.ndim == 2:
            arr_2d = y_arr
            base_pos = pos
            if y_is_df:
                col_labels = [str(c) for c in y.columns]
        else:
            vals = y_arr.ravel()
            if pos.size != vals.size:
                raise ValueError(
                    f"lollipop() length mismatch: {pos.size} vs {vals.size}"
                )
            _emit_single(
                pos,
                vals,
                str(color) if isinstance(color, str) else None,
                str(label) if label is not None else None,
                True,
            )
            if tick_labels is not None:
                if horizontal:
                    ax.format(yticks=pos.tolist(), yticklabels=tick_labels)
                else:
                    ax.format(xticks=pos.tolist(), xticklabels=tick_labels)
            return ax

    assert arr_2d is not None and base_pos is not None
    n_rows, n_cols = arr_2d.shape
    if base_pos.size != n_rows:
        raise ValueError(f"lollipop() row length mismatch: {base_pos.size} vs {n_rows}")
    if n_rows == 0 or n_cols == 0:
        return ax

    if n_cols > 1:
        sorted_pos = np.sort(base_pos[np.isfinite(base_pos)])
        diffs = np.diff(sorted_pos)
        pos_diffs = diffs[diffs > 1e-12]
        min_step = float(np.min(pos_diffs)) if pos_diffs.size > 0 else 1.0
        offsets, _ = compute_dodged_offsets(n_cols, float(width) * min_step)
    else:
        offsets = [0.0]

    color_seq: list[str] | None = None
    fixed_color: str | None = None
    if isinstance(color, str):
        fixed_color = color
    elif _is_color_sequence(color):
        color_seq = [str(c) for c in color]

    lbl_seq: list[str | None]
    if isinstance(label, (list, tuple)):
        lbl_seq = [str(l) if l is not None else None for l in label]
    elif label is not None:
        lbl_seq = [str(label)] + [None] * (n_cols - 1)
    elif col_labels is not None:
        lbl_seq = col_labels
    else:
        lbl_seq = [None] * n_cols

    for j in range(n_cols):
        if fixed_color is not None:
            col_j: str | None = fixed_color
        elif color_seq is not None and color_seq:
            col_j = color_seq[j % len(color_seq)]
        else:
            col_j = None
        lbl_j = lbl_seq[j] if j < len(lbl_seq) else None
        _emit_single(base_pos + offsets[j], arr_2d[:, j], col_j, lbl_j, j == 0)

    if tick_labels is not None:
        if horizontal:
            ax.format(yticks=base_pos.tolist(), yticklabels=tick_labels)
        else:
            ax.format(xticks=base_pos.tolist(), xticklabels=tick_labels)
    if axis_label is not None:
        if horizontal:
            ax.format(ylabel=axis_label)
        else:
            ax.format(xlabel=axis_label)
    return ax


def lollipoph(
    ax: Any,
    y: Any,
    x: Any = None,
    baseline: float = 0.0,
    color: Any = None,
    linecolor: str | None = "#22252A",
    marker: str = "o",
    markersize: float = 5.6,
    linewidth: float = 1.0,
    label: Any = None,
    **kwargs: Any,
) -> Any:
    """Plot a horizontal lollipop chart (`lollipop(..., horizontal=True)`)."""
    kwargs.pop("horizontal", None)
    return lollipop(
        ax,
        y,
        x,
        baseline=baseline,
        color=color,
        linecolor=linecolor,
        marker=marker,
        markersize=markersize,
        linewidth=linewidth,
        label=label,
        horizontal=True,
        **kwargs,
    )


def _normalize_feature_groups(feature_values: Any, n_groups: int) -> list[np.ndarray]:
    if hasattr(feature_values, "to_numpy"):
        fv = np.asarray(feature_values.to_numpy(), dtype=np.float64)
        if fv.ndim == 2:
            return [fv[:, i].ravel() for i in range(fv.shape[1])]
        return [fv.ravel()]
    if isinstance(feature_values, Mapping):
        return [
            np.asarray(v, dtype=np.float64).ravel() for v in feature_values.values()
        ]
    if isinstance(feature_values, (list, tuple)) and is_sequence_of_sequences(
        feature_values
    ):
        return [np.asarray(g, dtype=np.float64).ravel() for g in feature_values]
    fv_arr = np.asarray(feature_values, dtype=np.float64)
    if fv_arr.ndim == 2:
        if fv_arr.shape[1] == n_groups:
            return [fv_arr[:, i].ravel() for i in range(fv_arr.shape[1])]
        if fv_arr.shape[0] == n_groups:
            return [fv_arr[i, :].ravel() for i in range(fv_arr.shape[0])]
        return [fv_arr[:, i].ravel() for i in range(fv_arr.shape[1])]
    if n_groups == 1:
        return [fv_arr.ravel()]
    raise ValueError("feature_values shape does not match dataset groups")


def beeswarm(
    ax: Any,
    dataset: Any,
    positions: Any = None,
    labels: Sequence[str] | None = None,
    orientation: str | None = None,
    colors: Any = None,
    s: float = 22.0,
    width: float = 0.72,
    alpha: float = 0.85,
    seed: int = 0,
    *,
    levels: Any = None,
    orient: str | None = None,
    vertical: bool | None = None,
    ss: float | None = None,
    feature_values: Any = None,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool | str | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    sort: bool | None = None,
    max_display: int | None = None,
    zero_line: bool = False,
    edgecolor: Any = None,
    ec: Any = None,
    linewidth: float | None = None,
    lw: float | None = None,
    edgewidth: float | None = None,
    facecolor: Any = None,
    fc: Any = None,
    color: Any = None,
) -> Any:
    """Plot a deterministic Clarke-Eklund beeswarm or SHAP-style feature-colored beeswarm."""
    eff_s = float(ss) if ss is not None else float(s)
    eff_colors = (
        colors
        if colors is not None
        else (facecolor if facecolor is not None else (fc if fc is not None else color))
    )
    eff_ec = edgecolor if ec is None else ec
    raw_ew = (
        edgewidth
        if edgewidth is not None
        else (linewidth if linewidth is not None else lw)
    )
    eff_ew = (
        float(raw_ew) if raw_ew is not None else (0.6 if eff_ec is not None else 0.0)
    )

    groups, auto_labels = _normalize_groups(dataset)
    if labels is None:
        labels = auto_labels
    n_groups = len(groups)
    if n_groups == 0:
        return ax

    is_2d_input = (isinstance(dataset, np.ndarray) and dataset.ndim == 2) or (
        hasattr(dataset, "columns") and hasattr(dataset, "to_numpy")
    )
    shap_mode = feature_values is not None or (
        is_2d_input and (cmap is not None or colorbar is not None)
    )

    fv_groups: list[np.ndarray] | None = None
    if shap_mode:
        if feature_values is not None:
            fv_groups = _normalize_feature_groups(feature_values, n_groups)
            if len(fv_groups) != n_groups:
                raise ValueError(
                    f"feature_values group count ({len(fv_groups)}) != dataset group count ({n_groups})"
                )
        else:
            fv_groups = [g.copy() for g in groups]

    # Resolve positional `positions` vs `levels` (either as kwarg or 2nd positional arg).
    raw_levels: Any = levels
    pos_arg: Any = None
    if levels is not None:
        pos_arg = positions
    elif positions is not None:
        pos_arr = np.asarray(positions)
        if (
            is_2d_input
            and pos_arr.ndim == 2
            and pos_arr.shape == np.asarray(dataset).shape
        ):
            raw_levels = positions
        elif (
            pos_arr.ndim == 1
            and n_groups == 1
            and pos_arr.size == groups[0].size
            and pos_arr.size != 1
        ):
            raw_levels = positions
        else:
            pos_arg = positions

    has_explicit_positions = (raw_levels is not None) or (pos_arg is not None)

    if raw_levels is not None:
        lvl_arr = np.asarray(raw_levels, dtype=np.float64)
        if (
            is_2d_input
            and lvl_arr.ndim == 2
            and lvl_arr.shape == np.asarray(dataset).shape
        ):
            # Check if each column has a constant finite level (standard UltraPlot 2D levels array).
            col_levels: list[float] = []
            uniform_cols = True
            for j in range(lvl_arr.shape[1]):
                col_fin = lvl_arr[:, j][np.isfinite(lvl_arr[:, j])]
                uniq = np.unique(col_fin)
                if uniq.size == 1:
                    col_levels.append(float(uniq[0]))
                else:
                    uniform_cols = False
                    break
            if uniform_cols and len(col_levels) == n_groups:
                pos_raw = col_levels
            else:
                flat_d = np.concatenate(groups)
                flat_l = (
                    lvl_arr.T.ravel()
                    if lvl_arr.shape[1] == n_groups
                    else lvl_arr.ravel()
                )
                uniq_lvls = np.unique(flat_l[np.isfinite(flat_l)])
                groups = [flat_d[flat_l == u] for u in uniq_lvls]
                if fv_groups is not None:
                    flat_fv = np.concatenate(fv_groups)
                    fv_groups = [flat_fv[flat_l == u] for u in uniq_lvls]
                n_groups = len(groups)
                pos_raw = [float(u) for u in uniq_lvls]
        elif (
            lvl_arr.ndim == 1
            and lvl_arr.size == n_groups
            and not (n_groups == 1 and groups[0].size > 1)
        ):
            pos_raw = [float(v) for v in lvl_arr]
        else:
            flat_d = np.concatenate(groups)
            flat_l = lvl_arr.ravel()
            if flat_l.size != flat_d.size:
                raise ValueError(
                    f"levels size ({flat_l.size}) != dataset size ({flat_d.size})"
                )
            uniq_lvls = np.unique(flat_l[np.isfinite(flat_l)])
            groups = [flat_d[flat_l == u] for u in uniq_lvls]
            if fv_groups is not None:
                flat_fv = np.concatenate(fv_groups)
                fv_groups = [flat_fv[flat_l == u] for u in uniq_lvls]
            n_groups = len(groups)
            pos_raw = [float(u) for u in uniq_lvls]
    elif pos_arg is not None:
        pos_raw = [float(p) for p in pos_arg]
    else:
        pos_raw = [float(i) for i in range(n_groups)]

    if len(pos_raw) != n_groups:
        raise ValueError(
            f"positions length ({len(pos_raw)}) != number of groups ({n_groups})"
        )

    # Sort / limit features in SHAP mode
    if shap_mode:
        eff_sort = (not has_explicit_positions) if sort is None else bool(sort)
        indices = list(range(n_groups))
        if eff_sort:

            def _importance(idx: int) -> float:
                arr = groups[idx]
                fin = arr[np.isfinite(arr)]
                return float(np.mean(np.abs(fin))) if fin.size > 0 else 0.0

            indices.sort(key=_importance)
        if (
            max_display is not None
            and int(max_display) > 0
            and len(indices) > int(max_display)
        ):
            indices = indices[-int(max_display) :]
        groups = [groups[i] for i in indices]
        if fv_groups is not None:
            fv_groups = [fv_groups[i] for i in indices]
        if labels is not None:
            lbl_src = list(labels)
            labels = [
                str(lbl_src[i]) if i < len(lbl_src) else f"Feature {i}" for i in indices
            ]
        elif is_2d_input and not has_explicit_positions:
            labels = [f"Feature {i}" for i in indices]
        pos_list = (
            [pos_raw[i] for i in indices]
            if has_explicit_positions
            else [float(i) for i in range(len(groups))]
        )
        n_groups = len(groups)
    else:
        pos_list = pos_raw

    finite_masks = [np.isfinite(g) for g in groups]
    finite_all = [g[m] for g, m in zip(groups, finite_masks)]
    non_empty = [g for g in finite_all if g.size > 0]
    if not non_empty:
        return ax

    g_min = min(float(np.min(g)) for g in non_empty)
    g_max = max(float(np.max(g)) for g in non_empty)
    val_span = max(1e-6, g_max - g_min)

    if orientation is not None:
        eff_orient = str(orientation)
    elif orient is not None:
        eff_orient = str(orient)
    elif vertical is not None:
        eff_orient = "v" if vertical else "h"
    else:
        eff_orient = "h"
    is_horiz = eff_orient.strip().lower().startswith("h")
    half_w = max(0.05, 0.5 * float(width))

    # Collision radii in (swarm_offset, data_value) coordinates.
    d_frac = max(0.015, min(0.085, math.sqrt(max(1.0, eff_s)) / 155.0))
    ry = d_frac * val_span * 1.15
    if len(pos_list) > 1:
        pos_span = max(1e-6, max(pos_list) - min(pos_list))
        rx_unit = pos_span / max(1, n_groups - 1)
    else:
        rx_unit = 1.0
    rx = min(half_w * 0.45, max(0.015, d_frac * rx_unit * max(1.3, 0.42 * n_groups)))
    rng = np.random.default_rng(int(seed))

    if shap_mode and zero_line and is_horiz and g_min < 0.0 < g_max:
        ax.axvline(0.0, color="#9CA3AF", linewidth=0.9, linestyle="--", alpha=0.8)

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    palette = _pick_colors(n_groups, colors=eff_colors)

    if shap_mode and fv_groups is not None:
        raw_fv_list: list[np.ndarray] = []
        for g_idx, (m, fv_raw) in enumerate(zip(finite_masks, fv_groups)):
            fv_sub = (
                fv_raw[m]
                if fv_raw.size == m.size
                else np.resize(fv_raw, int(np.count_nonzero(m)))
            )
            raw_fv_list.append(fv_sub)

        fin_parts = [f[np.isfinite(f)] for f in raw_fv_list if np.any(np.isfinite(f))]
        all_fin = np.concatenate(fin_parts) if fin_parts else np.array([0.0, 1.0])
        eff_vmin = float(vmin) if vmin is not None else float(np.min(all_fin))
        eff_vmax = float(vmax) if vmax is not None else float(np.max(all_fin))
        if eff_vmax <= eff_vmin:
            eff_vmax = eff_vmin + 1.0

    native_beeswarm = getattr(_native, "compute_beeswarm_offsets_elliptical", None)
    base_seed = int(seed) & ((1 << 64) - 1)

    for g_idx, (vals, pos, col) in enumerate(zip(finite_all, pos_list, palette)):
        if vals.size == 0:
            continue
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]

        if native_beeswarm is not None:
            placed_off = np.asarray(
                native_beeswarm(
                    np.ascontiguousarray(sorted_vals, dtype=np.float64),
                    float(half_w),
                    float(rx),
                    float(ry),
                    (base_seed + g_idx) & ((1 << 64) - 1),
                ),
                dtype=np.float64,
            )
        else:
            placed_off = np.empty(sorted_vals.size, dtype=np.float64)
            placed_val = np.empty(sorted_vals.size, dtype=np.float64)

            for i in range(sorted_vals.size):
                vi = float(sorted_vals[i])
                if i == 0:
                    best = 0.0
                else:
                    dv = np.abs(placed_val[:i] - vi)
                    near_mask = dv < ry
                    if not np.any(near_mask):
                        best = 0.0
                    else:
                        n_off = placed_off[:i][near_mask]
                        n_dv = dv[near_mask]
                        dy_norm = n_dv / ry
                        rem = np.sqrt(np.maximum(0.0, 1.0 - dy_norm * dy_norm)) * (
                            rx * 1.02
                        )

                        cands: list[float] = [0.0]
                        for oj, rj in zip(n_off, rem):
                            cands.append(float(oj + rj))
                            cands.append(float(oj - rj))

                        # Shuffle order only for tie-breaking determinism via `seed`.
                        side_pref = 1.0 if rng.random() < 0.5 else -1.0
                        cands.sort(
                            key=lambda c: (abs(c), 0 if c * side_pref >= 0 else 1)
                        )

                        best = None
                        for c in cands:
                            if abs(c) > half_w:
                                continue
                            dist2 = ((c - n_off) / rx) ** 2 + (n_dv / ry) ** 2
                            if np.all(dist2 >= 1.0 - 1e-6):
                                best = c
                                break

                        if best is None:
                            grid_c = np.linspace(-half_w, half_w, 25)
                            min_d2 = np.array(
                                [
                                    float(
                                        np.min(
                                            ((c - n_off) / rx) ** 2 + (n_dv / ry) ** 2
                                        )
                                    )
                                    for c in grid_c
                                ]
                            )
                            best = float(grid_c[int(np.argmax(min_d2))])

                placed_off[i] = best
                placed_val[i] = vi

        xs_g = sorted_vals if is_horiz else (pos + placed_off)
        ys_g = (pos + placed_off) if is_horiz else sorted_vals

        if shap_mode and fv_groups is not None:
            fv_sorted = raw_fv_list[g_idx][order]
            c_vals = np.where(
                np.isfinite(fv_sorted), fv_sorted, 0.5 * (eff_vmin + eff_vmax)
            )
            all_x.append(xs_g)
            all_y.append(ys_g)
            all_c.append(c_vals)
        else:
            lbl = (
                str(labels[g_idx])
                if (labels is not None and g_idx < len(labels))
                else None
            )
            ax.scatter(
                xs_g,
                ys_g,
                s=eff_s,
                color=col,
                alpha=float(alpha),
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=lbl,
            )

    if labels is not None:
        lbl_list = [str(l) for l in labels]
        if is_horiz:
            ax.format(yticks=pos_list, yticklabels=lbl_list)
        else:
            ax.format(xticks=pos_list, xticklabels=lbl_list)

    if shap_mode and all_x:
        eff_cmap = cmap if cmap is not None else "BuRd"
        fx = np.concatenate(all_x)
        fy = np.concatenate(all_y)
        fc = np.concatenate(all_c)
        eff_norm = norm
        eff_levels: list[float] | None = None
        if (
            eff_norm is None
            and vmin is None
            and vmax is None
            and eff_vmin < 0.0 < eff_vmax
        ):
            # UltraPlot default diverging auto-discretization for feature-value beeswarm (`BuRd`).
            abs_max = max(abs(eff_vmin), abs(eff_vmax))
            eff_vmin = -abs_max
            eff_vmax = abs_max
            eff_levels = np.linspace(eff_vmin, eff_vmax, 11).tolist()
        mappable = ax.scatter(
            fx,
            fy,
            s=eff_s,
            c=fc,
            cmap=eff_cmap,
            norm=eff_norm,
            levels=eff_levels,
            vmin=eff_vmin,
            vmax=eff_vmax,
            alpha=float(alpha),
            edgecolor=eff_ec,
            edgewidth=eff_ew,
        )
        want_cb = (
            (True if isinstance(colorbar, str) else bool(colorbar))
            if colorbar is not None
            else (colorbar_kw is not None)
        )
        if want_cb:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str):
                cb_kw.setdefault("loc", colorbar)
            if "title" in cb_kw:
                title_val = cb_kw.pop("title")
                if "label" not in cb_kw:
                    cb_kw["label"] = title_val
            if "label" not in cb_kw:
                cb_kw["label"] = (
                    "Feature value" if feature_values is not None else "Value"
                )
            ax.colorbar(mappable, **cb_kw)
        return mappable

    return ax


def ridgeline(
    ax: Any,
    dataset: Any,
    labels: Sequence[str] | None = None,
    overlap: float = 0.65,
    colors: Any = None,
    alpha: float = 0.78,
    edgecolor: Any = "#22252A",
    linewidth: float = 0.9,
    horizontal: bool = False,
    bw: float | None = None,
    *,
    cmap: Any = None,
    facecolor: Any = None,
    fc: Any = None,
    ec: Any = None,
    lw: float | None = None,
    color: Any = None,
    linestyle: str | None = None,
    ls: str | None = None,
    hist: bool = False,
    bins: int | Sequence[float] = 20,
    histtype: str = "stepfilled",
    positions: Sequence[float] | None = None,
    height: float | Sequence[float] | None = None,
    fill: bool = True,
    points: int = 160,
    bw_method: str | float | None = None,
    kde_kw: Mapping[str, Any] | None = None,
    hist_kw: Mapping[str, Any] | None = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> list[Any]:
    """Plot smooth KDE or histogram ridges with categorical or continuous positioning."""
    from .plot_types import _build_colorbar_kw, _eval_norm_array, _resolve_color_mapping

    groups, auto_labels = _normalize_groups(dataset)
    if labels is None:
        labels = auto_labels
    n_groups = len(groups)
    if labels is not None:
        lbl_list = [str(l) for l in labels]
        if len(lbl_list) != n_groups:
            raise ValueError(
                f"Number of labels ({len(lbl_list)}) must match number of distributions ({n_groups})"
            )
    else:
        lbl_list = None

    finite_groups = [g[np.isfinite(g)] for g in groups]
    non_empty = [g for g in finite_groups if g.size > 0]
    if n_groups == 0 or not non_empty:
        raise ValueError("No valid distributions to plot")

    if positions is not None:
        pos_list = [float(p) for p in positions]
        if len(pos_list) != n_groups:
            raise ValueError(
                f"Number of positions ({len(pos_list)}) must match number of distributions ({n_groups})"
            )
        if height is None:
            if n_groups > 1:
                diffs = np.diff(np.sort(np.asarray(pos_list, dtype=np.float64)))
                pos_diffs = diffs[diffs > 0.0]
                auto_h = 0.85 * float(np.min(pos_diffs)) if pos_diffs.size > 0 else 1.0
            else:
                auto_h = 1.0
            heights = [auto_h] * n_groups
        elif isinstance(height, (int, float, np.number)):
            heights = [float(height)] * n_groups
        else:
            heights = [float(h) for h in height]
            if len(heights) != n_groups:
                raise ValueError(
                    f"Number of heights ({len(heights)}) must match number of distributions ({n_groups})"
                )
    else:
        clamped_overlap = min(0.95, max(0.0, float(overlap)))
        step_h = 1.0 - clamped_overlap
        if horizontal:
            pos_list = [float(i) * step_h for i in range(n_groups)]
        else:
            pos_list = [float(n_groups - 1 - i) * step_h for i in range(n_groups)]
        heights = [1.0] * n_groups

    eff_fc = facecolor if facecolor is not None else fc
    eff_ec = edgecolor if ec is None else ec
    eff_lw = float(lw) if lw is not None else float(linewidth)
    eff_ls = linestyle if linestyle is not None else ls

    mappable: Mappable | None = None
    ax_norm: Any = None
    if cmap is not None:
        c_vals = (
            np.asarray(pos_list, dtype=np.float64)
            if positions is not None
            else np.linspace(0.0, 1.0, max(1, n_groups))
        )
        cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = (
            _resolve_color_mapping(
                c_vals,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
            )
        )
        t_vals = _eval_norm_array(c_vals, eff_vmin, eff_vmax, eff_norm)
        palette = [cm.sample(float(tv)) for tv in t_vals]
        mappable = Mappable(
            cm.to_plotato_name(),
            eff_vmin,
            eff_vmax,
            ax._id,
            levels=resolved_levels,
            norm=eff_norm,
        )
        ax._last_mappable = mappable
    elif eff_fc is not None:
        palette = _pick_colors(n_groups, colors=eff_fc)
    elif colors is not None:
        palette = _pick_colors(n_groups, colors=colors)
    elif color is not None:
        palette = _pick_colors(n_groups, colors=color)
    else:
        palette = _pick_colors(n_groups)

    gmin = min(float(np.min(g)) for g in non_empty)
    gmax = max(float(np.max(g)) for g in non_empty)
    span = max(1e-6, gmax - gmin)
    pad = 0.14 * span

    kde_opts = dict(kde_kw) if kde_kw is not None else {}
    eff_points = max(4, int(kde_opts.pop("points", kde_opts.pop("stepsize", points))))
    eff_bw = kde_opts.pop("bw_method", bw_method if bw_method is not None else bw)
    kde_weights = kde_opts.pop("weights", None)
    line_col_override = kde_opts.pop("color", None)
    line_ls = kde_opts.pop("linestyle", kde_opts.pop("ls", eff_ls))
    line_lw = float(kde_opts.pop("linewidth", kde_opts.pop("lw", eff_lw)))

    hist_opts = dict(hist_kw) if hist_kw is not None else {}
    eff_bins = hist_opts.pop("bins", bins)
    eff_histtype = str(hist_opts.pop("histtype", histtype)).strip().lower()

    artists: list[Any] = [None] * n_groups
    draw_order = (
        sorted(range(n_groups), key=lambda idx: (pos_list[idx], idx))
        if horizontal
        else sorted(range(n_groups), key=lambda idx: (-pos_list[idx], idx))
    )

    if hist:
        if isinstance(eff_bins, (int, np.integer)):
            bin_edges = np.linspace(gmin, gmax, max(2, int(eff_bins)) + 1)
        else:
            bin_edges = np.asarray(eff_bins, dtype=np.float64)
        hists: list[np.ndarray] = []
        for g in finite_groups:
            if g.size == 0:
                hists.append(np.zeros(max(1, bin_edges.size - 1), dtype=np.float64))
            else:
                cnt, _ = np.histogram(g, bins=bin_edges, density=True)
                hists.append(np.asarray(cnt, dtype=np.float64))
        max_d = max((float(np.max(h)) for h in hists if h.size > 0), default=0.0)
        if max_d <= 0.0:
            max_d = 1.0

        for i in draw_order:
            base = pos_list[i]
            h_scale = heights[i] / max_d
            vals_i = hists[i] * h_scale
            line_col = (
                line_col_override
                if line_col_override is not None
                else (eff_ec if eff_ec not in (None, "none") else palette[i])
            )
            if eff_histtype == "bar":
                bar_handles: list[Any] = []
                for b_idx in range(vals_i.size):
                    e0 = float(bin_edges[b_idx])
                    e1 = float(bin_edges[b_idx + 1])
                    hv = float(vals_i[b_idx])
                    if horizontal:
                        bar_handles.append(
                            ax.add_rect(
                                (base, e0),
                                hv,
                                e1 - e0,
                                facecolor=palette[i] if fill else "none",
                                edgecolor=line_col,
                                edgewidth=line_lw,
                                alpha=float(alpha),
                            )
                        )
                    else:
                        bar_handles.append(
                            ax.add_rect(
                                (e0, base),
                                e1 - e0,
                                hv,
                                facecolor=palette[i] if fill else "none",
                                edgecolor=line_col,
                                edgewidth=line_lw,
                                alpha=float(alpha),
                            )
                        )
                artists[i] = bar_handles
            else:
                n_b = vals_i.size
                sx = np.empty(2 * n_b + 2, dtype=np.float64)
                sy = np.empty(2 * n_b + 2, dtype=np.float64)
                sx[0] = float(bin_edges[0])
                sy[0] = 0.0
                sx[1:-1:2] = bin_edges[:-1]
                sx[2:-1:2] = bin_edges[1:]
                sy[1:-1:2] = vals_i
                sy[2:-1:2] = vals_i
                sx[-1] = float(bin_edges[-1])
                sy[-1] = 0.0

                if horizontal:
                    if fill and eff_histtype != "step":
                        poly = np.column_stack([base + sy, sx])
                        ax.add_polygon(
                            poly,
                            facecolor=palette[i],
                            edgecolor="none",
                            edgewidth=0.0,
                            alpha=float(alpha),
                        )
                    res = ax.plot(
                        base + sy,
                        sx,
                        color=line_col,
                        linewidth=line_lw,
                        linestyle=line_ls,
                        **kde_opts,
                    )
                else:
                    if fill and eff_histtype != "step":
                        poly = np.column_stack([sx, base + sy])
                        ax.add_polygon(
                            poly,
                            facecolor=palette[i],
                            edgecolor="none",
                            edgewidth=0.0,
                            alpha=float(alpha),
                        )
                    res = ax.plot(
                        sx,
                        base + sy,
                        color=line_col,
                        linewidth=line_lw,
                        linestyle=line_ls,
                        **kde_opts,
                    )
                artists[i] = res
    else:
        grid = np.linspace(gmin - pad, gmax + pad, eff_points)
        densities: list[np.ndarray] = []
        for idx, g in enumerate(finite_groups):
            w_i = None
            if kde_weights is not None:
                w_arr = np.asarray(kde_weights)
                if w_arr.ndim == 2:
                    w_i = w_arr[:, idx] if w_arr.shape[1] == n_groups else w_arr[idx]
                elif (
                    is_sequence_of_sequences(kde_weights)
                    and len(kde_weights) == n_groups
                ):
                    w_i = np.asarray(kde_weights[idx], dtype=np.float64)
                else:
                    w_i = w_arr
            densities.append(_gaussian_kde(g, grid, bandwidth=eff_bw, weights=w_i))
        max_d = max((float(np.max(d)) for d in densities if d.size > 0), default=0.0)
        if max_d <= 0.0:
            max_d = 1.0

        for i in draw_order:
            base = pos_list[i]
            peak = (densities[i] / max_d) * heights[i]
            line_col = (
                line_col_override
                if line_col_override is not None
                else (eff_ec if eff_ec not in (None, "none") else palette[i])
            )
            if horizontal:
                if fill:
                    poly = np.vstack(
                        [
                            np.column_stack([np.full(grid.size, base), grid]),
                            np.column_stack([base + peak[::-1], grid[::-1]]),
                        ]
                    )
                    ax.add_polygon(
                        poly,
                        facecolor=palette[i],
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=float(alpha),
                    )
                res = ax.plot(
                    base + peak,
                    grid,
                    color=line_col,
                    linewidth=line_lw,
                    linestyle=line_ls,
                    **kde_opts,
                )
            else:
                if fill:
                    poly = np.vstack(
                        [
                            np.column_stack([grid, np.full(grid.size, base)]),
                            np.column_stack([grid[::-1], base + peak[::-1]]),
                        ]
                    )
                    ax.add_polygon(
                        poly,
                        facecolor=palette[i],
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=float(alpha),
                    )
                res = ax.plot(
                    grid,
                    base + peak,
                    color=line_col,
                    linewidth=line_lw,
                    linestyle=line_ls,
                    **kde_opts,
                )
            artists[i] = res

    if lbl_list is not None:
        if horizontal:
            ax.format(xticks=pos_list, xticklabels=lbl_list)
        else:
            ax.format(yticks=pos_list, yticklabels=lbl_list)

    if mappable is not None and colorbar:
        cb_kw = _build_colorbar_kw(colorbar_kw, levels=mappable.levels, norm=ax_norm)
        ax.colorbar(mappable, **cb_kw)

    return artists


def ridgelineh(
    ax: Any,
    dataset: Any,
    labels: Sequence[str] | None = None,
    overlap: float = 0.65,
    colors: Any = None,
    alpha: float = 0.78,
    edgecolor: Any = "#22252A",
    linewidth: float = 0.9,
    bw: float | None = None,
    **kwargs: Any,
) -> list[Any]:
    """Plot horizontal stacked KDE or histogram ridges (`ridgeline(..., horizontal=True)`)."""
    return ridgeline(
        ax,
        dataset,
        labels=labels,
        overlap=overlap,
        colors=colors,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=linewidth,
        horizontal=True,
        bw=bw,
        **kwargs,
    )


def bxp(
    ax: Any,
    bxpstats: Sequence[Mapping[str, Any]],
    positions: Sequence[float] | None = None,
    vert: bool = True,
    widths: float | Sequence[float] = 0.5,
    color: Any = None,
    showfliers: bool = True,
) -> Any:
    """Render pre-computed boxplot stat dicts (`med`, `q1`, `q3`, `whislo`, `whishi`, optional `fliers`, `label`)."""
    stats = list(bxpstats)
    n = len(stats)
    if n == 0:
        return ax

    pos_list = (
        [float(p) for p in positions]
        if positions is not None
        else [float(i + 1) for i in range(n)]
    )
    if len(pos_list) != n:
        raise ValueError(f"positions length ({len(pos_list)}) != bxpstats length ({n})")

    if isinstance(widths, (int, float, np.number)):
        w_list = [float(widths)] * n
    else:
        seq = list(widths)
        w_list = [float(seq[i % len(seq)]) for i in range(n)]

    col_list = _pick_colors(n, colors=color)
    tick_labels: list[str] = []
    has_labels = False

    for i, st in enumerate(stats):
        pos = pos_list[i]
        w = max(1e-6, w_list[i])
        col = col_list[i]
        med = float(st["med"])
        q1 = float(st["q1"])
        q3 = float(st["q3"])
        wlo = float(st.get("whislo", q1))
        whi = float(st.get("whishi", q3))
        cap_half = 0.25 * w
        box_span = max(1e-9, abs(q3 - q1))
        box_lo = min(q1, q3)
        med_col = contrasting_text_color(col)

        med_thick = max(1e-6, 0.012 * box_span)
        if vert:
            ax.plot([pos, pos], [wlo, q1], color="#22252A", linewidth=0.9)
            ax.plot([pos, pos], [q3, whi], color="#22252A", linewidth=0.9)
            ax.plot(
                [pos - cap_half, pos + cap_half],
                [wlo, wlo],
                color="#22252A",
                linewidth=0.9,
            )
            ax.plot(
                [pos - cap_half, pos + cap_half],
                [whi, whi],
                color="#22252A",
                linewidth=0.9,
            )
            ax.add_rect(
                pos - 0.5 * w,
                box_lo,
                w,
                box_span,
                facecolor=col,
                edgecolor="#22252A",
                edgewidth=0.8,
                alpha=0.92,
            )
            ax.add_rect(
                pos - 0.5 * w,
                med - 0.5 * med_thick,
                w,
                med_thick,
                facecolor="#22252A",
                edgecolor="#22252A",
                edgewidth=0.0,
                alpha=1.0,
            )
            if showfliers and "fliers" in st and st["fliers"] is not None:
                fl = np.asarray(st["fliers"], dtype=np.float64).ravel()
                fl = fl[np.isfinite(fl)]
                if fl.size > 0:
                    ax.scatter(
                        np.full(fl.size, pos),
                        fl,
                        s=16.0,
                        color=col,
                        edgecolor="#22252A",
                        edgewidth=0.6,
                        alpha=0.85,
                    )
        else:
            ax.plot([wlo, q1], [pos, pos], color="#22252A", linewidth=0.9)
            ax.plot([q3, whi], [pos, pos], color="#22252A", linewidth=0.9)
            ax.plot(
                [wlo, wlo],
                [pos - cap_half, pos + cap_half],
                color="#22252A",
                linewidth=0.9,
            )
            ax.plot(
                [whi, whi],
                [pos - cap_half, pos + cap_half],
                color="#22252A",
                linewidth=0.9,
            )
            ax.add_rect(
                box_lo,
                pos - 0.5 * w,
                box_span,
                w,
                facecolor=col,
                edgecolor="#22252A",
                edgewidth=0.8,
                alpha=0.92,
            )
            ax.add_rect(
                med - 0.5 * med_thick,
                pos - 0.5 * w,
                med_thick,
                w,
                facecolor="#22252A",
                edgecolor="#22252A",
                edgewidth=0.0,
                alpha=1.0,
            )
            if showfliers and "fliers" in st and st["fliers"] is not None:
                fl = np.asarray(st["fliers"], dtype=np.float64).ravel()
                fl = fl[np.isfinite(fl)]
                if fl.size > 0:
                    ax.scatter(
                        fl,
                        np.full(fl.size, pos),
                        s=16.0,
                        color=col,
                        edgecolor="#22252A",
                        edgewidth=0.6,
                        alpha=0.85,
                    )

        if "label" in st and st["label"] is not None:
            has_labels = True
            tick_labels.append(str(st["label"]))
        else:
            tick_labels.append(str(i + 1))

    if has_labels:
        if vert:
            ax.format(xticks=pos_list, xticklabels=tick_labels)
        else:
            ax.format(yticks=pos_list, yticklabels=tick_labels)
    return ax


def spy(
    ax: Any,
    Z: Any,
    precision: float = 0.0,
    markersize: float = 4.0,
    color: str = "#22252A",
    aspect: str | float = "equal",
) -> Any:
    """Plot the sparsity pattern of a 2D dense array or SciPy sparse matrix."""
    prec = float(precision)
    if hasattr(Z, "tocoo"):
        coo = Z.tocoo()
        nrows, ncols = int(coo.shape[0]), int(coo.shape[1])
        mask = np.abs(np.asarray(coo.data, dtype=np.float64)) > prec
        rows = np.asarray(coo.row, dtype=np.float64)[mask]
        cols = np.asarray(coo.col, dtype=np.float64)[mask]
    else:
        arr = np.asarray(Z, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"spy() expects a 2D matrix, got {arr.ndim}D")
        nrows, ncols = arr.shape
        nz_r, nz_c = np.nonzero(np.abs(arr) > prec)
        rows = nz_r.astype(np.float64)
        cols = nz_c.astype(np.float64)

    if rows.size > 0:
        ax.scatter(
            cols,
            rows,
            s=float(markersize) ** 2,
            marker="s",
            color=color,
            edgewidth=0.0,
        )
    ax.format(
        xlim=(-0.5, max(0.5, ncols - 0.5)),
        ylim=(-0.5, max(0.5, nrows - 0.5)),
        yreverse=True,
        aspect=aspect,
        grid=False,
    )
    return ax


def matshow(
    ax: Any,
    Z: Any,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    aspect: str | float = "equal",
    colorbar: bool = False,
    **kwargs: Any,
) -> Mappable:
    """Display a 2D matrix with top-left origin (`origin='upper'`, row 0 at top)."""
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"matshow() expects a 2D matrix, got {arr.ndim}D")
    nrows, ncols = arr.shape
    kwargs.pop("origin", None)
    kwargs.pop("extent", None)
    mappable = ax.imshow(
        arr,
        cmap=resolve_cmap_name(cmap),
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=[-0.5, ncols - 0.5, -0.5, nrows - 0.5],
        **kwargs,
    )
    ax.format(yreverse=True, aspect=aspect, grid=False)
    if colorbar:
        ax.colorbar(mappable)
    return mappable


# ---------------------------------------------------------------------------
# 2. Specialized Scientific, Network, Bio & Geo Plots
# ---------------------------------------------------------------------------


def chord(
    ax: Any,
    matrix: Any,
    labels: Sequence[str] | None = None,
    colors: Any = None,
    gap_deg: float = 1.2,
    alpha: float = 0.52,
    radius: float = 1.0,
    inner_radius: float = 0.94,
    fontsize: float = 8.2,
    show_labels: bool = True,
    rotate_labels: bool = False,
    start_angle_deg: float = 90.0,
) -> Any:
    """Draw a circular chord diagram with annular sector arcs and quadratic-Bezier ribbons.

    Delegates geometry computation natively to Rust (`plotato_core::circular::apply_chord`)
    when available, with a pure-Python fallback.
    """
    if labels is None and hasattr(matrix, "index"):
        labels = [str(v) for v in matrix.index]
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"chord() expects a square 2D matrix, got shape {mat.shape}")
    n = mat.shape[0]
    if n == 0:
        return ax

    mat = np.where(np.isfinite(mat) & (mat > 0.0), mat, 0.0)
    r_out = float(radius)
    r_in = float(inner_radius)
    if r_in >= r_out:
        raise ValueError("inner_radius must be strictly less than radius")

    node_labels = (
        [str(l) for l in labels] if labels is not None else [f"N{i}" for i in range(n)]
    )
    resolved_colors = _pick_colors(n, colors=colors) if colors is not None else None

    native_chord = getattr(getattr(ax, "_handle", None), "add_chord", None)
    if native_chord is not None:
        native_chord(
            ax._id,
            np.ascontiguousarray(mat, dtype=np.float64),
            labels=node_labels,
            colors=resolved_colors,
            gap_deg=float(gap_deg),
            alpha=float(alpha),
            radius=r_out,
            inner_radius=r_in,
            fontsize=float(fontsize),
            show_labels=bool(show_labels),
            rotate_labels=bool(rotate_labels),
            start_angle_deg=float(start_angle_deg),
        )
        return ax

    is_sym = bool(np.allclose(mat, mat.T, atol=1e-12))
    row_sums = np.sum(mat, axis=1)
    col_sums = np.sum(mat, axis=0)
    totals = row_sums if is_sym else (row_sums + col_sums)
    grand_total = float(np.sum(totals))

    palette = _pick_colors(n, colors=colors)

    if grand_total <= 0.0:
        ax.format(
            xlim=(-1.35 * r_out, 1.35 * r_out),
            ylim=(-1.3 * r_out, 1.3 * r_out),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
        return ax

    gap_rad = math.radians(max(0.0, float(gap_deg)))
    total_gap = gap_rad * n
    if total_gap >= 1.8 * math.pi:
        gap_rad = (0.5 * math.pi) / n
        total_gap = gap_rad * n
    usable_rad = 2.0 * math.pi - total_gap

    # Assign angular extents clockwise starting at start_angle_deg (default 12 o'clock).
    cursor = math.radians(float(start_angle_deg))
    sectors: list[tuple[float, float]] = []
    for i in range(n):
        span = usable_rad * (float(totals[i]) / grand_total)
        t_start = cursor
        t_end = cursor - span
        sectors.append((t_start, t_end))
        cursor = t_end - gap_rad

    # Draw outer annular sector arcs and crisp labels hugging the outer ring.
    for i in range(n):
        t0, t1 = sectors[i]
        if abs(t0 - t1) > 1e-9:
            poly = _annular_sector_poly(r_in, r_out, t0, t1)
            ax.add_polygon(
                poly,
                facecolor=palette[i],
                edgecolor="#22252A",
                edgewidth=0.65,
                alpha=0.96,
            )
        if show_labels and i < len(node_labels):
            tm = 0.5 * (t0 + t1)
            lx = r_out * 1.07 * math.cos(tm)
            ly = r_out * 1.07 * math.sin(tm)
            ha = (
                "center"
                if abs(math.cos(tm)) < 0.25
                else ("left" if math.cos(tm) > 0.0 else "right")
            )
            ax.text(
                lx, ly, node_labels[i], fontsize=float(fontsize), ha=ha, color="#22252A"
            )

    # Allocate sub-arc slots and draw ribbons.
    def _draw_ribbon(
        a0: float, a1: float, b0: float, b1: float, col: str, self_loop: bool = False
    ) -> None:
        p_a0 = (r_in * math.cos(a0), r_in * math.sin(a0))
        p_a1 = (r_in * math.cos(a1), r_in * math.sin(a1))
        p_b0 = (r_in * math.cos(b0), r_in * math.sin(b0))
        p_b1 = (r_in * math.cos(b1), r_in * math.sin(b1))
        if self_loop:
            tm = 0.5 * (a0 + a1)
            ctrl = (0.32 * r_in * math.cos(tm), 0.32 * r_in * math.sin(tm))
            arc_s = _arc_pts(r_in, a0, a1, min_steps=10)
            curve = _quad_bezier_pts(p_a1, ctrl, p_a0, steps=24)
            poly = np.vstack([arc_s, curve[1:-1]])
        else:
            ctrl = (0.0, 0.0)
            c1 = _quad_bezier_pts(p_a1, ctrl, p_b0, steps=22)
            arc_b = _arc_pts(r_in, b0, b1, min_steps=6)
            c2 = _quad_bezier_pts(p_b1, ctrl, p_a0, steps=22)
            arc_a = _arc_pts(r_in, a0, a1, min_steps=6)
            poly = np.vstack([c1, arc_b[1:], c2[1:], arc_a[1:-1]])
        ax.add_polygon(
            poly, facecolor=col, edgecolor="#FFFFFF", edgewidth=0.25, alpha=float(alpha)
        )

    if is_sym:
        sub_cursor = [s[0] for s in sectors]
        for i in range(n):
            span_i = sectors[i][0] - sectors[i][1]
            if totals[i] <= 0.0:
                continue
            for j in range(i, n):
                val = float(mat[i, j])
                if val <= 0.0:
                    continue
                if i == j:
                    da = span_i * (val / float(totals[i]))
                    a0 = sub_cursor[i]
                    a1 = a0 - da
                    sub_cursor[i] = a1
                    _draw_ribbon(a0, a1, a0, a1, palette[i], self_loop=True)
                else:
                    span_j = sectors[j][0] - sectors[j][1]
                    da = span_i * (val / float(totals[i]))
                    db = span_j * (val / float(totals[j]))
                    a0 = sub_cursor[i]
                    a1 = a0 - da
                    sub_cursor[i] = a1
                    b0 = sub_cursor[j]
                    b1 = b0 - db
                    sub_cursor[j] = b1
                    _draw_ribbon(a0, a1, b0, b1, palette[i])
    else:
        out_cursor = [s[0] for s in sectors]
        in_cursor = [
            sectors[i][0]
            - (sectors[i][0] - sectors[i][1]) * (float(row_sums[i]) / float(totals[i]))
            if totals[i] > 0.0
            else sectors[i][0]
            for i in range(n)
        ]
        for i in range(n):
            if totals[i] <= 0.0:
                continue
            span_i = sectors[i][0] - sectors[i][1]
            for j in range(n):
                val = float(mat[i, j])
                if val <= 0.0 or totals[j] <= 0.0:
                    continue
                span_j = sectors[j][0] - sectors[j][1]
                da = span_i * (val / float(totals[i]))
                db = span_j * (val / float(totals[j]))
                a0 = out_cursor[i]
                a1 = a0 - da
                out_cursor[i] = a1
                b0 = in_cursor[j]
                b1 = b0 - db
                in_cursor[j] = b1
                _draw_ribbon(a0, a1, b0, b1, palette[i], self_loop=(i == j))

    pad = 1.38 * r_out if show_labels else 1.08 * r_out
    ax.format(
        xlim=(-pad, pad),
        ylim=(-pad, pad),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    return ax


def parallel_coords(
    ax: Any,
    data: Any,
    columns: Sequence[str] | None = None,
    *,
    groups: Any = None,
    group_ids: Sequence[int] | None = None,
    group_labels: Sequence[str] | None = None,
    class_column: str | None = None,
    hue: Any = None,
    normalize: bool = True,
    curved: bool = False,
    curve_steps: int = 16,
    linewidth: float = 1.25,
    alpha: float = 0.65,
    show_bounds: bool = True,
    colors: Any = None,
    legend: Any = None,
) -> Any:
    """Draw a native parallel coordinates plot across multidimensional features.

    Delegates geometry natively to Rust (`plotato_core::circular::apply_parallel_coords`)
    when available, with a pure-Python fallback.
    """
    eff_groups = groups if groups is not None else hue
    eff_class_col = class_column
    if eff_class_col is None and isinstance(eff_groups, str):
        eff_class_col = eff_groups
        eff_groups = None

    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        df_cols = [str(c) for c in data.columns]
        if eff_class_col is not None and eff_class_col in df_cols:
            eff_groups = list(data[eff_class_col])
            feat_cols = (
                [str(c) for c in columns]
                if columns is not None
                else [c for c in df_cols if c != eff_class_col]
            )
        else:
            feat_cols = [str(c) for c in columns] if columns is not None else df_cols
        mat = np.asarray(data[feat_cols].to_numpy(), dtype=np.float64)
        col_names = feat_cols
    elif isinstance(data, Mapping):
        all_keys = [str(k) for k in data.keys()]
        if eff_class_col is not None and eff_class_col in data:
            eff_groups = list(data[eff_class_col])
            feat_cols = (
                [str(c) for c in columns]
                if columns is not None
                else [k for k in all_keys if k != eff_class_col]
            )
        else:
            feat_cols = [str(c) for c in columns] if columns is not None else all_keys
        cols_arr = [np.asarray(data[c], dtype=np.float64).ravel() for c in feat_cols]
        mat = (
            np.column_stack(cols_arr)
            if cols_arr
            else np.empty((0, 0), dtype=np.float64)
        )
        col_names = feat_cols
    else:
        mat = np.asarray(data, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(
                f"parallel_coords() expects a 2D array, dict, or DataFrame, got {mat.ndim}D"
            )
        col_names = (
            [str(c) for c in columns]
            if columns is not None
            else [f"F{i}" for i in range(mat.shape[1])]
        )

    if mat.ndim != 2 or len(col_names) < 2 or mat.shape[1] != len(col_names):
        raise ValueError(
            f"parallel_coords() requires at least 2 columns matching data width; "
            f"got {len(col_names)} columns for shape {mat.shape}"
        )

    n_rows, n_cols = mat.shape
    resolved_gids: list[int] | None = None
    resolved_glabels: list[str] | None = (
        [str(g) for g in group_labels] if group_labels is not None else None
    )

    if group_ids is not None:
        resolved_gids = [int(g) for g in group_ids]
        if len(resolved_gids) != n_rows:
            raise ValueError(
                f"group_ids length ({len(resolved_gids)}) != number of rows ({n_rows})"
            )
    elif eff_groups is not None:
        raw_g = list(eff_groups)
        if len(raw_g) != n_rows:
            raise ValueError(
                f"groups length ({len(raw_g)}) != number of rows ({n_rows})"
            )
        seen: dict[Any, int] = {}
        ordered_lbls: list[str] = []
        gids: list[int] = []
        for g in raw_g:
            if g not in seen:
                seen[g] = len(ordered_lbls)
                ordered_lbls.append(str(g))
            gids.append(seen[g])
        resolved_gids = gids
        if resolved_glabels is None:
            resolved_glabels = ordered_lbls

    n_groups = (
        len(resolved_glabels)
        if resolved_glabels is not None
        else (max(resolved_gids, default=0) + 1 if resolved_gids else 1)
    )
    resolved_colors = (
        _pick_colors(max(1, n_groups), colors=colors) if colors is not None else None
    )

    native_pc = getattr(getattr(ax, "_handle", None), "add_parallel_coords", None)
    if native_pc is not None:
        native_pc(
            ax._id,
            col_names,
            np.ascontiguousarray(mat, dtype=np.float64),
            group_ids=resolved_gids,
            group_labels=resolved_glabels,
            normalize=bool(normalize),
            curved=bool(curved),
            curve_steps=int(curve_steps),
            linewidth=float(linewidth),
            alpha=float(alpha),
            show_bounds=bool(show_bounds),
            colors=resolved_colors,
        )
    else:
        col_mins = np.nanmin(mat, axis=0) if n_rows > 0 else np.zeros(n_cols)
        col_maxs = np.nanmax(mat, axis=0) if n_rows > 0 else np.ones(n_cols)
        col_mins = np.where(np.isfinite(col_mins), col_mins, 0.0)
        col_maxs = np.where(np.isfinite(col_maxs), col_maxs, 1.0)
        if normalize:
            y_lo, y_hi = 0.0, 1.0
        else:
            y_lo = float(np.min(col_mins))
            y_hi = float(np.max(col_maxs))
            if abs(y_hi - y_lo) < 1e-12:
                y_lo, y_hi = y_lo - 1.0, y_hi + 1.0
        y_span = max(1e-12, y_hi - y_lo)
        y_pad = 0.14 * y_span
        rail_frac = y_pad / (y_span + 2.0 * y_pad)

        for c in range(n_cols):
            ax.axvline(
                float(c),
                ymin=rail_frac,
                ymax=1.0 - rail_frac,
                color="#333333",
                linewidth=0.9,
                alpha=0.78,
            )
            if show_bounds:
                ax.text(
                    float(c),
                    y_lo - 0.075 * y_span,
                    f"{col_mins[c]:.3g}",
                    fontsize=7.0,
                    ha="center",
                    color="#5B6470",
                )
                ax.text(
                    float(c),
                    y_hi + 0.055 * y_span,
                    f"{col_maxs[c]:.3g}",
                    fontsize=7.0,
                    ha="center",
                    color="#5B6470",
                )

        palette = _pick_colors(max(1, n_groups), colors=colors)
        seen_gid: set[int] = set()
        xs_base = np.arange(n_cols, dtype=np.float64)
        for r in range(n_rows):
            gid = resolved_gids[r] if resolved_gids is not None else 0
            first = gid not in seen_gid
            seen_gid.add(gid)
            lbl = (
                resolved_glabels[gid]
                if (
                    first
                    and resolved_glabels is not None
                    and gid < len(resolved_glabels)
                )
                else None
            )
            row_y = mat[r].copy()
            if normalize:
                spans = col_maxs - col_mins
                row_y = np.where(
                    np.abs(spans) > 1e-15,
                    (row_y - col_mins) / np.where(np.abs(spans) > 1e-15, spans, 1.0),
                    0.5,
                )
            ax.plot(
                xs_base,
                row_y,
                color=palette[gid % len(palette)],
                linewidth=float(linewidth),
                alpha=float(alpha),
                label=lbl,
            )

        ax.format(
            xlim=(-0.35, float(n_cols - 1) + 0.35),
            ylim=(y_lo - y_pad, y_hi + y_pad),
            xticks=list(range(n_cols)),
            xticklabels=col_names,
            grid=False,
        )
        if normalize:
            ax.format(
                yticks=[],
                spines={"top": False, "right": False, "left": False, "bottom": True},
            )
        else:
            ax.format(
                spines={"top": False, "right": False, "left": True, "bottom": True}
            )

    if legend:
        loc = legend if isinstance(legend, str) else "ur"
        ax.legend(loc=loc)
    return ax


def radar(
    ax: Any,
    values: Sequence[float] | np.ndarray | Mapping[str, Sequence[float]],
    labels: Sequence[str] | None = None,
    *,
    colors: Any = None,
    fill: bool = True,
    alpha: float | None = None,
    fill_alpha: float = 0.24,
    linewidth: float = 1.8,
    marker: str = "o",
    markersize: float = 3.8,
    series_labels: Sequence[str] | None = None,
    vmax: float | None = None,
    grid_rings: int | None = None,
    n_rings: int | None = None,
    show_labels: bool = True,
    r_lim: tuple[float, float] | None = None,
    circular: bool = False,
    bg_color: str | None = None,
    show_grid_label: bool | None = None,
    show_ring_labels: bool = True,
    grid_interval_ratio: float | None = None,
    start_angle_deg: float = 90.0,
    fontsize: float = 8.2,
    legend: Any = None,
) -> Any:
    """Draw a native multi-variable radar (spider) chart.

    Delegates geometry natively to Rust (`plotato_core::circular::apply_radar`)
    when available, with a pure-Python fallback.
    """
    if isinstance(values, Mapping):
        if series_labels is None:
            series_labels = [str(k) for k in values.keys()]
        mat = np.asarray([list(v) for v in values.values()], dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
        mat = arr[None, :] if arr.ndim == 1 else arr
    if mat.ndim != 2:
        raise ValueError(f"radar() expects 1D/2D values or dict, got {mat.ndim}D")
    n_series, n_vars = mat.shape
    if n_vars < 3:
        raise ValueError("radar() requires at least 3 variables")

    eff_alpha = float(alpha) if alpha is not None else float(fill_alpha)
    if n_rings is not None:
        eff_rings = max(1, int(n_rings))
    elif grid_rings is not None:
        eff_rings = max(1, int(grid_rings))
    elif grid_interval_ratio is not None:
        ratio = max(0.05, min(1.0, float(grid_interval_ratio)))
        eff_rings = max(1, int(round(1.0 / ratio)))
    else:
        eff_rings = 4

    eff_show_ring_labels = (
        bool(show_grid_label) if show_grid_label is not None else bool(show_ring_labels)
    )
    if r_lim is not None:
        eff_r_lim: tuple[float, float] | None = (float(r_lim[0]), float(r_lim[1]))
    elif vmax is not None:
        eff_r_lim = (0.0, float(vmax))
    else:
        eff_r_lim = None

    ax_labels = (
        [str(l) for l in labels]
        if labels is not None
        else [f"V{i}" for i in range(n_vars)]
    )
    s_labels = [str(s) for s in series_labels] if series_labels is not None else None
    resolved_colors = (
        _pick_colors(n_series, colors=colors) if colors is not None else None
    )

    native_radar = getattr(getattr(ax, "_handle", None), "add_radar", None)
    if native_radar is not None:
        native_radar(
            ax._id,
            ax_labels,
            np.ascontiguousarray(mat, dtype=np.float64),
            series_labels=s_labels,
            n_rings=eff_rings,
            circular=bool(circular),
            r_lim=eff_r_lim,
            fill=bool(fill),
            fill_alpha=eff_alpha,
            linewidth=float(linewidth),
            marker=str(marker),
            markersize=float(markersize),
            start_angle_deg=float(start_angle_deg),
            show_labels=bool(show_labels),
            show_ring_labels=eff_show_ring_labels,
            fontsize=float(fontsize),
            bg_color=bg_color,
            colors=resolved_colors,
        )
    else:
        from . import plot_types as _plot_types

        _plot_types._radar_fallback(
            ax,
            mat,
            labels=ax_labels,
            colors=colors,
            fill=fill,
            alpha=eff_alpha,
            linewidth=linewidth,
            series_labels=s_labels,
            r_lim=eff_r_lim,
            n_rings=eff_rings,
            show_labels=show_labels,
            circular=circular,
            bg_color=bg_color,
            show_ring_labels=eff_show_ring_labels,
            start_angle_deg=start_angle_deg,
            marker=marker,
            markersize=markersize,
            fontsize=fontsize,
        )

    if legend:
        loc = legend if isinstance(legend, str) else "ur"
        ax.legend(loc=loc)
    return ax


spider = radar


chord_diagram = chord


class _GraphOffsetProxy:
    """Lightweight offset-array proxy matching Matplotlib collection `.get_offsets()`."""

    def __init__(self, offsets: np.ndarray) -> None:
        self._offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)

    def get_offsets(self) -> np.ndarray:
        return self._offsets


def _parse_graph_input(
    edges_or_adj: Any,
    nodes: Sequence[Any] | None,
    directed: bool,
    edges_override: Sequence[Any] | None = None,
) -> tuple[list[Any], list[tuple[int, int, float]], bool, Any]:
    if isinstance(edges_or_adj, (str, bytes)):
        raise TypeError(f"Unsupported graph input type: {type(edges_or_adj).__name__}")

    explicit_nodes = nodes is not None

    def _collect_edges(
        raw_iter: Any,
        node_list: list[Any],
        idx_map: dict[Any, int],
        restrict: bool,
    ) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        for e in raw_iter:
            if (
                isinstance(e, (str, bytes))
                or not isinstance(e, (Sequence, np.ndarray))
                or len(e) < 2
            ):
                raise TypeError(f"Edge must be a 2+ element sequence, got {e!r}")
            u, v = e[0], e[1]
            if restrict:
                if u not in idx_map or v not in idx_map:
                    continue
            else:
                if u not in idx_map:
                    idx_map[u] = len(node_list)
                    node_list.append(u)
                if v not in idx_map:
                    idx_map[v] = len(node_list)
                    node_list.append(v)
            w = 1.0
            if len(e) >= 3:
                if isinstance(e[2], Mapping):
                    w = float(e[2].get("weight", 1.0))
                else:
                    w = float(e[2])
            out.append((idx_map[u], idx_map[v], w))
        return out

    # 1. Duck-typed NetworkX graph
    if callable(getattr(edges_or_adj, "nodes", None)) and callable(
        getattr(edges_or_adj, "edges", None)
    ):
        nx_nodes = list(edges_or_adj.nodes())
        node_list = list(nodes) if explicit_nodes else nx_nodes
        idx_map = {nd: i for i, nd in enumerate(node_list)}
        is_dir = bool(directed) or (
            callable(getattr(edges_or_adj, "is_directed", None))
            and bool(edges_or_adj.is_directed())
        )
        if edges_override is not None:
            raw_edges = list(edges_override)
        else:
            try:
                raw_edges = list(edges_or_adj.edges(data=True))
            except TypeError:
                raw_edges = list(edges_or_adj.edges())
        edges = _collect_edges(
            raw_edges,
            node_list,
            idx_map,
            explicit_nodes or (edges_override is not None),
        )
        return node_list, edges, is_dir, edges_or_adj

    # 2. 2D adjacency matrix (NumPy 2D or square list-of-lists)
    is_adj = False
    if isinstance(edges_or_adj, np.ndarray) and edges_or_adj.ndim == 2:
        if edges_or_adj.shape[0] == edges_or_adj.shape[1]:
            adj = np.asarray(edges_or_adj, dtype=np.float64)
            is_adj = True
        elif edges_or_adj.shape[1] in (2, 3):
            # 2D edge list array of shape (m, 2) or (m, 3)
            node_list = list(nodes) if explicit_nodes else []
            idx_map = {nd: i for i, nd in enumerate(node_list)}
            src_edges = edges_override if edges_override is not None else edges_or_adj
            edges = _collect_edges(src_edges, node_list, idx_map, explicit_nodes)
            return node_list, edges, bool(directed), None
        else:
            raise ValueError(
                f"Adjacency matrix must be square or (M, 2/3) edge list, got shape {edges_or_adj.shape}"
            )
    elif (
        isinstance(edges_or_adj, Sequence)
        and len(edges_or_adj) > 0
        and all(
            isinstance(row, (list, np.ndarray))
            and len(row) == len(edges_or_adj)
            and all(isinstance(v, (int, float, np.number, bool)) for v in row)
            for row in edges_or_adj
        )
    ):
        adj = np.asarray(edges_or_adj, dtype=np.float64)
        is_adj = True

    if is_adj:
        if adj.shape[0] != adj.shape[1]:
            raise ValueError(f"Adjacency matrix must be square, got shape {adj.shape}")
        n = adj.shape[0]
        node_list = list(nodes) if explicit_nodes else list(range(n))
        if len(node_list) != n:
            raise ValueError(f"nodes length ({len(node_list)}) != adjacency size ({n})")
        is_dir = bool(directed)
        if edges_override is not None:
            idx_map = {nd: i for i, nd in enumerate(node_list)}
            edges = _collect_edges(edges_override, node_list, idx_map, True)
        else:
            edges = []
            for i in range(n):
                j_start = 0 if is_dir else i
                for j in range(j_start, n):
                    w = float(adj[i, j])
                    if math.isfinite(w) and w != 0.0:
                        edges.append((i, j, w))
        return node_list, edges, is_dir, None

    # 3. Edge list [(u, v), (u, v, w), ...]
    if not isinstance(edges_or_adj, Sequence) and not hasattr(edges_or_adj, "__iter__"):
        raise TypeError(f"Unsupported graph input type: {type(edges_or_adj).__name__}")

    node_list = list(nodes) if explicit_nodes else []
    idx_map = {nd: i for i, nd in enumerate(node_list)}
    src_edges = edges_override if edges_override is not None else edges_or_adj
    edges = _collect_edges(src_edges, node_list, idx_map, explicit_nodes)
    return node_list, edges, bool(directed), None


def _rescale_graph_coords(
    coords: np.ndarray, lo: float = 0.05, hi: float = 0.95
) -> np.ndarray:
    if coords.shape[0] == 0:
        return coords
    if coords.shape[0] == 1:
        return np.full((1, 2), 0.5 * (lo + hi), dtype=np.float64)
    c = coords.astype(np.float64, copy=True)
    mins = np.min(c, axis=0)
    maxs = np.max(c, axis=0)
    spans = maxs - mins
    for ax_i in range(2):
        if spans[ax_i] > 1e-12:
            c[:, ax_i] = lo + (c[:, ax_i] - mins[ax_i]) / spans[ax_i] * (hi - lo)
        else:
            c[:, ax_i] = 0.5 * (lo + hi)
    return c


def _compute_graph_layout(
    n: int,
    edges: list[tuple[int, int, float]],
    layout: Any,
    seed: int,
    *,
    node_list: Sequence[Any] | None = None,
    nx_graph: Any = None,
    layout_kw: Mapping[str, Any] | None = None,
) -> np.ndarray:
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    lkw = dict(layout_kw) if layout_kw is not None else {}
    nodes_seq = list(node_list) if node_list is not None else list(range(n))

    # Mapping of node -> (x, y)
    if isinstance(layout, Mapping):
        return np.array(
            [[float(layout[nd][0]), float(layout[nd][1])] for nd in nodes_seq],
            dtype=np.float64,
        )

    # Try NetworkX layout if callable or named layout when nx is available
    def _build_nx_graph() -> Any:
        if nx_graph is not None and len(nx_graph) == n:
            return nx_graph
        import networkx as nx

        g_tmp = nx.DiGraph() if False else nx.Graph()
        g_tmp.add_nodes_from(nodes_seq)
        for u_i, v_i, w_i in edges:
            g_tmp.add_edge(nodes_seq[u_i], nodes_seq[v_i], weight=w_i)
        return g_tmp

    def _call_nx_layout(fn: Any, g_obj: Any) -> np.ndarray:
        sig = inspect.signature(fn)
        accepted = {
            k: v
            for k, v in lkw.items()
            if k in sig.parameters
            or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        }
        if "seed" not in accepted and "seed" in sig.parameters and seed is not None:
            accepted["seed"] = seed
        pos_map = fn(g_obj, **accepted)
        return np.array(
            [[float(pos_map[nd][0]), float(pos_map[nd][1])] for nd in nodes_seq],
            dtype=np.float64,
        )

    if callable(layout):
        g_obj = _build_nx_graph()
        return _call_nx_layout(layout, g_obj)

    if n == 1:
        return np.zeros((1, 2), dtype=np.float64)

    raw_kind = "spring" if layout is None else str(layout).strip().lower()
    kind = raw_kind[:-7] if raw_kind.endswith("_layout") else raw_kind

    if kind in (
        "arf",
        "forceatlas2",
        "random",
        "kamada_kawai",
        "shell",
        "spiral",
        "planar",
        "spring",
        "circular",
        "spectral",
    ):
        try:
            import networkx as nx

            fn_name = f"{kind}_layout"
            if hasattr(nx, fn_name):
                g_obj = _build_nx_graph()
                return _call_nx_layout(getattr(nx, fn_name), g_obj)
        except Exception:
            pass

    eff_seed = int(lkw.get("seed", seed))

    if kind == "random":
        rng = np.random.default_rng(eff_seed)
        return rng.uniform(-0.85, 0.85, size=(n, 2))

    if kind == "circular":
        angles = np.linspace(
            0.5 * math.pi, 0.5 * math.pi - 2.0 * math.pi, n, endpoint=False
        )
        return np.column_stack([0.85 * np.cos(angles), 0.85 * np.sin(angles)])

    if kind == "grid":
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / cols))
        coords = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            r, c = divmod(i, cols)
            coords[i, 0] = float(c)
            coords[i, 1] = float(rows - 1 - r)
        return _normalize_positions(coords, 0.82)

    if kind == "spectral":
        adj = np.zeros((n, n), dtype=np.float64)
        for u, v, w in edges:
            if u != v:
                aw = abs(float(w))
                adj[u, v] += aw
                adj[v, u] += aw
        deg = np.sum(adj, axis=1)
        lap = np.diag(deg) - adj
        _, eigvecs = np.linalg.eigh(lap)
        if n == 2:
            coords = np.array([[-0.75, 0.0], [0.75, 0.0]], dtype=np.float64)
        else:
            coords = np.column_stack([eigvecs[:, 1], eigvecs[:, 2]])
        return _normalize_positions(coords, 0.85)

    if kind in ("spring", "arf", "forceatlas2"):
        rng = np.random.default_rng(eff_seed)
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        coords = np.column_stack([np.cos(angles), np.sin(angles)]) * 0.6 + rng.normal(
            0.0, 0.08, size=(n, 2)
        )
        k = math.sqrt(4.0 / float(n))
        k2 = k * k
        iters = 100 if n <= 60 else 60
        mean_w = float(np.mean([abs(w) for _, _, w in edges])) if edges else 1.0
        mean_w = max(1e-6, mean_w)

        for it in range(iters):
            temp = 0.25 * (1.0 - float(it) / float(iters))
            disp = np.zeros_like(coords)

            diff = coords[:, None, :] - coords[None, :, :]
            dist2 = np.sum(diff * diff, axis=2) + 1e-6
            np.fill_diagonal(dist2, np.inf)
            dist = np.sqrt(dist2)
            rep_mag = k2 / dist2
            disp += np.sum(diff * (rep_mag / dist)[:, :, None], axis=1)

            for u, v, w in edges:
                if u == v:
                    continue
                delta = coords[u] - coords[v]
                d = math.hypot(float(delta[0]), float(delta[1])) + 1e-6
                att = (d * d / k) * (abs(float(w)) / mean_w)
                step_vec = (delta / d) * att
                disp[u] -= step_vec
                disp[v] += step_vec

            dlen = np.hypot(disp[:, 0], disp[:, 1])
            scale = np.minimum(dlen, temp) / np.maximum(dlen, 1e-9)
            coords += disp * scale[:, None]

        return _normalize_positions(coords, 0.85)

    raise ValueError(
        f"Unknown graph layout {layout!r}; expected 'spring', 'circular', 'grid', 'spectral', 'random', 'arf', or 'forceatlas2'"
    )


def graph(
    ax: Any,
    edges_or_adj: Any,
    nodes: Sequence[Any] | None = None,
    pos: Mapping[Any, Sequence[float]] | np.ndarray | None = None,
    layout: Any = "spring",
    node_color: Any = None,
    node_size: float | Sequence[float] = 140.0,
    edge_color: Any = "#6b7280",
    edge_width: float = 1.1,
    edge_alpha: float = 0.65,
    directed: bool = False,
    labels: Mapping[Any, str] | Sequence[str] | bool | None = None,
    with_labels: bool | None = None,
    fontsize: float = 8.0,
    seed: int = 42,
    *,
    edges: Sequence[Any] | None = None,
    node_kw: Mapping[str, Any] | None = None,
    edge_kw: Mapping[str, Any] | None = None,
    layout_kw: Mapping[str, Any] | None = None,
    rescale: bool = True,
) -> tuple[_GraphOffsetProxy, _GraphOffsetProxy, dict[Any, Any] | bool]:
    """Plot a network graph from edge list, adjacency matrix, or duck-typed NetworkX graph."""
    node_list, edge_list, is_dir, nx_graph = _parse_graph_input(
        edges_or_adj, nodes, directed, edges_override=edges
    )
    n = len(node_list)
    if n == 0:
        return (
            _GraphOffsetProxy(np.empty((0, 2))),
            _GraphOffsetProxy(np.empty((0, 2))),
            False,
        )

    nkw = dict(node_kw) if node_kw is not None else {}
    ekw = dict(edge_kw) if edge_kw is not None else {}

    eff_node_size = nkw.pop("node_size", nkw.pop("s", node_size))
    eff_node_color = nkw.pop(
        "node_color",
        nkw.pop("color", nkw.pop("facecolor", nkw.pop("fc", nkw.pop("c", node_color)))),
    )
    eff_node_ec = nkw.pop("edgecolor", nkw.pop("ec", "#FFFFFF"))
    eff_node_ew = float(nkw.pop("edgewidth", nkw.pop("linewidth", nkw.pop("lw", 0.9))))
    eff_node_alpha = float(nkw.pop("alpha", 1.0))

    eff_edge_color = ekw.pop("edge_color", ekw.pop("color", edge_color))
    eff_edge_width = float(
        ekw.pop(
            "edge_width",
            ekw.pop("width", ekw.pop("linewidth", ekw.pop("lw", edge_width))),
        )
    )
    eff_edge_alpha = float(ekw.pop("alpha", edge_alpha))
    eff_edge_ls = ekw.pop("linestyle", ekw.pop("ls", None))

    if pos is not None:
        if isinstance(pos, Mapping):
            coords = np.array(
                [[float(pos[nd][0]), float(pos[nd][1])] for nd in node_list],
                dtype=np.float64,
            )
        else:
            coords = np.asarray(pos, dtype=np.float64)
            if coords.shape != (n, 2):
                raise ValueError(f"pos shape {coords.shape} does not match ({n}, 2)")
    else:
        coords = _compute_graph_layout(
            n,
            edge_list,
            layout=layout,
            seed=seed,
            node_list=node_list,
            nx_graph=nx_graph,
            layout_kw=layout_kw,
        )

    if rescale:
        coords = _rescale_graph_coords(coords, 0.05, 0.95)

    # Draw edges first so nodes sit crisply on top.
    span = max(
        1e-6,
        float(np.ptp(coords[:, 0])) if n > 1 else 1.0,
        float(np.ptp(coords[:, 1])) if n > 1 else 1.0,
    )
    shrink = 0.042 * span if is_dir else 0.0

    if _is_color_sequence(eff_edge_color):
        edge_cols = _pick_colors(len(edge_list), colors=eff_edge_color)
    else:
        single_ec = (
            to_hex(tuple(float(v) for v in eff_edge_color))
            if isinstance(eff_edge_color, (tuple, list, np.ndarray))
            and not isinstance(eff_edge_color, str)
            and len(eff_edge_color) in (3, 4)
            else (str(eff_edge_color) if eff_edge_color is not None else "#6b7280")
        )
        edge_cols = [single_ec] * len(edge_list)

    edge_midpoints: list[tuple[float, float]] = []
    for e_idx, (u, v, _w) in enumerate(edge_list):
        x0, y0 = float(coords[u, 0]), float(coords[u, 1])
        x1, y1 = float(coords[v, 0]), float(coords[v, 1])
        edge_midpoints.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        ecol = edge_cols[e_idx]
        if u == v:
            r_loop = 0.075 * span
            th = np.linspace(0.0, 2.0 * math.pi, 28)
            ax.plot(
                x0 + r_loop * np.cos(th),
                y0 + r_loop + r_loop * np.sin(th),
                color=ecol,
                linewidth=eff_edge_width,
                alpha=eff_edge_alpha,
                linestyle=eff_edge_ls,
            )
        elif is_dir:
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist > 2.2 * shrink:
                ux, uy = dx / dist, dy / dist
                sx, sy = x0 + ux * shrink, y0 + uy * shrink
                tx, ty = x1 - ux * shrink, y1 - uy * shrink
            else:
                sx, sy, tx, ty = x0, y0, x1, y1
            ax.annotate(
                "",
                xy=(tx, ty),
                xytext=(sx, sy),
                arrowprops={
                    "color": ecol,
                    "lw": eff_edge_width,
                    "head_length": 5.5,
                    "head_width": 3.5,
                },
            )
        else:
            ax.plot(
                [x0, x1],
                [y0, y1],
                color=ecol,
                linewidth=eff_edge_width,
                alpha=eff_edge_alpha,
                linestyle=eff_edge_ls,
            )

    # Nodes
    if _is_color_sequence(eff_node_color):
        node_cols = _pick_colors(n, colors=eff_node_color)
        sizes_arr = (
            np.asarray(eff_node_size, dtype=np.float64).ravel()
            if isinstance(eff_node_size, (Sequence, np.ndarray))
            and not isinstance(eff_node_size, str)
            else np.full(n, float(eff_node_size))
        )
        for i in range(n):
            ax.scatter(
                [float(coords[i, 0])],
                [float(coords[i, 1])],
                s=float(sizes_arr[i % sizes_arr.size]),
                color=node_cols[i],
                edgecolor=eff_node_ec,
                edgewidth=eff_node_ew,
                alpha=eff_node_alpha,
            )
    else:
        if (
            isinstance(eff_node_color, (tuple, list, np.ndarray))
            and not isinstance(eff_node_color, str)
            and len(eff_node_color) in (3, 4)
        ):
            single_col = to_hex(tuple(float(v) for v in eff_node_color))
        elif eff_node_color is not None:
            single_col = str(eff_node_color)
        else:
            single_col = Cycle(rc["cycle"]).color_at(0)
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            s=eff_node_size,
            color=single_col,
            edgecolor=eff_node_ec,
            edgewidth=eff_node_ew,
            alpha=eff_node_alpha,
        )

    # Labels
    show_lbl = bool(labels) if with_labels is None else bool(with_labels)
    if labels is False:
        show_lbl = False

    labels_out: dict[Any, Any] | bool = False
    if show_lbl:
        lbl_dict: dict[Any, Any] = {}
        lbl_offset = 0.055 * span
        for i, nd in enumerate(node_list):
            if isinstance(labels, Mapping):
                if nd not in labels:
                    continue
                txt = str(labels[nd])
            elif isinstance(labels, Sequence) and not isinstance(labels, str):
                if i >= len(labels):
                    continue
                txt = str(labels[i])
            else:
                txt = str(nd)
            t_handle = ax.text(
                float(coords[i, 0]),
                float(coords[i, 1]) + lbl_offset,
                txt,
                fontsize=float(fontsize),
                ha="center",
                color="#22252A",
            )
            lbl_dict[nd] = t_handle
        labels_out = lbl_dict

    if rescale:
        ax.format(
            xlim=(-0.05, 1.05),
            ylim=(-0.05, 1.05),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    else:
        cx = 0.5 * (float(np.min(coords[:, 0])) + float(np.max(coords[:, 0])))
        cy = 0.5 * (float(np.min(coords[:, 1])) + float(np.max(coords[:, 1])))
        half = 0.65 * span if n > 1 else 1.0
        ax.format(
            xlim=(cx - half, cx + half),
            ylim=(cy - half, cy + half),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )

    edges_arr = (
        np.asarray(edge_midpoints, dtype=np.float64)
        if edge_midpoints
        else np.empty((0, 2))
    )
    return _GraphOffsetProxy(coords), _GraphOffsetProxy(edges_arr), labels_out


@dataclass
class _TreeNode:
    name: str = ""
    length: float | None = None
    children: list[_TreeNode] = field(default_factory=list)


def _parse_newick(text: str) -> _TreeNode:
    s = text.strip()
    if s.endswith(";"):
        s = s[:-1]
    pos = 0
    n = len(s)

    def _skip_ws() -> None:
        nonlocal pos
        while pos < n and s[pos].isspace():
            pos += 1

    def _read_label() -> str:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] in ("'", '"'):
            quote = s[pos]
            pos += 1
            start = pos
            while pos < n and s[pos] != quote:
                pos += 1
            lbl = s[start:pos]
            if pos < n:
                pos += 1
            return lbl
        start = pos
        while pos < n and s[pos] not in "(),:;":
            pos += 1
        return s[start:pos].strip()

    def _read_length() -> float | None:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] == ":":
            pos += 1
            _skip_ws()
            start = pos
            while pos < n and s[pos] not in "(),;":
                pos += 1
            tok = s[start:pos].strip()
            return float(tok) if tok else None
        return None

    def _parse_node() -> _TreeNode:
        nonlocal pos
        _skip_ws()
        node = _TreeNode()
        if pos < n and s[pos] == "(":
            pos += 1
            while True:
                node.children.append(_parse_node())
                _skip_ws()
                if pos < n and s[pos] == ",":
                    pos += 1
                elif pos < n and s[pos] == ")":
                    pos += 1
                    break
                else:
                    raise ValueError(
                        f"Malformed Newick string near position {pos}: {s!r}"
                    )
        node.name = _read_label()
        node.length = _read_length()
        return node

    if not s:
        raise ValueError("Empty Newick string")
    return _parse_node()


def _parse_dict_tree(obj: Mapping[str, Any]) -> _TreeNode:
    def _build(name: str, val: Any) -> _TreeNode:
        if isinstance(val, Mapping):
            children = [_build(str(k), v) for k, v in val.items()]
            return _TreeNode(name=name, length=None, children=children)
        return _TreeNode(name=name, length=float(val), children=[])

    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        return _build(str(k), v)
    return _TreeNode(
        name="root", length=None, children=[_build(str(k), v) for k, v in obj.items()]
    )


def _parse_linkage_tree(z: np.ndarray) -> _TreeNode:
    if z.ndim != 2 or z.shape[1] != 4:
        raise ValueError(f"Linkage matrix must have shape (n-1, 4), got {z.shape}")
    m = z.shape[0]
    n_leaves = m + 1
    nodes: dict[int, tuple[_TreeNode, float]] = {
        i: (_TreeNode(name=str(i)), 0.0) for i in range(n_leaves)
    }
    for k in range(m):
        c1, c2, dist = int(z[k, 0]), int(z[k, 1]), float(z[k, 2])
        n1, h1 = nodes[c1]
        n2, h2 = nodes[c2]
        n1.length = max(0.0, dist - h1)
        n2.length = max(0.0, dist - h2)
        parent = _TreeNode(name=f"C{k}", length=0.0, children=[n1, n2])
        nodes[n_leaves + k] = (parent, dist)
    return nodes[n_leaves + m - 1][0]


def phylogeny(
    ax: Any,
    tree: Any,
    orientation: str = "right",
    branch_color: str = "#22252A",
    linewidth: float = 1.2,
    show_labels: bool = True,
    fontsize: float = 8.0,
    node_size: float = 0.0,
    *,
    circular: bool = False,
    polar: bool = False,
    start: float = 0.0,
    end: float = 360.0,
    r_lim: tuple[float, float] = (0.15, 0.92),
    align_leaf_label: bool = True,
    ladderize: bool = False,
    reverse: bool = False,
) -> Any:
    """Plot a rectangular or circular/polar phylogram from Newick, nested dict, or linkage matrix."""
    if isinstance(tree, str):
        root = _parse_newick(tree)
    elif isinstance(tree, Mapping):
        root = _parse_dict_tree(tree)
    else:
        root = _parse_linkage_tree(np.asarray(tree, dtype=np.float64))

    def _apply_order(node: _TreeNode) -> int:
        if not node.children:
            return 1
        counts = [(ch, _apply_order(ch), idx) for idx, ch in enumerate(node.children)]
        if ladderize:
            counts.sort(key=lambda item: (item[1], item[2]))
        if reverse:
            counts.reverse()
        node.children = [item[0] for item in counts]
        return sum(item[1] for item in counts)

    if ladderize or reverse:
        _apply_order(root)

    # Determine whether any explicit branch lengths exist.
    has_lengths = False

    def _check_lengths(node: _TreeNode) -> None:
        nonlocal has_lengths
        if node.length is not None and node.length > 0.0:
            has_lengths = True
        for ch in node.children:
            _check_lengths(ch)

    _check_lengths(root)

    leaf_counter = 0
    depths: dict[int, float] = {}
    slots: dict[int, float] = {}
    leaves: list[_TreeNode] = []
    all_nodes: list[_TreeNode] = []

    def _layout(node: _TreeNode, cur_depth: float) -> float:
        nonlocal leaf_counter
        depths[id(node)] = cur_depth
        all_nodes.append(node)
        if not node.children:
            s = float(leaf_counter)
            leaf_counter += 1
            slots[id(node)] = s
            leaves.append(node)
            return s
        child_slots = []
        for ch in node.children:
            elen = float(ch.length) if (has_lengths and ch.length is not None) else 1.0
            child_slots.append(_layout(ch, cur_depth + max(0.0, elen)))
        s = 0.5 * (child_slots[0] + child_slots[-1])
        slots[id(node)] = s
        return s

    _layout(root, 0.0)
    max_depth = max(depths.values()) if depths else 1.0
    if max_depth <= 0.0:
        max_depth = 1.0
    n_leaves = max(1, len(leaves))
    max_slot = max(0.0, float(n_leaves - 1))

    if circular or polar:
        r_min, r_max = float(r_lim[0]), float(r_lim[1])
        r_span = max(0.05, r_max - r_min)
        start_rad = math.radians(float(start))
        end_rad = math.radians(float(end))
        ang_span = end_rad - start_rad
        full_circle = abs(float(end) - float(start)) >= 359.9
        denom = float(n_leaves) if full_circle else max(1.0, max_slot)

        def _rad(d: float) -> float:
            return r_min + (d / max_depth) * r_span

        def _theta(s: float) -> float:
            return start_rad + (s / denom) * ang_span

        def _draw_circular(node: _TreeNode) -> None:
            if not node.children:
                return
            rp = _rad(depths[id(node)])
            ch_thetas = [_theta(slots[id(ch)]) for ch in node.children]
            th_lo, th_hi = min(ch_thetas), max(ch_thetas)
            if abs(th_hi - th_lo) > 1e-8 and rp > 1e-8:
                arc = _arc_pts(rp, th_lo, th_hi, min_steps=10)
                ax.plot(
                    arc[:, 0],
                    arc[:, 1],
                    color=branch_color,
                    linewidth=float(linewidth),
                )
            for ch, th_c in zip(node.children, ch_thetas):
                rc_c = _rad(depths[id(ch)])
                ca, sa = math.cos(th_c), math.sin(th_c)
                ax.plot(
                    [rp * ca, rc_c * ca],
                    [rp * sa, rc_c * sa],
                    color=branch_color,
                    linewidth=float(linewidth),
                )
                _draw_circular(ch)

        _draw_circular(root)

        if node_size > 0.0:
            pts = np.array(
                [
                    (
                        _rad(depths[id(nd)]) * math.cos(_theta(slots[id(nd)])),
                        _rad(depths[id(nd)]) * math.sin(_theta(slots[id(nd)])),
                    )
                    for nd in all_nodes
                ],
                dtype=np.float64,
            )
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=float(node_size),
                color=branch_color,
                edgewidth=0.0,
            )

        max_chars = 0
        r_pad = max(0.035, 0.04 * r_span)
        if show_labels:
            for lf in leaves:
                if not lf.name:
                    continue
                max_chars = max(max_chars, len(lf.name))
                rl = _rad(depths[id(lf)])
                th = _theta(slots[id(lf)])
                ca, sa = math.cos(th), math.sin(th)
                if align_leaf_label:
                    if rl < r_max - 1e-4:
                        ax.plot(
                            [rl * ca, r_max * ca],
                            [rl * sa, r_max * sa],
                            color="#9CA3AF",
                            linewidth=max(0.5, float(linewidth) * 0.6),
                            linestyle=":",
                            alpha=0.8,
                        )
                    r_txt = r_max + r_pad
                else:
                    r_txt = rl + r_pad
                deg = math.degrees(th) % 360.0
                # SVG rotation_deg is clockwise in screen coords (y-down),
                # while math angles are counter-clockwise (y-up).
                if 90.0 <= deg < 270.0:
                    rot = 180.0 - deg
                    ha = "right"
                else:
                    rot = 360.0 - deg if deg >= 270.0 else -deg
                    ha = "left"
                ax.text(
                    r_txt * ca,
                    r_txt * sa,
                    lf.name,
                    fontsize=float(fontsize),
                    ha=ha,
                    color="#22252A",
                    rotation_deg=rot,
                )

        if show_labels and max_chars > 0:
            label_extent = max(
                0.24 * max(1.0, r_max),
                (0.04 + 0.032 * max_chars)
                * (max(1.0, float(fontsize)) / 8.0)
                * max(1.0, r_max),
            )
            lim = r_max + r_pad + label_extent
        else:
            lim = r_max + 0.08 * max(1.0, r_max)
        ax.format(
            xlim=(-lim, lim),
            ylim=(-lim, lim),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
        return ax

    orient = str(orientation).strip().lower()

    def _map(d: float, s: float) -> tuple[float, float]:
        if orient == "right":
            return (d, s)
        if orient == "left":
            return (max_depth - d, s)
        if orient in ("up", "top"):
            return (s, d)
        if orient in ("down", "bottom"):
            return (s, max_depth - d)
        raise ValueError(
            f"Unknown orientation {orientation!r}; expected 'right', 'left', 'up', or 'down'"
        )

    # Draw orthogonal elbows
    def _draw(node: _TreeNode) -> None:
        pd = depths[id(node)]
        for ch in node.children:
            cd = depths[id(ch)]
            cs = slots[id(ch)]
            ps = slots[id(node)]
            p0 = _map(pd, ps)
            elbow = _map(pd, cs)
            p1 = _map(cd, cs)
            ax.plot(
                [p0[0], elbow[0], p1[0]],
                [p0[1], elbow[1], p1[1]],
                color=branch_color,
                linewidth=float(linewidth),
            )
            _draw(ch)

    _draw(root)

    if node_size > 0.0:
        pts = np.array(
            [_map(depths[id(nd)], slots[id(nd)]) for nd in all_nodes], dtype=np.float64
        )
        ax.scatter(
            pts[:, 0], pts[:, 1], s=float(node_size), color=branch_color, edgewidth=0.0
        )

    if show_labels:
        d_pad = 0.03 * max_depth
        for lf in leaves:
            if not lf.name:
                continue
            ld = depths[id(lf)]
            ls = slots[id(lf)]
            if orient == "right":
                lx, ly = _map(ld + d_pad, ls)
                ha = "left"
            elif orient == "left":
                lx, ly = _map(ld + d_pad, ls)
                ha = "right"
            elif orient in ("up", "top"):
                lx, ly = _map(ld + d_pad, ls)
                ha = "center"
            else:
                lx, ly = _map(ld + d_pad, ls)
                ha = "center"
            ax.text(lx, ly, lf.name, fontsize=float(fontsize), ha=ha, color="#22252A")

    s_pad = max(0.5, 0.1 * max(1.0, max_slot))
    lbl_extra = 0.28 * max_depth if show_labels else 0.06 * max_depth
    if orient == "right":
        ax.format(
            xlim=(-0.05 * max_depth, max_depth + lbl_extra),
            ylim=(-s_pad, max_slot + s_pad),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    elif orient == "left":
        ax.format(
            xlim=(-lbl_extra, max_depth + 0.05 * max_depth),
            ylim=(-s_pad, max_slot + s_pad),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    elif orient in ("up", "top"):
        ax.format(
            xlim=(-s_pad, max_slot + s_pad),
            ylim=(-0.05 * max_depth, max_depth + lbl_extra),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    else:
        ax.format(
            xlim=(-s_pad, max_slot + s_pad),
            ylim=(-lbl_extra, max_depth + 0.05 * max_depth),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    return ax


def _normalize_sectors(sectors: Any) -> list[tuple[str, float]]:
    if isinstance(sectors, Mapping):
        out = [(str(k), float(v)) for k, v in sectors.items()]
    else:
        out = []
        for item in sectors:
            if isinstance(item, Mapping):
                name = str(item["name"])
                length = float(
                    item.get("length", item.get("size", item.get("end", 1.0)))
                )
                out.append((name, length))
            else:
                out.append((str(item[0]), float(item[1])))
    return [(nm, max(0.0, ln)) for nm, ln in out]


def _parse_bed_record(rec: Any) -> tuple[str, float, float, str, float, str | None]:
    if isinstance(rec, Mapping):
        chrom = str(rec.get("chrom", rec.get("sector", rec.get("chr", ""))))
        start = float(rec["start"])
        end = float(rec["end"])
        name = str(rec.get("name", ""))
        score = float(rec.get("score", 1.0))
        color = str(rec["color"]) if rec.get("color") is not None else None
        return chrom, start, end, name, score, color
    chrom = str(rec[0])
    start = float(rec[1])
    end = float(rec[2])
    name = str(rec[3]) if len(rec) >= 4 and rec[3] is not None else ""
    score = float(rec[4]) if len(rec) >= 5 and rec[4] is not None else 1.0
    color = (
        str(rec[5])
        if len(rec) >= 6 and isinstance(rec[5], str) and rec[5].startswith("#")
        else None
    )
    return chrom, start, end, name, score, color


def circos(
    ax: Any,
    sectors: Any,
    tracks: Sequence[Mapping[str, Any]] | None = None,
    links: Sequence[Any] | None = None,
    gap_deg: float = 3.0,
    colors: Any = None,
    fontsize: float = 8.0,
) -> Any:
    """Draw a circular multi-sector genomic Circos plot with ideogram, tracks, and Bezier links."""
    sec_list = _normalize_sectors(sectors)
    n = len(sec_list)
    if n == 0:
        return ax

    total_len = sum(ln for _, ln in sec_list)
    if total_len <= 0.0:
        return ax

    gap_rad = math.radians(max(0.0, float(gap_deg)))
    total_gap = gap_rad * n
    if total_gap >= 1.8 * math.pi:
        gap_rad = (0.5 * math.pi) / n
        total_gap = gap_rad * n
    usable_rad = 2.0 * math.pi - total_gap

    cursor = 0.5 * math.pi
    sec_map: dict[str, tuple[float, float, float, str]] = {}
    palette = _pick_colors(n, colors=colors)
    for i, (name, length) in enumerate(sec_list):
        span = usable_rad * (length / total_len)
        t0 = cursor
        t1 = cursor - span
        sec_map[name] = (t0, t1, max(1e-12, length), palette[i])
        cursor = t1 - gap_rad

    def _to_angle(sector_name: str, pos: float) -> float:
        t0, t1, length, _ = sec_map[sector_name]
        frac = min(1.0, max(0.0, float(pos) / length))
        return t0 + (t1 - t0) * frac

    # Outer ideogram ring
    r_ideo_in, r_ideo_out = 0.90, 1.00
    for name, (t0, t1, _, col) in sec_map.items():
        if abs(t0 - t1) > 1e-9:
            ax.add_polygon(
                _annular_sector_poly(r_ideo_in, r_ideo_out, t0, t1),
                facecolor=col,
                edgecolor="#FFFFFF",
                edgewidth=0.6,
                alpha=0.95,
            )
        tm = 0.5 * (t0 + t1)
        ha = (
            "center"
            if abs(math.cos(tm)) < 0.2
            else ("left" if math.cos(tm) > 0.0 else "right")
        )
        ax.text(
            1.11 * math.cos(tm),
            1.11 * math.sin(tm),
            name,
            fontsize=float(fontsize),
            ha=ha,
            color="#22252A",
        )

    # Concentric tracks moving inward from ideogram
    r_cur = r_ideo_in - 0.03
    track_h_default = 0.13
    track_gap = 0.025
    for trk in tracks or ():
        ttype = str(trk.get("type", "line")).strip().lower()
        height = float(trk.get("height", track_h_default))
        r_hi = float(trk.get("r_outer", r_cur))
        r_lo = float(trk.get("r_inner", max(0.18, r_hi - height)))
        r_cur = r_lo - track_gap
        trk_alpha = float(trk.get("alpha", 0.82))
        trk_color = trk.get("color")
        trk_data = trk.get("data", {})

        # Subtle background arc bands per sector
        for name, (t0, t1, _, _) in sec_map.items():
            if abs(t0 - t1) > 1e-9:
                ax.add_polygon(
                    _annular_sector_poly(r_lo, r_hi, t0, t1),
                    facecolor="#F3F4F6",
                    edgecolor="#D0D4D9",
                    edgewidth=0.35,
                    alpha=0.55,
                )

        if ttype == "bed":
            records = (
                trk_data
                if not isinstance(trk_data, Mapping)
                else [r for lst in trk_data.values() for r in lst]
            )
            for rec in records:
                chrom, s, e, _nm, _sc, rec_col = _parse_bed_record(rec)
                if chrom not in sec_map:
                    continue
                a0 = _to_angle(chrom, s)
                a1 = _to_angle(chrom, e)
                if abs(a0 - a1) < 1e-4:
                    a1 = a0 - 0.008
                use_col = (
                    rec_col
                    if rec_col is not None
                    else (trk_color if trk_color is not None else sec_map[chrom][3])
                )
                ax.add_polygon(
                    _annular_sector_poly(r_lo, r_hi, a0, a1, min_steps=4),
                    facecolor=use_col,
                    edgecolor="none",
                    edgewidth=0.0,
                    alpha=trk_alpha,
                )
            continue

        # Normalize per-sector numeric tracks (`{sec: vals}` or `{sec: (pos, vals)}`)
        per_sec: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        all_vals: list[np.ndarray] = []
        if isinstance(trk_data, Mapping):
            for sec_name, item in trk_data.items():
                if sec_name not in sec_map:
                    continue
                _, _, sec_len, _ = sec_map[sec_name]
                if isinstance(item, tuple) and len(item) == 2:
                    p_arr = np.asarray(item[0], dtype=np.float64).ravel()
                    v_arr = np.asarray(item[1], dtype=np.float64).ravel()
                else:
                    v_arr = np.asarray(item, dtype=np.float64).ravel()
                    p_arr = (
                        np.linspace(0.0, sec_len, v_arr.size)
                        if v_arr.size > 1
                        else np.array([0.5 * sec_len])
                    )
                per_sec[sec_name] = (p_arr, v_arr)
                fin = v_arr[np.isfinite(v_arr)]
                if fin.size > 0:
                    all_vals.append(fin)
        if not all_vals:
            continue
        concat_v = np.concatenate(all_vals)
        vmin = float(trk["vmin"]) if "vmin" in trk else float(np.min(concat_v))
        vmax = float(trk["vmax"]) if "vmax" in trk else float(np.max(concat_v))
        vspan = vmax - vmin if vmax > vmin else 1.0

        if ttype == "heatmap":
            cm = Colormap(trk.get("cmap", "Viridis"))
            for sec_name, (p_arr, v_arr) in per_sec.items():
                _, _, sec_len, _ = sec_map[sec_name]
                k = v_arr.size
                if k == 0:
                    continue
                edges = np.linspace(0.0, sec_len, k + 1)
                for j in range(k):
                    val = float(v_arr[j])
                    if not math.isfinite(val):
                        continue
                    t_norm = (val - vmin) / vspan
                    a0 = _to_angle(sec_name, float(edges[j]))
                    a1 = _to_angle(sec_name, float(edges[j + 1]))
                    ax.add_polygon(
                        _annular_sector_poly(r_lo, r_hi, a0, a1, min_steps=3),
                        facecolor=cm.sample(t_norm),
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=trk_alpha,
                    )
        elif ttype == "bar":
            for sec_name, (p_arr, v_arr) in per_sec.items():
                _, _, sec_len, sec_col = sec_map[sec_name]
                use_col = trk_color if trk_color is not None else sec_col
                k = v_arr.size
                if k == 0:
                    continue
                edges = np.linspace(0.0, sec_len, k + 1)
                for j in range(k):
                    val = float(v_arr[j])
                    if not math.isfinite(val):
                        continue
                    frac = min(1.0, max(0.0, (val - vmin) / vspan))
                    r_top = r_lo + frac * (r_hi - r_lo)
                    if r_top <= r_lo + 1e-6:
                        continue
                    a0 = _to_angle(sec_name, float(edges[j]))
                    a1 = _to_angle(sec_name, float(edges[j + 1]))
                    ax.add_polygon(
                        _annular_sector_poly(r_lo, r_top, a0, a1, min_steps=3),
                        facecolor=use_col,
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=trk_alpha,
                    )
        elif ttype == "scatter":
            ms = float(trk.get("s", 10.0))
            for sec_name, (p_arr, v_arr) in per_sec.items():
                use_col = trk_color if trk_color is not None else sec_map[sec_name][3]
                angs = np.array([_to_angle(sec_name, float(p)) for p in p_arr])
                fracs = np.clip((v_arr - vmin) / vspan, 0.0, 1.0)
                rs = r_lo + fracs * (r_hi - r_lo)
                valid = np.isfinite(rs)
                if np.any(valid):
                    ax.scatter(
                        rs[valid] * np.cos(angs[valid]),
                        rs[valid] * np.sin(angs[valid]),
                        s=ms,
                        color=use_col,
                        alpha=trk_alpha,
                        edgewidth=0.0,
                    )
        else:  # "line"
            lw = float(trk.get("lw", trk.get("linewidth", 1.1)))
            for sec_name, (p_arr, v_arr) in per_sec.items():
                use_col = trk_color if trk_color is not None else sec_map[sec_name][3]
                angs = np.array([_to_angle(sec_name, float(p)) for p in p_arr])
                fracs = np.clip((v_arr - vmin) / vspan, 0.0, 1.0)
                rs = r_lo + fracs * (r_hi - r_lo)
                valid = np.isfinite(rs)
                for s_i, e_i in _finite_runs(valid):
                    if e_i - s_i >= 2:
                        ax.plot(
                            rs[s_i:e_i] * np.cos(angs[s_i:e_i]),
                            rs[s_i:e_i] * np.sin(angs[s_i:e_i]),
                            color=use_col,
                            linewidth=lw,
                            alpha=trk_alpha,
                        )

    # Inner quadratic-Bezier links
    r_link = max(0.14, r_cur)
    for lk in links or ():
        if isinstance(lk, Mapping):
            s1 = str(lk.get("source", lk.get("chrom1", "")))
            s2 = str(lk.get("target", lk.get("chrom2", "")))
            p1_lo = float(lk.get("start1", lk.get("pos1", 0.0)))
            p1_hi = float(lk.get("end1", p1_lo))
            p2_lo = float(lk.get("start2", lk.get("pos2", 0.0)))
            p2_hi = float(lk.get("end2", p2_lo))
            l_col = lk.get("color")
            l_alpha = float(lk.get("alpha", 0.55))
        elif (
            len(lk) >= 6
            and isinstance(lk[4], (int, float, np.number))
            and isinstance(lk[5], (int, float, np.number))
        ):
            s1, p1_lo, p1_hi, s2, p2_lo, p2_hi = (
                str(lk[0]),
                float(lk[1]),
                float(lk[2]),
                str(lk[3]),
                float(lk[4]),
                float(lk[5]),
            )
            l_col = lk[6] if len(lk) >= 7 else None
            l_alpha = float(lk[7]) if len(lk) >= 8 else 0.55
        else:
            s1, p1_lo, s2, p2_lo = str(lk[0]), float(lk[1]), str(lk[2]), float(lk[3])
            p1_hi, p2_hi = p1_lo, p2_lo
            l_col = lk[4] if len(lk) >= 5 else None
            l_alpha = float(lk[5]) if len(lk) >= 6 else 0.55

        if s1 not in sec_map or s2 not in sec_map:
            continue
        use_col = str(l_col) if l_col is not None else sec_map[s1][3]
        if p1_hi > p1_lo and p2_hi > p2_lo:
            a0, a1 = _to_angle(s1, p1_lo), _to_angle(s1, p1_hi)
            b0, b1 = _to_angle(s2, p2_lo), _to_angle(s2, p2_hi)
            c1 = _quad_bezier_pts(
                (r_link * math.cos(a1), r_link * math.sin(a1)),
                (0.0, 0.0),
                (r_link * math.cos(b0), r_link * math.sin(b0)),
                steps=20,
            )
            arc_b = _arc_pts(r_link, b0, b1, min_steps=4)
            c2 = _quad_bezier_pts(
                (r_link * math.cos(b1), r_link * math.sin(b1)),
                (0.0, 0.0),
                (r_link * math.cos(a0), r_link * math.sin(a0)),
                steps=20,
            )
            arc_a = _arc_pts(r_link, a0, a1, min_steps=4)
            poly = np.vstack([c1, arc_b[1:], c2[1:], arc_a[1:-1]])
            ax.add_polygon(
                poly, facecolor=use_col, edgecolor="none", edgewidth=0.0, alpha=l_alpha
            )
        else:
            a = _to_angle(s1, p1_lo)
            b = _to_angle(s2, p2_lo)
            curve = _quad_bezier_pts(
                (r_link * math.cos(a), r_link * math.sin(a)),
                (0.0, 0.0),
                (r_link * math.cos(b), r_link * math.sin(b)),
                steps=26,
            )
            ax.plot(
                curve[:, 0], curve[:, 1], color=use_col, linewidth=1.2, alpha=l_alpha
            )

    ax.format(
        xlim=(-1.35, 1.35),
        ylim=(-1.30, 1.30),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    return ax


def circos_bed(
    ax: Any,
    sectors: Any,
    bed_records: Any,
    links: Sequence[Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Convenience Circos wrapper rendering one or more BED interval tracks."""
    if isinstance(bed_records, Mapping):
        tracks = [
            {"type": "bed", "name": str(k), "data": v} for k, v in bed_records.items()
        ]
    else:
        tracks = [{"type": "bed", "data": list(bed_records)}]
    return circos(ax, sectors, tracks=tracks, links=links, **kwargs)


def bed(
    ax: Any,
    bed_records: Sequence[Any],
    *,
    color: str | None = None,
    colors: Any = None,
    row_height: float = 0.6,
    alpha: float = 0.88,
    edgecolor: str = "#22252A",
    fontsize: float = 7.5,
    show_labels: bool = True,
) -> Any:
    """Plot linear genomic BED interval tracks grouped by chromosome."""
    parsed = [_parse_bed_record(rec) for rec in bed_records]
    if not parsed:
        return ax

    chroms: list[str] = []
    chrom_idx: dict[str, int] = {}
    for ch, *_ in parsed:
        if ch not in chrom_idx:
            chrom_idx[ch] = len(chroms)
            chroms.append(ch)

    palette = _pick_colors(len(chroms), colors=colors if colors is not None else color)
    rh = max(0.1, float(row_height))
    half_h = 0.5 * rh

    for ch, start, end, name, _score, rec_col in parsed:
        row = float(chrom_idx[ch])
        w = max(1e-6, end - start)
        use_col = rec_col if rec_col is not None else palette[chrom_idx[ch]]
        ax.add_rect(
            start,
            row - half_h,
            w,
            rh,
            facecolor=use_col,
            edgecolor=edgecolor,
            edgewidth=0.6,
            alpha=float(alpha),
        )
        if show_labels and name:
            ax.text(
                start + 0.5 * w,
                row + half_h + 0.08,
                name,
                fontsize=float(fontsize),
                ha="center",
                color="#22252A",
            )

    ax.format(
        yticks=[float(i) for i in range(len(chroms))],
        yticklabels=chroms,
        ylim=(-0.7, len(chroms) - 0.1),
        grid=False,
    )
    return ax


def _extract_geo_rings(geom: Any) -> list[np.ndarray]:
    """Extract exterior `(N, 2)` polygon rings from GeoJSON dicts, `__geo_interface__`, or arrays."""
    if hasattr(geom, "__geo_interface__"):
        geom = geom.__geo_interface__
    if isinstance(geom, Mapping):
        gtype = str(geom.get("type", ""))
        if gtype == "Feature":
            return _extract_geo_rings(geom["geometry"])
        if gtype == "Polygon":
            coords = geom.get("coordinates", ())
            return [np.asarray(coords[0], dtype=np.float64)] if coords else []
        if gtype == "MultiPolygon":
            rings: list[np.ndarray] = []
            for poly_coords in geom.get("coordinates", ()):
                if poly_coords:
                    rings.append(np.asarray(poly_coords[0], dtype=np.float64))
            return rings
        return []

    arr_like = geom
    if isinstance(arr_like, np.ndarray):
        if arr_like.ndim == 2 and arr_like.shape[1] == 2:
            return [arr_like.astype(np.float64, copy=False)]
        if arr_like.ndim == 3 and arr_like.shape[2] == 2:
            return [
                arr_like[i].astype(np.float64, copy=False)
                for i in range(arr_like.shape[0])
            ]
    if (
        isinstance(arr_like, Sequence)
        and not isinstance(arr_like, (str, bytes))
        and len(arr_like) > 0
    ):
        first = arr_like[0]
        if (
            isinstance(first, (Sequence, np.ndarray))
            and not isinstance(first, (str, bytes))
            and len(first) == 2
            and isinstance(first[0], (int, float, np.number))
        ):
            return [np.asarray(arr_like, dtype=np.float64)]
        rings = []
        for sub in arr_like:
            rings.extend(_extract_geo_rings(sub))
        return rings
    return []


_COUNTRY_ALIASES: dict[str, str] = {
    "usa": "United States of America",
    "us": "United States of America",
    "united states": "United States of America",
    "uk": "United Kingdom",
    "gb": "United Kingdom",
    "gbr": "United Kingdom",
    "great britain": "United Kingdom",
    "russia": "Russia",
    "south korea": "South Korea",
    "north korea": "North Korea",
    "czechia": "Czechia",
    "czech republic": "Czechia",
}


def _resolve_country_geometries(
    country_values: Mapping[str, float],
) -> tuple[list[Any], list[float]]:
    lookup: dict[str, float] = {}
    for k, v in country_values.items():
        key_norm = str(k).strip().lower()
        lookup[key_norm] = float(v)
        if key_norm in _COUNTRY_ALIASES:
            lookup[_COUNTRY_ALIASES[key_norm].lower()] = float(v)

    geoms: list[Any] = []
    vals: list[float] = []

    try:
        import os
        import cartopy.io.shapereader as shpreader  # type: ignore[import-not-found]

        shp_path = shpreader.natural_earth(
            resolution="110m", category="cultural", name="admin_0_countries"
        )
        if shp_path and os.path.exists(shp_path):
            for rec in shpreader.Reader(shp_path).records():
                attrs = rec.attributes
                candidates = [
                    attrs.get("ISO_A3"),
                    attrs.get("ADM0_A3"),
                    attrs.get("ISO_A2"),
                    attrs.get("NAME"),
                    attrs.get("NAME_LONG"),
                    attrs.get("ADMIN"),
                    attrs.get("FORMAL_EN"),
                    attrs.get("SOVEREIGNT"),
                ]
                matched_val = float("nan")
                for cand in candidates:
                    if cand is None:
                        continue
                    ck = str(cand).strip().lower()
                    if ck and ck != "-99" and ck in lookup:
                        matched_val = lookup[ck]
                        break
                geoms.append(rec.geometry)
                vals.append(matched_val)
            if geoms:
                return geoms, vals
    except Exception:
        pass

    # Fallback lightweight country bounding polygons if cartopy Natural Earth is unavailable.
    fallback_boxes: dict[str, tuple[float, float, float, float]] = {
        "usa": (-125.0, -66.0, 24.0, 49.0),
        "can": (-141.0, -52.0, 42.0, 70.0),
        "mex": (-117.0, -86.0, 14.0, 32.0),
        "bra": (-74.0, -34.0, -34.0, 5.0),
        "gbr": (-8.0, 2.0, 50.0, 59.0),
        "fra": (-5.0, 8.0, 42.0, 51.0),
        "deu": (6.0, 15.0, 47.0, 55.0),
        "chn": (73.0, 135.0, 18.0, 53.0),
        "ind": (68.0, 97.0, 8.0, 35.0),
        "jpn": (129.0, 146.0, 31.0, 45.0),
        "aus": (113.0, 154.0, -44.0, -10.0),
    }
    for code, (x0, x1, y0, y1) in fallback_boxes.items():
        poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        geoms.append(poly)
        vals.append(lookup.get(code, float("nan")))
    return geoms, vals


def choropleth(
    ax: Any,
    geometries: Any,
    values: Any = None,
    cmap: Any = "Viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    edgecolor: str = "#22252A",
    edgewidth: float = 0.5,
    alpha: float = 0.9,
    colorbar: bool = True,
    label: str | None = None,
    *,
    country: bool = False,
    missing_kw: Mapping[str, Any] | None = None,
) -> Mappable:
    """Plot a choropleth map from polygons, GeoJSON, GeoDataFrame, or country names/ISO codes."""
    geom_list: list[Any]
    raw_vals = values

    if country:
        if isinstance(geometries, Mapping):
            c_map = {str(k): float(v) for k, v in geometries.items()}
        else:
            names = list(geometries)
            if raw_vals is None:
                c_map = {str(n): float("nan") for n in names}
            else:
                v_list = list(raw_vals)
                c_map = {str(n): float(v) for n, v in zip(names, v_list)}
        geom_list, raw_vals = _resolve_country_geometries(c_map)
    elif (
        isinstance(geometries, Mapping)
        and geometries.get("type") == "FeatureCollection"
    ):
        features = list(geometries.get("features", ()))
        geom_list = [f["geometry"] for f in features]
        if isinstance(raw_vals, str):
            raw_vals = [
                f.get("properties", {}).get(raw_vals, float("nan")) for f in features
            ]
    elif hasattr(geometries, "geometry"):
        geom_list = list(geometries.geometry)
        if isinstance(raw_vals, str) and hasattr(geometries, "__getitem__"):
            raw_vals = list(geometries[raw_vals])
    else:
        geom_list = list(geometries)

    val_arr = np.asarray(raw_vals, dtype=np.float64).ravel()
    if len(geom_list) != val_arr.size:
        raise ValueError(
            f"geometries count ({len(geom_list)}) != values count ({val_arr.size})"
        )

    finite = val_arr[np.isfinite(val_arr)]
    dmin = float(np.min(finite)) if finite.size > 0 else 0.0
    dmax = float(np.max(finite)) if finite.size > 0 else 1.0
    eff_vmin = float(vmin) if vmin is not None else dmin
    eff_vmax = float(vmax) if vmax is not None else dmax
    span = eff_vmax - eff_vmin if eff_vmax > eff_vmin else 1.0

    mk = dict(missing_kw) if missing_kw is not None else {}
    miss_fc = str(mk.get("facecolor", mk.get("color", "#e5e7eb")))
    miss_ec = str(mk.get("edgecolor", edgecolor))
    miss_ew = float(mk.get("edgewidth", mk.get("linewidth", edgewidth)))
    miss_alpha = float(mk.get("alpha", alpha))
    miss_hatch = mk.get("hatch")

    cm = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
    for geom, v in zip(geom_list, val_arr):
        rings = _extract_geo_rings(geom)
        if not rings:
            continue
        is_fin = math.isfinite(float(v))
        col = cm.sample((float(v) - eff_vmin) / span) if is_fin else miss_fc
        ec = edgecolor if is_fin else miss_ec
        ew = float(edgewidth) if is_fin else miss_ew
        al = float(alpha) if is_fin else miss_alpha
        ht = None if is_fin else miss_hatch
        for ring in rings:
            if ring.ndim == 2 and ring.shape[0] >= 3 and ring.shape[1] >= 2:
                pts = ring[:, :2]
                valid = np.all(np.isfinite(pts), axis=1)
                if np.count_nonzero(valid) >= 3:
                    ax.add_polygon(
                        pts[valid],
                        facecolor=col,
                        edgecolor=ec,
                        edgewidth=ew,
                        alpha=al,
                        hatch=ht,
                    )

    mappable = Mappable(cm.to_plotato_name(), eff_vmin, eff_vmax, ax._id)
    ax._last_mappable = mappable
    ax.format(aspect="equal", grid=False)
    if colorbar:
        ax.colorbar(mappable, label=label)
    return mappable


def _anchor_to_bounds(
    anchor: str | Sequence[float], size: float | Sequence[float]
) -> list[float]:
    if isinstance(size, Sequence) and not isinstance(size, (str, bytes)):
        w, h = float(size[0]), float(size[1])
    else:
        w = h = float(size)
    if isinstance(anchor, Sequence) and not isinstance(anchor, (str, bytes)):
        return [float(anchor[0]), float(anchor[1]), w, h]
    key = str(anchor).strip().lower()
    pad = 0.03
    if key in ("ur", "upper right"):
        return [1.0 - w - pad, 1.0 - h - pad, w, h]
    if key in ("ul", "upper left"):
        return [pad, 1.0 - h - pad, w, h]
    if key in ("ll", "lower left"):
        return [pad, pad, w, h]
    if key in ("lr", "lower right"):
        return [1.0 - w - pad, pad, w, h]
    if key in ("uc", "upper center"):
        return [0.5 - 0.5 * w, 1.0 - h - pad, w, h]
    if key in ("lc", "lower center"):
        return [0.5 - 0.5 * w, pad, w, h]
    return [1.0 - w - pad, 1.0 - h - pad, w, h]


def hawkeye(
    ax: Any,
    extent: Sequence[float],
    bounds: Sequence[float] | None = None,
    proj: str = "pcarree",
    box_color: str = "#d62728",
    box_lw: float = 1.5,
    *,
    size: float | Sequence[float] = 0.25,
    anchor: str | Sequence[float] = "ur",
    connector: bool = True,
    shape: str = "box",
    target: str = "box",
    indicator_kw: Mapping[str, Any] | None = None,
    overview_extent: Sequence[float] | None = None,
) -> Any:
    """Add an inset geographic overview map highlighting a region `(lon0, lon1, lat0, lat1)` or point `(lon, lat)`."""
    arg_vals = [float(v) for v in extent]
    if len(arg_vals) not in (2, 4):
        raise ValueError(
            f"hawkeye() expects a 4-tuple (lon0, lon1, lat0, lat1) or 2-tuple (lon, lat), got {extent!r}"
        )

    ind_kw = dict(indicator_kw) if indicator_kw is not None else {}
    ind_col = str(ind_kw.get("color", ind_kw.get("edgecolor", box_color)))
    ind_lw = float(ind_kw.get("linewidth", ind_kw.get("lw", box_lw)))

    proj_key = str(proj).strip().lower()
    canon_proj = _GEO_PROJECTION_ALIASES.get(proj_key)
    if canon_proj is None:
        raise ValueError(f"Unknown geo projection for hawkeye(): {proj!r}")

    if len(arg_vals) == 4:
        lon0, lon1, lat0, lat1 = arg_vals
        eff_bounds = list(bounds) if bounds is not None else [0.03, 0.03, 0.28, 0.24]
        center_lon = 0.5 * (lon0 + lon1) if canon_proj == "orthographic" else None
        center_lat = 0.5 * (lat0 + lat1) if canon_proj == "orthographic" else None
    else:
        tx, ty = arg_vals[0], arg_vals[1]
        eff_bounds = (
            list(bounds) if bounds is not None else _anchor_to_bounds(anchor, size)
        )
        center_lon = tx if canon_proj == "orthographic" else None
        center_lat = ty if canon_proj == "orthographic" else None

    inset = ax.inset_axes([float(b) for b in eff_bounds], indicate_zoom=False)
    inset._handle.set_axes_projection_geo(
        inset._id,
        projection=canon_proj,
        center_lon=center_lon,
        center_lat=center_lat,
        show_coastlines=True,
        show_graticules=True,
        ocean_color="#dcebf8",
        land_color="#ebe6dc",
        show_borders=False,
        show_rivers=False,
    )

    if len(arg_vals) == 4:
        if str(target).strip().lower() == "circle":
            cx, cy = 0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)
            rx, ry = 0.5 * abs(lon1 - lon0), 0.5 * abs(lat1 - lat0)
            th = np.linspace(0.0, 2.0 * np.pi, 65)
            inset.plot(
                cx + rx * np.cos(th),
                cy + ry * np.sin(th),
                color=ind_col,
                linewidth=ind_lw,
            )
        else:
            n_edge = 24
            bottom_lon = np.linspace(lon0, lon1, n_edge)
            bottom_lat = np.full(n_edge, lat0)
            right_lon = np.full(n_edge, lon1)
            right_lat = np.linspace(lat0, lat1, n_edge)
            top_lon = np.linspace(lon1, lon0, n_edge)
            top_lat = np.full(n_edge, lat1)
            left_lon = np.full(n_edge, lon0)
            left_lat = np.linspace(lat1, lat0, n_edge)
            box_lon = np.concatenate(
                [bottom_lon, right_lon[1:], top_lon[1:], left_lon[1:]]
            )
            box_lat = np.concatenate(
                [bottom_lat, right_lat[1:], top_lat[1:], left_lat[1:]]
            )
            inset.plot(box_lon, box_lat, color=ind_col, linewidth=ind_lw)
    else:
        tx, ty = arg_vals[0], arg_vals[1]
        if overview_extent is not None and len(overview_extent) == 4:
            e0, e1, e2, e3 = (float(v) for v in overview_extent)
            inset.format(lonlim=(e0, e1), latlim=(e2, e3))
        else:
            inset.format(lonlim=(-180.0, 180.0), latlim=(-85.0, 85.0))

        if str(target).strip().lower() == "circle":
            th = np.linspace(0.0, 2.0 * np.pi, 49)
            inset.plot(
                tx + 8.0 * np.cos(th),
                ty + 8.0 * np.sin(th),
                color=ind_col,
                linewidth=ind_lw,
            )
            inset.scatter([tx], [ty], s=18.0, color=ind_col)
        else:
            dx, dy = 8.0, 6.0
            inset.plot(
                [tx - dx, tx + dx, tx + dx, tx - dx, tx - dx],
                [ty - dy, ty - dy, ty + dy, ty + dy, ty - dy],
                color=ind_col,
                linewidth=ind_lw,
            )
            inset.scatter([tx], [ty], s=16.0, color=ind_col)

        if str(shape).strip().lower() == "circle":
            th = np.linspace(0.0, 2.0 * np.pi, 65)
            inset.plot(
                tx + 170.0 * np.cos(th),
                np.clip(ty + 80.0 * np.sin(th), -85.0, 85.0),
                color="#6B7280",
                linewidth=0.7,
                alpha=0.5,
            )

        if connector:
            host_bounds = _find_axes_bounds_from_layout(ax)
            if host_bounds is not None:
                (hx0, hx1), (hy0, hy1) = host_bounds
                bx, by, bw, bh = (float(v) for v in eff_bounds)
                cx_box = hx0 + (bx + 0.5 * bw) * (hx1 - hx0)
                cy_box = hy0 + (by + 0.5 * bh) * (hy1 - hy0)
                ax.plot(
                    [tx, cx_box],
                    [ty, cy_box],
                    color=ind_col,
                    linewidth=max(0.7, ind_lw * 0.75),
                    linestyle="--",
                    alpha=0.7,
                )
            ax.scatter([tx], [ty], s=20.0, color=ind_col)

    return inset


def _find_axes_display_scale(
    ax: Any,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> tuple[float, float]:
    """Return `(sx, sy)` mapping data `(dx, dy)` to canvas display deltas `(dx*sx, dy*sy)`."""
    found_entry = _find_axes_layout_entry(ax)
    if found_entry is None:
        return 1.0, -1.0

    pb = found_entry.get("plot_box") or {}
    xb = found_entry.get("x_bounds")
    yb = found_entry.get("y_bounds")
    pw = float(pb.get("width", 1.0))
    ph = float(pb.get("height", 1.0))
    if pw <= 0.0:
        pw = 1.0
    if ph <= 0.0:
        ph = 1.0

    x_span = float(xb[1]) - float(xb[0]) if xb is not None else 1.0
    y_span = float(yb[1]) - float(yb[0]) if yb is not None else 1.0
    if (
        xb is not None
        and yb is not None
        and xb == [0.0, 1.0]
        and yb == [0.0, 1.0]
        and (
            float(np.min(x_arr)) < 0.0
            or float(np.max(x_arr)) > 1.0
            or float(np.min(y_arr)) < 0.0
            or float(np.max(y_arr)) > 1.0
        )
    ):
        x_span = float(np.ptp(x_arr)) or 1.0
        y_span = float(np.ptp(y_arr)) or 1.0

    sx = pw / x_span if abs(x_span) > 1e-12 else 1.0
    sy = -ph / y_span if abs(y_span) > 1e-12 else -1.0
    return sx, sy


def _emit_curved_text_item(
    ax: Any,
    px: float,
    py: float,
    text_str: str,
    fontsize: float,
    color: str,
    rotation_deg: float,
    border: bool,
    bordercolor: str,
    borderwidth: float,
) -> None:
    text_fn = ax.text
    try:
        params = inspect.signature(text_fn).parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        supports_rot = "rotation_deg" in params or has_varkw
        supports_border = "border" in params or has_varkw
    except (TypeError, ValueError):
        supports_rot = False
        supports_border = False

    if supports_rot:
        kw: dict[str, Any] = {
            "fontsize": fontsize,
            "color": color,
            "ha": "center",
            "rotation_deg": rotation_deg,
        }
        if supports_border and border:
            kw["border"] = True
            kw["bordercolor"] = bordercolor
            kw["borderwidth"] = float(borderwidth)
        text_fn(px, py, text_str, **kw)
        return

    handle = getattr(ax, "_handle", None)
    if handle is not None and hasattr(handle, "add_annotation") and hasattr(ax, "_id"):
        handle.add_annotation(
            ax._id,
            text_str,
            px,
            py,
            color=color,
            font_size=fontsize,
            align="center",
            in_axes_fraction=False,
            rotation_deg=rotation_deg,
            border_color=bordercolor if border else None,
            border_width=float(borderwidth) if border else None,
        )
        return

    text_fn(px, py, text_str, fontsize=fontsize, color=color, ha="center")


def curvedtext(
    ax: Any,
    x: Any,
    y: Any,
    text: str,
    fontsize: float = 8.5,
    color: str = "#22252A",
    offset: float = 0.0,
    upright: bool = True,
    border: bool = False,
    bordercolor: str = "#FFFFFF",
    borderwidth: float = 1.5,
    **kwargs: Any,
) -> Any:
    """Place tangent-rotated characters spaced by arc length along polyline `(x, y)`."""
    s_text = str(text)
    if not s_text:
        return ax
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"curvedtext() x length ({x_arr.size}) != y length ({y_arr.size})"
        )
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]
    if x_arr.size < 2:
        raise ValueError("curvedtext() requires at least 2 finite polyline points")

    ds = np.hypot(np.diff(x_arr), np.diff(y_arr))
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(arc[-1])
    fs = float(fontsize)
    if total_len <= 1e-12:
        _emit_curved_text_item(
            ax,
            float(x_arr[0]),
            float(y_arr[0]),
            s_text,
            fs,
            color,
            0.0,
            bool(border),
            str(bordercolor),
            float(borderwidth),
        )
        return ax

    n_chars = len(s_text)
    # Keep character spacing balanced along the curve while staying inside endpoints.
    default_step = max(
        total_len * 0.015,
        min(total_len * 0.9 / max(1, n_chars), total_len * 0.045 * (fs / 8.5)),
    )
    step_len = float(kwargs.pop("spacing", default_step))
    total_text_len = step_len * max(0, n_chars - 1)
    if total_text_len > 0.94 * total_len and n_chars > 1:
        step_len = (0.94 * total_len) / float(n_chars - 1)
        total_text_len = step_len * float(n_chars - 1)

    start_s = 0.5 * (total_len - total_text_len)
    off = float(offset)
    sx, sy = _find_axes_display_scale(ax, x_arr, y_arr)

    for i, ch in enumerate(s_text):
        if ch.isspace():
            continue
        sk = start_s + float(i) * step_len
        seg = int(np.searchsorted(arc, sk, side="right")) - 1
        seg = max(0, min(x_arr.size - 2, seg))
        seg_len = float(ds[seg])
        frac = (sk - float(arc[seg])) / seg_len if seg_len > 1e-12 else 0.0
        dx = float(x_arr[seg + 1] - x_arr[seg])
        dy = float(y_arr[seg + 1] - y_arr[seg])
        px = float(x_arr[seg]) + frac * dx
        py = float(y_arr[seg]) + frac * dy
        if off != 0.0 and seg_len > 1e-12:
            tx = dx / seg_len
            ty = dy / seg_len
            px += -ty * off
            py += tx * off

        if seg_len > 1e-12:
            angle = math.degrees(math.atan2(dy * sy, dx * sx))
            if upright:
                if angle > 90.0:
                    angle -= 180.0
                elif angle < -90.0:
                    angle += 180.0
        else:
            angle = 0.0

        _emit_curved_text_item(
            ax,
            px,
            py,
            ch,
            fs,
            color,
            angle,
            bool(border),
            str(bordercolor),
            float(borderwidth),
        )
    return ax


def align_text(
    ax: Any,
    texts_or_points: Sequence[Any] | None = None,
    *,
    x: Sequence[float] | np.ndarray | None = None,
    y: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    max_iter: int = 60,
    pad: float = 0.03,
    arrow: bool = True,
    fontsize: float = 8.0,
    color: str = "#22252A",
) -> Any:
    """Iteratively repel overlapping text labels and draw subtle leader arrows to anchor points."""
    anchors: list[tuple[float, float]] = []
    texts: list[str] = []

    if texts_or_points is not None:
        items = list(texts_or_points)
        for i, item in enumerate(items):
            if isinstance(item, Mapping):
                anchors.append((float(item["x"]), float(item["y"])))
                texts.append(str(item.get("text", item.get("label", ""))))
            elif len(item) >= 3:
                anchors.append((float(item[0]), float(item[1])))
                texts.append(str(item[2]))
            elif len(item) == 2:
                anchors.append((float(item[0]), float(item[1])))
                if labels is not None and i < len(labels):
                    texts.append(str(labels[i]))
                else:
                    raise ValueError(
                        "align_text() requires `labels=` when passing (x, y) pairs"
                    )
            else:
                raise ValueError(f"Unsupported entry in texts_or_points: {item!r}")
    elif x is not None and y is not None:
        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        if xs.size != ys.size:
            raise ValueError(
                f"align_text() x length ({xs.size}) != y length ({ys.size})"
            )
        if labels is None:
            raise ValueError("align_text() requires `labels=` when passing x and y")
        lbl_list = list(labels)
        if len(lbl_list) != xs.size:
            raise ValueError(
                f"align_text() labels length ({len(lbl_list)}) != points ({xs.size})"
            )
        for xi, yi, lbl in zip(xs, ys, lbl_list):
            if math.isfinite(float(xi)) and math.isfinite(float(yi)):
                anchors.append((float(xi), float(yi)))
                texts.append(str(lbl))
    else:
        return ax

    n = len(anchors)
    if n == 0:
        return ax

    anc = np.asarray(anchors, dtype=np.float64)
    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (xmin, xmax), (ymin, ymax) = bounds
    else:
        xmin, xmax = float(np.min(anc[:, 0])), float(np.max(anc[:, 0]))
        ymin, ymax = float(np.min(anc[:, 1])), float(np.max(anc[:, 1]))

    x_span = (
        xmax - xmin if (xmax - xmin) > 1e-12 else max(1.0, float(np.ptp(anc[:, 0])))
    )
    y_span = (
        ymax - ymin if (ymax - ymin) > 1e-12 else max(1.0, float(np.ptp(anc[:, 1])))
    )

    # Normalized isotropic coordinates in [0, 1] x [0, 1]
    ax_n = np.column_stack([(anc[:, 0] - xmin) / x_span, (anc[:, 1] - ymin) / y_span])
    pos_n = ax_n.copy()

    # Deterministic small spiral nudge for coincident anchors so repulsion has a gradient.
    for i in range(n):
        for j in range(i):
            if (
                abs(pos_n[i, 0] - pos_n[j, 0]) < 1e-6
                and abs(pos_n[i, 1] - pos_n[j, 1]) < 1e-6
            ):
                ang = 2.399963229728653 * float(i)  # golden angle
                pos_n[i, 0] += 0.015 * math.cos(ang)
                pos_n[i, 1] += 0.015 * math.sin(ang)

    fs_scale = float(fontsize) / 8.0
    half_pad = 0.5 * float(pad)
    hw = np.array(
        [max(0.025, 0.0085 * max(1, len(t)) * fs_scale) + half_pad for t in texts],
        dtype=np.float64,
    )
    hh = np.array(
        [max(0.020, 0.019 * fs_scale) + half_pad for _ in texts], dtype=np.float64
    )

    for _ in range(max(1, int(max_iter))):
        forces = np.zeros_like(pos_n)
        any_overlap = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = float(pos_n[i, 0] - pos_n[j, 0])
                dy = float(pos_n[i, 1] - pos_n[j, 1])
                ox = float(hw[i] + hw[j]) - abs(dx)
                oy = float(hh[i] + hh[j]) - abs(dy)
                if ox > 0.0 and oy > 0.0:
                    any_overlap = True
                    sx = 1.0 if dx >= 0.0 else -1.0
                    sy = 1.0 if dy >= 0.0 else -1.0
                    if ox < oy:
                        push_x = 0.52 * ox * sx
                        push_y = 0.14 * oy * sy
                    else:
                        push_x = 0.14 * ox * sx
                        push_y = 0.52 * oy * sy
                    forces[i, 0] += push_x
                    forces[j, 0] -= push_x
                    forces[i, 1] += push_y
                    forces[j, 1] -= push_y

        # Gentle tether toward each anchor point
        forces += 0.08 * (ax_n - pos_n)
        pos_n += forces
        pos_n = np.clip(pos_n, -0.05, 1.05)
        if not any_overlap:
            break

    final_x = xmin + pos_n[:, 0] * x_span
    final_y = ymin + pos_n[:, 1] * y_span

    for i in range(n):
        lx, ly = float(final_x[i]), float(final_y[i])
        ax_x, ax_y = float(anc[i, 0]), float(anc[i, 1])
        disp = math.hypot(
            float(pos_n[i, 0] - ax_n[i, 0]), float(pos_n[i, 1] - ax_n[i, 1])
        )
        if arrow and disp > 0.012:
            ax.annotate(
                "",
                xy=(ax_x, ax_y),
                xytext=(lx, ly),
                arrowprops={
                    "color": "#7a8288",
                    "lw": 0.65,
                    "head_length": 3.5,
                    "head_width": 2.4,
                },
            )
        ax.text(lx, ly, texts[i], fontsize=float(fontsize), color=color, ha="center")
    return ax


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
    try:
        spec = json.loads(ax._handle.to_json())
    except Exception:
        return []

    target_id = int(ax._id)

    def _walk(entry: Mapping[str, Any]) -> list[dict[str, Any]] | None:
        raw_id = entry.get("id", entry.get("axes_id", -1))
        if int(raw_id) == target_id:
            return list(entry.get("series", ()))
        for key in ("panels", "insets"):
            for child in entry.get(key, ()):
                sub = child.get("axes", child) if isinstance(child, Mapping) else None
                if isinstance(sub, Mapping):
                    found = _walk(sub)
                    if found is not None:
                        return found
        for key in ("twin_x", "twin_y"):
            sub = entry.get(key)
            if isinstance(sub, Mapping):
                found = _walk(sub)
                if found is not None:
                    return found
        for sub in entry.get("extra_twins") or ():
            if isinstance(sub, Mapping):
                found = _walk(sub)
                if found is not None:
                    return found
        return None

    for entry in spec.get("axes", ()):
        found = _walk(entry)
        if found is not None:
            return found
    return []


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
    edgecolor: str | None = None,
    alpha: float = 0.85,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot filled polygon(s) from `(x, y, [color], ...)` positional groups."""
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
    ew = float(
        kwargs.get(
            "linewidth", kwargs.get("edgewidth", 0.6 if edgecolor is not None else 0.0)
        )
    )
    ec = edgecolor if edgecolor is not None else "none"

    for idx, (xa, ya, col_arg) in enumerate(groups):
        if xa.size != ya.size:
            raise ValueError(f"fill() x length ({xa.size}) != y length ({ya.size})")
        if xa.size < 3:
            continue
        fc = (
            color
            if color is not None
            else (col_arg if col_arg is not None else auto_cols[idx])
        )
        ax.add_polygon(
            np.column_stack([xa, ya]),
            facecolor=fc,
            edgecolor=ec,
            edgewidth=ew,
            alpha=float(alpha),
            hatch=kwargs.get("hatch"),
        )
        if label is not None and idx == 0:
            ax.plot(
                [xa[0], xa[0]],
                [ya[0], ya[0]],
                color=fc,
                linewidth=4.0,
                alpha=float(alpha),
                label=str(label),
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


# ---------------------------------------------------------------------------
# Upgraded Specialized Plots (RK4 curved_quiver, squarified treemap, ribbon)
# ---------------------------------------------------------------------------


def _squarify(
    items: list[tuple[int, float]],
    x: float,
    y: float,
    w: float,
    h: float,
) -> list[tuple[int, float, float, float, float]]:
    """Bruls-Huizing-van Wijk squarified treemap layout minimizing tile aspect ratios."""
    if not items or w <= 0.0 or h <= 0.0:
        return []

    native_fn = getattr(_native, "squarify_treemap", None)
    if native_fn is not None:
        raw_vals = np.ascontiguousarray([float(v) for _, v in items], dtype=np.float64)
        native_rects = native_fn(raw_vals, float(x), float(y), float(w), float(h))
        return [
            (items[local_idx][0], rx, ry, rw, rh)
            for local_idx, rx, ry, rw, rh in native_rects
        ]

    from .plot_types import _worst_aspect_ratio

    total = sum(v for _, v in items)
    if total <= 0.0:
        return []
    area_scale = (w * h) / total
    scaled = [(idx, v * area_scale) for idx, v in items]

    out: list[tuple[int, float, float, float, float]] = []
    rx, ry, rw, rh = float(x), float(y), float(w), float(h)
    remaining = scaled
    while remaining:
        horizontal_strip = rw >= rh
        short_side = rh if horizontal_strip else rw
        row: list[tuple[int, float]] = [remaining[0]]
        row_areas = [remaining[0][1]]
        best_ratio = _worst_aspect_ratio(row_areas, short_side)
        k = 1
        while k < len(remaining):
            cand_areas = row_areas + [remaining[k][1]]
            cand_ratio = _worst_aspect_ratio(cand_areas, short_side)
            if cand_ratio <= best_ratio:
                row.append(remaining[k])
                row_areas = cand_areas
                best_ratio = cand_ratio
                k += 1
            else:
                break

        row_sum = sum(row_areas)
        thickness = row_sum / short_side if short_side > 0.0 else 0.0
        if horizontal_strip:
            cur_y = ry
            for idx, a in row:
                tile_h = a / thickness if thickness > 0.0 else 0.0
                out.append((idx, rx, cur_y, thickness, tile_h))
                cur_y += tile_h
            rx += thickness
            rw = max(0.0, rw - thickness)
        else:
            cur_x = rx
            for idx, a in row:
                tile_w = a / thickness if thickness > 0.0 else 0.0
                out.append((idx, cur_x, ry, tile_w, thickness))
                cur_x += tile_w
            ry += thickness
            rh = max(0.0, rh - thickness)
        remaining = remaining[k:]
    return out


def _tile_fits_label(w0: float, h0: float, text: str, fontsize: float) -> bool:
    lines = text.splitlines() or [text]
    max_chars = max(len(ln) for ln in lines)
    n_lines = len(lines)
    min_w = max(0.055, 0.011 * max_chars * (fontsize / 8.0))
    min_h = max(0.050, 0.028 * n_lines * (fontsize / 8.0))
    return w0 >= min_w and h0 >= min_h


def treemap(
    ax: Any,
    values: Sequence[float] | np.ndarray | Mapping[str, Any],
    labels: Sequence[str] | None = None,
    colors: Any = None,
    pad: float = 0.015,
    alpha: float = 0.9,
    edgecolor: str = "#FFFFFF",
    edgewidth: float = 1.2,
    fontsize: float = 8.0,
    show_values: bool = False,
    fmt: str = "{:.1f}",
    *,
    group_pad: float = 0.025,
    group_labels: bool = True,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    text_kw: Mapping[str, Any] | None = None,
) -> Any:
    """Draw a flat or hierarchical nested squarified treemap with smart auto-hidden labels."""
    from .colors import scale_luminance
    from .plot_types import (
        _collect_nested_leaves,
        _eval_norm_array,
        _resolve_color_mapping,
        _sum_tree_node,
    )

    t_kw = dict(text_kw) if text_kw is not None else {}
    eff_fs = float(t_kw.pop("fontsize", fontsize))
    eff_ha = str(t_kw.pop("ha", "center"))
    explicit_tc = t_kw.pop("color", None)

    is_nested = isinstance(values, Mapping) and any(
        isinstance(v, Mapping) for v in values.values()
    )

    if is_nested:
        assert isinstance(values, Mapping)
        all_leaves = _collect_nested_leaves(values)
        if not all_leaves:
            raise ValueError(
                "treemap() requires at least one positive finite leaf value"
            )

        cm_obj: Colormap | None = None
        eff_vmin, eff_vmax, eff_norm = 0.0, 1.0, None
        if cmap is not None:
            cm_obj, eff_vmin, eff_vmax, eff_norm, _, _ = _resolve_color_mapping(
                all_leaves, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm
            )

        def _render_subtree(
            mapping: Mapping[str, Any],
            bx: float,
            by: float,
            bw: float,
            bh: float,
            group_color: str | None,
            depth: int,
        ) -> None:
            items_raw = [(str(k), v, _sum_tree_node(v)) for k, v in mapping.items()]
            pos_list = [
                (i, tot) for i, (_, _, tot) in enumerate(items_raw) if tot > 0.0
            ]
            if not pos_list:
                return
            pos_list.sort(key=lambda pair: pair[1], reverse=True)
            rects = _squarify(pos_list, bx, by, bw, bh)
            grp_palette = (
                _pick_colors(len(items_raw), colors=colors) if depth == 0 else None
            )

            for idx, rx, ry, rw, rh in rects:
                name, subval, tot = items_raw[idx]
                base_col = (
                    grp_palette[idx]
                    if grp_palette is not None
                    else (group_color or "#4c78a8")
                )
                if isinstance(subval, Mapping):
                    gp = min(float(group_pad), rw * 0.18, rh * 0.18)
                    gx0, gy0 = rx + 0.5 * gp, ry + 0.5 * gp
                    gw0, gh0 = max(1e-6, rw - gp), max(1e-6, rh - gp)
                    bg_tint = scale_luminance(base_col, 1.45)
                    ax.add_rect(
                        gx0,
                        gy0,
                        gw0,
                        gh0,
                        facecolor=bg_tint,
                        edgecolor=base_col,
                        edgewidth=max(1.0, float(edgewidth) * 1.15),
                        alpha=min(1.0, float(alpha) * 0.35),
                    )
                    hdr_h = 0.0
                    hdr_fs = max(6.5, eff_fs * 0.95)
                    if group_labels and gw0 >= 0.08 and gh0 >= 0.12:
                        hdr_h = min(0.055, gh0 * 0.22)
                        if _tile_fits_label(gw0, hdr_h * 1.4, name, hdr_fs):
                            ax.text(
                                gx0 + 0.5 * gw0,
                                gy0 + gh0 - 0.5 * hdr_h,
                                name,
                                color="#1E2025",
                                fontsize=hdr_fs,
                                ha=eff_ha,
                                **t_kw,
                            )
                    inner_pad = min(float(pad), gw0 * 0.15, (gh0 - hdr_h) * 0.15)
                    _render_subtree(
                        subval,
                        gx0 + inner_pad,
                        gy0 + inner_pad,
                        max(1e-6, gw0 - 2.0 * inner_pad),
                        max(1e-6, gh0 - hdr_h - 2.0 * inner_pad),
                        base_col,
                        depth + 1,
                    )
                else:
                    ip = min(float(pad) * 0.5, rw * 0.22, rh * 0.22)
                    x0, y0 = rx + ip, ry + ip
                    w0, h0 = max(1e-6, rw - 2.0 * ip), max(1e-6, rh - 2.0 * ip)
                    if cm_obj is not None:
                        t_val = float(
                            _eval_norm_array(
                                np.array([tot]), eff_vmin, eff_vmax, eff_norm
                            )[0]
                        )
                        col = cm_obj.sample(t_val)
                    else:
                        shade = 0.88 + 0.24 * ((idx % 4) / 3.0)
                        col = (
                            scale_luminance(base_col, shade)
                            if group_color is not None
                            else base_col
                        )
                    ax.add_rect(
                        x0,
                        y0,
                        w0,
                        h0,
                        facecolor=col,
                        edgecolor=edgecolor,
                        edgewidth=float(edgewidth),
                        alpha=float(alpha),
                    )
                    txt_parts = [name]
                    if show_values:
                        txt_parts.append(fmt.format(tot))
                    txt = "\n".join(txt_parts)
                    leaf_fs = max(6.0, eff_fs * 0.9)
                    if _tile_fits_label(w0, h0, txt, leaf_fs):
                        tc = (
                            explicit_tc
                            if explicit_tc is not None
                            else contrasting_text_color(col)
                        )
                        ax.text(
                            x0 + 0.5 * w0,
                            y0 + 0.5 * h0,
                            txt,
                            color=tc,
                            fontsize=leaf_fs,
                            ha=eff_ha,
                            **t_kw,
                        )

        _render_subtree(values, 0.0, 0.0, 1.0, 1.0, None, 0)
        if cm_obj is not None:
            reg_cmap = (
                ax._register_cmap(cm_obj)
                if hasattr(ax, "_register_cmap")
                else cm_obj.to_plotato_name()
            )
            ax._last_mappable = Mappable(
                reg_cmap, eff_vmin, eff_vmax, ax._id, norm=eff_norm
            )
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
        return ax

    if isinstance(values, Mapping):
        if labels is None:
            labels = [str(k) for k in values.keys()]
        vals = np.asarray(list(values.values()), dtype=np.float64)
    else:
        vals = np.asarray(values, dtype=np.float64).ravel()

    if np.any(np.isfinite(vals) & (vals < 0.0)):
        raise ValueError("treemap() values must be non-negative")
    pos_items = [
        (i, float(v)) for i, v in enumerate(vals) if np.isfinite(v) and v > 0.0
    ]
    if not pos_items:
        raise ValueError("treemap() requires at least one positive finite value")
    pos_items.sort(key=lambda pair: pair[1], reverse=True)

    if cmap is not None:
        cm_obj, eff_vmin, eff_vmax, eff_norm, _, _ = _resolve_color_mapping(
            [v for _, v in pos_items], cmap=cmap, vmin=vmin, vmax=vmax, norm=norm
        )
        t_vals = _eval_norm_array(vals, eff_vmin, eff_vmax, eff_norm)
        palette = [cm_obj.sample(float(tv)) for tv in t_vals]
        reg_cmap = (
            ax._register_cmap(cm_obj)
            if hasattr(ax, "_register_cmap")
            else cm_obj.to_plotato_name()
        )
        ax._last_mappable = Mappable(
            reg_cmap, eff_vmin, eff_vmax, ax._id, norm=eff_norm
        )
    else:
        palette = _pick_colors(len(vals), colors=colors)

    rects = _squarify(pos_items, 0.0, 0.0, 1.0, 1.0)
    p = float(pad)

    for idx, rx, ry, rw, rh in rects:
        ix = min(p * 0.5, rw * 0.25)
        iy = min(p * 0.5, rh * 0.25)
        x0, y0 = rx + ix, ry + iy
        w0, h0 = max(1e-6, rw - 2.0 * ix), max(1e-6, rh - 2.0 * iy)
        col = palette[idx]
        ax.add_rect(
            x0,
            y0,
            w0,
            h0,
            facecolor=col,
            edgecolor=edgecolor,
            edgewidth=float(edgewidth),
            alpha=float(alpha),
        )
        if labels is not None or show_values:
            txt_parts = []
            if labels is not None and idx < len(labels):
                txt_parts.append(str(labels[idx]))
            if show_values:
                txt_parts.append(fmt.format(vals[idx]))
            txt = "\n".join(txt_parts)
            if txt and _tile_fits_label(w0, h0, txt, eff_fs):
                tc = (
                    explicit_tc
                    if explicit_tc is not None
                    else contrasting_text_color(col)
                )
                ax.text(
                    x0 + 0.5 * w0,
                    y0 + 0.5 * h0,
                    txt,
                    color=tc,
                    fontsize=eff_fs,
                    ha=eff_ha,
                    **t_kw,
                )

    ax.format(
        xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False, spines=False, xticks=[], yticks=[]
    )
    return ax


def _extract_bipartite_flows(
    obj: Any,
    source_col: str | None,
    target_col: str | None,
    value_col: str | None,
) -> list[tuple[str, str, float]] | None:
    """Detect and extract `(source, target, value)` edges from DataFrames, dicts, or sequences."""
    if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
        cols = [str(c) for c in obj.columns]
        s_c = (
            source_col
            if source_col is not None
            else (
                "source" if "source" in cols else (cols[0] if len(cols) >= 2 else None)
            )
        )
        t_c = (
            target_col
            if target_col is not None
            else (
                "target" if "target" in cols else (cols[1] if len(cols) >= 2 else None)
            )
        )
        v_c = (
            value_col
            if value_col is not None
            else ("value" if "value" in cols else (cols[2] if len(cols) >= 3 else None))
        )
        if s_c is None or t_c is None:
            return None
        s_vals = list(obj[s_c])
        t_vals = list(obj[t_c])
        v_vals = list(obj[v_c]) if v_c is not None else [1.0] * len(s_vals)
        flows: list[tuple[str, str, float]] = []
        for s_i, t_i, v_i in zip(s_vals, t_vals, v_vals):
            fv = float(v_i)
            if math.isfinite(fv) and fv > 0.0:
                flows.append((str(s_i), str(t_i), fv))
        return flows

    if isinstance(obj, Mapping):
        s_c = source_col or "source"
        t_c = target_col or "target"
        v_c = value_col or "value"
        if s_c in obj and t_c in obj:
            s_vals = list(obj[s_c])
            t_vals = list(obj[t_c])
            v_vals = list(obj[v_c]) if v_c in obj else [1.0] * len(s_vals)
            flows = []
            for s_i, t_i, v_i in zip(s_vals, t_vals, v_vals):
                fv = float(v_i)
                if math.isfinite(fv) and fv > 0.0:
                    flows.append((str(s_i), str(t_i), fv))
            return flows
        return None

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and len(obj) > 0:
        first = obj[0]
        if isinstance(first, Mapping):
            s_c = source_col or "source"
            t_c = target_col or "target"
            v_c = value_col or "value"
            flows = []
            for rec in obj:
                if s_c in rec and t_c in rec:
                    fv = float(rec.get(v_c, 1.0))
                    if math.isfinite(fv) and fv > 0.0:
                        flows.append((str(rec[s_c]), str(rec[t_c]), fv))
            return flows if flows or source_col is not None else None

        if isinstance(first, (tuple, list)) and len(first) == 3:
            is_edge_tuple = source_col is not None or not all(
                isinstance(item[0], (int, float, np.number))
                and isinstance(item[1], (int, float, np.number))
                for item in obj
                if isinstance(item, (tuple, list)) and len(item) == 3
            )
            if is_edge_tuple:
                flows = []
                for s_i, t_i, v_i in obj:
                    fv = float(v_i)
                    if math.isfinite(fv) and fv > 0.0:
                        flows.append((str(s_i), str(t_i), fv))
                return flows
    return None


def _render_bipartite_ribbon(
    ax: Any,
    flows: list[tuple[str, str, float]],
    *,
    source_order: Sequence[str] | None,
    target_order: Sequence[str] | None,
    colors: Any,
    alpha: float,
    gap: float,
    smooth_steps: int,
    show_labels: bool,
    edgecolor: str,
    edgewidth: float,
    flow_curvature: float,
    bar_width: float,
) -> Any:
    from .plot_types import _cubic_bezier

    if not flows:
        raise ValueError(
            "ribbon() requires at least one positive finite (source, target, value) flow"
        )

    sources = (
        [str(s) for s in source_order]
        if source_order is not None
        else list(dict.fromkeys(s for s, _, _ in flows))
    )
    targets = (
        [str(t) for t in target_order]
        if target_order is not None
        else list(dict.fromkeys(t for _, t, _ in flows))
    )

    src_tot: dict[str, float] = {s: 0.0 for s in sources}
    dst_tot: dict[str, float] = {t: 0.0 for t in targets}
    for s, t, v in flows:
        if s in src_tot and t in dst_tot:
            src_tot[s] += v
            dst_tot[t] += v

    total_flow = sum(src_tot.values())
    if total_flow <= 0.0:
        raise ValueError("ribbon() requires positive total flow")

    if source_order is None:
        sources.sort(key=lambda s: -src_tot[s])
    if target_order is None:
        targets.sort(key=lambda t: -dst_tot[t])

    src_usable = max(0.2, 1.0 - float(gap) * max(0, len(sources) - 1))
    dst_usable = max(0.2, 1.0 - float(gap) * max(0, len(targets) - 1))

    src_bot: dict[str, float] = {}
    src_top: dict[str, float] = {}
    cur = 1.0
    for s in sources:
        h = (src_tot[s] / total_flow) * src_usable
        src_top[s] = cur
        src_bot[s] = cur - h
        cur -= h + float(gap)

    dst_bot: dict[str, float] = {}
    dst_top: dict[str, float] = {}
    cur = 1.0
    for t in targets:
        h = (dst_tot[t] / total_flow) * dst_usable
        dst_top[t] = cur
        dst_bot[t] = cur - h
        cur -= h + float(gap)

    src_palette = _pick_colors(len(sources), colors=colors)
    src_col_map = {s: src_palette[i] for i, s in enumerate(sources)}
    dst_palette = _pick_colors(len(targets))
    dst_col_map = {t: dst_palette[i] for i, t in enumerate(targets)}

    src_rank = {s: i for i, s in enumerate(sources)}
    dst_rank = {t: i for i, t in enumerate(targets)}
    ordered_flows = sorted(
        [(s, t, v) for s, t, v in flows if s in src_rank and t in dst_rank],
        key=lambda item: (src_rank[item[0]], dst_rank[item[1]]),
    )

    out_cur = dict(src_top)
    in_cur = dict(dst_top)
    bw = float(bar_width)
    x0 = 0.5 * bw
    x1 = 1.0 - 0.5 * bw
    t_seg = np.linspace(0.0, 1.0, max(6, int(smooth_steps)))
    curv = max(0.05, min(0.85, float(flow_curvature)))
    cx = curv * (x1 - x0)
    seg_x = _cubic_bezier(x0, x0 + cx, x1 - cx, x1, t_seg)

    for s, t, v in ordered_flows:
        hs = (v / max(src_tot[s], 1e-12)) * (src_top[s] - src_bot[s])
        hd = (v / max(dst_tot[t], 1e-12)) * (dst_top[t] - dst_bot[t])

        ys_t = out_cur[s]
        ys_b = ys_t - hs
        out_cur[s] = ys_b

        yd_t = in_cur[t]
        yd_b = yd_t - hd
        in_cur[t] = yd_b

        seg_top = _cubic_bezier(ys_t, ys_t, yd_t, yd_t, t_seg)
        seg_bot = _cubic_bezier(ys_b, ys_b, yd_b, yd_b, t_seg)
        poly = np.vstack(
            [
                np.column_stack([seg_x, seg_top]),
                np.column_stack([seg_x[::-1], seg_bot[::-1]]),
            ]
        )
        ax.add_polygon(
            poly,
            facecolor=src_col_map[s],
            edgecolor=edgecolor,
            edgewidth=max(0.0, float(edgewidth) * 0.5),
            alpha=float(alpha) * 0.78,
        )

    for s in sources:
        h = src_top[s] - src_bot[s]
        if h > 0.0:
            ax.add_rect(
                -0.5 * bw,
                src_bot[s],
                bw,
                h,
                facecolor=src_col_map[s],
                edgecolor=edgecolor,
                edgewidth=float(edgewidth),
                alpha=min(1.0, float(alpha) + 0.2),
            )
            if show_labels:
                ax.text(
                    -0.5 * bw - 0.02,
                    0.5 * (src_top[s] + src_bot[s]),
                    s,
                    fontsize=7.5,
                    ha="right",
                    color="#22252A",
                )

    for t in targets:
        h = dst_top[t] - dst_bot[t]
        if h > 0.0:
            ax.add_rect(
                1.0 - 0.5 * bw,
                dst_bot[t],
                bw,
                h,
                facecolor=dst_col_map[t],
                edgecolor=edgecolor,
                edgewidth=float(edgewidth),
                alpha=min(1.0, float(alpha) + 0.2),
            )
            if show_labels:
                ax.text(
                    1.0 + 0.5 * bw + 0.02,
                    0.5 * (dst_top[t] + dst_bot[t]),
                    t,
                    fontsize=7.5,
                    ha="left",
                    color="#22252A",
                )

    pad_x = 0.22 if show_labels else 0.08
    ax.format(
        xlim=(-pad_x, 1.0 + pad_x),
        ylim=(-0.03, 1.03),
        xticks=[0.0, 1.0],
        xticklabels=["Source", "Target"],
        yticks=[],
        grid=False,
        spines=False,
    )
    return ax


def ribbon(
    ax: Any,
    matrix_or_dict: Any,
    x: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    colors: Any = None,
    alpha: float = 0.75,
    gap: float = 0.05,
    smooth_steps: int = 24,
    show_labels: bool = True,
    edgecolor: str = "#FFFFFF",
    edgewidth: float = 0.5,
    *,
    source_col: str | None = None,
    target_col: str | None = None,
    id_col: str | None = None,
    period_col: str | None = None,
    topic_col: str | None = None,
    value_col: str | None = None,
    period_order: Sequence[Any] | None = None,
    topic_order: Sequence[Any] | None = None,
    source_order: Sequence[str] | None = None,
    target_order: Sequence[str] | None = None,
    source_labels: Sequence[str] | None = None,
    target_labels: Sequence[str] | None = None,
    transition: bool = False,
    node_bars: bool = True,
    bar_width: float = 0.06,
    group_map: Mapping[Any, Any] | None = None,
    group_colors: Mapping[Any, str] | None = None,
    flow_curvature: float = 0.45,
) -> Any:
    """Draw smooth cubic-Bezier ribbons from 2D matrices, transition matrices, or long-form `(source, target, value)`."""
    from .plot_types import _cubic_bezier, _resolve_topic_colors, _ribbon_long_form

    if period_col is not None and topic_col is not None:
        return _ribbon_long_form(
            ax,
            matrix_or_dict,
            id_col=id_col,
            period_col=period_col,
            topic_col=topic_col,
            value_col=value_col,
            period_order=period_order,
            topic_order=topic_order,
            group_map=group_map,
            group_colors=group_colors,
            flow_curvature=flow_curvature,
            colors=colors,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
        )

    bipartite_flows = _extract_bipartite_flows(
        matrix_or_dict, source_col, target_col, value_col
    )
    if bipartite_flows is not None:
        return _render_bipartite_ribbon(
            ax,
            bipartite_flows,
            source_order=source_order,
            target_order=target_order,
            colors=colors,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            flow_curvature=flow_curvature,
            bar_width=bar_width,
        )

    if isinstance(matrix_or_dict, Mapping):
        if labels is None:
            labels = [str(k) for k in matrix_or_dict.keys()]
        mat = np.asarray([list(v) for v in matrix_or_dict.values()], dtype=np.float64)
    else:
        mat = np.asarray(matrix_or_dict, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(
            f"ribbon() expects a 2D matrix, dict of sequences, or long-form flows; got {mat.ndim}D"
        )
    n_cats, n_steps = mat.shape
    if n_cats == 0 or n_steps == 0:
        raise ValueError("ribbon() requires non-empty matrix")

    if transition or source_labels is not None or target_labels is not None:
        s_lbls = (
            [str(s) for s in source_labels]
            if source_labels is not None
            else (
                [str(l) for l in labels]
                if labels is not None and len(labels) == n_cats
                else [f"S{i}" for i in range(n_cats)]
            )
        )
        t_lbls = (
            [str(t) for t in target_labels]
            if target_labels is not None
            else [f"T{j}" for j in range(n_steps)]
        )
        mat_flows: list[tuple[str, str, float]] = []
        for i in range(n_cats):
            for j in range(n_steps):
                v = float(mat[i, j])
                if math.isfinite(v) and v > 0.0:
                    mat_flows.append((s_lbls[i], t_lbls[j], v))
        return _render_bipartite_ribbon(
            ax,
            mat_flows,
            source_order=source_order or s_lbls,
            target_order=target_order or t_lbls,
            colors=colors,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            flow_curvature=flow_curvature,
            bar_width=bar_width,
        )

    if x is None:
        xs = np.arange(n_steps, dtype=np.float64)
    else:
        xs = np.asarray(x, dtype=np.float64).ravel()
        if xs.size != n_steps:
            raise ValueError(f"x length ({xs.size}) != number of columns ({n_steps})")

    y_bot = np.zeros((n_cats, n_steps), dtype=np.float64)
    y_top = np.zeros((n_cats, n_steps), dtype=np.float64)
    usable = max(0.2, 1.0 - float(gap) * max(0, n_cats - 1))

    for t_idx in range(n_steps):
        col = np.maximum(
            0.0, np.nan_to_num(mat[:, t_idx], nan=0.0, posinf=0.0, neginf=0.0)
        )
        order = sorted(range(n_cats), key=lambda c: (-col[c], c))
        total = float(np.sum(col))
        heights = (
            (col / total) * usable if total > 0.0 else np.full(n_cats, usable / n_cats)
        )
        cur = 1.0
        for c_idx in order:
            h = float(heights[c_idx])
            y_top[c_idx, t_idx] = cur
            y_bot[c_idx, t_idx] = cur - h
            cur -= h + float(gap)

    if group_map is not None and group_colors is not None and labels is not None:
        palette = _resolve_topic_colors(
            [str(l) for l in labels], colors, group_map, group_colors
        )
    else:
        palette = _pick_colors(n_cats, colors=colors)
    t_seg = np.linspace(0.0, 1.0, int(smooth_steps))
    step_dx = float(xs[1] - xs[0]) if n_steps > 1 else 1.0
    bar_pad = 0.08 * step_dx if n_steps > 1 else 0.15
    curv = max(0.05, min(0.85, float(flow_curvature)))

    for c_idx in range(n_cats):
        x_curve: list[np.ndarray] = []
        top_curve: list[np.ndarray] = []
        bot_curve: list[np.ndarray] = []
        for s in range(n_steps - 1):
            x0, x1 = float(xs[s]) + bar_pad, float(xs[s + 1]) - bar_pad
            if x1 <= x0:
                x0, x1 = float(xs[s]), float(xs[s + 1])
            cx = curv * (x1 - x0)
            seg_x = _cubic_bezier(x0, x0 + cx, x1 - cx, x1, t_seg)
            seg_top = _cubic_bezier(
                y_top[c_idx, s],
                y_top[c_idx, s],
                y_top[c_idx, s + 1],
                y_top[c_idx, s + 1],
                t_seg,
            )
            seg_bot = _cubic_bezier(
                y_bot[c_idx, s],
                y_bot[c_idx, s],
                y_bot[c_idx, s + 1],
                y_bot[c_idx, s + 1],
                t_seg,
            )
            x_curve.append(np.array([float(xs[s]), x0]))
            top_curve.append(np.array([y_top[c_idx, s], y_top[c_idx, s]]))
            bot_curve.append(np.array([y_bot[c_idx, s], y_bot[c_idx, s]]))
            x_curve.append(seg_x)
            top_curve.append(seg_top)
            bot_curve.append(seg_bot)
            x_curve.append(np.array([x1, float(xs[s + 1])]))
            top_curve.append(np.array([y_top[c_idx, s + 1], y_top[c_idx, s + 1]]))
            bot_curve.append(np.array([y_bot[c_idx, s + 1], y_bot[c_idx, s + 1]]))

        if n_steps == 1:
            fx = np.array([float(xs[0]) - bar_pad, float(xs[0]) + bar_pad])
            ft = np.array([y_top[c_idx, 0], y_top[c_idx, 0]])
            fb = np.array([y_bot[c_idx, 0], y_bot[c_idx, 0]])
        else:
            fx = np.concatenate(x_curve)
            ft = np.concatenate(top_curve)
            fb = np.concatenate(bot_curve)

        poly = np.vstack(
            [np.column_stack([fx, ft]), np.column_stack([fx[::-1], fb[::-1]])]
        )
        ax.add_polygon(
            poly,
            facecolor=palette[c_idx],
            edgecolor=edgecolor,
            edgewidth=float(edgewidth),
            alpha=float(alpha),
        )

        if node_bars:
            nb_w = 2.0 * bar_pad
            for t_idx in range(n_steps):
                h_bar = y_top[c_idx, t_idx] - y_bot[c_idx, t_idx]
                if h_bar > 0.0:
                    ax.add_rect(
                        float(xs[t_idx]) - 0.5 * nb_w,
                        y_bot[c_idx, t_idx],
                        nb_w,
                        h_bar,
                        facecolor=palette[c_idx],
                        edgecolor=edgecolor,
                        edgewidth=float(edgewidth),
                        alpha=min(1.0, float(alpha) + 0.18),
                    )

        if show_labels and labels is not None and c_idx < len(labels):
            ym_r = 0.5 * (y_top[c_idx, -1] + y_bot[c_idx, -1])
            ax.text(
                float(xs[-1]) + max(0.05, 1.25 * bar_pad),
                ym_r,
                str(labels[c_idx]),
                fontsize=7.5,
                ha="left",
                color="#22252A",
            )

    ax.format(
        yticks=[],
        grid=False,
        spines={"left": False, "right": False, "top": False, "bottom": True},
    )
    if n_steps > 1:
        span = float(xs[-1] - xs[0])
        right_pad = 0.16 * span if (show_labels and labels is not None) else 0.04 * span
        ax.format(
            xlim=(float(xs[0]) - 0.04 * span, float(xs[-1]) + right_pad),
            ylim=(-0.03, 1.03),
        )
    return ax


class _CurvedQuiverMappable(Mappable):
    """Mappable subclass exposing `.lines` LineCollection for UltraPlot parity."""

    def __init__(self, *args: Any, lines: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cq_lines = lines

    @property
    def lines(self) -> Any:
        return self._cq_lines


def _make_curved_quiver_line_collection(
    segments: list[np.ndarray],
    cvals: np.ndarray | None,
    cm: Colormap | None,
    vmin: float,
    vmax: float,
    axes_id: int,
    levels: list[float] | None,
    norm: Any,
    colors_list: list[str],
    linewidths: list[float],
    alpha: float,
) -> Any:
    """Create a Matplotlib `LineCollection` subclass carrying Plotato Mappable attributes."""
    try:
        from matplotlib.collections import LineCollection
        from matplotlib.colors import ListedColormap

        class _CurvedQuiverLineCollection(LineCollection):
            _mp_norm_ready: bool = False
            _mp_norm: Any = None

            @property
            def norm(self) -> Any:
                if self._mp_norm_ready:
                    return self._mp_norm
                return super().norm

            @norm.setter
            def norm(self, value: Any) -> None:
                if self._mp_norm_ready:
                    self._mp_norm = value
                else:
                    LineCollection.norm.fset(self, value)

        lc_cmap = None
        if cm is not None:
            lc_cmap = ListedColormap(cm.colors(256), name=cm.name)
        lc = _CurvedQuiverLineCollection(
            segments,
            colors=colors_list if cvals is None else None,
            cmap=lc_cmap,
            linewidths=linewidths,
            alpha=float(alpha),
        )
        if cvals is not None:
            lc.set_array(np.asarray(cvals, dtype=np.float64))
            lc.set_clim(float(vmin), float(vmax))
        lc._mp_norm = norm
        lc._mp_norm_ready = True
    except Exception:

        class _FallbackLineCollection:
            def __init__(self, segs: list[np.ndarray]) -> None:
                self._segs = segs
                self._arr = (
                    np.asarray(cvals, dtype=np.float64)
                    if cvals is not None
                    else np.empty(0)
                )
                self._cmap = cm

            def get_segments(self) -> list[np.ndarray]:
                return self._segs

            def get_array(self) -> np.ndarray:
                return self._arr

            def get_cmap(self) -> Any:
                return self._cmap

        lc = _FallbackLineCollection(segments)

    lc.colormap = cm.to_plotato_name() if cm is not None else "Fire"
    lc.vmin = float(vmin)
    lc.vmax = float(vmax)
    lc.axes_id = int(axes_id)
    lc.levels = list(levels) if levels is not None else None
    lc.norm = norm
    return lc


def curved_quiver(
    ax: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    density: float = 1.2,
    color: Any = None,
    cmap: str | Colormap | None = None,
    linewidth: Any = 1.6,
    arrow_size: float = 6.5,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    C: Any = None,
    c: Any = None,
    grains: int | tuple[int, int] | None = None,
    scale: float = 1.0,
    uniform_length: bool = False,
    start_points: Any = None,
    arrow_at_end: bool = True,
    n_steps: int = 16,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    zorder: int | None = None,
) -> Any:
    """Draw curved vector arrows using 4th-order Runge-Kutta (RK4) streamline integration."""
    from .plot_types import (
        _bilinear_sample,
        _build_colorbar_kw,
        _eval_norm_array,
        _interpolate_vectors_to_grid,
        _resolve_color_mapping,
    )

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    scalar_input = C if C is not None else c
    if scalar_input is None and color is not None and not isinstance(color, str):
        is_rgb_tuple = (
            isinstance(color, (tuple, list))
            and len(color) in (3, 4)
            and all(isinstance(el, (int, float, np.number)) for el in color)
        )
        if not is_rgb_tuple:
            c_probe = np.asarray(color)
            if c_probe.ndim >= 2 or (
                c_probe.ndim == 1 and u_arr.ndim == 1 and c_probe.size == u_arr.size
            ):
                scalar_input = c_probe

    color_field: np.ndarray | None = None
    if u_arr.ndim == 1:
        x_arr, y_arr, u_arr, v_arr = _interpolate_vectors_to_grid(
            x_arr.ravel(), y_arr.ravel(), u_arr.ravel(), v_arr.ravel()
        )
        if scalar_input is not None:
            sc_1d = np.asarray(scalar_input, dtype=np.float64).ravel()
            if sc_1d.size == x_arr.ravel().size or sc_1d.size == np.asarray(x).size:
                _, _, color_field, _ = _interpolate_vectors_to_grid(
                    np.asarray(x, dtype=np.float64).ravel(),
                    np.asarray(y, dtype=np.float64).ravel(),
                    sc_1d,
                    sc_1d,
                )
    elif x_arr.ndim == 1 and y_arr.ndim == 1:
        x_arr, y_arr = np.meshgrid(x_arr, y_arr)

    if u_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(
            "curved_quiver() requires 2D vector arrays or 1D scatter vectors"
        )

    if scalar_input is not None and color_field is None:
        sc_arr = np.asarray(scalar_input, dtype=np.float64)
        if sc_arr.shape == u_arr.shape:
            color_field = sc_arr.copy()

    xg = np.asarray(x_arr[0, :], dtype=np.float64)
    yg = np.asarray(y_arr[:, 0], dtype=np.float64)
    if xg.size < 2 or yg.size < 2:
        return ax
    if xg[0] > xg[-1]:
        xg = xg[::-1]
        u_arr = u_arr[:, ::-1]
        v_arr = v_arr[:, ::-1]
        if color_field is not None:
            color_field = color_field[:, ::-1]
    if yg[0] > yg[-1]:
        yg = yg[::-1]
        u_arr = u_arr[::-1, :]
        v_arr = v_arr[::-1, :]
        if color_field is not None:
            color_field = color_field[::-1, :]

    xmin, xmax = float(xg[0]), float(xg[-1])
    ymin, ymax = float(yg[0]), float(yg[-1])
    dx_dom = max(1e-12, xmax - xmin)
    dy_dom = max(1e-12, ymax - ymin)

    if grains is None:
        base_g = max(5, int(round(11.0 * np.sqrt(max(0.2, float(density)) / 1.2))))
        gx_n, gy_n = base_g, base_g
    elif isinstance(grains, tuple):
        gx_n, gy_n = max(2, int(grains[0])), max(2, int(grains[1]))
    else:
        gx_n = gy_n = max(2, int(grains))

    if start_points is not None:
        seeds = np.asarray(start_points, dtype=np.float64).reshape(-1, 2)
    else:
        pad_x = 0.25 * dx_dom / gx_n
        pad_y = 0.25 * dy_dom / gy_n
        sx = np.linspace(xmin + pad_x, xmax - pad_x, gx_n)
        sy = np.linspace(ymin + pad_y, ymax - pad_y, gy_n)
        sxx, syy = np.meshgrid(sx, sy)
        seeds = np.column_stack([sxx.ravel(), syy.ravel()])

    speed_grid = np.hypot(u_arr, v_arr)
    finite_sp = speed_grid[np.isfinite(speed_grid)]
    if finite_sp.size == 0 or float(np.max(finite_sp)) <= 1e-15:
        return ax
    v_ref = float(np.percentile(finite_sp, 95))
    if v_ref <= 1e-15:
        v_ref = float(np.max(finite_sp))

    cell_len = min(dx_dom / max(1, gx_n), dy_dom / max(1, gy_n))

    def _dir(px: float, py: float) -> tuple[float, float, float]:
        uu = _bilinear_sample(xg, yg, u_arr, px, py)
        vv = _bilinear_sample(xg, yg, v_arr, px, py)
        if not (np.isfinite(uu) and np.isfinite(vv)):
            return (0.0, 0.0, 0.0)
        sp = float(np.hypot(uu, vv))
        if sp <= 1e-15:
            return (0.0, 0.0, 0.0)
        return (uu / sp, vv / sp, sp)

    lw_is_array = (
        linewidth is not None
        and not isinstance(linewidth, (int, float, np.number))
        and np.asarray(linewidth).ndim >= 2
    )
    lw_field = np.asarray(linewidth, dtype=np.float64) if lw_is_array else None
    scalar_lw = 1.1 if lw_is_array else float(linewidth)
    rk_steps = max(4, int(n_steps))

    trajectories: list[np.ndarray] = []
    traj_tangents: list[tuple[float, float]] = []
    traj_cvals: list[float] = []
    traj_lws: list[float] = []

    native_cq = getattr(_native, "compute_curved_quiver", None)
    if native_cq is not None:
        seeds_arg = (
            np.ascontiguousarray(seeds, dtype=np.float64)
            if start_points is not None
            else None
        )
        res = native_cq(
            np.ascontiguousarray(xg, dtype=np.float64),
            np.ascontiguousarray(yg, dtype=np.float64),
            np.ascontiguousarray(u_arr, dtype=np.float64),
            np.ascontiguousarray(v_arr, dtype=np.float64),
            density=float(density),
            grains=(int(gx_n), int(gy_n)),
            start_points=seeds_arg,
            scale=float(scale),
            uniform_length=bool(uniform_length),
            n_steps=int(rk_steps),
            integrator="rk4",
            arrow_size=float(arrow_size),
        )
        for tx_arr, ty_arr, (ux, uy), sp0, _head in res["trajectories"]:
            arr_pts = np.column_stack([tx_arr, ty_arr])
            trajectories.append(arr_pts)
            traj_tangents.append((float(ux), float(uy)))
            x0_s, y0_s = float(arr_pts[0, 0]), float(arr_pts[0, 1])
            if color_field is not None:
                mid = arr_pts[len(arr_pts) // 2]
                cv = _bilinear_sample(xg, yg, color_field, float(mid[0]), float(mid[1]))
                if not np.isfinite(cv):
                    cv = _bilinear_sample(xg, yg, color_field, x0_s, y0_s)
                traj_cvals.append(cv if np.isfinite(cv) else float(sp0))
            else:
                traj_cvals.append(float(sp0))
            if lw_field is not None:
                lwv = _bilinear_sample(xg, yg, lw_field, x0_s, y0_s)
                traj_lws.append(max(0.35, lwv) if np.isfinite(lwv) else 1.1)
            else:
                traj_lws.append(scalar_lw)
    else:
        for x0, y0 in seeds:
            d0x, d0y, sp0 = _dir(float(x0), float(y0))
            if sp0 <= 1e-12 * v_ref:
                continue
            target_len = (
                float(scale) * cell_len * 0.9
                if uniform_length
                else float(scale) * cell_len * 1.15 * (sp0 / v_ref)
            )
            if target_len <= 1e-12:
                continue

            ds = target_len / rk_steps
            pts: list[tuple[float, float]] = [(float(x0), float(y0))]
            px, py = float(x0), float(y0)

            for _ in range(rk_steps):
                k1x, k1y, sp1 = _dir(px, py)
                if sp1 <= 1e-12 * v_ref:
                    break
                k2x, k2y, sp2 = _dir(px + 0.5 * ds * k1x, py + 0.5 * ds * k1y)
                if sp2 <= 1e-12 * v_ref:
                    break
                k3x, k3y, sp3 = _dir(px + 0.5 * ds * k2x, py + 0.5 * ds * k2y)
                if sp3 <= 1e-12 * v_ref:
                    break
                k4x, k4y, sp4 = _dir(px + ds * k3x, py + ds * k3y)
                if sp4 <= 1e-12 * v_ref:
                    break

                nx = px + (ds / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                ny = py + (ds / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
                if nx < xmin or nx > xmax or ny < ymin or ny > ymax:
                    break
                if math.hypot(nx - px, ny - py) <= 1e-15:
                    break
                px, py = nx, ny
                pts.append((px, py))

            if len(pts) < 2:
                continue
            arr_pts = np.asarray(pts, dtype=np.float64)
            trajectories.append(arr_pts)

            tx_f, ty_f, sp_f = _dir(float(arr_pts[-1, 0]), float(arr_pts[-1, 1]))
            if sp_f > 1e-12 * v_ref:
                traj_tangents.append((tx_f, ty_f))
            else:
                dx_c = float(arr_pts[-1, 0] - arr_pts[-2, 0])
                dy_c = float(arr_pts[-1, 1] - arr_pts[-2, 1])
                seg_c = math.hypot(dx_c, dy_c)
                traj_tangents.append(
                    (dx_c / seg_c, dy_c / seg_c) if seg_c > 1e-15 else (d0x, d0y)
                )

            if color_field is not None:
                mid = arr_pts[len(arr_pts) // 2]
                cv = _bilinear_sample(xg, yg, color_field, float(mid[0]), float(mid[1]))
                if not np.isfinite(cv):
                    cv = _bilinear_sample(xg, yg, color_field, float(x0), float(y0))
                traj_cvals.append(cv if np.isfinite(cv) else sp0)
            else:
                traj_cvals.append(sp0)

            if lw_field is not None:
                lwv = _bilinear_sample(xg, yg, lw_field, float(x0), float(y0))
                traj_lws.append(max(0.35, lwv) if np.isfinite(lwv) else 1.1)
            else:
                traj_lws.append(scalar_lw)

    if not trajectories:
        return ax

    mappable = None
    use_cmap = cmap is not None or color_field is not None or norm is not None
    if use_cmap:
        c_arr = np.asarray(traj_cvals, dtype=np.float64)
        finite_c = c_arr[np.isfinite(c_arr)]
        c_is_constant = finite_c.size > 0 and float(np.ptp(finite_c)) < 1e-12
        cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = (
            _resolve_color_mapping(
                c_arr,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
            )
        )
        if c_is_constant and vmin is None and vmax is None:
            t_vals = np.full_like(c_arr, 0.5, dtype=np.float64)
        else:
            t_vals = _eval_norm_array(c_arr, eff_vmin, eff_vmax, eff_norm)
        traj_colors = [cm.sample(float(tv)) for tv in t_vals]
        lc = _make_curved_quiver_line_collection(
            trajectories,
            c_arr,
            cm,
            eff_vmin,
            eff_vmax,
            ax._id,
            resolved_levels,
            eff_norm,
            traj_colors,
            traj_lws,
            alpha,
        )
        mappable = _CurvedQuiverMappable(
            cm.to_plotato_name(),
            eff_vmin,
            eff_vmax,
            ax._id,
            levels=resolved_levels,
            norm=eff_norm,
            lines=lc,
        )
        ax._last_mappable = mappable
    else:
        if isinstance(color, str):
            fixed_col = color
        elif (
            isinstance(color, (tuple, list))
            and len(color) in (3, 4)
            and all(isinstance(el, (int, float, np.number)) for el in color)
        ):
            fixed_col = to_hex(tuple(float(el) for el in color))
        else:
            fixed_col = "#2b5b84"
        traj_colors = [fixed_col] * len(trajectories)

    head_len = 0.30 * cell_len * (float(arrow_size) / 4.5)
    head_half_w = 0.48 * head_len

    for idx, (pts_i, (ux, uy), col_i, lw_i) in enumerate(
        zip(trajectories, traj_tangents, traj_colors, traj_lws)
    ):
        ax.plot(
            pts_i[:, 0],
            pts_i[:, 1],
            color=col_i,
            linewidth=float(lw_i),
            alpha=float(alpha),
            label=label if idx == 0 else None,
            zorder=zorder,
        )
        if arrow_at_end:
            p_end = pts_i[-1]
            px_n, py_n = -uy, ux
            tip = np.array(
                [p_end[0] + 0.35 * head_len * ux, p_end[1] + 0.35 * head_len * uy]
            )
            base = np.array([tip[0] - head_len * ux, tip[1] - head_len * uy])
            p1 = np.array([base[0] + head_half_w * px_n, base[1] + head_half_w * py_n])
            p2 = np.array([base[0] - head_half_w * px_n, base[1] - head_half_w * py_n])
            ax.add_polygon(
                np.vstack([tip, p1, p2]),
                facecolor=col_i,
                edgecolor=col_i,
                edgewidth=0.0,
                alpha=float(alpha),
            )

    if not getattr(ax, "_user_xlim", False) and xmax > xmin:
        ax._handle.format_axes(ax._id, xlim=(xmin, xmax))
    if not getattr(ax, "_user_ylim", False) and ymax > ymin:
        ax._handle.format_axes(ax._id, ylim=(ymin, ymax))

    if mappable is not None and colorbar:
        cb_kw = _build_colorbar_kw(colorbar_kw, levels=mappable.levels, norm=ax_norm)
        ax.colorbar(mappable, **cb_kw)

    return mappable if mappable is not None else ax


# ---------------------------------------------------------------------------
# Dual-Mode Sankey Diagram (Classic Matplotlib-style & UltraPlot Layered)
# ---------------------------------------------------------------------------

_SANKEY_STYLES: dict[str, dict[str, Any]] = {
    "budget": {
        "flow_cycle": [
            "#1f4e79",
            "#2e7d32",
            "#d97706",
            "#b91c1c",
            "#0f766e",
            "#475569",
            "#7c3aed",
            "#0284c7",
        ],
        "node_facecolor": "#cbd5e1",
        "flow_alpha": 0.72,
    },
    "pastel": {
        "flow_cycle": [
            "#8ecae6",
            "#a8dadc",
            "#f4a261",
            "#e9c46a",
            "#cdb4db",
            "#b5e48c",
            "#ffafcc",
            "#bde0fe",
        ],
        "node_facecolor": "#e2e8f0",
        "flow_alpha": 0.78,
    },
    "mono": {
        "flow_cycle": [
            "#1e293b",
            "#334155",
            "#475569",
            "#64748b",
            "#94a3b8",
            "#cbd5e1",
        ],
        "node_facecolor": "#94a3b8",
        "flow_alpha": 0.70,
    },
}


@dataclass
class _SankeyNodePatch:
    x: float
    y: float
    width: float
    height: float
    facecolor: str

    def get_x(self) -> float:
        return self.x

    def get_y(self) -> float:
        return self.y

    def get_width(self) -> float:
        return self.width

    def get_height(self) -> float:
        return self.height


@dataclass
class _SankeyLabelProxy:
    x: float
    y: float
    text: str

    def get_position(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class _SankeyPatchProxy:
    facecolor: str
    edgecolor: str
    linewidth: float

    def get_facecolor(self) -> tuple[float, float, float, float]:
        from .colors import to_rgba

        return to_rgba(self.facecolor)

    def get_edgecolor(self) -> tuple[float, float, float, float]:
        from .colors import to_rgba

        return to_rgba(self.edgecolor)

    def get_linewidth(self) -> float:
        return float(self.linewidth)


@dataclass
class SankeyDiagram:
    nodes: dict[Any, _SankeyNodePatch]
    flows: list[Any]
    labels: dict[Any, _SankeyLabelProxy]
    layout: dict[str, Any]


@dataclass
class ClassicSankeyDiagram:
    patch: _SankeyPatchProxy
    flows: list[float]
    labels: list[_SankeyLabelProxy]
    texts: list[_SankeyLabelProxy]
    extent: tuple[float, float, float, float]


def _sankey_is_layered(flows: Any, nodes: Any, links: Any) -> bool:
    if nodes is not None or links is not None:
        return True
    if flows is None:
        return True
    if isinstance(flows, Mapping):
        return True
    if isinstance(flows, np.ndarray):
        return flows.ndim != 1
    if isinstance(flows, Sequence) and not isinstance(flows, (str, bytes)):
        for item in flows:
            if isinstance(item, (Mapping, tuple, list)):
                return True
        return False
    return False


def _render_classic_sankey(
    ax: Any,
    flows: Any,
    *,
    labels: Sequence[str] | None = None,
    orientations: Sequence[int] | None = None,
    trunklength: float = 1.0,
    pathlengths: float | Sequence[float] = 0.25,
    facecolor: str = "#B0C4DE",
    edgecolor: str = "#22252A",
    linewidth: float = 1.0,
    alpha: float = 0.85,
    fontsize: float = 8.5,
    format: str = "{:g}",
    unit: str = "",
    connect: Any = (0, 0),
    rotation: float = 0.0,
) -> ClassicSankeyDiagram:
    """Render a classic single-node Matplotlib-style Sankey diagram natively."""
    del connect, rotation
    f_arr = np.asarray(flows, dtype=np.float64).ravel()
    n_flows = f_arr.size
    if n_flows == 0:
        raise ValueError("Classic sankey() requires non-empty numeric flows")

    orients = (
        [int(o) for o in orientations] if orientations is not None else [0] * n_flows
    )
    if len(orients) != n_flows:
        raise ValueError(
            f"orientations length ({len(orients)}) != flows length ({n_flows})"
        )

    lbls = (
        [str(l) if l is not None else "" for l in labels]
        if labels is not None
        else [""] * n_flows
    )
    if len(lbls) != n_flows:
        raise ValueError(f"labels length ({len(lbls)}) != flows length ({n_flows})")

    if isinstance(pathlengths, (int, float, np.number)):
        plens = [float(pathlengths)] * n_flows
    else:
        plens = [float(p) for p in pathlengths]

    pos_total = float(np.sum(f_arr[f_arr > 0.0]))
    neg_total = float(np.sum(-f_arr[f_arr < 0.0]))
    trunk_h = max(pos_total, neg_total, 1e-6)
    half_trunk_w = 0.5 * max(0.2, float(trunklength))

    # Draw central trunk rectangle
    trunk_poly = np.array(
        [
            [-half_trunk_w, -0.5 * trunk_h],
            [half_trunk_w, -0.5 * trunk_h],
            [half_trunk_w, 0.5 * trunk_h],
            [-half_trunk_w, 0.5 * trunk_h],
        ],
        dtype=np.float64,
    )
    ax.add_polygon(
        trunk_poly,
        facecolor=facecolor,
        edgecolor=edgecolor,
        edgewidth=float(linewidth),
        alpha=float(alpha),
    )

    label_proxies: list[_SankeyLabelProxy] = []
    in_y = 0.5 * trunk_h
    out_y = 0.5 * trunk_h
    top_x = -0.3 * half_trunk_w
    bot_x = -0.3 * half_trunk_w

    t_curve = np.linspace(0.0, 1.0, 20)
    xmin, xmax = -half_trunk_w - 0.8, half_trunk_w + 0.8
    ymin, ymax = -0.5 * trunk_h - 0.6, 0.5 * trunk_h + 0.6

    for idx in range(n_flows):
        val = float(f_arr[idx])
        ori = int(orients[idx])
        plen = plens[idx % len(plens)]
        mag = abs(val)
        if mag <= 0.0:
            continue
        is_in = val > 0.0

        if ori == 0:
            if is_in:
                y1 = in_y
                y0 = y1 - mag
                in_y = y0
                x_tip = -half_trunk_w - plen - 0.35
                x_base = -half_trunk_w
                arm = np.array([[x_tip, y0], [x_base, y0], [x_base, y1], [x_tip, y1]])
                lx, ly, ha = x_tip - 0.08, 0.5 * (y0 + y1), "right"
            else:
                y1 = out_y
                y0 = y1 - mag
                out_y = y0
                x_base = half_trunk_w
                x_tip = half_trunk_w + plen + 0.35
                arm = np.array([[x_base, y0], [x_tip, y0], [x_tip, y1], [x_base, y1]])
                lx, ly, ha = x_tip + 0.08, 0.5 * (y0 + y1), "left"
            xmin = min(xmin, float(np.min(arm[:, 0])) - 0.3)
            xmax = max(xmax, float(np.max(arm[:, 0])) + 0.3)
        elif ori > 0:
            # Top branch
            x0 = top_x
            x1 = x0 + mag * 0.45
            top_x = x1 + 0.08
            y_base = 0.5 * trunk_h
            y_tip = y_base + plen + 0.35
            xs_l = x0 + 0.15 * t_curve * t_curve
            ys_l = y_base + (y_tip - y_base) * t_curve
            xs_r = x1 + 0.15 * t_curve * t_curve
            ys_r = ys_l
            arm = np.vstack(
                [
                    np.column_stack([xs_l, ys_l]),
                    np.column_stack([xs_r[::-1], ys_r[::-1]]),
                ]
            )
            lx, ly, ha = float(xs_r[-1]) + 0.06, y_tip + 0.05, "center"
            ymax = max(ymax, y_tip + 0.35)
        else:
            # Bottom branch
            x0 = bot_x
            x1 = x0 + mag * 0.45
            bot_x = x1 + 0.08
            y_base = -0.5 * trunk_h
            y_tip = y_base - plen - 0.35
            xs_l = x0 + 0.15 * t_curve * t_curve
            ys_l = y_base + (y_tip - y_base) * t_curve
            xs_r = x1 + 0.15 * t_curve * t_curve
            ys_r = ys_l
            arm = np.vstack(
                [
                    np.column_stack([xs_l, ys_l]),
                    np.column_stack([xs_r[::-1], ys_r[::-1]]),
                ]
            )
            lx, ly, ha = float(xs_r[-1]) + 0.06, y_tip - 0.08, "center"
            ymin = min(ymin, y_tip - 0.35)

        ax.add_polygon(
            arm,
            facecolor=facecolor,
            edgecolor=edgecolor,
            edgewidth=float(linewidth),
            alpha=float(alpha),
        )
        val_str = format.format(val) if "{" in format else (format % val)
        full_txt = f"{lbls[idx]}\n{val_str}{unit}" if lbls[idx] else f"{val_str}{unit}"
        ax.text(lx, ly, full_txt, fontsize=float(fontsize), ha=ha, color="#1E2025")
        label_proxies.append(_SankeyLabelProxy(lx, ly, full_txt))

    ax.format(
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    patch_proxy = _SankeyPatchProxy(
        facecolor=facecolor, edgecolor=edgecolor, linewidth=float(linewidth)
    )
    return ClassicSankeyDiagram(
        patch=patch_proxy,
        flows=[float(v) for v in f_arr],
        labels=label_proxies,
        texts=label_proxies,
        extent=(xmin, xmax, ymin, ymax),
    )


def sankey(
    ax: Any,
    flows: Any = None,
    *,
    nodes: Any = None,
    links: Any = None,
    layers: Mapping[Any, int] | None = None,
    layer_order: Sequence[int] | None = None,
    node_order: Sequence[Any] | Mapping[int, Sequence[Any]] | None = None,
    style: str | None = None,
    colors: Any = None,
    flow_cycle: Sequence[str] | None = None,
    group_cycle: Sequence[str] | None = None,
    node_facecolor: str = "#bfbfbf",
    node_width: float = 0.035,
    node_pad: float = 0.04,
    pad: float | None = None,
    margin: float = 0.06,
    align: str = "center",
    flow_alpha: float = 0.72,
    alpha: float | None = None,
    flow_curvature: float = 0.5,
    node_labels: bool | Sequence[str] | Mapping[Any, str] = True,
    flow_labels: bool | str = False,
    value_format: Any = "{:.1f}",
    node_label_outside: bool | str = "auto",
    node_label_offset: float = 0.015,
    node_label_box: bool | Mapping[str, Any] = False,
    flow_other: float | None = None,
    other_label: str = "Other",
    show_values: bool = False,
    smooth_steps: int = 32,
    fontsize: float = 8.0,
    # Classic Matplotlib Sankey kwargs
    labels: Sequence[str] | None = None,
    orientations: Sequence[int] | None = None,
    trunklength: float = 1.0,
    pathlengths: float | Sequence[float] = 0.25,
    facecolor: str = "#B0C4DE",
    edgecolor: str = "#22252A",
    linewidth: float = 1.0,
    connect: Any = (0, 0),
    rotation: float = 0.0,
    format: str = "{:g}",
    unit: str = "",
) -> SankeyDiagram | ClassicSankeyDiagram:
    """Draw a classic Matplotlib-style or UltraPlot layered multi-stage Sankey diagram."""
    from .plot_types import _cubic_bezier

    if not _sankey_is_layered(flows, nodes, links):
        return _render_classic_sankey(
            ax,
            flows,
            labels=labels,
            orientations=orientations,
            trunklength=trunklength,
            pathlengths=pathlengths,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=float(alpha) if alpha is not None else 0.85,
            fontsize=fontsize,
            format=format,
            unit=unit,
            connect=connect,
            rotation=rotation,
        )

    eff_flows_src = links if links is not None else flows
    if eff_flows_src is None:
        raise ValueError("Flows are required to draw a sankey diagram.")

    # Normalize flows
    norm_flows: list[dict[str, Any]] = []
    raw_iter = (
        [(k[0], k[1], v) for k, v in eff_flows_src.items()]
        if isinstance(eff_flows_src, Mapping)
        else eff_flows_src
    )
    for item in raw_iter:
        if isinstance(item, Mapping):
            src = item["source"]
            dst = item["target"]
            val = item["value"]
            lbl = item.get("label", None)
            col = item.get("color", None)
            grp = item.get("group", None)
        else:
            if len(item) < 3:
                raise ValueError(
                    "Flow tuples must have at least (source, target, value)."
                )
            src, dst, val = item[:3]
            lbl = item[3] if len(item) > 3 else None
            col = item[4] if len(item) > 4 else None
            grp = None
        if val is None or float(val) < 0.0:
            raise ValueError("Flow values must be non-negative.")
        if float(val) == 0.0:
            continue
        norm_flows.append(
            {
                "source": src,
                "target": dst,
                "value": float(val),
                "label": lbl,
                "color": col,
                "group": grp,
            }
        )
    if not norm_flows:
        raise ValueError("Flows must include at least one non-zero value.")

    if flow_other is not None and float(flow_other) > 0.0:
        thresh = float(flow_other)
        kept: list[dict[str, Any]] = []
        agg: dict[Any, float] = {}
        for fl in norm_flows:
            if fl["value"] < thresh:
                agg[fl["source"]] = agg.get(fl["source"], 0.0) + fl["value"]
            else:
                kept.append(fl)
        for src, total_v in agg.items():
            if total_v > 0.0:
                kept.append(
                    {
                        "source": src,
                        "target": other_label,
                        "value": total_v,
                        "label": None,
                        "color": None,
                        "group": None,
                    }
                )
        norm_flows = kept

    # Normalize nodes
    node_meta: dict[Any, dict[str, Any]] = {}
    node_ids: list[Any] = []
    if nodes is not None:
        n_iter = (
            [{"id": k, **v} for k, v in nodes.items()]
            if isinstance(nodes, Mapping)
            else nodes
        )
        for nd in n_iter:
            if isinstance(nd, Mapping):
                nid = nd.get("id", nd.get("name"))
                if nid is None:
                    raise ValueError("Node dicts must include an 'id' or 'name'.")
                nlbl = nd.get("label", str(nid))
                ncol = nd.get("color", None)
            else:
                nid = nd
                nlbl = str(nid)
                ncol = None
            if nid not in node_meta:
                node_ids.append(nid)
            node_meta[nid] = {"id": nid, "label": nlbl, "color": ncol}

    for fl in norm_flows:
        for ep in (fl["source"], fl["target"]):
            if ep not in node_meta:
                node_ids.append(ep)
                node_meta[ep] = {"id": ep, "label": str(ep), "color": None}

    # Topological layering
    if layers is not None:
        layer_map = dict(layers)
        missing = [nd for nd in node_ids if nd not in layer_map]
        if missing:
            raise ValueError(f"Missing layer assignments for nodes: {missing}")
    else:
        succs: dict[Any, set[Any]] = {nd: set() for nd in node_ids}
        preds: dict[Any, set[Any]] = {nd: set() for nd in node_ids}
        for fl in norm_flows:
            succs[fl["source"]].add(fl["target"])
            preds[fl["target"]].add(fl["source"])
        layer_map = {nd: 0 for nd in node_ids}
        indeg = {nd: len(preds[nd]) for nd in node_ids}
        q = [nd for nd in node_ids if indeg[nd] == 0]
        visited = 0
        while q:
            u = q.pop(0)
            visited += 1
            for v in succs[u]:
                layer_map[v] = max(layer_map[v], layer_map[u] + 1)
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if visited != len(node_ids):
            raise ValueError("Sankey nodes must form a directed acyclic graph.")

    unique_layers = sorted(set(layer_map.values()))
    if layer_order is not None:
        if set(layer_order) != set(unique_layers):
            raise ValueError("layer_order must include every layer.")
        unique_layers = list(layer_order)
    layer_rank = {l: idx for idx, l in enumerate(unique_layers)}

    layer_groups: list[list[Any]] = [[] for _ in unique_layers]
    for nd in node_ids:
        layer_groups[layer_rank[layer_map[nd]]].append(nd)

    if node_order is not None:
        if isinstance(node_order, Mapping):
            for l_idx, grp in enumerate(layer_groups):
                ord_seq = node_order.get(l_idx)
                if ord_seq is not None:
                    rk = {k: i for i, k in enumerate(ord_seq)}
                    grp.sort(
                        key=lambda nd: (
                            (0, rk[nd]) if nd in rk else (1, node_ids.index(nd))
                        )
                    )
        else:
            missing_no = [nd for nd in node_ids if nd not in node_order]
            if missing_no:
                raise ValueError(f"node_order missing nodes: {missing_no}")
            rk = {k: i for i, k in enumerate(node_order)}
            for grp in layer_groups:
                grp.sort(key=lambda nd: rk[nd])

    # Style resolution
    eff_alpha = float(alpha) if alpha is not None else float(flow_alpha)
    eff_node_fc = node_facecolor
    eff_cycle: Any = colors if colors is not None else flow_cycle
    if style is not None:
        s_key = str(style).strip().lower()
        if s_key not in _SANKEY_STYLES:
            raise ValueError(
                f"Unknown sankey style {style!r}; expected one of {sorted(_SANKEY_STYLES)}"
            )
        st = _SANKEY_STYLES[s_key]
        if eff_cycle is None:
            eff_cycle = st["flow_cycle"]
        eff_node_fc = st["node_facecolor"]
        if alpha is None:
            eff_alpha = float(st["flow_alpha"])

    in_sum = {nd: 0.0 for nd in node_ids}
    out_sum = {nd: 0.0 for nd in node_ids}
    for fl in norm_flows:
        out_sum[fl["source"]] += fl["value"]
        in_sum[fl["target"]] += fl["value"]
    node_val = {nd: max(in_sum[nd], out_sum[nd]) for nd in node_ids}

    eff_pad = float(pad) if pad is not None else float(node_pad)
    nw = float(node_width)
    curv = max(0.05, min(0.9, float(flow_curvature)))
    n_layers = len(layer_groups)

    palette = _pick_colors(len(node_ids), colors=eff_cycle)
    node_palette = {nd: palette[i] for i, nd in enumerate(node_ids)}
    grp_colors: dict[Any, str] = {}
    if group_cycle:
        g_pal = _pick_colors(len(norm_flows), colors=group_cycle)
        g_idx = 0
        for fl in norm_flows:
            g = fl.get("group")
            if g is not None and g not in grp_colors:
                grp_colors[g] = g_pal[g_idx % len(g_pal)]
                g_idx += 1

    node_patches: dict[Any, _SankeyNodePatch] = {}
    flow_patches: list[Any] = []
    label_proxies: dict[Any, _SankeyLabelProxy] = {}

    native_sankey = getattr(_native, "compute_sankey_layout", None)
    if native_sankey is not None:
        ordered_nodes = [nd for grp in layer_groups for nd in grp]
        nd_to_key = {nd: str(i) for i, nd in enumerate(ordered_nodes)}
        key_to_nd = {str(i): nd for i, nd in enumerate(ordered_nodes)}
        native_res = native_sankey(
            [nd_to_key[fl["source"]] for fl in norm_flows],
            [nd_to_key[fl["target"]] for fl in norm_flows],
            np.ascontiguousarray([fl["value"] for fl in norm_flows], dtype=np.float64),
            node_width=nw,
            node_pad=eff_pad,
            margin=float(margin),
            align=str(align),
            flow_curvature=curv,
            smooth_steps=int(smooth_steps),
            explicit_nodes=[nd_to_key[nd] for nd in ordered_nodes],
            explicit_layers={
                nd_to_key[nd]: int(layer_rank[layer_map[nd]]) for nd in ordered_nodes
            },
        )
        scale = float(native_res["scale"])
        for nkey, _nl, x0, y0, n_w, n_h, _nval in native_res["nodes"]:
            nd = key_to_nd[nkey]
            raw_fc = node_meta[nd]["color"] or eff_node_fc
            try:
                fc_nd = to_hex(raw_fc)
            except Exception:
                fc_nd = str(raw_fc)
            node_patches[nd] = _SankeyNodePatch(
                float(x0), float(y0), float(n_w), float(n_h), fc_nd
            )

        for f_idx, _skey, _tkey, val, poly_pts, (xm, ym) in native_res["ribbons"]:
            fl = norm_flows[int(f_idx)]
            src, dst = fl["source"], fl["target"]
            poly = np.asarray(poly_pts, dtype=np.float64)
            fl_col = fl["color"] or (
                grp_colors[fl["group"]]
                if fl.get("group") in grp_colors
                else node_palette[src]
            )
            fp = ax.add_polygon(
                poly,
                facecolor=fl_col,
                edgecolor="none",
                edgewidth=0.0,
                alpha=eff_alpha,
            )
            flow_patches.append(fp)

            if flow_labels:
                if fl["label"] is not None:
                    fl_txt = str(fl["label"])
                elif callable(value_format):
                    fl_txt = str(value_format(val))
                else:
                    fmt_s = (
                        flow_labels
                        if isinstance(flow_labels, str)
                        else str(value_format)
                    )
                    fl_txt = (
                        fmt_s.format(val)
                        if "{" in fmt_s
                        else (fmt_s % val if "%" in fmt_s else format(val, fmt_s))
                    )
                ax.text(
                    float(xm),
                    float(ym),
                    fl_txt,
                    fontsize=max(5.5, float(fontsize) * 0.85),
                    ha="center",
                    color=None,
                )
                label_proxies[(src, dst)] = _SankeyLabelProxy(
                    float(xm), float(ym), fl_txt
                )
    else:
        tallest = max(
            (sum(node_val[nd] for nd in grp) for grp in layer_groups), default=1.0
        )
        max_nodes = max((len(grp) for grp in layer_groups), default=1)
        usable_h = max(
            0.15, (1.0 - 2.0 * float(margin)) - eff_pad * max(0, max_nodes - 1)
        )
        scale = usable_h / tallest if tallest > 0.0 else 1.0

        x_positions = (
            np.linspace(float(margin), 1.0 - float(margin) - nw, n_layers)
            if n_layers > 1
            else np.array([0.5 - 0.5 * nw], dtype=np.float64)
        )

        for l_idx, grp in enumerate(layer_groups):
            grp_h = [node_val[nd] * scale for nd in grp]
            total_h = sum(grp_h) + eff_pad * max(0, len(grp) - 1)
            if align == "top":
                y_top = 1.0 - float(margin)
            elif align == "bottom":
                y_top = float(margin) + total_h
            else:
                y_top = 0.5 + 0.5 * total_h
            x0 = float(x_positions[l_idx])
            for nd, h in zip(grp, grp_h):
                y0 = y_top - h
                raw_fc = node_meta[nd]["color"] or eff_node_fc
                try:
                    fc_nd = to_hex(raw_fc)
                except Exception:
                    fc_nd = str(raw_fc)
                node_patches[nd] = _SankeyNodePatch(x0, y0, nw, h, fc_nd)
                y_top = y0 - eff_pad

        out_cur = {nd: node_patches[nd].y + node_patches[nd].height for nd in node_ids}
        in_cur = {nd: node_patches[nd].y + node_patches[nd].height for nd in node_ids}
        t_arr = np.linspace(0.0, 1.0, int(smooth_steps))

        for fl in norm_flows:
            src, dst, val = fl["source"], fl["target"], fl["value"]
            h = val * scale
            sp = node_patches[src]
            dp = node_patches[dst]
            x_start = sp.x + nw
            x_end = dp.x
            y_s_top = out_cur[src]
            y_s_bot = y_s_top - h
            out_cur[src] = y_s_bot
            y_d_top = in_cur[dst]
            y_d_bot = y_d_top - h
            in_cur[dst] = y_d_bot

            cx = curv * (x_end - x_start)
            xs = _cubic_bezier(x_start, x_start + cx, x_end - cx, x_end, t_arr)
            y_top_c = _cubic_bezier(y_s_top, y_s_top, y_d_top, y_d_top, t_arr)
            y_bot_c = _cubic_bezier(y_s_bot, y_s_bot, y_d_bot, y_d_bot, t_arr)
            poly = np.vstack(
                [
                    np.column_stack([xs, y_top_c]),
                    np.column_stack([xs[::-1], y_bot_c[::-1]]),
                ]
            )

            fl_col = fl["color"] or (
                grp_colors[fl["group"]]
                if fl.get("group") in grp_colors
                else node_palette[src]
            )
            fp = ax.add_polygon(
                poly,
                facecolor=fl_col,
                edgecolor="none",
                edgewidth=0.0,
                alpha=eff_alpha,
            )
            flow_patches.append(fp)

            if flow_labels:
                if fl["label"] is not None:
                    fl_txt = str(fl["label"])
                elif callable(value_format):
                    fl_txt = str(value_format(val))
                else:
                    fmt_s = (
                        flow_labels
                        if isinstance(flow_labels, str)
                        else str(value_format)
                    )
                    fl_txt = (
                        fmt_s.format(val)
                        if "{" in fmt_s
                        else (fmt_s % val if "%" in fmt_s else format(val, fmt_s))
                    )
                xm = 0.5 * (x_start + x_end)
                ym = 0.25 * (y_s_top + y_s_bot + y_d_top + y_d_bot)
                ax.text(
                    xm,
                    ym,
                    fl_txt,
                    fontsize=max(5.5, float(fontsize) * 0.85),
                    ha="center",
                    color=None,
                )
                label_proxies[(src, dst)] = _SankeyLabelProxy(xm, ym, fl_txt)

    # Render nodes & labels
    box_kw = None
    if node_label_box is True:
        box_kw = {"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85}
    elif isinstance(node_label_box, Mapping):
        box_kw = dict(node_label_box)

    _fig_theme = str(getattr(getattr(ax, "_figure", None), "_theme", "") or "").lower()
    _sankey_edge = "#D0D5DD" if "dark" in _fig_theme else "#1E2025"

    for nd in node_ids:
        npatch = node_patches[nd]
        ax.add_rect(
            npatch.x,
            npatch.y,
            npatch.width,
            npatch.height,
            facecolor=npatch.facecolor,
            edgecolor=_sankey_edge,
            edgewidth=0.75,
        )
        if node_labels:
            if isinstance(node_labels, Mapping):
                txt = str(node_labels.get(nd, node_meta[nd]["label"]))
            elif (
                isinstance(node_labels, Sequence)
                and not isinstance(node_labels, str)
                and isinstance(nd, (int, np.integer))
            ):
                txt = (
                    str(node_labels[int(nd)])
                    if 0 <= int(nd) < len(node_labels)
                    else node_meta[nd]["label"]
                )
            else:
                txt = str(node_meta[nd]["label"])
            if show_values:
                txt = f"{txt} ({node_val[nd]:.1f})"
            l_idx = layer_rank[layer_map[nd]]
            if node_label_outside == "auto":
                if l_idx == 0:
                    lx, ha = npatch.x - float(node_label_offset), "right"
                elif l_idx == n_layers - 1:
                    lx, ha = npatch.x + npatch.width + float(node_label_offset), "left"
                else:
                    lx, ha = npatch.x + npatch.width + float(node_label_offset), "left"
            elif node_label_outside:
                lx, ha = npatch.x + npatch.width + float(node_label_offset), "left"
            else:
                lx, ha = npatch.x + 0.5 * npatch.width, "center"
            ly = npatch.y + 0.5 * npatch.height
            ax.text(lx, ly, txt, fontsize=float(fontsize), ha=ha, color=None)
            label_proxies[nd] = _SankeyLabelProxy(lx, ly, txt)

    pad_x = 0.14 if node_labels else 0.04
    ax.format(
        xlim=(-pad_x, 1.0 + pad_x),
        ylim=(-0.03, 1.03),
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    layout_info = {
        "nodes": {nd: (p.x, p.y, p.width, p.height) for nd, p in node_patches.items()},
        "layers": layer_map,
        "scale": scale,
    }
    return SankeyDiagram(
        nodes=node_patches, flows=flow_patches, labels=label_proxies, layout=layout_info
    )


__all__ = [
    "step",
    "stepx",
    "fill_betweenx",
    "hlines",
    "vlines",
    "lollipop",
    "lollipoph",
    "beeswarm",
    "ridgeline",
    "ridgelineh",
    "bxp",
    "spy",
    "matshow",
    "chord",
    "chord_diagram",
    "graph",
    "phylogeny",
    "circos",
    "circos_bed",
    "bed",
    "choropleth",
    "hawkeye",
    "curvedtext",
    "align_text",
    "stairs",
    "ecdf",
    "triplot",
    "bar_label",
    "clabel",
    "quiverkey",
    "broken_barh",
    "eventplot",
    "axline",
    "arrow",
    "fill",
    "table",
    "specgram",
    "psd",
    "csd",
    "cohere",
    "acorr",
    "xcorr",
    "magnitude_spectrum",
    "phase_spectrum",
    "angle_spectrum",
    "treemap",
    "ribbon",
    "sankey",
    "curved_quiver",
]
