"""Shared private geometry, color, KDE, and layout helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .colors import Colormap, Cycle, to_hex
from .data import is_sequence_of_sequences
from .rc import rc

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
