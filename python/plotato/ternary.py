"""Ternary (simplex / barycentric) coordinate projection and frame rendering for Plotato.

Follows the standard equilateral triangle convention (matching ``mpltern``):
  - Top vertex ``T = (0.5, sqrt(3)/2)`` represents ``t = scale, l = 0, r = 0``.
  - Bottom-left vertex ``L = (0.0, 0.0)`` represents ``t = 0, l = scale, r = 0``.
  - Bottom-right vertex ``R = (1.0, 0.0)`` represents ``t = 0, l = 0, r = scale``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from . import _plotato as _native
except Exception:  # pragma: no cover - fallback when native extension is unavailable
    _native = None

SQRT3_OVER_2: float = math.sqrt(3.0) / 2.0


def barycentric_to_cartesian(
    t: Any,
    l: Any,
    r: Any,
    *,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert barycentric ``(t, l, r)`` coordinates to 2D equilateral triangle ``(x, y)``.

    Parameters
    ----------
    t, l, r : array-like or float
        Top, bottom-left, and bottom-right simplex components. Automatically normalized
        by ``t + l + r`` (or by ``scale`` if provided and positive).
    scale : float, optional
        Optional fixed simplex sum (e.g. ``1.0`` or ``100.0``). When ``None``, each point
        is normalized by its own ``t + l + r`` sum.

    Returns
    -------
    (x, y) : tuple of numpy.ndarray
        Cartesian coordinates inside ``x in [0, 1]``, ``y in [0, sqrt(3)/2]``.
    """
    ta = np.asarray(t, dtype=np.float64)
    la = np.asarray(l, dtype=np.float64)
    ra = np.asarray(r, dtype=np.float64)
    ta, la, ra = np.broadcast_arrays(ta, la, ra)

    native_fn = getattr(_native, "barycentric_to_cartesian", None)
    if native_fn is not None and ta.ndim <= 1:
        if ta.ndim == 0:
            rx, ry = native_fn(
                float(ta),
                float(la),
                float(ra),
                float(scale) if scale is not None else None,
            )
            return np.asarray(rx, dtype=np.float64), np.asarray(ry, dtype=np.float64)
        rx, ry = native_fn(
            np.ascontiguousarray(ta),
            np.ascontiguousarray(la),
            np.ascontiguousarray(ra),
            float(scale) if scale is not None else None,
        )
        return np.asarray(rx, dtype=np.float64), np.asarray(ry, dtype=np.float64)

    total = ta + la + ra
    if scale is not None and scale > 0.0:
        # Normalize per-point if sums differ substantially from scale; otherwise divide by scale
        safe_total = np.where(np.abs(total) > 1e-12, total, float(scale))
        tn = ta / safe_total
        rn = ra / safe_total
    else:
        safe_total = np.where(np.abs(total) > 1e-12, total, 1.0)
        tn = ta / safe_total
        rn = ra / safe_total

    x = 0.5 * (2.0 * rn + tn)
    y = SQRT3_OVER_2 * tn
    return x, y


def cartesian_to_barycentric(
    x: Any,
    y: Any,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 2D equilateral triangle ``(x, y)`` back to barycentric ``(t, l, r)``."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    xa, ya = np.broadcast_arrays(xa, ya)

    native_fn = getattr(_native, "cartesian_to_barycentric", None)
    if native_fn is not None and xa.ndim <= 1:
        if xa.ndim == 0:
            rt, rl, rr = native_fn(float(xa), float(ya), float(scale))
            return (
                np.asarray(rt, dtype=np.float64),
                np.asarray(rl, dtype=np.float64),
                np.asarray(rr, dtype=np.float64),
            )
        rt, rl, rr = native_fn(
            np.ascontiguousarray(xa),
            np.ascontiguousarray(ya),
            float(scale),
        )
        return (
            np.asarray(rt, dtype=np.float64),
            np.asarray(rl, dtype=np.float64),
            np.asarray(rr, dtype=np.float64),
        )

    t = ya / SQRT3_OVER_2
    r = xa - 0.5 * t
    l = 1.0 - t - r
    return t * scale, l * scale, r * scale


def _fmt_tick(val: float, scale: float) -> str:
    if abs(scale - 100.0) < 1e-6 or abs(val - round(val)) < 1e-6:
        return f"{val:.0f}"
    return f"{val:g}"


def _is_dark_axes(ax: Any) -> bool:
    try:
        fig = getattr(ax, "_figure", None)
        theme = getattr(fig, "_theme", None)
        if isinstance(theme, str) and "dark" in theme.lower():
            return True
    except Exception:
        pass
    return False


def init_ternary_axes(
    ax: Any,
    *,
    scale: float = 1.0,
    nticks: int = 5,
    grid: bool = True,
    show_ticks: bool = True,
    gridcolor: str | None = None,
    gridalpha: float = 0.32,
    edgecolor: str | None = None,
    tlabel: str | None = None,
    llabel: str | None = None,
    rlabel: str | None = None,
    facecolor: str | None = None,
) -> Any:
    """Configure an ``Axes`` as a ternary simplex diagram and draw its triangle frame."""
    dark = _is_dark_axes(ax)
    edge_col = edgecolor or ("#c8b8aa" if dark else "#22252a")
    grid_col = gridcolor or ("#8f7b70" if dark else "#9aa0a6")
    tick_col = "#cfc0b8" if dark else "#374151"
    label_col = "#faf4ec" if dark else "#111827"

    ax._is_ternary = True
    ax._ternary_cfg = {
        "scale": float(scale),
        "nticks": int(max(2, nticks)),
        "grid": bool(grid),
        "show_ticks": bool(show_ticks),
        "gridcolor": grid_col,
        "gridalpha": float(gridalpha),
        "edgecolor": edge_col,
        "tickcolor": tick_col,
        "labelcolor": label_col,
        "tlabel": tlabel,
        "llabel": llabel,
        "rlabel": rlabel,
    }

    # Prefer the native Rust core ternary frame builder when available
    native_set_ternary = getattr(ax._handle, "set_axes_projection_ternary", None)
    if native_set_ternary is not None:
        native_set_ternary(
            ax._id,
            scale=float(scale),
            nticks=int(max(2, nticks)),
            grid=bool(grid),
            show_ticks=bool(show_ticks),
            gridcolor=str(gridcolor) if gridcolor is not None else None,
            gridalpha=float(gridalpha),
            edgecolor=str(edgecolor) if edgecolor is not None else None,
            tlabel=str(tlabel) if tlabel is not None else None,
            llabel=str(llabel) if llabel is not None else None,
            rlabel=str(rlabel) if rlabel is not None else None,
            facecolor=str(facecolor) if facecolor is not None else None,
        )
        return ax

    # Fallback for older compiled wheels lacking set_axes_projection_ternary
    # Hide standard rectangular box spines and Cartesian ticks
    ax._handle.format_axes(
        ax._id,
        xlim=(-0.17, 1.17),
        ylim=(-0.15, SQRT3_OVER_2 + 0.14),
        aspect="equal",
        grid_x=False,
        grid_y=False,
        spines="none",
        xticks=[],
        yticks=[],
        xticklabels=[],
        yticklabels=[],
        margin_x=0.0,
        margin_y=0.0,
        facecolor=str(facecolor) if facecolor is not None else None,
    )

    steps = max(2, int(nticks))
    fracs = [i / steps for i in range(1, steps)]

    if grid:
        for f in fracs:
            # Constant t = f: from (l=1-f, r=0) to (l=0, r=1-f)
            x1, y1 = barycentric_to_cartesian([f, f], [1.0 - f, 0.0], [0.0, 1.0 - f])
            ax._handle.add_line(
                ax._id,
                x1.tolist(),
                y1.tolist(),
                color=grid_col,
                linewidth=0.65,
                linestyle="--",
                alpha=float(gridalpha),
                zorder=8,
            )
            # Constant l = f: from (t=1-f, r=0) to (t=0, r=1-f)
            x2, y2 = barycentric_to_cartesian([1.0 - f, 0.0], [f, f], [0.0, 1.0 - f])
            ax._handle.add_line(
                ax._id,
                x2.tolist(),
                y2.tolist(),
                color=grid_col,
                linewidth=0.65,
                linestyle="--",
                alpha=float(gridalpha),
                zorder=8,
            )
            # Constant r = f: from (t=1-f, l=0) to (t=0, l=1-f)
            x3, y3 = barycentric_to_cartesian([1.0 - f, 0.0], [0.0, 1.0 - f], [f, f])
            ax._handle.add_line(
                ax._id,
                x3.tolist(),
                y3.tolist(),
                color=grid_col,
                linewidth=0.65,
                linestyle="--",
                alpha=float(gridalpha),
                zorder=8,
            )

    # Outer equilateral triangle border
    tri_x = [0.0, 1.0, 0.5, 0.0]
    tri_y = [0.0, 0.0, SQRT3_OVER_2, 0.0]
    ax._handle.add_line(
        ax._id,
        tri_x,
        tri_y,
        color=edge_col,
        linewidth=1.25,
        linestyle="-",
        alpha=0.95,
        zorder=12,
    )

    if show_ticks:
        tick_len = 0.026
        for f in fracs:
            val_str = _fmt_tick(f * float(scale), float(scale))
            # Left edge (r = 0, t = f, l = 1-f): tick points left (-1, 0)
            lx, ly = barycentric_to_cartesian(f, 1.0 - f, 0.0)
            lx_f, ly_f = float(lx), float(ly)
            ax._handle.add_line(
                ax._id,
                [lx_f, lx_f - tick_len],
                [ly_f, ly_f],
                color=edge_col,
                linewidth=0.85,
                zorder=12,
            )
            ax._handle.add_annotation(
                ax._id,
                val_str,
                lx_f - tick_len - 0.022,
                ly_f - 0.014,
                color=tick_col,
                font_size=7.5,
                align="right",
            )
            # Bottom edge (t = 0, l = f, r = 1-f): tick points down-left (-0.5, -sqrt3/2)
            bx, by = barycentric_to_cartesian(0.0, f, 1.0 - f)
            bx_f, by_f = float(bx), float(by)
            ax._handle.add_line(
                ax._id,
                [bx_f, bx_f - 0.5 * tick_len],
                [by_f, by_f - SQRT3_OVER_2 * tick_len],
                color=edge_col,
                linewidth=0.85,
                zorder=12,
            )
            ax._handle.add_annotation(
                ax._id,
                val_str,
                bx_f - 0.5 * tick_len - 0.008,
                by_f - SQRT3_OVER_2 * tick_len - 0.055,
                color=tick_col,
                font_size=7.5,
                align="center",
            )
            # Right edge (l = 0, r = f, t = 1-f): tick points up-right (+0.5, +sqrt3/2)
            rx, ry = barycentric_to_cartesian(1.0 - f, 0.0, f)
            rx_f, ry_f = float(rx), float(ry)
            ax._handle.add_line(
                ax._id,
                [rx_f, rx_f + 0.5 * tick_len],
                [ry_f, ry_f + SQRT3_OVER_2 * tick_len],
                color=edge_col,
                linewidth=0.85,
                zorder=12,
            )
            ax._handle.add_annotation(
                ax._id,
                val_str,
                rx_f + 0.5 * tick_len + 0.02,
                ry_f + SQRT3_OVER_2 * tick_len - 0.006,
                color=tick_col,
                font_size=7.5,
                align="left",
            )

    if tlabel:
        set_ternary_label(ax, "t", tlabel)
    if llabel:
        set_ternary_label(ax, "l", llabel)
    if rlabel:
        set_ternary_label(ax, "r", rlabel)
    return ax


def set_ternary_label(
    ax: Any, side: str, text: str, *, color: str | None = None, fontsize: float = 9.5
) -> Any:
    """Draw a vertex label for the top ('t'), bottom-left ('l'), or bottom-right ('r') ternary corner."""
    cfg = getattr(ax, "_ternary_cfg", {})
    col = (
        color
        or cfg.get("labelcolor")
        or ("#faf4ec" if _is_dark_axes(ax) else "#111827")
    )
    s = side.strip().lower()
    if s in ("t", "top", "a"):
        ax._handle.add_annotation(
            ax._id,
            str(text),
            0.5,
            SQRT3_OVER_2 + 0.06,
            color=col,
            font_size=float(fontsize),
            align="center",
        )
        cfg["tlabel"] = str(text)
    elif s in ("l", "left", "b"):
        ax._handle.add_annotation(
            ax._id,
            str(text),
            -0.02,
            -0.105,
            color=col,
            font_size=float(fontsize),
            align="right",
        )
        cfg["llabel"] = str(text)
    elif s in ("r", "right", "c"):
        ax._handle.add_annotation(
            ax._id,
            str(text),
            1.02,
            -0.105,
            color=col,
            font_size=float(fontsize),
            align="left",
        )
        cfg["rlabel"] = str(text)
    else:
        raise ValueError(
            f"Unknown ternary label side {side!r}; expected 't', 'l', or 'r'"
        )
    return ax


__all__ = [
    "SQRT3_OVER_2",
    "barycentric_to_cartesian",
    "cartesian_to_barycentric",
    "init_ternary_axes",
    "set_ternary_label",
]
