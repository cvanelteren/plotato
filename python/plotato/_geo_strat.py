"""Geological stratigraphic lithology column plotting recipe."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

# 12 canonical geological lithology styles (fill hex, ink hex, default Wentworth width).
LITHOLOGY_STYLES: dict[str, dict[str, Any]] = {
    "sandstone": {"color": "#F3D382", "ink": "#7A5A1A", "width": 0.80},
    "shale": {"color": "#9CA3AF", "ink": "#374151", "width": 0.45},
    "limestone": {"color": "#93C5FD", "ink": "#1E3A8A", "width": 0.72},
    "dolomite": {"color": "#A5B4FC", "ink": "#312E81", "width": 0.72},
    "conglomerate": {"color": "#E59866", "ink": "#6E2C00", "width": 1.00},
    "siltstone": {"color": "#D1C4A9", "ink": "#5C4D3C", "width": 0.60},
    "basalt": {"color": "#64748B", "ink": "#0F172A", "width": 0.85},
    "granite": {"color": "#F4A4A4", "ink": "#7F1D1D", "width": 0.90},
    "coal": {"color": "#262626", "ink": "#737373", "width": 0.50},
    "evaporite": {"color": "#F5D0FE", "ink": "#701A75", "width": 0.68},
    "chert": {"color": "#CBD5E1", "ink": "#334155", "width": 0.78},
    "tuff": {"color": "#DDD6FE", "ink": "#4C1D95", "width": 0.70},
}

_GRAIN_SIZE_MAP: dict[str, float] = {
    "clay": 0.38,
    "mud": 0.42,
    "shale": 0.45,
    "silt": 0.58,
    "very fine": 0.68,
    "fine": 0.76,
    "medium": 0.84,
    "coarse": 0.92,
    "very coarse": 0.98,
    "gravel": 1.05,
    "conglomerate": 1.05,
    "carbonate": 0.74,
    "crystalline": 0.88,
}


def _coerce_bed_records(beds: Any) -> list[dict[str, Any]]:
    to_dict_fn = getattr(beds, "to_dict", None)
    if callable(to_dict_fn):
        return [dict(r) for r in cast(Any, to_dict_fn(orient="records"))]
    if isinstance(beds, Sequence) and not isinstance(beds, (str, bytes)):
        return [dict(r) for r in beds]
    raise TypeError(
        "stratigraphic_column() beds must be a sequence of dicts or a DataFrame"
    )


def _resolve_grain_width(bed: Mapping[str, Any], lith: str, base_width: float) -> float:
    raw = bed.get("grain_size")
    if raw is None:
        return float(base_width) * float(
            LITHOLOGY_STYLES.get(lith, {"width": 0.75})["width"]
        )
    if isinstance(raw, str):
        return float(base_width) * float(_GRAIN_SIZE_MAP.get(raw.strip().lower(), 0.75))
    return float(base_width) * float(np.clip(float(raw), 0.2, 1.5))


def _draw_lithology_pattern(
    ax: Axes | _AxesMixinHost,
    lith: str,
    x0: float,
    x1: float,
    y_lo: float,
    y_hi: float,
    *,
    ink: str,
    alpha: float,
    zorder: float | None,
) -> None:
    """Draw crisp vector geological lithology texture inside `[x0, x1] x [y_lo, y_hi]`."""
    w, h = x1 - x0, y_hi - y_lo
    if w <= 1e-9 or h <= 1e-9:
        return
    n_rows = max(2, min(8, round(h / max(w * 0.28, 1e-6))))
    n_cols = max(3, min(10, round(w / max(h * 0.25, 0.12))))
    ys = np.linspace(y_lo + 0.12 * h, y_hi - 0.12 * h, n_rows)
    xs = np.linspace(x0 + 0.08 * w, x1 - 0.08 * w, n_cols)
    dx, dy = w / max(n_cols, 1), h / max(n_rows, 1)

    if lith in ("sandstone", "siltstone"):
        pts_x: list[float] = []
        pts_y: list[float] = []
        for r_idx, yv in enumerate(ys):
            shift = 0.25 * dx if (r_idx % 2 == 1) else 0.0
            for xv in xs:
                px = float(xv + shift)
                if x0 + 0.04 * w <= px <= x1 - 0.04 * w:
                    pts_x.append(px)
                    pts_y.append(float(yv))
        if pts_x:
            ax.scatter(
                pts_x,
                pts_y,
                s=3.5 if lith == "sandstone" else 2.0,
                color=ink,
                alpha=0.7 * alpha,
                linewidths=0.0,
                zorder=int(zorder) if zorder is not None else None,
            )
        if lith == "siltstone":
            for yv in ys[::2]:
                ax.plot(
                    [x0 + 0.06 * w, x1 - 0.06 * w],
                    [float(yv), float(yv)],
                    color=ink,
                    linewidth=0.5,
                    linestyle="--",
                    alpha=0.55 * alpha,
                    zorder=int(zorder) if zorder is not None else None,
                )
    elif lith == "shale":
        for r_idx, yv in enumerate(ys):
            cur = x0 + (0.08 * w if (r_idx % 2 == 1) else 0.03 * w)
            dash_w = 0.22 * w
            while cur + 0.08 * w < x1:
                ax.plot(
                    [cur, min(cur + dash_w, x1 - 0.03 * w)],
                    [float(yv), float(yv)],
                    color=ink,
                    linewidth=0.65,
                    alpha=0.75 * alpha,
                    zorder=int(zorder) if zorder is not None else None,
                )
                cur += dash_w + 0.12 * w
    elif lith in ("limestone", "dolomite"):
        h_lines = np.linspace(y_lo, y_hi, n_rows + 1)
        for yv in h_lines[1:-1]:
            ax.plot(
                [x0, x1],
                [float(yv), float(yv)],
                color=ink,
                linewidth=0.6,
                alpha=0.75 * alpha,
                zorder=int(zorder) if zorder is not None else None,
            )
        tilt = 0.18 * dx if lith == "dolomite" else 0.0
        for r_idx in range(n_rows):
            yb, yt = float(h_lines[r_idx]), float(h_lines[r_idx + 1])
            step = w / max(3, min(6, n_cols // 2 + 2))
            cur = x0 + (0.5 * step if (r_idx % 2 == 1) else 0.0) + step
            while cur < x1 - 0.05 * w:
                ax.plot(
                    [cur - tilt, cur + tilt],
                    [yb, yt],
                    color=ink,
                    linewidth=0.6,
                    alpha=0.75 * alpha,
                    zorder=int(zorder) if zorder is not None else None,
                )
                cur += step
    elif lith == "conglomerate":
        prx, pry = 0.22 * dx, 0.26 * dy
        ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        for r_idx, yv in enumerate(ys):
            shift = 0.35 * dx if (r_idx % 2 == 1) else 0.0
            for xv in xs[::2]:
                px = float(xv + shift)
                if x0 + prx < px < x1 - prx:
                    poly = np.column_stack(
                        [px + prx * np.cos(ang), float(yv) + pry * np.sin(ang)]
                    )
                    ax.add_polygon(
                        poly,
                        facecolor="#FFFFFF",
                        edgecolor=ink,
                        edgewidth=0.6,
                        alpha=0.65 * alpha,
                        zorder=int(zorder) if zorder is not None else None,
                    )
    elif lith in ("basalt", "tuff"):
        sx, sy = 0.18 * dx, 0.22 * dy
        for r_idx, yv in enumerate(ys):
            shift = 0.3 * dx if (r_idx % 2 == 1) else 0.0
            for xv in xs[::2]:
                px = float(xv + shift)
                if x0 + sx < px < x1 - sx:
                    ax.plot(
                        [px - sx, px, px + sx],
                        [float(yv) + sy, float(yv) - sy, float(yv) + sy],
                        color=ink,
                        linewidth=0.7,
                        alpha=0.75 * alpha,
                        zorder=int(zorder) if zorder is not None else None,
                    )
    elif lith == "granite":
        sx, sy = 0.18 * dx, 0.22 * dy
        for r_idx, yv in enumerate(ys):
            shift = 0.3 * dx if (r_idx % 2 == 1) else 0.0
            for xv in xs[::2]:
                px = float(xv + shift)
                if x0 + sx < px < x1 - sx:
                    ax.plot(
                        [px - sx, px + sx],
                        [float(yv), float(yv)],
                        color=ink,
                        linewidth=0.65,
                        alpha=0.75 * alpha,
                        zorder=int(zorder) if zorder is not None else None,
                    )
                    ax.plot(
                        [px, px],
                        [float(yv) - sy, float(yv) + sy],
                        color=ink,
                        linewidth=0.65,
                        alpha=0.75 * alpha,
                        zorder=int(zorder) if zorder is not None else None,
                    )
    elif lith == "coal":
        for yv in ys:
            ax.plot(
                [x0 + 0.05 * w, x1 - 0.05 * w],
                [float(yv), float(yv)],
                color=ink,
                linewidth=0.5,
                alpha=0.45 * alpha,
                zorder=int(zorder) if zorder is not None else None,
            )
    elif lith == "evaporite":
        for xv in xs[::2]:
            xr = min(x1, float(xv) + 0.35 * w)
            ax.plot(
                [float(xv), xr],
                [y_lo, y_hi],
                color=ink,
                linewidth=0.55,
                alpha=0.6 * alpha,
                zorder=int(zorder) if zorder is not None else None,
            )
            ax.plot(
                [xr, float(xv)],
                [y_lo, y_hi],
                color=ink,
                linewidth=0.55,
                alpha=0.6 * alpha,
                zorder=int(zorder) if zorder is not None else None,
            )
    elif lith == "chert":
        sx, sy = 0.2 * dx, 0.24 * dy
        for r_idx, yv in enumerate(ys):
            shift = 0.3 * dx if (r_idx % 2 == 1) else 0.0
            for xv in xs[::2]:
                px = float(xv + shift)
                if x0 + sx < px < x1 - sx:
                    tri = np.array(
                        [
                            [px - sx, float(yv) - sy],
                            [px + sx, float(yv) - sy],
                            [px, float(yv) + sy],
                        ],
                        dtype=np.float64,
                    )
                    ax.add_polygon(
                        tri,
                        facecolor="none",
                        edgecolor=ink,
                        edgewidth=0.6,
                        alpha=0.75 * alpha,
                        zorder=int(zorder) if zorder is not None else None,
                    )


def stratigraphic_column(
    ax: Axes,
    beds: Sequence[Mapping[str, Any]] | Any,
    *,
    depth_mode: str = "depth",
    x0: float = 0.0,
    width: float = 1.0,
    show_labels: bool = True,
    label_offset: float = 0.14,
    label_fontsize: float = 8.0,
    show_grain_axis: bool = True,
    edgecolor: str = "#1F2937",
    linewidth: float = 0.85,
    alpha: float = 1.0,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    zorder: float | None = None,
) -> Any:
    """Plot a publication geological stratigraphic lithology column.

    Renders stacked stratigraphic beds with 12 built-in canonical vector
    lithology fills and patterns (`"sandstone"`, `"shale"`, `"limestone"`,
    `"dolomite"`, `"conglomerate"`, `"siltstone"`, `"basalt"`, `"granite"`,
    `"coal"`, `"evaporite"`, `"chert"`, `"tuff"`), variable Wentworth grain-size
    right-edge widths, depth or stratigraphic-height vertical axes, and right-hand
    formation annotations.

    Parameters
    ----------
    ax : Axes
        Target Plotato `Axes`.
    beds : sequence of Mapping or DataFrame
        Ordered stratigraphic units. Each entry specifies either `"thickness"`
        (stacked sequentially) or explicit `"top"` and `"bottom"` bounds, plus
        `"lithology"` (one of the 12 canonical rock types), optional `"grain_size"`
        (float width multiplier or Wentworth class such as `"clay"`, `"silt"`,
        `"fine"`, `"medium"`, `"coarse"`, `"gravel"`), optional `"label"` or
        `"formation"`, and optional `"color"` override.
    depth_mode : {"depth", "height"}, default "depth"
        `"depth"` inverts the y-axis (`0` at top, increasing downward);
        `"height"` increases upward from `0`.
    x0 : float, default 0.0
        Left edge x-coordinate of the stratigraphic column.
    width : float, default 1.0
        Reference column width for `grain_size = 1.0`.
    show_labels : bool, default True
        Render right-hand formation/bed labels with horizontal tick leaders.
    label_offset : float, default 0.14
        Horizontal gap between the widest bed edge and formation labels.
    label_fontsize : float, default 8.0
        Font size in points for formation labels.
    show_grain_axis : bool, default True
        Display Wentworth grain-size ticks (`Clay`, `Silt`, `Sand`, `Gravel`)
        along the x-axis.
    edgecolor : str, default "#1F2937"
        Bed contact outline color.
    linewidth : float, default 0.85
        Bed contact outline width in points.
    alpha : float, default 1.0
        Opacity in `[0, 1]` for bed fills and patterns.
    xlabel, ylabel : str, optional
        Explicit horizontal and vertical axis labels.
    title : str, optional
        Optional axes title.
    zorder : int or float, optional
        Drawing order layer for bed patches and patterns.

    Returns
    -------
    Axes
        The target axes for method chaining.

    Examples
    --------
    >>> import plotato as plt
    >>> beds = [
    ...     {"thickness": 4.0, "lithology": "shale", "grain_size": "clay", "formation": "Caprock Shale"},
    ...     {"thickness": 6.5, "lithology": "sandstone", "grain_size": "medium", "formation": "Navajo Sst"},
    ...     {"thickness": 5.0, "lithology": "limestone", "grain_size": "carbonate", "formation": "Kaibab Lst"},
    ...     {"thickness": 3.5, "lithology": "conglomerate", "grain_size": "gravel", "formation": "Basal Cgl"},
    ... ]
    >>> fig, ax = plt.subplots()
    >>> ax.stratigraphic_column(beds, depth_mode="depth", title="Basin Core Log")
    """
    records = _coerce_bed_records(beds)
    if not records:
        raise ValueError("stratigraphic_column() requires at least one bed entry")

    mode = str(depth_mode).strip().lower()
    if mode not in ("depth", "height", "elevation"):
        raise ValueError(f"depth_mode must be 'depth' or 'height', got {depth_mode!r}")

    cursor = 0.0
    parsed_beds = []
    max_x1 = float(x0) + float(width)
    for idx, bed in enumerate(records):
        if (
            "top" in bed
            and "bottom" in bed
            and bed["top"] is not None
            and bed["bottom"] is not None
        ):
            y_a, y_b = float(bed["top"]), float(bed["bottom"])
            y_lo, y_hi = min(y_a, y_b), max(y_a, y_b)
            cursor = y_hi
        elif "thickness" in bed and bed["thickness"] is not None:
            thick = float(bed["thickness"])
            if thick <= 0.0:
                raise ValueError(f"Bed {idx} thickness must be positive, got {thick}")
            y_lo, y_hi = cursor, cursor + thick
            cursor = y_hi
        else:
            raise ValueError(
                f"Bed {idx} must define either 'thickness' or both 'top' and 'bottom'"
            )

        lith = str(bed.get("lithology", "sandstone")).strip().lower()
        style = LITHOLOGY_STYLES.get(
            lith, {"color": "#E5E7EB", "ink": "#374151", "width": 0.75}
        )
        x1 = float(x0) + _resolve_grain_width(bed, lith, float(width))
        max_x1 = max(max_x1, x1)
        parsed_beds.append(
            {
                "y_lo": y_lo,
                "y_hi": y_hi,
                "x0": float(x0),
                "x1": x1,
                "lith": lith,
                "color": str(
                    bed.get("color") or bed.get("facecolor") or style["color"]
                ),
                "ink": str(style["ink"]),
                "label": bed.get("label") or bed.get("formation") or bed.get("name"),
            }
        )

    for b in parsed_beds:
        poly = np.array(
            [
                [b["x0"], b["y_lo"]],
                [b["x1"], b["y_lo"]],
                [b["x1"], b["y_hi"]],
                [b["x0"], b["y_hi"]],
            ],
            dtype=np.float64,
        )
        ax.add_polygon(
            poly,
            facecolor=b["color"],
            edgecolor=edgecolor,
            edgewidth=float(linewidth),
            alpha=float(alpha),
            zorder=zorder,
        )
        _draw_lithology_pattern(
            ax,
            b["lith"],
            b["x0"],
            b["x1"],
            b["y_lo"],
            b["y_hi"],
            ink=b["ink"],
            alpha=float(alpha),
            zorder=zorder,
        )

    has_any_label = show_labels and any(b["label"] for b in parsed_beds)
    if has_any_label:
        lbl_x = max_x1 + float(label_offset) * float(width)
        for b in parsed_beds:
            if not b["label"]:
                continue
            y_mid = 0.5 * (b["y_lo"] + b["y_hi"])
            ax.plot(
                [b["x1"], lbl_x - 0.03 * float(width)],
                [y_mid, y_mid],
                color="#6B7280",
                linewidth=0.6,
                zorder=int(zorder) if zorder is not None else None,
            )
            ax.text(
                lbl_x,
                y_mid,
                str(b["label"]),
                ha="left",
                va="center",
                fontsize=float(label_fontsize),
                color="#111827",
            )

    min_y = min(b["y_lo"] for b in parsed_beds)
    max_y = max(b["y_hi"] for b in parsed_beds)
    x_right = max_x1 + (0.95 * float(width) if has_any_label else 0.15 * float(width))

    fmt_kw = {
        "xlim": (float(x0) - 0.05 * float(width), x_right),
        "ylim": (max_y, min_y) if mode == "depth" else (min_y, max_y),
        "xlabel": xlabel if xlabel is not None else r"Grain size ($d$)",
        "ylabel": ylabel
        if ylabel is not None
        else (
            r"Depth ($z$, m)" if mode == "depth" else r"Stratigraphic height ($h$, m)"
        ),
        "grid": False,
    }
    if show_grain_axis:
        fmt_kw["xticks"] = [
            float(x0) + f * float(width) for f in (0.38, 0.58, 0.80, 1.05)
        ]
        fmt_kw["xticklabels"] = ["Clay", "Silt", "Sand", "Gravel"]
    if title is not None:
        fmt_kw["title"] = title
    ax.format(**fmt_kw)
    return ax


__all__ = ["LITHOLOGY_STYLES", "stratigraphic_column"]
