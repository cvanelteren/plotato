"""Bipartite ribbon flow extraction and layout helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._extra_helpers import _pick_colors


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
    ax: Axes | _AxesMixinHost,
    flows: list[tuple[str, str, float]],
    *,
    source_order: Sequence[str] | None,
    target_order: Sequence[str] | None,
    colors: ColorLike | ColorSequence | None,
    alpha: float,
    gap: float,
    smooth_steps: int,
    show_labels: bool,
    edgecolor: str,
    edgewidth: float,
    flow_curvature: float,
    bar_width: float,
) -> object:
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
