"""Long-form ribbon and Bezier layout helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._plot_types_raincloud import _pick_colors


def _cubic_bezier(
    p0: float, p1: float, p2: float, p3: float, t: np.ndarray
) -> np.ndarray:
    omt = 1.0 - t
    return (
        omt * omt * omt * p0
        + 3.0 * omt * omt * t * p1
        + 3.0 * omt * t * t * p2
        + t * t * t * p3
    )


def _collect_nested_leaves(node: Mapping[str, Any]) -> list[float]:
    leaves: list[float] = []
    for val in node.values():
        if isinstance(val, Mapping):
            leaves.extend(_collect_nested_leaves(val))
        else:
            fv = float(val)
            if np.isfinite(fv) and fv > 0.0:
                leaves.append(fv)
    return leaves


def _sum_tree_node(val: Any) -> float:
    if isinstance(val, Mapping):
        return sum(_sum_tree_node(v) for v in val.values())
    fv = float(val)
    return fv if (np.isfinite(fv) and fv > 0.0) else 0.0


def _resolve_topic_colors(
    topics: Sequence[str],
    colors: ColorLike | ColorSequence,
    group_map: Mapping[Any, Any] | None,
    group_colors: Mapping[Any, str] | None,
) -> list[str]:
    if group_map is not None and group_colors is not None:
        fallback = _pick_colors(len(topics), colors=colors)
        out: list[str] = []
        for idx, t in enumerate(topics):
            grp = group_map.get(t)
            if grp is not None and grp in group_colors:
                out.append(str(group_colors[grp]))
            else:
                out.append(fallback[idx])
        return out
    return _pick_colors(len(topics), colors=colors)


def _extract_long_form_rows(
    table_obj: Any,
    id_col: str | None,
    period_col: str,
    topic_col: str,
    value_col: str | None,
) -> list[tuple[Any, Any, Any, float]]:
    rows: list[tuple[Any, Any, Any, float]] = []
    if hasattr(table_obj, "iterrows") and hasattr(table_obj, "__getitem__"):
        p_vals = list(table_obj[period_col])
        t_vals = list(table_obj[topic_col])
        i_vals = (
            list(table_obj[id_col])
            if id_col is not None
            else [idx for idx in range(len(p_vals))]
        )
        v_vals = (
            list(table_obj[value_col]) if value_col is not None else [1.0] * len(p_vals)
        )
        for ei, pi, ti, vi in zip(i_vals, p_vals, t_vals, v_vals):
            fv = float(vi)
            if np.isfinite(fv) and fv > 0.0:
                rows.append((ei, pi, ti, fv))
        return rows
    if isinstance(table_obj, Mapping):
        p_vals = list(table_obj[period_col])
        t_vals = list(table_obj[topic_col])
        i_vals = (
            list(table_obj[id_col]) if id_col is not None else list(range(len(p_vals)))
        )
        v_vals = (
            list(table_obj[value_col]) if value_col is not None else [1.0] * len(p_vals)
        )
        for ei, pi, ti, vi in zip(i_vals, p_vals, t_vals, v_vals):
            fv = float(vi)
            if np.isfinite(fv) and fv > 0.0:
                rows.append((ei, pi, ti, fv))
        return rows
    if isinstance(table_obj, Sequence) and not isinstance(table_obj, (str, bytes)):
        for idx, rec in enumerate(table_obj):
            if isinstance(rec, Mapping):
                ei = rec[id_col] if id_col is not None else idx
                pi = rec[period_col]
                ti = rec[topic_col]
                fv = float(rec.get(value_col, 1.0)) if value_col is not None else 1.0
                if np.isfinite(fv) and fv > 0.0:
                    rows.append((ei, pi, ti, fv))
        return rows
    raise TypeError(
        "Long-form ribbon() requires a DataFrame, dict of columns, or sequence of dicts"
    )


def _ribbon_long_form(
    ax: Axes | _AxesMixinHost,
    table_obj: Any,
    *,
    id_col: str | None,
    period_col: str,
    topic_col: str,
    value_col: str | None,
    period_order: Sequence[Any] | None,
    topic_order: Sequence[Any] | None,
    group_map: Mapping[Any, Any] | None,
    group_colors: Mapping[Any, str] | None,
    flow_curvature: float,
    colors: ColorLike | ColorSequence,
    alpha: float,
    gap: float,
    smooth_steps: int,
    show_labels: bool,
    edgecolor: str,
    edgewidth: float,
) -> Any:
    rows = _extract_long_form_rows(table_obj, id_col, period_col, topic_col, value_col)
    if not rows:
        raise ValueError("ribbon() long-form input contains no positive finite records")

    if period_order is not None:
        periods = list(period_order)
    else:
        seen_p = list(dict.fromkeys(r[1] for r in rows))
        try:
            periods = sorted(seen_p)
        except TypeError:
            periods = seen_p

    if topic_order is not None:
        topics = list(topic_order)
    else:
        topics = list(dict.fromkeys(r[2] for r in rows))

    p_idx_map = {p: i for i, p in enumerate(periods)}
    t_idx_map = {t: i for i, t in enumerate(topics)}
    n_topics = len(topics)
    n_periods = len(periods)
    if n_topics == 0 or n_periods == 0:
        raise ValueError("ribbon() requires non-empty periods and topics")

    palette = _resolve_topic_colors(
        [str(t) for t in topics], colors, group_map, group_colors
    )

    if id_col is None:
        mat = np.zeros((n_topics, n_periods), dtype=np.float64)
        for _, pi, ti, vi in rows:
            if pi in p_idx_map and ti in t_idx_map:
                mat[t_idx_map[ti], p_idx_map[pi]] += vi
        ax.format(xticks=list(range(n_periods)), xticklabels=[str(p) for p in periods])
        from .extra_plots import ribbon as _ribbon

        return _ribbon(
            ax,
            mat,
            x=np.arange(n_periods, dtype=np.float64),
            labels=[str(t) for t in topics],
            colors=palette,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            flow_curvature=flow_curvature,
        )

    # Alluvial entity-period-topic transition diagram
    node_totals = np.zeros((n_topics, n_periods), dtype=np.float64)
    entity_period_topic: dict[tuple[Any, int], list[tuple[int, float]]] = {}
    for ei, pi, ti, vi in rows:
        if pi not in p_idx_map or ti not in t_idx_map:
            continue
        p_i = p_idx_map[pi]
        t_i = t_idx_map[ti]
        node_totals[t_i, p_i] += vi
        entity_period_topic.setdefault((ei, p_i), []).append((t_i, vi))

    # Build period-to-period transition matrices trans[p][t_src, t_dst]
    entities = list(dict.fromkeys(r[0] for r in rows))
    transitions: list[np.ndarray] = [
        np.zeros((n_topics, n_topics), dtype=np.float64)
        for _ in range(max(0, n_periods - 1))
    ]
    for p_i in range(n_periods - 1):
        tr = transitions[p_i]
        for ei in entities:
            src_list = entity_period_topic.get((ei, p_i))
            dst_list = entity_period_topic.get((ei, p_i + 1))
            if not src_list or not dst_list:
                continue
            src_sum = sum(v for _, v in src_list)
            dst_sum = sum(v for _, v in dst_list)
            if src_sum <= 0.0 or dst_sum <= 0.0:
                continue
            for t_s, v_s in src_list:
                for t_d, v_d in dst_list:
                    tr[t_s, t_d] += v_s * (v_d / dst_sum)

    xs = np.arange(n_periods, dtype=np.float64)
    y_bot = np.zeros((n_topics, n_periods), dtype=np.float64)
    y_top = np.zeros((n_topics, n_periods), dtype=np.float64)
    usable = max(0.2, 1.0 - float(gap) * max(0, n_topics - 1))

    for p_i in range(n_periods):
        col = node_totals[:, p_i]
        active = [t_i for t_i in range(n_topics) if col[t_i] > 0.0]
        if topic_order is None:
            active.sort(key=lambda t_i: (-col[t_i], t_i))
        total = float(np.sum(col))
        cur = 1.0
        n_act = len(active)
        usable_p = max(0.2, 1.0 - float(gap) * max(0, n_act - 1))
        for t_i in active:
            h = (
                (float(col[t_i]) / total) * usable_p
                if total > 0.0
                else usable / max(1, n_topics)
            )
            y_top[t_i, p_i] = cur
            y_bot[t_i, p_i] = cur - h
            cur -= h + float(gap)

    bar_w = 0.14
    t_seg = np.linspace(0.0, 1.0, int(smooth_steps))
    curv = max(0.05, min(0.85, float(flow_curvature)))

    for p_i in range(n_periods - 1):
        tr = transitions[p_i]
        out_cursor = y_top[:, p_i].copy()
        in_cursor = y_top[:, p_i + 1].copy()
        # Scale transition heights to fit each block's height cleanly
        src_col = node_totals[:, p_i]
        dst_col = node_totals[:, p_i + 1]
        x0 = float(xs[p_i]) + 0.5 * bar_w
        x1 = float(xs[p_i + 1]) - 0.5 * bar_w
        cx = curv * (x1 - x0)
        seg_x = _cubic_bezier(x0, x0 + cx, x1 - cx, x1, t_seg)

        for t_s in range(n_topics):
            h_block_s = y_top[t_s, p_i] - y_bot[t_s, p_i]
            tr_row_sum = float(np.sum(tr[t_s, :]))
            scale_s = h_block_s / max(src_col[t_s], tr_row_sum, 1e-12)
            for t_d in range(n_topics):
                w = float(tr[t_s, t_d])
                if w <= 0.0:
                    continue
                h_block_d = y_top[t_d, p_i + 1] - y_bot[t_d, p_i + 1]
                tr_col_sum = float(np.sum(tr[:, t_d]))
                scale_d = h_block_d / max(dst_col[t_d], tr_col_sum, 1e-12)

                hs = w * scale_s
                hd = w * scale_d
                ys_top = out_cursor[t_s]
                ys_bot = ys_top - hs
                out_cursor[t_s] = ys_bot

                yd_top = in_cursor[t_d]
                yd_bot = yd_top - hd
                in_cursor[t_d] = yd_bot

                seg_top = _cubic_bezier(ys_top, ys_top, yd_top, yd_top, t_seg)
                seg_bot = _cubic_bezier(ys_bot, ys_bot, yd_bot, yd_bot, t_seg)
                poly = np.vstack(
                    [
                        np.column_stack([seg_x, seg_top]),
                        np.column_stack([seg_x[::-1], seg_bot[::-1]]),
                    ]
                )
                ax.add_polygon(
                    poly,
                    facecolor=palette[t_s],
                    edgecolor="none",
                    edgewidth=0.0,
                    alpha=float(alpha) * 0.72,
                )

    for p_i in range(n_periods):
        for t_i in range(n_topics):
            h = y_top[t_i, p_i] - y_bot[t_i, p_i]
            if h <= 0.0:
                continue
            ax.add_rect(
                float(xs[p_i]) - 0.5 * bar_w,
                y_bot[t_i, p_i],
                bar_w,
                h,
                facecolor=palette[t_i],
                edgecolor=edgecolor,
                edgewidth=float(edgewidth),
                alpha=min(1.0, float(alpha) + 0.2),
            )
            if show_labels and p_i == n_periods - 1:
                ym = 0.5 * (y_top[t_i, p_i] + y_bot[t_i, p_i])
                ax.text(
                    float(xs[p_i]) + 0.5 * bar_w + 0.06,
                    ym,
                    str(topics[t_i]),
                    fontsize=7.5,
                    ha="left",
                    color="#22252A",
                )

    right_pad = 0.35 if show_labels else 0.2
    ax.format(
        xticks=xs.tolist(),
        xticklabels=[str(p) for p in periods],
        yticks=[],
        grid=False,
        spines={"left": False, "right": False, "top": False, "bottom": True},
        xlim=(float(xs[0]) - 0.25, float(xs[-1]) + right_pad),
        ylim=(-0.03, 1.03),
    )
    return ax
