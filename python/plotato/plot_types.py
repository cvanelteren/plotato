"""UltraPlot specialized scientific plot types built on Plotato's native Rust primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .colors import (
    Colormap,
    Cycle,
    contrasting_text_color,
    resolve_cmap_name,
)
from .data import finite_runs, is_sequence_of_sequences, split_negpos_runs
from .rc import rc


def _pick_colors(
    n: int,
    colors: Any = None,
    cmap: Any = None,
) -> list[str]:
    if n <= 0:
        return []
    if colors is not None:
        cyc = Cycle(colors)
        return [cyc.color_at(i) for i in range(n)]
    if cmap is not None:
        cm = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
        return cm.colors(n)
    cyc = Cycle(rc["cycle"])
    return [cyc.color_at(i) for i in range(n)]


def _gaussian_kde(
    values: np.ndarray,
    grid: np.ndarray,
    bandwidth: float | None = None,
) -> np.ndarray:
    """Pure-NumPy Gaussian KDE with Silverman bandwidth selection (chunked for large arrays)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return np.zeros_like(grid, dtype=np.float64)
    if n == 1:
        bw = float(bandwidth) if bandwidth is not None and bandwidth > 0 else 1.0
        z = (grid - arr[0]) / bw
        return np.exp(-0.5 * z * z) / (bw * np.sqrt(2.0 * np.pi))

    if bandwidth is not None and bandwidth > 0:
        bw = float(bandwidth)
    else:
        std = float(np.std(arr, ddof=1))
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        iqr = float(q75 - q25) / 1.34
        scale = min(std, iqr) if iqr > 0.0 and std > 0.0 else max(std, iqr)
        if scale <= 1e-12:
            span = max(1e-3, float(np.ptp(arr)))
            scale = span * 0.25
        bw = max(1e-6, 0.9 * scale * (n**-0.2))

    density = np.zeros(grid.size, dtype=np.float64)
    norm_factor = 1.0 / (n * bw * np.sqrt(2.0 * np.pi))
    chunk_size = 4096
    for start in range(0, n, chunk_size):
        chunk = arr[start : start + chunk_size]
        diff = (grid[:, None] - chunk[None, :]) / bw
        density += np.sum(np.exp(-0.5 * diff * diff), axis=1)
    return density * norm_factor


def _normalize_group_arrays(data: Any) -> list[np.ndarray]:
    if isinstance(data, np.ndarray) and data.ndim == 2:
        return [np.asarray(data[:, i], dtype=np.float64) for i in range(data.shape[1])]
    if is_sequence_of_sequences(data):
        return [np.asarray(g, dtype=np.float64).ravel() for g in data]
    if isinstance(data, Mapping):
        return [np.asarray(v, dtype=np.float64).ravel() for v in data.values()]
    return [np.asarray(data, dtype=np.float64).ravel()]


def raincloud(
    ax: Any,
    data: Any,
    positions: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    colors: Any = None,
    orientation: str = "v",
    jitter: float = 0.075,
    width: float = 0.36,
    alpha: float = 0.45,
    seed: int = 42,
    show_box: bool = True,
    show_points: bool = True,
    point_size: float = 11.0,
    edgecolor: str = "#22252A",
    gridsize: int = 96,
) -> Any:
    r"""Draw a raincloud plot combining a half-KDE cloud, slim boxplot, and jittered raw points.

    Renders three complementary views of each group's distribution side by
    side: a translucent Gaussian kernel density estimate ("cloud"), a slim
    interquartile boxplot with whiskers and median bar, and jittered raw
    observations ("rain").

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the raincloud plot.
    data : array-like, sequence of array-like, or mapping of str to array-like
        Distribution samples to plot. Accepts a 1D array (single group), a 2D
        array or sequence of 1D arrays (one group per entry), or a mapping
        ``{group_name: values}`` whose keys supply default category labels.
    positions : sequence of float or None, optional
        Explicit coordinate centers for each group along the category axis.
        Defaults to ``0, 1, ..., n_groups - 1``.
    labels : sequence of str or None, optional
        Tick labels for each group along the category axis. Defaults to the
        mapping keys when ``data`` is a dict-like object.
    colors : str, sequence of str, or Cycle, optional
        Fill colors for the KDE clouds, boxes, and jittered points. Accepts a
        single color string, a sequence of per-group colors, or a Plotato
        color cycle; defaults to the active property cycle.
    orientation : {'v', 'h', 'vertical', 'horizontal'}, default 'v'
        Orientation of the distribution axis. Values starting with ``'h'``
        draw horizontal clouds along the x-axis; otherwise vertical along y.
    jitter : float, default 0.075
        Half-width of uniform random jitter applied to the raw observation
        points in category-axis units.
    width : float, default 0.36
        Nominal width scaling the KDE cloud height, boxplot thickness, and
        offset between cloud, box, and rain points.
    alpha : float, default 0.45
        Opacity of the translucent KDE cloud polygons in ``[0, 1]``.
    seed : int, default 42
        Random seed used by ``numpy.random.default_rng`` for reproducible
        point jitter.
    show_box : bool, default True
        Whether to draw the slim interquartile boxplot with whiskers and
        median bar next to each cloud.
    show_points : bool, default True
        Whether to overlay the jittered raw observations alongside each box.
    point_size : float, default 11.0
        Marker area in points squared for the jittered scatter points.
    edgecolor : str, default '#22252A'
        Stroke color used for KDE outlines, boxplot borders, whiskers, and
        median bars.
    gridsize : int, default 96
        Number of evaluation points used for each Gaussian KDE curve across
        the finite data support.

    Returns
    -------
    Axes
        The target axes containing the rendered raincloud layers.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> reaction_ms = {
    ...     "Baseline": rng.normal(310.0, 28.0, size=90),
    ...     "Caffeine": rng.normal(278.0, 22.0, size=90),
    ...     "Sleep Deprived": rng.gamma(6.0, 14.0, size=90) + 280.0,
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
    >>> plt.plot_types.raincloud(ax, reaction_ms, orientation="v", seed=7)
    >>> ax.format(ylabel="Reaction time ($t_r$, ms)", title="Psychomotor Vigilance")
    >>> fig.save("raincloud_reaction_time.svg")
    """
    if labels is None and isinstance(data, Mapping):
        labels = [str(k) for k in data.keys()]
    groups = _normalize_group_arrays(data)
    n_groups = len(groups)
    pos_list = (
        [float(p) for p in positions]
        if positions is not None
        else [float(i) for i in range(n_groups)]
    )
    if len(pos_list) != n_groups:
        raise ValueError(
            f"positions length ({len(pos_list)}) != number of groups ({n_groups})"
        )
    palette = _pick_colors(n_groups, colors=colors)
    is_horiz = str(orientation).strip().lower().startswith("h")
    w = float(width)
    rng = np.random.default_rng(int(seed))

    # Global data span for crisp pixel-consistent median bar thickness
    all_finite = [g[np.isfinite(g)] for g in groups if np.any(np.isfinite(g))]
    if all_finite:
        g_min = min(float(np.min(g)) for g in all_finite)
        g_max = max(float(np.max(g)) for g in all_finite)
        global_span = max(1e-6, g_max - g_min)
    else:
        global_span = 1.0
    med_thick = 0.0045 * global_span

    for i, (vals_raw, pos, col) in enumerate(zip(groups, pos_list, palette)):
        vals = vals_raw[np.isfinite(vals_raw)]
        if vals.size == 0:
            continue
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        # Clip KDE cleanly to observed data support (matching UltraPlot raincloud)
        grid = np.linspace(vmin, vmax, int(gridsize))
        dens = _gaussian_kde(vals, grid)
        dmax = float(np.max(dens))
        scaled = (dens / dmax) * (0.88 * w) if dmax > 0.0 else np.zeros_like(dens)

        # Clean air gap between the slim boxplot and the translucent KDE cloud
        base = pos + 0.22 * w
        offsets = np.concatenate([[base], base + scaled, [base]])
        coords = np.concatenate([[grid[0]], grid, [grid[-1]]])
        poly = (
            np.column_stack([coords, offsets])
            if is_horiz
            else np.column_stack([offsets, coords])
        )
        ax.add_polygon(
            poly,
            facecolor=col,
            edgecolor=edgecolor,
            edgewidth=0.6,
            alpha=float(alpha),
        )

        if show_box:
            q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
            iqr = q3 - q1
            lo_candidates = vals[vals >= q1 - 1.5 * iqr]
            hi_candidates = vals[vals <= q3 + 1.5 * iqr]
            w_lo = float(np.min(lo_candidates)) if lo_candidates.size > 0 else vmin
            w_hi = float(np.max(hi_candidates)) if hi_candidates.size > 0 else vmax
            box_w = max(0.04, 0.26 * w)
            cap_half = 0.28 * box_w
            b0 = pos - 0.5 * box_w
            if is_horiz:
                ax.plot([w_lo, q1], [pos, pos], color=edgecolor, linewidth=0.9)
                ax.plot([q3, w_hi], [pos, pos], color=edgecolor, linewidth=0.9)
                ax.plot(
                    [w_lo, w_lo],
                    [pos - cap_half, pos + cap_half],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.plot(
                    [w_hi, w_hi],
                    [pos - cap_half, pos + cap_half],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.add_rect(
                    q1,
                    b0,
                    max(1e-9, q3 - q1),
                    box_w,
                    facecolor=col,
                    edgecolor=edgecolor,
                    edgewidth=0.85,
                    alpha=0.96,
                )
                # Draw median bar as a patch AFTER box so it renders crisply on top in all backends
                ax.add_rect(
                    med - 0.5 * med_thick,
                    b0,
                    med_thick,
                    box_w,
                    facecolor=edgecolor,
                    edgecolor=edgecolor,
                    edgewidth=0.0,
                    alpha=1.0,
                )
            else:
                ax.plot([pos, pos], [w_lo, q1], color=edgecolor, linewidth=0.9)
                ax.plot([pos, pos], [q3, w_hi], color=edgecolor, linewidth=0.9)
                ax.plot(
                    [pos - cap_half, pos + cap_half],
                    [w_lo, w_lo],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.plot(
                    [pos - cap_half, pos + cap_half],
                    [w_hi, w_hi],
                    color=edgecolor,
                    linewidth=0.9,
                )
                ax.add_rect(
                    b0,
                    q1,
                    box_w,
                    max(1e-9, q3 - q1),
                    facecolor=col,
                    edgecolor=edgecolor,
                    edgewidth=0.85,
                    alpha=0.96,
                )
                ax.add_rect(
                    b0,
                    med - 0.5 * med_thick,
                    box_w,
                    med_thick,
                    facecolor=edgecolor,
                    edgecolor=edgecolor,
                    edgewidth=0.0,
                    alpha=1.0,
                )

        if show_points:
            center_pts = pos - 0.44 * w
            jit = rng.uniform(-float(jitter), float(jitter), size=vals.size)
            pts_off = center_pts + jit
            if is_horiz:
                ax.scatter(
                    vals,
                    pts_off,
                    s=float(point_size),
                    color=col,
                    alpha=0.58,
                    edgewidth=0.0,
                )
            else:
                ax.scatter(
                    pts_off,
                    vals,
                    s=float(point_size),
                    color=col,
                    alpha=0.58,
                    edgewidth=0.0,
                )

    if labels is not None:
        lbl_list = [str(lbl) for lbl in labels]
        if is_horiz:
            ax.format(yticks=pos_list, yticklabels=lbl_list)
        else:
            ax.format(xticks=pos_list, xticklabels=lbl_list)
    return ax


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
    colors: Any,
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
    ax: Any,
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
    colors: Any,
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


def _resolve_color_mapping(
    values: Any,
    *,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    norm: Any = None,
    levels: Any = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
) -> tuple[Colormap, float, float, Any, Any, list[float] | None]:
    """Resolve colormap, bounds, norm, Rust-safe norm, and discrete level edges."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]

    if finite.size == 0:
        dmin, dmax = 0.0, 1.0
    elif robust is not False and robust is not None:
        if robust is True:
            p_lo, p_hi = 2.0, 98.0
        elif (
            isinstance(robust, Sequence)
            and not isinstance(robust, (str, bytes))
            and len(robust) == 2
        ):
            p_lo, p_hi = float(robust[0]), float(robust[1])
        else:
            r = float(robust)
            p_lo, p_hi = (100.0 - r, r) if r > 50.0 else (r, 100.0 - r)
        dmin, dmax = (float(v) for v in np.percentile(finite, [p_lo, p_hi]))
    else:
        dmin, dmax = float(np.min(finite)), float(np.max(finite))

    eff_norm = norm
    if eff_norm is not None and isinstance(
        eff_norm, (str, tuple, Sequence, np.ndarray)
    ):
        from .scales import Norm as _resolve_norm

        eff_norm = _resolve_norm(eff_norm)

    eff_vmin = float(vmin) if vmin is not None else dmin
    eff_vmax = float(vmax) if vmax is not None else dmax
    if eff_norm is not None:
        if vmin is None and getattr(eff_norm, "vmin", None) is not None:
            eff_vmin = float(eff_norm.vmin)
        if vmax is None and getattr(eff_norm, "vmax", None) is not None:
            eff_vmax = float(eff_norm.vmax)

    if symmetric:
        vc = 0.0 if vcenter is None else float(vcenter)
        half = max(abs(eff_vmin - vc), abs(eff_vmax - vc))
        if vmin is None:
            eff_vmin = vc - half
        if vmax is None:
            eff_vmax = vc + half

    if vcenter is not None and eff_norm is None:
        from .norms import TwoSlopeNorm

        eff_norm = TwoSlopeNorm(vcenter=float(vcenter), vmin=eff_vmin, vmax=eff_vmax)

    resolved_levels: list[float] | None = None
    if levels is not None:
        if isinstance(levels, (int, np.integer)):
            n_lvl = max(2, int(levels))
            resolved_levels = [
                float(v) for v in np.linspace(eff_vmin, eff_vmax, n_lvl + 1)
            ]
        else:
            lvl_arr = np.asarray(levels, dtype=np.float64).ravel()
            lvl_arr = lvl_arr[np.isfinite(lvl_arr)]
            if lvl_arr.size >= 2:
                resolved_levels = lvl_arr.tolist()
                if vmin is None:
                    eff_vmin = float(resolved_levels[0])
                if vmax is None:
                    eff_vmax = float(resolved_levels[-1])
    elif eff_norm is not None and hasattr(eff_norm, "boundaries"):
        b_list = [float(b) for b in eff_norm.boundaries]
        if len(b_list) >= 2:
            resolved_levels = b_list
    elif discrete is True:
        resolved_levels = [float(v) for v in np.linspace(eff_vmin, eff_vmax, 11)]

    if resolved_levels is not None and discrete is not False:
        if eff_norm is None:
            from .scales import DiscreteNorm

            eff_norm = DiscreteNorm(resolved_levels)
        elif not hasattr(eff_norm, "boundaries") and (
            discrete is True or levels is not None
        ):
            from .scales import DiscreteNorm

            eff_norm = DiscreteNorm(resolved_levels, norm=eff_norm)

    # Ensure Rust axes primitives never fail on DivergingNorm dict serialization
    ax_norm = eff_norm
    if eff_norm is not None and getattr(eff_norm, "kind", None) == "diverging":
        from .norms import TwoSlopeNorm

        vc = float(getattr(eff_norm, "vcenter", 0.0))
        if getattr(eff_norm, "fair", True):
            half = max(abs(eff_vmin - vc), abs(eff_vmax - vc))
            if vmin is None:
                eff_vmin = vc - half
            if vmax is None:
                eff_vmax = vc + half
        ax_norm = TwoSlopeNorm(vcenter=vc, vmin=eff_vmin, vmax=eff_vmax)

    cm = (
        cmap
        if isinstance(cmap, Colormap)
        else Colormap(cmap if cmap is not None else rc["cmap"])
    )
    return cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels


def _eval_norm_array(vals: np.ndarray, lo: float, hi: float, norm: Any) -> np.ndarray:
    """Evaluate scalar or array `vals` into `[0, 1]` using `norm` and bounds `(lo, hi)`."""
    arr = np.asarray(vals, dtype=np.float64)
    if norm is None:
        span = hi - lo if hi > lo else 1.0
        return np.clip((arr - lo) / span, 0.0, 1.0)

    kind = getattr(norm, "kind", None)
    if kind == "log":
        pos_lo = lo if lo > 0.0 else 1e-12
        pos_hi = hi if hi > pos_lo else pos_lo * 10.0
        l_lo = np.log10(pos_lo)
        l_hi = np.log10(pos_hi)
        span = l_hi - l_lo if l_hi > l_lo else 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            safe = np.where(arr > 0.0, arr, pos_lo)
            return np.clip((np.log10(safe) - l_lo) / span, 0.0, 1.0)
    if kind in ("twoslope", "diverging"):
        vc = float(getattr(norm, "vcenter", 0.0))
        if kind == "diverging" and getattr(norm, "fair", True):
            half = max(abs(vc - lo), abs(hi - vc))
            if half <= 0.0:
                return np.full_like(arr, 0.5)
            return np.clip(0.5 + (arr - vc) / (2.0 * half), 0.0, 1.0)
        below = np.full_like(arr, 0.5) if vc <= lo else 0.5 * (arr - lo) / (vc - lo)
        above = (
            np.full_like(arr, 0.5) if hi <= vc else 0.5 + 0.5 * (arr - vc) / (hi - vc)
        )
        return np.clip(np.where(arr <= vc, below, above), 0.0, 1.0)
    if kind in ("boundary", "discrete") and hasattr(norm, "boundaries"):
        if kind == "discrete" and callable(norm):
            return np.clip(np.asarray(norm(arr), dtype=np.float64), 0.0, 1.0)
        edges = np.asarray(norm.boundaries, dtype=np.float64)
        nbins = max(1, len(edges) - 1)
        idx = np.clip(np.searchsorted(edges, arr, side="right") - 1, 0, nbins - 1)
        return idx / float(max(1, nbins - 1)) if nbins > 1 else np.zeros_like(arr)
    if callable(norm):
        return np.clip(np.asarray(norm(arr), dtype=np.float64), 0.0, 1.0)

    span = hi - lo if hi > lo else 1.0
    return np.clip((arr - lo) / span, 0.0, 1.0)


def _build_colorbar_kw(
    colorbar_kw: Mapping[str, Any] | None,
    *,
    label: str | None = None,
    extend: str | None = None,
    levels: list[float] | None = None,
    discrete: bool | None = None,
    norm: Any = None,
) -> dict[str, Any]:
    cb_kw: dict[str, Any] = dict(colorbar_kw) if colorbar_kw is not None else {}
    if label is not None:
        cb_kw.setdefault("label", label)
    if extend is not None:
        cb_kw.setdefault("extend", extend)
    if levels is not None:
        cb_kw.setdefault("levels", levels)
    if discrete is not None:
        cb_kw.setdefault("discrete", discrete)
    if norm is not None:
        cb_kw.setdefault("norm", norm)
    return cb_kw


def parametric(
    ax: Any,
    x: Any,
    y: Any = None,
    c: Any = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    linewidth: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    n_bins: int = 96,
    *,
    lw: float | None = None,
    cmap_kw: Mapping[str, Any] | None = None,
    norm: Any = None,
    levels: Any = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
    cbar: bool = False,
    colorbar: bool | str | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Plot a color-graded polyline colored by scalar or categorical values ``c``.

    Splits a 2D curve into color-mapped segments according to vertex values
    (midpoint-split so every vertex color is represented cleanly) or segment
    values, and returns a :class:`~plotato.axes.Mappable` suitable for
    colorbars.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the parametric curve.
    x : array-like
        1D sequence of x-coordinates, or y-values when ``y`` is ``None`` (in
        which case ``x`` defaults to ``0, 1, ..., N - 1``). Must contain at
        least 2 elements.
    y : array-like or None, optional
        1D sequence of y-coordinates with the same length as ``x``. When
        ``None``, ``x`` is treated as y-values against integer indices.
    c : array-like of float or str, optional
        Coloring variable of length ``N`` (per-vertex) or ``N - 1``
        (per-segment). Accepts numeric arrays or sequences of categorical
        string labels; defaults to normalized cumulative arc length.
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance mapping
        ``c`` to stroke colors. Defaults to ``rc["cmap"]``.
    vmin : float or None, optional
        Lower bound for scalar color normalization. Inferred from finite
        values of ``c`` when ``None``.
    vmax : float or None, optional
        Upper bound for scalar color normalization. Inferred from finite
        values of ``c`` when ``None``.
    linewidth : float or None, optional
        Polyline stroke width in points. Defaults to ``lw`` or ``2.0``.
    alpha : float, default 1.0
        Opacity of the rendered polyline segments in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first plotted segment of the curve.
    n_bins : int, default 96
        Number of discrete color buckets used when discretizing continuous
        scalar values along the curve.
    lw : float or None, optional
        Alias for ``linewidth`` in points (used when ``linewidth`` is ``None``).
    cmap_kw : mapping of str to Any, optional
        Keyword arguments forwarded to :class:`~plotato.colors.Colormap`
        (such as ``left``, ``right``, or ``reverse``).
    norm : Normalize, str, or None, optional
        Color normalizer instance (e.g. ``LogNorm``, ``TwoSlopeNorm``) or
        normalizer name controlling how ``c`` maps onto ``[0, 1]``.
    levels : int or sequence of float, optional
        Explicit level count or monotonic bin edges for discrete color
        quantization along the trajectory.
    discrete : bool or None, optional
        Whether to use discrete binned colormap sampling instead of
        continuous interpolation.
    robust : bool, float, or sequence of float, default False
        Clip color limits to robust percentiles (2nd-98th when ``True``, or
        custom percentile bounds) to ignore outliers.
    symmetric : bool, default False
        If ``True``, center the color range symmetrically around ``0`` (or
        ``vcenter``).
    vcenter : float or None, optional
        Diverging midpoint value for asymmetric or centered two-slope color
        normalization.
    cbar : bool, default False
        If ``True``, automatically attach a colorbar for the returned
        mappable.
    colorbar : bool, str, or None, optional
        Overrides ``cbar`` when provided. Accepts ``True`` or a colorbar
        location string such as ``'r'``, ``'b'``, ``'l'``, or ``'t'``.
    colorbar_kw : mapping of str to Any, optional
        Extra keyword arguments forwarded to ``ax.colorbar()`` (for example
        ``{"label": "Time ($t$, s)"}``).

    Returns
    -------
    Mappable
        Color-mapping handle recording the resolved colormap, limits, levels,
        and norm for attaching colorbars.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 4.0 * np.pi, 240)
    >>> decay = np.exp(-0.12 * t)
    >>> x = decay * np.cos(t)
    >>> y = decay * np.sin(t)
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> m = plt.plot_types.parametric(
    ...     ax, x, y, c=t, cmap="viridis", linewidth=2.4, colorbar="r",
    ...     colorbar_kw={"label": "Phase time ($t$, s)"},
    ... )
    >>> ax.format(xlabel="Displacement ($x$)", ylabel="Velocity ($v$)", aspect="equal")
    >>> fig.save("parametric_damped_spiral.svg")
    """
    eff_lw = (
        float(linewidth)
        if linewidth is not None
        else (float(lw) if lw is not None else 2.0)
    )

    if y is None:
        y_arr = np.asarray(x, dtype=np.float64).ravel()
        x_arr = np.arange(y_arr.size, dtype=np.float64)
    else:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"x length ({x_arr.size}) != y length ({y_arr.size})")
    if x_arr.size < 2:
        raise ValueError("parametric() requires at least 2 points")

    cat_labels: list[str] | None = None
    vertex_colored = True
    if c is None:
        ds = np.hypot(np.diff(x_arr), np.diff(y_arr))
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        c_arr = arc / arc[-1] if arc[-1] > 0.0 else np.linspace(0.0, 1.0, x_arr.size)
    else:
        c_seq = list(c) if not isinstance(c, np.ndarray) else c.ravel().tolist()
        if len(c_seq) > 0 and all(isinstance(v, str) for v in c_seq):
            cat_labels = [str(v) for v in c_seq]
            c_arr = np.arange(len(cat_labels), dtype=np.float64)
        else:
            c_arr = np.asarray(c, dtype=np.float64).ravel()
        if c_arr.size == x_arr.size - 1:
            vertex_colored = False
        elif c_arr.size != x_arr.size:
            raise ValueError(
                f"c length ({c_arr.size}) must match x/y length ({x_arr.size})"
            )

    eff_cmap: Any = cmap
    if cmap_kw:
        base_cm = cmap if cmap is not None else rc["cmap"]
        eff_cmap = Colormap(base_cm, **dict(cmap_kw))

    cm, rmin, rmax, eff_norm, ax_norm, resolved_levels = _resolve_color_mapping(
        c_arr,
        cmap=eff_cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        levels=levels,
        discrete=discrete,
        robust=robust,
        symmetric=symmetric,
        vcenter=vcenter,
    )

    if cat_labels is not None:
        bins = max(2, len(cat_labels))
        rmin = -0.5
        rmax = float(len(cat_labels) - 0.5)
    elif resolved_levels is not None and len(resolved_levels) >= 2:
        bins = max(2, len(resolved_levels) - 1)
    else:
        bins = max(2, int(cm.discrete) if cm.discrete is not None else int(n_bins))

    def _sample_bin_color(b_idx: int) -> str:
        # Use bin-center sampling for discrete/categorical colorbars so polyline colors match
        # each discrete colorbar band identically (UltraPlot `parametric` parity).
        if (
            cat_labels is not None
            or resolved_levels is not None
            or cm.discrete is not None
        ):
            t = (float(b_idx) + 0.5) / float(bins)
        else:
            t = float(b_idx) / float(max(1, bins - 1))
        return cm.sample(t)

    if vertex_colored:
        # UltraPlot midpoint-split rendering: each vertex `i` owns `[mid(i-1, i), pt_i, mid(i, i+1)]`
        # so all N vertex colors appear on the curve and thick interior vertices form crisp miter joins.
        mx = 0.5 * (x_arr[:-1] + x_arr[1:])
        my = 0.5 * (y_arr[:-1] + y_arr[1:])
        valid_pt = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(c_arr)
        safe_c = np.where(valid_pt, c_arr, rmin)
        if cat_labels is not None:
            v_bin = np.where(
                valid_pt,
                np.clip(np.rint(safe_c).astype(np.int64), 0, bins - 1),
                -1,
            )
        else:
            v_norm = _eval_norm_array(safe_c, rmin, rmax, eff_norm)
            v_bin = np.where(
                valid_pt,
                np.clip((v_norm * bins).astype(np.int64), 0, bins - 1),
                -1,
            )

        # Merge contiguous vertices sharing the same color bucket into one polyline.
        i = 0
        first = True
        n_pts = x_arr.size
        while i < n_pts:
            b = int(v_bin[i])
            if b < 0:
                i += 1
                continue
            j = i + 1
            while j < n_pts and int(v_bin[j]) == b:
                j += 1
            xs_piece: list[float] = []
            ys_piece: list[float] = []
            if i > 0 and bool(valid_pt[i - 1]):
                xs_piece.append(float(mx[i - 1]))
                ys_piece.append(float(my[i - 1]))
            for k in range(i, j):
                xs_piece.append(float(x_arr[k]))
                ys_piece.append(float(y_arr[k]))
            if j < n_pts and bool(valid_pt[j]):
                xs_piece.append(float(mx[j - 1]))
                ys_piece.append(float(my[j - 1]))
            if len(xs_piece) >= 2:
                ax.plot(
                    xs_piece,
                    ys_piece,
                    color=_sample_bin_color(b),
                    linewidth=eff_lw,
                    alpha=float(alpha),
                    label=label if first else None,
                )
                first = False
            i = j
    else:
        valid_seg = (
            np.isfinite(x_arr[:-1])
            & np.isfinite(x_arr[1:])
            & np.isfinite(y_arr[:-1])
            & np.isfinite(y_arr[1:])
            & np.isfinite(c_arr)
        )
        safe_seg = np.where(valid_seg, c_arr, rmin)
        if cat_labels is not None:
            seg_bin = np.where(
                valid_seg,
                np.clip(np.rint(safe_seg).astype(np.int64), 0, bins - 1),
                -1,
            )
        else:
            norm_vals = _eval_norm_array(safe_seg, rmin, rmax, eff_norm)
            seg_bin = np.where(
                valid_seg,
                np.clip((norm_vals * bins).astype(np.int64), 0, bins - 1),
                -1,
            )

        start = 0
        first = True
        while start < seg_bin.size:
            b = int(seg_bin[start])
            if b < 0:
                start += 1
                continue
            end = start + 1
            while end < seg_bin.size and int(seg_bin[end]) == b:
                end += 1
            ax.plot(
                x_arr[start : end + 1],
                y_arr[start : end + 1],
                color=_sample_bin_color(b),
                linewidth=eff_lw,
                alpha=float(alpha),
                label=label if first else None,
            )
            first = False
            start = end

    from .axes import Mappable

    cmap_name = (
        ax._register_cmap(cm) if hasattr(ax, "_register_cmap") else cm.to_plotato_name()
    )
    mappable = Mappable(
        cmap_name,
        rmin,
        rmax,
        ax._id,
        levels=resolved_levels,
        norm=eff_norm,
    )
    ax._last_mappable = mappable
    eff_cbar = (
        (True if isinstance(colorbar, str) else bool(colorbar))
        if colorbar is not None
        else bool(cbar)
    )
    if eff_cbar:
        cb_kw = _build_colorbar_kw(
            colorbar_kw,
            levels=resolved_levels,
            discrete=discrete,
            norm=None if (cat_labels is not None and norm is None) else ax_norm,
        )
        if isinstance(colorbar, str):
            cb_kw.setdefault("loc", colorbar)
        if cat_labels is not None:
            cb_kw.setdefault("values", np.arange(len(cat_labels), dtype=np.float64))
            cb_kw.setdefault("center_levels", True)
            cb_kw.setdefault("ticklabels", list(cat_labels))
        ax.colorbar(mappable, **cb_kw)
    return mappable


def heatmap(
    ax: Any,
    data: Any,
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    annot: bool = True,
    fmt: str | None = None,
    cbar: bool = False,
    cbar_label: str | None = None,
    annot_fontsize: float = 7.5,
    alpha: float = 1.0,
    origin: str = "lower",
    *,
    xticklabels: Sequence[str] | None = None,
    yticklabels: Sequence[str] | None = None,
    labels: bool | None = None,
    colorbar: Any = None,
    aspect: Any = 1.0,
    extend: str | None = None,
    norm: Any = None,
    levels: Any = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Draw an annotated 2D matrix heatmap with optional colorbar and high-contrast cell text.

    Renders a 2D numeric array or DataFrame as a grid of color-mapped cells,
    automatically choosing light or dark annotation text per cell for WCAG
    contrast against the cell background color.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to render the heatmap.
    data : 2D array-like or DataFrame
        Matrix of numeric values with shape ``(nrows, ncols)``. When a
        pandas/Polars-like DataFrame is passed, its ``index`` and ``columns``
        populate default row and column tick labels.
    xlabels : sequence of str or None, optional
        Column tick labels along the x-axis (length ``ncols``).
    ylabels : sequence of str or None, optional
        Row tick labels along the y-axis (length ``nrows``).
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance.
    vmin : float or None, optional
        Lower data limit for color mapping; inferred from ``data`` if ``None``.
    vmax : float or None, optional
        Upper data limit for color mapping; inferred from ``data`` if ``None``.
    annot : bool, default True
        Whether to draw formatted numeric value text inside each finite cell.
    fmt : str or None, optional
        Python format specification for cell text (e.g. ``'.2f'`` or
        ``'.1%'``). Defaults to ``SimpleFormatter(precision=2, zerotrim=True)``.
    cbar : bool, default False
        If ``True``, attach a colorbar next to the heatmap.
    cbar_label : str or None, optional
        Axis label placed on the attached colorbar.
    annot_fontsize : float, default 7.5
        Font size in points for cell value annotations.
    alpha : float, default 1.0
        Opacity of the rendered heatmap image in ``[0, 1]``.
    origin : {'lower', 'upper'}, default 'lower'
        Placement of row index ``0`` at the bottom (``'lower'``) or top
        (``'upper'``) of the axes.
    xticklabels : sequence of str or None, optional
        Alias for ``xlabels`` used when ``xlabels`` is ``None``.
    yticklabels : sequence of str or None, optional
        Alias for ``ylabels`` used when ``ylabels`` is ``None``.
    labels : bool or None, optional
        Alias overriding ``annot`` when provided.
    colorbar : bool, str, or None, optional
        Overrides ``cbar`` when provided; accepts ``True`` or a colorbar
        location string such as ``'r'`` or ``'b'``.
    aspect : float, str, or None, default 1.0
        Axes aspect ratio passed to ``ax.format(aspect=...)``; ``1.0`` draws
        square cells and ``None`` leaves the aspect unconstrained.
    extend : {'neither', 'both', 'min', 'max'} or None, optional
        Triangular out-of-range extension arrows drawn on the colorbar.
    norm : Normalize, str, or None, optional
        Color normalizer instance or name (e.g. ``'log'``, ``TwoSlopeNorm``).
    levels : int or sequence of float, optional
        Discrete color level count or explicit monotonic level edges.
    discrete : bool or None, optional
        Whether to quantize colors into discrete bands.
    robust : bool, float, or sequence of float, default False
        Compute ``vmin``/``vmax`` from robust percentiles instead of raw
        min/max.
    symmetric : bool, default False
        Center the color range symmetrically around zero or ``vcenter``.
    vcenter : float or None, optional
        Diverging midpoint value for two-slope color normalization.
    colorbar_kw : mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Mappable
        Color-mapping handle returned by the underlying image layer.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(11)
    >>> samples = rng.normal(size=(200, 4))
    >>> samples[:, 1] += 0.7 * samples[:, 0]
    >>> samples[:, 3] -= 0.5 * samples[:, 2]
    >>> corr = np.corrcoef(samples, rowvar=False)
    >>> names = ["Temp", "Flux", "Press", "Flow"]
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> plt.plot_types.heatmap(
    ...     ax, corr, xlabels=names, ylabels=names, cmap="coolwarm",
    ...     vmin=-1.0, vmax=1.0, fmt=".2f", cbar=True, cbar_label="Correlation ($r$)",
    ... )
    >>> ax.format(title="Sensor Correlation Matrix")
    >>> fig.save("heatmap_sensor_corr.svg")
    """
    eff_xlabels = xlabels if xlabels is not None else xticklabels
    eff_ylabels = ylabels if ylabels is not None else yticklabels
    if eff_xlabels is None and hasattr(data, "columns"):
        eff_xlabels = [str(v) for v in data.columns]
    if eff_ylabels is None and hasattr(data, "index"):
        eff_ylabels = [str(v) for v in data.index]
    eff_annot = bool(labels) if labels is not None else bool(annot)
    eff_cbar = (
        (colorbar is not None and colorbar is not False)
        if colorbar is not None
        else bool(cbar)
    )

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"heatmap() expects a 2D array, got {arr.ndim}D")
    nrows, ncols = arr.shape
    cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = _resolve_color_mapping(
        arr,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        levels=levels,
        discrete=discrete,
        robust=robust,
        symmetric=symmetric,
        vcenter=vcenter,
    )
    mappable = ax.imshow(
        arr,
        cmap=cm,
        vmin=eff_vmin,
        vmax=eff_vmax,
        norm=ax_norm,
        origin=origin,
        extent=[-0.5, ncols - 0.5, -0.5, nrows - 0.5],
        alpha=float(alpha),
    )
    mappable.levels = resolved_levels
    mappable.norm = eff_norm

    is_lower = str(origin).strip().lower() == "lower"
    fmt_kw: dict[str, Any] = {"xgrid": False, "ygrid": False}
    if aspect is not None:
        fmt_kw["aspect"] = aspect
    if eff_xlabels is not None:
        fmt_kw["xticks"] = list(range(ncols))
        fmt_kw["xticklabels"] = [str(v) for v in eff_xlabels]
    if eff_ylabels is not None:
        lbls = [str(v) for v in eff_ylabels]
        if not is_lower:
            lbls = list(reversed(lbls))
        fmt_kw["yticks"] = list(range(nrows))
        fmt_kw["yticklabels"] = lbls
    ax.format(**fmt_kw)

    if eff_annot:
        from .tickers import SimpleFormatter

        default_fmt = (
            SimpleFormatter(precision=2, zerotrim=True) if fmt is None else None
        )
        for r in range(nrows):
            py = float(r) if is_lower else float(nrows - 1 - r)
            for c in range(ncols):
                val = float(arr[r, c])
                if not np.isfinite(val):
                    continue
                t = float(
                    _eval_norm_array(
                        np.asarray([val]), mappable.vmin, mappable.vmax, eff_norm
                    )[0]
                )
                txt_col = contrasting_text_color(cm.sample(t))
                txt = default_fmt(val) if default_fmt is not None else format(val, fmt)
                ax.text(
                    float(c),
                    py,
                    txt,
                    color=txt_col,
                    fontsize=annot_fontsize,
                    ha="center",
                )

    if eff_cbar:
        cb_kw = _build_colorbar_kw(
            colorbar_kw,
            label=cbar_label,
            extend=extend,
            levels=resolved_levels,
            discrete=discrete,
            norm=ax_norm,
        )
        if isinstance(colorbar, str):
            cb_kw.setdefault("loc", colorbar)
        ax.colorbar(mappable, **cb_kw)
    return mappable


def _interpolate_vectors_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid_n: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_1d = np.linspace(float(np.min(x)), float(np.max(x)), grid_n)
    y_1d = np.linspace(float(np.min(y)), float(np.max(y)), grid_n)
    gx, gy = np.meshgrid(x_1d, y_1d)
    dx = gx[:, :, None] - x[None, None, :]
    dy = gy[:, :, None] - y[None, None, :]
    dist2 = dx * dx + dy * dy + 1e-12
    w = 1.0 / dist2
    w_sum = np.sum(w, axis=2)
    gu = np.sum(w * u[None, None, :], axis=2) / w_sum
    gv = np.sum(w * v[None, None, :], axis=2) / w_sum
    return gx, gy, gu, gv


def _bilinear_sample(
    xg: np.ndarray,
    yg: np.ndarray,
    field: np.ndarray,
    px: float,
    py: float,
) -> float:
    if px < xg[0] or px > xg[-1] or py < yg[0] or py > yg[-1]:
        return float("nan")
    ix = int(np.searchsorted(xg, px, side="right")) - 1
    iy = int(np.searchsorted(yg, py, side="right")) - 1
    ix = max(0, min(xg.size - 2, ix))
    iy = max(0, min(yg.size - 2, iy))
    dx = xg[ix + 1] - xg[ix]
    dy = yg[iy + 1] - yg[iy]
    tx = (px - xg[ix]) / dx if dx > 1e-15 else 0.0
    ty = (py - yg[iy]) / dy if dy > 1e-15 else 0.0
    v00 = field[iy, ix]
    v10 = field[iy, ix + 1]
    v01 = field[iy + 1, ix]
    v11 = field[iy + 1, ix + 1]
    if not (
        np.isfinite(v00) and np.isfinite(v10) and np.isfinite(v01) and np.isfinite(v11)
    ):
        return float("nan")
    return float(
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )


def _unpack_area_series(
    coord_len: int,
    vals: Any,
    label: Any,
) -> tuple[list[np.ndarray], list[str | None]]:
    if hasattr(vals, "columns") and hasattr(vals, "to_numpy"):
        cols = list(vals.columns)
        s_list = [
            np.asarray(vals[c].to_numpy(), dtype=np.float64).ravel() for c in cols
        ]
        if isinstance(label, Sequence) and not isinstance(label, (str, bytes)):
            s_labels: list[str | None] = [
                str(label[i]) if i < len(label) else None for i in range(len(s_list))
            ]
        else:
            s_labels = [str(c) for c in cols]
        return s_list, s_labels
    if hasattr(vals, "to_numpy") and not isinstance(vals, np.ndarray):
        s_list = [np.asarray(vals.to_numpy(), dtype=np.float64).ravel()]
        if label is not None:
            s_labels = [
                str(label)
                if not isinstance(label, Sequence) or isinstance(label, (str, bytes))
                else (str(label[0]) if label else None)
            ]
        elif getattr(vals, "name", None) is not None:
            s_labels = [str(vals.name)]
        else:
            s_labels = [None]
        return s_list, s_labels
    if isinstance(vals, Mapping):
        s_labels = [str(k) for k in vals.keys()]
        s_list = [np.asarray(v, dtype=np.float64).ravel() for v in vals.values()]
        return s_list, s_labels
    if isinstance(vals, np.ndarray) and vals.ndim == 2:
        if vals.shape[1] == coord_len and vals.shape[0] != coord_len:
            s_list = [
                np.asarray(vals[i], dtype=np.float64).ravel()
                for i in range(vals.shape[0])
            ]
        elif vals.shape[0] == coord_len and vals.shape[1] != coord_len:
            s_list = [
                np.asarray(vals[:, j], dtype=np.float64).ravel()
                for j in range(vals.shape[1])
            ]
        else:
            s_list = [
                np.asarray(vals[i], dtype=np.float64).ravel()
                for i in range(vals.shape[0])
            ]
    elif is_sequence_of_sequences(vals):
        s_list = [np.asarray(row, dtype=np.float64).ravel() for row in vals]
    else:
        s_list = [np.asarray(vals, dtype=np.float64).ravel()]

    if isinstance(label, Sequence) and not isinstance(label, (str, bytes)):
        lbls: list[str | None] = [
            str(label[i]) if i < len(label) else None for i in range(len(s_list))
        ]
    else:
        lbls = [label if i == 0 else None for i in range(len(s_list))]
    return s_list, lbls


def _is_multi_area_data(vals: Any) -> bool:
    if hasattr(vals, "columns") and hasattr(vals, "to_numpy"):
        return True
    if isinstance(vals, np.ndarray) and vals.ndim == 2:
        return True
    return isinstance(vals, Mapping) or is_sequence_of_sequences(vals)


def _apply_area_df_ticks(
    ax: Any, vals: Any, coord_len: int, *, horizontal: bool
) -> None:
    if not (hasattr(vals, "index") and hasattr(vals, "to_numpy")):
        return
    idx_vals = list(vals.index)
    if len(idx_vals) != coord_len or coord_len == 0:
        return
    if all(isinstance(v, str) for v in idx_vals) and hasattr(ax, "format"):
        pos = list(range(coord_len))
        lbls = [str(v) for v in idx_vals]
        if horizontal:
            ax.format(yticks=pos, yticklabels=lbls)
        else:
            ax.format(xticks=pos, xticklabels=lbls)


def _apply_area_guides(
    ax: Any,
    *,
    legend: Any = None,
    legend_kw: Mapping[str, Any] | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> None:
    if hasattr(ax, "_maybe_add_guides"):
        ax._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=dict(colorbar_kw) if colorbar_kw is not None else None,
            legend=legend,
            legend_kw=dict(legend_kw) if legend_kw is not None else None,
        )
        return
    if legend is not None and legend is not False:
        lkw = dict(legend_kw) if legend_kw is not None else {}
        if isinstance(legend, str) and "loc" not in lkw:
            lkw["loc"] = legend
        ax.legend(**lkw)


def area(
    ax: Any,
    x: Any,
    y: Any,
    y2: Any = 0.0,
    *,
    color: Any = None,
    colors: Any = None,
    alpha: float = 0.35,
    edgecolor: str | None = None,
    edgewidth: float | None = None,
    line: bool = True,
    linewidth: float | None = None,
    lw: float | None = None,
    label: Any = None,
    labels: Sequence[str] | None = None,
    hatch: str | None = None,
    stacked: bool = False,
    stack: bool | None = None,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    cycle: Any = None,
    cycle_kw: Mapping[str, Any] | None = None,
    zorder: int | None = None,
    legend: Any = None,
    legend_kw: Mapping[str, Any] | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Fill vertical area between ``(x, y)`` and baseline ``(x, y2)`` with optional stacking or sign splitting.

    Supports single 1D series, multi-series 2D arrays/DataFrames/dicts,
    cumulative stacking across series or successive calls, boolean ``where``
    masks, and two-color positive/negative crossover splitting.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the filled area.
    x : array-like
        1D array or sequence of x-coordinates of length ``N`` along the
        horizontal axis (broadcast with ``y`` and ``y2``).
    y : array-like, 2D array, mapping, or DataFrame
        Upper curve values. Accepts a 1D array of length ``N``, a 2D array of
        shape ``(n_series, N)`` or ``(N, n_series)``, a mapping of
        ``{label: values}``, or a DataFrame whose columns define series.
    y2 : float or array-like, default 0.0
        Baseline scalar or 1D array broadcastable to ``x`` forming the lower
        boundary of the filled region.
    color : str, tuple, or sequence, optional
        Single fill color or color sequence for single or multi-series input.
    colors : sequence of str or Cycle, optional
        Explicit per-series color palette taking precedence over ``color``.
    alpha : float, default 0.35
        Opacity of the filled polygon region(s) in ``[0, 1]``.
    edgecolor : str or None, optional
        Outline stroke color for polygon borders and the optional top line.
    edgewidth : float or None, optional
        Outline stroke width in points for polygon borders.
    line : bool, default True
        Whether to draw a crisp polyline along the upper boundary ``(x, y)``.
    linewidth : float or None, optional
        Width in points of the upper boundary polyline (defaults to ``lw`` or
        ``1.4``).
    lw : float or None, optional
        Alias for ``linewidth`` in points.
    label : str or sequence of str, optional
        Legend label for a single series or per-series labels for multi-series
        data.
    labels : sequence of str or None, optional
        Explicit per-series legend labels overriding ``label``.
    hatch : str or None, optional
        Hatching pattern string applied to the filled polygon(s) (e.g.
        ``'///'``, ``'xx'``).
    stacked : bool, default False
        If ``True``, stack multi-series layers cumulatively (or stack
        successive single-series calls sharing the same ``x`` grid).
    stack : bool or None, optional
        Alias overriding ``stacked`` when provided.
    where : array-like of bool or None, optional
        Boolean mask broadcastable to ``x`` selecting finite runs to fill.
    negpos : bool, default False
        If ``True``, split regions where ``y >= y2`` and ``y < y2`` at exact
        linear crossings and fill them with ``poscolor`` and ``negcolor``.
    negcolor : str or None, optional
        Fill color used where ``y < y2`` when ``negpos=True`` (defaults to
        ``'#1f77b4'``).
    poscolor : str or None, optional
        Fill color used where ``y >= y2`` when ``negpos=True`` (defaults to
        ``'#d62728'``).
    cycle : str, sequence, or Cycle, optional
        Color cycle specification used when ``colors`` is not provided.
    cycle_kw : mapping of str to Any, optional
        Reserved keyword options for cycle customization.
    zorder : int or None, optional
        Drawing order determining layering relative to other artists.
    legend : bool, str, or None, optional
        If truthy (or a location string like ``'ur'``), automatically add a
        legend to ``ax``.
    legend_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.legend()``.
    colorbar : bool, str, or None, optional
        Optional colorbar directive forwarded to the axes guide helper.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()`` when ``colorbar`` is
        requested.

    Returns
    -------
    Axes or list of LegendEntry
        Returns ``ax`` for single-series calls, or a list of
        :class:`~plotato.legends.LegendEntry` handles for multi-series inputs.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> year = np.linspace(1980.0, 2024.0, 120)
    >>> anomaly = 0.35 * np.sin(0.35 * (year - 1980.0)) + 0.018 * (year - 2000.0)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.plot_types.area(
    ...     ax, year, anomaly, y2=0.0, negpos=True,
    ...     poscolor="#d9483b", negcolor="#2b6cb0", alpha=0.45,
    ... )
    >>> ax.format(xlabel="Year ($t$)", ylabel="Temp. anomaly ($\\Delta T$, K)")
    >>> fig.save("area_temp_anomaly.svg")
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    if x_arr.size == 0:
        return ax

    eff_lw = (
        float(linewidth)
        if linewidth is not None
        else (float(lw) if lw is not None else 1.4)
    )
    eff_stacked = bool(stack) if stack is not None else bool(stacked)
    eff_label = labels if labels is not None else label
    is_multi = _is_multi_area_data(y)
    _apply_area_df_ticks(ax, y, x_arr.size, horizontal=False)

    created_handles: list[Any] = []

    def _draw_single_area(
        xa: np.ndarray,
        ya: np.ndarray,
        y2a: Any,
        col: str | None,
        lbl: str | None,
    ) -> None:
        from .legends import LegendEntry

        if where is None and not negpos:
            ax.fill_between(
                xa,
                ya,
                y2a,
                color=col,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl,
                hatch=hatch,
                zorder=zorder,
            )
            if line:
                ax.plot(
                    xa,
                    ya,
                    color=edgecolor if edgecolor is not None else col,
                    linewidth=eff_lw,
                    zorder=zorder,
                )
            created_handles.append(
                LegendEntry(
                    label=lbl or "",
                    color=col or "#1f77b4",
                    kind="patch",
                    alpha=float(alpha),
                    edgecolor=edgecolor,
                    hatch=hatch,
                )
            )
            return

        xb, y1b, y2b = np.broadcast_arrays(xa, ya, np.asarray(y2a, dtype=np.float64))
        xf, y1f, y2f = xb.ravel(), y1b.ravel(), y2b.ravel()
        valid = np.isfinite(xf) & np.isfinite(y1f) & np.isfinite(y2f)
        if where is not None:
            valid = (
                valid & np.broadcast_to(np.asarray(where, dtype=bool), xb.shape).ravel()
            )

        labeled = False
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"

        def _emit(
            xr: np.ndarray, y1r: np.ndarray, y2r: np.ndarray, c_fill: str | None
        ) -> None:
            nonlocal labeled
            ax.fill_between(
                xr,
                y1r,
                y2r,
                color=c_fill,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl if not labeled else None,
                hatch=hatch,
                zorder=zorder,
            )
            if line:
                ax.plot(
                    xr,
                    y1r,
                    color=edgecolor if edgecolor is not None else c_fill,
                    linewidth=eff_lw,
                    zorder=zorder,
                )
            labeled = True

        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx < 2:
                continue
            if negpos:
                pos_segs, neg_segs = split_negpos_runs(
                    xf[s_idx:e_idx], y1f[s_idx:e_idx], y2f[s_idx:e_idx]
                )
                for xr, y1r, y2r in pos_segs:
                    _emit(xr, y1r, y2r, pos_c)
                for xr, y1r, y2r in neg_segs:
                    _emit(xr, y1r, y2r, neg_c)
            else:
                _emit(xf[s_idx:e_idx], y1f[s_idx:e_idx], y2f[s_idx:e_idx], col)

        created_handles.append(
            LegendEntry(
                label=lbl or "",
                color=col or pos_c,
                kind="patch",
                alpha=float(alpha),
                edgecolor=edgecolor,
                hatch=hatch,
            )
        )

    eff_colors = colors if colors is not None else (color if cycle is None else cycle)
    if eff_stacked:
        ys_list, s_labels = _unpack_area_series(x_arr.size, y, eff_label)
        palette = _pick_colors(len(ys_list), colors=eff_colors)
        if not is_multi and len(ys_list) == 1:
            prev = getattr(ax, "_plotato_area_stack", None)
            if (
                prev is not None
                and prev[0].shape == x_arr.shape
                and np.allclose(prev[0], x_arr, equal_nan=True)
            ):
                base = prev[1]
            else:
                base = np.broadcast_to(
                    np.asarray(y2, dtype=np.float64), x_arr.shape
                ).astype(np.float64, copy=True)
            top = base + ys_list[0]
            _draw_single_area(
                x_arr, top, base, color if isinstance(color, str) else None, s_labels[0]
            )
            ax._plotato_area_stack = (x_arr.copy(), top)
            _apply_area_guides(
                ax,
                legend=legend,
                legend_kw=legend_kw,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return ax

        cum = np.broadcast_to(np.asarray(y2, dtype=np.float64), x_arr.shape).astype(
            np.float64, copy=True
        )
        for idx, (layer, lbl) in enumerate(zip(ys_list, s_labels)):
            next_cum = cum + layer
            _draw_single_area(x_arr, next_cum, cum, palette[idx], lbl)
            cum = next_cum
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    if is_multi:
        ys_list, s_labels = _unpack_area_series(x_arr.size, y, eff_label)
        palette = _pick_colors(len(ys_list), colors=eff_colors)
        for idx, (layer, lbl) in enumerate(zip(ys_list, s_labels)):
            _draw_single_area(x_arr, layer, y2, palette[idx], lbl)
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    _draw_single_area(
        x_arr,
        np.asarray(y, dtype=np.float64).ravel(),
        y2,
        color if isinstance(color, str) or color is None else str(color),
        str(eff_label) if eff_label is not None else None,
    )
    _apply_area_guides(
        ax,
        legend=legend,
        legend_kw=legend_kw,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
    )
    return ax


def areax(
    ax: Any,
    y: Any,
    x: Any,
    x2: Any = 0.0,
    *,
    color: Any = None,
    colors: Any = None,
    alpha: float = 0.35,
    edgecolor: str | None = None,
    edgewidth: float | None = None,
    line: bool = True,
    linewidth: float | None = None,
    lw: float | None = None,
    label: Any = None,
    labels: Sequence[str] | None = None,
    hatch: str | None = None,
    stacked: bool = False,
    stack: bool | None = None,
    where: Any = None,
    negpos: bool = False,
    negcolor: str | None = None,
    poscolor: str | None = None,
    cycle: Any = None,
    cycle_kw: Mapping[str, Any] | None = None,
    zorder: int | None = None,
    legend: Any = None,
    legend_kw: Mapping[str, Any] | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Fill horizontal area between ``(x, y)`` and baseline ``(x2, y)`` along the y-axis.

    Horizontal counterpart to :func:`area`, filling between x-values and a
    reference baseline ``x2`` as a function of ``y`` with support for
    multi-series inputs, cumulative stacking, ``where`` masks, and ``negpos``
    crossover splitting.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the horizontal filled area.
    y : array-like
        1D array or sequence of y-coordinates of length ``N`` along the
        vertical axis (broadcast with ``x`` and ``x2``).
    x : array-like, 2D array, mapping, or DataFrame
        Primary horizontal curve values. Accepts a 1D array of length ``N``, a
        2D array of shape ``(n_series, N)`` or ``(N, n_series)``, a mapping of
        ``{label: values}``, or a DataFrame.
    x2 : float or array-like, default 0.0
        Horizontal reference baseline scalar or 1D array broadcastable to ``y``.
    color : str, tuple, or sequence, optional
        Single fill color or color sequence for single or multi-series input.
    colors : sequence of str or Cycle, optional
        Explicit per-series color palette taking precedence over ``color``.
    alpha : float, default 0.35
        Opacity of the filled polygon region(s) in ``[0, 1]``.
    edgecolor : str or None, optional
        Outline stroke color for polygon borders and the optional edge line.
    edgewidth : float or None, optional
        Outline stroke width in points for polygon borders.
    line : bool, default True
        Whether to draw a polyline along ``(x, y)``.
    linewidth : float or None, optional
        Stroke width in points for the boundary polyline (defaults to ``lw``
        or ``1.4``).
    lw : float or None, optional
        Alias for ``linewidth`` in points.
    label : str or sequence of str, optional
        Legend label for a single series or per-series labels for multi-series
        data.
    labels : sequence of str or None, optional
        Explicit per-series legend labels overriding ``label``.
    hatch : str or None, optional
        Hatching pattern string applied to the filled polygon(s).
    stacked : bool, default False
        If ``True``, stack multi-series layers horizontally (or stack
        successive single-series calls sharing the same ``y`` grid).
    stack : bool or None, optional
        Alias overriding ``stacked`` when provided.
    where : array-like of bool or None, optional
        Boolean mask broadcastable to ``y`` selecting finite runs to fill.
    negpos : bool, default False
        If ``True``, split regions where ``x >= x2`` and ``x < x2`` at exact
        crossings and color them with ``poscolor`` and ``negcolor``.
    negcolor : str or None, optional
        Fill color used where ``x < x2`` when ``negpos=True`` (defaults to
        ``'#1f77b4'``).
    poscolor : str or None, optional
        Fill color used where ``x >= x2`` when ``negpos=True`` (defaults to
        ``'#d62728'``).
    cycle : str, sequence, or Cycle, optional
        Color cycle specification used when ``colors`` is not provided.
    cycle_kw : mapping of str to Any, optional
        Reserved keyword options for cycle customization.
    zorder : int or None, optional
        Drawing order controlling artist layering.
    legend : bool, str, or None, optional
        If truthy (or a location string like ``'lr'``), add a legend to ``ax``.
    legend_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.legend()``.
    colorbar : bool, str, or None, optional
        Optional colorbar directive forwarded to the axes guide helper.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Axes or list of LegendEntry
        Returns ``ax`` for single-series calls, or a list of
        :class:`~plotato.legends.LegendEntry` handles for multi-series inputs.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> altitude_km = np.linspace(0.0, 25.0, 100)
    >>> zonal_wind = 32.0 * np.exp(-0.5 * ((altitude_km - 11.5) / 3.2) ** 2) - 6.0
    >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.8)
    >>> plt.plot_types.areax(
    ...     ax, altitude_km, zonal_wind, x2=0.0, negpos=True,
    ...     poscolor="#e07a5f", negcolor="#3d5a80", alpha=0.45,
    ... )
    >>> ax.format(xlabel="Zonal wind ($u$, m/s)", ylabel="Altitude ($z$, km)")
    >>> fig.save("areax_jet_profile.svg")
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if y_arr.size == 0:
        return ax

    eff_lw = (
        float(linewidth)
        if linewidth is not None
        else (float(lw) if lw is not None else 1.4)
    )
    eff_stacked = bool(stack) if stack is not None else bool(stacked)
    eff_label = labels if labels is not None else label
    is_multi = _is_multi_area_data(x)
    _apply_area_df_ticks(ax, x, y_arr.size, horizontal=True)

    created_handles: list[Any] = []

    def _draw_single_areax(
        ya: np.ndarray,
        xa: np.ndarray,
        x2a: Any,
        col: str | None,
        lbl: str | None,
    ) -> None:
        from .legends import LegendEntry

        fill_col = col if col is not None else Cycle(rc["cycle"]).color_at(0)
        xb, x2b, yb = np.broadcast_arrays(xa, np.asarray(x2a, dtype=np.float64), ya)
        xf, x2f, yf = xb.ravel(), x2b.ravel(), yb.ravel()
        valid = np.isfinite(yf) & np.isfinite(xf) & np.isfinite(x2f)
        if where is not None:
            valid = (
                valid & np.broadcast_to(np.asarray(where, dtype=bool), yb.shape).ravel()
            )

        labeled = False
        pos_c = str(poscolor) if poscolor is not None else "#d62728"
        neg_c = str(negcolor) if negcolor is not None else "#1f77b4"

        def _emit(
            yr: np.ndarray, x1r: np.ndarray, x2r: np.ndarray, c_fill: str
        ) -> None:
            nonlocal labeled
            poly = np.vstack(
                [
                    np.column_stack([x1r, yr]),
                    np.column_stack([x2r[::-1], yr[::-1]]),
                ]
            )
            ax.add_polygon(
                poly,
                facecolor=c_fill,
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                alpha=float(alpha),
                hatch=hatch,
            )
            if line:
                ax.plot(
                    x1r,
                    yr,
                    color=edgecolor if edgecolor is not None else c_fill,
                    linewidth=eff_lw,
                    label=lbl if not labeled else None,
                    zorder=zorder,
                )
                labeled = True
            elif lbl is not None and not labeled:
                ax.plot(
                    x1r[:1],
                    yr[:1],
                    color=c_fill,
                    linewidth=0.0,
                    alpha=0.0,
                    label=lbl,
                    zorder=zorder,
                )
                labeled = True

        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx < 2:
                continue
            if negpos:
                pos_segs, neg_segs = split_negpos_runs(
                    yf[s_idx:e_idx], xf[s_idx:e_idx], x2f[s_idx:e_idx]
                )
                for yr, x1r, x2r in pos_segs:
                    _emit(yr, x1r, x2r, pos_c)
                for yr, x1r, x2r in neg_segs:
                    _emit(yr, x1r, x2r, neg_c)
            else:
                _emit(yf[s_idx:e_idx], xf[s_idx:e_idx], x2f[s_idx:e_idx], fill_col)

        created_handles.append(
            LegendEntry(
                label=lbl or "",
                color=fill_col,
                kind="patch",
                alpha=float(alpha),
                edgecolor=edgecolor,
                hatch=hatch,
            )
        )

    eff_colors = colors if colors is not None else (color if cycle is None else cycle)
    if eff_stacked:
        xs_list, s_labels = _unpack_area_series(y_arr.size, x, eff_label)
        palette = _pick_colors(len(xs_list), colors=eff_colors)
        if not is_multi and len(xs_list) == 1:
            prev = getattr(ax, "_plotato_areax_stack", None)
            if (
                prev is not None
                and prev[0].shape == y_arr.shape
                and np.allclose(prev[0], y_arr, equal_nan=True)
            ):
                base = prev[1]
            else:
                base = np.broadcast_to(
                    np.asarray(x2, dtype=np.float64), y_arr.shape
                ).astype(np.float64, copy=True)
            top = base + xs_list[0]
            _draw_single_areax(
                y_arr, top, base, color if isinstance(color, str) else None, s_labels[0]
            )
            ax._plotato_areax_stack = (y_arr.copy(), top)
            _apply_area_guides(
                ax,
                legend=legend,
                legend_kw=legend_kw,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return ax

        cum = np.broadcast_to(np.asarray(x2, dtype=np.float64), y_arr.shape).astype(
            np.float64, copy=True
        )
        for idx, (layer, lbl) in enumerate(zip(xs_list, s_labels)):
            next_cum = cum + layer
            _draw_single_areax(y_arr, next_cum, cum, palette[idx], lbl)
            cum = next_cum
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    if is_multi:
        xs_list, s_labels = _unpack_area_series(y_arr.size, x, eff_label)
        palette = _pick_colors(len(xs_list), colors=eff_colors)
        for idx, (layer, lbl) in enumerate(zip(xs_list, s_labels)):
            _draw_single_areax(y_arr, layer, x2, palette[idx], lbl)
        _apply_area_guides(
            ax,
            legend=legend,
            legend_kw=legend_kw,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return created_handles

    _draw_single_areax(
        y_arr,
        np.asarray(x, dtype=np.float64).ravel(),
        x2,
        color if isinstance(color, str) or color is None else str(color),
        str(eff_label) if eff_label is not None else None,
    )
    _apply_area_guides(
        ax,
        legend=legend,
        legend_kw=legend_kw,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
    )
    return ax


def hist2d(
    ax: Any,
    x: Any,
    y: Any,
    bins: int | tuple[int, int] | Sequence[Any] = 25,
    *,
    range: Any = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    density: bool = False,
    cbar: bool = False,
    colorbar: bool | str | None = None,
    alpha: float = 1.0,
    norm: Any = None,
    levels: Any = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Plot a 2D bivariate histogram using ``numpy.histogram2d`` and ``pcolormesh``.

    Bins finite ``(x, y)`` observations into a 2D rectangular grid and renders
    the resulting counts (or probability density) as a color-mapped quad mesh.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the 2D histogram.
    x : array-like
        1D array of x-coordinates (flattened internally; non-finite pairs are
        dropped).
    y : array-like
        1D array of y-coordinates matching the length of ``x``.
    bins : int, tuple of (int, int), or sequence of array-like, default 25
        Bin specification forwarded to ``numpy.histogram2d``: a single integer
        for both axes, ``(nx, ny)``, or explicit ``[xedges, yedges]`` arrays.
    range : sequence of (float, float) or None, optional
        Explicit ``[[xmin, xmax], [ymin, ymax]]`` histogram bounds forwarded
        to ``numpy.histogram2d``. Defaults to data min/max.
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance.
    vmin : float or None, optional
        Lower bound of the color scale.
    vmax : float or None, optional
        Upper bound of the color scale.
    density : bool, default False
        If ``True``, normalize bin values so the 2D integral equals ``1.0``
        instead of raw counts.
    cbar : bool, default False
        If ``True``, attach a colorbar for the binned density/counts.
    colorbar : bool, str, or None, optional
        Overrides ``cbar`` when provided; accepts ``True`` or a colorbar
        location string such as ``'r'`` or ``'b'``.
    alpha : float, default 1.0
        Opacity of the histogram mesh in ``[0, 1]``.
    norm : Normalize, str, or None, optional
        Color normalizer instance or name (e.g. ``LogNorm()`` or ``'log'``)
        for wide dynamic-range counts.
    levels : int or sequence of float, optional
        Discrete color level count or explicit monotonic bin edges.
    discrete : bool or None, optional
        Whether to discretize colormap lookup into distinct bands.
    robust : bool, float, or sequence of float, default False
        Compute ``vmin``/``vmax`` from robust percentiles instead of raw
        min/max.
    symmetric : bool, default False
        Center the color scale symmetrically around ``0`` or ``vcenter``.
    vcenter : float or None, optional
        Diverging center value for two-slope normalization.
    colorbar_kw : mapping of str to Any, optional
        Extra keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Mappable
        Color-mapping handle for the rendered 2D histogram mesh.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(19)
    >>> x = rng.normal(0.0, 1.0, size=2500)
    >>> y = 0.65 * x + rng.normal(0.0, 0.75, size=2500)
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.2)
    >>> plt.plot_types.hist2d(
    ...     ax, x, y, bins=(30, 30), cmap="magma", colorbar="r",
    ...     colorbar_kw={"label": "Bin count ($N$)"},
    ... )
    >>> ax.format(xlabel="PC 1 ($z_1$)", ylabel="PC 2 ($z_2$)", title="Bivariate Density")
    >>> fig.save("hist2d_bivariate.svg")
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    counts, xedges, yedges = np.histogram2d(
        x_arr[mask], y_arr[mask], bins=bins, range=range, density=bool(density)
    )
    cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = _resolve_color_mapping(
        counts,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        levels=levels,
        discrete=discrete,
        robust=robust,
        symmetric=symmetric,
        vcenter=vcenter,
    )
    mappable = ax.pcolormesh(
        xedges,
        yedges,
        counts.T,
        cmap=cm,
        vmin=eff_vmin,
        vmax=eff_vmax,
        norm=ax_norm,
        alpha=float(alpha),
    )
    mappable.levels = resolved_levels
    mappable.norm = eff_norm
    eff_cbar = bool(colorbar) if colorbar is not None else bool(cbar)
    if eff_cbar:
        cb_kw = _build_colorbar_kw(
            colorbar_kw,
            levels=resolved_levels,
            discrete=discrete,
            norm=ax_norm,
        )
        if isinstance(colorbar, str) and "loc" not in cb_kw and "side" not in cb_kw:
            cb_kw["loc"] = colorbar
        ax.colorbar(mappable, **cb_kw)
    return mappable


def kde(
    ax: Any,
    data: Any,
    *,
    gridsize: int = 200,
    bandwidth: float | None = None,
    color: str | None = None,
    linewidth: float = 1.6,
    fill: bool = True,
    alpha: float = 0.25,
    label: str | None = None,
    horizontal: bool = False,
    rug: bool = False,
) -> Any:
    r"""Plot a 1D Gaussian kernel density estimate curve with optional fill and rug marks.

    Evaluates a pure-NumPy Gaussian KDE over a padded uniform grid spanning
    the finite data support using Silverman's rule of thumb when ``bandwidth``
    is omitted.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the density curve.
    data : array-like
        1D (or flattenable) numeric sample values. Non-finite entries are
        ignored; raises ``ValueError`` if no finite values remain.
    gridsize : int, default 200
        Number of evaluation points along the padded density grid.
    bandwidth : float or None, optional
        Gaussian kernel standard deviation in data units. Uses Silverman's
        bandwidth rule when ``None``.
    color : str or None, optional
        Line and fill color string. Defaults to the first color in the active
        ``rc["cycle"]``.
    linewidth : float, default 1.6
        Stroke width in points for the density curve outline.
    fill : bool, default True
        Whether to shade the area underneath the density curve to zero.
    alpha : float, default 0.25
        Opacity of the shaded area under the curve in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the density curve.
    horizontal : bool, default False
        If ``True``, plot density along the x-axis and data values along the
        y-axis.
    rug : bool, default False
        If ``True``, draw small sample markers near the zero baseline showing
        individual observation positions.

    Returns
    -------
    Axes
        The target axes containing the rendered KDE curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(23)
    >>> bimodal = np.concatenate([rng.normal(-1.4, 0.55, 180), rng.normal(1.6, 0.7, 220)])
    >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
    >>> plt.plot_types.kde(ax, bimodal, color="#0f766e", fill=True, rug=True, label="Mixture")
    >>> ax.format(xlabel="Log-intensity ($x$)", ylabel="Density ($p(x)$)")
    >>> ax.legend(loc="ur")
    >>> fig.save("kde_bimodal.svg")
    """
    vals = np.asarray(data, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("kde() requires at least one finite value")
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    pad = 0.15 * max(1e-6, vmax - vmin)
    grid = np.linspace(vmin - pad, vmax + pad, int(gridsize))
    dens = _gaussian_kde(vals, grid, bandwidth=bandwidth)
    col = color if color is not None else Cycle(rc["cycle"]).color_at(0)

    if horizontal:
        if fill:
            areax(ax, grid, dens, 0.0, color=col, alpha=alpha, line=False)
        ax.plot(dens, grid, color=col, linewidth=float(linewidth), label=label)
        if rug:
            rug_x = float(np.max(dens)) * 0.04 if dens.size > 0 else 0.01
            ax.scatter(
                np.full_like(vals, rug_x * 0.5), vals, s=6.0, color=col, alpha=0.6
            )
    else:
        if fill:
            area(ax, grid, dens, 0.0, color=col, alpha=alpha, line=False)
        ax.plot(grid, dens, color=col, linewidth=float(linewidth), label=label)
        if rug:
            rug_y = float(np.max(dens)) * 0.04 if dens.size > 0 else 0.01
            ax.scatter(
                vals, np.full_like(vals, rug_y * 0.5), s=6.0, color=col, alpha=0.6
            )
    return ax


def radar(
    ax: Any,
    values: Sequence[float] | np.ndarray | Mapping[str, Sequence[float]],
    labels: Sequence[str] | None = None,
    **kwargs: Any,
) -> Any:
    r"""Draw a multi-variable radar (spider) chart using Plotato's native engine.

    Convenience wrapper forwarding to :func:`plotato.extra_plots.radar` for
    plotting one or more multivariate profiles around shared radial spokes.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the radar chart.
    values : 1D array-like, 2D array-like, or mapping of str to sequence of float
        Profile values across at least 3 variables. Accepts a 1D vector of
        length ``M``, a 2D array of shape ``(n_series, M)``, or a mapping
        ``{series_name: values}``.
    labels : sequence of str or None, optional
        Spoke labels for each of the ``M`` variables around the perimeter.
    **kwargs : Any
        Additional keyword options forwarded to
        :func:`plotato.extra_plots.radar`, including ``colors``, ``fill``,
        ``fill_alpha``, ``vmax``, ``r_lim``, ``n_rings``, ``circular``,
        ``start_angle_deg``, ``fontsize``, and ``legend``.

    Returns
    -------
    Axes
        The target axes containing the rendered radar chart.

    Examples
    --------
    >>> import plotato as plt
    >>> metrics = ["Accuracy", "Precision", "Recall", "Calibration", "Throughput"]
    >>> profiles = {
    ...     "Model A": [0.91, 0.88, 0.86, 0.82, 0.74],
    ...     "Model B": [0.85, 0.84, 0.90, 0.89, 0.92],
    ... }
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
    >>> plt.plot_types.radar(ax, profiles, labels=metrics, vmax=1.0, legend="ur")
    >>> ax.format(title="Classifier Benchmark Profile")
    >>> fig.save("radar_classifier_profile.svg")
    """
    from . import extra_plots as _extra_plots

    return _extra_plots.radar(ax, values, labels=labels, **kwargs)


def _taylor_xy(correlation: Any, stddev: Any) -> tuple[np.ndarray, np.ndarray]:
    corr = np.clip(np.asarray(correlation, dtype=np.float64), -1.0, 1.0)
    std = np.asarray(stddev, dtype=np.float64)
    x = std * corr
    y = std * np.sqrt(np.maximum(0.0, 1.0 - corr * corr))
    return x, y


def plot_corr(
    ax: Any,
    correlation: Any,
    stddev: Any,
    *,
    color: str | None = None,
    linestyle: str | None = None,
    linewidth: float | None = None,
    marker: str | None = "o",
    markersize: float | None = 5.0,
    label: str | None = None,
    alpha: float = 1.0,
    **kwargs: Any,
) -> Any:
    r"""Plot ``(correlation, stddev)`` curves or markers on a Taylor diagram axes.

    Converts Pearson correlation ``r in [-1, 1]`` and standard deviation
    ``sigma >= 0`` into Taylor Cartesian coordinates
    ``(sigma * r, sigma * sqrt(1 - r^2))`` and delegates rendering to
    ``ax.plot()``.

    Parameters
    ----------
    ax : Axes
        Target Taylor-diagram axes (typically created with ``proj="taylor"``).
    correlation : float or array-like
        Pearson correlation coefficient(s) clipped to ``[-1, 1]``. Accepts a
        scalar or 1D sequence matching ``stddev``.
    stddev : float or array-like
        Standard deviation value(s) defining radial distance from the origin.
        Accepts a scalar or 1D sequence matching ``correlation``.
    color : str or None, optional
        Stroke and marker color string.
    linestyle : str or None, optional
        Line style connecting successive points (e.g. ``'-'``, ``'--'``,
        ``'none'``).
    linewidth : float or None, optional
        Connecting line width in points.
    marker : str or None, default 'o'
        Marker glyph placed at each ``(correlation, stddev)`` coordinate.
    markersize : float or None, default 5.0
        Marker diameter in points.
    label : str or None, optional
        Legend label for the plotted series.
    alpha : float, default 1.0
        Opacity in ``[0, 1]``.
    **kwargs : Any
        Additional keyword arguments forwarded directly to ``ax.plot()`` (such
        as ``edgecolor``, ``edgewidth``, or ``zorder``).

    Returns
    -------
    Axes
        The handle returned by ``ax.plot()``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> corr = np.array([0.78, 0.86, 0.91, 0.95])
    >>> std = np.array([1.28, 1.14, 1.05, 0.98])
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> plt.plot_types.plot_corr(
    ...     ax, corr, std, color="#1d4ed8", linestyle="--", marker="o", label="Ensemble"
    ... )
    >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
    >>> ax.legend(loc="ur")
    >>> fig.save("plot_corr_taylor.svg")
    """
    x, y = _taylor_xy(correlation, stddev)
    return ax.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize,
        label=label,
        alpha=float(alpha),
        **kwargs,
    )


def scatter_corr(
    ax: Any,
    correlation: Any,
    stddev: Any,
    *,
    s: Any = None,
    c: Any = None,
    color: str | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    marker: str | None = "o",
    label: str | None = None,
    alpha: float = 1.0,
    **kwargs: Any,
) -> Any:
    r"""Scatter ``(correlation, stddev)`` points on a Taylor diagram axes.

    Maps Pearson correlation ``r in [-1, 1]`` and standard deviation
    ``sigma >= 0`` to Taylor Cartesian coordinates
    ``(sigma * r, sigma * sqrt(1 - r^2))`` and delegates rendering to
    ``ax.scatter()``.

    Parameters
    ----------
    ax : Axes
        Target Taylor-diagram axes (typically created with ``proj="taylor"``).
    correlation : float or array-like
        Pearson correlation coefficient(s) clipped to ``[-1, 1]``. Accepts a
        scalar or 1D sequence matching ``stddev``.
    stddev : float or array-like
        Standard deviation value(s) defining radial distance from the origin.
        Accepts a scalar or 1D sequence matching ``correlation``.
    s : float or array-like or None, optional
        Marker area(s) in points squared. Accepts a scalar or 1D array matching
        the number of plotted models.
    c : str, sequence of str, or array-like of float, optional
        Per-point colors or numeric values mapped through ``cmap`` and
        ``vmin``/``vmax``.
    color : str or None, optional
        Uniform marker color when ``c`` is not color-mapped.
    cmap : str or Colormap or None, optional
        Colormap used to map numeric ``c`` values.
    vmin : float or None, optional
        Lower normalization limit for numeric ``c``.
    vmax : float or None, optional
        Upper normalization limit for numeric ``c``.
    marker : str or None, default 'o'
        Marker symbol drawn at each point.
    label : str or None, optional
        Legend label for the scatter collection.
    alpha : float, default 1.0
        Marker opacity in ``[0, 1]``.
    **kwargs : Any
        Additional keyword arguments forwarded directly to ``ax.scatter()``
        (such as ``edgecolor``, ``edgewidth``, or ``colorbar``).

    Returns
    -------
    Axes or Mappable
        The handle returned by ``ax.scatter()`` (a :class:`~plotato.axes.Mappable`
        when color-mapped via ``c``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> corr = np.array([0.74, 0.82, 0.88, 0.93, 0.96])
    >>> std = np.array([1.35, 1.22, 1.08, 0.97, 1.02])
    >>> bias = np.array([-0.4, -0.15, 0.05, 0.12, 0.28])
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> plt.plot_types.scatter_corr(
    ...     ax, corr, std, s=55.0, c=bias, cmap="coolwarm", vmin=-0.5, vmax=0.5,
    ... )
    >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
    >>> fig.save("scatter_corr_taylor.svg")
    """
    x, y = _taylor_xy(correlation, stddev)
    return ax.scatter(
        x,
        y,
        s=s,
        c=c,
        color=color,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        marker=marker,
        label=label,
        alpha=float(alpha),
        **kwargs,
    )


__all__ = [
    "raincloud",
    "parametric",
    "heatmap",
    "area",
    "areax",
    "hist2d",
    "kde",
    "radar",
    "plot_corr",
    "scatter_corr",
]


_EXTRA_PLOT_EXPORTS = frozenset({"sankey", "treemap", "ribbon", "curved_quiver"})


def __getattr__(name: str) -> Any:
    if name in _EXTRA_PLOT_EXPORTS:
        from . import extra_plots as _extra_plots

        return getattr(_extra_plots, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
