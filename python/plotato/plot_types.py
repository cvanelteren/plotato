"""UltraPlot specialized scientific plot types built on Plotato's native Rust primitives."""

from __future__ import annotations

from collections import deque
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
    """Draw UltraPlot's signature raincloud plot: translucent half-KDE + slim boxplot with median & caps + jittered rain."""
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


_SANKEY_STYLE_PALETTES: dict[str, list[str]] = {
    "budget": [
        "#1f4e79",
        "#2e7d32",
        "#d97706",
        "#b91c1c",
        "#0f766e",
        "#475569",
        "#7c3aed",
        "#0284c7",
    ],
    "pastel": [
        "#8ecae6",
        "#a8dadc",
        "#f4a261",
        "#e9c46a",
        "#cdb4db",
        "#b5e48c",
        "#ffafcc",
        "#bde0fe",
    ],
    "mono": ["#1e293b", "#334155", "#475569", "#64748b", "#94a3b8", "#cbd5e1"],
}


def sankey(
    ax: Any,
    flows: Sequence[tuple[Any, Any, float]] | Mapping[tuple[Any, Any], float],
    node_labels: Sequence[str] | Mapping[Any, str] | None = None,
    colors: Any = None,
    pad: float = 0.04,
    alpha: float = 0.65,
    node_width: float = 0.035,
    fontsize: float = 8.0,
    show_values: bool = False,
    smooth_steps: int = 32,
    *,
    style: str | None = None,
    flow_labels: bool | str = False,
    node_label_outside: bool = False,
    node_order: Sequence[Any] | Mapping[int, Sequence[Any]] | None = None,
) -> Any:
    """Draw a Sankey diagram with cubic-Bezier flow ribbons and labeled node bars."""
    if isinstance(flows, Mapping):
        edges = [(k[0], k[1], float(v)) for k, v in flows.items() if float(v) > 0.0]
    else:
        edges = [(src, dst, float(val)) for src, dst, val in flows if float(val) > 0.0]
    if not edges:
        raise ValueError(
            "sankey() requires at least one positive flow (source, target, value)"
        )

    nodes: list[Any] = []
    node_set: set[Any] = set()
    for src, dst, _ in edges:
        if src not in node_set:
            nodes.append(src)
            node_set.add(src)
        if dst not in node_set:
            nodes.append(dst)
            node_set.add(dst)

    in_sum = {n: 0.0 for n in nodes}
    out_sum = {n: 0.0 for n in nodes}
    adj: dict[Any, list[Any]] = {n: [] for n in nodes}
    indeg: dict[Any, int] = {n: 0 for n in nodes}
    for src, dst, val in edges:
        out_sum[src] += val
        in_sum[dst] += val
        adj[src].append(dst)
        indeg[dst] += 1

    # Longest-path topological layering (falls back safely if cycles exist).
    layer: dict[Any, int] = {n: 0 for n in nodes}
    queue = deque([n for n in nodes if indeg[n] == 0])
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for v in adj[u]:
            if layer[v] < layer[u] + 1:
                layer[v] = layer[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if visited < len(nodes):
        for idx, n in enumerate(nodes):
            if n not in layer or (in_sum[n] > 0 and layer[n] == 0):
                layer[n] = min(idx, 1)

    max_layer = max(layer.values())
    layers: list[list[Any]] = [[] for _ in range(max_layer + 1)]
    for n in nodes:
        layers[layer[n]].append(n)

    if node_order is not None:
        if isinstance(node_order, Mapping):
            for l_idx, grp in enumerate(layers):
                ord_seq = node_order.get(l_idx)
                if ord_seq is not None:
                    rank = {k: i for i, k in enumerate(ord_seq)}
                    grp.sort(
                        key=lambda n: (0, rank[n]) if n in rank else (1, nodes.index(n))
                    )
        else:
            rank = {k: i for i, k in enumerate(node_order)}
            for grp in layers:
                grp.sort(
                    key=lambda n: (0, rank[n]) if n in rank else (1, nodes.index(n))
                )

    node_val = {n: max(in_sum[n], out_sum[n]) for n in nodes}
    tallest = max(sum(node_val[n] for n in grp) for grp in layers)
    max_nodes = max(len(grp) for grp in layers)
    usable_h = max(0.2, 1.0 - float(pad) * max(0, max_nodes - 1))
    scale = usable_h / tallest if tallest > 0.0 else 1.0

    nw = float(node_width)
    x_positions = (
        np.linspace(0.08, 0.92 - nw, max_layer + 1)
        if max_layer > 0
        else np.array([0.48], dtype=np.float64)
    )

    node_rect: dict[Any, tuple[float, float, float]] = {}  # (x, y_bottom, height)
    for l_idx, grp in enumerate(layers):
        grp_heights = [node_val[n] * scale for n in grp]
        total_h = sum(grp_heights) + float(pad) * max(0, len(grp) - 1)
        y_top = 0.5 + 0.5 * total_h
        x0 = float(x_positions[l_idx])
        for n, h in zip(grp, grp_heights):
            y0 = y_top - h
            node_rect[n] = (x0, y0, h)
            y_top = y0 - float(pad)

    eff_colors = colors
    if eff_colors is None and style is not None:
        s_key = str(style).strip().lower()
        if s_key not in _SANKEY_STYLE_PALETTES:
            raise ValueError(
                f"Unknown sankey style {style!r}; expected one of {sorted(_SANKEY_STYLE_PALETTES)}"
            )
        eff_colors = _SANKEY_STYLE_PALETTES[s_key]
    palette = _pick_colors(len(nodes), colors=eff_colors)
    node_color = {n: palette[i] for i, n in enumerate(nodes)}

    out_cursor = {n: node_rect[n][1] + node_rect[n][2] for n in nodes}
    in_cursor = {n: node_rect[n][1] + node_rect[n][2] for n in nodes}
    t = np.linspace(0.0, 1.0, int(smooth_steps))

    # Order outgoing/incoming flows by target/source vertical order to minimize crossings.
    node_y_center = {n: node_rect[n][1] + 0.5 * node_rect[n][2] for n in nodes}
    ordered_edges = sorted(
        edges,
        key=lambda e: (layer[e[0]], -node_y_center[e[0]], -node_y_center[e[1]]),
    )

    for src, dst, val in ordered_edges:
        h = val * scale
        sx0, _, _ = node_rect[src]
        dx0, _, _ = node_rect[dst]
        x_start = sx0 + nw
        x_end = dx0
        y_s_top = out_cursor[src]
        y_s_bot = y_s_top - h
        out_cursor[src] = y_s_bot

        y_d_top = in_cursor[dst]
        y_d_bot = y_d_top - h
        in_cursor[dst] = y_d_bot

        cx = 0.5 * (x_end - x_start)
        xs = _cubic_bezier(x_start, x_start + cx, x_end - cx, x_end, t)
        y_top_c = _cubic_bezier(y_s_top, y_s_top, y_d_top, y_d_top, t)
        y_bot_c = _cubic_bezier(y_s_bot, y_s_bot, y_d_bot, y_d_bot, t)
        poly = np.vstack(
            [
                np.column_stack([xs, y_top_c]),
                np.column_stack([xs[::-1], y_bot_c[::-1]]),
            ]
        )
        ax.add_polygon(
            poly,
            facecolor=node_color[src],
            edgecolor="none",
            edgewidth=0.0,
            alpha=float(alpha),
        )
        if flow_labels:
            fmt_str = flow_labels if isinstance(flow_labels, str) else "{:.1f}"
            fl_txt = (
                fmt_str.format(val)
                if "{" in fmt_str
                else (fmt_str % val if "%" in fmt_str else format(val, fmt_str))
            )
            xm = 0.5 * (x_start + x_end)
            ym = 0.25 * (y_s_top + y_s_bot + y_d_top + y_d_bot)
            ax.text(
                xm,
                ym,
                fl_txt,
                fontsize=max(5.5, float(fontsize) * 0.85),
                ha="center",
                color="#1E2025",
                border=True,
                bordercolor="#FFFFFF",
                borderwidth=2.0,
            )

    def _label_for(n: Any) -> str:
        if isinstance(node_labels, Mapping):
            base = str(node_labels.get(n, n))
        elif isinstance(node_labels, Sequence) and isinstance(n, (int, np.integer)):
            idx = int(n)
            base = str(node_labels[idx]) if 0 <= idx < len(node_labels) else str(n)
        else:
            base = str(n)
        if show_values:
            return f"{base} ({node_val[n]:.1f})"
        return base

    for n in nodes:
        x0, y0, h = node_rect[n]
        ax.add_rect(
            x0,
            y0,
            nw,
            h,
            facecolor=node_color[n],
            edgecolor="#22252A",
            edgewidth=0.6,
            alpha=0.95,
        )
        lbl = _label_for(n)
        ym = y0 + 0.5 * h
        if node_label_outside:
            if layer[n] == 0:
                ax.text(
                    x0 - 0.012, ym, lbl, fontsize=fontsize, ha="right", color="#22252A"
                )
            elif layer[n] == max_layer:
                ax.text(
                    x0 + nw + 0.012,
                    ym,
                    lbl,
                    fontsize=fontsize,
                    ha="left",
                    color="#22252A",
                )
            else:
                ax.text(
                    x0 + 0.5 * nw,
                    y0 + h + 0.012,
                    lbl,
                    fontsize=max(6.0, float(fontsize) * 0.9),
                    ha="center",
                    color="#22252A",
                )
        else:
            if layer[n] == max_layer:
                ax.text(
                    x0 - 0.012, ym, lbl, fontsize=fontsize, ha="right", color="#22252A"
                )
            else:
                ax.text(
                    x0 + nw + 0.012,
                    ym,
                    lbl,
                    fontsize=fontsize,
                    ha="left",
                    color="#22252A",
                )

    xlim = (-0.18, 1.18) if node_label_outside else (-0.02, 1.02)
    ax.format(
        xlim=xlim, ylim=(-0.02, 1.02), grid=False, spines=False, xticks=[], yticks=[]
    )
    return ax


def _worst_aspect_ratio(row_areas: list[float], short_side: float) -> float:
    if not row_areas or short_side <= 0.0:
        return float("inf")
    s = sum(row_areas)
    if s <= 0.0:
        return float("inf")
    s2 = s * s
    w2 = short_side * short_side
    max_a = max(row_areas)
    min_a = min(row_areas)
    if min_a <= 0.0:
        return float("inf")
    return max((w2 * max_a) / s2, s2 / (w2 * min_a))


def _squarify_rects(
    items: list[tuple[int, float]],
    x: float,
    y: float,
    w: float,
    h: float,
) -> list[tuple[int, float, float, float, float]]:
    """Bruls-Huizing-van Wijk squarified treemap layout."""
    if not items or w <= 0.0 or h <= 0.0:
        return []
    total = sum(v for _, v in items)
    if total <= 0.0:
        return []
    area_scale = (w * h) / total
    scaled = [(idx, v * area_scale) for idx, v in items]

    out: list[tuple[int, float, float, float, float]] = []
    rx, ry, rw, rh = x, y, w, h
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
    """Draw a flat or hierarchical nested squarified treemap layout."""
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

        from .colors import scale_luminance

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
            rects = _squarify_rects(pos_list, bx, by, bw, bh)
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
                    if group_labels and gw0 >= 0.08 and gh0 >= 0.12:
                        hdr_h = min(0.055, gh0 * 0.22)
                        ax.text(
                            gx0 + 0.5 * gw0,
                            gy0 + gh0 - 0.5 * hdr_h,
                            name,
                            color="#1E2025",
                            fontsize=max(6.5, eff_fs * 0.95),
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
                    if w0 >= 0.055 and h0 >= 0.055:
                        txt_parts = [name]
                        if show_values:
                            txt_parts.append(fmt.format(tot))
                        tc = (
                            explicit_tc
                            if explicit_tc is not None
                            else contrasting_text_color(col)
                        )
                        ax.text(
                            x0 + 0.5 * w0,
                            y0 + 0.5 * h0,
                            "\n".join(txt_parts),
                            color=tc,
                            fontsize=max(6.0, eff_fs * 0.9),
                            ha=eff_ha,
                            **t_kw,
                        )

        _render_subtree(values, 0.0, 0.0, 1.0, 1.0, None, 0)
        if cm_obj is not None:
            from .axes import Mappable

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
        from .axes import Mappable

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

    rects = _squarify_rects(pos_items, 0.0, 0.0, 1.0, 1.0)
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
        if (labels is not None or show_values) and w0 >= 0.07 and h0 >= 0.07:
            txt_parts = []
            if labels is not None and idx < len(labels):
                txt_parts.append(str(labels[idx]))
            if show_values:
                txt_parts.append(fmt.format(vals[idx]))
            txt = "\n".join(txt_parts)
            tc = explicit_tc if explicit_tc is not None else contrasting_text_color(col)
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
        return ribbon(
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
    id_col: str | None = None,
    period_col: str | None = None,
    topic_col: str | None = None,
    value_col: str | None = None,
    period_order: Sequence[Any] | None = None,
    topic_order: Sequence[Any] | None = None,
    group_map: Mapping[Any, Any] | None = None,
    group_colors: Mapping[Any, str] | None = None,
    flow_curvature: float = 0.45,
) -> Any:
    """Draw ranked smooth category ribbons or long-form entity-period-topic alluvial flows."""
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

    if isinstance(matrix_or_dict, Mapping):
        if labels is None:
            labels = [str(k) for k in matrix_or_dict.keys()]
        mat = np.asarray([list(v) for v in matrix_or_dict.values()], dtype=np.float64)
    else:
        mat = np.asarray(matrix_or_dict, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(
            f"ribbon() expects a 2D matrix or dict of sequences, got {mat.ndim}D"
        )
    n_cats, n_steps = mat.shape
    if n_cats == 0 or n_steps == 0:
        raise ValueError("ribbon() requires non-empty matrix")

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
    bar_pad = 0.08 * (xs[1] - xs[0]) if n_steps > 1 else 0.15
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
        if show_labels and labels is not None and c_idx < len(labels):
            ym_r = 0.5 * (y_top[c_idx, -1] + y_bot[c_idx, -1])
            ax.text(
                float(xs[-1]) + max(0.05, 0.25 * bar_pad),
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
    """Plot a color-graded polyline colored by scalar or categorical values `c` and return a `Mappable`."""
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
    """Draw an annotated 2D matrix heatmap with optional colorbar and WCAG-contrasting cell text."""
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


def curved_quiver(
    ax: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    density: float = 1.2,
    color: Any = None,
    cmap: str | Colormap | None = None,
    linewidth: Any = 1.1,
    arrow_size: float = 4.5,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    grains: int | tuple[int, int] | None = None,
    scale: float = 1.0,
    start_points: Any = None,
    arrow_at_end: bool = True,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    zorder: int | None = None,
) -> Any:
    """Draw curved vector arrows using local adaptive RK12 streamline-snippet integration."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.ndim == 1:
        x_arr, y_arr, u_arr, v_arr = _interpolate_vectors_to_grid(
            x_arr.ravel(), y_arr.ravel(), u_arr.ravel(), v_arr.ravel()
        )
    elif x_arr.ndim == 1 and y_arr.ndim == 1:
        x_arr, y_arr = np.meshgrid(x_arr, y_arr)

    if u_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(
            "curved_quiver() requires 2D vector arrays or 1D scatter vectors"
        )

    xg = np.asarray(x_arr[0, :], dtype=np.float64)
    yg = np.asarray(y_arr[:, 0], dtype=np.float64)
    if xg.size < 2 or yg.size < 2:
        return ax
    if xg[0] > xg[-1]:
        xg = xg[::-1]
        u_arr = u_arr[:, ::-1]
        v_arr = v_arr[:, ::-1]
    if yg[0] > yg[-1]:
        yg = yg[::-1]
        u_arr = u_arr[::-1, :]
        v_arr = v_arr[::-1, :]

    xmin, xmax = float(xg[0]), float(xg[-1])
    ymin, ymax = float(yg[0]), float(yg[-1])
    dx_dom = max(1e-12, xmax - xmin)
    dy_dom = max(1e-12, ymax - ymin)

    if grains is None:
        base_g = max(5, int(round(15.0 * np.sqrt(max(0.2, float(density)) / 1.2))))
        gx_n, gy_n = base_g, base_g
    elif isinstance(grains, tuple):
        gx_n, gy_n = max(2, int(grains[0])), max(2, int(grains[1]))
    else:
        gx_n = gy_n = max(2, int(grains))

    if start_points is not None:
        seeds = np.asarray(start_points, dtype=np.float64).reshape(-1, 2)
    else:
        pad_x = 0.5 * dx_dom / gx_n
        pad_y = 0.5 * dy_dom / gy_n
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
    tol = 1.5e-3 * cell_len
    h_min = 0.02 * cell_len
    h_max = 0.35 * cell_len

    def _dir(px: float, py: float) -> tuple[float, float, float]:
        uu = _bilinear_sample(xg, yg, u_arr, px, py)
        vv = _bilinear_sample(xg, yg, v_arr, px, py)
        if not (np.isfinite(uu) and np.isfinite(vv)):
            return (0.0, 0.0, 0.0)
        sp = float(np.hypot(uu, vv))
        if sp <= 1e-15:
            return (0.0, 0.0, 0.0)
        return (uu / sp, vv / sp, sp)

    color_is_array = (
        color is not None and not isinstance(color, str) and np.asarray(color).ndim >= 2
    )
    color_field = np.asarray(color, dtype=np.float64) if color_is_array else None
    lw_is_array = (
        linewidth is not None
        and not isinstance(linewidth, (int, float, np.number))
        and np.asarray(linewidth).ndim >= 2
    )
    lw_field = np.asarray(linewidth, dtype=np.float64) if lw_is_array else None
    scalar_lw = 1.1 if lw_is_array else float(linewidth)

    trajectories: list[np.ndarray] = []
    traj_cvals: list[float] = []
    traj_lws: list[float] = []

    for x0, y0 in seeds:
        d0x, d0y, sp0 = _dir(float(x0), float(y0))
        if sp0 <= 1e-12 * v_ref:
            continue
        target_len = float(scale) * cell_len * 1.15 * (sp0 / v_ref)
        if target_len <= h_min * 0.5:
            continue

        pts: list[tuple[float, float]] = [(float(x0), float(y0))]
        px, py = float(x0), float(y0)
        s_acc = 0.0
        h = min(h_max, 0.25 * target_len)

        for _ in range(36):
            if s_acc >= target_len - 1e-12:
                break
            step_h = min(h, target_len - s_acc)
            k1x, k1y, sp1 = _dir(px, py)
            if sp1 <= 1e-12 * v_ref:
                break
            mx, my = px + step_h * k1x, py + step_h * k1y
            k2x, k2y, sp2 = _dir(mx, my)
            if sp2 <= 1e-12 * v_ref:
                break
            nx = px + 0.5 * step_h * (k1x + k2x)
            ny = py + 0.5 * step_h * (k1y + k2y)
            err = 0.5 * step_h * float(np.hypot(k2x - k1x, k2y - k1y))
            if err <= tol or step_h <= h_min:
                if nx < xmin or nx > xmax or ny < ymin or ny > ymax:
                    break
                ds = float(np.hypot(nx - px, ny - py))
                if ds <= 1e-15:
                    break
                px, py = nx, ny
                pts.append((px, py))
                s_acc += ds
                fac = (
                    2.0
                    if err <= 1e-15
                    else min(2.0, max(0.4, 0.9 * float(np.sqrt(tol / err))))
                )
                h = max(h_min, min(h_max, step_h * fac))
            else:
                h = max(h_min, step_h * max(0.25, 0.9 * float(np.sqrt(tol / err))))

        if len(pts) < 2:
            continue
        arr_pts = np.asarray(pts, dtype=np.float64)
        trajectories.append(arr_pts)
        if color_field is not None:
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
        cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = (
            _resolve_color_mapping(
                np.asarray(traj_cvals, dtype=np.float64),
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
            )
        )
        t_vals = _eval_norm_array(
            np.asarray(traj_cvals, dtype=np.float64), eff_vmin, eff_vmax, eff_norm
        )
        traj_colors = [cm.sample(float(tv)) for tv in t_vals]
        from .axes import Mappable

        reg_cmap = (
            ax._register_cmap(cm)
            if hasattr(ax, "_register_cmap")
            else cm.to_plotato_name()
        )
        mappable = Mappable(
            reg_cmap,
            eff_vmin,
            eff_vmax,
            ax._id,
            levels=resolved_levels,
            norm=eff_norm,
        )
        ax._last_mappable = mappable
    else:
        fixed_col = str(color) if isinstance(color, str) else "#2b5b84"
        traj_colors = [fixed_col] * len(trajectories)

    head_len = 0.24 * cell_len * (float(arrow_size) / 4.5)
    head_half_w = 0.42 * head_len

    for idx, (pts_i, col_i, lw_i) in enumerate(
        zip(trajectories, traj_colors, traj_lws)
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
            p_prev = pts_i[-2]
            tx, ty = float(p_end[0] - p_prev[0]), float(p_end[1] - p_prev[1])
            seg_len = float(np.hypot(tx, ty))
            if seg_len > 1e-15:
                ux, uy = tx / seg_len, ty / seg_len
                px_n, py_n = -uy, ux
                tip = np.array(
                    [p_end[0] + 0.35 * head_len * ux, p_end[1] + 0.35 * head_len * uy]
                )
                base = np.array([tip[0] - head_len * ux, tip[1] - head_len * uy])
                p1 = np.array(
                    [base[0] + head_half_w * px_n, base[1] + head_half_w * py_n]
                )
                p2 = np.array(
                    [base[0] - head_half_w * px_n, base[1] - head_half_w * py_n]
                )
                ax.add_polygon(
                    np.vstack([tip, p1, p2]),
                    facecolor=col_i,
                    edgecolor=col_i,
                    edgewidth=0.0,
                    alpha=float(alpha),
                )

    if mappable is not None and colorbar:
        cb_kw = _build_colorbar_kw(colorbar_kw, levels=mappable.levels, norm=ax_norm)
        ax.colorbar(mappable, **cb_kw)

    return mappable if mappable is not None else ax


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
    """Fill area between `(x, y)` and `(x, y2)` with optional stacking, `where` mask, and `negpos` split."""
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
    """Fill horizontal area between `(x, y)` and `(x2, y)` along `y`."""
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
    """Plot a 2D histogram via `np.histogram2d` and Plotato's native `pcolormesh`."""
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
    """Plot a pure-NumPy Gaussian kernel density estimate."""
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
    *,
    colors: Any = None,
    fill: bool = True,
    alpha: float = 0.25,
    linewidth: float = 1.8,
    series_labels: Sequence[str] | None = None,
    vmax: float | None = None,
    grid_rings: int | None = None,
    show_labels: bool = True,
    r_lim: tuple[float, float] | None = None,
    circular: bool = True,
    bg_color: str | None = None,
    show_grid_label: bool = True,
    grid_interval_ratio: float = 0.25,
) -> Any:
    """Draw a multi-variable radar (spider) chart using crisp circular or polygonal grids."""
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

    angles = np.linspace(np.pi * 0.5, np.pi * 0.5 - 2.0 * np.pi, n_vars, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    if r_lim is not None:
        r_min, r_max = float(r_lim[0]), float(r_lim[1])
        if r_max <= r_min:
            r_max = r_min + 1.0
    else:
        r_min = 0.0
        r_max = float(vmax) if vmax is not None else float(np.nanmax(mat))
        if not np.isfinite(r_max) or r_max <= 0.0:
            r_max = 1.0
    r_span = r_max - r_min

    circle_th = np.linspace(0.0, 2.0 * np.pi, 97)
    circle_cos = np.cos(circle_th)
    circle_sin = np.sin(circle_th)

    if bg_color is not None:
        if circular:
            bg_poly = np.column_stack([circle_cos[:-1], circle_sin[:-1]])
        else:
            bg_poly = np.column_stack([cos_a, sin_a])
        ax.add_polygon(
            bg_poly, facecolor=bg_color, edgecolor="none", edgewidth=0.0, alpha=1.0
        )

    if grid_rings is not None:
        n_rings = max(1, int(grid_rings))
        ring_fracs = [ring / float(n_rings) for ring in range(1, n_rings + 1)]
    else:
        ratio = max(0.05, min(1.0, float(grid_interval_ratio)))
        ring_fracs = []
        cur = ratio
        while cur < 1.0 - 1e-6:
            ring_fracs.append(cur)
            cur += ratio
        ring_fracs.append(1.0)

    for r in ring_fracs:
        if circular:
            ax.plot(
                r * circle_cos,
                r * circle_sin,
                color="#D0D4D9",
                linewidth=0.7,
                alpha=0.9,
            )
        else:
            rx = np.append(r * cos_a, r * cos_a[0])
            ry = np.append(r * sin_a, r * sin_a[0])
            ax.plot(rx, ry, color="#D0D4D9", linewidth=0.7, alpha=0.9)
        if show_grid_label:
            val_lbl = r_min + r * r_span
            lbl_ang = np.deg2rad(82.0)
            ax.text(
                r * float(np.cos(lbl_ang)),
                r * float(np.sin(lbl_ang)),
                f"{val_lbl:.3g}",
                fontsize=6.5,
                ha="left",
                color="#6B7280",
            )

    # Radial spokes & variable labels
    for j in range(n_vars):
        ax.plot(
            [0.0, float(cos_a[j])],
            [0.0, float(sin_a[j])],
            color="#D0D4D9",
            linewidth=0.7,
        )
        if show_labels and labels is not None and j < len(labels):
            lx = 1.15 * float(cos_a[j])
            ly = 1.15 * float(sin_a[j])
            ha = (
                "center"
                if abs(cos_a[j]) < 0.25
                else ("left" if cos_a[j] > 0 else "right")
            )
            ax.text(lx, ly, str(labels[j]), fontsize=8.0, ha=ha, color="#22252A")

    palette = _pick_colors(n_series, colors=colors)
    for i in range(n_series):
        r_vals = np.clip((mat[i] - r_min) / r_span, 0.0, 1.0)
        xs = r_vals * cos_a
        ys = r_vals * sin_a
        col = palette[i]
        s_lbl = (
            str(series_labels[i])
            if series_labels is not None and i < len(series_labels)
            else None
        )
        if fill:
            ax.add_polygon(
                np.column_stack([xs, ys]),
                facecolor=col,
                edgecolor=col,
                edgewidth=0.0,
                alpha=float(alpha),
            )
        ax.plot(
            np.append(xs, xs[0]),
            np.append(ys, ys[0]),
            color=col,
            linewidth=float(linewidth),
            marker="o",
            markersize=3.5,
            label=s_lbl,
        )

    ax.format(
        xlim=(-1.35, 1.35),
        ylim=(-1.3, 1.3),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    return ax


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
    """Plot `(correlation, stddev)` points/curves on a Taylor diagram axes."""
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
    """Scatter `(correlation, stddev)` points on a Taylor diagram axes."""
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
    "sankey",
    "treemap",
    "ribbon",
    "parametric",
    "heatmap",
    "curved_quiver",
    "area",
    "areax",
    "hist2d",
    "kde",
    "radar",
    "plot_corr",
    "scatter_corr",
]
