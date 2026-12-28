"""Ribbon diagram plotting helper for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_flow_ribbon_layout import (
    _extract_bipartite_flows,
    _render_bipartite_ribbon,
)
from ._extra_helpers import _pick_colors


def ribbon(
    ax: Axes,
    matrix_or_dict: object,
    x: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    colors: ColorLike | ColorSequence | None = None,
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
    period_order: Sequence[object] | None = None,
    topic_order: Sequence[object] | None = None,
    source_order: Sequence[str] | None = None,
    target_order: Sequence[str] | None = None,
    source_labels: Sequence[str] | None = None,
    target_labels: Sequence[str] | None = None,
    transition: bool = False,
    node_bars: bool = True,
    bar_width: float = 0.06,
    group_map: Mapping[object, object] | None = None,
    group_colors: Mapping[object, str] | None = None,
    flow_curvature: float = 0.45,
) -> Any:
    r"""Draw smooth cubic-Bezier flow ribbons across stages or bipartite transitions.

    Supports three input modes:

    1. **Multi-stage rank/share matrix**: a 2D array of shape
       ``(n_categories, n_steps)`` or ``dict[str, Sequence[float]]`` showing
       how category shares reorder and change across time steps ``x``.
    2. **Bipartite transition flows**: a 2D transition matrix (when
       ``transition=True`` or ``source_labels``/``target_labels`` are given),
       a sequence of ``(source, target, value)`` tuples, or a DataFrame with
       ``source_col``/``target_col``/``value_col``.
    3. **Long-form topic alluvial table**: a DataFrame or sequence of records
       with ``period_col`` and ``topic_col`` (and optional ``id_col`` /
       ``value_col``).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the ribbon diagram.
    matrix_or_dict : 2D array-like, mapping, sequence of records, or DataFrame
        Flow or stage-share dataset in any of the three supported formats
        described above.
    x : sequence of float or ndarray, optional
        Stage positions along the x-axis for multi-stage matrix inputs (length
        ``n_steps``). Defaults to ``0, 1, ..., n_steps - 1``.
    labels : sequence of str or None, optional
        Category labels for rows of a 2D matrix; inferred from keys when
        ``matrix_or_dict`` is a mapping.
    colors : str, sequence of str, or Cycle, optional
        Color palette applied to categories, sources, or topics.
    alpha : float, default 0.75
        Opacity of filled ribbon polygons in ``[0, 1]``.
    gap : float, default 0.05
        Vertical gap fraction between stacked bands at each stage.
    smooth_steps : int, default 24
        Number of samples along each cubic-Bezier ribbon boundary curve.
    show_labels : bool, default True
        Whether to draw category/node labels adjacent to the ribbon edges.
    edgecolor : str, default '#FFFFFF'
        Outline color around ribbons and node bars.
    edgewidth : float, default 0.5
        Outline stroke width in points.
    source_col : str or None, optional
        Column/key name for source nodes in bipartite long-form inputs.
    target_col : str or None, optional
        Column/key name for target nodes in bipartite long-form inputs.
    id_col : str or None, optional
        Entity identifier column for tracking individuals across periods in
        long-form alluvial tables.
    period_col : str or None, optional
        Period/stage column name enabling long-form alluvial ribbon mode.
    topic_col : str or None, optional
        Category/topic column name paired with ``period_col``.
    value_col : str or None, optional
        Weight/value column name for bipartite or long-form alluvial tables.
    period_order : sequence of Any or None, optional
        Explicit left-to-right ordering of periods in long-form mode.
    topic_order : sequence of Any or None, optional
        Explicit top-to-bottom ordering of topics in long-form mode.
    source_order : sequence of str or None, optional
        Explicit top-to-bottom ordering of source nodes in bipartite mode.
    target_order : sequence of str or None, optional
        Explicit top-to-bottom ordering of target nodes in bipartite mode.
    source_labels : sequence of str or None, optional
        Row labels that switch a 2D matrix into bipartite transition mode.
    target_labels : sequence of str or None, optional
        Column labels that switch a 2D matrix into bipartite transition mode.
    transition : bool, default False
        If ``True``, interpret a 2D matrix as source-to-target transition flows
        rather than multi-stage category shares.
    node_bars : bool, default True
        Whether to render vertical bar caps at each stage column.
    bar_width : float, default 0.06
        Width of source/target node bars in bipartite mode.
    group_map : mapping of Any to Any, optional
        Optional mapping from category/topic name to a higher-level group for
        shared color assignment.
    group_colors : mapping of Any to str, optional
        Mapping from group name (from ``group_map``) to hex color string.
    flow_curvature : float, default 0.45
        Horizontal Bezier handle tension in ``[0.05, 0.85]`` controlling ribbon
        curvature.

    Returns
    -------
    Axes
        The target axes containing the rendered ribbon diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> shares = {
    ...     "Solar": [12.0, 19.0, 28.0, 39.0],
    ...     "Wind": [22.0, 26.0, 31.0, 34.0],
    ...     "Hydro": [34.0, 29.0, 24.0, 18.0],
    ...     "Gas": [32.0, 26.0, 17.0, 9.0],
    ... }
    >>> years = np.array([2015, 2020, 2025, 2030])
    >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
    >>> plt.extra_plots.ribbon(ax, shares, x=years, alpha=0.78)
    >>> ax.format(xlabel="Year ($t$)", title="Grid Generation Mix Transitions")
    >>> fig.save("ribbon_energy_mix.svg")
    """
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
