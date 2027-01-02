"""Arrow, filled polygon, and data table plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._extra_helpers import _pick_colors
from ._extra_primitives_clabel import _find_axes_series_in_json
from .colors import contrasting_text_color


def arrow(
    ax: Axes,
    x: float,
    y: float,
    dx: float,
    dy: float,
    *,
    color: str | None = None,
    facecolor: str | None = None,
    fc: str | None = None,
    edgecolor: str | None = None,
    ec: str | None = None,
    width: float | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    head_width: float | None = None,
    head_length: float | None = None,
    length_includes_head: bool = False,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: int | float | None = None,
) -> Any:
    r"""Draw a vector arrow from ``(x, y)`` to ``(x + dx, y + dy)``.

    Adds a native Plotato arrow annotation starting at ``(x, y)`` and pointing
    by displacement ``(dx, dy)`` in data coordinates. Explicit ``head_width``
    and ``head_length`` values are interpreted in data units (matching
    Matplotlib's ``Axes.arrow``) and converted into display points using the
    axes layout metrics.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the arrow.
    x : float
        Tail x-coordinate in data units.
    y : float
        Tail y-coordinate in data units.
    dx : float
        Horizontal displacement from tail to tip in data units.
    dy : float
        Vertical displacement from tail to tip in data units.
    color : str or None, optional
        Stroke and arrowhead fill color; defaults to the first color in the
        active cycle.
    facecolor : str or None, optional
        Optional fill color override when ``color`` is omitted.
    fc : str or None, optional
        Short alias for ``facecolor``.
    edgecolor : str or None, optional
        Optional stroke color fallback when ``color`` and ``facecolor`` are
        omitted.
    ec : str or None, optional
        Short alias for ``edgecolor``.
    width : float or None, optional
        Arrow shaft width in points (defaults to ``1.5``).
    linewidth : float or None, optional
        Matplotlib-compatible shaft stroke width in points (overrides ``width``
        when explicitly provided).
    lw : float or None, optional
        Short alias for ``linewidth`` in points.
    head_width : float or None, optional
        Arrowhead base width in data units (defaults to a crisp 4.5 pt head
        when omitted).
    head_length : float or None, optional
        Arrowhead length in data units (defaults to ``1.5 * head_width`` when
        ``head_width`` is set, or 6.5 pt when both are omitted).
    length_includes_head : bool, default False
        If ``True``, treat ``(dx, dy)`` as including the arrowhead length
        (accepted for Matplotlib API compatibility).
    alpha : float, default 1.0
        Opacity in ``[0, 1]`` applied when registering an optional legend entry.
    label : str or None, optional
        Optional legend label for the arrow.
    zorder : int, float, or None, optional
        Optional drawing order for the arrow.

    Returns
    -------
    Axes
        The target axes containing the rendered arrow.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> theta = np.linspace(0.0, 2.0 * np.pi, 100)
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
    >>> ax.plot(np.cos(theta), np.sin(theta), color="#94a3b8", linestyle="--")
    >>> plt.extra_plots.arrow(ax, 0.0, 0.0, 0.85, 0.45, color="#dc2626", width=2.0, label="Force")
    >>> plt.extra_plots.arrow(ax, 0.0, 0.0, -0.45, 0.85, color="#2563eb", width=2.0, label="Normal")
    >>> ax.format(xlabel="Component ($F_x$, N)", ylabel="Component ($F_y$, N)", aspect="equal")
    >>> ax.legend(loc="ll")
    >>> fig.save("arrow_force_vectors.svg")
    """
    import math

    from ._axes_helpers import _coerce_single_color, _coerce_zorder

    x0, y0 = float(x), float(y)
    dx_f, dy_f = float(dx), float(dy)
    x1, y1 = x0 + dx_f, y0 + dy_f
    raw_col = (
        color
        if color is not None
        else (
            facecolor
            if facecolor is not None
            else (
                fc if fc is not None else (edgecolor if edgecolor is not None else ec)
            )
        )
    )
    col = (
        (_coerce_single_color(raw_col) or str(raw_col))
        if raw_col is not None
        else _pick_colors(1)[0]
    )
    raw_fc = facecolor if facecolor is not None else fc
    fc_col = (
        (_coerce_single_color(raw_fc) or str(raw_fc)) if raw_fc is not None else col
    )
    raw_ec = edgecolor if edgecolor is not None else ec
    ec_col = (
        (_coerce_single_color(raw_ec) or str(raw_ec)) if raw_ec is not None else None
    )
    eff_lw_raw = (
        lw if lw is not None else (linewidth if linewidth is not None else width)
    )
    eff_lw = float(eff_lw_raw) if eff_lw_raw is not None else 1.5
    z_ord = _coerce_zorder(zorder)
    eff_alpha = float(alpha)

    if head_width is not None or head_length is not None:
        hw_data = (
            float(head_width)
            if head_width is not None
            else (float(head_length) / 1.5 if head_length is not None else 0.0)
        )
        hl_data = float(head_length) if head_length is not None else 1.5 * hw_data
        dlen = math.hypot(dx_f, dy_f)
        if dlen > 1e-12:
            ux, uy = dx_f / dlen, dy_f / dlen
            px, py = -uy, ux
            if length_includes_head:
                tip_x, tip_y = x1, y1
                base_len = max(0.0, dlen - max(0.0, hl_data))
                base_x, base_y = x0 + ux * base_len, y0 + uy * base_len
            else:
                base_x, base_y = x1, y1
                tip_x = x1 + ux * max(0.0, hl_data)
                tip_y = y1 + uy * max(0.0, hl_data)
            if eff_lw > 0.0 and math.hypot(base_x - x0, base_y - y0) > 1e-12:
                axes_bridge(ax).call_axes(
                    "add_line",
                    np.array([x0, base_x], dtype=np.float64),
                    np.array([y0, base_y], dtype=np.float64),
                    color=ec_col if ec_col is not None else col,
                    linewidth=eff_lw,
                    linestyle="-",
                    alpha=eff_alpha,
                    label=str(label) if label is not None else None,
                    zorder=z_ord,
                )
            elif label is not None:
                ax.plot(
                    [x0, tip_x],
                    [y0, tip_y],
                    color=col,
                    linewidth=eff_lw,
                    alpha=eff_alpha,
                    label=str(label),
                )
            if hw_data > 0.0 and hl_data > 0.0:
                half_w = 0.5 * hw_data
                tri = [
                    [tip_x, tip_y],
                    [base_x - px * half_w, base_y - py * half_w],
                    [base_x + px * half_w, base_y + py * half_w],
                ]
                axes_bridge(ax).add_polygon(
                    tri,
                    facecolor=fc_col,
                    edgecolor=ec_col,
                    edgewidth=eff_lw if ec_col is not None else 0.0,
                    alpha=eff_alpha,
                    zorder=z_ord,
                )
        return ax

    axes_bridge(ax).add_arrow(
        x1,
        y1,
        [x0, y0],
        text=None,
        color=col,
        linewidth=eff_lw,
        head_length=6.5,
        head_width=4.5,
        font_size=None,
        zorder=z_ord,
    )
    if label is not None:
        ax.plot(
            [x0, x1],
            [y0, y1],
            color=col,
            linewidth=eff_lw,
            alpha=eff_alpha,
            label=str(label),
        )
    return ax


def fill(
    ax: Axes,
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
    r"""Plot one or more filled polygons from positional ``(x, y[, color])`` vertex groups.

    Accepts Matplotlib-style repeating positional groups of vertex arrays
    ``(x1, y1[, color1], x2, y2[, color2], ...)`` and renders each polygon with
    optional outline stroke, hatching, and explicit layer ordering.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the filled polygon(s).
    *args : Any
        Positional polygon vertex groups ``(x, y)`` or ``(x, y, color_str)``
        where ``x`` and ``y`` are 1D numeric sequences of equal length (>= 3)
        and optional ``color_str`` overrides the fill color for that polygon.
    color : str or None, optional
        Default uniform fill color when neither ``facecolor`` nor ``fc`` is
        specified.
    facecolor : str or None, optional
        Explicit polygon interior fill color overriding ``color`` and
        positional color strings.
    fc : str or None, optional
        Short alias for ``facecolor`` specifying polygon interior fill color.
    edgecolor : str or None, optional
        Polygon outline stroke color (defaults to ``'none'`` for borderless
        fills).
    ec : str or None, optional
        Short alias for ``edgecolor`` specifying polygon outline stroke color.
    alpha : float, default 0.85
        Polygon fill and outline opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first rendered polygon group.
    zorder : int, float, or None, optional
        Drawing layer order forwarded to the polygon patch and legend proxy.
    **kwargs : Any
        Additional polygon styling keyword arguments (such as ``linewidth``,
        ``lw``, ``edgewidth``, or ``hatch``).

    Returns
    -------
    Axes
        The target axes containing the rendered polygon(s).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 2.0 * np.pi, 7, endpoint=False)
    >>> hx, hy = np.cos(t), np.sin(t)
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> plt.extra_plots.fill(
    ...     ax, hx, hy, "#0f766e", 0.55 * hx, 0.55 * hy, "#f59e0b",
    ...     edgecolor="#1e293b", alpha=0.65,
    ... )
    >>> ax.format(xlabel="Lattice ($x$, nm)", ylabel="Lattice ($y$, nm)", aspect="equal")
    >>> fig.save("fill_concentric_polygons.svg")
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
    ax: Axes,
    cellText: Sequence[Sequence[object]] | None = None,
    *,
    rowLabels: Sequence[str] | None = None,
    colLabels: Sequence[str] | None = None,
    cellColours: Sequence[Sequence[str]] | None = None,
    loc: str = "bottom",
    fontsize: float = 8.0,
) -> Any:
    r"""Render a styled tabular grid directly on ``ax`` or in an attached panel.

    Draws a bordered cell matrix with optional column headers, row headers, and
    per-cell background colors with automatically WCAG-contrasted cell text. If
    ``ax`` already contains plotted data and ``loc`` is ``'bottom'`` or
    ``'top'``, a clean panel is attached automatically.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes (or host axes when attaching a panel).
    cellText : sequence of sequence of Any or None, optional
        2D row-major sequence of cell values rendered as strings.
    rowLabels : sequence of str or None, optional
        Optional left-hand header column labels (one per row).
    colLabels : sequence of str or None, optional
        Optional top header row labels (one per column).
    cellColours : sequence of sequence of str or None, optional
        Optional 2D row-major sequence of hex/named background fill colors
        matching ``cellText``.
    loc : {'bottom', 'top', 'center', 'b', 't'}, default 'bottom'
        Table placement. When ``ax`` already has plotted series, ``'bottom'``
        or ``'top'`` attaches an external panel; otherwise draws directly on
        ``ax``.
    fontsize : float, default 8.0
        Font size in points for header and cell text.

    Returns
    -------
    Axes
        The axes (or newly attached panel axes) containing the rendered table.

    Examples
    --------
    >>> import plotato as plt
    >>> rows = [["0.94", "12.4 ms", "48 MB"], ["0.91", "5.1 ms", "19 MB"], ["0.96", "28.0 ms", "112 MB"]]
    >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.2)
    >>> plt.extra_plots.table(
    ...     ax, cellText=rows, rowLabels=["ResNet", "MobileNet", "ViT"],
    ...     colLabels=["AUROC", "Latency", "Memory"], loc="center", fontsize=8.5,
    ... )
    >>> ax.format(title="Model Benchmark Summary")
    >>> fig.save("table_model_summary.svg")
    """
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
