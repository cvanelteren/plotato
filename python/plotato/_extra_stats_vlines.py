"""Vertical line and lollipop plotting helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING
from ._typing import NumericScalar
from ._typing import ArrayLike, ColorLike, ColorSequence, LabelLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _is_color_sequence, _pick_colors
from ._extra_stats_step import hlines
from .colors import Cycle
from .data import compute_dodged_offsets, to_numeric_or_categorical
from .rc import rc


def vlines(
    ax: Axes,
    x: ArrayLike,
    ymin: NumericScalar | ArrayLike,
    ymax: NumericScalar | ArrayLike,
    colors: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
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
    zorder: float | None = None,
    clip_on: bool | None = None,
    **extra_kwargs: Any,
) -> Any:
    r"""Plot vertical line segments at each ``x`` from ``ymin`` to ``ymax``.

    Draws one vertical segment per broadcasted ``(x, ymin, ymax)`` entry, with
    optional ``where`` filtering and ``negpos`` sign-based coloring.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the vertical segments.
    x : float or 1D array-like
        Horizontal x-coordinate(s) for each vertical segment.
    ymin : float or 1D array-like
        Bottom endpoint y-coordinate(s) broadcastable with ``x``.
    ymax : float or 1D array-like
        Top endpoint y-coordinate(s) broadcastable with ``x``.
    colors : str or sequence of str or None, optional
        Single color or per-segment color sequence (takes precedence over
        ``color``).
    color : str or sequence of str or None, optional
        Fallback color or sequence when ``colors`` is ``None``.
    linestyles : str or sequence of str, default 'solid'
        Line style or per-segment sequence of line styles.
    lw : float, default 1.2
        Line stroke width in points (overridden by ``linewidth`` when set).
    alpha : float, default 1.0
        Stroke opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first plotted segment.
    where : array-like of bool or None, optional
        Boolean mask selecting which segments to draw.
    negpos : bool, default False
        If ``True``, color segments with ``ymax >= ymin`` using ``poscolor``
        and ``ymax < ymin`` using ``negcolor``.
    negcolor : str or None, optional
        Color for negative-direction segments when ``negpos=True``.
    poscolor : str or None, optional
        Color for positive-direction segments when ``negpos=True``.
    linewidth : float or None, optional
        Explicit stroke width in points overriding ``lw``.
    linestyle : str or sequence of str or None, optional
        Alias overriding ``linestyles`` when provided.
    ls : str or sequence of str or None, optional
        Short alias overriding ``linestyles`` when provided.
    zorder : float or None, optional
        Drawing order relative to other artists.
    clip_on : bool or None, optional
        Reserved clipping flag for Matplotlib API compatibility.
    **extra_kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the rendered vertical segments.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> mz = np.array([112.0, 148.0, 195.0, 241.0, 289.0, 332.0])
    >>> intensity = np.array([28.0, 64.0, 100.0, 42.0, 79.0, 35.0])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.vlines(ax, mz, 0.0, intensity, colors="#0f766e", linewidth=2.0)
    >>> ax.format(xlabel="Mass-to-charge ($m/z$)", ylabel="Rel. intensity ($I$, %)")
    >>> fig.save("vlines_mass_peaks.svg")
    """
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
        plot_kw: dict[str, Any] = {
            "color": col_list[i],
            "linestyle": ls_list[i],
            "linewidth": eff_lw,
            "alpha": float(alpha),
            "label": label if first else None,
        }
        if zorder is not None:
            plot_kw["zorder"] = zorder
        if clip_on is not None:
            plot_kw["clip_on"] = clip_on
        ax.plot([xi, xi], [y0, y1], **plot_kw)
        first = False
    return ax


def lollipop(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike | None = None,
    baseline: float = 0.0,
    color: ColorLike | ColorSequence | None = None,
    linecolor: str | None = "#22252A",
    marker: str = "o",
    markersize: float = 5.6,
    linewidth: float = 0.95,
    label: LabelLike | None = None,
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
    r"""Plot a vertical or horizontal lollipop chart with stems from ``baseline`` and head markers.

    Supports single 1D series, grouped multi-series 2D arrays, mappings, and
    DataFrames (automatically offsetting grouped stems within ``width``).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the lollipop chart.
    x : array-like, 2D array, mapping, or DataFrame
        Category positions (or string labels), or the values themselves when
        ``y`` is ``None`` (in which case positions default to ``0, 1, ...``).
    y : array-like, 2D array, mapping, or DataFrame, optional
        Heights/values for each stem (single 1D series or multi-series 2D
        table matching ``x``).
    baseline : float, default 0.0
        Reference coordinate from which every lollipop stem originates.
    color : str, sequence of str, or Cycle, optional
        Marker fill color (or per-series color palette for multi-series data).
    linecolor : str or None, default '#22252A'
        Stem line color when ``stemcolor`` is not set.
    marker : str, default 'o'
        Marker glyph drawn at each lollipop head.
    markersize : float, default 5.6
        Marker diameter in points for lollipop heads.
    linewidth : float, default 0.95
        Stem stroke width in points (overridden by ``stemwidth`` when set).
    label : str or sequence of str or None, optional
        Legend label(s) for single or multi-series lollipops.
    horizontal : bool, default False
        If ``True``, orient stems horizontally along x against categories on y.
    stemcolor : str or None, optional
        Explicit stem color overriding ``linecolor``.
    stemwidth : float or None, optional
        Explicit stem width in points overriding ``linewidth``.
    edgecolor : str or None, optional
        Marker outline color (overridden by ``ec`` when set).
    ec : str or None, optional
        Short alias overriding ``edgecolor`` for marker outlines when set.
    edgewidth : float or None, optional
        Marker outline stroke width in points.
    linestyle : str, default 'solid'
        Stem dash pattern (overridden by ``ls`` when set).
    ls : str or None, optional
        Short alias overriding ``linestyle``.
    width : float, default 0.72
        Total horizontal/vertical cluster width allocated to grouped
        multi-series stems.

    Returns
    -------
    Axes
        The target axes containing the rendered lollipop chart.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> features = ["Temp", "Wind", "Humidity", "Pressure", "Solar"]
    >>> importance = np.array([0.34, 0.24, 0.19, 0.14, 0.09])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.lollipop(ax, features, importance, color="#0f766e", markersize=7.0)
    >>> ax.format(ylabel="Permutation importance ($\\Delta R^2$)", title="Forecast Feature Importance")
    >>> fig.save("lollipop_feature_importance.svg")
    """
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
            arr_2d = np.asarray(getattr(x, "to_numpy")(), dtype=np.float64)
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
            col_labels = [str(c) for c in getattr(x, "columns")]
        elif hasattr(x, "index") and hasattr(x, "to_numpy"):
            vals = np.asarray(getattr(x, "to_numpy")(), dtype=np.float64).ravel()
            base_pos_raw, cat_lbls, _ = to_numeric_or_categorical(getattr(x, "index"))
            pos = np.asarray(base_pos_raw, dtype=np.float64).ravel()
            if cat_lbls is not None:
                tick_labels = [str(lbl) for lbl in cat_lbls]
            idx_name = getattr(getattr(x, "index"), "name", None)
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
        y_arr = np.asarray(getattr(y, "to_numpy")() if y_is_df else y, dtype=np.float64)
        pos_raw, cat_lbls, _ = to_numeric_or_categorical(x)
        pos = np.asarray(pos_raw, dtype=np.float64).ravel()
        if cat_lbls is not None:
            tick_labels = [str(lbl) for lbl in cat_lbls]
        if y_arr.ndim == 2:
            arr_2d = y_arr
            base_pos = pos
            if y_is_df:
                col_labels = [str(c) for c in getattr(y, "columns")]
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
    ax: Axes,
    y: ArrayLike,
    x: ArrayLike | None = None,
    baseline: float = 0.0,
    color: ColorLike | ColorSequence | None = None,
    linecolor: str | None = "#22252A",
    marker: str = "o",
    markersize: float = 5.6,
    linewidth: float = 1.0,
    label: LabelLike | None = None,
    **kwargs: Any,
) -> Any:
    r"""Plot a horizontal lollipop chart (convenience wrapper for ``lollipop(..., horizontal=True)``).

    Draws horizontal stems originating from ``baseline`` along the x-axis to
    marker heads positioned at category coordinates ``y``.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the horizontal lollipop chart.
    y : array-like, 2D array, mapping, or DataFrame
        Vertical category positions/labels, or horizontal values when ``x`` is
        ``None``.
    x : array-like, 2D array, mapping, or DataFrame, optional
        Horizontal stem lengths/values corresponding to ``y``.
    baseline : float, default 0.0
        Reference x-coordinate from which stems start.
    color : str, sequence of str, or Cycle, optional
        Head marker color or per-series palette.
    linecolor : str or None, default '#22252A'
        Stem stroke color.
    marker : str, default 'o'
        Marker symbol placed at each stem tip.
    markersize : float, default 5.6
        Marker diameter in points.
    linewidth : float, default 1.0
        Stem line width in points.
    label : str or sequence of str or None, optional
        Legend label(s) for single or multi-series data.
    **kwargs : Any
        Additional keyword options forwarded to :func:`lollipop` (such as
        ``stemcolor``, ``stemwidth``, ``edgecolor``, ``linestyle``, ``width``).

    Returns
    -------
    Axes
        The target axes containing the rendered horizontal lollipop chart.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> genes = ["TP53", "KRAS", "PIK3CA", "EGFR", "BRCA1"]
    >>> log2fc = np.array([2.4, 1.8, -1.5, 2.9, -2.1])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.lollipoph(ax, genes, log2fc, baseline=0.0, color="#1d4ed8", markersize=7.0)
    >>> ax.format(xlabel="Log2 fold change ($\\log_2 \\mathrm{FC}$)", title="Differential Expression")
    >>> fig.save("lollipoph_fold_change.svg")
    """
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
