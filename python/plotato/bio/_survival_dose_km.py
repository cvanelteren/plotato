"""Kaplan-Meier survival curve plotting and aligned number-at-risk tables."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .._typing import AxisLimit, DataContainer, DataKeyOrArray

import numpy as np

from .._bridge import axes_bridge, figure_bridge
from ..axes import Axes
from ..figure import Figure
from ._common import create_figure_axes, is_axes
from ._survival_dose_stats import _extract_km_groups, compute_number_at_risk
from ._survival_dose_types import KaplanMeierResult, _coerce_float_1d

_LOGGER = logging.getLogger("plotato")


def _read_layout_dict(target: object) -> dict[str, object] | None:
    try:
        return axes_bridge(target).layout()
    except (
        AttributeError,
        json.JSONDecodeError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        _LOGGER.debug(
            "Failed to read axes layout dictionary for survival plot: %s", exc
        )
        return None


def _find_axes_layout_entry(ax: Axes) -> dict[str, Any] | None:
    from .._spec_tree import find_axes_layout

    layout = _read_layout_dict(ax)
    if layout is None:
        return None
    return find_axes_layout(layout, int(ax._id), normalize_twin_bounds=True)


def _resolve_risk_eval_times(
    ax: Axes, xlim: tuple[float, float], risk_table_times: object = None
) -> list[float]:
    if risk_table_times is not None:
        et = _coerce_float_1d(risk_table_times, "risk_table_times")
        vals = [float(v) for v in et.tolist() if math.isfinite(v)]
        if not vals:
            raise ValueError("risk_table_times must contain at least one finite value")
        return vals

    x_lo, x_hi = float(xlim[0]), float(xlim[1])
    ticks = ax.get_xticks(minor=False)
    if ticks.size > 0:
        tol = 1e-6 * max(1e-12, abs(x_hi - x_lo))
        inside = [
            float(v)
            for v in ticks.tolist()
            if math.isfinite(v) and (x_lo - tol) <= float(v) <= (x_hi + tol)
        ]
        if inside:
            return inside

    if math.isfinite(x_lo) and math.isfinite(x_hi) and x_hi > x_lo:
        return [float(v) for v in np.linspace(max(0.0, x_lo), x_hi, 5).tolist()]
    return [0.0]


def _resolve_axes_xlabel(ax: Axes, explicit_xlabel: str | None) -> str:
    if explicit_xlabel is not None:
        return explicit_xlabel
    meta_lbl = getattr(ax, "_format_meta", {}).get("xlabel")
    if isinstance(meta_lbl, str) and meta_lbl:
        return meta_lbl
    entry = _find_axes_layout_entry(ax)
    if entry and isinstance(xl := entry.get("xlabel"), dict) and xl.get("text"):
        return str(xl["text"])
    return "Time ($t$)"


def _resolve_axes_xlim(ax: Axes) -> tuple[float, float]:
    lo, hi = ax.get_xlim()
    if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
        return (float(lo), float(hi))
    entry = _find_axes_layout_entry(ax)
    if entry and entry.get("x_bounds"):
        bx = entry["x_bounds"]
        return (float(bx[0]), float(bx[1]))
    return (0.0, 1.0)


def _ensure_risk_table_left_margin(
    fig: Figure, ax: Axes, row_labels: Sequence[str]
) -> None:
    if not row_labels:
        return
    fig_bridge = figure_bridge(fig)
    try:
        spec_doc = fig_bridge.spec_meta()
    except (json.JSONDecodeError, RuntimeError, TypeError, ValueError):
        return
    grid_doc = spec_doc.get("grid") or {}
    if grid_doc.get("left_pad_pt") is not None:
        return
    entry = _find_axes_layout_entry(ax)
    pb = (entry or {}).get("plot_box") or {}
    if pb.get("x") is None:
        return
    cur_plot_x = float(pb["x"])
    tick_size = float((spec_doc.get("theme") or {}).get("tick_label_size", 8.6))
    outer_pad = float(grid_doc.get("outer_pad_pt") or 4.5)
    est_label_w = max(len(lbl) for lbl in row_labels) * (0.58 * tick_size) + 12.0
    if est_label_w > cur_plot_x:
        fig_bridge.set_grid_spacing(
            left_pad_pt=round(est_label_w - (cur_plot_x - outer_pad) + 4.0, 2)
        )


def _apply_pre_format(
    ax: Axes,
    *,
    xlim: AxisLimit | None = None,
    ylim: AxisLimit | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    fmt: dict[str, Any] = {
        k: v
        for k, v in (
            ("xlim", xlim),
            ("ylim", ylim),
            ("title", title),
            ("xlabel", xlabel),
            ("ylabel", ylabel),
        )
        if v is not None
    }
    if fmt:
        ax.format(**fmt)


# ---------------------------------------------------------------------------
# Kaplan-Meier Plotting API
# ---------------------------------------------------------------------------


def kaplan_meier(
    ax_or_data: Any = None,
    *args: object,
    time: Any = None,
    event: Any = None,
    group: Any = None,
    hue: DataKeyOrArray | None = None,
    by: DataKeyOrArray | None = None,
    groups: DataKeyOrArray | None = None,
    data: DataContainer | None = None,
    ax: Axes | None = None,
    label: str | None = None,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[object] | Mapping[Any, Any] | None = None,
    risk_table: bool = False,
    risk_table_times: Any = None,
    risk_table_height: float | str | None = None,
    risk_table_pad: float | str | None = None,
    risk_table_title: str | None = None,
    logrank: bool = True,
    ci: bool = True,
    censor_markers: bool = True,
    ci_level: float = 0.95,
    alpha_ci: float | None = None,
    ci_alpha: float = 0.18,
    censor_size: float = 28.0,
    median: bool = True,
    linewidth: float = 2.0,
    fontsize: float = 8.5,
    zorder: int | None = None,
    legend: bool | str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    figsize: tuple[Any, Any] | None = None,
    refwidth: float | str | None = None,
    refaspect: float | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: str | None = None,
    journal: str | None = None,
) -> KaplanMeierResult:
    r"""Plot Kaplan-Meier survival curves with Greenwood CI bands and optional risk table.

    Accepts flexible calling conventions: pass an existing :class:`Axes` as the
    first argument or let ``kaplan_meier`` create a figure automatically; supply
    ``(times, events[, group])`` arrays, a tidy DataFrame with ``data=df`` and
    column names, or a pre-grouped mapping/sequence via ``groups``.

    Parameters
    ----------
    ax_or_data : Axes, array-like, DataFrame, Mapping, or None, optional
        Either a target :class:`Axes` to plot into, a 1D ``times`` array, a
        tabular DataFrame containing survival columns, or a mapping/sequence of
        survival groups. Omit when supplying ``times``/``groups`` by keyword.
    *args : Any
        Additional positional arguments matching the calling convention:
        ``(times, events[, group])`` when ``ax_or_data`` is an :class:`Axes`,
        or ``(events[, group])`` when ``ax_or_data`` is ``times``.
    time : array-like of float, str, or None, optional
        Non-negative survival/follow-up times or column name in ``data``.
    event : array-like of bool, int, str, or None, optional
        Event indicator array (``True``/``1``/``"event"`` vs ``False``/``0``/
        ``"censored"``) or column name in ``data``.
    group : array-like, str, or None, optional
        Cohort stratification vector or column name in ``data`` splitting
        observations into separate survival curves.
    hue : array-like, str, or None, optional
        Alias for ``group`` (seaborn-style naming).
    by : array-like, str, or None, optional
        Alias for ``group`` (pandas-style naming).
    groups : Mapping or sequence of group specs, or None, optional
        Explicit multi-cohort input as either ``{name: (times, events[, color])}``,
        ``{name: {"times": ..., "events": ..., "color": ...}}``, or a sequence of
        ``(label, times, events[, color])`` tuples / dicts.
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular dataset from which string column names for ``time``,
        ``event``, and ``group`` are resolved.
    ax : Axes, optional
        Explicit target axes when not passed as the first positional argument.
    label : str, optional
        Legend label for a single ungrouped cohort.
    labels : str, sequence of str, or Mapping, optional
        Override cohort display labels by position or raw group key.
    colors : color-like, sequence of color-like, or Mapping, optional
        Override cohort curve colors globally, by index, or by group name.
    risk_table : bool, default False
        Whether to attach an aligned bottom panel showing the number of subjects
        at risk for each cohort at major time ticks (or ``risk_table_times``).
    risk_table_times : array-like of float or None, optional
        Explicit time grid for number-at-risk counts; defaults to major x-axis
        ticks when ``None``.
    risk_table_height : float or str, optional
        Height of the attached risk-table panel (inches or Plotato unit string).
    risk_table_pad : float or str, optional
        Vertical padding between the survival axes and the risk table
        (defaults to ``'34pt'``).
    risk_table_title : str, optional
        Optional title heading placed above the number-at-risk table.
    logrank : bool, default True
        Whether to compute and annotate the k-sample Mantel-Cox log-rank p-value
        when two or more cohorts are plotted.
    ci : bool, default True
        Whether to draw shaded Greenwood log-log confidence interval bands.
    censor_markers : bool, default True
        Whether to draw tick/cross markers at right-censored observation times.
    ci_level : float, default 0.95
        Confidence level in ``(0, 1)`` for Greenwood bands (ignored if
        ``alpha_ci`` is provided explicitly).
    alpha_ci : float, optional
        Explicit two-sided significance level ``1 - ci_level`` in ``(0, 1)``.
    ci_alpha : float, default 0.18
        Fill opacity in ``[0, 1]`` for shaded confidence interval bands.
    censor_size : float, default 28.0
        Marker area in square points for right-censoring ticks.
    median : bool, default True
        Whether to draw dashed drop-lines marking each cohort's median survival
        time (where :math:`S(t) = 0.5`).
    linewidth : float, default 2.0
        Stroke width in points for Kaplan-Meier step curves.
    fontsize : float, default 8.5
        Font size in points for log-rank badge and risk-table text.
    zorder : int, optional
        Drawing layer order for survival series on the axes.
    legend : bool or str, optional
        Whether to add a legend, or a Plotato location string (for example
        ``'ur'``, ``'ll'``). Auto-enabled for multi-group standalone figures.
    title : str, optional
        Axes title applied to the survival panel.
    xlabel : str, optional
        Time-axis label (placed under the risk table when ``risk_table=True``).
    ylabel : str, optional
        Survival-probability y-axis label override.
    xlim : tuple of (float or None, float or None), optional
        Explicit horizontal time limits ``(tmin, tmax)``.
    ylim : tuple of (float or None, float or None), optional
        Explicit vertical survival limits ``(ymin, ymax)``.
    figsize : tuple of (float or str, float or str), optional
        Figure dimensions when creating a standalone figure.
    refwidth : float or str, optional
        Reference panel width forwarded to figure creation.
    refaspect : float, optional
        Reference panel aspect ratio forwarded to figure creation.
    dpi : float, optional
        Figure resolution in dots per inch for raster exports.
    theme : str, optional
        Named Plotato theme applied to a newly created figure.
    backend : str, optional
        Plotato rendering backend override (for example ``'cpu'``).
    journal : str, optional
        Journal style preset forwarded to figure creation.

    Returns
    -------
    KaplanMeierResult
        Container holding ``fig``, ``ax``, ``risk_ax``, fitted ``curves``,
        ``log_rank_chi2``, ``log_rank_pvalue``, and ``at_risk_counts``; also
        unpacks as ``(fig, ax)``.

    Raises
    ------
    ValueError
        If survival times are negative, event lengths mismatch, ``ci_level`` is
        outside ``(0, 1)``, or no valid cohorts can be extracted.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> t_soc = rng.exponential(scale=14.0, size=60)
    >>> e_soc = rng.random(60) < 0.82
    >>> t_imm = rng.exponential(scale=26.0, size=60)
    >>> e_imm = rng.random(60) < 0.70
    >>> res = plt.kaplan_meier(
    ...     groups={
    ...         "Standard of Care": (t_soc, e_soc),
    ...         "Checkpoint Inhibitor": (t_imm, e_imm),
    ...     },
    ...     risk_table=True,
    ...     title="Phase III Overall Survival",
    ...     xlabel="Follow-up time ($t$, months)",
    ...     ylabel="Survival probability ($S(t)$)",
    ... )
    >>> res.fig.save("km_overall_survival.svg")
    """
    eff_group = group if group is not None else (hue if hue is not None else by)

    if is_axes(ax_or_data):
        target_ax, fig, created_figure, pos_args = (
            ax_or_data,
            ax_or_data._figure,
            False,
            args,
        )
    else:
        pos_args = (() if ax_or_data is None else (ax_or_data,)) + args
        if ax is not None:
            target_ax, fig, created_figure = ax, ax._figure, False
        else:
            fig, target_ax = create_figure_axes(
                figsize=figsize,
                refwidth=refwidth,
                refaspect=refaspect,
                dpi=dpi,
                theme=theme,
                backend=backend,
                journal=journal,
            )
            created_figure = True

    parsed_groups = _extract_km_groups(
        pos_args,
        data=data,
        time=time,
        event=event,
        group=eff_group,
        groups=groups,
        label=label,
        labels=labels,
        colors=colors,
    )

    resolved_alpha_ci = (
        float(alpha_ci) if alpha_ci is not None else (1.0 - float(ci_level))
    )
    if not math.isfinite(resolved_alpha_ci) or not (0.0 < resolved_alpha_ci < 1.0):
        raise ValueError(
            f"ci_level / alpha_ci must yield alpha_ci in (0, 1), got {resolved_alpha_ci!r}"
        )

    _apply_pre_format(
        target_ax,
        xlim=xlim,
        ylim=ylim,
        title=title,
        ylabel=ylabel,
        xlabel=xlabel if not risk_table else None,
    )

    rust_groups = [
        {
            "label": g["label"],
            "times": np.ascontiguousarray(g["times"], dtype=np.float64),
            "events": g["events"].tolist(),
            "color": g["color"],
        }
        for g in parsed_groups
    ]
    summary = axes_bridge(target_ax).call_axes(
        "add_kaplan_meier",
        rust_groups,
        alpha_ci=resolved_alpha_ci,
        show_ci=bool(ci),
        ci_alpha=float(ci_alpha),
        show_censors=bool(censor_markers),
        censor_size=float(censor_size),
        show_median=bool(median),
        show_pvalue=bool(logrank),
        linewidth=float(linewidth),
        fontsize=float(fontsize),
        zorder=zorder,
    )

    group_names = [g["label"] for g in parsed_groups]
    group_colors = [str(c) for c in summary["group_colors"]]

    has_labels = any(bool(name.strip()) for name in group_names)
    auto_legend = (
        created_figure and has_labels and (len(parsed_groups) >= 2 or label is not None)
    )
    if (auto_legend if legend is None else bool(legend)) and has_labels:
        target_ax.legend(loc=legend if isinstance(legend, str) else "ur")

    risk_ax: Axes | None = None
    eval_times: list[float] = []
    at_risk_counts: list[list[int]] = []

    if risk_table:
        resolved_xlim = _resolve_axes_xlim(target_ax)
        eval_times = _resolve_risk_eval_times(
            target_ax, resolved_xlim, risk_table_times=risk_table_times
        )
        row_labels = [
            name
            if name.strip()
            else (f"Cohort {i + 1}" if len(group_names) > 1 else "All")
            for i, name in enumerate(group_names)
        ]
        at_risk_counts = [
            compute_number_at_risk(g["times"], eval_times) for g in parsed_groups
        ]
        resolved_xlabel = _resolve_axes_xlabel(target_ax, xlabel)
        panel_h = (
            risk_table_height
            if risk_table_height is not None
            else max(0.45, 0.22 * len(row_labels) + 0.18)
        )
        risk_ax = target_ax.panel(
            "b",
            width=panel_h,
            pad=risk_table_pad if risk_table_pad is not None else "34pt",
            share=False,
        )
        assert risk_ax is not None
        axes_bridge(risk_ax).call_axes(
            "add_risk_table",
            row_labels,
            np.ascontiguousarray(eval_times, dtype=np.float64),
            at_risk_counts,
            group_colors,
        )
        risk_fmt = {"xlim": resolved_xlim, "xlabel": resolved_xlabel}
        if risk_table_title is not None:
            risk_fmt["ltitle"] = risk_table_title
        risk_ax.format(**risk_fmt)
        target_ax.format(xlabel="")
        assert fig is not None
        _ensure_risk_table_left_margin(fig, target_ax, row_labels)

    assert fig is not None
    return KaplanMeierResult(
        fig=fig,
        ax=target_ax,
        risk_ax=risk_ax,
        curves=[dict(c) for c in summary["curves"]],
        log_rank_chi2=summary["log_rank_chi2"],
        log_rank_pvalue=summary["log_rank_pvalue"],
        group_colors=group_colors,
        group_names=group_names,
        eval_times=eval_times,
        at_risk_counts=at_risk_counts,
    )
