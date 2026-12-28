"""Oncology RECIST waterfall plotting helper."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING
from .._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
)

if TYPE_CHECKING:
    from ..axes import Axes

from ._clinical_common import (
    _WATERFALL_CAT_COLS,
    _WATERFALL_CHANGE_COLS,
    WaterfallResult,
    _extract_clinical_cohort,
)
from ._common import (
    apply_axes_post,
    opt_int,
    unwrap_axes,
)
from ._common import (
    coerce_palette_color as _coerce_color,
)


def waterfall(
    ax: Axes,
    changes: Any,
    *,
    patient_ids: Any = None,
    categories: Any = None,
    responses: DataKeyOrArray | None = None,
    data: ArrayLike | DataContainer | None = None,
    recist_lines: bool = True,
    sort_descending: bool = True,
    bar_width: float = 0.78,
    alpha: float = 0.92,
    edgecolor: ColorLike | ColorSequence | None = None,
    edgewidth: float = 0.45,
    pd_threshold: float = 20.0,
    pr_threshold: float = -30.0,
    show_zero_line: bool = True,
    show_threshold_labels: bool = True,
    show_patient_labels: bool | None = None,
    show_legend: bool = True,
    clamp_pct: tuple[float, float] | None = None,
    cr_color: Any = None,
    pr_color: Any = None,
    sd_color: Any = None,
    pd_color: Any = None,
    colors: Mapping[str, Any] | None = None,
    zorder: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, object] | None = None,
) -> WaterfallResult:
    r"""Plot a clinical RECIST 1.1 tumor-change waterfall chart onto ``ax``.

    Sorts patients by best percentage change in target lesion diameter, colors
    bars by RECIST 1.1 response category (CR, PR, SD, PD), draws standard
    ``+20%`` progression and ``-30%`` partial-response reference lines, and
    returns objective response rate (ORR) and disease control rate (DCR).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the waterfall bars and guidelines are drawn.
    changes : array-like of float, Mapping, DataFrame, or str
        Best percentage change in target lesion sum of diameters per patient:
        a 1D numeric sequence/ndarray, a ``{patient_id: change_pct}`` mapping,
        a pandas/Polars DataFrame containing a tumor-change column (for example
        ``'change_pct'`` or ``'best_change'``), or a column name in ``data``.
    patient_ids : sequence of str, str, or None, optional
        Patient identifiers aligned with ``changes`` or a column name in ``data``.
        Inferred from mapping keys, DataFrame ID columns/index, or generated as
        ``P1``, ``P2``, ... when omitted.
    categories : sequence of str, str, or None, optional
        Optional explicit RECIST category labels (``'CR'``, ``'PR'``, ``'SD'``,
        ``'PD'``) or column name in ``data``. When omitted, categories are
        classified automatically from ``changes`` and the RECIST thresholds.
    responses : sequence of str, str, or None, optional
        Alias for ``categories`` used when ``categories`` is ``None``.
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container from which string column names passed to
        ``changes``, ``patient_ids``, and ``categories``/``responses`` are resolved.
    recist_lines : bool, default True
        Whether to draw horizontal dashed RECIST threshold lines at
        ``pd_threshold`` and ``pr_threshold``.
    sort_descending : bool, default True
        Whether to order patients from largest tumor increase on the left to
        deepest tumor shrinkage on the right.
    bar_width : float, default 0.78
        Relative bar width in ``(0, 1]`` for each patient column.
    alpha : float, default 0.92
        Bar fill opacity in ``[0, 1]``.
    edgecolor : color-like or None, optional
        Bar outline color (hex string, named CSS color, or RGB/RGBA tuple).
    edgewidth : float, default 0.45
        Bar outline stroke width in points.
    pd_threshold : float, default 20.0
        RECIST Progressive Disease (PD) percentage threshold line (``+20%``).
    pr_threshold : float, default -30.0
        RECIST Partial Response (PR) percentage threshold line (``-30%``).
    show_zero_line : bool, default True
        Whether to draw a solid horizontal baseline at ``0%`` change.
    show_threshold_labels : bool, default True
        Whether to annotate the ``+20%`` and ``-30%`` threshold lines.
    show_patient_labels : bool or None, optional
        Whether to display patient ID tick labels along the x-axis. ``None``
        auto-decides based on cohort size.
    show_legend : bool, default True
        Whether to include the RECIST response category legend.
    clamp_pct : tuple of (float, float), optional
        Optional ``(min_pct, max_pct)`` visual clamping bounds for extreme
        outlier tumor growth values (for example ``(-100.0, 100.0)``).
    cr_color : color-like or None, optional
        Bar color override for Complete Response (CR) (hex, named color, or RGB/RGBA).
    pr_color : color-like or None, optional
        Bar color override for Partial Response (PR) (hex, named color, or RGB/RGBA).
    sd_color : color-like or None, optional
        Bar color override for Stable Disease (SD) (hex, named color, or RGB/RGBA).
    pd_color : color-like or None, optional
        Bar color override for Progressive Disease (PD) (hex, named color, or RGB/RGBA).
    colors : Mapping of str to color-like, optional
        Dictionary mapping response keys (``'CR'``, ``'PR'``, ``'SD'``, ``'PD'``
        or full names) to colors; overridden by explicit ``*_color`` kwargs.
    zorder : int, optional
        Drawing layer order for the waterfall bars.
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    title : str, optional
        Axes title applied after plotting.
    legend : bool, str, or None, optional
        Optional post-plot legend placement override forwarded to ``ax.legend``.
    legend_kw : dict of str to Any, optional
        Additional keyword arguments forwarded to ``ax.legend``.

    Returns
    -------
    WaterfallResult
        TypedDict containing ``sorted_indices``, ``cr_count``, ``pr_count``,
        ``sd_count``, ``pd_count``, ``orr_pct``, and ``dcr_pct``.

    Raises
    ------
    ValueError
        If ``patient_ids`` or ``categories`` lengths disagree with ``changes``,
        or if ``clamp_pct`` is non-finite or inverted.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(10)
    >>> best_change = np.sort(rng.normal(-18.0, 42.0, size=24))[::-1]
    >>> best_change = np.clip(best_change, -100.0, 95.0)
    >>> pids = [f"PT-{i + 1:02d}" for i in range(24)]
    >>> fig, ax = plt.subplots(figsize=(7.0, 3.6))
    >>> res = plt.bio.waterfall(
    ...     ax,
    ...     best_change,
    ...     patient_ids=pids,
    ...     title="Phase II Target Lesion Best Response",
    ...     xlabel="Patients (sorted by response)",
    ...     ylabel=r"Best tumor change ($\Delta D$, %)",
    ... )
    >>> fig.save("recist_waterfall.svg")
    """
    handle, axes_id = unwrap_axes(ax, required_method="add_waterfall")

    change_arr, resolved_ids, resolved_cats, _, _ = _extract_clinical_cohort(
        changes,
        data=data,
        patient_ids=patient_ids,
        categories=categories if categories is not None else responses,
        primary_name="changes",
        primary_cols=_WATERFALL_CHANGE_COLS,
        cat_cols=_WATERFALL_CAT_COLS,
        missing_col_hint="tumor-change",
        default_cats_none=True,
    )

    n = int(change_arr.size)
    if len(resolved_ids) != n:
        raise ValueError(
            f"patient_ids length ({len(resolved_ids)}) must match changes length ({n})"
        )
    if resolved_cats is not None and len(resolved_cats) != n:
        raise ValueError(
            f"categories length ({len(resolved_cats)}) must match changes length ({n})"
        )

    eff_clamp: tuple[float, float] | None = None
    if clamp_pct is not None:
        lo_c, hi_c = float(clamp_pct[0]), float(clamp_pct[1])
        if not (math.isfinite(lo_c) and math.isfinite(hi_c) and lo_c < hi_c):
            raise ValueError(
                f"clamp_pct must be finite (min_pct, max_pct) with min_pct < max_pct, got {clamp_pct!r}"
            )
        eff_clamp = (lo_c, hi_c)

    cmap = {str(k).strip().lower(): v for k, v in (colors or {}).items()}
    res = handle.add_waterfall(
        axes_id,
        resolved_ids,
        change_arr,
        responses=resolved_cats,
        sort_descending=bool(sort_descending),
        bar_width=float(bar_width),
        alpha=float(alpha),
        edgecolor=_coerce_color(edgecolor),
        edgewidth=float(edgewidth),
        pd_threshold=float(pd_threshold),
        pr_threshold=float(pr_threshold),
        show_thresholds=bool(recist_lines),
        show_zero_line=bool(show_zero_line),
        show_threshold_labels=bool(show_threshold_labels),
        show_patient_labels=(
            bool(show_patient_labels) if show_patient_labels is not None else None
        ),
        show_legend=bool(show_legend),
        clamp_pct=eff_clamp,
        cr_color=_coerce_color(
            cr_color
            if cr_color is not None
            else cmap.get("cr") or cmap.get("complete response")
        ),
        pr_color=_coerce_color(
            pr_color
            if pr_color is not None
            else cmap.get("pr") or cmap.get("partial response")
        ),
        sd_color=_coerce_color(
            sd_color
            if sd_color is not None
            else cmap.get("sd") or cmap.get("stable disease")
        ),
        pd_color=_coerce_color(
            pd_color
            if pd_color is not None
            else cmap.get("pd") or cmap.get("progressive disease")
        ),
        zorder=opt_int(zorder),
    )

    apply_axes_post(
        ax,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend=legend,
        legend_kw=legend_kw,
    )
    return {
        "sorted_indices": [int(i) for i in res["sorted_indices"]],
        "cr_count": int(res["cr_count"]),
        "pr_count": int(res["pr_count"]),
        "sd_count": int(res["sd_count"]),
        "pd_count": int(res["pd_count"]),
        "orr_pct": float(res["orr_pct"]),
        "dcr_pct": float(res["dcr_pct"]),
    }
