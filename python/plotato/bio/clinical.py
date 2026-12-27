"""Clinical oncology and structural biology plotting wrappers for Plotato.

Provides typed NumPy-, pandas-, and Polars-friendly wrappers around Plotato's
pure-Rust primitives (`add_waterfall`, `add_swimmer`, `add_oncoprint`,
`add_ramachandran`): :func:`waterfall`, :func:`swimmer`, :func:`oncoprint`,
and :func:`ramachandran`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from ..data import _get_column, _is_pandas_dataframe
from ..rc import rc
from ._common import (
    apply_axes_post,
    coerce_palette_color as _coerce_color,
    column_to_list,
    is_dark_axes,
    is_missing,
    is_pandas_series,
    is_tabular,
    opt_int,
    pandas_non_range_index_labels,
    pick_col,
    table_columns,
    to_bool_list,
    to_float_1d as _common_to_float_1d,
    to_str_list,
    to_str_opt_list,
    unwrap_axes,
    unwrap_container,
)

__all__ = [
    "OncoPrintResult",
    "RamachandranClass",
    "RamachandranResult",
    "RecistCode",
    "SwimmerEventDict",
    "SwimmerPatientDict",
    "SwimmerResult",
    "WaterfallResult",
    "oncoprint",
    "ramachandran",
    "swimmer",
    "waterfall",
]

RecistCode = Literal["CR", "PR", "SD", "PD"]
RamachandranClass = Literal["favored", "allowed", "outlier"]


class WaterfallResult(TypedDict):
    """Layout and response-rate summary dictionary returned by :func:`waterfall`.

    Attributes
    ----------
    sorted_indices : list of int
        Original patient indices ordered as displayed from left to right.
    cr_count : int
        Number of patients classified as Complete Response (CR).
    pr_count : int
        Number of patients classified as Partial Response (PR).
    sd_count : int
        Number of patients classified as Stable Disease (SD).
    pd_count : int
        Number of patients classified as Progressive Disease (PD).
    orr_pct : float
        Objective response rate percentage ``100 * (CR + PR) / N``.
    dcr_pct : float
        Disease control rate percentage ``100 * (CR + PR + SD) / N``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> changes = np.array([45.0, 24.0, 8.0, -12.0, -35.0, -62.0, -100.0])
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.waterfall(ax, changes)
    >>> assert res["orr_pct"] > 0.0 and len(res["sorted_indices"]) == 7
    """

    sorted_indices: list[int]
    cr_count: int
    pr_count: int
    sd_count: int
    pd_count: int
    orr_pct: float
    dcr_pct: float


class SwimmerEventDict(TypedDict, total=False):
    """Dictionary representation of a clinical milestone on a swimmer lane.

    Attributes
    ----------
    time : float
        Elapsed time along the patient's lane at which the milestone occurred.
    kind : str
        Event category determining marker shape/color (for example ``'CR'``,
        ``'PR'``, ``'PD'``, ``'response'``, or ``'ae'``).
    label : str or None
        Optional short text label rendered beside the milestone marker.

    Examples
    --------
    >>> import plotato as plt
    >>> events = {"P1": [{"time": 3.5, "kind": "PR", "label": "PR"}], "P2": [{"time": 6.0, "kind": "CR"}]}
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.swimmer(ax, [14.0, 18.5], patient_ids=["P1", "P2"], events=events)
    >>> assert res["max_end_time"] >= 18.5
    """

    time: float
    kind: str
    label: str | None


class SwimmerPatientDict(TypedDict, total=False):
    """Dictionary representation of a single patient timeline in :func:`swimmer`.

    Attributes
    ----------
    patient_id : str
        Patient display identifier shown on the y-axis.
    id : str
        Fallback alias for ``patient_id``.
    duration : float
        Non-negative total treatment or follow-up duration for the lane bar.
    start_time : float
        Optional timeline start offset (defaults to ``0.0``).
    cohort : str
        Treatment arm or cohort label controlling lane fill color.
    category : str
        Fallback alias for ``cohort``.
    ongoing : bool
        If ``True``, draws a right-pointing arrow indicating ongoing treatment.
    events : sequence of SwimmerEventDict or tuple
        Clinical milestones along this patient's lane as dicts or
        ``(time, kind[, label])`` tuples.

    Examples
    --------
    >>> import plotato as plt
    >>> records = [
    ...     {"patient_id": "PT-01", "duration": 16.0, "cohort": "Arm A", "ongoing": True, "events": [(4.0, "PR")]},
    ...     {"patient_id": "PT-02", "duration": 11.5, "cohort": "Arm B", "ongoing": False, "events": [(8.0, "PD")]},
    ... ]
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.swimmer(ax, records)
    >>> assert res["ongoing_count"] == 1
    """

    patient_id: str
    id: str
    duration: float
    start_time: float
    cohort: str
    category: str
    ongoing: bool
    events: Sequence[
        SwimmerEventDict | tuple[float, str] | tuple[float, str, str | None]
    ]


class SwimmerResult(TypedDict):
    """Layout summary dictionary returned by :func:`swimmer`.

    Attributes
    ----------
    sorted_indices : list of int
        Original patient indices ordered from bottom lane to top lane.
    cohorts : list of str
        Distinct cohort names in legend display order.
    ongoing_count : int
        Count of patients flagged as still on treatment (``ongoing=True``).
    max_end_time : float
        Maximum ``start_time + duration`` across all valid patient lanes.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.swimmer(
    ...     ax,
    ...     [14.2, 9.5, 19.0, 6.8],
    ...     patient_ids=["P1", "P2", "P3", "P4"],
    ...     ongoing=[True, False, True, False],
    ... )
    >>> assert res["ongoing_count"] == 2 and len(res["sorted_indices"]) == 4
    """

    sorted_indices: list[int]
    cohorts: list[str]
    ongoing_count: int
    max_end_time: float


class OncoPrintResult(TypedDict):
    """Ordering and alteration frequency summary returned by :func:`oncoprint`.

    Attributes
    ----------
    gene_order : list of int
        Original gene row indices in top-to-bottom display order.
    sample_order : list of int
        Original sample column indices in left-to-right memo-sorted order.
    gene_frequencies : list of float
        Fraction of altered samples in ``[0, 1]`` for each gene in display order.
    altered_sample_fraction : float
        Fraction of samples harboring at least one alteration across all genes.

    Examples
    --------
    >>> import plotato as plt
    >>> mat = {
    ...     "TP53": ["missense", "truncating", None, "missense", None],
    ...     "KRAS": ["missense", None, "amp", None, "missense"],
    ...     "CDKN2A": ["homdel", "homdel", None, None, None],
    ... }
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.oncoprint(ax, mat)
    >>> assert len(res["gene_order"]) == 3 and 0.0 <= res["altered_sample_fraction"] <= 1.0
    """

    gene_order: list[int]
    sample_order: list[int]
    gene_frequencies: list[float]
    altered_sample_fraction: float


class RamachandranResult(TypedDict):
    """Region-classification summary returned by :func:`ramachandran`.

    Attributes
    ----------
    favored_count : int
        Number of finite residues falling inside favored conformational basins.
    allowed_count : int
        Number of finite residues falling inside additionally allowed regions.
    outlier_count : int
        Number of finite residues falling outside allowed conformational regions.
    total_valid : int
        Total count of finite ``(phi, psi)`` residue angle pairs evaluated.
    favored_pct : float
        Percentage of valid residues in favored regions.
    allowed_pct : float
        Percentage of valid residues in allowed regions.
    outlier_pct : float
        Percentage of valid residues classified as conformational outliers.
    classifications : list of ('favored', 'allowed', 'outlier', or None)
        Per-residue classification aligned with input ``phi``/``psi`` order
        (``None`` for non-finite entries).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> phi = np.array([-62.0, -64.0, -125.0, -132.0, 58.0, 120.0])
    >>> psi = np.array([-42.0, -40.0, 132.0, 138.0, 42.0, -140.0])
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.ramachandran(ax, phi, psi)
    >>> assert res["total_valid"] == 6 and res["favored_count"] >= 4
    """

    favored_count: int
    allowed_count: int
    outlier_count: int
    total_valid: int
    favored_pct: float
    allowed_pct: float
    outlier_pct: float
    classifications: list[RamachandranClass | None]


_WATERFALL_CHANGE_COLS = (
    "change_pct",
    "changes",
    "change",
    "best_change",
    "pct_change",
    "tumor_change",
    "value",
)
_PATIENT_ID_COLS = (
    "patient_id",
    "patient",
    "subject_id",
    "subject",
    "sample_id",
    "sample",
    "id",
)
_WATERFALL_CAT_COLS = ("category", "categories", "response", "responses", "recist")
_SWIMMER_DURATION_COLS = ("duration", "durations", "time", "followup", "follow_up")
_SWIMMER_START_COLS = ("start_time", "start", "t0")
_SWIMMER_COHORT_COLS = ("category", "categories", "cohort", "arm", "group", "treatment")
_SWIMMER_ONGOING_COLS = ("ongoing", "on_treatment", "active", "continuing")
_EVENT_TIME_COLS = ("time", "event_time", "t", "day", "month")
_EVENT_KIND_COLS = ("kind", "event", "type", "event_type", "milestone")
_EVENT_LABEL_COLS = ("label", "text", "note")
_ONCOPRINT_GENE_COLS = ("gene", "genes", "gene_name", "hugo_symbol", "symbol")
_RAMA_PHI_COLS = ("phi", "phi_deg")
_RAMA_PSI_COLS = ("psi", "psi_deg")
_RAMA_LABEL_COLS = ("label", "residue", "resname", "id", "name")

# Offset slightly from dense canonical scatter centroids (-120, 130), (-63, -43), (60, 40)
# so basin letters remain unobstructed inside/beside each favored structural basin.
_RAMA_BASIN_LABELS: tuple[tuple[str, float, float], ...] = (
    (r"$\beta$", -146.0, 158.0),
    (r"$\alpha_R$", -104.0, -12.0),
    (r"$\alpha_L$", 60.0, 74.0),
)


def _to_float_1d(
    values: Any, *, data: Any = None, name: str = "values"
) -> NDArray[np.float64]:
    return _common_to_float_1d(values, data=data, name=name, blank_str_as_nan=True)


def _table_column_values(table: Any, col_name: str) -> list[Any]:
    return column_to_list(
        _get_column(unwrap_container(table, unwrap_pint=False), col_name)
    )


def _extract_clinical_cohort(
    primary: Any,
    *,
    data: Any,
    patient_ids: Any,
    categories: Any,
    primary_name: str,
    primary_cols: tuple[str, ...],
    cat_cols: tuple[str, ...],
    missing_col_hint: str,
    default_cats_none: bool = False,
) -> tuple[
    NDArray[np.float64], list[str], list[str | None] | None, Any, list[str] | None
]:
    """Resolve tabular, mapping, or vector ``(values, patient_ids, categories)`` inputs."""
    unwrapped = unwrap_container(primary, unwrap_pint=False)
    resolved_cats: list[str | None] | None = None

    if data is None and is_tabular(unwrapped):
        cols = table_columns(unwrapped)
        p_col = pick_col(cols, primary_cols)
        if p_col is None:
            raise ValueError(
                f"Could not infer {missing_col_hint} column from table columns {cols!r}; "
                f"pass data=df and {primary_name}='<column_name>'"
            )
        primary_arr = _to_float_1d(p_col, data=unwrapped, name=primary_name)
        n = int(primary_arr.size)
        if patient_ids is None:
            id_col = pick_col(cols, _PATIENT_ID_COLS)
            if id_col is not None:
                resolved_ids = to_str_list(id_col, data=unwrapped, prefix="P")
            else:
                resolved_ids = pandas_non_range_index_labels(unwrapped) or [
                    f"P{i + 1}" for i in range(n)
                ]
        else:
            resolved_ids = to_str_list(patient_ids, data=unwrapped, prefix="P")

        if categories is None:
            cat_col = pick_col(cols, cat_cols)
            if cat_col is not None:
                resolved_cats = to_str_opt_list(cat_col, data=unwrapped)
            elif not default_cats_none:
                resolved_cats = [None] * n
        else:
            resolved_cats = to_str_opt_list(categories, data=unwrapped)
        return primary_arr, resolved_ids, resolved_cats, unwrapped, cols

    if data is None and isinstance(unwrapped, Mapping):
        primary_arr = _to_float_1d(list(unwrapped.values()), name=primary_name)
        n = int(primary_arr.size)
        resolved_ids = (
            [str(k) for k in unwrapped]
            if patient_ids is None
            else to_str_list(patient_ids, prefix="P")
        )
        if categories is not None:
            resolved_cats = to_str_opt_list(categories)
        elif not default_cats_none:
            resolved_cats = [None] * n
        return primary_arr, resolved_ids, resolved_cats, None, None

    primary_arr = _to_float_1d(unwrapped, data=data, name=primary_name)
    n = int(primary_arr.size)
    if patient_ids is not None:
        resolved_ids = to_str_list(patient_ids, data=data, prefix="P")
    elif data is None and is_pandas_series(unwrapped):
        resolved_ids = pandas_non_range_index_labels(unwrapped) or [
            f"P{i + 1}" for i in range(n)
        ]
    else:
        resolved_ids = [f"P{i + 1}" for i in range(n)]
    if categories is not None:
        resolved_cats = to_str_opt_list(categories, data=data)
    elif not default_cats_none:
        resolved_cats = [None] * n
    return primary_arr, resolved_ids, resolved_cats, None, None


# ---------------------------------------------------------------------------
# 1. Waterfall Plot (Oncology RECIST)
# ---------------------------------------------------------------------------


def waterfall(
    ax: Any,
    changes: Any,
    *,
    patient_ids: Any = None,
    categories: Any = None,
    responses: Any = None,
    data: Any = None,
    recist_lines: bool = True,
    sort_descending: bool = True,
    bar_width: float = 0.78,
    alpha: float = 0.92,
    edgecolor: Any = None,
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
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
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


# ---------------------------------------------------------------------------
# 2. Swimmer Plot (Clinical Treatment Timelines)
# ---------------------------------------------------------------------------


def _normalize_single_event(ev: Any) -> dict[str, Any] | None:
    if ev is None:
        return None
    if isinstance(ev, Mapping):
        if "time" not in ev:
            raise ValueError("swimmer event dict requires 'time'")
        t_raw = ev["time"]
        if is_missing(t_raw):
            return None
        kind_raw = ev.get("kind", ev.get("event", ev.get("type")))
        if kind_raw is None:
            raise ValueError("swimmer event dict requires 'kind'")
        lbl = ev.get("label")
    elif isinstance(ev, (tuple, list)):
        if len(ev) not in (2, 3):
            raise ValueError(
                f"swimmer event tuple must have 2 or 3 items, got {len(ev)}"
            )
        t_raw, kind_raw = ev[0], ev[1]
        lbl = ev[2] if len(ev) == 3 else None
        if is_missing(t_raw):
            return None
    else:
        raise TypeError(f"Unsupported swimmer event specification: {type(ev).__name__}")

    out: dict[str, Any] = {"time": float(t_raw), "kind": str(kind_raw)}
    if not is_missing(lbl):
        lbl_s = str(lbl).strip()
        if lbl_s:
            out["label"] = lbl_s
    return out


def _normalize_event_list(raw_events: Any) -> list[dict[str, Any]]:
    if raw_events is None:
        return []
    return [
        norm
        for item in raw_events
        if (norm := _normalize_single_event(item)) is not None
    ]


def _group_events_by_patient(
    events: Any,
    patient_ids: Sequence[str],
) -> list[list[dict[str, Any]]]:
    """Normalize per-patient, mapping, or long-form table events aligned with ``patient_ids``."""
    n = len(patient_ids)
    if events is None or n == 0:
        return [[] for _ in range(n)]

    unwrapped = unwrap_container(events, unwrap_pint=False)

    if is_tabular(unwrapped):
        cols = table_columns(unwrapped)
        pid_col = pick_col(cols, _PATIENT_ID_COLS)
        time_col = pick_col(cols, _EVENT_TIME_COLS)
        kind_col = pick_col(cols, _EVENT_KIND_COLS)
        lbl_col = pick_col(cols, _EVENT_LABEL_COLS)
        if pid_col is None or time_col is None or kind_col is None:
            raise ValueError(
                f"Swimmer events table requires patient_id, time, and kind columns; found {cols!r}"
            )
        pids = _table_column_values(unwrapped, pid_col)
        times = _table_column_values(unwrapped, time_col)
        kinds = _table_column_values(unwrapped, kind_col)
        labels = (
            _table_column_values(unwrapped, lbl_col)
            if lbl_col is not None
            else [None] * len(pids)
        )
        by_pid: dict[str, list[dict[str, Any]]] = {}
        for p_raw, t_raw, k_raw, l_raw in zip(pids, times, kinds, labels):
            if is_missing(p_raw) or is_missing(t_raw) or is_missing(k_raw):
                continue
            ev_dict: dict[str, Any] = {"time": float(t_raw), "kind": str(k_raw)}
            if not is_missing(l_raw) and (ls := str(l_raw).strip()):
                ev_dict["label"] = ls
            by_pid.setdefault(str(p_raw).strip(), []).append(ev_dict)
        return [by_pid.get(pid, []) for pid in patient_ids]

    if isinstance(unwrapped, Mapping):
        str_map = {str(k): v for k, v in unwrapped.items()}
        return [_normalize_event_list(str_map.get(pid)) for pid in patient_ids]

    if not isinstance(unwrapped, Sequence) or isinstance(unwrapped, (str, bytes)):
        raise TypeError("events must be a sequence, mapping, or DataFrame")

    seq = list(unwrapped)
    if not seq:
        return [[] for _ in range(n)]

    if all(isinstance(item, Mapping) for item in seq) and any(
        any(k in item for k in _PATIENT_ID_COLS) for item in seq
    ):
        by_pid_seq: dict[str, list[dict[str, Any]]] = {}
        for item in seq:
            p_raw = next((item[k] for k in _PATIENT_ID_COLS if k in item), None)
            if is_missing(p_raw):
                continue
            if (norm := _normalize_single_event(item)) is not None:
                by_pid_seq.setdefault(str(p_raw).strip(), []).append(norm)
        return [by_pid_seq.get(pid, []) for pid in patient_ids]

    if n == 1 and (
        (isinstance(seq[0], Mapping) and "time" in seq[0])
        or (
            isinstance(seq[0], (tuple, list))
            and len(seq[0]) in (2, 3)
            and isinstance(seq[0][0], (int, float, np.number))
        )
    ):
        return [_normalize_event_list(seq)]

    if len(seq) != n:
        raise ValueError(
            f"events sequence length ({len(seq)}) must match number of patients ({n})"
        )
    return [_normalize_event_list(item) for item in seq]


def swimmer(
    ax: Any,
    durations: Any,
    *,
    patient_ids: Any = None,
    events: Any = None,
    ongoing: Any = None,
    categories: Any = None,
    start_times: Any = None,
    data: Any = None,
    sort_by_duration: bool = True,
    bar_height: float = 0.68,
    alpha: float = 0.86,
    edgewidth: float = 0.45,
    marker_size: float = 46.0,
    arrow_length_frac: float = 0.055,
    arrow_head_length: float = 6.8,
    arrow_head_width: float = 5.2,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    show_patient_labels: bool = True,
    show_legend: bool = True,
    time_unit: str = "months",
    zorder: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> SwimmerResult:
    """Plot a horizontal clinical swimmer timeline with milestones and ongoing arrows.

    Displays each patient's time on treatment as a horizontal bar colored by
    cohort or arm, overlaid with milestone event markers (such as CR, PR, PD,
    or adverse events) and right-pointing continuation arrows for patients still
    on therapy.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the swimmer lanes and milestones are drawn.
    durations : array-like, sequence of SwimmerPatientDict, Mapping, DataFrame, or str
        Patient treatment durations in any of these formats:

        - 1D numeric sequence/ndarray of non-negative durations.
        - Sequence of :class:`SwimmerPatientDict` mappings (each containing
          ``duration`` and optional ``patient_id``, ``start_time``, ``cohort``,
          ``ongoing``, and ``events``).
        - Mapping ``{patient_id: duration}``.
        - pandas/Polars DataFrame with a duration column (or column name when
          ``data`` is passed).
    patient_ids : sequence of str, str, or None, optional
        Patient identifiers aligned with ``durations`` or a column name in ``data``.
    events : sequence, Mapping, DataFrame, or None, optional
        Clinical milestones along patient lanes in any of these formats:
        ``{patient_id: [(time, kind[, label]), ...]}``, a per-patient nested
        sequence aligned with ``durations``, a list of event dicts containing
        ``patient_id``/``time``/``kind``, or a long-form pandas/Polars DataFrame
        with ``patient_id``, ``time``, and ``kind`` columns.
    ongoing : sequence of bool, str, or None, optional
        Boolean flag per patient (or column name in ``data``) indicating active
        ongoing treatment to render with a right-pointing arrow.
    categories : sequence of str, str, or None, optional
        Cohort or treatment-arm label per patient (or column name in ``data``)
        used to color horizontal lanes.
    start_times : array-like of float, str, or None, optional
        Optional per-patient start offset (defaults to ``0.0``) or column name
        in ``data``.
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container used to resolve string column names passed
        to ``durations``, ``patient_ids``, ``ongoing``, ``categories``, and
        ``start_times``.
    sort_by_duration : bool, default True
        Whether to sort patient lanes by duration from shortest to longest.
    bar_height : float, default 0.68
        Vertical thickness of each horizontal lane bar in row units ``(0, 1]``.
    alpha : float, default 0.86
        Fill opacity in ``[0, 1]`` for horizontal lane bars.
    edgewidth : float, default 0.45
        Outline stroke width in points around lane bars.
    marker_size : float, default 46.0
        Marker area in square points for clinical milestone symbols.
    arrow_length_frac : float, default 0.055
        Length of ongoing-treatment continuation arrows as a fraction of the
        maximum timeline span.
    arrow_head_length : float, default 6.8
        Arrowhead length in points for ongoing-treatment indicators.
    arrow_head_width : float, default 5.2
        Arrowhead width in points for ongoing-treatment indicators.
    colors : sequence of color-like or Mapping of str to color-like, optional
        Cohort lane color overrides either as a positional palette or a
        ``{cohort_name: color}`` dictionary.
    show_patient_labels : bool, default True
        Whether to display patient IDs along the y-axis.
    show_legend : bool, default True
        Whether to include cohort and milestone legend entries.
    time_unit : str, default 'months'
        Time unit displayed in the default x-axis label (for example ``'months'``
        or ``'weeks'``).
    zorder : int, optional
        Drawing layer order for the swimmer plot elements.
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
    SwimmerResult
        TypedDict containing ``sorted_indices``, ``cohorts``, ``ongoing_count``,
        and ``max_end_time``.

    Raises
    ------
    ValueError
        If auxiliary column lengths mismatch ``durations`` or required dict/table
        columns are missing.

    Examples
    --------
    >>> import plotato as plt
    >>> patients = [
    ...     {"patient_id": "PT-01", "duration": 21.5, "cohort": "Combo", "ongoing": True, "events": [(3.2, "PR"), (9.0, "CR")]},
    ...     {"patient_id": "PT-02", "duration": 16.0, "cohort": "Combo", "ongoing": True, "events": [(4.5, "PR")]},
    ...     {"patient_id": "PT-03", "duration": 12.8, "cohort": "Mono", "ongoing": False, "events": [(3.0, "PR"), (11.2, "PD")]},
    ...     {"patient_id": "PT-04", "duration": 9.4, "cohort": "Mono", "ongoing": False, "events": [(7.5, "PD")]},
    ...     {"patient_id": "PT-05", "duration": 18.2, "cohort": "Combo", "ongoing": True, "events": [(5.0, "PR")]},
    ... ]
    >>> fig, ax = plt.subplots(figsize=(6.8, 3.6))
    >>> res = plt.bio.swimmer(
    ...     ax,
    ...     patients,
    ...     time_unit="months",
    ...     title="Durable Clinical Responses on Study",
    ...     xlabel="Time on treatment ($t$, months)",
    ... )
    >>> fig.save("clinical_swimmer.svg")
    """
    handle, axes_id = unwrap_axes(ax, required_method="add_swimmer")

    unwrapped = unwrap_container(durations, unwrap_pint=False)
    patient_records: list[dict[str, Any]] = []

    if (
        data is None
        and isinstance(unwrapped, Sequence)
        and not isinstance(unwrapped, (str, bytes))
        and len(unwrapped) > 0
        and all(isinstance(item, Mapping) for item in unwrapped)
    ):
        for idx, item in enumerate(unwrapped):
            if "duration" not in item:
                raise ValueError(
                    f"swimmer patient dict at index {idx} requires 'duration'"
                )
            dur_raw = item["duration"]
            st_raw = item.get("start_time", 0.0)
            pid_raw = item.get("patient_id", item.get("id"))
            coh_raw = item.get("cohort", item.get("category"))
            ong_raw = item.get("ongoing", False)
            patient_records.append(
                {
                    "patient_id": f"P{idx + 1}"
                    if is_missing(pid_raw)
                    else str(pid_raw).strip() or f"P{idx + 1}",
                    "duration": float("nan") if is_missing(dur_raw) else float(dur_raw),
                    "start_time": 0.0 if is_missing(st_raw) else float(st_raw),
                    "cohort": "Cohort"
                    if is_missing(coh_raw)
                    else str(coh_raw).strip() or "Cohort",
                    "ongoing": False if is_missing(ong_raw) else bool(ong_raw),
                    "events": _normalize_event_list(item.get("events")),
                }
            )
    else:
        dur_arr, resolved_ids, resolved_cohorts, tab_obj, tab_cols = (
            _extract_clinical_cohort(
                unwrapped,
                data=data,
                patient_ids=patient_ids,
                categories=categories,
                primary_name="durations",
                primary_cols=_SWIMMER_DURATION_COLS,
                cat_cols=_SWIMMER_COHORT_COLS,
                missing_col_hint="duration",
                default_cats_none=False,
            )
        )
        n = int(dur_arr.size)
        assert resolved_cohorts is not None
        if tab_obj is not None and tab_cols is not None:
            ong_col = (
                pick_col(tab_cols, _SWIMMER_ONGOING_COLS) if ongoing is None else None
            )
            resolved_ongoing = (
                to_bool_list(ongoing if ongoing is not None else ong_col, data=tab_obj)
                if (ongoing is not None or ong_col is not None)
                else [False] * n
            )
            st_col = (
                pick_col(tab_cols, _SWIMMER_START_COLS) if start_times is None else None
            )
            st_arr = (
                _to_float_1d(
                    start_times if start_times is not None else st_col,
                    data=tab_obj,
                    name="start_times",
                )
                if (start_times is not None or st_col is not None)
                else np.zeros(n, dtype=np.float64)
            )
            events_src = (
                _table_column_values(tab_obj, "events")
                if events is None and "events" in tab_cols
                else events
            )
        else:
            src_data = None if isinstance(unwrapped, Mapping) and data is None else data
            resolved_ongoing = (
                to_bool_list(ongoing, data=src_data)
                if ongoing is not None
                else [False] * n
            )
            st_arr = (
                _to_float_1d(start_times, data=src_data, name="start_times")
                if start_times is not None
                else np.zeros(n, dtype=np.float64)
            )
            events_src = events

        for name_k, actual_len in (
            ("patient_ids", len(resolved_ids)),
            ("ongoing", len(resolved_ongoing)),
            ("categories", len(resolved_cohorts)),
            ("start_times", int(st_arr.size)),
        ):
            if actual_len != n:
                raise ValueError(
                    f"{name_k} length ({actual_len}) must match durations length ({n})"
                )

        grouped_events = _group_events_by_patient(events_src, resolved_ids)
        for idx in range(n):
            st_val = float(st_arr[idx])
            patient_records.append(
                {
                    "patient_id": resolved_ids[idx],
                    "duration": float(dur_arr[idx]),
                    "start_time": st_val if math.isfinite(st_val) else float("nan"),
                    "cohort": resolved_cohorts[idx] or "Cohort",
                    "ongoing": bool(resolved_ongoing[idx]),
                    "events": grouped_events[idx],
                }
            )

    eff_cohort_colors: list[str] | None = None
    if colors is not None:
        if isinstance(colors, Mapping):
            valid_records = [
                p
                for p in patient_records
                if math.isfinite(p["duration"])
                and p["duration"] >= 0.0
                and math.isfinite(p["start_time"])
            ]
            if sort_by_duration:
                valid_records.sort(key=lambda p: p["duration"])
            seen_cohorts = list(dict.fromkeys(p["cohort"] for p in valid_records))
            fallback = list(rc["cycle"]) or ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
            eff_cohort_colors = [
                (_coerce_color(colors.get(cname)) or str(fallback[i % len(fallback)]))
                for i, cname in enumerate(seen_cohorts)
            ]
        else:
            eff_cohort_colors = [
                c for raw_c in colors if (c := _coerce_color(raw_c)) is not None
            ] or None

    res = handle.add_swimmer(
        axes_id,
        patient_records,
        sort_by_duration=bool(sort_by_duration),
        bar_height=float(bar_height),
        alpha=float(alpha),
        edgewidth=float(edgewidth),
        marker_size=float(marker_size),
        arrow_length_frac=float(arrow_length_frac),
        arrow_head_length=float(arrow_head_length),
        arrow_head_width=float(arrow_head_width),
        cohort_colors=eff_cohort_colors,
        show_patient_labels=bool(show_patient_labels),
        show_legend=bool(show_legend),
        time_unit=str(time_unit),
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
        "cohorts": [str(c) for c in res["cohorts"]],
        "ongoing_count": int(res["ongoing_count"]),
        "max_end_time": float(res["max_end_time"]),
    }


# ---------------------------------------------------------------------------
# 3. OncoPrint / Comutation Matrix
# ---------------------------------------------------------------------------


def _normalize_oncoprint_cell(cell: Any) -> str | list[str] | None:
    if is_missing(cell):
        return None
    if isinstance(cell, str):
        return cell.strip() or None
    if isinstance(cell, (bytes, bytearray)):
        return cell.decode("utf-8").strip() or None
    if isinstance(cell, np.ndarray):
        items = cell.ravel().tolist()
    elif isinstance(cell, Iterable):
        items = list(cell)
    else:
        return str(cell).strip() or None
    tokens = [str(x).strip() for x in items if not is_missing(x) and str(x).strip()]
    return tokens or None


def oncoprint(
    ax: Any,
    alterations: Any,
    *,
    genes: Sequence[str] | Any = None,
    samples: Sequence[str] | Any = None,
    sort_genes_by_freq: bool = True,
    sort_samples_memo: bool = True,
    col_gap: float = 0.14,
    row_gap: float = 0.18,
    mutation_height_frac: float = 0.42,
    background_color: Any = None,
    show_frequency_labels: bool = True,
    frequency_fontsize: float = 8.2,
    show_sample_labels: bool = False,
    show_legend: bool = True,
    colors: Mapping[str, Any] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> OncoPrintResult:
    """Plot a cBioPortal-style OncoPrint / comutation genomic alteration matrix.

    Renders a multi-layer gene-by-sample alteration grid supporting co-occurring
    copy-number alterations (amplification, deep deletion) and layered mutation
    glyphs (missense, truncating, splice, inframe, fusion), with automatic
    frequency sorting and memo-sort sample ordering.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the OncoPrint grid is drawn.
    alterations : 2D sequence, 2D ndarray, Mapping, or DataFrame
        Gene-by-sample alteration matrix in any of these formats:

        - 2D sequence or 2D NumPy array of shape ``(n_genes, n_samples)`` where
          each cell is ``None``/empty, a single alteration string (for example
          ``'missense'``, ``'truncating'``, ``'amp'``, ``'homdel'``), a
          semicolon-delimited string, or a list of co-occurring alteration strings.
        - Mapping ``{gene: [sample_cells...]}`` or nested
          ``{gene: {sample_id: cell}}``.
        - pandas or Polars DataFrame with sample columns and either a gene name
          column (``'gene'``, ``'hugo_symbol'``, ``'symbol'``) or pandas index.
    genes : sequence of str, optional
        Explicit gene labels along the y-axis (length ``n_genes``). Inferred
        from mapping keys, DataFrame gene column/index, or generated as
        ``Gene1``, ``Gene2``, ... when omitted.
    samples : sequence of str, optional
        Explicit sample identifiers along the x-axis (length ``n_samples``).
        Inferred from nested mapping keys or DataFrame columns when omitted.
    sort_genes_by_freq : bool, default True
        Whether to sort gene rows from highest to lowest alteration frequency.
    sort_samples_memo : bool, default True
        Whether to apply mutual-exclusivity (memo) sorting across sample columns.
    col_gap : float, default 0.14
        Horizontal gap between adjacent sample columns in cell-width units.
    row_gap : float, default 0.18
        Vertical gap between adjacent gene rows in cell-height units.
    mutation_height_frac : float, default 0.42
        Vertical height of central point-mutation glyphs relative to full-height
        copy-number alteration bars.
    background_color : color-like or None, optional
        Fill color for unaltered background tiles (hex string, named CSS color,
        or RGB/RGBA tuple).
    show_frequency_labels : bool, default True
        Whether to print each gene's percent-altered frequency beside the grid.
    frequency_fontsize : float, default 8.2
        Font size in points for per-gene alteration frequency percentages.
    show_sample_labels : bool, default False
        Whether to display individual sample labels along the x-axis.
    show_legend : bool, default True
        Whether to add the alteration-type legend automatically.
    colors : Mapping of str to color-like, optional
        Custom color mapping keyed by alteration type name (for example
        ``{"missense": "#009E73", "amp": "#D55E00"}``).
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
    OncoPrintResult
        TypedDict containing ``gene_order``, ``sample_order``,
        ``gene_frequencies``, and ``altered_sample_fraction``.

    Raises
    ------
    ValueError
        If rows have ragged column counts or ``genes``/``samples`` lengths do
        not match ``alterations``.
    TypeError
        If ``alterations`` is not a 2D sequence, ndarray, Mapping, or DataFrame.

    Examples
    --------
    >>> import plotato as plt
    >>> cohort = {
    ...     "TP53": ["missense", "truncating", ["missense", "homdel"], "missense", None, "truncating", None, "missense"],
    ...     "KRAS": ["missense", "missense", None, ["amp", "missense"], "missense", None, None, None],
    ...     "PIK3CA": [None, "amp", "missense", None, "amp", None, "missense", None],
    ...     "CDKN2A": ["homdel", None, "homdel", None, None, "truncating", None, None],
    ... }
    >>> samples = [f"TCGA-{i + 1:02d}" for i in range(8)]
    >>> fig, ax = plt.subplots(figsize=(7.2, 3.2))
    >>> res = plt.bio.oncoprint(
    ...     ax,
    ...     cohort,
    ...     samples=samples,
    ...     show_sample_labels=True,
    ...     title="Driver Alteration Landscape (OncoPrint)",
    ... )
    >>> fig.save("oncoprint_drivers.svg")
    """
    handle, axes_id = unwrap_axes(ax, required_method="add_oncoprint")
    unwrapped = unwrap_container(alterations, unwrap_pint=False)

    if is_tabular(unwrapped):
        cols = table_columns(unwrapped)
        gene_col = pick_col(cols, _ONCOPRINT_GENE_COLS) if genes is None else None
        if gene_col is not None:
            resolved_genes = to_str_list(gene_col, data=unwrapped, prefix="Gene")
            sample_cols = [c for c in cols if c != gene_col]
        else:
            sample_cols = cols
            if genes is not None:
                resolved_genes = to_str_list(genes, prefix="Gene")
            elif _is_pandas_dataframe(unwrapped):
                resolved_genes = pandas_non_range_index_labels(unwrapped) or [
                    f"Gene{i + 1}" for i in range(len(unwrapped))
                ]
            else:
                n_rows = int(
                    getattr(unwrapped, "height", getattr(unwrapped, "num_rows", 0))
                )
                resolved_genes = [f"Gene{i + 1}" for i in range(n_rows)]

        resolved_samples = (
            to_str_list(samples, prefix="S")
            if samples is not None
            else [str(c) for c in sample_cols]
        )
        col_lists = [_table_column_values(unwrapped, c) for c in sample_cols]
        matrix = [
            [
                _normalize_oncoprint_cell(col_lists[s][g])
                for s in range(len(sample_cols))
            ]
            for g in range(len(resolved_genes))
        ]
    elif isinstance(unwrapped, Mapping):
        resolved_genes = (
            to_str_list(genes, prefix="Gene")
            if genes is not None
            else [str(k) for k in unwrapped]
        )
        values = list(unwrapped.values())
        if values and all(isinstance(v, Mapping) for v in values):
            resolved_samples = (
                to_str_list(samples, prefix="S")
                if samples is not None
                else list(dict.fromkeys(str(sk) for rm in values for sk in rm))
            )
            matrix = [
                [
                    _normalize_oncoprint_cell(
                        {str(k): v for k, v in rm.items()}.get(sname)
                    )
                    for sname in resolved_samples
                ]
                for rm in values
            ]
        else:
            matrix = [
                [_normalize_oncoprint_cell(c) for c in column_to_list(row)]
                for row in values
            ]
            n_cols = len(matrix[0]) if matrix else 0
            resolved_samples = (
                to_str_list(samples, prefix="S")
                if samples is not None
                else [f"S{i + 1}" for i in range(n_cols)]
            )
    else:
        if isinstance(unwrapped, np.ndarray):
            if unwrapped.ndim == 0 or unwrapped.size == 0:
                rows_raw: list[list[Any]] = []
            elif unwrapped.ndim == 2:
                rows_raw = unwrapped.tolist()
            else:
                raise ValueError(
                    f"alterations ndarray must be 2D, got ndim={unwrapped.ndim}"
                )
        elif isinstance(unwrapped, Sequence) and not isinstance(
            unwrapped, (str, bytes)
        ):
            rows_raw = [
                row if isinstance(row, list) else column_to_list(row)
                for row in unwrapped
            ]
        else:
            raise TypeError(
                f"alterations must be a 2D sequence, ndarray, Mapping, or DataFrame, got {type(alterations).__name__}"
            )

        matrix = [[_normalize_oncoprint_cell(c) for c in row] for row in rows_raw]
        n_rows = len(matrix)
        n_cols = len(matrix[0]) if n_rows > 0 else 0
        resolved_genes = (
            to_str_list(genes, prefix="Gene")
            if genes is not None
            else [f"Gene{i + 1}" for i in range(n_rows)]
        )
        resolved_samples = (
            to_str_list(samples, prefix="S")
            if samples is not None
            else [f"S{i + 1}" for i in range(n_cols)]
        )

    if matrix:
        expected_cols = len(matrix[0])
        for g_idx, row in enumerate(matrix):
            if len(row) != expected_cols:
                raise ValueError(
                    f"alterations row {g_idx} length ({len(row)}) != expected column count ({expected_cols})"
                )
        if expected_cols > 0 and len(resolved_samples) != expected_cols:
            raise ValueError(
                f"samples length ({len(resolved_samples)}) != alteration column count ({expected_cols})"
            )
    if len(resolved_genes) != len(matrix):
        raise ValueError(
            f"genes length ({len(resolved_genes)}) != alteration row count ({len(matrix)})"
        )

    eff_custom_colors = (
        {str(k): c for k, v in colors.items() if (c := _coerce_color(v)) is not None}
        or None
        if colors is not None
        else None
    )

    res = handle.add_oncoprint(
        axes_id,
        resolved_genes,
        resolved_samples if matrix and len(matrix[0]) > 0 else [],
        matrix,
        sort_genes_by_freq=bool(sort_genes_by_freq),
        sort_samples_memo=bool(sort_samples_memo),
        col_gap=float(col_gap),
        row_gap=float(row_gap),
        mutation_height_frac=float(mutation_height_frac),
        background_color=_coerce_color(background_color),
        show_frequency_labels=bool(show_frequency_labels),
        frequency_fontsize=float(frequency_fontsize),
        show_sample_labels=bool(show_sample_labels),
        show_legend=bool(show_legend),
        custom_colors=eff_custom_colors,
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
        "gene_order": [int(i) for i in res["gene_order"]],
        "sample_order": [int(i) for i in res["sample_order"]],
        "gene_frequencies": [float(f) for f in res["gene_frequencies"]],
        "altered_sample_fraction": float(res["altered_sample_fraction"]),
    }


# ---------------------------------------------------------------------------
# 4. Ramachandran Plot (Protein Backbone Torsion Angles)
# ---------------------------------------------------------------------------


def _emit_ramachandran_region_labels(
    handle: Any,
    axes_id: int,
    *,
    dark: bool,
) -> None:
    """Place crisp, haloed basin labels above scatter dots and offset from dense centroids."""
    lbl_color = "#ebf8ff" if dark else "#1a365d"
    bbox_fc = "#0f172ae6" if dark else "#ffffffe6"
    bbox_ec = "#63b3ed66" if dark else "#2b6cb055"
    for text, lx, ly in _RAMA_BASIN_LABELS:
        handle.add_annotation(
            axes_id,
            text,
            lx,
            ly,
            color=lbl_color,
            font_size=10.5,
            align="center",
            valign="center",
            font_weight="bold",
            bbox_facecolor=bbox_fc,
            bbox_edgecolor=bbox_ec,
            bbox_pad=2.2,
        )


def ramachandran(
    ax: Any,
    phi: Any,
    psi: Any = None,
    *,
    labels: Any = None,
    data: Any = None,
    show_regions: bool = True,
    highlight_outliers: bool = True,
    favored_region_color: Any = None,
    favored_region_alpha: float = 0.36,
    allowed_region_color: Any = None,
    allowed_region_alpha: float = 0.20,
    favored_point_color: Any = None,
    allowed_point_color: Any = None,
    outlier_point_color: Any = None,
    marker_size: float = 18.0,
    outlier_marker_size: float | None = None,
    point_alpha: float = 0.82,
    show_crosshairs: bool = True,
    show_region_labels: bool | None = None,
    label_outliers: bool | None = None,
    show_legend: bool = True,
    zorder: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> RamachandranResult:
    r"""Plot protein backbone torsion angles ``($\phi$, $\psi$)`` onto ``ax``.

    Overlays residue ``(phi, psi)`` coordinates in degrees on ``[-180, 180]``
    against canonical favored and additionally allowed conformational regions
    (beta-sheet, right-handed alpha-helix, and left-handed alpha-helix),
    classifying and optionally labeling conformational outliers.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the Ramachandran regions and residues are drawn.
    phi : array-like of float, 2D ndarray, DataFrame, or str
        Backbone torsion angles :math:`\phi` in degrees (length ``N``), a 2D
        array of shape ``(N, 2)`` containing ``(phi, psi)`` pairs when ``psi``
        is ``None``, a pandas/Polars DataFrame with ``phi`` and ``psi`` columns,
        or a column name in ``data``.
    psi : array-like of float, str, or None, optional
        Backbone torsion angles :math:`\psi` in degrees aligned with ``phi``
        (or column name in ``data``). Required unless ``phi`` is a DataFrame or
        ``(N, 2)`` array.
    labels : sequence of str, str, or None, optional
        Optional residue identifiers (for example ``'Gly42'``, ``'Ala108'``) or
        column name in ``data`` used when annotating conformational outliers.
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container from which string column names passed to
        ``phi``, ``psi``, and ``labels`` are extracted.
    show_regions : bool, default True
        Whether to draw shaded favored and allowed conformational density basins.
    highlight_outliers : bool, default True
        Whether to visually enlarge, recolor, and label residues falling outside
        allowed conformational regions.
    favored_region_color : color-like or None, optional
        Fill color for favored conformational basins (hex, named color, or RGB/RGBA).
    favored_region_alpha : float, default 0.36
        Fill opacity in ``[0, 1]`` for favored basins when ``show_regions=True``.
    allowed_region_color : color-like or None, optional
        Fill color for additionally allowed conformational basins (hex, named
        color, or RGB/RGBA).
    allowed_region_alpha : float, default 0.20
        Fill opacity in ``[0, 1]`` for allowed basins when ``show_regions=True``.
    favored_point_color : color-like or None, optional
        Scatter color for residues inside favored regions (hex, named, or RGB/RGBA).
    allowed_point_color : color-like or None, optional
        Scatter color for residues inside allowed regions (hex, named, or RGB/RGBA).
    outlier_point_color : color-like or None, optional
        Scatter color for conformational outliers (hex, named, or RGB/RGBA).
    marker_size : float, default 18.0
        Marker area in square points for favored and allowed residues.
    outlier_marker_size : float, optional
        Marker area in square points for outlier residues (defaults to ``32.0``
        when ``highlight_outliers=True``, else ``marker_size``).
    point_alpha : float, default 0.82
        Scatter marker opacity in ``[0, 1]``.
    show_crosshairs : bool, default True
        Whether to draw subtle dashed reference axes at ``phi = 0`` and ``psi = 0``.
    show_region_labels : bool or None, optional
        Whether to annotate the ``beta``, ``alpha_R``, and ``alpha_L`` basins.
        Defaults to ``show_regions``.
    label_outliers : bool or None, optional
        Whether to annotate outlier points using ``labels``. Defaults to
        ``highlight_outliers``.
    show_legend : bool, default True
        Whether to show a legend distinguishing favored, allowed, and outlier residues.
    zorder : int, optional
        Drawing layer order for the Ramachandran layers.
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
    RamachandranResult
        TypedDict containing ``favored_count``, ``allowed_count``, ``outlier_count``,
        ``total_valid``, ``favored_pct``, ``allowed_pct``, ``outlier_pct``, and
        per-residue ``classifications``.

    Raises
    ------
    ValueError
        If ``psi`` is omitted for 1D ``phi``, array lengths mismatch, or a 2D
        ``phi`` array does not have shape ``(N, 2)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(8)
    >>> phi = np.concatenate([
    ...     rng.normal(-63.0, 10.0, 45),
    ...     rng.normal(-122.0, 16.0, 35),
    ...     rng.normal(58.0, 9.0, 8),
    ...     np.array([115.0, -25.0]),
    ... ])
    >>> psi = np.concatenate([
    ...     rng.normal(-42.0, 10.0, 45),
    ...     rng.normal(135.0, 16.0, 35),
    ...     rng.normal(40.0, 9.0, 8),
    ...     np.array([-135.0, 155.0]),
    ... ])
    >>> res_labels = [f"Res{i + 1}" for i in range(phi.size)]
    >>> fig, ax = plt.subplots(figsize=(4.8, 4.8))
    >>> res = plt.bio.ramachandran(
    ...     ax,
    ...     phi,
    ...     psi,
    ...     labels=res_labels,
    ...     title="Kinase Domain Backbone Geometry",
    ...     xlabel=r"Torsion angle ($\phi$, deg)",
    ...     ylabel=r"Torsion angle ($\psi$, deg)",
    ... )
    >>> fig.save("ramachandran_kinase.svg")
    """
    handle, axes_id = unwrap_axes(ax, required_method="add_ramachandran")

    unwrapped_phi = unwrap_container(phi, unwrap_pint=False)
    resolved_labels: list[str | None] | None = None

    if psi is None and data is None and is_tabular(unwrapped_phi):
        cols = table_columns(unwrapped_phi)
        phi_col = pick_col(cols, _RAMA_PHI_COLS)
        psi_col = pick_col(cols, _RAMA_PSI_COLS)
        if phi_col is None or psi_col is None:
            raise ValueError(
                f"Could not infer 'phi' and 'psi' columns from table columns {cols!r}"
            )
        phi_arr = _to_float_1d(phi_col, data=unwrapped_phi, name="phi")
        psi_arr = _to_float_1d(psi_col, data=unwrapped_phi, name="psi")
        lbl_src = labels if labels is not None else pick_col(cols, _RAMA_LABEL_COLS)
        if lbl_src is not None:
            resolved_labels = to_str_opt_list(lbl_src, data=unwrapped_phi)
    elif (
        psi is None
        and isinstance(unwrapped_phi, np.ndarray)
        and unwrapped_phi.ndim == 2
    ):
        if unwrapped_phi.shape[1] != 2:
            raise ValueError(
                f"2D phi array must have shape (N, 2), got {unwrapped_phi.shape}"
            )
        phi_arr = np.ascontiguousarray(unwrapped_phi[:, 0], dtype=np.float64)
        psi_arr = np.ascontiguousarray(unwrapped_phi[:, 1], dtype=np.float64)
        if labels is not None:
            resolved_labels = to_str_opt_list(labels, data=data)
    else:
        if psi is None:
            raise ValueError("'psi' must be provided when 'phi' is 1D")
        phi_arr = _to_float_1d(unwrapped_phi, data=data, name="phi")
        psi_arr = _to_float_1d(psi, data=data, name="psi")
        if labels is not None:
            resolved_labels = to_str_opt_list(labels, data=data)

    if phi_arr.size != psi_arr.size:
        raise ValueError(
            f"phi length ({phi_arr.size}) must match psi length ({psi_arr.size})"
        )
    if resolved_labels is not None and len(resolved_labels) != phi_arr.size:
        raise ValueError(
            f"labels length ({len(resolved_labels)}) must match phi length ({phi_arr.size})"
        )

    eff_marker_size = float(marker_size)
    dark = is_dark_axes(ax)
    if highlight_outliers:
        eff_outlier_size = (
            32.0 if outlier_marker_size is None else float(outlier_marker_size)
        )
        eff_label_outliers = True if label_outliers is None else bool(label_outliers)
        eff_outlier_color = _coerce_color(outlier_point_color)
    else:
        eff_outlier_size = (
            eff_marker_size
            if outlier_marker_size is None
            else float(outlier_marker_size)
        )
        eff_label_outliers = False if label_outliers is None else bool(label_outliers)
        eff_outlier_color = _coerce_color(
            outlier_point_color
            if outlier_point_color is not None
            else favored_point_color
        ) or ("#90cdf4" if dark else "#1e3a5f")

    eff_show_region_labels = (
        bool(show_regions) if show_region_labels is None else bool(show_region_labels)
    )

    res = handle.add_ramachandran(
        axes_id,
        phi_arr,
        psi_arr,
        labels=resolved_labels,
        favored_region_color=_coerce_color(favored_region_color),
        favored_region_alpha=float(favored_region_alpha) if show_regions else 0.0,
        allowed_region_color=_coerce_color(allowed_region_color),
        allowed_region_alpha=float(allowed_region_alpha) if show_regions else 0.0,
        favored_point_color=_coerce_color(favored_point_color),
        allowed_point_color=_coerce_color(allowed_point_color),
        outlier_point_color=eff_outlier_color,
        marker_size=eff_marker_size,
        outlier_marker_size=eff_outlier_size,
        point_alpha=float(point_alpha),
        show_crosshairs=bool(show_crosshairs),
        show_region_labels=False,
        label_outliers=eff_label_outliers,
        show_legend=bool(show_legend),
        zorder=opt_int(zorder),
    )

    if eff_show_region_labels:
        _emit_ramachandran_region_labels(handle, axes_id, dark=dark)

    apply_axes_post(
        ax,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend=legend,
        legend_kw=legend_kw,
    )
    return {
        "favored_count": int(res["favored_count"]),
        "allowed_count": int(res["allowed_count"]),
        "outlier_count": int(res["outlier_count"]),
        "total_valid": int(res["total_valid"]),
        "favored_pct": float(res["favored_pct"]),
        "allowed_pct": float(res["allowed_pct"]),
        "outlier_pct": float(res["outlier_pct"]),
        "classifications": list(res["classifications"]),
    }
