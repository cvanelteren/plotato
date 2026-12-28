"""Clinical swimmer plot and event timeline normalization helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from .._typing import ArrayLike, DataContainer, DataKeyOrArray, GuidePlacement

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np

from ..rc import rc
from ._clinical_common import (
    _EVENT_KIND_COLS,
    _EVENT_LABEL_COLS,
    _EVENT_TIME_COLS,
    _PATIENT_ID_COLS,
    _SWIMMER_COHORT_COLS,
    _SWIMMER_DURATION_COLS,
    _SWIMMER_ONGOING_COLS,
    _SWIMMER_START_COLS,
    SwimmerResult,
    _extract_clinical_cohort,
    _table_column_values,
    _to_float_1d,
)
from ._common import (
    apply_axes_post,
    is_missing,
    is_tabular,
    opt_int,
    pick_col,
    table_columns,
    to_bool_list,
    unwrap_axes,
    unwrap_container,
)
from ._common import (
    coerce_palette_color as _coerce_color,
)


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
    events: ArrayLike,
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
    ax: Axes,
    durations: Any,
    *,
    patient_ids: Any = None,
    events: DataKeyOrArray | None = None,
    ongoing: Any = None,
    categories: Any = None,
    start_times: Any = None,
    data: ArrayLike | DataContainer | None = None,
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
    legend: GuidePlacement | None = None,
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
