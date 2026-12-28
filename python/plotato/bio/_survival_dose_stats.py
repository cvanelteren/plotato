"""Kaplan-Meier cohort extraction and standalone biostatistics estimators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from .._typing import ArrayLike, DataContainer, DataKeyOrArray

import numpy as np

from .. import _plotato as _native
from ..data import _get_column, _to_numpy_1d
from ._survival_dose_types import (
    HillFitResult,
    _clean_survival_pair,
    _coerce_color_str,
    _coerce_events_and_mask,
    _coerce_float_1d,
    _is_tabular,
    _ordered_group_indices,
    _resolve_label_override,
    _resolve_per_group_mapping,
)


def _is_km_group_sequence(obj: Any) -> bool:
    if isinstance(obj, (str, bytes, Mapping)) or _is_tabular(obj):
        return False
    if not isinstance(obj, Sequence) or not obj:
        return False
    first = obj[0]
    if isinstance(first, Mapping):
        return ("times" in first or "time" in first) and (
            "events" in first or "event" in first
        )
    return (
        isinstance(first, Sequence)
        and not isinstance(first, (str, bytes))
        and len(first) in (3, 4)
        and isinstance(first[0], (str, int, np.integer))
    )


def _is_km_group_mapping(obj: Any) -> bool:
    if not isinstance(obj, Mapping) or not obj:
        return False
    first_val = next(iter(obj.values()))
    if isinstance(first_val, Mapping):
        return ("times" in first_val or "time" in first_val) and (
            "events" in first_val or "event" in first_val
        )
    return (
        isinstance(first_val, Sequence)
        and not isinstance(first_val, (str, bytes))
        and len(first_val) in (2, 3)
    )


def _extract_km_groups(
    pos_args: tuple[Any, ...],
    *,
    data: DataContainer | None = None,
    time: Any = None,
    event: Any = None,
    group: Any = None,
    groups: DataKeyOrArray | None = None,
    label: str | None = None,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    if groups is not None:
        return _parse_km_groups_container(groups, labels=labels, colors=colors)

    if data is not None:
        t_col = (
            time if time is not None else (pos_args[0] if len(pos_args) >= 1 else None)
        )
        e_col = (
            event
            if event is not None
            else (pos_args[1] if len(pos_args) >= 2 else None)
        )
        g_col = (
            group
            if group is not None
            else (pos_args[2] if len(pos_args) >= 3 else None)
        )
        if t_col is None or e_col is None:
            raise ValueError(
                "kaplan_meier() requires both `time` and `event` when `data` is given"
            )
        return _build_km_groups_from_vectors(
            _get_column(data, t_col) if isinstance(t_col, str) else t_col,
            _get_column(data, e_col) if isinstance(e_col, str) else e_col,
            _get_column(data, g_col) if isinstance(g_col, str) else g_col,
            label=label,
            labels=labels,
            colors=colors,
        )

    if pos_args:
        first = pos_args[0]
        if _is_km_group_sequence(first) or _is_km_group_mapping(first):
            return _parse_km_groups_container(first, labels=labels, colors=colors)
        if _is_tabular(first) or (
            isinstance(first, Mapping)
            and (
                isinstance(time, str)
                or (len(pos_args) >= 2 and isinstance(pos_args[1], str))
            )
        ):
            t_col = (
                time
                if time is not None
                else (pos_args[1] if len(pos_args) >= 2 else None)
            )
            e_col = (
                event
                if event is not None
                else (pos_args[2] if len(pos_args) >= 3 else None)
            )
            g_col = (
                group
                if group is not None
                else (pos_args[3] if len(pos_args) >= 4 else None)
            )
            if t_col is None or e_col is None:
                raise ValueError(
                    "kaplan_meier() requires `time` and `event` columns for tabular data"
                )
            return _build_km_groups_from_vectors(
                _get_column(first, t_col) if isinstance(t_col, str) else t_col,
                _get_column(first, e_col) if isinstance(e_col, str) else e_col,
                _get_column(first, g_col) if isinstance(g_col, str) else g_col,
                label=label,
                labels=labels,
                colors=colors,
            )

        t_raw = time if time is not None else first
        e_raw = (
            event
            if event is not None
            else (pos_args[1] if len(pos_args) >= 2 else None)
        )
        g_raw = (
            group
            if group is not None
            else (pos_args[2] if len(pos_args) >= 3 else None)
        )
        if e_raw is None:
            raise ValueError(
                "kaplan_meier() requires `event` indicators alongside `time`"
            )
        return _build_km_groups_from_vectors(
            t_raw, e_raw, g_raw, label=label, labels=labels, colors=colors
        )

    if time is not None and event is not None:
        return _build_km_groups_from_vectors(
            time, event, group, label=label, labels=labels, colors=colors
        )
    raise ValueError(
        "kaplan_meier() requires survival data: pass (times, events), "
        "a DataFrame with time/event/group columns, or a sequence of groups"
    )


def _parse_km_groups_container(
    container: Any,
    *,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    items: list[tuple[Any, Any, Any, Any]] = []
    if isinstance(container, Mapping):
        for key, val in container.items():
            if isinstance(val, Mapping):
                t = val["times"] if "times" in val else val.get("time")
                e = val["events"] if "events" in val else val.get("event")
                items.append(
                    (key, val.get("label", str(key)), (t, e), val.get("color"))
                )
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                if len(val) not in (2, 3):
                    raise ValueError(
                        f"group mapping entry {key!r} must be (times, events[, color])"
                    )
                items.append(
                    (key, str(key), (val[0], val[1]), val[2] if len(val) == 3 else None)
                )
            else:
                raise TypeError(f"invalid group entry for key {key!r}")
    elif isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
        for idx, entry in enumerate(container):
            if isinstance(entry, Mapping):
                lbl = entry.get("label") or f"Group {idx + 1}"
                t = entry["times"] if "times" in entry else entry.get("time")
                e = entry["events"] if "events" in entry else entry.get("event")
                if t is None or e is None:
                    raise ValueError(
                        f"KM group dict at index {idx} requires 'times' and 'events'"
                    )
                items.append((lbl, lbl, (t, e), entry.get("color")))
            elif (
                isinstance(entry, Sequence)
                and not isinstance(entry, (str, bytes))
                and len(entry) in (3, 4)
            ):
                lbl = str(entry[0])
                items.append(
                    (
                        lbl,
                        lbl,
                        (entry[1], entry[2]),
                        entry[3] if len(entry) == 4 else None,
                    )
                )
            else:
                raise ValueError(
                    f"invalid KM group at index {idx}: expected dict or (label, times, events[, color])"
                )
    else:
        raise TypeError("groups must be a sequence or mapping")

    if not items:
        raise ValueError("kaplan_meier() requires at least one survival group")

    n_groups = len(items)
    parsed: list[dict[str, Any]] = []
    for idx, (raw_key, base_lbl, (t_raw, e_raw), entry_col) in enumerate(items):
        lbl = _resolve_label_override(labels, idx, raw_key, str(base_lbl))
        t_clean, e_clean = _clean_survival_pair(t_raw, e_raw, label=lbl)
        col_val = (
            entry_col
            if entry_col is not None
            else _resolve_per_group_mapping(colors, idx, raw_key, lbl, n_groups)
        )
        parsed.append(
            {
                "label": lbl,
                "times": t_clean,
                "events": e_clean,
                "color": _coerce_color_str(col_val),
            }
        )
    return parsed


def _build_km_groups_from_vectors(
    t_raw: Any,
    e_raw: Any,
    g_raw: Any = None,
    *,
    label: str | None = None,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    t_arr = _coerce_float_1d(t_raw, "times")
    e_arr, e_valid = _coerce_events_and_mask(e_raw)
    if t_arr.size != e_arr.size:
        raise ValueError(
            f"times length ({t_arr.size}) does not match events length ({e_arr.size})"
        )

    if g_raw is None:
        base_lbl = label if label is not None else ""
        lbl = _resolve_label_override(labels, 0, base_lbl, base_lbl)
        valid = np.isfinite(t_arr) & e_valid
        t_clean, e_clean = t_arr[valid], e_arr[valid]
        suffix = f" for group {lbl!r}" if lbl else ""
        if t_clean.size == 0:
            raise ValueError(
                f"at least one finite non-missing (time, event) observation is required{suffix}"
            )
        if np.any(t_clean < 0.0):
            raise ValueError(f"survival times must be non-negative{suffix}")
        return [
            {
                "label": lbl,
                "times": t_clean,
                "events": e_clean,
                "color": _coerce_color_str(
                    _resolve_per_group_mapping(colors, 0, lbl, lbl, 1)
                ),
            }
        ]

    g_buckets = _ordered_group_indices(g_raw)
    g_len = _to_numpy_1d(g_raw).size
    if g_len != t_arr.size:
        raise ValueError(
            f"group length ({g_len}) does not match times length ({t_arr.size})"
        )
    if not g_buckets:
        raise ValueError("group column contains no non-missing group labels")

    n_groups = len(g_buckets)
    parsed: list[dict[str, Any]] = []
    for idx, (raw_key, idxs) in enumerate(g_buckets):
        valid = np.isfinite(t_arr[idxs]) & e_valid[idxs]
        sub_t, sub_e = t_arr[idxs][valid], e_arr[idxs][valid]
        if sub_t.size == 0:
            continue
        if np.any(sub_t < 0.0):
            raise ValueError(
                f"survival times must be non-negative for group {raw_key!r}"
            )
        lbl = _resolve_label_override(labels, idx, raw_key, str(raw_key))
        parsed.append(
            {
                "label": lbl,
                "times": sub_t,
                "events": sub_e,
                "color": _coerce_color_str(
                    _resolve_per_group_mapping(colors, idx, raw_key, lbl, n_groups)
                ),
            }
        )
    if not parsed:
        raise ValueError(
            "kaplan_meier() found no groups with finite non-missing observations"
        )
    return parsed


# ---------------------------------------------------------------------------
# Pure Statistical Helpers
# ---------------------------------------------------------------------------


def compute_kaplan_meier(
    times: ArrayLike, events: ArrayLike, *, alpha_ci: float = 0.05
) -> dict[str, Any]:
    """Compute a Kaplan-Meier survival curve with Greenwood log-log confidence bounds.

    Parameters
    ----------
    times : array-like of float
        Non-negative follow-up or event times (length ``N``); missing or
        non-finite entries are dropped jointly with ``events``.
    events : array-like of bool, int, or str
        Event indicator per observation (length ``N``): ``True``/``1``/``"event"``/
        ``"dead"`` denotes an observed event; ``False``/``0``/``"censored"``/
        ``"alive"`` denotes right-censoring.
    alpha_ci : float, default 0.05
        Two-sided significance level for the Greenwood log-log confidence band
        (``0.05`` yields a 95% confidence interval).

    Returns
    -------
    dict of str to Any
        Dictionary with survival curve arrays (``times``, ``survival``,
        ``ci_lower``, ``ci_upper``, ``censor_times``, ``censor_survival``) and
        ``median_survival``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(19)
    >>> times = rng.exponential(scale=18.0, size=60)
    >>> events = rng.random(60) < 0.78
    >>> km = plt.bio.compute_kaplan_meier(times, events, alpha_ci=0.05)
    >>> assert len(km["times"]) == len(km["survival"]) and km["survival"][0] == 1.0
    """
    t_clean, e_clean = _clean_survival_pair(times, events, label="")
    return dict(_native.kaplan_meier_py(t_clean, e_clean, float(alpha_ci)))


def logrank_test(
    groups: Sequence[tuple[Any, Any]] | Mapping[Any, tuple[Any, Any]],
) -> tuple[float, float] | None:
    """Compute the k-sample Mantel-Cox log-rank test ``(chi2, p_value)``.

    Parameters
    ----------
    groups : sequence of (times, events) or Mapping of label to (times, events)
        Two or more survival cohorts where each entry is a ``(times, events)``
        tuple of 1D array-likes (event values accept booleans, 0/1 ints, or
        strings such as ``"event"`` / ``"censored"``).

    Returns
    -------
    tuple of (float, float) or None
        ``(chi2_statistic, p_value)`` from the chi-squared reference distribution
        with ``k - 1`` degrees of freedom, or ``None`` if fewer than two valid
        cohorts are present.

    Raises
    ------
    ValueError
        If any cohort entry is not a 2-tuple or contains negative survival times.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(23)
    >>> ctrl = (rng.exponential(scale=10.0, size=50), rng.random(50) < 0.85)
    >>> treat = (rng.exponential(scale=24.0, size=50), rng.random(50) < 0.75)
    >>> chi2, pval = plt.bio.logrank_test({"Control": ctrl, "Treatment": treat})
    >>> assert chi2 > 0.0 and 0.0 <= pval <= 1.0
    """
    pairs_raw = list(groups.values()) if isinstance(groups, Mapping) else list(groups)
    cleaned: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, item in enumerate(pairs_raw):
        if not isinstance(item, Sequence) or len(item) != 2:
            raise ValueError(
                f"logrank_test group at index {idx} must be a (times, events) pair"
            )
        cleaned.append(_clean_survival_pair(item[0], item[1], label=f"#{idx}"))
    return _native.log_rank_test_py(cleaned)


def compute_number_at_risk(times: ArrayLike, eval_times: Any) -> list[int]:
    """Count subjects still at risk (``time >= t``) at each finite evaluation time ``t``.

    Parameters
    ----------
    times : array-like of float
        Individual subject follow-up or event times (non-finite values ignored).
    eval_times : array-like of float
        Time grid at which to tally the number of subjects still under follow-up.

    Returns
    -------
    list of int
        At-risk subject counts corresponding to each entry in ``eval_times``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> follow_up = np.array([2.5, 5.0, 8.2, 12.0, 14.5, 19.0, 24.0, 30.0])
    >>> grid = np.array([0.0, 6.0, 12.0, 18.0, 24.0])
    >>> counts = plt.bio.compute_number_at_risk(follow_up, grid)
    >>> assert counts == [8, 6, 5, 3, 2]
    """
    t_arr = _coerce_float_1d(times, "times")
    finite_t = np.sort(t_arr[np.isfinite(t_arr)], kind="mergesort")
    total = int(finite_t.size)
    et_arr = _coerce_float_1d(eval_times, "eval_times")
    return [
        0
        if not math.isfinite(et)
        else total - int(np.searchsorted(finite_t, et, side="left"))
        for et in et_arr.tolist()
    ]


def fit_hill_4pl(doses: ArrayLike, responses: ArrayLike) -> HillFitResult:
    """Fit a 4-parameter logistic (Hill) curve in log10-concentration space.

    Estimates ``bottom``, ``top``, ``ic50``, ``hill_slope``, and ``r_squared``
    using Plotato's pure-Rust nonlinear least-squares solver.

    Parameters
    ----------
    doses : array-like of float
        Strictly positive drug or ligand concentrations (length ``N``).
    responses : array-like of float
        Measured biological responses aligned with ``doses`` (length ``N``).

    Returns
    -------
    HillFitResult
        Fitted 4-parameter logistic parameters with a :meth:`HillFitResult.predict`
        helper for evaluating new concentrations.

    Raises
    ------
    ValueError
        If ``doses`` and ``responses`` have different lengths or fail validation.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(31)
    >>> doses = np.repeat(np.geomspace(1e-3, 1e2, 8), 3)
    >>> responses = 4.0 + 96.0 / (1.0 + (doses / 0.35) ** 1.35) + rng.normal(0.0, 2.0, doses.size)
    >>> fit = plt.bio.fit_hill_4pl(doses, responses)
    >>> assert 0.15 < fit.ic50 < 0.75 and fit.r_squared > 0.95
    """
    d_arr = _coerce_float_1d(doses, "doses")
    r_arr = _coerce_float_1d(responses, "responses")
    if d_arr.size != r_arr.size:
        raise ValueError(
            f"doses length ({d_arr.size}) does not match responses length ({r_arr.size})"
        )
    res = _native.fit_4pl_hill_py(d_arr, r_arr)
    return HillFitResult(
        label="",
        bottom=float(res["bottom"]),
        top=float(res["top"]),
        ic50=float(res["ic50"]),
        hill_slope=float(res["hill_slope"]),
        r_squared=float(res["r_squared"]),
    )
