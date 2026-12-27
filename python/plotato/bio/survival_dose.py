"""Biostatistics and pharmacology plots for Plotato: Kaplan-Meier and 4PL dose-response.

High-level, NumPy-, pandas-, and polars-friendly wrappers around Plotato's
pure-Rust survival analysis and 4-parameter logistic (Hill) primitives:
:func:`kaplan_meier`, :func:`dose_response`, :func:`compute_kaplan_meier`,
:func:`logrank_test`, :func:`compute_number_at_risk`, and :func:`fit_hill_4pl`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from .. import _plotato as _native
from ..axes import Axes
from ..data import _get_column, _to_numpy_1d, is_sequence_of_sequences
from ..figure import Figure
from ._common import (
    MappingResultMixin,
    TupleResultMixin,
    create_figure_axes,
    is_axes,
    is_missing,
    is_tabular as _common_is_tabular,
    normalize_color_str,
    to_float_1d as _common_to_float_1d,
    unwrap_container,
)

__all__ = [
    "DoseResponseResult",
    "HillFitResult",
    "KaplanMeierResult",
    "compute_kaplan_meier",
    "compute_number_at_risk",
    "dose_response",
    "fit_hill_4pl",
    "kaplan_meier",
    "logrank_test",
]

_TRUE_EVENT_STRINGS: frozenset[str] = frozenset(
    {"1", "1.0", "true", "t", "yes", "y", "event", "dead", "deceased", "occurred"}
)
_FALSE_EVENT_STRINGS: frozenset[str] = frozenset(
    {"0", "0.0", "false", "f", "no", "n", "censor", "censored", "alive"}
)
_MISSING_STRINGS: frozenset[str] = frozenset({"", "na", "nan", "none", "null", "nat"})


# ---------------------------------------------------------------------------
# Result Containers
# ---------------------------------------------------------------------------


@dataclass
class KaplanMeierResult(TupleResultMixin):
    """Result returned by :func:`kaplan_meier` supporting attribute, dict, and ``(fig, ax)`` unpacking.

    Parameters
    ----------
    fig : Figure
        Parent Plotato figure containing the survival curve (and optional risk table).
    ax : Axes
        Primary axes displaying Kaplan-Meier step curves, confidence bands, and censors.
    risk_ax : Axes or None
        Bottom panel axes containing the aligned number-at-risk table, or ``None``
        when ``risk_table=False``.
    curves : list of dict
        Per-group survival summary dictionaries returned by the Rust estimator
        (times, survival probabilities, confidence intervals, and medians).
    log_rank_chi2 : float or None
        Mantel-Cox k-sample log-rank test statistic, or ``None`` for a single cohort.
    log_rank_pvalue : float or None
        Two-sided log-rank p-value, or ``None`` for a single cohort.
    group_colors : list of str
        Resolved hex color assigned to each survival cohort.
    group_names : list of str
        Ordered cohort labels rendered in the legend and risk table.
    eval_times : list of float
        Time points at which number-at-risk counts were evaluated (empty when
        ``risk_table=False``).
    at_risk_counts : list of list of int
        Per-group number-at-risk counts aligned with ``eval_times``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(12)
    >>> t_ctrl = rng.exponential(scale=12.0, size=45)
    >>> e_ctrl = rng.random(45) < 0.8
    >>> t_drug = rng.exponential(scale=22.0, size=45)
    >>> e_drug = rng.random(45) < 0.7
    >>> res = plt.kaplan_meier(
    ...     groups={"Placebo": (t_ctrl, e_ctrl), "Therapy": (t_drug, e_drug)},
    ...     risk_table=True,
    ... )
    >>> assert res.risk_axes is not None and res.log_rank_pvalue is not None
    """

    _DICT_KEYS: ClassVar[tuple[str, ...]] = (
        "curves",
        "log_rank_chi2",
        "log_rank_pvalue",
        "group_colors",
        "group_names",
        "eval_times",
        "at_risk_counts",
    )
    _EXTRA_KEYS: ClassVar[tuple[str, ...]] = (
        "fig",
        "figure",
        "ax",
        "axes",
        "risk_ax",
        "risk_axes",
    )
    _TUPLE_ATTRS: ClassVar[tuple[str, ...]] = ("fig", "ax")

    fig: Figure
    ax: Axes
    risk_ax: Axes | None
    curves: list[dict[str, Any]]
    log_rank_chi2: float | None
    log_rank_pvalue: float | None
    group_colors: list[str]
    group_names: list[str]
    eval_times: list[float]
    at_risk_counts: list[list[int]]

    @property
    def figure(self) -> Figure:
        """Parent :class:`Figure` containing the Kaplan-Meier plot (alias for :attr:`fig`)."""
        return self.fig

    @property
    def axes(self) -> Axes:
        """Primary survival :class:`Axes` (alias for :attr:`ax`)."""
        return self.ax

    @property
    def risk_axes(self) -> Axes | None:
        """Bottom number-at-risk table :class:`Axes`, or ``None`` if disabled (alias for :attr:`risk_ax`)."""
        return self.risk_ax

    def __repr__(self) -> str:
        pval = (
            f"{self.log_rank_pvalue:.4g}"
            if self.log_rank_pvalue is not None
            else "None"
        )
        return (
            f"KaplanMeierResult(n_groups={len(self.curves)}, "
            f"log_rank_pvalue={pval}, risk_table={self.risk_ax is not None})"
        )


@dataclass(frozen=True)
class HillFitResult(MappingResultMixin):
    """Fitted 4-parameter logistic (Hill) dose-response parameters for one curve.

    Parameters
    ----------
    label : str
        Compound or series name associated with this curve.
    bottom : float
        Lower asymptotic response plateau as concentration approaches zero (or infinity).
    top : float
        Upper asymptotic response plateau.
    ic50 : float
        Half-maximal effective or inhibitory concentration (EC50 / IC50) in original
        concentration units.
    hill_slope : float
        Hill steepness coefficient controlling the slope around ``ic50``.
    r_squared : float
        Coefficient of determination (:math:`R^2`) measuring curve fit quality.
    color : str or None, optional
        Hex color assigned to the fitted curve and markers.
    marker : str or None, optional
        Marker symbol assigned to replicate/mean points for this curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> doses = np.geomspace(1e-3, 1e2, 9)
    >>> resp = 8.0 + 92.0 / (1.0 + (doses / 0.45) ** 1.3)
    >>> fit = plt.bio.fit_hill_4pl(doses, resp)
    >>> pred_half = fit.predict(fit.ic50)
    >>> assert abs(pred_half - 0.5 * (fit.top + fit.bottom)) < 1e-6
    """

    _DICT_KEYS: ClassVar[tuple[str, ...]] = (
        "label",
        "bottom",
        "top",
        "ic50",
        "hill_slope",
        "r_squared",
        "color",
        "marker",
    )

    label: str
    bottom: float
    top: float
    ic50: float
    hill_slope: float
    r_squared: float
    color: str | None = None
    marker: str | None = None

    def predict(self, dose: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
        """Evaluate the fitted 4PL Hill curve at scalar or array concentrations.

        Computes ``bottom + (top - bottom) / (1 + (dose / ic50) ** hill_slope)``
        for strictly positive finite concentrations; non-positive or non-finite
        entries evaluate to ``NaN``.

        Parameters
        ----------
        dose : float, sequence of float, or ndarray
            Concentration value(s) in the same units used during fitting.

        Returns
        -------
        float or ndarray of float64
            Predicted response matching the scalar or array shape of ``dose``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> doses = np.geomspace(1e-3, 1e2, 9)
        >>> resp = 5.0 + 95.0 / (1.0 + (doses / 0.8) ** 1.4)
        >>> fit = plt.bio.fit_hill_4pl(doses, resp)
        >>> y_hat = fit.predict(np.array([0.08, 0.8, 8.0]))
        >>> assert y_hat.shape == (3,) and y_hat[0] > y_hat[1] > y_hat[2]
        """
        if np.ndim(dose) == 0:
            d = float(dose)
            if not math.isfinite(d) or d <= 0.0:
                return float("nan")
            return float(
                self.bottom
                + (self.top - self.bottom) / (1.0 + (d / self.ic50) ** self.hill_slope)
            )
        arr = np.asarray(dose, dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        valid = np.isfinite(arr) & (arr > 0.0)
        out[valid] = self.bottom + (self.top - self.bottom) / (
            1.0 + (arr[valid] / self.ic50) ** self.hill_slope
        )
        return out


@dataclass
class DoseResponseResult:
    """Sequence-like result container returned by :func:`dose_response`.

    Supports indexing, iteration, ``len()``, and direct access to the parent
    figure, axes, and fitted :class:`HillFitResult` parameters.

    Parameters
    ----------
    fig : Figure
        Parent Plotato figure containing the dose-response plot.
    ax : Axes
        Axes onto which the fitted curves, error bars, and IC50 guides were drawn.
    fits : list of HillFitResult
        Ordered list of 4-parameter logistic fit results, one per plotted curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> doses = np.repeat(np.geomspace(1e-3, 1e2, 8), 3)
    >>> rng = np.random.default_rng(5)
    >>> resp = 6.0 + 94.0 / (1.0 + (doses / 0.5) ** 1.2) + rng.normal(0.0, 2.5, doses.size)
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.dose_response(ax, doses, resp, dose_unit="uM")
    >>> assert len(res) == 1 and 0.2 < res.ic50 < 1.2
    """

    fig: Figure
    ax: Axes
    fits: list[HillFitResult]

    @property
    def figure(self) -> Figure:
        """Parent :class:`Figure` containing the dose-response plot (alias for :attr:`fig`)."""
        return self.fig

    @property
    def axes(self) -> Axes:
        """Target :class:`Axes` containing the dose-response curves (alias for :attr:`ax`)."""
        return self.ax

    @property
    def ic50(self) -> float:
        """Fitted IC50/EC50 of the first curve in :attr:`fits`."""
        if not self.fits:
            raise IndexError("DoseResponseResult has no fitted curves")
        return self.fits[0].ic50

    @property
    def ic50s(self) -> list[float]:
        """List of fitted IC50/EC50 values across all curves in :attr:`fits`."""
        return [f.ic50 for f in self.fits]

    def __len__(self) -> int:
        return len(self.fits)

    def __iter__(self) -> Iterator[HillFitResult]:
        return iter(self.fits)

    def __getitem__(self, index: int | slice) -> Any:
        return self.fits[index]

    def to_dicts(self) -> list[dict[str, Any]]:
        """Serialize every :class:`HillFitResult` in :attr:`fits` to a plain dictionary.

        Returns
        -------
        list of dict of str to Any
            One dictionary per fitted curve containing ``label``, ``bottom``,
            ``top``, ``ic50``, ``hill_slope``, ``r_squared``, ``color``, and ``marker``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> doses = np.geomspace(1e-3, 1e2, 8)
        >>> resp = 5.0 + 95.0 / (1.0 + (doses / 0.6) ** 1.3)
        >>> fig, ax = plt.subplots()
        >>> res = plt.bio.dose_response(ax, doses, resp, labels="Inhibitor A")
        >>> rows = res.to_dicts()
        >>> assert len(rows) == 1 and "ic50" in rows[0]
        """
        return [f.to_dict() for f in self.fits]


# ---------------------------------------------------------------------------
# Shared Data-Normalization & Validation Helpers
# ---------------------------------------------------------------------------


def _is_tabular(obj: Any) -> bool:
    return _common_is_tabular(obj, include_duckdb=True)


def _coerce_color_str(color: Any) -> str | None:
    return normalize_color_str(color, strip_empty=True, keep_alpha=False)


def _coerce_float_1d(val: Any, name: str) -> np.ndarray:
    return _common_to_float_1d(val, name=name, missing_str_set=_MISSING_STRINGS)


def _coerce_events_and_mask(val: Any) -> tuple[np.ndarray, np.ndarray]:
    arr = _to_numpy_1d(val)
    n = int(arr.size)
    if n == 0:
        return np.empty(0, dtype=bool), np.empty(0, dtype=bool)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(bool), np.ones(n, dtype=bool)
    if np.issubdtype(arr.dtype, np.integer):
        return (arr != 0), np.ones(n, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        valid = np.isfinite(arr)
        return (arr != 0.0) & valid, valid

    events = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    for idx, item in enumerate(arr.tolist()):
        if is_missing(item):
            continue
        if isinstance(item, (bool, np.bool_)):
            events[idx], valid[idx] = bool(item), True
        elif isinstance(item, (int, float, np.number)):
            if math.isfinite(float(item)):
                events[idx], valid[idx] = float(item) != 0.0, True
        elif isinstance(item, str):
            norm = item.strip().lower()
            if norm in _MISSING_STRINGS:
                continue
            if norm in _TRUE_EVENT_STRINGS:
                events[idx], valid[idx] = True, True
            elif norm in _FALSE_EVENT_STRINGS:
                events[idx], valid[idx] = False, True
            else:
                raise ValueError(
                    f"events contains unrecognized string value at index {idx}: {item!r}"
                )
        else:
            events[idx], valid[idx] = bool(item), True
    return events, valid


def _clean_survival_pair(
    times_raw: Any, events_raw: Any, *, label: str
) -> tuple[np.ndarray, np.ndarray]:
    t_arr = _coerce_float_1d(times_raw, "times")
    e_arr, e_valid = _coerce_events_and_mask(events_raw)
    suffix = f" for group {label!r}" if label else ""
    if t_arr.size != e_arr.size:
        raise ValueError(
            f"times length ({t_arr.size}) does not match events length ({e_arr.size}){suffix}"
        )
    valid = np.isfinite(t_arr) & e_valid
    t_clean, e_clean = t_arr[valid], e_arr[valid]
    if t_clean.size == 0:
        raise ValueError(
            f"at least one finite non-missing (time, event) observation is required{suffix}"
        )
    if np.any(t_clean < 0.0):
        raise ValueError(f"survival times must be non-negative{suffix}")
    return t_clean, e_clean


def _ordered_group_indices(group_raw: Any) -> list[tuple[Any, np.ndarray]]:
    group_raw = unwrap_container(group_raw, unwrap_pint=False)
    dtype = getattr(group_raw, "dtype", None)
    cat_order = (
        list(dtype.categories)
        if dtype is not None and hasattr(dtype, "categories")
        else None
    )

    buckets: dict[Any, list[int]] = {}
    for idx, val in enumerate(_to_numpy_1d(group_raw).tolist()):
        if is_missing(val):
            continue
        if isinstance(val, bytes):
            val = val.decode("utf-8", errors="replace")
        buckets.setdefault(val, []).append(idx)

    if cat_order is not None:
        ordered = [
            (cat, np.asarray(buckets[cat], dtype=np.intp))
            for cat in cat_order
            if cat in buckets
        ]
        seen = {cat for cat, _ in ordered}
        ordered.extend(
            (k, np.asarray(idxs, dtype=np.intp))
            for k, idxs in buckets.items()
            if k not in seen
        )
        return ordered
    return [(k, np.asarray(idxs, dtype=np.intp)) for k, idxs in buckets.items()]


def _resolve_per_group_mapping(
    spec: Any, idx: int, raw_key: Any, label: str, n_groups: int
) -> Any:
    if spec is None:
        return None
    if isinstance(spec, Mapping):
        for cand in (label, raw_key, str(raw_key)):
            if cand in spec:
                return spec[cand]
        return None
    if isinstance(spec, str):
        return spec if n_groups == 1 or idx == 0 else None
    if isinstance(spec, np.ndarray) and spec.ndim == 2 and spec.shape[1] in (3, 4):
        return tuple(float(v) for v in spec[idx]) if idx < spec.shape[0] else None
    if isinstance(spec, (Sequence, np.ndarray)):
        return spec[idx] if idx < len(spec) else None
    return None


def _resolve_label_override(
    labels: str | Sequence[str] | Mapping[Any, str] | None,
    idx: int,
    raw_key: Any,
    default_label: str,
) -> str:
    if labels is None:
        return default_label
    if isinstance(labels, str):
        return labels if idx == 0 else default_label
    if isinstance(labels, Mapping):
        for cand in (raw_key, str(raw_key), default_label):
            if cand in labels:
                return str(labels[cand])
        return default_label
    if isinstance(labels, Sequence) and idx < len(labels):
        return str(labels[idx])
    return default_label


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
    data: Any = None,
    time: Any = None,
    event: Any = None,
    group: Any = None,
    groups: Any = None,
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
    times: Any, events: Any, *, alpha_ci: float = 0.05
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


def compute_number_at_risk(times: Any, eval_times: Any) -> list[int]:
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


def fit_hill_4pl(doses: Any, responses: Any) -> HillFitResult:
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


# ---------------------------------------------------------------------------
# Risk-Table Layout Helpers
# ---------------------------------------------------------------------------


def _read_layout_dict(handle: Any) -> dict[str, Any] | None:
    try:
        return json.loads(handle.layout_json())
    except (json.JSONDecodeError, RuntimeError, TypeError, ValueError):
        return None


def _find_axes_layout_entry(ax: Axes) -> dict[str, Any] | None:
    from .._spec_tree import find_axes_layout

    layout = _read_layout_dict(ax._handle)
    if layout is None:
        return None
    return find_axes_layout(layout, int(ax._id), normalize_twin_bounds=True)


def _resolve_risk_eval_times(
    ax: Axes, xlim: tuple[float, float], risk_table_times: Any = None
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
    try:
        spec_doc = json.loads(fig._handle.spec_meta_json())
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
        fig._handle.set_grid_spacing(
            left_pad_pt=round(est_label_w - (cur_plot_x - outer_pad) + 4.0, 2)
        )


def _apply_pre_format(
    ax: Axes,
    *,
    xlim: Any = None,
    ylim: Any = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    fmt = {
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
    *args: Any,
    time: Any = None,
    event: Any = None,
    group: Any = None,
    hue: Any = None,
    by: Any = None,
    groups: Any = None,
    data: Any = None,
    ax: Axes | None = None,
    label: str | None = None,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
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
    summary = target_ax._handle.add_kaplan_meier(
        target_ax._id,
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
        risk_ax._handle.add_risk_table(
            risk_ax._id,
            row_labels,
            np.ascontiguousarray(eval_times, dtype=np.float64),
            at_risk_counts,
            group_colors,
        )
        risk_fmt: dict[str, Any] = {"xlim": resolved_xlim, "xlabel": resolved_xlabel}
        if risk_table_title is not None:
            risk_fmt["ltitle"] = risk_table_title
        risk_ax.format(**risk_fmt)
        target_ax.format(xlabel="")
        _ensure_risk_table_left_margin(fig, target_ax, row_labels)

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


# ---------------------------------------------------------------------------
# Dose-Response Parsing & Plotting API
# ---------------------------------------------------------------------------


def _make_dose_curve_dict(
    lbl: str,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    col_val: Any,
    mrk_val: Any,
) -> dict[str, Any]:
    return {
        "label": lbl,
        "doses": np.ascontiguousarray(d_arr, dtype=np.float64),
        "responses": np.ascontiguousarray(r_arr, dtype=np.float64),
        "color": _coerce_color_str(col_val),
        "marker": str(mrk_val) if mrk_val is not None else None,
    }


def _parse_dose_curves_container(
    curves: Any,
    *,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
    markers: str | Sequence[str] | Mapping[Any, str] | None = None,
) -> list[dict[str, Any]]:
    items: list[tuple[Any, str, Any, Any, Any, Any]] = []
    if isinstance(curves, Mapping):
        for k, v in curves.items():
            if isinstance(v, Mapping):
                d = v["doses"] if "doses" in v else v.get("dose")
                r = v["responses"] if "responses" in v else v.get("response")
                items.append(
                    (k, str(v.get("label", k)), d, r, v.get("color"), v.get("marker"))
                )
            elif (
                isinstance(v, Sequence)
                and not isinstance(v, (str, bytes))
                and len(v) in (2, 3, 4)
            ):
                items.append(
                    (
                        k,
                        str(k),
                        v[0],
                        v[1],
                        v[2] if len(v) >= 3 else None,
                        v[3] if len(v) == 4 else None,
                    )
                )
            else:
                raise ValueError(f"invalid dose curve mapping entry at {k!r}")
    elif isinstance(curves, Sequence) and not isinstance(curves, (str, bytes)):
        for idx, entry in enumerate(curves):
            if isinstance(entry, Mapping):
                lbl = str(entry.get("label") or f"Compound {idx + 1}")
                d = entry["doses"] if "doses" in entry else entry.get("dose")
                r = (
                    entry["responses"]
                    if "responses" in entry
                    else entry.get("response")
                )
                items.append((lbl, lbl, d, r, entry.get("color"), entry.get("marker")))
            elif (
                isinstance(entry, Sequence)
                and not isinstance(entry, (str, bytes))
                and 3 <= len(entry) <= 5
            ):
                lbl = str(entry[0])
                items.append(
                    (
                        lbl,
                        lbl,
                        entry[1],
                        entry[2],
                        entry[3] if len(entry) >= 4 else None,
                        entry[4] if len(entry) == 5 else None,
                    )
                )
            else:
                raise ValueError(f"invalid dose curve entry at index {idx}")
    else:
        raise TypeError("curves must be a sequence or mapping")

    if not items:
        raise ValueError("dose_response() requires at least one dose-response curve")

    n_curves = len(items)
    parsed: list[dict[str, Any]] = []
    for idx, (raw_key, base_lbl, d_raw, r_raw, e_col, e_mrk) in enumerate(items):
        lbl = _resolve_label_override(labels, idx, raw_key, base_lbl)
        d_arr = _coerce_float_1d(d_raw, "doses")
        r_arr = _coerce_float_1d(r_raw, "responses")
        if d_arr.size != r_arr.size:
            raise ValueError(
                f"doses length ({d_arr.size}) does not match responses length ({r_arr.size})"
                + (f" for {lbl!r}" if lbl else "")
            )
        parsed.append(
            _make_dose_curve_dict(
                lbl,
                d_arr,
                r_arr,
                e_col
                if e_col is not None
                else _resolve_per_group_mapping(colors, idx, raw_key, lbl, n_curves),
                e_mrk
                if e_mrk is not None
                else _resolve_per_group_mapping(markers, idx, raw_key, lbl, n_curves),
            )
        )
    return parsed


def _is_dose_curve_sequence(obj: Any) -> bool:
    if isinstance(obj, (str, bytes, Mapping)) or _is_tabular(obj):
        return False
    if not isinstance(obj, Sequence) or not obj:
        return False
    first = obj[0]
    if isinstance(first, Mapping):
        return ("doses" in first or "dose" in first) and (
            "responses" in first or "response" in first
        )
    return (
        isinstance(first, Sequence)
        and not isinstance(first, (str, bytes))
        and 3 <= len(first) <= 5
        and isinstance(first[0], str)
    )


def _assemble_multi_dose_curves(
    d_list: Sequence[Any],
    r_list: Sequence[Any],
    *,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
    markers: str | Sequence[str] | Mapping[Any, str] | None = None,
) -> list[dict[str, Any]]:
    n_curves = len(d_list)
    if n_curves == 0:
        raise ValueError("dose_response() requires at least one dose-response curve")
    parsed: list[dict[str, Any]] = []
    for idx, (d_item, r_item) in enumerate(zip(d_list, r_list)):
        lbl = _resolve_label_override(
            labels, idx, idx, f"Compound {idx + 1}" if n_curves > 1 else ""
        )
        d_arr = _coerce_float_1d(d_item, "doses")
        r_arr = _coerce_float_1d(r_item, "responses")
        if d_arr.size != r_arr.size:
            raise ValueError(
                f"doses length ({d_arr.size}) does not match responses length ({r_arr.size}) "
                f"at curve index {idx}"
            )
        parsed.append(
            _make_dose_curve_dict(
                lbl,
                d_arr,
                r_arr,
                _resolve_per_group_mapping(colors, idx, idx, lbl, n_curves),
                _resolve_per_group_mapping(markers, idx, idx, lbl, n_curves),
            )
        )
    return parsed


def _build_dose_curves_from_vectors(
    d_raw: Any,
    r_raw: Any,
    g_raw: Any = None,
    *,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
    markers: str | Sequence[str] | Mapping[Any, str] | None = None,
) -> list[dict[str, Any]]:
    d_arr = _coerce_float_1d(d_raw, "doses")
    r_arr = _coerce_float_1d(r_raw, "responses")
    if d_arr.size != r_arr.size:
        raise ValueError(
            f"doses length ({d_arr.size}) does not match responses length ({r_arr.size})"
        )
    if d_arr.size == 0:
        raise ValueError("dose_response() requires non-empty doses and responses")

    if g_raw is None:
        lbl = _resolve_label_override(labels, 0, 0, "")
        return [
            _make_dose_curve_dict(
                lbl,
                d_arr,
                r_arr,
                _resolve_per_group_mapping(colors, 0, 0, lbl, 1),
                _resolve_per_group_mapping(markers, 0, 0, lbl, 1),
            )
        ]

    g_buckets = _ordered_group_indices(g_raw)
    g_len = _to_numpy_1d(g_raw).size
    if g_len != d_arr.size:
        raise ValueError(
            f"group length ({g_len}) does not match doses length ({d_arr.size})"
        )
    if not g_buckets:
        raise ValueError("group column contains no non-missing group labels")

    n_curves = len(g_buckets)
    return [
        _make_dose_curve_dict(
            (lbl := _resolve_label_override(labels, idx, raw_key, str(raw_key))),
            d_arr[idxs],
            r_arr[idxs],
            _resolve_per_group_mapping(colors, idx, raw_key, lbl, n_curves),
            _resolve_per_group_mapping(markers, idx, raw_key, lbl, n_curves),
        )
        for idx, (raw_key, idxs) in enumerate(g_buckets)
    ]


def _extract_dose_curves(
    doses: Any,
    responses: Any,
    *,
    data: Any = None,
    group: Any = None,
    curves: Any = None,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
    markers: str | Sequence[str] | Mapping[Any, str] | None = None,
) -> list[dict[str, Any]]:
    if curves is not None:
        return _parse_dose_curves_container(
            curves, labels=labels, colors=colors, markers=markers
        )
    if responses is None and (
        _is_dose_curve_sequence(doses) or isinstance(doses, Mapping)
    ):
        return _parse_dose_curves_container(
            doses, labels=labels, colors=colors, markers=markers
        )
    if data is not None:
        if doses is None or responses is None:
            raise ValueError(
                "dose_response() requires `doses` and `responses` when `data` is given"
            )
        return _build_dose_curves_from_vectors(
            _get_column(data, doses) if isinstance(doses, str) else doses,
            _get_column(data, responses) if isinstance(responses, str) else responses,
            _get_column(data, group) if isinstance(group, str) else group,
            labels=labels,
            colors=colors,
            markers=markers,
        )
    if _is_tabular(doses):
        raise ValueError(
            "when passing a DataFrame to dose_response(), pass column names via "
            "`dose_response(ax, doses='dose_col', responses='resp_col', data=df, group='group_col')`"
        )
    if doses is None or responses is None:
        raise ValueError("dose_response() requires both `doses` and `responses`")
    if group is not None:
        return _build_dose_curves_from_vectors(
            doses, responses, group, labels=labels, colors=colors, markers=markers
        )

    if is_sequence_of_sequences(doses) and is_sequence_of_sequences(responses):
        d_list, r_list = list(doses), list(responses)
        if len(d_list) != len(r_list):
            raise ValueError(
                f"number of dose arrays ({len(d_list)}) != number of response arrays ({len(r_list)})"
            )
        return _assemble_multi_dose_curves(
            d_list, r_list, labels=labels, colors=colors, markers=markers
        )

    d_arr = _coerce_float_1d(doses, "doses")
    if is_sequence_of_sequences(responses):
        if isinstance(responses, np.ndarray) and responses.ndim == 2:
            r_mat = np.asarray(responses, dtype=np.float64)
            n_d = int(d_arr.size)
            n_lbls = (
                len(labels)
                if isinstance(labels, Sequence) and not isinstance(labels, str)
                else None
            )
            if r_mat.shape[1] == n_d and (
                r_mat.shape[0] != n_d or n_lbls != r_mat.shape[1]
            ):
                r_list = [r_mat[i, :] for i in range(r_mat.shape[0])]
            elif r_mat.shape[0] == n_d:
                r_list = [r_mat[:, i] for i in range(r_mat.shape[1])]
            else:
                raise ValueError(
                    f"2D responses shape {r_mat.shape} is incompatible with doses length {n_d}"
                )
        else:
            r_list = list(responses)
        return _assemble_multi_dose_curves(
            [d_arr] * len(r_list), r_list, labels=labels, colors=colors, markers=markers
        )

    return _build_dose_curves_from_vectors(
        d_arr, responses, None, labels=labels, colors=colors, markers=markers
    )


def dose_response(
    ax: Axes | Any,
    doses: Any = None,
    responses: Any = None,
    *,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    show_ic50: bool = True,
    show_ic50_lines: bool | None = None,
    show_ic50_badge: bool | None = None,
    dose_unit: str | None = None,
    data: Any = None,
    group: Any = None,
    hue: Any = None,
    by: Any = None,
    curves: Any = None,
    colors: str | Sequence[Any] | Mapping[Any, Any] | None = None,
    markers: str | Sequence[str] | Mapping[Any, str] | None = None,
    replicates: bool = True,
    show_replicates: bool | None = None,
    errorbars: bool = True,
    show_errorbars: bool | None = None,
    error_type: Literal["sd", "sem"] = "sd",
    use_sem: bool | None = None,
    curve_points: int = 200,
    linewidth: float = 2.0,
    replicate_size: float = 18.0,
    mean_marker_size: float = 5.0,
    capsize: float = 3.0,
    fontsize: float = 8.0,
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
) -> DoseResponseResult:
    r"""Plot 4-parameter logistic (Hill) dose-response curves on a log10 concentration axis.

    Fits a 4PL Hill curve to each compound/series in pure Rust, renders the smooth
    fitted curve, optional replicate points and SD/SEM error bars, and optional
    IC50/EC50 drop-lines and summary badges.

    Parameters
    ----------
    ax : Axes or array-like
        Target :class:`Axes` to plot onto. If a non-``Axes`` value is passed, it
        is interpreted as ``doses`` (shifting ``doses`` to ``responses``) and a
        new figure and axes are created automatically.
    doses : array-like of float, sequence of array-likes, Mapping, str, or None, optional
        Strictly positive concentrations: a 1D array, a list of per-curve dose
        arrays, a column name in ``data``, or a curve mapping/sequence when
        ``responses`` is ``None``.
    responses : array-like of float, 2D ndarray, sequence of array-likes, str, or None, optional
        Measured responses aligned with ``doses``: a 1D array, a 2D array with
        one row or column per curve, a list of per-curve response arrays, or a
        column name in ``data``.
    labels : str, sequence of str, or Mapping, optional
        Compound or curve labels applied by index or group key.
    show_ic50 : bool, default True
        Master toggle enabling both IC50 drop-lines and IC50 value badges unless
        individually overridden by ``show_ic50_lines`` or ``show_ic50_badge``.
    show_ic50_lines : bool, optional
        Explicitly enable or disable dashed horizontal/vertical drop-lines at each
        fitted IC50. Defaults to ``show_ic50``.
    show_ic50_badge : bool, optional
        Explicitly enable or disable the text badge reporting fitted IC50 values.
        Defaults to ``show_ic50``.
    dose_unit : str, optional
        Concentration unit suffix displayed on the IC50 badge and default x-axis
        label (for example ``'nM'`` or ``'uM'``).
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container used to look up string column names passed to
        ``doses``, ``responses``, and ``group``.
    group : array-like, str, or None, optional
        Compound/condition vector or column name in ``data`` splitting rows into
        multiple dose-response curves.
    hue : array-like, str, or None, optional
        Alias for ``group`` (seaborn-style naming).
    by : array-like, str, or None, optional
        Alias for ``group`` (pandas-style naming).
    curves : Mapping or sequence of curve specs, or None, optional
        Explicit multi-curve container as ``{name: (doses, responses[, color[, marker]])}``,
        dicts with ``doses``/``responses`` keys, or ``(label, doses, responses)`` tuples.
    colors : color-like, sequence of color-like, or Mapping, optional
        Per-curve color overrides globally, by index, or by label.
    markers : str, sequence of str, or Mapping, optional
        Per-curve marker shapes (for example ``'o'``, ``'s'``, ``'^'``).
    replicates : bool, default True
        Whether to overlay individual replicate observations at each concentration.
    show_replicates : bool, optional
        Explicit override for ``replicates``.
    errorbars : bool, default True
        Whether to draw mean +/- error bars across replicates at each concentration.
    show_errorbars : bool, optional
        Explicit override for ``errorbars``.
    error_type : {'sd', 'sem'}, default 'sd'
        Dispersion metric for replicate error bars: standard deviation (``'sd'``)
        or standard error of the mean (``'sem'``).
    use_sem : bool, optional
        Explicit boolean override selecting SEM (``True``) over SD (``False``).
    curve_points : int, default 200
        Number of log-spaced evaluation points used to render each smooth 4PL curve.
    linewidth : float, default 2.0
        Stroke width in points for fitted Hill curves.
    replicate_size : float, default 18.0
        Marker area in square points for individual replicate scatter points.
    mean_marker_size : float, default 5.0
        Marker radius/size in points for per-concentration mean markers.
    capsize : float, default 3.0
        Half-width in points of horizontal caps on replicate error bars.
    fontsize : float, default 8.0
        Font size in points for IC50 annotations.
    zorder : int, optional
        Drawing layer order for the dose-response series.
    legend : bool or str, optional
        Whether to show a legend, or a Plotato location string (for example ``'ur'``).
    title : str, optional
        Axes title applied after plotting.
    xlabel : str, optional
        Concentration x-axis label override.
    ylabel : str, optional
        Response y-axis label override.
    xlim : tuple of (float or None, float or None), optional
        Explicit horizontal concentration limits ``(xmin, xmax)``.
    ylim : tuple of (float or None, float or None), optional
        Explicit vertical response limits ``(ymin, ymax)``.
    figsize : tuple of (float or str, float or str), optional
        Figure dimensions when creating a standalone figure.
    refwidth : float or str, optional
        Reference panel width forwarded to standalone figure creation.
    refaspect : float, optional
        Reference panel aspect ratio forwarded to standalone figure creation.
    dpi : float, optional
        Figure resolution in dots per inch for raster exports.
    theme : str, optional
        Named Plotato theme applied to a newly created figure.
    backend : str, optional
        Plotato rendering backend override (for example ``'cpu'``).
    journal : str, optional
        Journal style preset forwarded to standalone figure creation.

    Returns
    -------
    DoseResponseResult
        Sequence-like result exposing ``fig``, ``ax``, ``fits`` (list of
        :class:`HillFitResult`), ``ic50``, and ``ic50s``.

    Raises
    ------
    ValueError
        If ``doses``/``responses`` lengths disagree, ``error_type`` is invalid,
        or curve inputs are missing.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(17)
    >>> conc = np.repeat(np.geomspace(1e-3, 1e2, 8), 3)
    >>> resp_a = 6.0 + 94.0 / (1.0 + (conc / 0.18) ** 1.3) + rng.normal(0.0, 2.5, conc.size)
    >>> resp_b = 8.0 + 92.0 / (1.0 + (conc / 2.40) ** 1.1) + rng.normal(0.0, 2.5, conc.size)
    >>> fig, ax = plt.subplots(figsize=(5.6, 3.8))
    >>> res = plt.bio.dose_response(
    ...     ax,
    ...     curves={"Lead Compound": (conc, resp_a), "Analog B": (conc, resp_b)},
    ...     dose_unit="uM",
    ...     error_type="sem",
    ...     legend="ur",
    ...     title="Kinase Inhibition Assay (4PL Fit)",
    ...     xlabel=r"Inhibitor concentration ($c$, $\mu$M)",
    ...     ylabel="Relative viability (%)",
    ... )
    >>> fig.save("dose_response_4pl.svg")
    """
    if is_axes(ax):
        target_ax, fig, created_figure = ax, ax._figure, False
    else:
        if ax is not None:
            if responses is not None:
                raise TypeError(
                    "dose_response(ax, doses, responses, ...) expected an Axes as its first argument"
                )
            responses, doses = doses, ax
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

    eff_group = group if group is not None else (hue if hue is not None else by)
    parsed_curves = _extract_dose_curves(
        doses,
        responses,
        data=data,
        group=eff_group,
        curves=curves,
        labels=labels,
        colors=colors,
        markers=markers,
    )

    if use_sem is not None:
        eff_sem = bool(use_sem)
    else:
        err_kind = str(error_type).strip().lower()
        if err_kind not in ("sd", "sem"):
            raise ValueError(f"error_type must be 'sd' or 'sem', got {error_type!r}")
        eff_sem = err_kind == "sem"

    _apply_pre_format(
        target_ax, xlim=xlim, ylim=ylim, title=title, xlabel=xlabel, ylabel=ylabel
    )

    raw_fits = target_ax._handle.add_dose_response(
        target_ax._id,
        parsed_curves,
        curve_points=int(curve_points),
        show_replicates=bool(replicates)
        if show_replicates is None
        else bool(show_replicates),
        show_errorbars=bool(errorbars)
        if show_errorbars is None
        else bool(show_errorbars),
        use_sem=eff_sem,
        show_ic50_lines=bool(show_ic50)
        if show_ic50_lines is None
        else bool(show_ic50_lines),
        show_ic50_badge=bool(show_ic50)
        if show_ic50_badge is None
        else bool(show_ic50_badge),
        dose_unit=dose_unit,
        linewidth=float(linewidth),
        replicate_size=float(replicate_size),
        mean_marker_size=float(mean_marker_size),
        capsize=float(capsize),
        fontsize=float(fontsize),
        zorder=zorder,
    )

    fits = [
        HillFitResult(
            label=curve["label"],
            bottom=float(fit["bottom"]),
            top=float(fit["top"]),
            ic50=float(fit["ic50"]),
            hill_slope=float(fit["hill_slope"]),
            r_squared=float(fit["r_squared"]),
            color=curve["color"],
            marker=curve["marker"],
        )
        for curve, fit in zip(parsed_curves, raw_fits)
    ]

    has_labels = any(bool(c["label"].strip()) for c in parsed_curves)
    auto_legend = created_figure and has_labels and len(parsed_curves) >= 2
    if (auto_legend if legend is None else bool(legend)) and has_labels:
        target_ax.legend(loc=legend if isinstance(legend, str) else "ur")

    return DoseResponseResult(fig=fig, ax=target_ax, fits=fits)
