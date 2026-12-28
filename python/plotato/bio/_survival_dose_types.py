"""Result containers and low-level coercion helpers for survival and dose-response."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar
from .._typing import ColorLike, ColorSequence

import numpy as np

from ..axes import Axes
from ..data import _to_numpy_1d
from ..figure import Figure
from ._common import (
    MappingResultMixin,
    TupleResultMixin,
    is_missing,
    normalize_color_str,
    unwrap_container,
)
from ._common import (
    is_tabular as _common_is_tabular,
)
from ._common import (
    to_float_1d as _common_to_float_1d,
)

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
    curves: list[dict[str, object]]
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
            d = float(np.asarray(dose).item())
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

    def to_dicts(self) -> list[dict[str, object]]:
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


def _is_tabular(obj: object) -> bool:
    return _common_is_tabular(obj, include_duckdb=True)


def _coerce_color_str(color: ColorLike | ColorSequence) -> str | None:
    return normalize_color_str(color, strip_empty=True, keep_alpha=False)


def _coerce_float_1d(val: object, name: str) -> np.ndarray:
    return _common_to_float_1d(val, name=name, missing_str_set=_MISSING_STRINGS)


def _coerce_events_and_mask(val: object) -> tuple[np.ndarray, np.ndarray]:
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
    times_raw: object, events_raw: object, *, label: str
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


def _ordered_group_indices(group_raw: object) -> list[tuple[Any, np.ndarray]]:
    group_raw = unwrap_container(group_raw, unwrap_pint=False)
    dtype = getattr(group_raw, "dtype", None)
    cat_order = (
        list(dtype.categories)
        if dtype is not None and hasattr(dtype, "categories")
        else None
    )

    buckets: dict[object, list[int]] = {}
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
    spec: object, idx: int, raw_key: object, label: str, n_groups: int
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
    labels: str | Sequence[str] | Mapping[object, str] | None,
    idx: int,
    raw_key: object,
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
