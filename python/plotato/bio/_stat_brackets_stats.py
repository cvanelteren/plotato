"""Hypothesis tests, p-value formatting, multiple-testing correction, and sample extraction."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TYPE_CHECKING, TypeAlias
from .._typing import ArrayLike, DataContainer, DataKeyOrArray

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost
    from ..axes import Axes

import numpy as np

from .. import _plotato as _native
from ..data import _get_column, _to_numpy_1d
from ._common import (
    coerce_1d_float64,
    is_tabular,
    table_columns,
)

StatTestName: TypeAlias = Literal[
    "welch",
    "welch_t",
    "welch-t",
    "ttest",
    "t-test",
    "t_test",
    "t_test_welch",
    "t",
    "mann_whitney",
    "mann-whitney",
    "mannwhitney",
    "mann_whitney_u",
    "mann-whitney-u",
    "mwu",
    "wilcoxon",
    "rank_sum",
    "ranksum",
    "u",
]

PValueFormatName: TypeAlias = Literal[
    "stars",
    "star",
    "asterisks",
    "symbols",
    "scientific",
    "sci",
    "pvalue",
    "p_value",
    "p-value",
    "numeric",
    "exact",
    "both",
    "full",
    "stars_and_p",
]

CorrectionMethod: TypeAlias = Literal["bonferroni", "holm", "fdr_bh", "bh", "fdr"]

PairSpec: TypeAlias = (
    tuple[object, object]
    | tuple[object, object, float | str | None]
    | tuple[object, object, float | str | None, float | None]
    | Mapping[str, object]
)

_WELCH_ALIASES = frozenset(
    {"welch", "welch_t", "welch-t", "ttest", "t-test", "t_test", "t_test_welch", "t"}
)
_MWU_ALIASES = frozenset(
    {
        "mann_whitney",
        "mann-whitney",
        "mannwhitney",
        "mann_whitney_u",
        "mann-whitney-u",
        "mwu",
        "wilcoxon",
        "rank_sum",
        "ranksum",
        "u",
    }
)
_PVALUE_FORMAT_ALIASES: dict[str, str] = {
    **dict.fromkeys(("stars", "star", "asterisks", "symbols"), "stars"),
    **dict.fromkeys(
        ("scientific", "sci", "pvalue", "p_value", "p-value", "numeric", "exact"),
        "scientific",
    ),
    **dict.fromkeys(("both", "full", "stars_and_p"), "both"),
}
_CORRECTION_ALIASES: dict[str, str] = {
    "bonferroni": "bonferroni",
    **dict.fromkeys(("holm", "holm-bonferroni", "holm_bonferroni"), "holm"),
    **dict.fromkeys(
        ("fdr_bh", "fdr-bh", "bh", "fdr", "benjamini-hochberg", "benjamini_hochberg"),
        "fdr_bh",
    ),
}


@dataclass(frozen=True)
class StatBracketResult:
    """Resolved geometry and statistical result for a single significance bracket.

    Parameters
    ----------
    x1 : float
        Resolved left x-coordinate of the significance bracket in data units.
    x2 : float
        Resolved right x-coordinate of the significance bracket in data units.
    group1 : Any
        Original identifier of the first compared group (label, numeric x, or
        ``(category, hue)`` tuple).
    group2 : Any
        Original identifier of the second compared group (label, numeric x, or
        ``(category, hue)`` tuple).
    pvalue : float or None
        Two-sided p-value (after optional multiple-testing adjustment), or
        ``None`` when a custom text label was supplied without a numeric p-value.
    label : str or None
        Formatted text annotation rendered above the bracket (for example
        ``'***'`` or ``'p = 0.0021'``).
    y : float or None, optional
        Explicit vertical baseline coordinate supplied for this bracket, or
        ``None`` when auto-stacked by the Rust bracket solver.
    test : str or None, optional
        Canonical name of the statistical test executed (``'welch'`` or
        ``'mann_whitney'``), or ``None`` when p-values/labels were precomputed.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> ctrl = rng.normal(10.0, 1.5, size=20)
    >>> drug = rng.normal(13.2, 1.6, size=20)
    >>> fig, ax = plt.subplots()
    >>> ax.boxplot([ctrl, drug], labels=["Control", "Drug"])
    >>> res = plt.bio.stat_annotate(ax, [("Control", "Drug")], groups={"Control": ctrl, "Drug": drug})
    >>> assert len(res) == 1 and res[0].pvalue is not None and res[0].pvalue < 0.05
    """

    x1: float
    x2: float
    group1: object
    group2: object
    pvalue: float | None
    label: str | None
    y: float | None = None
    test: str | None = None


def _to_float64_1d(values: ArrayLike) -> np.ndarray:
    return coerce_1d_float64(
        values,
        allow_scalar=True,
        allow_none_empty=True,
        ravel_nd=True,
        unparseable_as_nan=True,
    )


def _normalize_test_name(test: str) -> Literal["welch", "mann_whitney"]:
    key = str(test).strip().lower()
    if key in _WELCH_ALIASES:
        return "welch"
    if key in _MWU_ALIASES:
        return "mann_whitney"
    raise ValueError(
        f"unknown statistical test {test!r}; expected 'welch' or 'mann_whitney'"
    )


def _normalize_pvalue_format(fmt: str) -> str:
    canonical = _PVALUE_FORMAT_ALIASES.get(str(fmt).strip().lower())
    if canonical is None:
        raise ValueError(
            f"unknown pvalue format {fmt!r}; expected 'stars', 'scientific', or 'both'"
        )
    return canonical


def _normalize_correction_name(method: str | None) -> str | None:
    if method is None:
        return None
    key = str(method).strip().lower()
    if key in ("", "none"):
        return None
    canonical = _CORRECTION_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"unknown multiple-testing correction {method!r}; "
            "expected None, 'bonferroni', 'holm', or 'fdr_bh'"
        )
    return canonical


def welch_ttest(a: ArrayLike, b: ArrayLike) -> float | None:
    """Compute the two-sided Welch's t-test p-value in pure Rust.

    Tests equality of means between two independent samples without assuming
    equal variances (Welch-Satterthwaite degrees of freedom). Non-finite entries
    are dropped automatically.

    Parameters
    ----------
    a : array-like of float
        First numeric observation sample (1D sequence, ndarray, Series, or scalar).
    b : array-like of float
        Second numeric observation sample (1D sequence, ndarray, Series, or scalar).

    Returns
    -------
    float or None
        Two-sided p-value in ``[0, 1]``, or ``None`` if either sample has fewer
        than two finite observations or zero combined variance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(1)
    >>> ctrl = rng.normal(5.0, 1.0, size=25)
    >>> treat = rng.normal(6.6, 1.3, size=25)
    >>> pval = plt.bio.welch_ttest(ctrl, treat)
    >>> assert pval is not None and pval < 0.01
    """
    return _native.welch_ttest_pvalue(_to_float64_1d(a), _to_float64_1d(b))


def mann_whitney_u(a: ArrayLike, b: ArrayLike) -> float | None:
    """Compute the two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value in Rust.

    Non-parametric two-sample location test robust to skewed distributions and
    outliers, with tie correction and automatic exclusion of non-finite values.

    Parameters
    ----------
    a : array-like of float
        First numeric observation sample (1D sequence, ndarray, Series, or scalar).
    b : array-like of float
        Second numeric observation sample (1D sequence, ndarray, Series, or scalar).

    Returns
    -------
    float or None
        Two-sided p-value in ``[0, 1]``, or ``None`` if either sample is empty
        after removing non-finite entries.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(2)
    >>> ctrl = rng.lognormal(mean=0.2, sigma=0.5, size=24)
    >>> treat = rng.lognormal(mean=1.1, sigma=0.5, size=24)
    >>> pval = plt.bio.mann_whitney_u(ctrl, treat)
    >>> assert pval is not None and pval < 0.01
    """
    return _native.mann_whitney_u_pvalue(_to_float64_1d(a), _to_float64_1d(b))


def compute_pvalue(
    a: ArrayLike, b: ArrayLike, *, test: StatTestName | str = "welch"
) -> float | None:
    """Compute a two-sample two-sided p-value using the selected Rust test.

    Parameters
    ----------
    a : array-like of float
        First numeric observation sample (1D sequence, ndarray, or Series).
    b : array-like of float
        Second numeric observation sample (1D sequence, ndarray, or Series).
    test : {'welch', 'mann_whitney'}, default 'welch'
        Statistical test identifier. Accepted aliases include ``'ttest'``,
        ``'t-test'``, ``'welch_t'`` for Welch's t-test and ``'mwu'``,
        ``'wilcoxon'``, ``'rank_sum'`` for Mann-Whitney U.

    Returns
    -------
    float or None
        Two-sided p-value in ``[0, 1]``, or ``None`` when insufficient finite
        observations are available.

    Raises
    ------
    ValueError
        If ``test`` does not match a supported test name or alias.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(9)
    >>> group_a = rng.normal(12.0, 2.0, size=30)
    >>> group_b = rng.normal(14.8, 2.2, size=30)
    >>> p_t = plt.bio.compute_pvalue(group_a, group_b, test="welch")
    >>> p_u = plt.bio.compute_pvalue(group_a, group_b, test="mann_whitney")
    >>> assert p_t is not None and p_u is not None and p_t < 0.01
    """
    return (
        welch_ttest(a, b)
        if _normalize_test_name(test) == "welch"
        else mann_whitney_u(a, b)
    )


def _format_stars(p: float) -> str:
    if not math.isfinite(p) or p < 0.0:
        return "ns"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    return "*" if p < 0.05 else "ns"


def _format_scientific(p: float) -> str:
    if not math.isfinite(p) or p < 0.0:
        return "p = NaN"
    p = min(p, 1.0)
    if p == 0.0 or p < 1e-300:
        return "p < 1e-300"
    if p >= 0.1:
        return f"p = {p:.2f}"
    if p >= 0.01:
        return f"p = {p:.3f}"
    if p >= 0.001:
        return f"p = {p:.4f}"
    exp = math.floor(math.log10(p))
    mantissa = round(p / (10.0**exp), 2)
    if mantissa >= 10.0:
        mantissa /= 10.0
        exp += 1
    return f"p = {mantissa:.2f}e{exp}"


def format_pvalue(pvalue: float, *, format: PValueFormatName | str = "stars") -> str:
    """Format a p-value identically to Plotato's Rust ``PValueFormat``.

    Uses standard significance thresholds (``<1e-4`` -> ``****``,
    ``<1e-3`` -> ``***``, ``<1e-2`` -> ``**``, ``<0.05`` -> ``*``, else ``ns``)
    and adaptive decimal/scientific formatting for numeric labels.

    Parameters
    ----------
    pvalue : float
        Two-sided p-value in ``[0, 1]`` (non-finite or negative values format as
        ``'ns'`` or ``'p = NaN'``).
    format : {'stars', 'scientific', 'both'}, default 'stars'
        Formatting style. Aliases include ``'asterisks'``/``'symbols'`` for
        ``'stars'``, ``'sci'``/``'pvalue'``/``'numeric'`` for ``'scientific'``,
        and ``'full'``/``'stars_and_p'`` for ``'both'``.

    Returns
    -------
    str
        Formatted annotation string ready for significance bracket display.

    Raises
    ------
    ValueError
        If ``format`` is not a recognized format name or alias.

    Examples
    --------
    >>> import plotato as plt
    >>> s_stars = plt.bio.format_pvalue(0.0024, format="stars")
    >>> s_sci = plt.bio.format_pvalue(0.00018, format="scientific")
    >>> s_both = plt.bio.format_pvalue(0.0024, format="both")
    >>> assert s_stars == "**" and "1.80e-4" in s_sci and "**" in s_both
    """
    canonical = _normalize_pvalue_format(format)
    p = float(pvalue)
    if canonical == "stars":
        return _format_stars(p)
    if canonical == "scientific":
        return _format_scientific(p)
    return f"{_format_stars(p)} ({_format_scientific(p)})"


def adjust_pvalues(
    pvalues: Sequence[float | None],
    method: CorrectionMethod | str | None = None,
) -> list[float | None]:
    """Adjust a sequence of p-values for multiple hypothesis testing.

    Supports Bonferroni, step-down Holm-Bonferroni, and Benjamini-Hochberg FDR
    control while preserving ``None`` or non-finite entries in place.

    Parameters
    ----------
    pvalues : sequence of float or None
        Raw two-sided p-values to adjust; ``None`` entries are left untouched
        and excluded from the family size ``m``.
    method : {'bonferroni', 'holm', 'fdr_bh'} or None, default None
        Multiple-testing correction procedure (aliases ``'bh'``/``'fdr'``/
        ``'benjamini_hochberg'`` map to ``'fdr_bh'``; ``'holm_bonferroni'``
        maps to ``'holm'``). ``None`` returns an unadjusted copy.

    Returns
    -------
    list of float or None
        Adjusted p-values clamped to ``[0, 1]`` in the original input order.

    Raises
    ------
    ValueError
        If ``method`` is not ``None`` or a supported correction name.

    Examples
    --------
    >>> import plotato as plt
    >>> raw = [0.001, 0.015, 0.042, 0.28]
    >>> adj_bh = plt.bio.adjust_pvalues(raw, method="fdr_bh")
    >>> adj_bonf = plt.bio.adjust_pvalues(raw, method="bonferroni")
    >>> assert adj_bh[0] <= adj_bonf[0] and adj_bonf[0] == 0.004
    """
    canonical = _normalize_correction_name(method)
    out: list[float | None] = list(pvalues)
    if canonical is None or not out:
        return out

    valid = [
        (i, min(max(float(p), 0.0), 1.0))
        for i, p in enumerate(out)
        if p is not None and math.isfinite(float(p)) and float(p) >= 0.0
    ]
    m = len(valid)
    if m <= 1:
        return out

    if canonical == "bonferroni":
        for i, p in valid:
            out[i] = min(p * m, 1.0)
        return out

    ordered = sorted(valid, key=lambda item: item[1])
    if canonical == "holm":
        running_max = 0.0
        for rank, (orig_idx, p) in enumerate(ordered):
            running_max = max(running_max, min(p * (m - rank), 1.0))
            out[orig_idx] = min(running_max, 1.0)
        return out

    running_min = 1.0
    for rev_idx in range(m - 1, -1, -1):
        orig_idx, p = ordered[rev_idx]
        running_min = min(running_min, (p * m) / float(rev_idx + 1))
        out[orig_idx] = min(running_min, 1.0)
    return out


def _axes_tick_info(
    ax: Axes | _AxesMixinHost,
) -> tuple[dict[str, float], np.ndarray, list[str]]:
    xticks = np.asarray([], dtype=np.float64)
    xticklabels: list[str] = []
    with contextlib.suppress(AttributeError, RuntimeError, TypeError, ValueError):
        xticks = np.asarray(ax.get_xticks(), dtype=np.float64)
    with contextlib.suppress(AttributeError, RuntimeError, TypeError, ValueError):
        xticklabels = [str(lbl.get_text()) for lbl in ax.get_xticklabels()]

    label_to_x: dict[str, float] = {}
    if xticks.size > 0 and len(xticklabels) == int(xticks.size):
        for pos, text in zip(xticks.tolist(), xticklabels):
            if text and math.isfinite(pos) and text not in label_to_x:
                label_to_x[text] = float(pos)
    return label_to_x, xticks, xticklabels


def _extract_group_samples(
    *,
    data: DataContainer | None,
    groups: Mapping[Any, Any] | Sequence[Any] | None,
    x: DataKeyOrArray | None,
    y: DataKeyOrArray | None,
    hue: DataKeyOrArray | None,
    order: Sequence[object] | None,
    hue_order: Sequence[object] | None,
) -> tuple[dict[Any, np.ndarray], list[Any], list[Any], bool]:
    source = groups if groups is not None else data
    if source is None and x is None and y is None:
        return {}, [], [], False

    if x is not None or y is not None:
        if x is None or y is None:
            raise ValueError("both 'x' and 'y' must be provided for long-form data")
        x_arr = _to_numpy_1d(
            _get_column(source, x) if (source is not None and isinstance(x, str)) else x
        )
        y_arr = _to_float64_1d(
            _get_column(source, y) if (source is not None and isinstance(y, str)) else y
        )
        if x_arr.size != y_arr.size:
            raise ValueError(
                f"x length ({x_arr.size}) does not match y length ({y_arr.size})"
            )

        x_list = x_arr.tolist()
        if hue is None:
            buckets: dict[object, list[int]] = {}
            for idx, xv in enumerate(x_list):
                buckets.setdefault(xv, []).append(idx)
            ordered_cats = list(order) if order is not None else list(buckets.keys())
            samples: dict[object, np.ndarray] = {}
            for key, idxs in buckets.items():
                arr = np.ascontiguousarray(y_arr[idxs], dtype=np.float64)
                samples[key] = arr
                samples.setdefault(str(key), arr)
            return samples, ordered_cats, [], False

        hue_arr = _to_numpy_1d(
            _get_column(source, hue)
            if (source is not None and isinstance(hue, str))
            else hue
        )
        if hue_arr.size != y_arr.size:
            raise ValueError(
                f"hue length ({hue_arr.size}) does not match y length ({y_arr.size})"
            )
        hue_list = hue_arr.tolist()
        cat_order_seen = list(dict.fromkeys(x_list))
        hue_order_seen = list(dict.fromkeys(hue_list))
        pair_buckets: dict[tuple[object, object], list[int]] = {}
        for idx, pair_k in enumerate(zip(x_list, hue_list)):
            pair_buckets.setdefault(pair_k, []).append(idx)

        samples = {}
        for (xv, hv), idxs in pair_buckets.items():
            arr = np.ascontiguousarray(y_arr[idxs], dtype=np.float64)
            samples[(xv, hv)] = arr
            samples.setdefault((str(xv), str(hv)), arr)
        return (
            samples,
            list(order) if order is not None else cat_order_seen,
            list(hue_order) if hue_order is not None else hue_order_seen,
            False,
        )

    if isinstance(source, Mapping):
        samples = {}
        for key, vals in source.items():
            arr = _to_float64_1d(vals)
            samples[key] = arr
            samples.setdefault(str(key), arr)
        return (
            samples,
            (list(order) if order is not None else list(source.keys())),
            [],
            False,
        )

    if is_tabular(source, include_duckdb=True):
        cols = table_columns(source)
        samples = {col: _to_float64_1d(_get_column(source, col)) for col in cols}
        return samples, (list(order) if order is not None else cols), [], False

    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        return (
            {idx: _to_float64_1d(vals) for idx, vals in enumerate(source)},
            list(range(len(source))),
            [],
            True,
        )

    raise ValueError(
        "unsupported data container; pass a dict, DataFrame, sequence of arrays, "
        "or long-form data with x and y"
    )
