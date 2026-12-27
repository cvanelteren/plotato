"""Statistical significance brackets (``stat_annotate``) for Plotato.

Provides a high-level, NumPy-, pandas-, and Polars-friendly interface to
Plotato's pure-Rust significance bracket engine (`add_stat_brackets`,
`welch_ttest_pvalue`, and `mann_whitney_u_pvalue` in ``plotato._plotato``).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np

from .. import _plotato as _native
from ..data import _get_column, _to_numpy_1d, compute_dodged_offsets
from ._common import (
    coerce_1d_float64,
    is_numeric_scalar,
    is_tabular,
    table_columns,
)

__all__ = [
    "CorrectionMethod",
    "PValueFormatName",
    "StatBracketResult",
    "StatTestName",
    "adjust_pvalues",
    "compute_pvalue",
    "format_pvalue",
    "mann_whitney_u",
    "stat_annotate",
    "welch_ttest",
]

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
    tuple[Any, Any]
    | tuple[Any, Any, float | str | None]
    | tuple[Any, Any, float | str | None, float | None]
    | Mapping[str, Any]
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
    group1: Any
    group2: Any
    pvalue: float | None
    label: str | None
    y: float | None = None
    test: str | None = None


def _to_float64_1d(values: Any) -> np.ndarray:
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


def welch_ttest(a: Any, b: Any) -> float | None:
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


def mann_whitney_u(a: Any, b: Any) -> float | None:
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
    a: Any, b: Any, *, test: StatTestName | str = "welch"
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


def _axes_tick_info(ax: Any) -> tuple[dict[str, float], np.ndarray, list[str]]:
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
    data: Any,
    groups: Mapping[Any, Any] | Sequence[Any] | None,
    x: Any,
    y: Any,
    hue: Any,
    order: Sequence[Any] | None,
    hue_order: Sequence[Any] | None,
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
            buckets: dict[Any, list[int]] = {}
            for idx, xv in enumerate(x_list):
                buckets.setdefault(xv, []).append(idx)
            ordered_cats = list(order) if order is not None else list(buckets.keys())
            samples: dict[Any, np.ndarray] = {}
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
        pair_buckets: dict[tuple[Any, Any], list[int]] = {}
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


def _build_cat_position_map(
    ordered_cats: Sequence[Any],
    tick_label_to_x: Mapping[str, float],
    is_sequence_source: bool,
) -> dict[Any, float]:
    if is_sequence_source:
        return {}
    cat_to_x: dict[Any, float] = {}
    for idx, cat in enumerate(ordered_cats):
        pos = (
            tick_label_to_x[str(cat)]
            if str(cat) in tick_label_to_x
            else (float(cat) if is_numeric_scalar(cat) else float(idx))
        )
        cat_to_x[cat] = pos
        cat_to_x.setdefault(str(cat), pos)
    return cat_to_x


def _resolve_x_position(
    group_id: Any,
    *,
    tick_label_to_x: Mapping[str, float],
    cat_to_x: Mapping[Any, float],
    ordered_hues: Sequence[Any],
    dodge_offsets: Sequence[float],
) -> float:
    if isinstance(group_id, tuple) and len(group_id) == 2 and ordered_hues:
        cat, hue_val = group_id
        base_x = _resolve_x_position(
            cat,
            tick_label_to_x=tick_label_to_x,
            cat_to_x=cat_to_x,
            ordered_hues=(),
            dodge_offsets=(),
        )
        hue_idx = next(
            (
                i
                for i, h in enumerate(ordered_hues)
                if h == hue_val or str(h) == str(hue_val)
            ),
            None,
        )
        if hue_idx is None:
            raise ValueError(
                f"unknown hue level {hue_val!r}; available levels: {list(ordered_hues)!r}"
            )
        return float(base_x + dodge_offsets[hue_idx])

    if isinstance(group_id, str) and group_id in tick_label_to_x:
        return tick_label_to_x[group_id]
    if group_id in cat_to_x:
        return cat_to_x[group_id]
    if not is_numeric_scalar(group_id):
        if str(group_id) in tick_label_to_x:
            return tick_label_to_x[str(group_id)]
        if str(group_id) in cat_to_x:
            return cat_to_x[str(group_id)]
    else:
        val = float(group_id)
        if not math.isfinite(val):
            raise ValueError(f"group coordinate must be finite, got {group_id!r}")
        return val

    available = sorted(set(tick_label_to_x) | {str(k) for k in cat_to_x})
    raise ValueError(
        f"cannot resolve group {group_id!r} to an x-coordinate; "
        f"known tick/category labels: {available}"
    )


def _resolve_samples_for_group(
    group_id: Any,
    *,
    samples_by_key: Mapping[Any, np.ndarray],
    is_sequence_source: bool,
    xticks: np.ndarray,
    xticklabels: Sequence[str],
) -> np.ndarray | None:
    if is_sequence_source:
        n_groups = len(samples_by_key)
        if isinstance(group_id, str) and len(xticklabels) == n_groups:
            for idx, lbl in enumerate(xticklabels):
                if lbl == group_id:
                    return samples_by_key[idx]
        if is_numeric_scalar(group_id) and xticks.size == n_groups:
            target = float(group_id)
            for idx, pos in enumerate(xticks.tolist()):
                if math.isclose(pos, target, rel_tol=1e-9, abs_tol=1e-9):
                    return samples_by_key[idx]
        if isinstance(group_id, (int, np.integer)) and not isinstance(
            group_id, (bool, np.bool_)
        ):
            idx = int(group_id)
            return samples_by_key[idx] if 0 <= idx < n_groups else None
        return None

    for key in (
        group_id,
        str(group_id),
        (str(group_id[0]), str(group_id[1]))
        if isinstance(group_id, tuple) and len(group_id) == 2
        else None,
    ):
        if key is not None and key in samples_by_key:
            return samples_by_key[key]
    return None


def _lookup_pair_override(
    mapping: Mapping[tuple[Any, Any], Any] | Sequence[Any] | None,
    index: int,
    g1: Any,
    g2: Any,
    total_pairs: int,
    name: str,
) -> Any:
    if mapping is None:
        return None
    if isinstance(mapping, Mapping):
        return mapping.get((g1, g2), mapping.get((g2, g1)))
    if len(mapping) != total_pairs:
        raise ValueError(
            f"{name} length ({len(mapping)}) must match pairs length ({total_pairs})"
        )
    return mapping[index]


def _unpack_pair(
    pair: PairSpec, index: int
) -> tuple[Any, Any, str | None, float | None, float | None]:
    if isinstance(pair, Mapping):
        for k1, k2 in (("x1", "x2"), ("group1", "group2"), ("a", "b")):
            if k1 in pair and k2 in pair:
                g1, g2 = pair[k1], pair[k2]
                break
        else:
            raise ValueError(
                f"pair dict at index {index} must contain ('x1', 'x2') or ('group1', 'group2')"
            )
        label = pair.get("label")
        raw_p = pair.get("pvalue", pair.get("p"))
        raw_y = pair.get("y")
        return (
            g1,
            g2,
            str(label) if label is not None else None,
            float(raw_p) if raw_p is not None else None,
            float(raw_y) if raw_y is not None else None,
        )

    if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence):
        raise TypeError(
            f"pair at index {index} must be a 2-, 3-, or 4-tuple or dict, got {type(pair).__name__}"
        )
    if not (2 <= len(pair) <= 4):
        raise ValueError(
            f"pair at index {index} must have 2 to 4 elements, got {len(pair)}"
        )

    g1, g2 = pair[0], pair[1]
    label: str | None = None
    pvalue: float | None = None
    y_val: float | None = None
    if len(pair) >= 3 and pair[2] is not None:
        if isinstance(pair[2], str):
            label = pair[2]
        elif is_numeric_scalar(pair[2]):
            pvalue = float(pair[2])
        else:
            raise ValueError(
                f"pair third element at index {index} must be a label str or numeric p-value"
            )
    if len(pair) == 4 and pair[3] is not None:
        if not is_numeric_scalar(pair[3]):
            raise ValueError(
                f"pair fourth element (y) at index {index} must be numeric"
            )
        y_val = float(pair[3])
    return g1, g2, label, pvalue, y_val


def stat_annotate(
    ax: Any,
    pairs: Sequence[PairSpec],
    *,
    data: Any = None,
    x: Any = None,
    y: Any = None,
    hue: Any = None,
    order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    groups: Mapping[Any, Any] | Sequence[Any] | None = None,
    pvalues: (
        Sequence[float | str | None]
        | Mapping[tuple[Any, Any], float | str | None]
        | None
    ) = None,
    labels: Sequence[str | None] | Mapping[tuple[Any, Any], str | None] | None = None,
    test: StatTestName | str = "welch",
    format: PValueFormatName | str = "stars",
    correction: CorrectionMethod | str | None = None,
    y_start: float | None = None,
    y_base: float | None = None,
    color: str | None = None,
    text_color: str | None = None,
    linewidth: float = 0.9,
    linestyle: str = "-",
    fontsize: float = 8.5,
    font_weight: str = "normal",
    tip_height_frac: float = 0.025,
    tier_step_frac: float = 0.09,
    base_offset_frac: float = 0.06,
    text_offset_frac: float = 0.015,
    top_headroom_frac: float = 0.08,
    hide_ns: bool = False,
    alpha: float = 0.05,
    auto_expand_ylim: bool = True,
    dodge_width: float = 0.8,
    zorder: int = 15,
) -> list[StatBracketResult]:
    """Draw statistical significance brackets above pairwise comparisons on ``ax``.

    Automatically resolves categorical tick positions (including dodged ``hue``
    sub-groups), optionally computes two-sample p-values in Rust with multiple-
    testing correction, stacks overlapping brackets into non-colliding tiers,
    and expands y-limits for clean publication headroom.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes containing the box, violin, bar, or scatter plot.
    pairs : sequence of PairSpec
        Pairwise comparisons to annotate. Each element may be a 2-tuple
        ``(g1, g2)``, a 3-tuple ``(g1, g2, pvalue_or_label)``, a 4-tuple
        ``(g1, g2, pvalue_or_label, y)``, or a dict with ``x1``/``x2`` (or
        ``group1``/``group2``) plus optional ``pvalue``, ``label``, and ``y``.
        Group identifiers may be category names, numeric x-coordinates, or
        ``(category, hue_level)`` 2-tuples for dodged plots.
    data : pandas.DataFrame, polars.DataFrame, Mapping, sequence, or None, optional
        Dataset used to compute p-values when explicit ``pvalues``/``labels``
        are not supplied: a long-form DataFrame (with ``x`` and ``y``), a wide
        DataFrame, a ``{group: samples}`` mapping, or a sequence of arrays.
    x : str, array-like, or None, optional
        Category column name in ``data`` or 1D category vector for long-form input.
    y : str, array-like, or None, optional
        Numeric response column name in ``data`` or 1D value vector for long-form input.
    hue : str, array-like, or None, optional
        Optional sub-group column name or vector for dodged grouped comparisons.
    order : sequence of Any, optional
        Explicit category ordering along the x-axis when resolving group names.
    hue_order : sequence of Any, optional
        Explicit sub-group ordering used to compute dodged horizontal offsets.
    groups : Mapping of group to array-like or sequence of array-like, optional
        Explicit per-group sample collections overriding ``data``.
    pvalues : sequence or Mapping of (g1, g2) to float/str/None, optional
        Precomputed p-values or text labels aligned with ``pairs`` or keyed by
        ``(g1, g2)`` pair tuples (order-insensitive).
    labels : sequence or Mapping of (g1, g2) to str/None, optional
        Explicit text annotations overriding formatted p-values per pair.
    test : {'welch', 'mann_whitney'}, default 'welch'
        Statistical test executed in Rust when computing p-values from samples.
    format : {'stars', 'scientific', 'both'}, default 'stars'
        Formatting style applied to numeric p-values.
    correction : {'bonferroni', 'holm', 'fdr_bh'} or None, optional
        Optional multiple-testing correction applied across all tested pairs.
    y_start : float, optional
        Explicit starting y-coordinate for the lowest bracket tier (mutually
        exclusive with conflicting ``y_base``).
    y_base : float, optional
        Alias for ``y_start``.
    color : str, optional
        Stroke color for bracket lines (hex string or named CSS color).
    text_color : str, optional
        Text color for significance labels; defaults to ``color`` or theme foreground.
    linewidth : float, default 0.9
        Stroke width in points for bracket lines and vertical ticks.
    linestyle : str, default '-'
        Line style for bracket lines (``'-'``, ``'--'``, ``':'``, ``'-.'``).
    fontsize : float, default 8.5
        Font size in points for bracket p-value / star labels.
    font_weight : str, default 'normal'
        Font weight for bracket labels (for example ``'normal'`` or ``'bold'``).
    tip_height_frac : float, default 0.025
        Length of downward bracket ticks as a fraction of the current y-axis span.
    tier_step_frac : float, default 0.09
        Vertical spacing between stacked bracket tiers as a fraction of y-span.
    base_offset_frac : float, default 0.06
        Gap between the highest plotted data value and the first bracket tier
        as a fraction of y-span.
    text_offset_frac : float, default 0.015
        Vertical gap between the horizontal bracket bar and its text label.
    top_headroom_frac : float, default 0.08
        Extra headroom added above the highest bracket when ``auto_expand_ylim=True``.
    hide_ns : bool, default False
        If ``True``, omit brackets whose (adjusted) p-value is ``>= alpha``.
    alpha : float, default 0.05
        Significance threshold used when ``hide_ns=True``.
    auto_expand_ylim : bool, default True
        Whether to automatically extend the upper y-axis limit so stacked
        brackets and labels never clip outside the axes box.
    dodge_width : float, default 0.8
        Total horizontal width spanned by dodged ``hue`` groups within a category.
    zorder : int, default 15
        Drawing layer order for bracket paths and text annotations.

    Returns
    -------
    list of StatBracketResult
        Resolved coordinates, p-values, and rendered labels for every displayed
        significance bracket.

    Raises
    ------
    TypeError
        If ``ax`` is not a Plotato :class:`Axes` or a pair spec has an invalid type.
    ValueError
        If group names cannot be resolved, sample data is missing for an
        unlabeled pair, or ``test``/``format``/``correction`` is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(27)
    >>> cohorts = {
    ...     "Vehicle": rng.normal(12.0, 2.1, size=24),
    ...     "Low Dose": rng.normal(15.4, 2.3, size=24),
    ...     "High Dose": rng.normal(19.8, 2.0, size=24),
    ... }
    >>> fig, ax = plt.subplots(figsize=(5.4, 3.8))
    >>> ax.boxplot(list(cohorts.values()), labels=list(cohorts.keys()))
    >>> brackets = plt.bio.stat_annotate(
    ...     ax,
    ...     pairs=[("Vehicle", "Low Dose"), ("Vehicle", "High Dose"), ("Low Dose", "High Dose")],
    ...     groups=cohorts,
    ...     test="welch",
    ...     correction="holm",
    ...     format="both",
    ... )
    >>> ax.format(title="Cytokine Response Across Dose Groups", ylabel=r"IL-6 concentration ($c$, pg/mL)")
    >>> fig.save("stat_annotate_brackets.svg")
    """
    if not hasattr(ax, "_handle") or not hasattr(ax, "_id"):
        raise TypeError("ax must be a Plotato Axes instance with _handle and _id")

    pair_list = list(pairs)
    if not pair_list:
        return []

    if (
        y_start is not None
        and y_base is not None
        and not math.isclose(float(y_start), float(y_base), rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError("pass either 'y_start' or 'y_base', not conflicting values")
    raw_y_base = y_start if y_start is not None else y_base
    effective_y_base = (
        float(raw_y_base)
        if raw_y_base is not None and math.isfinite(float(raw_y_base))
        else None
    )

    canonical_test = _normalize_test_name(test)
    canonical_fmt = _normalize_pvalue_format(format)
    _normalize_correction_name(correction)

    tick_label_to_x, xticks, xticklabels = _axes_tick_info(ax)
    samples_by_key, ordered_cats, ordered_hues, is_seq_source = _extract_group_samples(
        data=data,
        groups=groups,
        x=x,
        y=y,
        hue=hue,
        order=order,
        hue_order=hue_order,
    )
    cat_to_x = _build_cat_position_map(ordered_cats, tick_label_to_x, is_seq_source)
    dodge_offsets = (
        compute_dodged_offsets(len(ordered_hues), dodge_width)[0]
        if ordered_hues
        else []
    )

    n_pairs = len(pair_list)
    staged: list[dict[str, Any]] = []
    raw_pvalues: list[float | None] = []

    for idx, pair in enumerate(pair_list):
        g1, g2, label, pvalue, explicit_y = _unpack_pair(pair, idx)
        x1 = _resolve_x_position(
            g1,
            tick_label_to_x=tick_label_to_x,
            cat_to_x=cat_to_x,
            ordered_hues=ordered_hues,
            dodge_offsets=dodge_offsets,
        )
        x2 = _resolve_x_position(
            g2,
            tick_label_to_x=tick_label_to_x,
            cat_to_x=cat_to_x,
            ordered_hues=ordered_hues,
            dodge_offsets=dodge_offsets,
        )

        ov_p = _lookup_pair_override(pvalues, idx, g1, g2, n_pairs, "pvalues")
        ov_lbl = _lookup_pair_override(labels, idx, g1, g2, n_pairs, "labels")
        used_test: str | None = None

        if ov_p is not None:
            if isinstance(ov_p, str):
                label, pvalue = ov_p, None
            elif is_numeric_scalar(ov_p):
                pvalue = float(ov_p)
            else:
                raise ValueError(
                    f"pvalues entry at index {idx} must be numeric, str, or None"
                )
        if ov_lbl is not None:
            label = str(ov_lbl)

        if label is None and pvalue is None:
            if not samples_by_key:
                raise ValueError(
                    f"pair at index {idx} ({g1!r}, {g2!r}) has no explicit pvalue/label "
                    "and no sample data was provided"
                )
            arr1 = _resolve_samples_for_group(
                g1,
                samples_by_key=samples_by_key,
                is_sequence_source=is_seq_source,
                xticks=xticks,
                xticklabels=xticklabels,
            )
            arr2 = _resolve_samples_for_group(
                g2,
                samples_by_key=samples_by_key,
                is_sequence_source=is_seq_source,
                xticks=xticks,
                xticklabels=xticklabels,
            )
            if arr1 is None or arr2 is None:
                missing = g1 if arr1 is None else g2
                raise ValueError(
                    f"could not find sample data for group {missing!r} in pair {idx}"
                )
            pvalue = compute_pvalue(arr1, arr2, test=canonical_test)
            used_test = canonical_test

        if explicit_y is not None and not math.isfinite(explicit_y):
            explicit_y = None

        raw_pvalues.append(pvalue if label is None else None)
        staged.append(
            {
                "x1": x1,
                "x2": x2,
                "g1": g1,
                "g2": g2,
                "label": label,
                "raw_p": pvalue,
                "y": explicit_y,
                "test": used_test,
            }
        )

    adjusted = adjust_pvalues(raw_pvalues, method=correction)
    alpha_eff = (
        float(alpha) if math.isfinite(float(alpha)) and float(alpha) > 0.0 else 0.05
    )
    rust_brackets: list[dict[str, Any]] = []
    results: list[StatBracketResult] = []

    for item, adj_p in zip(staged, adjusted):
        final_p = adj_p if item["label"] is None else item["raw_p"]
        explicit_label = item["label"]

        if explicit_label is not None:
            is_ns = explicit_label.strip().lower() == "ns"
            display_label: str | None = (
                None
                if (hide_ns and is_ns) or not explicit_label.strip()
                else explicit_label
            )
        elif final_p is not None:
            is_ns = (not math.isfinite(final_p)) or (final_p >= alpha_eff)
            display_label = (
                None
                if (hide_ns and is_ns)
                else format_pvalue(final_p, format=canonical_fmt)
            )
        else:
            display_label = None

        results.append(
            StatBracketResult(
                x1=item["x1"],
                x2=item["x2"],
                group1=item["g1"],
                group2=item["g2"],
                pvalue=final_p,
                label=display_label,
                y=item["y"],
                test=item["test"],
            )
        )
        if explicit_label is None and final_p is None:
            continue
        rust_brackets.append(
            {
                "x1": item["x1"],
                "x2": item["x2"],
                "label": explicit_label,
                "pvalue": final_p,
                "y": item["y"],
            }
        )

    if rust_brackets:
        ax._handle.add_stat_brackets(
            ax._id,
            rust_brackets,
            color=color,
            text_color=text_color,
            linewidth=float(linewidth),
            linestyle=str(linestyle),
            fontsize=float(fontsize),
            font_weight=str(font_weight),
            pvalue_format=canonical_fmt,
            tip_height_frac=float(tip_height_frac),
            tier_step_frac=float(tier_step_frac),
            base_offset_frac=float(base_offset_frac),
            text_offset_frac=float(text_offset_frac),
            top_headroom_frac=float(top_headroom_frac),
            hide_ns=bool(hide_ns),
            alpha=float(alpha),
            auto_expand_ylim=bool(auto_expand_ylim),
            y_base=effective_y_base,
            zorder=int(zorder),
        )

    return results
