"""Statistical significance brackets (``stat_annotate``) for Plotato.

Provides a high-level, NumPy-, pandas-, and Polars-friendly interface to
Plotato's pure-Rust significance bracket engine (`add_stat_brackets`,
`welch_ttest_pvalue`, and `mann_whitney_u_pvalue` in ``plotato._plotato``).
"""

from __future__ import annotations

from ._stat_brackets_annotate import stat_annotate
from ._stat_brackets_stats import (
    CorrectionMethod,
    PValueFormatName,
    StatBracketResult,
    StatTestName,
    adjust_pvalues,
    compute_pvalue,
    format_pvalue,
    mann_whitney_u,
    welch_ttest,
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
