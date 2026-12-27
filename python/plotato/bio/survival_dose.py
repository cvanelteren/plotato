"""Biostatistics and pharmacology plots for Plotato: Kaplan-Meier and 4PL dose-response.

High-level, NumPy-, pandas-, and polars-friendly wrappers around Plotato's
pure-Rust survival analysis and 4-parameter logistic (Hill) primitives:
:func:`kaplan_meier`, :func:`dose_response`, :func:`compute_kaplan_meier`,
:func:`logrank_test`, :func:`compute_number_at_risk`, and :func:`fit_hill_4pl`.
"""

from __future__ import annotations

from ._survival_dose_curve import dose_response
from ._survival_dose_km import kaplan_meier
from ._survival_dose_stats import (
    compute_kaplan_meier,
    compute_number_at_risk,
    fit_hill_4pl,
    logrank_test,
)
from ._survival_dose_types import (
    DoseResponseResult,
    HillFitResult,
    KaplanMeierResult,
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
