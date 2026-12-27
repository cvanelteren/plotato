"""Color normalization classes for Plotato."""

from __future__ import annotations

from ._norms_discrete_power import BoundaryNorm, NoNorm, PowerNorm, SymLogNorm
from ._norms_linear_log import (
    CenteredNorm,
    LogNorm,
    SeaLevelNorm,
    TwoSlopeNorm,
    _apply_norm_scalar_or_array,  # noqa: F401
)

__all__ = [
    "BoundaryNorm",
    "CenteredNorm",
    "LogNorm",
    "NoNorm",
    "PowerNorm",
    "SeaLevelNorm",
    "SymLogNorm",
    "TwoSlopeNorm",
]
