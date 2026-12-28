"""Scale and color normalization descriptors for Plotato."""

from __future__ import annotations

from ._scales_advanced import (
    CutoffScale,
    DatetimeScale,
    ExpScale,
    FuncScale,
    InverseScale,
    MercatorLatitudeScale,
    SineLatitudeScale,
)
from ._scales_basic import (
    AsinhScale,
    BaseScale,
    LinearScale,
    LogitScale,
    LogScale,
    PowerScale,
    SymlogScale,
    SymmetricalLogScale,
    _apply_array_or_scalar,  # noqa: F401
)
from ._scales_logicle import (
    _SCALE_REGISTRY,  # noqa: F401
    SCALES_PRESETS,
    LogicleScale,
    Scale,
    _solve_logicle_d,  # noqa: F401
)
from ._scales_norms import (
    _NORM_TYPES,  # noqa: F401
    DiscreteNorm,
    DivergingNorm,
    LinearNorm,
    Norm,
    Normalize,
    SegmentedNorm,
    _coerce_mpl_norm,  # noqa: F401
)
from .norms import (
    BoundaryNorm,
    CenteredNorm,
    LogNorm,
    NoNorm,
    PowerNorm,
    SeaLevelNorm,
    SymLogNorm,
    TwoSlopeNorm,
)

__all__ = [
    "BaseScale",
    "LinearScale",
    "LogScale",
    "SymmetricalLogScale",
    "SymlogScale",
    "AsinhScale",
    "LogitScale",
    "PowerScale",
    "ExpScale",
    "InverseScale",
    "CutoffScale",
    "FuncScale",
    "MercatorLatitudeScale",
    "SineLatitudeScale",
    "DatetimeScale",
    "LogicleScale",
    "SCALES_PRESETS",
    "Scale",
    "LinearNorm",
    "Normalize",
    "DiscreteNorm",
    "DivergingNorm",
    "SegmentedNorm",
    "LogNorm",
    "TwoSlopeNorm",
    "SeaLevelNorm",
    "BoundaryNorm",
    "PowerNorm",
    "SymLogNorm",
    "CenteredNorm",
    "NoNorm",
    "Norm",
]
