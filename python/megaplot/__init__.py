"""MegaPlot — High-speed Rust scientific plotting engine with UltraPlot defaults."""

from __future__ import annotations

from ._megaplot import (
    available_backends,
    available_colormaps,
    available_cycles,
    available_geo_projections,
    available_themes,
    version,
)
from .axes import Axes, Mappable
from .figure import AxesGrid, Figure, figure, get_backend, set_backend, subplots
from .norms import BoundaryNorm, LogNorm, TwoSlopeNorm

__version__: str = version()

__all__ = [
    "subplots",
    "figure",
    "Figure",
    "Axes",
    "AxesGrid",
    "Mappable",
    "LogNorm",
    "TwoSlopeNorm",
    "BoundaryNorm",
    "set_backend",
    "get_backend",
    "available_backends",
    "available_geo_projections",
    "available_colormaps",
    "available_cycles",
    "available_themes",
    "__version__",
]
