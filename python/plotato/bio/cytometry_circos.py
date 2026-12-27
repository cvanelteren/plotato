"""Circos genomic ideograms and flow-cytometry polygon gating wrappers for Plotato.

High-level, NumPy/Pandas/Polars-friendly Python interfaces backed by
``plotato._plotato`` Rust core primitives (``add_circos_ideogram`` and
``add_cytometry_gate``), ensuring identical rendering across all backends.
"""

from __future__ import annotations

from ._cytometry_circos_circos import circos
from ._cytometry_circos_gate import cytometry_gate
from ._cytometry_circos_types import (
    CircosArcLayout,
    CircosLayout,
    CircosTrackKind,
    CytometryGateResult,
    CytometryPlotMode,
    LogicleParams,
)

__all__ = [
    "CircosArcLayout",
    "CircosLayout",
    "CircosTrackKind",
    "CytometryGateResult",
    "CytometryPlotMode",
    "LogicleParams",
    "circos",
    "cytometry_gate",
]
