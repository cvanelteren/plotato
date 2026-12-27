"""High-level chemical spectroscopy plotting helpers for Plotato.

Wraps Plotato's native Rust spectroscopy primitives (:func:`nmr_spectrum`,
:func:`ir_spectrum`, :func:`ms_mirror`) plus the unified :func:`spectrum`
dispatcher.
"""

from __future__ import annotations

from ._spectroscopy_common import (
    ColorSpec,
    GenericSpectrumResult,
    IrBandInput,
    IrSpectrumResult,
    IrSplitScaleInput,
    MsMirrorResult,
    MsNeutralLossInput,
    MsPeakMatch,
    NmrIntegralInput,
    NmrMultipletInput,
    NmrSpectrumResult,
    SingleMsResult,
)
from ._spectroscopy_ms import ms_mirror, spectrum
from ._spectroscopy_nmr_ir import ir_spectrum, nmr_spectrum

__all__ = [
    "ColorSpec",
    "GenericSpectrumResult",
    "IrBandInput",
    "IrSpectrumResult",
    "IrSplitScaleInput",
    "MsMirrorResult",
    "MsNeutralLossInput",
    "MsPeakMatch",
    "NmrIntegralInput",
    "NmrMultipletInput",
    "NmrSpectrumResult",
    "SingleMsResult",
    "ir_spectrum",
    "ms_mirror",
    "nmr_spectrum",
    "spectrum",
]
