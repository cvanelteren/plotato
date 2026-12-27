"""Electrochemistry and chemical kinetics plotting helpers for Plotato.

High-level Python wrappers over Plotato's pure-Rust electrochemistry primitives
on ``FigureHandle`` (cyclic voltammetry, Nyquist/Bode impedance, and
Arrhenius/Eyring kinetics).
"""

from __future__ import annotations

from ._electrochem_bode import arrhenius, bode
from ._electrochem_common import (
    ArrheniusMode,
    ArrheniusResult,
    BodeResult,
    CvConvention,
    CvPeakDict,
    CyclicVoltammetryResult,
    FrequencyCalloutDict,
    NyquistResult,
    RandlesFitDict,
    TopAxisTickDict,
)
from ._electrochem_voltammetry import cyclic_voltammetry, nyquist

__all__ = [
    "ArrheniusMode",
    "ArrheniusResult",
    "BodeResult",
    "CvConvention",
    "CvPeakDict",
    "CyclicVoltammetryResult",
    "FrequencyCalloutDict",
    "NyquistResult",
    "RandlesFitDict",
    "TopAxisTickDict",
    "arrhenius",
    "bode",
    "cyclic_voltammetry",
    "nyquist",
]
