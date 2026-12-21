"""Chemistry, spectroscopy, electrochemistry, and phase diagram plots for Plotato.

Re-exports reaction coordinate energy diagrams, chemical formula formatting,
NMR/IR/MS spectroscopy plots, cyclic voltammetry, Nyquist/Bode impedance,
Arrhenius kinetics, lever-rule tie lines, and 2D skeletal molecular structures.
"""

from __future__ import annotations

from .electrochem import (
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
    arrhenius,
    bode,
    cyclic_voltammetry,
    nyquist,
)
from .energy import (
    ConnectorStyle,
    EnergyBracket,
    EnergyPathway,
    EnergyState,
    energy_diagram,
)
from .formula import (
    ce,
    format_chem,
)
from .phase_mol import (
    molecule2d,
    tie_line,
)
from .spectroscopy import (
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
    ir_spectrum,
    ms_mirror,
    nmr_spectrum,
    spectrum,
)

__all__ = [
    # Electrochemistry & kinetics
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
    # Reaction energy diagrams
    "ConnectorStyle",
    "EnergyBracket",
    "EnergyPathway",
    "EnergyState",
    "energy_diagram",
    # Chemical formula markup
    "ce",
    "format_chem",
    # Phase diagrams & 2D molecules
    "molecule2d",
    "tie_line",
    # Spectroscopy (NMR, IR, MS)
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
