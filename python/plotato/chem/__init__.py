"""Chemistry, spectroscopy, electrochemistry, and phase diagram plots for Plotato.

Re-exports reaction coordinate energy diagrams, chemical formula formatting,
NMR/IR/MS spectroscopy plots, cyclic voltammetry, Nyquist/Bode impedance,
Arrhenius kinetics, lever-rule tie lines, and 2D skeletal molecular structures.

Examples
--------
>>> import plotato as plt
>>> from plotato import chem
>>> states = [("SM", 0.0), ("TS1", 19.2), ("INT", 7.4), ("Product", -8.5)]
>>> fig, ax = plt.subplots(refwidth=4.0)
>>> chem.energy_diagram(ax, states, ylabel=r"Free energy ($\\Delta G$, kcal/mol)")
>>> ax.format(title="Catalytic Reaction Coordinate")
>>> assert "<svg" in fig.to_svg()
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
