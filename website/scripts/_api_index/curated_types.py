"""Curated runnable Python examples for utility functions, result types, constants, and type aliases."""

from __future__ import annotations

from typing import Any

CURATED_TYPES: dict[str, dict[str, Any]] = {
    "plt.available_palettes": {
        "example": """import numpy as np
import plotato as plt

names = plt.available_palettes()
palette = plt.get_colors("okabe_ito", 4)
x = np.linspace(0.0, 4.0 * np.pi, 80)
fig, ax = plt.subplots(refwidth=3.8)
for idx, color in enumerate(palette):
    ax.plot(x, np.sin(x + 0.5 * idx), color=color, label=f"Mode {idx + 1}")
ax.format(xlabel=r"Phase ($\\theta$)", ylabel="Amplitude ($y$)", title=f"{len(names)} Built-In Palettes")
fig.save("palettes.svg")""",
    },
    "plt.hypsometric_colormaps": {
        "example": """import numpy as np
import plotato as plt

cmaps = plt.hypsometric_colormaps()
x = np.linspace(-3.0, 3.0, 48)
X, Y = np.meshgrid(x, x)
dem = 2200.0 * np.exp(-0.35 * (X ** 2 + Y ** 2)) - 350.0
fig, ax = plt.subplots(refwidth=3.8)
m = ax.hillshade(dem, cmap=cmaps[0], vert_exag=2.0)
ax.colorbar(m, loc="r", label="Elevation ($z$, m)")
fig.save("hypsometric.svg")""",
    },
    # --- plotato.bio type aliases ---
    "plotato.bio.CircosTrackKind": {
        "example": """import plotato as plt
from plotato.bio import CircosTrackKind

track_kind: CircosTrackKind = "bar"
sectors = [("chr1", 100.0), ("chr2", 80.0), ("chr3", 70.0)]
tracks = [{"kind": track_kind, "sector": "chr1", "positions": [15.0, 45.0, 75.0], "values": [0.4, 0.9, 0.6]}]
fig, ax = plt.subplots(refwidth=3.8)
plt.bio.circos(ax, sectors, tracks=tracks)
fig.save("circos_track.svg")""",
    },
    "plotato.bio.CladeHighlightItem": {
        "example": """import plotato as plt
from plotato.bio import CladeHighlightItem

newick = "((Human:0.12,Chimp:0.11):0.18,(Mouse:0.25,Rat:0.22):0.15);"
highlight: CladeHighlightItem = (["Human", "Chimp"], "#dbeafe", "Primates")
fig, ax = plt.subplots(refwidth=4.0)
plt.bio.phylo_tree(ax, newick, highlights=[highlight])
fig.save("phylo_clade.svg")""",
    },
    "plotato.bio.CorrectionMethod": {
        "example": """import numpy as np
import plotato as plt
from plotato.bio import CorrectionMethod

rng = np.random.default_rng(7)
method: CorrectionMethod = "bh"
groups = [rng.normal(0.0, 1.0, 24), rng.normal(1.2, 1.0, 24), rng.normal(1.8, 1.0, 24)]
fig, ax = plt.subplots(refwidth=3.8)
ax.boxplot(groups)
plt.bio.stat_annotate(ax, [(0, 1), (0, 2)], groups=groups, correction=method)
ax.format(xlabel="Cohort ($g$)", ylabel="Response ($y$)")
fig.save("stat_correction.svg")""",
    },
    "plotato.bio.CytometryPlotMode": {
        "example": """import numpy as np
import plotato as plt
from plotato.bio import CytometryPlotMode

rng = np.random.default_rng(11)
mode: CytometryPlotMode = "hexbin"
x = rng.normal(4.2, 0.6, 200)
y = rng.normal(3.8, 0.5, 200)
gate = [(3.4, 3.0), (5.0, 3.0), (5.0, 4.6), (3.4, 4.6)]
fig, ax = plt.subplots(refwidth=3.8)
plt.bio.cytometry_gate(ax, x, y, gate, plot_mode=mode)
fig.save("cytometry_mode.svg")""",
    },
    "plotato.bio.PhyloLayout": {
        "example": """import plotato as plt
from plotato.bio import PhyloLayout

layout: PhyloLayout = "rectangular"
newick = "((A:0.2,B:0.3):0.15,(C:0.25,D:0.18):0.22);"
fig, ax = plt.subplots(refwidth=4.0)
coords = plt.bio.phylo_tree(ax, newick, layout=layout)
ax.format(title=f"Phylogeny ({len(coords)} nodes)")
fig.save("phylo_layout.svg")""",
    },
    "plotato.bio.PValueFormatName": {
        "example": """import numpy as np
import plotato as plt
from plotato.bio import PValueFormatName

rng = np.random.default_rng(13)
fmt: PValueFormatName = "stars"
groups = [rng.normal(2.0, 0.7, 20), rng.normal(3.6, 0.7, 20)]
fig, ax = plt.subplots(refwidth=3.8)
ax.boxplot(groups)
plt.bio.stat_annotate(ax, [(0, 1)], groups=groups, format=fmt)
ax.format(xlabel="Group ($g$)", ylabel="Expression ($E$)")
fig.save("pvalue_format.svg")""",
    },
    "plotato.bio.RamachandranClass": {
        "example": """import numpy as np
import plotato as plt
from plotato.bio import RamachandranClass

rng = np.random.default_rng(17)
target_class: RamachandranClass = "favored"
phi = rng.normal(-62.0, 12.0, 40)
psi = rng.normal(-42.0, 12.0, 40)
fig, ax = plt.subplots(refwidth=3.6)
res = plt.bio.ramachandran(ax, phi, psi)
assert target_class in res["classifications"]
fig.save("ramachandran_class.svg")""",
    },
    "plotato.bio.RecistCode": {
        "example": """import plotato as plt
from plotato.bio import RecistCode

responses: list[RecistCode] = ["CR", "PR", "PR", "SD", "PD"]
changes = [-100.0, -58.0, -34.0, -8.0, 32.0]
fig, ax = plt.subplots(refwidth=4.0)
plt.bio.waterfall(ax, changes, responses=responses)
ax.format(ylabel=r"Tumor change ($\\Delta V$, %)")
fig.save("recist_waterfall.svg")""",
    },
    "plotato.bio.StatTestName": {
        "example": """import numpy as np
import plotato as plt
from plotato.bio import StatTestName

rng = np.random.default_rng(23)
test: StatTestName = "welch"
groups = [rng.normal(5.0, 1.0, 22), rng.normal(6.8, 1.1, 22)]
fig, ax = plt.subplots(refwidth=3.8)
ax.boxplot(groups)
plt.bio.stat_annotate(ax, [(0, 1)], groups=groups, test=test)
ax.format(xlabel="Arm ($g$)", ylabel="Biomarker ($B$)")
fig.save("stat_test.svg")""",
    },
    # --- plotato.chem types, dataclasses, and TypedDicts ---
    "plotato.chem.ArrheniusMode": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import ArrheniusMode

mode: ArrheniusMode = "arrhenius"
temps = np.array([295.0, 310.0, 325.0, 340.0, 355.0])
rates = 2.0e8 * np.exp(-48000.0 / (8.314462618 * temps))
fig, ax = plt.subplots(refwidth=3.8)
plt.chem.arrhenius(ax, temps, rates, mode=mode)
fig.save("arrhenius_mode.svg")""",
    },
    "plotato.chem.ArrheniusResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import ArrheniusResult

temps = np.array([290.0, 305.0, 320.0, 335.0, 350.0])
rates = 1.5e9 * np.exp(-52000.0 / (8.314462618 * temps))
fig, ax = plt.subplots(refwidth=3.8)
res: ArrheniusResult = plt.chem.arrhenius(ax, temps, rates)
ax.format(title=f"Ea = {res['ea_kj_mol']:.1f} kJ/mol")
fig.save("arrhenius_result.svg")""",
    },
    "plotato.chem.BodeResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import BodeResult

freqs = np.logspace(0, 5, 60)
omega = 2.0 * np.pi * freqs
z = 15.0 + 120.0 / (1.0 + 1j * omega * 120.0 * 1.5e-5)
res: BodeResult = plt.chem.bode(freqs, z)
res.ax_mag.format(title=f"Peak phase {res.peak_phase_deg:.1f} deg")
res.fig.save("bode_result.svg")""",
    },
    "plotato.chem.ColorSpec": {
        "example": """import plotato as plt
from plotato.chem import ColorSpec, EnergyState

accent: ColorSpec = "#0284c7"
states = [EnergyState("SM", 0.0, color=accent), EnergyState("TS", 16.5, is_transition_state=True), EnergyState("P", -9.0)]
fig, ax = plt.subplots(refwidth=3.8)
plt.chem.energy_diagram(ax, states)
fig.save("chem_colorspec.svg")""",
    },
    "plotato.chem.ConnectorStyle": {
        "example": """import plotato as plt
from plotato.chem import ConnectorStyle

style: ConnectorStyle = "smooth"
states = [("Reactant", 0.0), ("TS1", 17.8), ("Intermediate", 5.2), ("Product", -7.6)]
fig, ax = plt.subplots(refwidth=4.0)
plt.chem.energy_diagram(ax, states, connectors=style)
fig.save("connector_style.svg")""",
    },
    "plotato.chem.CvConvention": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import CvConvention

conv: CvConvention = "iupac"
s = np.linspace(0.0, 2.0 * np.pi, 160)
pot = 0.25 + 0.50 * np.sin(s)
cur = 0.8 * np.exp(-((pot - 0.30) / 0.10) ** 2) * (np.cos(s) >= 0) - 0.7 * np.exp(-((pot - 0.20) / 0.10) ** 2) * (np.cos(s) < 0)
fig, ax = plt.subplots(refwidth=3.8)
plt.chem.cyclic_voltammetry(ax, pot, cur, convention=conv)
fig.save("cv_convention.svg")""",
    },
    "plotato.chem.CvPeakDict": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import CvPeakDict

s = np.linspace(0.0, 2.0 * np.pi, 160)
pot = 0.25 + 0.50 * np.sin(s)
cur = 0.85 * np.exp(-((pot - 0.32) / 0.10) ** 2) * (np.cos(s) >= 0) - 0.75 * np.exp(-((pot - 0.18) / 0.10) ** 2) * (np.cos(s) < 0)
fig, ax = plt.subplots(refwidth=3.8)
res = plt.chem.cyclic_voltammetry(ax, pot, cur)
anodic: CvPeakDict | None = res["anodic_peak"]
assert anodic is None or "potential" in anodic
fig.save("cv_peak.svg")""",
    },
    "plotato.chem.CyclicVoltammetryResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import CyclicVoltammetryResult

s = np.linspace(0.0, 2.0 * np.pi, 160)
pot = 0.25 + 0.50 * np.sin(s)
cur = 0.85 * np.exp(-((pot - 0.32) / 0.10) ** 2) * (np.cos(s) >= 0) - 0.75 * np.exp(-((pot - 0.18) / 0.10) ** 2) * (np.cos(s) < 0)
fig, ax = plt.subplots(refwidth=3.8)
res: CyclicVoltammetryResult = plt.chem.cyclic_voltammetry(ax, pot, cur)
assert res["convention"] == "iupac"
fig.save("cv_result.svg")""",
    },
    "plotato.chem.EnergyBracket": {
        "example": """import plotato as plt
from plotato.chem import EnergyBracket, EnergyState

states = [EnergyState("SM", 0.0), EnergyState("TS1", 18.4, is_transition_state=True), EnergyState("P", -6.2)]
bracket = EnergyBracket(from_state="SM", to_state="TS1", label=r"$\\Delta G^\\ddagger$")
fig, ax = plt.subplots(refwidth=4.0)
plt.chem.energy_diagram(ax, states, brackets=[bracket])
fig.save("energy_bracket.svg")""",
    },
    "plotato.chem.EnergyPathway": {
        "example": """import plotato as plt
from plotato.chem import EnergyPathway, EnergyState

cat = EnergyPathway([EnergyState("SM", 0.0), EnergyState("TS", 12.5, is_transition_state=True), EnergyState("P", -8.0)], name="Catalyzed", color="#2563eb")
uncat = EnergyPathway([EnergyState("SM", 0.0), EnergyState("TS", 21.0, is_transition_state=True), EnergyState("P", -8.0)], name="Uncatalyzed", color="#dc2626", linestyle="dashed")
fig, ax = plt.subplots(refwidth=4.2)
plt.chem.energy_diagram(ax, [cat, uncat])
fig.save("energy_pathway.svg")""",
    },
    "plotato.chem.EnergyState": {
        "example": """import plotato as plt
from plotato.chem import EnergyState

states = [
    EnergyState("SM", 0.0, sublabel="0.0"),
    EnergyState("TS1", 16.8, is_transition_state=True),
    EnergyState("INT", 5.4),
    EnergyState("Product", -10.2),
]
fig, ax = plt.subplots(refwidth=4.0)
plt.chem.energy_diagram(ax, states)
fig.save("energy_state.svg")""",
    },
    "plotato.chem.FrequencyCalloutDict": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import FrequencyCalloutDict

freqs = np.logspace(4, -1, 60)
omega = 2.0 * np.pi * freqs
z = 12.0 + 90.0 / (1.0 + 1j * omega * 90.0 * 2.0e-5)
fig, ax = plt.subplots(refwidth=3.8)
res = plt.chem.nyquist(ax, z.real, z.imag, freqs=freqs)
callouts: list[FrequencyCalloutDict] = res["frequency_callouts"]
assert isinstance(callouts, list)
fig.save("nyquist_callouts.svg")""",
    },
    "plotato.chem.GenericSpectrumResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import GenericSpectrumResult

wl = np.linspace(220.0, 680.0, 240)
abs_y = 0.9 * np.exp(-((wl - 340.0) / 28.0) ** 2) + 0.45 * np.exp(-((wl - 510.0) / 36.0) ** 2)
fig, ax = plt.subplots(refwidth=4.0)
res: GenericSpectrumResult = plt.chem.spectrum(ax, wl, abs_y, kind="uvvis")
assert res["n_points"] == 240
fig.save("generic_spectrum.svg")""",
    },
    "plotato.chem.IrBandInput": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import IrBandInput

wn = np.linspace(400.0, 4000.0, 400)
trans = 96.0 - 52.0 * np.exp(-((wn - 1715.0) / 30.0) ** 2)
band: IrBandInput = (1650.0, 1780.0, "C=O stretch")
fig, ax = plt.subplots(refwidth=4.2)
plt.chem.ir_spectrum(ax, wn, trans, regions=[band])
fig.save("ir_band_input.svg")""",
    },
    "plotato.chem.IrSpectrumResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import IrSpectrumResult

wn = np.linspace(400.0, 4000.0, 400)
trans = 95.0 - 55.0 * np.exp(-((wn - 1715.0) / 35.0) ** 2) - 38.0 * np.exp(-((wn - 3350.0) / 130.0) ** 2)
fig, ax = plt.subplots(refwidth=4.2)
res: IrSpectrumResult = plt.chem.ir_spectrum(ax, wn, trans)
assert "peak_indices" in res
fig.save("ir_result.svg")""",
    },
    "plotato.chem.IrSplitScaleInput": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import IrSplitScaleInput

wn = np.linspace(400.0, 4000.0, 400)
trans = 95.0 - 48.0 * np.exp(-((wn - 1710.0) / 30.0) ** 2) - 35.0 * np.exp(-((wn - 2950.0) / 60.0) ** 2)
split: IrSplitScaleInput = (2000.0, 0.5)
fig, ax = plt.subplots(refwidth=4.2)
plt.chem.ir_spectrum(ax, wn, trans, split_scale=split)
fig.save("ir_split_scale.svg")""",
    },
    "plotato.chem.MsMirrorResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import MsMirrorResult

mz_q = np.array([77.0, 105.0, 122.0, 150.0, 195.0])
int_q = np.array([24.0, 100.0, 46.0, 30.0, 62.0])
mz_r = np.array([77.0, 105.0, 122.0, 162.0, 195.0])
int_r = np.array([26.0, 95.0, 50.0, 18.0, 60.0])
fig, ax = plt.subplots(refwidth=4.2)
res: MsMirrorResult = plt.chem.ms_mirror(ax, mz_q, int_q, mz_r, int_r)
assert res["cosine_similarity"] > 0.8
fig.save("ms_mirror_result.svg")""",
    },
    "plotato.chem.MsNeutralLossInput": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import MsNeutralLossInput

mz_q = np.array([77.0, 105.0, 122.0, 150.0])
int_q = np.array([25.0, 100.0, 48.0, 64.0])
loss: MsNeutralLossInput = (122.0, 150.0, "-CO (28 Da)")
fig, ax = plt.subplots(refwidth=4.2)
plt.chem.ms_mirror(ax, mz_q, int_q, mz_q, int_q * 0.9, losses=[loss])
fig.save("ms_neutral_loss.svg")""",
    },
    "plotato.chem.MsPeakMatch": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import MsPeakMatch

mz_q = np.array([77.0, 105.0, 122.0, 195.0])
int_q = np.array([25.0, 100.0, 48.0, 64.0])
fig, ax = plt.subplots(refwidth=4.2)
res = plt.chem.ms_mirror(ax, mz_q, int_q, mz_q + 0.01, int_q * 0.95)
matches: list[MsPeakMatch] = res["matched_peaks"]
assert len(matches) == 4
fig.save("ms_peak_match.svg")""",
    },
    "plotato.chem.NmrIntegralInput": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import NmrIntegralInput

ppm = np.linspace(0.5, 8.5, 400)
spec = np.exp(-((ppm - 7.26) / 0.08) ** 2) + 0.7 * np.exp(-((ppm - 2.35) / 0.08) ** 2)
region: NmrIntegralInput = (2.0, 2.7, "3H")
fig, ax = plt.subplots(refwidth=4.2)
plt.chem.nmr_spectrum(ax, ppm, spec, integrals=[region])
fig.save("nmr_integral.svg")""",
    },
    "plotato.chem.NmrMultipletInput": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import NmrMultipletInput

ppm = np.linspace(0.5, 5.0, 400)
spec = np.exp(-((ppm - 3.65) / 0.05) ** 2) + 0.8 * np.exp(-((ppm - 1.24) / 0.05) ** 2)
mult: NmrMultipletInput = (3.65, [7.1, 7.1, 7.1])
fig, ax = plt.subplots(refwidth=4.2)
plt.chem.nmr_spectrum(ax, ppm, spec, multiplets=[mult])
fig.save("nmr_multiplet.svg")""",
    },
    "plotato.chem.NmrSpectrumResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import NmrSpectrumResult

ppm = np.linspace(0.5, 8.5, 400)
spec = np.exp(-((ppm - 7.26) / 0.07) ** 2) + 0.65 * np.exp(-((ppm - 3.72) / 0.08) ** 2)
fig, ax = plt.subplots(refwidth=4.2)
res: NmrSpectrumResult = plt.chem.nmr_spectrum(ax, ppm, spec, peaks=True)
assert "peak_indices" in res
fig.save("nmr_result.svg")""",
    },
    "plotato.chem.NyquistResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import NyquistResult

freqs = np.logspace(4, -1, 60)
omega = 2.0 * np.pi * freqs
z = 12.0 + 85.0 / (1.0 + 1j * omega * 85.0 * 2.5e-5)
fig, ax = plt.subplots(refwidth=3.8)
res: NyquistResult = plt.chem.nyquist(ax, z.real, z.imag, freqs=freqs, fit_randles=True)
assert res["randles_fit"] is not None
fig.save("nyquist_result.svg")""",
    },
    "plotato.chem.RandlesFitDict": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import RandlesFitDict

freqs = np.logspace(4, -1, 60)
omega = 2.0 * np.pi * freqs
z = 12.0 + 85.0 / (1.0 + 1j * omega * 85.0 * 2.5e-5)
fig, ax = plt.subplots(refwidth=3.8)
res = plt.chem.nyquist(ax, z.real, z.imag, freqs=freqs, fit_randles=True)
fit: RandlesFitDict | None = res["randles_fit"]
assert fit is not None and fit["r_ct"] > 0.0
fig.save("randles_fit.svg")""",
    },
    "plotato.chem.SingleMsResult": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import SingleMsResult

mz = np.array([51.0, 77.0, 105.0, 122.0, 150.0])
intensity = np.array([15.0, 42.0, 100.0, 68.0, 31.0])
fig, ax = plt.subplots(refwidth=4.0)
res: SingleMsResult = plt.chem.spectrum(ax, mz, intensity, kind="ms")
assert res["n_peaks"] == 5
fig.save("single_ms_result.svg")""",
    },
    "plotato.chem.TopAxisTickDict": {
        "example": """import numpy as np
import plotato as plt
from plotato.chem import TopAxisTickDict

temps = np.array([290.0, 305.0, 320.0, 335.0, 350.0])
rates = 1.4e9 * np.exp(-52000.0 / (8.314462618 * temps))
fig, ax = plt.subplots(refwidth=3.8)
res = plt.chem.arrhenius(ax, temps, rates)
ticks: list[TopAxisTickDict] = res["top_celsius_ticks"]
assert len(ticks) > 0
fig.save("arrhenius_top_ticks.svg")""",
    },
    # --- plotato.sci_proj types, constants, dataclasses, and TypedDicts ---
    "plotato.sci_proj.AxisSegment": {
        "example": """import numpy as np
import plotato as plt
from plotato.sci_proj import AxisSegment, broken_axes

segs = [AxisSegment(0.0, 5.0), AxisSegment(95.0, 100.0)]
x = np.concatenate([np.linspace(0.2, 4.8, 20), np.linspace(95.2, 99.8, 20)])
bax = broken_axes(xlims=segs, xlabel="Time ($t$)", ylabel="Signal ($y$)")
bax.plot(x, np.sin(x), color="#2563eb")
bax.fig.save("axis_segment.svg")""",
    },
    "plotato.sci_proj.ColorLike": {
        "example": """import plotato as plt
from plotato.sci_proj import ColorLike

stroke: ColorLike = "#0284c7"
fig, ax = plt.subplots(refwidth=3.5)
plt.sci_proj.stereonet_grid(ax, kind="schmidt")
plt.sci_proj.stereonet_planes(ax, [40.0, 155.0], [52.0, 36.0], color=stroke)
fig.save("sci_proj_colorlike.svg")""",
    },
    "plotato.sci_proj.DEFAULT_REACTANCE_ARCS": {
        "example": """import plotato as plt
from plotato.sci_proj import DEFAULT_REACTANCE_ARCS, smith_grid

arcs = list(DEFAULT_REACTANCE_ARCS)
fig, ax = plt.subplots(refwidth=3.5)
smith_grid(ax, reactance_arcs=arcs, vswr=[2.0])
ax.format(title="Smith Chart Default Reactance Arcs")
fig.save("smith_reactance_arcs.svg")""",
    },
    "plotato.sci_proj.DEFAULT_RESISTANCE_CIRCLES": {
        "example": """import plotato as plt
from plotato.sci_proj import DEFAULT_RESISTANCE_CIRCLES, smith_grid

circles = list(DEFAULT_RESISTANCE_CIRCLES)
fig, ax = plt.subplots(refwidth=3.5)
smith_grid(ax, resistance_circles=circles, admittance=True)
ax.format(title="Smith Chart Default Resistance Circles")
fig.save("smith_resistance_circles.svg")""",
    },
    "plotato.sci_proj.HyperbolicTilingSpec": {
        "example": """import plotato as plt
from plotato.sci_proj import HyperbolicTilingSpec, poincare_grid

tiling: HyperbolicTilingSpec = {"p": 7, "q": 3, "depth": 2, "color": "#64748b", "alpha": 0.45}
fig, ax = plt.subplots(refwidth=3.5)
poincare_grid(ax, distance_rings=[1.0, 2.0], tiling=tiling)
ax.format(title="{7, 3} Hyperbolic Tiling")
fig.save("poincare_tiling.svg")""",
    },
    "plotato.sci_proj.SkewTSoundingSummary": {
        "example": """import numpy as np
import plotato as plt
from plotato.sci_proj import SkewTSoundingSummary, skewt_grid, skewt_sounding

p = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0])
temp = np.array([27.0, 16.0, 5.0, -14.0, -40.0, -56.0])
dewp = np.array([22.0, 12.0, -1.0, -24.0, -52.0, -68.0])
fig, ax = plt.subplots(refwidth=3.8)
skewt_grid(ax)
summary: SkewTSoundingSummary = skewt_sounding(ax, p, temp, dewpoint=dewp, parcel=True)
assert summary["n_valid_levels"] == 6
fig.save("skewt_summary.svg")""",
    },
    "plotato.sci_proj.StereonetKind": {
        "example": """import plotato as plt
from plotato.sci_proj import StereonetKind, stereonet_grid, stereonet_planes

kind: StereonetKind = "wulff"
fig, ax = plt.subplots(refwidth=3.5)
stereonet_grid(ax, kind=kind)
stereonet_planes(ax, [30.0, 125.0], [45.0, 62.0], color="#dc2626")
fig.save("stereonet_kind.svg")""",
    },
}
