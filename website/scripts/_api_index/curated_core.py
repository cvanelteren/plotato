"""Curated runnable examples: accessibility/CVD checks, flagship plots, layout, embedding, and dates."""

from __future__ import annotations

from typing import Any

CURATED_CORE: dict[str, dict[str, Any]] = {
    "ax.transAxes": {
        "notes": "Cached normalized axes-fraction transform mapping `(u, v) in [0, 1]^2` to display pixels. Supported across `ax.text`, `ax.annotate`, `ax.add_patch`, `ax.inset_axes`, `fig.text`, and `ax.plot`.",
        "example": """import plotato as plt
from plotato.patches import Rectangle

fig, ax = plt.subplots()
ax.plot([0, 10], [0, 100])
ax.text(0.05, 0.92, "(a) Panel label", transform=ax.transAxes, va="top")
ax.add_patch(Rectangle((0.65, 0.72), 0.3, 0.2, fc="#e8f1fa", ec="#2b5b84", transform=ax.transAxes))
fig.save("trans_axes.svg")""",
        "returns": "Cached `_AxesTransformProxy` bound to this axes (`_plotato_coord_system == 'axes'`).",
    },
    "ax.get_xaxis_transform": {
        "notes": "Returns a cached blended transform with X in data coordinates and Y in normalized axes-fraction `[0, 1]` coordinates, automatically staying synchronized across limit and scale changes.",
        "example": """import plotato as plt
from plotato.patches import Rectangle

fig, ax = plt.subplots()
ax.plot([0, 10], [0, 100])
ax.add_patch(Rectangle((4.0, 0.0), 2.0, 1.0, fc="#dbeafe", alpha=0.5, transform=ax.get_xaxis_transform()))
ax.text(5.0, 0.94, "Window", transform=ax.get_xaxis_transform(), ha="center")
fig.save("xaxis_transform.svg")""",
        "returns": "Cached `_AxesTransformProxy` with `_plotato_coord_system == 'xaxis'`.",
    },
    "ax.get_yaxis_transform": {
        "notes": "Returns a cached blended transform with X in normalized axes-fraction `[0, 1]` coordinates and Y in data coordinates, automatically staying synchronized across limit and scale changes.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 10], [0, 100])
ax.text(0.03, 50.0, "Threshold = 50", transform=ax.get_yaxis_transform(), va="center")
fig.save("yaxis_transform.svg")""",
        "returns": "Cached `_AxesTransformProxy` with `_plotato_coord_system == 'yaxis'`.",
    },
    "fig.transFigure": {
        "notes": "Cached normalized figure-fraction transform mapping `(u, v) in [0, 1]^2` to display pixels. Accepted by `fig.text`, `ax.text`, `ax.annotate`, `ax.add_patch`, and `ax.inset_axes`.",
        "example": """import plotato as plt

fig, axs = plt.subplots(1, 2)
axs[0].plot([0, 1], [0, 1])
axs[1].plot([0, 1], [1, 0])
fig.text(0.5, 0.97, "Figure-level header", transform=fig.transFigure, ha="center", va="top")
fig.save("trans_figure.svg")""",
        "returns": "Cached `_FigureTransformProxy` bound to this figure (`_plotato_coord_system == 'figure'`).",
    },
    "fig.add_patch": {
        "notes": "Renders a Plotato or Matplotlib `Patch` (e.g. `Rectangle`, `FancyBboxPatch`, `FancyArrowPatch`) in normalized figure-fraction `[0, 1]^2` coordinates across the full figure canvas without clipping to any subplot box or showing phantom axes chrome.",
        "example": """import plotato as plt
from plotato.patches import Rectangle

fig, axs = plt.subplots(1, 2, figsize=(6, 3))
axs[0].plot([0, 1], [0, 1])
axs[1].plot([0, 1], [1, 0])
fig.subplots_adjust(left=0.12, right=0.95, bottom=0.16, top=0.90)
fig.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, fc="none", ec="#1f77b4", lw=1.5))
fig.save("fig_patch.svg")""",
        "returns": "The added patch instance (also recorded in `fig.patches`).",
    },
    "fig.add_artist": {
        "notes": "Adds a figure-level `Patch`, `Line2D`, or `Text` artist (Plotato or Matplotlib) to the figure in figure-fraction coordinates.",
        "example": """import plotato as plt
from plotato.patches import Line2D

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
fig.subplots_adjust(top=0.86)
fig.add_artist(Line2D([0.08, 0.92], [0.94, 0.94], color="#333333", lw=1.2))
fig.save("fig_artist.svg")""",
        "returns": "The added artist instance.",
    },
    "fig.get_axes": {
        "notes": "Returns the active list of `Axes` on this figure (equivalent to `fig.axes`, excluding any hidden implicit canvas from `plt.figure()`).",
        "example": """import plotato as plt

fig = plt.figure(figsize=(6, 3))
ax1 = fig.add_axes([0.1, 0.15, 0.35, 0.7])
ax2 = fig.add_axes([0.55, 0.15, 0.35, 0.7])
assert fig.get_axes() == [ax1, ax2]""",
        "returns": "List of active `Axes` instances.",
    },
    "fig.get_size_inches": {
        "notes": "Returns the current solved `(width, height)` dimensions of the figure in inches.",
        "example": """import plotato as plt

fig, ax = plt.subplots(figsize=(6.0, 4.0))
w, h = fig.get_size_inches()
assert (round(w, 2), round(h, 2)) == (6.0, 4.0)""",
        "returns": "Tuple `(width_in, height_in)` of floats.",
    },
    "fig.subplots_adjust": {
        "notes": "Adjusts outer margins (`left`, `right`, `bottom`, `top` in figure fractions `[0, 1]`) and inter-subplot gaps (`wspace`, `hspace` as fractions of average subplot width/height), updating the layout solver directly and disabling automatic tight overrides.",
        "example": """import plotato as plt

fig, axs = plt.subplots(1, 2, figsize=(7, 3))
for ax in axs:
    ax.plot([0, 1], [0, 1])
fig.subplots_adjust(left=0.12, right=0.95, wspace=0.35)
fig.save("subplots_adjust.svg")""",
        "returns": "This `Figure` for method chaining.",
    },
    "ax.set_axisbelow": {
        "notes": "Sets whether gridlines and ticks are drawn below plot artists (`True`, `False`, or `'line'`). Plotato natively renders gridlines below series and patches across SVG, PDF, CPU PNG, and WGPU.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.set_axisbelow(True)
ax.grid(True)
ax.bar([0, 1, 2], [3, 5, 2])
fig.save("axisbelow.svg")""",
        "returns": "This `Axes` for method chaining.",
    },
    "ax.get_axisbelow": {
        "notes": "Returns the current `axisbelow` setting (`True`, `False`, or `'line'`) for this axes.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.set_axisbelow("line")
assert ax.get_axisbelow() == "line" """,
        "returns": "bool or `'line'`.",
    },
    "ax.set_frame_on": {
        "notes": "Toggles visibility of the axes frame (spines and background patch). Setting `False` hides spines and makes the axes facecolor transparent; `True` restores them.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
ax.set_frame_on(False)
fig.save("frameless.svg")""",
        "returns": "This `Axes` for method chaining.",
    },
    "ax.get_frame_on": {
        "notes": "Returns whether the axes frame (spines and background patch) is currently visible.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.set_frame_on(False)
assert ax.get_frame_on() is False""",
        "returns": "bool.",
    },
    "ax.datashade": {
        "notes": "Aggregates millions of 2D points, polylines, or categorical point clouds onto a pixel grid in a single zero-copy Rust pass with perceptual transfer functions (`eq_hist`, `log`, `cbrt`, `linear`, `power`), optional circular spreading (`spread`, `dynspread`), and transparent-background compositing across SVG, PDF, CPU PNG, WGPU, Typst, and HTML backends.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(42)
x = rng.standard_normal(200_000)
y = 0.6 * x + rng.standard_normal(200_000) * 0.8

fig, ax = plt.subplots(figsize=(5, 3.5))
m = ax.datashade(x, y, cmap="fire", how="eq_hist", colorbar="r")
ax.format(title="200k-point pure-Rust datashade", xlabel="x", ylabel="y")
fig.save("datashade.png")""",
        "returns": "Mappable handle carrying vmin, vmax, colormap, and total_binned for colorbar binding.",
    },
    "ax.adjust_text": {
        "notes": "Runs Plotato's pure-Rust deterministic bounding-box separation and force-directed solver directly in plot-box typographic points (respecting linear, log, and symlog scales). Automatically collects scatter/line points as obstacles when `obstacles=None`, clamps labels strictly inside the axes frame, and draws leader arrows for displaced labels.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0.42, 0.58, 12)
y = 0.50 + 0.04 * np.sin(np.linspace(0, 3.0, 12))
labels = [f"Gene{i + 1}" for i in range(len(x))]

fig, ax = plt.subplots(journal="nature", columns=1.5)
ax.scatter(x, y, s=18, color="#2b5b84")
ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), title="Collision-free labels")
ax.adjust_text(x, y, labels, pad_pt=2.5, draw_arrows=True)
fig.save("adjust_text.svg")""",
        "returns": "List of placed label dicts containing anchor_x, anchor_y, label_x, label_y, text, displaced_pt, and needs_arrow.",
    },
    "plt.adjust_text": {
        "notes": "Top-level convenience helper forwarding to `ax.adjust_text(x, y, labels, **kwargs)`.",
        "example": """import plotato as plt

x = [0.48, 0.50, 0.52, 0.51]
y = [0.50, 0.51, 0.49, 0.52]
fig, ax = plt.subplots()
ax.scatter(x, y)
plt.adjust_text(ax, x, y, ["TP53", "BRCA1", "EGFR", "MYC"])
fig.save("adjust_text_top.svg")""",
        "returns": "List of placed label dicts.",
    },
    "plt.journal_preset": {
        "notes": "Returns exact physical column dimensions (mm and inches), print DPI (300), font family stack, label/tick/panel font sizes, and stroke weights for Nature, Science, PNAS, IEEE, APS, Cell, The Lancet, and NEJM.",
        "example": """import plotato as plt

spec = plt.journal_preset("nature", columns=2)
print(spec["width_mm"], spec["width_in"], spec["dpi"], spec["font_family"])

fig, ax = plt.subplots(journal="nature", columns=2)
ax.plot([0, 1, 2, 3], [0.2, 1.4, 1.1, 2.3])
fig.save("nature_2col.pdf")""",
        "returns": "Dictionary of exact physical dimensions and typography parameters.",
    },
    "plt.available_journals": {
        "notes": "Lists the 8 canonical built-in publication journal presets supported by `plt.journal_preset`, `plt.subplots(..., journal=...)`, and `fig.apply_journal(...)`.",
        "example": """import plotato as plt

print(plt.available_journals())""",
        "returns": "List of canonical journal preset names.",
    },
    "fig.apply_journal": {
        "notes": "Applies a curated publication journal layout preset (`nature`, `science`, `pnas`, `ieee`, `aps`, `cell`, `lancet`, `nejm`) to an existing figure, updating its physical size, 300 DPI print target, and typography/stroke theme.",
        "example": """import plotato as plt

fig, ax = plt.subplots(1, 2)
fig.apply_journal("ieee", columns=2, aspect=2.1)
ax[0].plot([0, 1, 2], [0, 1, 0.5])
ax[1].plot([0, 1, 2], [1, 0.4, 1.2])
fig.save("ieee_2col.pdf")""",
        "returns": "The updated Figure for chaining.",
    },
    "fig.check": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter directly against the FigureSpec and solved LayoutResult: CVD palette separability (Protanopia/Deuteranopia/Tritanopia), rainbow colormap risks, WCAG 2.1 text contrast, minimum font sizes, journal column widths, missing axis labels, overlapping tick labels, canvas clipping, panel/guide overlaps, and legend completeness.",
        "example": """import plotato as plt

fig, ax = plt.subplots(journal="nature", columns=1)
ax.plot([0, 1, 2, 3], [0.2, 1.1, 0.9, 1.8], label="Control")
ax.plot([0, 1, 2, 3], [0.4, 0.8, 1.5, 1.2], label="Treatment")
ax.format(xlabel="Time (s)", ylabel="Signal (mV)", title="Dose Response")
ax.legend()

report = fig.check(journal="nature", cvd=True)
print(report)
assert report.ok""",
        "returns": "CheckReport with `.ok`, `.score` (0-100), `.findings`, `.errors`, `.warnings`, `.to_dict()`, and `.to_json()`.",
    },
    "fig.simulate_cvd": {
        "notes": "Renders the figure via the pure-Rust CPU rasterizer and applies physiologically accurate Machado et al. (2009) linearized-sRGB Color Vision Deficiency simulation (or ITU-R BT.709 achromatopsia) directly to the RGBA pixels before PNG encoding.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.5, 1.5, 1.0], color="#dc1e1e", label="Red")
ax.plot([0, 1, 2], [0.8, 1.1, 1.7], color="#1ea028", label="Green")
ax.legend()

png_bytes = fig.simulate_cvd("deuteranopia", severity=1.0, dpi=150)""",
        "returns": "PNG-encoded image bytes of the simulated figure.",
    },
    "fig.cvd_preview": {
        "notes": "Renders the figure once in pure Rust and composes a 2x2 side-by-side comparison plate showing Normal Vision, Protanopia, Deuteranopia, and Tritanopia.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2, 3], [1.0, 2.2, 1.8, 2.9], label="Series A")
ax.plot([0, 1, 2, 3], [0.6, 1.3, 2.4, 2.1], label="Series B")
ax.format(xlabel="Time (s)", ylabel="Response")
ax.legend()

preview = fig.cvd_preview(severity=1.0, dpi=120)
preview.save("cvd_preview.png")""",
        "returns": "A 2x2 comparison Figure ready for display or saving.",
    },
    "plt.simulate_cvd": {
        "notes": "Simulates Color Vision Deficiency (`protanopia`, `deuteranopia`, `tritanopia`, `achromatopsia`) on a hex/named color string, RGB/RGBA tuple, `(H, W, 3|4)` NumPy image array, or Plotato `Figure` using exact IEC 61966-2-1 linearization and Machado (2009) matrices.",
        "example": """import plotato as plt

sim_hex = plt.simulate_cvd("#dc1e1e", kind="deuteranopia", severity=1.0)
sim_rgb = plt.simulate_cvd((220, 30, 30), kind="protanopia", severity=0.8)
print(sim_hex, sim_rgb)""",
        "returns": "Simulated hex string, RGB/RGBA tuple, NumPy array, or PNG bytes matching the input type.",
    },
    "plt.wcag_contrast": {
        "notes": "Computes the exact WCAG 2.1 relative luminance contrast ratio `(L1 + 0.05) / (L2 + 0.05)` in `[1.0, 21.0]` using exact IEC 61966-2-1 sRGB linearization.",
        "example": """import plotato as plt

ratio = plt.wcag_contrast("#111827", "#ffffff")
print(f"WCAG contrast ratio: {ratio:.2f}:1")""",
        "returns": "Contrast ratio float in `[1.0, 21.0]`.",
    },
    "plt.perceptual_delta_e": {
        "notes": "Computes the exact CIE D65 L*a*b* CIEDE2000 perceptual color difference (ΔE*00) between two colors.",
        "example": """import plotato as plt

de = plt.perceptual_delta_e("#0072b2", "#e69f00")
print(f"CIEDE2000 ΔE*00 = {de:.2f}")""",
        "returns": "Perceptual color difference float in CIEDE2000 units.",
    },
    "plt.check_palette": {
        "notes": "Audits a categorical color palette or Plotato color cycle name for pairwise perceptual collapse under Protanopia, Deuteranopia, and Tritanopia.",
        "example": """import plotato as plt

audit = plt.check_palette("colorblind", severity=1.0, min_delta_e=12.0)
assert audit["ok"] is True
bad = plt.check_palette(["#dc1e1e", "#1ea028"])
print(bad["total_conflicts"])""",
        "returns": "Audit dictionary with `ok`, `colors`, `conflicts` per CVD type, and `total_conflicts`.",
    },
    "plt.CheckReport": {
        "notes": "Structured publication & accessibility audit report returned by `fig.check(...)`, featuring `.ok`, `.score`, `.findings`, `.errors`, `.warnings`, `.to_dict()`, `.to_json()`, and rich Jupyter HTML rendering.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
ax.format(xlabel="X", ylabel="Y")
report: plt.CheckReport = fig.check()
print(report.score, report.ok)""",
        "returns": "Immutable CheckReport dataclass.",
    },
    "plt.CheckFinding": {
        "notes": "Individual publication lint diagnostic inside `CheckReport.findings` with `code`, `severity`, `category`, `message`, `axes_index`, `suggestion`, and `details`.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], color="#dc1e1e")
ax.plot([0, 1], [1, 0], color="#1ea028")
for finding in fig.check().findings:
    print(finding.code, finding.severity, finding.message)""",
        "returns": "Immutable CheckFinding dataclass.",
    },
    # Rust curated CVD & publication linter examples
    "Figure::check": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter with default `CheckOptions`.",
        "example": """use plotato::{LegendLocation, subplots};

let mut fig = subplots(1, 1);
fig.axes(0)
    .plot(&[0.0, 1.0, 2.0], &[0.2, 1.4, 0.9], Some("Control"))
    .xlabel("Time (s)")
    .ylabel("Signal (mV)")
    .legend(LegendLocation::UpperLeft);
let report = fig.check();
assert!(report.ok);""",
        "returns": "CheckReport with ok, score, counts, findings, and summary.",
    },
    "Figure::check_with": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter with custom `CheckOptions` (journal target, CVD toggle/severity, minimum font size, contrast, ΔE*00).",
        "example": """use plotato::{CheckOptions, LegendLocation, subplots};

let mut fig = subplots(1, 1);
fig.journal_preset("nature", 1.0, None).unwrap();
fig.axes(0)
    .plot(&[0.0, 1.0, 2.0], &[0.2, 1.4, 0.9], Some("Control"))
    .xlabel("Time (s)")
    .ylabel("Signal (mV)")
    .legend(LegendLocation::UpperLeft);
let opts = CheckOptions {
    journal: Some("nature".to_string()),
    ..CheckOptions::default()
};
let report = fig.check_with(&opts);
assert!(report.ok);""",
        "returns": "CheckReport.",
    },
    "Figure::try_check_with": {
        "notes": "Fallible variant of `Figure::check_with` that returns `Err(PlotatoError)` when `CheckOptions` are invalid (unknown journal name or out-of-range severity/thresholds).",
        "example": """use plotato::{CheckOptions, subplots};

let mut fig = subplots(1, 1);
fig.axes(0)
    .plot(&[0.0, 1.0, 2.0], &[0.5, 1.2, 1.8], Some("Series"))
    .xlabel("X")
    .ylabel("Y");
let report = fig.try_check_with(&CheckOptions::default()).unwrap();
assert!(report.score <= 100);""",
        "returns": "Result<CheckReport, PlotatoError>.",
    },
    "Figure::to_cvd_png": {
        "notes": "Renders the figure via the pure-Rust CPU rasterizer and applies physiologically accurate Machado (2009) CVD simulation directly to RGBA pixels before PNG encoding.",
        "example": """use plotato::{CvdType, subplots};

let mut fig = subplots(1, 1);
fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.5, 1.5, 1.0], Some("Signal"));
let png_bytes = fig.to_cvd_png(CvdType::Deuteranopia, 1.0, 96.0).unwrap();
assert_eq!(&png_bytes[..8], b"\\x89PNG\\r\\n\\x1a\\n");""",
        "returns": "Result<Vec<u8>, PlotatoError> containing PNG bytes.",
    },
    # Julia curated CVD & publication linter examples
    "Plotato.check_figure": {
        "notes": "Runs Plotato's pure-Rust publication & accessibility linter on a Julia `Figure` and returns the JSON `CheckReport`.",
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(3.5, 2.6), dpi=150.0)
plot!(ax, [0.0, 1.0, 2.0], [0.4, 1.5, 1.1]; label="Control")
format!(ax; xlabel="Time (s)", ylabel="Signal (mV)")
report_json = check_figure(fig; journal="nature", cvd=true)
free!(fig)""",
        "returns": "UTF-8 JSON String of the CheckReport.",
    },
    "Plotato.simulate_cvd": {
        "notes": "Simulates how an sRGB `(r, g, b)` color (`0..255`) appears under Protanopia, Deuteranopia, Tritanopia, or Achromatopsia at `severity` in `[0.0, 1.0]`.",
        "example": """using Plotato

r, g, b = simulate_cvd(220, 30, 30; kind="deuteranopia", severity=1.0)
r50, g50, b50 = simulate_cvd((255, 0, 0); kind="protanopia", severity=0.5)""",
        "returns": "NTuple{3, UInt8} simulated sRGB color.",
    },
    "Plotato.to_cvd_png": {
        "notes": "Renders a Julia `Figure` to PNG bytes with Machado (2009) CVD simulation applied to the rasterized RGBA pixels.",
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.0, 3.0), dpi=96.0)
plot!(ax, [0.0, 1.0, 2.0], [0.2, 1.4, 0.9]; label="Series", color="#dc1e1e")
png_bytes = to_cvd_png(fig; kind="deuteranopia", severity=1.0, dpi=96.0)
free!(fig)""",
        "returns": "Vector{UInt8} of PNG-encoded bytes.",
    },
    "Plotato.save_cvd_png": {
        "notes": "Renders a Julia `Figure` under CVD simulation and writes the PNG bytes to disk.",
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.0, 3.0), dpi=96.0)
plot!(ax, [0.0, 1.0, 2.0], [0.2, 1.4, 0.9]; label="Series", color="#dc1e1e")
out_path = joinpath(mktempdir(), "cvd_deutan.png")
save_cvd_png(fig, out_path; kind="deuteranopia", severity=1.0, dpi=96.0)
free!(fig)""",
        "returns": "String path written to disk.",
    },
    # C99 ABI curated CVD & publication linter examples
    "plotato_figure_check_json": {
        "notes": "Lints a `PlotatoFigure *` and returns a heap-allocated NUL-terminated JSON `CheckReport` string released with `plotato_string_free()`.",
        "example": """#include <stdbool.h>
#include <stddef.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 150.0);
    double x[3] = {0.0, 1.0, 2.0};
    double y[3] = {0.5, 1.5, 1.0};
    plotato_add_line(fig, 0, x, y, 3, "Series", "#0072b2", 1.5);
    char *report_json = plotato_figure_check_json(fig, "nature", true, 0.0);
    plotato_string_free(report_json);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "Heap-allocated NUL-terminated UTF-8 JSON string or NULL on error.",
    },
    "plotato_string_free": {
        "notes": "Releases a NUL-terminated UTF-8 string returned by `plotato_figure_check_json()`. Safe no-op on NULL.",
        "example": """#include <stdbool.h>
#include <stddef.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 150.0);
    char *report_json = plotato_figure_check_json(fig, NULL, true, 0.0);
    plotato_string_free(report_json);
    plotato_string_free(NULL);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "void.",
    },
    "plotato_figure_to_cvd_png": {
        "notes": "Renders a `PlotatoFigure *` under Machado (2009) CVD simulation into heap-allocated PNG bytes freed with `plotato_bytes_free()`.",
        "example": """#include <stddef.h>
#include <stdint.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 120.0);
    double x[3] = {0.0, 1.0, 2.0};
    double y[3] = {0.5, 1.5, 1.0};
    plotato_add_line(fig, 0, x, y, 3, "Red", "#dc1e1e", 1.5);
    size_t png_len = 0;
    uint8_t *png = plotato_figure_to_cvd_png(
        fig, PLOTATO_CVD_DEUTERANOPIA, 1.0, 96.0, &png_len
    );
    plotato_bytes_free(png, png_len);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "Heap-allocated PNG byte pointer or NULL on error.",
    },
    "plotato_bytes_free": {
        "notes": "Releases a `(ptr, len)` byte buffer returned by `plotato_figure_to_cvd_png()`. Safe no-op on NULL or zero length.",
        "example": """#include <stddef.h>
#include <stdint.h>
#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.0, 120.0);
    size_t png_len = 0;
    uint8_t *png = plotato_figure_to_cvd_png(
        fig, PLOTATO_CVD_PROTANOPIA, 0.5, 96.0, &png_len
    );
    plotato_bytes_free(png, png_len);
    plotato_bytes_free(NULL, 0);
    plotato_figure_free(fig);
    return 0;
}""",
        "returns": "void.",
    },
    "plotato_simulate_cvd_rgb": {
        "notes": "Simulates Color Vision Deficiency on a single sRGB `(r, g, b)` triplet (`0..255`) using Machado (2009) 0.1-spaced severity matrices.",
        "example": """#include <stdint.h>
#include "plotato.h"

int main(void) {
    uint8_t out_r = 0, out_g = 0, out_b = 0;
    int32_t rc = plotato_simulate_cvd_rgb(
        255, 0, 0, PLOTATO_CVD_DEUTERANOPIA, 0.5, &out_r, &out_g, &out_b
    );
    return rc == 0 ? 0 : 1;
}""",
        "returns": "0 on success, -1 on error.",
    },
    "ax.curved_quiver": {
        "notes": "Integrates streamlines with 4th-order Runge-Kutta (RK4) so each arrow bends smoothly along the local velocity field. Useful for atmospheric circulation, ocean currents, and phase-space flows.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(-2.5, 2.5, 24)
y = np.linspace(-2.0, 2.0, 20)
X, Y = np.meshgrid(x, y)
U = -Y * np.exp(-(X**2 + Y**2) / 5.0)
V = X * np.exp(-(X**2 + Y**2) / 5.0)

fig, ax = plt.subplots(refwidth=3.6)
ax.curved_quiver(X, Y, U, V, density=1.2, grains=14, color="#e87d4b", arrow_size=7.0)
ax.format(title="RK4 curved quiver", xlabel="x", ylabel="y")
fig.save("curved_quiver.svg")""",
        "returns": "LineCollection / Mappable representing the curved arrows and arrowheads.",
    },
    "ax.graph": {
        "notes": "Accepts an edge list [(u, v), ...], a weighted adjacency matrix, or a NetworkX Graph directly. Supports spring (Fruchterman-Reingold), circular, spectral, and explicit node coordinates.",
        "example": """import plotato as plt

edges = [
    (0, 1), (0, 2), (1, 2), (1, 3),
    (2, 4), (3, 4), (3, 5), (4, 5),
]
colors = ["#ebb04d", "#ebb04d", "#28b7b4", "#28b7b4", "#d95840", "#9ec165"]

fig, ax = plt.subplots(refwidth=3.6)
ax.graph(
    edges,
    layout="spring",
    node_color=colors,
    node_size=180,
    edge_color="#8f7b70",
    with_labels=True,
    seed=42,
)
ax.format(title="Force-directed network", grid=False)
fig.save("network.svg")""",
        "returns": "Tuple of (node_proxy, edge_proxy, positions_dict).",
    },
    "ax.raincloud": {
        "notes": "Combines a translucent half-KDE density curve, a slim quartile box plot, and deterministically jittered raw observations so you see both summary statistics and sample structure.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(42)
groups = [rng.normal(mu, 0.65, 120) for mu in (1.2, 2.3, 1.8)]

fig, ax = plt.subplots(refwidth=3.6)
ax.raincloud(groups, labels=["Control", "Model A", "Model B"], seed=42)
ax.format(title="Raincloud comparison", ylabel="score")
fig.save("raincloud.pdf")""",
        "returns": "Axes with half-KDE, boxplot, and scatter artists attached.",
    },
    "ax.ridgeline": {
        "notes": "Stacks overlapping kernel density curves (or histograms) vertically or horizontally to compare many distributions cleanly.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
samples = [rng.normal(i * 0.55, 0.7, 250) for i in range(5)]

fig, ax = plt.subplots(refwidth=3.6)
ax.ridgeline(samples, labels=["Jan", "Feb", "Mar", "Apr", "May"], overlap=0.65)
ax.format(title="Seasonal distributions", xlabel="temperature anomaly")
fig.save("ridgeline.svg")""",
        "returns": "List of ridge fill and outline artists.",
    },
    "ax.chord": {
        "notes": "Draws circular sector arcs sized by row/column totals with quadratic-Bezier ribbons connecting interacting nodes.",
        "example": """import numpy as np
import plotato as plt

M = np.array([
    [0, 12, 5, 3],
    [8, 0, 14, 4],
    [4, 9, 0, 11],
    [6, 2, 7, 0],
])
fig, ax = plt.subplots(refwidth=3.4)
ax.chord(M, labels=["North", "East", "South", "West"], gap_deg=2.0)
ax.format(title="Regional flows")
fig.save("chord.svg")""",
        "returns": "Chord diagram artist container.",
    },
    "ax.sankey": {
        "notes": "Supports both classic Matplotlib-style balanced flow arrays and layered multi-stage node/link Sankey diagrams.",
        "example": """import plotato as plt

links = [
    ("Solar", "Grid", 42),
    ("Wind", "Grid", 31),
    ("Grid", "Homes", 45),
    ("Grid", "Industry", 28),
]
fig, ax = plt.subplots(refwidth=4.0)
ax.sankey(links=links, node_labels=True, flow_alpha=0.72)
ax.format(title="Energy flow")
fig.save("sankey.svg")""",
        "returns": "SankeyDiagram handle.",
    },
    "ax.phylogeny": {
        "notes": "Parses standard Newick tree strings with branch lengths and renders rectangular or radial phylogenetic trees.",
        "example": """import plotato as plt

newick = "((A:0.4,B:0.6):0.5,((C:0.3,D:0.4):0.4,(E:0.5,F:0.3):0.3):0.4);"
fig, ax = plt.subplots(refwidth=3.6)
ax.phylogeny(newick)
ax.format(title="Phylogenetic tree")
fig.save("tree.svg")""",
        "returns": "Axes containing tree branches and tip labels.",
    },
    "ax.treemap": {
        "notes": "Uses a squarified layout to tile nested or flat proportions into low-aspect-ratio rectangles.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.6)
ax.treemap([38, 26, 17, 11, 8], labels=["Core", "GPU", "Geo", "PDF", "WASM"])
ax.format(title="Crate sizes")
fig.save("treemap.svg")""",
        "returns": "Axes containing treemap rectangles and labels.",
    },
    "ax.plot": {
        "notes": "Passes contiguous NumPy arrays directly across PyO3 into Rust without Python per-point loops. Accepts (y), (x, y), format strings ('o--'), or DataFrame column names via data=.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 4 * np.pi, 300)
fig, ax = plt.subplots(refwidth=3.6)
ax.plot(x, np.sin(x), color="#e87d4b", lw=2.0, label="sin(x)")
ax.plot(x, np.cos(x), color="#28b7b4", ls="--", label="cos(x)")
ax.legend(loc="ur")
ax.format(xlabel="x (rad)", ylabel="amplitude", title="Waves")
fig.save("plot.png")""",
        "returns": "List of Line2D artist handles.",
    },
    "ax.contourf": {
        "notes": "Computes filled marching-squares contours natively in Rust and returns a Mappable that automatically produces discrete stepped colorbars when passed to ax.colorbar().",
        "example": """import numpy as np
import plotato as plt

X, Y = np.meshgrid(np.linspace(-2.5, 2.5, 80), np.linspace(-2, 2, 64))
Z = np.exp(-((X - 0.7)**2 + Y**2)) - 0.8 * np.exp(-((X + 0.8)**2 + (Y + 0.4)**2))

fig, ax = plt.subplots(refwidth=3.6)
m = ax.contourf(X, Y, Z, levels=11, cmap="IceFire")
ax.colorbar(m, loc="r", label="potential")
ax.format(xlabel="x", ylabel="y", title="Filled contours")
fig.save("contourf.pdf")""",
        "returns": "Mappable suitable for ax.colorbar(m) or fig.colorbar(m).",
    },
    "ax.heatmap": {
        "notes": "Draws a 2D matrix as colored tiles with optional cell value annotations, row/column labels, and divergent or sequential colormaps.",
        "example": """import numpy as np
import plotato as plt

corr = np.corrcoef(np.random.default_rng(1).normal(size=(6, 40)))
fig, ax = plt.subplots(refwidth=3.4)
m = ax.heatmap(corr, cmap="IceFire", vmin=-1, vmax=1)
ax.colorbar(m, loc="r", label="r")
ax.format(title="Correlation matrix")
fig.save("heatmap.svg")""",
        "returns": "Mappable for colorbar attachment.",
    },
    "ax.format": {
        "notes": "UltraPlot-style single-call axes formatter. Sets limits, major/minor tick locators, scales, labels, titles, gridlines, spines, and geographic overlays (coast, borders, land, ocean, lonlines, latlines).",
        "example": """import plotato as plt

fig, axs = plt.subplots(ncols=2, refwidth=2.5)
axs.format(
    xlim=(0, 100),
    xlocator=20,
    xminorlocator=5,
    xlabel="time (ms)",
    ylabel="signal",
    abc="A.",
    grid=True,
)
fig.save("formatted.svg")""",
        "returns": "The formatted Axes instance.",
    },
    "ax.colorbar": {
        "notes": "Places an outer ('r', 'l', 't', 'b') or inset ('ur', 'ul', 'lr', 'll') colorbar. The Rust layout solver allocates space automatically so labels never collide with adjacent panels.",
        "example": """import numpy as np
import plotato as plt

Z = np.outer(np.sin(np.linspace(0, 3, 40)), np.cos(np.linspace(0, 3, 40)))
fig, ax = plt.subplots(refwidth=3.4)
m = ax.contourf(Z, levels=9, cmap="Fire")
ax.colorbar(m, loc="r", label="intensity")
fig.save("colorbar.pdf")""",
        "returns": "Colorbar handle.",
    },
    "ax.add_beam": {
        "notes": "Draws a synthesized radio/sub-mm astronomical beam ellipse in a corner of a WCS axes. Accepts plain degrees or astropy.units.Quantity values (e.g. 12 * u.arcmin).",
        "example": """import numpy as np
from astropy.wcs import WCS
import astropy.units as u
import plotato as plt

wcs = WCS(naxis=2)
wcs.wcs.crpix = [64, 64]
wcs.wcs.cdelt = [-0.01, 0.01]
wcs.wcs.crval = [180.0, 30.0]
wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

fig, ax = plt.subplots(projection=wcs, refwidth=3.6)
ax.imshow(np.random.default_rng(0).normal(size=(128, 128)), origin="lower", cmap="Magma")
ax.add_beam(major=12 * u.arcmin, minor=8 * u.arcmin, pa=35.0)
ax.add_scalebar(length=30 * u.arcmin, label="30'")
fig.save("wcs_beam.pdf")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "plt.subplots": {
        "notes": "Creates a Figure and grid (or irregular mosaic array) sized in physical inches via refwidth/refheight. Supports 42 pure-Rust geo projections ('robin', 'ortho', 'moll', ...) and Astropy WCS objects directly via proj= / projection=.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 2 * np.pi, 100)
fig, axs = plt.subplots(ncols=2, refwidth=2.6, share=False)
axs[0].plot(x, np.sin(x), color="#e87d4b")
axs[1].plot(x, np.cos(x), color="#28b7b4")
fig.format(abc="A.", suptitle="Two-panel layout")
fig.save("subplots.pdf")""",
        "returns": "(fig, ax) for a single subplot or (fig, axs) SubplotGrid for multiple panels.",
    },
    "plt.facet": {
        "notes": "Declarative DataFrame faceting across dict, pandas, polars, pyarrow, duckdb, narwhals, and xarray with consistent hue colors and a single shared figure-level legend.",
        "example": """import plotato as plt

data = {
    "x": [1, 2, 3, 1, 2, 3],
    "y": [1.2, 2.4, 3.1, 2.0, 2.9, 4.3],
    "panel": ["A", "A", "A", "B", "B", "B"],
    "group": ["ctrl", "treat", "ctrl", "ctrl", "treat", "treat"],
}
g = plt.facet(data, x="x", y="y", col="panel", hue="group", kind="scatter")
svg = g.to_svg()""",
        "returns": "A populated FacetGrid wrapping the Figure and SubplotGrid.",
    },
    "plt.FacetGrid": {
        "notes": "Imperative multi-panel grid for mapping arbitrary Plotato Axes methods or custom callbacks over tabular row, col, and hue subsets.",
        "example": """import plotato as plt

data = {
    "x": [1, 2, 3, 1, 2, 3],
    "y": [1.0, 2.1, 2.9, 1.5, 2.8, 3.7],
    "panel": ["A", "A", "A", "B", "B", "B"],
    "group": ["ctrl", "treat", "ctrl", "ctrl", "treat", "treat"],
}
g = plt.FacetGrid(data, col="panel", hue="group").map("scatter", "x", "y").add_legend()
svg = g.to_svg()""",
        "returns": "A FacetGrid instance supporting .map(), .map_dataframe(), .format(), and .add_legend().",
    },
    "plt.quarto": {
        "notes": "Submodule containing Plotato's native Quarto helpers: enable_quarto, disable_quarto, is_quarto_enabled, quarto_embed, QuartoEmbed, quarto_figure_options, and reset_quarto_runtime.",
        "example": """import plotato as plt

opts = plt.quarto.quarto_figure_options()""",
        "returns": "The plotato.quarto module.",
    },
    "plt.QuartoEmbed": {
        "notes": "IPython/Quarto rich display wrapper returned by plt.quarto_embed(), emitting the shared interactive JS runtime once per HTML document while preserving SVG, PDF, and PNG fallbacks.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.4, 1.2, 0.9])
embed = plt.QuartoEmbed(fig, width="100%")""",
        "returns": "A QuartoEmbed display wrapper.",
    },
    "plt.enable_quarto": {
        "notes": "Configure Plotato display format, DPI, sizing, and optional journal presets for Quarto documents, automatically honoring QUARTO_FIG_WIDTH, QUARTO_FIG_HEIGHT, QUARTO_FIG_DPI, and QUARTO_FIG_FORMAT.",
        "example": """import plotato as plt

plt.enable_quarto(interactive=True, journal="nature")
fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.2, 1.1, 0.8])
plt.disable_quarto()""",
        "returns": "Summary dict of resolved Quarto configuration values.",
    },
    "plt.disable_quarto": {
        "notes": "Disable Quarto display mode and restore the prior plotato.rc, notebook format, and show mode snapshot saved by enable_quarto().",
        "example": """import plotato as plt

plt.enable_quarto(format="svg")
plt.disable_quarto()""",
        "returns": "None.",
    },
    "plt.is_quarto_enabled": {
        "notes": "Return True while enable_quarto() is active in the current Python session.",
        "example": """import plotato as plt

active = plt.is_quarto_enabled()""",
        "returns": "bool indicating whether Quarto mode is enabled.",
    },
    "plt.quarto_figure_options": {
        "notes": "Read and strictly validate QUARTO_FIG_WIDTH, QUARTO_FIG_HEIGHT, QUARTO_FIG_DPI, and QUARTO_FIG_FORMAT environment variables.",
        "example": """import plotato as plt

opts = plt.quarto_figure_options()""",
        "returns": "Dict with width, height, dpi, format, and figsize keys.",
    },
    "plt.reset_quarto_runtime": {
        "notes": "Reset the per-document shared JS runtime emission flag so the next interactive Quarto figure emits the runtime script tag once again.",
        "example": """import plotato as plt

plt.reset_quarto_runtime()""",
        "returns": "None.",
    },
    "plt.quarto_embed": {
        "notes": "Wrap a Figure or FacetGrid for Quarto rich display, emitting the shared interactive JS runtime once per HTML document while keeping SVG, PDF, and PNG fallbacks for print outputs.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0.4, 1.2, 0.9])
embed = plt.quarto_embed(fig, width="100%")""",
        "returns": "A QuartoEmbed wrapper exposing _repr_mimebundle_, _repr_html_, _repr_svg_, _repr_png_, and _repr_pdf_.",
    },
    "plt.load_plotatorc": {
        "notes": "Plotato auto-loads ~/.ultraplotrc, ~/.config/plotato/plotatorc, ~/.plotatorc, ./plotatorc, and $PLOTATORC on import (skip with PLOTATO_NO_RC=1). Call load_plotatorc(path) to load a specific file at runtime.",
        "example": """import plotato as plt

# Save current modified defaults to ~/.plotatorc
plt.rc["font.size"] = 9.5
plt.rc["cmap"] = "IceFire"
plt.rc.save("~/.plotatorc")

# Or load a project-specific style file explicitly
plt.load_plotatorc("./paper.plotatorc")""",
        "returns": "The global RcConfigurator instance.",
    },
    "fig.save": {
        "notes": "Dispatches directly to the backend matching the file extension: .png (wgpu GPU), .svg (pure vector), .pdf (krilla PDF), .typ (Typst + LaTeX math), .html (interactive HTML/WASM), or .json (FigureSpec).",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.4)
ax.plot([0, 1, 2, 3], [0.2, 1.4, 0.9, 2.1])
fig.save("figure.png")
fig.save("figure.svg")
fig.save("figure.pdf")
fig.save("figure.typ")
fig.save("figure.html")""",
        "returns": "Path written to disk.",
    },
    "fig.set_facecolor": {
        "notes": "Sets or resets the figure background color across all export backends (SVG, CPU/WGPU PNG, PDF, Typst, and HTML). Accepts hex strings, named CSS/Matplotlib/OpenColor colors, grayscale strings (e.g. '0.95'), 'none'/'transparent', RGB/RGBA tuples in [0, 1], or None to reset to the active theme default.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.4)
ax.plot([0, 1, 2], [0.2, 1.1, 0.8])
fig.set_facecolor("#f5f5f5")
fig.save("tinted.svg")""",
        "returns": "The Figure instance for method chaining.",
    },
    "fig.get_facecolor": {
        "notes": "Returns the active figure background color override as a lowercase hex string ('#rrggbb' or '#rrggbbaa') or 'none', falling back to the active theme's default figure facecolor when no override is set.",
        "example": """import plotato as plt

fig, ax = plt.subplots()
fig.set_facecolor("tab:blue")
assert fig.get_facecolor() == "#1f77b4\"""",
        "returns": "Effective figure background color string ('#rrggbb', '#rrggbbaa', or 'none').",
    },
    "ax.scatter": {
        "notes": "Plots 2D markers with optional per-point color mapping (c + cmap) and area scaling (s). Passes NumPy arrays across PyO3 without Python loops.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
x = rng.normal(0, 1, 150)
y = 0.7 * x + rng.normal(0, 0.55, 150)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.scatter(x, y, c=x + y, s=28, cmap="Fire", alpha=0.9)
ax.colorbar(m, loc="r", label="x + y")
ax.format(xlabel="x", ylabel="y", title="Scatter")
fig.save("scatter.svg")""",
        "returns": "Mappable scatter collection.",
    },
    "ax.bar": {
        "notes": "Draws vertical or stacked bars using bottom= for cumulative offsets. Supports width, edgecolor, and automatic color cycling.",
        "example": """import numpy as np
import plotato as plt

x = np.arange(5)
a = np.array([2.4, 3.8, 3.1, 4.9, 4.2])
b = np.array([1.2, 1.5, 2.0, 1.3, 1.8])

fig, ax = plt.subplots(refwidth=3.4)
ax.bar(x, a, color="#e87d4b", label="Base")
ax.bar(x, b, bottom=a, color="#28b7b4", label="Extra")
ax.legend(loc="ul")
ax.format(xlabel="group", ylabel="count", title="Stacked bars")
fig.save("bar.svg")""",
        "returns": "BarContainer artist.",
    },
    "ax.step": {
        "notes": "Draws piecewise-constant step lines with transition placement controlled by where ('pre', 'mid', or 'post').",
        "example": """import numpy as np
import plotato as plt

x = np.arange(10)
y = [1.2, 2.5, 2.1, 3.8, 3.2, 4.5, 4.0, 5.1, 4.4, 5.6]

fig, ax = plt.subplots(refwidth=3.4)
ax.step(x, y, where="mid", color="#e87d4b", lw=2.0)
ax.format(xlabel="step", ylabel="level", title="Step plot")
fig.save("step.svg")""",
        "returns": "List of step line artists.",
    },
    "ax.area": {
        "notes": "Fills the region between y and a baseline (default 0). Pass negpos=True to shade positive and negative excursions in separate colors.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 2 * np.pi, 120)
y = np.sin(x) + 0.35 * np.cos(2 * x)

fig, ax = plt.subplots(refwidth=3.4)
ax.area(x, y, negpos=True)
ax.format(xlabel="x", ylabel="anomaly", title="Positive/negative area")
fig.save("area.svg")""",
        "returns": "Filled polygon artist(s).",
    },
    "ax.parametric": {
        "notes": "Plots a 1D curve whose color varies continuously along a parameter c using cmap and norm.",
        "example": """import numpy as np
import plotato as plt

t = np.linspace(0, 4 * np.pi, 240)
r = 0.25 + 0.14 * t

fig, ax = plt.subplots(refwidth=3.2)
m = ax.parametric(r * np.cos(t), r * np.sin(t), c=t, cmap="Fire", lw=2.4)
ax.colorbar(m, loc="r", label="angle t")
ax.format(title="Parametric spiral")
fig.save("parametric.svg")""",
        "returns": "Mappable LineCollection.",
    },
    "ax.lollipop": {
        "notes": "Draws vertical stems from the baseline capped with circular markers to compare discrete values with minimal ink.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.4)
ax.lollipop(["A", "B", "C", "D", "E"], [2.1, 3.8, 2.9, 4.7, 3.4])
ax.format(ylabel="score", title="Lollipop chart")
fig.save("lollipop.svg")""",
        "returns": "Axes with stem lines and marker dots.",
    },
    "ax.errorbar": {
        "notes": "Plots data points with symmetric or asymmetric vertical (yerr) and horizontal (xerr) uncertainty bars and caps.",
        "example": """import numpy as np
import plotato as plt

x = np.arange(6)
y = np.array([1.1, 2.3, 1.9, 3.4, 2.8, 3.9])
sigma = np.array([0.25, 0.35, 0.3, 0.4, 0.28, 0.32])

fig, ax = plt.subplots(refwidth=3.4)
ax.errorbar(x, y, yerr=sigma, color="#e87d4b", capsize=3.0)
ax.format(xlabel="trial", ylabel="measurement", title="Error bars")
fig.save("errorbar.svg")""",
        "returns": "ErrorbarContainer.",
    },
    "ax.pie": {
        "notes": "Draws circular wedge proportions with optional slice labels, explode offsets, and custom color sequences.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.2)
ax.pie([32, 24, 18, 14, 12], labels=["A", "B", "C", "D", "E"])
ax.format(title="Share breakdown")
fig.save("pie.svg")""",
        "returns": "Pie wedge artists.",
    },
    "ax.violinplot": {
        "notes": "Computes Gaussian KDE envelopes and inner quartile bars natively in Rust across SVG, PDF, PNG, and WGPU backends. Supports single-sided half violins via side='low' or side='high', tidy data=/x=/y=/hue= dodged grouping, and paired back-to-back split violins via split=True when hue has two levels. Rust equivalent: AxesHandle::violin_with_side.",
        "param_docs": {
            "side": "Which half of each KDE envelope to draw: 'both' (default full symmetric violin), 'low' (left/bottom half), or 'high' (right/top half).",
            "split": "When True with a 2-level hue/by grouping, draw paired back-to-back split half violins (first hue on 'low', second on 'high') sharing each category position.",
            "hue": "Grouping variable used to dodge violins by color, or pair two levels back-to-back when split=True.",
            "by": "Alias for hue grouping.",
        },
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(3)
n = 140
data = {
    "cohort": ["A"] * (2 * n) + ["B"] * (2 * n),
    "arm": (["Control"] * n + ["Treated"] * n) * 2,
    "score": np.concatenate([
        rng.normal(0.9, 0.5, n),
        rng.normal(1.6, 0.55, n),
        rng.normal(1.3, 0.45, n),
        rng.normal(2.1, 0.6, n),
    ]),
}

fig, axs = plt.subplots(ncols=2, refwidth=3.2)
axs[0].violinplot([rng.normal(1.0, 0.5, n), rng.normal(1.8, 0.6, n)], side="high")
axs[0].format(ylabel="score", title="Half violins (side='high')")

axs[1].violinplot(data=data, x="cohort", y="score", hue="arm", split=True)
axs[1].legend(loc="ul")
axs[1].format(title="Paired split violins (split=True)")
fig.save("violin.svg")""",
        "returns": "Violin artist collection.",
    },
    "ax.violin": {
        "notes": "UltraPlot-style alias for ax.violinplot(). Renders native Rust Gaussian KDE violins with optional inner quartile boxes, single-sided half violins via side='low' | 'high', and paired back-to-back split violins via hue=... with split=True. Rust equivalent: AxesHandle::violin_with_side.",
        "param_docs": {
            "side": "Which half of each KDE envelope to draw: 'both' (default full symmetric violin), 'low' (left/bottom half), or 'high' (right/top half).",
            "split": "When True with a 2-level hue/by grouping, draw paired back-to-back split half violins (first hue on 'low', second on 'high') sharing each category position.",
            "hue": "Grouping variable used to dodge violins by color, or pair two levels back-to-back when split=True.",
            "by": "Alias for hue grouping.",
        },
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
n = 120
data = {
    "stage": ["Pre"] * (2 * n) + ["Post"] * (2 * n),
    "group": (["Low"] * n + ["High"] * n) * 2,
    "response": np.concatenate([
        rng.normal(0.8, 0.45, n),
        rng.normal(1.3, 0.5, n),
        rng.normal(1.1, 0.4, n),
        rng.normal(1.9, 0.55, n),
    ]),
}

fig, ax = plt.subplots(refwidth=3.6)
ax.violin(data=data, x="stage", y="response", hue="group", split=True)
ax.legend(loc="ul")
ax.format(ylabel="response", title="Split violin comparison")
fig.save("split_violin.svg")""",
        "returns": "Violin artist collection.",
    },
    "ax.boxplot": {
        "notes": "Draws median lines, interquartile boxes, whiskers, and outlier fliers across one or more sample groups.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(5)
groups = [rng.normal(mu, 0.6, 100) for mu in (1.0, 2.1, 1.6, 2.7)]

fig, ax = plt.subplots(refwidth=3.4)
ax.boxplot(groups)
ax.format(ylabel="value", title="Box plot")
fig.save("box.svg")""",
        "returns": "Boxplot artist collection.",
    },
    "ax.beeswarm": {
        "notes": "Places every observation without overlapping markers using a deterministic swarm packing pass.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(9)
groups = [rng.normal(mu, 0.45, 45) for mu in (1.0, 2.2, 1.5)]

fig, ax = plt.subplots(refwidth=3.4)
ax.beeswarm(groups)
ax.format(ylabel="response", title="Beeswarm")
fig.save("beeswarm.svg")""",
        "returns": "Axes with swarm scatter artists.",
    },
    "ax.hist": {
        "notes": "Bins 1D samples in Rust and renders crisp bar or step histograms with optional density normalization and multiple overlaid series.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(11)
fig, ax = plt.subplots(refwidth=3.4)
ax.hist(rng.normal(0, 1, 500), bins=24, alpha=0.8, color="#e87d4b", label="A")
ax.hist(rng.normal(1.2, 0.8, 500), bins=24, alpha=0.75, color="#28b7b4", label="B")
ax.legend(loc="ur")
ax.format(xlabel="value", ylabel="count", title="Histogram")
fig.save("hist.svg")""",
        "returns": "Histogram counts, bin edges, and bar artists.",
    },
    "ax.hist2d": {
        "notes": "Bins paired (x, y) samples onto a 2D regular grid and colors each cell with cmap.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(19)
x = rng.normal(0, 1, 2000)
y = 0.6 * x + rng.normal(0, 0.7, 2000)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.hist2d(x, y, bins=24, cmap="Magma")
ax.colorbar(m, loc="r", label="counts")
ax.format(xlabel="x", ylabel="y", title="2D histogram")
fig.save("hist2d.svg")""",
        "returns": "Mappable mesh.",
    },
    "ax.ecdf": {
        "notes": "Plots the empirical cumulative distribution function directly from raw samples without choosing bin widths.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(4)
fig, ax = plt.subplots(refwidth=3.4)
ax.ecdf(rng.normal(0, 1, 200), color="#e87d4b", label="Control")
ax.ecdf(rng.normal(0.8, 1.1, 200), color="#28b7b4", label="Treatment")
ax.legend(loc="lr")
ax.format(xlabel="x", ylabel="F(x)", title="ECDF")
fig.save("ecdf.svg")""",
        "returns": "Axes with ECDF step line.",
    },
    "ax.pcolormesh": {
        "notes": "Renders regular or curvilinear quadrilateral meshes directly into Rust vector/GPU primitives.",
        "example": """import numpy as np
import plotato as plt

X, Y = np.meshgrid(np.linspace(-2, 2, 24), np.linspace(-2, 2, 20))
Z = np.sin(X) * np.cos(Y)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.pcolormesh(X, Y, Z, cmap="Fire")
ax.colorbar(m, loc="r", label="Z")
ax.format(title="Quad mesh")
fig.save("pcolormesh.svg")""",
        "returns": "Mappable mesh.",
    },
    "ax.imshow": {
        "notes": "Displays a 2D scalar array or RGBA image with configurable origin ('upper'/'lower'), interpolation, and colormap normalization.",
        "example": """import numpy as np
import plotato as plt

yy, xx = np.mgrid[-2:2:64j, -2:2:64j]
img = np.sin(3 * np.hypot(xx, yy)) * np.exp(-(xx**2 + yy**2) / 3)

fig, ax = plt.subplots(refwidth=3.2)
m = ax.imshow(img, origin="lower", cmap="Magma")
ax.colorbar(m, loc="r", label="intensity")
ax.format(title="2D image")
fig.save("imshow.png")""",
        "returns": "Mappable image.",
    },
    "ax.hexbin": {
        "notes": "Aggregates dense 2D point clouds into hexagonal density cells for fast overplotting-free summaries.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(12)
x = rng.normal(0, 1, 3000)
y = 0.5 * x + rng.normal(0, 0.8, 3000)

fig, ax = plt.subplots(refwidth=3.4)
m = ax.hexbin(x, y, gridsize=16, cmap="Fire")
ax.colorbar(m, loc="r", label="count")
ax.format(xlabel="x", ylabel="y", title="Hexbin")
fig.save("hexbin.svg")""",
        "returns": "Mappable hex collection.",
    },
    "ax.tricontourf": {
        "notes": "Triangulates unstructured (x, y) coordinates and draws filled contours across the resulting Delaunay mesh.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(2)
x = rng.uniform(-2, 2, 120)
y = rng.uniform(-2, 2, 120)
z = np.exp(-(x**2 + y**2)) - 0.5 * np.exp(-((x - 1)**2 + (y + 1)**2))

fig, ax = plt.subplots(refwidth=3.4)
m = ax.tricontourf(x, y, z, levels=9, cmap="Viridis")
ax.colorbar(m, loc="r", label="z")
ax.format(title="Unstructured contours")
fig.save("tricontourf.svg")""",
        "returns": "Mappable TriContourSet.",
    },
    "ax.quiver": {
        "notes": "Draws straight 2D velocity arrows at grid or scattered (X, Y) coordinates.",
        "example": """import numpy as np
import plotato as plt

X, Y = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
fig, ax = plt.subplots(refwidth=3.4)
ax.quiver(X, Y, -Y, X, color="#ebb04d")
ax.format(title="Vector field")
fig.save("quiver.svg")""",
        "returns": "Quiver artist.",
    },
    "ax.streamplot": {
        "notes": "Integrates continuous streamlines across a 2D vector field (U, V) with evenly spaced flow lines and directional arrows.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(-2, 2, 25)
y = np.linspace(-2, 2, 25)
X, Y = np.meshgrid(x, y)
U = -1 - X**2 + Y
V = 1 + X - Y**2

fig, ax = plt.subplots(refwidth=3.4)
ax.streamplot(x, y, U, V, color="#28b7b4")
ax.format(title="Streamlines")
fig.save("streamplot.svg")""",
        "returns": "StreamplotSet.",
    },
    "ax.radar": {
        "notes": "Draws circular or polygonal spider/radar charts natively in Rust, comparing one or more series across named spokes.",
        "example": """import plotato as plt

vals = [
    [0.92, 0.85, 0.95, 0.78, 0.88, 0.90],
    [0.55, 0.76, 0.62, 0.80, 0.68, 0.58],
]
fig, ax = plt.subplots(refwidth=3.4)
ax.radar(
    vals,
    labels=["Speed", "CPU", "PDF", "Geo", "Stats", "API"],
    colors=["#e87d4b", "#5ec2b0"],
    circular=True,
)
ax.format(title="Radar comparison")
fig.save("radar.svg")""",
        "returns": "Axes with native Rust radar polygons and grid rings.",
    },
    "ax.volcano": {
        "notes": "Plots log2 fold change against -log10(p-value) in pure Rust. Highlights upregulated, downregulated, and non-significant features with threshold guides and non-overlapping labels for top hits.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(42)
log2fc = rng.normal(0.0, 1.4, 240)
pvals = 10.0 ** (-np.clip(0.45 * log2fc**2 + rng.exponential(0.6, 240), 0.05, 6.0))
genes = [f"GENE{i}" for i in range(240)]

fig, ax = plt.subplots(refwidth=3.8)
ax.volcano(log2fc, pvals, labels=genes, fc_thresh=1.0, p_thresh=0.05, top_n_labels=8)
ax.format(title="Differential expression")
fig.save("volcano.svg")""",
        "returns": "Axes with threshold lines, grouped scatter points, and hit labels.",
    },
    "ax.forest": {
        "notes": "Draws a publication-grade meta-analysis forest plot in pure Rust with confidence-interval whiskers, weight-scaled squares, a null-effect reference line, and an optional inverse-variance pooled diamond.",
        "example": """import plotato as plt

studies = ["Trial A", "Trial B", "Trial C", "Trial D", "Trial E"]
est = [0.42, 0.18, 0.65, -0.08, 0.51]
lo = [0.18, -0.10, 0.43, -0.34, 0.32]
hi = [0.66, 0.46, 0.87, 0.18, 0.70]

fig, ax = plt.subplots(refwidth=4.2)
ax.forest(studies, est, lo, hi, null_value=0.0, show_pooled=True)
ax.format(title="Treatment effect (95% CI)")
fig.save("forest.svg")""",
        "returns": "Axes with study intervals, markers, CI labels, and optional pooled summary.",
    },
    "ax.qqplot": {
        "notes": "Compares sample quantiles against theoretical Normal quantiles in pure Rust with a quartile or OLS reference line and a shaded pointwise confidence band.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(7)
samples = rng.normal(0.0, 1.0, 120)

fig, ax = plt.subplots(refwidth=3.6)
ax.qqplot(samples, quartile_line=True, show_ci=True, ci_level=0.95)
ax.format(title="Normal Q-Q diagnostic")
fig.save("qqplot.svg")""",
        "returns": "Axes with Q-Q points, reference line, and confidence envelope.",
    },
    "ax.bland_altman": {
        "notes": "Plots paired method means ((m1 + m2) / 2) against differences (m1 - m2) in pure Rust, adding the mean bias line, ±1.96 SD limits of agreement, and shaded agreement bands.",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(19)
truth = rng.uniform(10.0, 40.0, 80)
m1 = truth + rng.normal(0.0, 1.1, 80)
m2 = truth + rng.normal(-0.5, 1.3, 80)

fig, ax = plt.subplots(refwidth=3.8)
ax.bland_altman(m1, m2, loa_sd=1.96, show_band=True)
ax.format(title="Method agreement")
fig.save("bland_altman.svg")""",
        "returns": "Axes with difference points, bias line, and limits of agreement.",
    },
    "ax.parallel_coords": {
        "notes": "Maps multidimensional tables onto parallel vertical axes natively in Rust. Supports automatic per-column normalization, group coloring, and smooth cubic Bezier bundles (curved=True).",
        "example": """import numpy as np
import plotato as plt

rng = np.random.default_rng(12)
data = np.vstack([
    rng.normal([0.2, 0.8, 0.3, 0.85], 0.12, size=(12, 4)),
    rng.normal([0.75, 0.35, 0.72, 0.25], 0.12, size=(12, 4)),
])
groups = [0] * 12 + [1] * 12

fig, ax = plt.subplots(refwidth=4.2)
ax.parallel_coords(data, columns=["F1", "F2", "F3", "F4"], groups=groups, curved=True)
ax.format(title="Parallel coordinates")
fig.save("parallel_coords.svg")""",
        "returns": "Axes with normalized parallel trajectories and vertical feature axes.",
    },
    "fig.to_embed_html": {
        "notes": "Renders the figure to a self-contained, collision-free HTML fragment with scoped CSS and DOM/SVG IDs. Supports interactive pan/zoom, tooltips, legend toggles, freehand lasso selection, and optional cross-panel linked brushing via linked_brush=True. By default the embed adapts to its host page: the outer background is transparent and outer chrome (ticks, labels, titles, outer legends/colorbars) plus the toolbar follow light/dark mode while inner plot content keeps its colors; pass facecolor='white' (or set an explicit figure facecolor/dark theme) for a fixed opaque look.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 6, 120)
fig, axs = plt.subplots(1, 2, refwidth=3.2)
axs[0].scatter(x, np.sin(x), color="#e87d4b", label="sin(x)")
axs[1].scatter(x, np.cos(x), color="#5ec2b0", label="cos(x)")
axs[0].format(title="Panel A", xlabel="Time ($t$)", ylabel="Amplitude ($y$)")
axs[1].format(title="Panel B", xlabel="Time ($t$)", ylabel="Phase ($z$)")

fragment = fig.to_embed_html(linked_brush=True)
with open("embed.html", "w", encoding="utf-8") as f:
    f.write(fragment)""",
        "returns": "Self-contained HTML <div> fragment with interactive pan, zoom, lasso/box selection, linked brushing, tooltips, legend toggles, and SVG/PNG download.",
    },
    "fig.apply_patch": {
        "notes": "Atomically applies an RFC 6902 JSON Patch (add, remove, replace, move, copy, test) to the figure in place. Validates schema_version and all FigureSpec invariants before committing, rolling back completely on any error while keeping live Axes handles attached.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=4.0)
ax.plot([0, 1, 2], [1, 2, 1.5], label="Signal")
ax.format(title="Initial")

fig.apply_patch([
    {"op": "test", "path": "/schema_version", "value": 1},
    {"op": "replace", "path": "/axes/0/config/title", "value": "Patched Live"},
    {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
    {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 2.4},
])""",
        "returns": "The mutated Figure instance for chaining.",
    },
    "fig.update_series": {
        "notes": "Mutates series x/y/z arrays directly in Rust with zero JSON serialization round-trips for 60 FPS interactive slider callbacks and streaming widgets.",
        "example": """import numpy as np
import plotato as plt

x = np.linspace(0, 2 * np.pi, 100)
fig, ax = plt.subplots(refwidth=4.0)
ax.plot(x, np.sin(x), color="#2b5b84")

# Ultra-fast in-place update for live sliders
fig.update_series(0, 0, y=np.sin(x + 0.5))""",
        "returns": "The mutated Figure instance for chaining.",
    },
    "Figure::apply_patch": {
        "notes": "Atomically applies an RFC 6902 JSON Patch string to the underlying FigureSpec in place, validating schema_version and invariants before committing.",
        "example": """use plotato::{PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0).plot(&[0.0, 1.0, 2.0], &[1.0, 2.0, 1.5], Some("signal"));
    fig.apply_patch(r#"[{"op":"replace","path":"/suptitle","value":"Live Update"}]"#)?;
    Ok(())
}""",
        "returns": "Result<(), PlotatoError>; original Figure is untouched on any error.",
    },
    "Plotato.apply_patch!": {
        "notes": "Atomically applies an RFC 6902 JSON Patch string to a Figure in place via libplotato_ffi, rolling back completely if any operation or validation fails.",
        "example": """using Plotato

fig, ax = subplots(1, 1)
plot!(ax, [0.0, 1.0, 2.0], [1.0, 2.0, 1.5])
apply_patch!(fig, \"\"\"[{"op":"replace","path":"/suptitle","value":"Patched"}]\"\"\")""",
        "returns": "The mutated Figure.",
    },
    "Figure::to_embed_html_configured": {
        "notes": "Renders the figure to a collision-free interactive HTML fragment with explicit EmbedHtmlOptions (include_js, facecolor, linked_brush cross-panel selection, and adaptive_theme host light/dark adaptation, enabled by default).",
        "example": """use plotato::{EmbedHtmlOptions, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 2);
    fig.axes(0).scatter(&[0.0, 1.0, 2.0], &[1.0, 2.0, 1.5], Some("A"));
    fig.axes(1).scatter(&[2.0, 1.0, 0.0], &[0.5, 1.5, 2.5], Some("B"));
    let opts = EmbedHtmlOptions {
        linked_brush: true,
        ..EmbedHtmlOptions::default()
    };
    let fragment = fig.to_embed_html_configured(&opts)?;
    assert!(fragment.contains("plotato-embed"));
    Ok(())
}""",
        "returns": "Result<String, PlotatoError> with scoped interactive HTML fragment.",
    },
    "plotato_figure_apply_patch": {
        "notes": "Atomically applies an RFC 6902 JSON Patch string (NUL-terminated UTF-8) to a PlotatoFigure in place. Returns 0 on success or -1 on error without mutating the figure.",
        "example": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.5, 3.2, 150.0);
    const char *patch = "[{\\"op\\":\\"replace\\",\\"path\\":\\"/suptitle\\",\\"value\\":\\"Patched\\"}]";
    int32_t rc = plotato_figure_apply_patch(fig, patch);
    plotato_figure_free(fig);
    return rc;
}""",
        "returns": "int32_t status code (0 on success, -1 on error).",
    },
    "plt.animation_runtime_js": {
        "notes": "Returns the shared zero-dependency JavaScript runtime defining window.__plotatoInitAnimation for multi-animation pages using Animation.to_embed_html(include_js=False).",
        "example": """import plotato as plt

runtime_js = plt.animation_runtime_js()
script_tag = plt.animation_script_tag()""",
        "returns": "String containing the shared interactive frame-scrubber JS runtime.",
    },
    "fig.to_png": {
        "notes": "Exports PNG bytes using the active backend or an explicit backend override. Pass backend='cpu' to use the pure-Rust tiny-skia + resvg CPU rasterizer (14.0 ms cold 1x1 PNG with zero GPU setup) for short-lived CLI scripts, CI jobs, or headless containers.",
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.6)
ax.plot([0, 1, 2, 3], [0.4, 1.5, 1.1, 2.2], color="#e87d4b")
ax.format(title="Fast cold-start PNG")

# Pure-Rust CPU rasterizer (no Vulkan/Metal/DX12 init)
png_bytes = fig.to_png(dpi=150, backend="cpu")
with open("plot.png", "wb") as f:
    f.write(png_bytes)""",
        "returns": "PNG image bytes.",
    },
    "Figure::to_png_cpu": {
        "notes": "Rasterizes the figure to PNG bytes on the CPU with pure-Rust tiny-skia and resvg. Skips wgpu adapter and shader setup for 14 ms cold-start single-figure exports in CLI tools and headless CI containers.",
        "example": """use plotato::{PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .plot(&[0.0, 1.0, 2.0, 3.0], &[0.4, 1.5, 1.1, 2.2], Some("signal"))
        .title("CPU PNG");

    let png = fig.to_png_cpu(150.0)?;
    std::fs::write("plot_cpu.png", png)?;
    Ok(())
}""",
        "returns": "Result<Vec<u8>, PlotatoError> containing encoded PNG bytes.",
    },
    "Figure::to_embed_html": {
        "notes": "Writes a self-contained, collision-free HTML fragment suitable for embedding multiple interactive plots on a single web page without external JavaScript.",
        "example": """use plotato::{PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .plot(&[0.0, 1.0, 2.0], &[0.5, 1.4, 1.1], Some("series"))
        .title("Portable embed");

    let fragment = fig.to_embed_html()?;
    std::fs::write("embed.html", fragment)?;
    Ok(())
}""",
        "returns": "Result<String, PlotatoError> with scoped HTML, CSS, SVG, and inline viewer script.",
    },
    "Plotato.to_embed_html": {
        "notes": 'Returns a collision-free interactive HTML fragment. Pluto.jl and IJulia invoke this automatically through Base.show(io, MIME("text/html"), fig).',
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.2, 3.0))
x = range(0, 2π, length=100)
plot!(ax, x, sin.(x); label="sin(x)", color="#e87d4b")
format!(ax; title="Interactive Julia embed")

html_fragment = to_embed_html(fig)""",
        "returns": "String containing a scoped interactive HTML <div> fragment.",
    },
    "plotato_render_embed_html": {
        "notes": "Renders a PlotatoFigure to a UTF-8 HTML fragment with unique per-figure DOM/SVG IDs and zero external requests. Free the returned PlotatoBuffer with plotato_free_buffer().",
        "example": """#include <stdio.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.5, 3.2, 150.0);
PlotatoBuffer html = plotato_render_embed_html(fig);
if (html.ptr != NULL) {
    fwrite(html.ptr, 1, html.len, stdout);
    plotato_free_buffer(html);
}
plotato_figure_free(fig);""",
        "returns": "PlotatoBuffer holding UTF-8 HTML fragment bytes.",
    },
    "plt.pandas_backend": {
        "notes": "Registers Plotato as a native pandas plotting backend via pd.options.plotting.backend = 'plotato'. Supports line, bar, barh, hist, box, kde, density, area, pie, scatter, and hexbin.",
        "example": """import pandas as pd
import plotato as plt

pd.options.plotting.backend = "plotato"

df = pd.DataFrame({
    "temp": [18.2, 19.5, 21.0, 20.4],
    "humid": [55.0, 52.0, 48.0, 51.0],
})
ax = df.plot(kind="line", title="Station readings")
ax.figure.save("pandas_backend.svg")""",
        "returns": "Module implementing pandas plotting backend hooks.",
    },
    "plt.DateFormatter": {
        "notes": "Formats Unix-seconds datetime ticks natively in Rust using strftime patterns and an optional UTC timezone offset in seconds.",
        "example": """import datetime as dt
import plotato as plt

dates = [dt.datetime(2025, 1, 1, h) for h in range(0, 18, 3)]
fig, ax = plt.subplots(refwidth=3.8)
ax.plot(dates, [1.2, 1.8, 2.5, 2.1, 1.9, 2.6])
ax.format(xformatter=plt.DateFormatter("%H:%M", tz_offset_secs=3600))
fig.save("date_formatter.svg")""",
        "returns": "DateFormatter instance.",
    },
    "plt.ConciseDateFormatter": {
        "notes": "Adaptive calendar-aware datetime formatter that switches precision across years, months, days, and hours with optional timezone offset.",
        "example": """import datetime as dt
import plotato as plt

dates = [dt.date(2025, m, 1) for m in range(1, 7)]
fig, ax = plt.subplots(refwidth=3.8)
ax.plot(dates, [10.0, 12.5, 11.8, 15.2, 16.0, 14.4])
ax.format(xformatter=plt.ConciseDateFormatter())
fig.save("concise_dates.svg")""",
        "returns": "ConciseDateFormatter instance.",
    },
    "plt.DateLocator": {
        "notes": "Calendar-aware tick locator for Unix-seconds datetime axes (supports 'year', 'month', 'day', 'hour', 'minute', and 'second' intervals).",
        "example": """import datetime as dt
import plotato as plt

dates = [dt.date(2025, m, 1) for m in range(1, 7)]
fig, ax = plt.subplots(refwidth=3.8)
ax.plot(dates, [10.0, 12.5, 11.8, 15.2, 16.0, 14.4])
ax.format(xlocator=plt.DateLocator("month"), xformatter="%b %Y")
fig.save("date_locator.svg")""",
        "returns": "DateLocator instance.",
    },
    "AxesHandle::plot_dates": {
        "notes": "Plots a time-series line against chrono::NaiveDate values and sets the x-axis scale to ScaleKind::DateTime automatically.",
        "example": """use plotato::{chrono::NaiveDate, subplots, PlotatoError};

fn main() -> Result<(), PlotatoError> {
    let dates = [
        NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
        NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
        NaiveDate::from_ymd_opt(2025, 3, 1).unwrap(),
    ];
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .plot_dates(&dates, &[12.4, 15.1, 14.3], Some("Series A"))
        .xdate_format("%b %Y", 0)
        .title("Monthly trend");
    fig.save("dates.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::twinx": {
        "notes": "Creates a secondary axes sharing the x-axis with an independent right y-axis, matching UltraPlot's twinx() workflow.",
        "example": """use plotato::subplots;

let mut fig = subplots(1, 1);
let mut ax = fig.axes(0);
ax.plot(&[0.0, 1.0, 2.0], &[1.0, 2.5, 2.0], Some("Temp (C)"));
ax.twinx()
    .plot(&[0.0, 1.0, 2.0], &[60.0, 52.0, 58.0], Some("Humidity (%)"))
    .ylabel("Humidity (%)");
fig.save("twinx.svg")?;""",
        "returns": "AxesHandle<'_> targeting the new twin axes.",
    },
    "AxesHandle::violin_with_side": {
        "notes": "Adds a native Rust KDE violin series drawing either full symmetric envelopes (ViolinSide::Both) or a single half (ViolinSide::Low or ViolinSide::High). Combine two calls with ViolinSide::Low and ViolinSide::High at the same positions to render paired back-to-back split violins.",
        "params": [
            {
                "name": "groups",
                "type": "Vec<ViolinGroupData>",
                "default": "",
                "desc": "Sample groups with optional category labels and numeric values.",
            },
            {
                "name": "side",
                "type": "ViolinSide",
                "default": "",
                "desc": "Which KDE half to render: ViolinSide::Both, ViolinSide::Low, or ViolinSide::High.",
            },
            {
                "name": "label",
                "type": "Option<&str>",
                "default": "",
                "desc": "Optional legend label for this violin series.",
            },
        ],
        "example": """use plotato::{ViolinGroupData, ViolinSide, subplots, PlotatoError};

fn main() -> Result<(), PlotatoError> {
    let left = vec![ViolinGroupData {
        label: Some("Cohort A".into()),
        values: vec![0.4, 0.8, 1.1, 1.2, 1.5, 1.9],
    }];
    let right = vec![ViolinGroupData {
        label: Some("Cohort A".into()),
        values: vec![1.0, 1.4, 1.7, 2.0, 2.3, 2.6],
    }];

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .violin_with_side(left, ViolinSide::Low, Some("Control"))
        .violin_with_side(right, ViolinSide::High, Some("Treated"))
        .title("Split violin");
    fig.save("split_violin.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
}
