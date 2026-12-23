"""Curated runnable examples: dynamical-systems markers (fixed points, bifurcations, trajectories)."""

from __future__ import annotations

from typing import Any

CURATED_DYNAMICS: dict[str, dict[str, Any]] = {
    "ax.fixed_points": {
        "notes": "Renders Strogatz-style equilibrium and bifurcation markers natively in Rust: solid filled circles for stable sinks, open circles for unstable sources, left half-filled circles for saddle / half-stable points, and warm-copper diamonds for bifurcation points. Alias: ax.equilibria(). Cross-language equivalents: Rust AxesHandle::fixed_points, Julia fixed_points!, C99 plotato_add_fixed_points.",
        "param_docs": {
            "x": "X-coordinates of equilibrium or bifurcation points.",
            "y": "Y-coordinates matching x.",
            "s": "Marker area in points squared (default 48.0).",
            "size": "Alias for s specifying marker area in points squared (overrides s when set).",
            "edgewidth": "Outline stroke width in points for marker rings and edges (default 1.6).",
            "fontsize": "Font size in points for per-point equilibrium text labels (default 8.5).",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic stability legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import numpy as np
import plotato as plt

x = np.linspace(-1.6, 1.6, 200)
fig, ax = plt.subplots(refwidth=3.8)
ax.axhline(0.0, color="#8f7b70", ls="--", lw=1.0)
ax.plot(x, x - x**3, color="#28b7b4", lw=2.0)
ax.fixed_points(
    [-1.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    ["stable", "unstable", "stable"],
    labels=["$x_-^*$", "$0$", "$x_+^*$"],
    legend="ur",
)
ax.format(xlabel="$x$", ylabel="$\\\\dot{x}$", title="1D phase-line equilibria")
fig.save("fixed_points.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.equilibria": {
        "notes": "Alias for ax.fixed_points(). Plots Strogatz-style equilibrium and bifurcation markers (filled stable, open unstable, half-filled saddle / half-stable, and diamond bifurcation points) natively in Rust. Cross-language equivalents: Rust AxesHandle::fixed_points, Julia fixed_points!, C99 plotato_add_fixed_points.",
        "param_docs": {
            "x": "X-coordinates of equilibrium or bifurcation points.",
            "y": "Y-coordinates matching x.",
            "s": "Marker area in points squared (default 48.0).",
            "size": "Alias for s specifying marker area in points squared (overrides s when set).",
            "edgewidth": "Outline stroke width in points for marker rings and edges (default 1.6).",
            "fontsize": "Font size in points for per-point equilibrium text labels (default 8.5).",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic stability legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(refwidth=3.8)
ax.equilibria(
    [-1.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.8],
    ["stable", "saddle", "unstable", "bifurcation"],
    labels=["Sink", "Saddle", "Source", "Fold"],
    show_legend=True,
    legend="ul",
)
ax.format(xlabel="$x$", ylabel="$y$", title="Equilibria & fold marker")
fig.save("equilibria.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.bifurcation": {
        "notes": "Splits a continuation branch (x, y) by boolean stability flags natively in Rust into solid (stable) and dashed (unstable) segments joined at exact shared midpoints with zero visual gap, deduplicated legend entries, and optional bifurcation diamond markers at stability transitions. Cross-language equivalents: Rust AxesHandle::bifurcation, Julia bifurcation!, C99 plotato_add_bifurcation.",
        "param_docs": {
            "x": "Continuation parameter values along the horizontal axis (e.g. bifurcation parameter mu).",
            "y": "Equilibrium branch coordinates matching x.",
            "lw": "Branch line width in typographic points (default 2.0).",
            "linewidth": "Branch line width in points (overrides lw when set).",
            "label": "Shorthand legend label overriding stable_label when stable_label keeps its default.",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic branch legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import numpy as np
import plotato as plt

mu = np.linspace(-1.0, 1.5, 200)
mu_pos = np.linspace(0.0, 1.5, 140)

fig, ax = plt.subplots(refwidth=4.0)
ax.bifurcation(mu, np.zeros_like(mu), mu < 0.0, color="#28b7b4", mark_bifurcations=True)
ax.bifurcation(mu_pos, np.sqrt(mu_pos), np.ones_like(mu_pos, dtype=bool), color="#28b7b4", stable_label=None, unstable_label=None)
ax.bifurcation(mu_pos, -np.sqrt(mu_pos), np.ones_like(mu_pos, dtype=bool), color="#28b7b4", stable_label=None, unstable_label=None)
ax.legend(loc="ul")
ax.format(xlabel="$\\\\mu$", ylabel="$x^*$", title="Supercritical pitchfork bifurcation")
fig.save("bifurcation.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.trajectory": {
        "notes": "Renders a NaN-safe phase-space trajectory (x, y) natively in Rust with directional arrowheads placed evenly by normalized arc length (or at explicit arrow_positions fractions) plus optional open start and filled end markers. Cross-language equivalents: Rust AxesHandle::trajectory, Julia trajectory!, C99 plotato_add_trajectory.",
        "param_docs": {
            "x": "Phase-space x-coordinates along the orbit (NaN values cleanly break discontinuous segments).",
            "y": "Phase-space y-coordinates matching x.",
            "lw": "Trajectory stroke width in typographic points (default 1.6).",
            "linewidth": "Trajectory stroke width in points (overrides lw when set).",
            "ls": "Trajectory line style shorthand (default '-').",
            "linestyle": "Trajectory line style (overrides ls when set).",
            "arrow_size": "Directional arrowhead length in typographic points (default 7.0).",
            "legend": "Placement location ('ur', 'ul', etc.) or True to attach an automatic legend.",
            "legend_kw": "Extra keyword arguments forwarded to ax.legend() when legend is enabled.",
        },
        "example": """import numpy as np
import plotato as plt

t = np.linspace(0.0, 4.0 * np.pi, 320)
r_in = 1.0 - 0.75 * np.exp(-0.25 * t)
r_out = 1.0 + 0.55 * np.exp(-0.28 * t)

fig, ax = plt.subplots(refwidth=3.6)
ax.trajectory(r_in * np.cos(t), r_in * np.sin(t), color="#28b7b4", arrows=4, start_marker=True, label="Inner orbit")
ax.trajectory(r_out * np.cos(t + 1.1), r_out * np.sin(t + 1.1), color="#e87d4b", arrows=4, start_marker=True, label="Outer orbit")
ax.legend(loc="ur")
ax.format(xlabel="$x$", ylabel="$y$", title="Limit-cycle phase trajectories")
fig.save("trajectory.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "AxesHandle::fixed_points": {
        "notes": "Plots Strogatz-style equilibrium and bifurcation markers (Stable filled circle, Unstable open circle, Saddle left half-filled circle, Bifurcation warm-copper diamond) with optional callout labels and legend entries. Cross-language equivalents: Python ax.fixed_points() / ax.equilibria(), Julia fixed_points!, C99 plotato_add_fixed_points.",
        "params": [
            {
                "name": "points",
                "type": "&[FixedPoint]",
                "default": "",
                "desc": "Slice of FixedPoint values specifying (x, y), StabilityKind, and optional text label.",
            },
            {
                "name": "cfg",
                "type": "&FixedPointsConfig",
                "default": "",
                "desc": "Styling config controlling color, bifurcation_color, marker_size, edge_width, label_fontsize, and legend labels.",
            },
        ],
        "example": """use plotato::{FixedPoint, FixedPointsConfig, PlotatoError, StabilityKind, subplots};

fn main() -> Result<(), PlotatoError> {
    let pts = [
        FixedPoint::new(-1.0, 0.0, StabilityKind::Stable).with_label("x_-*"),
        FixedPoint::new(0.0, 0.0, StabilityKind::Unstable).with_label("0"),
        FixedPoint::new(1.0, 0.0, StabilityKind::Stable).with_label("x_+*"),
    ];
    let mut cfg = FixedPointsConfig::default();
    cfg.show_legend = true;

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .fixed_points(&pts, &cfg)
        .xlabel("x")
        .ylabel("dx/dt")
        .title("Fixed points");
    fig.save("fixed_points.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::try_fixed_points": {
        "notes": "Fallible counterpart to AxesHandle::fixed_points returning Result<&mut Self, PlotatoError> instead of panicking on invalid configuration values.",
        "params": [
            {
                "name": "points",
                "type": "&[FixedPoint]",
                "default": "",
                "desc": "Slice of FixedPoint entries with coordinates, StabilityKind, and optional labels.",
            },
            {
                "name": "cfg",
                "type": "&FixedPointsConfig",
                "default": "",
                "desc": "Styling and legend configuration for fixed-point markers.",
            },
        ],
        "example": """use plotato::{FixedPoint, FixedPointsConfig, PlotatoError, StabilityKind, subplots};

fn main() -> Result<(), PlotatoError> {
    let pts = [FixedPoint::new(0.0, 0.0, StabilityKind::Bifurcation).with_label("SN")];
    let mut fig = subplots(1, 1);
    fig.axes(0).try_fixed_points(&pts, &FixedPointsConfig::default())?;
    fig.save("fixed_points.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::bifurcation": {
        "notes": "Splits a continuation branch (x, y) by boolean stable flags into solid (stable) and dashed (unstable) segments with zero-gap transition midpoints and optional bifurcation diamonds. Cross-language equivalents: Python ax.bifurcation(), Julia bifurcation!, C99 plotato_add_bifurcation.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Bifurcation parameter coordinates along the horizontal axis.",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Equilibrium branch coordinates matching x.",
            },
            {
                "name": "stable",
                "type": "impl AsRef<[bool]>",
                "default": "",
                "desc": "Per-point stability flags (true = solid stable, false = dashed unstable).",
            },
            {
                "name": "cfg",
                "type": "&BifurcationConfig",
                "default": "",
                "desc": "Styling config for line colors, linewidth, unstable_linestyle, mark_bifurcations, and legend labels.",
            },
        ],
        "example": """use plotato::{BifurcationConfig, LegendLocation, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mu: Vec<f64> = (-50..=50).map(|i| i as f64 * 0.02).collect();
    let y0 = vec![0.0; mu.len()];
    let stable: Vec<bool> = mu.iter().map(|&m| m < 0.0).collect();

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .bifurcation(&mu, &y0, &stable, &BifurcationConfig::default())
        .xlabel("mu")
        .ylabel("x*")
        .title("Pitchfork branch")
        .legend(LegendLocation::UpperLeft);
    fig.save("bifurcation.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::try_bifurcation": {
        "notes": "Fallible counterpart to AxesHandle::bifurcation returning Result<&mut Self, PlotatoError> on length mismatches or invalid styling options.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Bifurcation parameter coordinates.",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Equilibrium branch coordinates matching x.",
            },
            {
                "name": "stable",
                "type": "impl AsRef<[bool]>",
                "default": "",
                "desc": "Boolean stability flags matching x and y.",
            },
            {
                "name": "cfg",
                "type": "&BifurcationConfig",
                "default": "",
                "desc": "Branch and bifurcation marker configuration.",
            },
        ],
        "example": """use plotato::{BifurcationConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let x = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let y = [0.0; 5];
    let stable = [true, true, false, false, false];
    let mut fig = subplots(1, 1);
    fig.axes(0).try_bifurcation(&x, &y, &stable, &BifurcationConfig::default())?;
    fig.save("bifurcation.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::trajectory": {
        "notes": "Plots a NaN-safe phase-space trajectory (x, y) with directional arrowheads spaced by normalized arc length and optional start/end state markers. Cross-language equivalents: Python ax.trajectory(), Julia trajectory!, C99 plotato_add_trajectory.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space x-coordinates (NaN splits discontinuous segments cleanly).",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space y-coordinates matching x.",
            },
            {
                "name": "cfg",
                "type": "&TrajectoryConfig",
                "default": "",
                "desc": "Styling config for color, linewidth, n_arrows, arrow_positions, arrow_size, start_marker, end_marker, and label.",
            },
        ],
        "example": """use plotato::{PlotatoError, TrajectoryConfig, subplots};

fn main() -> Result<(), PlotatoError> {
    let n = 180;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 * 0.06;
        let r = 1.0 + 0.5 * (-0.25 * t).exp();
        x.push(r * t.cos());
        y.push(r * t.sin());
    }
    let mut cfg = TrajectoryConfig::default();
    cfg.n_arrows = 4;
    cfg.start_marker = true;
    cfg.label = Some("Orbit".into());

    let mut fig = subplots(1, 1);
    fig.axes(0)
        .trajectory(&x, &y, &cfg)
        .xlabel("x")
        .ylabel("y")
        .title("Phase trajectory");
    fig.save("trajectory.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::try_trajectory": {
        "notes": "Fallible counterpart to AxesHandle::trajectory returning Result<&mut Self, PlotatoError> on length mismatches or invalid config values.",
        "params": [
            {
                "name": "x",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space x-coordinates.",
            },
            {
                "name": "y",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Phase-space y-coordinates matching x.",
            },
            {
                "name": "cfg",
                "type": "&TrajectoryConfig",
                "default": "",
                "desc": "Trajectory styling and arrowhead configuration.",
            },
        ],
        "example": """use plotato::{PlotatoError, TrajectoryConfig, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0).try_trajectory(&[0.0, 1.0, 2.0], &[0.0, 0.8, 0.2], &TrajectoryConfig::default())?;
    fig.save("trajectory.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "Plotato.fixed_points!": {
        "notes": "Plots Strogatz-style equilibrium and bifurcation markers on ax. Each stability element accepts a String/Symbol ('stable', 'unstable', 'saddle', 'bifurcation' and aliases), Bool (true = stable, false = unstable), or integer code (1, -1, 0, 2). Cross-language equivalents: Python ax.fixed_points() / ax.equilibria(), Rust AxesHandle::fixed_points, C99 plotato_add_fixed_points.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "X-coordinates of fixed points.",
            },
            {
                "name": "y",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Y-coordinates matching x.",
            },
            {
                "name": "stability",
                "type": "AbstractVector",
                "default": "",
                "desc": "Per-point stability kinds (String/Symbol, Bool, or integer code 1/-1/0/2).",
            },
            {
                "name": "labels",
                "type": "Union{Nothing, AbstractVector}",
                "default": "nothing",
                "desc": "Optional per-point text labels.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional marker color override (defaults to theme ink).",
            },
            {
                "name": "marker_size",
                "type": "Real",
                "default": "48.0",
                "desc": "Marker area in points squared.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.2, 3.0))
x = range(-1.5, 1.5, length=160)
plot!(ax, x, x .- x.^3; color="#28b7b4", linewidth=2.0)
fixed_points!(
    ax,
    [-1.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
    [:stable, :unstable, :stable];
    labels=["x-*", "0", "x+*"],
    marker_size=52.0,
)
format!(ax; title="Equilibria", xlabel="x", ylabel="dx/dt")
savefig(fig, "fixed_points.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.bifurcation!": {
        "notes": "Plots a bifurcation branch (x, y) partitioned by stable flags into solid (stable) and dashed (unstable) segments with shared transition midpoints and optional bifurcation diamonds. Cross-language equivalents: Python ax.bifurcation(), Rust AxesHandle::bifurcation, C99 plotato_add_bifurcation.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Continuation parameter values along the horizontal axis.",
            },
            {
                "name": "y",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Equilibrium branch coordinates matching x.",
            },
            {
                "name": "stable",
                "type": "AbstractVector",
                "default": "",
                "desc": "Boolean or integer stability flags matching x and y.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional branch color override.",
            },
            {
                "name": "linewidth",
                "type": "Real",
                "default": "2.0",
                "desc": "Branch stroke width in points.",
            },
            {
                "name": "mark_bifurcations",
                "type": "Bool",
                "default": "true",
                "desc": "Mark stability-flip transitions with bifurcation diamonds when true.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.4, 3.0))
mu = collect(range(-1.0, 1.5, length=180))
bifurcation!(ax, mu, zeros(length(mu)), mu .< 0.0; color="#28b7b4", linewidth=2.0, mark_bifurcations=true)
format!(ax; title="Bifurcation branch", xlabel="mu", ylabel="x*")
savefig(fig, "bifurcation.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.trajectory!": {
        "notes": "Plots a NaN-safe phase-space trajectory (x, y) with n_arrows directional arrowheads spaced evenly along normalized arc length. Cross-language equivalents: Python ax.trajectory(), Rust AxesHandle::trajectory, C99 plotato_add_trajectory.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Phase-space x-coordinates.",
            },
            {
                "name": "y",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Phase-space y-coordinates matching x.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional trajectory and arrowhead color.",
            },
            {
                "name": "linewidth",
                "type": "Real",
                "default": "1.6",
                "desc": "Trajectory stroke width in points.",
            },
            {
                "name": "n_arrows",
                "type": "Integer",
                "default": "3",
                "desc": "Number of evenly spaced arc-length directional arrowheads.",
            },
            {
                "name": "label",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional legend label for the trajectory.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(4.0, 3.4))
t = range(0.0, 4pi, length=240)
r = 1.0 .+ 0.5 .* exp.(-0.25 .* t)
trajectory!(ax, r .* cos.(t), r .* sin.(t); color="#e87d4b", linewidth=1.8, n_arrows=4, label="Orbit")
format!(ax; title="Phase trajectory", xlabel="x", ylabel="y")
savefig(fig, "trajectory.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "plotato_add_fixed_points": {
        "notes": "Adds Strogatz-style equilibrium and bifurcation markers to subplot ax_idx via the C99 ABI. stability_codes uses 1 = Stable (filled circle), -1 = Unstable (open circle), 0 = Saddle / half-stable (left half-filled circle), and 2 = Bifurcation (warm-copper diamond). Cross-language equivalents: Python ax.fixed_points() / ax.equilibria(), Rust AxesHandle::fixed_points, Julia fixed_points!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n x-coordinates.",
            },
            {
                "name": "y",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n y-coordinates.",
            },
            {
                "name": "stability_codes",
                "type": "const int32_t *",
                "default": "",
                "desc": "Pointer to n stability codes (1 = stable, -1 = unstable, 0 = saddle, 2 = bifurcation).",
            },
            {
                "name": "labels",
                "type": "const char *const *",
                "default": "NULL",
                "desc": "Optional array of n NUL-terminated UTF-8 labels (or NULL).",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of fixed points.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex color string (NULL or empty for theme ink).",
            },
            {
                "name": "marker_size",
                "type": "double",
                "default": "48.0",
                "desc": "Marker area in pt^2 (pass <= 0.0 for default 48.0).",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.4, 3.0, 150.0);
const double xs[3] = {-1.0, 0.0, 1.0};
const double ys[3] = {0.0, 0.0, 0.0};
const int32_t codes[3] = {1, -1, 1};
const char *labels[3] = {"x-*", "0", "x+*"};

plotato_add_fixed_points(fig, 0, xs, ys, codes, labels, 3, NULL, 48.0);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_bifurcation": {
        "notes": "Adds a bifurcation branch (x, y) partitioned by stable_flags (!= 0 solid stable, 0 dashed unstable) with zero-gap transition midpoints and optional bifurcation diamonds to subplot ax_idx. Cross-language equivalents: Python ax.bifurcation(), Rust AxesHandle::bifurcation, Julia bifurcation!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n bifurcation parameter values.",
            },
            {
                "name": "y",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n equilibrium branch values.",
            },
            {
                "name": "stable_flags",
                "type": "const int32_t *",
                "default": "",
                "desc": "Pointer to n stability flags (non-zero = solid stable, 0 = dashed unstable).",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of points along the branch.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex color string (NULL or empty for next theme cycle color).",
            },
            {
                "name": "linewidth",
                "type": "double",
                "default": "2.0",
                "desc": "Branch stroke width in pt (pass <= 0.0 for default 2.0).",
            },
            {
                "name": "mark_bifurcations",
                "type": "int32_t",
                "default": "1",
                "desc": "Non-zero to mark stability-flip transitions with bifurcation diamonds.",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.4, 3.0, 150.0);
const double mu[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
const double y0[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
const int32_t stable[5] = {1, 1, 0, 0, 0};

plotato_add_bifurcation(fig, 0, mu, y0, stable, 5, "#28b7b4", 2.0, 1);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_trajectory": {
        "notes": "Adds a NaN-safe phase-space trajectory (x, y) with n_arrows normalized arc-length directional arrowheads to subplot ax_idx. Cross-language equivalents: Python ax.trajectory(), Rust AxesHandle::trajectory, Julia trajectory!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n phase-space x-coordinates.",
            },
            {
                "name": "y",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n phase-space y-coordinates.",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of trajectory vertices.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex color string (NULL or empty for next theme cycle color).",
            },
            {
                "name": "linewidth",
                "type": "double",
                "default": "1.6",
                "desc": "Stroke width in pt (pass <= 0.0 for default 1.6).",
            },
            {
                "name": "n_arrows",
                "type": "size_t",
                "default": "3",
                "desc": "Number of evenly spaced normalized arc-length arrowheads.",
            },
            {
                "name": "label",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional NUL-terminated legend label (or NULL).",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 4.0, 3.4, 150.0);
double xs[120], ys[120];
for (size_t i = 0; i < 120; ++i) {
    double t = (double)i * 0.1;
    double r = 1.0 + 0.5 * exp(-0.25 * t);
    xs[i] = r * cos(t);
    ys[i] = r * sin(t);
}

plotato_add_trajectory(fig, 0, xs, ys, 120, "#e87d4b", 1.8, 4, "Orbit");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
}
