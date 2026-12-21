//! RF and impedance spectroscopy Smith chart projection and scene primitives.
//!
//! All plotting primitives emit standard [`SeriesSpec`] and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so every Plotato backend (SVG, PDF, WGPU, CPU PNG,
//! Typst, and interactive HTML) renders identical Smith charts:
//! - [`z_to_gamma`] - bilinear (Mobius) transform `Gamma = (z - 1) / (z + 1)`
//!   mapping normalized impedance `z = r + jx` into the complex reflection plane.
//! - [`gamma_to_z`] - exact inverse transform `z = (1 + Gamma) / (1 - Gamma)`.
//! - [`y_to_gamma`] - normalized admittance transform `Gamma = (1 - y) / (1 + y)`.
//! - [`vswr_from_gamma`] - voltage standing wave ratio `(1 + |Gamma|) / (1 - |Gamma|)`.
//! - [`apply_smith_grid`] - outer unit circle `|Gamma| = 1`, real axis `x = 0`,
//!   constant-resistance circles, clipped constant-reactance arcs, optional dual
//!   admittance grid, optional concentric VSWR circles, crisp axis and rim labels,
//!   equal aspect ratio, and hidden Cartesian spines.
//! - [`apply_smith_impedance`] - normalizes complex impedance sweeps by `z0`,
//!   maps to `Gamma`, and plots NaN-safe curves with optional frequency markers
//!   and start/end highlights.

use super::{
    ScatterStyle, StrokeSpec, configure_hidden_cartesian_axes, fmt_compact_num, outward_align,
    positive_or, push_annotation, push_line, push_marked_line, push_scatter, sample_circle,
    sanitize_alpha, theme_color,
};
use crate::CoreError;
use crate::spec::{AxesSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// Default normalized resistance circles for a textbook Smith chart.
pub const DEFAULT_RESISTANCE_CIRCLES: &[f64] = &[0.2, 0.5, 1.0, 2.0, 5.0];

/// Default normalized reactance arcs for a textbook Smith chart.
pub const DEFAULT_REACTANCE_ARCS: &[f64] = &[-5.0, -2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0, 5.0];

/// Base z-order threshold separating Smith grid elements from plotted data traces.
const DATA_ZORDER_BASE: i32 = 12;

/// Small denominator guard for Mobius poles (`z = -1` and `Gamma = +1`).
const POLE_EPS: f64 = 1e-300;

// ===========================================================================
// Pure mathematical transforms
// ===========================================================================

/// Map normalized complex impedance `z = r_norm + j * x_norm` to complex reflection
/// coefficient `Gamma = (z - 1) / (z + 1)`.
///
/// Edge-case behavior:
/// - Returns `[f64::NAN, f64::NAN]` if either input is `NaN` or at the pole `z = -1 + j0`.
/// - Returns `[1.0, 0.0]` (open-circuit limit on the Riemann sphere) when either component
///   is infinite and neither is `NaN`.
/// - Scales large finite magnitudes (`max(|r|, |x|) > 1e100`) to avoid `f64` squaring overflow.
#[inline]
pub fn z_to_gamma(r_norm: f64, x_norm: f64) -> [f64; 2] {
    if r_norm.is_nan() || x_norm.is_nan() {
        return [f64::NAN, f64::NAN];
    }
    if r_norm.is_infinite() || x_norm.is_infinite() {
        return [1.0, 0.0];
    }

    let scale = r_norm.abs().max(x_norm.abs());
    let (rs, xs, one) = if scale > 1e100 {
        let inv = 1.0 / scale;
        (r_norm * inv, x_norm * inv, inv)
    } else {
        (r_norm, x_norm, 1.0)
    };
    let rp = rs + one;
    let denom = rp * rp + xs * xs;
    if denom <= POLE_EPS || !denom.is_finite() {
        return [f64::NAN, f64::NAN];
    }
    // Use (r - 1)(r + 1) rather than r^2 - 1 to preserve accuracy near the matched point r = 1.
    let gr = ((rs - one) * rp + xs * xs) / denom;
    let gi = (2.0 * xs * one) / denom;
    if gr.is_finite() && gi.is_finite() {
        [gr, gi]
    } else {
        [f64::NAN, f64::NAN]
    }
}

/// Inverse bilinear transform mapping complex reflection coefficient `Gamma = gr + j * gi`
/// back to normalized impedance `z = (1 + Gamma) / (1 - Gamma)`.
///
/// Returns `None` for non-finite inputs or at the open-circuit singularity `Gamma = (1, 0)`.
/// Scales large finite magnitudes (`max(|gr|, |gi|) > 1e100`) to avoid `f64` squaring overflow.
#[inline]
pub fn gamma_to_z(gr: f64, gi: f64) -> Option<[f64; 2]> {
    if !gr.is_finite() || !gi.is_finite() {
        return None;
    }

    let scale = gr.abs().max(gi.abs());
    let (grs, gis, one) = if scale > 1e100 {
        let inv = 1.0 / scale;
        (gr * inv, gi * inv, inv)
    } else {
        (gr, gi, 1.0)
    };
    let om = one - grs;
    let denom = om * om + gis * gis;
    if denom <= POLE_EPS || !denom.is_finite() {
        return None;
    }
    // Use (1 - gr)(1 + gr) rather than 1 - gr^2 to preserve accuracy near short circuit gr = -1.
    let r = (om * (one + grs) - gis * gis) / denom;
    let x = (2.0 * gis * one) / denom;
    (r.is_finite() && x.is_finite()).then_some([r, x])
}

/// Map normalized complex admittance `y = g_norm + j * b_norm` to complex reflection
/// coefficient `Gamma = (1 - y) / (1 + y) = -z_to_gamma(g_norm, b_norm)`.
#[inline]
pub fn y_to_gamma(g_norm: f64, b_norm: f64) -> [f64; 2] {
    let [gr, gi] = z_to_gamma(g_norm, b_norm);
    [-gr, -gi]
}

/// Compute voltage standing wave ratio `VSWR = (1 + |Gamma|) / (1 - |Gamma|)`.
///
/// Edge-case behavior:
/// - Returns `f64::NAN` for non-finite inputs.
/// - Returns `1.0` at the matched center `Gamma = (0, 0)`.
/// - Returns `f64::INFINITY` on or outside the unit circle (`|Gamma| >= 1`).
#[inline]
pub fn vswr_from_gamma(gr: f64, gi: f64) -> f64 {
    if !gr.is_finite() || !gi.is_finite() {
        return f64::NAN;
    }
    let mag = gr.hypot(gi);
    if mag.is_infinite() {
        return f64::INFINITY;
    }
    if !mag.is_finite() {
        return f64::NAN;
    }
    let denom = 1.0 - mag;
    if denom <= 1e-15 {
        f64::INFINITY
    } else {
        (1.0 + mag) / denom
    }
}

/// Reflection coefficient magnitude `|Gamma| = (vswr - 1) / (vswr + 1)` for a finite `vswr >= 1`.
#[inline]
pub fn gamma_radius_from_vswr(vswr: f64) -> Option<f64> {
    if !vswr.is_finite() || vswr < 1.0 {
        return None;
    }
    Some((vswr - 1.0) / (vswr + 1.0))
}

// ===========================================================================
// Configuration types
// ===========================================================================

/// Configuration for [`apply_smith_grid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmithConfig {
    /// Positive normalized constant-resistance circle values `r`
    /// (default `[0.2, 0.5, 1.0, 2.0, 5.0]`).
    pub resistance_circles: Vec<f64>,
    /// Signed nonzero normalized constant-reactance arc values `x`
    /// (default `[-5.0, -2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0, 5.0]`).
    pub reactance_arcs: Vec<f64>,
    /// Whether to overlay the dual admittance (constant-conductance and constant-susceptance)
    /// Smith grid rotated by 180 degrees (default `false`).
    pub admittance_grid: bool,
    /// Optional concentric VSWR circles to draw (each value must be finite and `> 1.0`,
    /// e.g. `vec![1.5, 2.0, 3.0]`; default empty).
    pub vswr_circles: Vec<f64>,
    /// Whether to emit crisp resistance labels along the horizontal axis and reactance labels
    /// around the outer unit-circle rim (default `true`).
    pub show_labels: bool,
    /// Whether to label each VSWR circle when `show_labels` is true (default `true`).
    pub show_vswr_labels: bool,
    /// Optional custom color for the outer unit circle border (defaults to theme edge color).
    pub border_color: Option<Color>,
    /// Line width in pt for the outer unit circle border (default `1.25`).
    pub border_linewidth: f64,
    /// Optional custom color for the primary impedance grid (defaults to theme-adapted neutral).
    pub grid_color: Option<Color>,
    /// Line width in pt for primary impedance circles and arcs (default `0.65`).
    pub grid_linewidth: f64,
    /// Opacity `[0.0, 1.0]` for primary impedance gridlines (default `0.65`).
    pub grid_alpha: f32,
    /// Optional custom color for the dual admittance grid (defaults to muted steel blue).
    pub admittance_color: Option<Color>,
    /// Line width in pt for dual admittance circles and arcs (default `0.55`).
    pub admittance_linewidth: f64,
    /// Line style for dual admittance gridlines (default [`LineStyle::Dashed`]).
    pub admittance_linestyle: LineStyle,
    /// Opacity `[0.0, 1.0]` for dual admittance gridlines (default `0.38`).
    pub admittance_alpha: f32,
    /// Optional custom color for concentric VSWR circles (defaults to warm copper/amber).
    pub vswr_color: Option<Color>,
    /// Line width in pt for concentric VSWR circles (default `0.85`).
    pub vswr_linewidth: f64,
    /// Line style for concentric VSWR circles (default [`LineStyle::Dashed`]).
    pub vswr_linestyle: LineStyle,
    /// Opacity `[0.0, 1.0]` for concentric VSWR circles (default `0.78`).
    pub vswr_alpha: f32,
    /// Optional custom color for resistance and reactance labels (defaults to theme text color).
    pub label_color: Option<Color>,
    /// Font size in pt for resistance, reactance, and VSWR labels (default `7.8`).
    pub label_fontsize: f64,
    /// Number of polyline samples per full circle (clamped to `>= 24`, default `160`).
    pub curve_samples: usize,
}

impl Default for SmithConfig {
    fn default() -> Self {
        Self {
            resistance_circles: DEFAULT_RESISTANCE_CIRCLES.to_vec(),
            reactance_arcs: DEFAULT_REACTANCE_ARCS.to_vec(),
            admittance_grid: false,
            vswr_circles: Vec::new(),
            show_labels: true,
            show_vswr_labels: true,
            border_color: None,
            border_linewidth: 1.25,
            grid_color: None,
            grid_linewidth: 0.65,
            grid_alpha: 0.65,
            admittance_color: None,
            admittance_linewidth: 0.55,
            admittance_linestyle: LineStyle::Dashed,
            admittance_alpha: 0.38,
            vswr_color: None,
            vswr_linewidth: 0.85,
            vswr_linestyle: LineStyle::Dashed,
            vswr_alpha: 0.78,
            label_color: None,
            label_fontsize: 7.8,
            curve_samples: 160,
        }
    }
}

/// Optional labeled frequency marker placed at a sample index along an impedance sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmithFreqMarker {
    /// Index into `(z_real, z_imag)`.
    pub index: usize,
    /// Text callout shown beside the marker (e.g. `"1.0 GHz"`, `"2.4 GHz"`, `"100 Hz"`).
    pub label: String,
}

impl SmithFreqMarker {
    /// Construct a labeled frequency marker at sample `index`.
    pub fn new(index: usize, label: impl Into<String>) -> Self {
        Self {
            index,
            label: label.into(),
        }
    }
}

/// Configuration for [`apply_smith_impedance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmithImpedanceConfig {
    /// Trace line color (defaults to next data-cycle color from `theme`).
    pub color: Option<Color>,
    /// Trace line width in pt (default `1.8`).
    pub linewidth: f64,
    /// Trace line style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Trace opacity `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label attached to the first continuous segment of the trace.
    pub label: Option<String>,
    /// Optional marker drawn at every finite sample along the trace (default [`MarkerShape::None`]).
    pub marker: MarkerShape,
    /// Per-sample curve marker diameter in pt (default `4.0`).
    pub markersize: f64,
    /// Optional labeled frequency markers placed at selected sample indices.
    pub freq_markers: Vec<SmithFreqMarker>,
    /// Marker area in pt^2 for frequency markers (default `36.0`).
    pub freq_marker_size: f64,
    /// Marker shape for frequency markers (default [`MarkerShape::Circle`]).
    pub freq_marker_shape: MarkerShape,
    /// Font size in pt for frequency marker callouts (default `7.8`).
    pub freq_label_fontsize: f64,
    /// Highlight the first finite sample with an open ring marker (default `true`).
    pub show_start_marker: bool,
    /// Highlight the last finite sample with a filled circle marker (default `true`).
    pub show_end_marker: bool,
    /// Marker area in pt^2 for start and end highlights (default `48.0`).
    pub endpoint_marker_size: f64,
    /// Optional text label placed beside the start marker (e.g. `"f_min"`).
    pub start_label: Option<String>,
    /// Optional text label placed beside the end marker (e.g. `"f_max"`).
    pub end_label: Option<String>,
    /// Optional base z-order for the trace (defaults to `12`, above grid lines).
    pub zorder: Option<i32>,
}

impl Default for SmithImpedanceConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.8,
            linestyle: LineStyle::Solid,
            alpha: 0.95,
            label: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            freq_markers: Vec::new(),
            freq_marker_size: 36.0,
            freq_marker_shape: MarkerShape::Circle,
            freq_label_fontsize: 7.8,
            show_start_marker: true,
            show_end_marker: true,
            endpoint_marker_size: 48.0,
            start_label: None,
            end_label: None,
            zorder: None,
        }
    }
}

// ===========================================================================
// Internal geometry and emission helpers
// ===========================================================================

/// Sample the exact interior arc of a constant-reactance circle `x != 0` clipped to `|Gamma| <= 1`.
///
/// Parametrizes `phi in [0, 2 * atan(|x|)]` starting from the open-circuit point `(1, 0)`
/// using the cancellation-free half-angle identities
/// `gx = 1 - sin(phi) / |x|`, `gy = sign(x) * 2 * sin^2(phi / 2) / |x|` so small `|x|`
/// never escapes the unit disk or suffers catastrophic cancellation.
/// When `negate` is true, returns the 180-degree rotated constant-susceptance arc for the
/// dual admittance Smith grid.
fn sample_reactance_arc(x: f64, n_full_circle: usize, negate: bool) -> (Vec<f64>, Vec<f64>) {
    let abs_x = x.abs();
    let x_sign = x.signum();
    let span = 2.0 * abs_x.atan();
    let steps = (((n_full_circle as f64) * (span / TAU)).ceil() as usize).clamp(24, n_full_circle);

    let sign = if negate { -1.0 } else { 1.0 };
    let mut xs = Vec::with_capacity(steps + 1);
    let mut ys = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let phi = (i as f64 / steps as f64) * span;
        let half_sin = (0.5 * phi).sin();
        let gx = 1.0 - phi.sin() / abs_x;
        let gy = x_sign * (2.0 * half_sin * half_sin) / abs_x;
        xs.push(sign * gx);
        ys.push(sign * gy);
    }
    (xs, ys)
}

fn emit_smith_mesh(
    ax: &mut AxesSpec,
    resistances: &[f64],
    reactances: &[f64],
    samples: usize,
    negate: bool,
    stroke: StrokeSpec,
) {
    let sign = if negate { -1.0 } else { 1.0 };
    for &r in resistances {
        if !r.is_finite() || r <= 0.0 {
            continue;
        }
        let (xs, ys) = sample_circle(sign * r / (r + 1.0), 0.0, 1.0 / (r + 1.0), samples);
        push_line(ax, xs, ys, None, stroke);
    }
    for &x in reactances {
        if !x.is_finite() || x.abs() <= 1e-12 {
            continue;
        }
        let (xs, ys) = sample_reactance_arc(x, samples, negate);
        push_line(ax, xs, ys, None, stroke);
    }
}

fn push_radial_callout(
    ax: &mut AxesSpec,
    text: &str,
    pos: [f64; 2],
    offset: f64,
    fallback_dir: (f64, f64),
    color: Color,
    font_size: f64,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let rad = pos[0].hypot(pos[1]);
    let (ux, uy) = if rad > 0.08 {
        (pos[0] / rad, pos[1] / rad)
    } else {
        fallback_dir
    };
    let (align, valign) = outward_align(ux, uy, 0.15);
    push_annotation(
        ax,
        trimmed.to_string(),
        [pos[0] + offset * ux, pos[1] + offset * uy],
        color,
        font_size,
        align,
        valign,
    );
}

/// Next cycle color counting logical plotted data traces rather than grid lines or
/// individual NaN-split segments, so toggling Smith grid overlays, NaN-splitting a trace,
/// emitting a single-point `Scatter`-only trace, or overriding `zorder` all advance the
/// palette consistently.
fn next_data_cycle_color(ax: &AxesSpec, theme: &Theme) -> Color {
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    let bg_col = theme.axes_facecolor;
    let mut trace_count = 0usize;
    let mut cur_color: Option<Color> = None;
    let mut cur_max_zorder = i32::MIN;
    let mut cur_has_label = false;

    for series in &ax.series {
        let (col, zorder, has_label) = match series {
            // Grid lines from `apply_smith_grid` always have `markersize == 0.0`, no label,
            // and `zorder <= 5`.
            SeriesSpec::Line {
                label: None,
                markersize,
                zorder,
                ..
            } if *markersize == 0.0 && *zorder <= 5 => continue,
            SeriesSpec::Line {
                color,
                zorder,
                label,
                ..
            } => (*color, *zorder, label.is_some()),
            SeriesSpec::Scatter {
                color,
                edgecolor,
                zorder,
                label,
                ..
            } => {
                // Open-ring start markers use `color = bg_col` and `edgecolor = Some(trace_col)`.
                let resolved = if *color == bg_col {
                    edgecolor.unwrap_or(*color)
                } else {
                    *color
                };
                (resolved, *zorder, label.is_some())
            }
            _ => continue,
        };

        let starts_new_trace =
            cur_color != Some(col) || zorder < cur_max_zorder || (has_label && cur_has_label);
        if starts_new_trace {
            trace_count += 1;
            cur_color = Some(col);
            cur_max_zorder = zorder;
            cur_has_label = has_label;
        } else {
            cur_max_zorder = cur_max_zorder.max(zorder);
            cur_has_label |= has_label;
        }
    }

    cycle.color_at(trace_count)
}

// ===========================================================================
// Public scene-graph primitives
// ===========================================================================

/// Configure `ax` as an equal-aspect Smith chart with hidden Cartesian spines and
/// emit the unit circle `|Gamma| = 1`, real axis `x = 0`, constant-resistance circles,
/// clipped constant-reactance arcs, optional dual admittance grid, optional VSWR circles,
/// and crisp resistance/reactance labels into [`AxesSpec`].
pub fn apply_smith_grid(ax: &mut AxesSpec, cfg: &SmithConfig, theme: &Theme) {
    let dark = is_dark_theme(theme);
    let samples = cfg.curve_samples.max(24);

    let border_col = theme_color(
        cfg.border_color,
        dark,
        (0xd0, 0xd7, 0xde),
        theme.axes_edgecolor,
    );
    let grid_col = theme_color(
        cfg.grid_color,
        dark,
        (0x64, 0x74, 0x8b),
        Color::from_srgb_u8(0x94, 0xa3, 0xb8),
    );
    let adm_col = theme_color(
        cfg.admittance_color,
        dark,
        (0x60, 0xa5, 0xfa),
        Color::from_srgb_u8(0x3b, 0x82, 0xf6),
    );
    let vswr_col = theme_color(
        cfg.vswr_color,
        dark,
        (0xf5, 0x9e, 0x0b),
        Color::from_srgb_u8(0xd9, 0x5f, 0x2b),
    );
    let label_col = theme_color(cfg.label_color, dark, (0xe6, 0xed, 0xf3), theme.label_color);

    let border_lw = positive_or(cfg.border_linewidth, 1.25);
    let grid_lw = positive_or(cfg.grid_linewidth, 0.65);
    let adm_lw = positive_or(cfg.admittance_linewidth, 0.55);
    let vswr_lw = positive_or(cfg.vswr_linewidth, 0.85);
    let label_fs = positive_or(cfg.label_fontsize, 7.8);

    // Configure equal-aspect circular bounds and hide standard Cartesian spines/ticks.
    let lim = if cfg.show_labels { 1.24 } else { 1.08 };
    configure_hidden_cartesian_axes(ax, (-lim, lim), (-lim, lim));

    // 1. Optional dual admittance grid (zorder = 1): exact 180-degree rotation of Z grid.
    if cfg.admittance_grid {
        let adm_stroke = StrokeSpec::new(
            adm_col,
            adm_lw,
            cfg.admittance_linestyle,
            sanitize_alpha(cfg.admittance_alpha, 0.38),
            1,
        );
        emit_smith_mesh(
            ax,
            &cfg.resistance_circles,
            &cfg.reactance_arcs,
            samples,
            true,
            adm_stroke,
        );
    }

    // 2. Primary impedance grid (zorder = 2): horizontal real axis (x = 0),
    //    constant-resistance circles, and clipped constant-reactance arcs.
    let grid_stroke = StrokeSpec::solid(grid_col, grid_lw, sanitize_alpha(cfg.grid_alpha, 0.65), 2);
    push_line(ax, vec![-1.0, 1.0], vec![0.0, 0.0], None, grid_stroke);
    emit_smith_mesh(
        ax,
        &cfg.resistance_circles,
        &cfg.reactance_arcs,
        samples,
        false,
        grid_stroke,
    );

    // 3. Optional concentric VSWR circles (zorder = 3).
    let vswr_stroke = StrokeSpec::new(
        vswr_col,
        vswr_lw,
        cfg.vswr_linestyle,
        sanitize_alpha(cfg.vswr_alpha, 0.78),
        3,
    );
    for &s in &cfg.vswr_circles {
        if !s.is_finite() || s <= 1.0 {
            continue;
        }
        if let Some(rho) = gamma_radius_from_vswr(s)
            && rho > 1e-9
            && rho < 1.0
        {
            let (xs, ys) = sample_circle(0.0, 0.0, rho, samples);
            push_line(ax, xs, ys, None, vswr_stroke);
            if cfg.show_labels && cfg.show_vswr_labels {
                push_annotation(
                    ax,
                    format!("VSWR {}", fmt_compact_num(s, 4)),
                    [0.0, -rho - 0.018],
                    vswr_col,
                    (label_fs * 0.9).max(6.0),
                    TextAlign::Center,
                    TextVAlign::Top,
                );
            }
        }
    }

    // 4. Outer unit circle |Gamma| = 1 (zorder = 5).
    let (rim_x, rim_y) = sample_circle(0.0, 0.0, 1.0, samples);
    push_line(
        ax,
        rim_x,
        rim_y,
        None,
        StrokeSpec::solid(border_col, border_lw, 0.95, 5),
    );

    // 5. Crisp resistance labels along the horizontal axis and reactance labels along the rim.
    if cfg.show_labels {
        push_annotation(
            ax,
            "0".to_string(),
            [-1.06, 0.0],
            label_col,
            label_fs,
            TextAlign::Right,
            TextVAlign::Center,
        );
        push_annotation(
            ax,
            "∞".to_string(),
            [1.06, 0.0],
            label_col,
            label_fs,
            TextAlign::Left,
            TextVAlign::Center,
        );

        // Resistance labels positioned cleanly above the real axis and slightly left of each
        // circle's vertical tangent crossing at Gamma = ((r - 1) / (r + 1), 0).
        for &r in &cfg.resistance_circles {
            if !r.is_finite() || r <= 0.0 {
                continue;
            }
            let [gr, _] = z_to_gamma(r, 0.0);
            if gr.is_finite() {
                push_annotation(
                    ax,
                    fmt_compact_num(r, 4),
                    [gr - 0.018, 0.022],
                    label_col,
                    label_fs,
                    TextAlign::Right,
                    TextVAlign::Bottom,
                );
            }
        }

        // Reactance labels radiating cleanly outside the unit circle rim at Gamma(0, x).
        let rim_label_r = 1.065;
        for &x in &cfg.reactance_arcs {
            if !x.is_finite() || x.abs() <= 1e-12 {
                continue;
            }
            let [u, v] = z_to_gamma(0.0, x);
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            let (align, valign) = outward_align(u, v, 0.15);
            let sign_prefix = if x > 0.0 { "+j" } else { "-j" };
            push_annotation(
                ax,
                format!("{sign_prefix}{}", fmt_compact_num(x.abs(), 4)),
                [u * rim_label_r, v * rim_label_r],
                label_col,
                label_fs,
                align,
                valign,
            );
        }
    }
}

/// Normalize complex impedance samples `(z_real, z_imag)` by characteristic impedance `z0`,
/// map them to reflection coefficients `Gamma = (z/z0 - 1) / (z/z0 + 1)`, and emit the
/// Smith chart curve plus optional frequency markers and start/end highlights into `ax`.
///
/// Returns the mapped `[Gamma_r, Gamma_i]` vector aligned 1-to-1 with the input slices
/// (`[NaN, NaN]` at invalid or pole samples).
pub fn apply_smith_impedance(
    ax: &mut AxesSpec,
    z_real: &[f64],
    z_imag: &[f64],
    z0: f64,
    cfg: &SmithImpedanceConfig,
    theme: &Theme,
) -> Result<Vec<[f64; 2]>, CoreError> {
    if z_real.len() != z_imag.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "smith impedance length mismatch: z_real={}, z_imag={}",
            z_real.len(),
            z_imag.len()
        )));
    }
    if !z0.is_finite() || z0 <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "characteristic impedance z0 must be finite and > 0, got {z0}"
        )));
    }
    if !cfg.linewidth.is_finite() || cfg.linewidth <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "smith impedance linewidth must be finite and > 0, got {}",
            cfg.linewidth
        )));
    }
    if z_real.is_empty() {
        return Ok(Vec::new());
    }

    let trace_col = cfg
        .color
        .unwrap_or_else(|| next_data_cycle_color(ax, theme));
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let base_z = cfg.zorder.unwrap_or(DATA_ZORDER_BASE);
    let bg_col = theme.axes_facecolor;
    let text_col = theme_color(
        None,
        is_dark_theme(theme),
        (0xe6, 0xed, 0xf3),
        theme.label_color,
    );

    // Map all impedance samples into the reflection-coefficient plane.
    let gammas: Vec<[f64; 2]> = z_real
        .iter()
        .zip(z_imag.iter())
        .map(|(&zr, &zi)| z_to_gamma(zr / z0, zi / z0))
        .collect();

    // Partition into NaN-free continuous runs so invalid points create clean breaks.
    let mut runs: Vec<(Vec<f64>, Vec<f64>, usize)> = Vec::new();
    let mut cur_x: Vec<f64> = Vec::new();
    let mut cur_y: Vec<f64> = Vec::new();
    let mut cur_start: usize = 0;
    let mut first_finite: Option<usize> = None;
    let mut last_finite: Option<usize> = None;

    for (idx, &[gr, gi]) in gammas.iter().enumerate() {
        if gr.is_finite() && gi.is_finite() {
            if cur_x.is_empty() {
                cur_start = idx;
            }
            first_finite.get_or_insert(idx);
            last_finite = Some(idx);
            cur_x.push(gr);
            cur_y.push(gi);
        } else if !cur_x.is_empty() {
            runs.push((
                std::mem::take(&mut cur_x),
                std::mem::take(&mut cur_y),
                cur_start,
            ));
        }
    }
    if !cur_x.is_empty() {
        runs.push((cur_x, cur_y, cur_start));
    }

    let mut emitted_label = false;
    let mut take_label = || {
        (!emitted_label)
            .then(|| {
                emitted_label = true;
                cfg.label.clone()
            })
            .flatten()
    };
    let markersize = positive_or(cfg.markersize, 4.0);
    let ep_size = positive_or(cfg.endpoint_marker_size, 48.0);
    let trace_stroke = StrokeSpec::new(trace_col, cfg.linewidth, cfg.linestyle, alpha, base_z);

    for (rx, ry, start_idx) in runs {
        if rx.len() >= 2 {
            push_marked_line(
                ax,
                rx,
                ry,
                take_label(),
                trace_stroke,
                cfg.marker,
                markersize,
            );
        } else if rx.len() == 1 {
            let covered_by_start = cfg.show_start_marker && first_finite == Some(start_idx);
            let covered_by_end = cfg.show_end_marker && last_finite == Some(start_idx);
            if !covered_by_start && !covered_by_end {
                push_scatter(
                    ax,
                    rx,
                    ry,
                    vec![ep_size],
                    take_label(),
                    ScatterStyle {
                        color: trace_col,
                        marker: if cfg.marker == MarkerShape::None {
                            MarkerShape::Circle
                        } else {
                            cfg.marker
                        },
                        edgecolor: Some(bg_col),
                        edgewidth: 1.0,
                        alpha,
                        zorder: base_z,
                    },
                );
            }
        }
    }

    // Optional frequency markers with radial callout labels.
    let fm_fs = positive_or(cfg.freq_label_fontsize, 7.8);
    if !cfg.freq_markers.is_empty() {
        let fm_size = positive_or(cfg.freq_marker_size, 36.0);
        let mut fm_x = Vec::new();
        let mut fm_y = Vec::new();

        for fm in &cfg.freq_markers {
            let Some(&pos @ [gr, gi]) = gammas.get(fm.index) else {
                continue;
            };
            if !gr.is_finite() || !gi.is_finite() {
                continue;
            }
            fm_x.push(gr);
            fm_y.push(gi);
            push_radial_callout(
                ax,
                &fm.label,
                pos,
                0.055,
                (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
                text_col,
                fm_fs,
            );
        }

        if !fm_x.is_empty() {
            push_scatter(
                ax,
                fm_x,
                fm_y,
                vec![fm_size],
                None,
                ScatterStyle {
                    color: trace_col,
                    marker: if cfg.freq_marker_shape == MarkerShape::None {
                        MarkerShape::Circle
                    } else {
                        cfg.freq_marker_shape
                    },
                    edgecolor: Some(bg_col),
                    edgewidth: 1.1,
                    alpha: 1.0,
                    zorder: base_z + 2,
                },
            );
        }
    }

    // Optional start (open ring) and end (filled circle) highlights.
    let endpoints = [
        (
            cfg.show_start_marker.then_some(first_finite).flatten(),
            bg_col,
            trace_col,
            1.6,
            base_z + 3,
            cfg.start_label.as_deref(),
            (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        ),
        (
            cfg.show_end_marker
                .then_some(last_finite)
                .flatten()
                .filter(|&idx| !cfg.show_start_marker || first_finite != Some(idx)),
            trace_col,
            bg_col,
            1.1,
            base_z + 4,
            cfg.end_label.as_deref(),
            (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        ),
    ];
    for (maybe_idx, fill, edge, ew, zorder, lbl, fallback_dir) in endpoints {
        let Some(idx) = maybe_idx else {
            continue;
        };
        let pos = gammas[idx];
        push_scatter(
            ax,
            vec![pos[0]],
            vec![pos[1]],
            vec![ep_size],
            take_label(),
            ScatterStyle {
                color: fill,
                marker: MarkerShape::Circle,
                edgecolor: Some(edge),
                edgewidth: ew,
                alpha: 1.0,
                zorder,
            },
        );
        if let Some(text) = lbl {
            push_radial_callout(ax, text, pos, 0.06, fallback_dir, text_col, fm_fs);
        }
    }

    Ok(gammas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sci_proj::test_axes as make_axes;
    use plotato_style::SpineVisibility;

    #[test]
    fn passive_impedance_maps_inside_unit_disk() {
        let r_vals = [
            0.0,
            1e-6,
            0.1,
            0.2,
            0.5,
            1.0,
            2.0,
            5.0,
            50.0,
            1e6,
            1e200,
            f64::INFINITY,
        ];
        let x_vals = [
            f64::NEG_INFINITY,
            -1e200,
            -1e6,
            -50.0,
            -5.0,
            -1.0,
            -0.2,
            0.0,
            0.2,
            1.0,
            5.0,
            50.0,
            1e6,
            1e200,
            f64::INFINITY,
        ];

        for &r in &r_vals {
            for &x in &x_vals {
                let [gr, gi] = z_to_gamma(r, x);
                assert!(
                    gr.is_finite() && gi.is_finite(),
                    "expected finite Gamma for z = {r} + j{x}, got [{gr}, {gi}]"
                );
                let mag = gr.hypot(gi);
                assert!(
                    mag <= 1.0 + 1e-12,
                    "passive z = {r} + j{x} must satisfy |Gamma| <= 1, got {mag}"
                );
                if r == 0.0 && x.is_finite() {
                    assert!(
                        (mag - 1.0).abs() < 1e-12,
                        "purely reactive z = j{x} must lie on unit circle, got |Gamma| = {mag}"
                    );
                }
            }
        }

        // Key Smith chart landmarks.
        assert_eq!(z_to_gamma(1.0, 0.0), [0.0, 0.0]);
        assert_eq!(z_to_gamma(0.0, 0.0), [-1.0, 0.0]);
        assert_eq!(z_to_gamma(f64::INFINITY, 0.0), [1.0, 0.0]);
        let [gr_p1, gi_p1] = z_to_gamma(0.0, 1.0);
        assert!(gr_p1.abs() < 1e-15 && (gi_p1 - 1.0).abs() < 1e-15);
        let [gr_m1, gi_m1] = z_to_gamma(0.0, -1.0);
        assert!(gr_m1.abs() < 1e-15 && (gi_m1 + 1.0).abs() < 1e-15);
    }

    #[test]
    fn roundtrip_z_gamma_z_and_singularities() {
        let samples = [
            (0.0, 0.0),
            (0.0, 1.0),
            (0.0, -2.5),
            (0.2, 0.5),
            (0.5, -0.5),
            (1.0, 0.0),
            (1.0, 1.0),
            (2.0, -1.0),
            (5.0, 3.0),
            (10.0, -8.0),
            (-0.5, 0.5),
        ];

        for &(r, x) in &samples {
            let [gr, gi] = z_to_gamma(r, x);
            let [r2, x2] = gamma_to_z(gr, gi)
                .unwrap_or_else(|| panic!("expected finite inverse for z = ({r}, {x})"));
            assert!(
                (r2 - r).abs() < 1e-10 && (x2 - x).abs() < 1e-10,
                "roundtrip mismatch for ({r}, {x}) -> ({gr}, {gi}) -> ({r2}, {x2})"
            );
        }

        // Admittance duality: y = 1 / z maps to the exact same Gamma.
        for &(r, x) in &[(0.5, 0.5), (1.0, 2.0), (2.0, -1.5), (0.2, -0.8)] {
            let denom = r * r + x * x;
            let g = r / denom;
            let b = -x / denom;
            let gz = z_to_gamma(r, x);
            let gy = y_to_gamma(g, b);
            assert!((gz[0] - gy[0]).abs() < 1e-12 && (gz[1] - gy[1]).abs() < 1e-12);
        }

        // Poles and non-finite inputs fail safely without panic.
        assert_eq!(gamma_to_z(1.0, 0.0), None);
        assert_eq!(gamma_to_z(f64::NAN, 0.0), None);
        assert_eq!(gamma_to_z(0.0, f64::INFINITY), None);
        let pole = z_to_gamma(-1.0, 0.0);
        assert!(pole[0].is_nan() && pole[1].is_nan());
        let nan_in = z_to_gamma(f64::NAN, 1.0);
        assert!(nan_in[0].is_nan() && nan_in[1].is_nan());
    }

    #[test]
    fn vswr_values_and_edge_cases() {
        assert!((vswr_from_gamma(0.0, 0.0) - 1.0).abs() < 1e-15);
        assert!((vswr_from_gamma(1.0 / 3.0, 0.0) - 2.0).abs() < 1e-12);
        assert!((vswr_from_gamma(0.0, 0.5) - 3.0).abs() < 1e-12);
        assert!(vswr_from_gamma(1.0, 0.0).is_infinite());
        assert!(vswr_from_gamma(-1.0, 0.0).is_infinite());
        assert!(vswr_from_gamma(0.0, 1.0).is_infinite());
        assert!(vswr_from_gamma(f64::NAN, 0.0).is_nan());
        assert_eq!(gamma_radius_from_vswr(2.0), Some(1.0 / 3.0));
        assert_eq!(gamma_radius_from_vswr(0.5), None);
        assert_eq!(gamma_radius_from_vswr(f64::NAN), None);
    }

    #[test]
    fn apply_smith_grid_emits_unit_circle_arcs_labels_and_hides_spines() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();
        let cfg = SmithConfig::default();

        apply_smith_grid(&mut ax, &cfg, &theme);

        assert_eq!(ax.config.aspect, Some(1.0));
        assert_eq!(ax.config.xlim, Some((-1.24, 1.24)));
        assert_eq!(ax.config.ylim, Some((-1.24, 1.24)));
        assert_eq!(ax.config.grid_x, Some(false));
        assert_eq!(ax.config.grid_y, Some(false));
        assert_eq!(
            ax.config.spines,
            Some(SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            })
        );

        // 1 real axis + 5 resistance circles + 10 reactance arcs + 1 outer unit circle = 17.
        assert_eq!(ax.series.len(), 17);

        // Every grid vertex must lie within the closed unit disk |Gamma| <= 1.
        for series in &ax.series {
            if let SeriesSpec::Line { x, y, .. } = series {
                assert_eq!(x.len(), y.len());
                for (&gx, &gy) in x.iter().zip(y.iter()) {
                    assert!(
                        gx.hypot(gy) <= 1.0 + 1e-9,
                        "grid vertex ({gx}, {gy}) escaped unit disk"
                    );
                }
            }
        }

        // Labels: 2 rim endpoints (0, ∞) + 5 resistance + 10 reactance = 17 annotations.
        assert_eq!(ax.annotations.len(), 17);
        for expected in [
            "0", "∞", "0.2", "0.5", "1", "2", "5", "+j0.2", "-j0.2", "+j1", "-j1", "+j5", "-j5",
        ] {
            assert!(
                ax.annotations.iter().any(|a| a.text == expected),
                "missing expected Smith label {expected:?}"
            );
        }
    }

    #[test]
    fn apply_smith_grid_supports_dual_admittance_and_vswr_circles() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();
        let cfg = SmithConfig {
            admittance_grid: true,
            vswr_circles: vec![1.5, 2.0, 3.0, 0.8, 1.0, f64::NAN, f64::INFINITY],
            ..SmithConfig::default()
        };

        apply_smith_grid(&mut ax, &cfg, &theme);

        // 17 primary + 15 admittance (5 conductance + 10 susceptance) + 3 valid VSWR = 35.
        assert_eq!(ax.series.len(), 35);
        for expected in ["VSWR 1.5", "VSWR 2", "VSWR 3"] {
            assert!(
                ax.annotations.iter().any(|a| a.text == expected),
                "missing expected VSWR label {expected:?}"
            );
        }
        for series in &ax.series {
            if let SeriesSpec::Line { x, y, .. } = series {
                for (&gx, &gy) in x.iter().zip(y.iter()) {
                    assert!(gx.hypot(gy) <= 1.0 + 1e-9);
                }
            }
        }
    }

    #[test]
    fn apply_smith_impedance_maps_sweep_markers_and_handles_edge_cases() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();
        apply_smith_grid(&mut ax, &SmithConfig::default(), &theme);
        let grid_series = ax.series.len();

        let z_real = [25.0, 40.0, 50.0, 75.0, 120.0];
        let z_imag = [-60.0, -20.0, 0.0, 35.0, 90.0];
        let cfg = SmithImpedanceConfig {
            label: Some("S11".to_string()),
            freq_markers: vec![
                SmithFreqMarker::new(2, "2.4 GHz"),
                SmithFreqMarker::new(99, "out-of-bounds"),
            ],
            start_label: Some("1 GHz".to_string()),
            end_label: Some("5 GHz".to_string()),
            ..SmithImpedanceConfig::default()
        };

        let gammas = apply_smith_impedance(&mut ax, &z_real, &z_imag, 50.0, &cfg, &theme)
            .expect("valid impedance sweep");
        assert_eq!(gammas.len(), 5);
        assert!(gammas[2][0].abs() < 1e-15 && gammas[2][1].abs() < 1e-15);
        for &[gr, gi] in &gammas {
            assert!(gr.hypot(gi) <= 1.0 + 1e-12);
        }

        // Added: 1 curve Line + 1 freq_marker Scatter + 1 start Scatter + 1 end Scatter = 4.
        assert_eq!(ax.series.len(), grid_series + 4);
        assert!(ax.annotations.iter().any(|a| a.text == "2.4 GHz"));
        assert!(ax.annotations.iter().any(|a| a.text == "1 GHz"));
        assert!(ax.annotations.iter().any(|a| a.text == "5 GHz"));
        assert!(!ax.annotations.iter().any(|a| a.text == "out-of-bounds"));

        // NaN splitting creates two segments with deduplicated legend label.
        let mut ax_nan = make_axes();
        let nan_cfg = SmithImpedanceConfig {
            label: Some("Gap trace".to_string()),
            show_start_marker: false,
            show_end_marker: false,
            ..SmithImpedanceConfig::default()
        };
        let g_nan = apply_smith_impedance(
            &mut ax_nan,
            &[50.0, 75.0, f64::NAN, 25.0, 30.0],
            &[0.0, 25.0, 10.0, -25.0, -10.0],
            50.0,
            &nan_cfg,
            &theme,
        )
        .expect("NaN-safe sweep");
        assert!(g_nan[2][0].is_nan() && g_nan[2][1].is_nan());
        assert_eq!(ax_nan.series.len(), 2);
        let labeled_count = ax_nan
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { label: Some(_), .. }))
            .count();
        assert_eq!(labeled_count, 1);

        // Graceful error handling on invalid inputs.
        assert!(
            apply_smith_impedance(&mut ax_nan, &[50.0], &[0.0, 1.0], 50.0, &nan_cfg, &theme)
                .is_err()
        );
        assert!(
            apply_smith_impedance(&mut ax_nan, &[50.0], &[0.0], 0.0, &nan_cfg, &theme).is_err()
        );
        assert!(
            apply_smith_impedance(&mut ax_nan, &[50.0], &[0.0], f64::NAN, &nan_cfg, &theme)
                .is_err()
        );
        assert!(
            apply_smith_impedance(&mut ax_nan, &[], &[], 50.0, &nan_cfg, &theme)
                .expect("empty slice ok")
                .is_empty()
        );
    }

    #[test]
    fn single_point_and_isolated_interior_runs_preserve_labels_and_points() {
        let theme = Theme::ultraplot();

        // 1. Single-point trace with default start/end markers keeps its legend label.
        let mut ax_single = make_axes();
        let cfg_single = SmithImpedanceConfig {
            label: Some("Single".to_string()),
            ..SmithImpedanceConfig::default()
        };
        apply_smith_impedance(&mut ax_single, &[75.0], &[25.0], 50.0, &cfg_single, &theme)
            .expect("single point ok");
        let single_labeled = ax_single
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Scatter { label: Some(l), .. } if l == "Single"))
            .count();
        assert_eq!(single_labeled, 1);

        // 2. Trace starting with [valid, NaN, valid, valid] preserves its legend label on the line.
        let mut ax_lead = make_axes();
        let cfg_lead = SmithImpedanceConfig {
            label: Some("Lead".to_string()),
            ..SmithImpedanceConfig::default()
        };
        apply_smith_impedance(
            &mut ax_lead,
            &[50.0, f64::NAN, 75.0, 100.0],
            &[0.0, 0.0, 25.0, 50.0],
            50.0,
            &cfg_lead,
            &theme,
        )
        .expect("leading single ok");
        let lead_labeled = ax_lead
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line { label: Some(l), .. }
                        | SeriesSpec::Scatter { label: Some(l), .. }
                        if l == "Lead"
                )
            })
            .count();
        assert_eq!(lead_labeled, 1);

        // 3. Isolated interior single-point run [v0, v1, NaN, v2, NaN, v3, v4] is emitted as Scatter.
        let mut ax_mid = make_axes();
        let cfg_mid = SmithImpedanceConfig {
            label: Some("Mid".to_string()),
            show_start_marker: true,
            show_end_marker: true,
            ..SmithImpedanceConfig::default()
        };
        apply_smith_impedance(
            &mut ax_mid,
            &[25.0, 40.0, f64::NAN, 50.0, f64::NAN, 80.0, 120.0],
            &[-20.0, -10.0, 0.0, 0.0, 0.0, 20.0, 40.0],
            50.0,
            &cfg_mid,
            &theme,
        )
        .expect("interior single ok");
        // Expect: 2 Line runs + 1 interior Scatter (at (0, 0)) + 1 start Scatter + 1 end Scatter = 5.
        assert_eq!(ax_mid.series.len(), 5);
        assert!(ax_mid.series.iter().any(|s| {
            matches!(
                s,
                SeriesSpec::Scatter { x, y, .. }
                    if x.len() == 1 && x[0].abs() < 1e-12 && y[0].abs() < 1e-12
            )
        }));
    }

    #[test]
    fn sample_reactance_arc_small_x_stays_in_unit_disk_and_smooth() {
        for &x in &[1.1e-12_f64, -1.1e-12, 1e-10, -1e-9, 1e-8, 1e-5] {
            let (xs, ys) = sample_reactance_arc(x, 160, false);
            assert!(xs.len() >= 25);
            // Starts at exact open-circuit point (1, 0).
            assert!((xs[0] - 1.0).abs() < 1e-15 && ys[0].abs() < 1e-15);
            // Ends at exact rim point z_to_gamma(0, x).
            let [gx_end, gy_end] = z_to_gamma(0.0, x);
            assert!((xs[xs.len() - 1] - gx_end).abs() < 1e-12);
            assert!((ys[ys.len() - 1] - gy_end).abs() < 1e-12);

            let mut prev_abs_y = -1.0_f64;
            for (&gx, &gy) in xs.iter().zip(ys.iter()) {
                assert!(
                    gx.hypot(gy) <= 1.0 + 1e-15,
                    "small reactance x={x} escaped unit disk at ({gx}, {gy})"
                );
                if gy != 0.0 {
                    assert_eq!(gy.signum(), x.signum());
                }
                assert!(
                    gy.abs() >= prev_abs_y - 1e-30,
                    "staircase jitter detected in gy for x={x}"
                );
                prev_abs_y = gy.abs();
            }
        }
    }

    #[test]
    fn gamma_to_z_scaling_near_pole_and_vswr_overflow() {
        // Large finite |Gamma| returns finite Mobius limit [-1, 0] instead of None.
        let z_big = gamma_to_z(1e200, 0.0).expect("large |Gamma| should scale");
        assert!((z_big[0] + 1.0).abs() < 1e-12 && z_big[1].abs() < 1e-12);
        let z_huge = gamma_to_z(1e308, 1e308).expect("huge |Gamma| should scale");
        assert!((z_huge[0] + 1.0).abs() < 1e-12 && z_huge[1].is_finite());

        // High impedance near open-circuit pole (1 - gr ~ 6.66e-16) still round-trips.
        let [gr, gi] = z_to_gamma(3e15, 0.0);
        let z_hi = gamma_to_z(gr, gi).expect("high impedance z=3e15 must invert");
        assert!(z_hi[0] > 1e15 && z_hi[1].abs() < 1e-12);

        // Overflowing hypot for finite active reflection returns +inf (not NaN).
        assert!(vswr_from_gamma(1e308, 1e308).is_infinite());
        assert!(vswr_from_gamma(1e308, 1e308).is_sign_positive());
    }

    #[test]
    fn nan_alpha_sanitized_and_cycle_colors_track_logical_traces() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();
        let grid_cfg = SmithConfig {
            admittance_grid: true,
            vswr_circles: vec![2.0],
            grid_alpha: f32::NAN,
            admittance_alpha: f32::NAN,
            vswr_alpha: f32::NAN,
            ..SmithConfig::default()
        };
        apply_smith_grid(&mut ax, &grid_cfg, &theme);

        // Trace 0: NaN-split 2-segment trace with NaN alpha and low custom zorder (< 12).
        let cfg0 = SmithImpedanceConfig {
            alpha: f32::NAN,
            zorder: Some(8),
            ..SmithImpedanceConfig::default()
        };
        apply_smith_impedance(
            &mut ax,
            &[25.0, 50.0, f64::NAN, 75.0, 100.0],
            &[-20.0, 0.0, 0.0, 20.0, 40.0],
            50.0,
            &cfg0,
            &theme,
        )
        .unwrap();

        // Trace 1: single-point Scatter-only trace.
        apply_smith_impedance(
            &mut ax,
            &[60.0],
            &[15.0],
            50.0,
            &SmithImpedanceConfig::default(),
            &theme,
        )
        .unwrap();

        // Trace 2: standard trace.
        apply_smith_impedance(
            &mut ax,
            &[40.0, 80.0],
            &[10.0, -10.0],
            50.0,
            &SmithImpedanceConfig::default(),
            &theme,
        )
        .unwrap();

        // No NaN alpha anywhere.
        for s in &ax.series {
            match s {
                SeriesSpec::Line { alpha, .. } | SeriesSpec::Scatter { alpha, .. } => {
                    assert!(alpha.is_finite(), "NaN alpha leaked into series");
                }
                _ => {}
            }
        }
        assert!(ax.validate().is_ok());

        // Verify trace 0, trace 1, trace 2 received cycle colors 0, 1, 2 respectively.
        let c0 = theme.cycle.color_at(0);
        let c1 = theme.cycle.color_at(1);
        let c2 = theme.cycle.color_at(2);
        let data_series: Vec<&SeriesSpec> = ax
            .series
            .iter()
            .filter(|s| {
                !matches!(
                    s,
                    SeriesSpec::Line {
                        label: None,
                        markersize,
                        zorder,
                        ..
                    } if *markersize == 0.0 && *zorder <= 5
                )
            })
            .collect();
        // Trace 0 first line -> c0
        assert!(matches!(data_series[0], SeriesSpec::Line { color, .. } if *color == c0));
        // Trace 1 single-point start marker -> edgecolor == Some(c1)
        let trace1_found = data_series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Scatter { edgecolor: Some(ec), .. } if *ec == c1));
        assert!(trace1_found, "single-point trace should get cycle color 1");
        // Trace 2 line -> c2
        let trace2_found = data_series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Line { color, .. } if *color == c2));
        assert!(trace2_found, "third trace should get cycle color 2");
    }
}
