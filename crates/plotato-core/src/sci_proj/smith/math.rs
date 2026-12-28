use plotato_style::{Color, LineStyle, MarkerShape};
use serde::{Deserialize, Serialize};

/// Default normalized resistance circles for a textbook Smith chart.
pub const DEFAULT_RESISTANCE_CIRCLES: &[f64] = &[0.2, 0.5, 1.0, 2.0, 5.0];

/// Default normalized reactance arcs for a textbook Smith chart.
pub const DEFAULT_REACTANCE_ARCS: &[f64] = &[-5.0, -2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0, 5.0];

/// Base z-order threshold separating Smith grid elements from plotted data traces.
pub(super) const DATA_ZORDER_BASE: i32 = 12;

/// Small denominator guard for Mobius poles (`z = -1` and `Gamma = +1`).
pub(super) const POLE_EPS: f64 = 1e-300;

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
