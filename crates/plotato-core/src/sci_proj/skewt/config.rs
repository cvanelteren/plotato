use crate::sci_proj::positive_or;
use plotato_style::Color;
use serde::{Deserialize, Serialize};

use super::P0_HPA;
use super::thermo::MAX_SKEW_DEG;

/// Configuration for [`apply_skewt_grid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkewTConfig {
    /// Bottom (surface) pressure limit in hPa (default `1050.0`).
    pub p_bottom: f64,
    /// Top pressure limit in hPa (default `100.0`).
    pub p_top: f64,
    /// Reference pressure in hPa where `skew_x(T, p_ref) == T` (default `1000.0`).
    pub p_ref: f64,
    /// Isotherm skew angle in degrees clockwise from vertical (default `45.0`).
    pub skew_deg: f64,
    /// Skewed horizontal x-axis limits `(tmin, tmax)` in °C at `p_ref` (default `(-40.0, 50.0)`).
    pub tlim: (f64, f64),
    /// Standard mandatory pressure ticks in hPa.
    pub pressure_levels: Vec<f64>,
    /// Isotherm temperatures in °C.
    pub isotherms: Vec<f64>,
    /// Dry adiabat potential temperatures in °C.
    pub dry_adiabats: Vec<f64>,
    /// Moist adiabat temperatures at `1000 hPa` in °C.
    pub moist_adiabats: Vec<f64>,
    /// Saturation mixing ratio lines in `g kg^-1`.
    pub mixing_ratios: Vec<f64>,
    /// Upper pressure bound in hPa for saturation mixing-ratio lines (default `400.0`).
    pub mixing_ratio_p_top: f64,
    /// Draw horizontal isobar lines at [`Self::pressure_levels`] (default `true`).
    pub show_isobars: bool,
    /// Draw skewed isotherms (default `true`).
    pub show_isotherms: bool,
    /// Highlight the `0 °C` freezing-level isotherm in accent blue (default `true`).
    pub highlight_zero_isotherm: bool,
    /// Draw dry adiabats (default `true`).
    pub show_dry_adiabats: bool,
    /// Draw moist pseudoadiabats (default `true`).
    pub show_moist_adiabats: bool,
    /// Draw saturation mixing-ratio dashed lines (default `true`).
    pub show_mixing_ratios: bool,
    /// Place crisp inline labels on thermodynamic reference lines (default `true`).
    pub show_labels: bool,
    /// Number of vertical log-P sampling/integration steps per curve (default `80`).
    pub curve_steps: usize,
    /// Optional color override for isobars.
    pub isobar_color: Option<Color>,
    /// Optional color override for isotherms.
    pub isotherm_color: Option<Color>,
    /// Optional color override for the `0 °C` isotherm highlight.
    pub zero_isotherm_color: Option<Color>,
    /// Optional color override for dry adiabats.
    pub dry_adiabat_color: Option<Color>,
    /// Optional color override for moist adiabats.
    pub moist_adiabat_color: Option<Color>,
    /// Optional color override for saturation mixing-ratio lines.
    pub mixing_ratio_color: Option<Color>,
    /// Font size in pt for thermodynamic curve labels (default `7.0`).
    pub label_fontsize: f64,
}

impl Default for SkewTConfig {
    fn default() -> Self {
        Self {
            p_bottom: 1050.0,
            p_top: 100.0,
            p_ref: P0_HPA,
            skew_deg: 45.0,
            tlim: (-40.0, 50.0),
            pressure_levels: vec![
                1000.0, 850.0, 700.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0,
            ],
            isotherms: (-120..=50).step_by(10).map(|t| t as f64).collect(),
            dry_adiabats: (-40..=200).step_by(10).map(|t| t as f64).collect(),
            moist_adiabats: (-10..=40).step_by(5).map(|t| t as f64).collect(),
            mixing_ratios: vec![0.4, 1.0, 2.0, 4.0, 7.0, 10.0, 16.0, 24.0, 32.0],
            mixing_ratio_p_top: 400.0,
            show_isobars: true,
            show_isotherms: true,
            highlight_zero_isotherm: true,
            show_dry_adiabats: true,
            show_moist_adiabats: true,
            show_mixing_ratios: true,
            show_labels: true,
            curve_steps: 80,
            isobar_color: None,
            isotherm_color: None,
            zero_isotherm_color: None,
            dry_adiabat_color: None,
            moist_adiabat_color: None,
            mixing_ratio_color: None,
            label_fontsize: 7.0,
        }
    }
}

/// Configuration for [`apply_skewt_sounding`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkewTSoundingConfig {
    /// Reference pressure in hPa (must match [`SkewTConfig::p_ref`], default `1000.0`).
    pub p_ref: f64,
    /// Isotherm skew angle in degrees (must match [`SkewTConfig::skew_deg`], default `45.0`).
    pub skew_deg: f64,
    /// Line color for environmental temperature `T` (defaults to vivid red).
    pub temp_color: Option<Color>,
    /// Line color for dewpoint `Td` (defaults to rich emerald green).
    pub dewpoint_color: Option<Color>,
    /// Line color for the lifted parcel profile (defaults to charcoal/light gray).
    pub parcel_color: Option<Color>,
    /// Fill color for positive CAPE buoyancy area (defaults to warm red).
    pub cape_color: Option<Color>,
    /// Fill color for negative CIN inhibition area (defaults to cool blue).
    pub cin_color: Option<Color>,
    /// Opacity `[0.0, 1.0]` for CAPE polygon fill (default `0.22`).
    pub cape_alpha: f32,
    /// Opacity `[0.0, 1.0]` for CIN polygon fill (default `0.18`).
    pub cin_alpha: f32,
    /// Stroke width in pt for `T` and `Td` profiles (default `2.0`).
    pub linewidth: f64,
    /// Stroke width in pt for the parcel profile line (default `1.4`).
    pub parcel_linewidth: f64,
    /// Plot the surface-based lifted parcel profile (default `false`).
    pub show_parcel: bool,
    /// Shade positive convective available potential energy (CAPE) regions (default `false`).
    pub shade_cape: bool,
    /// Shade negative convective inhibition (CIN) regions below the EL (default `false`).
    pub shade_cin: bool,
    /// Plot a marker and label at the Lifting Condensation Level (LCL) when dewpoint is given (default `false`).
    pub show_lcl_marker: bool,
    /// Attach legend labels to the emitted sounding curves (default `true`).
    pub show_legend: bool,
    /// Legend label for the environmental temperature curve.
    pub temp_label: String,
    /// Legend label for the dewpoint curve.
    pub dewpoint_label: String,
    /// Legend label for the parcel profile curve.
    pub parcel_label: String,
    /// Base z-order for sounding curves (default `10`).
    pub zorder: i32,
}

impl Default for SkewTSoundingConfig {
    fn default() -> Self {
        Self {
            p_ref: P0_HPA,
            skew_deg: 45.0,
            temp_color: None,
            dewpoint_color: None,
            parcel_color: None,
            cape_color: None,
            cin_color: None,
            cape_alpha: 0.22,
            cin_alpha: 0.18,
            linewidth: 2.0,
            parcel_linewidth: 1.4,
            show_parcel: false,
            shade_cape: false,
            shade_cin: false,
            show_lcl_marker: false,
            show_legend: true,
            temp_label: "Temperature ($T$)".to_string(),
            dewpoint_label: "Dewpoint ($T_d$)".to_string(),
            parcel_label: "Parcel profile".to_string(),
            zorder: 10,
        }
    }
}

impl SkewTSoundingConfig {
    /// Create a sounding configuration synchronized with a [`SkewTConfig`]'s skew geometry.
    pub fn from_grid(grid: &SkewTConfig) -> Self {
        Self {
            p_ref: grid.p_ref,
            skew_deg: grid.skew_deg,
            ..Self::default()
        }
    }
}

/// Thermodynamic diagnostic summary returned by [`apply_skewt_sounding`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SkewTSoundingSummary {
    /// Integrated Convective Available Potential Energy (`J kg^-1`, `>= 0.0`).
    pub cape_j_kg: f64,
    /// Integrated Convective Inhibition (`J kg^-1`, `<= 0.0`).
    pub cin_j_kg: f64,
    /// Lifting Condensation Level pressure in hPa, if dewpoint was provided.
    pub lcl_pressure_hpa: Option<f64>,
    /// Lifting Condensation Level temperature in °C, if dewpoint was provided.
    pub lcl_temp_c: Option<f64>,
    /// Level of Free Convection pressure in hPa, if CAPE > 0.
    pub lfc_pressure_hpa: Option<f64>,
    /// Equilibrium Level pressure in hPa, if CAPE > 0.
    pub el_pressure_hpa: Option<f64>,
    /// Number of valid sounding levels plotted.
    pub n_valid_levels: usize,
}

/// Sanitize `(p_top, p_bottom)` pressure bounds ensuring `0 < p_top < p_bottom`.
pub(super) fn sanitize_pressure_bounds(p_top: f64, p_bottom: f64) -> (f64, f64) {
    let a = positive_or(p_top, 100.0);
    let b = positive_or(p_bottom, 1050.0);
    let (lo, hi) = (a.min(b), a.max(b));
    if (hi - lo) < 1.0 {
        (100.0, 1050.0)
    } else {
        (lo, hi)
    }
}

/// Sanitize horizontal temperature limits `(x_min, x_max)` ensuring `x_min < x_max`.
pub(super) fn sanitize_tlim((a, b): (f64, f64)) -> (f64, f64) {
    if a.is_finite() && b.is_finite() && (b - a).abs() > 1e-6 {
        (a.min(b), a.max(b))
    } else {
        (-40.0, 50.0)
    }
}

/// Sanitize reference pressure `p_ref` and skew angle `skew_deg`.
pub(super) fn sanitize_skew_params(p_ref: f64, skew_deg: f64) -> (f64, f64) {
    let pr = positive_or(p_ref, P0_HPA);
    let sd = if skew_deg.is_finite() {
        skew_deg.clamp(-MAX_SKEW_DEG, MAX_SKEW_DEG)
    } else {
        45.0
    };
    (pr, sd)
}

pub(super) fn logspace_pressures(p_start: f64, p_end: f64, n_steps: usize) -> Vec<f64> {
    let (u0, u1) = (p_start.ln(), p_end.ln());
    (0..=n_steps)
        .map(|i| (u0 + (i as f64 / n_steps as f64) * (u1 - u0)).exp())
        .collect()
}

pub(super) fn interp_logp<T>(
    levels: &[T],
    idx: &mut usize,
    p: f64,
    get: impl Fn(&T) -> (f64, f64),
) -> f64 {
    while *idx + 1 < levels.len() && get(&levels[*idx + 1]).0 > p {
        *idx += 1;
    }
    let (pa, va) = get(&levels[*idx]);
    if *idx + 1 < levels.len() {
        let (pb, vb) = get(&levels[*idx + 1]);
        let (ua, ub) = (pa.ln(), pb.ln());
        let f = if (ub - ua).abs() > 1e-12 {
            ((p.ln() - ua) / (ub - ua)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        va + f * (vb - va)
    } else {
        va
    }
}
