//! Atmospheric thermodynamics Skew-T log-P diagram primitives in pure Rust.
//!
//! All plotting primitives emit standard [`SeriesSpec`], [`PatchSpec`], and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU PNG, Typst,
//! and interactive HTML backends render identically:
//! - [`skew_x`] / [`inv_skew_x`] — exact skewed temperature coordinate in log-P space.
//! - [`dry_adiabat_temp_c`] / [`potential_temp_c`] — Poisson dry adiabat (`Rd / cp = 0.2854`).
//! - [`saturation_vapor_pressure_hpa`] / [`mixing_ratio_temp_c`] — Bolton (1980) moisture relations.
//! - [`moist_adiabat_profile`] — 4th-order Runge-Kutta (RK4) integration of the
//!   pseudoadiabatic lapse rate in `ln(p)` space.
//! - [`lcl`] / [`parcel_profile`] — Bolton (1980) lifting condensation level and
//!   surface-based parcel ascent.
//! - [`apply_skewt_grid`] — inverted log-P axis (`1050 -> 100` hPa), isobars,
//!   skewed isotherms (with highlighted 0 °C freezing level), dry adiabats,
//!   moist pseudoadiabats, saturation mixing-ratio lines, and crisp inline labels.
//! - [`apply_skewt_sounding`] — environmental temperature (`T`, red), dewpoint
//!   (`Td`, green/teal), optional lifted parcel profile, LCL marker, and exact
//!   CAPE/CIN buoyancy shading polygons.

use super::{
    ScatterStyle, StrokeSpec, fmt_compact_num, make_annotation, positive_or, push_line,
    push_scatter, sanitize_alpha, theme_color,
};
use crate::CoreError;
use crate::scale::ScaleKind;
use crate::spec::{AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign,
    TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};

/// Absolute zero offset (`0 °C = 273.15 K`).
pub const KELVIN_OFFSET: f64 = 273.15;

/// Standard reference pressure (`1000 hPa`).
pub const P0_HPA: f64 = 1000.0;

/// Poisson exponent `Rd / cp` for dry air (Bolton 1980).
pub const KAPPA: f64 = 0.2854;

/// Specific gas constant for dry air (`J kg^-1 K^-1`).
pub const RD: f64 = 287.04;

/// Specific heat of dry air at constant pressure (`J kg^-1 K^-1`).
pub const CP_D: f64 = 1005.7;

/// Specific heat of water vapor at constant pressure (`J kg^-1 K^-1`, Bolton 1980).
const CP_V: f64 = 1875.0;

/// Ratio of molecular weights of water vapor to dry air (`Rd / Rv = 0.622`).
pub const EPSILON: f64 = 0.622;

/// Latent heat of vaporization of water at `0 °C` (`J kg^-1`).
pub const LV0: f64 = 2.501e6;

/// Temperature-dependent latent heat of vaporization `Lv(T)` (`J kg^-1`, Bolton 1980 Eq. 2).
#[inline]
fn latent_heat_vaporization(temp_c: f64) -> f64 {
    ((2.501 - 0.00237 * temp_c) * 1e6).max(1.0e5)
}

/// Mixing ratio `r` (`kg kg^-1`) from vapor pressure `e_hpa` and total pressure `p_hpa`.
#[inline]
fn mixing_ratio_from_e(e_hpa: f64, p_hpa: f64) -> f64 {
    if !e_hpa.is_finite() || !p_hpa.is_finite() || p_hpa <= 0.0 || e_hpa <= 0.0 {
        return 0.0;
    }
    let denom = (p_hpa - e_hpa).max(1e-3 * p_hpa);
    (EPSILON * e_hpa / denom).clamp(0.0, 1.0)
}

/// Virtual temperature in °C from temperature `temp_c` and mixing ratio `r` (`kg kg^-1`):
/// `Tv_K = T_K * (1 + r / EPSILON) / (1 + r)`.
#[inline]
fn virtual_temp_c(temp_c: f64, r: f64) -> f64 {
    if !temp_c.is_finite() {
        return f64::NAN;
    }
    if !r.is_finite() || r <= 0.0 {
        return temp_c;
    }
    let t_k = temp_c + KELVIN_OFFSET;
    t_k * (1.0 + r / EPSILON) / (1.0 + r) - KELVIN_OFFSET
}

/// Temperature shift per natural-log pressure decade at `skew_deg = 45°`.
///
/// Chosen so that on a square `[−40, 50] °C` by `[1050, 100] hPa` Skew-T log-P
/// diagram (`ln(10.5) ≈ 2.351`), isotherms at `45°` span ~90 °C and intersect
/// mid-tropospheric dry adiabats (`kappa * T ≈ 75 K`) at ~90°.
const SKEW_LN_SCALE_C: f64 = 38.0;

/// Maximum magnitude of `skew_deg` clamped to keep `tan(skew_deg)` finite.
const MAX_SKEW_DEG: f64 = 80.0;

/// Bolton (1980) Eq. (10) empirical constants for saturation vapor pressure.
const BOLTON_E0_HPA: f64 = 6.112;
const BOLTON_A: f64 = 17.67;
const BOLTON_B_C: f64 = 243.5;

#[inline]
fn skew_offset(pressure_hpa: f64, p_ref: f64, skew_deg: f64) -> Option<f64> {
    if !pressure_hpa.is_finite()
        || !p_ref.is_finite()
        || !skew_deg.is_finite()
        || pressure_hpa <= 0.0
        || p_ref <= 0.0
    {
        return None;
    }
    let slope = SKEW_LN_SCALE_C
        * skew_deg
            .clamp(-MAX_SKEW_DEG, MAX_SKEW_DEG)
            .to_radians()
            .tan();
    Some(slope * (p_ref / pressure_hpa).ln())
}

/// Compute the skewed horizontal coordinate `x` (°C-equivalent at `p_ref`) for a
/// temperature `temp_c` (°C) and pressure `pressure_hpa` (hPa) in log-P space.
///
/// At `pressure_hpa == p_ref` or `skew_deg == 0.0`, `skew_x` returns `temp_c`.
/// Ascending to lower pressures (`pressure_hpa < p_ref`) shifts isotherms to the
/// right for positive `skew_deg`. Returns `f64::NAN` on non-finite or non-positive
/// pressures.
#[inline]
pub fn skew_x(temp_c: f64, pressure_hpa: f64, p_ref: f64, skew_deg: f64) -> f64 {
    if !temp_c.is_finite() {
        return f64::NAN;
    }
    skew_offset(pressure_hpa, p_ref, skew_deg).map_or(f64::NAN, |off| temp_c + off)
}

/// Exact inverse of [`skew_x`]: recover temperature in °C from skewed coordinate `x`.
#[inline]
pub fn inv_skew_x(x: f64, pressure_hpa: f64, p_ref: f64, skew_deg: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    skew_offset(pressure_hpa, p_ref, skew_deg).map_or(f64::NAN, |off| x - off)
}

/// Temperature in °C along a dry adiabat of potential temperature `theta_c` (°C at
/// `1000 hPa`) evaluated at pressure `p_hpa` (hPa), using Poisson's equation with
/// `Rd / cp = 0.2854`.
///
/// Returns `f64::NAN` for non-finite inputs, `p_hpa <= 0.0`, or sub-absolute-zero
/// potential temperatures.
#[inline]
pub fn dry_adiabat_temp_c(theta_c: f64, p_hpa: f64) -> f64 {
    if !theta_c.is_finite() || !p_hpa.is_finite() || p_hpa <= 0.0 {
        return f64::NAN;
    }
    let theta_k = theta_c + KELVIN_OFFSET;
    if theta_k <= 0.0 {
        return f64::NAN;
    }
    theta_k * (p_hpa / P0_HPA).powf(KAPPA) - KELVIN_OFFSET
}

/// Potential temperature in °C at `1000 hPa` corresponding to `(temp_c, p_hpa)`.
#[inline]
pub fn potential_temp_c(temp_c: f64, p_hpa: f64) -> f64 {
    if !temp_c.is_finite() || !p_hpa.is_finite() || p_hpa <= 0.0 {
        return f64::NAN;
    }
    let t_k = temp_c + KELVIN_OFFSET;
    if t_k <= 0.0 {
        return f64::NAN;
    }
    t_k * (P0_HPA / p_hpa).powf(KAPPA) - KELVIN_OFFSET
}

/// Saturation vapor pressure over liquid water in hPa using Bolton (1980) Eq. (10):
///
/// `e_s(T) = 6.112 * exp(17.67 * T / (T + 243.5))`
///
/// Returns `f64::NAN` for non-finite inputs or `temp_c <= -243.5`.
#[inline]
pub fn saturation_vapor_pressure_hpa(temp_c: f64) -> f64 {
    if !temp_c.is_finite() || temp_c <= -BOLTON_B_C {
        return f64::NAN;
    }
    BOLTON_E0_HPA * ((BOLTON_A * temp_c) / (temp_c + BOLTON_B_C)).exp()
}

/// Dewpoint temperature in °C corresponding to vapor pressure `e_hpa` (hPa) by
/// inverting Bolton (1980) Eq. (10).
#[inline]
pub fn dewpoint_from_vapor_pressure_c(e_hpa: f64) -> f64 {
    if !e_hpa.is_finite() || e_hpa <= 0.0 {
        return f64::NAN;
    }
    let ln_ratio = (e_hpa / BOLTON_E0_HPA).ln();
    let denom = BOLTON_A - ln_ratio;
    if !denom.is_finite() || denom <= 1e-12 {
        return f64::NAN;
    }
    (BOLTON_B_C * ln_ratio) / denom
}

/// Temperature in °C at which air at pressure `p_hpa` (hPa) has saturation mixing
/// ratio `w_g_kg` (`g kg^-1`).
///
/// Uses `e = r * p / (r + 0.622)` with `r = w_g_kg * 1e-3` and inverts Bolton (1980).
/// Returns `f64::NAN` for non-finite or non-positive inputs.
#[inline]
pub fn mixing_ratio_temp_c(w_g_kg: f64, p_hpa: f64) -> f64 {
    if !w_g_kg.is_finite() || !p_hpa.is_finite() || w_g_kg <= 0.0 || p_hpa <= 0.0 {
        return f64::NAN;
    }
    let r = w_g_kg * 1e-3;
    let e_hpa = (r * p_hpa) / (r + EPSILON);
    dewpoint_from_vapor_pressure_c(e_hpa)
}

/// Pseudoadiabatic lapse rate `dT / d(ln p)` in K (or °C) per unit `ln(p)` using
/// Bolton (1980) Eq. (2) `Lv(T)` and the full dry-air partial pressure factor
/// `p / (p - e_s) = 1 + r_s / EPSILON` and vapor heat capacity `cp_v * r_s`.
#[inline]
fn moist_lapse_dt_dlnp(temp_c: f64, p_hpa: f64) -> f64 {
    if !temp_c.is_finite() || !p_hpa.is_finite() || p_hpa <= 0.0 {
        return f64::NAN;
    }
    let t_k = temp_c + KELVIN_OFFSET;
    if t_k <= 0.0 {
        return f64::NAN;
    }
    if temp_c <= -BOLTON_B_C {
        // Below Bolton validity (-243.5 °C), saturation vapor pressure is negligible;
        // follow the exact dry adiabatic lapse rate Rd / cp * T_K.
        return KAPPA * t_k;
    }
    let es = saturation_vapor_pressure_hpa(temp_c);
    if !es.is_finite() {
        return f64::NAN;
    }
    // Keep denominator safely positive even for extreme hot/low-pressure states.
    let denom_p = (p_hpa - es).max(1e-3 * p_hpa);
    let rs = (EPSILON * es / denom_p).min(1.0);
    let lv = latent_heat_vaporization(temp_c);
    let fac = 1.0 + rs / EPSILON;
    let num = (RD * t_k + lv * rs) * fac;
    let den = CP_D + CP_V * rs + ((lv * lv * rs * EPSILON) / (RD * t_k * t_k)) * fac;
    num / den
}

/// Advance the pseudoadiabatic ODE from `(u, temp_c)` across `du = ln(p_next) - ln(p)`
/// using 4th-order Runge-Kutta, internally sub-stepping whenever `|du| > 0.025` and
/// returning `f64::NAN` if temperature leaves physical bounds (`<= -KELVIN_OFFSET`).
#[inline]
fn rk4_moist_step(temp_c: f64, u: f64, du: f64) -> f64 {
    if !temp_c.is_finite() || !u.is_finite() || !du.is_finite() || temp_c <= -KELVIN_OFFSET {
        return f64::NAN;
    }
    let n_sub = ((du.abs() / 0.025).ceil() as usize).max(1);
    let h = du / (n_sub as f64);
    let mut t = temp_c;
    let mut cur_u = u;
    for _ in 0..n_sub {
        let k1 = moist_lapse_dt_dlnp(t, cur_u.exp());
        let p_mid = (cur_u + 0.5 * h).exp();
        let k2 = moist_lapse_dt_dlnp(t + 0.5 * h * k1, p_mid);
        let k3 = moist_lapse_dt_dlnp(t + 0.5 * h * k2, p_mid);
        let k4 = moist_lapse_dt_dlnp(t + h * k3, (cur_u + h).exp());
        let t_next = t + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if !t_next.is_finite() || t_next <= -KELVIN_OFFSET {
            return f64::NAN;
        }
        t = t_next;
        cur_u += h;
    }
    t
}

/// Integrate a moist (saturated pseudoadiabatic) temperature profile from `p_start`
/// to `p_end` (hPa) starting at `t0_c` (°C) using 4th-order Runge-Kutta (RK4) in
/// `ln(p)` space.
///
/// Returns `n_steps + 1` `(pressure_hpa, temp_c)` pairs spaced uniformly in `ln(p)`
/// from `p_start` to `p_end` inclusive. Supports both upward (`p_start > p_end`)
/// and downward (`p_start < p_end`) integration. Returns an empty `Vec` if inputs
/// are non-finite, pressures are non-positive, or `t0_c <= -273.15`.
pub fn moist_adiabat_profile(
    t0_c: f64,
    p_start: f64,
    p_end: f64,
    n_steps: usize,
) -> Vec<(f64, f64)> {
    if !t0_c.is_finite()
        || !p_start.is_finite()
        || !p_end.is_finite()
        || p_start <= 0.0
        || p_end <= 0.0
        || t0_c <= -KELVIN_OFFSET
    {
        return Vec::new();
    }
    if n_steps == 0 || (p_start - p_end).abs() <= 1e-12 {
        return vec![(p_start, t0_c)];
    }

    let u_start = p_start.ln();
    let u_end = p_end.ln();
    let du = (u_end - u_start) / (n_steps as f64);

    let mut out = Vec::with_capacity(n_steps + 1);
    let mut t = t0_c;
    let mut u = u_start;
    out.push((p_start, t));

    for i in 1..=n_steps {
        let t_next = rk4_moist_step(t, u, du);
        if !t_next.is_finite() || t_next <= -KELVIN_OFFSET {
            break;
        }
        t = t_next;
        u = if i == n_steps {
            u_end
        } else {
            u_start + (i as f64) * du
        };
        let p = if i == n_steps { p_end } else { u.exp() };
        out.push((p, t));
    }
    out
}

/// Compute the Lifting Condensation Level `(p_lcl_hpa, t_lcl_c)` using Bolton (1980)
/// Eq. (15) and Poisson's equation for dry adiabatic ascent from `(p0_hpa, temp_c, dewpoint_c)`.
///
/// Returns `None` if any input is non-finite, `p0_hpa <= 0.0`, or temperatures are
/// below physical bounds (`<= -217.15 °C`, i.e., `<= 56 K`).
pub fn lcl(p0_hpa: f64, temp_c: f64, dewpoint_c: f64) -> Option<(f64, f64)> {
    if !p0_hpa.is_finite() || !temp_c.is_finite() || !dewpoint_c.is_finite() || p0_hpa <= 0.0 {
        return None;
    }
    let t_k = temp_c + KELVIN_OFFSET;
    let td_k = dewpoint_c.min(temp_c) + KELVIN_OFFSET;
    if t_k <= 56.0 || td_k <= 56.0 {
        return None;
    }
    if (t_k - td_k).abs() < 1e-9 {
        return Some((p0_hpa, temp_c));
    }
    let inv_term = 1.0 / (td_k - 56.0) + (t_k / td_k).ln() / 800.0;
    if !inv_term.is_finite() || inv_term <= 0.0 {
        return None;
    }
    let t_lcl_k = 1.0 / inv_term + 56.0;
    let p_lcl = p0_hpa * (t_lcl_k / t_k).powf(1.0 / KAPPA);
    if !p_lcl.is_finite() || p_lcl <= 0.0 {
        return None;
    }
    Some((p_lcl, t_lcl_k - KELVIN_OFFSET))
}

/// Compute a lifted parcel temperature profile (°C) at each pressure level in
/// `pressure_hpa` starting from the lowest (highest-pressure) level at `(t0_c, td0_c)`.
///
/// - When `td0_c` is `Some(td0)`, the parcel ascends dry-adiabatically from `p0` to
///   the Bolton (1980) LCL and then follows a moist pseudoadiabat integrated via RK4
///   above the LCL.
/// - When `td0_c` is `None`, the parcel ascends dry-adiabatically across all levels.
/// - Non-finite or non-positive entries in `pressure_hpa` yield `f64::NAN`.
pub fn parcel_profile(pressure_hpa: &[f64], t0_c: f64, td0_c: Option<f64>) -> Vec<f64> {
    if pressure_hpa.is_empty() || !t0_c.is_finite() || t0_c <= -KELVIN_OFFSET {
        return vec![f64::NAN; pressure_hpa.len()];
    }

    let mut valid_indices: Vec<usize> = pressure_hpa
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p.is_finite() && p > 0.0).then_some(i))
        .collect();
    if valid_indices.is_empty() {
        return vec![f64::NAN; pressure_hpa.len()];
    }

    // Sort indices from highest pressure (surface) to lowest pressure (aloft).
    valid_indices.sort_by(|&a, &b| {
        pressure_hpa[b]
            .partial_cmp(&pressure_hpa[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let p0 = pressure_hpa[valid_indices[0]];
    let theta0_c = potential_temp_c(t0_c, p0);
    let lcl_state = td0_c.and_then(|td0| lcl(p0, t0_c, td0));

    let mut out = vec![f64::NAN; pressure_hpa.len()];
    let mut moist_cursor: Option<(f64, f64)> = lcl_state;

    for &idx in &valid_indices {
        let p = pressure_hpa[idx];
        if let Some((p_lcl, _)) = lcl_state
            && p < p_lcl
            && let Some((p_cur, t_cur)) = moist_cursor
        {
            let t = rk4_moist_step(t_cur, p_cur.ln(), p.ln() - p_cur.ln());
            out[idx] = t;
            moist_cursor = Some((p, t));
        } else {
            out[idx] = dry_adiabat_temp_c(theta0_c, p);
        }
    }
    out
}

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
fn sanitize_pressure_bounds(p_top: f64, p_bottom: f64) -> (f64, f64) {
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
fn sanitize_tlim((a, b): (f64, f64)) -> (f64, f64) {
    if a.is_finite() && b.is_finite() && (b - a).abs() > 1e-6 {
        (a.min(b), a.max(b))
    } else {
        (-40.0, 50.0)
    }
}

/// Sanitize reference pressure `p_ref` and skew angle `skew_deg`.
fn sanitize_skew_params(p_ref: f64, skew_deg: f64) -> (f64, f64) {
    let pr = positive_or(p_ref, P0_HPA);
    let sd = if skew_deg.is_finite() {
        skew_deg.clamp(-MAX_SKEW_DEG, MAX_SKEW_DEG)
    } else {
        45.0
    };
    (pr, sd)
}

fn logspace_pressures(p_start: f64, p_end: f64, n_steps: usize) -> Vec<f64> {
    let (u0, u1) = (p_start.ln(), p_end.ln());
    (0..=n_steps)
        .map(|i| (u0 + (i as f64 / n_steps as f64) * (u1 - u0)).exp())
        .collect()
}

fn interp_logp<T>(levels: &[T], idx: &mut usize, p: f64, get: impl Fn(&T) -> (f64, f64)) -> f64 {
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

/// Clip a polyline of `(x, p_hpa)` samples against `x in [x_min, x_max]` using linear
/// interpolation in `(x, ln p)` space, returning contiguous visible sub-polylines.
fn clip_curve_to_x_bounds(pts: &[(f64, f64)], x_min: f64, x_max: f64) -> Vec<(Vec<f64>, Vec<f64>)> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut segments: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut cur_x: Vec<f64> = Vec::new();
    let mut cur_y: Vec<f64> = Vec::new();

    let flush = |segs: &mut Vec<(Vec<f64>, Vec<f64>)>, xs: &mut Vec<f64>, ys: &mut Vec<f64>| {
        if xs.len() >= 2 {
            segs.push((std::mem::take(xs), std::mem::take(ys)));
        } else {
            xs.clear();
            ys.clear();
        }
    };

    for win in pts.windows(2) {
        let (x0, p0) = win[0];
        let (x1, p1) = win[1];
        if !x0.is_finite()
            || !x1.is_finite()
            || !p0.is_finite()
            || !p1.is_finite()
            || p0 <= 0.0
            || p1 <= 0.0
        {
            flush(&mut segments, &mut cur_x, &mut cur_y);
            continue;
        }

        // Liang-Barsky 1D clipping along x in [x_min, x_max].
        let dx = x1 - x0;
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        if dx.abs() < 1e-12 {
            if x0 < x_min || x0 > x_max {
                flush(&mut segments, &mut cur_x, &mut cur_y);
                continue;
            }
        } else {
            let ta = (x_min - x0) / dx;
            let tb = (x_max - x0) / dx;
            let (t_enter, t_exit) = if ta <= tb { (ta, tb) } else { (tb, ta) };
            t0 = t0.max(t_enter);
            t1 = t1.min(t_exit);
            if t0 > t1 {
                flush(&mut segments, &mut cur_x, &mut cur_y);
                continue;
            }
        }

        let u0 = p0.ln();
        let u1 = p1.ln();
        let sx = x0 + t0 * dx;
        let sp = (u0 + t0 * (u1 - u0)).exp();
        let ex = x0 + t1 * dx;
        let ep = (u0 + t1 * (u1 - u0)).exp();

        let contiguous = cur_x
            .last()
            .zip(cur_y.last())
            .is_some_and(|(&lx, &ly)| (lx - sx).abs() < 1e-7 && (ly - sp).abs() < 1e-5);
        if !contiguous {
            flush(&mut segments, &mut cur_x, &mut cur_y);
            cur_x.push(sx);
            cur_y.push(sp);
        }
        if (ex - sx).abs() > 1e-10 || (ep - sp).abs() > 1e-10 {
            cur_x.push(ex);
            cur_y.push(ep);
        }
    }
    flush(&mut segments, &mut cur_x, &mut cur_y);
    segments
}

fn emit_clipped_curve(
    ax: &mut AxesSpec,
    raw: &[(f64, f64)],
    x_min: f64,
    x_max: f64,
    stroke: StrokeSpec,
) -> bool {
    let segs = clip_curve_to_x_bounds(raw, x_min, x_max);
    let emitted = !segs.is_empty();
    for (xs, ys) in segs {
        push_line(ax, xs, ys, None, stroke);
    }
    emitted
}

struct SpacedLabels {
    placed_x: Vec<f64>,
    x_lo: f64,
    x_hi: f64,
    min_gap: f64,
    bg: Color,
}

impl SpacedLabels {
    fn new(x_lo: f64, x_hi: f64, min_gap: f64, bg: Color) -> Self {
        Self {
            placed_x: Vec::new(),
            x_lo,
            x_hi,
            min_gap,
            bg,
        }
    }

    fn try_push(
        &mut self,
        ax: &mut AxesSpec,
        text: String,
        pos: [f64; 2],
        color: Color,
        font_size: f64,
        style: (TextAlign, TextVAlign, FontWeight),
    ) {
        let lx = pos[0];
        if lx >= self.x_lo
            && lx <= self.x_hi
            && self
                .placed_x
                .iter()
                .all(|&px| (px - lx).abs() >= self.min_gap)
        {
            push_inline_label(ax, text, pos, color, self.bg, font_size, style);
            self.placed_x.push(lx);
        }
    }
}

fn emit_skew_profile(
    ax: &mut AxesSpec,
    pts: impl Iterator<Item = (f64, f64)>,
    p_ref: f64,
    skew_deg: f64,
    label: Option<String>,
    stroke: StrokeSpec,
) {
    let (xs, ys): (Vec<f64>, Vec<f64>) =
        pts.map(|(p, t)| (skew_x(t, p, p_ref, skew_deg), p)).unzip();
    push_line(ax, xs, ys, label, stroke);
}

/// Push a crisp data-coordinate inline label with a subtle background halo.
fn push_inline_label(
    ax: &mut AxesSpec,
    text: String,
    pos: [f64; 2],
    color: Color,
    halo_color: Color,
    font_size: f64,
    (align, valign, font_weight): (TextAlign, TextVAlign, FontWeight),
) {
    if !pos[0].is_finite() || !pos[1].is_finite() || pos[1] <= 0.0 {
        return;
    }
    let mut ann = make_annotation(text, pos, color, font_size, align, valign);
    ann.font_weight = font_weight;
    ann.border_color = Some(halo_color);
    ann.border_width = 1.4;
    ax.annotations.push(ann);
}

/// Interpolate `x` at a target pressure `p_target` from a monotonic `(p, t)` profile.
fn sample_curve_x_at_p(
    pts: &[(f64, f64)],
    p_target: f64,
    p_ref: f64,
    skew_deg: f64,
) -> Option<f64> {
    if pts.len() < 2 || !p_target.is_finite() || p_target <= 0.0 {
        return None;
    }
    let u_target = p_target.ln();
    for win in pts.windows(2) {
        let (p0, t0) = win[0];
        let (p1, t1) = win[1];
        if !p0.is_finite() || !p1.is_finite() || p0 <= 0.0 || p1 <= 0.0 {
            continue;
        }
        let lo = p0.min(p1);
        let hi = p0.max(p1);
        if p_target >= lo && p_target <= hi {
            let u0 = p0.ln();
            let u1 = p1.ln();
            let frac = if (u1 - u0).abs() > 1e-12 {
                ((u_target - u0) / (u1 - u0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t = t0 + frac * (t1 - t0);
            let x = skew_x(t, p_target, p_ref, skew_deg);
            return x.is_finite().then_some(x);
        }
    }
    None
}

/// Configure `ax` as an atmospheric Skew-T log-P thermodynamic diagram and emit all
/// standard reference curves (isobars, skewed isotherms with 0 °C highlight, dry
/// adiabats, RK4 moist pseudoadiabats, saturation mixing-ratio dashed lines, and
/// crisp inline labels) natively into [`AxesSpec`].
pub fn apply_skewt_grid(ax: &mut AxesSpec, cfg: &SkewTConfig, theme: &Theme) {
    let (p_top, p_bottom) = sanitize_pressure_bounds(cfg.p_top, cfg.p_bottom);
    let (x_min, x_max) = sanitize_tlim(cfg.tlim);
    let (p_ref, skew_deg) = sanitize_skew_params(cfg.p_ref, cfg.skew_deg);
    let steps = cfg.curve_steps.clamp(12, 400);
    let font_size = positive_or(cfg.label_fontsize, 7.0);

    let dark = is_dark_theme(theme);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);

    let isobar_col = theme_color(
        cfg.isobar_color,
        dark,
        (0x47, 0x55, 0x69),
        Color::from_srgb_u8(0xcb, 0xd5, 0xe1),
    );
    let isotherm_col = theme_color(
        cfg.isotherm_color,
        dark,
        (0x64, 0x74, 0x8b),
        Color::from_srgb_u8(0x94, 0xa3, 0xb8),
    );
    let zero_iso_col = theme_color(
        cfg.zero_isotherm_color,
        dark,
        (0x38, 0xbd, 0xf8),
        Color::from_srgb_u8(0x02, 0x84, 0xc7),
    );
    let dry_col = theme_color(
        cfg.dry_adiabat_color,
        dark,
        (0xfb, 0x92, 0x3c),
        Color::from_srgb_u8(0xc2, 0x41, 0x0c),
    );
    let moist_col = theme_color(
        cfg.moist_adiabat_color,
        dark,
        (0x4a, 0xde, 0x80),
        Color::from_srgb_u8(0x15, 0x80, 0x3d),
    );
    let mr_col = theme_color(
        cfg.mixing_ratio_color,
        dark,
        (0x2d, 0xd4, 0xbf),
        Color::from_srgb_u8(0x0d, 0x94, 0x88),
    );

    // 1. Configure inverted log-P y-axis and linear skewed-T x-axis.
    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    ax.config.xlim = Some((x_min, x_max));
    ax.config.ylim = Some((p_top, p_bottom));
    ax.config.invert_y = true;
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.minor_ticks_y = Some(false);
    ax.config.margin_x = Some(0.0);
    ax.config.margin_y = Some(0.0);
    ax.config.spines.get_or_insert(SpineVisibility {
        left: true,
        right: true,
        top: true,
        bottom: true,
    });
    ax.config
        .xlabel
        .get_or_insert_with(|| "Temperature ($T$, °C)".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Pressure ($p$, hPa)".to_string());

    // Standard pressure ticks and clean numeric labels.
    let mut p_ticks: Vec<f64> = cfg
        .pressure_levels
        .iter()
        .copied()
        .filter(|&p| p.is_finite() && p >= p_top * (1.0 - 1e-6) && p <= p_bottom * (1.0 + 1e-6))
        .collect();
    p_ticks.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    p_ticks.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    if !p_ticks.is_empty() {
        ax.config.yticklabels = Some(p_ticks.iter().map(|&p| fmt_compact_num(p, 2)).collect());
        ax.config.yticks = Some(p_ticks.clone());
    }

    // Clean 10 °C bottom temperature ticks.
    let x_span = x_max - x_min;
    let tick_step = if x_span > 120.0 {
        20.0
    } else if x_span >= 40.0 {
        10.0
    } else {
        5.0
    };
    let mut x_ticks = Vec::new();
    let mut tv = (x_min / tick_step).ceil() * tick_step;
    while tv <= x_max + 1e-9 && x_ticks.len() < 40 {
        x_ticks.push(if tv.abs() < 1e-9 { 0.0 } else { tv });
        tv += tick_step;
    }
    if !x_ticks.is_empty() {
        ax.config.xticklabels = Some(x_ticks.iter().map(|&t| fmt_compact_num(t, 2)).collect());
        ax.config.xticks = Some(x_ticks);
    }

    let u_bottom = p_bottom.ln();
    let u_top = p_top.ln();
    let log_pressures = logspace_pressures(p_bottom, p_top, steps);

    // 2. Horizontal isobars.
    if cfg.show_isobars {
        let iso_stroke = StrokeSpec::solid(isobar_col, 0.55, 0.65, -20);
        for &p in &p_ticks {
            push_line(ax, vec![x_min, x_max], vec![p, p], None, iso_stroke);
        }
    }

    let x_pad = 0.04 * x_span;
    let (label_x_lo, label_x_hi) = (x_min + x_pad, x_max - x_pad);
    let centered = (TextAlign::Center, TextVAlign::Center, FontWeight::Normal);

    // 3. Skewed isotherms (straight lines in (x, ln p) space).
    if cfg.show_isotherms {
        let p_iso_label = (u_top + 0.055 * (u_bottom - u_top)).exp();
        let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.085 * x_span, bg);

        for &temp_c in &cfg.isotherms {
            if !temp_c.is_finite() {
                continue;
            }
            let is_zero = cfg.highlight_zero_isotherm && temp_c.abs() < 1e-6;
            let raw = [
                (skew_x(temp_c, p_bottom, p_ref, skew_deg), p_bottom),
                (skew_x(temp_c, p_top, p_ref, skew_deg), p_top),
            ];
            let stroke = if is_zero {
                StrokeSpec::solid(zero_iso_col, 1.15, 0.85, -17)
            } else {
                StrokeSpec::solid(isotherm_col, 0.6, 0.55, -18)
            };
            if !emit_clipped_curve(ax, &raw, x_min, x_max, stroke) {
                continue;
            }
            if cfg.show_labels {
                let (col, weight) = if is_zero {
                    (zero_iso_col, FontWeight::Bold)
                } else {
                    (isotherm_col, FontWeight::Normal)
                };
                labels.try_push(
                    ax,
                    format!("{}°", fmt_compact_num(temp_c, 2)),
                    [skew_x(temp_c, p_iso_label, p_ref, skew_deg), p_iso_label],
                    col,
                    font_size,
                    (TextAlign::Center, TextVAlign::Center, weight),
                );
            }
        }
    }

    // 4. Dry adiabats (Poisson equation with Rd/cp = 0.2854).
    if cfg.show_dry_adiabats {
        let p_dry_label = (u_top + 0.34 * (u_bottom - u_top)).exp();
        let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.11 * x_span, bg);
        let dry_stroke = StrokeSpec::solid(dry_col, 0.7, 0.42, -16);

        for &theta_c in &cfg.dry_adiabats {
            if !theta_c.is_finite() || theta_c + KELVIN_OFFSET <= 0.0 {
                continue;
            }
            let raw: Vec<(f64, f64)> = log_pressures
                .iter()
                .map(|&p| {
                    (
                        skew_x(dry_adiabat_temp_c(theta_c, p), p, p_ref, skew_deg),
                        p,
                    )
                })
                .collect();
            if !emit_clipped_curve(ax, &raw, x_min, x_max, dry_stroke) {
                continue;
            }
            if cfg.show_labels && ((theta_c.round() as i64).rem_euclid(20) == 0) {
                let lx = skew_x(
                    dry_adiabat_temp_c(theta_c, p_dry_label),
                    p_dry_label,
                    p_ref,
                    skew_deg,
                );
                labels.try_push(
                    ax,
                    format!("{}°", fmt_compact_num(theta_c, 2)),
                    [lx, p_dry_label],
                    dry_col,
                    font_size * 0.95,
                    centered,
                );
            }
        }
    }

    // 5. Moist pseudoadiabats (RK4 integration anchored at 1000 hPa).
    if cfg.show_moist_adiabats {
        let p_moist_label = (u_top + 0.19 * (u_bottom - u_top)).exp();
        let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.095 * x_span, bg);
        let moist_stroke = StrokeSpec::new(moist_col, 0.75, LineStyle::Dashed, 0.48, -15);
        let integrate_to = |t0: f64, p_to: f64| -> Option<f64> {
            let n = (((p_to / P0_HPA).ln().abs() / 0.025).ceil() as usize).max(8);
            let prof = moist_adiabat_profile(t0, P0_HPA, p_to, n);
            let &(p_end, t_end) = prof.last()?;
            ((p_end - p_to).abs() <= 1e-3 * p_to && t_end.is_finite()).then_some(t_end)
        };

        for &t_anchor in &cfg.moist_adiabats {
            if !t_anchor.is_finite() || t_anchor <= -KELVIN_OFFSET {
                continue;
            }
            // Always anchor at P0_HPA = 1000 hPa: if 1000 hPa lies outside [p_top, p_bottom],
            // integrate from P0_HPA to the nearest domain boundary first.
            let full_pt = if p_bottom < P0_HPA - 1e-6 {
                let Some(t_at_bottom) = integrate_to(t_anchor, p_bottom) else {
                    continue;
                };
                moist_adiabat_profile(t_at_bottom, p_bottom, p_top, steps)
            } else if p_top > P0_HPA + 1e-6 {
                let Some(t_at_top) = integrate_to(t_anchor, p_top) else {
                    continue;
                };
                let mut pt = moist_adiabat_profile(t_at_top, p_top, p_bottom, steps);
                pt.reverse();
                pt
            } else {
                let mut pt = Vec::with_capacity(steps + 12);
                if p_bottom > P0_HPA + 1e-6 {
                    let down_steps =
                        (((p_bottom / P0_HPA).ln().abs() / 0.025).ceil() as usize).max(8);
                    let mut down = moist_adiabat_profile(t_anchor, P0_HPA, p_bottom, down_steps);
                    down.reverse();
                    down.pop();
                    pt.extend(down);
                }
                pt.extend(moist_adiabat_profile(t_anchor, P0_HPA, p_top, steps));
                pt
            };

            let raw: Vec<(f64, f64)> = full_pt
                .iter()
                .map(|&(p, t)| (skew_x(t, p, p_ref, skew_deg), p))
                .collect();
            if !emit_clipped_curve(ax, &raw, x_min, x_max, moist_stroke) {
                continue;
            }
            if cfg.show_labels
                && ((t_anchor.round() as i64).rem_euclid(10) == 0)
                && let Some(lx) = sample_curve_x_at_p(&full_pt, p_moist_label, p_ref, skew_deg)
            {
                labels.try_push(
                    ax,
                    format!("{}°", fmt_compact_num(t_anchor, 2)),
                    [lx, p_moist_label],
                    moist_col,
                    font_size * 0.95,
                    centered,
                );
            }
        }
    }

    // 6. Saturation mixing-ratio dashed lines.
    if cfg.show_mixing_ratios {
        let p_mr_top = positive_or(cfg.mixing_ratio_p_top, 400.0).clamp(p_top, p_bottom);
        if p_mr_top < p_bottom - 1e-6 {
            let mr_pressures = logspace_pressures(p_bottom, p_mr_top, (steps / 2).max(16));
            let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.065 * x_span, bg);
            let mr_stroke = StrokeSpec::new(mr_col, 0.75, LineStyle::Dashed, 0.55, -14);

            for &w_g_kg in &cfg.mixing_ratios {
                if !w_g_kg.is_finite() || w_g_kg <= 0.0 {
                    continue;
                }
                let raw: Vec<(f64, f64)> = mr_pressures
                    .iter()
                    .map(|&p| {
                        (
                            skew_x(mixing_ratio_temp_c(w_g_kg, p), p, p_ref, skew_deg),
                            p,
                        )
                    })
                    .collect();
                if !emit_clipped_curve(ax, &raw, x_min, x_max, mr_stroke) {
                    continue;
                }
                if cfg.show_labels {
                    let lx = skew_x(
                        mixing_ratio_temp_c(w_g_kg, p_mr_top),
                        p_mr_top,
                        p_ref,
                        skew_deg,
                    );
                    labels.try_push(
                        ax,
                        fmt_compact_num(w_g_kg, 2),
                        [lx, p_mr_top],
                        mr_col,
                        font_size * 0.92,
                        (TextAlign::Center, TextVAlign::Bottom, FontWeight::Normal),
                    );
                }
            }
        }
    }
}

/// Internal sample point along a sounding paired with its lifted parcel temperature
/// and virtual temperatures (equal to dry temperatures when moisture data is absent).
#[derive(Debug, Clone, Copy)]
struct BuoyancySample {
    p: f64,
    t_env: f64,
    t_parcel: f64,
    tv_env: f64,
    tv_parcel: f64,
}

impl BuoyancySample {
    #[inline]
    fn buoyancy(&self) -> f64 {
        self.tv_parcel - self.tv_env
    }

    #[inline]
    fn lerp_lnp(a: Self, b: Self, f: f64) -> Self {
        let f = f.clamp(0.0, 1.0);
        let p = (a.p.ln() + f * (b.p.ln() - a.p.ln())).exp();
        Self {
            p,
            t_env: a.t_env + f * (b.t_env - a.t_env),
            t_parcel: a.t_parcel + f * (b.t_parcel - a.t_parcel),
            tv_env: a.tv_env + f * (b.tv_env - a.tv_env),
            tv_parcel: a.tv_parcel + f * (b.tv_parcel - a.tv_parcel),
        }
    }
}

/// Split environmental and parcel profiles into exact virtual-buoyancy zero-crossing bands,
/// emit CAPE/CIN `PatchSpec::Polygon` fills, and integrate CAPE and CIN (`J kg^-1`).
///
/// - LFC is identified at or above `p_lcl` (when supplied), preventing shallow dry
///   superadiabatic surface layers from being misclassified as LFC/CAPE.
/// - CAPE is integrated and shaded strictly between LFC and EL.
/// - CIN is integrated and shaded strictly from the surface to LFC (`0.0` with no
///   CIN shading when no LFC exists).
#[allow(clippy::too_many_arguments)]
fn compute_and_shade_cape_cin(
    ax: &mut AxesSpec,
    samples: &[BuoyancySample],
    p_lcl: Option<f64>,
    p_ref: f64,
    skew_deg: f64,
    shade_cape: bool,
    shade_cin: bool,
    cape_color: Color,
    cin_color: Color,
    cape_alpha: f32,
    cin_alpha: f32,
) -> (f64, f64, Option<f64>, Option<f64>) {
    if samples.len() < 2 {
        return (0.0, 0.0, None, None);
    }

    // Step 1: Ensure `p_lcl` appears explicitly as a vertex if it falls strictly inside a segment.
    let mut with_lcl: Vec<BuoyancySample> = Vec::with_capacity(samples.len() + 1);
    with_lcl.push(samples[0]);
    for win in samples.windows(2) {
        let a = win[0];
        let b = win[1];
        if let Some(pl) = p_lcl
            && a.p > pl + 1e-6
            && b.p < pl - 1e-6
        {
            let ua = a.p.ln();
            let ub = b.p.ln();
            if (ub - ua).abs() > 1e-12 {
                let f = (pl.ln() - ua) / (ub - ua);
                let mut mid = BuoyancySample::lerp_lnp(a, b, f);
                mid.p = pl;
                with_lcl.push(mid);
            }
        }
        with_lcl.push(b);
    }

    // Step 2: Build an augmented sample list with exact ln(p)-interpolated virtual-buoyancy zero crossings.
    let mut dense: Vec<BuoyancySample> = Vec::with_capacity(with_lcl.len() * 2);
    dense.push(with_lcl[0]);
    for win in with_lcl.windows(2) {
        let a = win[0];
        let b = win[1];
        let da = a.buoyancy();
        let db = b.buoyancy();
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let f = (da / (da - db)).clamp(0.0, 1.0);
            let mut cross = BuoyancySample::lerp_lnp(a, b, f);
            let tv_mid = 0.5 * (cross.tv_env + cross.tv_parcel);
            cross.tv_env = tv_mid;
            cross.tv_parcel = tv_mid;
            dense.push(cross);
        }
        dense.push(b);
    }

    // Determine LFC (first positive buoyancy at or above LCL) and EL (last/lowest pressure
    // with positive buoyancy at or above LCL).
    let lcl_bound = p_lcl.unwrap_or(f64::INFINITY);
    let mut lfc_p: Option<f64> = None;
    let mut el_p: Option<f64> = None;
    for win in dense.windows(2) {
        if win[0].p > lcl_bound + 1e-6 {
            continue;
        }
        let mid_diff = 0.5 * (win[0].buoyancy() + win[1].buoyancy());
        if mid_diff > 1e-9 {
            if lfc_p.is_none() {
                lfc_p = Some(win[0].p);
            }
            el_p = Some(win[1].p);
        }
    }

    // If no LFC exists (stable sounding), both CAPE and CIN are 0.0 and no buoyancy bands are shaded.
    let (Some(lfc), Some(el)) = (lfc_p, el_p) else {
        return (0.0, 0.0, None, None);
    };

    // Integrate CAPE (strictly between LFC and EL) & CIN (strictly between surface and LFC)
    // and collect contiguous positive/negative shading bands.
    let mut cape = 0.0_f64;
    let mut cin = 0.0_f64;

    let safe_cape_alpha = sanitize_alpha(cape_alpha, 0.24);
    let safe_cin_alpha = sanitize_alpha(cin_alpha, 0.22);

    let emit_band = |ax: &mut AxesSpec, band: &[BuoyancySample], is_positive: bool| {
        if band.len() < 2 || !(is_positive && shade_cape || !is_positive && shade_cin) {
            return;
        }
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(band.len() * 2);
        for s in band {
            let x_env = skew_x(s.t_env, s.p, p_ref, skew_deg);
            if x_env.is_finite() {
                pts.push([x_env, s.p]);
            }
        }
        for s in band.iter().rev() {
            let x_par = skew_x(s.t_parcel, s.p, p_ref, skew_deg);
            if x_par.is_finite() {
                pts.push([x_par, s.p]);
            }
        }
        if pts.len() >= 3 {
            let (facecolor, alpha) = if is_positive {
                (cape_color, safe_cape_alpha)
            } else {
                (cin_color, safe_cin_alpha)
            };
            ax.patches.push(PatchSpec::Polygon {
                points: pts,
                facecolor,
                edgecolor: None,
                edgewidth: 0.0,
                alpha,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }
    };

    let mut cur_band: Vec<BuoyancySample> = Vec::new();
    let mut cur_sign: Option<bool> = None; // Some(true) = CAPE, Some(false) = CIN

    for win in dense.windows(2) {
        let (a, b) = (win[0], win[1]);
        if a.p <= 0.0 || b.p <= 0.0 || b.p >= a.p {
            continue;
        }
        let d_lnp = (a.p / b.p).ln(); // > 0 on ascent
        let mean_diff = 0.5 * (a.buoyancy() + b.buoyancy());
        let energy = RD * mean_diff * d_lnp;

        let in_cape_layer = a.p <= lfc + 1e-6 && b.p >= el - 1e-6;
        let in_cin_layer = b.p >= lfc - 1e-6;

        let seg_sign = if mean_diff > 1e-9 && in_cape_layer {
            cape += energy;
            Some(true)
        } else if mean_diff < -1e-9 && in_cin_layer {
            cin += energy;
            Some(false)
        } else {
            None
        };

        if seg_sign != cur_sign {
            if let Some(pos) = cur_sign {
                emit_band(ax, &cur_band, pos);
            }
            cur_band.clear();
            cur_sign = seg_sign;
            if seg_sign.is_some() {
                cur_band.push(a);
                cur_band.push(b);
            }
        } else if seg_sign.is_some() {
            cur_band.push(b);
        }
    }

    if let Some(pos) = cur_sign {
        emit_band(ax, &cur_band, pos);
    }

    (cape.max(0.0), cin.min(0.0), lfc_p, el_p)
}

/// Plot an atmospheric radiosonde sounding (`pressure_hpa`, `temp_c`, optional
/// `dewpoint_c`) onto a Skew-T log-P [`AxesSpec`], with optional lifted parcel
/// profile, LCL marker, and CAPE/CIN buoyancy shading.
///
/// - Environmental temperature `T` is plotted in red.
/// - Dewpoint `Td` (when provided) is plotted in green/teal.
/// - Non-finite or non-positive pressure levels are skipped gracefully.
/// - Input levels are sorted internally from highest pressure (surface) to lowest
///   pressure (aloft) so curves and polygons never self-intersect.
pub fn apply_skewt_sounding(
    ax: &mut AxesSpec,
    pressure_hpa: &[f64],
    temp_c: &[f64],
    dewpoint_c: Option<&[f64]>,
    cfg: &SkewTSoundingConfig,
    theme: &Theme,
) -> Result<SkewTSoundingSummary, CoreError> {
    if pressure_hpa.len() != temp_c.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "skewt sounding: pressure_hpa.len() ({}) != temp_c.len() ({})",
            pressure_hpa.len(),
            temp_c.len()
        )));
    }
    if let Some(td) = dewpoint_c
        && td.len() != pressure_hpa.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "skewt sounding: dewpoint_c.len() ({}) != pressure_hpa.len() ({})",
            td.len(),
            pressure_hpa.len()
        )));
    }

    let (p_ref, skew_deg) = sanitize_skew_params(cfg.p_ref, cfg.skew_deg);
    let lw = positive_or(cfg.linewidth, 2.0);
    let parcel_lw = positive_or(cfg.parcel_linewidth, 1.4);

    let dark = is_dark_theme(theme);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let temp_col = theme_color(
        cfg.temp_color,
        dark,
        (0xf8, 0x71, 0x71),
        Color::from_srgb_u8(0xdc, 0x26, 0x26),
    );
    let td_col = theme_color(
        cfg.dewpoint_color,
        dark,
        (0x34, 0xd3, 0x99),
        Color::from_srgb_u8(0x05, 0x96, 0x69),
    );
    let parcel_col = theme_color(
        cfg.parcel_color,
        dark,
        (0xe5, 0xe7, 0xeb),
        Color::from_srgb_u8(0x1f, 0x29, 0x37),
    );
    let cape_col = theme_color(
        cfg.cape_color,
        dark,
        (0xf8, 0x71, 0x71),
        Color::from_srgb_u8(0xef, 0x44, 0x44),
    );
    let cin_col = theme_color(
        cfg.cin_color,
        dark,
        (0x60, 0xa5, 0xfa),
        Color::from_srgb_u8(0x3b, 0x82, 0xf6),
    );

    // Collect valid temperature levels sorted descending in pressure (surface -> top).
    let mut temp_levels: Vec<(f64, f64, Option<f64>)> = Vec::with_capacity(pressure_hpa.len());
    for i in 0..pressure_hpa.len() {
        let p = pressure_hpa[i];
        let t = temp_c[i];
        if !p.is_finite() || p <= 0.0 || !t.is_finite() || t <= -KELVIN_OFFSET {
            continue;
        }
        let td = dewpoint_c
            .and_then(|s| s.get(i).copied())
            .filter(|v| v.is_finite() && *v > -KELVIN_OFFSET);
        temp_levels.push((p, t, td));
    }

    if temp_levels.is_empty() {
        return Ok(SkewTSoundingSummary::default());
    }

    temp_levels.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    // Also collect all valid dewpoint levels (even at levels where T might be NaN).
    let mut td_levels: Vec<(f64, f64)> = Vec::new();
    if let Some(td_slice) = dewpoint_c {
        for (&p, &td) in pressure_hpa.iter().zip(td_slice.iter()) {
            if p.is_finite() && p > 0.0 && td.is_finite() && td > -KELVIN_OFFSET {
                td_levels.push((p, td));
            }
        }
        td_levels.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    let mut summary = SkewTSoundingSummary {
        n_valid_levels: temp_levels.len(),
        ..SkewTSoundingSummary::default()
    };

    // Optional parcel profile, LCL diagnostics, and CAPE/CIN shading.
    let need_parcel = cfg.show_parcel || cfg.shade_cape || cfg.shade_cin || cfg.show_lcl_marker;
    if need_parcel {
        let (p0, t0, td0) = temp_levels[0];
        let lcl_pair = td0.and_then(|td| lcl(p0, t0, td));
        if let Some((p_lcl, t_lcl)) = lcl_pair {
            summary.lcl_pressure_hpa = Some(p_lcl);
            summary.lcl_temp_c = Some(t_lcl);
        }

        // Build a smooth pressure grid merging sounding levels with dense log-P samples
        // and the exact LCL level so parcel curves and CAPE/CIN polygons stay smooth.
        let p_surface = temp_levels[0].0;
        let p_top_snd = temp_levels[temp_levels.len() - 1].0;
        let mut grid_p: Vec<f64> = temp_levels.iter().map(|&(p, _, _)| p).collect();
        if let Some((p_lcl, _)) = lcl_pair
            && p_lcl < p_surface
            && p_lcl > p_top_snd
        {
            grid_p.push(p_lcl);
        }
        if p_surface > p_top_snd * (1.0 + 1e-6) {
            let n_extra = 48usize;
            let u0 = p_surface.ln();
            let u1 = p_top_snd.ln();
            for i in 1..n_extra {
                let frac = (i as f64) / (n_extra as f64);
                grid_p.push((u0 + frac * (u1 - u0)).exp());
            }
        }
        grid_p.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        grid_p.dedup_by(|a, b| (*a - *b).abs() < 1e-5);

        let parcel_t = parcel_profile(&grid_p, t0, td0);

        // Interpolate environmental temperature (and dewpoint when supplied) in ln(p)
        // onto grid_p, computing virtual temperatures for accurate buoyancy integration.
        let use_virtual = !td_levels.is_empty() && td0.is_some();
        let parcel_r0 = td0
            .map(|td| mixing_ratio_from_e(saturation_vapor_pressure_hpa(td.min(t0)), p0))
            .unwrap_or(0.0);
        let p_lcl_opt = lcl_pair.map(|(p_lcl, _)| p_lcl);

        let mut buoyancy_samples = Vec::with_capacity(grid_p.len());
        let mut env_idx = 0usize;
        let mut td_idx = 0usize;
        for (&p, &tp) in grid_p.iter().zip(parcel_t.iter()) {
            if !tp.is_finite() {
                continue;
            }
            let te = interp_logp(&temp_levels, &mut env_idx, p, |&(lp, lt, _)| (lp, lt));

            let (tv_env, tv_parcel) = if use_virtual {
                let env_r = if td_levels.len() >= 2
                    && p <= td_levels[0].0 + 1e-6
                    && p >= td_levels[td_levels.len() - 1].0 - 1e-6
                {
                    let tde = interp_logp(&td_levels, &mut td_idx, p, |&pair| pair);
                    mixing_ratio_from_e(saturation_vapor_pressure_hpa(tde.min(te)), p)
                } else if td_levels.len() == 1 && (td_levels[0].0 - p).abs() < 1e-6 {
                    mixing_ratio_from_e(saturation_vapor_pressure_hpa(td_levels[0].1.min(te)), p)
                } else {
                    0.0
                };

                let parcel_rs = mixing_ratio_from_e(saturation_vapor_pressure_hpa(tp), p);
                let parcel_r = match p_lcl_opt {
                    Some(p_lcl) if p < p_lcl => parcel_rs,
                    _ => parcel_r0.min(parcel_rs),
                };

                (virtual_temp_c(te, env_r), virtual_temp_c(tp, parcel_r))
            } else {
                (te, tp)
            };

            buoyancy_samples.push(BuoyancySample {
                p,
                t_env: te,
                t_parcel: tp,
                tv_env,
                tv_parcel,
            });
        }

        let (cape, cin, lfc_p, el_p) = compute_and_shade_cape_cin(
            ax,
            &buoyancy_samples,
            p_lcl_opt,
            p_ref,
            skew_deg,
            cfg.shade_cape,
            cfg.shade_cin,
            cape_col,
            cin_col,
            cfg.cape_alpha,
            cfg.cin_alpha,
        );
        summary.cape_j_kg = cape;
        summary.cin_j_kg = cin;
        summary.lfc_pressure_hpa = lfc_p;
        summary.el_pressure_hpa = el_p;

        if cfg.show_parcel && buoyancy_samples.len() >= 2 {
            emit_skew_profile(
                ax,
                buoyancy_samples.iter().map(|s| (s.p, s.t_parcel)),
                p_ref,
                skew_deg,
                cfg.show_legend.then(|| cfg.parcel_label.clone()),
                StrokeSpec::new(parcel_col, parcel_lw, LineStyle::Dashed, 0.9, cfg.zorder),
            );
        }

        if cfg.show_lcl_marker
            && let Some((p_lcl, t_lcl)) = lcl_pair
        {
            let lx = skew_x(t_lcl, p_lcl, p_ref, skew_deg);
            if lx.is_finite() {
                push_scatter(
                    ax,
                    vec![lx],
                    vec![p_lcl],
                    vec![34.0],
                    None,
                    ScatterStyle {
                        color: parcel_col,
                        marker: MarkerShape::Diamond,
                        edgecolor: Some(bg),
                        edgewidth: 1.0,
                        alpha: 1.0,
                        zorder: cfg.zorder + 4,
                    },
                );
                push_inline_label(
                    ax,
                    format!("LCL ({} hPa)", fmt_compact_num(p_lcl, 2)),
                    [lx + 2.2, p_lcl],
                    parcel_col,
                    bg,
                    7.5,
                    (TextAlign::Left, TextVAlign::Center, FontWeight::Bold),
                );
            }
        }
    }

    // Plot dewpoint (Td, green/teal) and environmental temperature (T, red) profiles.
    emit_skew_profile(
        ax,
        td_levels.iter().copied(),
        p_ref,
        skew_deg,
        cfg.show_legend.then(|| cfg.dewpoint_label.clone()),
        StrokeSpec::solid(td_col, lw, 1.0, cfg.zorder + 1),
    );
    emit_skew_profile(
        ax,
        temp_levels.iter().map(|&(p, t, _)| (p, t)),
        p_ref,
        skew_deg,
        cfg.show_legend.then(|| cfg.temp_label.clone()),
        StrokeSpec::solid(temp_col, lw, 1.0, cfg.zorder + 2),
    );

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sci_proj::test_axes as make_axes;
    use crate::spec::SeriesSpec;

    #[test]
    fn bolton_saturation_vapor_pressure_and_inverse() {
        // Exact anchor at 0 °C: 6.112 hPa.
        assert!((saturation_vapor_pressure_hpa(0.0) - 6.112).abs() < 1e-12);
        // Standard meteorological checkpoints from Bolton (1980) Eq. (10).
        let es20 = saturation_vapor_pressure_hpa(20.0);
        assert!((es20 - 23.369_47).abs() < 1e-4, "got {es20}");
        let es_m40 = saturation_vapor_pressure_hpa(-40.0);
        assert!((es_m40 - 0.189_576).abs() < 1e-4, "got {es_m40}");

        // Strict monotonicity and round-trip inversion.
        let mut prev = 0.0;
        for t in (-60..=45).step_by(5) {
            let tc = t as f64;
            let es = saturation_vapor_pressure_hpa(tc);
            assert!(es > prev, "e_s must increase with T at {tc} °C");
            prev = es;
            let td = dewpoint_from_vapor_pressure_c(es);
            assert!((td - tc).abs() < 1e-9, "round-trip failed at {tc}: {td}");
        }

        // Non-finite and unphysical inputs produce NaN without panicking.
        assert!(saturation_vapor_pressure_hpa(f64::NAN).is_nan());
        assert!(saturation_vapor_pressure_hpa(-250.0).is_nan());
        assert!(dewpoint_from_vapor_pressure_c(0.0).is_nan());
        assert!(dewpoint_from_vapor_pressure_c(-5.0).is_nan());
    }

    #[test]
    fn mixing_ratio_temp_round_trips_bolton() {
        for &w in &[0.4, 2.0, 10.0, 24.0] {
            for &p in &[1000.0, 850.0, 500.0] {
                let tc = mixing_ratio_temp_c(w, p);
                assert!(tc.is_finite());
                let es = saturation_vapor_pressure_hpa(tc);
                let w_back = 1e3 * EPSILON * es / (p - es);
                assert!(
                    (w_back - w).abs() < 1e-8,
                    "mixing ratio mismatch for w={w}, p={p}: got {w_back}"
                );
            }
            // Lower pressure at fixed mixing ratio yields colder temperature.
            assert!(mixing_ratio_temp_c(w, 500.0) < mixing_ratio_temp_c(w, 1000.0));
        }

        assert!(mixing_ratio_temp_c(0.0, 1000.0).is_nan());
        assert!(mixing_ratio_temp_c(10.0, 0.0).is_nan());
        assert!(mixing_ratio_temp_c(f64::NAN, 1000.0).is_nan());
    }

    #[test]
    fn skew_x_geometry_and_inverse() {
        // Identity at p == p_ref and when skew_deg == 0.
        assert!((skew_x(15.0, 1000.0, 1000.0, 45.0) - 15.0).abs() < 1e-12);
        assert!((skew_x(15.0, 500.0, 1000.0, 0.0) - 15.0).abs() < 1e-12);

        // Ascending (lower pressure) shifts x to the right for positive skew_deg.
        let x500 = skew_x(0.0, 500.0, 1000.0, 45.0);
        let x200 = skew_x(0.0, 200.0, 1000.0, 45.0);
        assert!(x500 > 0.0);
        assert!(x200 > x500);

        // Exact inverse.
        let t_back = inv_skew_x(x200, 200.0, 1000.0, 45.0);
        assert!(t_back.abs() < 1e-12);

        // Invalid inputs return NaN safely.
        assert!(skew_x(10.0, 0.0, 1000.0, 45.0).is_nan());
        assert!(skew_x(10.0, 500.0, -1.0, 45.0).is_nan());
        assert!(skew_x(f64::NAN, 500.0, 1000.0, 45.0).is_nan());
    }

    #[test]
    fn dry_adiabat_poisson_and_monotonicity() {
        assert!((dry_adiabat_temp_c(20.0, 1000.0) - 20.0).abs() < 1e-12);

        let expected_500 = (20.0 + KELVIN_OFFSET) * 0.5_f64.powf(0.2854) - KELVIN_OFFSET;
        assert!((dry_adiabat_temp_c(20.0, 500.0) - expected_500).abs() < 1e-12);

        // Strict decrease with decreasing pressure.
        let pressures = [1050.0, 1000.0, 850.0, 700.0, 500.0, 300.0, 100.0];
        for win in pressures.windows(2) {
            let t_lo = dry_adiabat_temp_c(25.0, win[0]);
            let t_hi = dry_adiabat_temp_c(25.0, win[1]);
            assert!(t_hi < t_lo, "dry adiabat must cool on ascent");
            assert!((potential_temp_c(t_hi, win[1]) - 25.0).abs() < 1e-10);
        }

        assert!(dry_adiabat_temp_c(20.0, 0.0).is_nan());
        assert!(dry_adiabat_temp_c(-300.0, 500.0).is_nan());
    }

    #[test]
    fn moist_adiabat_rk4_monotonicity_and_accuracy() {
        let prof = moist_adiabat_profile(20.0, 1000.0, 100.0, 80);
        assert_eq!(prof.len(), 81);
        assert!((prof[0].0 - 1000.0).abs() < 1e-12);
        assert!((prof[0].1 - 20.0).abs() < 1e-12);
        assert!((prof[80].0 - 100.0).abs() < 1e-12);

        // Strict monotonicity: pressure and temperature both strictly decrease on ascent.
        for win in prof.windows(2) {
            assert!(win[1].0 < win[0].0, "pressure must decrease on ascent");
            assert!(
                win[1].1 < win[0].1,
                "moist adiabat temperature must decrease on ascent"
            );
        }

        // Moist adiabat stays strictly warmer than the dry adiabat from the same anchor
        // because of latent heat release.
        for &(p, t_moist) in prof.iter().skip(1) {
            let t_dry = dry_adiabat_temp_c(20.0, p);
            assert!(
                t_moist > t_dry,
                "moist adiabat ({t_moist:.2} °C) must be warmer than dry ({t_dry:.2} °C) at {p:.1} hPa"
            );
        }

        // RK4 convergence check: 40 steps vs 400 steps agrees to < 1e-4 °C at 100 hPa.
        let coarse = moist_adiabat_profile(20.0, 1000.0, 100.0, 40);
        let fine = moist_adiabat_profile(20.0, 1000.0, 100.0, 400);
        let diff = (coarse.last().unwrap().1 - fine.last().unwrap().1).abs();
        assert!(diff < 1e-4, "RK4 convergence diff too large: {diff}");

        // Downward integration warms monotonically.
        let down = moist_adiabat_profile(20.0, 1000.0, 1050.0, 10);
        assert_eq!(down.len(), 11);
        assert!(down.last().unwrap().1 > 20.0);

        // Graceful handling of edge cases.
        assert!(moist_adiabat_profile(f64::NAN, 1000.0, 100.0, 20).is_empty());
        assert!(moist_adiabat_profile(20.0, -10.0, 100.0, 20).is_empty());
        assert_eq!(moist_adiabat_profile(20.0, 1000.0, 100.0, 0).len(), 1);
    }

    #[test]
    fn lcl_and_parcel_profile_physics() {
        // Saturated parcel has LCL at the starting level.
        let (p_sat, t_sat) = lcl(1000.0, 20.0, 20.0).unwrap();
        assert!((p_sat - 1000.0).abs() < 1e-9);
        assert!((t_sat - 20.0).abs() < 1e-9);

        // Unsaturated parcel (T=25 °C, Td=15 °C at 1000 hPa) lifts to ~863 hPa, ~12.7 °C.
        let (p_lcl, t_lcl) = lcl(1000.0, 25.0, 15.0).unwrap();
        assert!(p_lcl > 855.0 && p_lcl < 872.0, "got p_lcl={p_lcl}");
        assert!(t_lcl > 12.0 && t_lcl < 13.5, "got t_lcl={t_lcl}");

        // Parcel profile follows dry adiabat below LCL and stays warmer than dry adiabat above LCL.
        let p = [1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0];
        let prof = parcel_profile(&p, 25.0, Some(15.0));
        assert_eq!(prof.len(), p.len());
        assert!((prof[0] - 25.0).abs() < 1e-9);
        let dry_925 = dry_adiabat_temp_c(25.0, 925.0);
        assert!((prof[1] - dry_925).abs() < 1e-9);
        let dry_500 = dry_adiabat_temp_c(25.0, 500.0);
        assert!(prof[4] > dry_500 + 10.0);
    }

    #[test]
    fn apply_skewt_grid_emits_inverted_log_p_and_reference_curves() {
        let mut ax = make_axes();
        let cfg = SkewTConfig::default();
        let theme = Theme::ultraplot();

        apply_skewt_grid(&mut ax, &cfg, &theme);

        assert_eq!(ax.config.yscale, ScaleKind::Log { base: 10.0 });
        assert_eq!(ax.config.ylim, Some((100.0, 1050.0)));
        assert!(ax.config.invert_y);
        assert_eq!(ax.config.xlim, Some((-40.0, 50.0)));
        assert_eq!(ax.config.xlabel.as_deref(), Some("Temperature ($T$, °C)"));
        assert_eq!(ax.config.ylabel.as_deref(), Some("Pressure ($p$, hPa)"));

        // Emitted isobars, isotherms, dry adiabats, moist adiabats, and mixing ratio lines.
        assert!(ax.series.len() > 40, "got {} series", ax.series.len());
        assert!(!ax.annotations.is_empty());

        // Verify no circular/middle dots anywhere in labels or annotations.
        for ann in &ax.annotations {
            assert!(!ann.text.contains('·') && !ann.text.contains('•') && !ann.text.contains('●'));
        }
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn apply_skewt_sounding_emits_profiles_and_cape_cin_shading() {
        let mut ax = make_axes();
        let grid_cfg = SkewTConfig::default();
        let theme = Theme::ultraplot();
        apply_skewt_grid(&mut ax, &grid_cfg, &theme);

        let n_grid_series = ax.series.len();

        // Classic unstable convective sounding with boundary-layer cap (CIN) and deep CAPE.
        let p = [
            1000.0, 950.0, 900.0, 850.0, 700.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0,
        ];
        let t = [
            30.0, 26.5, 25.0, 21.0, 8.0, -12.0, -24.0, -40.0, -50.0, -58.0, -60.0, -58.0,
        ];
        let td = [
            22.0, 20.0, 17.0, 12.0, 0.0, -22.0, -34.0, -50.0, -60.0, -68.0, -72.0, -74.0,
        ];

        let mut scfg = SkewTSoundingConfig::from_grid(&grid_cfg);
        scfg.show_parcel = true;
        scfg.shade_cape = true;
        scfg.shade_cin = true;
        scfg.show_lcl_marker = true;

        let summary = apply_skewt_sounding(&mut ax, &p, &t, Some(&td), &scfg, &theme).unwrap();

        assert_eq!(summary.n_valid_levels, p.len());
        assert!(
            summary.cape_j_kg > 500.0,
            "expected strong CAPE, got {}",
            summary.cape_j_kg
        );
        assert!(
            summary.cin_j_kg <= 0.0,
            "CIN must be <= 0, got {}",
            summary.cin_j_kg
        );
        assert!(summary.lcl_pressure_hpa.is_some());
        assert!(summary.lfc_pressure_hpa.is_some());
        assert!(summary.el_pressure_hpa.is_some());

        // Sounding added parcel, Td, T, and LCL marker series.
        assert_eq!(ax.series.len(), n_grid_series + 4);
        // At least one CAPE/CIN polygon patch emitted.
        assert!(
            ax.patches
                .iter()
                .any(|patch| matches!(patch, PatchSpec::Polygon { .. })),
            "expected CAPE/CIN Polygon patches"
        );
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn apply_skewt_sounding_handles_errors_and_invalid_values() {
        let mut ax = make_axes();
        let cfg = SkewTSoundingConfig::default();
        let theme = Theme::ultraplot();

        // Mismatched lengths return DataLengthMismatch.
        let err = apply_skewt_sounding(&mut ax, &[1000.0, 850.0], &[20.0], None, &cfg, &theme);
        assert!(matches!(err, Err(CoreError::DataLengthMismatch(_))));

        let err_td = apply_skewt_sounding(
            &mut ax,
            &[1000.0, 850.0],
            &[20.0, 10.0],
            Some(&[15.0]),
            &cfg,
            &theme,
        );
        assert!(matches!(err_td, Err(CoreError::DataLengthMismatch(_))));

        // Empty and NaN/Inf inputs succeed without panicking.
        let empty = apply_skewt_sounding(&mut ax, &[], &[], None, &cfg, &theme).unwrap();
        assert_eq!(empty.n_valid_levels, 0);

        let dirty = apply_skewt_sounding(
            &mut ax,
            &[f64::NAN, -10.0, 1000.0, f64::INFINITY, 500.0],
            &[10.0, 10.0, 20.0, 0.0, -15.0],
            Some(&[f64::NAN, 5.0, 12.0, 0.0, -25.0]),
            &cfg,
            &theme,
        )
        .unwrap();
        assert_eq!(dirty.n_valid_levels, 2);
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn dewpoint_rejects_unphysical_vapor_pressure() {
        assert!(dewpoint_from_vapor_pressure_c(3.0e8).is_nan());
        assert!(dewpoint_from_vapor_pressure_c(1.0e10).is_nan());
    }

    #[test]
    fn moist_adiabat_bolton_ode_and_physical_bounds() {
        // Bolton Lv(T) + (1 + rs/eps) + cp_v*rs avoids the +0.83 C / +1.49 C warm bias.
        let prof30 = moist_adiabat_profile(30.0, 1000.0, 200.0, 80);
        let t200_30 = prof30.last().unwrap().1;
        assert!(
            (t200_30 - (-32.59)).abs() < 0.15,
            "expected ~-32.59 C at 200 hPa for 30 C adiabat, got {t200_30}"
        );
        let prof40 = moist_adiabat_profile(40.0, 1000.0, 200.0, 80);
        let t200_40 = prof40.last().unwrap().1;
        assert!(
            (t200_40 - (-6.25)).abs() < 0.25,
            "expected ~-6.25 C at 200 hPa for 40 C adiabat, got {t200_40}"
        );

        // Single-step extreme ascent must sub-step and never march below absolute zero.
        let extreme = moist_adiabat_profile(-200.0, 1000.0, 1e-2, 1);
        assert!(!extreme.is_empty());
        for &(_, tc) in &extreme {
            assert!(
                tc > -KELVIN_OFFSET,
                "moist_adiabat_profile went below 0 K: {tc} C"
            );
        }

        // NaN must propagate instead of being clamped to 1 K.
        assert!(moist_lapse_dt_dlnp(f64::NAN, 500.0).is_nan());
        assert!(moist_lapse_dt_dlnp(-280.0, 500.0).is_nan());
    }

    #[test]
    fn moist_adiabat_anchor_consistent_when_1000_outside_domain() {
        let theme = Theme::ultraplot();

        let make_single_moist = |p_bottom: f64, p_top: f64| {
            let mut ax = make_axes();
            let cfg = SkewTConfig {
                p_bottom,
                p_top,
                show_isobars: false,
                show_isotherms: false,
                show_dry_adiabats: false,
                show_moist_adiabats: true,
                show_mixing_ratios: false,
                show_labels: false,
                moist_adiabats: vec![20.0],
                tlim: (-80.0, 80.0),
                ..SkewTConfig::default()
            };
            apply_skewt_grid(&mut ax, &cfg, &theme);
            ax
        };

        let ax_full = make_single_moist(1050.0, 100.0);
        let ax_upper = make_single_moist(700.0, 100.0);

        let sample_t_at = |ax: &AxesSpec, p_target: f64| -> f64 {
            let SeriesSpec::Line { x, y, .. } = &ax.series[0] else {
                panic!("expected moist adiabat line");
            };
            for i in 0..y.len() - 1 {
                if (y[i] >= p_target && y[i + 1] <= p_target)
                    || (y[i] <= p_target && y[i + 1] >= p_target)
                {
                    let f = (p_target.ln() - y[i].ln()) / (y[i + 1].ln() - y[i].ln());
                    let x_interp = x[i] + f * (x[i + 1] - x[i]);
                    return inv_skew_x(x_interp, p_target, P0_HPA, 45.0);
                }
            }
            panic!("pressure {p_target} not found in curve");
        };

        let t_full_500 = sample_t_at(&ax_full, 500.0);
        let t_upper_500 = sample_t_at(&ax_upper, 500.0);
        assert!(
            (t_full_500 - t_upper_500).abs() < 0.05,
            "high-elevation moist adiabat shifted: full={t_full_500}, upper={t_upper_500}"
        );
    }

    #[test]
    fn cape_cin_bounds_stable_superadiabatic_and_virtual_temp() {
        let theme = Theme::ultraplot();

        // 1. Completely stable isothermal sounding: CAPE == 0, CIN == 0, no CIN shading polygon!
        let mut ax_stable = make_axes();
        let p_st = [1000.0, 850.0, 700.0, 500.0, 300.0, 200.0];
        let t_st = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
        let td_st = [0.0, -5.0, -10.0, -15.0, -25.0, -35.0];
        let scfg = SkewTSoundingConfig {
            show_parcel: true,
            shade_cape: true,
            shade_cin: true,
            show_lcl_marker: true,
            ..SkewTSoundingConfig::default()
        };
        let sum_st =
            apply_skewt_sounding(&mut ax_stable, &p_st, &t_st, Some(&td_st), &scfg, &theme)
                .unwrap();
        assert_eq!(sum_st.cape_j_kg, 0.0);
        assert_eq!(sum_st.cin_j_kg, 0.0);
        assert_eq!(sum_st.lfc_pressure_hpa, None);
        assert_eq!(sum_st.el_pressure_hpa, None);
        assert!(
            ax_stable.patches.is_empty(),
            "stable sounding must not emit spurious CIN shading"
        );

        // 2. Daytime sounding with shallow superadiabatic surface layer below LCL + cap + deep CAPE.
        // Surface T=32, Td=18 -> LCL ~ 825 hPa; env cools faster than dry adiabat 1000->960 (shallow
        // positive buoyancy below LCL), then strong cap at 900-820 hPa, then cold aloft.
        let mut ax_sup = make_axes();
        let p_sup = [1000.0, 960.0, 900.0, 840.0, 750.0, 500.0, 300.0, 200.0];
        let t_sup = [32.0, 26.0, 25.0, 21.0, 12.0, -14.0, -40.0, -58.0];
        let td_sup = [18.0, 15.0, 12.0, 10.0, 2.0, -24.0, -50.0, -68.0];
        let sum_sup =
            apply_skewt_sounding(&mut ax_sup, &p_sup, &t_sup, Some(&td_sup), &scfg, &theme)
                .unwrap();
        let p_lcl = sum_sup.lcl_pressure_hpa.expect("LCL present");
        let p_lfc = sum_sup.lfc_pressure_hpa.expect("LFC present");
        assert!(
            p_lfc <= p_lcl + 1e-6,
            "LFC ({p_lfc} hPa) must be at or above LCL ({p_lcl} hPa), not in sub-LCL superadiabatic layer"
        );
        assert!(
            sum_sup.cin_j_kg < 0.0,
            "cap below LFC must produce negative CIN"
        );
        assert!(
            sum_sup.cape_j_kg > 500.0,
            "expected substantial CAPE above LFC"
        );

        // 3. Virtual temperature correction increases CAPE in a humid boundary layer compared to
        //    integrating dry temperature differences alone.
        let p_hum = [1000.0, 900.0, 800.0, 700.0, 500.0, 300.0, 200.0];
        let t_hum = [30.0, 23.0, 16.0, 9.0, -10.0, -38.0, -56.0];
        let td_hum = [24.0, 14.0, 6.0, -2.0, -24.0, -52.0, -70.0];
        let mut ax_hum = make_axes();
        let sum_hum =
            apply_skewt_sounding(&mut ax_hum, &p_hum, &t_hum, Some(&td_hum), &scfg, &theme)
                .unwrap();
        // Compare against manual dry-only CAPE on the same sounding levels/parcel.
        let parcel_dry = parcel_profile(&p_hum, t_hum[0], Some(td_hum[0]));
        let mut dry_samples = Vec::new();
        for i in 0..p_hum.len() {
            dry_samples.push(BuoyancySample {
                p: p_hum[i],
                t_env: t_hum[i],
                t_parcel: parcel_dry[i],
                tv_env: t_hum[i],
                tv_parcel: parcel_dry[i],
            });
        }
        let mut ax_dry = make_axes();
        let (dry_cape, _, _, _) = compute_and_shade_cape_cin(
            &mut ax_dry,
            &dry_samples,
            sum_hum.lcl_pressure_hpa,
            P0_HPA,
            45.0,
            false,
            false,
            Color::BLACK,
            Color::BLACK,
            0.2,
            0.2,
        );
        assert!(
            sum_hum.cape_j_kg > dry_cape + 100.0,
            "virtual temperature correction should raise humid CAPE: tv_cape={}, dry_cape={dry_cape}",
            sum_hum.cape_j_kg
        );
    }
}
