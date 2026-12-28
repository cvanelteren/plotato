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
pub(super) fn mixing_ratio_from_e(e_hpa: f64, p_hpa: f64) -> f64 {
    if !e_hpa.is_finite() || !p_hpa.is_finite() || p_hpa <= 0.0 || e_hpa <= 0.0 {
        return 0.0;
    }
    let denom = (p_hpa - e_hpa).max(1e-3 * p_hpa);
    (EPSILON * e_hpa / denom).clamp(0.0, 1.0)
}

/// Virtual temperature in °C from temperature `temp_c` and mixing ratio `r` (`kg kg^-1`):
/// `Tv_K = T_K * (1 + r / EPSILON) / (1 + r)`.
#[inline]
pub(super) fn virtual_temp_c(temp_c: f64, r: f64) -> f64 {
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
pub(super) const MAX_SKEW_DEG: f64 = 80.0;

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
pub(super) fn moist_lapse_dt_dlnp(temp_c: f64, p_hpa: f64) -> f64 {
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
