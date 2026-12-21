//! Classic pseudocylindrical and modified-azimuthal world map projections.
//!
//! All projections operate on the unit sphere (`R = 1`), taking `(lon_deg, lat_deg)`
//! in degrees for forward transforms (`Option<[f64; 2]>`) and returning `(lon_deg, lat_deg)`
//! in degrees for inverse transforms (`Option<(f64, f64)>`).
//!
//! Implemented projections:
//! 1. Natural Earth (Šavrič et al. 2011)
//! 2. Natural Earth II (Šavrič et al. 2015)
//! 3. Wagner IV / Putniņš P2' (equal-area pseudocylindrical)
//! 4. Wagner VII / Hammer-Wagner (equal-area modified azimuthal)

use super::{dd_add, dd_div, dd_mul, dd_sqr, dd_sqrt, dd_sub, normalize_lon_keep_180, two_prod};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI};

// Šavrič, Jenny, Patterson, Petrovič & Hurni (2011) Natural Earth polynomial coefficients.
const NE_A0: f64 = 0.8707;
const NE_A1: f64 = -0.131979;
const NE_A2: f64 = -0.013791;
const NE_A3: f64 = 0.003971;
const NE_A4: f64 = -0.001529;

const NE_B0: f64 = 1.007226;
const NE_B1: f64 = 0.015085;
const NE_B2: f64 = -0.044475;
const NE_B3: f64 = 0.028874;
const NE_B4: f64 = -0.005916;

// Šavrič, Patterson & Jenny (2015) Natural Earth II polynomial coefficients.
const NE2_A0: f64 = 0.84719;
const NE2_A1: f64 = -0.13063;
const NE2_A2: f64 = -0.04515;
const NE2_A3: f64 = 0.05494;
const NE2_A4: f64 = -0.02326;
const NE2_A5: f64 = 0.00331;

const NE2_B0: f64 = 1.01183;
const NE2_B1: f64 = -0.02625;
const NE2_B2: f64 = 0.01926;
const NE2_B3: f64 = -0.00396;

// Wagner IV (Putniņš P2') exact equal-area constants on the unit sphere (2:1 aspect ratio).
// C_p = 2*pi/3 + sqrt(3)/2
const WAGNER4_CP: f64 = 2.960_420_506_177_634;
// C_y = 2 * sqrt(2 * sqrt(3) * pi / (4*pi + 3*sqrt(3)))
const WAGNER4_CY: f64 = 1.565_481_415_999_337_5;
// C_x = (sqrt(3) / pi) * C_y
const WAGNER4_CX: f64 = 0.863_095_139_886_257_7;
// sqrt(3)
const SQRT_3: f64 = 1.732_050_807_568_877_2;
// sin(pi/3) = sqrt(3)/2
const SIN_FRAC_PI_3: f64 = 0.866_025_403_784_438_6;
// Maximum |y| = C_y * sin(pi/3)
const WAGNER4_YMAX: f64 = 1.355_746_675_407_861;

// Wagner VII (Hammer-Wagner) exact equal-area constants on the unit sphere (2:1 central axes).
// m = sin(65 deg)
const WAGNER7_M: f64 = 0.906_307_787_036_649_9;
// C_x = sqrt(6 / cos(32.5 deg))
const WAGNER7_CX: f64 = 2.667_233_451_463_325_4;
// C_y = 3 / (m * C_x)
const WAGNER7_CY: f64 = 1.241_036_383_624_926_3;
// Maximum |y| attained at (lon = +/-180 deg, lat = +/-90 deg):
// C_y * sin(65 deg) * sqrt(2 / (1 + 0.5 * cos(65 deg)))
const WAGNER7_YMAX: f64 = 1.445_265_806_349_007_6;

/// Domain boundary tolerance used by inverse projections, matching `projections.rs`.
const DOMAIN_TOL: f64 = 1e-6;

/// Solves `eval_f(phi) = target_y` for an odd, strictly increasing smooth function on
/// `[-pi/2, pi/2]` using safeguarded Newton-Raphson with bracketed bisection fallback.
#[inline]
fn solve_odd_monotone_y(
    target_y: f64,
    y_max: f64,
    slope_at_zero: f64,
    eval_f: impl Fn(f64) -> f64,
    eval_df: impl Fn(f64) -> f64,
) -> f64 {
    if target_y == 0.0 {
        return 0.0;
    }
    let sign = target_y.signum();
    let abs_y = target_y.abs();
    if abs_y >= y_max {
        return sign * FRAC_PI_2;
    }

    let mut lo = 0.0_f64;
    let mut hi = FRAC_PI_2;
    let mut phi = (abs_y / slope_at_zero).clamp(lo, hi);

    for _ in 0..64 {
        let f = eval_f(phi) - abs_y;
        if f.abs() < 1e-15 {
            break;
        }
        if f < 0.0 {
            lo = phi;
        } else {
            hi = phi;
        }
        let df = eval_df(phi);
        let next = if df > 1e-12 {
            let cand = phi - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        let step = (next - phi).abs();
        phi = next;
        if step < 1e-14 || (hi - lo) < 1e-14 {
            break;
        }
    }

    sign * phi
}

// ---------------------------------------------------------------------------
// 1. Natural Earth (Šavrič et al. 2011)
// ---------------------------------------------------------------------------

#[inline]
fn ne_l(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    NE_A0 + p2 * (NE_A1 + p2 * (NE_A2 + p4 * p2 * (NE_A3 + p2 * NE_A4)))
}

#[inline]
fn ne_y(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    phi * (NE_B0 + p2 * (NE_B1 + p4 * (NE_B2 + p2 * (NE_B3 + p2 * NE_B4))))
}

#[inline]
fn ne_dy(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    NE_B0 + p2 * (3.0 * NE_B1 + p4 * (7.0 * NE_B2 + p2 * (9.0 * NE_B3 + 11.0 * p2 * NE_B4)))
}

/// Forward Natural Earth projection (Šavrič et al. 2011).
///
/// Maps `(lon_deg, lat_deg)` on the unit sphere to `[x, y]`, returning `None` for non-finite input.
pub fn natural_earth_forward(lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
    let phi = lat_deg.clamp(-90.0, 90.0).to_radians();
    Some([lon_rad * ne_l(phi), ne_y(phi)])
}

/// Inverse Natural Earth projection (Šavrič et al. 2011) via safeguarded Newton-Raphson.
///
/// Maps `[x, y]` back to `(lon_deg, lat_deg)`, returning `None` if non-finite or outside the map domain.
pub fn natural_earth_inverse(x: f64, y: f64) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let ymax = ne_y(FRAC_PI_2);
    if y.abs() > ymax + DOMAIN_TOL {
        return None;
    }
    let phi = solve_odd_monotone_y(y.clamp(-ymax, ymax), ymax, NE_B0, ne_y, ne_dy);
    let l = ne_l(phi);
    if l.abs() < 1e-12 {
        return None;
    }
    let lon_rad = x / l;
    if lon_rad.abs() > PI + DOMAIN_TOL {
        return None;
    }
    Some((
        normalize_lon_keep_180(lon_rad.clamp(-PI, PI).to_degrees()),
        phi.to_degrees(),
    ))
}

/// Projected `(xmin, xmax, ymin, ymax)` bounding box for the Natural Earth projection.
pub fn natural_earth_bounds() -> (f64, f64, f64, f64) {
    let xmax = PI * NE_A0;
    let ymax = ne_y(FRAC_PI_2);
    (-xmax, xmax, -ymax, ymax)
}

/// Closed counterclockwise boundary outline polygon `[x, y]` for the Natural Earth projection.
pub fn natural_earth_boundary() -> Vec<[f64; 2]> {
    pseudocylindrical_boundary(natural_earth_forward, false)
}

// ---------------------------------------------------------------------------
// 2. Natural Earth II (Šavrič et al. 2015)
// ---------------------------------------------------------------------------

#[inline]
fn ne2_l(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    let p12 = p4 * p4 * p4;
    NE2_A0 + p2 * NE2_A1 + p12 * (NE2_A2 + p2 * (NE2_A3 + p2 * (NE2_A4 + p2 * NE2_A5)))
}

#[inline]
fn ne2_y(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    phi * (NE2_B0 + p8 * (NE2_B1 + p2 * (NE2_B2 + p2 * NE2_B3)))
}

#[inline]
fn ne2_dy(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    NE2_B0 + p8 * (9.0 * NE2_B1 + p2 * (11.0 * NE2_B2 + 13.0 * p2 * NE2_B3))
}

/// Forward Natural Earth II projection (Šavrič et al. 2015).
///
/// Maps `(lon_deg, lat_deg)` on the unit sphere to `[x, y]`, returning `None` for non-finite input.
pub fn natural_earth2_forward(lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
    let phi = lat_deg.clamp(-90.0, 90.0).to_radians();
    Some([lon_rad * ne2_l(phi), ne2_y(phi)])
}

/// Inverse Natural Earth II projection (Šavrič et al. 2015) via safeguarded Newton-Raphson.
///
/// Maps `[x, y]` back to `(lon_deg, lat_deg)`, returning `None` if non-finite or outside the map domain.
pub fn natural_earth2_inverse(x: f64, y: f64) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let ymax = ne2_y(FRAC_PI_2);
    if y.abs() > ymax + DOMAIN_TOL {
        return None;
    }
    let phi = solve_odd_monotone_y(y.clamp(-ymax, ymax), ymax, NE2_B0, ne2_y, ne2_dy);
    let l = ne2_l(phi);
    if l.abs() < 1e-12 {
        return None;
    }
    let lon_rad = x / l;
    if lon_rad.abs() > PI + DOMAIN_TOL {
        return None;
    }
    Some((
        normalize_lon_keep_180(lon_rad.clamp(-PI, PI).to_degrees()),
        phi.to_degrees(),
    ))
}

/// Projected `(xmin, xmax, ymin, ymax)` bounding box for the Natural Earth II projection.
pub fn natural_earth2_bounds() -> (f64, f64, f64, f64) {
    let xmax = PI * NE2_A0;
    let ymax = ne2_y(FRAC_PI_2);
    (-xmax, xmax, -ymax, ymax)
}

/// Closed counterclockwise boundary outline polygon `[x, y]` for the Natural Earth II projection.
pub fn natural_earth2_boundary() -> Vec<[f64; 2]> {
    pseudocylindrical_boundary(natural_earth2_forward, false)
}

// ---------------------------------------------------------------------------
// 3. Wagner IV (Putniņš P2') — Equal-Area Pseudocylindrical
// ---------------------------------------------------------------------------

/// Solves `2 * theta + sin(2 * theta) = WAGNER4_CP * sin(phi)` for `theta in [-pi/3, pi/3]`.
#[inline]
fn wagner4_theta(phi: f64) -> f64 {
    if phi.abs() >= FRAC_PI_2 - 1e-15 {
        return phi.signum() * FRAC_PI_3;
    }
    let target = WAGNER4_CP * phi.sin();
    let mut theta = (2.0 / 3.0) * phi;
    for _ in 0..32 {
        let two_t = 2.0 * theta;
        let f = two_t + two_t.sin() - target;
        let df = 2.0 + 2.0 * two_t.cos();
        if df.abs() < 1e-14 {
            break;
        }
        let delta = f / df;
        theta = (theta - delta).clamp(-FRAC_PI_3, FRAC_PI_3);
        if delta.abs() < 1e-15 {
            break;
        }
    }
    theta
}

/// Forward Wagner IV (Putniņš P2') equal-area pseudocylindrical projection.
///
/// Maps `(lon_deg, lat_deg)` on the unit sphere to `[x, y]`, returning `None` for non-finite input.
pub fn wagner4_forward(lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
    let lat_clamped = lat_deg.clamp(-90.0, 90.0);
    if lat_clamped.abs() <= 45.0 {
        let phi = lat_clamped.to_radians();
        let theta = wagner4_theta(phi);
        return Some([WAGNER4_CX * lon_rad * theta.cos(), WAGNER4_CY * theta.sin()]);
    }

    // High-latitude branch: solve directly in terms of colatitude delta = pi/2 - |phi| and
    // eps = pi/3 - |theta| to avoid 1 - sin(|phi|) cancellation near the poles.
    let colat = (90.0 - lat_clamped.abs()).to_radians();
    let sin_half_colat = (0.5 * colat).sin();
    let rhs = 2.0 * WAGNER4_CP * sin_half_colat * sin_half_colat;
    let mut eps = rhs.min(FRAC_PI_3);
    for _ in 0..16 {
        let (s, c) = eps.sin_cos();
        // 2*eps - 0.5*sin(2*eps) + sqrt(3)*sin(eps)^2 = rhs
        let f = (2.0 * eps - s * c) + SQRT_3 * s * s - rhs;
        let df = 1.0 + 2.0 * s * s + 2.0 * SQRT_3 * s * c;
        let step = f / df;
        eps = (eps - step).clamp(0.0, FRAC_PI_3);
        if step.abs() <= 1e-16 * eps.max(1.0) {
            break;
        }
    }
    let (se, ce) = eps.sin_cos();
    let sin_half_eps = (0.5 * eps).sin();
    // sin(pi/3 - eps) = sin(pi/3) - (2*sin(pi/3)*sin(eps/2)^2 + 0.5*sin(eps))
    let delta_sin_theta = 2.0 * SIN_FRAC_PI_3 * sin_half_eps * sin_half_eps + 0.5 * se;
    let dd_sin_theta = dd_sub((SIN_FRAC_PI_3, 0.0), (delta_sin_theta, 0.0));
    let y = dd_mul((WAGNER4_CY, 0.0), dd_sin_theta)
        .0
        .copysign(lat_clamped);
    let cos_theta = 0.5 * ce + SIN_FRAC_PI_3 * se;
    Some([WAGNER4_CX * lon_rad * cos_theta, y])
}

/// Analytic inverse Wagner IV (Putniņš P2') equal-area projection.
///
/// Maps `[x, y]` back to `(lon_deg, lat_deg)`, returning `None` if non-finite or outside the map domain.
pub fn wagner4_inverse(x: f64, y: f64) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let abs_y = y.abs();
    if abs_y > WAGNER4_YMAX + DOMAIN_TOL {
        return None;
    }
    let abs_sin_theta = (abs_y / WAGNER4_CY).min(SIN_FRAC_PI_3);
    let cos_theta = (1.0 - abs_sin_theta * abs_sin_theta).max(0.0).sqrt();
    let lon_rad = x / (WAGNER4_CX * cos_theta);
    if lon_rad.abs() > PI + DOMAIN_TOL {
        return None;
    }
    let lat_deg = if abs_sin_theta <= 0.65 {
        let theta = abs_sin_theta.asin().copysign(y);
        let two_t = 2.0 * theta;
        let sin_phi = ((two_t + two_t.sin()) / WAGNER4_CP).clamp(-1.0, 1.0);
        sin_phi.asin().to_degrees()
    } else {
        // Recover eps = pi/3 - |theta| and colatitude without cancelling 1 - |sin(phi)|.
        let dd_ymax = two_prod(WAGNER4_CY, SIN_FRAC_PI_3);
        let delta_sin_theta = (dd_sub(dd_ymax, (abs_y, 0.0)).0 / WAGNER4_CY).max(0.0);
        let sin_eps = delta_sin_theta * (SIN_FRAC_PI_3 + abs_sin_theta)
            / (SIN_FRAC_PI_3 * cos_theta + 0.5 * abs_sin_theta);
        let eps = sin_eps.clamp(0.0, 1.0).asin();
        let (se, ce) = eps.sin_cos();
        let one_minus_sin_phi = ((2.0 * eps - se * ce) + SQRT_3 * se * se) / WAGNER4_CP;
        let colat = 2.0 * (0.5 * one_minus_sin_phi).clamp(0.0, 1.0).sqrt().asin();
        (90.0 - colat.to_degrees()).copysign(y)
    };
    Some((
        normalize_lon_keep_180(lon_rad.clamp(-PI, PI).to_degrees()),
        lat_deg,
    ))
}

/// Projected `(xmin, xmax, ymin, ymax)` bounding box for the Wagner IV projection.
pub fn wagner4_bounds() -> (f64, f64, f64, f64) {
    let xmax = WAGNER4_CX * PI;
    (-xmax, xmax, -WAGNER4_YMAX, WAGNER4_YMAX)
}

/// Closed counterclockwise boundary outline polygon `[x, y]` for the Wagner IV projection.
pub fn wagner4_boundary() -> Vec<[f64; 2]> {
    pseudocylindrical_boundary(wagner4_forward, false)
}

// ---------------------------------------------------------------------------
// 4. Wagner VII (Hammer-Wagner) — Equal-Area Modified Azimuthal
// ---------------------------------------------------------------------------

/// Forward Wagner VII (Hammer-Wagner) equal-area projection.
///
/// Maps `(lon_deg, lat_deg)` on the unit sphere to `[x, y]`, returning `None` for non-finite input.
pub fn wagner7_forward(lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
    let lat_clamped = lat_deg.clamp(-90.0, 90.0);
    let lam_third = lon_rad / 3.0;
    let (sin_l3, cos_l3) = lam_third.sin_cos();

    if lat_clamped.abs() <= 45.0 {
        let phi = lat_clamped.to_radians();
        let sin_psi = (WAGNER7_M * phi.sin()).clamp(-1.0, 1.0);
        let cos_psi = (1.0 - sin_psi * sin_psi).max(0.0).sqrt();
        let d = (2.0 / (1.0 + cos_psi * cos_l3).max(1e-12)).sqrt();
        return Some([WAGNER7_CX * d * cos_psi * sin_l3, WAGNER7_CY * d * sin_psi]);
    }

    // High-latitude branch: express sin(psi) = +-m * (1 - 2*sin(colat/2)^2) and propagate
    // in double-double precision so x and y round to within 0.5 ULP near the curved poles.
    let colat = (90.0 - lat_clamped.abs()).to_radians();
    let sin_half_colat = (0.5 * colat).sin();
    let dd_one_minus = dd_sub((1.0, 0.0), (2.0 * sin_half_colat * sin_half_colat, 0.0));
    let mut dd_sin_psi = dd_mul((WAGNER7_M, 0.0), dd_one_minus);
    if lat_clamped < 0.0 {
        dd_sin_psi = (-dd_sin_psi.0, -dd_sin_psi.1);
    }
    let dd_cos_psi = dd_sqrt(dd_sub((1.0, 0.0), dd_sqr(dd_sin_psi)));
    let dd_denom = dd_add((1.0, 0.0), dd_mul(dd_cos_psi, (cos_l3, 0.0)));
    let dd_d = dd_sqrt(dd_div((2.0, 0.0), dd_denom));
    let x = dd_mul(
        dd_mul((WAGNER7_CX, 0.0), dd_d),
        dd_mul(dd_cos_psi, (sin_l3, 0.0)),
    )
    .0;
    let y = dd_mul(dd_mul((WAGNER7_CY, 0.0), dd_d), dd_sin_psi).0;
    Some([x, y])
}

/// Analytic inverse Wagner VII (Hammer-Wagner) equal-area projection.
///
/// Maps `[x, y]` back to `(lon_deg, lat_deg)`, returning `None` if non-finite or outside
/// the exact curved map boundary.
pub fn wagner7_inverse(x: f64, y: f64) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let u = x / WAGNER7_CX;
    let v = y / WAGNER7_CY;
    let z2 = 1.0 - 0.25 * (u * u + v * v);
    if z2 <= 0.0 {
        return None;
    }
    let z = z2.sqrt();
    let sin_psi = v * z;
    if sin_psi.abs() > WAGNER7_M + DOMAIN_TOL {
        return None;
    }
    let lon_rad = 3.0 * (u * z).atan2(2.0 * z2 - 1.0);
    if lon_rad.abs() > PI + DOMAIN_TOL {
        return None;
    }
    let lat_deg = if sin_psi.abs() <= 0.65 * WAGNER7_M {
        (sin_psi / WAGNER7_M).clamp(-1.0, 1.0).asin().to_degrees()
    } else {
        // Compute m^2 - v^2 * z^2 in double-double precision to preserve near-pole colatitude.
        let dd_u = dd_div((x, 0.0), (WAGNER7_CX, 0.0));
        let dd_v = dd_div((y, 0.0), (WAGNER7_CY, 0.0));
        let dd_u2 = dd_sqr(dd_u);
        let dd_v2 = dd_sqr(dd_v);
        let dd_r2 = dd_add(dd_u2, dd_v2);
        let dd_z2 = dd_sub((1.0, 0.0), (0.25 * dd_r2.0, 0.25 * dd_r2.1));
        let dd_m2 = dd_sqr((WAGNER7_M, 0.0));
        let dd_sp2 = dd_mul(dd_v2, dd_z2);
        let diff = dd_sub(dd_m2, dd_sp2).0;
        // Values <= 1e-16 (~0.5 ULP of m^2) arise from f64 rounding of exact pole points.
        if diff <= 1e-16 {
            90.0_f64.copysign(y)
        } else {
            let one_minus_sin_phi = diff / (WAGNER7_M * (WAGNER7_M + sin_psi.abs()));
            let colat = 2.0 * (0.5 * one_minus_sin_phi).clamp(0.0, 1.0).sqrt().asin();
            (90.0 - colat.to_degrees()).copysign(y)
        }
    };
    Some((
        normalize_lon_keep_180(lon_rad.clamp(-PI, PI).to_degrees()),
        lat_deg,
    ))
}

/// Projected `(xmin, xmax, ymin, ymax)` bounding box for the Wagner VII projection.
pub fn wagner7_bounds() -> (f64, f64, f64, f64) {
    (-WAGNER7_CX, WAGNER7_CX, -WAGNER7_YMAX, WAGNER7_YMAX)
}

/// Closed counterclockwise boundary outline polygon `[x, y]` for the Wagner VII projection,
/// sampling both outer meridian limbs and the curved north and south pole arcs.
pub fn wagner7_boundary() -> Vec<[f64; 2]> {
    pseudocylindrical_boundary(wagner7_forward, true)
}

// ---------------------------------------------------------------------------
// Boundary polygon helper
// ---------------------------------------------------------------------------

/// Traces a closed counterclockwise map boundary polygon `[x, y]` for a global projection.
///
/// Always samples the east (`+180 deg`) and west (`-180 deg`) meridian limbs at 2-degree spacing.
/// When `curved_poles` is `true` (as in Wagner VII), also samples the north (`+90 deg`) and
/// south (`-90 deg`) pole arcs along longitude so curved polar edges are represented accurately.
pub fn pseudocylindrical_boundary<F>(forward: F, curved_poles: bool) -> Vec<[f64; 2]>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
{
    const LAT_STEPS: usize = 90; // 2-degree spacing
    const LON_STEPS: usize = 90; // 4-degree spacing along curved pole arcs
    let cap = if curved_poles {
        2 * (LAT_STEPS + LON_STEPS) + 2
    } else {
        2 * (LAT_STEPS + 1) + 1
    };
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(cap);
    let mut push_unique = |p: [f64; 2]| {
        if pts
            .last()
            .is_none_or(|last| (last[0] - p[0]).abs() > 1e-12 || (last[1] - p[1]).abs() > 1e-12)
        {
            pts.push(p);
        }
    };

    // East limb: lon = +180 deg, lat = -90 -> +90
    for i in 0..=LAT_STEPS {
        let lat = -90.0 + 180.0 * (i as f64) / (LAT_STEPS as f64);
        if let Some(p) = forward(180.0, lat) {
            push_unique(p);
        }
    }

    // North pole arc: lat = +90 deg, lon = +180 -> -180 (only needed if poles curve)
    if curved_poles {
        for i in 1..LON_STEPS {
            let lon = 180.0 - 360.0 * (i as f64) / (LON_STEPS as f64);
            if let Some(p) = forward(lon, 90.0) {
                push_unique(p);
            }
        }
    }

    // West limb: lon = -180 deg, lat = +90 -> -90
    for i in 0..=LAT_STEPS {
        let lat = 90.0 - 180.0 * (i as f64) / (LAT_STEPS as f64);
        if let Some(p) = forward(-180.0, lat) {
            push_unique(p);
        }
    }

    // South pole arc: lat = -90 deg, lon = -180 -> +180 (only needed if poles curve)
    if curved_poles {
        for i in 1..LON_STEPS {
            let lon = -180.0 + 360.0 * (i as f64) / (LON_STEPS as f64);
            if let Some(p) = forward(lon, -90.0) {
                push_unique(p);
            }
        }
    }

    if let Some(&first) = pts.first()
        && let Some(last) = pts.last_mut()
    {
        if (last[0] - first[0]).abs() <= 1e-12 && (last[1] - first[1]).abs() <= 1e-12 {
            *last = first;
        } else {
            pts.push(first);
        }
    }
    pts
}

#[cfg(test)]
mod tests {
    use super::*;

    type ForwardFn = fn(f64, f64) -> Option<[f64; 2]>;
    type InverseFn = fn(f64, f64) -> Option<(f64, f64)>;
    type BoundsFn = fn() -> (f64, f64, f64, f64);
    type BoundaryFn = fn() -> Vec<[f64; 2]>;

    const ALL_PROJECTIONS: [(&str, ForwardFn, InverseFn, BoundsFn, BoundaryFn); 4] = [
        (
            "natural_earth",
            natural_earth_forward,
            natural_earth_inverse,
            natural_earth_bounds,
            natural_earth_boundary,
        ),
        (
            "natural_earth2",
            natural_earth2_forward,
            natural_earth2_inverse,
            natural_earth2_bounds,
            natural_earth2_boundary,
        ),
        (
            "wagner4",
            wagner4_forward,
            wagner4_inverse,
            wagner4_bounds,
            wagner4_boundary,
        ),
        (
            "wagner7",
            wagner7_forward,
            wagner7_inverse,
            wagner7_bounds,
            wagner7_boundary,
        ),
    ];

    fn shoelace_signed_area(poly: &[[f64; 2]]) -> f64 {
        let mut sum = 0.0;
        for w in poly.windows(2) {
            sum += w[0][0] * w[1][1] - w[1][0] * w[0][1];
        }
        0.5 * sum
    }

    #[test]
    fn roundtrip_grid_all_projections() {
        for (name, fwd, inv, _, _) in ALL_PROJECTIONS {
            let mut max_lon_err = 0.0_f64;
            let mut max_lat_err = 0.0_f64;
            for lat_i in -89..=89 {
                let lat = lat_i as f64;
                for lon_i in (-180..=180).step_by(5) {
                    let lon = lon_i as f64;
                    let [x, y] = fwd(lon, lat).unwrap_or_else(|| {
                        panic!("{name}: forward returned None at ({lon}, {lat})")
                    });
                    assert!(
                        x.is_finite() && y.is_finite(),
                        "{name}: non-finite forward output at ({lon}, {lat})"
                    );
                    let (lon2, lat2) = inv(x, y).unwrap_or_else(|| {
                        panic!("{name}: inverse returned None at ({x}, {y}) from ({lon}, {lat})")
                    });
                    let lon_err = (lon2 - lon).abs();
                    let lat_err = (lat2 - lat).abs();
                    max_lon_err = max_lon_err.max(lon_err);
                    max_lat_err = max_lat_err.max(lat_err);
                    assert!(
                        lon_err < 1e-7 && lat_err < 1e-7,
                        "{name}: roundtrip error ({lon_err:.3e}, {lat_err:.3e}) at ({lon}, {lat})"
                    );
                }
            }
            assert!(
                max_lon_err < 1e-7 && max_lat_err < 1e-7,
                "{name}: max roundtrip err ({max_lon_err:.3e}, {max_lat_err:.3e})"
            );
        }
    }

    #[test]
    fn pole_behavior_straight_pole_projections() {
        let straight_projs: [(&str, ForwardFn, InverseFn); 3] = [
            (
                "natural_earth",
                natural_earth_forward,
                natural_earth_inverse,
            ),
            (
                "natural_earth2",
                natural_earth2_forward,
                natural_earth2_inverse,
            ),
            ("wagner4", wagner4_forward, wagner4_inverse),
        ];

        for (name, fwd, inv) in straight_projs {
            let [x_n0, y_n0] = fwd(0.0, 90.0).expect("north pole center");
            let [x_n180, y_n180] = fwd(180.0, 90.0).expect("north pole east");
            let [x_nw180, y_nw180] = fwd(-180.0, 90.0).expect("north pole west");
            let [x_s180, y_s180] = fwd(180.0, -90.0).expect("south pole east");

            // Straight horizontal pole line with positive finite half-width.
            assert!(x_n0.abs() < 1e-14, "{name}: pole center x should be 0");
            assert!(x_n180 > 0.1, "{name}: pole line should have positive width");
            assert!((x_nw180 + x_n180).abs() < 1e-12, "{name}: pole x symmetry");
            assert!(
                (y_n180 - y_n0).abs() < 1e-12,
                "{name}: horizontal north pole"
            );
            assert!(
                (y_nw180 - y_n0).abs() < 1e-12,
                "{name}: horizontal north pole west"
            );
            assert!(
                (y_s180 + y_n0).abs() < 1e-12,
                "{name}: north/south pole symmetry"
            );
            assert!(
                (x_s180 - x_n180).abs() < 1e-12,
                "{name}: pole width symmetry"
            );

            // Inverse along both poles recovers lat = +/-90 and longitude.
            for &lat in &[-90.0, 90.0] {
                for &lon in &[-180.0, -90.0, 0.0, 45.0, 180.0] {
                    let [x, y] = fwd(lon, lat).expect("pole forward");
                    let (lon2, lat2) = inv(x, y).expect("pole inverse");
                    assert!(
                        (lat2 - lat).abs() < 1e-7,
                        "{name}: pole lat mismatch at ({lon}, {lat}): got {lat2}"
                    );
                    assert!(
                        (lon2 - lon).abs() < 1e-7,
                        "{name}: pole lon mismatch at ({lon}, {lat}): got {lon2}"
                    );
                }
            }
        }
    }

    #[test]
    fn pole_behavior_wagner7_curved_poles() {
        let [x0, y0] = wagner7_forward(0.0, 90.0).expect("wagner7 north pole center");
        let [x180, y180] = wagner7_forward(180.0, 90.0).expect("wagner7 north pole east");
        let [xm180, ym180] = wagner7_forward(-180.0, 90.0).expect("wagner7 north pole west");
        let [xs180, ys180] = wagner7_forward(180.0, -90.0).expect("wagner7 south pole east");

        assert!(x0.abs() < 1e-14);
        assert!(x180 > 1.0);
        assert!((xm180 + x180).abs() < 1e-12);
        assert!((ym180 - y180).abs() < 1e-12);
        assert!((ys180 + y180).abs() < 1e-12);
        assert!((xs180 - x180).abs() < 1e-12);
        // Pole curves outward toward higher |y| at +/-180 deg.
        assert!(
            y180 > y0 + 0.1,
            "wagner7 pole should curve outward: {y180} vs {y0}"
        );

        // Roundtrip along both curved poles.
        for &lat in &[-90.0, 90.0] {
            for &lon in &[-180.0, -120.0, -45.0, 0.0, 60.0, 180.0] {
                let [x, y] = wagner7_forward(lon, lat).expect("wagner7 pole fwd");
                let (lon2, lat2) = wagner7_inverse(x, y).expect("wagner7 pole inv");
                assert!((lat2 - lat).abs() < 1e-7, "lat mismatch: {lat2} vs {lat}");
                assert!((lon2 - lon).abs() < 1e-7, "lon mismatch: {lon2} vs {lon}");
            }
        }

        // Point above center of curved pole (y between y(0,90) and y(180,90)) must be rejected.
        assert!(wagner7_inverse(0.0, 0.5 * (y0 + y180)).is_none());
    }

    #[test]
    fn equal_area_jacobian_and_boundary_area() {
        let eps = 1e-6_f64;
        let d_rad = 2.0 * eps.to_radians();
        for (name, fwd, boundary_fn) in [
            (
                "wagner4",
                wagner4_forward as ForwardFn,
                wagner4_boundary as BoundaryFn,
            ),
            (
                "wagner7",
                wagner7_forward as ForwardFn,
                wagner7_boundary as BoundaryFn,
            ),
        ] {
            for &(lon, lat) in &[(0.0, 0.0), (60.0, 45.0), (-120.0, -60.0), (150.0, 75.0)] {
                let [x_e, y_e] = fwd(lon + eps, lat).expect("east");
                let [x_w, y_w] = fwd(lon - eps, lat).expect("west");
                let [x_n, y_n] = fwd(lon, lat + eps).expect("north");
                let [x_s, y_s] = fwd(lon, lat - eps).expect("south");
                let dx_dl = (x_e - x_w) / d_rad;
                let dy_dl = (y_e - y_w) / d_rad;
                let dx_dp = (x_n - x_s) / d_rad;
                let dy_dp = (y_n - y_s) / d_rad;
                let det = dx_dl * dy_dp - dx_dp * dy_dl;
                let expected = lat.to_radians().cos();
                assert!(
                    (det - expected).abs() < 1e-6,
                    "{name}: equal-area Jacobian mismatch at ({lon}, {lat}): {det} vs {expected}"
                );
            }

            // Total enclosed map area on the unit sphere equals 4*pi.
            let area = shoelace_signed_area(&boundary_fn());
            let expected_area = 4.0 * PI;
            assert!(
                (area - expected_area).abs() < 1e-2,
                "{name}: enclosed boundary area {area} should approximate 4*pi ({expected_area})"
            );
        }
    }

    #[test]
    fn reference_coordinates_match_published_values() {
        // Natural Earth (Šavrič et al. 2011)
        let [x, y] = natural_earth_forward(180.0, 0.0).expect("ne eq");
        assert!((x - 2.735_384_723_480_633).abs() < 1e-12);
        assert!(y.abs() < 1e-15);
        let [x, y] = natural_earth_forward(60.0, 45.0).expect("ne mid");
        assert!((x - 0.821_329_185_328_611).abs() < 1e-12);
        assert!((y - 0.793_051_394_412_529).abs() < 1e-12);

        // Natural Earth II (Šavrič et al. 2015)
        let [x, y] = natural_earth2_forward(180.0, 0.0).expect("ne2 eq");
        assert!((x - 2.661_525_880_194_737).abs() < 1e-12);
        assert!(y.abs() < 1e-15);
        let [x, y] = natural_earth2_forward(60.0, 45.0).expect("ne2 mid");
        assert!((x - 0.801_677_615_221_359).abs() < 1e-12);
        assert!((y - 0.792_884_091_377_324).abs() < 1e-12);

        // Wagner IV (Putniņš P2')
        let [x, y] = wagner4_forward(180.0, 0.0).expect("w4 eq");
        assert!((x - 2.711_493_350_815_722).abs() < 1e-12);
        assert!(y.abs() < 1e-15);
        let [x, y] = wagner4_forward(180.0, 90.0).expect("w4 pole");
        assert!((x - 1.355_746_675_407_861).abs() < 1e-12);
        assert!((y - 1.355_746_675_407_861).abs() < 1e-12);

        // Wagner VII (Hammer-Wagner, exact equal-area constants)
        let [x, y] = wagner7_forward(180.0, 0.0).expect("w7 eq");
        assert!((x - WAGNER7_CX).abs() < 1e-12);
        assert!(y.abs() < 1e-15);
        let [_, y_pole0] = wagner7_forward(0.0, 90.0).expect("w7 pole0");
        // Exact 2:1 ratio between equator and central meridian.
        assert!((x - 2.0 * y_pole0).abs() < 1e-12);
    }

    #[test]
    fn boundaries_closed_and_match_bounds() {
        for (name, _, _, bounds_fn, boundary_fn) in ALL_PROJECTIONS {
            let (xmin, xmax, ymin, ymax) = bounds_fn();
            let poly = boundary_fn();
            assert!(poly.len() >= 180, "{name}: boundary polygon too coarse");
            assert_eq!(
                poly.first(),
                poly.last(),
                "{name}: boundary polygon must be closed"
            );
            assert!(
                shoelace_signed_area(&poly) > 0.0,
                "{name}: boundary polygon must have positive (CCW) area"
            );
            let mut pmin_x = f64::INFINITY;
            let mut pmax_x = f64::NEG_INFINITY;
            let mut pmin_y = f64::INFINITY;
            let mut pmax_y = f64::NEG_INFINITY;
            for &[x, y] in &poly {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "{name}: non-finite boundary vertex"
                );
                pmin_x = pmin_x.min(x);
                pmax_x = pmax_x.max(x);
                pmin_y = pmin_y.min(y);
                pmax_y = pmax_y.max(y);
            }
            assert!((pmin_x - xmin).abs() < 1e-9, "{name}: xmin mismatch");
            assert!((pmax_x - xmax).abs() < 1e-9, "{name}: xmax mismatch");
            assert!((pmin_y - ymin).abs() < 1e-9, "{name}: ymin mismatch");
            assert!((pmax_y - ymax).abs() < 1e-9, "{name}: ymax mismatch");
        }
    }

    #[test]
    fn handles_non_finite_wrapping_and_out_of_domain() {
        for (name, fwd, inv, bounds_fn, _) in ALL_PROJECTIONS {
            // Non-finite inputs return None without panicking.
            for &(a, b) in &[
                (f64::NAN, 0.0),
                (0.0, f64::NAN),
                (f64::INFINITY, 10.0),
                (10.0, f64::NEG_INFINITY),
            ] {
                assert!(fwd(a, b).is_none(), "{name}: fwd should reject ({a}, {b})");
                assert!(inv(a, b).is_none(), "{name}: inv should reject ({a}, {b})");
            }

            // Out-of-domain inverse points return None.
            let (xmin, xmax, ymin, ymax) = bounds_fn();
            assert!(inv(xmax + 0.1, 0.0).is_none(), "{name}: x > xmax");
            assert!(inv(xmin - 0.1, 0.0).is_none(), "{name}: x < xmin");
            assert!(inv(0.0, ymax + 0.1).is_none(), "{name}: y > ymax");
            assert!(inv(0.0, ymin - 0.1).is_none(), "{name}: y < ymin");
            // Corner outside the curved limb at high latitude.
            assert!(inv(xmax, ymax).is_none(), "{name}: corner outside limb");

            // Longitude wrapping and latitude clamping.
            let p_pos = fwd(270.0, 30.0).expect("wrapped lon");
            let p_neg = fwd(-90.0, 30.0).expect("canonical lon");
            assert!((p_pos[0] - p_neg[0]).abs() < 1e-12 && (p_pos[1] - p_neg[1]).abs() < 1e-12);

            let p_clamped = fwd(40.0, 120.0).expect("clamped lat");
            let p_pole = fwd(40.0, 90.0).expect("pole lat");
            assert!(
                (p_clamped[0] - p_pole[0]).abs() < 1e-12
                    && (p_clamped[1] - p_pole[1]).abs() < 1e-12
            );
        }
    }

    #[test]
    fn wagner4_and_wagner7_preserve_near_pole_precision() {
        let lons = [-150.0, -45.0, 0.0, 30.0, 120.0];
        // Wagner IV near-pole accuracy
        for &(abs_lat, tol) in &[
            (89.99, 1e-12),
            (89.9999, 2e-9),
            (89.999_99, 2e-8),
            (89.999_999, 3e-8),
        ] {
            for sign in [-1.0_f64, 1.0_f64] {
                let lat = sign * abs_lat;
                for &lon in &lons {
                    let [x, y] = wagner4_forward(lon, lat).unwrap();
                    let (lon2, lat2) = wagner4_inverse(x, y).unwrap();
                    assert!(
                        lat2.abs() < 90.0,
                        "wagner4 collapsed to pole at ({lon}, {lat})"
                    );
                    assert!(
                        (lat2 - lat).abs() < tol,
                        "wagner4 lat err {:.3e} > {tol:.1e} at ({lon}, {lat}): got {lat2}",
                        (lat2 - lat).abs()
                    );
                    assert!((lon2 - lon).abs() < 1e-10);
                }
            }
        }

        // Wagner VII near-pole accuracy
        for &(abs_lat, tol) in &[
            (89.99, 1e-10),
            (89.9999, 3e-9),
            (89.999_99, 3e-8),
            (89.999_999, 2e-7),
        ] {
            for sign in [-1.0_f64, 1.0_f64] {
                let lat = sign * abs_lat;
                for &lon in &lons {
                    let [x, y] = wagner7_forward(lon, lat).unwrap();
                    let (lon2, lat2) = wagner7_inverse(x, y).unwrap();
                    assert!(
                        lat2.abs() < 90.0,
                        "wagner7 collapsed to pole at ({lon}, {lat})"
                    );
                    assert!(
                        (lat2 - lat).abs() < tol,
                        "wagner7 lat err {:.3e} > {tol:.1e} at ({lon}, {lat}): got {lat2}",
                        (lat2 - lat).abs()
                    );
                    assert!((lon2 - lon).abs() < 1e-10);
                }
            }
        }

        // Exact poles roundtrip cleanly across all longitudes for both Wagner IV and VII.
        for lon_i in (-180..=180).step_by(15) {
            let lon = lon_i as f64;
            for &lat in &[-90.0, 90.0] {
                let [x4, y4] = wagner4_forward(lon, lat).unwrap();
                let (lo4, la4) = wagner4_inverse(x4, y4).unwrap();
                assert!((la4 - lat).abs() < 1e-12 && (lo4 - lon).abs() < 1e-10);

                let [x7, y7] = wagner7_forward(lon, lat).unwrap();
                let (lo7, la7) = wagner7_inverse(x7, y7).unwrap();
                assert!((la7 - lat).abs() < 1e-12 && (lo7 - lon).abs() < 1e-10);
            }
        }
    }
}
