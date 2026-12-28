use super::math_tmerc_laea::{authalic_q, authalic_q_to_lat, authalic_qp};
use super::*;

/// Precompute Albers Equal-Area Conic constants `(n, c_const, rho0)`.
#[inline]
fn albers_constants(lat0_deg: f64, lat1_deg: f64, lat2_deg: f64) -> Option<(f64, f64, f64)> {
    if !lat0_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lat2_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || lat1_deg.abs() >= 90.0
        || lat2_deg.abs() >= 90.0
    {
        return None;
    }
    let phi0 = lat0_deg.to_radians();
    let phi1 = lat1_deg.to_radians();
    let phi2 = lat2_deg.to_radians();
    let m1 = polar_stereo_m(phi1);
    let q1 = authalic_q(phi1);
    let n = if (phi1 - phi2).abs() < 1e-10 {
        phi1.sin()
    } else {
        let m2 = polar_stereo_m(phi2);
        let q2 = authalic_q(phi2);
        let denom = q2 - q1;
        if denom.abs() < 1e-15 {
            return None;
        }
        (m1 * m1 - m2 * m2) / denom
    };
    if !n.is_finite() || n.abs() < 1e-12 {
        return None;
    }
    let c_const = m1 * m1 + n * q1;
    let rad0 = c_const - n * authalic_q(phi0);
    if rad0 < -1e-12 {
        return None;
    }
    let rho0 = (WGS84_A / n) * rad0.max(0.0).sqrt();
    Some((n, c_const, rho0))
}

/// WGS84 ellipsoidal Albers Equal-Area Conic forward (Snyder pp. 101-102).
#[inline]
pub(super) fn albers_forward(
    lon_deg: f64,
    lat_deg: f64,
    origin: (f64, f64),
    parallels: (f64, f64),
    false_en: (f64, f64),
) -> Option<(f64, f64)> {
    let (lon0_deg, lat0_deg) = origin;
    let (lat1_deg, lat2_deg) = parallels;
    let (false_easting, false_northing) = false_en;
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, c_const, rho0) = albers_constants(lat0_deg, lat1_deg, lat2_deg)?;
    let q = authalic_q(lat_deg.to_radians());
    let rad = c_const - n * q;
    if rad < -1e-12 {
        return None;
    }
    let rho = (WGS84_A / n) * rad.max(0.0).sqrt();
    let theta = n * wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let x = false_easting + rho * sin_t;
    let y = false_northing + rho0 - rho * cos_t;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Albers Equal-Area Conic inverse (Snyder pp. 101-102).
#[inline]
pub(super) fn albers_inverse(
    x: f64,
    y: f64,
    origin: (f64, f64),
    parallels: (f64, f64),
    false_en: (f64, f64),
) -> Option<(f64, f64)> {
    let (lon0_deg, lat0_deg) = origin;
    let (lat1_deg, lat2_deg) = parallels;
    let (false_easting, false_northing) = false_en;
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, c_const, rho0) = albers_constants(lat0_deg, lat1_deg, lat2_deg)?;
    let dx = x - false_easting;
    let dy = rho0 - (y - false_northing);
    let rho = dx.hypot(dy);
    let theta = if n >= 0.0 {
        dx.atan2(dy)
    } else {
        (-dx).atan2(-dy)
    };
    let qp = authalic_qp();
    let rho_n_a = rho * n / WGS84_A;
    let q = (c_const - rho_n_a * rho_n_a) / n;
    if q.abs() > qp + 1e-6 {
        return None;
    }
    let phi = authalic_q_to_lat(q.clamp(-qp, qp));
    let lon_deg = wrap_lon_180(lon0_deg + (theta / n).to_degrees());
    let lat_deg = phi.to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Precompute Lambert Conformal Conic constants `(n, f_const, rho0)`.
#[inline]
fn lcc_constants(lat0_deg: f64, lat1_deg: f64, lat2_deg: f64, k0: f64) -> Option<(f64, f64, f64)> {
    if !lat0_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lat2_deg.is_finite()
        || !k0.is_finite()
        || k0 <= 0.0
        || lat0_deg.abs() > 90.0
        || lat1_deg.abs() >= 90.0
        || lat2_deg.abs() >= 90.0
    {
        return None;
    }
    let phi0 = lat0_deg.to_radians();
    let phi1 = lat1_deg.to_radians();
    let phi2 = lat2_deg.to_radians();
    let m1 = polar_stereo_m(phi1);
    let t1 = polar_stereo_t(phi1);
    let n = if (phi1 - phi2).abs() < 1e-10 {
        phi1.sin()
    } else {
        let m2 = polar_stereo_m(phi2);
        let t2 = polar_stereo_t(phi2);
        let denom = t1.ln() - t2.ln();
        if denom.abs() < 1e-15 {
            return None;
        }
        (m1.ln() - m2.ln()) / denom
    };
    if !n.is_finite() || n.abs() < 1e-12 {
        return None;
    }
    let f_const = k0 * m1 / (n * t1.powf(n));
    if !f_const.is_finite() {
        return None;
    }
    let rho0 = if phi0.abs() >= FRAC_PI_2 - 1e-12 {
        0.0
    } else {
        WGS84_A * f_const * polar_stereo_t(phi0).powf(n)
    };
    Some((n, f_const, rho0))
}

/// WGS84 ellipsoidal Lambert Conformal Conic (1SP / 2SP) forward (Snyder pp. 107-109).
#[inline]
pub(super) fn lcc_forward(
    lon_deg: f64,
    lat_deg: f64,
    origin: (f64, f64),
    parallels: (f64, f64),
    k0: f64,
    false_en: (f64, f64),
) -> Option<(f64, f64)> {
    let (lon0_deg, lat0_deg) = origin;
    let (lat1_deg, lat2_deg) = parallels;
    let (false_easting, false_northing) = false_en;
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, f_const, rho0) = lcc_constants(lat0_deg, lat1_deg, lat2_deg, k0)?;
    let phi = lat_deg.to_radians();
    // Reject antipodal pole singularity
    if (n > 0.0 && phi <= -FRAC_PI_2 + 1e-6) || (n < 0.0 && phi >= FRAC_PI_2 - 1e-6) {
        return None;
    }
    let rho = if (n > 0.0 && phi >= FRAC_PI_2 - 1e-12) || (n < 0.0 && phi <= -FRAC_PI_2 + 1e-12) {
        0.0
    } else {
        WGS84_A * f_const * polar_stereo_t(phi).powf(n)
    };
    let theta = n * wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let x = false_easting + rho * sin_t;
    let y = false_northing + rho0 - rho * cos_t;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Lambert Conformal Conic (1SP / 2SP) inverse (Snyder pp. 107-109).
#[inline]
pub(super) fn lcc_inverse(
    x: f64,
    y: f64,
    origin: (f64, f64),
    parallels: (f64, f64),
    k0: f64,
    false_en: (f64, f64),
) -> Option<(f64, f64)> {
    let (lon0_deg, lat0_deg) = origin;
    let (lat1_deg, lat2_deg) = parallels;
    let (false_easting, false_northing) = false_en;
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, f_const, rho0) = lcc_constants(lat0_deg, lat1_deg, lat2_deg, k0)?;
    let dx = x - false_easting;
    let dy = rho0 - (y - false_northing);
    let rho_mag = dx.hypot(dy);
    if rho_mag < 1e-12 {
        return Some((wrap_lon_180(lon0_deg), n.signum() * 90.0));
    }
    let rho = n.signum() * rho_mag;
    let theta = if n >= 0.0 {
        dx.atan2(dy)
    } else {
        (-dx).atan2(-dy)
    };
    let ratio = rho / (WGS84_A * f_const);
    if ratio <= 0.0 || !ratio.is_finite() {
        return None;
    }
    let t_val = ratio.powf(1.0 / n);
    let chi = FRAC_PI_2 - 2.0 * t_val.atan();
    let mut phi = conformal_to_geodetic_lat(chi);
    for _ in 0..2 {
        let e_sin = WGS84_E * phi.sin();
        let factor = ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * WGS84_E);
        phi = FRAC_PI_2 - 2.0 * (t_val * factor).atan();
    }
    let lon_deg = wrap_lon_180(lon0_deg + (theta / n).to_degrees());
    let lat_deg = phi.to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}
