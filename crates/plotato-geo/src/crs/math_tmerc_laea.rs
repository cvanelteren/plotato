use super::*;

/// WGS84 ellipsoidal Transverse Mercator (UTM) forward via Karney (2011) / Krüger 6th-order series.
#[inline]
pub(super) fn utm_forward(lon_deg: f64, lat_deg: f64, zone: u8, south: bool) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) {
        return None;
    }
    let lon0_deg = (zone as f64) * 6.0 - 183.0;
    let n0 = if south { UTM_N0_SOUTH } else { 0.0 };
    tmerc_forward(lon_deg, lat_deg, lon0_deg, 0.0, UTM_K0, UTM_E0, n0)
}

/// WGS84 ellipsoidal Transverse Mercator (UTM) inverse via Karney (2011) / Krüger 6th-order series.
#[inline]
pub(super) fn utm_inverse(
    easting: f64,
    northing: f64,
    zone: u8,
    south: bool,
) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) {
        return None;
    }
    let lon0_deg = (zone as f64) * 6.0 - 183.0;
    let n0 = if south { UTM_N0_SOUTH } else { 0.0 };
    tmerc_inverse(easting, northing, lon0_deg, 0.0, UTM_K0, UTM_E0, n0)
}

/// Rectifying-arc `xi_0 = M(lat0) / A_rect` along the central meridian for general Transverse Mercator.
#[inline]
fn tmerc_meridian_xi(lat0_deg: f64) -> f64 {
    if lat0_deg.abs() < 1e-14 {
        return 0.0;
    }
    if lat0_deg.abs() >= 90.0 - 1e-12 {
        return lat0_deg.signum() * FRAC_PI_2;
    }
    let phi0 = lat0_deg.to_radians();
    let tau = phi0.tan();
    let tau_hypot = (1.0 + tau * tau).sqrt();
    let sigma = (WGS84_E * (WGS84_E * tau / tau_hypot).atanh()).sinh();
    let tau_p = tau * (1.0 + sigma * sigma).sqrt() - sigma * tau_hypot;
    let xi0_p = tau_p.atan();
    let (d_xi0, _) = clenshaw_sin_complex(&UTM_CONST.alpha, xi0_p, 0.0);
    xi0_p + d_xi0
}

/// General WGS84 ellipsoidal Transverse Mercator forward via Karney (2011) 6th-order series.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn tmerc_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    k0: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !k0.is_finite()
        || k0 <= 0.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let dlon_deg = wrap_lon_180(lon_deg - lon0_deg);
    if dlon_deg.abs() > UTM_MAX_DLON_DEG {
        return None;
    }

    let dlam = dlon_deg.to_radians();
    let phi = lat_deg.to_radians();

    let (xi_p, eta_p) = if lat_deg.abs() >= 90.0 - 1e-12 {
        (lat_deg.signum() * FRAC_PI_2, 0.0)
    } else {
        let tau = phi.tan();
        let tau_hypot = (1.0 + tau * tau).sqrt();
        let sigma = (WGS84_E * (WGS84_E * tau / tau_hypot).atanh()).sinh();
        let tau_p = tau * (1.0 + sigma * sigma).sqrt() - sigma * tau_hypot;
        let (sin_dlam, cos_dlam) = dlam.sin_cos();
        let xi_p = tau_p.atan2(cos_dlam);
        let eta_p = (sin_dlam / tau_p.hypot(cos_dlam)).asinh();
        (xi_p, eta_p)
    };

    let (d_xi, d_eta) = clenshaw_sin_complex(&UTM_CONST.alpha, xi_p, eta_p);
    let xi = xi_p + d_xi;
    let eta = eta_p + d_eta;

    let xi_0 = tmerc_meridian_xi(lat0_deg);
    let scale = k0 * UTM_CONST.a_rect;
    let easting = false_easting + scale * eta;
    let northing = false_northing + scale * (xi - xi_0);
    (easting.is_finite() && northing.is_finite()).then_some((easting, northing))
}

/// General WGS84 ellipsoidal Transverse Mercator inverse via Karney (2011) 6th-order series.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn tmerc_inverse(
    easting: f64,
    northing: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    k0: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !k0.is_finite()
        || k0 <= 0.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let scale = k0 * UTM_CONST.a_rect;
    let xi_0 = tmerc_meridian_xi(lat0_deg);
    let xi = (northing - false_northing) / scale + xi_0;
    let eta = (easting - false_easting) / scale;

    // Reject extreme out-of-domain coordinates where cosh(2*eta) would overflow.
    if eta.abs() > 5.0 || xi.abs() > PI {
        return None;
    }

    let (d_xi, d_eta) = clenshaw_sin_complex(&UTM_CONST.beta, xi, eta);
    let xi_p = xi - d_xi;
    let eta_p = eta - d_eta;

    let (sin_xip, cos_xip) = xi_p.sin_cos();
    let sinh_etap = eta_p.sinh();
    let denom = sinh_etap.hypot(cos_xip);

    let dlam = sinh_etap.atan2(cos_xip);
    let lon_deg = wrap_lon_180(lon0_deg + dlam.to_degrees());

    let lat_deg = if denom < 1e-15 {
        xi_p.signum() * 90.0
    } else {
        let chi = sin_xip.atan2(denom);
        conformal_to_geodetic_lat(chi).to_degrees()
    };

    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Ellipsoidal authalic `q(phi)` on WGS84 (Snyder eq. 3-12).
#[inline]
pub(super) fn authalic_q(phi: f64) -> f64 {
    let sin_phi = phi.sin();
    let e_sin = WGS84_E * sin_phi;
    (1.0 - WGS84_E2) * (sin_phi / (1.0 - e_sin * e_sin) + e_sin.atanh() / WGS84_E)
}

/// Ellipsoidal polar authalic `q_p = q(pi / 2)` on WGS84.
#[inline]
pub(super) fn authalic_qp() -> f64 {
    1.0 + ((1.0 - WGS84_E2) / WGS84_E) * WGS84_E.atanh()
}

/// Invert authalic `q` to geodetic latitude `phi` (radians) on WGS84 via Snyder series + Newton refinement.
#[inline]
pub(super) fn authalic_q_to_lat(q: f64) -> f64 {
    let qp = authalic_qp();
    let sin_beta = (q / qp).clamp(-1.0, 1.0);
    if sin_beta.abs() >= 1.0 - 1e-15 {
        return sin_beta.signum() * FRAC_PI_2;
    }
    let beta = sin_beta.asin();
    const E2: f64 = WGS84_E2;
    const E4: f64 = E2 * E2;
    const E6: f64 = E4 * E2;
    let mut phi = beta
        + (E2 / 3.0 + 31.0 * E4 / 180.0 + 517.0 * E6 / 5040.0) * (2.0 * beta).sin()
        + (23.0 * E4 / 360.0 + 251.0 * E6 / 3780.0) * (4.0 * beta).sin()
        + (761.0 * E6 / 45_360.0) * (6.0 * beta).sin();

    // 2 Newton-Raphson iterations for full IEEE-754 double precision
    for _ in 0..2 {
        let (sin_p, cos_p) = phi.sin_cos();
        if cos_p.abs() < 1e-12 {
            break;
        }
        let one_m_e2s2 = 1.0 - WGS84_E2 * sin_p * sin_p;
        let dq = 2.0 * (1.0 - WGS84_E2) * cos_p / (one_m_e2s2 * one_m_e2s2);
        let err = authalic_q(phi) - q;
        phi = (phi - err / dq).clamp(-FRAC_PI_2, FRAC_PI_2);
    }
    phi
}

/// WGS84 ellipsoidal Lambert Azimuthal Equal-Area forward (Snyder pp. 187-190).
#[inline]
pub(super) fn laea_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let phi = lat_deg.to_radians();
    let phi0 = lat0_deg.to_radians();
    let dlam = wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();
    let qp = authalic_qp();
    let q = authalic_q(phi);

    // Polar aspects
    if phi0.abs() >= FRAC_PI_2 - 1e-10 {
        let is_north = phi0 > 0.0;
        let diff = if is_north { qp - q } else { qp + q };
        if diff < -1e-12 {
            return None;
        }
        let rho = WGS84_A * diff.max(0.0).sqrt();
        let x = false_easting + rho * sin_dlam;
        let y = if is_north {
            false_northing - rho * cos_dlam
        } else {
            false_northing + rho * cos_dlam
        };
        return (x.is_finite() && y.is_finite()).then_some((x, y));
    }

    // Oblique / equatorial aspect
    let rq = WGS84_A * (0.5 * qp).sqrt();
    let sin_b1 = (authalic_q(phi0) / qp).clamp(-1.0, 1.0);
    let cos_b1 = (1.0 - sin_b1 * sin_b1).max(0.0).sqrt();
    let sin_b = (q / qp).clamp(-1.0, 1.0);
    let cos_b = (1.0 - sin_b * sin_b).max(0.0).sqrt();
    let m1 = polar_stereo_m(phi0);
    let d_param = WGS84_A * m1 / (rq * cos_b1);
    let denom = 1.0 + sin_b1 * sin_b + cos_b1 * cos_b * cos_dlam;
    if denom <= 1e-15 {
        return None;
    }
    let b_scale = rq * (2.0 / denom).sqrt();
    let x = false_easting + b_scale * d_param * cos_b * sin_dlam;
    let y = false_northing + (b_scale / d_param) * (cos_b1 * sin_b - sin_b1 * cos_b * cos_dlam);
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Lambert Azimuthal Equal-Area inverse (Snyder pp. 187-190).
#[inline]
pub(super) fn laea_inverse(
    x: f64,
    y: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let dx = x - false_easting;
    let dy = y - false_northing;
    let phi0 = lat0_deg.to_radians();
    let qp = authalic_qp();
    let rq = WGS84_A * (0.5 * qp).sqrt();

    if phi0.abs() >= FRAC_PI_2 - 1e-10 {
        let is_north = phi0 > 0.0;
        let rho = dx.hypot(dy);
        if rho > 2.0 * rq + 1e-6 {
            return None;
        }
        let q = if is_north {
            qp - (rho * rho) / (WGS84_A * WGS84_A)
        } else {
            -qp + (rho * rho) / (WGS84_A * WGS84_A)
        };
        let phi = authalic_q_to_lat(q.clamp(-qp, qp));
        let dlam = if rho < 1e-12 {
            0.0
        } else if is_north {
            dx.atan2(-dy)
        } else {
            dx.atan2(dy)
        };
        let lon_deg = wrap_lon_180(lon0_deg + dlam.to_degrees());
        let lat_deg = phi.to_degrees();
        return (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg));
    }

    let sin_b1 = (authalic_q(phi0) / qp).clamp(-1.0, 1.0);
    let cos_b1 = (1.0 - sin_b1 * sin_b1).max(0.0).sqrt();
    let m1 = polar_stereo_m(phi0);
    let d_param = WGS84_A * m1 / (rq * cos_b1);
    let rho = (dx / d_param).hypot(d_param * dy);
    if rho > 2.0 * rq + 1e-6 {
        return None;
    }
    if rho < 1e-12 {
        return Some((wrap_lon_180(lon0_deg), lat0_deg));
    }
    let ce = 2.0 * (rho / (2.0 * rq)).clamp(-1.0, 1.0).asin();
    let (sin_ce, cos_ce) = ce.sin_cos();
    let sin_b = (cos_ce * sin_b1 + (d_param * dy * sin_ce * cos_b1) / rho).clamp(-1.0, 1.0);
    let phi = authalic_q_to_lat(qp * sin_b);
    let dlam = (dx * sin_ce)
        .atan2(d_param * rho * cos_b1 * cos_ce - d_param * d_param * dy * sin_b1 * sin_ce);
    let lon_deg = wrap_lon_180(lon0_deg + dlam.to_degrees());
    let lat_deg = phi.to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}
