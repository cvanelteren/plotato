use super::*;

#[inline]
pub(super) fn normalize_lon_keep_180(lon_deg: f64) -> f64 {
    if (-180.0..=180.0).contains(&lon_deg) {
        lon_deg
    } else {
        let wrapped = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
        if wrapped == -180.0 && lon_deg > 0.0 {
            180.0
        } else {
            wrapped
        }
    }
}

/// Smooth C1 Catmull-Rom Hermite interpolation over Robinson's 5-degree X and Y tables
/// simultaneously, sharing index and cubic basis computation.
#[inline]
pub(super) fn robinson_interp_xy(abs_lat_deg: f64) -> (f64, f64) {
    let clamped = abs_lat_deg.clamp(0.0, 90.0);
    if clamped >= 90.0 {
        return (ROBINSON_X[18], ROBINSON_Y[18]);
    }
    let pos = clamped / 5.0;
    let idx = (pos.floor() as usize).min(17);
    let t = pos - (idx as f64);

    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    let x1 = ROBINSON_X[idx];
    let x2 = ROBINSON_X[idx + 1];
    let x0 = if idx == 0 {
        ROBINSON_X[1]
    } else {
        ROBINSON_X[idx - 1]
    };
    let x3 = if idx + 2 <= 18 {
        ROBINSON_X[idx + 2]
    } else {
        3.0 * ROBINSON_X[18] - 3.0 * ROBINSON_X[17] + ROBINSON_X[16]
    };
    let xm1 = 0.5 * (x2 - x0);
    let xm2 = 0.5 * (x3 - x1);
    let xf = h00 * x1 + h10 * xm1 + h01 * x2 + h11 * xm2;

    let y1 = ROBINSON_Y[idx];
    let y2 = ROBINSON_Y[idx + 1];
    let y0 = if idx == 0 {
        -ROBINSON_Y[1]
    } else {
        ROBINSON_Y[idx - 1]
    };
    let y3 = if idx + 2 <= 18 {
        ROBINSON_Y[idx + 2]
    } else {
        3.0 * ROBINSON_Y[18] - 3.0 * ROBINSON_Y[17] + ROBINSON_Y[16]
    };
    let ym1 = 0.5 * (y2 - y0);
    let ym2 = 0.5 * (y3 - y1);
    let yf = h00 * y1 + h10 * ym1 + h01 * y2 + h11 * ym2;

    (xf, yf)
}

/// Smooth C1 Catmull-Rom Hermite interpolation over Robinson's 5-degree table.
#[inline]
pub(super) fn robinson_interp(table: &[f64; 19], abs_lat_deg: f64, even_symmetry: bool) -> f64 {
    let clamped = abs_lat_deg.clamp(0.0, 90.0);
    if clamped >= 90.0 {
        return table[18];
    }
    let pos = clamped / 5.0;
    let idx = (pos.floor() as usize).min(17);
    let t = pos - (idx as f64);

    let p1 = table[idx];
    let p2 = table[idx + 1];
    let p0 = if idx == 0 {
        if even_symmetry { table[1] } else { -table[1] }
    } else {
        table[idx - 1]
    };
    let p3 = if idx + 2 <= 18 {
        table[idx + 2]
    } else {
        // Quadratic extrapolation for ghost sample at 95 deg.
        3.0 * table[18] - 3.0 * table[17] + table[16]
    };

    let m1 = 0.5 * (p2 - p0);
    let m2 = 0.5 * (p3 - p1);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2
}

#[inline]
pub(super) fn mollweide_theta(lat_rad: f64) -> f64 {
    if lat_rad.abs() >= FRAC_PI_2 - 1e-12 {
        return lat_rad.signum() * FRAC_PI_2;
    }
    let target = PI * lat_rad.sin();
    let mut theta = lat_rad;
    for _ in 0..32 {
        let two_t = 2.0 * theta;
        let f = two_t + two_t.sin() - target;
        let df = 2.0 + 2.0 * two_t.cos();
        if df.abs() < 1e-14 {
            break;
        }
        let delta = f / df;
        theta = (theta - delta).clamp(-FRAC_PI_2, FRAC_PI_2);
        if delta.abs() < 1e-13 {
            break;
        }
    }
    theta
}

#[inline]
pub(super) fn equal_earth_y(theta: f64) -> f64 {
    let t2 = theta * theta;
    let t6 = t2 * t2 * t2;
    theta * (EQUAL_EARTH_A1 + EQUAL_EARTH_A2 * t2 + t6 * (EQUAL_EARTH_A3 + EQUAL_EARTH_A4 * t2))
}

#[derive(Debug, Clone, Copy)]
pub(super) enum LccParams {
    Cylindrical { phi0: f64 },
    Conic { n: f64, f: f64, rho0: f64 },
}

#[inline]
pub(super) fn lcc_params(center_lat: f64, std_parallels: (f64, f64)) -> Option<LccParams> {
    let (p1_deg, p2_deg) = std_parallels;
    if !center_lat.is_finite() || !p1_deg.is_finite() || !p2_deg.is_finite() {
        return None;
    }
    let phi0 = center_lat.clamp(-89.9, 89.9).to_radians();
    let phi1 = p1_deg.clamp(-89.9, 89.9).to_radians();
    let phi2 = p2_deg.clamp(-89.9, 89.9).to_radians();
    if (phi1 + phi2).abs() < 1e-7 {
        return Some(LccParams::Cylindrical { phi0 });
    }
    let n = if (phi1 - phi2).abs() < 1e-7 {
        phi1.sin()
    } else {
        let num = (phi1.cos() / phi2.cos()).ln();
        let den = ((FRAC_PI_4 + 0.5 * phi2).tan() / (FRAC_PI_4 + 0.5 * phi1).tan()).ln();
        if den.abs() < 1e-14 {
            return Some(LccParams::Cylindrical { phi0 });
        }
        num / den
    };
    if !n.is_finite() || n.abs() < 1e-7 {
        return Some(LccParams::Cylindrical { phi0 });
    }
    let f = (phi1.cos() * (FRAC_PI_4 + 0.5 * phi1).tan().powf(n)) / n;
    let rho0 = f / (FRAC_PI_4 + 0.5 * phi0).tan().powf(n);
    Some(LccParams::Conic { n, f, rho0 })
}

#[derive(Debug, Clone, Copy)]
pub(super) enum AlbersParams {
    Cylindrical { cos_phi1: f64, sin_phi0: f64 },
    Conic { n: f64, c: f64, rho0: f64 },
}

#[inline]
pub(super) fn albers_params(center_lat: f64, std_parallels: (f64, f64)) -> Option<AlbersParams> {
    let (p1_deg, p2_deg) = std_parallels;
    if !center_lat.is_finite() || !p1_deg.is_finite() || !p2_deg.is_finite() {
        return None;
    }
    let phi0 = center_lat.clamp(-90.0, 90.0).to_radians();
    let phi1 = p1_deg.clamp(-89.9, 89.9).to_radians();
    let phi2 = p2_deg.clamp(-89.9, 89.9).to_radians();
    let n = 0.5 * (phi1.sin() + phi2.sin());
    if n.abs() < 1e-7 {
        return Some(AlbersParams::Cylindrical {
            cos_phi1: phi1.cos().max(1e-7),
            sin_phi0: phi0.sin(),
        });
    }
    let c = phi1.cos().powi(2) + 2.0 * n * phi1.sin();
    let rho0 = (c - 2.0 * n * phi0.sin()).max(0.0).sqrt() / n;
    Some(AlbersParams::Conic { n, c, rho0 })
}

#[derive(Debug, Clone, Copy)]
pub(super) enum EqdcParams {
    Cylindrical { cos_phi1: f64, phi0: f64 },
    Conic { n: f64, g: f64, rho0: f64 },
}

#[inline]
pub(super) fn eqdc_params(center_lat: f64, std_parallels: (f64, f64)) -> Option<EqdcParams> {
    let (p1_deg, p2_deg) = std_parallels;
    if !center_lat.is_finite() || !p1_deg.is_finite() || !p2_deg.is_finite() {
        return None;
    }
    let phi0 = center_lat.clamp(-90.0, 90.0).to_radians();
    let phi1 = p1_deg.clamp(-89.9, 89.9).to_radians();
    let phi2 = p2_deg.clamp(-89.9, 89.9).to_radians();
    if (phi1 + phi2).abs() < 1e-7 {
        return Some(EqdcParams::Cylindrical {
            cos_phi1: phi1.cos().max(1e-7),
            phi0,
        });
    }
    let n = if (phi1 - phi2).abs() < 1e-7 {
        phi1.sin()
    } else {
        (phi1.cos() - phi2.cos()) / (phi2 - phi1)
    };
    if !n.is_finite() || n.abs() < 1e-7 {
        return Some(EqdcParams::Cylindrical {
            cos_phi1: phi1.cos().max(1e-7),
            phi0,
        });
    }
    let g = phi1.cos() / n + phi1;
    let rho0 = g - phi0;
    Some(EqdcParams::Conic { n, g, rho0 })
}

#[inline]
pub(super) fn geostationary_radius(satellite_height: f64) -> Option<(f64, f64)> {
    if !satellite_height.is_finite() || satellite_height <= 0.0 {
        return None;
    }
    let p = 1.0 + satellite_height / EARTH_RADIUS_M;
    let rmax = ((p - 1.0) / (p + 1.0)).sqrt();
    Some((p, rmax))
}

#[inline]
pub(super) fn utm_central_meridian(zone: u8) -> f64 {
    let z = zone.clamp(1, 60) as f64;
    (z - 1.0) * 6.0 - 180.0 + 3.0
}

/// Returns `(lon_lo_deg, lon_hi_deg, central_meridian_deg)` for the 6 standard land-centered
/// lobes of the Interrupted Goode Homolosine projection.
#[inline]
pub(super) fn goode_lobe(dlon_deg: f64, north: bool) -> (f64, f64, f64) {
    if north {
        if dlon_deg <= -40.0 {
            (-180.0, -40.0, -100.0)
        } else {
            (-40.0, 180.0, 30.0)
        }
    } else if dlon_deg <= -100.0 {
        (-180.0, -100.0, -160.0)
    } else if dlon_deg <= -20.0 {
        (-100.0, -20.0, -60.0)
    } else if dlon_deg <= 80.0 {
        (-20.0, 80.0, 20.0)
    } else {
        (80.0, 180.0, 140.0)
    }
}

#[inline]
pub(super) fn goode_project_lobe(dlon_deg: f64, lat_deg: f64, lon_m_deg: f64) -> [f64; 2] {
    let lon_m = lon_m_deg.to_radians();
    let dlon = (dlon_deg - lon_m_deg).to_radians();
    let lat_rad = lat_deg.to_radians();
    if lat_deg.abs() <= GOODE_SWITCH_LAT_DEG {
        [lon_m + dlon * lat_rad.cos(), lat_rad]
    } else {
        let theta = mollweide_theta(lat_rad);
        let cos_theta = if lat_deg.abs() >= 90.0 - 1e-12 {
            0.0
        } else {
            theta.cos()
        };
        let x = lon_m + (2.0 * SQRT_2 / PI) * dlon * cos_theta;
        let y = lat_deg.signum() * (SQRT_2 * theta.abs().sin() - GOODE_Y_OFFSET);
        [x, y]
    }
}

#[inline]
pub(super) fn eckert6_theta(lat_rad: f64) -> f64 {
    let target = (1.0 + FRAC_PI_2) * lat_rad.sin();
    let mut th = lat_rad;
    for _ in 0..24 {
        let (st, ct) = th.sin_cos();
        let f = th + st - target;
        let df = 1.0 + ct;
        if df.abs() < 1e-14 {
            break;
        }
        let d = f / df;
        th = (th - d).clamp(-FRAC_PI_2, FRAC_PI_2);
        if d.abs() < 1e-13 {
            break;
        }
    }
    th
}

#[inline]
pub(super) fn nearside_perspective_inverse(
    x: f64,
    y: f64,
    center_lon: f64,
    center_lat: f64,
    satellite_height: f64,
) -> Option<(f64, f64)> {
    if !center_lon.is_finite() || !center_lat.is_finite() {
        return None;
    }
    let (p, rmax) = geostationary_radius(satellite_height)?;
    let rho = x.hypot(y);
    if rho > rmax + 1e-6 {
        return None;
    }
    let clat_c = center_lat.clamp(-90.0, 90.0);
    if rho < 1e-12 {
        return Some((normalize_lon_keep_180(center_lon), clat_c));
    }
    let rho_c = rho.min(rmax);
    let u = rho_c / (p - 1.0);
    let u2 = u * u;
    let disc = (1.0 - rho_c * rho_c * (p + 1.0) / (p - 1.0)).max(0.0);
    let cos_c = (u2 * p + disc.sqrt()) / (1.0 + u2);
    let sin_c = u * (p - cos_c);
    let (s0, c0) = clat_c.to_radians().sin_cos();
    let lat = (cos_c * s0 + (y * sin_c * c0) / rho)
        .clamp(-1.0, 1.0)
        .asin()
        .to_degrees();
    let dlon = (x * sin_c)
        .atan2(rho * c0 * cos_c - y * s0 * sin_c)
        .to_degrees();
    Some((normalize_lon_keep_180(center_lon + dlon), lat))
}

/// 2D Newton-Raphson inverse for pseudocylindrical/compromise projections without closed-form inverse
/// (`Aitoff`, `WinkelTripel`).
pub(super) fn newton_2d_inverse(
    x: f64,
    y: f64,
    proj: GeoProjection,
    center_lon: f64,
) -> Option<(f64, f64)> {
    let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
    if x < xmin - 1e-6 || x > xmax + 1e-6 || y < ymin - 1e-6 || y > ymax + 1e-6 {
        return None;
    }
    let mut lon = (x / xmax.max(1e-9) * 180.0).clamp(-180.0, 180.0);
    let mut lat = (y / ymax.max(1e-9) * 90.0).clamp(-89.999, 89.999);
    let eps = 1e-5;
    for _ in 0..24 {
        let [fx, fy] = project_lonlat(lon + center_lon, lat, proj)?;
        let rx = fx - x;
        let ry = fy - y;
        if rx.abs() < 1e-11 && ry.abs() < 1e-11 {
            return Some((
                normalize_lon_keep_180(lon + center_lon),
                lat.clamp(-90.0, 90.0),
            ));
        }
        let lon_p = (lon + eps).min(180.0);
        let lon_m = (lon - eps).max(-180.0);
        let dlon_step = (lon_p - lon_m).max(1e-9);
        let [fx_lp, fy_lp] = project_lonlat(lon_p + center_lon, lat, proj)?;
        let [fx_lm, fy_lm] = project_lonlat(lon_m + center_lon, lat, proj)?;

        let lat_p = (lat + eps).min(90.0);
        let lat_m = (lat - eps).max(-90.0);
        let dlat_step = (lat_p - lat_m).max(1e-9);
        let [fx_bp, fy_bp] = project_lonlat(lon + center_lon, lat_p, proj)?;
        let [fx_bm, fy_bm] = project_lonlat(lon + center_lon, lat_m, proj)?;

        let j00 = (fx_lp - fx_lm) / dlon_step;
        let j10 = (fy_lp - fy_lm) / dlon_step;
        let j01 = (fx_bp - fx_bm) / dlat_step;
        let j11 = (fy_bp - fy_bm) / dlat_step;
        let det = j00 * j11 - j01 * j10;
        if det.abs() < 1e-14 {
            break;
        }
        let step_lon = (j11 * rx - j01 * ry) / det;
        let step_lat = (-j10 * rx + j00 * ry) / det;
        lon = (lon - step_lon.clamp(-30.0, 30.0)).clamp(-180.0, 180.0);
        lat = (lat - step_lat.clamp(-20.0, 20.0)).clamp(-90.0, 90.0);
    }
    let [fx, fy] = project_lonlat(lon + center_lon, lat, proj)?;
    if (fx - x).hypot(fy - y) < 1e-4 {
        Some((
            normalize_lon_keep_180(lon + center_lon),
            lat.clamp(-90.0, 90.0),
        ))
    } else {
        None
    }
}

#[inline]
pub(super) fn conic_sector_bounds(
    rho0: f64,
    rho_a: f64,
    rho_b: f64,
    n: f64,
) -> (f64, f64, f64, f64) {
    let theta_max = (n.abs() * PI).min(PI);
    let mut angles = Vec::with_capacity(7);
    angles.push(-theta_max);
    angles.push(0.0);
    angles.push(theta_max);
    if theta_max >= FRAC_PI_2 {
        angles.push(-FRAC_PI_2);
        angles.push(FRAC_PI_2);
    }
    if theta_max >= PI {
        angles.push(-PI);
        angles.push(PI);
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for rho in [rho_a, rho_b] {
        for &theta in &angles {
            let x = rho * theta.sin();
            let y = rho0 - rho * theta.cos();
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    (xmin, xmax, ymin, ymax)
}

#[inline]
pub(super) fn oblique_mercator_v_max() -> f64 {
    85.0_f64.to_radians().sin().atanh()
}

#[inline]
pub(super) fn oblique_mercator_bounds(azimuth_deg: f64) -> (f64, f64, f64, f64) {
    let vmax = oblique_mercator_v_max();
    if !azimuth_deg.is_finite() {
        return (-PI, PI, -vmax, vmax);
    }
    let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
    let xmax = PI * sa.abs() + vmax * ca.abs();
    let ymax = PI * ca.abs() + vmax * sa.abs();
    (-xmax, xmax, -ymax, ymax)
}

pub(super) fn oblique_mercator_boundary(azimuth_deg: f64) -> Vec<[f64; 2]> {
    let vmax = oblique_mercator_v_max();
    if !azimuth_deg.is_finite() {
        return rect_boundary(-PI, PI, -vmax, vmax);
    }
    let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
    let corners = [
        [-PI, -vmax],
        [PI, -vmax],
        [PI, vmax],
        [-PI, vmax],
        [-PI, -vmax],
    ];
    corners
        .into_iter()
        .map(|[u, v]| [u * sa - v * ca, u * ca + v * sa])
        .collect()
}

#[inline]
pub(super) fn tpeqd_half_sep_and_mid_lon(
    lon1_deg: f64,
    lat1_deg: f64,
    lon2_deg: f64,
    lat2_deg: f64,
) -> Option<(f64, f64)> {
    if !lon1_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lon2_deg.is_finite()
        || !lat2_deg.is_finite()
    {
        return None;
    }
    let (s1, c1) = lat1_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    let (sl1, cl1) = lon1_deg.to_radians().sin_cos();
    let p1 = [c1 * cl1, c1 * sl1, s1];

    let (s2, c2) = lat2_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    let (sl2, cl2) = lon2_deg.to_radians().sin_cos();
    let p2 = [c2 * cl2, c2 * sl2, s2];

    let sum = [p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2]];
    let diff = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let sum_norm = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    let diff_norm = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
    if sum_norm < 1e-9 || diff_norm < 1e-9 {
        return None;
    }
    let d = diff_norm.atan2(sum_norm);
    if d <= 1e-9 || (FRAC_PI_2 - d) <= 1e-9 {
        return None;
    }
    let mid_lon = normalize_lon_keep_180(sum[1].atan2(sum[0]).to_degrees());
    Some((d, mid_lon))
}

pub(super) fn bonne_bounds(std_parallel: f64) -> (f64, f64, f64, f64) {
    if !std_parallel.is_finite() {
        return (-PI, PI, -FRAC_PI_2, FRAC_PI_2);
    }
    let std_lat = std_parallel.clamp(-90.0, 90.0);
    if std_lat.abs() < 1e-6 {
        return (-PI, PI, -FRAC_PI_2, FRAC_PI_2);
    }
    let phi1 = std_lat.to_radians();
    let cot_phi1 = if (phi1.abs() - FRAC_PI_2).abs() < 1e-12 {
        0.0
    } else {
        phi1.cos() / phi1.sin()
    };
    let mut xmax = 0.0_f64;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    const STEPS: usize = 360;
    for i in 0..=STEPS {
        let lat = -90.0 + 180.0 * (i as f64) / (STEPS as f64);
        if let Some([_, y0]) =
            crate::extra_proj::historic_and_presets::bonne_forward(0.0, lat, 0.0, std_lat)
        {
            ymin = ymin.min(y0);
            ymax = ymax.max(y0);
        }
        if let Some([x_limb, y_limb]) =
            crate::extra_proj::historic_and_presets::bonne_forward(180.0, lat, 0.0, std_lat)
        {
            xmax = xmax.max(x_limb.abs());
            ymin = ymin.min(y_limb);
            ymax = ymax.max(y_limb);
        }
        let phi = lat.to_radians();
        let rho = cot_phi1 + phi1 - phi;
        if rho.abs() > 1e-12 {
            let e_max = (PI * phi.cos() / rho).abs();
            if e_max > FRAC_PI_2 {
                xmax = xmax.max(rho.abs());
                ymin = ymin.min(cot_phi1);
                ymax = ymax.max(cot_phi1);
            }
        }
    }
    if xmax > 0.0 && ymin.is_finite() && ymax.is_finite() && ymin < ymax {
        (-xmax, xmax, ymin, ymax)
    } else {
        (-PI, PI, -FRAC_PI_2, FRAC_PI_2)
    }
}

#[inline]
pub(super) fn healpix_polar_lobe(
    lon_deg: f64,
    lat_deg: f64,
    center_lon: f64,
) -> Option<(bool, isize)> {
    let sin_lat = lat_deg.clamp(-90.0, 90.0).to_radians().sin();
    if sin_lat.abs() <= 2.0 / 3.0 {
        return None;
    }
    let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
    let lobe = (((dlon + PI) * std::f64::consts::FRAC_2_PI).floor() as isize).clamp(0, 3);
    Some((lat_deg >= 0.0, lobe))
}

pub(super) fn ellipse_boundary(a: f64, b: f64) -> Vec<[f64; 2]> {
    const N: usize = 128;
    let mut pts = Vec::with_capacity(N + 1);
    for i in 0..=N {
        if i == 0 || i == N {
            pts.push([a, 0.0]);
        } else {
            let angle = (2.0 * PI * (i as f64)) / (N as f64);
            pts.push([a * angle.cos(), b * angle.sin()]);
        }
    }
    pts
}
