use super::math_tmerc_laea::{authalic_q, authalic_q_to_lat, authalic_qp};
use super::*;

/// Recursively inverse-project every `[x, y]` coordinate in a GeoJSON geometry object
/// from `crs` into WGS84 `[lon, lat]` degrees.
pub(crate) fn inverse_project_geojson_geometry(
    crs: &InputCrs,
    geom: &mut serde_json::Value,
) -> Result<(), String> {
    use serde_json::Value;
    if crs.is_geographic() || geom.is_null() {
        return Ok(());
    }
    let Some(obj) = geom.as_object_mut() else {
        return Ok(());
    };
    let gtype = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if gtype == "GeometryCollection" {
        if let Some(Value::Array(geoms)) = obj.get_mut("geometries") {
            for child in geoms {
                inverse_project_geojson_geometry(crs, child)?;
            }
        }
        return Ok(());
    }
    if let Some(coords) = obj.get_mut("coordinates") {
        inverse_project_coord_tree(crs, coords)?;
    }
    Ok(())
}

fn inverse_project_coord_tree(crs: &InputCrs, node: &mut serde_json::Value) -> Result<(), String> {
    use serde_json::Value;
    let Some(arr) = node.as_array_mut() else {
        return Ok(());
    };
    if arr.len() >= 2 && arr[0].is_number() && arr[1].is_number() {
        let x = arr[0]
            .as_f64()
            .ok_or_else(|| "non-numeric X coordinate".to_string())?;
        let y = arr[1]
            .as_f64()
            .ok_or_else(|| "non-numeric Y coordinate".to_string())?;
        let (lon, lat) = crs.inverse(x, y).ok_or_else(|| {
            format!(
                "failed to inverse-project ({x}, {y}) from {}",
                crs.canonical_name()
            )
        })?;
        arr[0] = Value::from(lon);
        arr[1] = Value::from(lat);
    } else {
        for item in arr {
            inverse_project_coord_tree(crs, item)?;
        }
    }
    Ok(())
}

/// WGS84 ellipsoidal Polar Stereographic forward (`EPSG:3413`, `EPSG:3031`, and general).
#[inline]
pub(super) fn polar_stereo_forward(
    lon_deg: f64,
    lat_deg: f64,
    south: bool,
    central_meridian: f64,
    standard_parallel: f64,
) -> Option<(f64, f64)> {
    if !central_meridian.is_finite()
        || !standard_parallel.is_finite()
        || standard_parallel.abs() <= 0.0
        || standard_parallel.abs() > 90.0
    {
        return None;
    }
    // Reject the antipodal pole (singularity at infinity).
    if (!south && lat_deg <= -89.999) || (south && lat_deg >= 89.999) {
        return None;
    }
    let sign = if south { -1.0 } else { 1.0 };
    let phi = sign * lat_deg.to_radians();
    let rho_scale = polar_stereo_rho_scale(standard_parallel);
    let rho = if phi >= FRAC_PI_2 - 1e-14 {
        0.0
    } else {
        rho_scale * polar_stereo_t(phi)
    };
    let dlam = (lon_deg - central_meridian).to_radians();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();
    let x = rho * sin_dlam;
    let y = if south {
        rho * cos_dlam
    } else {
        -rho * cos_dlam
    };
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Polar Stereographic inverse (`EPSG:3413`, `EPSG:3031`, and general).
#[inline]
pub(super) fn polar_stereo_inverse(
    x: f64,
    y: f64,
    south: bool,
    central_meridian: f64,
    standard_parallel: f64,
) -> Option<(f64, f64)> {
    if !central_meridian.is_finite()
        || !standard_parallel.is_finite()
        || standard_parallel.abs() <= 0.0
        || standard_parallel.abs() > 90.0
    {
        return None;
    }
    let rho = x.hypot(y);
    let rho_scale = polar_stereo_rho_scale(standard_parallel);
    let t_val = rho / rho_scale;

    let dlam = if rho < 1e-12 {
        0.0
    } else if south {
        x.atan2(y)
    } else {
        x.atan2(-y)
    };
    let lon_deg = wrap_lon_180(central_meridian + dlam.to_degrees());

    let chi = FRAC_PI_2 - 2.0 * t_val.atan();
    let mut phi = conformal_to_geodetic_lat(chi);
    // 2 fixed-point refinement iterations for full 53-bit precision
    if t_val > 1e-14 {
        for _ in 0..2 {
            let e_sin = WGS84_E * phi.sin();
            let factor = ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * WGS84_E);
            phi = FRAC_PI_2 - 2.0 * (t_val * factor).atan();
        }
    } else {
        phi = FRAC_PI_2;
    }
    let sign = if south { -1.0 } else { 1.0 };
    let lat_deg = (sign * phi).to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// CF-Convention rotated pole forward transform: standard WGS84 `(lon, lat)` -> rotated `(rlon, rlat)` degrees.
///
/// Matches CF `rotated_latitude_longitude` / PROJ `Pole rotation (netCDF CF convention)`.
#[inline]
pub(super) fn rotated_pole_forward(
    lon_deg: f64,
    lat_deg: f64,
    pole_lon_deg: f64,
    pole_lat_deg: f64,
    north_pole_lon_deg: f64,
) -> Option<(f64, f64)> {
    if !pole_lon_deg.is_finite()
        || !pole_lat_deg.is_finite()
        || pole_lat_deg.abs() > 90.0
        || !north_pole_lon_deg.is_finite()
    {
        return None;
    }
    let phi = lat_deg.to_radians();
    let phi_p = pole_lat_deg.to_radians();
    let dlam = (lon_deg - pole_lon_deg).to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (sin_p, cos_p) = phi_p.sin_cos();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();

    let xp = -sin_p * cos_phi * cos_dlam + cos_p * sin_phi;
    let yp = -cos_phi * sin_dlam;
    let zp = cos_p * cos_phi * cos_dlam + sin_p * sin_phi;

    let rlon = wrap_lon_180(yp.atan2(xp).to_degrees() + north_pole_lon_deg);
    let rlat = zp.atan2(xp.hypot(yp)).to_degrees();
    (rlon.is_finite() && rlat.is_finite()).then_some((rlon, rlat))
}

/// CF-Convention rotated pole inverse transform: rotated `(rlon, rlat)` -> standard WGS84 `(lon, lat)` degrees.
#[inline]
pub(super) fn rotated_pole_inverse(
    rlon_deg: f64,
    rlat_deg: f64,
    pole_lon_deg: f64,
    pole_lat_deg: f64,
    north_pole_lon_deg: f64,
) -> Option<(f64, f64)> {
    if !pole_lon_deg.is_finite()
        || !pole_lat_deg.is_finite()
        || pole_lat_deg.abs() > 90.0
        || !north_pole_lon_deg.is_finite()
        || !(-90.0001..=90.0001).contains(&rlat_deg)
    {
        return None;
    }
    let rphi = rlat_deg.clamp(-90.0, 90.0).to_radians();
    let rlam = (rlon_deg - north_pole_lon_deg).to_radians();
    let phi_p = pole_lat_deg.to_radians();
    let (sin_rphi, cos_rphi) = rphi.sin_cos();
    let (sin_rlam, cos_rlam) = rlam.sin_cos();
    let (sin_p, cos_p) = phi_p.sin_cos();

    let xp = cos_rphi * cos_rlam;
    let yp = cos_rphi * sin_rlam;
    let zp = sin_rphi;

    let xs = -sin_p * xp + cos_p * zp;
    let ys = -yp;
    let zs = cos_p * xp + sin_p * zp;

    let lon = wrap_lon_180(pole_lon_deg + ys.atan2(xs).to_degrees());
    let lat = zs.atan2(xs.hypot(ys)).to_degrees();
    (lon.is_finite() && lat.is_finite()).then_some((lon, lat))
}

/// WGS84 ellipsoidal Geostationary Satellite forward transform (GOES-R `sweep_x = true`, Meteosat `sweep_x = false`).
///
/// Returns scanning-angle meters `(x, y) = (height_m * angle_x_rad, height_m * angle_y_rad)`.
/// Returns `None` for points beyond the satellite horizon (back hemisphere of the ellipsoid).
#[inline]
pub(super) fn geostationary_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    height_m: f64,
    sweep_x: bool,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !height_m.is_finite() || height_m <= 0.0 {
        return None;
    }
    let orbit_r = WGS84_A + height_m;
    let phi = lat_deg.to_radians();
    let dlam = wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();

    let n_rad = WGS84_A / (1.0 - WGS84_E2 * sin_phi * sin_phi).sqrt();
    let px = n_rad * cos_phi * cos_dlam;
    let py = n_rad * cos_phi * sin_dlam;
    let pz = n_rad * (1.0 - WGS84_E2) * sin_phi;

    // Exact ellipsoidal horizon visibility test: dot(outward_normal, to_satellite) >= 0 <=> px >= a^2 / H.
    if px < (WGS84_A * WGS84_A) / orbit_r {
        return None;
    }

    let vx = orbit_r - px;
    let vy = py;
    let vz = pz;

    let (ax, ay) = if sweep_x {
        (vy.atan2(vx.hypot(vz)), vz.atan2(vx))
    } else {
        (vy.atan2(vx), vz.atan2(vx.hypot(vy)))
    };

    let x = height_m * ax;
    let y = height_m * ay;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Geostationary Satellite inverse transform.
///
/// Maps scanning-angle meters `(x, y)` back to WGS84 `(lon_deg, lat_deg)`, returning `None`
/// for rays that miss the WGS84 ellipsoid (outer space / off-limb pixels).
#[inline]
pub(super) fn geostationary_inverse(
    x: f64,
    y: f64,
    lon0_deg: f64,
    height_m: f64,
    sweep_x: bool,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !height_m.is_finite() || height_m <= 0.0 {
        return None;
    }
    let ax = x / height_m;
    let ay = y / height_m;
    if ax.abs() >= FRAC_PI_2 || ay.abs() >= FRAC_PI_2 {
        return None;
    }
    let (sin_ax, cos_ax) = ax.sin_cos();
    let (sin_ay, cos_ay) = ay.sin_cos();

    let (dx, dy, dz) = if sweep_x {
        (cos_ax * cos_ay, sin_ax, cos_ax * sin_ay)
    } else {
        (cos_ay * cos_ax, cos_ay * sin_ax, sin_ay)
    };

    let orbit_r = WGS84_A + height_m;
    let rab = 1.0 / (1.0 - WGS84_E2);
    let a_coef = dx * dx + dy * dy + rab * dz * dz;
    let b_coef = orbit_r * dx;
    let c_coef = orbit_r * orbit_r - WGS84_A * WGS84_A;
    let disc = b_coef * b_coef - a_coef * c_coef;
    if disc < 0.0 || !disc.is_finite() || a_coef <= 0.0 {
        return None;
    }
    let t = (b_coef - disc.sqrt()) / a_coef;
    if t <= 0.0 || !t.is_finite() {
        return None;
    }

    let px = orbit_r - t * dx;
    let py = t * dy;
    let pz = t * dz;

    let lon_deg = wrap_lon_180(lon0_deg + py.atan2(px).to_degrees());
    let lat_deg = (rab * pz).atan2(px.hypot(py)).to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Standard parallel (`30°`) scale factor `k0` for NSIDC EASE-Grid 2.0 Global (`EPSG:6933`).
#[inline]
fn ease_grid2_global_k0() -> f64 {
    polar_stereo_m(30.0_f64.to_radians())
}

/// WGS84 ellipsoidal NSIDC EASE-Grid 2.0 Global (`EPSG:6933`) forward transform (Brodzik et al. 2012).
#[inline]
pub(super) fn ease_grid2_global_forward(lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
    let k0 = ease_grid2_global_k0();
    let x = WGS84_A * k0 * wrap_lon_180(lon_deg).to_radians();
    let y = WGS84_A * authalic_q(lat_deg.to_radians()) / (2.0 * k0);
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal NSIDC EASE-Grid 2.0 Global (`EPSG:6933`) inverse transform (Brodzik et al. 2012).
#[inline]
pub(super) fn ease_grid2_global_inverse(x: f64, y: f64) -> Option<(f64, f64)> {
    let k0 = ease_grid2_global_k0();
    let qp = authalic_qp();
    let max_x = PI * WGS84_A * k0;
    let max_y = WGS84_A * qp / (2.0 * k0);
    if x.abs() > max_x + 1e-3 || y.abs() > max_y + 1e-3 {
        return None;
    }
    let q = ((2.0 * k0 * y) / WGS84_A).clamp(-qp, qp);
    let lat_deg = authalic_q_to_lat(q).to_degrees();
    let lon_deg = (x / (WGS84_A * k0)).to_degrees().clamp(-180.0, 180.0);
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}
