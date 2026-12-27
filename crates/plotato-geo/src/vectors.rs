//! Pure-Rust projection-aware geodesic vector transformation.
//!
//! Maps physical zonal (eastward `u`) and meridional (northward `v`) vector components on the
//! sphere into the local projected map tangent frame `(u_proj, v_proj)` of any
//! [`GeoProjection`] using a 3D unit-sphere finite-difference Jacobian pushforward.
//!
//! Because tangent displacements are evaluated via the great-circle exponential map on the
//! unit sphere (`p * cos(eps) + dir * sin(eps)`), this avoids `1 / cos(lat)` pole
//! singularities on polar/azimuthal projections and falls back smoothly to one-sided
//! differences near antimeridian seams and orthographic limbs.

use crate::projections::{GeoProjection, project_lonlat_shifted, projection_bounds};

#[inline]
fn is_pole_regular_projection(proj: GeoProjection) -> bool {
    proj.is_polar()
        || matches!(
            proj,
            GeoProjection::Orthographic { .. }
                | GeoProjection::Stereographic { .. }
                | GeoProjection::AzimuthalEquidistant { .. }
                | GeoProjection::LambertAzimuthalEqualArea { .. }
                | GeoProjection::Gnomonic { .. }
                | GeoProjection::NearsidePerspective { .. }
                | GeoProjection::Spilhaus
        )
}

/// Convert `(lon_deg, lat_deg)` into `(position, east_unit, north_unit)` on the unit sphere.
#[inline]
pub(crate) fn sphere_enu_frame(lon_deg: f64, lat_deg: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.clamp(-90.0, 90.0).to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let pos = [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat];
    let east = [-sin_lon, cos_lon, 0.0];
    let north = [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat];
    (pos, east, north)
}

/// Step along the unit sphere from `pos` in unit tangent direction `dir` by `eps_rad` radians
/// and return `(lon_deg, lat_deg)`.
#[inline]
fn step_sphere_lonlat(pos: [f64; 3], dir: [f64; 3], eps_rad: f64) -> (f64, f64) {
    let (s, c) = eps_rad.sin_cos();
    let qx = pos[0] * c + dir[0] * s;
    let qy = pos[1] * c + dir[1] * s;
    let qz = (pos[2] * c + dir[2] * s).clamp(-1.0, 1.0);
    let lat_deg = qz.asin().to_degrees().clamp(-90.0, 90.0);
    let lon_deg = qy.atan2(qx).to_degrees();
    (lon_deg, lat_deg)
}

/// Compute the local projected map Jacobian columns `(j_east, j_north)` at `(lon_deg, lat_deg)`.
///
/// `j_east` is `dP / ds_east` and `j_north` is `dP / ds_north` in projected map units per
/// radian of arc on the unit sphere. Returns `None` if the point lies outside the projection's
/// valid domain or the local derivative is degenerate.
pub fn projection_tangent_basis(
    lon_deg: f64,
    lat_deg: f64,
    projection: GeoProjection,
    center_lon: f64,
) -> Option<([f64; 2], [f64; 2])> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !center_lon.is_finite() {
        return None;
    }
    let _p0 = project_lonlat_shifted(lon_deg, lat_deg, projection, center_lon)?;

    let pole_regular = is_pole_regular_projection(projection);
    let eval_lat = if pole_regular {
        lat_deg.clamp(-90.0, 90.0)
    } else if matches!(projection, GeoProjection::Mercator) {
        lat_deg.clamp(-84.95, 84.95)
    } else {
        lat_deg.clamp(-89.92, 89.92)
    };
    let p0_eval = project_lonlat_shifted(lon_deg, eval_lat, projection, center_lon)?;

    let (pos, east, north) = sphere_enu_frame(lon_deg, eval_lat);
    let (xmin, xmax, ymin, ymax) = projection_bounds(projection);
    let jump_x = 0.25 * (xmax - xmin).abs().max(1e-6);
    let jump_y = 0.25 * (ymax - ymin).abs().max(1e-6);
    let not_jump = |a: [f64; 2], b: [f64; 2]| -> bool {
        (b[0] - a[0]).is_finite()
            && (b[1] - a[1]).is_finite()
            && (b[0] - a[0]).abs() <= jump_x
            && (b[1] - a[1]).abs() <= jump_y
    };

    let diff_dir = |dir: [f64; 3], base_eps: f64| -> Option<[f64; 2]> {
        for &eps in &[base_eps, base_eps * 0.1] {
            let (lon_p, lat_p) = step_sphere_lonlat(pos, dir, eps);
            let (lon_m, lat_m) = step_sphere_lonlat(pos, dir, -eps);
            let p_plus = project_lonlat_shifted(lon_p, lat_p, projection, center_lon)
                .filter(|&q| not_jump(p0_eval, q));
            let p_minus = project_lonlat_shifted(lon_m, lat_m, projection, center_lon)
                .filter(|&q| not_jump(p0_eval, q));

            let deriv = match (p_plus, p_minus) {
                (Some(pp), Some(pm)) => {
                    [(pp[0] - pm[0]) / (2.0 * eps), (pp[1] - pm[1]) / (2.0 * eps)]
                }
                (Some(pp), None) => [(pp[0] - p0_eval[0]) / eps, (pp[1] - p0_eval[1]) / eps],
                (None, Some(pm)) => [(p0_eval[0] - pm[0]) / eps, (p0_eval[1] - pm[1]) / eps],
                (None, None) => continue,
            };
            if deriv[0].is_finite() && deriv[1].is_finite() && deriv[0].hypot(deriv[1]) > 1e-14 {
                return Some(deriv);
            }
        }
        None
    };

    let cos_lat = eval_lat.to_radians().cos().abs();
    let eps_north = 1e-5_f64;
    let eps_east = if pole_regular {
        1e-5_f64
    } else {
        1e-5_f64 * cos_lat.max(1e-4)
    };

    let j_east = diff_dir(east, eps_east)?;
    let j_north = diff_dir(north, eps_north)?;
    Some((j_east, j_north))
}

/// Transform a single zonal/meridional vector `(u, v)` at `(lon_deg, lat_deg)` into the
/// projected map tangent frame of `projection` (with central longitude `center_lon`).
///
/// The returned vector `[u_proj, v_proj]` points in the exact projected tangent direction of
/// the geodesic vector `u * e_east + v * e_north` and preserves the true physical magnitude
/// `hypot(u_proj, v_proj) == hypot(u, v)`.
pub fn transform_vector(
    lon_deg: f64,
    lat_deg: f64,
    u: f64,
    v: f64,
    projection: GeoProjection,
    center_lon: f64,
) -> Option<[f64; 2]> {
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    let mag = u.hypot(v);
    if !mag.is_finite() {
        return None;
    }
    if mag == 0.0 {
        project_lonlat_shifted(lon_deg, lat_deg, projection, center_lon)?;
        return Some([0.0, 0.0]);
    }
    let (j_east, j_north) = projection_tangent_basis(lon_deg, lat_deg, projection, center_lon)?;
    let vx = u * j_east[0] + v * j_north[0];
    let vy = u * j_east[1] + v * j_north[1];
    let proj_mag = vx.hypot(vy);
    if !proj_mag.is_finite() || proj_mag <= 1e-15 {
        return None;
    }
    let scale = mag / proj_mag;
    Some([vx * scale, vy * scale])
}

/// Batch-transform zonal/meridional vector components `(u, v)` at `(lon_deg, lat_deg)` into
/// the projected map tangent frame of `projection` (with central longitude `center_lon`).
///
/// Points that are non-finite or lie outside the visible projection domain (e.g. behind an
/// orthographic horizon) produce `(f64::NAN, f64::NAN)`.
pub fn transform_vectors(
    lon_deg: &[f64],
    lat_deg: &[f64],
    u: &[f64],
    v: &[f64],
    projection: GeoProjection,
    center_lon: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = lon_deg.len().min(lat_deg.len()).min(u.len()).min(v.len());
    let mut ut = Vec::with_capacity(n);
    let mut vt = Vec::with_capacity(n);
    for i in 0..n {
        if let Some([tx, ty]) =
            transform_vector(lon_deg[i], lat_deg[i], u[i], v[i], projection, center_lon)
        {
            ut.push(tx);
            vt.push(ty);
        } else {
            ut.push(f64::NAN);
            vt.push(f64::NAN);
        }
    }
    (ut, vt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn north_polar_stereo_rotates_vectors_and_handles_exact_pole() {
        let proj = GeoProjection::NorthPolarStereo { center_lon: 0.0 };

        // At lon = 90E, lat = 60N: east points +Y (up), north points -X (left toward pole).
        let east_90 = transform_vector(90.0, 60.0, 10.0, 0.0, proj, 0.0).unwrap();
        assert!(east_90[0].abs() < 1e-5, "east_90 = {east_90:?}");
        assert!((east_90[1] - 10.0).abs() < 1e-5, "east_90 = {east_90:?}");

        let north_90 = transform_vector(90.0, 60.0, 0.0, 10.0, proj, 0.0).unwrap();
        assert!((north_90[0] + 10.0).abs() < 1e-5, "north_90 = {north_90:?}");
        assert!(north_90[1].abs() < 1e-5, "north_90 = {north_90:?}");

        // At lon = 180E, lat = 70N: east points -X (left), north points -Y (down toward pole).
        let east_180 = transform_vector(180.0, 70.0, 12.0, 0.0, proj, 0.0).unwrap();
        assert!((east_180[0] + 12.0).abs() < 1e-4, "east_180 = {east_180:?}");
        assert!(east_180[1].abs() < 1e-4, "east_180 = {east_180:?}");

        // Exact North Pole (lat = 90.0) must be finite, non-singular, and match the limit.
        let pole_e = transform_vector(90.0, 90.0, 10.0, 0.0, proj, 0.0).unwrap();
        assert!(pole_e[0].abs() < 1e-4, "pole_e = {pole_e:?}");
        assert!((pole_e[1] - 10.0).abs() < 1e-4, "pole_e = {pole_e:?}");

        let pole_n = transform_vector(90.0, 90.0, 0.0, 10.0, proj, 0.0).unwrap();
        assert!((pole_n[0] + 10.0).abs() < 1e-4, "pole_n = {pole_n:?}");
        assert!(pole_n[1].abs() < 1e-4, "pole_n = {pole_n:?}");

        // Conformal 45-deg vector preserves exact magnitude and 45-deg angle between east & north.
        let ne = transform_vector(45.0, 75.0, 10.0, 10.0, proj, 0.0).unwrap();
        assert!((ne[0].hypot(ne[1]) - 10.0_f64.hypot(10.0)).abs() < 1e-9);
    }

    #[test]
    fn south_polar_stereo_rotates_vectors_at_south_pole() {
        let proj = GeoProjection::SouthPolarStereo { center_lon: 0.0 };
        // At lon = 0, lat = -60: x = r*sin(lon) = 0, y = r*cos(lon) > 0.
        // Moving east (+lon) increases x (+X); moving north (+lat) increases r (+Y).
        let east_0 = transform_vector(0.0, -60.0, 8.0, 0.0, proj, 0.0).unwrap();
        assert!((east_0[0] - 8.0).abs() < 1e-4, "east_0 = {east_0:?}");
        assert!(east_0[1].abs() < 1e-4, "east_0 = {east_0:?}");

        let north_0 = transform_vector(0.0, -60.0, 0.0, 8.0, proj, 0.0).unwrap();
        assert!(north_0[0].abs() < 1e-4, "north_0 = {north_0:?}");
        assert!((north_0[1] - 8.0).abs() < 1e-4, "north_0 = {north_0:?}");

        // Exact South Pole (lat = -90.0)
        let pole = transform_vector(0.0, -90.0, 6.0, 8.0, proj, 0.0).unwrap();
        assert!((pole[0].hypot(pole[1]) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn lambert_conformal_matches_analytic_meridian_convergence() {
        let proj = GeoProjection::LambertConformal {
            center_lon: -95.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        };
        // Analytic cone constant n for (33N, 45N)
        let phi1 = 33.0_f64.to_radians();
        let phi2 = 45.0_f64.to_radians();
        let n = (phi1.cos() / phi2.cos()).ln()
            / ((FRAC_PI_4 + 0.5 * phi2).tan() / (FRAC_PI_4 + 0.5 * phi1).tan()).ln();

        let lon: f64 = -75.0;
        let lat: f64 = 40.0;
        // Meridian convergence gamma = n * (lon - center_lon): east tilts CCW by +gamma.
        let gamma = n * (lon - (-95.0)).to_radians();
        let east = transform_vector(lon, lat, 20.0, 0.0, proj, 0.0).unwrap();
        let expected_e = [20.0 * gamma.cos(), 20.0 * gamma.sin()];
        assert!(
            (east[0] - expected_e[0]).abs() < 1e-4 && (east[1] - expected_e[1]).abs() < 1e-4,
            "got {east:?}, expected {expected_e:?}"
        );

        let north = transform_vector(lon, lat, 0.0, 20.0, proj, 0.0).unwrap();
        let expected_n = [-20.0 * gamma.sin(), 20.0 * gamma.cos()];
        assert!(
            (north[0] - expected_n[0]).abs() < 1e-4 && (north[1] - expected_n[1]).abs() < 1e-4,
            "got {north:?}, expected {expected_n:?}"
        );
    }

    #[test]
    fn robinson_tilts_meridians_inward_and_handles_antimeridian() {
        let proj = GeoProjection::Robinson;
        // At (+90E, +60N), parallels are horizontal (+X) and meridians curve inward (-X, +Y).
        let east = transform_vector(90.0, 60.0, 15.0, 0.0, proj, 0.0).unwrap();
        assert!((east[0] - 15.0).abs() < 1e-4, "east = {east:?}");
        assert!(east[1].abs() < 1e-4, "east = {east:?}");

        let north = transform_vector(90.0, 60.0, 0.0, 15.0, proj, 0.0).unwrap();
        assert!(north[0] < -1.0, "expected inward tilt, got {north:?}");
        assert!(
            north[1] > 10.0,
            "expected northward component, got {north:?}"
        );
        assert!((north[0].hypot(north[1]) - 15.0).abs() < 1e-9);

        // Antimeridian seam (+180 and -180) must succeed without wrap jump.
        let seam_pos = transform_vector(180.0, 30.0, 10.0, 5.0, proj, 0.0).unwrap();
        let seam_neg = transform_vector(-180.0, 30.0, 10.0, 5.0, proj, 0.0).unwrap();
        assert!((seam_pos[0].hypot(seam_pos[1]) - 10.0_f64.hypot(5.0)).abs() < 1e-9);
        assert!((seam_neg[0].hypot(seam_neg[1]) - 10.0_f64.hypot(5.0)).abs() < 1e-9);
    }

    #[test]
    fn mercator_preserves_conformal_45_deg_at_high_latitude() {
        let proj = GeoProjection::Mercator;
        let ne = transform_vector(30.0, 60.0, 10.0, 10.0, proj, 0.0).unwrap();
        assert!((ne[0] - 10.0).abs() < 1e-4, "ne = {ne:?}");
        assert!((ne[1] - 10.0).abs() < 1e-4, "ne = {ne:?}");
    }

    #[test]
    fn orthographic_masks_far_hemisphere_and_transforms_batch() {
        let proj = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let (ut, vt) = transform_vectors(
            &[0.0, 180.0, 45.0],
            &[0.0, 0.0, 30.0],
            &[10.0, 10.0, 0.0],
            &[0.0, 0.0, 10.0],
            proj,
            0.0,
        );
        assert_eq!(ut.len(), 3);
        assert!((ut[0] - 10.0).abs() < 1e-5 && vt[0].abs() < 1e-5);
        assert!(ut[1].is_nan() && vt[1].is_nan());
        assert!(ut[2].is_finite() && vt[2].is_finite());
        assert!((ut[2].hypot(vt[2]) - 10.0).abs() < 1e-9);
    }
}
