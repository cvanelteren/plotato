//! Pure-Rust spherical geodesics, great-circle arcs, forward geodesics, and Tissot indicatrices.
//!
//! All computations operate on the IUGG mean spherical Earth (`R = 6371.0088 km`) using
//! numerically stable unit-sphere vector math and Haversine/Vincenty-sphere formulas.

use std::f64::consts::PI;

/// IUGG mean Earth radius in kilometers (`(2a + b) / 3` for WGS-84).
pub const EARTH_MEAN_RADIUS_KM: f64 = 6371.0088;

/// Wrap longitude in degrees into `[-180.0, 180.0]`, preserving `+180.0`.
#[inline]
fn normalize_lon_deg(lon: f64) -> f64 {
    if !lon.is_finite() {
        return lon;
    }
    if (lon - 180.0).abs() <= 1e-12 {
        return 180.0;
    }
    if (lon + 180.0).abs() <= 1e-12 {
        return -180.0;
    }
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if (wrapped + 180.0).abs() <= 1e-12 && lon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

/// Convert `(lon_deg, lat_deg)` into a 3D unit vector on the unit sphere.
#[inline]
fn lonlat_to_unit_vec(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.clamp(-90.0, 90.0).to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
}

/// Convert a 3D vector on the sphere back into `(lon_deg, lat_deg)`.
#[inline]
fn unit_vec_to_lonlat(v: [f64; 3]) -> (f64, f64) {
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm <= 1e-15 {
        return (0.0, 0.0);
    }
    let x = v[0] / norm;
    let y = v[1] / norm;
    let z = (v[2] / norm).clamp(-1.0, 1.0);
    let lat = z.asin().to_degrees().clamp(-90.0, 90.0);
    let lon = normalize_lon_deg(y.atan2(x).to_degrees());
    (lon, lat)
}

/// Compute the great-circle distance in kilometers between `(lon0, lat0)` and `(lon1, lat1)`
/// using the numerically stable Haversine formula with mean Earth radius `6371.0088 km`.
pub fn haversine_km(lon0: f64, lat0: f64, lon1: f64, lat1: f64) -> f64 {
    if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
        return f64::NAN;
    }
    let lat0_r = lat0.clamp(-90.0, 90.0).to_radians();
    let lat1_r = lat1.clamp(-90.0, 90.0).to_radians();
    let dlat = lat1_r - lat0_r;
    let dlon = (lon1 - lon0).to_radians();
    let s_lat = (0.5 * dlat).sin();
    let s_lon = (0.5 * dlon).sin();
    let a = (s_lat * s_lat + lat0_r.cos() * lat1_r.cos() * s_lon * s_lon).clamp(0.0, 1.0);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());
    EARTH_MEAN_RADIUS_KM * c
}

/// Compute the initial forward azimuth (bearing in degrees clockwise from true North, `[0, 360)`)
/// along the great circle from `(lon0, lat0)` toward `(lon1, lat1)`.
pub fn initial_bearing_deg(lon0: f64, lat0: f64, lon1: f64, lat1: f64) -> f64 {
    if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
        return f64::NAN;
    }
    let phi1 = lat0.clamp(-90.0, 90.0).to_radians();
    let phi2 = lat1.clamp(-90.0, 90.0).to_radians();
    let dlon = (lon1 - lon0).to_radians();
    let y = dlon.sin() * phi2.cos();
    let x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlon.cos();
    y.atan2(x).to_degrees().rem_euclid(360.0)
}

/// Compute the destination `(lon_deg, lat_deg)` reached by travelling `distance_km` along the
/// great circle starting at `(lon_deg, lat_deg)` with initial clockwise-from-North `bearing_deg`.
pub fn destination_point(
    lon_deg: f64,
    lat_deg: f64,
    bearing_deg: f64,
    distance_km: f64,
) -> (f64, f64) {
    if !lon_deg.is_finite()
        || !lat_deg.is_finite()
        || !bearing_deg.is_finite()
        || !distance_km.is_finite()
    {
        return (f64::NAN, f64::NAN);
    }
    let phi1 = lat_deg.clamp(-90.0, 90.0).to_radians();
    let lam1 = lon_deg.to_radians();
    let theta = bearing_deg.to_radians();
    let delta = distance_km / EARTH_MEAN_RADIUS_KM;

    let (sin_phi1, cos_phi1) = phi1.sin_cos();
    let (sin_d, cos_d) = delta.sin_cos();
    let (sin_th, cos_th) = theta.sin_cos();

    let sin_phi2 = (sin_phi1 * cos_d + cos_phi1 * sin_d * cos_th).clamp(-1.0, 1.0);
    let phi2 = sin_phi2.asin();
    let lam2 = lam1 + (sin_th * sin_d * cos_phi1).atan2(cos_d - sin_phi1 * sin_phi2);

    (
        normalize_lon_deg(lam2.to_degrees()),
        phi2.to_degrees().clamp(-90.0, 90.0),
    )
}

/// Sample the exact spherical great-circle geodesic between `(lon0, lat0)` and `(lon1, lat1)`
/// using unit-sphere slerp interpolation, automatically splitting cleanly across the `±180°`
/// antimeridian so trans-Pacific routes never draw horizontal wrap-around streaks.
pub fn geodesic_arc(
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    n_points: usize,
) -> Vec<Vec<(f64, f64)>> {
    if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
        return Vec::new();
    }
    let n = n_points.max(2);
    let p0 = (normalize_lon_deg(lon0), lat0.clamp(-90.0, 90.0));
    let p1 = (normalize_lon_deg(lon1), lat1.clamp(-90.0, 90.0));

    let u0 = lonlat_to_unit_vec(p0.0, p0.1);
    let u1 = lonlat_to_unit_vec(p1.0, p1.1);
    let dot = (u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2]).clamp(-1.0, 1.0);
    let omega = dot.acos();

    let mut raw: Vec<(f64, f64)> = Vec::with_capacity(n);

    if omega <= 1e-12 {
        // Coincident endpoints: emit clean 2-point degenerate arc without NaN division.
        raw.push(p0);
        raw.push(p1);
    } else if omega >= PI - 1e-9 {
        // Exact antipodal endpoints: pick a deterministic orthogonal great-circle plane.
        let ref_axis = if u0[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let cx = u0[1] * ref_axis[2] - u0[2] * ref_axis[1];
        let cy = u0[2] * ref_axis[0] - u0[0] * ref_axis[2];
        let cz = u0[0] * ref_axis[1] - u0[1] * ref_axis[0];
        let cn = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-15);
        let perp = [cx / cn, cy / cn, cz / cn];

        for i in 0..n {
            if i == 0 {
                raw.push(p0);
            } else if i == n - 1 {
                raw.push(p1);
            } else {
                let angle = PI * (i as f64) / ((n - 1) as f64);
                let (sa, ca) = angle.sin_cos();
                let v = [
                    ca * u0[0] + sa * perp[0],
                    ca * u0[1] + sa * perp[1],
                    ca * u0[2] + sa * perp[2],
                ];
                raw.push(unit_vec_to_lonlat(v));
            }
        }
    } else {
        let sin_omega = omega.sin();
        for i in 0..n {
            if i == 0 {
                raw.push(p0);
            } else if i == n - 1 {
                raw.push(p1);
            } else {
                let t = (i as f64) / ((n - 1) as f64);
                let a = ((1.0 - t) * omega).sin() / sin_omega;
                let b = (t * omega).sin() / sin_omega;
                let v = [
                    a * u0[0] + b * u1[0],
                    a * u0[1] + b * u1[1],
                    a * u0[2] + b * u1[2],
                ];
                raw.push(unit_vec_to_lonlat(v));
            }
        }
    }

    split_polyline_antimeridian(&raw)
}

/// Split a `(lon_deg, lat_deg)` polyline cleanly whenever consecutive vertices cross the `±180°`
/// antimeridian, inserting exact linearly interpolated boundary crossings at `±180°`.
fn split_polyline_antimeridian(pts: &[(f64, f64)]) -> Vec<Vec<(f64, f64)>> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = vec![pts[0]];

    for &curr in &pts[1..] {
        let Some(&prev) = current.last() else {
            current.push(curr);
            continue;
        };
        let dlon = curr.0 - prev.0;
        if dlon.abs() > 180.0 {
            if prev.0 > 0.0 && curr.0 < 0.0 {
                // Eastward crossing: +180 -> -180
                let span = (curr.0 + 360.0) - prev.0;
                let frac = if span.abs() > 1e-12 {
                    ((180.0 - prev.0) / span).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let lat_cross = (prev.1 + frac * (curr.1 - prev.1)).clamp(-90.0, 90.0);
                if (180.0 - prev.0).abs() > 1e-9 || (lat_cross - prev.1).abs() > 1e-9 {
                    current.push((180.0, lat_cross));
                }
                if current.len() >= 2 {
                    segments.push(current);
                }
                current = vec![(-180.0, lat_cross)];
                if (curr.0 + 180.0).abs() > 1e-9 || (curr.1 - lat_cross).abs() > 1e-9 {
                    current.push(curr);
                }
            } else {
                // Westward crossing: -180 -> +180
                let span = prev.0 - (curr.0 - 360.0);
                let frac = if span.abs() > 1e-12 {
                    ((prev.0 + 180.0) / span).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let lat_cross = (prev.1 + frac * (curr.1 - prev.1)).clamp(-90.0, 90.0);
                if (prev.0 + 180.0).abs() > 1e-9 || (lat_cross - prev.1).abs() > 1e-9 {
                    current.push((-180.0, lat_cross));
                }
                if current.len() >= 2 {
                    segments.push(current);
                }
                current = vec![(180.0, lat_cross)];
                if (180.0 - curr.0).abs() > 1e-9 || (curr.1 - lat_cross).abs() > 1e-9 {
                    current.push(curr);
                }
            }
        } else {
            current.push(curr);
        }
    }

    if current.len() >= 2 || segments.is_empty() {
        segments.push(current);
    }
    segments
}

/// Generate a true spherical circle of geodesic radius `radius_km` centered at
/// `(lon_deg, lat_deg)` with `n_points` vertices (for Tissot's indicatrix distortion visualization).
pub fn tissot_circle(
    lon_deg: f64,
    lat_deg: f64,
    radius_km: f64,
    n_points: usize,
) -> Vec<(f64, f64)> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !radius_km.is_finite() || radius_km <= 0.0 {
        return Vec::new();
    }
    let n = n_points.max(3);
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        let bearing = 360.0 * (i as f64) / (n as f64);
        ring.push(destination_point(lon_deg, lat_deg, bearing, radius_km));
    }
    ring
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haversine_matches_known_geodesic_distances() {
        // 1 degree along the equator ≈ 111.195 km
        let eq_1deg = haversine_km(0.0, 0.0, 1.0, 0.0);
        assert!(
            (eq_1deg - 111.195).abs() < 0.02,
            "1 deg equator expected ~111.195 km, got {eq_1deg}"
        );

        // New York City (-74.006, 40.7128) -> London (-0.1276, 51.5074) ≈ 5570 km
        let nyc_lon = haversine_km(-74.0060, 40.7128, -0.1276, 51.5074);
        assert!(
            (nyc_lon - 5570.2).abs() < 2.0,
            "NYC->London expected ~5570.2 km, got {nyc_lon}"
        );

        // Zero distance for identical points
        assert_eq!(haversine_km(12.3, 45.6, 12.3, 45.6), 0.0);

        // Antipodal points ≈ pi * R ≈ 20015.1 km
        let antipodal = haversine_km(0.0, 0.0, 180.0, 0.0);
        assert!((antipodal - PI * EARTH_MEAN_RADIUS_KM).abs() < 1e-6);
    }

    #[test]
    fn geodesic_arc_splits_trans_pacific_route_across_antimeridian() {
        // Tokyo (139.7°E, 35.7°N) -> San Francisco (-122.4°W, 37.8°N)
        let segs = geodesic_arc(139.7, 35.7, -122.4, 37.8, 128);
        assert_eq!(
            segs.len(),
            2,
            "Tokyo -> San Francisco should split cleanly into 2 antimeridian segments, got {}",
            segs.len()
        );
        // Verify start & end coordinates match
        assert!((segs[0][0].0 - 139.7).abs() < 1e-9);
        assert!((segs[0][0].1 - 35.7).abs() < 1e-9);
        let last = segs[1].last().unwrap();
        assert!((last.0 - (-122.4)).abs() < 1e-9);
        assert!((last.1 - 37.8).abs() < 1e-9);

        // Verify boundary crossings are at +180 and -180 with matching latitude
        let end_east = segs[0].last().unwrap();
        let start_west = segs[1].first().unwrap();
        assert!((end_east.0 - 180.0).abs() < 1e-9);
        assert!((start_west.0 - (-180.0)).abs() < 1e-9);
        assert!((end_east.1 - start_west.1).abs() < 1e-9);

        // Verify NO consecutive pair inside any segment jumps > 180° (or even > 10°)
        for seg in &segs {
            assert!(seg.len() >= 2);
            for w in seg.windows(2) {
                let dlon = (w[1].0 - w[0].0).abs();
                assert!(
                    dlon < 10.0,
                    "unexpected longitude jump {dlon} in segment: {:?} -> {:?}",
                    w[0],
                    w[1]
                );
            }
        }
    }

    #[test]
    fn geodesic_arc_westward_antimeridian_crossing_splits_cleanly() {
        // San Francisco (-122.4, 37.8) -> Tokyo (139.7, 35.7)
        let segs = geodesic_arc(-122.4, 37.8, 139.7, 35.7, 96);
        assert_eq!(segs.len(), 2);
        assert!((segs[0].last().unwrap().0 - (-180.0)).abs() < 1e-9);
        assert!((segs[1].first().unwrap().0 - 180.0).abs() < 1e-9);
        for seg in &segs {
            for w in seg.windows(2) {
                assert!((w[1].0 - w[0].0).abs() < 10.0);
            }
        }
    }

    #[test]
    fn destination_point_and_tissot_circle_preserve_exact_radius() {
        let dest_east = destination_point(0.0, 0.0, 90.0, 111.19508);
        assert!((dest_east.0 - 1.0).abs() < 1e-3);
        assert!(dest_east.1.abs() < 1e-6);

        let dest_north = destination_point(10.0, 20.0, 0.0, 1000.0);
        assert!((dest_north.0 - 10.0).abs() < 1e-6);
        assert!((haversine_km(10.0, 20.0, dest_north.0, dest_north.1) - 1000.0).abs() < 1e-6);

        let circle = tissot_circle(-45.0, 50.0, 500.0, 64);
        assert_eq!(circle.len(), 64);
        for &(lon, lat) in &circle {
            let d = haversine_km(-45.0, 50.0, lon, lat);
            assert!(
                (d - 500.0).abs() < 1e-5,
                "Tissot vertex ({lon}, {lat}) distance {d} != 500.0 km"
            );
        }
    }
}
