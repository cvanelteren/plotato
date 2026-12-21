//! Pure-Rust Spherical Hotine Oblique Mercator projection (Snyder 1987, Chapter 9).
//!
//! Coordinates follow `plotato-geo` unit-sphere conventions (`R = 1.0`, `k_0 = 1.0`):
//! - Geographic inputs/outputs are `[lon_deg, lat_deg]` in degrees, with longitude normalized to
//!   `[-180.0, 180.0]`.
//! - Projected coordinates `[x, y]` are dimensionless unit-sphere rectified (north-up at the
//!   projection center) coordinates centered at `(center_lon, center_lat)` (Hotine Variant B,
//!   rectified grid angle `gamma_c = azimuth_deg`).
//!
//! # Formulation
//!
//! At the projection center `C = (center_lon, center_lat)` with central-line azimuth `alpha`
//! (degrees east of north), the right-handed orthonormal frame `(r_c, t_c, p)` on the unit sphere
//! consists of:
//! - `r_c`: outward unit vector at `C`,
//! - `t_c = sin(alpha) * e_c + cos(alpha) * n_c`: unit tangent along the central great circle,
//! - `p = r_c x t_c = -cos(alpha) * e_c + sin(alpha) * n_c`: the oblique pole `(phi_p, lambda_p)`
//!   of Snyder (1987) eqs. (9-7) and (9-8), where `sin(phi_p) = cos(center_lat) * sin(alpha)`.
//!
//! Working directly in `(r_c, t_c, p)` is algebraically identical to Snyder's spherical oblique
//! Mercator equations (9-3) through (9-10) shifted to origin `C` and rectified by `alpha`, while
//! avoiding the removable coordinate singularity in `lambda_p = atan2(-cos(alpha), -sin(phi_c)*sin(alpha))`
//! when `phi_p -> +-90 deg` (e.g., `center_lat = 0 deg`, `azimuth_deg = +-90 deg`).
//!
//! Special cases:
//! - `azimuth_deg = 0 deg` reduces identically to Spherical Transverse Mercator centered at
//!   `(center_lon, center_lat)`.
//! - `center_lat = 0 deg`, `azimuth_deg = 90 deg` reduces identically to Spherical Equatorial
//!   Mercator centered at `center_lon`.

use super::normalize_lon_keep_180;

/// Maximum allowed `|sin(oblique_lat)|` before the oblique-pole singularity (`atanh(+-1) = +-inf`).
const MAX_SIN_OBLIQUE_LAT: f64 = 1.0 - 1e-12;

/// Reduces an angle in degrees to `[-360.0, 360.0]` when its magnitude is large,
/// avoiding overflow when converting to radians.
#[inline]
fn reduce_angle_deg(deg: f64) -> f64 {
    if deg.abs() <= 360.0 {
        deg
    } else {
        deg.rem_euclid(360.0)
    }
}

/// Precomputed trigonometric terms of the center-relative orthonormal frame `(r_c, t_c, p)`.
#[derive(Debug, Clone, Copy)]
struct ObliqueFrame {
    center_lon_norm: f64,
    sin_lat_c: f64,
    cos_lat_c: f64,
    sin_alpha: f64,
    cos_alpha: f64,
}

impl ObliqueFrame {
    #[inline]
    fn new(center_lon: f64, center_lat: f64, azimuth_deg: f64) -> Option<Self> {
        if !center_lon.is_finite() || !center_lat.is_finite() || !azimuth_deg.is_finite() {
            return None;
        }
        let center_lon_norm = normalize_lon_keep_180(center_lon);
        let (sin_lat_c, cos_lat_c) = center_lat.clamp(-90.0, 90.0).to_radians().sin_cos();
        let (sin_alpha, cos_alpha) = reduce_angle_deg(azimuth_deg).to_radians().sin_cos();

        if !center_lon_norm.is_finite()
            || !sin_lat_c.is_finite()
            || !cos_lat_c.is_finite()
            || !sin_alpha.is_finite()
            || !cos_alpha.is_finite()
        {
            return None;
        }

        Some(Self {
            center_lon_norm,
            sin_lat_c,
            cos_lat_c,
            sin_alpha,
            cos_alpha,
        })
    }
}

/// Forward Spherical Hotine Oblique Mercator projection (Snyder 1987, Ch. 9).
///
/// Projects geographic `(lon_deg, lat_deg)` onto rectified unit-sphere coordinates `[x, y]`
/// centered at `(center_lon, center_lat)` with central-line azimuth `azimuth_deg` (degrees east
/// of north).
///
/// Returns `None` if any input is non-finite, if the point coincides with either oblique pole
/// (`|sin(oblique_lat)| >= 1 - 1e-12`), or if the projected coordinates are non-finite.
pub fn forward(
    lon_deg: f64,
    lat_deg: f64,
    center_lon: f64,
    center_lat: f64,
    azimuth_deg: f64,
) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let frame = ObliqueFrame::new(center_lon, center_lat, azimuth_deg)?;

    let dlon_deg = normalize_lon_keep_180(normalize_lon_keep_180(lon_deg) - frame.center_lon_norm);
    let (sin_dlon, cos_dlon) = dlon_deg.to_radians().sin_cos();
    let lat_clamped = lat_deg.clamp(-90.0, 90.0);
    let (sin_lat, cos_lat) = if lat_clamped.abs() > 45.0 {
        let (cos_lat, sin_abs) = (90.0 - lat_clamped.abs()).to_radians().sin_cos();
        (sin_abs.copysign(lat_clamped), cos_lat)
    } else {
        lat_clamped.to_radians().sin_cos()
    };

    // Unit-sphere point P in coordinates rotated so center_lon lies at longitude 0.
    let px = cos_lat * cos_dlon;
    let py = cos_lat * sin_dlon;
    let pz = sin_lat;

    // Coordinates of P in the right-handed oblique basis (r_c, t_c, p):
    //   r_c = (cos_lat_c, 0, sin_lat_c)
    //   t_c = (-cos_alpha * sin_lat_c, sin_alpha, cos_alpha * cos_lat_c)
    //   p   = (-sin_alpha * sin_lat_c, -cos_alpha, sin_alpha * cos_lat_c)
    let c1 = px * frame.cos_lat_c + pz * frame.sin_lat_c;
    let c2 = -px * frame.cos_alpha * frame.sin_lat_c
        + py * frame.sin_alpha
        + pz * frame.cos_alpha * frame.cos_lat_c;
    let c3 = (-px * frame.sin_alpha * frame.sin_lat_c - py * frame.cos_alpha
        + pz * frame.sin_alpha * frame.cos_lat_c)
        .clamp(-1.0, 1.0);

    // Reject the oblique-pole singularities where |sin(oblique_lat)| -> 1 and atanh diverges.
    if c3.abs() >= MAX_SIN_OBLIQUE_LAT {
        return None;
    }

    // Oblique Mercator central-line coordinates (u along central line, v toward oblique pole).
    let u = c2.atan2(c1);
    let v = c3.atanh();

    // Rectify to north-up (x east, y north at the projection center).
    let x = u * frame.sin_alpha - v * frame.cos_alpha;
    let y = u * frame.cos_alpha + v * frame.sin_alpha;

    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some([x, y])
}

/// Inverse Spherical Hotine Oblique Mercator projection (Snyder 1987, Ch. 9).
///
/// Maps rectified unit-sphere coordinates `(x, y)` back to geographic `[lon_deg, lat_deg]` in
/// degrees, with `lon_deg` normalized to `[-180.0, 180.0]` and `lat_deg` in `[-90.0, 90.0]`.
///
/// Returns `None` if any input or intermediate coordinate is non-finite.
pub fn inverse(
    x: f64,
    y: f64,
    center_lon: f64,
    center_lat: f64,
    azimuth_deg: f64,
) -> Option<[f64; 2]> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let frame = ObliqueFrame::new(center_lon, center_lat, azimuth_deg)?;

    // Un-rectify (x, y) back to central-line coordinates (u, v).
    let u = x * frame.sin_alpha + y * frame.cos_alpha;
    let v = -x * frame.cos_alpha + y * frame.sin_alpha;
    if !u.is_finite() || !v.is_finite() {
        return None;
    }

    let (sin_u, cos_u) = u.sin_cos();
    let inv_cosh_v = 1.0 / v.cosh();
    let c1 = cos_u * inv_cosh_v;
    let c2 = sin_u * inv_cosh_v;
    let c3 = v.tanh();

    // Reconstruct the unit-sphere point P in the center_lon-rotated frame.
    let px = c1 * frame.cos_lat_c
        - c2 * frame.cos_alpha * frame.sin_lat_c
        - c3 * frame.sin_alpha * frame.sin_lat_c;
    let py = c2 * frame.sin_alpha - c3 * frame.cos_alpha;
    let pz = c1 * frame.sin_lat_c
        + c2 * frame.cos_alpha * frame.cos_lat_c
        + c3 * frame.sin_alpha * frame.cos_lat_c;

    let lat_deg = pz.atan2(px.hypot(py)).to_degrees().clamp(-90.0, 90.0);
    let dlon_deg = py.atan2(px).to_degrees();
    let lon_deg = normalize_lon_keep_180(frame.center_lon_norm + dlon_deg);

    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    Some([lon_deg, lat_deg])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angular_lon_diff_deg(a: f64, b: f64) -> f64 {
        ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs()
    }

    #[test]
    fn roundtrip_across_azimuths_and_nonzero_centers() {
        let azimuths = [0.0, 30.0, 45.0, -60.0, 90.0, -90.0, 120.0, 180.0];
        let centers = [
            (0.0, 0.0),
            (10.0, 45.0),
            (-120.0, 37.5),
            (150.0, -52.0),
            (-75.25, -33.75),
            (175.0, 20.0),
        ];
        let offsets = [-35.0, -12.5, 0.0, 8.25, 28.0];

        let mut tested = 0usize;
        for &alpha in &azimuths {
            for &(clon, clat) in &centers {
                for &dlon in &offsets {
                    for &dlat in &offsets {
                        let lon = normalize_lon_keep_180(clon + dlon);
                        let lat = (clat + dlat).clamp(-85.0, 85.0);
                        let Some([x, y]) = forward(lon, lat, clon, clat, alpha) else {
                            continue;
                        };
                        let [lon2, lat2] = inverse(x, y, clon, clat, alpha)
                            .expect("inverse should succeed for valid forward output");
                        let err_lon = angular_lon_diff_deg(lon2, lon);
                        let err_lat = (lat2 - lat).abs();
                        assert!(
                            err_lon < 1e-8 && err_lat < 1e-8,
                            "roundtrip failed for center=({clon}, {clat}), alpha={alpha}, \
                             pt=({lon}, {lat}) -> ({x}, {y}) -> ({lon2}, {lat2}): \
                             err=({err_lon:.3e}, {err_lat:.3e})"
                        );
                        tested += 1;
                    }
                }
            }
        }
        assert!(tested > 1000, "expected broad test coverage, got {tested}");
    }

    #[test]
    fn center_maps_to_origin_and_inverses_cleanly() {
        for &alpha in &[0.0, 30.0, 45.0, -60.0, 90.0, -90.0] {
            for &(clon, clat) in &[(0.0, 0.0), (12.5, 48.2), (-118.4, -34.6)] {
                let [x, y] = forward(clon, clat, clon, clat, alpha).unwrap();
                assert!(
                    x.abs() < 1e-14 && y.abs() < 1e-14,
                    "center ({clon}, {clat}) at alpha={alpha} mapped to ({x}, {y})"
                );
                let [lon2, lat2] = inverse(0.0, 0.0, clon, clat, alpha).unwrap();
                assert!(angular_lon_diff_deg(lon2, clon) < 1e-12);
                assert!((lat2 - clat).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn reduces_to_transverse_mercator_at_zero_azimuth() {
        let clon = -75.0_f64;
        let clat = 40.0_f64;
        let lat0 = clat.to_radians();
        for &(lon, lat) in &[
            (-70.0_f64, 43.0_f64),
            (-82.0, 35.0),
            (-60.0, 55.0),
            (-75.0, 0.0),
        ] {
            let [x, y] = forward(lon, lat, clon, clat, 0.0).unwrap();
            let dlon = (lon - clon).to_radians();
            let phi = lat.to_radians();
            let expected_x = (phi.cos() * dlon.sin()).atanh();
            let expected_y = phi.sin().atan2(phi.cos() * dlon.cos()) - lat0;
            assert!(
                (x - expected_x).abs() < 1e-12 && (y - expected_y).abs() < 1e-12,
                "TM mismatch at ({lon}, {lat}): got ({x}, {y}), expected ({expected_x}, {expected_y})"
            );
        }
    }

    #[test]
    fn reduces_to_equatorial_mercator_at_ninety_azimuth() {
        let clon = 20.0;
        for &(lon, lat) in &[(25.0, 10.0), (-10.0, -45.0), (110.0, 70.0), (20.0, 0.0)] {
            let [x, y] = forward(lon, lat, clon, 0.0, 90.0).unwrap();
            let expected_x = (lon - clon).to_radians();
            let expected_y = lat.to_radians().sin().atanh();
            assert!(
                (x - expected_x).abs() < 1e-12 && (y - expected_y).abs() < 1e-12,
                "Mercator mismatch at ({lon}, {lat}): got ({x}, {y}), expected ({expected_x}, {expected_y})"
            );
        }
    }

    #[test]
    fn matches_pyproj_reference_values() {
        // Reference coordinates from PROJ +proj=omerc +R=1 +lonc=... +lat_0=... +alpha=...
        let cases = [
            (5.0, 3.0, 0.0, 0.0, 30.0, 0.0871834820, 0.0525113352),
            (5.0, 3.0, 0.0, 0.0, 45.0, 0.0871741698, 0.0524668609),
            (15.0, 48.0, 10.0, 45.0, 30.0, 0.0583695087, 0.0542160569),
            (
                -115.0,
                40.0,
                -120.0,
                37.0,
                -60.0,
                0.0669420010,
                0.0541876891,
            ),
        ];
        for (lon, lat, clon, clat, alpha, ex, ey) in cases {
            let [x, y] = forward(lon, lat, clon, clat, alpha).unwrap();
            assert!(
                (x - ex).abs() < 1e-9 && (y - ey).abs() < 1e-9,
                "reference mismatch: got ({x:.10}, {y:.10}), expected ({ex:.10}, {ey:.10})"
            );
        }
    }

    #[test]
    fn rectified_projection_is_invariant_under_180_deg_azimuth_flip() {
        for &alpha in &[0.0, 30.0, 45.0, -60.0] {
            let [x1, y1] = forward(22.0, 51.0, 10.0, 45.0, alpha).unwrap();
            let [x2, y2] = forward(22.0, 51.0, 10.0, 45.0, alpha + 180.0).unwrap();
            assert!((x1 - x2).abs() < 1e-12 && (y1 - y2).abs() < 1e-12);
        }
    }

    #[test]
    fn singularities_and_non_finite_inputs_handled_cleanly() {
        // Exact oblique poles for center=(0, 0), alpha=45 deg are at (-90, 45) and (90, -45).
        assert!(forward(-90.0, 45.0, 0.0, 0.0, 45.0).is_none());
        assert!(forward(90.0, -45.0, 0.0, 0.0, 45.0).is_none());
        // Geographic poles are oblique poles when center_lat=0, alpha=90 (Equatorial Mercator).
        assert!(forward(0.0, 90.0, 0.0, 0.0, 90.0).is_none());
        assert!(forward(0.0, -90.0, 0.0, 0.0, 90.0).is_none());

        // Near oblique pole (0.01 deg away) remains finite and roundtrips accurately.
        let [x, y] = forward(-89.99, 45.0, 0.0, 0.0, 45.0).unwrap();
        let [lon2, lat2] = inverse(x, y, 0.0, 0.0, 45.0).unwrap();
        assert!(angular_lon_diff_deg(lon2, -89.99) < 1e-8);
        assert!((lat2 - 45.0).abs() < 1e-8);

        // Center at geographic pole stays non-singular and roundtrips cleanly.
        let [xp, yp] = forward(35.0, 75.0, 10.0, 90.0, 30.0).unwrap();
        let [lonp, latp] = inverse(xp, yp, 10.0, 90.0, 30.0).unwrap();
        assert!(angular_lon_diff_deg(lonp, 35.0) < 1e-8);
        assert!((latp - 75.0).abs() < 1e-8);

        // Non-finite inputs return None without panicking.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(forward(bad, 0.0, 0.0, 0.0, 30.0).is_none());
            assert!(forward(0.0, bad, 0.0, 0.0, 30.0).is_none());
            assert!(forward(0.0, 0.0, bad, 0.0, 30.0).is_none());
            assert!(forward(0.0, 0.0, 0.0, bad, 30.0).is_none());
            assert!(forward(0.0, 0.0, 0.0, 0.0, bad).is_none());

            assert!(inverse(bad, 0.0, 0.0, 0.0, 30.0).is_none());
            assert!(inverse(0.0, bad, 0.0, 0.0, 30.0).is_none());
            assert!(inverse(0.0, 0.0, bad, 0.0, 30.0).is_none());
            assert!(inverse(0.0, 0.0, 0.0, bad, 30.0).is_none());
            assert!(inverse(0.0, 0.0, 0.0, 0.0, bad).is_none());
        }

        // Extreme coordinates in inverse never panic (either finite pole or None on overflow).
        let [lon_inf, lat_inf] = inverse(0.0, 1000.0, 0.0, 0.0, 90.0).unwrap();
        assert!(lon_inf.is_finite() && (lat_inf - 90.0).abs() < 1e-12);
        assert!(inverse(f64::MAX, f64::MAX, 0.0, 0.0, 45.0).is_none());
    }

    #[test]
    fn near_geographic_poles_preserve_full_f64_precision() {
        let configs = [
            (0.0, 0.0, 0.0),
            (10.0, 45.0, 30.0),
            (-120.0, 37.5, -60.0),
            (150.0, -52.0, 45.0),
        ];
        let near_pole_lats = [
            89.999_999,
            -89.999_999,
            89.999_999_5,
            -89.999_999_5,
            89.999_999_9,
            -89.999_999_9,
        ];
        for &(clon, clat, alpha) in &configs {
            for &lat in &near_pole_lats {
                for &lon in &[-135.0, -30.0, 25.0, 140.0] {
                    let [x, y] = forward(lon, lat, clon, clat, alpha).expect("near-pole forward");
                    let [_lon2, lat2] =
                        inverse(x, y, clon, clat, alpha).expect("near-pole inverse");
                    assert!(
                        lat2.abs() < 90.0,
                        "collapsed to exact pole for ({lon}, {lat}) at ({clon}, {clat}, {alpha})"
                    );
                    assert!(
                        (lat2 - lat).abs() < 1e-12,
                        "near-pole lat err {:.3e} at ({lon}, {lat}): got {lat2}",
                        (lat2 - lat).abs()
                    );
                }
            }
        }
    }
}
