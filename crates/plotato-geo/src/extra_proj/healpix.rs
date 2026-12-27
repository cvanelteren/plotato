//! Pure-Rust all-sky HEALPix projection (Calabretta & Roukema 2007, H = 4, K = 3).
//!
//! Maps geographic `(lon_deg, lat_deg)` onto the normalized equal-area HEALPix plane
//! `x in [-pi, pi]`, `y in [-pi/2, pi/2]`:
//! - **Equatorial belt** (`|sin(lat)| <= 2/3`, `|y| <= pi/4`): cylindrical equal-area
//!   `x = dlon`, `y = (3 * pi / 8) * sin(lat)`.
//! - **Polar caps** (`|sin(lat)| > 2/3`, `pi/4 < |y| <= pi/2`): four Collignon-like
//!   equal-area triangular facets per hemisphere with apexes at
//!   `x_c in {-3*pi/4, -pi/4, +pi/4, +3*pi/4}` and `y = +-pi/2`.

use super::normalize_lon_keep_180;
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, PI};

/// Transition threshold `|sin(lat)| = (K - 1) / K = 2 / 3` for HEALPix (H = 4, K = 3).
const EQUATORIAL_SIN_LIMIT: f64 = 2.0 / 3.0;
/// `3 * pi / 8`, vertical scale of the equatorial cylindrical equal-area belt.
const EQUATORIAL_Y_SCALE: f64 = 3.0 * PI / 8.0;
/// `8 / (3 * pi)`, inverse vertical scale of the equatorial belt.
const EQUATORIAL_Y_INV_SCALE: f64 = 8.0 / (3.0 * PI);
/// `sqrt(6)`, used for cancellation-free polar-cap latitude conversions.
const SQRT_6: f64 = 2.449_489_742_783_178;
/// Small boundary tolerance to absorb floating-point rounding on exact edges.
const BOUNDARY_EPS: f64 = 1e-12;

/// Exact vertices of the H = 4, K = 3 HEALPix boundary polygon in counter-clockwise order.
///
/// The 12 base diamonds (4 equatorial, 4 north polar, 4 south polar) are bounded by
/// 18 straight edges: 8 south-cap edges, 1 east equatorial edge, 8 north-cap edges,
/// and 1 west equatorial edge.
const BOUNDARY_VERTICES: [[f64; 2]; 18] = [
    [-PI, -FRAC_PI_4],
    [-3.0 * FRAC_PI_4, -FRAC_PI_2],
    [-FRAC_PI_2, -FRAC_PI_4],
    [-FRAC_PI_4, -FRAC_PI_2],
    [0.0, -FRAC_PI_4],
    [FRAC_PI_4, -FRAC_PI_2],
    [FRAC_PI_2, -FRAC_PI_4],
    [3.0 * FRAC_PI_4, -FRAC_PI_2],
    [PI, -FRAC_PI_4],
    [PI, FRAC_PI_4],
    [3.0 * FRAC_PI_4, FRAC_PI_2],
    [FRAC_PI_2, FRAC_PI_4],
    [FRAC_PI_4, FRAC_PI_2],
    [0.0, FRAC_PI_4],
    [-FRAC_PI_4, FRAC_PI_2],
    [-FRAC_PI_2, FRAC_PI_4],
    [-3.0 * FRAC_PI_4, FRAC_PI_2],
    [-PI, FRAC_PI_4],
];

/// Returns the apex `x_c` in `{-3*pi/4, -pi/4, +pi/4, +3*pi/4}` for a horizontal
/// coordinate `u` in `[-pi, pi]`.
#[inline]
fn polar_lobe_center(u: f64) -> f64 {
    let lobe = (((u + PI) * FRAC_2_PI).floor() as isize).clamp(0, 3);
    -3.0 * FRAC_PI_4 + (lobe as f64) * FRAC_PI_2
}

/// Projects geographic `(lon_deg, lat_deg)` centered at `center_lon` (degrees) into
/// normalized HEALPix coordinates `[x, y]` with `x in [-pi, pi]` and `y in [-pi/2, pi/2]`.
///
/// Returns `None` if any input is non-finite. Latitudes outside `[-90, 90]` are clamped.
pub fn forward(lon_deg: f64, lat_deg: f64, center_lon: f64) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !center_lon.is_finite() {
        return None;
    }
    let lat_clamped = lat_deg.clamp(-90.0, 90.0);
    // Reduce both longitudes into [-180, 180] before subtracting so large finite inputs
    // cannot overflow f64::MAX and produce NaN.
    let lon_norm = normalize_lon_keep_180(lon_deg);
    let center_norm = normalize_lon_keep_180(center_lon);
    let dlon = normalize_lon_keep_180(lon_norm - center_norm).to_radians();
    let sin_lat = lat_clamped.to_radians().sin();

    let (x, y) = if sin_lat.abs() <= EQUATORIAL_SIN_LIMIT {
        let x = dlon.clamp(-PI, PI);
        let y = (EQUATORIAL_Y_SCALE * sin_lat).clamp(-FRAC_PI_4, FRAC_PI_4);
        (x, y)
    } else {
        // Cancellation-free sigma = sqrt(3 * (1 - |sin(lat)|)) = sqrt(6) * sin((90 deg - |lat|) / 2).
        let half_colat = 0.5 * (90.0 - lat_clamped.abs()).to_radians();
        let sigma = SQRT_6 * half_colat.sin();
        let x_c = polar_lobe_center(dlon);
        let x = (x_c + (dlon - x_c) * sigma).clamp(-PI, PI);
        let y =
            (lat_clamped.signum() * (FRAC_PI_2 - FRAC_PI_4 * sigma)).clamp(-FRAC_PI_2, FRAC_PI_2);
        (x, y)
    };
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some([x, y])
}

/// Exact analytic inverse of the HEALPix projection, mapping `[x, y]` back to
/// `[lon_deg, lat_deg]` centered at `center_lon` (degrees).
///
/// Returns `None` if any input is non-finite or `(x, y)` lies outside the HEALPix
/// diamond boundary.
pub fn inverse(x: f64, y: f64, center_lon: f64) -> Option<[f64; 2]> {
    if !x.is_finite() || !y.is_finite() || !center_lon.is_finite() {
        return None;
    }
    let abs_y = y.abs();
    if x.abs() > PI + BOUNDARY_EPS || abs_y > FRAC_PI_2 + BOUNDARY_EPS {
        return None;
    }
    let center_norm = normalize_lon_keep_180(center_lon);

    let (lon_deg, lat_deg) = if abs_y <= FRAC_PI_4 {
        let dlon = x.clamp(-PI, PI);
        let sin_lat = (EQUATORIAL_Y_INV_SCALE * y).clamp(-1.0, 1.0);
        let lat_deg = sin_lat.asin().to_degrees();
        let lon_deg = normalize_lon_keep_180(center_norm + dlon.to_degrees());
        (lon_deg, lat_deg)
    } else {
        let x_c = polar_lobe_center(x);
        let dx = x - x_c;
        // Check the L1 diamond boundary |x - x_c| + |y| <= pi/2 + BOUNDARY_EPS before
        // clamping half_width so points above |y| = pi/2 do not widen into a flat cap.
        let raw_half_width = FRAC_PI_2 - abs_y;
        if dx.abs() > raw_half_width + BOUNDARY_EPS {
            return None;
        }
        let half_width = raw_half_width.max(0.0);
        let sigma = half_width * (2.0 * FRAC_2_PI);
        // Align apex fallback threshold with BOUNDARY_EPS to avoid 45-degree longitude
        // jumps for tolerance-accepted points near the apex.
        let dlon = if half_width <= BOUNDARY_EPS {
            x_c
        } else {
            x_c + (dx / sigma).clamp(-FRAC_PI_4, FRAC_PI_4)
        };
        let abs_lat_deg = 90.0 - 2.0 * (sigma / SQRT_6).clamp(0.0, 1.0).asin().to_degrees();
        let lat_deg = y.signum() * abs_lat_deg;
        let lon_deg = normalize_lon_keep_180(center_norm + dlon.to_degrees());
        (lon_deg, lat_deg)
    };
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    Some([lon_deg, lat_deg])
}

/// Returns the closed counter-clockwise HEALPix boundary polygon in normalized `[x, y]`
/// coordinates, subdividing each straight boundary edge into `n_per_edge.max(1)` segments.
///
/// The returned polygon starts and ends at `[-pi, -pi/4]` and contains
/// `18 * n_per_edge.max(1) + 1` points.
pub fn boundary_points(n_per_edge: usize) -> Vec<[f64; 2]> {
    let steps = n_per_edge.max(1);
    let n_edges = BOUNDARY_VERTICES.len();
    let mut pts = Vec::with_capacity(n_edges * steps + 1);
    for edge in 0..n_edges {
        let a = BOUNDARY_VERTICES[edge];
        let b = BOUNDARY_VERTICES[(edge + 1) % n_edges];
        for i in 0..steps {
            let t = (i as f64) / (steps as f64);
            pts.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    pts.push(BOUNDARY_VERTICES[0]);
    pts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angular_lon_diff_deg(a: f64, b: f64) -> f64 {
        let mut d = (a - b).rem_euclid(360.0);
        if d > 180.0 {
            d -= 360.0;
        }
        d.abs()
    }

    #[test]
    fn constants_are_accurate() {
        assert!((SQRT_6 * SQRT_6 - 6.0).abs() < 1e-15);
        assert!((EQUATORIAL_Y_SCALE * EQUATORIAL_SIN_LIMIT - FRAC_PI_4).abs() < 1e-15);
        assert!((EQUATORIAL_Y_INV_SCALE * FRAC_PI_4 - EQUATORIAL_SIN_LIMIT).abs() < 1e-15);
    }

    #[test]
    fn equatorial_belt_roundtrip() {
        let lons = [
            -180.0, -150.0, -120.0, -90.0, -45.0, -10.0, 0.0, 10.0, 45.0, 90.0, 120.0, 150.0, 180.0,
        ];
        let lats = [-41.8, -30.0, -15.0, -1e-6, 0.0, 1e-6, 15.0, 30.0, 41.8];

        for &lon in &lons {
            for &lat in &lats {
                let [x, y] = forward(lon, lat, 0.0).expect("valid equatorial point");
                assert!((-PI..=PI).contains(&x), "x out of range: {x}");
                assert!(
                    (-FRAC_PI_4..=FRAC_PI_4).contains(&y),
                    "y out of equatorial belt: {y}"
                );

                let [lon_back, lat_back] = inverse(x, y, 0.0).expect("valid inverse");
                assert!(
                    angular_lon_diff_deg(lon, lon_back) < 1e-9,
                    "lon roundtrip failed at ({lon}, {lat}): got {lon_back}"
                );
                assert!(
                    (lat - lat_back).abs() < 1e-9,
                    "lat roundtrip failed at ({lon}, {lat}): got {lat_back}"
                );
            }
        }

        // Exact check at origin and transition latitude.
        let origin = forward(0.0, 0.0, 0.0).unwrap();
        assert!(origin[0].abs() < 1e-15 && origin[1].abs() < 1e-15);

        let lat_x = (2.0_f64 / 3.0).asin().to_degrees();
        let [x_top, y_top] = forward(30.0, lat_x, 0.0).unwrap();
        assert!((x_top - 30.0_f64.to_radians()).abs() < 1e-14);
        assert!((y_top - FRAC_PI_4).abs() < 1e-14);
    }

    #[test]
    fn north_and_south_polar_caps_roundtrip() {
        // Test across all 4 lobes, including interior, near-seam, and near-pole latitudes.
        let lons = [
            -180.0, -179.9, -150.0, -135.0, -100.0, -90.0, -89.9, -60.0, -45.0, -10.0, 0.0, 0.1,
            30.0, 45.0, 80.0, 90.0, 90.1, 120.0, 135.0, 179.9, 180.0,
        ];
        let abs_lats = [41.82, 45.0, 55.0, 65.0, 75.0, 85.0, 89.0, 89.99, 89.999];

        for &lon in &lons {
            for &abs_lat in &abs_lats {
                for sign in [-1.0_f64, 1.0_f64] {
                    let lat = sign * abs_lat;
                    let [x, y] = forward(lon, lat, 0.0).expect("valid polar point");
                    assert!((-PI..=PI).contains(&x), "x out of range: {x}");
                    assert!(
                        y.abs() > FRAC_PI_4 && y.abs() <= FRAC_PI_2,
                        "y out of polar cap: {y}"
                    );

                    let [lon_back, lat_back] = inverse(x, y, 0.0).expect("valid polar inverse");
                    assert!(
                        angular_lon_diff_deg(lon, lon_back) < 1e-9,
                        "polar lon roundtrip failed at ({lon}, {lat}): got {lon_back}"
                    );
                    assert!(
                        (lat - lat_back).abs() < 1e-9,
                        "polar lat roundtrip failed at ({lon}, {lat}): got {lat_back}"
                    );
                }
            }
        }

        // Ultra-near-pole check (0.0001 deg from pole): verify latitude and great-circle accuracy.
        for &lon in &lons {
            for sign in [-1.0_f64, 1.0_f64] {
                let lat = sign * 89.9999;
                let [x, y] = forward(lon, lat, 0.0).expect("ultra-near-pole forward");
                let [lon_back, lat_back] = inverse(x, y, 0.0).expect("ultra-near-pole inverse");
                assert!((lat - lat_back).abs() < 1e-11);
                let gc_lon_err = angular_lon_diff_deg(lon, lon_back) * lat.to_radians().cos();
                assert!(gc_lon_err < 1e-12);
            }
        }
    }

    #[test]
    fn poles_and_apexes() {
        let apex_xs = [-3.0 * FRAC_PI_4, -FRAC_PI_4, FRAC_PI_4, 3.0 * FRAC_PI_4];
        let sample_lons = [-135.0, -45.0, 45.0, 135.0];

        for (&lon, &expected_x) in sample_lons.iter().zip(apex_xs.iter()) {
            for sign in [-1.0_f64, 1.0_f64] {
                let lat = sign * 90.0;
                let [x, y] = forward(lon, lat, 0.0).expect("pole forward");
                assert!((x - expected_x).abs() < 1e-14);
                assert!((y - sign * FRAC_PI_2).abs() < 1e-14);

                let [lon_back, lat_back] = inverse(x, y, 0.0).expect("apex inverse");
                assert!((lon_back - lon).abs() < 1e-12);
                assert!((lat_back - lat).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn antimeridian_and_center_lon_roundtrip() {
        let centers = [-180.0, -137.25, -90.0, 0.0, 90.0, 123.45, 180.0];
        let lons = [
            -540.0, -200.0, -180.0, -179.999, -90.0, 0.0, 90.0, 179.999, 180.0, 200.0, 540.0,
        ];
        let lats = [-85.0, -60.0, -41.8, -10.0, 0.0, 25.0, 41.8, 60.0, 85.0];

        for &center_lon in &centers {
            for &lon in &lons {
                for &lat in &lats {
                    let [x, y] = forward(lon, lat, center_lon).expect("valid shifted forward");
                    assert!((-PI..=PI).contains(&x));
                    assert!((-FRAC_PI_2..=FRAC_PI_2).contains(&y));

                    let [lon_back, lat_back] =
                        inverse(x, y, center_lon).expect("valid shifted inverse");
                    assert!(
                        angular_lon_diff_deg(lon, lon_back) < 1e-9,
                        "shifted lon roundtrip failed (center={center_lon}, lon={lon}, lat={lat}): got {lon_back}"
                    );
                    assert!(
                        (lat - lat_back).abs() < 1e-9,
                        "shifted lat roundtrip failed (center={center_lon}, lon={lon}, lat={lat}): got {lat_back}"
                    );
                }
            }
        }
    }

    #[test]
    fn transition_latitude_continuity() {
        let lat_x = (2.0_f64 / 3.0).asin().to_degrees();
        let eps = 1e-7;
        let lons = [-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0];

        for &lon in &lons {
            for sign in [-1.0_f64, 1.0_f64] {
                let p_eq = forward(lon, sign * (lat_x - eps), 0.0).unwrap();
                let p_exact = forward(lon, sign * lat_x, 0.0).unwrap();
                let p_cap = forward(lon, sign * (lat_x + eps), 0.0).unwrap();

                let d1 = (p_eq[0] - p_exact[0]).hypot(p_eq[1] - p_exact[1]);
                let d2 = (p_cap[0] - p_exact[0]).hypot(p_cap[1] - p_exact[1]);
                assert!(
                    d1 < 1e-6 && d2 < 1e-6,
                    "discontinuity across transition lat at lon={lon}, sign={sign}: d1={d1}, d2={d2}"
                );
            }
        }

        // Also check inverse continuity across y = +-pi/4.
        for &x in &[-PI, -2.0, -FRAC_PI_2, -0.5, 0.0, 0.5, FRAC_PI_2, 2.0, PI] {
            for sign in [-1.0_f64, 1.0_f64] {
                let ll_eq = inverse(x, sign * (FRAC_PI_4 - 1e-8), 0.0).unwrap();
                let ll_exact = inverse(x, sign * FRAC_PI_4, 0.0).unwrap();
                assert!(angular_lon_diff_deg(ll_eq[0], ll_exact[0]) < 1e-5);
                assert!((ll_eq[1] - ll_exact[1]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn outside_diamond_boundary_returns_none() {
        // Outside outer bounding box.
        assert!(inverse(PI + 1e-6, 0.0, 0.0).is_none());
        assert!(inverse(-PI - 1e-6, 0.0, 0.0).is_none());
        assert!(inverse(0.0, FRAC_PI_2 + 1e-6, 0.0).is_none());
        assert!(inverse(0.0, -FRAC_PI_2 - 1e-6, 0.0).is_none());

        // Inside all north and south inter-lobe notches and outer corners.
        let notch_xs = [-PI, -FRAC_PI_2, 0.0, FRAC_PI_2, PI];
        for &nx in &notch_xs {
            for sign in [-1.0_f64, 1.0_f64] {
                assert!(
                    inverse(nx, sign * (FRAC_PI_4 + 1e-5), 0.0).is_none(),
                    "expected None in notch at ({nx}, {})",
                    sign * (FRAC_PI_4 + 1e-5)
                );
                assert!(
                    inverse(nx, sign * 0.375 * PI, 0.0).is_none(),
                    "expected None deep in notch at ({nx}, {})",
                    sign * 0.375 * PI
                );
                assert!(
                    inverse(nx, sign * FRAC_PI_2, 0.0).is_none(),
                    "expected None at notch top ({nx}, {})",
                    sign * FRAC_PI_2
                );
            }
        }

        // Slightly off polar apexes.
        for &apex_x in &[-3.0 * FRAC_PI_4, -FRAC_PI_4, FRAC_PI_4, 3.0 * FRAC_PI_4] {
            for sign in [-1.0_f64, 1.0_f64] {
                assert!(inverse(apex_x + 1e-6, sign * FRAC_PI_2, 0.0).is_none());
                assert!(inverse(apex_x - 1e-6, sign * FRAC_PI_2, 0.0).is_none());
            }
        }
    }

    #[test]
    fn boundary_polygon_continuity_area_and_validity() {
        // n_per_edge = 0 degrades gracefully to 1 segment per edge.
        let p0 = boundary_points(0);
        let p1 = boundary_points(1);
        assert_eq!(p0, p1);
        assert_eq!(p1.len(), 18 + 1);
        assert_eq!(p1.first(), p1.last());

        let pts = boundary_points(8);
        assert_eq!(pts.len(), 18 * 8 + 1);
        assert_eq!(pts.first(), pts.last());

        // Shoelace signed area must equal +3 * pi^2 / 2 (CCW orientation, exact area).
        let mut area2 = 0.0;
        for w in pts.windows(2) {
            area2 += w[0][0] * w[1][1] - w[1][0] * w[0][1];
        }
        let signed_area = 0.5 * area2;
        let expected_area = 1.5 * PI * PI;
        assert!(
            (signed_area - expected_area).abs() < 1e-12,
            "signed_area={signed_area}, expected={expected_area}"
        );

        // Every boundary point must lie inside the valid domain and invert cleanly.
        for &[x, y] in &pts {
            assert!(((-PI - 1e-14)..=(PI + 1e-14)).contains(&x));
            assert!(((-FRAC_PI_2 - 1e-14)..=(FRAC_PI_2 + 1e-14)).contains(&y));
            assert!(
                inverse(x, y, 0.0).is_some(),
                "boundary point ({x}, {y}) failed inverse"
            );
        }

        // For every edge midpoint, stepping outward along the right-hand normal (CCW polygon)
        // must exit the domain, while stepping inward must stay inside.
        let n_edges = BOUNDARY_VERTICES.len();
        for edge in 0..n_edges {
            let a = BOUNDARY_VERTICES[edge];
            let b = BOUNDARY_VERTICES[(edge + 1) % n_edges];
            let mx = 0.5 * (a[0] + b[0]);
            let my = 0.5 * (a[1] + b[1]);
            let ex = b[0] - a[0];
            let ey = b[1] - a[1];
            let len = ex.hypot(ey);
            // Outward unit normal for a CCW polygon is (ey, -ex) / len.
            let nx = ey / len;
            let ny = -ex / len;
            let delta = 1e-4;
            assert!(
                inverse(mx + delta * nx, my + delta * ny, 0.0).is_none(),
                "outward offset on edge {edge} should be None"
            );
            assert!(
                inverse(mx - delta * nx, my - delta * ny, 0.0).is_some(),
                "inward offset on edge {edge} should be Some"
            );
        }
    }

    #[test]
    fn equal_area_jacobian_is_constant() {
        let h_deg: f64 = 1e-5;
        let h_rad = h_deg.to_radians();
        let expected_scale = 3.0 * PI / 8.0;

        let samples = [
            (0.0, 0.0),
            (37.0, 25.0),
            (-115.0, -35.0),
            (-135.0, 55.0),
            (-40.0, 72.0),
            (50.0, -60.0),
            (130.0, -80.0),
        ];
        for &(lon, lat) in &samples {
            let xp = forward(lon + h_deg, lat, 0.0).unwrap();
            let xm = forward(lon - h_deg, lat, 0.0).unwrap();
            let yp = forward(lon, lat + h_deg, 0.0).unwrap();
            let ym = forward(lon, lat - h_deg, 0.0).unwrap();

            let dx_dlon = (xp[0] - xm[0]) / (2.0 * h_rad);
            let dy_dlon = (xp[1] - xm[1]) / (2.0 * h_rad);
            let dx_dlat = (yp[0] - ym[0]) / (2.0 * h_rad);
            let dy_dlat = (yp[1] - ym[1]) / (2.0 * h_rad);

            let det = (dx_dlon * dy_dlat - dx_dlat * dy_dlon).abs();
            let area_scale = det / lat.to_radians().cos();
            assert!(
                (area_scale - expected_scale).abs() < 1e-7,
                "area scale mismatch at ({lon}, {lat}): got {area_scale}, expected {expected_scale}"
            );
        }
    }

    #[test]
    fn handles_non_finite_and_out_of_range_inputs() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(forward(bad, 0.0, 0.0).is_none());
            assert!(forward(0.0, bad, 0.0).is_none());
            assert!(forward(0.0, 0.0, bad).is_none());

            assert!(inverse(bad, 0.0, 0.0).is_none());
            assert!(inverse(0.0, bad, 0.0).is_none());
            assert!(inverse(0.0, 0.0, bad).is_none());
        }

        // Out-of-range latitudes clamp smoothly to the poles without panicking.
        let north = forward(45.0, 120.0, 0.0).expect("clamped north pole");
        assert!((north[0] - FRAC_PI_4).abs() < 1e-14);
        assert!((north[1] - FRAC_PI_2).abs() < 1e-14);

        let south = forward(-45.0, -120.0, 0.0).expect("clamped south pole");
        assert!((south[0] + FRAC_PI_4).abs() < 1e-14);
        assert!((south[1] + FRAC_PI_2).abs() < 1e-14);
    }

    #[test]
    fn forward_large_finite_lon_diff_never_overflows_to_nan() {
        for &(lon, lat, center) in &[
            (1e308, 0.0, -1e308),
            (1e308, 70.0, -1e308),
            (-1e308, -75.0, 1e308),
            (f64::MAX, 20.0, -f64::MAX),
            (-f64::MAX, -80.0, f64::MAX),
        ] {
            let [x, y] = forward(lon, lat, center).expect("finite extreme inputs must succeed");
            assert!(x.is_finite() && y.is_finite(), "non-finite [{x}, {y}]");
            assert!((-PI..=PI).contains(&x) && (-FRAC_PI_2..=FRAC_PI_2).contains(&y));
        }
    }

    #[test]
    fn inverse_large_unnormalized_center_lon_preserves_precision() {
        for &big_center in &[1e20, -1e20, 360.0 * 1e15 + 37.25] {
            let norm_center = normalize_lon_keep_180(big_center);
            for &(x, y) in &[
                (-2.0, 0.1),
                (0.5, -0.3),
                (FRAC_PI_4 + 0.1, 1.2),
                (-FRAC_PI_4 - 0.05, -1.3),
            ] {
                let [lon_big, lat_big] = inverse(x, y, big_center).expect("inverse big center");
                let [lon_ref, lat_ref] = inverse(x, y, norm_center).expect("inverse ref center");
                assert!(
                    angular_lon_diff_deg(lon_big, lon_ref) < 1e-12,
                    "center={big_center} ({x}, {y}): got {lon_big} vs {lon_ref}"
                );
                assert!((lat_big - lat_ref).abs() < 1e-12);
            }
            // Different x values must not collapse to the same longitude.
            let [lon_a, _] = inverse(-1.0, 0.0, big_center).unwrap();
            let [lon_b, _] = inverse(1.0, 0.0, big_center).unwrap();
            assert!(angular_lon_diff_deg(lon_a, lon_b) > 100.0);
        }
    }

    #[test]
    fn inverse_apex_l1_boundary_and_no_45deg_jump() {
        // Points outside the L1 diamond boundary |x - x_c| + |y| <= pi/2 + BOUNDARY_EPS
        // above |y| = pi/2 must be rejected (no flat rectangular cap).
        for &x_c in &[-3.0 * FRAC_PI_4, -FRAC_PI_4, FRAC_PI_4, 3.0 * FRAC_PI_4] {
            for sign in [-1.0_f64, 1.0_f64] {
                assert!(
                    inverse(x_c + 0.6e-12, sign * (FRAC_PI_2 + 0.6e-12), 0.0).is_none(),
                    "flat cap point outside L1 diamond should be rejected"
                );
                assert!(
                    inverse(x_c - 0.6e-12, sign * (FRAC_PI_2 + 0.6e-12), 0.0).is_none(),
                    "flat cap point outside L1 diamond should be rejected"
                );
                // Exact apex within tolerance still succeeds.
                assert!(inverse(x_c, sign * (FRAC_PI_2 + 0.5e-12), 0.0).is_some());
            }
        }

        // No 45-degree longitude discontinuity across sigma = 1e-15 for tolerance-accepted
        // near-apex points.
        let [lon_above, _] = inverse(FRAC_PI_4 + 5e-13, FRAC_PI_2 - 1e-14, 0.0).unwrap();
        let [lon_below, _] = inverse(FRAC_PI_4 + 5e-13, FRAC_PI_2 - 1e-16, 0.0).unwrap();
        assert!(
            angular_lon_diff_deg(lon_above, lon_below) < 1e-12,
            "apex longitude jump: {lon_above} vs {lon_below}"
        );
        assert!(angular_lon_diff_deg(lon_above, 45.0) < 1e-12);
    }
}
