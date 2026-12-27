//! Pure-Rust Spilhaus ocean-centric world map projection.
//!
//! Combines an oblique spherical rotation centered on the Southern/Indian Ocean
//! (`lat = -49.56371678 deg`, `lon = 66.94970198 deg`, `azimuth = 40.17823482 deg`)
//! with the Adams World in a Square II conformal mapping (`m = 1/2`), rotated by
//! 45 degrees and normalized onto the unit square `[-1.0, 1.0]^2`.
//!
//! Both the forward incomplete elliptic integral `F(phi | 1/2)` and the inverse
//! Jacobi elliptic functions `(sn, cn, dn)(u | 1/2)` are evaluated via the
//! arithmetic-geometric mean (AGM) to full IEEE-754 `f64` precision (`< 1e-13`).

use super::normalize_lon_keep_180;
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

/// Spilhaus projection center latitude in degrees.
pub const SPILHAUS_CENTER_LAT_DEG: f64 = -49.563_716_78;
/// Spilhaus projection center longitude in degrees.
pub const SPILHAUS_CENTER_LON_DEG: f64 = 66.949_701_98;
/// Spilhaus projection azimuth in degrees.
pub const SPILHAUS_AZIMUTH_DEG: f64 = 40.178_234_82;

/// Number of AGM iterations for modulus `m = 1/2` (reaches `< 1e-21`, below `f64::EPSILON`).
const AGM_STEPS: usize = 5;

/// Precomputed AGM sequence `a_n` starting from `a_0 = 1`, `b_0 = 1 / sqrt(2)`.
const AGM_A: [f64; AGM_STEPS + 1] = [
    1.0,
    0.853_553_390_593_273_7,
    0.847_224_902_923_494_2,
    0.847_213_084_835_192_9,
    0.847_213_084_793_979_2,
    0.847_213_084_793_979_2,
];

/// Precomputed AGM sequence `b_n` starting from `a_0 = 1`, `b_0 = 1 / sqrt(2)`.
const AGM_B: [f64; AGM_STEPS + 1] = [
    FRAC_1_SQRT_2,
    0.840_896_415_253_714_6,
    0.847_201_266_746_891_6,
    0.847_213_084_752_765_4,
    0.847_213_084_793_979,
    0.847_213_084_793_979_2,
];

/// Precomputed AGM residual sequence `c_n = c_{n-1}^2 / (4 * a_n)` (cancellation-free).
const AGM_C: [f64; AGM_STEPS + 1] = [
    FRAC_1_SQRT_2,
    0.146_446_609_406_726_27,
    0.006_328_487_669_779_617,
    1.181_808_830_133_443_4e-5,
    4.121_368_416_282_58e-11,
    5.012_477_867_596_67e-22,
];

/// Complete elliptic integral of the first kind `K(m = 1/2) = pi / (2 * a_N)`.
const K_HALF: f64 = 1.854_074_677_301_371_7;

/// Scale factor `2^AGM_STEPS * a_N` used by AGM forward/inverse elliptic routines.
const AGM_SCALE: f64 = (1_u32 << AGM_STEPS) as f64 * AGM_A[AGM_STEPS];

/// Oblique spherical rotation parameters derived from `(center_lat, center_lon, azimuth)`:
/// - `alpha = -asin(cos(lat_c) * cos(azi))`
/// - `lambda_0 = lon_c + atan2(tan(azi), -sin(lat_c))`
/// - `beta = pi + atan2(-sin(azi), -tan(lat_c))`
const SIN_ALPHA: f64 = -0.495_558_646_845_972_2;
const COS_ALPHA: f64 = 0.868_574_480_131_778_3;
const LAMBDA_0: f64 = 2.005_719_029_440_384_4;
const BETA: f64 = 2.638_914_185_294_380_5;

/// Small tolerance for inverse domain checks on `[-1.0, 1.0]^2`.
const DOMAIN_TOL: f64 = 1e-9;

/// Wraps an angle in radians into `(-pi, pi]`.
#[inline]
fn wrap_rad(rad: f64) -> f64 {
    let w = (rad + PI).rem_euclid(TAU) - PI;
    if w <= -PI { PI } else { w }
}

/// Evaluates the incomplete elliptic integral of the first kind `F(phi | m = 1/2)`
/// for any finite amplitude `phi` using the branch-free ascending AGM recurrence.
#[inline]
fn elliptic_f_half(phi: f64) -> f64 {
    let mut ph = phi;
    for n in 0..AGM_STEPS {
        let (s, c) = ph.sin_cos();
        let an = AGM_A[n];
        let bn = AGM_B[n];
        // Since `a_n - b_n = 2 * c_{n+1}` and `a_n * c^2 + b_n * s^2 >= b_n > 0`,
        // `atan2` stays strictly within (-pi/2, pi/2) with no branch discontinuities.
        let delta = (2.0 * AGM_C[n + 1] * s * c).atan2(an * c * c + bn * s * s);
        ph = 2.0 * ph - delta;
    }
    ph / AGM_SCALE
}

/// Evaluates Jacobi elliptic functions `(sn, cn, dn)(u | m = 1/2)` via the
/// descending AGM amplitude recurrence.
#[inline]
fn jacobi_sncndn_half(u: f64) -> (f64, f64, f64) {
    let mut ph = AGM_SCALE * u;
    for n in (1..=AGM_STEPS).rev() {
        let arg = ((AGM_C[n] / AGM_A[n]) * ph.sin()).clamp(-1.0, 1.0);
        ph = 0.5 * (ph + arg.asin());
    }
    let (sn, cn) = ph.sin_cos();
    let dn = (1.0 - 0.5 * sn * sn).max(0.5).sqrt();
    (sn, cn, dn)
}

/// Applies the forward Spilhaus oblique spherical rotation `(lon, lat) -> (lon_s, lat_s)` in radians.
/// Also returns `cos(lat_s)` directly from the rotated horizontal components to avoid pole cancellation.
#[inline]
fn oblique_forward(lon_rad: f64, lat_rad: f64) -> (f64, f64, f64) {
    let dlon = lon_rad - LAMBDA_0;
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_dlon, cos_dlon) = dlon.sin_cos();

    let horiz_y = cos_lat * sin_dlon;
    let horiz_x = SIN_ALPHA * cos_lat * cos_dlon + COS_ALPHA * sin_lat;
    let vert_z = SIN_ALPHA * sin_lat - COS_ALPHA * cos_lat * cos_dlon;

    let cos_lat_s = horiz_y.hypot(horiz_x);
    let lat_s = vert_z.atan2(cos_lat_s);
    let lon_s = wrap_rad(BETA + horiz_y.atan2(horiz_x));
    (lon_s, lat_s, cos_lat_s)
}

/// Applies the inverse Spilhaus oblique spherical rotation
/// `(lon_s, sin(lat_s), cos(lat_s)) -> (lon, lat)` in radians.
#[inline]
fn oblique_inverse(lon_s: f64, sin_ls: f64, cos_ls: f64) -> (f64, f64) {
    let dlon_s = lon_s - BETA;
    let (sin_dls, cos_dls) = dlon_s.sin_cos();

    let horiz_y = cos_ls * sin_dls;
    let horiz_x = -COS_ALPHA * sin_ls + SIN_ALPHA * cos_ls * cos_dls;
    let vert_z = SIN_ALPHA * sin_ls + COS_ALPHA * cos_ls * cos_dls;

    let lat = vert_z.atan2(horiz_y.hypot(horiz_x));
    let lon = wrap_rad(LAMBDA_0 + horiz_y.atan2(horiz_x));
    (lon, lat)
}

/// Maps Adams WS II hemisphere coordinates `(x_h, y_h, z_h)` (with `x_h >= 0`,
/// `x_h^2 + y_h^2 + z_h^2 = 1`) onto the Spilhaus square `[-1.0, 1.0]^2`.
#[inline]
fn hemisphere_to_square(x_h: f64, y_h: f64, z_h: f64) -> [f64; 2] {
    // 135-degree rotation around the X-axis aligns the Adams WS II diamond
    // with the Spilhaus square: x_s = -(x_a + y_a)/sqrt(2), y_s = (x_a - y_a)/sqrt(2).
    let xt = x_h;
    let yt = (-y_h - z_h) * FRAC_1_SQRT_2;
    let zt = (y_h - z_h) * FRAC_1_SQRT_2;

    // Exact closed-form separation of the hemisphere coordinates:
    //   xt = cn(U) * cn(V),  yt = sn(U) * dn(V),  zt = dn(U) * sn(V)  (m = 1/2).
    // Use the exact cancellation-free identity yt^2 - zt^2 = 2 * y_h * z_h.
    let y2 = yt * yt;
    let z2 = zt * zt;
    let diff = 2.0 * y_h * z_h;
    let disc = (2.0 * xt).hypot(diff);

    // Both denominators are strictly >= 2.0 everywhere on the hemisphere.
    let s1_sq = (4.0 * y2) / (2.0 + diff + disc);
    let s2_sq = (4.0 * z2) / (2.0 - diff + disc);

    // Compute c1^2 = 1 - s1^2 and c2^2 = 1 - s2^2 without subtractive cancellation.
    let (c1_sq, c2_sq) = if diff <= 0.0 {
        let sum = disc - diff;
        let c2 = if sum > 0.0 {
            (2.0 * xt * xt) / sum
        } else {
            0.0
        };
        (0.5 * sum, c2)
    } else {
        let sum = disc + diff;
        let c1 = (2.0 * xt * xt) / sum;
        (c1, 0.5 * sum)
    };

    let s1 = if s1_sq == 0.0 {
        0.0
    } else {
        s1_sq.max(0.0).sqrt().copysign(yt)
    };
    let s2 = if s2_sq == 0.0 {
        0.0
    } else {
        s2_sq.max(0.0).sqrt().copysign(zt)
    };
    let c1 = c1_sq.max(0.0).sqrt();
    let c2 = c2_sq.max(0.0).sqrt();

    let psi1 = s1.atan2(c1);
    let psi2 = s2.atan2(c2);

    let x = (elliptic_f_half(psi1) / K_HALF).clamp(-1.0, 1.0);
    let y = (elliptic_f_half(psi2) / K_HALF).clamp(-1.0, 1.0);
    [x, y]
}

/// Converts oblique spherical coordinates `(lon_s, lat_s, cos_lat_s)` onto `[-1.0, 1.0]^2`.
#[inline]
fn project_from_oblique(lon_s: f64, lat_s: f64, cos_lat_s: f64) -> Option<[f64; 2]> {
    // Conformal hemisphere reduction: lambda' = lon_s / 2, sin(phi') = tan(lat_s / 2),
    // cos(phi') = sqrt(cos(lat_s)) / cos(lat_s / 2) (cancellation-free near oblique poles).
    let half_lon = 0.5 * lon_s;
    let (sin_half_lat, cos_half_lat) = (0.5 * lat_s).sin_cos();
    let sp = (sin_half_lat / cos_half_lat).clamp(-1.0, 1.0);
    let cp = (cos_lat_s.max(0.0).sqrt() / cos_half_lat).min(1.0);
    let (sin_hl, cos_hl) = half_lon.sin_cos();

    let [x, y] = hemisphere_to_square(cp * cos_hl, cp * sin_hl, sp);
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some([x, y])
}

/// Evaluates oblique spherical coordinates and oblique-frame unit vector `(x_s, y_s, z_s)`
/// for a finite geographic point `(lon_deg, lat_deg)`.
#[inline]
fn oblique_point(lon_deg: f64, lat_deg: f64) -> Option<([f64; 3], f64, f64, f64)> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
    let lat_rad = lat_deg.clamp(-90.0, 90.0).to_radians();
    let (lon_s, lat_s, cos_lat_s) = oblique_forward(lon_rad, lat_rad);
    let (sin_lons, cos_lons) = lon_s.sin_cos();
    let u = [cos_lat_s * cos_lons, cos_lat_s * sin_lons, lat_s.sin()];
    Some((u, lon_s, lat_s, cos_lat_s))
}

/// Projects geographic coordinates `(lon_deg, lat_deg)` onto the Spilhaus ocean-centric
/// conformal square `[-1.0, 1.0]^2`.
///
/// Returns `None` if either input is non-finite (`NaN` or `Inf`). Latitudes outside
/// `[-90.0, 90.0]` are clamped to the poles, and longitudes wrap modulo 360 degrees.
pub fn forward(lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
    let (_, lon_s, lat_s, cos_lat_s) = oblique_point(lon_deg, lat_deg)?;
    project_from_oblique(lon_s, lat_s, cos_lat_s)
}

/// Maps clamped Spilhaus square coordinates `(x, y)` in `[-1.0, 1.0]^2` to oblique
/// spherical coordinates `(lon_s, sin_ls, cos_ls)` and hemisphere components `(x_h, y_h, z_h)`
/// without subtractive cancellation near any of the four square corners `(+-1, +-1)`.
#[inline]
fn square_to_oblique(x: f64, y: f64) -> (f64, f64, f64, f64, f64, f64) {
    let u = x.clamp(-1.0, 1.0) * K_HALF;
    let v = y.clamp(-1.0, 1.0) * K_HALF;

    let (s1, c1, d1) = jacobi_sncndn_half(u);
    let (s2, c2, d2) = jacobi_sncndn_half(v);

    let xt = c1 * c2;
    let yt = s1 * d2;
    let zt = d1 * s2;

    // Undo the 135-degree X-axis rotation back to Adams WS II hemisphere coordinates,
    // using the exact identity zt^2 - yt^2 = (c1 - c2) * (c1 + c2) to eliminate
    // catastrophic cancellation near all four square corners (+-1, +-1).
    let x_h = xt;
    let (y_h, z_h) = if yt * zt >= 0.0 {
        let denom = yt + zt;
        let y_h = if denom == 0.0 {
            0.0
        } else {
            ((c1 - c2) * (c1 + c2) / denom) * FRAC_1_SQRT_2
        };
        let z_h = (-yt - zt) * FRAC_1_SQRT_2;
        (y_h, z_h)
    } else {
        let y_h = (-yt + zt) * FRAC_1_SQRT_2;
        let z_h = ((c1 - c2) * (c1 + c2) / (yt - zt)) * FRAC_1_SQRT_2;
        (y_h, z_h)
    };

    // Undo conformal hemisphere reduction directly into (sin_ls, cos_ls) without
    // losing 1 - |z_h| = O((x_h^2 + y_h^2)/2) near the oblique poles at (-1,-1) and (+1,+1).
    let inv_one_plus_z2 = 1.0 / (1.0 + z_h * z_h);
    let sin_ls = (2.0 * z_h) * inv_one_plus_z2;
    let cos_ls = (x_h * x_h + y_h * y_h) * inv_one_plus_z2;
    let lon_s = 2.0 * y_h.atan2(x_h);
    (lon_s, sin_ls, cos_ls, x_h, y_h, z_h)
}

/// Maps Spilhaus square coordinates `(x, y)` in `[-1.0, 1.0]^2` back to
/// geographic coordinates `[lon_deg, lat_deg]`.
///
/// Returns `None` if `(x, y)` is non-finite or lies outside `[-1.0, 1.0]^2`.
pub fn inverse(x: f64, y: f64) -> Option<[f64; 2]> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    if x.abs() > 1.0 + DOMAIN_TOL || y.abs() > 1.0 + DOMAIN_TOL {
        return None;
    }

    let (lon_s, sin_ls, cos_ls, _, _, _) = square_to_oblique(x, y);

    let (lon_rad, lat_rad) = oblique_inverse(lon_s, sin_ls, cos_ls);
    let lon_deg = lon_rad.to_degrees().clamp(-180.0, 180.0);
    let lat_deg = lat_rad.to_degrees().clamp(-90.0, 90.0);
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    Some([lon_deg, lat_deg])
}

/// Returns a closed counter-clockwise boundary polygon tracing the unit square `[-1.0, 1.0]^2`
/// with `n_per_edge` segments along each of the four sides (`4 * max(n_per_edge, 1) + 1` points).
pub fn boundary_points(n_per_edge: usize) -> Vec<[f64; 2]> {
    let n = n_per_edge.max(1);
    let mut pts = Vec::with_capacity(4 * n + 1);
    let nf = n as f64;

    // Bottom edge: (-1, -1) -> (+1, -1)
    for i in 0..n {
        let t = i as f64 / nf;
        pts.push([-1.0 + 2.0 * t, -1.0]);
    }
    // Right edge: (+1, -1) -> (+1, +1)
    for i in 0..n {
        let t = i as f64 / nf;
        pts.push([1.0, -1.0 + 2.0 * t]);
    }
    // Top edge: (+1, +1) -> (-1, +1)
    for i in 0..n {
        let t = i as f64 / nf;
        pts.push([1.0 - 2.0 * t, 1.0]);
    }
    // Left edge: (-1, +1) -> (-1, -1)
    for i in 0..n {
        let t = i as f64 / nf;
        pts.push([-1.0, 1.0 - 2.0 * t]);
    }
    // Close the polygon loop.
    pts.push([-1.0, -1.0]);
    pts
}

/// Detects whether the shortest spherical arc between oblique unit vectors `u1` and `u2`
/// crosses the Spilhaus oblique antimeridian seam (`y_s = 0, x_s <= 0`) and returns the
/// exact twin boundary endpoints `(exit_pt, enter_pt)` on `[-1.0, 1.0]^2`.
#[inline]
fn seam_crossing_endpoints(u1: [f64; 3], u2: [f64; 3]) -> Option<([f64; 2], [f64; 2])> {
    let side1 = u1[1] >= 0.0;
    let side2 = u2[1] >= 0.0;
    if side1 == side2 {
        return None;
    }
    let denom = u1[1] - u2[1];
    if denom == 0.0 {
        return None;
    }
    let t = (u1[1] / denom).clamp(0.0, 1.0);
    let cx = (1.0 - t) * u1[0] + t * u2[0];
    if cx > 0.0 {
        return None;
    }
    let cz = (1.0 - t) * u1[2] + t * u2[2];
    let norm = cx.hypot(cz);
    if norm <= 0.0 {
        return None;
    }
    let cos_ls = (-cx / norm).clamp(0.0, 1.0);
    let lat_s = cz.atan2(-cx);
    let lon_s1 = if side1 { PI } else { -PI };
    let e1 = project_from_oblique(lon_s1, lat_s, cos_ls)?;
    let e2 = project_from_oblique(-lon_s1, lat_s, cos_ls)?;
    Some((e1, e2))
}

#[inline]
fn push_distinct(dst: &mut Vec<[f64; 2]>, pt: [f64; 2]) {
    if dst
        .last()
        .is_none_or(|last| (last[0] - pt[0]).abs() > 1e-12 || (last[1] - pt[1]).abs() > 1e-12)
    {
        dst.push(pt);
    }
}

/// Maps a point on the boundary of `[-1.0, 1.0]^2` to its counter-clockwise perimeter
/// parameter `s in [0.0, 8.0)`:
/// - bottom `y = -1`: `[0, 2)`
/// - right  `x = +1`: `[2, 4)`
/// - top    `y = +1`: `[4, 6)`
/// - left   `x = -1`: `[6, 8)`
#[inline]
fn boundary_param(pt: [f64; 2]) -> f64 {
    let [x, y] = pt;
    let db = (y + 1.0).abs();
    let dr = (x - 1.0).abs();
    let dt = (y - 1.0).abs();
    let dl = (x + 1.0).abs();
    let m = db.min(dr).min(dt).min(dl);
    if m == db {
        (x + 1.0).clamp(0.0, 2.0)
    } else if m == dr {
        2.0 + (y + 1.0).clamp(0.0, 2.0)
    } else if m == dt {
        4.0 + (1.0 - x).clamp(0.0, 2.0)
    } else {
        6.0 + (1.0 - y).clamp(0.0, 2.0)
    }
}

#[inline]
fn param_to_boundary_pt(s: f64) -> [f64; 2] {
    let w = s.rem_euclid(8.0);
    if w < 2.0 {
        [-1.0 + w, -1.0]
    } else if w < 4.0 {
        [1.0, -1.0 + (w - 2.0)]
    } else if w < 6.0 {
        [1.0 - (w - 4.0), 1.0]
    } else {
        [-1.0, 1.0 - (w - 6.0)]
    }
}

/// Emits intermediate square-perimeter vertices (including any traversed corners, subdivided
/// so consecutive steps stay `<= 0.25`) along `[-1.0, 1.0]^2` from `s_start` to `s_end`.
fn append_boundary_arc(dst: &mut Vec<[f64; 2]>, s_start: f64, s_end: f64, ccw: bool) {
    let dist = if ccw {
        (s_end - s_start).rem_euclid(8.0)
    } else {
        (s_start - s_end).rem_euclid(8.0)
    };
    let mut cur = 0.0;
    while cur < dist - 1e-9 {
        let s_cur = if ccw {
            (s_start + cur).rem_euclid(8.0)
        } else {
            (s_start - cur).rem_euclid(8.0)
        };
        let to_corner = if ccw {
            let rem = 2.0 - s_cur.rem_euclid(2.0);
            if rem < 1e-9 { 2.0 } else { rem }
        } else {
            let rem = s_cur.rem_euclid(2.0);
            if rem < 1e-9 { 2.0 } else { rem }
        };
        let step = (dist - cur).min(to_corner).min(0.25);
        cur += step;
        if cur < dist - 1e-9 {
            let s_next = if ccw { s_start + cur } else { s_start - cur };
            push_distinct(dst, param_to_boundary_pt(s_next));
        }
    }
}

/// Computes the exact signed spherical area (solid angle in steradians) of a simple geographic
/// polygon ring using Van Oosterom & Strackee's spherical triangle formula (`> 0` for CCW,
/// `< 0` for CW).
fn spherical_signed_area(verts: &[(f64, f64)]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let to_u = |(lon, lat): (f64, f64)| -> [f64; 3] {
        let (sl, cl) = lat.clamp(-90.0, 90.0).to_radians().sin_cos();
        let (so, co) = normalize_lon_keep_180(lon).to_radians().sin_cos();
        [cl * co, cl * so, sl]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let u0 = to_u(verts[0]);
    let mut total = 0.0;
    for i in 1..(verts.len() - 1) {
        let u1 = to_u(verts[i]);
        let u2 = to_u(verts[i + 1]);
        let cx = u1[1] * u2[2] - u1[2] * u2[1];
        let cy = u1[2] * u2[0] - u1[0] * u2[2];
        let cz = u1[0] * u2[1] - u1[1] * u2[0];
        let num = u0[0] * cx + u0[1] * cy + u0[2] * cz;
        let den = 1.0 + dot(u0, u1) + dot(u1, u2) + dot(u2, u0);
        total += 2.0 * num.atan2(den);
    }
    total
}

/// Orders multi-ring output so `rings[0].first()` and `rings.last().last()` maximize Chebyshev
/// separation, ensuring downstream open-polyline ring mergers never bridge distinct closed rings.
fn separate_first_last_rings(mut rings: Vec<Vec<[f64; 2]>>) -> Vec<Vec<[f64; 2]>> {
    let n = rings.len();
    if n < 2 {
        return rings;
    }
    let mut best = (0usize, n - 1);
    let mut best_dist = -1.0_f64;
    for i in 0..n {
        let Some(&a) = rings[i].first() else {
            continue;
        };
        for (j, rj) in rings.iter().enumerate() {
            if i == j {
                continue;
            }
            let Some(&b) = rj.last() else {
                continue;
            };
            let d = (a[0] - b[0]).abs().max((a[1] - b[1]).abs());
            if d > best_dist {
                best_dist = d;
                best = (i, j);
            }
        }
    }
    let (i0, j0) = best;
    let mut ordered = Vec::with_capacity(n);
    let mut slots: Vec<Option<Vec<[f64; 2]>>> = rings.drain(..).map(Some).collect();
    if let Some(first) = slots[i0].take() {
        ordered.push(first);
    }
    for (k, slot) in slots.iter_mut().enumerate() {
        if k != i0
            && k != j0
            && let Some(r) = slot.take()
        {
            ordered.push(r);
        }
    }
    if let Some(last) = slots[j0].take() {
        ordered.push(last);
    }
    ordered
}

/// Clips a geographic polygon ring (closed or unclosed) to the Spilhaus square `[-1.0, 1.0]^2`,
/// splitting along the oblique antimeridian seam and stitching boundary arcs (including traversed
/// corners) according to the polygon's interior orientation.
pub fn clip_polygon(pts: &[(f64, f64)]) -> Vec<Vec<[f64; 2]>> {
    let m = if pts.len() >= 2
        && (pts[0].0 - pts[pts.len() - 1].0).abs() < 1e-9
        && (pts[0].1 - pts[pts.len() - 1].1).abs() < 1e-9
    {
        pts.len() - 1
    } else {
        pts.len()
    };
    if m < 3 {
        return Vec::new();
    }
    let verts = &pts[..m];
    let mut obs = Vec::with_capacity(m);
    let mut xy = Vec::with_capacity(m);
    for &(lon, lat) in verts {
        let Some((u, lon_s, lat_s, cos_lat_s)) = oblique_point(lon, lat) else {
            return project_open_polyline(pts);
        };
        let Some(p) = project_from_oblique(lon_s, lat_s, cos_lat_s) else {
            return project_open_polyline(pts);
        };
        obs.push(u);
        xy.push(p);
    }

    let mut crossings: Vec<Option<([f64; 2], [f64; 2])>> = vec![None; m];
    let mut first_crossing: Option<usize> = None;
    for i in 0..m {
        let j = (i + 1) % m;
        if let Some(pair) = seam_crossing_endpoints(obs[i], obs[j]) {
            crossings[i] = Some(pair);
            if first_crossing.is_none() {
                first_crossing = Some(i);
            }
        }
    }

    let Some(first_c) = first_crossing else {
        let mut ring = Vec::with_capacity(m + 1);
        for &p in &xy {
            push_distinct(&mut ring, p);
        }
        if let Some(&first) = ring.first() {
            ring.push(first);
        }
        return if ring.len() >= 4 {
            vec![ring]
        } else {
            Vec::new()
        };
    };

    let mut chains: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur = Vec::new();
    if let Some((_, enter)) = crossings[first_c] {
        cur.push(enter);
    }
    for step in 1..=m {
        let i = (first_c + step) % m;
        push_distinct(&mut cur, xy[i]);
        if let Some((exit, enter)) = crossings[i] {
            push_distinct(&mut cur, exit);
            if cur.len() >= 2 {
                chains.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            if step < m {
                cur.push(enter);
            }
        }
    }

    let n_chains = chains.len();
    if n_chains == 0 {
        return Vec::new();
    }
    let ccw = spherical_signed_area(verts) > 0.0;
    let in_s: Vec<f64> = chains.iter().map(|c| boundary_param(c[0])).collect();
    let out_s: Vec<f64> = chains
        .iter()
        .map(|c| boundary_param(c.last().copied().unwrap_or(c[0])))
        .collect();

    let mut used = vec![false; n_chains];
    let mut rings: Vec<Vec<[f64; 2]>> = Vec::new();
    for start_idx in 0..n_chains {
        if used[start_idx] {
            continue;
        }
        let mut ring: Vec<[f64; 2]> = Vec::new();
        let mut idx = start_idx;
        for _ in 0..n_chains {
            if used[idx] {
                break;
            }
            used[idx] = true;
            for &p in &chains[idx] {
                push_distinct(&mut ring, p);
            }
            let s_from = out_s[idx];
            let mut best_j: Option<usize> = None;
            let mut best_d = f64::INFINITY;
            for j in 0..n_chains {
                if used[j] && j != start_idx {
                    continue;
                }
                let d = if ccw {
                    (in_s[j] - s_from).rem_euclid(8.0)
                } else {
                    (s_from - in_s[j]).rem_euclid(8.0)
                };
                if d < best_d {
                    best_d = d;
                    best_j = Some(j);
                }
            }
            let Some(next_j) = best_j else {
                break;
            };
            append_boundary_arc(&mut ring, s_from, in_s[next_j], ccw);
            idx = next_j;
            if idx == start_idx {
                if let Some(&first) = ring.first() {
                    ring.push(first);
                }
                break;
            }
        }
        if ring.len() >= 4 {
            rings.push(ring);
        }
    }
    separate_first_last_rings(rings)
}

/// Projects an open geographic polyline `(lon_deg, lat_deg)` onto the Spilhaus square,
/// splitting cleanly at every oblique-antimeridian seam crossing (with exact boundary
/// endpoints on both sides) and at any non-finite vertex.
fn project_open_polyline(pts: &[(f64, f64)]) -> Vec<Vec<[f64; 2]>> {
    const FALLBACK_JUMP: f64 = 0.9;
    let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();
    let mut prev_u: Option<[f64; 3]> = None;

    for &(lon, lat) in pts {
        match oblique_point(lon, lat).and_then(|(u, lon_s, lat_s, cos_ls)| {
            project_from_oblique(lon_s, lat_s, cos_ls).map(|p| (u, p))
        }) {
            Some((u, p)) => {
                if let Some(pu) = prev_u {
                    if let Some((exit_pt, enter_pt)) = seam_crossing_endpoints(pu, u) {
                        push_distinct(&mut current, exit_pt);
                        if current.len() >= 2 {
                            segments.push(std::mem::take(&mut current));
                        } else {
                            current.clear();
                        }
                        current.push(enter_pt);
                    } else if let Some(&prev_p) = current.last()
                        && ((p[0] - prev_p[0]).abs() > FALLBACK_JUMP
                            || (p[1] - prev_p[1]).abs() > FALLBACK_JUMP)
                    {
                        if current.len() >= 2 {
                            segments.push(std::mem::take(&mut current));
                        } else {
                            current.clear();
                        }
                    }
                }
                push_distinct(&mut current, p);
                prev_u = Some(u);
            }
            None => {
                prev_u = None;
                if current.len() >= 2 {
                    segments.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }
    }

    if current.len() >= 2 {
        segments.push(current);
    }
    segments
}

/// Projects a geographic polyline or closed polygon ring onto the Spilhaus square `[-1.0, 1.0]^2`
/// without diagonal seam-wrap chords across the Adams square boundary.
///
/// Closed non-degenerate polygon rings (`pts.len() >= 4` with `first == last` and non-zero
/// spherical area) are clipped cleanly against the square perimeter so continents and lakes
/// wrapping across the oblique antimeridian form exact boundary-closed rings. Open polylines
/// (such as graticules, rivers, borders, and tracks) are split cleanly at every seam crossing
/// with exact boundary endpoints.
pub fn project_polyline(pts: &[(f64, f64)]) -> Vec<Vec<[f64; 2]>> {
    if pts.len() >= 4
        && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && first.0.is_finite()
        && first.1.is_finite()
        && last.0.is_finite()
        && last.1.is_finite()
        && (first.0 - last.0).abs() < 1e-9
        && (first.1 - last.1).abs() < 1e-9
        && pts.iter().all(|&(lo, la)| lo.is_finite() && la.is_finite())
        && spherical_signed_area(&pts[..pts.len() - 1]).abs() > 1e-12
    {
        return clip_polygon(pts);
    }
    project_open_polyline(pts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    fn angular_distance_deg(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
        let (p1, l1) = (lat1.to_radians(), lon1.to_radians());
        let (p2, l2) = (lat2.to_radians(), lon2.to_radians());
        let dphi = p2 - p1;
        let dlam = l2 - l1;
        let a = (0.5 * dphi).sin().powi(2) + p1.cos() * p2.cos() * (0.5 * dlam).sin().powi(2);
        (2.0 * a.clamp(0.0, 1.0).sqrt().asin()).to_degrees()
    }

    #[test]
    fn constants_match_runtime_derivation() {
        let mut a = 1.0_f64;
        let mut b = FRAC_1_SQRT_2;
        let mut c = FRAC_1_SQRT_2;
        for n in 0..=AGM_STEPS {
            assert!((AGM_A[n] - a).abs() < 1e-15, "AGM_A[{n}] mismatch");
            assert!((AGM_B[n] - b).abs() < 1e-15, "AGM_B[{n}] mismatch");
            assert!((AGM_C[n] - c).abs() < 1e-15, "AGM_C[{n}] mismatch");
            let next_a = 0.5 * (a + b);
            let next_b = (a * b).sqrt();
            let next_c = (c * c) / (4.0 * next_a);
            a = next_a;
            b = next_b;
            c = next_c;
        }
        let k_expected = PI / (2.0 * AGM_A[AGM_STEPS]);
        assert!((K_HALF - k_expected).abs() < 1e-15);

        let lat_c = SPILHAUS_CENTER_LAT_DEG.to_radians();
        let lon_c = SPILHAUS_CENTER_LON_DEG.to_radians();
        let azi = SPILHAUS_AZIMUTH_DEG.to_radians();
        let alpha = -(lat_c.cos() * azi.cos()).asin();
        let lambda_0 = lon_c + azi.tan().atan2(-lat_c.sin());
        let beta = PI + (-azi.sin()).atan2(-lat_c.tan());

        assert!((SIN_ALPHA - alpha.sin()).abs() < 1e-15);
        assert!((COS_ALPHA - alpha.cos()).abs() < 1e-15);
        assert!((LAMBDA_0 - lambda_0).abs() < 1e-15);
        assert!((BETA - beta).abs() < 1e-15);
    }

    #[test]
    fn elliptic_and_jacobi_identities() {
        assert!(elliptic_f_half(0.0).abs() < 1e-15);
        assert!((elliptic_f_half(FRAC_PI_2) - K_HALF).abs() < 1e-15);
        assert!((elliptic_f_half(-FRAC_PI_2) + K_HALF).abs() < 1e-15);

        for i in -200..=200 {
            let phi = (i as f64 / 200.0) * FRAC_PI_2;
            let u = elliptic_f_half(phi);
            let (sn, cn, dn) = jacobi_sncndn_half(u);
            assert!((sn - phi.sin()).abs() < 1e-13, "sn mismatch at phi={phi}");
            assert!((cn - phi.cos()).abs() < 1e-13, "cn mismatch at phi={phi}");
            assert!(
                (sn * sn + cn * cn - 1.0).abs() < 1e-14,
                "sn^2 + cn^2 != 1 at u={u}"
            );
            assert!(
                (dn * dn + 0.5 * sn * sn - 1.0).abs() < 1e-14,
                "dn^2 + 0.5 sn^2 != 1 at u={u}"
            );
        }
    }

    #[test]
    fn spilhaus_center_maps_to_origin() {
        let [x, y] = forward(SPILHAUS_CENTER_LON_DEG, SPILHAUS_CENTER_LAT_DEG).unwrap();
        assert!(x.abs() < 1e-13, "center x={x}");
        assert!(y.abs() < 1e-13, "center y={y}");

        let [lon, lat] = inverse(0.0, 0.0).unwrap();
        assert!(
            angular_distance_deg(lon, lat, SPILHAUS_CENTER_LON_DEG, SPILHAUS_CENTER_LAT_DEG)
                < 1e-12
        );
    }

    #[test]
    fn finite_outputs_across_global_grid_and_invalid_inputs() {
        for lon_i in -180..=180 {
            if lon_i % 5 != 0 {
                continue;
            }
            for lat_i in -90..=90 {
                if lat_i % 5 != 0 {
                    continue;
                }
                let pt = forward(lon_i as f64, lat_i as f64);
                assert!(pt.is_some(), "forward returned None at ({lon_i}, {lat_i})");
                let [x, y] = pt.unwrap();
                assert!(x.is_finite() && y.is_finite());
                assert!(
                    (-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y),
                    "out of bounds ({x}, {y}) at ({lon_i}, {lat_i})"
                );
            }
        }

        // Non-finite inputs must return None cleanly without panicking.
        assert!(forward(f64::NAN, 0.0).is_none());
        assert!(forward(0.0, f64::NAN).is_none());
        assert!(forward(f64::INFINITY, 10.0).is_none());
        assert!(forward(10.0, f64::NEG_INFINITY).is_none());
        assert!(inverse(f64::NAN, 0.0).is_none());
        assert!(inverse(0.0, f64::INFINITY).is_none());

        // Points outside [-1, 1]^2 must return None.
        assert!(inverse(1.01, 0.0).is_none());
        assert!(inverse(0.0, -1.01).is_none());
        assert!(inverse(-1.5, 1.5).is_none());

        // Exact square corners must invert cleanly to finite coordinates.
        for &x in &[-1.0, 1.0] {
            for &y in &[-1.0, 1.0] {
                let [lon, lat] = inverse(x, y).unwrap();
                assert!(lon.is_finite() && lat.is_finite());
                assert!((-180.0..=180.0).contains(&lon));
                assert!((-90.0..=90.0).contains(&lat));
            }
        }
    }

    #[test]
    fn roundtrip_accuracy_global_and_square_grids() {
        let mut max_ang_err = 0.0_f64;
        for lon_i in (-180..=180).step_by(6) {
            for lat_i in (-90..=90).step_by(6) {
                let lon = lon_i as f64;
                let lat = lat_i as f64;
                let [x, y] = forward(lon, lat).unwrap();
                let [lon2, lat2] = inverse(x, y).unwrap();
                let err = angular_distance_deg(lon, lat, lon2, lat2);
                max_ang_err = max_ang_err.max(err);
                assert!(
                    err < 1e-7,
                    "forward->inverse angular error {err:.3e} deg at ({lon}, {lat})"
                );
            }
        }
        assert!(
            max_ang_err < 1e-9,
            "expected high precision (< 1e-9 deg), got {max_ang_err:.3e} deg"
        );

        // Inverse -> forward roundtrip on interior of [-1, 1]^2.
        let mut max_xy_err = 0.0_f64;
        for xi in -19..=19 {
            for yi in -19..=19 {
                let x = xi as f64 / 20.0;
                let y = yi as f64 / 20.0;
                let [lon, lat] = inverse(x, y).unwrap();
                let [x2, y2] = forward(lon, lat).unwrap();
                let err = (x - x2).hypot(y - y2);
                max_xy_err = max_xy_err.max(err);
                assert!(
                    err < 1e-7,
                    "inverse->forward error {err:.3e} at ({x}, {y}) -> ({x2}, {y2})"
                );
            }
        }
        assert!(
            max_xy_err < 1e-11,
            "expected inverse->forward error < 1e-11, got {max_xy_err:.3e}"
        );
    }

    #[test]
    fn ocean_continuity_pacific_atlantic_indian_and_southern() {
        // Sampled ocean-interior waypoints (lon_deg, lat_deg) spanning:
        // 1. Trans-Pacific equatorial crossing across the 180-degree antimeridian.
        let pacific_eq: Vec<(f64, f64)> = (0..=40)
            .map(|i| {
                let t = i as f64 / 40.0;
                let lon = 145.0 + t * 115.0; // 145E -> 180 -> 100W
                (lon, 0.0)
            })
            .collect();

        // 2. North-to-South Pacific transect along 160W.
        let pacific_meridional: Vec<(f64, f64)> = (0..=40)
            .map(|i| {
                let t = i as f64 / 40.0;
                (-160.0, 45.0 - t * 105.0)
            })
            .collect();

        // 3. Atlantic transect from Southern Ocean through South & North Atlantic into Arctic.
        let atlantic_path: Vec<(f64, f64)> = (0..=45)
            .map(|i| {
                let t = i as f64 / 45.0;
                let lat = -60.0 + t * 135.0; // -60S -> 75N
                let lon = if lat < 0.0 {
                    -20.0
                } else {
                    -20.0 - 15.0 * (lat / 75.0).sin()
                };
                (lon, lat)
            })
            .collect();

        // 4. Indian Ocean transect from Southern Ocean northward into the central Indian Ocean.
        let indian_path: Vec<(f64, f64)> = (0..=30)
            .map(|i| {
                let t = i as f64 / 30.0;
                (75.0 + 10.0 * (t * PI).sin(), -60.0 + t * 65.0)
            })
            .collect();

        // 5. Full 360-degree circumpolar Southern Ocean ring at 60S linking Pacific, Atlantic, Indian.
        let southern_ring: Vec<(f64, f64)> = (0..=120)
            .map(|i| (-180.0 + 3.0 * i as f64, -60.0))
            .collect();

        for (name, path) in [
            ("Pacific equatorial", pacific_eq),
            ("Pacific meridional", pacific_meridional),
            ("Atlantic north-south", atlantic_path),
            ("Indian Ocean", indian_path),
            ("Southern Ocean circumpolar", southern_ring),
        ] {
            let projected: Vec<[f64; 2]> = path
                .iter()
                .map(|&(lon, lat)| forward(lon, lat).unwrap())
                .collect();
            for (idx, p) in projected.iter().enumerate() {
                assert!(
                    p[0].abs() < 0.96 && p[1].abs() < 0.96,
                    "{name} point {idx} too close to boundary seam: {:?}",
                    p
                );
            }
            for w in projected.windows(2) {
                let step = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                assert!(
                    step < 0.12,
                    "{name} discontinuity detected: step={step:.4} between {:?} and {:?}",
                    w[0],
                    w[1]
                );
            }
        }
    }

    #[test]
    fn boundary_points_forms_closed_unit_square() {
        let pts = boundary_points(16);
        assert_eq!(pts.len(), 65);
        assert_eq!(pts.first(), Some(&[-1.0, -1.0]));
        assert_eq!(pts.last(), Some(&[-1.0, -1.0]));
        assert_eq!(pts[16], [1.0, -1.0]);
        assert_eq!(pts[32], [1.0, 1.0]);
        assert_eq!(pts[48], [-1.0, 1.0]);

        for &[x, y] in &pts {
            assert!(x.is_finite() && y.is_finite());
            assert!((-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y));
            let on_edge = (x.abs() - 1.0).abs() < 1e-12 || (y.abs() - 1.0).abs() < 1e-12;
            assert!(on_edge, "point ({x}, {y}) is not on the unit square border");
        }

        // Edge case: n_per_edge = 0 should gracefully clamp to 1 segment per edge.
        let minimal = boundary_points(0);
        assert_eq!(minimal.len(), 5);
        assert_eq!(minimal.first(), minimal.last());
    }

    #[test]
    fn corner_cancellation_free_forward_and_inverse() {
        // 1. Near (+1, +1) and (-1, -1): verify azimuth lon_s = 2*atan2(y_h, x_h) and
        //    oblique colatitude cos_ls = (x_h^2 + y_h^2) / (1 + z_h^2) remain accurate
        //    even at eps = 1e-5..1e-8 (where geographic f64 hits O(eps^4) quantization).
        //    As eps -> 0 with (1 - eps, 1 - 2*eps): c1 ~ K*eps/sqrt(2), c2 ~ 2*K*eps/sqrt(2),
        //    yt + zt ~ sqrt(2), so x_h = c1*c2 ~ K^2*eps^2 and
        //    y_h = (c1^2 - c2^2)/((yt + zt)*sqrt(2)) ~ -0.75*K^2*eps^2,
        //    giving exact asymptotic azimuth lon_s -> 2*atan2(-0.75, 1.0) (and opposite sign at (-1,-1)).
        let expected_lon_s_pp = 2.0 * (-0.75_f64).atan2(1.0);
        let expected_lon_s_mm = 2.0 * (0.75_f64).atan2(1.0);
        for &eps in &[1e-5_f64, 1e-7, 1e-8] {
            let (lon_pp, sin_pp, cos_pp, _, _, _) = square_to_oblique(1.0 - eps, 1.0 - 2.0 * eps);
            assert!(
                (lon_pp - expected_lon_s_pp).abs().to_degrees() < 1e-4,
                "corner (+1,+1) eps={eps}: lon_s err {:.3e} deg",
                (lon_pp - expected_lon_s_pp).abs().to_degrees()
            );
            assert!(sin_pp < -0.999_999);
            // Asymptotic cos_ls ~ (1^2 + 0.75^2)/2 * (K^2 * eps^2)^2 = 0.78125 * K^4 * eps^4.
            let expected_cos_ls = 0.78125 * K_HALF.powi(4) * eps.powi(4);
            let rel_err = (cos_pp - expected_cos_ls).abs() / expected_cos_ls;
            assert!(
                rel_err < 1e-4,
                "corner (+1,+1) eps={eps}: cos_ls rel err {rel_err:.3e} (got {cos_pp:.3e}, expected {expected_cos_ls:.3e})"
            );

            let (lon_mm, sin_mm, cos_mm, _, _, _) = square_to_oblique(-1.0 + eps, -1.0 + 2.0 * eps);
            assert!(
                (lon_mm - expected_lon_s_mm).abs().to_degrees() < 1e-4,
                "corner (-1,-1) eps={eps}: lon_s err {:.3e} deg",
                (lon_mm - expected_lon_s_mm).abs().to_degrees()
            );
            assert!(sin_mm > 0.999_999);
            let rel_err_mm = (cos_mm - expected_cos_ls).abs() / expected_cos_ls;
            assert!(
                rel_err_mm < 1e-4,
                "corner (-1,-1) eps={eps}: cos_ls rel err {rel_err_mm:.3e}"
            );
        }

        // 2. Near (+1, -1) and (-1, +1): verify z_h = (c1^2 - c2^2) / ((yt - zt) * sqrt(2))
        //    stays accurate to < 1e-4 relative error down to eps = 1e-8.
        //    Asymptotically for (1 - eps, -1 + 2*eps): z_h ~ -1.5 * (K^2 / 2) * eps^2.
        for &eps in &[1e-5_f64, 1e-7, 1e-8] {
            let expected_z_mag = 0.75 * K_HALF * K_HALF * eps * eps;
            let (_, _, _, _, _, z_pm) = square_to_oblique(1.0 - eps, -1.0 + 2.0 * eps);
            let rel_pm = (z_pm + expected_z_mag).abs() / expected_z_mag;
            assert!(
                rel_pm < 1e-4,
                "corner (+1,-1) eps={eps}: z_h rel err {rel_pm:.3e} (got {z_pm:.3e})"
            );

            let (_, _, _, _, _, z_mp) = square_to_oblique(-1.0 + eps, 1.0 - 2.0 * eps);
            let rel_mp = (z_mp - expected_z_mag).abs() / expected_z_mag;
            assert!(
                rel_mp < 1e-4,
                "corner (-1,+1) eps={eps}: z_h rel err {rel_mp:.3e} (got {z_mp:.3e})"
            );
        }

        // 3. Full inverse -> forward roundtrip near all four corners within geographic f64
        //    conditioning limits (O(eps^4) map at pole corners (+1,+1)/(-1,-1), O(eps^2) at (+1,-1)/(-1,+1)).
        for &(x, y, tol) in &[
            (1.0 - 1e-3, 1.0 - 2e-3, 1e-8),
            (-1.0 + 1e-3, -1.0 + 2e-3, 1e-8),
            (1.0 - 1e-5, -1.0 + 2e-5, 1e-10),
            (-1.0 + 1e-5, 1.0 - 2e-5, 1e-10),
            (1.0 - 1e-6, -1.0 + 2e-6, 1e-9),
            (-1.0 + 1e-6, 1.0 - 2e-6, 1e-9),
        ] {
            let [lon, lat] = inverse(x, y).expect("near-corner inverse");
            let [x2, y2] = forward(lon, lat).expect("near-corner forward");
            let err = (x - x2).hypot(y - y2);
            assert!(
                err < tol,
                "near-corner inverse->forward error {err:.3e} at ({x}, {y}) -> ({x2}, {y2})"
            );
        }

        // 4. Forward hemisphere_to_square accuracy near all four corners at eps = 1e-12 and 1e-16
        //    (diff = 2 * y_h * z_h eliminates the ~4.8e-11 / ~2.75e-9 error from y2 - z2).
        for &(cx, cy) in &[(1.0_f64, 1.0_f64), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)] {
            for &eps in &[1e-12_f64, 1e-16] {
                // Construct exact unit-hemisphere point at distance O(eps) from corner.
                let (x_h, y_h, z_h) = if cx * cy > 0.0 {
                    // (+1,+1) has z_h = -1; (-1,-1) has z_h = +1
                    let z_sign = -cx;
                    let x_h = eps;
                    let y_h = 0.5 * eps;
                    let z_h = z_sign * (1.0 - x_h * x_h - y_h * y_h).sqrt();
                    (x_h, y_h, z_h)
                } else {
                    // (+1,-1) has y_h = -1; (-1,+1) has y_h = +1
                    let y_sign = -cx;
                    let x_h = eps;
                    let z_h = 0.5 * eps;
                    let y_h = y_sign * (1.0 - x_h * x_h - z_h * z_h).sqrt();
                    (x_h, y_h, z_h)
                };
                let [fx, fy] = hemisphere_to_square(x_h, y_h, z_h);
                // Invert via square_to_oblique and verify hemisphere recovery to < 1e-13.
                let (_, _, _, rx_h, ry_h, rz_h) = square_to_oblique(fx, fy);
                let hem_err =
                    ((rx_h - x_h).powi(2) + (ry_h - y_h).powi(2) + (rz_h - z_h).powi(2)).sqrt();
                assert!(
                    hem_err < 1e-13,
                    "hemisphere_to_square corner ({cx}, {cy}) eps={eps}: hem_err={hem_err:.3e}"
                );
                // Also verify (fx, fy) stays within < 1e-6 of (cx, cy) for eps=1e-12
                // and < 1e-8 for eps=1e-16 (exact scale is O(sqrt(eps))).
                let corner_dist = (fx - cx).hypot(fy - cy);
                let expected_scale = 3.0 * eps.sqrt();
                assert!(
                    corner_dist < expected_scale,
                    "corner ({cx}, {cy}) eps={eps}: dist={corner_dist:.3e} >= {expected_scale:.3e}"
                );
            }

            // Geographic corner roundtrip stays consistent to < 1e-12 deg.
            let [clon, clat] = inverse(cx, cy).unwrap();
            let [fx, fy] = forward(clon, clat).unwrap();
            let [rlon, rlat] = inverse(fx, fy).unwrap();
            assert!(angular_distance_deg(clon, clat, rlon, rlat) < 1e-12);
        }
    }

    #[test]
    fn large_multi_wrap_longitudes_preserve_precision() {
        for &wraps in &[1e3_f64, 1e6, 1e9, 1e12] {
            let lon_big = 360.0 * wraps + 12.345;
            let lon_rem = lon_big.rem_euclid(360.0);
            let lat = -23.456;
            let [x1, y1] = forward(lon_big, lat).expect("wrapped forward");
            let [x2, y2] = forward(lon_rem, lat).expect("canonical forward");
            let err = (x1 - x2).hypot(y1 - y2);
            assert!(
                err < 1e-14,
                "multi-wrap drift {err:.3e} at wraps={wraps} (lon_big={lon_big})"
            );
        }
    }

    fn point_in_ring(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
        let mut inside = false;
        for w in ring.windows(2) {
            let [x1, y1] = w[0];
            let [x2, y2] = w[1];
            if (y1 > pt[1]) != (y2 > pt[1]) {
                let x_int = x1 + (pt[1] - y1) * (x2 - x1) / (y2 - y1);
                if pt[0] < x_int {
                    inside = !inside;
                }
            }
        }
        inside
    }

    #[test]
    fn seam_splitting_eliminates_top_right_and_bottom_left_wrap_chords() {
        // Exact Eurasia/China coastline edges that previously sliced diagonally across
        // the top-right ocean corner because |dx| < 0.9 and |dy| < 0.9:
        let top_right_1 = [(122.13, 39.17), (121.05, 38.9)];
        let top_right_2 = [(119.7, 37.16), (120.82, 37.87)];
        // Exact South America/Chile edge that previously sliced across the bottom-left corner:
        let bottom_left = [(-70.09, -21.39), (-70.16, -19.76)];

        for (label, edge) in [
            ("top-right chord 1", top_right_1),
            ("top-right chord 2", top_right_2),
            ("bottom-left chord", bottom_left),
        ] {
            let segs = project_polyline(&edge);
            assert_eq!(segs.len(), 2, "{label} must split into 2 segments at seam");
            for seg in &segs {
                assert_eq!(seg.len(), 2);
                let step = (seg[1][0] - seg[0][0]).hypot(seg[1][1] - seg[0][1]);
                assert!(
                    step < 0.05,
                    "{label} residual jump too large ({step:.4}): {seg:?}"
                );
            }
            // Outgoing segment ends on the square boundary, incoming starts on the twin boundary.
            let e1 = *segs[0].last().unwrap();
            let e2 = segs[1][0];
            assert!(
                (e1[0].abs() - 1.0).abs() < 1e-9 || (e1[1].abs() - 1.0).abs() < 1e-9,
                "{label} exit endpoint not on boundary: {e1:?}"
            );
            assert!(
                (e2[0].abs() - 1.0).abs() < 1e-9 || (e2[1].abs() - 1.0).abs() < 1e-9,
                "{label} entry endpoint not on boundary: {e2:?}"
            );
        }
    }

    #[test]
    fn world_coastlines_and_lakes_clip_cleanly_without_corner_wrap_triangles() {
        let mut covers_tl = false;
        let mut covers_tr = false;
        let mut covers_bl = false;
        let mut covers_br = false;

        for (idx, poly) in crate::world_coastlines().iter().enumerate() {
            let rings = project_polyline(poly);
            assert!(
                !rings.is_empty(),
                "coastline polygon {idx} produced 0 rings"
            );

            // Ensure multi-ring outputs keep first.first() and last.last() > 0.9 apart so
            // renderer seam-safe ring filters never merge two distinct closed rings.
            if rings.len() >= 2 {
                let first_pt = rings.first().unwrap()[0];
                let last_pt = *rings.last().unwrap().last().unwrap();
                let sep = (first_pt[0] - last_pt[0])
                    .abs()
                    .max((first_pt[1] - last_pt[1]).abs());
                assert!(
                    sep > 0.9,
                    "coastline {idx} first/last ring separation {sep:.3} <= 0.9"
                );
            }

            for ring in &rings {
                assert!(ring.len() >= 4, "coastline {idx} degenerate ring");
                assert_eq!(ring.first(), ring.last(), "coastline {idx} ring not closed");
                for &[x, y] in ring {
                    assert!(
                        x.is_finite()
                            && y.is_finite()
                            && (-1.0..=1.0).contains(&x)
                            && (-1.0..=1.0).contains(&y),
                        "coastline {idx} point out of unit square: ({x}, {y})"
                    );
                }
                for w in ring.windows(2) {
                    let dx = (w[1][0] - w[0][0]).abs();
                    let dy = (w[1][1] - w[0][1]).abs();
                    assert!(
                        dx < 0.35 && dy < 0.35,
                        "coastline {idx} wrap chord detected: {:?} -> {:?}",
                        w[0],
                        w[1]
                    );
                }

                // All four continental interior corners of the Spilhaus square must be filled:
                if point_in_ring([-0.98, 0.98], ring) {
                    covers_tl = true;
                }
                if point_in_ring([0.98, 0.98], ring) {
                    covers_tr = true;
                }
                if point_in_ring([-0.98, -0.98], ring) {
                    covers_bl = true;
                }
                if point_in_ring([0.98, -0.98], ring) {
                    covers_br = true;
                }
                // Central Southern/Indian Ocean point (0, 0) must remain ocean (not land).
                assert!(
                    !point_in_ring([0.0, 0.0], ring),
                    "coastline {idx} erroneously filled central ocean (0, 0)"
                );
            }
        }

        assert!(
            covers_tl,
            "top-left corner (North America) missing land fill"
        );
        assert!(
            covers_tr,
            "top-right corner (Eurasia/China) missing land fill"
        );
        assert!(
            covers_bl,
            "bottom-left corner (South America) missing land fill"
        );
        assert!(
            covers_br,
            "bottom-right corner (North America) missing land fill"
        );

        // World lakes must also clip cleanly with no wrap chords.
        for (idx, lake) in crate::world_lakes().iter().enumerate() {
            let rings = project_polyline(lake);
            assert!(!rings.is_empty(), "lake {idx} produced 0 rings");
            for ring in &rings {
                assert_eq!(ring.first(), ring.last(), "lake {idx} ring not closed");
                for w in ring.windows(2) {
                    assert!(
                        (w[1][0] - w[0][0]).abs() < 0.35 && (w[1][1] - w[0][1]).abs() < 0.35,
                        "lake {idx} wrap chord: {:?} -> {:?}",
                        w[0],
                        w[1]
                    );
                }
            }
        }
    }

    #[test]
    fn clip_polygon_handles_both_cw_and_ccw_winding_around_corner() {
        // Small geographic square centered on the Spilhaus top-right oblique pole (China):
        // inverse(1, 1) ~= (114.92, 29.71).
        let ccw_box = [
            (110.0, 25.0),
            (120.0, 25.0),
            (120.0, 35.0),
            (110.0, 35.0),
            (110.0, 25.0),
        ];
        let mut cw_box = ccw_box;
        cw_box.reverse();

        for (label, ring_in) in [("CCW", ccw_box), ("CW", cw_box)] {
            let rings = clip_polygon(&ring_in);
            assert_eq!(
                rings.len(),
                1,
                "{label} corner box should form 1 stitched ring"
            );
            assert_eq!(rings[0].first(), rings[0].last());
            assert!(
                point_in_ring([0.99, 0.99], &rings[0]),
                "{label} corner box must cover (+1, +1) corner interior"
            );
            assert!(
                !point_in_ring([0.0, 0.0], &rings[0]),
                "{label} corner box must not cover map center"
            );
        }
    }
}
