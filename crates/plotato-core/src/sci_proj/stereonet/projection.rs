use std::f64::consts::{FRAC_PI_2, PI, TAU};

use plotato_style::Color;

use super::StereonetKind;
use super::config::EPS;

// ============================================================================
// Core geometry and projection math
// ============================================================================

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-15 { 0.0 } else { v }
}

/// Convert a `(trend_deg, plunge_deg)` lineation into a lower-hemisphere unit vector
/// `[east, north, down]` with `down >= 0`.
///
/// Upper-hemisphere inputs (`down < 0`) are antipodally reflected into the lower
/// hemisphere so undirected axes map smoothly onto the stereonet.
/// Returns `[NaN, NaN, NaN]` when either input is non-finite.
#[inline]
pub fn plunge_trend_to_unit_vec(trend_deg: f64, plunge_deg: f64) -> [f64; 3] {
    if !trend_deg.is_finite() || !plunge_deg.is_finite() {
        return [f64::NAN, f64::NAN, f64::NAN];
    }
    let tr = trend_deg.to_radians();
    let pl = plunge_deg.to_radians();
    let (sin_pl, cos_pl) = pl.sin_cos();
    let (sin_tr, cos_tr) = tr.sin_cos();
    let mut e = cos_pl * sin_tr;
    let mut n = cos_pl * cos_tr;
    let mut d = sin_pl;
    if d < 0.0 {
        e = -e;
        n = -n;
        d = -d;
    }
    [clean_zero(e), clean_zero(n), clean_zero(d)]
}

/// Normalize a 3D vector using max-component scaling so extreme magnitudes
/// (e.g. `1e200` or `1e-200`) never overflow or underflow `f64` squaring.
#[inline]
pub(super) fn normalize_vec3(v: [f64; 3]) -> Option<[f64; 3]> {
    let [x, y, z] = v;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let max_abs = x.abs().max(y.abs()).max(z.abs());
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let sx = x / max_abs;
    let sy = y / max_abs;
    let sz = z / max_abs;
    let norm = (sx * sx + sy * sy + sz * sz).sqrt();
    if !norm.is_finite() || norm <= EPS {
        return None;
    }
    Some([sx / norm, sy / norm, sz / norm])
}

/// Project a lower-hemisphere unit vector `[east, north, down]` (`down >= 0`) onto
/// the 2D unit disk (`+x = East`, `+y = North`).
#[inline]
pub(super) fn project_lower_hemisphere_unit(u: [f64; 3], kind: StereonetKind) -> [f64; 2] {
    let Some([mut e, mut n, mut d]) = normalize_vec3(u) else {
        return [f64::NAN, f64::NAN];
    };
    if d < 0.0 {
        e = -e;
        n = -n;
        d = -d;
    }
    let denom = match kind {
        StereonetKind::Wulff => 1.0 + d,
        StereonetKind::Schmidt => (1.0 + d).sqrt(),
    };
    [clean_zero(e / denom), clean_zero(n / denom)]
}

/// Project a lineation `(trend_deg, plunge_deg)` onto the lower-hemisphere unit disk.
///
/// - `trend_deg`: azimuth clockwise from North (`0 = N`, `90 = E`, `180 = S`, `270 = W`).
/// - `plunge_deg`: inclination downward from horizontal (`0 = primitive circle`, `90 = center`).
/// - Output `[x, y]` uses `+x = East`, `+y = North`, with `x^2 + y^2 <= 1`.
/// - Returns `[NaN, NaN]` for non-finite inputs.
pub fn project_plunge_trend(trend_deg: f64, plunge_deg: f64, kind: StereonetKind) -> [f64; 2] {
    let u = plunge_trend_to_unit_vec(trend_deg, plunge_deg);
    if !u[0].is_finite() {
        return [f64::NAN, f64::NAN];
    }
    project_lower_hemisphere_unit(u, kind)
}

/// Normalize `(strike_deg, dip_deg)` under the right-hand rule into
/// `strike in [0, 360)` and `dip in [0, 90]`.
#[inline]
pub(super) fn normalize_strike_dip(strike_deg: f64, dip_deg: f64) -> (f64, f64) {
    let mut s = strike_deg.rem_euclid(360.0);
    let mut d = dip_deg.rem_euclid(360.0);
    if d > 180.0 {
        d -= 360.0;
    }
    if d < 0.0 {
        d = -d;
        s = (s + 180.0).rem_euclid(360.0);
    }
    if d > 90.0 {
        d = 180.0 - d;
        s = (s + 180.0).rem_euclid(360.0);
    }
    (clean_zero(s.rem_euclid(360.0)), clean_zero(d))
}

/// Compute the lower-hemisphere great-circle trace of a plane given by `(strike_deg, dip_deg)`
/// using the right-hand rule (`dip direction = strike + 90 deg`).
///
/// Samples `n_pts` evenly spaced rake angles in `[0, pi]` from the strike azimuth through
/// the true-dip vector to `strike + 180 deg` (or the full `[0, 2*pi]` primitive circle for
/// a horizontal plane with `dip == 0 deg`). Returns an empty vector if inputs are
/// non-finite or `n_pts == 0`.
pub fn project_strike_dip_plane(
    strike_deg: f64,
    dip_deg: f64,
    kind: StereonetKind,
    n_pts: usize,
) -> Vec<[f64; 2]> {
    if !strike_deg.is_finite() || !dip_deg.is_finite() || n_pts == 0 {
        return Vec::new();
    }
    let (s_deg, d_deg) = normalize_strike_dip(strike_deg, dip_deg);
    let s = s_deg.to_radians();
    let d = d_deg.to_radians();
    let (sin_s, cos_s) = s.sin_cos();
    let (sin_d, cos_d) = d.sin_cos();

    // Orthonormal basis of the plane in [East, North, Down]:
    // strike unit vector along `strike_deg`, dip vector plunging `dip_deg` along `strike_deg + 90 deg`.
    let strike_vec = [sin_s, cos_s, 0.0];
    let dip_vec = [cos_d * cos_s, -cos_d * sin_s, sin_d];

    if n_pts == 1 {
        return vec![project_lower_hemisphere_unit(dip_vec, kind)];
    }

    let sweep = if d_deg <= EPS { TAU } else { PI };
    let mut pts = Vec::with_capacity(n_pts);
    let denom = (n_pts - 1) as f64;
    for i in 0..n_pts {
        let rake = sweep * (i as f64) / denom;
        let (sin_r, cos_r) = rake.sin_cos();
        let u = [
            cos_r * strike_vec[0] + sin_r * dip_vec[0],
            cos_r * strike_vec[1] + sin_r * dip_vec[1],
            (cos_r * strike_vec[2] + sin_r * dip_vec[2]).max(0.0),
        ];
        pts.push(project_lower_hemisphere_unit(u, kind));
    }
    pts
}

/// Compute the lower-hemisphere normal pole `(trend_deg, plunge_deg)` to a plane specified
/// by right-hand-rule `(strike_deg, dip_deg)`.
///
/// The pole points opposite the dip direction (`trend = (strike + 270 deg) mod 360 deg`)
/// with `plunge = 90 deg - dip`. Returns `(NaN, NaN)` for non-finite inputs.
pub fn pole_to_plane(strike_deg: f64, dip_deg: f64) -> (f64, f64) {
    if !strike_deg.is_finite() || !dip_deg.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let (s_deg, d_deg) = normalize_strike_dip(strike_deg, dip_deg);
    let trend = clean_zero((s_deg + 270.0).rem_euclid(360.0));
    let plunge = clean_zero((90.0 - d_deg).clamp(0.0, 90.0));
    (trend, plunge)
}

/// Compute lower-hemisphere projected polyline segment(s) for a conical small circle
/// centered on axis `(trend_deg, plunge_deg)` with angular radius `half_angle_deg`.
///
/// - When the entire cone lies inside the lower hemisphere (`half_angle <= plunge`),
///   returns a single closed polyline (`1` segment).
/// - When the cone crosses the primitive circle (`plunge < half_angle < 90 deg`), splits
///   analytically at the equator (`down = 0`) and antipodally wraps the upper-hemisphere
///   cap onto the lower hemisphere, returning up to `2` open arcs without chord jumps.
/// - When `half_angle == 90 deg`, returns the single lower-hemisphere great circle (`1` segment).
/// - Returns an empty vector when inputs are non-finite or `n_pts == 0`.
pub fn small_circle(
    trend_deg: f64,
    plunge_deg: f64,
    half_angle_deg: f64,
    kind: StereonetKind,
    n_pts: usize,
) -> Vec<Vec<[f64; 2]>> {
    if !trend_deg.is_finite()
        || !plunge_deg.is_finite()
        || !half_angle_deg.is_finite()
        || n_pts == 0
    {
        return Vec::new();
    }

    // Normalize cone half-angle into [0, 90] degrees (undirected axis cone).
    let mut ha_deg = half_angle_deg.abs().rem_euclid(180.0);
    if ha_deg > 90.0 {
        ha_deg = 180.0 - ha_deg;
    }

    // Convert axis to lower-hemisphere unit vector and canonical (trend, plunge).
    let c = plunge_trend_to_unit_vec(trend_deg, plunge_deg);
    if ha_deg <= 1e-9 {
        return vec![vec![project_lower_hemisphere_unit(c, kind)]];
    }

    let sin_phi = c[2].clamp(0.0, 1.0);
    let cos_phi = c[0].hypot(c[1]);
    let phi = sin_phi.atan2(cos_phi); // in [0, pi/2], accurate even near plunge -> 90 deg
    let theta = ha_deg.to_radians(); // in (0, pi/2]
    let (sin_th, cos_th) = theta.sin_cos();

    // Build orthonormal basis {e1, e2, c} where e2 is horizontal (e2.z = 0)
    // and e1 points downward along the meridian through c (e1.z = cos_phi >= 0).
    let (e1, e2) = if cos_phi > 1e-12 {
        let sin_a = c[0] / cos_phi;
        let cos_a = c[1] / cos_phi;
        (
            [-sin_phi * sin_a, -sin_phi * cos_a, cos_phi],
            [cos_a, -sin_a, 0.0],
        )
    } else {
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    };

    if n_pts == 1 {
        // Point on the small circle at gamma = 0 (always in the lower hemisphere since phi + theta in (0, pi]).
        let u = [
            cos_th * c[0] + sin_th * e1[0],
            cos_th * c[1] + sin_th * e1[1],
            (cos_th * c[2] + sin_th * e1[2]).max(0.0),
        ];
        return vec![vec![project_lower_hemisphere_unit(u, kind)]];
    }

    let sample_arc = |g_start: f64, g_end: f64, count: usize, negate: bool| -> Vec<[f64; 2]> {
        let m = count.max(2);
        let mut pts = Vec::with_capacity(m);
        let denom = (m - 1) as f64;
        for i in 0..m {
            let g = g_start + (g_end - g_start) * (i as f64) / denom;
            let (sin_g, cos_g) = g.sin_cos();
            let mut u = [
                cos_th * c[0] + sin_th * (cos_g * e1[0] + sin_g * e2[0]),
                cos_th * c[1] + sin_th * (cos_g * e1[1] + sin_g * e2[1]),
                cos_th * c[2] + sin_th * (cos_g * e1[2] + sin_g * e2[2]),
            ];
            if negate {
                u = [-u[0], -u[1], (-u[2]).max(0.0)];
            } else {
                u[2] = u[2].max(0.0);
            }
            pts.push(project_lower_hemisphere_unit(u, kind));
        }
        pts
    };

    // Case 1: entire small circle lies inside the lower hemisphere (theta <= phi).
    if theta <= phi + 1e-12 || cos_phi <= 1e-12 {
        return vec![sample_arc(0.0, TAU, n_pts.max(3), false)];
    }

    // Case 2: half_angle == 90 deg -> single lower-hemisphere great circle.
    if (FRAC_PI_2 - theta).abs() <= 1e-9 {
        return vec![sample_arc(-FRAC_PI_2, FRAC_PI_2, n_pts, false)];
    }

    // Case 3: cone crosses the primitive circle at gamma = +-gamma_0.
    // q_D(gamma) = cos(theta)*sin(phi) + sin(theta)*cos(phi)*cos(gamma) = 0
    // => cos(gamma_0) = -tan(phi) / tan(theta) in (-1, 0].
    let cos_g0 = (-(sin_phi * cos_th) / (cos_phi * sin_th)).clamp(-1.0, 1.0);
    let g0 = cos_g0.acos(); // in [pi/2, pi)

    let span1 = 2.0 * g0;
    let span2 = TAU - span1;
    let n1 = ((span1 / TAU) * (n_pts as f64))
        .round()
        .clamp(2.0, n_pts as f64) as usize;
    let n2 = ((span2 / TAU) * (n_pts as f64))
        .round()
        .clamp(2.0, n_pts as f64) as usize;

    let mut segments = Vec::with_capacity(2);
    segments.push(sample_arc(-g0, g0, n1, false));
    if span2 > 1e-9 {
        segments.push(sample_arc(g0, TAU - g0, n2, true));
    }
    segments
}

// ============================================================================
// Cubic IPF mathematics ([001]-[101]-[111] standard stereographic triangle)
// ============================================================================

/// Reduce an arbitrary 3D crystal direction `[u, v, w]` by cubic `m-3m` (`O_h`)
/// symmetry into the fundamental `[001]-[101]-[111]` unit sector `0 <= y <= x <= z`.
///
/// Returns `None` if any component is non-finite or the vector has near-zero norm.
pub fn reduce_cubic_direction(dir: [f64; 3]) -> Option<[f64; 3]> {
    let [nx, ny, nz] = normalize_vec3(dir)?;
    let mut comps = [nx.abs(), ny.abs(), nz.abs()];
    comps.sort_by(|a, b| a.total_cmp(b));
    // comps[0] <= comps[1] <= comps[2] -> map to (x = comps[1], y = comps[0], z = comps[2])
    // so [001] -> (0, 0, 1), [101] -> (1, 0, 1)/sqrt(2), [111] -> (1, 1, 1)/sqrt(3).
    Some([
        clean_zero(comps[1]),
        clean_zero(comps[0]),
        clean_zero(comps[2]),
    ])
}

/// Project a 3D cubic crystal direction `[u, v, w]` into the 2D `[001]-[101]-[111]`
/// inverse pole figure triangle.
///
/// Uses `[001]` at `(0, 0)`, `[101]` along `+x`, and `[111]` along the 45-degree diagonal `y = x`.
/// Returns `[NaN, NaN]` for zero or non-finite directions.
pub fn project_ipf_direction(dir: [f64; 3], kind: StereonetKind) -> [f64; 2] {
    let Some(u) = reduce_cubic_direction(dir) else {
        return [f64::NAN, f64::NAN];
    };
    project_lower_hemisphere_unit(u, kind)
}

/// Standard cubic EBSD IPF RGB key color for a crystal direction `[u, v, w]`:
/// `[001]` = Red, `[101]` = Green, `[111]` = Blue.
pub fn ipf_cubic_color(dir: [f64; 3]) -> Color {
    let Some([x, y, z]) = reduce_cubic_direction(dir) else {
        return Color::from_srgb_u8(0x80, 0x80, 0x80);
    };
    // Cone barycentric weights in span{[001], [101], [111]}:
    // (x, y, z) = (z - x)*(0,0,1) + (x - y)*(1,0,1) + y*(1,1,1)
    let r = (z - x).max(0.0);
    let g = (x - y).max(0.0);
    let b = y.max(0.0);
    let max_c = r.max(g).max(b);
    if max_c <= EPS {
        return Color::from_srgb_u8(0xff, 0xff, 0xff);
    }
    Color {
        r: (r / max_c).clamp(0.0, 1.0) as f32,
        g: (g / max_c).clamp(0.0, 1.0) as f32,
        b: (b / max_c).clamp(0.0, 1.0) as f32,
        a: 1.0,
    }
}

/// Compute the closed 2D boundary polyline of the cubic `[001]-[101]-[111]` IPF triangle.
pub fn ipf_triangle_boundary(kind: StereonetKind, n_arc_pts: usize) -> Vec<[f64; 2]> {
    let n = n_arc_pts.max(8);
    let p001 = project_ipf_direction([0.0, 0.0, 1.0], kind);
    let mut pts = Vec::with_capacity(n + 2);
    pts.push(p001);
    // Curved zone boundary [101] -> [111]: (1, t, 1) / sqrt(2 + t^2), t in [0, 1].
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let inv = 1.0 / (2.0 + t * t).sqrt();
        pts.push(project_lower_hemisphere_unit([inv, t * inv, inv], kind));
    }
    pts.push(p001);
    pts
}
