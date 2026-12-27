//! Historic map projections (Bonne equal-area pseudoconic, Two-Point Equidistant)
//! and canonical projection preset metadata/parameter constants.

use super::{dd_add, dd_div, dd_mul, dd_sqr, dd_sqrt, dd_sub, normalize_lon_keep_180};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

/// Standard parallel (degrees) for the Gall-Peters cylindrical equal-area projection.
pub const GALL_PETERS_STD_PARALLEL_DEG: f64 = 45.0;

/// Standard parallel (degrees) for the Behrmann cylindrical equal-area projection.
pub const BEHRMANN_STD_PARALLEL_DEG: f64 = 30.0;

/// Standard parallel (degrees) for the Lambert cylindrical equal-area projection.
pub const LAMBERT_CYLINDRICAL_STD_PARALLEL_DEG: f64 = 0.0;

/// Standard parallel (degrees) for the Hobo-Dyer cylindrical equal-area projection.
pub const HOBO_DYER_STD_PARALLEL_DEG: f64 = 37.5;

/// UTM zone number for the Cartopy `EuroPP` preset (UTM Zone 32N).
pub const EUROPP_UTM_ZONE: u8 = 32;

/// Southern-hemisphere flag for the Cartopy `EuroPP` preset (`false` = northern hemisphere).
pub const EUROPP_UTM_SOUTHERN: bool = false;

/// Central meridian (degrees) for the Ordnance Survey Great Britain (OSGB) preset.
pub const OSGB_CENTER_LON_DEG: f64 = -2.0;

/// Latitude of true origin (degrees) for the Ordnance Survey Great Britain (OSGB) preset.
pub const OSGB_CENTER_LAT_DEG: f64 = 49.0;

/// Central meridian scale factor (`k_0`) for the Ordnance Survey Great Britain (OSGB / EPSG:27700) preset.
pub const OSGB_SCALE_FACTOR: f64 = 0.999_601_271_7;

/// Threshold (degrees) below which Bonne falls back to the Sinusoidal projection.
const BONNE_SINUSOIDAL_EPS_DEG: f64 = 1e-6;

/// Canonical preset names supported by [`preset_projection_spec`] and [`preset_projection_params`].
pub const PRESET_PROJECTION_NAMES: &[&str] = &[
    "gall_peters",
    "behrmann",
    "lambert_cylindrical",
    "hobo_dyer",
    "europp",
    "osgb",
];

/// Typed parameter representation for canonical named projection presets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PresetProjectionParams {
    /// Cylindrical equal-area projection with standard parallel in degrees.
    CylindricalEqualArea { std_parallel_deg: f64 },
    /// Universal Transverse Mercator preset with zone number and hemisphere flag.
    Utm { zone: u8, southern: bool },
    /// Transverse Mercator preset with central meridian, latitude of origin in degrees,
    /// and central meridian scale factor `k_0`.
    TransverseMercator {
        center_lon_deg: f64,
        center_lat_deg: f64,
        scale_factor: f64,
    },
}

/// Returns a canonical human- and machine-readable projection specification string
/// for well-known named map projection presets, or `None` if unrecognized.
///
/// Supported presets (case-insensitive, with common hyphen/underscore/alias forms):
/// - Gall-Peters (`std_parallel=45.0`)
/// - Behrmann (`std_parallel=30.0`)
/// - Lambert Cylindrical (`std_parallel=0.0`)
/// - Hobo-Dyer (`std_parallel=37.5`)
/// - EuroPP (`UTM zone 32N`)
/// - OSGB (`TransverseMercator center_lon=-2.0, center_lat=49.0, scale_factor=0.9996012717`)
pub fn preset_projection_spec(name: &str) -> Option<&'static str> {
    match preset_projection_params(name)? {
        PresetProjectionParams::CylindricalEqualArea { std_parallel_deg }
            if std_parallel_deg == GALL_PETERS_STD_PARALLEL_DEG =>
        {
            Some("CylindricalEqualArea(std_parallel=45.0)")
        }
        PresetProjectionParams::CylindricalEqualArea { std_parallel_deg }
            if std_parallel_deg == BEHRMANN_STD_PARALLEL_DEG =>
        {
            Some("CylindricalEqualArea(std_parallel=30.0)")
        }
        PresetProjectionParams::CylindricalEqualArea { std_parallel_deg }
            if std_parallel_deg == LAMBERT_CYLINDRICAL_STD_PARALLEL_DEG =>
        {
            Some("CylindricalEqualArea(std_parallel=0.0)")
        }
        PresetProjectionParams::CylindricalEqualArea { .. } => {
            Some("CylindricalEqualArea(std_parallel=37.5)")
        }
        PresetProjectionParams::Utm { .. } => Some("UTM(zone=32, southern=false)"),
        PresetProjectionParams::TransverseMercator { .. } => {
            Some("TransverseMercator(center_lon=-2.0, center_lat=49.0, scale_factor=0.9996012717)")
        }
    }
}

/// Returns structured parameters for well-known named map projection presets, or `None` if unrecognized.
pub fn preset_projection_params(name: &str) -> Option<PresetProjectionParams> {
    match name.trim().to_ascii_lowercase().as_str() {
        "gall_peters" | "gall-peters" | "gallpeters" | "gall" | "peters" => {
            Some(PresetProjectionParams::CylindricalEqualArea {
                std_parallel_deg: GALL_PETERS_STD_PARALLEL_DEG,
            })
        }
        "behrmann" => Some(PresetProjectionParams::CylindricalEqualArea {
            std_parallel_deg: BEHRMANN_STD_PARALLEL_DEG,
        }),
        "lambert_cylindrical"
        | "lambert-cylindrical"
        | "lambertcylindrical"
        | "lambert_cylindrical_equal_area"
        | "lambert-cylindrical-equal-area"
        | "lambertcylindricalequalarea"
        | "cea" => Some(PresetProjectionParams::CylindricalEqualArea {
            std_parallel_deg: LAMBERT_CYLINDRICAL_STD_PARALLEL_DEG,
        }),
        "hobo_dyer" | "hobo-dyer" | "hobodyer" => {
            Some(PresetProjectionParams::CylindricalEqualArea {
                std_parallel_deg: HOBO_DYER_STD_PARALLEL_DEG,
            })
        }
        "europp" | "euro_pp" | "euro-pp" => Some(PresetProjectionParams::Utm {
            zone: EUROPP_UTM_ZONE,
            southern: EUROPP_UTM_SOUTHERN,
        }),
        "osgb" | "osgb36" | "osgb_1936" | "osgb-1936" | "british_national_grid" | "bng" => {
            Some(PresetProjectionParams::TransverseMercator {
                center_lon_deg: OSGB_CENTER_LON_DEG,
                center_lat_deg: OSGB_CENTER_LAT_DEG,
                scale_factor: OSGB_SCALE_FACTOR,
            })
        }
        _ => None,
    }
}

/// Forward spherical Bonne equal-area pseudoconic projection on the unit sphere (`R = 1`).
///
/// Maps geographic `(lon_deg, lat_deg)` with central meridian `center_lon_deg` and standard
/// parallel `std_parallel_deg` into `[x, y]` map coordinates (radians on the unit sphere).
/// Gracefully falls back to the Sinusoidal projection when `std_parallel_deg.abs() < 1e-6`,
/// and reduces to the Werner cordiform projection when `std_parallel_deg.abs() == 90.0`.
/// Returns `None` for non-finite inputs.
pub fn bonne_forward(
    lon_deg: f64,
    lat_deg: f64,
    center_lon_deg: f64,
    std_parallel_deg: f64,
) -> Option<[f64; 2]> {
    if !lon_deg.is_finite()
        || !lat_deg.is_finite()
        || !center_lon_deg.is_finite()
        || !std_parallel_deg.is_finite()
    {
        return None;
    }

    let dlon = normalize_lon_keep_180(lon_deg - center_lon_deg).to_radians();
    let phi = lat_deg.clamp(-90.0, 90.0).to_radians();
    let std_lat = std_parallel_deg.clamp(-90.0, 90.0);

    // Limit as std_parallel -> 0 is the Sinusoidal equal-area projection.
    if std_lat.abs() < BONNE_SINUSOIDAL_EPS_DEG {
        return Some([dlon * phi.cos(), phi]);
    }

    let phi1 = std_lat.to_radians();
    let cot_phi1 = if (phi1.abs() - FRAC_PI_2).abs() < 1e-12 {
        0.0
    } else {
        phi1.cos() / phi1.sin()
    };
    let rho = cot_phi1 + phi1 - phi;

    if rho.abs() < 1e-12 {
        // Pole coinciding with the apex (Werner projection at lat == std_parallel == +-90 deg).
        return Some([0.0, cot_phi1]);
    }

    let e = dlon * phi.cos() / rho;
    let x = rho * e.sin();
    // Numerically stable equivalent of `cot_phi1 - rho * e.cos()`:
    // avoids catastrophic cancellation when `|std_parallel_deg|` is small and `cot_phi1` is huge.
    let sin_half_e = (0.5 * e).sin();
    let y = (phi - phi1) + 2.0 * rho * sin_half_e * sin_half_e;
    Some([x, y])
}

/// Inverse spherical Bonne equal-area pseudoconic projection on the unit sphere (`R = 1`).
///
/// Maps `[x, y]` map coordinates back to `(lon_deg, lat_deg)` for the given `center_lon_deg`
/// and `std_parallel_deg`. Gracefully falls back to the Sinusoidal inverse when
/// `std_parallel_deg.abs() < 1e-6`. Returns `None` for non-finite inputs or points outside
/// the projection's valid domain.
pub fn bonne_inverse(
    x: f64,
    y: f64,
    center_lon_deg: f64,
    std_parallel_deg: f64,
) -> Option<(f64, f64)> {
    if !x.is_finite()
        || !y.is_finite()
        || !center_lon_deg.is_finite()
        || !std_parallel_deg.is_finite()
    {
        return None;
    }

    let std_lat = std_parallel_deg.clamp(-90.0, 90.0);

    // Sinusoidal fallback when std_parallel is effectively on the equator.
    if std_lat.abs() < BONNE_SINUSOIDAL_EPS_DEG {
        if y.abs() > FRAC_PI_2 + 1e-6 {
            return None;
        }
        let phi = y.clamp(-FRAC_PI_2, FRAC_PI_2);
        let cos_phi = phi.cos();
        let dlon = if cos_phi.abs() < 1e-10 {
            if x.abs() > 1e-4 {
                return None;
            }
            0.0
        } else {
            x / cos_phi
        };
        if dlon.abs() <= PI + 1e-6 {
            return Some((
                normalize_lon_keep_180(center_lon_deg + dlon.to_degrees()),
                phi.to_degrees(),
            ));
        }
        return None;
    }

    let phi1 = std_lat.to_radians();
    let cot_phi1 = if (phi1.abs() - FRAC_PI_2).abs() < 1e-12 {
        0.0
    } else {
        phi1.cos() / phi1.sin()
    };

    let dy = cot_phi1 - y;
    let r = x.hypot(dy);
    let phi = if phi1 >= 0.0 {
        if dy > 0.0 {
            phi1 + y - (x * x) / (r + dy)
        } else {
            cot_phi1 + phi1 - r
        }
    } else if dy < 0.0 {
        phi1 + y + (x * x) / (r - dy)
    } else {
        cot_phi1 + phi1 + r
    };

    if phi.abs() > FRAC_PI_2 + 1e-6 {
        return None;
    }
    let phi_clamped = phi.clamp(-FRAC_PI_2, FRAC_PI_2);

    // Apex pole (r == 0 in Werner projection).
    if r < 1e-12 {
        return Some((
            normalize_lon_keep_180(center_lon_deg),
            phi_clamped.to_degrees(),
        ));
    }

    let theta = if phi1 >= 0.0 {
        x.atan2(dy)
    } else {
        x.atan2(-dy)
    };
    let cos_phi = phi_clamped.cos();
    let dlon = if cos_phi.abs() < 1e-10 {
        if (r * theta).abs() > 1e-4 {
            return None;
        }
        0.0
    } else {
        r * theta / cos_phi
    };

    if dlon.abs() > PI + 1e-6 {
        return None;
    }

    Some((
        normalize_lon_keep_180(center_lon_deg + dlon.to_degrees()),
        phi_clamped.to_degrees(),
    ))
}

#[derive(Debug, Clone, Copy)]
struct TpeqdFrame {
    /// Half of the great-circle angular separation between P1 and P2 (`d in (0, pi/2)`).
    d: f64,
    /// Exact complement `pi/2 - d`, accurate even when `d -> pi/2`.
    half_pi_minus_d: f64,
    /// Unit vector of the first reference point P1.
    p1: [f64; 3],
    /// Unit vector of the second reference point P2.
    p2: [f64; 3],
    /// Unit vector at the midpoint of the shortest geodesic arc P1 -> P2.
    m: [f64; 3],
    /// Unit tangent along the great circle pointing from P1 toward P2.
    ex: [f64; 3],
    /// Unit normal pointing to the left (northward when P1 is west of P2) of P1 -> P2.
    ey: [f64; 3],
}

/// Evaluates `t / sin(t)` stably for `t >= 0`, avoiding `0 / 0` near `t = 0`.
#[inline]
fn invsinc(t: f64) -> f64 {
    if t < 1e-4 {
        1.0 + (t * t) / 6.0
    } else {
        t / t.sin()
    }
}

#[inline]
fn lonlat_to_unit_vec(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let (sin_lat, cos_lat) = lat_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    let (sin_lon, cos_lon) = lon_deg.to_radians().sin_cos();
    [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
}

#[inline]
fn vec_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn vec_scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[cfg(test)]
#[inline]
fn spherical_distance(u: [f64; 3], v: [f64; 3]) -> f64 {
    2.0 * vec_norm(vec_sub(u, v)).atan2(vec_norm(vec_add(u, v)))
}

fn tpeqd_frame(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> Option<TpeqdFrame> {
    if !lon1_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lon2_deg.is_finite()
        || !lat2_deg.is_finite()
    {
        return None;
    }

    let p1 = lonlat_to_unit_vec(lon1_deg, lat1_deg);
    let p2 = lonlat_to_unit_vec(lon2_deg, lat2_deg);

    let sum = vec_add(p1, p2);
    let diff = vec_sub(p2, p1);
    let sum_norm = vec_norm(sum);
    let diff_norm = vec_norm(diff);

    // Reject coincident (diff_norm ~ 0) or antipodal (sum_norm ~ 0) control points.
    if sum_norm < 1e-9 || diff_norm < 1e-9 {
        return None;
    }

    let m = vec_scale(sum, 1.0 / sum_norm);
    let ex = vec_scale(diff, 1.0 / diff_norm);
    let ey_raw = vec_cross(m, ex);
    let ey_norm = vec_norm(ey_raw);
    if ey_norm < 1e-9 {
        return None;
    }
    let ey = vec_scale(ey_raw, 1.0 / ey_norm);
    let d = diff_norm.atan2(sum_norm);
    let half_pi_minus_d = sum_norm.atan2(diff_norm);

    if d <= 1e-9 || half_pi_minus_d <= 1e-9 {
        return None;
    }

    Some(TpeqdFrame {
        d,
        half_pi_minus_d,
        p1,
        p2,
        m,
        ex,
        ey,
    })
}

/// Forward spherical Two-Point Equidistant projection on the unit sphere (`R = 1`).
///
/// Parameterized by two distinct, non-antipodal control points `(lon1_deg, lat1_deg)` and
/// `(lon2_deg, lat2_deg)`. Control point 1 maps to `[-d, 0]` and control point 2 maps to `[+d, 0]`,
/// where `2 * d` is their great-circle angular separation in radians. The Euclidean distance from
/// any projected point `[x, y]` to `[-d, 0]` and `[+d, 0]` equals its true spherical distance to
/// control points 1 and 2 respectively.
///
/// Returns `None` for non-finite inputs or coincident/antipodal control points.
pub fn tpeqd_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon1_deg: f64,
    lat1_deg: f64,
    lon2_deg: f64,
    lat2_deg: f64,
) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }

    let frame = tpeqd_frame(lon1_deg, lat1_deg, lon2_deg, lat2_deg)?;
    let d = frame.d;
    let sin_d = d.sin();
    let cos_d = frame.half_pi_minus_d.sin();

    let u = lonlat_to_unit_vec(lon_deg, lat_deg);
    let ux = vec_dot(u, frame.ex);
    let uy = vec_dot(u, frame.ey);
    let um = vec_dot(u, frame.m);

    let n_sub1 = vec_norm(vec_sub(u, frame.p1));
    let n_add1 = vec_norm(vec_add(u, frame.p1));
    let n_sub2 = vec_norm(vec_sub(u, frame.p2));
    let n_add2 = vec_norm(vec_add(u, frame.p2));

    let s1 = 2.0 * n_sub1.atan2(n_add1);
    let ts1 = 2.0 * n_add1.atan2(n_sub1); // exact pi - s1
    let s2 = 2.0 * n_sub2.atan2(n_add2);
    let ts2 = 2.0 * n_add2.atan2(n_sub2); // exact pi - s2

    let alpha = 0.5 * (s1 + s2);
    let talpha = 0.5 * (ts1 + ts2); // exact pi - alpha
    let sin_alpha = if alpha <= FRAC_PI_2 {
        alpha.sin()
    } else {
        talpha.sin()
    };

    // Exact identity: sin((s1 - s2) / 2) = sin(d) * ux / sin((s1 + s2) / 2).
    // Avoids subtractive cancellation in s1 - s2 for arbitrary small separations d.
    let sin_beta = if sin_alpha > 0.0 {
        ((ux * sin_d) / sin_alpha).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mut beta = if sin_beta.abs() <= FRAC_1_SQRT_2 {
        sin_beta.asin()
    } else {
        0.5 * (s1 - s2)
    };
    let mut abs_beta = beta.abs();

    let talpha_minus_d = talpha - d;
    if talpha_minus_d > 0.05 {
        // Away from the antipodal boundary arc (-P1 -> -P2), substitute the exact identity
        //   sin(alpha - d) * sin(d - |beta|) = uy^2 * sin^2(d) * cos^2(d) / (sin(alpha + d) * sin(d + |beta|))
        // into Heron's formula to obtain a completely cancellation-free expression for y
        // across all separations d in (1e-9, pi/2 - 1e-9) and all cross-track distances uy.
        let x = (alpha * beta) / d;
        let alpha_plus_d = alpha + d;
        let d_plus_beta = d + abs_beta;
        let fac1 = if alpha_plus_d <= FRAC_PI_2 {
            invsinc(alpha_plus_d)
        } else {
            alpha_plus_d / talpha_minus_d.sin()
        };
        let fac2 = if d_plus_beta <= FRAC_PI_2 {
            invsinc(d_plus_beta)
        } else {
            let pi_minus_d_plus_beta =
                (2.0 * frame.half_pi_minus_d + (d - abs_beta).max(0.0)).max(1e-15);
            d_plus_beta / pi_minus_d_plus_beta.sin()
        };
        let fac3 = invsinc((alpha - d).max(0.0));
        let fac4 = invsinc((d - abs_beta).max(0.0));
        let y = uy * (sin_d / d) * cos_d * (fac1 * fac2 * fac3 * fac4).sqrt();
        Some([x, y])
    } else {
        // Near the antipodal boundary arc (-P1 -> -P2): refine d - |beta| and
        // eps = (pi - alpha) - d without cancellation, then evaluate (x, y) in
        // double-double precision so the boundary ellipse rounds to within 0.5 ULP.
        let ut = if beta >= 0.0 {
            -um * sin_d - ux * cos_d
        } else {
            -um * sin_d + ux * cos_d
        };
        let sin_ts = ut.hypot(uy);
        let half_term = if ut >= 0.0 {
            0.5 * (sin_ts + ut)
        } else if sin_ts - ut > 0.0 {
            0.5 * uy * uy / (sin_ts - ut)
        } else {
            0.0
        };
        let talpha_minus_d_pos = talpha_minus_d.max(0.0);
        let pi_minus_2d = 2.0 * frame.half_pi_minus_d;
        let sin_ta_plus_d = if talpha + d <= FRAC_PI_2 {
            (talpha + d).sin()
        } else {
            (pi_minus_2d - talpha_minus_d_pos).max(0.0).sin()
        };
        let d_minus_beta = if sin_ta_plus_d > 1e-12 && (d - abs_beta) < 0.05 * d {
            let dm = ((2.0 * sin_d * cos_d * half_term) / sin_ta_plus_d)
                .clamp(0.0, 1.0)
                .asin();
            abs_beta = (d - dm).max(0.0);
            beta = abs_beta.copysign(beta);
            dm
        } else {
            (d - abs_beta).max(0.0)
        };

        let alpha_minus_d_est = (pi_minus_2d - talpha_minus_d_pos).max(0.0);
        let sin_alpha_minus_d = alpha_minus_d_est.sin();
        let sin_d_minus_beta = d_minus_beta.sin();
        let sin_d_plus_beta = if d + abs_beta <= FRAC_PI_2 {
            (d + abs_beta).sin()
        } else {
            (pi_minus_2d + d_minus_beta).sin()
        };
        let denom = sin_alpha_minus_d * sin_d_minus_beta * sin_d_plus_beta;
        let eps = if denom > 1e-12 {
            ((uy * uy * sin_d * sin_d * cos_d * cos_d) / denom)
                .clamp(0.0, 1.0)
                .asin()
        } else {
            talpha_minus_d_pos
        };

        let dd_d = (d, 0.0);
        let dd_a = dd_sub((PI, 0.0), dd_d);
        let dd_alpha = dd_sub(dd_a, (eps, 0.0));
        let dd_x = dd_div(dd_mul(dd_alpha, (beta, 0.0)), dd_d);
        let dd_a2_minus_d2 = dd_sub(dd_sqr(dd_alpha), dd_sqr(dd_d));
        let dd_d2_minus_b2 = dd_mul(dd_add(dd_d, (abs_beta, 0.0)), (d_minus_beta, 0.0));
        let dd_y2 = dd_div(dd_mul(dd_a2_minus_d2, dd_d2_minus_b2), dd_sqr(dd_d));
        let y_abs = dd_sqrt(dd_y2).0;
        let y = if uy < 0.0 { -y_abs } else { y_abs };
        Some([dd_x.0, y])
    }
}

/// Inverse spherical Two-Point Equidistant projection on the unit sphere (`R = 1`).
///
/// Maps `[x, y]` back to `(lon_deg, lat_deg)` for control points `(lon1_deg, lat1_deg)` and
/// `(lon2_deg, lat2_deg)`. Returns `None` for non-finite inputs, coincident/antipodal control
/// points, or points outside the projection's valid boundary ellipse (`s1 + s2 > 2 * (pi - d)`).
pub fn tpeqd_inverse(
    x: f64,
    y: f64,
    lon1_deg: f64,
    lat1_deg: f64,
    lon2_deg: f64,
    lat2_deg: f64,
) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }

    let frame = tpeqd_frame(lon1_deg, lat1_deg, lon2_deg, lat2_deg)?;
    let d = frame.d;

    let s1 = (x + d).hypot(y);
    let s2 = (x - d).hypot(y);
    let sum_s = s1 + s2;

    // Necessary and sufficient domain bound: the ellipse s1 + s2 <= 2 * (pi - d).
    if sum_s > 2.0 * (PI - d) + 1e-6 || s1 > PI + 1e-6 || s2 > PI + 1e-6 {
        return None;
    }

    let alpha = (0.5 * sum_s).clamp(d, PI - d);
    let beta = if sum_s > 1e-15 {
        (2.0 * d * x / sum_s).clamp(-d, d)
    } else {
        0.0
    };

    // Compute a - alpha = pi - d - alpha without subtracting s1 + s2 from 2*(pi - d),
    // using the exact ellipse residual identity in double-double precision:
    //   a^2 * b^2 - b^2 * x^2 - a^2 * y^2 = (a^2 - beta^2) * (a + alpha) * (a - alpha),
    // where a = pi - d and b^2 = a^2 - d^2.
    let dd_d = (d, 0.0);
    let dd_a = dd_sub((PI, 0.0), dd_d);
    let dd_a2 = dd_sqr(dd_a);
    let dd_b2 = dd_sub(dd_a2, dd_sqr(dd_d));
    let dd_num = dd_sub(
        dd_mul(dd_a2, dd_b2),
        dd_add(
            dd_mul(dd_b2, dd_sqr((x, 0.0))),
            dd_mul(dd_a2, dd_sqr((y, 0.0))),
        ),
    );
    let a_val = PI - d;
    let a_minus_alpha = (dd_num.0 / ((a_val * a_val - beta * beta) * (a_val + alpha))).max(0.0);

    let sin_d = d.sin();
    let cos_d = frame.half_pi_minus_d.sin();
    let (sin_alpha, cos_alpha) = if a_minus_alpha < 0.05 {
        let (s, c) = (d + a_minus_alpha).sin_cos();
        (s, -c)
    } else {
        alpha.sin_cos()
    };
    let (sin_beta, cos_beta) = beta.sin_cos();
    let u_m = (cos_alpha * cos_beta / cos_d).clamp(-1.0, 1.0);
    let u_x = (sin_alpha * sin_beta / sin_d).clamp(-1.0, 1.0);

    let u_y = if y == 0.0 {
        0.0
    } else {
        let y2 = y * y;
        let alpha_minus_d = if x.abs() <= d {
            0.5 * y2 * (1.0 / (s1 + d + x) + 1.0 / (s2 + d - x))
        } else if x > d {
            0.5 * y2 * (1.0 / (s1 + x + d) + 1.0 / (s2 + x - d)) + (x - d)
        } else {
            0.5 * y2 * (1.0 / (s1 - x - d) + 1.0 / (s2 - x + d)) + (-x - d)
        };

        let abs_beta = beta.abs();
        let d_minus_abs_beta = if x.abs() <= d {
            d * (2.0 * alpha_minus_d + 2.0 * (d - x.abs())) / sum_s
        } else if x > d {
            y2 * (d + abs_beta) / ((s2 + x - d) * (s1 + x + d))
        } else {
            y2 * (d + abs_beta) / ((s1 - x - d) * (s2 - x + d))
        };

        let sin_alpha_minus_d = alpha_minus_d.max(0.0).sin();
        let sin_alpha_plus_d = a_minus_alpha.sin();
        let sin_d_minus_beta = d_minus_abs_beta.max(0.0).sin();
        let sin_d_plus_beta = if d + abs_beta <= FRAC_PI_2 {
            (d + abs_beta).sin()
        } else {
            (2.0 * frame.half_pi_minus_d + d_minus_abs_beta.max(0.0)).sin()
        };

        let denom = sin_d * sin_d * cos_d * cos_d;
        let uy2 =
            (sin_alpha_minus_d * sin_alpha_plus_d * sin_d_minus_beta * sin_d_plus_beta) / denom;
        let uy_abs = uy2.max(0.0).sqrt();
        if y < 0.0 { -uy_abs } else { uy_abs }
    };

    let u = [
        u_x * frame.ex[0] + u_y * frame.ey[0] + u_m * frame.m[0],
        u_x * frame.ex[1] + u_y * frame.ey[1] + u_m * frame.m[1],
        u_x * frame.ex[2] + u_y * frame.ey[2] + u_m * frame.m[2],
    ];

    let lat_deg = u[2].atan2(u[0].hypot(u[1])).to_degrees();
    let lon_deg = normalize_lon_keep_180(u[1].atan2(u[0]).to_degrees());

    Some((lon_deg, lat_deg))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angular_diff_deg(a: f64, b: f64) -> f64 {
        let mut d = (a - b).rem_euclid(360.0);
        if d > 180.0 {
            d -= 360.0;
        }
        d.abs()
    }

    #[test]
    fn bonne_roundtrip_northern_southern_werner_and_sinusoidal() {
        let std_parallels = [
            45.0, 30.0, -45.0, -30.0, 90.0, -90.0, 0.0, 1e-8, -1e-8, 2e-6, -2e-6,
        ];
        let center_lons = [0.0, -20.0, 105.0];
        let sample_lons = [-170.0, -120.0, -45.0, 0.0, 35.0, 110.0, 170.0];
        let sample_lats = [-80.0, -45.0, -15.0, 0.0, 25.0, 55.0, 80.0];

        for &phi1 in &std_parallels {
            for &clon in &center_lons {
                for &lon in &sample_lons {
                    for &lat in &sample_lats {
                        let [x, y] = bonne_forward(lon, lat, clon, phi1)
                            .expect("valid Bonne forward coordinates");
                        assert!(x.is_finite() && y.is_finite());

                        let (rlon, rlat) = bonne_inverse(x, y, clon, phi1)
                            .expect("valid Bonne inverse coordinates");
                        assert!(
                            angular_diff_deg(rlon, lon) < 1e-8,
                            "Bonne lon mismatch for phi1={phi1}, clon={clon}, ({lon}, {lat}) -> ({rlon}, {rlat})"
                        );
                        assert!(
                            (rlat - lat).abs() < 1e-8,
                            "Bonne lat mismatch for phi1={phi1}, clon={clon}, ({lon}, {lat}) -> ({rlon}, {rlat})"
                        );
                    }
                }
            }
        }

        // Verify poles roundtrip latitude across standard parallels including Werner (+-90 deg).
        for &phi1 in &[45.0, -45.0, 90.0, -90.0, 0.0] {
            for &pole_lat in &[-90.0, 90.0] {
                let [x, y] = bonne_forward(33.0, pole_lat, 15.0, phi1).unwrap();
                let (_rlon, rlat) = bonne_inverse(x, y, 15.0, phi1).unwrap();
                assert!(
                    (rlat - pole_lat).abs() < 1e-8,
                    "Bonne pole lat mismatch for phi1={phi1}, pole={pole_lat} -> {rlat}"
                );
            }
        }
    }

    #[test]
    fn bonne_sinusoidal_fallback_continuity() {
        for &lon in &[-150.0, -60.0, 0.0, 42.0, 135.0] {
            for &lat in &[-70.0, -20.0, 0.0, 30.0, 75.0] {
                let sinu = bonne_forward(lon, lat, 10.0, 0.0).unwrap();
                let tiny = bonne_forward(lon, lat, 10.0, 5e-7).unwrap();
                let just_above = bonne_forward(lon, lat, 10.0, 2e-6).unwrap();

                assert!((sinu[0] - tiny[0]).abs() < 1e-12);
                assert!((sinu[1] - tiny[1]).abs() < 1e-12);
                assert!((sinu[0] - just_above[0]).abs() < 1e-4);
                assert!((sinu[1] - just_above[1]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn bonne_is_equal_area_numerically() {
        let eps = 1e-5_f64;
        for &phi1 in &[45.0, -35.0, 90.0, 0.0] {
            for &(lon, lat) in &[(20.0, 30.0), (-75.0, -40.0), (110.0, 15.0)] {
                let p_lon_p = bonne_forward(lon + eps, lat, 0.0, phi1).unwrap();
                let p_lon_m = bonne_forward(lon - eps, lat, 0.0, phi1).unwrap();
                let p_lat_p = bonne_forward(lon, lat + eps, 0.0, phi1).unwrap();
                let p_lat_m = bonne_forward(lon, lat - eps, 0.0, phi1).unwrap();

                let d_rad = (2.0 * eps).to_radians();
                let dx_dlon = (p_lon_p[0] - p_lon_m[0]) / d_rad;
                let dy_dlon = (p_lon_p[1] - p_lon_m[1]) / d_rad;
                let dx_dlat = (p_lat_p[0] - p_lat_m[0]) / d_rad;
                let dy_dlat = (p_lat_p[1] - p_lat_m[1]) / d_rad;

                let det = (dx_dlon * dy_dlat - dx_dlat * dy_dlon).abs();
                let expected = lat.to_radians().cos();
                assert!(
                    (det - expected).abs() < 1e-6,
                    "Bonne Jacobian det={det} != cos(lat)={expected} at phi1={phi1}, ({lon}, {lat})"
                );
            }
        }
    }

    #[test]
    fn bonne_rejects_non_finite_and_out_of_domain() {
        assert!(bonne_forward(f64::NAN, 0.0, 0.0, 45.0).is_none());
        assert!(bonne_forward(0.0, f64::INFINITY, 0.0, 45.0).is_none());
        assert!(bonne_forward(0.0, 0.0, f64::NEG_INFINITY, 45.0).is_none());
        assert!(bonne_forward(0.0, 0.0, 0.0, f64::NAN).is_none());

        assert!(bonne_inverse(f64::NAN, 0.0, 0.0, 45.0).is_none());
        assert!(bonne_inverse(0.0, f64::INFINITY, 0.0, 0.0).is_none());
        // Far outside map bounds
        assert!(bonne_inverse(10.0, 10.0, 0.0, 45.0).is_none());
        assert!(bonne_inverse(10.0, 0.0, 0.0, 0.0).is_none());
    }

    #[test]
    fn tpeqd_roundtrip_and_distance_preservation() {
        let configs = [
            // Classic transatlantic / Eurasia-like pair
            (-74.0, 40.7, 2.35, 48.85),
            // Symmetric equatorial pair
            (-30.0, 0.0, 30.0, 0.0),
            // Cross-antimeridian pair
            (170.0, 20.0, -170.0, -15.0),
            // One control point at the North Pole
            (0.0, 90.0, 45.0, 10.0),
            // Southern hemisphere oblique pair
            (-60.0, -35.0, 140.0, -25.0),
        ];

        let test_points = [
            (0.0, 0.0),
            (-120.0, 35.0),
            (15.0, 60.0),
            (120.0, -30.0),
            (-45.0, -70.0),
            (179.0, 12.0),
            (-179.0, -12.0),
            (0.0, 1e-7),
            (0.0, -1e-7),
        ];

        for &(lon1, lat1, lon2, lat2) in &configs {
            let frame = tpeqd_frame(lon1, lat1, lon2, lat2).unwrap();

            // Control points must project to [-d, 0] and [+d, 0].
            let p1_xy = tpeqd_forward(lon1, lat1, lon1, lat1, lon2, lat2).unwrap();
            let p2_xy = tpeqd_forward(lon2, lat2, lon1, lat1, lon2, lat2).unwrap();
            assert!((p1_xy[0] + frame.d).abs() < 1e-12 && p1_xy[1].abs() < 1e-12);
            assert!((p2_xy[0] - frame.d).abs() < 1e-12 && p2_xy[1].abs() < 1e-12);

            // Control points themselves must roundtrip accurately.
            let (p1_rlon, p1_rlat) =
                tpeqd_inverse(p1_xy[0], p1_xy[1], lon1, lat1, lon2, lat2).unwrap();
            assert!((p1_rlat - lat1).abs() < 1e-10);
            if lat1.abs() < 89.999 {
                assert!(angular_diff_deg(p1_rlon, lon1) < 1e-10);
            }
            let (p2_rlon, p2_rlat) =
                tpeqd_inverse(p2_xy[0], p2_xy[1], lon1, lat1, lon2, lat2).unwrap();
            assert!((p2_rlat - lat2).abs() < 1e-10);
            if lat2.abs() < 89.999 {
                assert!(angular_diff_deg(p2_rlon, lon2) < 1e-10);
            }

            for &(lon, lat) in &test_points {
                let [x, y] =
                    tpeqd_forward(lon, lat, lon1, lat1, lon2, lat2).expect("valid TPEQD forward");
                assert!(x.is_finite() && y.is_finite());

                // Verify true distance preservation to both control points.
                let u = lonlat_to_unit_vec(lon, lat);
                let true_s1 = spherical_distance(u, frame.p1);
                let true_s2 = spherical_distance(u, frame.p2);
                let map_s1 = (x + frame.d).hypot(y);
                let map_s2 = (x - frame.d).hypot(y);
                assert!(
                    (map_s1 - true_s1).abs() < 1e-10,
                    "TPEQD s1 mismatch: map={map_s1}, true={true_s1}"
                );
                assert!(
                    (map_s2 - true_s2).abs() < 1e-10,
                    "TPEQD s2 mismatch: map={map_s2}, true={true_s2}"
                );

                // Verify forward -> inverse roundtrip.
                let (rlon, rlat) =
                    tpeqd_inverse(x, y, lon1, lat1, lon2, lat2).expect("valid TPEQD inverse");
                assert!(
                    (rlat - lat).abs() < 1e-8,
                    "TPEQD lat mismatch for cfg=({lon1},{lat1},{lon2},{lat2}), pt=({lon},{lat}) -> ({rlon},{rlat})"
                );
                if lat.abs() < 89.999 {
                    assert!(
                        angular_diff_deg(rlon, lon) < 1e-8,
                        "TPEQD lon mismatch for cfg=({lon1},{lat1},{lon2},{lat2}), pt=({lon},{lat}) -> ({rlon},{rlat})"
                    );
                }
            }
        }
    }

    #[test]
    fn tpeqd_great_circle_and_antipodal_boundary() {
        // P1 = (-30, 0), P2 = (30, 0): great circle is the equator, midpoint at (0, 0).
        for &(lon, lat) in &[
            (0.0, 0.0),    // midpoint
            (-15.0, 0.0),  // interior of shortest arc
            (60.0, 0.0),   // beyond P2 on great circle
            (-75.0, 0.0),  // beyond P1 on great circle
            (180.0, 0.0),  // antipode of midpoint (boundary ellipse apex)
            (15.0, 1e-9),  // tiny offset off shortest arc
            (60.0, -1e-9), // tiny offset off extension past P2
            (-75.0, 1e-9), // tiny offset off extension past P1
            (-30.0, 1e-7), // tiny offset near P1
            (30.0, -1e-7), // tiny offset near P2
        ] {
            let [x, y] = tpeqd_forward(lon, lat, -30.0, 0.0, 30.0, 0.0).unwrap();
            let (rlon, rlat) = tpeqd_inverse(x, y, -30.0, 0.0, 30.0, 0.0).unwrap();
            assert!(
                angular_diff_deg(rlon, lon) < 1e-8 && (rlat - lat).abs() < 1e-8,
                "TPEQD great-circle roundtrip failed for ({lon}, {lat}) -> [{x}, {y}] -> ({rlon}, {rlat})"
            );
        }
    }

    #[test]
    fn tpeqd_rejects_degenerate_and_out_of_domain() {
        // Coincident points
        assert!(tpeqd_forward(0.0, 0.0, 10.0, 20.0, 10.0, 20.0).is_none());
        assert!(tpeqd_inverse(0.0, 0.0, 10.0, 20.0, 10.0, 20.0).is_none());
        // Antipodal points
        assert!(tpeqd_forward(0.0, 0.0, 0.0, 30.0, 180.0, -30.0).is_none());
        assert!(tpeqd_inverse(0.0, 0.0, 0.0, 30.0, 180.0, -30.0).is_none());
        // Non-finite inputs
        assert!(tpeqd_forward(f64::NAN, 0.0, -30.0, 0.0, 30.0, 0.0).is_none());
        assert!(tpeqd_inverse(f64::INFINITY, 0.0, -30.0, 0.0, 30.0, 0.0).is_none());
        // Outside boundary ellipse
        assert!(tpeqd_inverse(4.0, 4.0, -30.0, 0.0, 30.0, 0.0).is_none());
    }

    #[test]
    fn preset_projection_lookup_and_constants() {
        assert_eq!(GALL_PETERS_STD_PARALLEL_DEG, 45.0);
        assert_eq!(BEHRMANN_STD_PARALLEL_DEG, 30.0);
        assert_eq!(LAMBERT_CYLINDRICAL_STD_PARALLEL_DEG, 0.0);
        assert_eq!(HOBO_DYER_STD_PARALLEL_DEG, 37.5);
        assert_eq!(EUROPP_UTM_ZONE, 32);
        const { assert!(!EUROPP_UTM_SOUTHERN) };
        assert_eq!(OSGB_CENTER_LON_DEG, -2.0);
        assert_eq!(OSGB_CENTER_LAT_DEG, 49.0);
        assert_eq!(OSGB_SCALE_FACTOR, 0.999_601_271_7);

        assert_eq!(
            preset_projection_spec("Gall-Peters"),
            Some("CylindricalEqualArea(std_parallel=45.0)")
        );
        assert_eq!(
            preset_projection_spec("gall_peters"),
            Some("CylindricalEqualArea(std_parallel=45.0)")
        );
        assert_eq!(
            preset_projection_spec("Behrmann"),
            Some("CylindricalEqualArea(std_parallel=30.0)")
        );
        assert_eq!(
            preset_projection_spec("lambert_cylindrical"),
            Some("CylindricalEqualArea(std_parallel=0.0)")
        );
        assert_eq!(
            preset_projection_spec("Hobo-Dyer"),
            Some("CylindricalEqualArea(std_parallel=37.5)")
        );
        assert_eq!(
            preset_projection_spec("EuroPP"),
            Some("UTM(zone=32, southern=false)")
        );
        assert_eq!(
            preset_projection_spec("OSGB"),
            Some("TransverseMercator(center_lon=-2.0, center_lat=49.0, scale_factor=0.9996012717)")
        );
        assert_eq!(preset_projection_spec("unknown_proj"), None);
        assert_eq!(preset_projection_spec(""), None);

        for &name in PRESET_PROJECTION_NAMES {
            assert!(
                preset_projection_spec(name).is_some(),
                "canonical preset {name} must resolve"
            );
            assert!(
                preset_projection_params(name).is_some(),
                "canonical preset {name} must resolve typed params"
            );
        }

        assert_eq!(
            preset_projection_params("hobo_dyer"),
            Some(PresetProjectionParams::CylindricalEqualArea {
                std_parallel_deg: 37.5
            })
        );
        assert_eq!(
            preset_projection_params("europp"),
            Some(PresetProjectionParams::Utm {
                zone: 32,
                southern: false
            })
        );
        assert_eq!(
            preset_projection_params("osgb"),
            Some(PresetProjectionParams::TransverseMercator {
                center_lon_deg: -2.0,
                center_lat_deg: 49.0,
                scale_factor: OSGB_SCALE_FACTOR,
            })
        );
    }

    #[test]
    fn tpeqd_small_control_point_separation_precision() {
        for &(lon2, lat2) in &[(0.0002, 0.0), (0.001, 0.0), (0.0005, 0.0005)] {
            for &(lon, lat) in &[
                (90.0, 0.01),
                (90.0, 0.001),
                (90.0, 0.0001),
                (45.0, 30.0),
                (-120.0, -45.0),
                (0.0001, 0.01),
            ] {
                let [x, y] = tpeqd_forward(lon, lat, 0.0, 0.0, lon2, lat2).unwrap();
                let (rlon, rlat) = tpeqd_inverse(x, y, 0.0, 0.0, lon2, lat2).unwrap();
                assert!(
                    (rlat - lat).abs() < 1e-9,
                    "small-sep lat err {:.3e} for P2=({lon2},{lat2}), pt=({lon},{lat}) -> ({rlon},{rlat})",
                    (rlat - lat).abs()
                );
                assert!(
                    angular_diff_deg(rlon, lon) < 1e-9,
                    "small-sep lon err {:.3e} for P2=({lon2},{lat2}), pt=({lon},{lat}) -> ({rlon},{rlat})",
                    angular_diff_deg(rlon, lon)
                );
            }
        }
    }

    #[test]
    fn tpeqd_antipodal_boundary_ellipse_precision() {
        // (-30, 0)/(30, 0): near antipodal arc between (150, 0) and (-150, 0)
        for &(lon, lat, tol) in &[
            (170.0, 1e-6, 5e-7),
            (170.0, -1e-6, 5e-7),
            (170.0, 1e-5, 5e-8),
            (180.0, 1e-6, 5e-7),
            (180.0, -1e-6, 5e-7),
        ] {
            let [x, y] = tpeqd_forward(lon, lat, -30.0, 0.0, 30.0, 0.0).unwrap();
            let (rlon, rlat) = tpeqd_inverse(x, y, -30.0, 0.0, 30.0, 0.0).unwrap();
            assert!(
                rlat != 0.0 && rlat.signum() == lat.signum(),
                "collapsed at ({lon}, {lat}) -> ({rlon}, {rlat})"
            );
            assert!(
                (rlat - lat).abs() < tol,
                "antipodal (-30,0)/(30,0) err {:.3e} at ({lon}, {lat}) -> {rlat}",
                (rlat - lat).abs()
            );
            assert!(angular_diff_deg(rlon, lon) < 1e-9);
        }

        // (-89, 0)/(89, 0): near antipodal arc between (91, 0) and (-91, 0)
        for &(lon, lat, tol) in &[
            (-180.0, -1e-6, 5e-7),
            (-180.0, 1e-6, 5e-7),
            (-180.0, -1e-5, 2e-7),
            (170.0, 1e-5, 1e-7),
        ] {
            let [x, y] = tpeqd_forward(lon, lat, -89.0, 0.0, 89.0, 0.0).unwrap();
            let (rlon, rlat) = tpeqd_inverse(x, y, -89.0, 0.0, 89.0, 0.0).unwrap();
            assert!(
                rlat != 0.0 && rlat.signum() == lat.signum(),
                "collapsed at ({lon}, {lat}) -> ({rlon}, {rlat})"
            );
            assert!(
                (rlat - lat).abs() < tol,
                "antipodal (-89,0)/(89,0) err {:.3e} at ({lon}, {lat}) -> {rlat}",
                (rlat - lat).abs()
            );
            assert!(angular_diff_deg(rlon, lon) < 1e-9);
        }
    }
}
