//! Pure-Rust geographic map projections, boundary outlines, polyline splitting, and graticules.

use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, PI, SQRT_2};

const SQRT_3: f64 = 1.732_050_807_568_877_2;

// Arthur H. Robinson (1974) lookup table for |lat| = 0, 5, ..., 90 deg.
const ROBINSON_X: [f64; 19] = [
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962, 0.8679,
    0.8350, 0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
];

const ROBINSON_Y: [f64; 19] = [
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571, 0.6176,
    0.6769, 0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
];

const ROBINSON_FXC: f64 = 0.8487;
const ROBINSON_FYC: f64 = 1.3523;

// Šavrič, Patterson & Jenny (2018) Equal Earth polynomial coefficients.
const EQUAL_EARTH_A1: f64 = 1.340264;
const EQUAL_EARTH_A2: f64 = -0.081106;
const EQUAL_EARTH_A3: f64 = 0.000893;
const EQUAL_EARTH_A4: f64 = 0.003796;

/// Supported geographic map projections.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GeoProjection {
    PlateCarree,
    Mercator,
    #[default]
    Robinson,
    Mollweide,
    Orthographic { center_lon: f64, center_lat: f64 },
    EqualEarth,
}

impl GeoProjection {
    /// Parses a projection name (case-insensitive) with optional orthographic center coordinates.
    pub fn from_name(name: &str, center_lon: Option<f64>, center_lat: Option<f64>) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "platecarree" | "plate_carree" | "plate-carree" | "equirectangular" => {
                Some(Self::PlateCarree)
            }
            "mercator" => Some(Self::Mercator),
            "robinson" => Some(Self::Robinson),
            "mollweide" => Some(Self::Mollweide),
            "orthographic" | "ortho" => Some(Self::Orthographic {
                center_lon: center_lon.unwrap_or(0.0),
                center_lat: center_lat.unwrap_or(0.0),
            }),
            "equal_earth" | "equalearth" | "equal-earth" => Some(Self::EqualEarth),
            _ => None,
        }
    }
}

#[inline]
fn normalize_lon_keep_180(lon_deg: f64) -> f64 {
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

/// Smooth C1 Catmull-Rom Hermite interpolation over Robinson's 5-degree table.
#[inline]
fn robinson_interp(table: &[f64; 19], abs_lat_deg: f64, even_symmetry: bool) -> f64 {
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
        if even_symmetry {
            table[1]
        } else {
            -table[1]
        }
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
fn mollweide_theta(lat_rad: f64) -> f64 {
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
fn equal_earth_y(theta: f64) -> f64 {
    let t2 = theta * theta;
    let t6 = t2 * t2 * t2;
    theta * (EQUAL_EARTH_A1 + EQUAL_EARTH_A2 * t2 + t6 * (EQUAL_EARTH_A3 + EQUAL_EARTH_A4 * t2))
}

/// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, or `None` if hidden/invalid.
pub fn project_lonlat(lon_deg: f64, lat_deg: f64, proj: GeoProjection) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lat_deg = lat_deg.clamp(-90.0, 90.0);

    match proj {
        GeoProjection::PlateCarree => {
            let lon = normalize_lon_keep_180(lon_deg);
            Some([lon, lat_deg])
        }
        GeoProjection::Mercator => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
            let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln();
            Some([lon_rad, y])
        }
        GeoProjection::Robinson => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let abs_lat = lat_deg.abs();
            let xf = robinson_interp(&ROBINSON_X, abs_lat, true);
            let yf = robinson_interp(&ROBINSON_Y, abs_lat, false);
            let x = ROBINSON_FXC * lon_rad * xf;
            let y = if lat_deg == 0.0 {
                0.0
            } else {
                ROBINSON_FYC * lat_deg.signum() * yf
            };
            Some([x, y])
        }
        GeoProjection::Mollweide => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let theta = mollweide_theta(lat_deg.to_radians());
            let cos_theta = if lat_deg.abs() >= 90.0 - 1e-12 {
                0.0
            } else {
                theta.cos()
            };
            let x = (2.0 * SQRT_2 / PI) * lon_rad * cos_theta;
            let y = SQRT_2 * theta.sin();
            Some([x, y])
        }
        GeoProjection::Orthographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lon = lon_deg.to_radians();
            let lat = lat_deg.to_radians();
            let lon0 = center_lon.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = lon - lon0;
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < -1e-12 {
                return None;
            }
            let x = lat.cos() * dlon.sin();
            let y = lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos();
            Some([x, y])
        }
        GeoProjection::EqualEarth => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let sin_theta = (SQRT_3 * 0.5 * lat_rad.sin()).clamp(-1.0, 1.0);
            let theta = sin_theta.asin();
            let t2 = theta * theta;
            let t6 = t2 * t2 * t2;
            let denom = 3.0
                * (EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2));
            let x = (2.0 * SQRT_3 * lon_rad * theta.cos()) / denom;
            let y = equal_earth_y(theta);
            Some([x, y])
        }
    }
}

/// Returns `(xmin, xmax, ymin, ymax)` projected bounds for the given projection.
pub fn projection_bounds(proj: GeoProjection) -> (f64, f64, f64, f64) {
    match proj {
        GeoProjection::PlateCarree => (-180.0, 180.0, -90.0, 90.0),
        GeoProjection::Mercator => {
            let ymax = (FRAC_PI_4 + 0.5 * 85.0_f64.to_radians()).tan().ln();
            (-PI, PI, -ymax, ymax)
        }
        GeoProjection::Robinson => {
            let xmax = ROBINSON_FXC * PI;
            let ymax = ROBINSON_FYC;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::Mollweide => (-2.0 * SQRT_2, 2.0 * SQRT_2, -SQRT_2, SQRT_2),
        GeoProjection::Orthographic { .. } => (-1.0, 1.0, -1.0, 1.0),
        GeoProjection::EqualEarth => {
            let xmax = (2.0 * SQRT_3 * PI) / (3.0 * EQUAL_EARTH_A1);
            let ymax = equal_earth_y(FRAC_PI_3);
            (-xmax, xmax, -ymax, ymax)
        }
    }
}

/// Returns a closed outline polygon `[x, y]` for the map projection boundary.
pub fn projection_boundary(proj: GeoProjection) -> Vec<[f64; 2]> {
    match proj {
        GeoProjection::PlateCarree | GeoProjection::Mercator => {
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            vec![
                [xmin, ymin],
                [xmax, ymin],
                [xmax, ymax],
                [xmin, ymax],
                [xmin, ymin],
            ]
        }
        GeoProjection::Orthographic { .. } => {
            const N: usize = 128;
            let mut pts = Vec::with_capacity(N + 1);
            for i in 0..=N {
                if i == 0 || i == N {
                    pts.push([1.0, 0.0]);
                } else {
                    let angle = (2.0 * PI * (i as f64)) / (N as f64);
                    pts.push([angle.cos(), angle.sin()]);
                }
            }
            pts
        }
        GeoProjection::Robinson | GeoProjection::Mollweide | GeoProjection::EqualEarth => {
            const LAT_STEPS: usize = 90; // 2-degree spacing
            let mut pts = Vec::with_capacity(2 * (LAT_STEPS + 1) + 1);
            // East limb: lon = +180 from -90 to +90
            for i in 0..=LAT_STEPS {
                let lat = -90.0 + 180.0 * (i as f64) / (LAT_STEPS as f64);
                if let Some(p) = project_lonlat(180.0, lat, proj) {
                    pts.push(p);
                }
            }
            // West limb: lon = -180 from +90 down to -90
            for i in 0..=LAT_STEPS {
                let lat = 90.0 - 180.0 * (i as f64) / (LAT_STEPS as f64);
                if let Some(p) = project_lonlat(-180.0, lat, proj) {
                    if pts.last().is_some_and(|last| {
                        (last[0] - p[0]).abs() < 1e-12 && (last[1] - p[1]).abs() < 1e-12
                    }) {
                        continue;
                    }
                    pts.push(p);
                }
            }
            if let Some(&first) = pts.first()
                && let Some(last) = pts.last_mut()
            {
                if (last[0] - first[0]).abs() <= 1e-12 && (last[1] - first[1]).abs() <= 1e-12 {
                    *last = first;
                } else {
                    pts.push(first);
                }
            }
            pts
        }
    }
}

/// Projects a `(lon_deg, lat_deg)` polyline, splitting at invisible points or antimeridian jumps.
pub fn project_polyline_lonlat(pts: &[(f64, f64)], proj: GeoProjection) -> Vec<Vec<[f64; 2]>> {
    let (xmin, xmax, _, _) = projection_bounds(proj);
    let jump_threshold = 0.45 * (xmax - xmin);

    let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();

    for &(lon, lat) in pts {
        match project_lonlat(lon, lat, proj) {
            Some(p) => {
                if let Some(&prev) = current.last()
                    && (p[0] - prev[0]).abs() > jump_threshold
                {
                    if current.len() >= 2 {
                        segments.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                }
                current.push(p);
            }
            None => {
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

/// Generates projected meridian and parallel graticule polylines sampled at <= 3 degrees.
pub fn graticule_lines(
    proj: GeoProjection,
    lon_step_deg: f64,
    lat_step_deg: f64,
) -> Vec<Vec<[f64; 2]>> {
    let mut lines = Vec::new();
    let (lat_min, lat_max): (f64, f64) = match proj {
        GeoProjection::Mercator => (-85.0, 85.0),
        _ => (-90.0, 90.0),
    };

    if lon_step_deg.is_finite() && lon_step_deg > 0.0 {
        let k_min = (-180.0 / lon_step_deg).ceil() as i32;
        let k_max = (180.0 / lon_step_deg).floor() as i32;
        let n_samples = ((lat_max - lat_min) / 3.0).ceil().max(1.0) as usize;
        let mut pts = Vec::with_capacity(n_samples + 1);
        for k in k_min..=k_max {
            let lon = ((k as f64) * lon_step_deg).clamp(-180.0, 180.0);
            pts.clear();
            for i in 0..=n_samples {
                let lat = lat_min + (lat_max - lat_min) * (i as f64) / (n_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat(&pts, proj));
        }
    }

    if lat_step_deg.is_finite() && lat_step_deg > 0.0 {
        let k_min = (-90.0 / lat_step_deg).ceil() as i32;
        let k_max = (90.0 / lat_step_deg).floor() as i32;
        let lon_start = match proj {
            GeoProjection::Orthographic { center_lon, .. } => center_lon - 180.0,
            _ => -180.0,
        };
        const LON_SAMPLES: usize = 120; // 3-degree spacing
        let mut pts = Vec::with_capacity(LON_SAMPLES + 1);
        for k in k_min..=k_max {
            let lat = (k as f64) * lat_step_deg;
            if lat.abs() >= 90.0 - 1e-9 {
                continue;
            }
            if matches!(proj, GeoProjection::Mercator) && lat.abs() >= 85.0 - 1e-9 {
                continue;
            }
            pts.clear();
            for i in 0..=LON_SAMPLES {
                let lon = lon_start + 360.0 * (i as f64) / (LON_SAMPLES as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat(&pts, proj));
        }
    }

    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_name_aliases_and_case() {
        assert_eq!(
            GeoProjection::from_name("PlateCarree", None, None),
            Some(GeoProjection::PlateCarree)
        );
        assert_eq!(
            GeoProjection::from_name("equirectangular", None, None),
            Some(GeoProjection::PlateCarree)
        );
        assert_eq!(
            GeoProjection::from_name("MERCATOR", None, None),
            Some(GeoProjection::Mercator)
        );
        assert_eq!(
            GeoProjection::from_name("robinson", None, None),
            Some(GeoProjection::Robinson)
        );
        assert_eq!(
            GeoProjection::from_name("mollweide", None, None),
            Some(GeoProjection::Mollweide)
        );
        assert_eq!(
            GeoProjection::from_name("ortho", Some(-45.0), Some(30.0)),
            Some(GeoProjection::Orthographic {
                center_lon: -45.0,
                center_lat: 30.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("orthographic", None, None),
            Some(GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 0.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("equal_earth", None, None),
            Some(GeoProjection::EqualEarth)
        );
        assert_eq!(
            GeoProjection::from_name("EqualEarth", None, None),
            Some(GeoProjection::EqualEarth)
        );
        assert_eq!(GeoProjection::from_name("unknown", None, None), None);
    }

    #[test]
    fn plate_carree_and_mercator_math() {
        assert_eq!(
            project_lonlat(-120.5, 42.25, GeoProjection::PlateCarree),
            Some([-120.5, 42.25])
        );
        assert_eq!(
            projection_bounds(GeoProjection::PlateCarree),
            (-180.0, 180.0, -90.0, 90.0)
        );

        let origin = project_lonlat(0.0, 0.0, GeoProjection::Mercator).unwrap();
        assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);

        let clamped_n = project_lonlat(180.0, 90.0, GeoProjection::Mercator).unwrap();
        let at_85 = project_lonlat(180.0, 85.0, GeoProjection::Mercator).unwrap();
        assert!((clamped_n[0] - PI).abs() < 1e-12);
        assert!((clamped_n[1] - at_85[1]).abs() < 1e-12);

        let (_, _, ymin, ymax) = projection_bounds(GeoProjection::Mercator);
        assert!((ymax - at_85[1]).abs() < 1e-12);
        assert!((ymin + at_85[1]).abs() < 1e-12);
    }

    #[test]
    fn robinson_exact_table_and_smoothness() {
        for (idx, (&xf, &yf)) in ROBINSON_X.iter().zip(ROBINSON_Y.iter()).enumerate() {
            let lat = (idx as f64) * 5.0;
            let p = project_lonlat(180.0, lat, GeoProjection::Robinson).unwrap();
            assert!((p[0] - ROBINSON_FXC * PI * xf).abs() < 1e-12);
            assert!((p[1] - ROBINSON_FYC * yf).abs() < 1e-12);
        }
        // Check intermediate point stays monotonic and within bounds
        let (xmin, xmax, ymin, ymax) = projection_bounds(GeoProjection::Robinson);
        for lat_i in -90..=90 {
            let p = project_lonlat(180.0, lat_i as f64 + 0.37, GeoProjection::Robinson).unwrap();
            assert!(p[0] >= xmin && p[0] <= xmax);
            assert!(p[1] >= ymin && p[1] <= ymax);
        }
    }

    #[test]
    fn mollweide_convergence_and_bounds() {
        let eq = project_lonlat(180.0, 0.0, GeoProjection::Mollweide).unwrap();
        assert!((eq[0] - 2.0 * SQRT_2).abs() < 1e-12);
        assert!(eq[1].abs() < 1e-12);

        let pole = project_lonlat(75.0, 90.0, GeoProjection::Mollweide).unwrap();
        assert!(pole[0].abs() < 1e-12);
        assert!((pole[1] - SQRT_2).abs() < 1e-12);

        // Verify area-preserving parametric equation residual at arbitrary latitudes
        for &lat in &[-89.9, -60.0, -23.5, 15.0, 45.0, 72.3, 89.9] {
            let p = project_lonlat(45.0, lat, GeoProjection::Mollweide).unwrap();
            let sin_theta = p[1] / SQRT_2;
            let theta = sin_theta.asin();
            let lhs = 2.0 * theta + (2.0 * theta).sin();
            let rhs = PI * lat.to_radians().sin();
            assert!((lhs - rhs).abs() < 1e-11, "lat={lat}: {lhs} != {rhs}");
        }
    }

    #[test]
    fn equal_earth_polynomial_and_bounds() {
        let origin = project_lonlat(0.0, 0.0, GeoProjection::EqualEarth).unwrap();
        assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);

        let (xmin, xmax, ymin, ymax) = projection_bounds(GeoProjection::EqualEarth);
        let eq_east = project_lonlat(180.0, 0.0, GeoProjection::EqualEarth).unwrap();
        let pole_n = project_lonlat(0.0, 90.0, GeoProjection::EqualEarth).unwrap();
        assert!((eq_east[0] - xmax).abs() < 1e-12);
        assert!((pole_n[1] - ymax).abs() < 1e-12);
        assert!((xmin + xmax).abs() < 1e-12 && (ymin + ymax).abs() < 1e-12);
    }

    #[test]
    fn orthographic_hemisphere_culling() {
        let proj = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        };
        let center = project_lonlat(0.0, 20.0, proj).unwrap();
        assert!(center[0].abs() < 1e-12 && center[1].abs() < 1e-12);

        // Antimeridian / back hemisphere must be culled
        assert!(project_lonlat(180.0, -20.0, proj).is_none());
        assert!(project_lonlat(120.0, 0.0, proj).is_none());

        // Front points must lie inside unit disk
        let front = project_lonlat(30.0, 45.0, proj).unwrap();
        assert!(front[0] * front[0] + front[1] * front[1] <= 1.0 + 1e-12);
    }

    #[test]
    fn boundary_polygons_are_closed_and_within_bounds() {
        let projs = [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::Orthographic {
                center_lon: 10.0,
                center_lat: 20.0,
            },
            GeoProjection::EqualEarth,
        ];
        for proj in projs {
            let b = projection_boundary(proj);
            assert!(b.len() >= 5);
            assert_eq!(b.first(), b.last());
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            for p in &b {
                assert!(
                    p[0] >= xmin - 1e-9
                        && p[0] <= xmax + 1e-9
                        && p[1] >= ymin - 1e-9
                        && p[1] <= ymax + 1e-9
                );
            }
        }
        let ortho_b = projection_boundary(GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        });
        assert_eq!(ortho_b.len(), 129);
    }

    #[test]
    fn polyline_antimeridian_and_back_hemisphere_splitting() {
        let crossing = [(-170.0, 10.0), (-178.0, 10.0), (178.0, 10.0), (170.0, 10.0)];
        for proj in [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::EqualEarth,
        ] {
            let segs = project_polyline_lonlat(&crossing, proj);
            assert_eq!(segs.len(), 2);
            let (xmin, xmax, _, _) = projection_bounds(proj);
            let max_jump = 0.45 * (xmax - xmin);
            for seg in segs {
                for w in seg.windows(2) {
                    assert!((w[1][0] - w[0][0]).abs() <= max_jump);
                }
            }
        }

        // Orthographic splits across back hemisphere
        let ortho = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let ring = [
            (-40.0, 0.0),
            (0.0, 0.0),
            (40.0, 0.0),
            (120.0, 0.0),
            (180.0, 0.0),
            (-120.0, 0.0),
            (-30.0, 10.0),
            (20.0, 10.0),
        ];
        let segs = project_polyline_lonlat(&ring, ortho);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 3);
        assert_eq!(segs[1].len(), 2);
    }

    #[test]
    fn graticule_lines_generated_cleanly() {
        for proj in [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 25.0,
            },
            GeoProjection::EqualEarth,
        ] {
            let lines = graticule_lines(proj, 30.0, 30.0);
            assert!(!lines.is_empty());
            for line in &lines {
                assert!(line.len() >= 2);
            }
        }
    }
}
