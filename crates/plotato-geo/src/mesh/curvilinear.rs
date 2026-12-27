//! Curvilinear 2D grid corner extrapolation, dateline-jump culling, and degenerate-cell filtering.
//!
//! Supports rotated-pole climate grids (e.g. CORDEX), tripolar ocean grids (e.g. NEMO/MOM6),
//! and arbitrary non-rectilinear `(lon2d, lat2d)` meshes across all 51 projections.

use crate::projections::{GeoProjection, project_lonlat_shifted, projection_bounds};

#[inline]
fn normalize_lon_180(lon: f64) -> f64 {
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 && lon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

/// Shortest signed angular difference `b - a` in `(-180, 180]` degrees.
#[inline]
fn unwrap_delta_lon(a: f64, b: f64) -> f64 {
    let mut d = (b - a).rem_euclid(360.0);
    if d > 180.0 {
        d -= 360.0;
    }
    d
}

#[inline]
fn interp_coord(a: f64, b: f64, spherical_lon: bool) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if spherical_lon {
        a + 0.5 * unwrap_delta_lon(a, b)
    } else {
        0.5 * (a + b)
    }
}

#[inline]
fn extrap_before(a: f64, b: f64, spherical_lon: bool) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if spherical_lon {
        a - 0.5 * unwrap_delta_lon(a, b)
    } else {
        a - 0.5 * (b - a)
    }
}

#[inline]
fn extrap_after(a: f64, b: f64, spherical_lon: bool) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if spherical_lon {
        b + 0.5 * unwrap_delta_lon(a, b)
    } else {
        b + 0.5 * (b - a)
    }
}

/// Extrapolate `(nrows, ncols)` 2D curvilinear cell centers `(x_centers, y_centers)` into
/// `(nrows + 1, ncols + 1)` 2D cell corner coordinates `(x_corners, y_corners)`.
///
/// When `spherical` is `true`, longitude interpolation and boundary extrapolation unwrap
/// across the antimeridian (`±180°` or `0°/360°`) so rotated-pole and tripolar grids never
/// create wraparound spikes, and extrapolated latitudes are clamped to `[-90°, 90°]`.
pub fn centers_to_corners_2d(
    x_centers: &[f64],
    y_centers: &[f64],
    nrows: usize,
    ncols: usize,
    spherical: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if nrows == 0 || ncols == 0 {
        return None;
    }
    let expected = nrows.checked_mul(ncols)?;
    if x_centers.len() != expected || y_centers.len() != expected {
        return None;
    }

    let nc1 = ncols + 1;
    let nr1 = nrows + 1;

    // Step 1: horizontal midpoints/extrapolations -> shape (nrows, ncols + 1)
    let mut hx = vec![f64::NAN; nrows * nc1];
    let mut hy = vec![f64::NAN; nrows * nc1];
    for r in 0..nrows {
        let row_in = r * ncols;
        let row_out = r * nc1;
        if ncols == 1 {
            hx[row_out] = x_centers[row_in] - 0.5;
            hx[row_out + 1] = x_centers[row_in] + 0.5;
            hy[row_out] = y_centers[row_in];
            hy[row_out + 1] = y_centers[row_in];
        } else {
            hx[row_out] = extrap_before(x_centers[row_in], x_centers[row_in + 1], spherical);
            hy[row_out] = extrap_before(y_centers[row_in], y_centers[row_in + 1], false);
            for c in 1..ncols {
                hx[row_out + c] =
                    interp_coord(x_centers[row_in + c - 1], x_centers[row_in + c], spherical);
                hy[row_out + c] =
                    interp_coord(y_centers[row_in + c - 1], y_centers[row_in + c], false);
            }
            hx[row_out + ncols] = extrap_after(
                x_centers[row_in + ncols - 2],
                x_centers[row_in + ncols - 1],
                spherical,
            );
            hy[row_out + ncols] = extrap_after(
                y_centers[row_in + ncols - 2],
                y_centers[row_in + ncols - 1],
                false,
            );
        }
    }

    // Step 2: vertical midpoints/extrapolations -> shape (nrows + 1, ncols + 1)
    let mut cx = vec![f64::NAN; nr1 * nc1];
    let mut cy = vec![f64::NAN; nr1 * nc1];
    if nrows == 1 {
        for c in 0..nc1 {
            cx[c] = hx[c];
            cx[nc1 + c] = hx[c];
            cy[c] = hy[c] - 0.5;
            cy[nc1 + c] = hy[c] + 0.5;
        }
    } else {
        for c in 0..nc1 {
            cx[c] = extrap_before(hx[c], hx[nc1 + c], spherical);
            cy[c] = extrap_before(hy[c], hy[nc1 + c], false);
            for r in 1..nrows {
                let prev = (r - 1) * nc1 + c;
                let curr = r * nc1 + c;
                cx[r * nc1 + c] = interp_coord(hx[prev], hx[curr], spherical);
                cy[r * nc1 + c] = interp_coord(hy[prev], hy[curr], false);
            }
            let p_prev = (nrows - 2) * nc1 + c;
            let p_last = (nrows - 1) * nc1 + c;
            cx[nrows * nc1 + c] = extrap_after(hx[p_prev], hx[p_last], spherical);
            cy[nrows * nc1 + c] = extrap_after(hy[p_prev], hy[p_last], false);
        }
    }

    if spherical {
        for lat in &mut cy {
            if lat.is_finite() {
                *lat = lat.clamp(-90.0, 90.0);
            }
        }
    }

    Some((cx, cy))
}

/// Checks whether a projected 4-corner quadrilateral is valid (non-degenerate, non-bowtie,
/// and free of dateline/seam jumps exceeding `(jump_x, jump_y)`).
///
/// Valid pole-touching triangularized quads (where two adjacent corners coincide at a pole so
/// one sub-triangle has zero area while the other has non-zero area) are preserved.
#[inline]
pub fn quad_is_valid_projected(pts: [[f64; 2]; 4], jump_x: f64, jump_y: f64) -> bool {
    for p in &pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            return false;
        }
    }
    let min_x = pts[0][0].min(pts[1][0]).min(pts[2][0]).min(pts[3][0]);
    let max_x = pts[0][0].max(pts[1][0]).max(pts[2][0]).max(pts[3][0]);
    let min_y = pts[0][1].min(pts[1][1]).min(pts[2][1]).min(pts[3][1]);
    let max_y = pts[0][1].max(pts[1][1]).max(pts[2][1]).max(pts[3][1]);

    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    if span_x > jump_x || span_y > jump_y {
        return false;
    }

    let diag2 = span_x * span_x + span_y * span_y;
    if !diag2.is_finite() || diag2 <= 1e-24 {
        return false;
    }

    // Signed doubled areas of triangles (p0, p1, p2) and (p0, p2, p3).
    let a1 = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
        - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]);
    let a2 = (pts[2][0] - pts[0][0]) * (pts[3][1] - pts[0][1])
        - (pts[2][1] - pts[0][1]) * (pts[3][0] - pts[0][0]);

    let total_abs = a1.abs() + a2.abs();
    if total_abs <= 1e-18 * diag2.max(1.0) {
        return false;
    }

    // Reject self-intersecting bowtie quads (both triangles have substantial opposite winding).
    let bowtie_tol = 1e-10 * diag2 * diag2;
    if a1 * a2 < -bowtie_tol {
        return false;
    }

    true
}

/// Checks if a geographic quad straddles an interrupted-projection lobe cut (Goode / HEALPix).
#[inline]
fn crosses_interrupted_lobe(corners_ll: [(f64, f64); 4], proj: GeoProjection) -> bool {
    match proj {
        GeoProjection::Healpix { center_lon } => {
            let mut polar_lobe: Option<(bool, isize)> = None;
            for &(lon, lat) in &corners_ll {
                let sin_lat = lat.clamp(-90.0, 90.0).to_radians().sin();
                if sin_lat.abs() > (2.0 / 3.0) + 1e-9 {
                    let dlon = normalize_lon_180(lon - center_lon).to_radians();
                    let lobe = (((dlon + std::f64::consts::PI) * std::f64::consts::FRAC_2_PI)
                        .floor() as isize)
                        .clamp(0, 3);
                    let cur = (lat >= 0.0, lobe);
                    if let Some(prev) = polar_lobe {
                        if prev != cur {
                            return true;
                        }
                    } else {
                        polar_lobe = Some(cur);
                    }
                }
            }
            false
        }
        GeoProjection::InterruptedGoodeHomolosine { center_lon } => {
            let lobe_of = |lon: f64, lat: f64| -> (bool, i32) {
                let dlon = normalize_lon_180(lon - center_lon);
                let north = lat >= 0.0;
                let idx = if north {
                    if dlon <= -40.0 { 0 } else { 1 }
                } else if dlon <= -100.0 {
                    2
                } else if dlon <= -20.0 {
                    3
                } else if dlon <= 80.0 {
                    4
                } else {
                    5
                };
                (north, idx)
            };
            let first = lobe_of(corners_ll[0].0, corners_ll[0].1);
            for &(lon, lat) in &corners_ll[1..] {
                let cur = lobe_of(lon, lat);
                if cur.0 == first.0 && cur.1 != first.1 && lat.abs() > 1e-3 {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Project a curvilinear geographic quadrilateral `[(lon, lat); 4]` onto `proj` (shifted by
/// `center_lon`), automatically culling dateline/antimeridian wraparound jumps, interrupted-lobe
/// jumps, and degenerate/self-intersecting cells.
pub fn project_curvilinear_quad(
    corners_ll: [(f64, f64); 4],
    proj: GeoProjection,
    center_lon: f64,
    jump_x: f64,
    jump_y: f64,
) -> Option<[[f64; 2]; 4]> {
    for &(lon, lat) in &corners_ll {
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
    }
    if crosses_interrupted_lobe(corners_ll, proj) {
        return None;
    }

    let p0 = project_lonlat_shifted(corners_ll[0].0, corners_ll[0].1, proj, center_lon)?;
    let p1 = project_lonlat_shifted(corners_ll[1].0, corners_ll[1].1, proj, center_lon)?;
    let p2 = project_lonlat_shifted(corners_ll[2].0, corners_ll[2].1, proj, center_lon)?;
    let p3 = project_lonlat_shifted(corners_ll[3].0, corners_ll[3].1, proj, center_lon)?;

    let pts = [p0, p1, p2, p3];
    if !quad_is_valid_projected(pts, jump_x, jump_y) {
        return None;
    }
    Some(pts)
}

/// Default projected jump thresholds `(jump_x, jump_y)` for dateline/seam culling on `proj`.
#[inline]
pub fn projection_jump_thresholds(proj: GeoProjection) -> (f64, f64) {
    let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
    (
        0.45 * (xmax - xmin).abs().max(1e-9),
        0.45 * (ymax - ymin).abs().max(1e-9),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centers_to_corners_2d_handles_dateline_wraparound_cleanly() {
        // 2x3 curvilinear grid crossing the ±180° antimeridian: 175°, 180°/-180°, -175°
        let lons = [175.0, 179.0, -177.0, 175.5, 179.5, -176.5];
        let lats = [10.0, 10.5, 11.0, 14.0, 14.5, 15.0];
        let (cx, cy) = centers_to_corners_2d(&lons, &lats, 2, 3, true).unwrap();
        assert_eq!(cx.len(), 3 * 4);
        assert_eq!(cy.len(), 3 * 4);
        // Check every adjacent corner longitude difference stays small (~4 deg), never ~356 deg.
        for r in 0..3 {
            for c in 0..3 {
                let d = unwrap_delta_lon(cx[r * 4 + c], cx[r * 4 + c + 1]).abs();
                assert!(
                    d < 10.0,
                    "unexpected dateline spike at row {r}, col {c}: d={d}"
                );
            }
        }
        // Latitudes stay finite and clamped within [-90, 90].
        assert!(
            cy.iter()
                .all(|v| v.is_finite() && (-90.0..=90.0).contains(v))
        );
    }

    #[test]
    fn project_curvilinear_quad_culls_dateline_and_degenerate_cells() {
        let proj = GeoProjection::Robinson;
        let (jx, jy) = projection_jump_thresholds(proj);

        // Normal mid-latitude quad succeeds
        let ok = project_curvilinear_quad(
            [(10.0, 20.0), (15.0, 20.5), (14.5, 25.5), (9.5, 25.0)],
            proj,
            0.0,
            jx,
            jy,
        );
        assert!(ok.is_some());

        // Antimeridian-spanning quad (175° -> -175°) is culled on center_lon=0 Robinson
        let dateline = project_curvilinear_quad(
            [(175.0, 10.0), (-175.0, 10.0), (-175.0, 15.0), (175.0, 15.0)],
            proj,
            0.0,
            jx,
            jy,
        );
        assert!(dateline.is_none());

        // Same quad centered on Pacific (center_lon=180°) renders cleanly!
        let pacific = project_curvilinear_quad(
            [(175.0, 10.0), (-175.0, 10.0), (-175.0, 15.0), (175.0, 15.0)],
            proj,
            180.0,
            jx,
            jy,
        );
        assert!(pacific.is_some());

        // Degenerate zero-area quad is culled
        let degen = project_curvilinear_quad(
            [(10.0, 20.0), (10.0, 20.0), (10.0, 20.0), (10.0, 20.0)],
            proj,
            0.0,
            jx,
            jy,
        );
        assert!(degen.is_none());

        // Self-intersecting bowtie quad is culled
        let bowtie = project_curvilinear_quad(
            [(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0)],
            GeoProjection::PlateCarree,
            0.0,
            160.0,
            80.0,
        );
        assert!(bowtie.is_none());

        // Valid pole-touching triangularized quad is preserved
        let pole_tri = project_curvilinear_quad(
            [(0.0, 85.0), (30.0, 85.0), (30.0, 90.0), (0.0, 90.0)],
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            0.0,
            0.9,
            0.9,
        );
        assert!(pole_tri.is_some());
    }
}
