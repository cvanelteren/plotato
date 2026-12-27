//! Pure-Rust cyclic longitude normalization (`[0, 360]` <-> `[-180, 180]`),
//! periodic seam stitching (`add_cyclic`), and cut-meridian grid splitting for
//! geographic `QuadMesh`, `Contour`, `Contourf`, and `Image` fields.

use crate::clip::projection_has_meridian_cut;
use crate::projections::GeoProjection;

/// Small inward offset from exact `±180°` cut meridians so downstream forward
/// projections never flip boundary vertices across the map due to rounding.
pub(crate) const SEAM_EPS: f64 = 1e-6;

/// Wrap longitude in degrees into `[-180.0, 180.0]`, preserving `+180.0` for positive
/// odd multiples of `180.0` (e.g. `180.0`, `540.0`).
#[inline]
pub fn normalize_lon_180(lon_deg: f64) -> f64 {
    if !lon_deg.is_finite() {
        return lon_deg;
    }
    if (-180.0..=180.0).contains(&lon_deg) {
        return lon_deg;
    }
    let wrapped = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if (wrapped + 180.0).abs() <= 1e-12 && lon_deg > 0.0 {
        180.0
    } else {
        wrapped
    }
}

/// Wrap longitude in degrees into `[0.0, 360.0)`.
#[inline]
pub fn normalize_lon_360(lon_deg: f64) -> f64 {
    if !lon_deg.is_finite() {
        return lon_deg;
    }
    let w = lon_deg.rem_euclid(360.0);
    if (w - 360.0).abs() <= 1e-12 { 0.0 } else { w }
}

/// Wrap longitude `lon_deg` relative to `center_lon` into `[-180.0, 180.0]`.
#[inline]
pub fn normalize_lon_relative(lon_deg: f64, center_lon: f64) -> f64 {
    if !lon_deg.is_finite() || !center_lon.is_finite() {
        return f64::NAN;
    }
    normalize_lon_180(lon_deg - center_lon)
}

/// Shortest signed angular step `dlon` from `lon_a` to `lon_b` in `(-180.0, 180.0]`.
#[inline]
pub(crate) fn shortest_dlon(lon_a: f64, lon_b: f64) -> f64 {
    let mut d = (lon_b - lon_a + 180.0).rem_euclid(360.0) - 180.0;
    if d <= -180.0 {
        d += 360.0;
    }
    d
}

/// Returns `true` if a 1D monotonic longitude coordinate array covers a full global
/// circle minus roughly one grid interval (e.g. `[0, 10, ..., 350]` or
/// `[-180, -170, ..., 170]`), meaning a cyclic wrap column should be stitched to close
/// the `0°/360°` (or `±180°`) seam.
pub fn is_open_cyclic_lon(lons: &[f64]) -> bool {
    let n = lons.len();
    if n < 3 || lons.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let first = lons[0];
    let last = lons[n - 1];
    let span = (last - first).abs();
    if !(180.0..360.0 - 1e-6).contains(&span) {
        return false;
    }
    let dir = (last - first).signum();
    let mut min_step = f64::INFINITY;
    let mut max_step = 0.0_f64;
    for w in lons.windows(2) {
        let step = (w[1] - w[0]) * dir;
        if step <= 1e-12 {
            return false;
        }
        min_step = min_step.min(step);
        max_step = max_step.max(step);
    }
    let gap = 360.0 - span;
    let avg_step = span / ((n - 1) as f64);
    let boundary_step = 0.5 * ((lons[1] - lons[0]).abs() + (lons[n - 1] - lons[n - 2]).abs());
    let ref_step = boundary_step.max(avg_step);
    gap >= 0.2 * min_step && gap <= 2.5 * max_step.max(ref_step)
}

/// Append a cyclic wrap point to a 1D `(values, lons)` profile along longitude.
///
/// If the longitude coordinates already span `>= 360°` (within `1e-6°`), returns cloned
/// inputs unchanged (idempotent) to prevent duplicate zero-width columns.
pub fn add_cyclic_1d(values: &[f64], lons: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    if values.len() != lons.len() {
        return Err(format!(
            "add_cyclic_1d length mismatch: values ({}) != lons ({})",
            values.len(),
            lons.len()
        ));
    }
    let n = lons.len();
    if n < 2 {
        return Ok((values.to_vec(), lons.to_vec()));
    }
    if !lons[0].is_finite() || !lons[n - 1].is_finite() {
        return Err("add_cyclic_1d requires finite longitude endpoints".to_string());
    }
    let span = (lons[n - 1] - lons[0]).abs();
    if span >= 360.0 - 1e-6 {
        return Ok((values.to_vec(), lons.to_vec()));
    }
    let dir = if lons[n - 1] >= lons[0] { 1.0 } else { -1.0 };
    let mut out_vals = Vec::with_capacity(n + 1);
    out_vals.extend_from_slice(values);
    out_vals.push(values[0]);

    let mut out_lons = Vec::with_capacity(n + 1);
    out_lons.extend_from_slice(lons);
    out_lons.push(lons[0] + dir * 360.0);
    Ok((out_vals, out_lons))
}

/// Append a cyclic wrap column along the longitude (column) axis of a row-major 2D
/// grid `z` (`nrows * ncols`) and its 1D longitude array `lons` (`len == ncols`).
///
/// Returns `(z_out, lons_out, new_ncols)`. Idempotent when `|lons[last] - lons[0]| >= 360°`.
pub fn add_cyclic_2d(
    z: &[f64],
    nrows: usize,
    ncols: usize,
    lons: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    if lons.len() != ncols {
        return Err(format!(
            "add_cyclic_2d length mismatch: lons ({}) != ncols ({ncols})",
            lons.len()
        ));
    }
    let expected = nrows
        .checked_mul(ncols)
        .ok_or_else(|| format!("add_cyclic_2d shape {nrows}x{ncols} overflows"))?;
    if z.len() != expected {
        return Err(format!(
            "add_cyclic_2d data length ({}) != nrows*ncols ({expected})",
            z.len()
        ));
    }
    if nrows == 0 || ncols < 2 {
        return Ok((z.to_vec(), lons.to_vec(), ncols));
    }
    if !lons[0].is_finite() || !lons[ncols - 1].is_finite() {
        return Err("add_cyclic_2d requires finite longitude endpoints".to_string());
    }
    let span = (lons[ncols - 1] - lons[0]).abs();
    if span >= 360.0 - 1e-6 {
        return Ok((z.to_vec(), lons.to_vec(), ncols));
    }

    let dir = if lons[ncols - 1] >= lons[0] {
        1.0
    } else {
        -1.0
    };
    let new_ncols = ncols + 1;
    let mut out_z = Vec::with_capacity(nrows * new_ncols);
    for r in 0..nrows {
        let row = &z[r * ncols..(r + 1) * ncols];
        out_z.extend_from_slice(row);
        out_z.push(row[0]);
    }
    let mut out_lons = Vec::with_capacity(new_ncols);
    out_lons.extend_from_slice(lons);
    out_lons.push(lons[0] + dir * 360.0);
    Ok((out_z, out_lons, new_ncols))
}

/// A single longitude strip `[lon0, lon1]` (in global degrees, already shifted/split so
/// `lon - eff_clon` stays strictly within `[-180 + eps, +180 - eps]`) referencing source
/// column `src_col` of a `QuadMesh`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadLonStrip {
    pub lon0: f64,
    pub lon1: f64,
    pub src_col: usize,
}

/// Normalize and split `QuadMesh` longitude cell edges (`x_edges.len() == ncols + 1`)
/// for `proj` and `center_lon`, supporting `[0, 360]`, `[-180, 180]`, arbitrary
/// `center_lon` shifts, and cells straddling `center_lon ± 180°` with zero dropped
/// columns and zero cross-map wraparound streaks.
pub fn prepare_geo_quadmesh_strips(
    x_edges: &[f64],
    ncols: usize,
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<QuadLonStrip> {
    if ncols == 0 || x_edges.len() != ncols + 1 {
        return Vec::new();
    }
    if !projection_has_meridian_cut(proj) {
        let mut strips = Vec::with_capacity(ncols);
        for c in 0..ncols {
            let a = x_edges[c];
            let b = x_edges[c + 1];
            if a.is_finite() && b.is_finite() {
                strips.push(QuadLonStrip {
                    lon0: a,
                    lon1: b,
                    src_col: c,
                });
            }
        }
        return strips;
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let hi_bound = 180.0 - SEAM_EPS;
    let lo_bound = -180.0 + SEAM_EPS;
    let mut strips = Vec::with_capacity(ncols + 2);

    for c in 0..ncols {
        let raw_a = x_edges[c];
        let raw_b = x_edges[c + 1];
        if !raw_a.is_finite() || !raw_b.is_finite() {
            continue;
        }
        let (lon_lo, lon_hi) = if raw_a <= raw_b {
            (raw_a, raw_b)
        } else {
            (raw_b, raw_a)
        };
        let width = lon_hi - lon_lo;
        if width <= 1e-12 || width > 180.0 {
            // Skip degenerate or bogus >180-degree wrap cells.
            continue;
        }

        // Shift into local frame relative to eff_clon and normalize start into [-180, 180).
        let u0_raw = lon_lo - eff_clon;
        let k = ((u0_raw + 180.0) / 360.0).floor();
        let mut a = u0_raw - 360.0 * k;
        let mut b = a + width;

        // If `a` sits right at +180 (floating point edge), wrap cleanly to -180.
        if a >= 180.0 - 1e-9 {
            a -= 360.0;
            b -= 360.0;
        }

        if b <= 180.0 + 1e-9 {
            let ca = a.clamp(lo_bound, hi_bound);
            let cb = b.clamp(lo_bound, hi_bound);
            if cb - ca > 1e-9 {
                strips.push(QuadLonStrip {
                    lon0: ca + eff_clon,
                    lon1: cb + eff_clon,
                    src_col: c,
                });
            }
        } else {
            // Cell straddles the +180/-180 cut meridian: split cleanly into east & west halves.
            let east_a = a.clamp(lo_bound, hi_bound);
            if hi_bound - east_a > 1e-9 {
                strips.push(QuadLonStrip {
                    lon0: east_a + eff_clon,
                    lon1: hi_bound + eff_clon,
                    src_col: c,
                });
            }
            let west_b = (b - 360.0).clamp(lo_bound, hi_bound);
            if west_b - lo_bound > 1e-9 {
                strips.push(QuadLonStrip {
                    lon0: lo_bound + eff_clon,
                    lon1: west_b + eff_clon,
                    src_col: c,
                });
            }
        }
    }

    strips
}

/// A contiguous normalized 2D geographic grid band ready for `Contour` / `Contourf`.
///
/// `lons` are stored in global degrees such that `lons[c] - eff_clon` is strictly
/// ascending within `[-180 + eps, +180 - eps]` for meridian-cut projections.
#[derive(Debug, Clone, PartialEq)]
pub struct CyclicGridBand {
    pub lons: Vec<f64>,
    pub lats: Vec<f64>,
    pub z: Vec<f64>,
    pub nrows: usize,
    pub ncols: usize,
}

/// Attempt to extract 1D `(x_1d, y_1d)` from a 2D meshgrid `(x, y)` of shape `nrows * ncols`.
/// Returns `Some((x_1d, y_1d))` when `x` depends only on column and `y` depends only on row.
pub fn try_extract_rectilinear_1d(
    x: &[f64],
    y: &[f64],
    nrows: usize,
    ncols: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    if nrows < 2 || ncols < 2 || x.len() != nrows * ncols || y.len() != nrows * ncols {
        return None;
    }
    let mut x1 = Vec::with_capacity(ncols);
    for &v in &x[..ncols] {
        if !v.is_finite() {
            return None;
        }
        x1.push(v);
    }
    let mut y1 = Vec::with_capacity(nrows);
    for r in 0..nrows {
        let v = y[r * ncols];
        if !v.is_finite() {
            return None;
        }
        y1.push(v);
    }
    for (r, &yr) in y1.iter().enumerate() {
        let row_off = r * ncols;
        for (c, &xc) in x1.iter().enumerate() {
            if (x[row_off + c] - xc).abs() > 1e-7 || (y[row_off + c] - yr).abs() > 1e-7 {
                return None;
            }
        }
    }
    Some((x1, y1))
}

#[inline]
fn lerp_finite(a: f64, b: f64, t: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a + t * (b - a)
    } else {
        f64::NAN
    }
}

/// Prepare a 1D-coordinate `(x, y, z)` geographic scalar grid for seam-free `Contour` and
/// `Contourf` rendering on `proj` with `center_lon`.
///
/// - Automatically stitches open periodic global grids (`[0, 10, ..., 350]` or
///   `[-180, -170, ..., 170]`) across the `0°/360°` / `±180°` seam.
/// - For projections with a meridian cut (`center_lon ± 180°`), normalizes `[0, 360]` and
///   `[-180, 180]` grids into the shifted local domain, splitting cells that straddle the cut
///   meridian with exact linear interpolation of `z` along the seam.
/// - Returns 1 contiguous band for global grids or non-crossing regional grids, and 2 clean
///   bands for regional grids that cross the cut meridian (never bridging across the globe).
pub fn prepare_geo_grid_1d(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<CyclicGridBand> {
    if nrows < 2
        || ncols < 2
        || x.len() != ncols
        || y.len() != nrows
        || nrows.checked_mul(ncols) != Some(z.len())
    {
        return Vec::new();
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return vec![CyclicGridBand {
            lons: x.to_vec(),
            lats: y.to_vec(),
            z: z.to_vec(),
            nrows,
            ncols,
        }];
    }

    // 1. Ensure strictly ascending longitude order (preserving z alignment).
    let mut x_asc: Vec<f64>;
    let mut z_asc: Vec<f64>;
    if x[0] > x[ncols - 1] {
        x_asc = x.iter().rev().copied().collect();
        z_asc = Vec::with_capacity(z.len());
        for r in 0..nrows {
            let row = &z[r * ncols..(r + 1) * ncols];
            z_asc.extend(row.iter().rev().copied());
        }
    } else {
        x_asc = x.to_vec();
        z_asc = z.to_vec();
    }

    // Check monotonic ascending; if non-monotonic, return as-is without corrupting caller data.
    if x_asc.windows(2).any(|w| w[1] <= w[0] + 1e-12) {
        return vec![CyclicGridBand {
            lons: x.to_vec(),
            lats: y.to_vec(),
            z: z.to_vec(),
            nrows,
            ncols,
        }];
    }

    // 2. Automatically close open periodic global longitude grids (e.g. [0, 10, ..., 350]).
    let mut cur_ncols = ncols;
    if is_open_cyclic_lon(&x_asc)
        && let Ok((zc, xc, nc)) = add_cyclic_2d(&z_asc, nrows, cur_ncols, &x_asc)
    {
        z_asc = zc;
        x_asc = xc;
        cur_ncols = nc;
    }

    // For polar / orthographic / azimuthal / non-meridian-seam projections, closing the
    // cyclic seam is all that is required (no ±180° meridian cut).
    if !projection_has_meridian_cut(proj) {
        return vec![CyclicGridBand {
            lons: x_asc,
            lats: y.to_vec(),
            z: z_asc,
            nrows,
            ncols: cur_ncols,
        }];
    }

    // 3. Split and remap intervals into local longitude [-180 + eps, +180 - eps] relative to eff_clon.
    let eff_clon = proj.effective_center_lon(center_lon);
    let lo_bound = -180.0 + SEAM_EPS;
    let hi_bound = 180.0 - SEAM_EPS;

    // Represent each contiguous local-longitude strip as columns (local_u, col_values).
    // A strip is Vec<(f64, Vec<f64>)> where col_values has length `nrows`.
    let col_vec = |z_buf: &[f64], nc: usize, c: usize| -> Vec<f64> {
        let mut v = Vec::with_capacity(nrows);
        for r in 0..nrows {
            v.push(z_buf[r * nc + c]);
        }
        v
    };

    let mut strips: Vec<Vec<(f64, Vec<f64>)>> = Vec::new();
    let mut cur_strip: Vec<(f64, Vec<f64>)> = Vec::new();

    let push_col = |strip: &mut Vec<(f64, Vec<f64>)>, u: f64, vals: Vec<f64>| {
        if let Some((last_u, _)) = strip.last()
            && (u - *last_u).abs() <= 1e-7
        {
            return;
        }
        strip.push((u, vals));
    };

    for c in 0..(cur_ncols - 1) {
        let lon_a = x_asc[c];
        let lon_b = x_asc[c + 1];
        let step = lon_b - lon_a;
        if step <= 1e-12 || step > 180.0 {
            if cur_strip.len() >= 2 {
                strips.push(std::mem::take(&mut cur_strip));
            } else {
                cur_strip.clear();
            }
            continue;
        }

        let u0_raw = lon_a - eff_clon;
        let k = ((u0_raw + 180.0) / 360.0).floor();
        let mut a = u0_raw - 360.0 * k;
        let mut b = a + step;
        if a >= 180.0 - 1e-9 {
            a -= 360.0;
            b -= 360.0;
        }

        let vals_a = col_vec(&z_asc, cur_ncols, c);
        let vals_b = col_vec(&z_asc, cur_ncols, c + 1);

        if b <= 180.0 + 1e-9 {
            let ca = a.clamp(lo_bound, hi_bound);
            let cb = b.clamp(lo_bound, hi_bound);
            // If current strip ended at a different longitude (e.g. wrapped across ±180°), start new strip.
            if let Some((last_u, _)) = cur_strip.last()
                && (ca - *last_u).abs() > 1e-5
            {
                if cur_strip.len() >= 2 {
                    strips.push(std::mem::take(&mut cur_strip));
                } else {
                    cur_strip.clear();
                }
            }
            push_col(&mut cur_strip, ca, vals_a);
            push_col(&mut cur_strip, cb, vals_b);
        } else {
            // Interval straddles +180°: interpolate exact seam column at u = +180°.
            let t = ((180.0 - a) / (b - a)).clamp(0.0, 1.0);
            let vals_cut: Vec<f64> = vals_a
                .iter()
                .zip(vals_b.iter())
                .map(|(&va, &vb)| lerp_finite(va, vb, t))
                .collect();

            // East piece: [a, +180 - eps]
            let ca = a.clamp(lo_bound, hi_bound);
            if let Some((last_u, _)) = cur_strip.last()
                && (ca - *last_u).abs() > 1e-5
            {
                if cur_strip.len() >= 2 {
                    strips.push(std::mem::take(&mut cur_strip));
                } else {
                    cur_strip.clear();
                }
            }
            if hi_bound - ca > 1e-9 {
                push_col(&mut cur_strip, ca, vals_a);
                push_col(&mut cur_strip, hi_bound, vals_cut.clone());
            }
            if cur_strip.len() >= 2 {
                strips.push(std::mem::take(&mut cur_strip));
            } else {
                cur_strip.clear();
            }

            // West piece: [-180 + eps, b - 360]
            let cb = (b - 360.0).clamp(lo_bound, hi_bound);
            if cb - lo_bound > 1e-9 {
                push_col(&mut cur_strip, lo_bound, vals_cut);
                push_col(&mut cur_strip, cb, vals_b);
            }
        }
    }
    if cur_strip.len() >= 2 {
        strips.push(cur_strip);
    }

    if strips.is_empty() {
        return Vec::new();
    }

    // 4. Sort strips by starting local longitude and stitch adjacent strips that meet at the
    //    exact same longitude (e.g. a [0, 360] global grid whose [-180, 0] and [0, 180] halves
    //    meet seamlessly at 0°).
    strips.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
    let mut merged: Vec<Vec<(f64, Vec<f64>)>> = Vec::with_capacity(strips.len());
    for strip in strips {
        if let Some(prev) = merged.last_mut()
            && let Some(&(prev_end, _)) = prev.last()
        {
            let next_start = strip[0].0;
            if (next_start - prev_end).abs() <= 1e-4 {
                for (u, vals) in strip.into_iter().skip(1) {
                    if prev.last().is_none_or(|&(last_u, _)| u > last_u + 1e-7) {
                        prev.push((u, vals));
                    }
                }
                continue;
            }
        }
        merged.push(strip);
    }

    // 5. Convert each merged strip into a row-major CyclicGridBand with global longitudes.
    let mut bands = Vec::with_capacity(merged.len());
    for strip in merged {
        let nc = strip.len();
        if nc < 2 {
            continue;
        }
        let lons: Vec<f64> = strip.iter().map(|(u, _)| *u + eff_clon).collect();
        let mut z_out = vec![0.0_f64; nrows * nc];
        for (c, (_, col_vals)) in strip.iter().enumerate() {
            for r in 0..nrows {
                z_out[r * nc + c] = col_vals[r];
            }
        }
        bands.push(CyclicGridBand {
            lons,
            lats: y.to_vec(),
            z: z_out,
            nrows,
            ncols: nc,
        });
    }
    bands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_lon_helpers_handle_0_360_and_negative_ranges() {
        assert!((normalize_lon_180(0.0) - 0.0).abs() < 1e-12);
        assert!((normalize_lon_180(180.0) - 180.0).abs() < 1e-12);
        assert!((normalize_lon_180(-180.0) - (-180.0)).abs() < 1e-12);
        assert!((normalize_lon_180(190.0) - (-170.0)).abs() < 1e-12);
        assert!((normalize_lon_180(350.0) - (-10.0)).abs() < 1e-12);
        assert!((normalize_lon_180(360.0) - 0.0).abs() < 1e-12);
        assert!((normalize_lon_180(-190.0) - 170.0).abs() < 1e-12);

        assert!((normalize_lon_360(-10.0) - 350.0).abs() < 1e-12);
        assert!((normalize_lon_360(-180.0) - 180.0).abs() < 1e-12);
        assert!((normalize_lon_360(360.0) - 0.0).abs() < 1e-12);
        assert!((normalize_lon_360(170.0) - 170.0).abs() < 1e-12);

        assert!((normalize_lon_relative(190.0, 180.0) - 10.0).abs() < 1e-12);
        assert!((normalize_lon_relative(10.0, 180.0) - (-170.0)).abs() < 1e-12);
    }

    #[test]
    fn add_cyclic_1d_and_2d_close_open_grids_and_are_idempotent() {
        let lons: Vec<f64> = (0..36).map(|i| (i * 10) as f64).collect();
        assert!(is_open_cyclic_lon(&lons));

        let vals: Vec<f64> = lons.iter().map(|&l| l.to_radians().sin()).collect();
        let (v2, l2) = add_cyclic_1d(&vals, &lons).unwrap();
        assert_eq!(l2.len(), 37);
        assert!((l2[36] - 360.0).abs() < 1e-12);
        assert!((v2[36] - v2[0]).abs() < 1e-12);

        // Idempotent on already-closed [0, 360]
        assert!(!is_open_cyclic_lon(&l2));
        let (v3, l3) = add_cyclic_1d(&v2, &l2).unwrap();
        assert_eq!(l3.len(), 37);
        assert_eq!(v3.len(), 37);

        // 2D grid
        let nrows = 5;
        let ncols = 36;
        let mut z = Vec::with_capacity(nrows * ncols);
        for r in 0..nrows {
            for c in 0..ncols {
                z.push((r * 100 + c) as f64);
            }
        }
        let (z2, lon2, nc2) = add_cyclic_2d(&z, nrows, ncols, &lons).unwrap();
        assert_eq!(nc2, 37);
        assert_eq!(lon2.len(), 37);
        assert_eq!(z2.len(), nrows * 37);
        for r in 0..nrows {
            assert_eq!(z2[r * 37 + 36], z2[r * 37]);
        }
        // Idempotent
        let (_, _, nc3) = add_cyclic_2d(&z2, nrows, nc2, &lon2).unwrap();
        assert_eq!(nc3, 37);
    }

    #[test]
    fn prepare_geo_quadmesh_strips_splits_straddling_cells_and_handles_0_360() {
        // Cell edges [-5, 5, ..., 355] (from centers [0, 10, ..., 350]) with center_lon=0
        let edges: Vec<f64> = (0..=36).map(|i| -5.0 + (i * 10) as f64).collect();
        let strips = prepare_geo_quadmesh_strips(&edges, 36, GeoProjection::Robinson, 0.0);
        // Cell 18 ([175, 185]) splits into 2 => 37 total strips covering full 360 deg
        assert_eq!(strips.len(), 37);
        let total_span: f64 = strips.iter().map(|s| s.lon1 - s.lon0).sum();
        assert!(
            (total_span - 360.0).abs() < 1e-3,
            "expected full 360 deg coverage, got {total_span}"
        );
        for s in &strips {
            assert!(s.lon0 >= -180.0 && s.lon1 <= 180.0);
            assert!(s.lon1 > s.lon0);
            assert!(s.lon1 - s.lon0 <= 10.0 + 1e-9);
        }

        // [0, 10, ..., 360] edges at center_lon = 0: cell [180, 190] must NOT be dropped!
        let edges_360: Vec<f64> = (0..=36).map(|i| (i * 10) as f64).collect();
        let strips_360 = prepare_geo_quadmesh_strips(&edges_360, 36, GeoProjection::Robinson, 0.0);
        assert_eq!(strips_360.len(), 36);
        let total_span_360: f64 = strips_360.iter().map(|s| s.lon1 - s.lon0).sum();
        assert!((total_span_360 - 360.0).abs() < 1e-3);

        // Shifted center_lon = 180 with [-180, ..., 180] edges: cell [-10, 0] must NOT be dropped!
        let edges_180: Vec<f64> = (0..=36).map(|i| -180.0 + (i * 10) as f64).collect();
        let strips_pac =
            prepare_geo_quadmesh_strips(&edges_180, 36, GeoProjection::PlateCarree, 180.0);
        assert_eq!(strips_pac.len(), 36);
        let total_span_pac: f64 = strips_pac.iter().map(|s| s.lon1 - s.lon0).sum();
        assert!((total_span_pac - 360.0).abs() < 1e-3);
    }

    #[test]
    fn prepare_geo_grid_1d_closes_0_360_and_shifts_central_longitude() {
        let lons: Vec<f64> = (0..36).map(|i| (i * 10) as f64).collect(); // [0, 10, ..., 350]
        let lats: Vec<f64> = vec![-60.0, 0.0, 60.0];
        let nrows = lats.len();
        let ncols = lons.len();
        let mut z = Vec::with_capacity(nrows * ncols);
        for &lat in &lats {
            for &lon in &lons {
                z.push(lon.to_radians().cos() * lat.to_radians().cos());
            }
        }

        // center_lon = 0: single seamless band covering [-180, +180]
        let bands =
            prepare_geo_grid_1d(&lons, &lats, &z, nrows, ncols, GeoProjection::Robinson, 0.0);
        assert_eq!(bands.len(), 1);
        let b = &bands[0];
        assert_eq!(b.ncols, 37);
        assert!((b.lons[0] - (-180.0 + SEAM_EPS)).abs() < 1e-9);
        assert!((b.lons[b.ncols - 1] - (180.0 - SEAM_EPS)).abs() < 1e-9);
        for w in b.lons.windows(2) {
            assert!(w[1] > w[0], "lons must be strictly ascending");
        }
        // Values at -180 and +180 match cos(180°) = -1 at equator (row 1)
        assert!((b.z[b.ncols] - (-1.0)).abs() < 1e-6);
        assert!((b.z[2 * b.ncols - 1] - (-1.0)).abs() < 1e-6);

        // center_lon = 180 (Pacific centered): single seamless band covering [0, 360]
        let bands_pac = prepare_geo_grid_1d(
            &lons,
            &lats,
            &z,
            nrows,
            ncols,
            GeoProjection::Mollweide,
            180.0,
        );
        assert_eq!(bands_pac.len(), 1);
        let bp = &bands_pac[0];
        assert_eq!(bp.ncols, 37);
        assert!((bp.lons[0] - SEAM_EPS).abs() < 1e-9);
        assert!((bp.lons[bp.ncols - 1] - (360.0 - SEAM_EPS)).abs() < 1e-9);

        // Arbitrary center_lon = 65 (not aligned with 10° grid!): interpolates cut meridian cleanly!
        let bands_65 = prepare_geo_grid_1d(
            &lons,
            &lats,
            &z,
            nrows,
            ncols,
            GeoProjection::PlateCarree,
            65.0,
        );
        assert_eq!(bands_65.len(), 1);
        let b65 = &bands_65[0];
        assert!((b65.lons[0] - (65.0 - 180.0 + SEAM_EPS)).abs() < 1e-9);
        assert!((b65.lons[b65.ncols - 1] - (65.0 + 180.0 - SEAM_EPS)).abs() < 1e-9);
        // East and west seam endpoints have identical interpolated values
        assert!((b65.z[b65.ncols] - b65.z[2 * b65.ncols - 1]).abs() < 1e-12);

        // Polar projection: closes cyclic seam without meridian split
        let bands_polar = prepare_geo_grid_1d(
            &lons,
            &lats,
            &z,
            nrows,
            ncols,
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            0.0,
        );
        assert_eq!(bands_polar.len(), 1);
        assert_eq!(bands_polar[0].ncols, 37);
        assert!((bands_polar[0].lons[0] - 0.0).abs() < 1e-12);
        assert!((bands_polar[0].lons[36] - 360.0).abs() < 1e-12);
    }

    #[test]
    fn prepare_geo_grid_1d_splits_regional_antimeridian_grid_without_bridging() {
        let lons = vec![160.0, 170.0, 180.0, 190.0, 200.0];
        let lats = vec![-20.0, 0.0, 20.0];
        let z = vec![1.0; 15];
        let bands = prepare_geo_grid_1d(&lons, &lats, &z, 3, 5, GeoProjection::PlateCarree, 0.0);
        assert_eq!(
            bands.len(),
            2,
            "regional dateline-crossing grid must split into 2 separate bands"
        );
        assert!(bands[0].lons[0] >= -180.0 && *bands[0].lons.last().unwrap() <= -159.9);
        assert!(bands[1].lons[0] >= 159.9 && *bands[1].lons.last().unwrap() <= 180.0);
    }
}
