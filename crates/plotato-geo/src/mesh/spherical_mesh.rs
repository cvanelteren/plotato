//! Unstructured spherical polygon/cell mesh projection, antimeridian splitting,
//! orthographic horizon clipping, and triangle/hexagon builders (ICON, MPAS/Voronoi, H3).

use crate::geodesic::destination_point;
use crate::projections::{GeoProjection, project_lonlat_shifted, projection_bounds};

#[inline]
fn normalize_lon_180(lon_deg: f64) -> f64 {
    let wrapped = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 && lon_deg > 0.0 {
        180.0
    } else {
        wrapped
    }
}

/// Signed shoelace area of a 2D projected polygon ring.
#[inline]
pub fn projected_polygon_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn clip_lon_ge(poly: &[(f64, f64)], lo: f64) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let a_in = a.0 >= lo;
        let b_in = b.0 >= lo;
        if a_in != b_in {
            let denom = b.0 - a.0;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((lo - a.0) / denom).clamp(0.0, 1.0)
            };
            out.push((lo, (a.1 + t * (b.1 - a.1)).clamp(-90.0, 90.0)));
        }
        if b_in {
            out.push(b);
        }
    }
    out
}

fn clip_lon_le(poly: &[(f64, f64)], hi: f64) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let a_in = a.0 <= hi;
        let b_in = b.0 <= hi;
        if a_in != b_in {
            let denom = b.0 - a.0;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((hi - a.0) / denom).clamp(0.0, 1.0)
            };
            out.push((hi, (a.1 + t * (b.1 - a.1)).clamp(-90.0, 90.0)));
        }
        if b_in {
            out.push(b);
        }
    }
    out
}

/// Split a spherical polygon cleanly across the map's cut meridian `center_lon ± 180°`.
fn split_at_cut_meridian(lons: &[f64], lats: &[f64], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    let n = lons.len().min(lats.len());
    if n < 3 {
        return Vec::new();
    }

    let mut shifted = Vec::with_capacity(n);
    for i in 0..n {
        if !lons[i].is_finite() || !lats[i].is_finite() {
            return Vec::new();
        }
        shifted.push((
            normalize_lon_180(lons[i] - center_lon),
            lats[i].clamp(-90.0, 90.0),
        ));
    }

    // Remove duplicate closing vertex if present
    if shifted.len() >= 2
        && (shifted[0].0 - shifted[shifted.len() - 1].0).abs() < 1e-9
        && (shifted[0].1 - shifted[shifted.len() - 1].1).abs() < 1e-9
    {
        shifted.pop();
    }
    if shifted.len() < 3 {
        return Vec::new();
    }

    let m = shifted.len();
    let wraps = (0..m).any(|i| {
        let a = shifted[i];
        let b = shifted[(i + 1) % m];
        let polar_cap = a.1.abs() >= 89.5 && b.1.abs() >= 89.5;
        !polar_cap && (b.0 - a.0).abs() > 180.0
    });
    if !wraps {
        return vec![
            shifted
                .into_iter()
                .map(|(dlon, lat)| (dlon + center_lon, lat))
                .collect(),
        ];
    }

    // Continuously unwrap longitude around the ring
    let mut unwrapped = Vec::with_capacity(m);
    unwrapped.push(shifted[0]);
    for &(lon, lat) in &shifted[1..] {
        let prev = unwrapped.last().map_or(lon, |p| p.0);
        let mut u = lon;
        while u - prev > 180.0 {
            u -= 360.0;
        }
        while u - prev < -180.0 {
            u += 360.0;
        }
        unwrapped.push((u, lat));
    }

    let mut pieces = Vec::new();
    for shift_deg in [-360.0, 0.0, 360.0] {
        let copy: Vec<(f64, f64)> = unwrapped
            .iter()
            .map(|&(u, lat)| (u + shift_deg, lat))
            .collect();
        let clipped = clip_lon_le(&clip_lon_ge(&copy, -179.9999), 179.9999);
        if clipped.len() >= 3 {
            pieces.push(
                clipped
                    .into_iter()
                    .map(|(lo, la)| (lo + center_lon, la))
                    .collect(),
            );
        }
    }
    pieces
}

/// Clip a spherical polygon against the visible hemisphere plane on an Orthographic globe
/// centered at `(center_lon, center_lat)`, returning projected `[x, y]` vertices.
fn clip_orthographic_cell(
    lons: &[f64],
    lats: &[f64],
    center_lon: f64,
    center_lat: f64,
) -> Option<Vec<[f64; 2]>> {
    let n = lons.len().min(lats.len());
    if n < 3 {
        return None;
    }
    let lon0 = center_lon.to_radians();
    let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
    let (s0, c0) = lat0.sin_cos();

    // Rotate each vertex into view-centered 3D frame:
    // vx = right (+x), vy = up (+y), vz = toward viewer (visible iff vz >= 0).
    let mut pts3 = Vec::with_capacity(n);
    let mut any_vis = false;
    let mut all_vis = true;
    for i in 0..n {
        if !lons[i].is_finite() || !lats[i].is_finite() {
            return None;
        }
        let dlon = lons[i].to_radians() - lon0;
        let lat = lats[i].clamp(-90.0, 90.0).to_radians();
        let (sl, cl) = lat.sin_cos();
        let (sd, cd) = dlon.sin_cos();
        let vx = cl * sd;
        let vy = c0 * sl - s0 * cl * cd;
        let vz = s0 * sl + c0 * cl * cd;
        if vz >= -1e-9 {
            any_vis = true;
        } else {
            all_vis = false;
        }
        pts3.push([vx, vy, vz]);
    }
    if !any_vis {
        return None;
    }

    let clipped: Vec<[f64; 2]> = if all_vis {
        pts3.into_iter().map(|p| [p[0], p[1]]).collect()
    } else {
        // Sutherland-Hodgman clip against vz >= 0, projecting horizon crossings onto the unit rim.
        let mut out = Vec::with_capacity(pts3.len() + 2);
        let m = pts3.len();
        for i in 0..m {
            let a = pts3[i];
            let b = pts3[(i + 1) % m];
            let a_in = a[2] >= 0.0;
            let b_in = b[2] >= 0.0;
            if a_in != b_in {
                let denom = b[2] - a[2];
                let t = if denom.abs() < 1e-14 {
                    0.5
                } else {
                    (-a[2] / denom).clamp(0.0, 1.0)
                };
                let ix = a[0] + t * (b[0] - a[0]);
                let iy = a[1] + t * (b[1] - a[1]);
                let r = ix.hypot(iy);
                if r > 1e-12 {
                    out.push([ix / r, iy / r]);
                } else {
                    out.push([ix, iy]);
                }
            }
            if b_in {
                out.push([b[0], b[1]]);
            }
        }
        out
    };

    if clipped.len() >= 3 && projected_polygon_area(&clipped).abs() > 1e-14 {
        Some(clipped)
    } else {
        None
    }
}

#[inline]
fn supports_meridian_split(proj: GeoProjection) -> bool {
    !proj.is_polar()
        && !matches!(
            proj,
            GeoProjection::Orthographic { .. }
                | GeoProjection::Geostationary { .. }
                | GeoProjection::NearsidePerspective { .. }
                | GeoProjection::InterruptedGoodeHomolosine { .. }
                | GeoProjection::Healpix { .. }
                | GeoProjection::Spilhaus
                | GeoProjection::ObliqueMercator { .. }
                | GeoProjection::TwoPointEquidistant { .. }
                | GeoProjection::LambertAzimuthalEqualArea { .. }
                | GeoProjection::AzimuthalEquidistant { .. }
                | GeoProjection::Stereographic { .. }
                | GeoProjection::Gnomonic { .. }
        )
}

#[inline]
fn ring_passes_checks(ring: &[[f64; 2]], jump_x: f64, jump_y: f64) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in ring {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let sx = max_x - min_x;
    let sy = max_y - min_y;
    if sx > jump_x || sy > jump_y {
        return false;
    }
    let diag2 = sx * sx + sy * sy;
    if diag2 <= 1e-24 {
        return false;
    }
    projected_polygon_area(ring).abs() > 1e-18 * diag2.max(1.0)
}

/// Project an unstructured spherical polygon cell `(lons, lats)` onto `proj` (shifted by
/// `center_lon`), handling antimeridian splitting, orthographic horizon clipping,
/// dateline/seam jump culling, and degenerate-cell filtering.
///
/// Returns zero, one, or two+ clean projected polygon rings in map coordinates `[x, y]`.
pub fn project_spherical_cell(
    lons: &[f64],
    lats: &[f64],
    proj: GeoProjection,
    center_lon: f64,
    jump_x: f64,
    jump_y: f64,
) -> Vec<Vec<[f64; 2]>> {
    let n = lons.len().min(lats.len());
    if n < 3 {
        return Vec::new();
    }

    if let GeoProjection::Orthographic {
        center_lon: olon,
        center_lat: olat,
    } = proj
    {
        return clip_orthographic_cell(&lons[..n], &lats[..n], olon, olat)
            .into_iter()
            .collect();
    }

    if supports_meridian_split(proj) {
        let eff_clon = proj.effective_center_lon(center_lon);
        let pieces = split_at_cut_meridian(&lons[..n], &lats[..n], eff_clon);
        let mut out = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let mut ring = Vec::with_capacity(piece.len());
            let mut ok = true;
            for (lon, lat) in piece {
                if let Some(p) = project_lonlat_shifted(lon, lat, proj, center_lon) {
                    ring.push(p);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && ring_passes_checks(&ring, jump_x, jump_y) {
                out.push(ring);
            }
        }
        return out;
    }

    // Polar, azimuthal, conic, or interrupted projections: project directly with strict seam culling
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        if !lons[i].is_finite() || !lats[i].is_finite() {
            return Vec::new();
        }
        let Some(p) = project_lonlat_shifted(lons[i], lats[i], proj, center_lon) else {
            return Vec::new();
        };
        ring.push(p);
    }

    // Interrupted projection lobe-consistency guard for HEALPix / Goode
    if let GeoProjection::Healpix { center_lon: hclon } = proj {
        let mut lobe_seen: Option<(bool, isize)> = None;
        for i in 0..n {
            let sin_lat = lats[i].clamp(-90.0, 90.0).to_radians().sin();
            if sin_lat.abs() > (2.0 / 3.0) + 1e-9 {
                let dlon = normalize_lon_180(lons[i] - hclon).to_radians();
                let lobe = (((dlon + std::f64::consts::PI) * std::f64::consts::FRAC_2_PI).floor()
                    as isize)
                    .clamp(0, 3);
                let cur = (lats[i] >= 0.0, lobe);
                if let Some(prev) = lobe_seen {
                    if prev != cur {
                        return Vec::new();
                    }
                } else {
                    lobe_seen = Some(cur);
                }
            }
        }
    }

    if ring_passes_checks(&ring, jump_x, jump_y) {
        vec![ring]
    } else {
        Vec::new()
    }
}

/// CSR cell polygon representation `(cell_lons, cell_lats, cell_offsets, cell_values)`.
pub type TriMeshCells = (Vec<f64>, Vec<f64>, Vec<usize>, Vec<f64>);

/// Convert a triangular spherical mesh `(lons, lats, triangles, values)` (e.g. ICON atmosphere/ocean
/// icosahedral grids) into flat CSR cell polygons `(cell_lons, cell_lats, cell_offsets, cell_values)`.
///
/// Accepts EITHER per-face `values.len() == triangles.len()` OR per-vertex `values.len() == lons.len()`
/// (where each triangle receives the finite mean of its 3 vertex values).
pub fn tri_mesh_to_cells(
    lons: &[f64],
    lats: &[f64],
    triangles: &[[u32; 3]],
    values: &[f64],
) -> Option<TriMeshCells> {
    let n_verts = lons.len();
    if n_verts != lats.len() || triangles.is_empty() {
        return None;
    }
    let per_face = values.len() == triangles.len();
    let per_vert = values.len() == n_verts;
    if !per_face && !per_vert {
        return None;
    }

    let n_cells = triangles.len();
    let mut cell_lons = Vec::with_capacity(n_cells * 3);
    let mut cell_lats = Vec::with_capacity(n_cells * 3);
    let mut cell_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_values = Vec::with_capacity(n_cells);
    cell_offsets.push(0);

    for (t_idx, &[i0, i1, i2]) in triangles.iter().enumerate() {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n_verts || u1 >= n_verts || u2 >= n_verts {
            return None;
        }
        let val = if per_face {
            values[t_idx]
        } else {
            let (v0, v1, v2) = (values[u0], values[u1], values[u2]);
            if v0.is_finite() && v1.is_finite() && v2.is_finite() {
                (v0 + v1 + v2) / 3.0
            } else {
                f64::NAN
            }
        };
        cell_lons.push(lons[u0]);
        cell_lons.push(lons[u1]);
        cell_lons.push(lons[u2]);
        cell_lats.push(lats[u0]);
        cell_lats.push(lats[u1]);
        cell_lats.push(lats[u2]);
        cell_offsets.push(cell_lons.len());
        cell_values.push(val);
    }

    Some((cell_lons, cell_lats, cell_offsets, cell_values))
}

/// Generate a spherical geodesic hexagon ring `[(lon_deg, lat_deg); 6]` centered at
/// `(center_lon, center_lat)` with geodesic vertex radius `radius_km` and bearing offset
/// `rotation_deg` (pure-Rust helper for H3-style hexagonal spherical cells).
pub fn h3_hex_ring(
    center_lon: f64,
    center_lat: f64,
    radius_km: f64,
    rotation_deg: f64,
) -> Vec<(f64, f64)> {
    if !center_lon.is_finite()
        || !center_lat.is_finite()
        || !radius_km.is_finite()
        || radius_km <= 0.0
    {
        return Vec::new();
    }
    let rot = if rotation_deg.is_finite() {
        rotation_deg
    } else {
        0.0
    };
    (0..6)
        .map(|k| {
            let bearing = rot + (k as f64) * 60.0;
            destination_point(center_lon, center_lat, bearing, radius_km)
        })
        .collect()
}

/// Convenience helper returning `(jump_x, jump_y)` bounds for `project_spherical_cell`.
#[inline]
pub fn cell_jump_thresholds(proj: GeoProjection) -> (f64, f64) {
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
    fn antimeridian_hexagon_splits_cleanly_on_robinson() {
        let ring = h3_hex_ring(179.5, 10.0, 450.0, 0.0);
        assert_eq!(ring.len(), 6);
        let lons: Vec<f64> = ring.iter().map(|p| p.0).collect();
        let lats: Vec<f64> = ring.iter().map(|p| p.1).collect();
        let proj = GeoProjection::Robinson;
        let (jx, jy) = cell_jump_thresholds(proj);
        let pieces = project_spherical_cell(&lons, &lats, proj, 0.0, jx, jy);
        assert_eq!(
            pieces.len(),
            2,
            "dateline-straddling hex should split into 2 clean pieces"
        );
        for piece in &pieces {
            assert!(piece.len() >= 3);
            assert!(projected_polygon_area(piece).abs() > 1e-8);
        }
    }

    #[test]
    fn orthographic_clips_horizon_cell_and_culls_back_hemisphere() {
        let ortho = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let (jx, jy) = cell_jump_thresholds(ortho);

        // Front hemisphere hexagon
        let front = h3_hex_ring(10.0, 15.0, 400.0, 0.0);
        let flons: Vec<f64> = front.iter().map(|p| p.0).collect();
        let flats: Vec<f64> = front.iter().map(|p| p.1).collect();
        assert_eq!(
            project_spherical_cell(&flons, &flats, ortho, 0.0, jx, jy).len(),
            1
        );

        // Back hemisphere hexagon is culled
        let back = h3_hex_ring(170.0, 0.0, 400.0, 0.0);
        let blons: Vec<f64> = back.iter().map(|p| p.0).collect();
        let blats: Vec<f64> = back.iter().map(|p| p.1).collect();
        assert!(project_spherical_cell(&blons, &blats, ortho, 0.0, jx, jy).is_empty());

        // Horizon-straddling hexagon is clipped cleanly to the visible disc
        let limb = h3_hex_ring(89.0, 0.0, 500.0, 0.0);
        let llons: Vec<f64> = limb.iter().map(|p| p.0).collect();
        let llats: Vec<f64> = limb.iter().map(|p| p.1).collect();
        let clipped = project_spherical_cell(&llons, &llats, ortho, 0.0, jx, jy);
        assert_eq!(clipped.len(), 1);
        for pt in &clipped[0] {
            assert!(pt[0].hypot(pt[1]) <= 1.0 + 1e-9);
        }
    }

    #[test]
    fn tri_mesh_to_cells_supports_per_face_and_per_vertex_values() {
        let lons = [0.0, 10.0, 5.0, 15.0];
        let lats = [0.0, 0.0, 10.0, 10.0];
        let tris = [[0, 1, 2], [1, 3, 2]];

        // Per-face (ICON)
        let (cl, ca, off, cv) = tri_mesh_to_cells(&lons, &lats, &tris, &[1.5, 2.5]).unwrap();
        assert_eq!(cl.len(), 6);
        assert_eq!(ca.len(), 6);
        assert_eq!(off, vec![0, 3, 6]);
        assert_eq!(cv, vec![1.5, 2.5]);

        // Per-vertex
        let (_, _, _, cv2) = tri_mesh_to_cells(&lons, &lats, &tris, &[0.0, 3.0, 6.0, 9.0]).unwrap();
        assert!((cv2[0] - 3.0).abs() < 1e-12);
        assert!((cv2[1] - 6.0).abs() < 1e-12);
    }
}
