//! Exact Orthographic globe projection basis, horizon-arc polygon/polyline clipping,
//! and seam-safe polygon ring projection shared across all rendering backends.

use std::f64::consts::TAU;

use crate::clip::{detect_enclosed_pole, point_in_split_pieces, split_polygon_antimeridian};
use crate::globe::lonlat_to_sphere3d;
use crate::projections::{GeoProjection, project_polyline_lonlat_shifted, projection_bounds};

/// Local orthonormal tangent frame for an Orthographic view centered at `(center_lon, center_lat)`.
#[derive(Debug, Clone, Copy)]
pub struct OrthoBasis {
    pub view_dir: [f64; 3],
    pub east: [f64; 3],
    pub north: [f64; 3],
}

impl OrthoBasis {
    /// Construct an Orthographic basis for `(center_lon, center_lat)` in degrees.
    pub fn new(center_lon: f64, center_lat: f64) -> Option<Self> {
        if !center_lon.is_finite() || !center_lat.is_finite() {
            return None;
        }
        let lon0 = center_lon.to_radians();
        let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
        Some(Self {
            view_dir: [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()],
            east: [-lon0.sin(), lon0.cos(), 0.0],
            north: [
                -lat0.sin() * lon0.cos(),
                -lat0.sin() * lon0.sin(),
                lat0.cos(),
            ],
        })
    }

    /// 3D dot product.
    #[inline]
    pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// Project a 3D unit-sphere vector onto the `(east, north)` Orthographic disc plane.
    #[inline]
    pub fn project(&self, p: [f64; 3]) -> [f64; 2] {
        [Self::dot3(p, self.east), Self::dot3(p, self.north)]
    }

    #[inline]
    fn horizon_intersection(&self, a: [f64; 3], da: f64, b: [f64; 3], db: f64) -> [f64; 2] {
        let denom = da - db;
        let t = if denom.abs() < 1e-15 {
            0.5
        } else {
            (da / denom).clamp(0.0, 1.0)
        };
        let p = [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ];
        let q = self.project(p);
        let len = q[0].hypot(q[1]).max(1e-12);
        [q[0] / len, q[1] / len]
    }

    #[inline]
    fn inverse_horizon_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        let p3 = [
            x * self.east[0] + y * self.north[0],
            x * self.east[1] + y * self.north[1],
            x * self.east[2] + y * self.north[2],
        ];
        let lat_deg = p3[2].clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = p3[1].atan2(p3[0]).to_degrees();
        (lon_deg, lat_deg)
    }
}

/// Clipped Orthographic polygon geometry consisting of closed fill rings and open stroke arcs.
pub struct ClippedOrthoPoly {
    pub fills: Vec<Vec<[f64; 2]>>,
    pub arcs: Vec<Vec<[f64; 2]>>,
}

/// Fast front-hemisphere stroke-arc clip of a spherical `(lon_deg, lat_deg)` polygon under
/// Orthographic projection, omitting horizon fill-ring closure when only coastline strokes are needed.
pub fn orthographic_clip_polygon_arcs_with_basis(
    poly: &[(f64, f64)],
    basis: &OrthoBasis,
) -> Vec<Vec<[f64; 2]>> {
    let mut n = poly.len();
    if n >= 2
        && (poly[0].0 - poly[n - 1].0).abs() < 1e-9
        && (poly[0].1 - poly[n - 1].1).abs() < 1e-9
    {
        n -= 1;
    }
    if n < 3 {
        return Vec::new();
    }

    let mut pts3 = Vec::with_capacity(n);
    let mut dots = Vec::with_capacity(n);
    let mut any_front = false;
    let mut any_back = false;
    for &(lon, lat) in &poly[..n] {
        let p = lonlat_to_sphere3d(lon, lat, 1.0);
        let d = OrthoBasis::dot3(p, basis.view_dir);
        if d >= 0.0 {
            any_front = true;
        } else {
            any_back = true;
        }
        pts3.push(p);
        dots.push(d);
    }
    if !any_front {
        return Vec::new();
    }
    if !any_back {
        let mut ring = Vec::with_capacity(n + 1);
        for &p in &pts3 {
            ring.push(basis.project(p));
        }
        ring.push(ring[0]);

        let mut arcs = Vec::new();
        let mut cur_arc: Vec<[f64; 2]> = Vec::with_capacity(n + 1);
        for i in 0..n {
            let j = (i + 1) % n;
            if poly[i].1 <= -89.9 || poly[j].1 <= -89.9 {
                if cur_arc.len() >= 2 {
                    arcs.push(std::mem::take(&mut cur_arc));
                } else {
                    cur_arc.clear();
                }
                continue;
            }
            if cur_arc.is_empty() {
                cur_arc.push(ring[i]);
            }
            cur_arc.push(ring[j]);
        }
        if cur_arc.len() >= 2 {
            arcs.push(cur_arc);
        }
        return arcs;
    }

    let start = dots.iter().position(|&d| d < 0.0).unwrap_or(0);
    let mut stroke_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur_stroke: Vec<[f64; 2]> = Vec::new();

    for k in 0..n {
        let i = (start + k) % n;
        let j = (start + k + 1) % n;
        let da = dots[i];
        let db = dots[j];
        let pa = pts3[i];
        let pb = pts3[j];
        let is_pole_cut = poly[i].1 <= -89.9 || poly[j].1 <= -89.9;

        if da < 0.0 && db >= 0.0 {
            if !is_pole_cut {
                let q_int = basis.horizon_intersection(pa, da, pb, db);
                let q_b = basis.project(pb);
                cur_stroke = vec![q_int];
                if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                    cur_stroke.push(q_b);
                }
            } else {
                cur_stroke.clear();
            }
        } else if da >= 0.0 && db >= 0.0 {
            if is_pole_cut {
                if cur_stroke.len() >= 2 {
                    stroke_arcs.push(std::mem::take(&mut cur_stroke));
                } else {
                    cur_stroke.clear();
                }
            } else {
                let q_b = basis.project(pb);
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_b);
                }
            }
        } else if da >= 0.0 && db < 0.0 {
            if !is_pole_cut {
                let q_int = basis.horizon_intersection(pa, da, pb, db);
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_int);
                }
            }
            if cur_stroke.len() >= 2 {
                stroke_arcs.push(std::mem::take(&mut cur_stroke));
            } else {
                cur_stroke.clear();
            }
        }
    }
    stroke_arcs
}

/// Exact front-hemisphere clip of a spherical `(lon_deg, lat_deg)` polygon under Orthographic
/// projection, closing horizon crossings smoothly along the circular limb inside land.
pub fn orthographic_clip_polygon(
    poly: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> ClippedOrthoPoly {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    };
    orthographic_clip_polygon_with_basis(poly, &basis)
}

/// Exact front-hemisphere clip of a spherical polygon using a precomputed [`OrthoBasis`].
pub fn orthographic_clip_polygon_with_basis(
    poly: &[(f64, f64)],
    basis: &OrthoBasis,
) -> ClippedOrthoPoly {
    let mut n = poly.len();
    if n >= 2
        && (poly[0].0 - poly[n - 1].0).abs() < 1e-9
        && (poly[0].1 - poly[n - 1].1).abs() < 1e-9
    {
        n -= 1;
    }
    if n < 3 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    let pts3: Vec<[f64; 3]> = poly[..n]
        .iter()
        .map(|&(lon, lat)| lonlat_to_sphere3d(lon, lat, 1.0))
        .collect();
    let dots: Vec<f64> = pts3
        .iter()
        .map(|&p| OrthoBasis::dot3(p, basis.view_dir))
        .collect();

    if dots.iter().all(|&d| d < 0.0) {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    if dots.iter().all(|&d| d >= 0.0) {
        let mut ring: Vec<[f64; 2]> = pts3.iter().map(|&p| basis.project(p)).collect();
        ring.push(ring[0]);

        let mut arcs = Vec::new();
        let mut cur_arc: Vec<[f64; 2]> = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            // Skip artificial pole-cut segments in Antarctica
            if poly[i].1 <= -89.9 || poly[j].1 <= -89.9 {
                if cur_arc.len() >= 2 {
                    arcs.push(std::mem::take(&mut cur_arc));
                } else {
                    cur_arc.clear();
                }
                continue;
            }
            if cur_arc.is_empty() {
                cur_arc.push(ring[i]);
            }
            cur_arc.push(ring[j]);
        }
        if cur_arc.len() >= 2 {
            arcs.push(cur_arc);
        }

        return ClippedOrthoPoly {
            fills: vec![ring],
            arcs,
        };
    }

    let start = dots.iter().position(|&d| d < 0.0).unwrap_or(0);
    let mut front_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut stroke_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur_arc: Vec<[f64; 2]> = Vec::new();
    let mut cur_stroke: Vec<[f64; 2]> = Vec::new();

    for k in 0..n {
        let i = (start + k) % n;
        let j = (start + k + 1) % n;
        let da = dots[i];
        let db = dots[j];
        let pa = pts3[i];
        let pb = pts3[j];
        let is_pole_cut = poly[i].1 <= -89.9 || poly[j].1 <= -89.9;

        if da < 0.0 && db >= 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            let q_b = basis.project(pb);
            cur_arc = vec![q_int];
            if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                cur_arc.push(q_b);
            }
            if !is_pole_cut {
                cur_stroke = vec![q_int];
                if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                    cur_stroke.push(q_b);
                }
            } else {
                cur_stroke.clear();
            }
        } else if da >= 0.0 && db >= 0.0 {
            let q_b = basis.project(pb);
            if cur_arc
                .last()
                .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_b);
            }
            if is_pole_cut {
                if cur_stroke.len() >= 2 {
                    stroke_arcs.push(std::mem::take(&mut cur_stroke));
                } else {
                    cur_stroke.clear();
                }
            } else {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_b);
                }
            }
        } else if da >= 0.0 && db < 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            if cur_arc
                .last()
                .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_int);
            }
            if cur_arc.len() >= 2 {
                front_arcs.push(std::mem::take(&mut cur_arc));
            } else {
                cur_arc.clear();
            }
            if !is_pole_cut {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_int);
                }
            }
            if cur_stroke.len() >= 2 {
                stroke_arcs.push(std::mem::take(&mut cur_stroke));
            } else {
                cur_stroke.clear();
            }
        }
    }

    let m = front_arcs.len();
    if m == 0 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: stroke_arcs,
        };
    }

    let k2 = 2 * m;
    let mut angles = Vec::with_capacity(k2);
    for arc in &front_arcs {
        let p0 = arc[0];
        let p1 = arc[arc.len() - 1];
        angles.push(p0[1].atan2(p0[0]).rem_euclid(TAU));
        angles.push(p1[1].atan2(p1[0]).rem_euclid(TAU));
    }

    let mut sorted: Vec<usize> = (0..k2).collect();
    sorted.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));

    let ring_slice = &poly[..n];
    let pip_pieces = split_polygon_antimeridian(ring_slice, 0.0);
    let mut cached_pole: Option<Option<f64>> = None;
    let mut even_score = 0.0_f64;
    let mut odd_score = 0.0_f64;
    for idx in 0..k2 {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let d_ccw = if idx + 1 < k2 {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        if d_ccw <= 1e-12 {
            continue;
        }
        let mut hits = 0usize;
        for &frac in &[0.25_f64, 0.50, 0.75] {
            let mid = angles[u] + frac * d_ccw;
            let (mlon, mlat) = basis.inverse_horizon_lonlat(mid.cos(), mid.sin());
            let enclosed_pole = if mlat.abs() >= 89.999 {
                *cached_pole.get_or_insert_with(|| detect_enclosed_pole(ring_slice))
            } else {
                None
            };
            if point_in_split_pieces(mlon, mlat, &pip_pieces, enclosed_pole) {
                hits += 1;
            }
        }
        if hits > 0 {
            let w = (hits as f64 / 3.0) * d_ccw;
            if idx.is_multiple_of(2) {
                even_score += w;
            } else {
                odd_score += w;
            }
        }
    }

    let start_parity = if m == 1 && (even_score - odd_score).abs() < 1e-12 {
        let d0 = (angles[sorted[1]] - angles[sorted[0]]).max(0.0);
        let d1 = (TAU - d0).max(0.0);
        if d0 <= d1 { 0 } else { 1 }
    } else if even_score >= odd_score {
        0
    } else {
        1
    };

    let mut partner = vec![(0usize, 0.0_f64); k2];
    for idx in (start_parity..k2).step_by(2) {
        let next_idx = (idx + 1) % k2;
        let u = sorted[idx];
        let v = sorted[next_idx];
        let d_ccw = if next_idx > idx {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        partner[u] = (v, d_ccw);
        partner[v] = (u, -d_ccw);
    }

    let mut visited = vec![false; m];
    let mut fills = Vec::new();
    for start_arc in 0..m {
        if visited[start_arc] {
            continue;
        }
        let mut ring = Vec::new();
        let mut cur_ep = 2 * start_arc;
        loop {
            let cur_arc = cur_ep / 2;
            if visited[cur_arc] {
                break;
            }
            visited[cur_arc] = true;
            if cur_ep.is_multiple_of(2) {
                ring.extend_from_slice(&front_arcs[cur_arc]);
            } else {
                ring.extend(front_arcs[cur_arc].iter().rev().copied());
            }
            let exit_ep = cur_ep ^ 1;
            let (next_ep, sweep) = partner[exit_ep];
            let a0 = angles[exit_ep];
            let n_steps = ((sweep.abs().to_degrees() / 3.0).ceil() as usize).clamp(1, 64);
            for step in 1..n_steps {
                let a = a0 + sweep * (step as f64) / (n_steps as f64);
                ring.push([a.cos(), a.sin()]);
            }
            cur_ep = next_ep;
        }
        if ring.len() >= 3 {
            fills.push(ring);
        }
    }

    ClippedOrthoPoly {
        fills,
        arcs: stroke_arcs,
    }
}

/// Clip a `(lon_deg, lat_deg)` polyline to the visible front hemisphere of an Orthographic globe.
pub fn orthographic_clip_polyline(
    pts: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> Vec<Vec<[f64; 2]>> {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return Vec::new();
    };
    orthographic_clip_polyline_with_basis(pts, &basis)
}

/// Clip a `(lon_deg, lat_deg)` polyline using a precomputed [`OrthoBasis`].
pub fn orthographic_clip_polyline_with_basis(
    pts: &[(f64, f64)],
    basis: &OrthoBasis,
) -> Vec<Vec<[f64; 2]>> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut segs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let mut prev_state: Option<([f64; 3], f64)> = None;

    for &(lon, lat) in pts {
        if !lon.is_finite() || !lat.is_finite() {
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            prev_state = None;
            continue;
        }
        let pb = lonlat_to_sphere3d(lon, lat, 1.0);
        let db = OrthoBasis::dot3(pb, basis.view_dir);
        if let Some((pa, da)) = prev_state {
            if da >= 0.0 && db >= 0.0 {
                if cur.is_empty() {
                    cur.push(basis.project(pa));
                }
                cur.push(basis.project(pb));
            } else if da >= 0.0 && db < 0.0 {
                if cur.is_empty() {
                    cur.push(basis.project(pa));
                }
                cur.push(basis.horizon_intersection(pa, da, pb, db));
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            } else if da < 0.0 && db >= 0.0 {
                cur.clear();
                cur.push(basis.horizon_intersection(pa, da, pb, db));
                cur.push(basis.project(pb));
            } else if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        prev_state = Some((pb, db));
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

/// Returns `true` when `proj` has non-meridian interruption/cut seams that require jump-splitting
/// projected polygon rings rather than meridian-cut splitting.
pub fn has_non_meridian_seam(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Healpix { .. }
            | GeoProjection::Spilhaus
            | GeoProjection::ObliqueMercator { .. }
            | GeoProjection::TwoPointEquidistant { .. }
    )
}

/// Project a geographic polygon ring for projections with non-meridian seams, splitting across
/// large coordinate jumps and stitching split wrap-around segments when their endpoints meet.
pub fn project_seam_safe_polygon_rings(
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
    let mut segs = project_polyline_lonlat_shifted(poly, projection, center_lon);
    if segs.is_empty() {
        return Vec::new();
    }
    let (xmin, xmax, ymin, ymax) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax - xmin).abs().max(1e-6);
    let jump_y = 0.45 * (ymax - ymin).abs().max(1e-6);
    let is_jump =
        |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() > jump_x || (a[1] - b[1]).abs() > jump_y;
    if segs.len() >= 2
        && let (Some(&first_pt), Some(&last_pt)) = (
            segs.first().and_then(|s| s.first()),
            segs.last().and_then(|s| s.last()),
        )
        && !is_jump(last_pt, first_pt)
        && let Some(mut tail) = segs.pop()
    {
        let head = segs.remove(0);
        tail.extend(head);
        segs.insert(0, tail);
    }
    segs.into_iter()
        .filter(|seg| {
            seg.len() >= 3
                && seg
                    .first()
                    .zip(seg.last())
                    .is_some_and(|(&a, &b)| !is_jump(a, b))
        })
        .collect()
}

/// Map a 3D globe point (either near-unit Cartesian `(x, y, z)` or `(lon_deg, lat_deg, _)` when
/// radius `> 1.5`) to a unit-sphere vector.
pub fn map_globe_3d_unit(x: f64, y: f64, z: f64) -> Option<[f64; 3]> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let norm = (x * x + y * y + z * z).sqrt();
    if norm <= 1.5 {
        if norm < 1e-12 {
            None
        } else {
            Some([x / norm, y / norm, z / norm])
        }
    } else {
        Some(lonlat_to_sphere3d(x, y, 1.0))
    }
}

/// Compute the centered square disc bounding box `(x, y, width, height)` for a 3D globe inside
/// `plot_box = (px, py, pw, ph)` (~88% diameter).
pub fn globe_disc_bounds(px: f64, py: f64, pw: f64, ph: f64) -> (f64, f64, f64, f64) {
    let size = pw.min(ph).max(0.0);
    let radius = 0.44 * size;
    let cx = px + 0.5 * pw;
    let cy = py + 0.5 * ph;
    (cx - radius, cy - radius, 2.0 * radius, 2.0 * radius)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_coastlines;

    fn poly_signed_area_2d(ring: &[[f64; 2]]) -> f64 {
        let mut area = 0.0;
        for w in ring.windows(2) {
            area += w[0][0] * w[1][1] - w[1][0] * w[0][1];
        }
        if let (Some(first), Some(last)) = (ring.first(), ring.last()) {
            area += last[0] * first[1] - first[0] * last[1];
        }
        0.5 * area
    }

    #[test]
    fn orthographic_clip_polygon_closes_along_short_limb_without_slivers() {
        let coastlines = world_coastlines();
        for &clat in &[-60.0, -30.0, 0.0, 15.0, 25.0, 28.0, 45.0, 70.0] {
            for clon in (-180..=165).step_by(15) {
                let clon = clon as f64;
                let basis = OrthoBasis::new(clon, clat).unwrap();
                for (p_idx, poly) in coastlines.iter().enumerate() {
                    let max_poly_lat = poly
                        .iter()
                        .map(|&(_, lat)| lat)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let clipped = orthographic_clip_polygon(poly, clon, clat);
                    for ring in &clipped.fills {
                        let area = poly_signed_area_2d(ring).abs();
                        assert!(
                            area < 0.65 * std::f64::consts::PI,
                            "polygon {p_idx} at ({clon}, {clat}) produced oversized clipped ring area {area:.3}"
                        );
                        if max_poly_lat < 84.5 {
                            for &[x, y] in ring {
                                let zc = (1.0 - x * x - y * y).max(0.0).sqrt();
                                let p3z =
                                    x * basis.east[2] + y * basis.north[2] + zc * basis.view_dir[2];
                                let pt_lat = p3z.clamp(-1.0, 1.0).asin().to_degrees();
                                assert!(
                                    pt_lat <= 85.0,
                                    "polygon {p_idx} (max_lat={max_poly_lat:.2}) at ({clon}, {clat}) bridged near north pole (lat={pt_lat:.2})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
