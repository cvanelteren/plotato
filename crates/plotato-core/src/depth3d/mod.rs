//! 3D triangle intersection splitting, BVH-accelerated line-surface piercing, and 2D screen-tile
//! scatter depth indexing for depth-accurate vector (SVG / PDF) and CPU painter's rendering.

mod bvh;
#[cfg(test)]
mod tests;
pub mod tiles;

use bvh::{Aabb3, Bvh, PLANE_EPS};
use glam::Vec3;

pub use tiles::{DEFAULT_TILE_SIZE, ScreenTiles, ScreenTri};

const OVERLAP_EPS: f32 = 1e-5;
const MAX_SPLITS_PER_TRI: u8 = 6;
const MAX_TOTAL_TRIS: usize = 48_000;
const MAX_RETAINED_SCRATCH_CAP: usize = 256;

/// A 3D triangle tagged with its originating series/group identifier and caller payload.
#[derive(Debug, Clone)]
pub struct DepthTri3D<M> {
    /// Triangle vertex positions in normalized unit-cube coordinates.
    pub verts: [Vec3; 3],
    /// Originating series or group identifier; triangles with the same ID do not split each other.
    pub series_id: usize,
    /// Caller-supplied per-triangle metadata preserved across splits.
    pub meta: M,
}

/// Compute the plane `(unit_normal, d)` where `dot(n, p) + d == 0` for points on `tri`.
#[inline]
fn tri_plane(v: [Vec3; 3]) -> Option<(Vec3, f32)> {
    let n = (v[1] - v[0]).cross(v[2] - v[0]);
    let len = n.length();
    if !len.is_finite() || len < 1e-7 {
        return None;
    }
    let un = n / len;
    Some((un, -un.dot(v[0])))
}

/// Test whether triangle `a` strictly crosses the plane of `b` AND their intersection segments
/// along the plane-plane line overlap strictly in 3D space.
///
/// Returns `Some([d0, d1, d2])` (signed distances of `a`'s vertices to `b`'s plane) when `a`
/// must be split along `b`'s plane.
fn crossing_signed_distances(a: [Vec3; 3], b: [Vec3; 3]) -> Option<[f32; 3]> {
    let (nb, db) = tri_plane(b)?;
    let da = [nb.dot(a[0]) + db, nb.dot(a[1]) + db, nb.dot(a[2]) + db];
    let has_pos_a = da.iter().any(|&d| d > PLANE_EPS);
    let has_neg_a = da.iter().any(|&d| d < -PLANE_EPS);
    if !(has_pos_a && has_neg_a) {
        return None;
    }

    let (na, da_plane) = tri_plane(a)?;
    let db_vals = [
        na.dot(b[0]) + da_plane,
        na.dot(b[1]) + da_plane,
        na.dot(b[2]) + da_plane,
    ];
    let has_pos_b = db_vals.iter().any(|&d| d > PLANE_EPS);
    let has_neg_b = db_vals.iter().any(|&d| d < -PLANE_EPS);
    if !(has_pos_b && has_neg_b) {
        return None;
    }

    let dir = na.cross(nb);
    let dir_len_sq = dir.length_squared();
    if !dir_len_sq.is_finite() || dir_len_sq < 1e-10 {
        return None;
    }
    let axis = dir / dir_len_sq.sqrt();

    let (a_lo, a_hi) = plane_crossing_interval(a, da, axis)?;
    let (b_lo, b_hi) = plane_crossing_interval(b, db_vals, axis)?;

    let ov_lo = a_lo.max(b_lo);
    let ov_hi = a_hi.min(b_hi);
    if ov_hi - ov_lo > OVERLAP_EPS {
        Some(da)
    } else {
        None
    }
}

/// Project the 2 points where `tri` crosses a plane (with signed vertex distances `d`) onto `axis`.
fn plane_crossing_interval(v: [Vec3; 3], d: [f32; 3], axis: Vec3) -> Option<(f32, f32)> {
    let mut hits = [0.0_f32; 4];
    let mut count = 0usize;
    let edges = [(0, 1), (1, 2), (2, 0)];
    for (i, j) in edges {
        let di = d[i];
        let dj = d[j];
        if di.abs() <= PLANE_EPS {
            if count < hits.len() {
                hits[count] = v[i].dot(axis);
                count += 1;
            }
        } else if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let t = di / (di - dj);
            let p = v[i].lerp(v[j], t);
            if count < hits.len() {
                hits[count] = p.dot(axis);
                count += 1;
            }
        }
    }
    if count < 2 {
        return None;
    }
    let mut lo = hits[0];
    let mut hi = hits[0];
    for &h in &hits[1..count] {
        lo = lo.min(h);
        hi = hi.max(h);
    }
    Some((lo, hi))
}

/// Split triangle `v` along the plane where vertices have signed distances `d` (at least one
/// positive and one negative). Appends 1, 2, or 3 non-degenerate sub-triangles preserving winding
/// directly into `out` with `next_depth`.
fn push_split_tri_by_distances(
    v: [Vec3; 3],
    d: [f32; 3],
    next_depth: u8,
    out: &mut Vec<([Vec3; 3], u8)>,
) {
    let classify = |val: f32| -> i8 {
        if val > PLANE_EPS {
            1
        } else if val < -PLANE_EPS {
            -1
        } else {
            0
        }
    };
    let s = [classify(d[0]), classify(d[1]), classify(d[2])];

    for k in 0..3 {
        if s[k] == 0 {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            if s[i] * s[j] < 0 {
                let t = d[i] / (d[i] - d[j]);
                let m = v[i].lerp(v[j], t);
                out.push(([v[k], v[i], m], next_depth));
                out.push(([v[k], m, v[j]], next_depth));
            } else {
                out.push((v, next_depth));
            }
            return;
        }
    }

    let lone = if s[0] != s[1] && s[0] != s[2] {
        0
    } else if s[1] != s[0] && s[1] != s[2] {
        1
    } else {
        2
    };
    let i = (lone + 1) % 3;
    let j = (lone + 2) % 3;

    let ti = d[lone] / (d[lone] - d[i]);
    let tj = d[lone] / (d[lone] - d[j]);
    let pi = v[lone].lerp(v[i], ti);
    let pj = v[lone].lerp(v[j], tj);

    out.push(([v[lone], pi, pj], next_depth));
    out.push(([pi, v[i], v[j]], next_depth));
    out.push(([pi, v[j], pj], next_depth));
}

/// Split intersecting 3D triangles from different `series_id` groups along their exact 3D
/// intersection lines so subsequent back-to-front painter's sorting renders accurate occlusion
/// seams with zero popping or z-fighting.
///
/// Uses a conservative BVH with sorted candidate indices so output is bit-identical to the
/// legacy linear scan while running dramatically faster on dense meshes.
pub fn split_intersecting_triangles_3d<M: Clone>(tris: Vec<DepthTri3D<M>>) -> Vec<DepthTri3D<M>> {
    split_intersecting_triangles_3d_with_limit(tris, MAX_TOTAL_TRIS)
}

/// Internal entry point allowing a custom total-triangle cap (used by `scene3d::flatten`).
pub(crate) fn split_intersecting_triangles_3d_with_limit<M: Clone>(
    tris: Vec<DepthTri3D<M>>,
    max_total_tris: usize,
) -> Vec<DepthTri3D<M>> {
    if tris.len() < 2 {
        return tris;
    }

    let mut series_boxes: Vec<(usize, Aabb3)> = Vec::new();
    for tri in &tris {
        let bb = Aabb3::from_tri(tri.verts);
        if let Some((_, existing)) = series_boxes.iter_mut().find(|(id, _)| *id == tri.series_id) {
            existing.expand(bb);
        } else {
            series_boxes.push((tri.series_id, bb));
        }
    }
    if series_boxes.len() < 2 {
        return tris;
    }

    let mut any_series_overlap = false;
    for i in 0..series_boxes.len() {
        for j in (i + 1)..series_boxes.len() {
            if series_boxes[i].1.overlaps(series_boxes[j].1) {
                any_series_overlap = true;
                break;
            }
        }
        if any_series_overlap {
            break;
        }
    }
    if !any_series_overlap {
        return tris;
    }

    let cutters: Vec<([Vec3; 3], usize, Aabb3)> = tris
        .iter()
        .map(|t| (t.verts, t.series_id, Aabb3::from_tri(t.verts)))
        .collect();
    let cutter_boxes: Vec<Aabb3> = cutters.iter().map(|&(_, _, bb)| bb).collect();
    let bvh = Bvh::build(&cutter_boxes);

    let mut out: Vec<DepthTri3D<M>> = Vec::with_capacity(tris.len());
    let mut candidate_indices: Vec<usize> = Vec::new();
    let mut queue: Vec<([Vec3; 3], u8)> = Vec::new();
    let mut next_queue: Vec<([Vec3; 3], u8)> = Vec::new();

    for tri in tris {
        if out.len() >= max_total_tris {
            out.push(tri);
            continue;
        }
        let tri_bb = Aabb3::from_tri(tri.verts);
        candidate_indices.clear();
        bvh.query(tri_bb, |c_idx| {
            let (_, c_sid, c_bb) = cutters[c_idx];
            if c_sid != tri.series_id && tri_bb.overlaps(c_bb) {
                candidate_indices.push(c_idx);
            }
        });
        if candidate_indices.is_empty() {
            out.push(tri);
            continue;
        }
        candidate_indices.sort_unstable();

        queue.clear();
        queue.push((tri.verts, 0));

        for &c_idx in &candidate_indices {
            if queue.len() > 64 || out.len() + queue.len() >= max_total_tris {
                break;
            }
            let (c_verts, _, c_bb) = cutters[c_idx];
            next_queue.clear();
            for (frag, depth) in queue.drain(..) {
                if depth < MAX_SPLITS_PER_TRI
                    && Aabb3::from_tri(frag).overlaps(c_bb)
                    && let Some(dists) = crossing_signed_distances(frag, c_verts)
                {
                    push_split_tri_by_distances(frag, dists, depth + 1, &mut next_queue);
                } else {
                    next_queue.push((frag, depth));
                }
            }
            std::mem::swap(&mut queue, &mut next_queue);
        }

        for (frag, _) in queue.drain(..) {
            out.push(DepthTri3D {
                verts: frag,
                series_id: tri.series_id,
                meta: tri.meta.clone(),
            });
        }

        if candidate_indices.capacity() > MAX_RETAINED_SCRATCH_CAP {
            candidate_indices.clear();
            candidate_indices.shrink_to(MAX_RETAINED_SCRATCH_CAP);
        }
        if queue.capacity() > MAX_RETAINED_SCRATCH_CAP {
            queue.shrink_to(MAX_RETAINED_SCRATCH_CAP);
        }
        if next_queue.capacity() > MAX_RETAINED_SCRATCH_CAP {
            next_queue.clear();
            next_queue.shrink_to(MAX_RETAINED_SCRATCH_CAP);
        }
    }

    out
}

/// Moller-Trumbore ray-segment vs triangle intersection returning `t in (1e-4, 1 - 1e-4)`.
fn segment_tri_intersection_t(p0: Vec3, p1: Vec3, tri: [Vec3; 3]) -> Option<f32> {
    let dir = p1 - p0;
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = p0 - tri[0];
    let u = f * s.dot(h);
    if !(-PLANE_EPS..=1.0 + PLANE_EPS).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -PLANE_EPS || u + v > 1.0 + PLANE_EPS {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-4 && t < 1.0 - 1e-4 {
        Some(t)
    } else {
        None
    }
}

fn finalize_segment_splits(p0: Vec3, p1: Vec3, mut ts: Vec<f32>) -> Vec<(Vec3, Vec3)> {
    if ts.is_empty() {
        return vec![(p0, p1)];
    }
    ts.sort_by(f32::total_cmp);
    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-4);

    let mut out = Vec::with_capacity(ts.len() + 1);
    let mut prev_t = 0.0_f32;
    for t in ts {
        if t - prev_t > 1e-4 {
            out.push((p0.lerp(p1, prev_t), p0.lerp(p1, t)));
            prev_t = t;
        }
    }
    if 1.0 - prev_t > 1e-4 {
        out.push((p0.lerp(p1, prev_t), p1));
    }
    if out.is_empty() {
        out.push((p0, p1));
    }
    out
}

/// Reusable BVH-backed splitter that accelerates piercing tests of many 3D line segments against
/// a fixed triangle set.
pub struct SegmentSplitter {
    tris: Vec<([Vec3; 3], Aabb3)>,
    bvh: Bvh,
}

impl SegmentSplitter {
    /// Build a reusable [`SegmentSplitter`] over `tris`.
    pub fn new<M>(tris: &[DepthTri3D<M>]) -> Self {
        let records: Vec<([Vec3; 3], Aabb3)> = tris
            .iter()
            .map(|t| (t.verts, Aabb3::from_tri(t.verts)))
            .collect();
        let boxes: Vec<Aabb3> = records.iter().map(|&(_, bb)| bb).collect();
        let bvh = Bvh::build(&boxes);
        Self { tris: records, bvh }
    }

    /// Split line segment `(p0, p1)` wherever it pierces any triangle in this splitter.
    ///
    /// Produces bit-identical segments to [`split_segment_against_triangles_3d`].
    pub fn split(&self, p0: Vec3, p1: Vec3) -> Vec<(Vec3, Vec3)> {
        if self.tris.is_empty() {
            return vec![(p0, p1)];
        }
        let seg_bb = Aabb3::from_seg(p0, p1);
        let mut ts: Vec<f32> = Vec::new();
        self.bvh.query(seg_bb, |idx| {
            let (verts, bb) = self.tris[idx];
            if bb.overlaps(seg_bb)
                && let Some(t) = segment_tri_intersection_t(p0, p1, verts)
            {
                ts.push(t);
            }
        });
        finalize_segment_splits(p0, p1, ts)
    }
}

/// Split a 3D line segment `(p0, p1)` wherever it pierces any triangle in `tris` so the near
/// and far pieces sort accurately on opposite sides of the surface in painter's order.
pub fn split_segment_against_triangles_3d<M>(
    p0: Vec3,
    p1: Vec3,
    tris: &[DepthTri3D<M>],
) -> Vec<(Vec3, Vec3)> {
    if tris.is_empty() {
        return vec![(p0, p1)];
    }
    let seg_bb = Aabb3::from_seg(p0, p1);
    let mut ts: Vec<f32> = Vec::new();
    for tri in tris {
        if Aabb3::from_tri(tri.verts).overlaps(seg_bb)
            && let Some(t) = segment_tri_intersection_t(p0, p1, tri.verts)
        {
            ts.push(t);
        }
    }
    finalize_segment_splits(p0, p1, ts)
}

/// Interpolate the projected NDC depth `z` of a 2D projected triangle `(p0, p1, p2)` where each
/// vertex is `[screen_x, screen_y, ndc_z]` at screen point `(sx, sy)`.
///
/// Returns `Some(ndc_z)` if `(sx, sy)` lies inside (or on the boundary of) the triangle.
#[inline]
pub fn tri_depth_at_screen_pt(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    sx: f64,
    sy: f64,
) -> Option<f64> {
    let min_x = p0[0].min(p1[0]).min(p2[0]);
    let max_x = p0[0].max(p1[0]).max(p2[0]);
    let min_y = p0[1].min(p1[1]).min(p2[1]);
    let max_y = p0[1].max(p1[1]).max(p2[1]);
    if sx < min_x - 1e-6 || sx > max_x + 1e-6 || sy < min_y - 1e-6 || sy > max_y + 1e-6 {
        return None;
    }
    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
    if denom.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / denom;
    let w0 = ((p1[1] - p2[1]) * (sx - p2[0]) + (p2[0] - p1[0]) * (sy - p2[1])) * inv;
    let w1 = ((p2[1] - p0[1]) * (sx - p2[0]) + (p0[0] - p2[0]) * (sy - p2[1])) * inv;
    let w2 = 1.0 - w0 - w1;
    let eps = -1e-5;
    if w0 >= eps && w1 >= eps && w2 >= eps {
        Some(w0 * p0[2] + w1 * p1[2] + w2 * p2[2])
    } else {
        None
    }
}
