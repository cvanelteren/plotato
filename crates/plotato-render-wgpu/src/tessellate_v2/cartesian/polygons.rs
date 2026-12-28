//! 2D polygon ear-clipping triangulation, circles, and arrows.

use std::f64::consts::TAU;

use crate::tessellate::MeshBuilder2D;

/// Ear-clipping polygon triangulation supporting arbitrary simple concave polygons.
pub(crate) fn push_polygon_ear_clip(b2: &mut MeshBuilder2D, pts: &[(f64, f64)], col: [f32; 4]) {
    if pts.len() < 3 || col[3] <= 0.0 {
        return;
    }
    let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        if let Some(&(px, py)) = clean.last()
            && (x - px).hypot(y - py) < 1e-7
        {
            continue;
        }
        clean.push((x, y));
    }
    if clean.len() >= 2
        && let (Some(&first), Some(&last)) = (clean.first(), clean.last())
        && (first.0 - last.0).hypot(first.1 - last.1) < 1e-7
    {
        clean.pop();
    }
    if clean.len() < 3 {
        return;
    }
    if clean.len() == 3 {
        b2.push_convex_poly(&clean, col);
        return;
    }

    // Compute signed area; normalize so positive orientation corresponds to cross > 0.
    let mut signed_area2 = 0.0_f64;
    for i in 0..clean.len() {
        let a = clean[i];
        let b = clean[(i + 1) % clean.len()];
        signed_area2 += a.0 * b.1 - b.0 * a.1;
    }
    if signed_area2.abs() < 1e-12 {
        return;
    }
    if signed_area2 < 0.0 {
        clean.reverse();
    }

    let base = b2.verts.len() as u32;
    for &(px, py) in &clean {
        b2.push_vert(px, py, col);
    }

    ear_clip_clean_ccw(b2, &clean, base);
}

const NO_BLOCKER: usize = usize::MAX;
const GRID_MIN_VERTS: usize = 24;

struct VertexSpatialGrid {
    grid_n: usize,
    gx0: f64,
    gy0: f64,
    inv_gx: f64,
    inv_gy: f64,
    offsets: Vec<u32>,
    verts: Vec<usize>,
}

impl VertexSpatialGrid {
    fn build(clean: &[(f64, f64)]) -> Option<Self> {
        let n = clean.len();
        if n < GRID_MIN_VERTS {
            return None;
        }
        let mut gx0 = f64::INFINITY;
        let mut gx1 = f64::NEG_INFINITY;
        let mut gy0 = f64::INFINITY;
        let mut gy1 = f64::NEG_INFINITY;
        for &(x, y) in clean {
            gx0 = gx0.min(x);
            gx1 = gx1.max(x);
            gy0 = gy0.min(y);
            gy1 = gy1.max(y);
        }
        let span_x = gx1 - gx0;
        let span_y = gy1 - gy0;
        if !(span_x > 0.0 && span_y > 0.0 && span_x.is_finite() && span_y.is_finite()) {
            return None;
        }
        let grid_n = ((n as f64).sqrt().ceil() as usize).clamp(4, 32);
        let inv_gx = (grid_n as f64) / span_x;
        let inv_gy = (grid_n as f64) / span_y;
        let num_cells = grid_n * grid_n;
        let mut offsets = vec![0u32; num_cells + 1];
        let max_c = (grid_n - 1) as isize;
        for &(x, y) in clean {
            let cx = (((x - gx0) * inv_gx) as isize).clamp(0, max_c) as usize;
            let cy = (((y - gy0) * inv_gy) as isize).clamp(0, max_c) as usize;
            offsets[cy * grid_n + cx + 1] += 1;
        }
        for i in 0..num_cells {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets[..num_cells].to_vec();
        let mut verts = vec![0usize; n];
        for (idx, &(x, y)) in clean.iter().enumerate() {
            let cx = (((x - gx0) * inv_gx) as isize).clamp(0, max_c) as usize;
            let cy = (((y - gy0) * inv_gy) as isize).clamp(0, max_c) as usize;
            let c = cy * grid_n + cx;
            verts[cursor[c] as usize] = idx;
            cursor[c] += 1;
        }
        Some(Self {
            grid_n,
            gx0,
            gy0,
            inv_gx,
            inv_gy,
            offsets,
            verts,
        })
    }

    #[inline]
    fn find_blocker(
        &self,
        clean: &[(f64, f64)],
        alive: &[bool],
        tri: (usize, usize, usize),
        bbox: (f64, f64, f64, f64),
    ) -> usize {
        let (i_prev, i_curr, i_next) = tri;
        let (min_x, max_x, min_y, max_y) = bbox;
        let a = clean[i_prev];
        let b = clean[i_curr];
        let c = clean[i_next];
        let max_c = (self.grid_n - 1) as isize;
        let cx0 = (((min_x - self.gx0) * self.inv_gx) as isize).clamp(0, max_c) as usize;
        let cx1 = (((max_x - self.gx0) * self.inv_gx) as isize).clamp(0, max_c) as usize;
        let cy0 = (((min_y - self.gy0) * self.inv_gy) as isize).clamp(0, max_c) as usize;
        let cy1 = (((max_y - self.gy0) * self.inv_gy) as isize).clamp(0, max_c) as usize;
        for cy in cy0..=cy1 {
            let row = cy * self.grid_n;
            for cx in cx0..=cx1 {
                let cell = row + cx;
                let s = self.offsets[cell] as usize;
                let e = self.offsets[cell + 1] as usize;
                for &idx in &self.verts[s..e] {
                    if !alive[idx] || idx == i_prev || idx == i_curr || idx == i_next {
                        continue;
                    }
                    let p = clean[idx];
                    if p.0 < min_x || p.0 > max_x || p.1 < min_y || p.1 > max_y {
                        continue;
                    }
                    if point_in_triangle_2d(p, a, b, c) {
                        return idx;
                    }
                }
            }
        }
        NO_BLOCKER
    }
}

#[inline]
fn vertex_cross(clean: &[(f64, f64)], prev: usize, curr: usize, next: usize) -> f64 {
    let a = clean[prev];
    let b = clean[curr];
    let c = clean[next];
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

/// Accelerated ear-clipping on a cleaned CCW simple polygon ring.
///
/// Uses a doubly-linked vertex ring, per-vertex convexity & blocker caching with
/// refcount-tracked resume position, and a flat CSR 2D spatial grid for `n >= 24`,
/// producing the exact same triangle sequence as naive left-to-right ear clipping.
fn ear_clip_clean_ccw(b2: &mut MeshBuilder2D, clean: &[(f64, f64)], base: u32) {
    let n = clean.len();
    let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { n - 1 } else { i - 1 }).collect();
    let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { 0 } else { i + 1 }).collect();
    let mut alive = vec![true; n];
    let mut convex: Vec<bool> = (0..n)
        .map(|i| vertex_cross(clean, prev[i], i, next[i]) > 1e-11)
        .collect();
    let mut blocker = vec![NO_BLOCKER; n];
    let mut block_refcount = vec![0u32; n];
    let grid = VertexSpatialGrid::build(clean);

    let mut head = 0usize;
    let mut scan_start = 0usize;
    let mut rem_len = n;
    let mut guard = n * n + 16;

    let clear_blocker = |v: usize, blocker: &mut [usize], block_refcount: &mut [u32]| {
        let old = blocker[v];
        if old != NO_BLOCKER {
            block_refcount[old] = block_refcount[old].saturating_sub(1);
            blocker[v] = NO_BLOCKER;
        }
    };

    while rem_len > 3 && guard > 0 {
        guard -= 1;
        let mut clipped = false;
        let mut curr = scan_start;

        loop {
            let i_prev = prev[curr];
            let i_next = next[curr];

            if convex[curr] {
                let blk = blocker[curr];
                let still_blocked = blk != NO_BLOCKER && alive[blk];
                if !still_blocked {
                    clear_blocker(curr, &mut blocker, &mut block_refcount);
                    let a = clean[i_prev];
                    let b = clean[curr];
                    let c = clean[i_next];
                    let min_x = a.0.min(b.0).min(c.0);
                    let max_x = a.0.max(b.0).max(c.0);
                    let min_y = a.1.min(b.1).min(c.1);
                    let max_y = a.1.max(b.1).max(c.1);

                    let found = if let Some(ref g) = grid {
                        g.find_blocker(
                            clean,
                            &alive,
                            (i_prev, curr, i_next),
                            (min_x, max_x, min_y, max_y),
                        )
                    } else {
                        let mut hit = NO_BLOCKER;
                        let mut probe = next[i_next];
                        while probe != i_prev {
                            let p = clean[probe];
                            if p.0 >= min_x
                                && p.0 <= max_x
                                && p.1 >= min_y
                                && p.1 <= max_y
                                && point_in_triangle_2d(p, a, b, c)
                            {
                                hit = probe;
                                break;
                            }
                            probe = next[probe];
                        }
                        hit
                    };

                    if found == NO_BLOCKER {
                        b2.push_tri(
                            base + i_prev as u32,
                            base + curr as u32,
                            base + i_next as u32,
                        );
                        next[i_prev] = i_next;
                        prev[i_next] = i_prev;
                        alive[curr] = false;
                        rem_len -= 1;
                        convex[i_prev] =
                            vertex_cross(clean, prev[i_prev], i_prev, next[i_prev]) > 1e-11;
                        convex[i_next] =
                            vertex_cross(clean, prev[i_next], i_next, next[i_next]) > 1e-11;
                        clear_blocker(i_prev, &mut blocker, &mut block_refcount);
                        clear_blocker(i_next, &mut blocker, &mut block_refcount);
                        if curr == head {
                            head = i_next;
                            scan_start = head;
                        } else if i_next == head || block_refcount[curr] > 0 {
                            scan_start = head;
                        } else {
                            scan_start = i_prev;
                        }
                        clipped = true;
                        break;
                    }
                    blocker[curr] = found;
                    block_refcount[found] += 1;
                }
            }

            curr = i_next;
            if curr == head {
                break;
            }
        }

        if !clipped {
            // Degenerate/self-touching fallback: clip sharpest positive angle.
            let mut best_v = None;
            let mut best_cross = f64::NEG_INFINITY;
            let mut v = head;
            for _ in 0..rem_len {
                let cross = vertex_cross(clean, prev[v], v, next[v]);
                if cross > best_cross {
                    best_cross = cross;
                    best_v = Some(v);
                }
                v = next[v];
            }
            if let Some(bv) = best_v {
                let i_prev = prev[bv];
                let i_next = next[bv];
                b2.push_tri(base + i_prev as u32, base + bv as u32, base + i_next as u32);
                clear_blocker(bv, &mut blocker, &mut block_refcount);
                next[i_prev] = i_next;
                prev[i_next] = i_prev;
                alive[bv] = false;
                rem_len -= 1;
                if bv == head {
                    head = i_next;
                }
                convex[i_prev] = vertex_cross(clean, prev[i_prev], i_prev, next[i_prev]) > 1e-11;
                convex[i_next] = vertex_cross(clean, prev[i_next], i_next, next[i_next]) > 1e-11;
                clear_blocker(i_prev, &mut blocker, &mut block_refcount);
                clear_blocker(i_next, &mut blocker, &mut block_refcount);
                scan_start = head;
            } else {
                break;
            }
        }
    }

    if rem_len == 3 {
        let a = head;
        let b = next[a];
        let c = next[b];
        b2.push_tri(base + a as u32, base + b as u32, base + c as u32);
    }
}

#[inline]
fn point_in_triangle_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let c1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let c2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let c3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
}

#[inline]
pub(crate) fn push_circle_fill(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r: f64,
    segs: usize,
    col: [f32; 4],
) {
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r <= 0.0 || col[3] <= 0.0 {
        return;
    }
    let segs = segs.max(8);
    let center = b2.push_vert(cx, cy, col);
    let first = b2.verts.len() as u32;
    for s in 0..segs {
        let ang = (s as f64 / segs as f64) * TAU;
        let (sin_a, cos_a) = ang.sin_cos();
        b2.push_vert(cx + r * cos_a, cy + r * sin_a, col);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        b2.push_tri(center, first + s as u32, first + next as u32);
    }
}

#[inline]
pub(crate) fn push_circle_outline(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r: f64,
    segs: usize,
    lw: f64,
    col: [f32; 4],
) {
    if !cx.is_finite()
        || !cy.is_finite()
        || !r.is_finite()
        || r <= 0.0
        || !lw.is_finite()
        || lw <= 0.0
        || col[3] <= 0.0
    {
        return;
    }
    let segs = segs.max(12);
    let r_in = (r - 0.5 * lw).max(0.0);
    let r_out = r + 0.5 * lw;
    let base = b2.verts.len() as u32;
    for s in 0..segs {
        let ang = (s as f64 / segs as f64) * TAU;
        let (sin_a, cos_a) = ang.sin_cos();
        b2.push_vert(cx + r_in * cos_a, cy + r_in * sin_a, col);
        b2.push_vert(cx + r_out * cos_a, cy + r_out * sin_a, col);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        let i0 = base + (s as u32) * 2;
        let o0 = i0 + 1;
        let i1 = base + (next as u32) * 2;
        let o1 = i1 + 1;
        b2.push_tri(i0, o0, o1);
        b2.push_tri(i0, o1, i1);
    }
}

pub(in super::super) fn push_arrow_2d(
    b2: &mut MeshBuilder2D,
    start: [f64; 2],
    tip: [f64; 2],
    lw: f64,
    head: (f64, f64),
    col: [f32; 4],
) {
    push_arrow_2d_with_clipped_tail(b2, start, start, tip, lw, head, col);
}

pub(in super::super) fn push_arrow_2d_with_clipped_tail(
    b2: &mut MeshBuilder2D,
    start: [f64; 2],
    clipped_start: [f64; 2],
    tip: [f64; 2],
    lw: f64,
    head: (f64, f64),
    col: [f32; 4],
) {
    let [sx, sy] = start;
    let [csx, csy] = clipped_start;
    let [tx, ty] = tip;
    let (head_length, head_width) = head;
    if col[3] <= 0.0 || !sx.is_finite() || !sy.is_finite() || !tx.is_finite() || !ty.is_finite() {
        return;
    }
    let dx = tx - sx;
    let dy = ty - sy;
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-4 {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let px = -uy;
    let py = ux;

    let eff_hl = if head_length.is_finite() {
        let base = head_length.max(1.5);
        if lw > 0.0 { base.min(len * 0.7) } else { base }
    } else if lw > 0.0 {
        4.5_f64.min(len * 0.7)
    } else {
        4.5
    };
    let eff_hw = if head_width.is_finite() {
        head_width.max(1.0)
    } else {
        3.0
    };
    let hw = 0.5 * eff_hw;
    let ex = tx - ux * eff_hl;
    let ey = ty - uy * eff_hl;

    if lw > 0.0 {
        let max_move = (len - eff_hl).max(0.0);
        let moved = (csx - sx).hypot(csy - sy);
        let (tail_x, tail_y) = if moved < max_move {
            (csx, csy)
        } else {
            (ex, ey)
        };
        if (ex - tail_x).hypot(ey - tail_y) > 0.25 {
            b2.push_line_segment(tail_x, tail_y, ex, ey, lw, col);
        }
    }
    let head = [
        (tx, ty),
        (ex + px * hw, ey + py * hw),
        (ex - px * hw, ey - py * hw),
    ];
    b2.push_convex_poly(&head, col);
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::GeoProjection;
    use plotato_geo::geo_marks::project_geo_polygon;
    use plotato_geo::{world_coastlines, world_lakes};

    fn naive_ear_clip_reference(b2: &mut MeshBuilder2D, pts: &[(f64, f64)], col: [f32; 4]) {
        if pts.len() < 3 || col[3] <= 0.0 {
            return;
        }
        let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
        for &(x, y) in pts {
            if !x.is_finite() || !y.is_finite() {
                return;
            }
            if let Some(&(px, py)) = clean.last()
                && (x - px).hypot(y - py) < 1e-7
            {
                continue;
            }
            clean.push((x, y));
        }
        if clean.len() >= 2
            && let (Some(&first), Some(&last)) = (clean.first(), clean.last())
            && (first.0 - last.0).hypot(first.1 - last.1) < 1e-7
        {
            clean.pop();
        }
        if clean.len() < 3 {
            return;
        }
        if clean.len() == 3 {
            b2.push_convex_poly(&clean, col);
            return;
        }
        let mut signed_area2 = 0.0_f64;
        for i in 0..clean.len() {
            let a = clean[i];
            let b = clean[(i + 1) % clean.len()];
            signed_area2 += a.0 * b.1 - b.0 * a.1;
        }
        if signed_area2.abs() < 1e-12 {
            return;
        }
        if signed_area2 < 0.0 {
            clean.reverse();
        }
        let base = b2.verts.len() as u32;
        for &(px, py) in &clean {
            b2.push_vert(px, py, col);
        }
        let mut rem: Vec<usize> = (0..clean.len()).collect();
        let mut guard = clean.len() * clean.len() + 16;
        while rem.len() > 3 && guard > 0 {
            guard -= 1;
            let m = rem.len();
            let mut clipped = false;
            for i in 0..m {
                let i_prev = rem[(i + m - 1) % m];
                let i_curr = rem[i];
                let i_next = rem[(i + 1) % m];
                let a = clean[i_prev];
                let b = clean[i_curr];
                let c = clean[i_next];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-11 {
                    continue;
                }
                let min_x = a.0.min(b.0).min(c.0);
                let max_x = a.0.max(b.0).max(c.0);
                let min_y = a.1.min(b.1).min(c.1);
                let max_y = a.1.max(b.1).max(c.1);
                let mut contains_other = false;
                for &idx in &rem {
                    if idx == i_prev || idx == i_curr || idx == i_next {
                        continue;
                    }
                    let p = clean[idx];
                    if p.0 < min_x || p.0 > max_x || p.1 < min_y || p.1 > max_y {
                        continue;
                    }
                    if point_in_triangle_2d(p, a, b, c) {
                        contains_other = true;
                        break;
                    }
                }
                if !contains_other {
                    b2.push_tri(
                        base + i_prev as u32,
                        base + i_curr as u32,
                        base + i_next as u32,
                    );
                    rem.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                let mut best_i = None;
                let mut best_cross = f64::NEG_INFINITY;
                for i in 0..m {
                    let a = clean[rem[(i + m - 1) % m]];
                    let b = clean[rem[i]];
                    let c = clean[rem[(i + 1) % m]];
                    let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                    if cross > best_cross {
                        best_cross = cross;
                        best_i = Some(i);
                    }
                }
                if let Some(i) = best_i {
                    let i_prev = rem[(i + m - 1) % m];
                    let i_curr = rem[i];
                    let i_next = rem[(i + 1) % m];
                    b2.push_tri(
                        base + i_prev as u32,
                        base + i_curr as u32,
                        base + i_next as u32,
                    );
                    rem.remove(i);
                } else {
                    break;
                }
            }
        }
        if rem.len() == 3 {
            b2.push_tri(
                base + rem[0] as u32,
                base + rem[1] as u32,
                base + rem[2] as u32,
            );
        }
    }

    fn assert_same_triangulation(label: &str, pts: &[(f64, f64)]) {
        let col = [0.2, 0.4, 0.6, 1.0];
        let mut fast = MeshBuilder2D::new(1000.0, 1000.0);
        let mut naive = MeshBuilder2D::new(1000.0, 1000.0);
        push_polygon_ear_clip(&mut fast, pts, col);
        naive_ear_clip_reference(&mut naive, pts, col);
        assert_eq!(
            fast.verts.len(),
            naive.verts.len(),
            "{label}: vertex count mismatch"
        );
        for (i, (a, b)) in fast.verts.iter().zip(&naive.verts).enumerate() {
            assert_eq!(a.pos, b.pos, "{label}: vertex {i} mismatch");
        }
        assert_eq!(
            fast.indices, naive.indices,
            "{label}: triangle index mismatch"
        );
    }

    #[test]
    fn ear_clip_matches_naive_reference_on_natural_earth_and_concave_polys() {
        let projs = [
            GeoProjection::Robinson,
            GeoProjection::PlateCarree,
            GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
        ];
        for proj in projs {
            for (idx, &poly) in world_coastlines().iter().enumerate() {
                let projected = project_geo_polygon(poly, proj, 0.0, None, true);
                for (r_idx, ring) in projected.fills.iter().enumerate() {
                    let pts: Vec<(f64, f64)> =
                        ring.iter().map(|&[x, y]| (x * 100.0, y * 100.0)).collect();
                    assert_same_triangulation(&format!("{proj:?}_land_{idx}_{r_idx}"), &pts);
                }
            }
            for (idx, &lake) in world_lakes().iter().enumerate() {
                let projected = project_geo_polygon(lake, proj, 0.0, None, true);
                for (r_idx, ring) in projected.fills.iter().enumerate() {
                    let pts: Vec<(f64, f64)> =
                        ring.iter().map(|&[x, y]| (x * 100.0, y * 100.0)).collect();
                    assert_same_triangulation(&format!("{proj:?}_lake_{idx}_{r_idx}"), &pts);
                }
            }
        }

        // Concave star (64 vertices)
        let star: Vec<(f64, f64)> = (0..64)
            .map(|i| {
                let ang = (i as f64 / 64.0) * TAU;
                let r = if i % 2 == 0 { 100.0 } else { 35.0 };
                (200.0 + r * ang.cos(), 200.0 + r * ang.sin())
            })
            .collect();
        assert_same_triangulation("star_64", &star);

        // Comb polygon (120 vertices)
        let mut comb = Vec::with_capacity(120);
        comb.push((0.0, 0.0));
        comb.push((300.0, 0.0));
        for k in (0..58).rev() {
            let x = 5.0 + k as f64 * 5.0;
            let y = if k % 2 == 0 { 120.0 } else { 20.0 };
            comb.push((x, y));
        }
        comb.push((0.0, 80.0));
        assert_same_triangulation("comb", &comb);
    }
}
