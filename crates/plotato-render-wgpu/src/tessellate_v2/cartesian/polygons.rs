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
            // Degenerate/self-touching fallback: clip sharpest positive angle.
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
