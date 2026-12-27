use super::ContourLevel;
use super::contours::{pts_close, stitch_segments};
use super::delaunay::orient2d;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TriEdgeKey(u32, u32);

impl TriEdgeKey {
    #[inline]
    fn new(a: u32, b: u32) -> Self {
        if a <= b { Self(a, b) } else { Self(b, a) }
    }
}

/// Extract contour polylines on an unstructured triangle mesh for each scalar level.
pub fn compute_tricontours(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: &[[u32; 3]],
    levels: &[f64],
) -> Vec<ContourLevel> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 || triangles.is_empty() || levels.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(levels.len());
    for &level in levels {
        if !level.is_finite() {
            continue;
        }
        let mut segments: Vec<(TriEdgeKey, TriEdgeKey, [f64; 2], [f64; 2])> = Vec::new();

        for &[i0, i1, i2] in triangles {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let p0 = [x[u0], y[u0]];
            let p1 = [x[u1], y[u1]];
            let p2 = [x[u2], y[u2]];
            let v0 = z[u0];
            let v1 = z[u1];
            let v2 = z[u2];
            if !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
                || !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
            {
                continue;
            }

            let mask =
                ((v0 >= level) as u8) | (((v1 >= level) as u8) << 1) | (((v2 >= level) as u8) << 2);
            if mask == 0 || mask == 7 {
                continue;
            }

            let edge_info = |edge_id: u8| -> (TriEdgeKey, [f64; 2]) {
                let (ia, ib, pa, pb, va, vb) = match edge_id {
                    0 => (i0, i1, p0, p1, v0, v1),
                    1 => (i1, i2, p1, p2, v1, v2),
                    _ => (i2, i0, p2, p0, v2, v0),
                };
                // Interpolate in canonical vertex-index order so adjacent triangles match bitwise.
                let (qa, qb, va_c, vb_c) = if ia <= ib {
                    (pa, pb, va, vb)
                } else {
                    (pb, pa, vb, va)
                };
                let denom = vb_c - va_c;
                let t = if denom.abs() < 1e-15 {
                    0.5
                } else {
                    ((level - va_c) / denom).clamp(0.0, 1.0)
                };
                (
                    TriEdgeKey::new(ia, ib),
                    [qa[0] + t * (qb[0] - qa[0]), qa[1] + t * (qb[1] - qa[1])],
                )
            };

            let (ea, eb) = match mask {
                1 | 6 => (2, 0),
                2 | 5 => (0, 1),
                3 | 4 => (1, 2),
                _ => continue,
            };
            let (ka, pa) = edge_info(ea);
            let (kb, pb) = edge_info(eb);
            if !pts_close(pa, pb, 1e-24) {
                segments.push((ka, kb, pa, pb));
            }
        }

        let polylines = stitch_segments(&segments);
        out.push(ContourLevel { level, polylines });
    }

    out
}

/// Clip a convex scalar polygon `poly` against half-space `z >= iso` (when `keep_above` is true)
/// or `z <= iso` (when `keep_above` is false) using Sutherland–Hodgman clipping.
fn clip_scalar_poly(poly: &[([f64; 2], f64)], iso: f64, keep_above: bool) -> Vec<([f64; 2], f64)> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let inside = |v: f64| if keep_above { v >= iso } else { v <= iso };
    let interp = |a: [f64; 2], za: f64, b: [f64; 2], zb: f64| -> ([f64; 2], f64) {
        let denom = zb - za;
        let t = if denom.abs() < 1e-15 {
            0.5
        } else {
            ((iso - za) / denom).clamp(0.0, 1.0)
        };
        ([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], iso)
    };

    let mut out: Vec<([f64; 2], f64)> = Vec::with_capacity(poly.len() + 2);
    let Some(&first_prev) = poly.last() else {
        return out;
    };
    let mut prev = first_prev;
    let mut prev_in = inside(prev.1);

    for &curr in poly {
        let curr_in = inside(curr.1);
        match (prev_in, curr_in) {
            (true, true) => {
                out.push(curr);
            }
            (true, false) => {
                out.push(interp(prev.0, prev.1, curr.0, curr.1));
            }
            (false, true) => {
                out.push(interp(prev.0, prev.1, curr.0, curr.1));
                out.push(curr);
            }
            (false, false) => {}
        }
        prev = curr;
        prev_in = curr_in;
    }

    out.dedup_by(|a, b| pts_close(a.0, b.0, 1e-24));
    if out.len() >= 2
        && out
            .last()
            .is_some_and(|last| pts_close(out[0].0, last.0, 1e-24))
    {
        out.pop();
    }
    out
}

/// Compute filled contour bands on an unstructured triangle mesh using exact Sutherland–Hodgman
/// scalar clipping against `[levels[k], levels[k + 1]]`, returning `(band_index, triangles)`.
pub fn compute_tricontour_filled_bands(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: &[[u32; 3]],
    levels: &[f64],
) -> Vec<(usize, Vec<[[f64; 2]; 3]>)> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 || triangles.is_empty() || levels.len() < 2 {
        return Vec::new();
    }

    let n_bands = levels.len() - 1;
    let mut result = Vec::new();

    for k in 0..n_bands {
        let l0 = levels[k];
        let l1 = levels[k + 1];
        if !l0.is_finite() || !l1.is_finite() {
            continue;
        }
        let (lo, hi) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
        if (hi - lo).abs() < 1e-15 {
            continue;
        }

        let mut band_tris: Vec<[[f64; 2]; 3]> = Vec::new();
        for &[i0, i1, i2] in triangles {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let p0 = [x[u0], y[u0]];
            let p1 = [x[u1], y[u1]];
            let p2 = [x[u2], y[u2]];
            let v0 = z[u0];
            let v1 = z[u1];
            let v2 = z[u2];
            if !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
                || !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
            {
                continue;
            }

            let zmin = v0.min(v1).min(v2);
            let zmax = v0.max(v1).max(v2);
            let include_flat_hi = (k + 1 == n_bands && l0 <= l1) || (k == 0 && l0 > l1);
            if zmax < lo
                || (zmax == lo && zmin < lo)
                || zmin > hi
                || (zmin == hi && !(include_flat_hi && zmax == hi))
            {
                continue;
            }

            let tri_poly = [(p0, v0), (p1, v1), (p2, v2)];
            let clipped_lo = if zmin >= lo {
                tri_poly.to_vec()
            } else {
                clip_scalar_poly(&tri_poly, lo, true)
            };
            if clipped_lo.len() < 3 {
                continue;
            }

            let clipped = if zmax <= hi {
                clipped_lo
            } else {
                clip_scalar_poly(&clipped_lo, hi, false)
            };
            if clipped.len() < 3 {
                continue;
            }

            let anchor = clipped[0].0;
            for i in 1..(clipped.len() - 1) {
                let a = anchor;
                let b = clipped[i].0;
                let c = clipped[i + 1].0;
                if orient2d(a, b, c).abs() > 1e-24 {
                    band_tris.push([a, b, c]);
                }
            }
        }

        if !band_tris.is_empty() {
            result.push((k, band_tris));
        }
    }

    result
}
