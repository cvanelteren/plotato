//! Single-pass merged-rectangle filled contour lowering (`ContourFillMode::MappedSpaceMergedRects`).

use super::contour_filled::{band_overlap_range, build_bands};
use super::contours::ContourMark;
use super::{MarkSink, Scalar};
use crate::ColorNorm;
use plotato_style::Colormap;

/// Sutherland-Hodgman triangle band clip preserving edge traversal order `(0->1, 1->2, 2->0)`
/// so PDF path streams stay byte-identical.
fn clip_tri_band_pdf_order(
    tri: &[([f64; 2], f64); 3],
    lo: f64,
    hi: f64,
    out: &mut [(f64, f64); 8],
) -> usize {
    fn halfplane(
        poly: &[([f64; 2], f64)],
        thresh: f64,
        keep_ge: bool,
        dst: &mut [([f64; 2], f64); 8],
    ) -> usize {
        let n = poly.len();
        if n == 0 {
            return 0;
        }
        let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
        let mut count = 0usize;
        for i in 0..n {
            let (pa, va) = poly[i];
            let (pb, vb) = poly[(i + 1) % n];
            let ina = inside(va);
            let inb = inside(vb);
            let interp = || -> ([f64; 2], f64) {
                let denom = vb - va;
                let t = if denom.abs() < 1e-15 {
                    0.5
                } else {
                    ((thresh - va) / denom).clamp(0.0, 1.0)
                };
                (
                    [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    thresh,
                )
            };
            match (ina, inb) {
                (true, true) => {
                    if count < dst.len() {
                        dst[count] = (pb, vb);
                        count += 1;
                    }
                }
                (true, false) => {
                    if count < dst.len() {
                        dst[count] = interp();
                        count += 1;
                    }
                }
                (false, true) => {
                    if count < dst.len() {
                        dst[count] = interp();
                        count += 1;
                    }
                    if count < dst.len() {
                        dst[count] = (pb, vb);
                        count += 1;
                    }
                }
                (false, false) => {}
            }
        }
        count
    }

    let (v0, v1, v2) = (tri[0].1, tri[1].1, tri[2].1);
    let all_ge = v0 >= lo && v1 >= lo && v2 >= lo;
    let all_le = v0 <= hi && v1 <= hi && v2 <= hi;
    if all_ge && all_le {
        // Two rotations of `(0->1, 1->2, 2->0)` leave `[tri[2], tri[0], tri[1]]`.
        out[0] = (tri[2].0[0], tri[2].0[1]);
        out[1] = (tri[0].0[0], tri[0].0[1]);
        out[2] = (tri[1].0[0], tri[1].0[1]);
        return 3;
    }
    if all_ge {
        let rot = [tri[1], tri[2], tri[0]];
        let mut tmp2 = [([0.0; 2], 0.0); 8];
        let n2 = halfplane(&rot, hi, false, &mut tmp2);
        for (d, &(p, _)) in out[..n2].iter_mut().zip(tmp2[..n2].iter()) {
            *d = (p[0], p[1]);
        }
        return n2;
    }

    let mut tmp1 = [([0.0; 2], 0.0); 8];
    let n1 = halfplane(tri, lo, true, &mut tmp1);
    if n1 == 0 {
        return 0;
    }
    if all_le {
        for i in 0..n1 {
            let p = tmp1[(i + 1) % n1].0;
            out[i] = (p[0], p[1]);
        }
        return n1;
    }
    let mut tmp2 = [([0.0; 2], 0.0); 8];
    let n2 = halfplane(&tmp1[..n1], hi, false, &mut tmp2);
    for (d, &(p, _)) in out[..n2].iter_mut().zip(tmp2[..n2].iter()) {
        *d = (p[0], p[1]);
    }
    n2
}

pub(super) struct MergedRectsParams<'a> {
    pub(super) m: &'a ContourMark<'a>,
    pub(super) is_1d: bool,
    pub(super) cmap: &'a Colormap,
    pub(super) resolved_levels: &'a [f64],
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) zmin: f64,
    pub(super) zmax: f64,
    pub(super) extend_min: bool,
    pub(super) extend_max: bool,
    pub(super) eff_alpha: f32,
    pub(super) color_norm: &'a ColorNorm,
}

pub(super) fn lower_filled_merged_rects<K: MarkSink>(p: &MergedRectsParams<'_>, k: &mut K) {
    let m = p.m;
    let is_1d = p.is_1d;
    let extend_min = p.extend_min;
    let extend_max = p.extend_max;
    let eff_alpha = p.eff_alpha;
    let first = p.resolved_levels[0];
    let last = p.resolved_levels[p.resolved_levels.len() - 1];

    let xs_1d: Vec<f64> = if is_1d {
        m.x.iter()
            .map(|&xv| k.map_x(xv).map_or(f64::NAN, Scalar::to_f64))
            .collect()
    } else {
        Vec::new()
    };
    let ys_1d: Vec<f64> = if is_1d {
        m.y.iter()
            .map(|&yv| k.map_y(yv).map_or(f64::NAN, Scalar::to_f64))
            .collect()
    } else {
        Vec::new()
    };
    let mapped_grid_2d: Vec<Option<([f64; 2], f64)>> = if !is_1d {
        let mut g = Vec::with_capacity(m.nrows * m.ncols);
        for idx in 0..(m.nrows * m.ncols) {
            let v = m.z[idx];
            if !v.is_finite() {
                g.push(None);
                continue;
            }
            g.push(
                k.map(m.x[idx], m.y[idx])
                    .map(|(px, py)| ([px.to_f64(), py.to_f64()], v)),
            );
        }
        g
    } else {
        Vec::new()
    };

    let bands = build_bands(
        p.cmap,
        p.resolved_levels,
        p.lo,
        p.hi,
        p.zmin,
        p.zmax,
        extend_min,
        extend_max,
        p.color_norm,
    );
    let n_bands = bands.len();
    let last_band_idx = n_bands - 1;
    let band_visible: Vec<bool> = bands
        .iter()
        .map(|&(_, _, c)| c.a * eff_alpha > 0.0)
        .collect();

    enum BandOp<S> {
        Rect([S; 4]),
        Poly(u8, [(S, S); 8]),
    }

    let zero = (K::S::from_f64(0.0), K::S::from_f64(0.0));
    let mut band_ops: Vec<Vec<BandOp<K::S>>> = (0..n_bands).map(|_| Vec::new()).collect();
    let mut run_state = vec![(false, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); n_bands];
    let mut active_runs: Vec<usize> = Vec::with_capacity(4);
    let mut poly_buf = [(0.0_f64, 0.0_f64); 8];

    let flush_band = |b: usize,
                      run_state: &mut [(bool, f64, f64, f64, f64)],
                      band_ops: &mut [Vec<BandOp<K::S>>]| {
        let (in_run, x0, x1, y0, y1) = run_state[b];
        if in_run {
            band_ops[b].push(BandOp::Rect([
                K::S::from_f64(x0),
                K::S::from_f64(y0),
                K::S::from_f64((x1 - x0).max(0.0)),
                K::S::from_f64((y1 - y0).max(0.0)),
            ]));
            run_state[b].0 = false;
        }
    };

    for r in 0..(m.nrows - 1) {
        let row0 = r * m.ncols;
        let row1 = (r + 1) * m.ncols;
        let (y0_1d, y1_1d) = if is_1d {
            (ys_1d[r], ys_1d[r + 1])
        } else {
            (0.0, 0.0)
        };
        if is_1d && (!y0_1d.is_finite() || !y1_1d.is_finite()) {
            continue;
        }
        let cy0_1d = y0_1d.min(y1_1d);
        let cy1_1d = y0_1d.max(y1_1d);

        for c in 0..(m.ncols - 1) {
            let cell = if is_1d {
                let (v0, v1, v2, v3) = (
                    m.z[row0 + c],
                    m.z[row0 + c + 1],
                    m.z[row1 + c + 1],
                    m.z[row1 + c],
                );
                let (x0, x1) = (xs_1d[c], xs_1d[c + 1]);
                if v0.is_finite()
                    && v1.is_finite()
                    && v2.is_finite()
                    && v3.is_finite()
                    && x0.is_finite()
                    && x1.is_finite()
                {
                    Some((
                        ([x0, y0_1d], v0),
                        ([x1, y0_1d], v1),
                        ([x1, y1_1d], v2),
                        ([x0, y1_1d], v3),
                    ))
                } else {
                    None
                }
            } else {
                match (
                    mapped_grid_2d[row0 + c],
                    mapped_grid_2d[row0 + c + 1],
                    mapped_grid_2d[row1 + c + 1],
                    mapped_grid_2d[row1 + c],
                ) {
                    (Some(p0), Some(p1), Some(p2), Some(p3)) => Some((p0, p1, p2, p3)),
                    _ => None,
                }
            };

            let Some((p0, p1, p2, p3)) = cell else {
                for b in active_runs.drain(..) {
                    flush_band(b, &mut run_state, &mut band_ops);
                }
                continue;
            };

            let cmin = p0.1.min(p1.1).min(p2.1).min(p3.1);
            let cmax = p0.1.max(p1.1).max(p2.1).max(p3.1);
            let is_inside = |b: usize, b_lo: f64, b_hi: f64| -> bool {
                if extend_min && b == 0 {
                    cmax <= first
                } else if extend_max && b == last_band_idx {
                    cmin >= last
                } else {
                    cmin >= b_lo && cmax <= b_hi
                }
            };
            let is_outside = |b: usize, b_lo: f64, b_hi: f64| -> bool {
                if extend_min && b == 0 {
                    cmin >= first
                } else if extend_max && b == last_band_idx {
                    cmax <= last
                } else {
                    cmax < b_lo || cmin > b_hi
                }
            };

            if !active_runs.is_empty() {
                active_runs.retain(|&b| {
                    let (b_lo, b_hi, _) = bands[b];
                    if is_outside(b, b_lo, b_hi) || !is_inside(b, b_lo, b_hi) {
                        flush_band(b, &mut run_state, &mut band_ops);
                        false
                    } else {
                        true
                    }
                });
            }

            let brange = band_overlap_range(&bands, cmin, cmax);
            for band_idx in brange {
                if !band_visible[band_idx] {
                    continue;
                }
                let (b_lo, b_hi, _) = bands[band_idx];
                if is_outside(band_idx, b_lo, b_hi) {
                    continue;
                }
                if is_inside(band_idx, b_lo, b_hi) {
                    if is_1d {
                        let cx0 = p0.0[0].min(p1.0[0]);
                        let cx1 = p0.0[0].max(p1.0[0]);
                        let st = &mut run_state[band_idx];
                        if !st.0 {
                            *st = (true, cx0, cx1, cy0_1d, cy1_1d);
                            active_runs.push(band_idx);
                        } else {
                            st.1 = st.1.min(cx0);
                            st.2 = st.2.max(cx1);
                            st.3 = st.3.min(cy0_1d);
                            st.4 = st.4.max(cy1_1d);
                        }
                    } else {
                        let mut quad = [zero; 8];
                        quad[0] = (K::S::from_f64(p0.0[0]), K::S::from_f64(p0.0[1]));
                        quad[1] = (K::S::from_f64(p1.0[0]), K::S::from_f64(p1.0[1]));
                        quad[2] = (K::S::from_f64(p2.0[0]), K::S::from_f64(p2.0[1]));
                        quad[3] = (K::S::from_f64(p3.0[0]), K::S::from_f64(p3.0[1]));
                        band_ops[band_idx].push(BandOp::Poly(4, quad));
                    }
                    continue;
                }
                for tri in [[p0, p1, p2], [p0, p2, p3]] {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    if extend_min && band_idx == 0 {
                        if tmin >= first {
                            continue;
                        }
                    } else if extend_max && band_idx == last_band_idx {
                        if tmax <= last {
                            continue;
                        }
                    } else if tmax < b_lo || tmin > b_hi {
                        continue;
                    }
                    let n_pts = clip_tri_band_pdf_order(&tri, b_lo, b_hi, &mut poly_buf);
                    if n_pts >= 3 {
                        let mut pts = [zero; 8];
                        for (d, &(px, py)) in pts[..n_pts].iter_mut().zip(poly_buf[..n_pts].iter())
                        {
                            *d = (K::S::from_f64(px), K::S::from_f64(py));
                        }
                        band_ops[band_idx].push(BandOp::Poly(n_pts as u8, pts));
                    }
                }
            }
        }
        for b in active_runs.drain(..) {
            flush_band(b, &mut run_state, &mut band_ops);
        }
    }

    for (band_idx, &(_, _, col)) in bands.iter().enumerate() {
        if !band_visible[band_idx] {
            continue;
        }
        k.contour_band_begin(col, eff_alpha);
        for op in &band_ops[band_idx] {
            match op {
                BandOp::Rect(r) => k.contour_band_rect(*r),
                BandOp::Poly(n, pts) => k.contour_band_poly(&pts[..*n as usize]),
            }
        }
        k.contour_band_end(col, eff_alpha);
    }
}
