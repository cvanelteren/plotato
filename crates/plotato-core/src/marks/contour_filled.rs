//! Filled contour lowering across all four backend dialects (`DataSpaceBands`,
//! `MappedSpaceBands`, `MappedSpaceMergedRects`, and `MappedSpacePerCell`).

use super::contours::{ContourMark, contour_stride_indices};
use super::{ContourFillMode, MarkSink, Scalar, ShapeStyle};
use crate::render_math::clip_tri_to_band_stack;
use crate::{ColorNorm, ColorbarExtend};
use plotato_style::{Color, Colormap, HatchPattern};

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

    let mut tmp1 = [([0.0; 2], 0.0); 8];
    let n1 = halfplane(tri, lo, true, &mut tmp1);
    if n1 == 0 {
        return 0;
    }
    let mut tmp2 = [([0.0; 2], 0.0); 8];
    let n2 = halfplane(&tmp1[..n1], hi, false, &mut tmp2);
    for (d, &(p, _)) in out[..n2].iter_mut().zip(tmp2[..n2].iter()) {
        *d = (p[0], p[1]);
    }
    n2
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contour_filled<K: MarkSink>(
    m: &ContourMark<'_>,
    is_1d: bool,
    cmap: &Colormap,
    resolved_levels: &[f64],
    lo: f64,
    hi: f64,
    zmin: f64,
    zmax: f64,
    color_norm: &ColorNorm,
    k: &mut K,
) {
    let n_inner = resolved_levels.len().saturating_sub(1);
    if n_inner == 0 {
        return;
    }
    let extend_min = matches!(m.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let extend_max = matches!(m.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let eff_alpha = if K::PROFILE.contour_skip_zero_alpha {
        m.alpha.clamp(0.0, 1.0)
    } else {
        m.alpha
    };

    match K::PROFILE.contour_fill_mode {
        ContourFillMode::DataSpaceBands | ContourFillMode::MappedSpaceBands => lower_filled_bands(
            m,
            is_1d,
            cmap,
            resolved_levels,
            lo,
            hi,
            zmin,
            zmax,
            extend_min,
            extend_max,
            eff_alpha,
            color_norm,
            k,
        ),
        ContourFillMode::MappedSpaceMergedRects => lower_filled_merged_rects(
            m,
            is_1d,
            cmap,
            resolved_levels,
            lo,
            hi,
            zmin,
            zmax,
            extend_min,
            extend_max,
            eff_alpha,
            color_norm,
            k,
        ),
        ContourFillMode::MappedSpacePerCell => lower_filled_per_cell(
            m,
            is_1d,
            cmap,
            resolved_levels,
            lo,
            hi,
            zmin,
            zmax,
            extend_min,
            extend_max,
            eff_alpha,
            color_norm,
            k,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_bands(
    cmap: &Colormap,
    resolved_levels: &[f64],
    lo: f64,
    hi: f64,
    zmin: f64,
    zmax: f64,
    extend_min: bool,
    extend_max: bool,
    color_norm: &ColorNorm,
) -> Vec<(f64, f64, Color)> {
    let n_inner = resolved_levels.len() - 1;
    let first = resolved_levels[0];
    let last = resolved_levels[n_inner];
    let mut bands = Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
    if extend_min {
        bands.push((zmin.min(first) - 1e6, first, cmap.sample(0.0)));
    }
    for b in 0..n_inner {
        let blo = resolved_levels[b];
        let bhi = resolved_levels[b + 1];
        let mid = 0.5 * (blo + bhi);
        bands.push((blo, bhi, cmap.sample(color_norm.normalize(mid, lo, hi))));
    }
    if extend_max {
        bands.push((last, zmax.max(last) + 1e6, cmap.sample(1.0)));
    }
    bands
}

#[allow(clippy::too_many_arguments)]
fn lower_filled_bands<K: MarkSink>(
    m: &ContourMark<'_>,
    is_1d: bool,
    cmap: &Colormap,
    resolved_levels: &[f64],
    lo: f64,
    hi: f64,
    zmin: f64,
    zmax: f64,
    extend_min: bool,
    extend_max: bool,
    eff_alpha: f32,
    color_norm: &ColorNorm,
    k: &mut K,
) {
    let mapped_space = K::PROFILE.contour_fill_mode == ContourFillMode::MappedSpaceBands;
    let first = resolved_levels[0];
    let last = resolved_levels[resolved_levels.len() - 1];
    let bands = build_bands(
        cmap,
        resolved_levels,
        lo,
        hi,
        zmin,
        zmax,
        extend_min,
        extend_max,
        color_norm,
    );
    let last_band_idx = bands.len() - 1;

    let xs_1d: Vec<f64> = if mapped_space && is_1d {
        m.x.iter()
            .map(|&xv| k.map_x(xv).map_or(f64::NAN, Scalar::to_f64))
            .collect()
    } else {
        Vec::new()
    };
    let ys_1d: Vec<f64> = if mapped_space && is_1d {
        m.y.iter()
            .map(|&yv| k.map_y(yv).map_or(f64::NAN, Scalar::to_f64))
            .collect()
    } else {
        Vec::new()
    };

    let get_pt = |r: usize, c: usize| -> ([f64; 2], f64) {
        let idx = r * m.ncols + c;
        let v = m.z[idx];
        if mapped_space {
            if is_1d {
                ([xs_1d[c], ys_1d[r]], v)
            } else {
                let px = k.map_x(m.x[idx]).map_or(f64::NAN, Scalar::to_f64);
                let py = k.map_y(m.y[idx]).map_or(f64::NAN, Scalar::to_f64);
                ([px, py], v)
            }
        } else if is_1d {
            ([m.x[c], m.y[r]], v)
        } else {
            ([m.x[idx], m.y[idx]], v)
        }
    };

    type BandPoly<S> = (u8, [(S, S); 8]);
    let zero = (K::S::from_f64(0.0), K::S::from_f64(0.0));
    let mut band_polys: Vec<Vec<BandPoly<K::S>>> = vec![Vec::new(); bands.len()];
    let mut poly_buf = [(0.0_f64, 0.0_f64); 8];

    for r in 0..(m.nrows - 1) {
        for c in 0..(m.ncols - 1) {
            let (p0, v0) = get_pt(r, c);
            let (p1, v1) = get_pt(r, c + 1);
            let (p2, v2) = get_pt(r + 1, c + 1);
            let (p3, v3) = get_pt(r + 1, c);
            if !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
                || !v3.is_finite()
                || !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
                || !p3[0].is_finite()
                || !p3[1].is_finite()
            {
                continue;
            }
            let tris = [
                [(p0, v0), (p1, v1), (p2, v2)],
                [(p0, v0), (p2, v2), (p3, v3)],
            ];
            for tri in &tris {
                let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                    if extend_min && b == 0 {
                        if tmin >= first {
                            continue;
                        }
                    } else if extend_max && b == last_band_idx {
                        if tmax <= last {
                            continue;
                        }
                    } else if tmax < blo || tmin > bhi {
                        continue;
                    }
                    let n_poly = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_buf);
                    if n_poly < 3 {
                        continue;
                    }
                    let mut mapped = [zero; 8];
                    let mut all_ok = true;
                    if mapped_space {
                        for (dst, &(px, py)) in
                            mapped[..n_poly].iter_mut().zip(poly_buf[..n_poly].iter())
                        {
                            *dst = (K::S::from_f64(px), K::S::from_f64(py));
                        }
                    } else {
                        for (dst, &(px, py)) in
                            mapped[..n_poly].iter_mut().zip(poly_buf[..n_poly].iter())
                        {
                            if let Some(mp) = k.map(px, py) {
                                *dst = mp;
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if all_ok {
                        band_polys[b].push((n_poly as u8, mapped));
                    }
                }
            }
        }
    }

    for ((_, _, col), polys) in bands.into_iter().zip(band_polys) {
        if polys.is_empty() || (col.a * eff_alpha).clamp(0.0, 1.0) <= 0.0 {
            continue;
        }
        k.contour_band_begin(col, eff_alpha);
        for (n_poly, pts) in &polys {
            k.contour_band_poly(&pts[..*n_poly as usize]);
        }
        k.contour_band_end(col, eff_alpha);
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_filled_merged_rects<K: MarkSink>(
    m: &ContourMark<'_>,
    is_1d: bool,
    cmap: &Colormap,
    resolved_levels: &[f64],
    lo: f64,
    hi: f64,
    zmin: f64,
    zmax: f64,
    extend_min: bool,
    extend_max: bool,
    eff_alpha: f32,
    color_norm: &ColorNorm,
    k: &mut K,
) {
    let first = resolved_levels[0];
    let last = resolved_levels[resolved_levels.len() - 1];
    let mut mapped_grid: Vec<Option<([f64; 2], f64)>> = Vec::with_capacity(m.nrows * m.ncols);
    for r in 0..m.nrows {
        for c in 0..m.ncols {
            let idx = r * m.ncols + c;
            let v = m.z[idx];
            if !v.is_finite() {
                mapped_grid.push(None);
                continue;
            }
            let (dx, dy) = if is_1d {
                (m.x[c], m.y[r])
            } else {
                (m.x[idx], m.y[idx])
            };
            mapped_grid.push(
                k.map(dx, dy)
                    .map(|(px, py)| ([px.to_f64(), py.to_f64()], v)),
            );
        }
    }

    let bands = build_bands(
        cmap,
        resolved_levels,
        lo,
        hi,
        zmin,
        zmax,
        extend_min,
        extend_max,
        color_norm,
    );
    let last_band_idx = bands.len() - 1;
    let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
    let mut out_buf = [(K::S::from_f64(0.0), K::S::from_f64(0.0)); 8];

    for (band_idx, &(b_lo, b_hi, col)) in bands.iter().enumerate() {
        if col.a * eff_alpha <= 0.0 {
            continue;
        }
        k.contour_band_begin(col, eff_alpha);
        for r in 0..(m.nrows - 1) {
            let row0 = r * m.ncols;
            let row1 = (r + 1) * m.ncols;
            let (mut rx0, mut rx1, mut ry0, mut ry1) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let mut in_run = false;

            let flush_run = |k: &mut K, in_run: &mut bool, x0: f64, x1: f64, y0: f64, y1: f64| {
                if *in_run {
                    k.contour_band_rect([
                        K::S::from_f64(x0),
                        K::S::from_f64(y0),
                        K::S::from_f64((x1 - x0).max(0.0)),
                        K::S::from_f64((y1 - y0).max(0.0)),
                    ]);
                    *in_run = false;
                }
            };

            for c in 0..(m.ncols - 1) {
                let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                    mapped_grid[row0 + c],
                    mapped_grid[row0 + c + 1],
                    mapped_grid[row1 + c + 1],
                    mapped_grid[row1 + c],
                ) else {
                    flush_run(k, &mut in_run, rx0, rx1, ry0, ry1);
                    continue;
                };
                let cmin = p0.1.min(p1.1).min(p2.1).min(p3.1);
                let cmax = p0.1.max(p1.1).max(p2.1).max(p3.1);
                let outside = if extend_min && band_idx == 0 {
                    cmin >= first
                } else if extend_max && band_idx == last_band_idx {
                    cmax <= last
                } else {
                    cmax < b_lo || cmin > b_hi
                };
                if outside {
                    flush_run(k, &mut in_run, rx0, rx1, ry0, ry1);
                    continue;
                }
                let inside = if extend_min && band_idx == 0 {
                    cmax <= first
                } else if extend_max && band_idx == last_band_idx {
                    cmin >= last
                } else {
                    cmin >= b_lo && cmax <= b_hi
                };
                if inside {
                    if is_1d {
                        let cx0 = p0.0[0].min(p1.0[0]);
                        let cx1 = p0.0[0].max(p1.0[0]);
                        let cy0 = p0.0[1].min(p3.0[1]);
                        let cy1 = p0.0[1].max(p3.0[1]);
                        if !in_run {
                            (rx0, rx1, ry0, ry1, in_run) = (cx0, cx1, cy0, cy1, true);
                        } else {
                            rx0 = rx0.min(cx0);
                            rx1 = rx1.max(cx1);
                            ry0 = ry0.min(cy0);
                            ry1 = ry1.max(cy1);
                        }
                    } else {
                        let quad = [
                            (K::S::from_f64(p0.0[0]), K::S::from_f64(p0.0[1])),
                            (K::S::from_f64(p1.0[0]), K::S::from_f64(p1.0[1])),
                            (K::S::from_f64(p2.0[0]), K::S::from_f64(p2.0[1])),
                            (K::S::from_f64(p3.0[0]), K::S::from_f64(p3.0[1])),
                        ];
                        k.contour_band_poly(&quad);
                    }
                    continue;
                }
                flush_run(k, &mut in_run, rx0, rx1, ry0, ry1);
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
                        for (d, &(px, py)) in
                            out_buf[..n_pts].iter_mut().zip(poly_buf[..n_pts].iter())
                        {
                            *d = (K::S::from_f64(px), K::S::from_f64(py));
                        }
                        k.contour_band_poly(&out_buf[..n_pts]);
                    }
                }
            }
            flush_run(k, &mut in_run, rx0, rx1, ry0, ry1);
        }
        k.contour_band_end(col, eff_alpha);
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_filled_per_cell<K: MarkSink>(
    m: &ContourMark<'_>,
    is_1d: bool,
    cmap: &Colormap,
    resolved_levels: &[f64],
    lo: f64,
    hi: f64,
    zmin: f64,
    zmax: f64,
    extend_min: bool,
    extend_max: bool,
    eff_alpha: f32,
    color_norm: &ColorNorm,
    k: &mut K,
) {
    let n_inner = resolved_levels.len() - 1;
    let first = resolved_levels[0];
    let last = resolved_levels[n_inner];
    let (row_idx, col_idx) = contour_stride_indices(m.nrows, m.ncols, k.contour_max_grid_dim());
    let span_pad = (zmax - zmin).abs().max((last - first).abs()).max(1.0) * 1e3 + 1e6;
    let lo_sentinel = zmin.min(first) - span_pad;
    let hi_sentinel = zmax.max(last) + span_pad;
    let under_col = cmap.sample(0.0);
    let over_col = cmap.sample(1.0);
    let has_under = extend_min && zmin < first && (under_col.a * eff_alpha) > 0.0;
    let has_over = extend_max && zmax > last && (over_col.a * eff_alpha) > 0.0;

    let band_colors: Vec<Color> = (0..n_inner)
        .map(|b| {
            let mid = 0.5 * (resolved_levels[b] + resolved_levels[b + 1]);
            cmap.sample(color_norm.normalize(mid, lo, hi))
        })
        .collect();

    let sr = row_idx.len();
    let sc = col_idx.len();
    let mut mapped_grid: Vec<Option<([f64; 2], f64)>> = Vec::with_capacity(sr * sc);
    for &r in &row_idx {
        for &c in &col_idx {
            let idx = r * m.ncols + c;
            let v = m.z[idx];
            let (xv, yv) = if is_1d {
                (m.x[c], m.y[r])
            } else {
                (m.x[idx], m.y[idx])
            };
            if v.is_finite()
                && let Some((mx, my)) = k.map(xv, yv)
            {
                mapped_grid.push(Some(([mx.to_f64(), my.to_f64()], v)));
            } else {
                mapped_grid.push(None);
            }
        }
    }

    let pb = k.plot_box_pt();
    let (pb_x, pb_y, pb_r, pb_b) = (pb[0], pb[1], pb[0] + pb[2], pb[1] + pb[3]);
    let mut poly_pts = [(0.0_f64, 0.0_f64); 8];
    let mut out_pts = [(K::S::from_f64(0.0), K::S::from_f64(0.0)); 8];
    let emit = |k: &mut K, poly_pts: &[(f64, f64)], out_pts: &mut [(K::S, K::S); 8], col: Color| {
        for (d, &(px, py)) in out_pts[..poly_pts.len()].iter_mut().zip(poly_pts.iter()) {
            *d = (K::S::from_f64(px), K::S::from_f64(py));
        }
        k.convex_polygon(
            &out_pts[..poly_pts.len()],
            ShapeStyle::new(col, None, eff_alpha, HatchPattern::None),
        );
    };

    for r in 0..(sr - 1) {
        for c in 0..(sc - 1) {
            let (Some((p0, v0)), Some((p1, v1)), Some((p2, v2)), Some((p3, v3))) = (
                mapped_grid[r * sc + c],
                mapped_grid[r * sc + (c + 1)],
                mapped_grid[(r + 1) * sc + (c + 1)],
                mapped_grid[(r + 1) * sc + c],
            ) else {
                continue;
            };
            let cmin_x = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
            let cmax_x = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
            let cmin_y = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
            let cmax_y = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
            if cmax_x < pb_x || cmin_x > pb_r || cmax_y < pb_y || cmin_y > pb_b {
                continue;
            }
            let tris = [
                [(p0, v0), (p1, v1), (p2, v2)],
                [(p0, v0), (p2, v2), (p3, v3)],
            ];
            for tri in &tris {
                let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                if has_under && tmin < first {
                    let count = clip_tri_to_band_stack(tri, lo_sentinel, first, &mut poly_pts);
                    if count >= 3 {
                        emit(k, &poly_pts[..count], &mut out_pts, under_col);
                    }
                }
                for (b, &col) in band_colors.iter().enumerate() {
                    if (col.a * eff_alpha).clamp(0.0, 1.0) <= 0.0 {
                        continue;
                    }
                    let blo = resolved_levels[b];
                    let bhi = resolved_levels[b + 1];
                    if tmax < blo || tmin > bhi {
                        continue;
                    }
                    let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_pts);
                    if count >= 3 {
                        emit(k, &poly_pts[..count], &mut out_pts, col);
                    }
                }
                if has_over && tmax > last {
                    let count = clip_tri_to_band_stack(tri, last, hi_sentinel, &mut poly_pts);
                    if count >= 3 {
                        emit(k, &poly_pts[..count], &mut out_pts, over_col);
                    }
                }
            }
        }
    }
}
