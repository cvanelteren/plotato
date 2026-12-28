//! Filled contour lowering across all four backend dialects (`DataSpaceBands`,
//! `MappedSpaceBands`, `MappedSpaceMergedRects`, and `MappedSpacePerCell`).

use super::contour_merged::{MergedRectsParams, lower_filled_merged_rects};
use super::contours::{ContourMark, contour_stride_indices};
use super::{ContourFillMode, MarkSink, Scalar, ShapeStyle};
use crate::render_math::clip_tri_to_band_stack;
use crate::{ColorNorm, ColorbarExtend};
use plotato_style::{Color, Colormap, HatchPattern};

/// Narrow range of sorted bands `[blo, bhi]` whose upper bound `>= tmin` and lower bound `<= tmax`.
#[inline]
pub(super) fn band_overlap_range(
    bands: &[(f64, f64, Color)],
    tmin: f64,
    tmax: f64,
) -> std::ops::Range<usize> {
    let start = bands.partition_point(|&(_, bhi, _)| bhi < tmin);
    let mut end = start;
    while end < bands.len() && bands[end].0 <= tmax {
        end += 1;
    }
    start..end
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
            &MergedRectsParams {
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
            },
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
pub(super) fn build_bands(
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
    let data_mapped_x: Vec<Option<K::S>> = if !mapped_space && is_1d {
        m.x.iter().map(|&xv| k.map_x(xv)).collect()
    } else {
        Vec::new()
    };
    let data_mapped_y: Vec<Option<K::S>> = if !mapped_space && is_1d {
        m.y.iter().map(|&yv| k.map_y(yv)).collect()
    } else {
        Vec::new()
    };
    let grid_2d: Vec<Option<([f64; 2], f64)>> = if !is_1d {
        let mut g = Vec::with_capacity(m.nrows * m.ncols);
        for idx in 0..(m.nrows * m.ncols) {
            let v = m.z[idx];
            if !v.is_finite() {
                g.push(None);
                continue;
            }
            let p = if mapped_space {
                let px = k.map_x(m.x[idx]).map_or(f64::NAN, Scalar::to_f64);
                let py = k.map_y(m.y[idx]).map_or(f64::NAN, Scalar::to_f64);
                [px, py]
            } else {
                [m.x[idx], m.y[idx]]
            };
            if p[0].is_finite() && p[1].is_finite() {
                g.push(Some((p, v)));
            } else {
                g.push(None);
            }
        }
        g
    } else {
        Vec::new()
    };

    type BandPoly<S> = (u8, [(S, S); 8]);
    let zero = (K::S::from_f64(0.0), K::S::from_f64(0.0));
    let est_per_band = (((m.nrows - 1) * (m.ncols - 1) * 2) / bands.len().max(1)).max(16);
    let mut band_polys: Vec<Vec<BandPoly<K::S>>> = (0..bands.len())
        .map(|_| Vec::with_capacity(est_per_band))
        .collect();
    let mut poly_buf = [(0.0_f64, 0.0_f64); 8];

    for r in 0..(m.nrows - 1) {
        let row0 = r * m.ncols;
        let row1 = (r + 1) * m.ncols;
        let (y0_1d, y1_1d) = if is_1d {
            if mapped_space {
                (ys_1d[r], ys_1d[r + 1])
            } else {
                (m.y[r], m.y[r + 1])
            }
        } else {
            (0.0, 0.0)
        };
        if is_1d && (!y0_1d.is_finite() || !y1_1d.is_finite()) {
            continue;
        }
        for c in 0..(m.ncols - 1) {
            let (p0, v0, p1, v1, p2, v2, p3, v3) = if is_1d {
                let v0 = m.z[row0 + c];
                let v1 = m.z[row0 + c + 1];
                let v2 = m.z[row1 + c + 1];
                let v3 = m.z[row1 + c];
                if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() || !v3.is_finite() {
                    continue;
                }
                let (x0, x1) = if mapped_space {
                    (xs_1d[c], xs_1d[c + 1])
                } else {
                    (m.x[c], m.x[c + 1])
                };
                if !x0.is_finite() || !x1.is_finite() {
                    continue;
                }
                (
                    [x0, y0_1d],
                    v0,
                    [x1, y0_1d],
                    v1,
                    [x1, y1_1d],
                    v2,
                    [x0, y1_1d],
                    v3,
                )
            } else {
                let (Some((p0, v0)), Some((p1, v1)), Some((p2, v2)), Some((p3, v3))) = (
                    grid_2d[row0 + c],
                    grid_2d[row0 + c + 1],
                    grid_2d[row1 + c + 1],
                    grid_2d[row1 + c],
                ) else {
                    continue;
                };
                (p0, v0, p1, v1, p2, v2, p3, v3)
            };

            let tris = [
                [(p0, v0), (p1, v1), (p2, v2)],
                [(p0, v0), (p2, v2), (p3, v3)],
            ];
            let tri_1d_mapped = if !mapped_space && is_1d {
                match (
                    data_mapped_x[c],
                    data_mapped_x[c + 1],
                    data_mapped_y[r],
                    data_mapped_y[r + 1],
                ) {
                    (Some(mx0), Some(mx1), Some(my0), Some(my1)) => Some([
                        [(mx0, my0), (mx1, my0), (mx1, my1)],
                        [(mx0, my0), (mx1, my1), (mx0, my1)],
                    ]),
                    _ => None,
                }
            } else {
                None
            };
            for (ti, tri) in tris.iter().enumerate() {
                let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                let brange = band_overlap_range(&bands, tmin, tmax);
                for b in brange {
                    let (blo, bhi, _) = bands[b];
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
                    // Fast path: unclipped triangle strictly inside [blo, bhi].
                    if tmin >= blo && tmax <= bhi {
                        let mut mapped = [zero; 8];
                        if mapped_space {
                            mapped[0] = (K::S::from_f64(tri[0].0[0]), K::S::from_f64(tri[0].0[1]));
                            mapped[1] = (K::S::from_f64(tri[1].0[0]), K::S::from_f64(tri[1].0[1]));
                            mapped[2] = (K::S::from_f64(tri[2].0[0]), K::S::from_f64(tri[2].0[1]));
                            band_polys[b].push((3, mapped));
                            continue;
                        }
                        if let Some(ref pre) = tri_1d_mapped {
                            mapped[0] = pre[ti][0];
                            mapped[1] = pre[ti][1];
                            mapped[2] = pre[ti][2];
                            band_polys[b].push((3, mapped));
                            continue;
                        }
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
                let b_start = resolved_levels[1..].partition_point(|&bhi| bhi < tmin);
                for (b, &col) in band_colors.iter().enumerate().skip(b_start) {
                    let blo = resolved_levels[b];
                    if blo > tmax {
                        break;
                    }
                    if (col.a * eff_alpha).clamp(0.0, 1.0) <= 0.0 {
                        continue;
                    }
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
