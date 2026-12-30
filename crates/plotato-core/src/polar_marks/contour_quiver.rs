//! Shared polar Contour (filled & line) and Quiver lowering.

use crate::render_math::clip_tri_to_band_stack;
use crate::{
    ColorbarExtend, CoreError, FigureSpec, ScaleKind, SeriesSpec, compute_contours, compute_ticks,
};
use plotato_style::LineStyle;

use super::frame::PolarFrame;
use super::{PolarQuiverArrow, PolarSink};

/// Compute `(min, max)` over finite entries in `vals`, defaulting to `(0.0, 1.0)`.
pub(crate) fn finite_minmax(vals: &[f64]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo <= hi { (lo, hi) } else { (0.0, 1.0) }
}

/// Resolve `(vmin, vmax)` matching the SVG/CPU/WGPU fallback rule.
pub fn polar_resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let (dmin, dmax) = finite_minmax(values);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(dmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(dmax);
    if lo >= hi { (lo, lo + 1.0) } else { (lo, hi) }
}

/// Subdivide a polar edge `(a -> b)` in `(theta, r)` coordinates so curved arcs stay smooth.
pub fn append_polar_subdivided_edge(
    pts_out: &mut Vec<(f64, f64)>,
    a: (f64, f64),
    b: (f64, f64),
    frame: &PolarFrame,
) -> bool {
    let steps = (((b.0 - a.0).abs() / 0.15).ceil() as usize).clamp(1, 16);
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let Some(mp) = frame.map_point(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)) else {
            return false;
        };
        pts_out.push(mp);
    }
    true
}

/// PDF-compatible triangle-to-band clipper preserving PDF's exact vertex winding & 1e-15 tolerance.
fn clip_tri_to_band_pdf_stack(
    tri: &[([f64; 2], f64); 3],
    lo: f64,
    hi: f64,
    out: &mut [(f64, f64); 8],
) -> usize {
    fn clip_hp(
        poly: &[([f64; 2], f64)],
        thresh: f64,
        keep_ge: bool,
        dst: &mut [([f64; 2], f64); 8],
    ) -> usize {
        let mut count = 0usize;
        let n = poly.len();
        for i in 0..n {
            let ((pa, va), (pb, vb)) = (poly[i], poly[(i + 1) % n]);
            let (ina, inb) = if keep_ge {
                (va >= thresh, vb >= thresh)
            } else {
                (va <= thresh, vb <= thresh)
            };
            let interp = || {
                let d = vb - va;
                let t = if d.abs() < 1e-15 {
                    0.5
                } else {
                    ((thresh - va) / d).clamp(0.0, 1.0)
                };
                (
                    [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    thresh,
                )
            };
            if ina != inb && count < dst.len() {
                dst[count] = interp();
                count += 1;
            }
            if inb && count < dst.len() {
                dst[count] = (pb, vb);
                count += 1;
            }
        }
        count
    }
    let (mut t1, mut t2) = ([([0.0; 2], 0.0); 8], [([0.0; 2], 0.0); 8]);
    let n1 = clip_hp(tri, lo, true, &mut t1);
    if n1 < 3 {
        return 0;
    }
    let n2 = clip_hp(&t1[..n1], hi, false, &mut t2);
    if n2 < 3 {
        return 0;
    }
    for (dst, &(p, _)) in out[..n2].iter_mut().zip(t2[..n2].iter()) {
        *dst = (p[0], p[1]);
    }
    n2
}

fn resolve_contour_levels(levels: &[f64], filled: bool, zmin: f64, zmax: f64) -> Vec<f64> {
    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    crate::norm::dedup_sorted_edges_in_place(&mut resolved);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved = nice;
        } else {
            let span = if (zmax - zmin).abs() <= f64::MIN_POSITIVE {
                1.0
            } else {
                zmax - zmin
            };
            resolved = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
        }
    }
    resolved
}

/// Lower `SeriesSpec::Contour` (both filled bands and contour lines) in polar coordinates.
pub fn lower_polar_contour<S: PolarSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::Contour {
        x: theta,
        y: r,
        z,
        nrows,
        ncols,
        levels,
        filled,
        extend,
        colormap,
        vmin,
        vmax,
        linewidth,
        linewidths,
        linestyles,
        alpha,
        ..
    } = series
    else {
        return Ok(());
    };

    if *nrows < 2 || *ncols < 2 || nrows.checked_mul(*ncols) != Some(z.len()) {
        return Ok(());
    }
    let is_1d = theta.len() == *ncols && r.len() == *nrows;
    let is_2d = theta.len() == z.len() && r.len() == z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if S::PROFILE.contour_use_span_pad && eff_alpha <= 0.0 {
        return Ok(());
    }

    let cmap = sink.resolve_colormap(spec, colormap)?;
    let (zmin, zmax) = if S::PROFILE.contour_clip_pdf_order {
        finite_minmax(z)
    } else {
        polar_resolve_vmin_vmax(z, None, None)
    };
    let resolved = resolve_contour_levels(levels, *filled, zmin, zmax);
    if resolved.is_empty() {
        return Ok(());
    }
    let lo = vmin
        .filter(|v| v.is_finite())
        .unwrap_or_else(|| resolved.first().copied().unwrap_or(zmin));
    let hi = vmax
        .filter(|v| v.is_finite())
        .unwrap_or_else(|| resolved.last().copied().unwrap_or(zmax));
    let frame = *sink.frame();

    if *filled {
        let n_inner = resolved.len().saturating_sub(1);
        if n_inner == 0 {
            return Ok(());
        }
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let (first, last) = (resolved[0], resolved[n_inner]);
        let pad = if S::PROFILE.contour_use_span_pad {
            (zmax - zmin).abs().max((last - first).abs()).max(1.0) * 1e3 + 1e6
        } else {
            1e6
        };
        let mut bands =
            Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
        if extend_min {
            bands.push((zmin.min(first) - pad, first, cmap.sample(0.0)));
        }
        for b in 0..n_inner {
            let (blo, bhi) = (resolved[b], resolved[b + 1]);
            let col = cmap.sample(sink.axes().config.color_norm.normalize(
                0.5 * (blo + bhi),
                lo,
                hi,
            ));
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, zmax.max(last) + pad, cmap.sample(1.0)));
        }
        let last_band_idx = bands.len() - 1;
        sink.begin_contour_bands(&bands, eff_alpha);

        let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
        if S::PROFILE.contour_filled_clip_screen_space {
            let px_scale = sink.screen_pixel_scale();
            let get_pt = |row: usize, col: usize| -> Option<([f64; 2], f64)> {
                let idx = row * *ncols + col;
                let v = z[idx];
                if !v.is_finite() {
                    return None;
                }
                let (th, rv) = if is_1d {
                    (theta[col], r[row])
                } else {
                    (theta[idx], r[idx])
                };
                let (mx, my) = frame.map_point(th, rv)?;
                let (px, py) = match px_scale {
                    Some((sx, sy)) => ((mx * sx) as f32 as f64, (my * sy) as f32 as f64),
                    None => (mx, my),
                };
                Some(([px, py], v))
            };
            for row in 0..(*nrows - 1) {
                for col in 0..(*ncols - 1) {
                    let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                        get_pt(row, col),
                        get_pt(row, col + 1),
                        get_pt(row + 1, col + 1),
                        get_pt(row + 1, col),
                    ) else {
                        continue;
                    };
                    for tri in [[p0, p1, p2], [p0, p2, p3]] {
                        let (tmin, tmax) = (
                            tri[0].1.min(tri[1].1).min(tri[2].1),
                            tri[0].1.max(tri[1].1).max(tri[2].1),
                        );
                        for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                            if tmax < blo || tmin > bhi {
                                continue;
                            }
                            let count = clip_tri_to_band_stack(&tri, blo, bhi, &mut poly_buf);
                            if count >= 3 {
                                sink.push_contour_band_poly(b, &poly_buf[..count]);
                            }
                        }
                    }
                }
            }
        } else {
            let get_pt = |row: usize, col: usize| -> ([f64; 2], f64) {
                let idx = row * *ncols + col;
                if is_1d {
                    ([theta[col], r[row]], z[idx])
                } else {
                    ([theta[idx], r[idx]], z[idx])
                }
            };
            let mut mapped = Vec::with_capacity(32);
            for row in 0..(*nrows - 1) {
                for col in 0..(*ncols - 1) {
                    let corners = [
                        get_pt(row, col),
                        get_pt(row, col + 1),
                        get_pt(row + 1, col + 1),
                        get_pt(row + 1, col),
                    ];
                    if corners
                        .iter()
                        .any(|&(p, v)| !v.is_finite() || !p[0].is_finite() || !p[1].is_finite())
                        || corners.iter().all(|&(p, _)| !frame.theta_in_sector(p[0]))
                    {
                        continue;
                    }
                    for tri in [
                        [corners[0], corners[1], corners[2]],
                        [corners[0], corners[2], corners[3]],
                    ] {
                        let (tmin, tmax) = (
                            tri[0].1.min(tri[1].1).min(tri[2].1),
                            tri[0].1.max(tri[1].1).max(tri[2].1),
                        );
                        for (b, &(blo, bhi, band_col)) in bands.iter().enumerate() {
                            if (S::PROFILE.contour_use_span_pad && band_col.a * eff_alpha <= 0.0)
                                || (extend_min && b == 0 && tmin >= first)
                                || (extend_max && b == last_band_idx && tmax <= last)
                                || (!(extend_min && b == 0)
                                    && !(extend_max && b == last_band_idx)
                                    && (tmax < blo || tmin > bhi))
                            {
                                continue;
                            }
                            let count = if S::PROFILE.contour_clip_pdf_order {
                                clip_tri_to_band_pdf_stack(&tri, blo, bhi, &mut poly_buf)
                            } else {
                                clip_tri_to_band_stack(&tri, blo, bhi, &mut poly_buf)
                            };
                            if count < 3 {
                                continue;
                            }
                            mapped.clear();
                            let Some(first_pt) = frame.map_point(poly_buf[0].0, poly_buf[0].1)
                            else {
                                continue;
                            };
                            mapped.push(first_pt);
                            let mut all_ok = true;
                            for k in 0..count {
                                if !append_polar_subdivided_edge(
                                    &mut mapped,
                                    poly_buf[k],
                                    poly_buf[(k + 1) % count],
                                    &frame,
                                ) {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if all_ok && mapped.len() >= 3 {
                                sink.push_contour_band_poly(b, &mapped);
                            }
                        }
                    }
                }
            }
        }
        sink.finish_contour_bands(&bands, eff_alpha);
    } else {
        let custom_lw = linewidths.as_deref().filter(|v| !v.is_empty());
        if custom_lw.is_none() && S::PROFILE.contour_line_use_linestyles && *linewidth <= 0.0 {
            return Ok(());
        }
        let contour_levels = compute_contours(theta, r, z, *nrows, *ncols, &resolved);
        let default_lw = if S::PROFILE.contour_line_use_linestyles {
            *linewidth
        } else if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed =
            !S::PROFILE.contour_line_use_linestyles && colormap.starts_with("__mono_dash_");

        for (lvl_idx, cl) in contour_levels.iter().enumerate() {
            if cl.polylines.is_empty() {
                continue;
            }
            let lw = match custom_lw {
                Some(lws) => {
                    let raw = lws[lvl_idx % lws.len()];
                    if S::PROFILE.contour_line_use_linestyles {
                        if !raw.is_finite() || raw <= 0.0 {
                            continue;
                        }
                        raw
                    } else if raw.is_finite() {
                        raw.max(0.5)
                    } else {
                        default_lw
                    }
                }
                None => default_lw,
            };
            let col = cmap.sample(sink.axes().config.color_norm.normalize(cl.level, lo, hi));
            let ls = if S::PROFILE.contour_line_use_linestyles {
                linestyles
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|s| s[lvl_idx % s.len()])
                    .unwrap_or(LineStyle::Solid)
            } else if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            if ls == LineStyle::None || (col.a * eff_alpha).clamp(0.0, 1.0) <= 0.0 {
                continue;
            }
            let mut runs = Vec::new();
            for poly in &cl.polylines {
                if poly.len() < 2 {
                    continue;
                }
                let mut cur = Vec::new();
                let mut prev_raw: Option<(f64, f64)> = None;
                for &[th, rv] in poly {
                    if let Some(mp) = frame
                        .theta_in_sector(th)
                        .then(|| frame.map_point(th, rv))
                        .flatten()
                    {
                        if S::PROFILE.contour_line_subdivide
                            && let Some((pth, prv)) = prev_raw
                        {
                            let steps = (((th - pth).abs() / 0.15).ceil() as usize).clamp(1, 16);
                            for s in 1..=steps {
                                let t = s as f64 / steps as f64;
                                if let Some(sp) =
                                    frame.map_point(pth + t * (th - pth), prv + t * (rv - prv))
                                {
                                    cur.push(sp);
                                }
                            }
                        } else {
                            cur.push(mp);
                        }
                        prev_raw = Some((th, rv));
                    } else {
                        if cur.len() >= 2 {
                            runs.push(std::mem::take(&mut cur));
                        } else {
                            cur.clear();
                        }
                        prev_raw = None;
                    }
                }
                if cur.len() >= 2 {
                    runs.push(cur);
                }
            }
            if !runs.is_empty() {
                sink.contour_level_polylines(
                    &runs,
                    col,
                    lw,
                    ls,
                    neg_dashed && cl.level < 0.0,
                    *alpha,
                );
            }
        }
    }
    Ok(())
}

/// Lower `SeriesSpec::Quiver` in polar coordinates onto `sink`.
pub fn lower_polar_quiver<S: PolarSink>(series: &SeriesSpec, sink: &mut S) -> bool {
    if !S::PROFILE.supports_quiver {
        return false;
    }
    let SeriesSpec::Quiver {
        x: theta,
        y: r,
        u,
        v,
        color,
        scale,
        linewidth,
        head_length,
        head_width,
        alpha,
        ..
    } = series
    else {
        return false;
    };

    let n = theta.len().min(r.len()).min(u.len()).min(v.len());
    let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
    if n == 0 || eff_alpha <= 0.0 {
        return true;
    }
    let max_mag = (0..n)
        .filter(|&i| u[i].is_finite() && v[i].is_finite())
        .fold(0.0_f64, |acc, i| acc.max(u[i].hypot(v[i])));
    if max_mag <= 0.0 {
        return true;
    }

    let frame = *sink.frame();
    let target_max_pt =
        ((2.0 * frame.radius) / ((n as f64).sqrt().max(2.0) * 1.4)).clamp(10.0, 26.0);
    let lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        1.0
    };
    let r_px_per_unit = frame.radius / (frame.r_max - frame.r_origin).abs().max(1e-12);

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() || !frame.theta_in_sector(theta[i]) {
            continue;
        }
        let Some((px, py)) = frame.map_point(theta[i], r[i]) else {
            continue;
        };
        let (sa, ca) = frame.screen_angle(theta[i]).sin_cos();
        let (er, et) = ((ca, -sa), (frame.theta_dir * -sa, frame.theta_dir * -ca));
        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some((ex, ey)) = frame.map_point(theta[i] + u[i] * s, r[i] + v[i] * s)
                && (ex - px).hypot(ey - py) > 1e-3
            {
                (ex, ey)
            } else {
                let f = s * r_px_per_unit;
                (
                    px + (u[i] * et.0 + v[i] * er.0) * f,
                    py + (u[i] * et.1 + v[i] * er.1) * f,
                )
            }
        } else {
            let f = target_max_pt / max_mag;
            (
                px + (u[i] * et.0 + v[i] * er.0) * f,
                py + (u[i] * et.1 + v[i] * er.1) * f,
            )
        };
        sink.quiver_arrow(PolarQuiverArrow {
            tail: (px, py),
            tip: (tx, ty),
            color: *color,
            linewidth: lw,
            head_length: *head_length,
            head_width: *head_width,
            alpha: *alpha,
        });
    }
    true
}
