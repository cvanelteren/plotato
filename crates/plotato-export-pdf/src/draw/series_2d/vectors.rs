//! Vector fields, hexbin, stem, pie, streamplot, and wind-barb rendering for PDF.

use super::super::prelude::*;
use super::super::primitives::*;
use super::Series2DContext;

pub(super) fn render(
    surface: &mut Surface<'_>,
    ctx: &Series2DContext<'_, '_>,
    series: &SeriesSpec,
) -> Result<(), PdfError> {
    let Series2DContext {
        spec,
        mapper,
        color_norm,
        theme,
        fonts,
        ..
    } = *ctx;
    match series {
        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let c = color.with_alpha(color.a * alpha);
            let lw = linewidth.max(0.5);

            let data_scale = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
                s
            } else {
                let max_mag = (0..n)
                    .filter_map(|i| {
                        let m = (u[i] * u[i] + v[i] * v[i]).sqrt();
                        m.is_finite().then_some(m)
                    })
                    .fold(0.0_f64, f64::max)
                    .max(1e-12);
                let span_x = (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
                let span_y = (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
                0.08 * span_x.min(span_y) / max_mag
            };

            let hl = (head_length * lw).clamp(2.5, 14.0);
            let hw = (head_width * lw).clamp(1.8, 10.0);

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let (Some(p0), Some(p1)) = (
                    mapper.map_point(x[i], y[i]),
                    mapper.map_point(x[i] + u[i] * data_scale, y[i] + v[i] * data_scale),
                ) else {
                    continue;
                };
                if let Some(base) = draw_arrowhead(surface, p0, p1, c, hl, hw, 0.65) {
                    stroke_line(
                        surface,
                        p0[0],
                        p0[1],
                        base[0],
                        base[1],
                        c,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }

        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            let cells = compute_hexbin(x, y, *gridsize);
            if cells.is_empty() {
                return Ok(());
            }
            let mut dmin = f64::INFINITY;
            let mut dmax = f64::NEG_INFINITY;
            for cell in &cells {
                let c = cell.count as f64;
                dmin = dmin.min(c);
                dmax = dmax.max(c);
            }
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let a_mul = alpha.clamp(0.0, 1.0);

            for cell in &cells {
                let t = norm.normalize(cell.count as f64, lo, hi);
                let col = cmap.sample(t);
                let fill = col.with_alpha(col.a * a_mul);
                let mut pts = [[0.0_f64; 2]; 6];
                let mut valid = true;
                for (k, v) in cell.vertices.iter().enumerate() {
                    if let Some(p) = mapper.map_point(v[0], v[1]) {
                        pts[k] = p;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    fill_stroke_polygon(surface, &pts, Some(fill), Some((fill, 0.2)));
                }
            }
        }

        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let lc = line_color.with_alpha(line_color.a * *alpha);
            let mc = marker_color.with_alpha(marker_color.a * *alpha);
            let lw = linewidth.max(0.4);

            if baseline.is_finite() {
                let mut xmin = f64::INFINITY;
                let mut xmax = f64::NEG_INFINITY;
                for &xi in &x[..n] {
                    if xi.is_finite() {
                        xmin = xmin.min(xi);
                        xmax = xmax.max(xi);
                    }
                }
                if xmin.is_finite() && xmax.is_finite() {
                    if (xmax - xmin).abs() < 1e-12 {
                        if let Some(by) = mapper.map_y(*baseline) {
                            let pb = mapper.plot_box;
                            stroke_line(
                                surface,
                                pb.x,
                                by,
                                pb.right(),
                                by,
                                theme.axes_edgecolor.with_alpha(0.65 * *alpha),
                                (lw * 0.85).max(0.5),
                                &[],
                                LineCap::Butt,
                            );
                        }
                    } else if let (Some(b0), Some(b1)) = (
                        mapper.map_point(xmin, *baseline),
                        mapper.map_point(xmax, *baseline),
                    ) {
                        stroke_line(
                            surface,
                            b0[0],
                            b0[1],
                            b1[0],
                            b1[1],
                            theme.axes_edgecolor.with_alpha(0.65 * *alpha),
                            (lw * 0.85).max(0.5),
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }

            let base_val = if baseline.is_finite() { *baseline } else { 0.0 };
            for i in 0..n {
                let (Some(p0), Some(p1)) = (
                    mapper.map_point(x[i], base_val),
                    mapper.map_point(x[i], y[i]),
                ) else {
                    continue;
                };
                stroke_line(
                    surface,
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    lc,
                    lw,
                    &[],
                    LineCap::Round,
                );
                if *markersize > 0.0 {
                    draw_marker(
                        surface,
                        p1[0],
                        p1[1],
                        0.5 * *markersize,
                        MarkerShape::Circle,
                        mc,
                        None,
                    );
                }
            }
        }

        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            alpha,
            ..
        } => {
            render_pie_series(
                surface,
                mapper.plot_box,
                values,
                labels,
                colors,
                explode,
                *start_angle_deg,
                *show_pct,
                *alpha,
                theme,
                fonts,
            );
        }

        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            vmin,
            vmax,
            linewidth_range,
            linewidth_field,
            ..
        } => {
            let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
            if streamlines.is_empty() {
                return Ok(());
            }
            let base_lw = linewidth.max(0.4);
            let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
            let a_mul = alpha.clamp(0.0, 1.0);
            let hl = (5.0 * arrow_size.max(0.4)).clamp(2.5, 14.0);
            let hw = (3.6 * arrow_size.max(0.4)).clamp(1.8, 10.0);

            let cmap = if color.is_none() || colormap.is_some() {
                colormap
                    .as_deref()
                    .or(if color.is_none() {
                        Some(theme.cmap_sequential.as_str())
                    } else {
                        None
                    })
                    .map(|name| resolve_colormap(spec, name, &theme.cmap_sequential))
            } else {
                None
            };
            let (smin, smax) = if cmap.is_some() || linewidth_range.is_some() {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for sl in &streamlines {
                    for &sp in &sl.speeds {
                        if sp.is_finite() {
                            lo = lo.min(sp);
                            hi = hi.max(sp);
                        }
                    }
                }
                let dlo = if lo.is_finite() { lo } else { 0.0 };
                let dhi = if hi.is_finite() {
                    if (hi - dlo).abs() < 1e-15 {
                        dlo + 1.0
                    } else {
                        hi
                    }
                } else {
                    1.0
                };
                (
                    vmin.filter(|v| v.is_finite()).unwrap_or(dlo),
                    vmax.filter(|v| v.is_finite()).unwrap_or(dhi),
                )
            } else {
                (0.0, 1.0)
            };

            let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));

            for sl in &streamlines {
                let mut pts: Vec<[f64; 2]> = Vec::with_capacity(sl.points.len());
                let mut spds: Vec<f64> = Vec::with_capacity(sl.speeds.len());
                let mut wds: Vec<Option<f64>> = Vec::with_capacity(sl.points.len());
                for (pt, &sp) in sl.points.iter().zip(sl.speeds.iter()) {
                    if let Some(mp) = mapper.map_point(pt[0], pt[1]) {
                        pts.push(mp);
                        spds.push(sp);
                        let flw = linewidth_field.as_deref().and_then(|f| {
                            sample_regular_grid_2d(x, y, f, *nrows, *ncols, pt[0], pt[1])
                        });
                        wds.push(flw);
                    }
                }
                if pts.len() < 2 {
                    continue;
                }

                if cmap.is_some() || vary_lw {
                    for i in 0..(pts.len() - 1) {
                        let s_avg = 0.5 * (spds[i] + spds[i + 1]);
                        let flw = match (wds[i], wds[i + 1]) {
                            (Some(a), Some(b)) => Some(0.5 * (a + b)),
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        };
                        let seg_lw = resolve_stream_segment_linewidth(
                            s_avg,
                            flw,
                            base_lw,
                            *linewidth_range,
                            smin,
                            smax,
                            color_norm,
                        );
                        let c = if let Some(ref cm) = cmap {
                            cm.sample(color_norm.normalize(s_avg, smin, smax))
                        } else {
                            base_col
                        };
                        let seg_c = c.with_alpha(c.a * a_mul);
                        stroke_line(
                            surface,
                            pts[i][0],
                            pts[i][1],
                            pts[i + 1][0],
                            pts[i + 1][1],
                            seg_c,
                            seg_lw,
                            &[],
                            LineCap::Round,
                        );
                    }
                } else {
                    let line_c = base_col.with_alpha(base_col.a * a_mul);
                    stroke_polyline(surface, &pts, line_c, base_lw, &[], false);
                }

                // Midpoint arrowhead along streamline direction
                let mid_idx = (pts.len() / 2).clamp(1, pts.len() - 1);
                let p_prev = pts[mid_idx - 1];
                let p_curr = pts[mid_idx];
                let arrow_col = if let Some(ref cm) = cmap {
                    let s_mid = 0.5 * (spds[mid_idx - 1] + spds[mid_idx]);
                    let c = cm.sample(color_norm.normalize(s_mid, smin, smax));
                    c.with_alpha(c.a * a_mul)
                } else {
                    base_col.with_alpha(base_col.a * a_mul)
                };
                let dx = p_curr[0] - p_prev[0];
                let dy = p_curr[1] - p_prev[1];
                let seg_len = dx.hypot(dy);
                if seg_len > 1e-3 {
                    let ux = dx / seg_len;
                    let uy = dy / seg_len;
                    let tip = [p_curr[0] + ux * 0.5 * hl, p_curr[1] + uy * 0.5 * hl];
                    draw_arrowhead(surface, p_prev, tip, arrow_col, hl, hw, 0.95);
                }
            }
        }

        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            increments,
            flip_barb,
            c_values,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let cmap = colormap
                .as_deref()
                .map(|name| resolve_colormap(spec, name, &theme.cmap_sequential));
            let (cmin, cmax) = if cmap.is_some() {
                resolve_barb_scalar_bounds(&u[..n], &v[..n], c_values.as_deref(), *vmin, *vmax)
            } else {
                (0.0, 1.0)
            };
            let inc = increments.unwrap_or_default();
            let lw = linewidth.max(0.5);
            let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
            let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };

            for i in 0..n {
                let (xi, yi, ui, vi) = (x[i], y[i], u[i], v[i]);
                if !xi.is_finite() || !yi.is_finite() || !ui.is_finite() || !vi.is_finite() {
                    continue;
                }
                let Some(p0) = mapper.map_point(xi, yi) else {
                    continue;
                };
                let spd = ui.hypot(vi);
                if !spd.is_finite() {
                    continue;
                }
                let pt_col = if let Some(ref cm) = cmap {
                    let scalar = c_values
                        .as_deref()
                        .and_then(|cv| cv.get(i).copied())
                        .unwrap_or(spd);
                    if !scalar.is_finite() {
                        continue;
                    }
                    cm.sample(color_norm.normalize(scalar, cmin, cmax))
                } else {
                    *color
                };
                let c = pt_col.with_alpha((pt_col.a * *alpha).clamp(0.0, 1.0));
                if c.a <= 0.0 {
                    continue;
                }
                let flip = resolve_barb_flip(flip_barb.as_ref(), i, false, yi);
                let geom = build_barb_geometry(
                    p0[0],
                    p0[1],
                    ui * sx_dir,
                    vi * sy_dir,
                    spd,
                    *length_pt,
                    flip,
                    inc,
                );
                if let Some(r) = geom.calm_radius {
                    fill_stroke_ellipse(surface, p0[0], p0[1], r, r, None, Some((c, lw)));
                    continue;
                }
                if let Some((a, b)) = geom.shaft {
                    stroke_line(surface, a[0], a[1], b[0], b[1], c, lw, &[], LineCap::Round);
                }
                for tri in &geom.flags {
                    fill_stroke_polygon(surface, tri, Some(c), None);
                }
                for &(a, b) in &geom.barbs {
                    stroke_line(surface, a[0], a[1], b[0], b[1], c, lw, &[], LineCap::Round);
                }
            }
        }

        _ => unreachable!("non-vector series routed to vectors::render"),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::draw) fn render_pie_series(
    surface: &mut Surface<'_>,
    pb: Rect,
    values: &[f64],
    labels: &[String],
    colors: &[Color],
    explode: &[f64],
    start_angle_deg: f64,
    show_pct: bool,
    alpha: f32,
    theme: &Theme,
    fonts: &FontPack,
) {
    let total: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return;
    }

    let cx = pb.center_x();
    let cy = pb.center_y();
    let max_explode = explode
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);
    let has_labels = labels.iter().any(|l| !l.trim().is_empty());
    let base_scale = if has_labels { 0.31 } else { 0.42 };
    let radius = pb.width.min(pb.height) * base_scale / (1.0 + max_explode).max(1.0);
    if radius <= 1.0 {
        return;
    }

    let a_mul = alpha.clamp(0.0, 1.0);
    let edge_col = Color::WHITE.with_alpha(a_mul);
    let edge_w = theme.patch_linewidth.max(0.8);
    let mut angle = start_angle_deg.to_radians();

    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let sweep = frac * TAU;
        let theta0 = angle;
        let theta1 = angle + sweep;
        angle = theta1;
        let mid = 0.5 * (theta0 + theta1);

        let exp_dist = explode
            .get(i)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
            * radius;
        let wcx = cx + exp_dist * mid.cos();
        let wcy = cy - exp_dist * mid.sin();

        let base_col = colors
            .get(i)
            .copied()
            .unwrap_or_else(|| theme.cycle.color_at(i));
        let fill = base_col.with_alpha(base_col.a * a_mul);

        if frac >= 0.999_999 {
            fill_stroke_ellipse(
                surface,
                wcx,
                wcy,
                radius,
                radius,
                Some(fill),
                Some((edge_col, edge_w)),
            );
        } else {
            let n_arc = ((sweep.to_degrees() / 3.0).ceil() as usize).clamp(4, 120);
            let mut wedge = Vec::with_capacity(n_arc + 2);
            wedge.push([wcx, wcy]);
            for k in 0..=n_arc {
                let th = theta0 + sweep * (k as f64) / (n_arc as f64);
                wedge.push([wcx + radius * th.cos(), wcy - radius * th.sin()]);
            }
            fill_stroke_polygon(surface, &wedge, Some(fill), Some((edge_col, edge_w)));
        }

        if show_pct && frac >= 0.02 {
            let pct_str = format!("{:.1}%", frac * 100.0);
            let r_pct = if frac >= 0.999_999 {
                0.0
            } else {
                0.62 * radius
            };
            let px = wcx + r_pct * mid.cos();
            let py = wcy - r_pct * mid.sin();
            let lum = 0.299 * base_col.r + 0.587 * base_col.g + 0.114 * base_col.b;
            let pct_col = if lum < 0.55 {
                Color::WHITE.with_alpha(a_mul)
            } else {
                theme.label_color.with_alpha(a_mul)
            };
            draw_text_anchored(
                surface,
                fonts,
                &pct_str,
                px,
                py,
                (theme.font_size * 0.88).max(6.0),
                FontWeight::Medium,
                pct_col,
                TextAlign::Center,
                0.0,
            );
        }

        if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let r_lbl = 1.14 * radius;
            let lx = wcx + r_lbl * mid.cos();
            let ly = wcy - r_lbl * mid.sin();
            let align = if mid.cos() > 0.15 {
                TextAlign::Left
            } else if mid.cos() < -0.15 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            draw_text_anchored(
                surface,
                fonts,
                lbl,
                lx,
                ly,
                theme.font_size,
                FontWeight::Normal,
                theme.label_color,
                align,
                0.0,
            );
        }
    }
}
