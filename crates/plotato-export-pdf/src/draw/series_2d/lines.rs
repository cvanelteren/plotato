//! 1D line, scatter, fill-between, and error-bar series rendering for PDF.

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
        axes_hatch,
        theme,
        ..
    } = *ctx;
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            ..
        } => {
            let c = color.with_alpha(color.a * alpha);
            let n = x.len().min(y.len());
            let has_custom_dash = dash_pattern
                .as_ref()
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            let draw_line = (*linestyle != LineStyle::None || has_custom_dash) && *linewidth > 0.0;
            let draw_markers = *marker != MarkerShape::None && *markersize > 0.0;
            if !draw_line && !draw_markers {
                return Ok(());
            }

            let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
            if draw_line {
                let mut cur: Vec<[f64; 2]> = Vec::new();
                for i in 0..n {
                    if let Some(pt) = mapper.map_point(x[i], y[i]) {
                        cur.push(pt);
                    } else if !cur.is_empty() {
                        segments.push(std::mem::take(&mut cur));
                    }
                }
                if !cur.is_empty() {
                    segments.push(cur);
                }

                let (dash, cap) = resolve_line_dash_and_cap(
                    *linestyle,
                    *linewidth,
                    dash_pattern.as_deref(),
                    *capstyle,
                );
                let off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
                for seg in &segments {
                    let expanded = expand_step(seg, *step);
                    stroke_polyline_styled(
                        surface, &expanded, c, *linewidth, &dash, off, cap, false,
                    );
                }
            }
            if draw_markers {
                let r = 0.5 * *markersize;
                let mfc_base = markerfacecolor.unwrap_or(*color);
                let mfc = mfc_base.with_alpha(mfc_base.a * alpha);
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if markeredgecolor.is_some() { 0.8 } else { 0.0 });
                let medge = markeredgecolor
                    .filter(|ec| ec.a > 0.0 && (mew > 0.0 || marker.is_stroke_only()))
                    .map(|ec| (ec.with_alpha(ec.a * alpha), mew));
                if draw_line {
                    for seg in &segments {
                        for &pt in seg {
                            draw_marker(surface, pt[0], pt[1], r, *marker, mfc, medge);
                        }
                    }
                } else {
                    for i in 0..n {
                        if let Some(pt) = mapper.map_point(x[i], y[i]) {
                            draw_marker(surface, pt[0], pt[1], r, *marker, mfc, medge);
                        }
                    }
                }
            }
        }

        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let cmap = c_values.as_ref().map(|_| {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                resolve_colormap(spec, name, &theme.cmap_sequential)
            });
            let (cmin, cmax) = if let Some(cv) = c_values {
                let (dmin, dmax) = finite_minmax(cv);
                (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
            } else {
                (0.0, 1.0)
            };
            let default_area = theme.marker_size * theme.marker_size;
            let edge = edgecolor
                .filter(|ec| ec.a > 0.0 && (*edgewidth > 0.0 || marker.is_stroke_only()))
                .map(|ec| (ec.with_alpha(ec.a * alpha), (*edgewidth).max(0.0)));

            if *marker != MarkerShape::None {
                let sample_fill = |i: usize| -> Option<Color> {
                    if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            return None;
                        }
                        let t = color_norm.normalize(val, cmin, cmax);
                        let q = (t.clamp(0.0, 1.0) * 255.0).round() / 255.0;
                        let base = cm.sample(q);
                        Some(base.with_alpha(base.a * alpha))
                    } else {
                        Some(color.with_alpha(color.a * alpha))
                    }
                };
                if n > PDF_SCATTER_RASTER_THRESHOLD {
                    let pts = (0..n).filter_map(|i| {
                        let [cx, cy] = mapper.map_point(x[i], y[i])?;
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            return None;
                        }
                        let fill = sample_fill(i)?;
                        Some((cx, cy, 0.5 * area.sqrt(), fill))
                    });
                    rasterize_dense_scatter_to_pdf(surface, mapper.plot_box, *marker, edge, pts);
                } else if marker.is_stroke_only() {
                    let is_hv_line = matches!(marker, MarkerShape::HLine | MarkerShape::VLine);
                    let mut batcher =
                        StrokePathBatcher::with_capacity(if c_values.is_some() { 256 } else { 4 });
                    let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
                    for i in 0..n {
                        let Some([cx, cy]) = mapper.map_point(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let Some(fill) = sample_fill(i) else {
                            continue;
                        };
                        let r = 0.5 * area.sqrt();
                        let bucket_col =
                            edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
                        let sw = if is_hv_line {
                            (r * 0.45).max(edge_w).max(0.8)
                        } else {
                            edge.filter(|(_, w)| *w > 0.0)
                                .map(|(_, w)| w)
                                .unwrap_or(1.1)
                                .max(0.8)
                        };
                        let pb = batcher.bucket_mut(bucket_col, sw);
                        push_marker_to_builder(pb, cx as f32, cy as f32, r as f32, *marker);
                    }
                    let cap = if is_hv_line {
                        LineCap::Butt
                    } else {
                        LineCap::Round
                    };
                    batcher.flush_stroke_cap(surface, cap);
                } else {
                    let is_half_circle = *marker == MarkerShape::HalfCircleLeft;
                    let mut batcher =
                        ColorPathBatcher::with_capacity(if c_values.is_some() { 256 } else { 1 });
                    let mut ring_pb = (is_half_circle && edge.is_some()).then(PathBuilder::new);
                    for i in 0..n {
                        let Some([cx, cy]) = mapper.map_point(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let Some(fill) = sample_fill(i) else {
                            continue;
                        };
                        let r = 0.5 * area.sqrt();
                        let pb = batcher.bucket_mut(fill);
                        push_marker_to_builder(pb, cx as f32, cy as f32, r as f32, *marker);
                        if let Some(ref mut rpb) = ring_pb {
                            push_circle_path(rpb, cx as f32, cy as f32, r as f32);
                        }
                    }
                    if is_half_circle {
                        batcher.flush_fill_stroke(surface, None, None);
                        if let (Some(rpb), Some((ec, ew))) = (ring_pb, edge)
                            && let Some(path) = rpb.finish()
                            && let Some(s) =
                                make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
                        {
                            surface.set_fill(None);
                            surface.set_stroke(Some(s));
                            surface.draw_path(&path);
                        }
                    } else {
                        batcher.flush_fill_stroke(surface, edge, None);
                    }
                }
            }
        }

        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let fill = color.with_alpha(color.a * alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), *edgewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, *alpha, theme);

            let mut top: Vec<[f64; 2]> = Vec::new();
            let mut bot: Vec<[f64; 2]> = Vec::new();

            let flush = |surface: &mut Surface<'_>,
                         top: &mut Vec<[f64; 2]>,
                         bot: &mut Vec<[f64; 2]>|
             -> Result<(), PdfError> {
                if top.len() >= 2 {
                    let mut poly = std::mem::take(top);
                    poly.extend(bot.drain(..).rev());
                    fill_stroke_polygon(surface, &poly, Some(fill), None);
                    if !eff_hatch.is_none()
                        && let Some(bounds) = polygon_bounds(&poly)
                    {
                        let poly_path = build_polygon_path(&poly);
                        draw_hatch_in_path(
                            surface,
                            poly_path.as_ref(),
                            bounds,
                            mapper.plot_box,
                            eff_hatch,
                            hcol,
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_polygon(surface, &poly, None, stroke);
                    }
                } else {
                    top.clear();
                    bot.clear();
                }
                Ok(())
            };

            for i in 0..n {
                if let (Some(pt1), Some(pt2)) =
                    (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i]))
                {
                    top.push(pt1);
                    bot.push(pt2);
                } else {
                    flush(surface, &mut top, &mut bot)?;
                }
            }
            flush(surface, &mut top, &mut bot)?;
        }

        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let c = color.with_alpha(color.a * alpha);
            let ec_base = ecolor.unwrap_or(*color);
            let ec = ec_base.with_alpha(ec_base.a * alpha);
            let stem_lw = elinewidth
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| linewidth.max(0.8));
            let cap_lw = capthick
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(stem_lw);
            let cap = capsize.max(0.0);

            // Connecting data line (split on NaN/Inf) matching SVG, WGPU, and CPU direct
            if *linewidth > 0.0 && c.a > 0.0 {
                let mut seg: Vec<[f64; 2]> = Vec::new();
                for i in 0..n {
                    if let Some(pt) = mapper.map_point(x[i], y[i]) {
                        seg.push(pt);
                    } else if seg.len() >= 2 {
                        stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                        seg.clear();
                    } else {
                        seg.clear();
                    }
                }
                if seg.len() >= 2 {
                    stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                }
            }

            for i in 0..n {
                let Some(center) = mapper.map_point(x[i], y[i]) else {
                    continue;
                };
                let x_up = xerr
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|v| v.is_finite() && *v >= 0.0);
                let x_dn = match xerr_low {
                    Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                    None => x_up,
                };
                if (x_up.is_some() || x_dn.is_some())
                    && let (Some(p0), Some(p1)) = (
                        mapper.map_point(x[i] - x_dn.unwrap_or(0.0), y[i]),
                        mapper.map_point(x[i] + x_up.unwrap_or(0.0), y[i]),
                    )
                {
                    if stem_lw > 0.0 {
                        stroke_line(
                            surface,
                            p0[0],
                            p0[1],
                            p1[0],
                            p1[1],
                            ec,
                            stem_lw,
                            &[],
                            LineCap::Butt,
                        );
                    }
                    if cap > 0.0 && cap_lw > 0.0 {
                        if x_dn.is_some() {
                            stroke_line(
                                surface,
                                p0[0],
                                p0[1] - cap,
                                p0[0],
                                p0[1] + cap,
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                        if x_up.is_some() {
                            stroke_line(
                                surface,
                                p1[0],
                                p1[1] - cap,
                                p1[0],
                                p1[1] + cap,
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                let y_up = yerr
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|v| v.is_finite() && *v >= 0.0);
                let y_dn = match yerr_low {
                    Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                    None => y_up,
                };
                if (y_up.is_some() || y_dn.is_some())
                    && let (Some(p0), Some(p1)) = (
                        mapper.map_point(x[i], y[i] - y_dn.unwrap_or(0.0)),
                        mapper.map_point(x[i], y[i] + y_up.unwrap_or(0.0)),
                    )
                {
                    if stem_lw > 0.0 {
                        stroke_line(
                            surface,
                            p0[0],
                            p0[1],
                            p1[0],
                            p1[1],
                            ec,
                            stem_lw,
                            &[],
                            LineCap::Butt,
                        );
                    }
                    if cap > 0.0 && cap_lw > 0.0 {
                        if y_dn.is_some() {
                            stroke_line(
                                surface,
                                p0[0] - cap,
                                p0[1],
                                p0[0] + cap,
                                p0[1],
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                        if y_up.is_some() {
                            stroke_line(
                                surface,
                                p1[0] - cap,
                                p1[1],
                                p1[0] + cap,
                                p1[1],
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                if *marker != MarkerShape::None && *markersize > 0.0 {
                    draw_marker(
                        surface,
                        center[0],
                        center[1],
                        0.5 * *markersize,
                        *marker,
                        c,
                        None,
                    );
                }
            }
        }

        _ => unreachable!("non-line series routed to lines::render"),
    }
    Ok(())
}

pub(in crate::draw) fn expand_step<'a>(
    pts: &'a [[f64; 2]],
    mode: StepMode,
) -> std::borrow::Cow<'a, [[f64; 2]]> {
    if pts.len() < 2 || mode == StepMode::None {
        return std::borrow::Cow::Borrowed(pts);
    }
    let cap = match mode {
        StepMode::Mid => pts.len() * 3 - 2,
        _ => pts.len() * 2 - 1,
    };
    let mut out = Vec::with_capacity(cap);
    out.push(pts[0]);
    for w in pts.windows(2) {
        let a = w[0];
        let b = w[1];
        match mode {
            StepMode::None => {}
            StepMode::Pre => {
                out.push([a[0], b[1]]);
            }
            StepMode::Post => {
                out.push([b[0], a[1]]);
            }
            StepMode::Mid => {
                let mx = 0.5 * (a[0] + b[0]);
                out.push([mx, a[1]]);
                out.push([mx, b[1]]);
            }
        }
        out.push(b);
    }
    std::borrow::Cow::Owned(out)
}
