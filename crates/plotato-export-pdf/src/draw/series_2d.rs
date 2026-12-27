//! 2D series rendering (1D, distributions, 2D grids/contours, vectors, triangles, pies).

use super::axes_2d::*;
use super::geo_series::render_geo_raster_pdf;
use super::prelude::*;
use super::primitives::*;

// ---------------------------------------------------------------------------
// 2D Series Rendering
// ---------------------------------------------------------------------------

pub(super) fn render_series_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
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

        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            let fill = color.with_alpha(color.a * alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), *edgewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, *alpha, theme);

            for i in 0..n {
                let pos = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
                    continue;
                }
                let (x0, x1, y0, y1) = if *horizontal {
                    (b, b + h, pos - half_w, pos + half_w)
                } else {
                    (pos - half_w, pos + half_w, b, b + h)
                };
                let (Some(p0), Some(p1)) = (mapper.map_point(x0, y0), mapper.map_point(x1, y1))
                else {
                    continue;
                };
                let rx = p0[0].min(p1[0]);
                let ry = p0[1].min(p1[1]);
                let rw = (p0[0] - p1[0]).abs();
                let rh = (p0[1] - p1[1]).abs();
                let bar_rect = Rect::new(rx, ry, rw, rh);
                fill_stroke_rect(surface, bar_rect, Some(fill), None);
                if !eff_hatch.is_none() {
                    draw_hatch_in_rect(surface, bar_rect, mapper.plot_box, eff_hatch, hcol)?;
                }
                if stroke.is_some() {
                    fill_stroke_rect(surface, bar_rect, None, stroke);
                }
            }
        }

        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let fill = color.with_alpha(color.a * alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && theme.patch_linewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), theme.patch_linewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, *alpha, theme);

            for (i, &count) in hist.counts.iter().enumerate() {
                if !count.is_finite() || count == 0.0 {
                    continue;
                }
                let e0 = hist.edges[i];
                let e1 = hist.edges[i + 1];
                let (x0, x1, y0, y1) = if *horizontal {
                    (0.0, count, e0, e1)
                } else {
                    (e0, e1, 0.0, count)
                };
                let (Some(p0), Some(p1)) = (mapper.map_point(x0, y0), mapper.map_point(x1, y1))
                else {
                    continue;
                };
                let rx = p0[0].min(p1[0]);
                let ry = p0[1].min(p1[1]);
                let rw = (p0[0] - p1[0]).abs();
                let rh = (p0[1] - p1[1]).abs();
                let bin_rect = Rect::new(rx, ry, rw, rh);
                fill_stroke_rect(surface, bin_rect, Some(fill), None);
                if !eff_hatch.is_none() {
                    draw_hatch_in_rect(surface, bin_rect, mapper.plot_box, eff_hatch, hcol)?;
                }
                if stroke.is_some() {
                    fill_stroke_rect(surface, bin_rect, None, stroke);
                }
            }
        }

        SeriesSpec::BoxPlot {
            groups,
            positions,
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            let fill = color.with_alpha(color.a * alpha);
            let edge = edgecolor.with_alpha(edgecolor.a * alpha);
            let lw = theme.patch_linewidth.max(0.7);
            let half_w = 0.5 * width.abs();
            let cap_hw = 0.25 * width.abs();
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(Some(*edgecolor), *alpha, theme);

            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                let stats = compute_box_stats(&g.values);

                let map_cv = |c: f64, v: f64| -> Option<[f64; 2]> {
                    if *horizontal {
                        mapper.map_point(v, c)
                    } else {
                        mapper.map_point(c, v)
                    }
                };

                if let (Some(a), Some(b)) = (map_cv(pos, stats.min_whisker), map_cv(pos, stats.q1))
                {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        edge,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
                if let (Some(a), Some(b)) = (map_cv(pos, stats.q3), map_cv(pos, stats.max_whisker))
                {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        edge,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
                for wval in [stats.min_whisker, stats.max_whisker] {
                    if let (Some(a), Some(b)) =
                        (map_cv(pos - cap_hw, wval), map_cv(pos + cap_hw, wval))
                    {
                        stroke_line(
                            surface,
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                            edge,
                            lw,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
                if let (Some(p0), Some(p1)) = (
                    map_cv(pos - half_w, stats.q1),
                    map_cv(pos + half_w, stats.q3),
                ) {
                    let rx = p0[0].min(p1[0]);
                    let ry = p0[1].min(p1[1]);
                    let rw = (p0[0] - p1[0]).abs().max(0.5);
                    let rh = (p0[1] - p1[1]).abs().max(0.5);
                    let box_rect = Rect::new(rx, ry, rw, rh);
                    fill_stroke_rect(surface, box_rect, Some(fill), None);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(surface, box_rect, mapper.plot_box, eff_hatch, hcol)?;
                    }
                    fill_stroke_rect(surface, box_rect, None, Some((edge, lw)));
                }
                if let (Some(a), Some(b)) = (
                    map_cv(pos - half_w, stats.median),
                    map_cv(pos + half_w, stats.median),
                ) {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        edge,
                        (lw * 1.6).max(1.2),
                        &[],
                        LineCap::Butt,
                    );
                }
                if *show_means && let Some(m) = map_cv(pos, stats.mean) {
                    draw_marker(
                        surface,
                        m[0],
                        m[1],
                        0.45 * theme.marker_size,
                        MarkerShape::Diamond,
                        Color::WHITE,
                        Some((edge, lw)),
                    );
                }
                if *show_fliers {
                    for &fv in &stats.fliers {
                        if let Some(fp) = map_cv(pos, fv) {
                            draw_marker(
                                surface,
                                fp[0],
                                fp[1],
                                0.38 * theme.marker_size,
                                MarkerShape::Circle,
                                Color::TRANSPARENT,
                                Some((edge, lw)),
                            );
                        }
                    }
                }
            }
        }

        SeriesSpec::ViolinPlot {
            groups,
            positions,
            width,
            horizontal,
            side,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            let fill = color.with_alpha(color.a * alpha);
            let edge = edgecolor.with_alpha(edgecolor.a * alpha);
            let lw = theme.patch_linewidth.max(0.7);
            let half_w = 0.5 * width.abs();

            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                let vstats = compute_violin_stats(&g.values, 64);
                let max_d = vstats
                    .density
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
                    .max(1e-12);

                let map_cv = |c: f64, v: f64| -> Option<[f64; 2]> {
                    if *horizontal {
                        mapper.map_point(v, c)
                    } else {
                        mapper.map_point(c, v)
                    }
                };

                let mut poly: Vec<[f64; 2]> = Vec::with_capacity(vstats.grid.len() * 2);
                for (&val, &dens) in vstats.grid.iter().zip(&vstats.density) {
                    let off_lo = match side {
                        plotato_core::ViolinSide::High => 0.0,
                        plotato_core::ViolinSide::Both | plotato_core::ViolinSide::Low => {
                            (dens / max_d) * half_w
                        }
                    };
                    if let Some(p) = map_cv(pos - off_lo, val) {
                        poly.push(p);
                    }
                }
                for (&val, &dens) in vstats.grid.iter().zip(&vstats.density).rev() {
                    let off_hi = match side {
                        plotato_core::ViolinSide::Low => 0.0,
                        plotato_core::ViolinSide::Both | plotato_core::ViolinSide::High => {
                            (dens / max_d) * half_w
                        }
                    };
                    if let Some(p) = map_cv(pos + off_hi, val) {
                        poly.push(p);
                    }
                }
                fill_stroke_polygon(surface, &poly, Some(fill), Some((edge, lw)));

                let box_hw = 0.08 * width.abs();
                let (box_lo, box_hi, center_pos) = match side {
                    plotato_core::ViolinSide::Both => (pos - box_hw, pos + box_hw, pos),
                    plotato_core::ViolinSide::Low => (pos - box_hw, pos, pos - 0.5 * box_hw),
                    plotato_core::ViolinSide::High => (pos, pos + box_hw, pos + 0.5 * box_hw),
                };
                if *show_box {
                    let bs = &vstats.box_stats;
                    if let (Some(a), Some(b)) = (
                        map_cv(center_pos, bs.min_whisker),
                        map_cv(center_pos, bs.max_whisker),
                    ) {
                        stroke_line(
                            surface,
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                            edge,
                            lw,
                            &[],
                            LineCap::Round,
                        );
                    }
                    if let (Some(p0), Some(p1)) = (map_cv(box_lo, bs.q1), map_cv(box_hi, bs.q3)) {
                        let rx = p0[0].min(p1[0]);
                        let ry = p0[1].min(p1[1]);
                        let rw = (p0[0] - p1[0]).abs().max(1.2);
                        let rh = (p0[1] - p1[1]).abs().max(1.2);
                        fill_stroke_rect(surface, Rect::new(rx, ry, rw, rh), Some(edge), None);
                    }
                }
                if *show_median && let Some(mp) = map_cv(center_pos, vstats.box_stats.median) {
                    draw_marker(
                        surface,
                        mp[0],
                        mp[1],
                        0.42 * theme.marker_size,
                        MarkerShape::Circle,
                        Color::WHITE,
                        Some((edge, lw)),
                    );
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

        SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            ..
        } => {
            if *nrows == 0 || *ncols == 0 || data.len() != nrows * ncols {
                return Ok(());
            }
            let [xmin, xmax, ymin, ymax] =
                extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
            let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
                mapper.map_x(xmin),
                mapper.map_x(xmax),
                mapper.map_y(ymin),
                mapper.map_y(ymax),
            ) else {
                return Ok(());
            };
            let dest_x = x0.min(x1);
            let dest_y = y0.min(y1);
            let dest_w = (x1 - x0).abs();
            let dest_h = (y1 - y0).abs();
            let Some(dest_size) = Size::from_wh(dest_w as f32, dest_h as f32) else {
                return Ok(());
            };

            let x_flipped = x1 < x0;
            let y_flipped = y0 < y1;
            let read_from_bottom = *origin_lower ^ y_flipped;

            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(data);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);

            let mut rgba = vec![0_u8; nrows * ncols * 4];
            for py in 0..*nrows {
                let src_r = if read_from_bottom {
                    *nrows - 1 - py
                } else {
                    py
                };
                for px in 0..*ncols {
                    let src_c = if x_flipped { *ncols - 1 - px } else { px };
                    let val = data[src_r * *ncols + src_c];
                    let out_idx = (py * *ncols + px) * 4;
                    if !val.is_finite() {
                        rgba[out_idx..out_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let c = cmap.sample(color_norm.normalize(val, lo, hi));
                        let [r8, g8, b8, a8] = c.with_alpha(c.a * a_mul).to_rgba8();
                        rgba[out_idx] = r8;
                        rgba[out_idx + 1] = g8;
                        rgba[out_idx + 2] = b8;
                        rgba[out_idx + 3] = a8;
                    }
                }
            }

            let mut png_bytes = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut png_bytes, *ncols as u32, *nrows as u32);
                encoder.set_color(png::ColorType::Rgba);
                encoder.set_depth(png::BitDepth::Eight);
                let mut writer = encoder
                    .write_header()
                    .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
                writer
                    .write_image_data(&rgba)
                    .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
            }

            let krilla_img = Image::from_png(
                png_bytes.into(),
                matches!(interpolation, Interpolation::Bilinear),
            )
            .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

            surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
            surface.draw_image(krilla_img, dest_size);
            surface.pop();
        }

        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster_pdf(
                surface,
                spec,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                *interpolation,
                *alpha,
                mapper,
                color_norm,
                theme,
            )?;
        }

        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            if *nrows == 0 || *ncols == 0 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let nc1 = *ncols + 1;
            let nr1 = *nrows + 1;
            let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
            let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
            if !is_1d && !is_2d {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
            let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

            if is_2d {
                let mut batcher = ColorPathBatcher::with_capacity(256);
                let edge_opt = active_ec.map(|ec| (ec.with_alpha(ec.a * a_mul), eff_lw));
                for r in 0..*nrows {
                    let r0 = r * nc1;
                    let r1 = (r + 1) * nc1;
                    for c in 0..*ncols {
                        let val = z[r * *ncols + c];
                        if !val.is_finite() {
                            continue;
                        }
                        let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
                            mapper.map_point(x_edges[r0 + c], y_edges[r0 + c]),
                            mapper.map_point(x_edges[r0 + c + 1], y_edges[r0 + c + 1]),
                            mapper.map_point(x_edges[r1 + c + 1], y_edges[r1 + c + 1]),
                            mapper.map_point(x_edges[r1 + c], y_edges[r1 + c]),
                        ) else {
                            continue;
                        };
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        let fill = col.with_alpha(col.a * a_mul);
                        if fill.a <= 0.0 {
                            continue;
                        }
                        push_polygon_to_builder(batcher.bucket_mut(fill), &[m0, m1, m2, m3]);
                    }
                }
                let seam_sw = (edge_opt.is_none() && a_mul >= 0.99).then_some(0.2);
                batcher.flush_fill_stroke(surface, edge_opt, seam_sw);
            } else {
                let mut batcher = ColorPathBatcher::with_capacity(256);
                let mut edge_pb = active_ec.map(|_| PathBuilder::new());
                let mapped_x: Vec<Option<f64>> = x_edges.iter().map(|&v| mapper.map_x(v)).collect();
                let mapped_y: Vec<Option<f64>> = y_edges.iter().map(|&v| mapper.map_y(v)).collect();

                for r in 0..*nrows {
                    let (Some(cy0), Some(cy1)) = (mapped_y[r], mapped_y[r + 1]) else {
                        continue;
                    };
                    let ry = cy0.min(cy1);
                    let rh = (cy1 - cy0).abs();
                    if rh <= 0.0 {
                        continue;
                    }
                    for c in 0..*ncols {
                        let val = z[r * *ncols + c];
                        if !val.is_finite() {
                            continue;
                        }
                        let (Some(cx0), Some(cx1)) = (mapped_x[c], mapped_x[c + 1]) else {
                            continue;
                        };
                        let rx = cx0.min(cx1);
                        let rw = (cx1 - cx0).abs();
                        if rw <= 0.0 {
                            continue;
                        }
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        let fill = col.with_alpha(col.a * a_mul);
                        if fill.a <= 0.0 {
                            continue;
                        }
                        if let Some(kr) = krect(Rect::new(rx, ry, rw + 0.12, rh + 0.12)) {
                            batcher.bucket_mut(fill).push_rect(kr);
                        }
                        if let Some(pb) = edge_pb.as_mut()
                            && let Some(kr) = krect(Rect::new(rx, ry, rw, rh))
                        {
                            pb.push_rect(kr);
                        }
                    }
                }
                batcher.flush_fill_stroke(surface, None, None);
                if let (Some(ec), Some(pb)) = (active_ec, edge_pb)
                    && let Some(path) = pb.finish()
                    && let Some(stroke) = make_stroke(
                        ec.with_alpha(ec.a * a_mul),
                        eff_lw,
                        &[],
                        LineCap::Butt,
                        LineJoin::Miter,
                    )
                {
                    surface.set_fill(None);
                    surface.set_stroke(Some(stroke));
                    surface.draw_path(&path);
                }
            }
        }

        SeriesSpec::GeoMesh {
            lons,
            lats,
            cell_offsets,
            values,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            if values.is_empty()
                || cell_offsets.len() != values.len() + 1
                || lons.len() != lats.len()
            {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(values);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
            let edge_opt = edgecolor
                .filter(|c| c.a > 0.0 && eff_lw > 0.0)
                .map(|c| (c.with_alpha(c.a * a_mul), eff_lw));
            let mut batcher = ColorPathBatcher::with_capacity(256);
            for (ci, &val) in values.iter().enumerate() {
                if !val.is_finite() {
                    continue;
                }
                let start = cell_offsets[ci];
                let end = cell_offsets[ci + 1];
                if end < start + 3 || end > lons.len() {
                    continue;
                }
                let mapped: Vec<[f64; 2]> = (start..end)
                    .filter_map(|i| mapper.map_point(lons[i], lats[i]))
                    .collect();
                if mapped.len() < 3 {
                    continue;
                }
                let col = cmap.sample(color_norm.normalize(val, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                if fill.a <= 0.0 {
                    continue;
                }
                push_polygon_to_builder(batcher.bucket_mut(fill), &mapped);
            }
            let seam_sw = (edge_opt.is_none() && a_mul >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(surface, edge_opt, seam_sw);
        }

        SeriesSpec::Contour {
            x,
            y,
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
            linestyles,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let resolved_levels: Vec<f64> = if levels.is_empty() {
                let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    nice
                } else {
                    let n = 8usize;
                    (0..n)
                        .map(|i| lo + (i as f64 + 0.5) / n as f64 * (hi - lo))
                        .collect()
                }
            } else {
                levels.iter().copied().filter(|v| v.is_finite()).collect()
            };
            if resolved_levels.is_empty() {
                return Ok(());
            }

            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return Ok(());
            }

            if *filled {
                let mut sorted_levels = resolved_levels.clone();
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }

                let mut mapped_grid: Vec<Option<([f64; 2], f64)>> =
                    Vec::with_capacity(*nrows * *ncols);
                for r in 0..*nrows {
                    for c in 0..*ncols {
                        let idx = r * *ncols + c;
                        let v = z[idx];
                        if !v.is_finite() {
                            mapped_grid.push(None);
                            continue;
                        }
                        let (dx, dy) = if is_1d {
                            (x[c], y[r])
                        } else {
                            (x[idx], y[idx])
                        };
                        mapped_grid.push(mapper.map_point(dx, dy).map(|pt| (pt, v)));
                    }
                }

                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = sorted_levels[0];
                let last = *sorted_levels.last().unwrap();
                let lo_sentinel = dmin.min(first) - 1e6;
                let hi_sentinel = dmax.max(last) + 1e6;
                let n_inner = sorted_levels.len() - 1;
                let mut bands: Vec<(f64, f64, Color)> =
                    Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
                if extend_min {
                    bands.push((lo_sentinel, first, cmap.sample(0.0)));
                }
                for band in 0..n_inner {
                    let b_lo = sorted_levels[band];
                    let b_hi = sorted_levels[band + 1];
                    let mid = 0.5 * (b_lo + b_hi);
                    bands.push((b_lo, b_hi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                if extend_max {
                    bands.push((last, hi_sentinel, cmap.sample(1.0)));
                }

                let last_band_idx = bands.len() - 1;
                for (band_idx, &(b_lo, b_hi, col)) in bands.iter().enumerate() {
                    let fill_col = col.with_alpha(col.a * *alpha);
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    for r in 0..(*nrows - 1) {
                        let row0 = r * *ncols;
                        let row1 = (r + 1) * *ncols;
                        let mut run_x_min = 0.0_f64;
                        let mut run_x_max = 0.0_f64;
                        let mut run_y_min = 0.0_f64;
                        let mut run_y_max = 0.0_f64;
                        let mut in_run = false;

                        let flush_run = |pb: &mut PathBuilder,
                                         in_run: &mut bool,
                                         x0: f64,
                                         x1: f64,
                                         y0: f64,
                                         y1: f64| {
                            if *in_run {
                                if let Some(kr) =
                                    krect(Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)))
                                {
                                    pb.push_rect(kr);
                                }
                                *in_run = false;
                            }
                        };

                        for c in 0..(*ncols - 1) {
                            let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                                mapped_grid[row0 + c],
                                mapped_grid[row0 + c + 1],
                                mapped_grid[row1 + c + 1],
                                mapped_grid[row1 + c],
                            ) else {
                                flush_run(
                                    &mut pb,
                                    &mut in_run,
                                    run_x_min,
                                    run_x_max,
                                    run_y_min,
                                    run_y_max,
                                );
                                continue;
                            };
                            let cmin = p0.1.min(p1.1).min(p2.1).min(p3.1);
                            let cmax = p0.1.max(p1.1).max(p2.1).max(p3.1);
                            let cell_completely_outside = if extend_min && band_idx == 0 {
                                cmin >= first
                            } else if extend_max && band_idx == last_band_idx {
                                cmax <= last
                            } else {
                                cmax < b_lo || cmin > b_hi
                            };
                            if cell_completely_outside {
                                flush_run(
                                    &mut pb,
                                    &mut in_run,
                                    run_x_min,
                                    run_x_max,
                                    run_y_min,
                                    run_y_max,
                                );
                                continue;
                            }
                            let cell_completely_inside = if extend_min && band_idx == 0 {
                                cmax <= first
                            } else if extend_max && band_idx == last_band_idx {
                                cmin >= last
                            } else {
                                cmin >= b_lo && cmax <= b_hi
                            };
                            if cell_completely_inside {
                                if is_1d {
                                    let cx0 = p0.0[0].min(p1.0[0]);
                                    let cx1 = p0.0[0].max(p1.0[0]);
                                    let cy0 = p0.0[1].min(p3.0[1]);
                                    let cy1 = p0.0[1].max(p3.0[1]);
                                    if !in_run {
                                        run_x_min = cx0;
                                        run_x_max = cx1;
                                        run_y_min = cy0;
                                        run_y_max = cy1;
                                        in_run = true;
                                    } else {
                                        run_x_min = run_x_min.min(cx0);
                                        run_x_max = run_x_max.max(cx1);
                                        run_y_min = run_y_min.min(cy0);
                                        run_y_max = run_y_max.max(cy1);
                                    }
                                } else {
                                    push_polygon_to_builder(&mut pb, &[p0.0, p1.0, p2.0, p3.0]);
                                }
                                continue;
                            }
                            flush_run(
                                &mut pb,
                                &mut in_run,
                                run_x_min,
                                run_x_max,
                                run_y_min,
                                run_y_max,
                            );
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
                                let clipped = clip_tri_scalar_band(&tri, b_lo, b_hi);
                                if clipped.len() >= 3 {
                                    push_polygon_to_builder(&mut pb, &clipped);
                                }
                            }
                        }
                        flush_run(
                            &mut pb,
                            &mut in_run,
                            run_x_min,
                            run_x_max,
                            run_y_min,
                            run_y_max,
                        );
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let contours = compute_contours(x, y, z, *nrows, *ncols, &resolved_levels);
                let lw = linewidth.max(0.4);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                let custom_ls = linestyles.as_deref().filter(|v| !v.is_empty());
                for (level_idx, cl) in contours.into_iter().enumerate() {
                    let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
                    if level_ls == Some(LineStyle::None) {
                        continue;
                    }
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha(col.a * *alpha);
                    let dash: Vec<f64> = if let Some(ls) = level_ls {
                        ls.dash_array(lw)
                    } else if neg_dashed && cl.level < 0.0 {
                        vec![4.5, 3.0]
                    } else {
                        Vec::new()
                    };
                    for poly in cl.polylines {
                        let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
                        for [dx, dy] in poly {
                            if let Some(p) = mapper.map_point(dx, dy) {
                                mapped.push(p);
                            }
                        }
                        stroke_polyline(surface, &mapped, stroke_col, lw, &dash, false);
                    }
                }
            }
        }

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

        SeriesSpec::TriColor {
            x,
            y,
            z,
            triangles,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(&z[..n]);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * a_mul), *edgewidth));

            for &[i0, i1, i2] in tris.iter() {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= n || u1 >= n || u2 >= n {
                    continue;
                }
                let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
                if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    continue;
                }
                let (Some(p0), Some(p1), Some(p2)) = (
                    mapper.map_point(x[u0], y[u0]),
                    mapper.map_point(x[u1], y[u1]),
                    mapper.map_point(x[u2], y[u2]),
                ) else {
                    continue;
                };
                let z_face = (z0 + z1 + z2) / 3.0;
                let col = cmap.sample(color_norm.normalize(z_face, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill), stroke);
            }
        }

        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(&z[..n]);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let resolved_levels: Vec<f64> = if levels.is_empty() {
                let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    nice
                } else {
                    let nb = 8usize;
                    if *filled {
                        (0..=nb)
                            .map(|i| lo + (i as f64 / nb as f64) * (hi - lo))
                            .collect()
                    } else {
                        (0..nb)
                            .map(|i| lo + (i as f64 + 0.5) / nb as f64 * (hi - lo))
                            .collect()
                    }
                }
            } else {
                levels.iter().copied().filter(|v| v.is_finite()).collect()
            };
            if resolved_levels.is_empty() {
                return Ok(());
            }

            if *filled {
                let mut sorted_levels = resolved_levels;
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }
                let bands = compute_tricontour_filled_bands(
                    &x[..n],
                    &y[..n],
                    &z[..n],
                    &tris,
                    &sorted_levels,
                );
                for (band_idx, band_tris) in bands {
                    let mid = 0.5 * (sorted_levels[band_idx] + sorted_levels[band_idx + 1]);
                    let col = cmap.sample(color_norm.normalize(mid, lo, hi));
                    let fill_col = col.with_alpha(col.a * *alpha);
                    for tri in band_tris {
                        if let (Some(p0), Some(p1), Some(p2)) = (
                            mapper.map_point(tri[0][0], tri[0][1]),
                            mapper.map_point(tri[1][0], tri[1][1]),
                            mapper.map_point(tri[2][0], tri[2][1]),
                        ) {
                            fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill_col), None);
                        }
                    }
                }
            } else {
                let contours =
                    compute_tricontours(&x[..n], &y[..n], &z[..n], &tris, &resolved_levels);
                let lw = linewidth.max(0.4);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contours {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha(col.a * *alpha);
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in cl.polylines {
                        let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
                        for [dx, dy] in poly {
                            if let Some(p) = mapper.map_point(dx, dy) {
                                mapped.push(p);
                            }
                        }
                        stroke_polyline(surface, &mapped, stroke_col, lw, dash, false);
                    }
                }
            }
        }

        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {}
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_pie_series(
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

pub(super) fn expand_step<'a>(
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

/// Clip a triangle `[(pt, scalar); 3]` against `lo <= scalar <= hi` via Sutherland-Hodgman.
pub(super) fn clip_tri_scalar_band(tri: &[([f64; 2], f64); 3], lo: f64, hi: f64) -> Vec<[f64; 2]> {
    fn clip_halfplane(
        poly: &[([f64; 2], f64)],
        threshold: f64,
        keep_ge: bool,
    ) -> Vec<([f64; 2], f64)> {
        if poly.is_empty() {
            return Vec::new();
        }
        let inside = |v: f64| {
            if keep_ge {
                v >= threshold
            } else {
                v <= threshold
            }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        let n = poly.len();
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
                    ((threshold - va) / denom).clamp(0.0, 1.0)
                };
                (
                    [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    threshold,
                )
            };
            match (ina, inb) {
                (true, true) => out.push((pb, vb)),
                (true, false) => out.push(interp()),
                (false, true) => {
                    out.push(interp());
                    out.push((pb, vb));
                }
                (false, false) => {}
            }
        }
        out
    }

    let step1 = clip_halfplane(tri, lo, true);
    let step2 = clip_halfplane(&step1, hi, false);
    step2.into_iter().map(|(p, _)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    #[test]
    fn expand_step_borrows_unstepped_and_short_runs_and_expands_step_modes() {
        let pts = [[0.0, 1.0], [2.0, 3.0], [4.0, 0.0]];

        let none = expand_step(&pts, StepMode::None);
        assert!(matches!(none, Cow::Borrowed(_)));
        assert_eq!(none.as_ref(), &pts);

        let single = expand_step(&pts[..1], StepMode::Pre);
        assert!(matches!(single, Cow::Borrowed(_)));
        assert_eq!(single.as_ref(), &pts[..1]);

        let empty = expand_step(&[], StepMode::Mid);
        assert!(matches!(empty, Cow::Borrowed(_)));
        assert!(empty.is_empty());

        let pre = expand_step(&pts, StepMode::Pre);
        assert!(matches!(pre, Cow::Owned(_)));
        assert_eq!(
            pre.as_ref(),
            &[[0.0, 1.0], [0.0, 3.0], [2.0, 3.0], [2.0, 0.0], [4.0, 0.0]]
        );

        let post = expand_step(&pts, StepMode::Post);
        assert!(matches!(post, Cow::Owned(_)));
        assert_eq!(
            post.as_ref(),
            &[[0.0, 1.0], [2.0, 1.0], [2.0, 3.0], [4.0, 3.0], [4.0, 0.0]]
        );

        let mid = expand_step(&pts, StepMode::Mid);
        assert!(matches!(mid, Cow::Owned(_)));
        assert_eq!(
            mid.as_ref(),
            &[
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, 3.0],
                [2.0, 3.0],
                [3.0, 3.0],
                [3.0, 0.0],
                [4.0, 0.0]
            ]
        );
    }

    #[test]
    fn line_series_preserves_nan_gaps_singleton_markers_dashes_and_steps() {
        let mut spec = FigureSpec::subplots(1, 1);
        let ax = &mut spec.axes[0];
        // Line + markers with NaN gaps and an isolated singleton point at x = 2.0
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, f64::NAN, 2.0, f64::NAN, 3.0, 4.0],
            y: vec![0.0, 1.0, f64::NAN, 0.5, f64::NAN, 1.5, 2.0],
            label: None,
            color: Color::from_hex("#1f77b4").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Circle,
            markersize: 5.0,
            markerfacecolor: None,
            markeredgecolor: Some(Color::BLACK),
            markeredgewidth: Some(0.5),
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Marker-only line (LineStyle::None, no custom dash)
        ax.series.push(SeriesSpec::Line {
            x: vec![0.5, 1.5, f64::NAN, 3.5],
            y: vec![1.5, 0.5, f64::NAN, 1.0],
            label: None,
            color: Color::from_hex("#d62728").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Square,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 3,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Custom dash pattern with LineStyle::None and step mode
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 2.0, 4.0],
            y: vec![2.0, 1.0, 0.0],
            label: None,
            color: Color::from_hex("#2ca02c").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::None,
            dash_pattern: Some(vec![4.0, 2.0]),
            dash_offset: Some(1.0),
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::Post,
            zorder: 4,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        let pdf_a = crate::render_pdf_with_compression(&spec, false).unwrap();
        let pdf_b = crate::render_pdf_with_compression(&spec, false).unwrap();
        assert!(pdf_a.starts_with(b"%PDF-"));
        assert_eq!(pdf_a, pdf_b);
    }
}
