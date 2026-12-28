//! Bar, histogram, box plot, and violin plot rendering for PDF.

use super::super::axes_2d::DataMapper2D;
use super::super::prelude::*;
use super::super::primitives::*;
use super::Series2DContext;

/// Map a bar/histogram baseline value onto an axis, falling back to the plot-box
/// origin edge when baseline `0.0` cannot be represented on a logarithmic axis.
fn map_val_with_log_base_fallback(v: f64, mapper: &DataMapper2D<'_>, is_x: bool) -> Option<f64> {
    let mapped = if is_x {
        mapper.map_x(v)
    } else {
        mapper.map_y(v)
    };
    if mapped.is_some() {
        return mapped;
    }
    if v == 0.0 {
        Some(if is_x {
            if mapper.invert_x {
                mapper.plot_box.right()
            } else {
                mapper.plot_box.x
            }
        } else if mapper.invert_y {
            mapper.plot_box.y
        } else {
            mapper.plot_box.bottom()
        })
    } else {
        None
    }
}

pub(super) fn render(
    surface: &mut Surface<'_>,
    ctx: &Series2DContext<'_, '_>,
    series: &SeriesSpec,
) -> Result<(), PdfError> {
    let Series2DContext {
        mapper,
        axes_hatch,
        theme,
        ..
    } = *ctx;
    match series {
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
                let (Some(cx0), Some(cy0), Some(cx1), Some(cy1)) = (if *horizontal {
                    (
                        map_val_with_log_base_fallback(b, mapper, true),
                        mapper.map_y(pos - half_w),
                        mapper.map_x(b + h),
                        mapper.map_y(pos + half_w),
                    )
                } else {
                    (
                        mapper.map_x(pos - half_w),
                        map_val_with_log_base_fallback(b, mapper, false),
                        mapper.map_x(pos + half_w),
                        mapper.map_y(b + h),
                    )
                }) else {
                    continue;
                };
                let rx = cx0.min(cx1);
                let ry = cy0.min(cy1);
                let rw = (cx0 - cx1).abs();
                let rh = (cy0 - cy1).abs();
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
                let (Some(cx0), Some(cy0), Some(cx1), Some(cy1)) = (if *horizontal {
                    (
                        map_val_with_log_base_fallback(0.0, mapper, true),
                        mapper.map_y(e0),
                        mapper.map_x(count),
                        mapper.map_y(e1),
                    )
                } else {
                    (
                        mapper.map_x(e0),
                        map_val_with_log_base_fallback(0.0, mapper, false),
                        mapper.map_x(e1),
                        mapper.map_y(count),
                    )
                }) else {
                    continue;
                };
                let rx = cx0.min(cx1);
                let ry = cy0.min(cy1);
                let rw = (cx0 - cx1).abs();
                let rh = (cy0 - cy1).abs();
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

        _ => unreachable!("non-distribution series routed to distributions::render"),
    }
    Ok(())
}
