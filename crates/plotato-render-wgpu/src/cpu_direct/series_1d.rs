//! Direct CPU rasterization of 1D series: lines, scatter, bars, histograms, fills, errorbars.

use plotato_core::{
    BoxGroupData, FigureSpec, SeriesSpec, StepMode, ViolinGroupData, ViolinSide, compute_box_stats,
    compute_histogram, compute_violin_stats,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::WgpuError;

use super::DENSE_BEVEL_THRESHOLD;
use super::hatch::{
    fill_path_with_hatch, fill_rect_with_hatch, resolve_hatch, resolve_hatch_color,
};
use super::primitives::{
    DirectMapper, MarkerStamp, blit_stamped_markers, draw_marker_px, fill_and_stroke_rect_px,
    make_stroke_custom, resolve_vmin_vmax, solid_paint, stroke_segment,
};
use super::series_2d::{
    render_contour_direct, render_geo_raster_rgba_direct, render_image_direct,
    render_quadmesh_direct,
};

/// Exact screen-space min/max pixel-column decimation for dense monotonic-X finite lines.
///
/// Reduces e.g. 100,000 points over a 400 px plot box to <= 1,600 vertices (first, min, max,
/// last per pixel column) while preserving every single vertical spike pixel-for-pixel,
/// including spikes within `stroke_pad_px` (`0.5 * lw_px + 2 px`) outside the left/right
/// plot edges whose thick stroke ink still overlaps the clipped plot box.
fn try_build_minmax_decimated_path(
    xs_px: &[f32],
    ys_px: &[f32],
    pb_x_px: f32,
    pb_w_px: f32,
    stroke_pad_px: f32,
) -> Option<Path> {
    let n = xs_px.len();
    if !pb_w_px.is_finite() || pb_w_px <= 0.0 || !stroke_pad_px.is_finite() {
        return None;
    }
    let pad = stroke_pad_px.max(2.0);
    let band_left = pb_x_px - pad;
    let band_right = pb_x_px + pb_w_px + pad;
    let band_w = band_right - band_left;
    let num_buckets = (band_w.ceil() as usize).max(1);
    if n <= 2 * num_buckets || !band_w.is_finite() || band_w <= 0.0 {
        return None;
    }

    let mut non_dec = true;
    let mut non_inc = true;
    let mut prev_x = xs_px[0];
    if !prev_x.is_finite() || !ys_px[0].is_finite() {
        return None;
    }
    for (&xi, &yi) in xs_px[1..].iter().zip(&ys_px[1..]) {
        if !xi.is_finite() || !yi.is_finite() {
            return None;
        }
        if xi < prev_x {
            non_dec = false;
        }
        if xi > prev_x {
            non_inc = false;
        }
        if !non_dec && !non_inc {
            return None;
        }
        prev_x = xi;
    }

    #[derive(Clone, Copy)]
    struct Bucket {
        first: (f32, f32),
        min_y: (f32, f32),
        max_y: (f32, f32),
        last: (f32, f32),
        min_idx: usize,
        max_idx: usize,
        count: u32,
    }

    let mut buckets = vec![
        Bucket {
            first: (0.0, 0.0),
            min_y: (0.0, 0.0),
            max_y: (0.0, 0.0),
            last: (0.0, 0.0),
            min_idx: 0,
            max_idx: 0,
            count: 0,
        };
        num_buckets
    ];

    let inv_col_w = (num_buckets as f32) / band_w;
    let max_col = num_buckets - 1;
    let mut left_anchor: Option<(f32, f32)> = None;
    let mut right_anchor: Option<(f32, f32)> = None;

    for (i, (&px, &py)) in xs_px.iter().zip(ys_px.iter()).enumerate() {
        if px < band_left {
            if non_dec || left_anchor.is_none() {
                left_anchor = Some((px, py));
            }
        } else if px > band_right {
            if !non_dec || right_anchor.is_none() {
                right_anchor = Some((px, py));
            }
        } else {
            let col = (((px - band_left).max(0.0) * inv_col_w) as usize).min(max_col);
            let b = &mut buckets[col];
            if b.count == 0 {
                b.first = (px, py);
                b.min_y = (px, py);
                b.max_y = (px, py);
                b.last = (px, py);
                b.min_idx = i;
                b.max_idx = i;
                b.count = 1;
            } else {
                if py < b.min_y.1 {
                    b.min_y = (px, py);
                    b.min_idx = i;
                }
                if py > b.max_y.1 {
                    b.max_y = (px, py);
                    b.max_idx = i;
                }
                b.last = (px, py);
                b.count += 1;
            }
        }
    }

    let mut pb = PathBuilder::new();
    let mut started = false;
    let mut last_emitted: Option<(f32, f32)> = None;
    let mut emit = |pt: (f32, f32)| {
        if let Some((lx, ly)) = last_emitted
            && (pt.0 - lx).abs() < 1e-4
            && (pt.1 - ly).abs() < 1e-4
        {
            return;
        }
        if !started {
            pb.move_to(pt.0, pt.1);
            started = true;
        } else {
            pb.line_to(pt.0, pt.1);
        }
        last_emitted = Some(pt);
    };

    if non_dec {
        if let Some(p) = left_anchor {
            emit(p);
        }
        for b in &buckets {
            if b.count == 0 {
                continue;
            }
            emit(b.first);
            if b.count > 1 {
                if b.min_idx <= b.max_idx {
                    emit(b.min_y);
                    emit(b.max_y);
                } else {
                    emit(b.max_y);
                    emit(b.min_y);
                }
                emit(b.last);
            }
        }
        if let Some(p) = right_anchor {
            emit(p);
        }
    } else {
        if let Some(p) = right_anchor {
            emit(p);
        }
        for b in buckets.iter().rev() {
            if b.count == 0 {
                continue;
            }
            emit(b.first);
            if b.count > 1 {
                if b.min_idx <= b.max_idx {
                    emit(b.min_y);
                    emit(b.max_y);
                } else {
                    emit(b.max_y);
                    emit(b.min_y);
                }
                emit(b.last);
            }
        }
        if let Some(p) = left_anchor {
            emit(p);
        }
    }

    if started { pb.finish() } else { None }
}

#[allow(clippy::too_many_arguments)]
fn render_line_direct(
    pixmap: &mut Pixmap,
    x: &[f64],
    y: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    capstyle: Option<plotato_style::LineCap>,
    marker: MarkerShape,
    markersize: f64,
    markerfacecolor: Option<Color>,
    markeredgecolor: Option<Color>,
    markeredgewidth: Option<f64>,
    alpha: f32,
    step: StepMode,
    mapper: &DirectMapper<'_>,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let (xs_px, ys_px) = mapper.project_soa_px(x, y, n);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && eff_alpha > 0.0 {
        let lw_px = (linewidth as f32) * scale;
        let stroke_pad_px = (0.5 * lw_px + 2.0).max(2.0);
        let mut decimated_path = None;
        if decimate_lines
            && step == StepMode::None
            && linestyle == LineStyle::Solid
            && !has_custom_dash
        {
            decimated_path = try_build_minmax_decimated_path(
                &xs_px,
                &ys_px,
                clip_box_px.0,
                clip_box_px.2 - clip_box_px.0,
                stroke_pad_px,
            );
        }

        let built_path = if let Some(path) = decimated_path {
            Some(path)
        } else {
            let mut pb = PathBuilder::new();
            let mut has_segments = false;
            let mut prev_pt: Option<(f32, f32)> = None;
            let mut pending_pt: Option<(f32, f32)> = None;
            let mut seg_len = 0usize;
            let mut seg_start: (f32, f32) = (0.0, 0.0);
            let thin_tol = if decimate_lines
                && step == StepMode::None
                && linestyle == LineStyle::Solid
                && !has_custom_dash
                && n > 4_000
            {
                0.35_f32
            } else {
                0.0_f32
            };

            match step {
                StepMode::None => {
                    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
                        if px.is_finite() && py.is_finite() {
                            if let Some((ax, ay)) = prev_pt {
                                if thin_tol > 0.0 && (px - ax).abs() + (py - ay).abs() < thin_tol {
                                    // Preserve the latest skipped endpoint so short runs (e.g.
                                    // 2-point NaN-separated strokes) and run endings are never dropped.
                                    pending_pt = Some((px, py));
                                    continue;
                                }
                                if seg_len == 1 {
                                    pb.move_to(seg_start.0, seg_start.1);
                                }
                                pb.line_to(px, py);
                                has_segments = true;
                                seg_len += 1;
                                prev_pt = Some((px, py));
                                pending_pt = None;
                            } else {
                                seg_start = (px, py);
                                seg_len = 1;
                                prev_pt = Some((px, py));
                                pending_pt = None;
                            }
                        } else {
                            if let Some((ex, ey)) = pending_pt.take() {
                                if seg_len == 1 {
                                    pb.move_to(seg_start.0, seg_start.1);
                                }
                                pb.line_to(ex, ey);
                                has_segments = true;
                            }
                            prev_pt = None;
                            seg_len = 0;
                        }
                    }
                    if let Some((ex, ey)) = pending_pt.take() {
                        if seg_len == 1 {
                            pb.move_to(seg_start.0, seg_start.1);
                        }
                        pb.line_to(ex, ey);
                        has_segments = true;
                    }
                }
                StepMode::Pre | StepMode::Post | StepMode::Mid => {
                    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
                        if px.is_finite() && py.is_finite() {
                            if let Some((ax, ay)) = prev_pt {
                                if seg_len == 1 {
                                    pb.move_to(seg_start.0, seg_start.1);
                                }
                                match step {
                                    StepMode::Pre => {
                                        pb.line_to(ax, py);
                                        pb.line_to(px, py);
                                    }
                                    StepMode::Post => {
                                        pb.line_to(px, ay);
                                        pb.line_to(px, py);
                                    }
                                    StepMode::Mid => {
                                        let mx = 0.5 * (ax + px);
                                        pb.line_to(mx, ay);
                                        pb.line_to(mx, py);
                                        pb.line_to(px, py);
                                    }
                                    StepMode::None => unreachable!(),
                                }
                                has_segments = true;
                                seg_len += 1;
                                prev_pt = Some((px, py));
                            } else {
                                seg_start = (px, py);
                                seg_len = 1;
                                prev_pt = Some((px, py));
                            }
                        } else {
                            prev_pt = None;
                            seg_len = 0;
                        }
                    }
                }
            }

            if has_segments { pb.finish() } else { None }
        };

        if let Some(path) = built_path {
            let paint = solid_paint(color, alpha, true);
            let join = if n >= DENSE_BEVEL_THRESHOLD && step == StepMode::None {
                LineJoin::Bevel
            } else {
                LineJoin::Round
            };
            let is_dashed = has_custom_dash || !linestyle.dash_array(linewidth).is_empty();
            let skia_cap = match capstyle {
                Some(plotato_style::LineCap::Butt) => LineCap::Butt,
                Some(plotato_style::LineCap::Round) => LineCap::Round,
                Some(plotato_style::LineCap::Square) => LineCap::Square,
                None if is_dashed => LineCap::Butt,
                None => LineCap::Round,
            };
            let stroke = make_stroke_custom(
                (linewidth as f32) * scale,
                skia_cap,
                join,
                linestyle,
                linewidth,
                dash_pattern,
                dash_offset,
                scale,
            );
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(clip_mask),
            );
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let mfc = markerfacecolor.unwrap_or(color);
        let mec = markeredgecolor;
        let mew_pt = markeredgewidth
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
        let size_px = (markersize as f32) * scale;
        let mew_px = (mew_pt as f32) * scale;

        if n >= 8
            && let Some(stamp) = MarkerStamp::build(marker, size_px, mfc, mec, mew_px, alpha)
        {
            blit_stamped_markers(pixmap, &stamp, &xs_px, &ys_px, clip_box_px, clip_mask);
        } else {
            for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
                if px.is_finite() && py.is_finite() {
                    draw_marker_px(
                        pixmap,
                        marker,
                        px,
                        py,
                        size_px,
                        mfc,
                        mec,
                        mew_px,
                        alpha,
                        Some(clip_mask),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_scatter_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let (xs_px, ys_px) = mapper.project_soa_px(x, y, n);
    let default_area = theme.marker_size * theme.marker_size;
    let edgewidth_px = (edgewidth as f32) * scale;

    // Fast path: uniform-size, uniform-color scatter uses a single pre-rendered marker stamp.
    if c_values.is_none() && sizes.len() <= 1 {
        let area = sizes.first().copied().unwrap_or(default_area);
        if !area.is_finite() || area <= 0.0 {
            return Ok(());
        }
        let diam_px = (area.sqrt() as f32) * scale;
        if let Some(stamp) =
            MarkerStamp::build(marker, diam_px, color, edgecolor, edgewidth_px, alpha)
        {
            blit_stamped_markers(pixmap, &stamp, &xs_px, &ys_px, clip_box_px, clip_mask);
            return Ok(());
        }
    }

    let cmap_ctx = if let Some(cv) = c_values {
        let cmap_name = colormap.unwrap_or(&theme.cmap_sequential);
        let cmap = spec
            .resolve_colormap(cmap_name)
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    for i in 0..n {
        let px = xs_px[i];
        let py = ys_px[i];
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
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
        let diam_px = (area.sqrt() as f32) * scale;
        let pt_color = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(mapper.color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        draw_marker_px(
            pixmap,
            marker,
            px,
            py,
            diam_px,
            pt_color,
            edgecolor,
            edgewidth_px,
            alpha,
            Some(clip_mask),
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_bar_direct(
    pixmap: &mut Pixmap,
    positions: &[f64],
    heights: &[f64],
    bottoms: Option<&[f64]>,
    width: f64,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) {
    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth_px = (edgewidth as f32) * scale;
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x_px(pos - half_w),
                mapper.map_val_with_log_base_fallback_px(b, false),
                mapper.map_x_px(pos + half_w),
                mapper.map_y_px(b + h),
            )
        } else {
            (
                mapper.map_val_with_log_base_fallback_px(b, true),
                mapper.map_y_px(pos - half_w),
                mapper.map_x_px(b + h),
                mapper.map_y_px(pos + half_w),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        if hatch.is_none() {
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                edgecolor,
                edgewidth_px,
                alpha,
                true,
                Some(clip_mask),
            );
        } else {
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                None,
                0.0,
                alpha,
                true,
                Some(clip_mask),
            );
            fill_rect_with_hatch(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                hatch,
                hatch_col,
                alpha,
                scale,
                Some(clip_mask),
            );
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                Color::TRANSPARENT,
                0.0,
                edgecolor,
                edgewidth_px,
                alpha,
                true,
                Some(clip_mask),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_histogram_direct(
    pixmap: &mut Pixmap,
    values: &[f64],
    bins: usize,
    range: Option<(f64, f64)>,
    density: bool,
    cumulative: bool,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth_px = (theme.patch_linewidth as f32) * scale;
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);

    for (i, &c) in hist.counts.iter().enumerate() {
        let e0 = hist.edges[i];
        let e1 = hist.edges[i + 1];
        if !e0.is_finite() || !e1.is_finite() || !c.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x_px(e0),
                mapper.map_val_with_log_base_fallback_px(0.0, false),
                mapper.map_x_px(e1),
                mapper.map_y_px(c),
            )
        } else {
            (
                mapper.map_val_with_log_base_fallback_px(0.0, true),
                mapper.map_y_px(e0),
                mapper.map_x_px(c),
                mapper.map_y_px(e1),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        if hatch.is_none() {
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                edgecolor,
                edgewidth_px,
                alpha,
                true,
                Some(clip_mask),
            );
        } else {
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                None,
                0.0,
                alpha,
                true,
                Some(clip_mask),
            );
            fill_rect_with_hatch(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                hatch,
                hatch_col,
                alpha,
                scale,
                Some(clip_mask),
            );
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                Color::TRANSPARENT,
                0.0,
                edgecolor,
                edgewidth_px,
                alpha,
                true,
                Some(clip_mask),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_boxplot_direct(
    pixmap: &mut Pixmap,
    groups: &[BoxGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    show_fliers: bool,
    show_means: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) {
    let hw = 0.5 * width.abs();
    let cw = 0.25 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let stroke_px = (stroke_w as f32) * scale;
    let median_px = ((stroke_w * 1.8).max(1.3) as f32) * scale;
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, Some(edgecolor), theme);
    let base_stroke = Stroke {
        width: stroke_px,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let median_stroke = Stroke {
        width: median_px,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_box_stats(&group.values);
        let map_pv = |p: f64, v: f64| -> Option<(f32, f32)> {
            if horizontal {
                mapper.map_point_px(v, p)
            } else {
                mapper.map_point_px(p, v)
            }
        };

        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.min_whisker), map_pv(pos, stats.q1))
        {
            stroke_segment(
                pixmap,
                x0,
                y0,
                x1,
                y1,
                edgecolor,
                alpha,
                &base_stroke,
                Some(clip_mask),
            );
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.q3), map_pv(pos, stats.max_whisker))
        {
            stroke_segment(
                pixmap,
                x0,
                y0,
                x1,
                y1,
                edgecolor,
                alpha,
                &base_stroke,
                Some(clip_mask),
            );
        }
        for &wval in &[stats.min_whisker, stats.max_whisker] {
            if let (Some((x0, y0)), Some((x1, y1))) =
                (map_pv(pos - cw, wval), map_pv(pos + cw, wval))
            {
                stroke_segment(
                    pixmap,
                    x0,
                    y0,
                    x1,
                    y1,
                    edgecolor,
                    alpha,
                    &base_stroke,
                    Some(clip_mask),
                );
            }
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos - hw, stats.q1), map_pv(pos + hw, stats.q3))
        {
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs();
            let rh = (y1 - y0).abs();
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                None,
                0.0,
                alpha,
                true,
                Some(clip_mask),
            );
            if !hatch.is_none() {
                fill_rect_with_hatch(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    hatch,
                    hatch_col,
                    alpha,
                    scale,
                    Some(clip_mask),
                );
            }
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                Color::TRANSPARENT,
                0.0,
                Some(edgecolor),
                stroke_px,
                alpha,
                true,
                Some(clip_mask),
            );
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (
            map_pv(pos - hw, stats.median),
            map_pv(pos + hw, stats.median),
        ) {
            stroke_segment(
                pixmap,
                x0,
                y0,
                x1,
                y1,
                edgecolor,
                alpha,
                &median_stroke,
                Some(clip_mask),
            );
        }
        if show_means && let Some((mx, my)) = map_pv(pos, stats.mean) {
            draw_marker_px(
                pixmap,
                MarkerShape::Diamond,
                mx,
                my,
                ((theme.marker_size * 1.15).max(4.5) as f32) * scale,
                Color::WHITE,
                Some(edgecolor),
                stroke_px,
                alpha,
                Some(clip_mask),
            );
        }
        if show_fliers {
            for &flier in &stats.fliers {
                if let Some((fx, fy)) = map_pv(pos, flier) {
                    draw_marker_px(
                        pixmap,
                        MarkerShape::Circle,
                        fx,
                        fy,
                        3.5 * scale,
                        Color::TRANSPARENT,
                        Some(edgecolor),
                        stroke_px,
                        alpha,
                        Some(clip_mask),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_violinplot_direct(
    pixmap: &mut Pixmap,
    groups: &[ViolinGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    side: ViolinSide,
    show_box: bool,
    show_median: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) {
    let hw = 0.5 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let stroke_px = (stroke_w as f32) * scale;
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edge_alpha = (edgecolor.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, Some(edgecolor), theme);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_violin_stats(&group.values, 64);
        if stats.grid.is_empty() || stats.grid.len() != stats.density.len() {
            continue;
        }
        let max_d = stats.density.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 0.0 || !max_d.is_finite() {
            continue;
        }

        let map_pv = |p: f64, v: f64| -> Option<(f32, f32)> {
            if horizontal {
                mapper.map_point_px(v, p)
            } else {
                mapper.map_point_px(p, v)
            }
        };

        let mut pts = Vec::with_capacity(stats.grid.len() * 2);
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()) {
            let off_hi = match side {
                ViolinSide::Low => 0.0,
                ViolinSide::Both | ViolinSide::High => (d / max_d) * hw,
            };
            if let Some(pt) = map_pv(pos + off_hi, g) {
                pts.push(pt);
            }
        }
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()).rev() {
            let off_lo = match side {
                ViolinSide::High => 0.0,
                ViolinSide::Both | ViolinSide::Low => (d / max_d) * hw,
            };
            if let Some(pt) = map_pv(pos - off_lo, g) {
                pts.push(pt);
            }
        }

        if pts.len() >= 3 {
            let mut pb = PathBuilder::new();
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
            if let Some(path) = pb.finish() {
                if fill_alpha > 0.0 {
                    let paint = solid_paint(color, alpha, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
                if !hatch.is_none() {
                    fill_path_with_hatch(
                        pixmap,
                        &path,
                        hatch,
                        hatch_col,
                        alpha,
                        scale,
                        Some(clip_mask),
                    );
                }
                if edge_alpha > 0.0 && stroke_px > 0.0 {
                    let paint = solid_paint(edgecolor, alpha, true);
                    let stroke = Stroke {
                        width: stroke_px,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(
                        &path,
                        &paint,
                        &stroke,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
            }
        }

        let bs = &stats.box_stats;
        let inner_hw = hw * 0.14;
        let (box_lo, box_hi, center_pos) = match side {
            ViolinSide::Both => (pos - inner_hw, pos + inner_hw, pos),
            ViolinSide::Low => (pos - inner_hw, pos, pos - 0.5 * inner_hw),
            ViolinSide::High => (pos, pos + inner_hw, pos + 0.5 * inner_hw),
        };
        if show_box {
            if let (Some((x0, y0)), Some((x1, y1))) = (
                map_pv(center_pos, bs.min_whisker),
                map_pv(center_pos, bs.max_whisker),
            ) {
                let st = Stroke {
                    width: stroke_px,
                    line_cap: LineCap::Round,
                    ..Stroke::default()
                };
                stroke_segment(
                    pixmap,
                    x0,
                    y0,
                    x1,
                    y1,
                    edgecolor,
                    alpha,
                    &st,
                    Some(clip_mask),
                );
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(box_lo, bs.q1), map_pv(box_hi, bs.q3))
            {
                let (rx, ry, mut rw, mut rh) =
                    (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                let min_bar_px = 2.6 * scale;
                let (adj_rx, adj_ry) = if !horizontal && rw < min_bar_px {
                    let cx = rx + 0.5 * rw;
                    rw = min_bar_px;
                    (cx - 0.5 * rw, ry)
                } else if horizontal && rh < min_bar_px {
                    let cy = ry + 0.5 * rh;
                    rh = min_bar_px;
                    (rx, cy - 0.5 * rh)
                } else {
                    (rx, ry)
                };
                fill_and_stroke_rect_px(
                    pixmap,
                    adj_rx,
                    adj_ry,
                    rw,
                    rh,
                    edgecolor,
                    edge_alpha,
                    None,
                    0.0,
                    alpha,
                    true,
                    Some(clip_mask),
                );
            }
        }

        if show_median && let Some((mx, my)) = map_pv(center_pos, bs.median) {
            draw_marker_px(
                pixmap,
                MarkerShape::Circle,
                mx,
                my,
                3.6 * scale,
                Color::WHITE,
                Some(edgecolor),
                stroke_px,
                alpha,
                Some(clip_mask),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_fill_between_direct(
    pixmap: &mut Pixmap,
    x: &[f64],
    y1: &[f64],
    y2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth_px = (edgewidth as f32) * scale;
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);

    // SoA branchless projection for x, y1, y2
    let (xs_px, y1s_px) = mapper.project_soa_px(x, y1, n);
    let mut y2s_px = vec![0.0_f32; n];
    if let Some((origin, mul, offset)) = mapper.linear_y {
        for (dst, &yv) in y2s_px.iter_mut().zip(&y2[..n]) {
            *dst = ((yv - origin) * mul + offset) as f32;
        }
    } else {
        for (dst, &yv) in y2s_px.iter_mut().zip(&y2[..n]) {
            *dst = (mapper.map_y_pt(yv) * mapper.sy) as f32;
        }
    }

    let mut run_start: Option<usize> = None;
    let emit_run = |pixmap: &mut Pixmap, start: usize, end: usize| {
        if end.saturating_sub(start) < 2 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(xs_px[start], y1s_px[start]);
        for i in (start + 1)..end {
            pb.line_to(xs_px[i], y1s_px[i]);
        }
        for i in (start..end).rev() {
            pb.line_to(xs_px[i], y2s_px[i]);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            if fill_alpha > 0.0 {
                let paint = solid_paint(color, alpha, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
            if !hatch.is_none() {
                fill_path_with_hatch(
                    pixmap,
                    &path,
                    hatch,
                    hatch_col,
                    alpha,
                    scale,
                    Some(clip_mask),
                );
            }
            if let Some(ec) = edgecolor
                && edgewidth_px > 0.0
            {
                let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
                if stroke_a > 0.0 {
                    let paint = solid_paint(ec, alpha, true);
                    let stroke = Stroke {
                        width: edgewidth_px,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(
                        &path,
                        &paint,
                        &stroke,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
            }
        }
    };

    for i in 0..n {
        let valid = xs_px[i].is_finite() && y1s_px[i].is_finite() && y2s_px[i].is_finite();
        if valid {
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(s) = run_start.take() {
            emit_run(pixmap, s, i);
        }
    }
    if let Some(s) = run_start {
        emit_run(pixmap, s, n);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_errorbar_direct(
    pixmap: &mut Pixmap,
    x: &[f64],
    y: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    xerr_low: Option<&[f64]>,
    yerr_low: Option<&[f64]>,
    color: Color,
    ecolor: Option<Color>,
    linewidth: f64,
    elinewidth: Option<f64>,
    capsize: f64,
    capthick: Option<f64>,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let err_col = ecolor.unwrap_or(color);
    let err_alpha = (err_col.a * alpha).clamp(0.0, 1.0);
    let stem_lw = elinewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| linewidth.max(0.8));
    let cap_lw = capthick
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(stem_lw);
    let stem_lw_px = (stem_lw as f32) * scale;
    let cap_lw_px = (cap_lw as f32) * scale;
    let cap_px = (capsize as f32) * scale;

    if linewidth > 0.0 && eff_alpha > 0.0 {
        render_line_direct(
            pixmap,
            x,
            y,
            color,
            linewidth,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            alpha,
            StepMode::None,
            mapper,
            scale,
            clip_box_px,
            clip_mask,
            decimate_lines,
        );
    }

    if err_alpha > 0.0 {
        let mut stem_pb = PathBuilder::new();
        let mut cap_pb = PathBuilder::new();
        let mut has_stems = false;
        let mut has_caps = false;
        for i in 0..n {
            let Some((px, py)) = mapper.map_point_px(x[i], y[i]) else {
                continue;
            };
            let x_up = xerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let x_dn = match xerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => x_up,
            };
            if (x_up.is_some() || x_dn.is_some())
                && let (Some((x_lo, _)), Some((x_hi, _))) = (
                    mapper.map_point_px(x[i] - x_dn.unwrap_or(0.0), y[i]),
                    mapper.map_point_px(x[i] + x_up.unwrap_or(0.0), y[i]),
                )
            {
                if stem_lw_px > 0.0 {
                    stem_pb.move_to(x_lo, py);
                    stem_pb.line_to(x_hi, py);
                    has_stems = true;
                }
                if cap_px > 0.0 && cap_lw_px > 0.0 {
                    if x_dn.is_some() {
                        cap_pb.move_to(x_lo, py - cap_px);
                        cap_pb.line_to(x_lo, py + cap_px);
                        has_caps = true;
                    }
                    if x_up.is_some() {
                        cap_pb.move_to(x_hi, py - cap_px);
                        cap_pb.line_to(x_hi, py + cap_px);
                        has_caps = true;
                    }
                }
            }
            let y_up = yerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let y_dn = match yerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => y_up,
            };
            if (y_up.is_some() || y_dn.is_some())
                && let (Some((_, y_lo)), Some((_, y_hi))) = (
                    mapper.map_point_px(x[i], y[i] - y_dn.unwrap_or(0.0)),
                    mapper.map_point_px(x[i], y[i] + y_up.unwrap_or(0.0)),
                )
            {
                if stem_lw_px > 0.0 {
                    stem_pb.move_to(px, y_lo);
                    stem_pb.line_to(px, y_hi);
                    has_stems = true;
                }
                if cap_px > 0.0 && cap_lw_px > 0.0 {
                    if y_dn.is_some() {
                        cap_pb.move_to(px - cap_px, y_lo);
                        cap_pb.line_to(px + cap_px, y_lo);
                        has_caps = true;
                    }
                    if y_up.is_some() {
                        cap_pb.move_to(px - cap_px, y_hi);
                        cap_pb.line_to(px + cap_px, y_hi);
                        has_caps = true;
                    }
                }
            }
        }
        let paint = solid_paint(err_col, alpha, true);
        if has_stems && let Some(path) = stem_pb.finish() {
            let stroke = Stroke {
                width: stem_lw_px,
                line_cap: LineCap::Round,
                ..Stroke::default()
            };
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(clip_mask),
            );
        }
        if has_caps && let Some(path) = cap_pb.finish() {
            let stroke = Stroke {
                width: cap_lw_px,
                line_cap: LineCap::Round,
                ..Stroke::default()
            };
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(clip_mask),
            );
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let size_px = (markersize as f32) * scale;
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point_px(x[i], y[i]) {
                draw_marker_px(
                    pixmap,
                    marker,
                    px,
                    py,
                    size_px,
                    color,
                    None,
                    0.0,
                    alpha,
                    Some(clip_mask),
                );
            }
        }
    }
}

#[inline]
pub(super) fn is_bg_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_single_series_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    series: &SeriesSpec,
    axes_hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) -> Result<(), WgpuError> {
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
            render_line_direct(
                pixmap,
                x,
                y,
                *color,
                *linewidth,
                *linestyle,
                dash_pattern.as_deref(),
                *dash_offset,
                *capstyle,
                *marker,
                *markersize,
                *markerfacecolor,
                *markeredgecolor,
                *markeredgewidth,
                *alpha,
                *step,
                mapper,
                scale,
                clip_box_px,
                clip_mask,
                decimate_lines,
            );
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
            render_scatter_direct(
                pixmap,
                spec,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
                theme,
                scale,
                clip_box_px,
                clip_mask,
            )?;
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
            render_bar_direct(
                pixmap,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *horizontal,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                resolve_hatch(*hatch, axes_hatch),
                mapper,
                theme,
                scale,
                clip_mask,
            );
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
            render_histogram_direct(
                pixmap,
                values,
                *bins,
                *range,
                *density,
                *cumulative,
                *horizontal,
                *color,
                *edgecolor,
                *alpha,
                resolve_hatch(*hatch, axes_hatch),
                mapper,
                theme,
                scale,
                clip_mask,
            );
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
            render_boxplot_direct(
                pixmap,
                groups,
                positions,
                *width,
                *horizontal,
                *show_fliers,
                *show_means,
                *color,
                *edgecolor,
                *alpha,
                resolve_hatch(*hatch, axes_hatch),
                mapper,
                theme,
                scale,
                clip_mask,
            );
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
            render_violinplot_direct(
                pixmap,
                groups,
                positions,
                *width,
                *horizontal,
                *side,
                *show_box,
                *show_median,
                *color,
                *edgecolor,
                *alpha,
                axes_hatch,
                mapper,
                theme,
                scale,
                clip_mask,
            );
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
            render_fill_between_direct(
                pixmap,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                resolve_hatch(*hatch, axes_hatch),
                mapper,
                theme,
                scale,
                clip_mask,
            );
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
            render_errorbar_direct(
                pixmap,
                x,
                y,
                xerr.as_deref(),
                yerr.as_deref(),
                xerr_low.as_deref(),
                yerr_low.as_deref(),
                *color,
                *ecolor,
                *linewidth,
                *elinewidth,
                *capsize,
                *capthick,
                *marker,
                *markersize,
                *alpha,
                mapper,
                scale,
                clip_box_px,
                clip_mask,
                decimate_lines,
            );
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
            render_image_direct(
                pixmap,
                spec,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                *origin_lower,
                *interpolation,
                *alpha,
                mapper,
                clip_mask,
            )?;
        }
        SeriesSpec::GeoRaster {
            rgba: Some(buf),
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster_rgba_direct(
                pixmap,
                buf,
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                *interpolation,
                *alpha,
                mapper,
                clip_mask,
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
            render_quadmesh_direct(
                pixmap, spec, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, *alpha,
                *edgecolor, *linewidth, scale, mapper, clip_mask,
            )?;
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
            render_contour_direct(
                pixmap,
                spec,
                x,
                y,
                z,
                *nrows,
                *ncols,
                levels,
                *filled,
                *extend,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                linestyles.as_deref(),
                *alpha,
                scale,
                mapper,
                clip_mask,
            )?;
        }
        SeriesSpec::DisplayList { display_list, .. } => {
            super::display_list::paint_display_list(
                pixmap,
                display_list,
                axes_hatch,
                mapper,
                theme,
                scale,
                dpi,
                font_stack,
                clip_box_px,
                clip_mask,
            )?;
        }
        _ => {}
    }
    Ok(())
}
