//! Direct CPU rasterization of 1D series: lines and scatter, plus dispatch to shared marks.

use plotato_core::marks::lower_series;
use plotato_core::{FigureSpec, SeriesSpec, StepMode};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};
use resvg::tiny_skia::{LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Transform};

use crate::WgpuError;

use super::DENSE_BEVEL_THRESHOLD;
use super::primitives::{
    DirectMapper, MarkerStamp, blit_stamped_markers, draw_marker_px, make_stroke_custom,
    resolve_vmin_vmax, solid_paint,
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
pub(super) fn render_line_direct(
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
    let mut sink = super::sink::CpuSink::new(
        pixmap,
        mapper,
        theme,
        scale,
        clip_box_px,
        clip_mask,
        decimate_lines,
    );
    if lower_series(series, axes_hatch, theme, &mut sink) {
        return Ok(());
    }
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
