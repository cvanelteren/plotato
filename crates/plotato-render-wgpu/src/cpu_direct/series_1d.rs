//! Direct CPU rasterization of 1D series: lines and scatter, plus dispatch to shared marks.

pub(super) use plotato_core::marks::is_cpu_bg_raster_series as is_bg_raster_series;
use plotato_core::marks::{LineMark, try_lower_cartesian_series};
use plotato_core::{FigureSpec, SeriesSpec, StepMode};
use plotato_style::{Color, HatchPattern, LineStyle};
use resvg::tiny_skia::{LineCap, LineJoin, Path, PathBuilder, Pixmap, Transform};

use crate::WgpuError;

use super::primitives::{DashSpec, DirectMapper, make_stroke_custom, solid_paint};
use super::{ClipCtx, DENSE_BEVEL_THRESHOLD, RenderCtx};

#[derive(Clone, Copy)]
pub(super) struct LineStroke<'a> {
    pub(super) x: &'a [f64],
    pub(super) y: &'a [f64],
    pub(super) color: Color,
    pub(super) linewidth: f64,
    pub(super) linestyle: LineStyle,
    pub(super) dash_pattern: Option<&'a [f64]>,
    pub(super) dash_offset: Option<f64>,
    pub(super) capstyle: Option<plotato_style::LineCap>,
    pub(super) alpha: f32,
    pub(super) step: StepMode,
}

impl<'a> From<&'a LineMark<'a>> for LineStroke<'a> {
    fn from(m: &'a LineMark<'a>) -> Self {
        Self {
            x: m.x,
            y: m.y,
            color: m.color,
            linewidth: m.linewidth,
            linestyle: m.linestyle,
            dash_pattern: m.dash_pattern,
            dash_offset: m.dash_offset,
            capstyle: m.capstyle,
            alpha: m.alpha,
            step: m.step,
        }
    }
}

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

pub(super) fn render_line_stroke(
    pixmap: &mut Pixmap,
    line: &LineStroke<'_>,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip: ClipCtx<'_>,
) {
    let n = line.x.len().min(line.y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (line.color.a * line.alpha).clamp(0.0, 1.0);
    let has_custom_dash = line
        .dash_pattern
        .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (line.linestyle == LineStyle::None && !has_custom_dash)
        || line.linewidth <= 0.0
        || eff_alpha <= 0.0
    {
        return;
    }

    let lw_px = (line.linewidth as f32) * ctx.scale;
    let stroke_pad_px = (0.5 * lw_px + 2.0).max(2.0);
    let built_path = mapper.with_projected_soa_px(line.x, line.y, n, |xs_px, ys_px| {
        let mut decimated_path = None;
        if ctx.decimate_lines
            && line.step == StepMode::None
            && line.linestyle == LineStyle::Solid
            && !has_custom_dash
        {
            decimated_path = try_build_minmax_decimated_path(
                xs_px,
                ys_px,
                clip.box_px.0,
                clip.box_px.2 - clip.box_px.0,
                stroke_pad_px,
            );
        }

        if let Some(path) = decimated_path {
            return Some(path);
        }

        let mut pb = PathBuilder::new();
        let mut has_segments = false;
        let mut prev_pt: Option<(f32, f32)> = None;
        let mut pending_pt: Option<(f32, f32)> = None;
        let mut seg_len = 0usize;
        let mut seg_start: (f32, f32) = (0.0, 0.0);
        let thin_tol = if ctx.decimate_lines
            && line.step == StepMode::None
            && line.linestyle == LineStyle::Solid
            && !has_custom_dash
            && n > 4_000
        {
            0.35_f32
        } else {
            0.0_f32
        };

        match line.step {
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
                            match line.step {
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
    });

    if let Some(path) = built_path {
        let paint = solid_paint(line.color, line.alpha, true);
        let join = if n >= DENSE_BEVEL_THRESHOLD && line.step == StepMode::None {
            LineJoin::Bevel
        } else {
            LineJoin::Round
        };
        let is_dashed = has_custom_dash || !line.linestyle.dash_array(line.linewidth).is_empty();
        let skia_cap = match line.capstyle {
            Some(plotato_style::LineCap::Butt) => LineCap::Butt,
            Some(plotato_style::LineCap::Round) => LineCap::Round,
            Some(plotato_style::LineCap::Square) => LineCap::Square,
            None if is_dashed => LineCap::Butt,
            None => LineCap::Round,
        };
        let stroke = make_stroke_custom(
            lw_px,
            skia_cap,
            join,
            DashSpec {
                linestyle: line.linestyle,
                linewidth_pt: line.linewidth,
                pattern: line.dash_pattern,
                offset: line.dash_offset,
            },
            ctx.scale,
        );
        pixmap.stroke_path(
            &path,
            &paint,
            &stroke,
            Transform::identity(),
            Some(clip.mask),
        );
    }
}

pub(super) fn render_single_series_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    series: &SeriesSpec,
    axes_hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip: ClipCtx<'_>,
) -> Result<(), WgpuError> {
    let mut sink = super::sink::CpuSink::new(pixmap, mapper, ctx, clip);
    try_lower_cartesian_series(
        series,
        spec,
        mapper.color_norm,
        axes_hatch,
        ctx.theme,
        &mut sink,
    )
    .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    sink.take_error()
}
