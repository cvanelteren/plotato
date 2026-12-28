//! `tiny-skia` color/paint/stroke helpers, coordinate mapping, markers, and label flushing.

mod markers;

use plotato_core::{ColorNorm, ScaleKind, SeriesSpec, scale_normalize};
use plotato_layout::{PositionedText, Rect};
use plotato_style::{Color, LineStyle};
use resvg::tiny_skia::{
    BlendMode, Color as SkiaColor, LineCap, LineJoin, Mask, Paint, Path, PathBuilder, Pixmap,
    Rect as SkiaRect, Shader, Stroke, StrokeDash, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

pub(super) use markers::{MarkerStamp, MarkerStyle, blit_stamped_markers, draw_marker_px};

#[derive(Clone, Copy)]
pub(super) struct DashSpec<'a> {
    pub(super) linestyle: LineStyle,
    pub(super) linewidth_pt: f64,
    pub(super) pattern: Option<&'a [f64]>,
    pub(super) offset: Option<f64>,
}

#[derive(Clone, Copy)]
pub(super) struct RectPaint {
    pub(super) fill: Color,
    pub(super) fill_alpha: f32,
    pub(super) edgecolor: Option<Color>,
    pub(super) edgewidth_px: f32,
    pub(super) alpha: f32,
    pub(super) anti_alias: bool,
}

#[inline]
pub(super) fn to_skia_color(c: Color, alpha_mult: f32) -> SkiaColor {
    if !c.a.is_finite() || !alpha_mult.is_finite() {
        return SkiaColor::TRANSPARENT;
    }
    let a =
        plotato_core::render_math::effective_alpha(f64::from(c.a), f64::from(alpha_mult)) as f32;
    SkiaColor::from_rgba(
        c.r.clamp(0.0, 1.0),
        c.g.clamp(0.0, 1.0),
        c.b.clamp(0.0, 1.0),
        a,
    )
    .unwrap_or(SkiaColor::TRANSPARENT)
}

#[inline]
pub(super) fn solid_paint(c: Color, alpha_mult: f32, anti_alias: bool) -> Paint<'static> {
    Paint {
        shader: Shader::SolidColor(to_skia_color(c, alpha_mult)),
        blend_mode: BlendMode::SourceOver,
        anti_alias,
        force_hq_pipeline: false,
        ..Paint::default()
    }
}

#[inline]
pub(super) fn make_stroke_custom(
    width_px: f32,
    cap: LineCap,
    join: LineJoin,
    dash_spec: DashSpec<'_>,
    scale: f32,
) -> Stroke {
    let (dashes, _) = plotato_core::render_math::resolve_dashes_pt(
        dash_spec.linestyle,
        dash_spec.linewidth_pt,
        dash_spec.pattern,
    );
    let dash = if dashes.is_empty() {
        None
    } else {
        let scaled: Vec<f32> = dashes
            .into_iter()
            .map(|d| (d as f32 * scale).max(0.5))
            .collect();
        let total: f32 = scaled.iter().sum();
        let off = dash_spec
            .offset
            .filter(|v| v.is_finite())
            .map(|v| {
                let raw = (v as f32) * scale;
                if total > 0.0 {
                    raw.rem_euclid(total)
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        StrokeDash::new(scaled, off)
    };
    Stroke {
        width: width_px,
        line_cap: cap,
        line_join: join,
        dash,
        ..Stroke::default()
    }
}

#[inline]
pub(super) fn make_stroke(
    width_px: f32,
    cap: LineCap,
    join: LineJoin,
    linestyle: LineStyle,
    linewidth_pt: f64,
    scale: f32,
) -> Stroke {
    make_stroke_custom(
        width_px,
        cap,
        join,
        DashSpec {
            linestyle,
            linewidth_pt,
            pattern: None,
            offset: None,
        },
        scale,
    )
}

#[inline]
pub(super) fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::GeoMesh { zorder, .. } => *zorder,
        _ => 0,
    }
}

/// Fast coordinate mapper from data space directly to pixel coordinates (`f32`/`f64`)
/// and point coordinates (`f64`). Precomputes affine coefficients for linear scales so
/// tight SoA slice loops auto-vectorize cleanly.
pub(super) struct DirectMapper<'a> {
    pub(super) plot_box: Rect,
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
    pub(super) xscale: &'a ScaleKind,
    pub(super) yscale: &'a ScaleKind,
    pub(super) invert_x: bool,
    pub(super) invert_y: bool,
    pub(super) color_norm: &'a ColorNorm,
    pub(super) sx: f64,
    pub(super) sy: f64,
    // Precomputed linear affine coefficients:
    // px = (x - origin) * mul + offset (avoids f64 catastrophic cancellation on large offsets)
    pub(super) linear_x: Option<(f64, f64, f64)>,
    pub(super) linear_y: Option<(f64, f64, f64)>,
}

impl<'a> DirectMapper<'a> {
    pub(super) fn new(
        plot_box: Rect,
        bounds: ((f64, f64), (f64, f64)),
        scales: (&'a ScaleKind, &'a ScaleKind),
        invert: (bool, bool),
        color_norm: &'a ColorNorm,
        scale_xy: (f64, f64),
    ) -> Self {
        let (x_bounds, y_bounds) = bounds;
        let (xscale, yscale) = scales;
        let (invert_x, invert_y) = invert;
        let (sx, sy) = scale_xy;
        let pb_x_px = plot_box.x * sx;
        let pb_w_px = plot_box.width * sx;
        let pb_y_px = plot_box.y * sy;
        let pb_h_px = plot_box.height * sy;

        let linear_x = if matches!(xscale, ScaleKind::Linear) {
            let span = x_bounds.1 - x_bounds.0;
            if span.is_finite() && span.abs() >= 1e-30 {
                let inv = pb_w_px / span;
                if !invert_x {
                    Some((x_bounds.0, inv, pb_x_px))
                } else {
                    Some((x_bounds.0, -inv, pb_x_px + pb_w_px))
                }
            } else {
                Some((0.0, 0.0, pb_x_px + 0.5 * pb_w_px))
            }
        } else {
            None
        };

        let linear_y = if matches!(yscale, ScaleKind::Linear) {
            let span = y_bounds.1 - y_bounds.0;
            if span.is_finite() && span.abs() >= 1e-30 {
                let inv = pb_h_px / span;
                if !invert_y {
                    Some((y_bounds.0, -inv, pb_y_px + pb_h_px))
                } else {
                    Some((y_bounds.0, inv, pb_y_px))
                }
            } else {
                Some((0.0, 0.0, pb_y_px + 0.5 * pb_h_px))
            }
        } else {
            None
        };

        Self {
            plot_box,
            x_bounds,
            y_bounds,
            xscale,
            yscale,
            invert_x,
            invert_y,
            color_norm,
            sx,
            sy,
            linear_x,
            linear_y,
        }
    }

    #[inline]
    pub(super) fn map_x_pt(&self, x: f64) -> f64 {
        let t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        let tx = if self.invert_x { 1.0 - t } else { t };
        self.plot_box.x + tx * self.plot_box.width
    }

    #[inline]
    pub(super) fn map_y_pt(&self, y: f64) -> f64 {
        let t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        let ty = if self.invert_y { 1.0 - t } else { t };
        self.plot_box.y + (1.0 - ty) * self.plot_box.height
    }

    #[inline]
    pub(super) fn map_x_px(&self, x: f64) -> f32 {
        if let Some((origin, mul, offset)) = self.linear_x {
            ((x - origin) * mul + offset) as f32
        } else {
            (self.map_x_pt(x) * self.sx) as f32
        }
    }

    #[inline]
    pub(super) fn map_y_px(&self, y: f64) -> f32 {
        if let Some((origin, mul, offset)) = self.linear_y {
            ((y - origin) * mul + offset) as f32
        } else {
            (self.map_y_pt(y) * self.sy) as f32
        }
    }

    #[inline]
    pub(super) fn map_point_pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let px = self.map_x_pt(x);
        let py = self.map_y_pt(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn map_point_px(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        let px = self.map_x_px(x);
        let py = self.map_y_px(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    /// Branchless, auto-vectorizable SoA projection of `x[..n]` and `y[..n]` into pixel `f32`
    /// slices. Non-finite inputs naturally propagate `NaN`/`Inf` into the output slices.
    pub(super) fn project_soa_px(&self, x: &[f64], y: &[f64], n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut xs_px = vec![0.0_f32; n];
        let mut ys_px = vec![0.0_f32; n];

        if let Some((origin, mul, offset)) = self.linear_x {
            for (dst, &xv) in xs_px.iter_mut().zip(&x[..n]) {
                *dst = ((xv - origin) * mul + offset) as f32;
            }
        } else {
            for (dst, &xv) in xs_px.iter_mut().zip(&x[..n]) {
                *dst = (self.map_x_pt(xv) * self.sx) as f32;
            }
        }

        if let Some((origin, mul, offset)) = self.linear_y {
            for (dst, &yv) in ys_px.iter_mut().zip(&y[..n]) {
                *dst = ((yv - origin) * mul + offset) as f32;
            }
        } else {
            for (dst, &yv) in ys_px.iter_mut().zip(&y[..n]) {
                *dst = (self.map_y_pt(yv) * self.sy) as f32;
            }
        }

        (xs_px, ys_px)
    }

    #[inline]
    pub(super) fn map_val_with_log_base_fallback_px(&self, v: f64, is_x: bool) -> f32 {
        let mapped = if is_x {
            self.map_x_px(v)
        } else {
            self.map_y_px(v)
        };
        if mapped.is_finite() {
            return mapped;
        }
        if v == 0.0 {
            if is_x {
                if self.invert_x {
                    (self.plot_box.right() * self.sx) as f32
                } else {
                    (self.plot_box.x * self.sx) as f32
                }
            } else if self.invert_y {
                (self.plot_box.y * self.sy) as f32
            } else {
                (self.plot_box.bottom() * self.sy) as f32
            }
        } else {
            f32::NAN
        }
    }
}

pub(super) fn resolve_vmin_vmax(
    values: &[f64],
    vmin: Option<f64>,
    vmax: Option<f64>,
) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    let resolved_min = vmin.filter(|v| v.is_finite()).unwrap_or(lo);
    let resolved_max = vmax.filter(|v| v.is_finite()).unwrap_or(hi);
    (resolved_min, resolved_max)
}

#[inline]
pub(super) fn push_positioned_label(labels: &mut Vec<TextLabel>, pt: &PositionedText) {
    if pt.text.is_empty() {
        return;
    }
    labels.push(TextLabel {
        text: pt.text.clone(),
        x_pt: pt.x,
        y_pt: pt.y,
        font_size_pt: pt.font_size,
        weight: pt.weight,
        color: pt.color,
        align: pt.align,
        rotation_deg: pt.rotation_deg,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
    });
}

#[inline]
pub(super) fn stroke_segment(
    pixmap: &mut Pixmap,
    p0: (f32, f32),
    p1: (f32, f32),
    color: Color,
    alpha_mult: f32,
    stroke: &Stroke,
    mask: Option<&Mask>,
) {
    let (x0, y0) = p0;
    let (x1, y1) = p1;
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let eff_a = (color.a * alpha_mult).clamp(0.0, 1.0);
    if eff_a <= 0.0 || stroke.width <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    if let Some(path) = pb.finish() {
        let paint = solid_paint(color, alpha_mult, true);
        pixmap.stroke_path(&path, &paint, stroke, Transform::identity(), mask);
    }
}

pub(super) fn build_rounded_rect_path(x: f32, y: f32, w: f32, h: f32, rx: f32) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = rx.min(0.5 * w).min(0.5 * h).max(0.0);
    if r <= 1e-3 {
        let rect = SkiaRect::from_xywh(x, y, w, h)?;
        return Some(PathBuilder::from_rect(rect));
    }
    // Kappa for circular quarter-arc cubic Bezier approximation
    let k = r * 0.552_284_8;
    let x1 = x + w;
    let y1 = y + h;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x1 - r, y);
    pb.cubic_to(x1 - r + k, y, x1, y + r - k, x1, y + r);
    pb.line_to(x1, y1 - r);
    pb.cubic_to(x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1);
    pb.line_to(x + r, y1);
    pb.cubic_to(x + r - k, y1, x, y1 - r + k, x, y1 - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

pub(super) fn build_ellipse_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<Path> {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return None;
    }
    if (rx - ry).abs() < 1e-3 {
        return PathBuilder::from_circle(cx, cy, rx);
    }
    let kx = rx * 0.552_284_8;
    let ky = ry * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    pb.close();
    pb.finish()
}

pub(super) fn fill_and_stroke_rect_px(
    pixmap: &mut Pixmap,
    rect: [f32; 4],
    rp: RectPaint,
    mask: Option<&Mask>,
) {
    let [x, y, w, h] = rect;
    if w <= 0.0 || h <= 0.0 || !x.is_finite() || !y.is_finite() {
        return;
    }
    let Some(skia_rect) = SkiaRect::from_xywh(x, y, w, h) else {
        return;
    };
    if rp.fill_alpha > 0.0 {
        let mut c = rp.fill;
        c.a = rp.fill_alpha;
        let paint = solid_paint(c, 1.0, rp.anti_alias);
        pixmap.fill_rect(skia_rect, &paint, Transform::identity(), mask);
    }
    if let Some(ec) = rp.edgecolor
        && rp.edgewidth_px > 0.0
    {
        let stroke_a = (ec.a * rp.alpha).clamp(0.0, 1.0);
        if stroke_a > 0.0 {
            let path = PathBuilder::from_rect(skia_rect);
            let paint = solid_paint(ec, rp.alpha, rp.anti_alias);
            let stroke = Stroke {
                width: rp.edgewidth_px,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
        }
    }
}

#[inline]
pub(super) fn flush_labels_to_pixmap(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if labels.is_empty() {
        return Ok(());
    }
    let w = pixmap.width();
    let h = pixmap.height();
    crate::text::composite_labels_premul_with_family(
        pixmap.data_mut(),
        w,
        h,
        labels,
        dpi,
        font_stack,
        None,
    )?;
    labels.clear();
    Ok(())
}
