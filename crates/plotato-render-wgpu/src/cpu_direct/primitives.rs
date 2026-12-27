//! `tiny-skia` color/paint/stroke helpers, coordinate mapping, markers, and label flushing.

use plotato_core::{ColorNorm, ScaleKind, SeriesSpec, scale_normalize};
use plotato_layout::{PositionedText, Rect};
use plotato_style::{Color, LineStyle, MarkerShape};
use resvg::tiny_skia::{
    BlendMode, Color as SkiaColor, FillRule, LineCap, LineJoin, Mask, Paint, Path, PathBuilder,
    Pixmap, PixmapPaint, Rect as SkiaRect, Shader, Stroke, StrokeDash, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

#[inline]
pub(super) fn to_skia_color(c: Color, alpha_mult: f32) -> SkiaColor {
    let a = (c.a * alpha_mult).clamp(0.0, 1.0);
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
    linestyle: LineStyle,
    linewidth_pt: f64,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    scale: f32,
) -> Stroke {
    let custom = dash_pattern.and_then(plotato_style::normalize_dash_pattern);
    let dashes = custom.unwrap_or_else(|| linestyle.dash_array(linewidth_pt));
    let dash = if dashes.is_empty() {
        None
    } else {
        let scaled: Vec<f32> = dashes
            .into_iter()
            .map(|d| (d as f32 * scale).max(0.5))
            .collect();
        let total: f32 = scaled.iter().sum();
        let off = dash_offset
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
        linestyle,
        linewidth_pt,
        None,
        None,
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
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        xscale: &'a ScaleKind,
        yscale: &'a ScaleKind,
        invert_x: bool,
        invert_y: bool,
        color_norm: &'a ColorNorm,
        sx: f64,
        sy: f64,
    ) -> Self {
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
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: Color,
    alpha_mult: f32,
    stroke: &Stroke,
    mask: Option<&Mask>,
) {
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

pub(super) fn clip_tri_to_band_stack(
    tri: &[([f64; 2], f64); 3],
    blo: f64,
    bhi: f64,
    out: &mut [(f64, f64); 8],
) -> usize {
    let mut tmp1 = [([0.0; 2], 0.0); 8];
    let n1 = clip_poly_halfplane_stack(tri, blo, true, &mut tmp1);
    if n1 < 3 {
        return 0;
    }
    let mut tmp2 = [([0.0; 2], 0.0); 8];
    let n2 = clip_poly_halfplane_stack(&tmp1[..n1], bhi, false, &mut tmp2);
    if n2 < 3 {
        return 0;
    }
    for i in 0..n2 {
        out[i] = (tmp2[i].0[0], tmp2[i].0[1]);
    }
    n2
}

fn clip_poly_halfplane_stack(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
    out: &mut [([f64; 2], f64); 8],
) -> usize {
    let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
    let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
        let dv = b.1 - a.1;
        let t = if dv.abs() < 1e-18 {
            0.5
        } else {
            ((thresh - a.1) / dv).clamp(0.0, 1.0)
        };
        (
            [
                a.0[0] + t * (b.0[0] - a.0[0]),
                a.0[1] + t * (b.0[1] - a.0[1]),
            ],
            thresh,
        )
    };

    if poly.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in && count < out.len() {
                out[count] = intersect(prev, curr);
                count += 1;
            }
            if count < out.len() {
                out[count] = curr;
                count += 1;
            }
        } else if prev_in && count < out.len() {
            out[count] = intersect(prev, curr);
            count += 1;
        }
        prev = curr;
        prev_in = curr_in;
    }
    count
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
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    fill: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth_px: f32,
    alpha: f32,
    anti_alias: bool,
    mask: Option<&Mask>,
) {
    if w <= 0.0 || h <= 0.0 || !x.is_finite() || !y.is_finite() {
        return;
    }
    let Some(rect) = SkiaRect::from_xywh(x, y, w, h) else {
        return;
    };
    if fill_alpha > 0.0 {
        let mut c = fill;
        c.a = fill_alpha;
        let paint = solid_paint(c, 1.0, anti_alias);
        pixmap.fill_rect(rect, &paint, Transform::identity(), mask);
    }
    if let Some(ec) = edgecolor
        && edgewidth_px > 0.0
    {
        let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
        if stroke_a > 0.0 {
            let path = PathBuilder::from_rect(rect);
            let paint = solid_paint(ec, alpha, anti_alias);
            let stroke = Stroke {
                width: edgewidth_px,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
        }
    }
}

/// Draw a single marker at pixel center `(cx, cy)` with pixel diameter `size_px`.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_marker_px(
    pixmap: &mut Pixmap,
    shape: MarkerShape,
    cx: f32,
    cy: f32,
    size_px: f32,
    fill: Color,
    edgecolor: Option<Color>,
    edgewidth_px: f32,
    alpha: f32,
    mask: Option<&Mask>,
) {
    if shape == MarkerShape::None || !cx.is_finite() || !cy.is_finite() || size_px <= 0.0 {
        return;
    }
    let r = 0.5 * size_px;
    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
    if fill_alpha <= 0.0 && edgecolor.is_none() {
        return;
    }

    let fill_and_stroke = |pixmap: &mut Pixmap, path: &Path| {
        if fill_alpha > 0.0 {
            let paint = solid_paint(fill, alpha, true);
            pixmap.fill_path(path, &paint, FillRule::Winding, Transform::identity(), mask);
        }
        if let Some(ec) = edgecolor
            && edgewidth_px > 0.0
        {
            let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
            if stroke_a > 0.0 {
                let paint = solid_paint(ec, alpha, true);
                let stroke = Stroke {
                    width: edgewidth_px,
                    line_join: LineJoin::Miter,
                    ..Stroke::default()
                };
                pixmap.stroke_path(path, &paint, &stroke, Transform::identity(), mask);
            }
        }
    };

    match shape {
        MarkerShape::None => {}
        MarkerShape::Circle => {
            if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Square => {
            let side = 1.75 * r;
            let half = 0.5 * side;
            if let Some(rect) = SkiaRect::from_xywh(cx - half, cy - half, side, side) {
                let path = PathBuilder::from_rect(rect);
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleUp => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.866_025_4;
            let dy_bot = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy - r_tri);
            pb.line_to(cx + dx, cy + dy_bot);
            pb.line_to(cx - dx, cy + dy_bot);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleDown => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.866_025_4;
            let dy_top = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy + r_tri);
            pb.line_to(cx + dx, cy - dy_top);
            pb.line_to(cx - dx, cy - dy_top);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Diamond => {
            let r_d = r * 1.12;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy - r_d);
            pb.line_to(cx + r_d, cy);
            pb.line_to(cx, cy + r_d);
            pb.line_to(cx - r_d, cy);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Plus => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, col_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let mut pb = PathBuilder::new();
            pb.move_to(cx - r, cy);
            pb.line_to(cx + r, cy);
            pb.move_to(cx, cy - r);
            pb.line_to(cx, cy + r);
            if let Some(path) = pb.finish()
                && col_alpha > 0.0
            {
                let paint = solid_paint(col, alpha, true);
                let stroke = Stroke {
                    width: stroke_w,
                    line_cap: LineCap::Butt,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
            }
        }
        MarkerShape::Cross => {
            let d = r * 0.78;
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, col_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let mut pb = PathBuilder::new();
            pb.move_to(cx - d, cy - d);
            pb.line_to(cx + d, cy + d);
            pb.move_to(cx - d, cy + d);
            pb.line_to(cx + d, cy - d);
            if let Some(path) = pb.finish()
                && col_alpha > 0.0
            {
                let paint = solid_paint(col, alpha, true);
                let stroke = Stroke {
                    width: stroke_w,
                    line_cap: LineCap::Butt,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
            }
        }
        MarkerShape::Star => {
            let r_outer = r * 1.2;
            let r_inner = r * 0.48;
            let mut pb = PathBuilder::new();
            for i in 0..10 {
                let rad = if i % 2 == 0 { r_outer } else { r_inner };
                let angle =
                    -std::f32::consts::FRAC_PI_2 + (i as f32) * (std::f32::consts::PI / 5.0);
                let px = cx + rad * angle.cos();
                let py = cy + rad * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Hexagon => {
            let r_hex = r * 1.08;
            let mut pb = PathBuilder::new();
            for i in 0..6 {
                let angle =
                    -std::f32::consts::FRAC_PI_6 + (i as f32) * (std::f32::consts::PI / 3.0);
                let px = cx + r_hex * angle.cos();
                let py = cy + r_hex * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::HalfCircleLeft => {
            if fill_alpha > 0.0 {
                // Left semicircle from top (cx, cy - r) counter-clockwise to bottom (cx, cy + r)
                let k = r * 0.552_284_8;
                let mut pb = PathBuilder::new();
                pb.move_to(cx, cy - r);
                pb.cubic_to(cx - k, cy - r, cx - r, cy - k, cx - r, cy);
                pb.cubic_to(cx - r, cy + k, cx - k, cy + r, cx, cy + r);
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(fill, alpha, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        mask,
                    );
                }
            }
            if let Some(ec) = edgecolor
                && edgewidth_px > 0.0
            {
                let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
                if stroke_a > 0.0
                    && let Some(path) = PathBuilder::from_circle(cx, cy, r)
                {
                    let paint = solid_paint(ec, alpha, true);
                    let stroke = Stroke {
                        width: edgewidth_px,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
                }
            }
        }
        MarkerShape::HLine => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, a_mult) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, alpha)
            } else {
                (fill, alpha)
            };
            let stroke = Stroke {
                width: stroke_w,
                line_cap: LineCap::Butt,
                ..Stroke::default()
            };
            stroke_segment(pixmap, cx - r, cy, cx + r, cy, col, a_mult, &stroke, mask);
        }
        MarkerShape::VLine => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, a_mult) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, alpha)
            } else {
                (fill, alpha)
            };
            let stroke = Stroke {
                width: stroke_w,
                line_cap: LineCap::Butt,
                ..Stroke::default()
            };
            stroke_segment(pixmap, cx, cy - r, cx, cy + r, col, a_mult, &stroke, mask);
        }
        MarkerShape::XFilled => {
            let h = r * 0.5;
            let a = r;
            let pts = [
                (cx - h, cy - a),
                (cx, cy - h),
                (cx + h, cy - a),
                (cx + a, cy - h),
                (cx + h, cy),
                (cx + a, cy + h),
                (cx + h, cy + a),
                (cx, cy + h),
                (cx - h, cy + a),
                (cx - a, cy + h),
                (cx - h, cy),
                (cx - a, cy - h),
            ];
            let mut pb = PathBuilder::new();
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::PlusFilled => {
            let t = r / 3.0;
            let a = r;
            let pts = [
                (cx - t, cy - a),
                (cx + t, cy - a),
                (cx + t, cy - t),
                (cx + a, cy - t),
                (cx + a, cy + t),
                (cx + t, cy + t),
                (cx + t, cy + a),
                (cx - t, cy + a),
                (cx - t, cy + t),
                (cx - a, cy + t),
                (cx - a, cy - t),
                (cx - t, cy - t),
            ];
            let mut pb = PathBuilder::new();
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleRight => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.866_025_4;
            let dx_left = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx + r_tri, cy);
            pb.line_to(cx - dx_left, cy + dy);
            pb.line_to(cx - dx_left, cy - dy);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleLeft => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.866_025_4;
            let dx_right = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx - r_tri, cy);
            pb.line_to(cx + dx_right, cy - dy);
            pb.line_to(cx + dx_right, cy + dy);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Pentagon => {
            let r_p = r * 1.1;
            let mut pb = PathBuilder::new();
            for i in 0..5 {
                let angle =
                    -std::f32::consts::FRAC_PI_2 + (i as f32) * (2.0 * std::f32::consts::PI / 5.0);
                let px = cx + r_p * angle.cos();
                let py = cy + r_p * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Octagon => {
            let r_o = r * 1.05;
            let mut pb = PathBuilder::new();
            for i in 0..8 {
                let angle = std::f32::consts::FRAC_PI_8 + (i as f32) * std::f32::consts::FRAC_PI_4;
                let px = cx + r_o * angle.cos();
                let py = cy + r_o * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Point => {
            if let Some(path) = PathBuilder::from_circle(cx, cy, r * 0.45) {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Pixel => {
            let half = r * 0.35;
            let side = 2.0 * half;
            if let Some(rect) = SkiaRect::from_xywh(cx - half, cy - half, side, side) {
                let path = PathBuilder::from_rect(rect);
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, a_mult) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, alpha)
            } else {
                (fill, alpha)
            };
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + r), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - r), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - r, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + r, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            let stroke = Stroke {
                width: stroke_w,
                line_cap: LineCap::Butt,
                ..Stroke::default()
            };
            for &(px, py) in &prongs {
                stroke_segment(pixmap, cx, cy, px, py, col, a_mult, &stroke, mask);
            }
        }
    }
}

/// Pre-rendered marker stamp for fast blitting of uniform-size, uniform-color markers.
pub(super) struct MarkerStamp {
    pixmap: Pixmap,
    half: i32,
}

impl MarkerStamp {
    pub(super) fn build(
        shape: MarkerShape,
        size_px: f32,
        fill: Color,
        edgecolor: Option<Color>,
        edgewidth_px: f32,
        alpha: f32,
    ) -> Option<Self> {
        if shape == MarkerShape::None || !size_px.is_finite() || size_px <= 0.0 || size_px > 64.0 {
            return None;
        }
        let r = 0.5 * size_px;
        let half = (r * 1.3 + edgewidth_px + 2.0).ceil() as i32;
        let dim = (2 * half + 1) as u32;
        let mut stamp = Pixmap::new(dim, dim)?;
        let center = half as f32 + 0.5;
        draw_marker_px(
            &mut stamp,
            shape,
            center,
            center,
            size_px,
            fill,
            edgecolor,
            edgewidth_px,
            alpha,
            None,
        );
        Some(Self {
            pixmap: stamp,
            half,
        })
    }

    /// Fast premultiplied SourceOver blit for stamps strictly inside the unclipped interior
    /// of the plot box (zero mask sampling, skips transparent pixels, fast copy for opaque pixels).
    #[inline]
    pub(super) fn blit_interior_unchecked(&self, dst: &mut Pixmap, dst_x: i32, dst_y: i32) {
        let sw = self.pixmap.width() as usize;
        let sh = self.pixmap.height() as usize;
        let dw = dst.width() as usize;
        let src_data = self.pixmap.data();
        let dst_data = dst.data_mut();
        let dx0 = dst_x as usize;
        let dy0 = dst_y as usize;

        for sy in 0..sh {
            let src_row = &src_data[sy * sw * 4..(sy + 1) * sw * 4];
            let dst_off = ((dy0 + sy) * dw + dx0) * 4;
            let dst_row = &mut dst_data[dst_off..dst_off + sw * 4];
            for (sp, dp) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                let sa = sp[3] as u32;
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    dp.copy_from_slice(sp);
                } else {
                    let inv_a = 255 - sa;
                    dp[0] = (sp[0] as u32 + ((dp[0] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dp[1] = (sp[1] as u32 + ((dp[1] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dp[2] = (sp[2] as u32 + ((dp[2] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dp[3] = (sa + ((dp[3] as u32 * inv_a + 127) / 255)).min(255) as u8;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn blit_stamped_markers(
    pixmap: &mut Pixmap,
    stamp: &MarkerStamp,
    xs_px: &[f32],
    ys_px: &[f32],
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) {
    let (cx0, cy0, cx1, cy1) = clip_box_px;
    let sw = stamp.pixmap.width() as i32;
    let sh = stamp.pixmap.height() as i32;
    let inner_x0 = (cx0.ceil() as i32).max(0);
    let inner_y0 = (cy0.ceil() as i32).max(0);
    let inner_x1 = (cx1.floor() as i32).min(pixmap.width() as i32);
    let inner_y1 = (cy1.floor() as i32).min(pixmap.height() as i32);
    let outer_x0 = (cx0.floor() as i32) - sw;
    let outer_y0 = (cy0.floor() as i32) - sh;
    let outer_x1 = cx1.ceil() as i32;
    let outer_y1 = cy1.ceil() as i32;
    let paint = PixmapPaint::default();

    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let dst_x = (px - 0.5).round() as i32 - stamp.half;
        let dst_y = (py - 0.5).round() as i32 - stamp.half;
        if dst_x < outer_x0 || dst_x > outer_x1 || dst_y < outer_y0 || dst_y > outer_y1 {
            continue;
        }
        if dst_x >= inner_x0
            && dst_x + sw <= inner_x1
            && dst_y >= inner_y0
            && dst_y + sh <= inner_y1
        {
            stamp.blit_interior_unchecked(pixmap, dst_x, dst_y);
        } else {
            pixmap.draw_pixmap(
                dst_x,
                dst_y,
                stamp.pixmap.as_ref(),
                &paint,
                Transform::identity(),
                Some(clip_mask),
            );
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
