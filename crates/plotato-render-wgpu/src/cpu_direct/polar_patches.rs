//! Polar projection patch rendering for `cpu_direct` (`tiny-skia`).

use plotato_core::PatchSpec;
use plotato_core::polar_marks::PolarFrame;
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, TextAlign};
use resvg::tiny_skia::{FillRule, LineCap, LineJoin, Mask, PathBuilder, Pixmap, Stroke, Transform};

use crate::text::TextLabel;

use super::RenderCtx;
use super::hatch::{fill_path_with_hatch, resolve_hatch_color};
use super::primitives::{make_stroke, solid_paint, stroke_segment};

#[allow(clippy::too_many_arguments)]
fn fill_stroke_polar_poly_direct(
    pixmap: &mut Pixmap,
    clip_mask: &Mask,
    pts: &[(f64, f64)],
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    ctx: &RenderCtx<'_>,
) {
    if pts.len() < 3 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to((pts[0].0 * ctx.sx) as f32, (pts[0].1 * ctx.sy) as f32);
    for &(x, y) in &pts[1..] {
        pb.line_to((x * ctx.sx) as f32, (y * ctx.sy) as f32);
    }
    pb.close();
    let Some(path) = pb.finish() else {
        return;
    };
    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
    if fill_alpha > 0.0 {
        let paint = solid_paint(facecolor, alpha, true);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            Some(clip_mask),
        );
    }
    if !hatch.is_none() {
        let hcol = resolve_hatch_color(facecolor, fill_alpha, edgecolor, ctx.theme);
        fill_path_with_hatch(
            pixmap,
            &path,
            hatch,
            hcol,
            alpha,
            ctx.scale,
            Some(clip_mask),
        );
    }
    let ew_px = (edgewidth as f32) * ctx.scale;
    if let Some(ec) = edgecolor
        && ew_px > 0.0
        && ec.a * alpha > 0.0
    {
        let paint = solid_paint(ec, alpha, true);
        let stroke = Stroke {
            width: ew_px,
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

pub(super) fn render_polar_patches_direct(
    pixmap: &mut Pixmap,
    clip_mask: &Mask,
    labels: &mut Vec<TextLabel>,
    patches: &[PatchSpec],
    frame: &PolarFrame,
    axes_hatch: HatchPattern,
    ctx: &RenderCtx<'_>,
) {
    let (cx, cy, r_outer, r_inner) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    for patch in patches {
        match patch {
            PatchSpec::Polygon {
                points,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                let pts: Vec<(f64, f64)> = points
                    .iter()
                    .filter_map(|p| frame.map_point(p[0], p[1]))
                    .collect();
                let eff_hatch = if hatch.is_none() { axes_hatch } else { *hatch };
                fill_stroke_polar_poly_direct(
                    pixmap, clip_mask, &pts, *facecolor, *edgecolor, *edgewidth, *alpha, eff_hatch,
                    ctx,
                );
            }
            PatchSpec::HLine {
                y,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                if let Some(frac) = frame.r_frac(*y)
                    && frac > 0.0
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let pts = frame.sample_arc_pts(frac * r_outer, 96);
                    if pts.len() >= 2 {
                        let mut pb = PathBuilder::new();
                        pb.move_to((pts[0].0 * ctx.sx) as f32, (pts[0].1 * ctx.sy) as f32);
                        for &(px, py) in &pts[1..] {
                            pb.line_to((px * ctx.sx) as f32, (py * ctx.sy) as f32);
                        }
                        if frame.is_full_circle {
                            pb.close();
                        }
                        if let Some(path) = pb.finish() {
                            let paint = solid_paint(*color, *alpha, true);
                            let stroke = make_stroke(
                                (*linewidth as f32) * ctx.scale,
                                LineCap::Butt,
                                LineJoin::Round,
                                *linestyle,
                                *linewidth,
                                ctx.scale,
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
                }
            }
            PatchSpec::VLine {
                x,
                ymin_frac,
                ymax_frac,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                if *linestyle != LineStyle::None && *linewidth > 0.0 {
                    let r_start = r_inner + ymin_frac * (r_outer - r_inner);
                    let r_end = r_inner + ymax_frac * (r_outer - r_inner);
                    let a = frame.screen_angle(*x);
                    let p0 = (
                        ((cx + r_start * a.cos()) * ctx.sx) as f32,
                        ((cy - r_start * a.sin()) * ctx.sy) as f32,
                    );
                    let p1 = (
                        ((cx + r_end * a.cos()) * ctx.sx) as f32,
                        ((cy - r_end * a.sin()) * ctx.sy) as f32,
                    );
                    let stroke = make_stroke(
                        (*linewidth as f32) * ctx.scale,
                        LineCap::Butt,
                        LineJoin::Round,
                        *linestyle,
                        *linewidth,
                        ctx.scale,
                    );
                    stroke_segment(pixmap, p0, p1, *color, *alpha, &stroke, Some(clip_mask));
                }
            }
            PatchSpec::HSpan {
                ymin,
                ymax,
                color,
                alpha,
                edgecolor,
                hatch,
                ..
            } => {
                let r_a = frame.r_frac(*ymin).unwrap_or(0.0) * r_outer;
                let r_b = frame.r_frac(*ymax).unwrap_or(0.0) * r_outer;
                let mut poly = frame.sample_arc_pts(r_a.max(r_b), 96);
                poly.extend(frame.sample_arc_pts(r_a.min(r_b), 96).into_iter().rev());
                let eff_hatch = if hatch.is_none() { axes_hatch } else { *hatch };
                fill_stroke_polar_poly_direct(
                    pixmap,
                    clip_mask,
                    &poly,
                    *color,
                    *edgecolor,
                    ctx.theme.patch_linewidth,
                    *alpha,
                    eff_hatch,
                    ctx,
                );
            }
            PatchSpec::VSpan {
                xmin,
                xmax,
                ymin_frac,
                ymax_frac,
                color,
                alpha,
                edgecolor,
                hatch,
                ..
            } => {
                let r_start = r_inner + ymin_frac * (r_outer - r_inner);
                let r_end = r_inner + ymax_frac * (r_outer - r_inner);
                let mut poly = Vec::with_capacity(50);
                for k in 0..=24 {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * (k as f64 / 24.0));
                    poly.push((cx + r_end * a.cos(), cy - r_end * a.sin()));
                }
                for k in (0..=24).rev() {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * (k as f64 / 24.0));
                    poly.push((cx + r_start * a.cos(), cy - r_start * a.sin()));
                }
                let eff_hatch = if hatch.is_none() { axes_hatch } else { *hatch };
                fill_stroke_polar_poly_direct(
                    pixmap,
                    clip_mask,
                    &poly,
                    *color,
                    *edgecolor,
                    ctx.theme.patch_linewidth,
                    *alpha,
                    eff_hatch,
                    ctx,
                );
            }
            PatchSpec::Rect {
                x,
                y,
                width,
                height,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                let corners = [
                    [*x, *y],
                    [*x + *width, *y],
                    [*x + *width, *y + *height],
                    [*x, *y + *height],
                ];
                let pts: Vec<(f64, f64)> = corners
                    .iter()
                    .filter_map(|p| frame.map_point(p[0], p[1]))
                    .collect();
                let eff_hatch = if hatch.is_none() { axes_hatch } else { *hatch };
                fill_stroke_polar_poly_direct(
                    pixmap, clip_mask, &pts, *facecolor, *edgecolor, *edgewidth, *alpha, eff_hatch,
                    ctx,
                );
            }
            PatchSpec::Circle {
                cx: pcx,
                cy: pcy,
                radius,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                if let Some((px, py)) = frame.map_point(*pcx, *pcy) {
                    let rad = (radius / (frame.r_max - frame.r_origin).abs().max(1e-12)) * r_outer;
                    if let Some(path) = PathBuilder::from_circle(
                        (px * ctx.sx) as f32,
                        (py * ctx.sy) as f32,
                        (rad as f32) * ctx.scale,
                    ) {
                        if facecolor.a * *alpha > 0.0 {
                            let paint = solid_paint(*facecolor, *alpha, true);
                            pixmap.fill_path(
                                &path,
                                &paint,
                                FillRule::Winding,
                                Transform::identity(),
                                Some(clip_mask),
                            );
                        }
                        if let Some(ec) = edgecolor
                            && *edgewidth > 0.0
                            && ec.a * *alpha > 0.0
                        {
                            let paint = solid_paint(*ec, *alpha, true);
                            let stroke = Stroke {
                                width: (*edgewidth as f32) * ctx.scale,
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
            }
            PatchSpec::Arrow {
                x,
                y,
                xytext,
                text,
                color,
                linewidth,
                head_length,
                head_width,
                font_size,
                ..
            } => {
                if let (Some(p_tail), Some(p_tip)) = (
                    frame.map_point(xytext[0], xytext[1]),
                    frame.map_point(*x, *y),
                ) {
                    let (dx, dy) = (p_tip.0 - p_tail.0, p_tip.1 - p_tail.1);
                    let len = dx.hypot(dy);
                    if len.is_finite() && len >= 1e-3 {
                        let (ux, uy) = (dx / len, dy / len);
                        let (nx, ny) = (-uy, ux);
                        let hl = head_length.max(1.5).min(len * 0.65);
                        let hw = 0.5 * head_width.max(1.5);
                        let base = (p_tip.0 - ux * hl, p_tip.1 - uy * hl);
                        if *linewidth > 0.0 {
                            let st = Stroke {
                                width: (linewidth.max(0.5) as f32) * ctx.scale,
                                line_cap: LineCap::Round,
                                ..Stroke::default()
                            };
                            stroke_segment(
                                pixmap,
                                ((p_tail.0 * ctx.sx) as f32, (p_tail.1 * ctx.sy) as f32),
                                ((base.0 * ctx.sx) as f32, (base.1 * ctx.sy) as f32),
                                *color,
                                1.0,
                                &st,
                                Some(clip_mask),
                            );
                        }
                        let mut pb = PathBuilder::new();
                        pb.move_to((p_tip.0 * ctx.sx) as f32, (p_tip.1 * ctx.sy) as f32);
                        pb.line_to(
                            ((base.0 + nx * hw) * ctx.sx) as f32,
                            ((base.1 + ny * hw) * ctx.sy) as f32,
                        );
                        pb.line_to(
                            ((base.0 - nx * hw) * ctx.sx) as f32,
                            ((base.1 - ny * hw) * ctx.sy) as f32,
                        );
                        pb.close();
                        if let Some(path) = pb.finish() {
                            let paint = solid_paint(*color, 1.0, true);
                            pixmap.fill_path(
                                &path,
                                &paint,
                                FillRule::Winding,
                                Transform::identity(),
                                Some(clip_mask),
                            );
                        }
                    }
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        labels.push(TextLabel {
                            text: txt.to_string(),
                            x_pt: p_tail.0,
                            y_pt: p_tail.1,
                            font_size_pt: font_size.unwrap_or(ctx.theme.font_size),
                            weight: FontWeight::Normal,
                            italic: false,
                            color: *color,
                            align: TextAlign::Center,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            font_family: None,
                        });
                    }
                }
            }
        }
    }
}
