//! Polar projection patch rendering for PDF output.

use plotato_core::polar_marks::PolarFrame;

use super::super::prelude::*;
use super::super::primitives::{
    draw_arrowhead, fill_stroke_ellipse, fill_stroke_polygon, stroke_line, stroke_polyline,
};
use super::polar::{patch_fill_stroke, sample_polar_arc_deg};

pub(super) fn render_polar_patches_pdf(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    frame: &PolarFrame,
    theme: &Theme,
    fonts: &FontPack,
) {
    let (cx, cy, r_outer, r_inner_rad) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    let (a0_deg, a1_deg) = (frame.th_lo_deg, frame.th_hi_deg);
    let map_arr = |th: f64, r: f64| frame.map_point(th, r).map(|(x, y)| [x, y]);
    for patch in patches {
        match patch {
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
                    let pts = sample_polar_arc_deg(frame, a0_deg, a1_deg, frac * r_outer, 96);
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_polyline(
                        surface,
                        &pts,
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        frame.is_full_circle,
                    );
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
                let r_start = r_inner_rad + ymin_frac * (r_outer - r_inner_rad);
                let r_end = r_inner_rad + ymax_frac * (r_outer - r_inner_rad);
                let a = frame.screen_angle(*x);
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    [cx + r_start * a.cos(), cy - r_start * a.sin()],
                    [cx + r_end * a.cos(), cy - r_end * a.sin()],
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    LineCap::Butt,
                );
            }
            PatchSpec::Polygon {
                points,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                let pts: Vec<[f64; 2]> =
                    points.iter().filter_map(|p| map_arr(p[0], p[1])).collect();
                let (fill, stroke) = patch_fill_stroke(*facecolor, *edgecolor, *edgewidth, *alpha);
                fill_stroke_polygon(surface, &pts, fill, stroke);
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
                if let (Some(p_tail), Some(p_tip)) =
                    (map_arr(xytext[0], xytext[1]), map_arr(*x, *y))
                {
                    let max_frac = if *linewidth > 0.0 {
                        0.65
                    } else {
                        f64::INFINITY
                    };
                    let base = draw_arrowhead(
                        surface,
                        p_tail,
                        p_tip,
                        *color,
                        head_length.max(1.5),
                        head_width.max(1.5),
                        max_frac,
                    );
                    if *linewidth > 0.0
                        && let Some(base) = base
                    {
                        stroke_line(
                            surface,
                            p_tail,
                            base,
                            *color,
                            linewidth.max(0.5),
                            &[],
                            LineCap::Butt,
                        );
                    }
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        draw_text_anchored(
                            surface,
                            fonts,
                            txt,
                            p_tail,
                            AnchoredTextStyle {
                                font_size: font_size.unwrap_or(theme.font_size),
                                weight: FontWeight::Normal,
                                color: *color,
                                align: TextAlign::Center,
                                rotation_deg: 0.0,
                            },
                        );
                    }
                }
            }
            PatchSpec::HSpan {
                ymin,
                ymax,
                color,
                alpha,
                edgecolor,
                ..
            } => {
                let (r_a, r_b) = (
                    frame.r_frac(*ymin).unwrap_or(0.0) * r_outer,
                    frame.r_frac(*ymax).unwrap_or(0.0) * r_outer,
                );
                let mut poly = sample_polar_arc_deg(frame, a0_deg, a1_deg, r_a.max(r_b), 96);
                poly.extend(
                    sample_polar_arc_deg(frame, a0_deg, a1_deg, r_a.min(r_b), 96)
                        .into_iter()
                        .rev(),
                );
                let (fill, stroke) =
                    patch_fill_stroke(*color, *edgecolor, theme.patch_linewidth, *alpha);
                fill_stroke_polygon(surface, &poly, fill, stroke);
            }
            PatchSpec::VSpan {
                xmin,
                xmax,
                ymin_frac,
                ymax_frac,
                color,
                alpha,
                edgecolor,
                ..
            } => {
                let r_start = r_inner_rad + ymin_frac * (r_outer - r_inner_rad);
                let r_end = r_inner_rad + ymax_frac * (r_outer - r_inner_rad);
                let mut poly = Vec::with_capacity(50);
                for k in 0..=24 {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * k as f64 / 24.0);
                    poly.push([cx + r_end * a.cos(), cy - r_end * a.sin()]);
                }
                for k in (0..=24).rev() {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * k as f64 / 24.0);
                    poly.push([cx + r_start * a.cos(), cy - r_start * a.sin()]);
                }
                let (fill, stroke) =
                    patch_fill_stroke(*color, *edgecolor, theme.patch_linewidth, *alpha);
                fill_stroke_polygon(surface, &poly, fill, stroke);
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
                ..
            } => {
                let corners = [
                    [*x, *y],
                    [*x + *width, *y],
                    [*x + *width, *y + *height],
                    [*x, *y + *height],
                ];
                let pts: Vec<[f64; 2]> =
                    corners.iter().filter_map(|p| map_arr(p[0], p[1])).collect();
                let (fill, stroke) = patch_fill_stroke(*facecolor, *edgecolor, *edgewidth, *alpha);
                fill_stroke_polygon(surface, &pts, fill, stroke);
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
                if let Some(center) = map_arr(*pcx, *pcy) {
                    let rad = (radius / (frame.r_max - frame.r_origin).abs().max(1e-12)) * r_outer;
                    let (fill, stroke) =
                        patch_fill_stroke(*facecolor, *edgecolor, *edgewidth, *alpha);
                    fill_stroke_ellipse(surface, center[0], center[1], rad, rad, fill, stroke);
                }
            }
        }
    }
}
