//! Polar projection patch tessellation for WGPU (`Polygon`, `HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`, `Circle`, `Arrow`).

use plotato_core::PatchSpec;
use plotato_core::polar_marks::PolarFrame;
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, Theme};

use crate::tessellate::{SceneBuilder, color_to_arr};
use crate::text::TextLabel;

use super::cartesian::{
    push_arrow_2d, push_circle_fill, push_circle_outline, push_polygon_ear_clip,
};

fn fill_stroke_polar_poly(
    sb: &mut SceneBuilder<'_>,
    pts: &[(f64, f64)],
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    if pts.len() < 3 {
        return;
    }
    let fill_col = color_to_arr(facecolor, alpha);
    if fill_col[3] > 0.0 {
        push_polygon_ear_clip(&mut sb.b2, pts, fill_col);
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let ec_arr = color_to_arr(ec, alpha);
        if ec_arr[3] > 0.0 {
            let mut closed = Vec::with_capacity(pts.len() + 1);
            closed.extend_from_slice(pts);
            closed.push(pts[0]);
            sb.b2.push_solid_polyline(&closed, edgewidth, ec_arr);
        }
    }
}

pub(super) fn tessellate_polar_patches(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    frame: &PolarFrame,
    theme: &Theme,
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
                ..
            } => {
                let pts: Vec<(f64, f64)> = points
                    .iter()
                    .filter_map(|p| frame.map_point(p[0], p[1]))
                    .collect();
                fill_stroke_polar_poly(sb, &pts, *facecolor, *edgecolor, *edgewidth, *alpha);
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
                    let col = color_to_arr(*color, *alpha);
                    if col[3] > 0.0 && pts.len() >= 2 {
                        sb.b2.push_polyline(&pts, *linewidth, *linestyle, col);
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
                    let col = color_to_arr(*color, *alpha);
                    if col[3] > 0.0 {
                        let p0 = (cx + r_start * a.cos(), cy - r_start * a.sin());
                        let p1 = (cx + r_end * a.cos(), cy - r_end * a.sin());
                        sb.b2.push_polyline(&[p0, p1], *linewidth, *linestyle, col);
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
                let r_a = frame.r_frac(*ymin).unwrap_or(0.0) * r_outer;
                let r_b = frame.r_frac(*ymax).unwrap_or(0.0) * r_outer;
                let mut poly = frame.sample_arc_pts(r_a.max(r_b), 96);
                poly.extend(frame.sample_arc_pts(r_a.min(r_b), 96).into_iter().rev());
                fill_stroke_polar_poly(
                    sb,
                    &poly,
                    *color,
                    *edgecolor,
                    theme.patch_linewidth,
                    *alpha,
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
                fill_stroke_polar_poly(
                    sb,
                    &poly,
                    *color,
                    *edgecolor,
                    theme.patch_linewidth,
                    *alpha,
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
                fill_stroke_polar_poly(sb, &pts, *facecolor, *edgecolor, *edgewidth, *alpha);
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
                    let fc = color_to_arr(*facecolor, *alpha);
                    if fc[3] > 0.0 {
                        push_circle_fill(&mut sb.b2, px, py, rad, 48, fc);
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let ec_arr = color_to_arr(*ec, *alpha);
                        if ec_arr[3] > 0.0 {
                            push_circle_outline(&mut sb.b2, px, py, rad, 48, *edgewidth, ec_arr);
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
                    let col = color_to_arr(*color, 1.0);
                    push_arrow_2d(
                        &mut sb.b2,
                        [p_tail.0, p_tail.1],
                        [p_tip.0, p_tip.1],
                        *linewidth,
                        (*head_length, *head_width),
                        col,
                    );
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        sb.labels.push(TextLabel {
                            text: txt.to_string(),
                            x_pt: p_tail.0,
                            y_pt: p_tail.1,
                            font_size_pt: font_size.unwrap_or(theme.font_size),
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
