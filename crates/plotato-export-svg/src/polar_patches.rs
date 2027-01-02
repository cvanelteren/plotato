//! Polar projection patch rendering for SVG output (polygons, spans, lines, rects, circles, arrows).

use std::fmt::Write as _;

use plotato_core::PatchSpec;
use plotato_core::polar_marks::PolarFrame;
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, TextAlign, Theme};

use crate::hatch::{HatchRegistry, resolve_hatch_color};
use crate::polar::push_polar_simple_line;
use crate::util::{SvgTextStyle, push_dash_attr, push_opacity_attr, push_svg_cmd_xy, push_text};

#[allow(clippy::too_many_arguments)]
fn emit_polar_polygon(
    out: &mut String,
    pts: &[(f64, f64)],
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    if pts.len() < 3 {
        return;
    }
    let mut path_d = String::with_capacity(pts.len() * 18);
    push_svg_cmd_xy(&mut path_d, "M ", pts[0].0, pts[0].1);
    for &(px, py) in &pts[1..] {
        push_svg_cmd_xy(&mut path_d, " L ", px, py);
    }
    path_d.push_str(" Z");

    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
    let pat_id = if !hatch.is_none() {
        let hcol = resolve_hatch_color(facecolor, fill_alpha, edgecolor, theme);
        hatches.register(hatch, hcol, alpha)
    } else {
        None
    };

    let write_edge = |out: &mut String| {
        if let Some(ec) = edgecolor
            && edgewidth > 0.0
            && ec.a * alpha > 0.0
        {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", (ec.a * alpha).clamp(0.0, 1.0));
        } else {
            out.push_str(" stroke=\"none\"");
        }
    };

    if let Some(pid) = pat_id {
        if fill_alpha > 0.0 {
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"{}\"",
                facecolor.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(out, "<path d=\"{path_d}\" fill=\"url(#{pid})\"");
        write_edge(out);
        out.push_str("/>\n");
    } else {
        let _ = write!(out, "<path d=\"{path_d}\"");
        if fill_alpha > 0.0 {
            let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fill_alpha);
        } else {
            out.push_str(" fill=\"none\"");
        }
        write_edge(out);
        out.push_str("/>\n");
    }
}

pub(crate) fn render_polar_patches_svg(
    out: &mut String,
    patches: &[PatchSpec],
    frame: &PolarFrame,
    theme: &Theme,
    axes_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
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
                emit_polar_polygon(
                    out, &pts, *facecolor, *edgecolor, *edgewidth, *alpha, eff_hatch, theme,
                    hatches,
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
                        let mut path_d = String::with_capacity(pts.len() * 16);
                        push_svg_cmd_xy(&mut path_d, "M ", pts[0].0, pts[0].1);
                        for &(px, py) in &pts[1..] {
                            push_svg_cmd_xy(&mut path_d, " L ", px, py);
                        }
                        if frame.is_full_circle {
                            path_d.push_str(" Z");
                        }
                        let _ = write!(
                            out,
                            "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                            color.to_svg_rgb()
                        );
                        push_opacity_attr(
                            out,
                            "stroke-opacity",
                            (color.a * *alpha).clamp(0.0, 1.0),
                        );
                        push_dash_attr(out, *linestyle, *linewidth);
                        out.push_str("/>\n");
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
                    let (x0, y0) = (cx + r_start * a.cos(), cy - r_start * a.sin());
                    let (x1, y1) = (cx + r_end * a.cos(), cy - r_end * a.sin());
                    let _ = write!(
                        out,
                        "<line x1=\"{x0:.2}\" y1=\"{y0:.2}\" x2=\"{x1:.2}\" y2=\"{y1:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", (color.a * *alpha).clamp(0.0, 1.0));
                    push_dash_attr(out, *linestyle, *linewidth);
                    out.push_str("/>\n");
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
                emit_polar_polygon(
                    out,
                    &poly,
                    *color,
                    *edgecolor,
                    theme.patch_linewidth,
                    *alpha,
                    eff_hatch,
                    theme,
                    hatches,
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
                emit_polar_polygon(
                    out,
                    &poly,
                    *color,
                    *edgecolor,
                    theme.patch_linewidth,
                    *alpha,
                    eff_hatch,
                    theme,
                    hatches,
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
                emit_polar_polygon(
                    out, &pts, *facecolor, *edgecolor, *edgewidth, *alpha, eff_hatch, theme,
                    hatches,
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
                    let fill_alpha = (facecolor.a * *alpha).clamp(0.0, 1.0);
                    let _ = write!(out, "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{rad:.2}\"");
                    if fill_alpha > 0.0 {
                        let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                        push_opacity_attr(out, "fill-opacity", fill_alpha);
                    } else {
                        out.push_str(" fill=\"none\"");
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                        && ec.a * *alpha > 0.0
                    {
                        let _ = write!(
                            out,
                            " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                            ec.to_svg_rgb()
                        );
                        push_opacity_attr(out, "stroke-opacity", (ec.a * *alpha).clamp(0.0, 1.0));
                    } else {
                        out.push_str(" stroke=\"none\"");
                    }
                    out.push_str("/>\n");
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
                            push_polar_simple_line(
                                out,
                                p_tail,
                                base,
                                *color,
                                linewidth.max(0.5),
                                color.a,
                            );
                        }
                        let b1 = (base.0 + nx * hw, base.1 + ny * hw);
                        let b2 = (base.0 - nx * hw, base.1 - ny * hw);
                        let _ = write!(
                            out,
                            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
                            p_tip.0,
                            p_tip.1,
                            b1.0,
                            b1.1,
                            b2.0,
                            b2.1,
                            color.to_svg_rgb()
                        );
                        push_opacity_attr(out, "fill-opacity", color.a);
                        out.push_str("/>\n");
                    }
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        push_text(
                            out,
                            txt,
                            p_tail,
                            SvgTextStyle::plain(
                                font_size.unwrap_or(theme.font_size),
                                FontWeight::Normal,
                                *color,
                                TextAlign::Center,
                                0.0,
                            ),
                        );
                    }
                }
            }
        }
    }
}
