use crate::util::push_opacity_attr;
use plotato_style::{Color, MarkerShape};
use std::fmt::Write as _;

/// Style parameters for rendering a single SVG marker.
#[derive(Clone, Copy)]
pub(crate) struct MarkerStyle {
    pub size_pt: f64,
    pub fill: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
}

/// Render a single marker centered at `pos` with `style.size_pt` (diameter in points).
pub(crate) fn push_marker(
    out: &mut String,
    shape: MarkerShape,
    pos: (f64, f64),
    style: MarkerStyle,
) {
    let (cx, cy) = pos;
    let MarkerStyle {
        size_pt,
        fill,
        edgecolor,
        edgewidth,
        alpha,
    } = style;
    if shape == MarkerShape::None || !cx.is_finite() || !cy.is_finite() || size_pt <= 0.0 {
        return;
    }
    let r = 0.5 * size_pt;
    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
    if fill_alpha <= 0.0 && edgecolor.is_none() {
        return;
    }

    match shape {
        MarkerShape::None => {}
        MarkerShape::Circle => {
            let _ = write!(out, "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\"");
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Square => {
            let side = 1.75 * r;
            let half = 0.5 * side;
            let _ = write!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{side:.2}\" height=\"{side:.2}\"",
                cx - half,
                cy - half
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleUp => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.8660254;
            let dy_bot = r_tri * 0.55;
            let _ = write!(
                out,
                "<polygon points=\"{cx:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"",
                cy - r_tri,
                cx + dx,
                cy + dy_bot,
                cx - dx,
                cy + dy_bot
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleDown => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.8660254;
            let dy_top = r_tri * 0.55;
            let _ = write!(
                out,
                "<polygon points=\"{cx:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"",
                cy + r_tri,
                cx + dx,
                cy - dy_top,
                cx - dx,
                cy - dy_top
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Diamond => {
            let r_d = r * 1.12;
            let _ = write!(
                out,
                "<polygon points=\"{cx:.2},{:.2} {:.2},{cy:.2} {cx:.2},{:.2} {:.2},{cy:.2}\"",
                cy - r_d,
                cx + r_d,
                cy + r_d,
                cx - r_d
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Plus => {
            let stroke_w = (r * 0.45).max(edgewidth).max(0.8);
            let (stroke_col, stroke_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let _ = write!(
                out,
                "<path d=\"M {:.2} {cy:.2} L {:.2} {cy:.2} M {cx:.2} {:.2} L {cx:.2} {:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_w:.2}\" stroke-linecap=\"butt\"",
                cx - r,
                cx + r,
                cy - r,
                cy + r,
                stroke_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Cross => {
            let d = r * 0.78;
            let stroke_w = (r * 0.45).max(edgewidth).max(0.8);
            let (stroke_col, stroke_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let _ = write!(
                out,
                "<path d=\"M {:.2} {:.2} L {:.2} {:.2} M {:.2} {:.2} L {:.2} {:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_w:.2}\" stroke-linecap=\"butt\"",
                cx - d,
                cy - d,
                cx + d,
                cy + d,
                cx - d,
                cy + d,
                cx + d,
                cy - d,
                stroke_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Star => {
            let r_outer = r * 1.2;
            let r_inner = r * 0.48;
            out.push_str("<polygon points=\"");
            for i in 0..10 {
                let rad = if i % 2 == 0 { r_outer } else { r_inner };
                let angle =
                    -std::f64::consts::FRAC_PI_2 + (i as f64) * (std::f64::consts::PI / 5.0);
                let px = cx + rad * angle.cos();
                let py = cy + rad * angle.sin();
                if i > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Hexagon => {
            let r_hex = r * 1.08;
            out.push_str("<polygon points=\"");
            for i in 0..6 {
                let angle =
                    -std::f64::consts::FRAC_PI_6 + (i as f64) * (std::f64::consts::PI / 3.0);
                let px = cx + r_hex * angle.cos();
                let py = cy + r_hex * angle.sin();
                if i > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::HalfCircleLeft => {
            // Left filled semicircle + optional full circular outline (Strogatz half-stable marker)
            if fill_alpha > 0.0 {
                let _ = write!(
                    out,
                    "<path d=\"M {cx:.2} {:.2} A {r:.2} {r:.2} 0 0 0 {cx:.2} {:.2} Z\" fill=\"{}\"",
                    cy - r,
                    cy + r,
                    fill.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", fill_alpha);
                out.push_str("/>\n");
            }
            if let Some(ec) = edgecolor
                && edgewidth > 0.0
            {
                let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
                if stroke_alpha > 0.0 {
                    let _ = write!(
                        out,
                        "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                    out.push_str("/>\n");
                }
            }
        }
        MarkerShape::HLine => {
            let stroke_w = (r * 0.45).max(edgewidth).max(0.8);
            let (stroke_col, stroke_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let _ = write!(
                out,
                "<path d=\"M {:.2} {cy:.2} L {:.2} {cy:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_w:.2}\" stroke-linecap=\"butt\"",
                cx - r,
                cx + r,
                stroke_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str("/>\n");
        }
        MarkerShape::VLine => {
            let stroke_w = (r * 0.45).max(edgewidth).max(0.8);
            let (stroke_col, stroke_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let _ = write!(
                out,
                "<path d=\"M {cx:.2} {:.2} L {cx:.2} {:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_w:.2}\" stroke-linecap=\"butt\"",
                cy - r,
                cy + r,
                stroke_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str("/>\n");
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
            out.push_str("<polygon points=\"");
            for (i, &(px, py)) in pts.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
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
            out.push_str("<polygon points=\"");
            for (i, &(px, py)) in pts.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleRight => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.8660254;
            let dx_left = r_tri * 0.55;
            let _ = write!(
                out,
                "<polygon points=\"{:.2},{cy:.2} {:.2},{:.2} {:.2},{:.2}\"",
                cx + r_tri,
                cx - dx_left,
                cy + dy,
                cx - dx_left,
                cy - dy
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleLeft => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.8660254;
            let dx_right = r_tri * 0.55;
            let _ = write!(
                out,
                "<polygon points=\"{:.2},{cy:.2} {:.2},{:.2} {:.2},{:.2}\"",
                cx - r_tri,
                cx + dx_right,
                cy - dy,
                cx + dx_right,
                cy + dy
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Pentagon => {
            let r_p = r * 1.1;
            out.push_str("<polygon points=\"");
            for i in 0..5 {
                let angle =
                    -std::f64::consts::FRAC_PI_2 + (i as f64) * (2.0 * std::f64::consts::PI / 5.0);
                let px = cx + r_p * angle.cos();
                let py = cy + r_p * angle.sin();
                if i > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Octagon => {
            let r_o = r * 1.05;
            out.push_str("<polygon points=\"");
            for i in 0..8 {
                let angle = std::f64::consts::FRAC_PI_8 + (i as f64) * std::f64::consts::FRAC_PI_4;
                let px = cx + r_o * angle.cos();
                let py = cy + r_o * angle.sin();
                if i > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Point => {
            let r_pt = r * 0.45;
            let _ = write!(out, "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r_pt:.2}\"");
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Pixel => {
            let half = r * 0.35;
            let side = 2.0 * half;
            let _ = write!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{side:.2}\" height=\"{side:.2}\"",
                cx - half,
                cy - half
            );
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let stroke_w = (r * 0.45).max(edgewidth).max(0.8);
            let (stroke_col, stroke_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let s = r * 0.8660254;
            let h = r * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + r), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - r), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - r, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + r, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            let _ = write!(
                out,
                "<path d=\"M {cx:.2} {cy:.2} L {:.2} {:.2} M {cx:.2} {cy:.2} L {:.2} {:.2} M {cx:.2} {cy:.2} L {:.2} {:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_w:.2}\" stroke-linecap=\"butt\"",
                prongs[0].0,
                prongs[0].1,
                prongs[1].0,
                prongs[1].1,
                prongs[2].0,
                prongs[2].1,
                stroke_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str("/>\n");
        }
    }
}

fn push_fill_and_stroke(
    out: &mut String,
    fill: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    if fill_alpha > 0.0 {
        let _ = write!(out, " fill=\"{}\"", fill.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", fill_alpha);
    } else {
        out.push_str(" fill=\"none\"");
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
        if stroke_alpha > 0.0 {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
        }
    }
}
