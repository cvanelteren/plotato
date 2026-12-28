use crate::util::{push_opacity_attr, push_svg_cmd_xy, push_svg_point_pair};
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use plotato_style::{Color, MarkerShape};

/// Style parameters for rendering a single SVG marker.
#[derive(Clone, Copy)]
pub(crate) struct MarkerStyle {
    pub size_pt: f64,
    pub fill: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
}

#[inline]
fn push_stroke_path_tail(out: &mut String, stroke_col: Color, stroke_w: f64, stroke_alpha: f32) {
    out.push_str("\" fill=\"none\" stroke=\"");
    push_svg_rgb(out, stroke_col);
    out.push_str("\" stroke-width=\"");
    push_fixed2(out, stroke_w);
    out.push_str("\" stroke-linecap=\"butt\"");
    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
    out.push_str("/>\n");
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
            out.push_str("<circle cx=\"");
            push_fixed2(out, cx);
            out.push_str("\" cy=\"");
            push_fixed2(out, cy);
            out.push_str("\" r=\"");
            push_fixed2(out, r);
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Square => {
            let side = 1.75 * r;
            let half = 0.5 * side;
            out.push_str("<rect x=\"");
            push_fixed2(out, cx - half);
            out.push_str("\" y=\"");
            push_fixed2(out, cy - half);
            out.push_str("\" width=\"");
            push_fixed2(out, side);
            out.push_str("\" height=\"");
            push_fixed2(out, side);
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleUp => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.8660254;
            let dy_bot = r_tri * 0.55;
            out.push_str("<polygon points=\"");
            push_svg_point_pair(out, cx, cy - r_tri);
            out.push(' ');
            push_svg_point_pair(out, cx + dx, cy + dy_bot);
            out.push(' ');
            push_svg_point_pair(out, cx - dx, cy + dy_bot);
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleDown => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.8660254;
            let dy_top = r_tri * 0.55;
            out.push_str("<polygon points=\"");
            push_svg_point_pair(out, cx, cy + r_tri);
            out.push(' ');
            push_svg_point_pair(out, cx + dx, cy - dy_top);
            out.push(' ');
            push_svg_point_pair(out, cx - dx, cy - dy_top);
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Diamond => {
            let r_d = r * 1.12;
            out.push_str("<polygon points=\"");
            push_svg_point_pair(out, cx, cy - r_d);
            out.push(' ');
            push_svg_point_pair(out, cx + r_d, cy);
            out.push(' ');
            push_svg_point_pair(out, cx, cy + r_d);
            out.push(' ');
            push_svg_point_pair(out, cx - r_d, cy);
            out.push('"');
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
            out.push_str("<path d=\"");
            push_svg_cmd_xy(out, "M ", cx - r, cy);
            push_svg_cmd_xy(out, " L ", cx + r, cy);
            push_svg_cmd_xy(out, " M ", cx, cy - r);
            push_svg_cmd_xy(out, " L ", cx, cy + r);
            push_stroke_path_tail(out, stroke_col, stroke_w, stroke_alpha);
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
            out.push_str("<path d=\"");
            push_svg_cmd_xy(out, "M ", cx - d, cy - d);
            push_svg_cmd_xy(out, " L ", cx + d, cy + d);
            push_svg_cmd_xy(out, " M ", cx - d, cy + d);
            push_svg_cmd_xy(out, " L ", cx + d, cy - d);
            push_stroke_path_tail(out, stroke_col, stroke_w, stroke_alpha);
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
                push_svg_point_pair(out, px, py);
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
                push_svg_point_pair(out, px, py);
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::HalfCircleLeft => {
            if fill_alpha > 0.0 {
                out.push_str("<path d=\"");
                push_svg_cmd_xy(out, "M ", cx, cy - r);
                out.push_str(" A ");
                push_fixed2(out, r);
                out.push(' ');
                push_fixed2(out, r);
                out.push_str(" 0 0 0 ");
                push_fixed2(out, cx);
                out.push(' ');
                push_fixed2(out, cy + r);
                out.push_str(" Z\" fill=\"");
                push_svg_rgb(out, fill);
                out.push('"');
                push_opacity_attr(out, "fill-opacity", fill_alpha);
                out.push_str("/>\n");
            }
            if let Some(ec) = edgecolor
                && edgewidth > 0.0
            {
                let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
                if stroke_alpha > 0.0 {
                    out.push_str("<circle cx=\"");
                    push_fixed2(out, cx);
                    out.push_str("\" cy=\"");
                    push_fixed2(out, cy);
                    out.push_str("\" r=\"");
                    push_fixed2(out, r);
                    out.push_str("\" fill=\"none\" stroke=\"");
                    push_svg_rgb(out, ec);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, edgewidth);
                    out.push('"');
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
            out.push_str("<path d=\"");
            push_svg_cmd_xy(out, "M ", cx - r, cy);
            push_svg_cmd_xy(out, " L ", cx + r, cy);
            push_stroke_path_tail(out, stroke_col, stroke_w, stroke_alpha);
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
            out.push_str("<path d=\"");
            push_svg_cmd_xy(out, "M ", cx, cy - r);
            push_svg_cmd_xy(out, " L ", cx, cy + r);
            push_stroke_path_tail(out, stroke_col, stroke_w, stroke_alpha);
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
                push_svg_point_pair(out, px, py);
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
                push_svg_point_pair(out, px, py);
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleRight => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.8660254;
            let dx_left = r_tri * 0.55;
            out.push_str("<polygon points=\"");
            push_svg_point_pair(out, cx + r_tri, cy);
            out.push(' ');
            push_svg_point_pair(out, cx - dx_left, cy + dy);
            out.push(' ');
            push_svg_point_pair(out, cx - dx_left, cy - dy);
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::TriangleLeft => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.8660254;
            let dx_right = r_tri * 0.55;
            out.push_str("<polygon points=\"");
            push_svg_point_pair(out, cx - r_tri, cy);
            out.push(' ');
            push_svg_point_pair(out, cx + dx_right, cy - dy);
            out.push(' ');
            push_svg_point_pair(out, cx + dx_right, cy + dy);
            out.push('"');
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
                push_svg_point_pair(out, px, py);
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
                push_svg_point_pair(out, px, py);
            }
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Point => {
            let r_pt = r * 0.45;
            out.push_str("<circle cx=\"");
            push_fixed2(out, cx);
            out.push_str("\" cy=\"");
            push_fixed2(out, cy);
            out.push_str("\" r=\"");
            push_fixed2(out, r_pt);
            out.push('"');
            push_fill_and_stroke(out, fill, fill_alpha, edgecolor, edgewidth, alpha);
            out.push_str("/>\n");
        }
        MarkerShape::Pixel => {
            let half = r * 0.35;
            let side = 2.0 * half;
            out.push_str("<rect x=\"");
            push_fixed2(out, cx - half);
            out.push_str("\" y=\"");
            push_fixed2(out, cy - half);
            out.push_str("\" width=\"");
            push_fixed2(out, side);
            out.push_str("\" height=\"");
            push_fixed2(out, side);
            out.push('"');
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
            out.push_str("<path d=\"");
            push_svg_cmd_xy(out, "M ", cx, cy);
            push_svg_cmd_xy(out, " L ", prongs[0].0, prongs[0].1);
            push_svg_cmd_xy(out, " M ", cx, cy);
            push_svg_cmd_xy(out, " L ", prongs[1].0, prongs[1].1);
            push_svg_cmd_xy(out, " M ", cx, cy);
            push_svg_cmd_xy(out, " L ", prongs[2].0, prongs[2].1);
            push_stroke_path_tail(out, stroke_col, stroke_w, stroke_alpha);
        }
    }
}

#[inline]
fn push_fill_and_stroke(
    out: &mut String,
    fill: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    if fill_alpha > 0.0 {
        out.push_str(" fill=\"");
        push_svg_rgb(out, fill);
        out.push('"');
        push_opacity_attr(out, "fill-opacity", fill_alpha);
    } else {
        out.push_str(" fill=\"none\"");
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
        if stroke_alpha > 0.0 {
            out.push_str(" stroke=\"");
            push_svg_rgb(out, ec);
            out.push_str("\" stroke-width=\"");
            push_fixed2(out, edgewidth);
            out.push('"');
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
        }
    }
}
