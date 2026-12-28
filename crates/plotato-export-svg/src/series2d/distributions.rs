use crate::util::push_opacity_attr;
use plotato_style::Color;
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};

#[derive(Clone, Copy)]
pub(super) struct RectStyle {
    pub color: Color,
    pub fill_alpha: f32,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
}

#[inline]
fn push_rect_open(out: &mut String, rx: f64, ry: f64, rw: f64, rh: f64) {
    out.push_str("<rect x=\"");
    push_fixed2(out, rx);
    out.push_str("\" y=\"");
    push_fixed2(out, ry);
    out.push_str("\" width=\"");
    push_fixed2(out, rw);
    out.push_str("\" height=\"");
    push_fixed2(out, rh);
    out.push('"');
}

pub(super) fn emit_rect(out: &mut String, rect: [f64; 4], style: RectStyle) {
    emit_hatched_rect(out, rect, style, None);
}

pub(super) fn emit_hatched_rect(
    out: &mut String,
    rect: [f64; 4],
    style: RectStyle,
    hatch_id: Option<&str>,
) {
    let [rx, ry, rw, rh] = rect;
    let RectStyle {
        color,
        fill_alpha,
        edgecolor,
        edgewidth,
        alpha,
    } = style;
    if let Some(pat_id) = hatch_id {
        if fill_alpha > 0.0 {
            push_rect_open(out, rx, ry, rw, rh);
            out.push_str(" fill=\"");
            push_svg_rgb(out, color);
            out.push('"');
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        push_rect_open(out, rx, ry, rw, rh);
        out.push_str(" fill=\"url(#");
        out.push_str(pat_id);
        out.push_str(")\"");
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
        out.push_str("/>\n");
        return;
    }

    push_rect_open(out, rx, ry, rw, rh);
    if fill_alpha > 0.0 {
        out.push_str(" fill=\"");
        push_svg_rgb(out, color);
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
    out.push_str("/>\n");
}
