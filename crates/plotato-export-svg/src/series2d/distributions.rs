use crate::util::push_opacity_attr;
use plotato_style::Color;
use std::fmt::Write as _;

#[derive(Clone, Copy)]
pub(super) struct RectStyle {
    pub color: Color,
    pub fill_alpha: f32,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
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
            let _ = write!(
                out,
                "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{}\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(
            out,
            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"url(#{pat_id})\""
        );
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
        out.push_str("/>\n");
        return;
    }

    let _ = write!(
        out,
        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\""
    );
    if fill_alpha > 0.0 {
        let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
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
    out.push_str("/>\n");
}
