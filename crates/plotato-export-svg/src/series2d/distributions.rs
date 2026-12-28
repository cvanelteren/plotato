use crate::util::push_opacity_attr;
use plotato_style::Color;
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    color: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    emit_hatched_rect(
        out, rx, ry, rw, rh, color, fill_alpha, edgecolor, edgewidth, alpha, None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_hatched_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    color: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch_id: Option<&str>,
) {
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
