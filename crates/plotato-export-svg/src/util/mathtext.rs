use super::fallback::{
    SegmentRunStyle, str_needs_chunk_isolation, write_svg_escaped_text,
    write_svg_positioned_segments,
};
use super::text::{SvgTextStyle, push_font_family_attr};
use super::{push_opacity_attr, with_active_svg_font_family};
use plotato_style::{
    FontWeight, MathFontStyle, MathPrimitive, TextAlign, layout_mathtext_with_linespacing_styled,
};
use std::fmt::Write as _;

/// Render rich 2D mathtext (`\frac`, `\sqrt`, `\overline`, `\underline`, matrices, extensible
/// delimiters, math alphabets, wide accents, explicit spacing) as a positioned SVG `<g>` group,
/// rotating around an explicit `pivot`.
pub(crate) fn push_rich_mathtext_svg(
    out: &mut String,
    text: &str,
    pos: (f64, f64),
    pivot: (f64, f64),
    style: SvgTextStyle<'_>,
) {
    let (x, y) = pos;
    let (pivot_x, pivot_y) = pivot;
    let ls = style
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let bold = matches!(style.weight, FontWeight::Bold);
    let layout = with_active_svg_font_family(style.font_family, |fam| {
        layout_mathtext_with_linespacing_styled(text, style.font_size, bold, style.italic, ls, fam)
    });
    if layout.lines.is_empty() {
        return;
    }

    let rotated = style.rotation_deg.is_finite() && style.rotation_deg.abs() > 1e-6;
    out.push_str("<g");
    push_font_family_attr(out, style.font_family_attr);
    if rotated {
        let _ = write!(
            out,
            " transform=\"rotate({:.2}, {pivot_x:.2}, {pivot_y:.2})\"",
            style.rotation_deg
        );
    }
    out.push_str(">\n");

    let rgb = style.color.to_svg_rgb();
    let halo_active = style
        .halo
        .filter(|(hc, hw)| hc.a > 0.0 && hw.is_finite() && *hw > 0.0);

    for (line_idx, line) in layout.lines.iter().enumerate() {
        let base_y = y + layout.line_baselines_pt[line_idx];
        let start_x = match style.align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * line.width_pt,
            TextAlign::Right => x - line.width_pt,
        };

        for span in &line.spans {
            if span.text.is_empty() {
                continue;
            }
            let sx = start_x + span.x_pt;
            let sy = base_y + span.baseline_y_pt;
            let _ = write!(
                out,
                "<text x=\"{sx:.2}\" y=\"{sy:.2}\" font-size=\"{:.2}\"",
                span.font_size_pt
            );
            if span.font_style.is_bold() {
                out.push_str(" font-weight=\"bold\"");
            } else if matches!(style.weight, FontWeight::Medium) {
                out.push_str(" font-weight=\"500\"");
            }
            if span.font_style.is_italic() {
                out.push_str(" font-style=\"italic\"");
            }
            match span.font_style {
                MathFontStyle::Mono => {
                    out.push_str(" font-family=\"DejaVu Sans Mono, Liberation Mono, monospace\"");
                }
                MathFontStyle::Sans => {
                    out.push_str(" font-family=\"TeX Gyre Heros, DejaVu Sans, sans-serif\"");
                }
                _ => {}
            }
            let _ = write!(out, " fill=\"{rgb}\"");
            push_opacity_attr(out, "fill-opacity", style.color.a);
            if let Some((hc, hw)) = halo_active {
                let _ = write!(
                    out,
                    " paint-order=\"stroke\" stroke=\"{}\" stroke-width=\"{hw:.2}\" stroke-linejoin=\"round\"",
                    hc.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", hc.a);
            }
            out.push_str(" text-anchor=\"start\">");
            if str_needs_chunk_isolation(&span.text) {
                let mut cur_x = sx;
                let span_fam_override = match span.font_style {
                    MathFontStyle::Mono => "DejaVu Sans Mono, Liberation Mono, monospace",
                    MathFontStyle::Sans => "TeX Gyre Heros, DejaVu Sans, sans-serif",
                    _ => style.font_family,
                };
                with_active_svg_font_family(span_fam_override, |fam| {
                    write_svg_positioned_segments(
                        out,
                        &span.text,
                        &mut cur_x,
                        SegmentRunStyle {
                            font_size: span.font_size_pt,
                            bold: span.font_style.is_bold(),
                            italic: span.font_style.is_italic(),
                            font_family: fam,
                            extra_tspan_attrs: "",
                        },
                    );
                });
            } else {
                write_svg_escaped_text(out, &span.text);
            }
            out.push_str("</text>\n");
        }

        for prim in &line.primitives {
            match prim {
                MathPrimitive::Rule {
                    x0,
                    y: py,
                    x1,
                    thickness,
                } => {
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{rgb}\" stroke-width=\"{thickness:.2}\" stroke-linecap=\"butt\"",
                        start_x + x0,
                        base_y + py,
                        start_x + x1,
                        base_y + py
                    );
                    push_opacity_attr(out, "stroke-opacity", style.color.a);
                    out.push_str("/>\n");
                }
                MathPrimitive::Polyline {
                    points,
                    stroke_width,
                } => {
                    if points.len() < 2 {
                        continue;
                    }
                    out.push_str("<path d=\"");
                    for (idx, (px, py)) in points.iter().enumerate() {
                        if idx == 0 {
                            let _ = write!(out, "M {:.2} {:.2}", start_x + px, base_y + py);
                        } else {
                            let _ = write!(out, " L {:.2} {:.2}", start_x + px, base_y + py);
                        }
                    }
                    let _ = write!(
                        out,
                        "\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\""
                    );
                    push_opacity_attr(out, "stroke-opacity", style.color.a);
                    out.push_str("/>\n");
                }
                MathPrimitive::Dot { cx, cy, radius } => {
                    let _ = write!(
                        out,
                        "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{radius:.2}\" fill=\"{rgb}\"",
                        start_x + cx,
                        base_y + cy
                    );
                    push_opacity_attr(out, "fill-opacity", style.color.a);
                    out.push_str("/>\n");
                }
            }
        }
    }

    out.push_str("</g>\n");
}
