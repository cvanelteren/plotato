use super::fallback::{
    push_chunk_isolated_text, svg_text_needs_chunk_isolation, write_svg_escaped_text,
};
use super::mathtext::push_rich_mathtext_svg;
use super::{
    active_svg_text_mode, font_weight_str, push_opacity_attr, svg_has_rich_mathtext,
    text_anchor_str, write_escaped_xml,
};
use plotato_core::TextMode;
use plotato_layout::PositionedText;
use plotato_style::fmt_fast::{push_fixed1, push_fixed2, push_svg_rgb};
use plotato_style::{
    Color, FontWeight, MathRun, MathRunStyle, TextAlign, parse_mathtext_lines,
    parse_plain_text_lines,
};
use std::fmt::Write as _;

/// Styling and layout parameters for SVG text rendering helpers.
#[derive(Clone, Copy)]
pub(crate) struct SvgTextStyle<'a> {
    pub font_size: f64,
    pub weight: FontWeight,
    pub italic: bool,
    pub color: Color,
    pub align: TextAlign,
    pub rotation_deg: f64,
    pub linespacing: Option<f64>,
    pub halo: Option<(Color, f64)>,
    pub font_family: &'a str,
    pub font_family_attr: Option<&'a str>,
}

impl<'a> SvgTextStyle<'a> {
    #[inline]
    pub(crate) fn plain(
        font_size: f64,
        weight: FontWeight,
        color: Color,
        align: TextAlign,
        rotation_deg: f64,
    ) -> Self {
        Self {
            font_size,
            weight,
            italic: false,
            color,
            align,
            rotation_deg,
            linespacing: None,
            halo: None,
            font_family: "",
            font_family_attr: None,
        }
    }

    #[inline]
    pub(crate) fn with_italic(mut self, italic: bool) -> Self {
        self.italic = italic;
        self
    }

    #[inline]
    pub(crate) fn with_linespacing(mut self, linespacing: Option<f64>) -> Self {
        self.linespacing = linespacing;
        self
    }

    #[inline]
    pub(crate) fn with_halo(mut self, halo: Option<(Color, f64)>) -> Self {
        self.halo = halo;
        self
    }

    #[inline]
    pub(crate) fn with_font_family(mut self, font_family: &'a str) -> Self {
        self.font_family = font_family;
        self
    }

    #[inline]
    pub(crate) fn with_font_family_attr(mut self, font_family_attr: Option<&'a str>) -> Self {
        self.font_family_attr = font_family_attr;
        self
    }
}

#[inline]
pub(crate) fn push_font_family_attr(out: &mut String, font_family: Option<&str>) {
    if let Some(ff) = font_family.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str(" font-family=\"");
        write_escaped_xml(out, ff);
        out.push('"');
    }
}

/// Convert a vertically centered text y-coordinate to an explicit alphabetic baseline y-coordinate.
/// Matches `plotato-export-pdf` and `plotato-render-wgpu` (`cy + 0.34 * font_size`) so vertical
/// alignment is consistent across librsvg, resvg, browsers, Inkscape, PDF, and PNG.
#[inline]
pub(crate) fn svg_baseline_y(cy: f64, font_size: f64) -> f64 {
    cy + 0.34 * font_size
}

pub(crate) fn push_positioned_text(out: &mut String, pt: &PositionedText) {
    if pt.text.is_empty() {
        return;
    }
    push_text(
        out,
        &pt.text,
        (pt.x, pt.y),
        SvgTextStyle::plain(pt.font_size, pt.weight, pt.color, pt.align, pt.rotation_deg),
    );
}

#[inline]
pub(super) fn svg_math_run_offset_pt(style: MathRunStyle, font_size: f64) -> f64 {
    match style {
        MathRunStyle::Normal => 0.0,
        MathRunStyle::Superscript => -0.32 * font_size,
        MathRunStyle::Subscript => 0.24 * font_size,
    }
}

fn write_svg_math_runs_inline(
    out: &mut String,
    runs: &[MathRun],
    font_size: f64,
    base_italic: bool,
    cur_offset_pt: &mut f64,
) {
    let sub_fs = (font_size * 0.70).max(1.0);
    for run in runs {
        let target = svg_math_run_offset_pt(run.style, font_size);
        let delta = target - *cur_offset_pt;
        *cur_offset_pt = target;
        let eff_italic = run.effective_italic(base_italic);
        let style_override = if eff_italic != base_italic {
            Some(if eff_italic { "italic" } else { "normal" })
        } else {
            None
        };
        match run.style {
            MathRunStyle::Normal => {
                if delta.abs() < 1e-4 && style_override.is_none() {
                    write_svg_escaped_text(out, &run.text);
                } else {
                    out.push_str("<tspan");
                    if let Some(st) = style_override {
                        let _ = write!(out, " font-style=\"{st}\"");
                    }
                    if delta.abs() >= 1e-4 {
                        let _ = write!(out, " dy=\"{delta:.2}\"");
                    }
                    out.push('>');
                    write_svg_escaped_text(out, &run.text);
                    out.push_str("</tspan>");
                }
            }
            MathRunStyle::Superscript | MathRunStyle::Subscript => {
                let _ = write!(out, "<tspan font-size=\"{sub_fs:.2}\"");
                if let Some(st) = style_override {
                    let _ = write!(out, " font-style=\"{st}\"");
                }
                if delta.abs() >= 1e-4 {
                    let _ = write!(out, " dy=\"{delta:.2}\"");
                }
                out.push('>');
                write_svg_escaped_text(out, &run.text);
                out.push_str("</tspan>");
            }
        }
    }
}

/// Emit text content inside an open `<text ...>` element.
///
/// Single-line text without positioned script or italic spans is written verbatim (XML-escaped) so
/// simple SVG output remains byte-identical. Subscript/superscript spans lacking Unicode
/// codepoints emit positioned `<tspan>` elements at 70% font size, math-mode variables emit
/// `<tspan font-style="italic">`, and multi-line text splits on `\n` into stacked `<tspan>`
/// chunks vertically centered around `y`.
pub(crate) fn write_svg_text_body(out: &mut String, raw_text: &str, x: f64, font_size: f64) {
    write_svg_text_body_with_linespacing_styled(out, raw_text, x, font_size, None, false);
}

pub(crate) fn write_svg_text_body_with_linespacing_styled(
    out: &mut String,
    raw_text: &str,
    x: f64,
    font_size: f64,
    linespacing: Option<f64>,
    base_italic: bool,
) {
    if raw_text.is_empty() {
        return;
    }
    let plain_mode = active_svg_text_mode() == TextMode::Plain;
    let is_simple_single_line = if plain_mode {
        !raw_text
            .as_bytes()
            .iter()
            .any(|&b| b == b'\n' || b == b'\r')
    } else {
        !raw_text
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'$' | b'\\' | b'\n' | b'\r'))
    };
    if is_simple_single_line {
        write_svg_escaped_text(out, raw_text);
        return;
    }
    let lines = if plain_mode {
        parse_plain_text_lines(raw_text)
    } else {
        parse_mathtext_lines(raw_text)
    };
    if lines.is_empty() {
        return;
    }
    if lines.len() == 1 {
        let line = &lines[0];
        if line.len() == 1
            && line[0].style == MathRunStyle::Normal
            && line[0].effective_italic(base_italic) == base_italic
        {
            write_svg_escaped_text(out, &line[0].text);
            return;
        }
        let mut cur_offset = 0.0_f64;
        write_svg_math_runs_inline(out, line, font_size, base_italic, &mut cur_offset);
        return;
    }

    let has_styled_runs = lines.iter().any(|line| {
        line.iter().any(|r| {
            r.style != MathRunStyle::Normal || r.effective_italic(base_italic) != base_italic
        })
    });

    let custom_ls = linespacing.filter(|v| v.is_finite() && *v > 0.0);
    let ls_em = custom_ls.unwrap_or(1.2);
    let n = lines.len();
    if !has_styled_runs {
        let first_dy = -0.5 * ls_em * (n.saturating_sub(1) as f64);
        for (idx, line) in lines.iter().enumerate() {
            if idx == 0 {
                if first_dy.abs() > 1e-6 {
                    let _ = write!(out, "<tspan x=\"{x:.2}\" dy=\"{first_dy:.2}em\">");
                } else {
                    let _ = write!(out, "<tspan x=\"{x:.2}\">");
                }
            } else if custom_ls.is_none() {
                let _ = write!(out, "<tspan x=\"{x:.2}\" dy=\"1.2em\">");
            } else {
                let _ = write!(out, "<tspan x=\"{x:.2}\" dy=\"{ls_em:.2}em\">");
            }
            for run in line {
                write_svg_escaped_text(out, &run.text);
            }
            out.push_str("</tspan>");
        }
        return;
    }

    let line_step_pt = ls_em * font_size;
    let first_dy_pt = -0.5 * (n.saturating_sub(1) as f64) * line_step_pt;
    let sub_fs = (font_size * 0.70).max(1.0);
    let mut cur_offset = 0.0_f64;

    for (idx, line) in lines.iter().enumerate() {
        let base_dy = if idx == 0 {
            first_dy_pt
        } else {
            line_step_pt - cur_offset
        };
        if line.is_empty() {
            cur_offset = 0.0;
            if idx == 0 && base_dy.abs() < 1e-4 {
                let _ = write!(out, "<tspan x=\"{x:.2}\"></tspan>");
            } else {
                let _ = write!(out, "<tspan x=\"{x:.2}\" dy=\"{base_dy:.2}\"></tspan>");
            }
            continue;
        }

        let first = &line[0];
        let target0 = svg_math_run_offset_pt(first.style, font_size);
        let dy0 = base_dy + target0;
        cur_offset = target0;

        let _ = write!(out, "<tspan x=\"{x:.2}\"");
        if matches!(
            first.style,
            MathRunStyle::Superscript | MathRunStyle::Subscript
        ) {
            let _ = write!(out, " font-size=\"{sub_fs:.2}\"");
        }
        let first_eff_italic = first.effective_italic(base_italic);
        if first_eff_italic != base_italic {
            let st = if first_eff_italic { "italic" } else { "normal" };
            let _ = write!(out, " font-style=\"{st}\"");
        }
        if idx > 0 || dy0.abs() > 1e-4 {
            let _ = write!(out, " dy=\"{dy0:.2}\"");
        }
        out.push('>');
        write_svg_escaped_text(out, &first.text);
        out.push_str("</tspan>");

        if line.len() > 1 {
            write_svg_math_runs_inline(out, &line[1..], font_size, base_italic, &mut cur_offset);
        }
    }
}

pub(crate) fn push_positioned_text_halo(
    out: &mut String,
    pt: &PositionedText,
    halo_color: Color,
    halo_width: f64,
) {
    if pt.text.is_empty() || !pt.x.is_finite() || !pt.y.is_finite() {
        return;
    }
    let style = SvgTextStyle::plain(pt.font_size, pt.weight, pt.color, pt.align, pt.rotation_deg)
        .with_halo(Some((halo_color, halo_width)));
    if svg_has_rich_mathtext(&pt.text) {
        push_rich_mathtext_svg(out, &pt.text, (pt.x, pt.y), (pt.x, pt.y), style);
        return;
    }
    if svg_text_needs_chunk_isolation(&pt.text) {
        push_chunk_isolated_text(out, &pt.text, (pt.x, pt.y), (pt.x, pt.y), style);
        return;
    }
    let anchor = text_anchor_str(pt.align);
    let baseline_y = svg_baseline_y(pt.y, pt.font_size);
    out.push_str("<text x=\"");
    push_fixed2(out, pt.x);
    out.push_str("\" y=\"");
    push_fixed2(out, baseline_y);
    out.push_str("\" font-size=\"");
    push_fixed2(out, pt.font_size);
    out.push('"');
    if let Some(w) = font_weight_str(pt.weight) {
        out.push_str(" font-weight=\"");
        out.push_str(w);
        out.push('"');
    }
    out.push_str(" fill=\"");
    push_svg_rgb(out, pt.color);
    out.push('"');
    push_opacity_attr(out, "fill-opacity", pt.color.a);
    if halo_color.a > 0.0 && halo_width.is_finite() && halo_width > 0.0 {
        out.push_str(" paint-order=\"stroke\" stroke=\"");
        push_svg_rgb(out, halo_color);
        out.push_str("\" stroke-width=\"");
        push_fixed1(out, halo_width);
        out.push_str("\" stroke-linejoin=\"round\"");
        push_opacity_attr(out, "stroke-opacity", halo_color.a);
    }
    out.push_str(" text-anchor=\"");
    out.push_str(anchor);
    out.push('"');
    if pt.rotation_deg.abs() > 1e-6 && pt.rotation_deg.is_finite() {
        out.push_str(" transform=\"rotate(");
        push_fixed2(out, pt.rotation_deg);
        out.push_str(", ");
        push_fixed2(out, pt.x);
        out.push_str(", ");
        push_fixed2(out, pt.y);
        out.push_str(")\"");
    }
    out.push('>');
    write_svg_text_body(out, &pt.text, pt.x, pt.font_size);
    out.push_str("</text>\n");
}

pub(crate) fn push_text(out: &mut String, text: &str, pos: (f64, f64), style: SvgTextStyle<'_>) {
    let (x, y) = pos;
    if text.is_empty() || !x.is_finite() || !y.is_finite() {
        return;
    }
    if svg_has_rich_mathtext(text) {
        push_rich_mathtext_svg(out, text, pos, pos, style);
        return;
    }
    if svg_text_needs_chunk_isolation(text) {
        push_chunk_isolated_text(out, text, pos, pos, style);
        return;
    }
    let anchor = text_anchor_str(style.align);
    let baseline_y = svg_baseline_y(y, style.font_size);
    out.push_str("<text x=\"");
    push_fixed2(out, x);
    out.push_str("\" y=\"");
    push_fixed2(out, baseline_y);
    out.push_str("\" font-size=\"");
    push_fixed2(out, style.font_size);
    out.push('"');
    push_font_family_attr(out, style.font_family_attr);
    if let Some(w) = font_weight_str(style.weight) {
        out.push_str(" font-weight=\"");
        out.push_str(w);
        out.push('"');
    }
    if style.italic {
        out.push_str(" font-style=\"italic\"");
    }
    out.push_str(" fill=\"");
    push_svg_rgb(out, style.color);
    out.push('"');
    push_opacity_attr(out, "fill-opacity", style.color.a);
    out.push_str(" text-anchor=\"");
    out.push_str(anchor);
    out.push('"');
    if style.rotation_deg.abs() > 1e-6 && style.rotation_deg.is_finite() {
        out.push_str(" transform=\"rotate(");
        push_fixed2(out, style.rotation_deg);
        out.push_str(", ");
        push_fixed2(out, x);
        out.push_str(", ");
        push_fixed2(out, y);
        out.push_str(")\"");
    }
    out.push('>');
    write_svg_text_body_with_linespacing_styled(out, text, x, style.font_size, None, style.italic);
    out.push_str("</text>\n");
}
