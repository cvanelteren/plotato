use plotato_core::{ColorNorm, ScaleKind, scale_normalize};
use plotato_layout::{PositionedText, Rect};
use plotato_style::{
    Color, FontWeight, LineStyle, MathRun, MathRunStyle, TextAlign, is_combining_mark,
    parse_mathtext_lines,
};
use std::fmt::Write as _;

/// Escape XML special characters (`&`, `<`, `>`, `"`, `'`) into `out`.
pub fn write_escaped_xml(out: &mut String, s: &str) {
    if !s
        .bytes()
        .any(|b| matches!(b, b'&' | b'<' | b'>' | b'"' | b'\''))
    {
        out.push_str(s);
        return;
    }
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
}

pub fn font_weight_str(weight: FontWeight) -> Option<&'static str> {
    match weight {
        FontWeight::Normal => None,
        FontWeight::Medium => Some("500"),
        FontWeight::Bold => Some("bold"),
    }
}

pub fn text_anchor_str(align: TextAlign) -> &'static str {
    match align {
        TextAlign::Left => "start",
        TextAlign::Center => "middle",
        TextAlign::Right => "end",
    }
}

pub fn push_opacity_attr(out: &mut String, attr_name: &str, alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a < 0.999 {
        let _ = write!(out, " {attr_name}=\"{a:.3}\"");
    }
}

pub fn push_dash_attr(out: &mut String, linestyle: LineStyle, linewidth: f64) {
    let dashes = linestyle.dash_array(linewidth);
    if dashes.is_empty() {
        return;
    }
    out.push_str(" stroke-dasharray=\"");
    for (i, d) in dashes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{d:.2}");
    }
    out.push('"');
}

pub fn push_custom_dash_attr(
    out: &mut String,
    linestyle: LineStyle,
    linewidth: f64,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
) {
    let custom = dash_pattern.and_then(plotato_style::normalize_dash_pattern);
    if let Some(dashes) = custom {
        out.push_str(" stroke-dasharray=\"");
        for (i, d) in dashes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d:.2}");
        }
        out.push('"');
    } else {
        push_dash_attr(out, linestyle, linewidth);
    }
    if let Some(off) = dash_offset.filter(|v| v.is_finite()) {
        let _ = write!(out, " stroke-dashoffset=\"{off:.2}\"");
    }
}

pub fn push_positioned_text(out: &mut String, pt: &PositionedText) {
    if pt.text.is_empty() {
        return;
    }
    push_text(
        out,
        &pt.text,
        pt.x,
        pt.y,
        pt.font_size,
        pt.weight,
        pt.color,
        pt.align,
        pt.rotation_deg,
    );
}

/// Escape XML text, wrapping any `base + combining mark` cluster (e.g. `D̂`, `λ̂`, `α̂`)
/// in a `DejaVu Sans` `<tspan>` so fonts without GPOS combining mark support (like
/// TeX Gyre Heros in `resvg`) never drop the accent.
fn write_svg_escaped_text(out: &mut String, s: &str) {
    if !s.chars().any(is_combining_mark) {
        write_escaped_xml(out, s);
        return;
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut plain = String::new();
    while i < chars.len() {
        let mut end = i + 1;
        while end < chars.len() && is_combining_mark(chars[end]) {
            end += 1;
        }
        if end > i + 1 {
            if !plain.is_empty() {
                write_escaped_xml(out, &plain);
                plain.clear();
            }
            out.push_str("<tspan font-family=\"DejaVu Sans, sans-serif\">");
            let cluster: String = chars[i..end].iter().collect();
            write_escaped_xml(out, &cluster);
            out.push_str("</tspan>");
        } else {
            plain.push(chars[i]);
        }
        i = end;
    }
    if !plain.is_empty() {
        write_escaped_xml(out, &plain);
    }
}

#[inline]
fn svg_math_run_offset_pt(style: MathRunStyle, font_size: f64) -> f64 {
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
    cur_offset_pt: &mut f64,
) {
    let sub_fs = (font_size * 0.70).max(1.0);
    for run in runs {
        let target = svg_math_run_offset_pt(run.style, font_size);
        let delta = target - *cur_offset_pt;
        *cur_offset_pt = target;
        match run.style {
            MathRunStyle::Normal => {
                if delta.abs() < 1e-4 {
                    write_svg_escaped_text(out, &run.text);
                } else {
                    let _ = write!(out, "<tspan dy=\"{delta:.2}\">");
                    write_svg_escaped_text(out, &run.text);
                    out.push_str("</tspan>");
                }
            }
            MathRunStyle::Superscript | MathRunStyle::Subscript => {
                if delta.abs() < 1e-4 {
                    let _ = write!(out, "<tspan font-size=\"{sub_fs:.2}\">");
                } else {
                    let _ = write!(out, "<tspan font-size=\"{sub_fs:.2}\" dy=\"{delta:.2}\">");
                }
                write_svg_escaped_text(out, &run.text);
                out.push_str("</tspan>");
            }
        }
    }
}

/// Emit text content inside an open `<text ...>` element.
///
/// Single-line text without positioned script spans is written verbatim (XML-escaped) so
/// simple SVG output remains byte-identical. Subscript/superscript spans lacking Unicode
/// codepoints emit positioned `<tspan>` elements at 70% font size, and multi-line text
/// splits on `\n` into stacked `<tspan>` chunks vertically centered around `y`.
pub fn write_svg_text_body(out: &mut String, raw_text: &str, x: f64, font_size: f64) {
    write_svg_text_body_with_linespacing(out, raw_text, x, font_size, None);
}

pub fn write_svg_text_body_with_linespacing(
    out: &mut String,
    raw_text: &str,
    x: f64,
    font_size: f64,
    linespacing: Option<f64>,
) {
    let lines = parse_mathtext_lines(raw_text);
    if lines.is_empty() {
        return;
    }
    if lines.len() == 1 {
        let line = &lines[0];
        if line.len() == 1 && line[0].style == MathRunStyle::Normal {
            write_svg_escaped_text(out, &line[0].text);
            return;
        }
        let mut cur_offset = 0.0_f64;
        write_svg_math_runs_inline(out, line, font_size, &mut cur_offset);
        return;
    }

    let has_positioned_scripts = lines
        .iter()
        .any(|line| line.iter().any(|r| r.style != MathRunStyle::Normal));

    let custom_ls = linespacing.filter(|v| v.is_finite() && *v > 0.0);
    let ls_em = custom_ls.unwrap_or(1.2);
    let n = lines.len();
    if !has_positioned_scripts {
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
        if idx > 0 || dy0.abs() > 1e-4 {
            let _ = write!(out, " dy=\"{dy0:.2}\"");
        }
        out.push('>');
        write_svg_escaped_text(out, &first.text);
        out.push_str("</tspan>");

        if line.len() > 1 {
            write_svg_math_runs_inline(out, &line[1..], font_size, &mut cur_offset);
        }
    }
}

pub fn push_positioned_text_halo(
    out: &mut String,
    pt: &PositionedText,
    halo_color: Color,
    halo_width: f64,
) {
    if pt.text.is_empty() || !pt.x.is_finite() || !pt.y.is_finite() {
        return;
    }
    let anchor = text_anchor_str(pt.align);
    let _ = write!(
        out,
        "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{:.2}\"",
        pt.x, pt.y, pt.font_size
    );
    if let Some(w) = font_weight_str(pt.weight) {
        let _ = write!(out, " font-weight=\"{w}\"");
    }
    let _ = write!(out, " fill=\"{}\"", pt.color.to_svg_rgb());
    push_opacity_attr(out, "fill-opacity", pt.color.a);
    if halo_color.a > 0.0 && halo_width.is_finite() && halo_width > 0.0 {
        let _ = write!(
            out,
            " paint-order=\"stroke\" stroke=\"{}\" stroke-width=\"{halo_width:.1}\" stroke-linejoin=\"round\"",
            halo_color.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", halo_color.a);
    }
    let _ = write!(
        out,
        " text-anchor=\"{anchor}\" dominant-baseline=\"central\""
    );
    if pt.rotation_deg.abs() > 1e-6 && pt.rotation_deg.is_finite() {
        let _ = write!(
            out,
            " transform=\"rotate({:.2}, {:.2}, {:.2})\"",
            pt.rotation_deg, pt.x, pt.y
        );
    }
    out.push('>');
    write_svg_text_body(out, &pt.text, pt.x, pt.font_size);
    out.push_str("</text>\n");
}

#[allow(clippy::too_many_arguments)]
pub fn push_text(
    out: &mut String,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
) {
    if text.is_empty() || !x.is_finite() || !y.is_finite() {
        return;
    }
    let anchor = text_anchor_str(align);
    let _ = write!(
        out,
        "<text x=\"{x:.2}\" y=\"{y:.2}\" font-size=\"{font_size:.2}\""
    );
    if let Some(w) = font_weight_str(weight) {
        let _ = write!(out, " font-weight=\"{w}\"");
    }
    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
    push_opacity_attr(out, "fill-opacity", color.a);
    let _ = write!(
        out,
        " text-anchor=\"{anchor}\" dominant-baseline=\"central\""
    );
    if rotation_deg.abs() > 1e-6 && rotation_deg.is_finite() {
        let _ = write!(
            out,
            " transform=\"rotate({rotation_deg:.2}, {x:.2}, {y:.2})\""
        );
    }
    out.push('>');
    write_svg_text_body(out, text, x, font_size);
    out.push_str("</text>\n");
}

pub struct DataMapper2D<'a> {
    pub plot_box: Rect,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub xscale: &'a ScaleKind,
    pub yscale: &'a ScaleKind,
    pub invert_x: bool,
    pub invert_y: bool,
    pub color_norm: &'a ColorNorm,
}

impl<'a> DataMapper2D<'a> {
    #[inline]
    pub fn map_x_norm(&self, x: f64) -> f64 {
        let t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if self.invert_x { 1.0 - t } else { t }
    }

    #[inline]
    pub fn map_y_norm(&self, y: f64) -> f64 {
        let t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if self.invert_y { 1.0 - t } else { t }
    }

    #[inline]
    pub fn map_x(&self, x: f64) -> f64 {
        let tx = self.map_x_norm(x);
        self.plot_box.x + tx * self.plot_box.width
    }

    #[inline]
    pub fn map_y(&self, y: f64) -> f64 {
        let ty = self.map_y_norm(y);
        self.plot_box.y + (1.0 - ty) * self.plot_box.height
    }

    #[inline]
    pub fn map_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let px = self.map_x(x);
        let py = self.map_y(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }
}

pub fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    let resolved_min = vmin.filter(|v| v.is_finite()).unwrap_or(lo);
    let resolved_max = vmax.filter(|v| v.is_finite()).unwrap_or(hi);
    (resolved_min, resolved_max)
}
