use megaplot_core::{ColorNorm, ScaleKind, scale_normalize};
use megaplot_layout::{PositionedText, Rect};
use megaplot_style::{Color, FontWeight, LineStyle, TextAlign, format_mathtext};
use std::fmt::Write as _;

/// Escape XML special characters (`&`, `<`, `>`, `"`, `'`) into `out`.
pub fn write_escaped_xml(out: &mut String, s: &str) {
    if !s.bytes().any(|b| matches!(b, b'&' | b'<' | b'>' | b'"' | b'\'')) {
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
    let formatted = format_mathtext(&pt.text);
    write_escaped_xml(out, &formatted);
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
        let _ = write!(out, " transform=\"rotate({rotation_deg:.2}, {x:.2}, {y:.2})\"");
    }
    out.push('>');
    let formatted = format_mathtext(text);
    write_escaped_xml(out, &formatted);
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

#[inline]
pub fn normalize_scalar(v: f64, vmin: f64, vmax: f64) -> f64 {
    let span = vmax - vmin;
    if !v.is_finite() || !span.is_finite() || span.abs() < 1e-30 {
        0.5
    } else {
        ((v - vmin) / span).clamp(0.0, 1.0)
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
