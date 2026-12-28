use super::text::{SvgTextStyle, push_font_family_attr, svg_baseline_y, svg_math_run_offset_pt};
use super::{
    active_svg_text_mode, font_weight_str, push_opacity_attr, with_active_svg_font_family,
    write_escaped_xml,
};
use plotato_core::TextMode;
use plotato_style::{
    FontWeight, MathRunStyle, TextAlign, is_combining_mark, is_math_alphanumeric_char,
    is_math_symbol_fallback_char, measure_plain_run_width, parse_mathtext_lines,
    parse_plain_text_lines,
};
use std::fmt::Write as _;

const SVG_MATH_ALPHA_FONT_FAMILY: &str = "DejaVu Math TeX Gyre, TeX Gyre Termes Math, STIX Two Math, Noto Sans Math, DejaVu Sans, sans-serif";
const SVG_MATH_SYM_FONT_FAMILY: &str = "DejaVu Sans, DejaVu Math TeX Gyre, TeX Gyre Termes Math, STIX Two Math, Noto Sans Math, Noto Sans Symbols 2, Noto Sans Symbols, sans-serif";
const SVG_COMBINING_FONT_FAMILY: &str = "DejaVu Sans, Noto Sans, sans-serif";

#[derive(Clone, Copy, PartialEq, Eq)]
enum SvgFallbackSegmentKind {
    Plain,
    MathAlpha,
    MathSym,
    Combining,
}

fn split_svg_fallback_segments(s: &str) -> Vec<(SvgFallbackSegmentKind, String)> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut plain = String::new();
    while i < chars.len() {
        let mut end = i + 1;
        while end < chars.len() && is_combining_mark(chars[end]) {
            end += 1;
        }
        let has_comb = end > i + 1;
        let is_math_alpha = is_math_alphanumeric_char(chars[i]);
        let is_math_sym = !is_math_alpha && !has_comb && is_math_symbol_fallback_char(chars[i]);
        if has_comb || is_math_alpha || is_math_sym {
            if !plain.is_empty() {
                out.push((SvgFallbackSegmentKind::Plain, std::mem::take(&mut plain)));
            }
            let kind = if is_math_alpha {
                while end < chars.len()
                    && is_math_alphanumeric_char(chars[end])
                    && !chars.get(end + 1).is_some_and(|&c| is_combining_mark(c))
                {
                    end += 1;
                }
                SvgFallbackSegmentKind::MathAlpha
            } else if is_math_sym {
                while end < chars.len()
                    && is_math_symbol_fallback_char(chars[end])
                    && !chars.get(end + 1).is_some_and(|&c| is_combining_mark(c))
                {
                    end += 1;
                }
                SvgFallbackSegmentKind::MathSym
            } else {
                SvgFallbackSegmentKind::Combining
            };
            let cluster: String = chars[i..end].iter().collect();
            out.push((kind, cluster));
        } else {
            plain.push(chars[i]);
        }
        i = end;
    }
    if !plain.is_empty() {
        out.push((SvgFallbackSegmentKind::Plain, plain));
    }
    out
}

#[inline]
pub(super) fn str_needs_chunk_isolation(s: &str) -> bool {
    if s.is_ascii() {
        return false;
    }
    s.chars()
        .any(|c| is_math_symbol_fallback_char(c) || is_math_alphanumeric_char(c))
}

#[inline]
pub(crate) fn svg_text_needs_chunk_isolation(raw_text: &str) -> bool {
    let mode = active_svg_text_mode();
    if mode == TextMode::Plain {
        return str_needs_chunk_isolation(raw_text);
    }
    if raw_text.is_ascii() && !raw_text.contains('$') && !raw_text.contains('\\') {
        return false;
    }
    let lines = parse_mathtext_lines(raw_text);
    lines
        .iter()
        .any(|line| line.iter().any(|run| str_needs_chunk_isolation(&run.text)))
}

#[derive(Clone, Copy)]
pub(super) struct SegmentRunStyle<'a> {
    pub font_size: f64,
    pub bold: bool,
    pub italic: bool,
    pub font_family: &'a str,
    pub extra_tspan_attrs: &'a str,
}

pub(super) fn write_svg_positioned_segments(
    out: &mut String,
    text: &str,
    cur_x: &mut f64,
    run: SegmentRunStyle<'_>,
) {
    let SegmentRunStyle {
        font_size,
        bold,
        italic,
        font_family,
        extra_tspan_attrs,
    } = run;
    for (kind, seg) in split_svg_fallback_segments(text) {
        if kind == SvgFallbackSegmentKind::Plain {
            let trimmed_start = seg.trim_start_matches(' ');
            let lead_len = seg.len() - trimmed_start.len();
            if lead_len > 0 {
                out.push_str(&seg[..lead_len]);
                *cur_x +=
                    measure_plain_run_width(&seg[..lead_len], font_size, bold, italic, font_family);
            }
            let core = trimmed_start.trim_end_matches(' ');
            let trail_len = trimmed_start.len() - core.len();
            if !core.is_empty() {
                let _ = write!(out, "<tspan x=\"{:.2}\"{extra_tspan_attrs}>", *cur_x);
                write_escaped_xml(out, core);
                out.push_str("</tspan>");
                *cur_x += measure_plain_run_width(core, font_size, bold, italic, font_family);
            }
            if trail_len > 0 {
                let trail_start = seg.len() - trail_len;
                out.push_str(&seg[trail_start..]);
                *cur_x += measure_plain_run_width(
                    &seg[trail_start..],
                    font_size,
                    bold,
                    italic,
                    font_family,
                );
            }
        } else {
            let fallback_family = match kind {
                SvgFallbackSegmentKind::MathAlpha => SVG_MATH_ALPHA_FONT_FAMILY,
                SvgFallbackSegmentKind::MathSym => SVG_MATH_SYM_FONT_FAMILY,
                SvgFallbackSegmentKind::Combining => SVG_COMBINING_FONT_FAMILY,
                SvgFallbackSegmentKind::Plain => unreachable!(),
            };
            let _ = write!(
                out,
                "<tspan x=\"{:.2}\"{extra_tspan_attrs} font-family=\"{fallback_family}\">",
                *cur_x
            );
            write_escaped_xml(out, &seg);
            out.push_str("</tspan>");
            *cur_x += measure_plain_run_width(&seg, font_size, bold, italic, font_family);
        }
    }
}

/// Render non-rich text containing math/arrow/geometric fallback glyphs as explicitly positioned
/// `<tspan x="...">` chunks inside `<text text-anchor="start">`.
///
/// Each `<tspan x="...">` starts an independent SVG/usvg `TextChunk` so `usvg`'s fallback shaper
/// can never discard primary-font glyphs (like ASCII spaces or `+`) across an entire chunk when a
/// fallback font matches all characters in that chunk.
pub(crate) fn push_chunk_isolated_text(
    out: &mut String,
    text: &str,
    pos: (f64, f64),
    pivot: (f64, f64),
    style: SvgTextStyle<'_>,
) {
    let (x, y) = pos;
    let (pivot_x, pivot_y) = pivot;
    let lines = if active_svg_text_mode() == TextMode::Plain {
        parse_plain_text_lines(text)
    } else {
        parse_mathtext_lines(text)
    };
    if lines.is_empty() {
        return;
    }
    let bold = matches!(style.weight, FontWeight::Bold);
    let ls = style
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let n = lines.len();
    let line_step_pt = ls * style.font_size;

    let baseline_y = svg_baseline_y(y, style.font_size);
    let _ = write!(
        out,
        "<text x=\"{x:.2}\" y=\"{baseline_y:.2}\" font-size=\"{:.2}\"",
        style.font_size
    );
    push_font_family_attr(out, style.font_family_attr);
    if let Some(w) = font_weight_str(style.weight) {
        let _ = write!(out, " font-weight=\"{w}\"");
    }
    if style.italic {
        out.push_str(" font-style=\"italic\"");
    }
    let _ = write!(out, " fill=\"{}\"", style.color.to_svg_rgb());
    push_opacity_attr(out, "fill-opacity", style.color.a);
    if let Some((hc, hw)) = style
        .halo
        .filter(|(hc, hw)| hc.a > 0.0 && hw.is_finite() && *hw > 0.0)
    {
        let _ = write!(
            out,
            " paint-order=\"stroke\" stroke=\"{}\" stroke-width=\"{hw:.2}\" stroke-linejoin=\"round\"",
            hc.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", hc.a);
    }
    out.push_str(" text-anchor=\"start\"");
    if style.rotation_deg.abs() > 1e-6 && style.rotation_deg.is_finite() {
        let _ = write!(
            out,
            " transform=\"rotate({:.2}, {pivot_x:.2}, {pivot_y:.2})\"",
            style.rotation_deg
        );
    }
    out.push('>');

    with_active_svg_font_family(style.font_family, |fam| {
        for (idx, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let line_y =
                baseline_y + (idx as f64 - 0.5 * (n.saturating_sub(1) as f64)) * line_step_pt;
            let line_w: f64 = line
                .iter()
                .map(|run| {
                    let run_fs = match run.style {
                        MathRunStyle::Normal => style.font_size,
                        MathRunStyle::Superscript | MathRunStyle::Subscript => {
                            (style.font_size * 0.70).max(1.0)
                        }
                    };
                    measure_plain_run_width(
                        &run.text,
                        run_fs,
                        bold,
                        run.effective_italic(style.italic),
                        fam,
                    )
                })
                .sum();
            let mut cur_x = match style.align {
                TextAlign::Left => x,
                TextAlign::Center => x - 0.5 * line_w,
                TextAlign::Right => x - line_w,
            };
            for run in line {
                let run_fs = match run.style {
                    MathRunStyle::Normal => style.font_size,
                    MathRunStyle::Superscript | MathRunStyle::Subscript => {
                        (style.font_size * 0.70).max(1.0)
                    }
                };
                let run_y = line_y + svg_math_run_offset_pt(run.style, style.font_size);
                let run_italic = run.effective_italic(style.italic);
                let mut extra = String::new();
                // Always emit explicit `y` on every positioned `<tspan>` so normal runs
                // following a superscript/subscript reset back to the line baseline.
                let _ = write!(extra, " y=\"{run_y:.2}\"");
                if run.style != MathRunStyle::Normal {
                    let _ = write!(extra, " font-size=\"{run_fs:.2}\"");
                }
                if run_italic != style.italic {
                    let st = if run_italic { "italic" } else { "normal" };
                    let _ = write!(extra, " font-style=\"{st}\"");
                }
                write_svg_positioned_segments(
                    out,
                    &run.text,
                    &mut cur_x,
                    SegmentRunStyle {
                        font_size: run_fs,
                        bold,
                        italic: run_italic,
                        font_family: fam,
                        extra_tspan_attrs: &extra,
                    },
                );
            }
        }
    });

    out.push_str("</text>\n");
}

/// Escape XML text, isolating:
/// - `base + combining mark` clusters (e.g. `D̂`, `λ̂`, `α̂`) in a `DejaVu Sans` `<tspan>`,
/// - Unicode Mathematical Alphanumeric / Script / Blackboard Bold glyphs (`𝔸..ℤ`, `𝒜..𝒵`, `ℝ`, `ℒ`)
///   in a math-capable `<tspan>`, and
/// - Unicode math/arrow/geometric symbols absent from `TeX Gyre Heros` (e.g. `⋄`, `◇`, `⟶`, `■`,
///   `⊙`, `⊕`, `⊗`) in a dedicated fallback `<tspan>`.
pub(super) fn write_svg_escaped_text(out: &mut String, s: &str) {
    if s.is_ascii()
        || !s.chars().any(|c| {
            is_combining_mark(c) || is_math_alphanumeric_char(c) || is_math_symbol_fallback_char(c)
        })
    {
        write_escaped_xml(out, s);
        return;
    }
    for (kind, seg) in split_svg_fallback_segments(s) {
        match kind {
            SvgFallbackSegmentKind::Plain => write_escaped_xml(out, &seg),
            SvgFallbackSegmentKind::MathAlpha => {
                let _ = write!(out, "<tspan font-family=\"{SVG_MATH_ALPHA_FONT_FAMILY}\">");
                write_escaped_xml(out, &seg);
                out.push_str("</tspan>");
            }
            SvgFallbackSegmentKind::MathSym => {
                let _ = write!(out, "<tspan font-family=\"{SVG_MATH_SYM_FONT_FAMILY}\">");
                write_escaped_xml(out, &seg);
                out.push_str("</tspan>");
            }
            SvgFallbackSegmentKind::Combining => {
                let _ = write!(out, "<tspan font-family=\"{SVG_COMBINING_FONT_FAMILY}\">");
                write_escaped_xml(out, &seg);
                out.push_str("</tspan>");
            }
        }
    }
}
