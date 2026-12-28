//! 2D scientific mathtext AST parser and metric-aware layout engine.
//!
//! Computes exact glyph positions and vector stroke primitives (`Rule`, `Polyline`, `Dot`)
//! using [`crate::measure_plain_run_width`] so `plotato-layout` and all renderers (SVG, PDF,
//! WGPU/CPU) share one single source of truth for:
//! - Fractions (`\frac`, `\dfrac`, `\tfrac`)
//! - Radicals (`\sqrt{expr}`, `\sqrt[n]{expr}`) with exact vinculum overbars
//! - Over/under bars (`\overline`, `\underline`) and accents (`\hat`, `\tilde`, `\bar`,
//!   `\vec`, `\dot`, `\ddot`, `\widehat`, `\widetilde`)
//! - Inline matrices (`pmatrix`, `bmatrix`, `vmatrix`, `Bmatrix`, `Vmatrix`, `matrix`)
//! - Extensible delimiters (`\left...\right` with `( ) [ ] \{ \} \langle \rangle | \| .`)
//! - Math alphabets (`\mathbf`, `\mathrm`, `\text`, `\textrm`, `\operatorname`, `\mathit`,
//!   `\mathsf`, `\mathtt`, `\mathbb`, `\mathcal`)
//! - Exact horizontal spacing (`\,`, `\:`, `\;`, `\!`, `\quad`, `\qquad`, `\ `)

use crate::mathtext::{
    apply_combining_accent, command_terminating_space_len, find_closing_dollar,
    find_closing_double_dollar, is_math_italic_char, is_upright_math_function, lookup_accent_mark,
    lookup_latex_symbol, to_blackboard_bold, to_calligraphic,
};
use crate::theme::DEFAULT_LINESPACING;

/// Font style of a positioned span in a 2D [`MathLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathFontStyle {
    Normal,
    Bold,
    Italic,
    BoldItalic,
    Sans,
    Mono,
}

impl MathFontStyle {
    #[inline]
    pub fn is_bold(self) -> bool {
        matches!(self, Self::Bold | Self::BoldItalic)
    }

    #[inline]
    pub fn is_italic(self) -> bool {
        matches!(self, Self::Italic | Self::BoldItalic)
    }

    #[inline]
    pub fn with_bold(self) -> Self {
        match self {
            Self::Italic | Self::BoldItalic => Self::BoldItalic,
            _ => Self::Bold,
        }
    }

    #[inline]
    pub fn with_italic(self) -> Self {
        match self {
            Self::Bold | Self::BoldItalic => Self::BoldItalic,
            _ => Self::Italic,
        }
    }
}

/// A single positioned text span inside a [`MathLineLayout`].
///
/// Coordinates are in typographic points (`pt`), relative to the line's left edge (`x = 0`)
/// and the line's main typographic baseline (`y = 0`, positive `y` points downward).
#[derive(Debug, Clone, PartialEq)]
pub struct MathSpan {
    pub text: String,
    pub x_pt: f64,
    pub baseline_y_pt: f64,
    pub font_size_pt: f64,
    pub font_style: MathFontStyle,
}

/// Geometric primitive emitted by 2D mathtext layout (fraction bars, radical hooks & overbars,
/// overline/underline rules, wide accents, and extensible delimiters).
///
/// Coordinates are in typographic points (`pt`), relative to `(line_left_x, line_baseline_y)`
/// with positive `y` pointing downward.
#[derive(Debug, Clone, PartialEq)]
pub enum MathPrimitive {
    /// Horizontal bar (fraction vinculum, radical overbar, `\overline`, `\underline`, `\bar`).
    Rule {
        x0: f64,
        y: f64,
        x1: f64,
        thickness: f64,
    },
    /// Open stroked polyline (radical check hook, `\widehat`, `\widetilde`, `\vec`, delimiters).
    Polyline {
        points: Vec<(f64, f64)>,
        stroke_width: f64,
    },
    /// Filled dot (`\dot`, `\ddot`).
    Dot { cx: f64, cy: f64, radius: f64 },
}

/// A single laid-out line of rich mathtext.
#[derive(Debug, Clone, PartialEq)]
pub struct MathLineLayout {
    pub spans: Vec<MathSpan>,
    pub primitives: Vec<MathPrimitive>,
    pub width_pt: f64,
    /// Distance above the baseline (`y = 0`), positive upward.
    pub ascent_pt: f64,
    /// Distance below the baseline (`y = 0`), positive downward.
    pub descent_pt: f64,
}

/// Multi-line laid-out rich mathtext block.
#[derive(Debug, Clone, PartialEq)]
pub struct MathLayout {
    pub lines: Vec<MathLineLayout>,
    pub width_pt: f64,
    pub height_pt: f64,
    /// Baseline y-coordinate of each line relative to the block's vertical center (`y = 0`),
    /// positive downward.
    pub line_baselines_pt: Vec<f64>,
}

/// Fast check for whether `input` contains rich 2D mathtext constructs that benefit from
/// [`layout_mathtext`] (fractions, radicals, over/under bars, wide accents, matrices,
/// extensible `\left...\right` delimiters, font-style alphabets, or explicit TeX spacing).
///
/// Plain text and simple Greek/script/combining-accent expressions return `false` so existing
/// single-element `<text>`/`<tspan>` fast paths stay untouched.
pub fn has_rich_mathtext(input: &str) -> bool {
    if !input.contains('$') || !input.contains('\\') {
        return false;
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] == b'\\' {
            if let Some(next_ch) = input.get(i + 1..).and_then(|t| t.chars().next()) {
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'$' {
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_off) = find_closing_double_dollar(&input[i + 2..])
            {
                if span_has_rich_construct(&input[i + 2..i + 2 + end_off]) {
                    return true;
                }
                i = i + 2 + end_off + 2;
                continue;
            }
            if let Some(end_off) = find_closing_dollar(&input[i + 1..]) {
                if span_has_rich_construct(&input[i + 1..i + 1 + end_off]) {
                    return true;
                }
                i = i + 1 + end_off + 1;
                continue;
            }
        }
        i += input[i..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn span_has_rich_construct(math: &str) -> bool {
    let bytes = math.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] != b'\\' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= len {
            break;
        }
        let b = bytes[i];
        if !b.is_ascii_alphabetic() {
            if matches!(b, b',' | b':' | b';' | b'!') {
                return true;
            }
            i += 1;
            continue;
        }
        let start = i;
        while i < len && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let cmd = &math[start..i];
        if matches!(
            cmd,
            "frac"
                | "dfrac"
                | "tfrac"
                | "sqrt"
                | "overline"
                | "underline"
                | "hat"
                | "widehat"
                | "tilde"
                | "widetilde"
                | "bar"
                | "dot"
                | "ddot"
                | "vec"
                | "check"
                | "breve"
                | "acute"
                | "grave"
                | "begin"
                | "left"
                | "right"
                | "mathbf"
                | "boldsymbol"
                | "textbf"
                | "mathit"
                | "textit"
                | "mathsf"
                | "mathtt"
                | "quad"
                | "qquad"
        ) {
            return true;
        }
    }
    false
}

mod ast;
mod delimiters;
mod layout;
mod parse_cmd;
mod parse_seq;

use ast::parse_line_nodes;
use layout::LayoutCtx;

/// Lay out `input` (supporting multi-line text with rich 2D mathtext) using real glyph metrics
/// for `font_family` at `font_size_pt`.
pub fn layout_mathtext(
    input: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> MathLayout {
    layout_mathtext_with_linespacing(input, font_size_pt, bold, DEFAULT_LINESPACING, font_family)
}

/// Lay out `input` with explicit `linespacing` (in multiples of `font_size_pt`).
pub fn layout_mathtext_with_linespacing(
    input: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
    font_family: &str,
) -> MathLayout {
    layout_mathtext_with_linespacing_styled(
        input,
        font_size_pt,
        bold,
        false,
        linespacing,
        font_family,
    )
}

/// Lay out `input` with explicit `bold`, `italic`, and `linespacing` (in multiples of `font_size_pt`).
pub fn layout_mathtext_with_linespacing_styled(
    input: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> MathLayout {
    if input.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return MathLayout {
            lines: Vec::new(),
            width_pt: 0.0,
            height_pt: font_size_pt.max(0.0),
            line_baselines_pt: Vec::new(),
        };
    }

    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let min_line_h = font_size_pt * ls;
    let base_style = match (bold, italic) {
        (false, false) => MathFontStyle::Normal,
        (true, false) => MathFontStyle::Bold,
        (false, true) => MathFontStyle::Italic,
        (true, true) => MathFontStyle::BoldItalic,
    };
    let ctx = LayoutCtx {
        base_fs: font_size_pt,
        base_bold: bold,
        font_family,
    };

    let mut lines = Vec::new();
    let mut max_w = 0.0_f64;

    for raw_line in input.split('\n') {
        let clean = raw_line.trim_end_matches('\r');
        let nodes = parse_line_nodes(clean, base_style);
        let b = ctx.layout_row(&nodes, font_size_pt);
        let ascent = b.ascent.max(0.76 * font_size_pt);
        let descent = b.descent.max(0.24 * font_size_pt);
        max_w = max_w.max(b.width);
        lines.push(MathLineLayout {
            spans: b.spans,
            primitives: b.primitives,
            width_pt: b.width,
            ascent_pt: ascent,
            descent_pt: descent,
        });
    }

    let extra_gap = 0.16 * font_size_pt;
    let mut line_heights = Vec::with_capacity(lines.len());
    for line in &lines {
        let content_h = line.ascent_pt + line.descent_pt;
        line_heights.push(content_h.max(min_line_h));
    }
    let total_h: f64 =
        line_heights.iter().sum::<f64>() + (lines.len().saturating_sub(1) as f64) * extra_gap;

    let mut line_baselines_pt = Vec::with_capacity(lines.len());
    let mut cursor_y = -0.5 * total_h;
    for (idx, line) in lines.iter().enumerate() {
        let lh = line_heights[idx];
        let content_h = line.ascent_pt + line.descent_pt;
        let pad_top = 0.5 * (lh - content_h).max(0.0);
        let baseline_y = cursor_y + pad_top + line.ascent_pt;
        line_baselines_pt.push(baseline_y);
        cursor_y += lh + extra_gap;
    }

    MathLayout {
        lines,
        width_pt: max_w,
        height_pt: total_h,
        line_baselines_pt,
    }
}
