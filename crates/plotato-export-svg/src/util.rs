use plotato_core::{ColorNorm, ScaleKind, TextMode, scale_normalize};
use plotato_layout::{PositionedText, Rect};
use plotato_style::{
    Color, FontWeight, LineStyle, MathFontStyle, MathPrimitive, MathRun, MathRunStyle, TextAlign,
    has_rich_mathtext, is_combining_mark, is_math_alphanumeric_char, is_math_symbol_fallback_char,
    layout_mathtext_with_linespacing_styled, measure_plain_run_width, parse_mathtext_lines,
    parse_plain_text_lines,
};
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;

thread_local! {
    static ACTIVE_SVG_FONT_FAMILY: RefCell<String> = const { RefCell::new(String::new()) };
    static ACTIVE_SVG_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
    static SKIP_ANNOTATION_BBOX: Cell<bool> = const { Cell::new(false) };
}

/// Adaptive (host-themed) HTML embed chrome context.
///
/// Only installed by [`crate::render_svg_with_layout_adaptive_chrome`]; plain
/// [`crate::render_svg`] / [`crate::render_svg_with_layout`] never install one, so their
/// output stays byte-identical. Records which theme ink roles were explicitly overridden
/// (e.g. via `rc.context(...)` / `FigureSpec::theme_override`) so they are never adapted.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdaptiveChromeCtx {
    pub title_overridden: bool,
    pub suptitle_color_overridden: bool,
    pub edge_overridden: bool,
    pub abc_overridden: bool,
    /// `true` when the label ink (`Theme::label_color`) was explicitly overridden.
    pub label_overridden: bool,
}

impl AdaptiveChromeCtx {
    pub fn from_spec(spec: &plotato_core::FigureSpec) -> Self {
        let ov = spec.theme_override.as_ref();
        Self {
            title_overridden: ov.is_some_and(|o| o.title_color.is_some()),
            suptitle_color_overridden: spec.suptitle_color.is_some()
                || ov.is_some_and(|o| o.suptitle_color.is_some()),
            edge_overridden: ov.is_some_and(|o| o.axes_edgecolor.is_some()),
            abc_overridden: ov.is_some_and(|o| o.abc_color.is_some()),
            label_overridden: ov.is_some_and(|o| o.label_color.is_some()),
        }
    }
}

/// Convert a vertically centered text y-coordinate to an explicit alphabetic baseline y-coordinate.
/// Matches `plotato-export-pdf` and `plotato-render-wgpu` (`cy + 0.34 * font_size`) so vertical
/// alignment is consistent across librsvg, resvg, browsers, Inkscape, PDF, and PNG.
#[inline]
pub(crate) fn svg_baseline_y(cy: f64, font_size: f64) -> f64 {
    cy + 0.34 * font_size
}

thread_local! {
    static ADAPTIVE_CHROME: Cell<Option<AdaptiveChromeCtx>> = const { Cell::new(None) };
}

/// RAII guard enabling (or suspending, with `None`) adaptive chrome tagging.
pub(crate) struct AdaptiveChromeGuard {
    prev: Option<AdaptiveChromeCtx>,
}

impl AdaptiveChromeGuard {
    pub(crate) fn set(ctx: Option<AdaptiveChromeCtx>) -> Self {
        let prev = ADAPTIVE_CHROME.with(|cell| cell.replace(ctx));
        Self { prev }
    }
}

impl Drop for AdaptiveChromeGuard {
    fn drop(&mut self) {
        ADAPTIVE_CHROME.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn adaptive_chrome_ctx() -> Option<AdaptiveChromeCtx> {
    ADAPTIVE_CHROME.with(Cell::get)
}

#[inline]
pub(crate) fn adaptive_chrome_active() -> bool {
    adaptive_chrome_ctx().is_some()
}

/// `true` for neutral (near-gray) dark default ink. Intentionally colored theme inks
/// (e.g. a theme with red tick color) are treated as deliberate and never adapted.
pub fn is_neutral_dark_ink(c: Color) -> bool {
    if c.a <= 0.0 {
        return false;
    }
    let max = c.r.max(c.g).max(c.b);
    let min = c.r.min(c.g).min(c.b);
    let luma = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    luma < 0.4 && (max - min) < 0.12
}

/// Purpose of a tagged chrome element group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChromeKind {
    /// Text glyphs (fill adapts; mathtext rules/strokes adapt their stroke).
    Text,
    /// Stroked chrome (spines, outward tick marks, colorbar outlines).
    Stroke,
    /// Outer legend frame (face becomes transparent-ish, stroke adapts).
    Frame,
}

/// Emit `f` and, when adaptive chrome is active and `adaptive` is `true`, tag every element
/// it emitted for its explicit purpose. No color matching is involved: callers decide
/// per element (explicit user color, overridden theme role, interior placement, inset).
pub(crate) fn emit_chrome(
    out: &mut String,
    kind: ChromeKind,
    adaptive: bool,
    f: impl FnOnce(&mut String),
) {
    if !adaptive || !adaptive_chrome_active() {
        f(out);
        return;
    }
    let start = out.len();
    f(out);
    if out.len() > start {
        let tagged = tag_chrome_elements(&out[start..], kind);
        out.truncate(start);
        out.push_str(&tagged);
    }
}

/// Start a chrome tagging span (`None` unless adaptive chrome is active and `adaptive`).
#[inline]
pub(crate) fn chrome_mark(out: &str, adaptive: bool) -> Option<usize> {
    (adaptive && adaptive_chrome_active()).then_some(out.len())
}

/// Tag every element emitted since `mark` (see [`emit_chrome`]).
pub(crate) fn chrome_tag_since(out: &mut String, mark: Option<usize>, kind: ChromeKind) {
    let Some(start) = mark else {
        return;
    };
    if out.len() > start {
        let tagged = tag_chrome_elements(&out[start..], kind);
        out.truncate(start);
        out.push_str(&tagged);
    }
}

fn attr_value<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let pat = format!(" {name}=\"");
    let i = tag.find(&pat)? + pat.len();
    let rest = &tag[i..];
    let j = rest.find('"')?;
    Some(&rest[..j])
}

fn tag_chrome_elements(s: &str, kind: ChromeKind) -> String {
    let mut out = String::with_capacity(s.len() + 128);
    let bytes = s.as_bytes();
    let mut copied = 0;
    let mut i = 0;
    while let Some(rel) = s[i..].find('<') {
        let lt = i + rel;
        let Some(&next) = bytes.get(lt + 1) else {
            break;
        };
        if !next.is_ascii_alphabetic() {
            i = lt + 1;
            continue;
        }
        let mut j = lt + 1;
        let mut in_quote = false;
        while j < bytes.len() {
            match bytes[j] {
                b'"' => in_quote = !in_quote,
                b'>' if !in_quote => break,
                _ => {}
            }
            j += 1;
        }
        if j >= bytes.len() {
            break;
        }
        let tag = &s[lt..j];
        let name_end = tag[1..]
            .find(|c: char| !c.is_ascii_alphanumeric())
            .map_or(tag.len(), |k| k + 1);
        let name = &tag[1..name_end];
        let stroked = attr_value(tag, "stroke").is_some_and(|v| v != "none");
        let mut classes: Vec<&str> = Vec::new();
        if !tag.contains(" class=\"") {
            match kind {
                ChromeKind::Text => match name {
                    "text" | "tspan" | "circle" => classes.push("plt-chrome-text"),
                    "line" | "path" | "polyline" if stroked => {
                        classes.push("plt-chrome-stroke");
                    }
                    _ => {}
                },
                ChromeKind::Stroke => {
                    if name != "g" && stroked {
                        classes.push("plt-chrome-stroke");
                    }
                }
                ChromeKind::Frame => {
                    if name == "rect" {
                        classes.push("plt-chrome-face");
                        if stroked {
                            classes.push("plt-chrome-stroke");
                        }
                    }
                }
            }
        }
        if classes.is_empty() {
            i = j + 1;
            continue;
        }
        let insert_at = if bytes[j - 1] == b'/' { j - 1 } else { j };
        out.push_str(&s[copied..insert_at]);
        out.push_str(" class=\"");
        out.push_str(&classes.join(" "));
        out.push('"');
        copied = insert_at;
        i = j + 1;
    }
    out.push_str(&s[copied..]);
    out
}

pub(crate) struct SkipAnnotationBboxGuard {
    prev: bool,
}

impl SkipAnnotationBboxGuard {
    pub(crate) fn set(skip: bool) -> Self {
        let prev = SKIP_ANNOTATION_BBOX.with(|cell| cell.replace(skip));
        Self { prev }
    }
}

impl Drop for SkipAnnotationBboxGuard {
    fn drop(&mut self) {
        SKIP_ANNOTATION_BBOX.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn skip_annotation_bbox() -> bool {
    SKIP_ANNOTATION_BBOX.with(Cell::get)
}

pub(crate) struct ActiveSvgTextModeGuard {
    prev: TextMode,
}

impl ActiveSvgTextModeGuard {
    pub(crate) fn set(mode: TextMode) -> Self {
        let prev = ACTIVE_SVG_TEXT_MODE.with(|cell| cell.replace(mode));
        Self { prev }
    }
}

impl Drop for ActiveSvgTextModeGuard {
    fn drop(&mut self) {
        ACTIVE_SVG_TEXT_MODE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_svg_text_mode() -> TextMode {
    ACTIVE_SVG_TEXT_MODE.with(Cell::get)
}

#[inline]
pub(crate) fn svg_has_rich_mathtext(text: &str) -> bool {
    active_svg_text_mode() == TextMode::MathText && has_rich_mathtext(text)
}

pub(crate) struct ActiveSvgFontGuard {
    prev: String,
}

impl ActiveSvgFontGuard {
    pub(crate) fn set(font_family: &str) -> Self {
        let prev = ACTIVE_SVG_FONT_FAMILY.with(|cell| {
            let mut slot = cell.borrow_mut();
            std::mem::replace(&mut *slot, font_family.to_string())
        });
        Self { prev }
    }
}

impl Drop for ActiveSvgFontGuard {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.prev);
        ACTIVE_SVG_FONT_FAMILY.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

#[inline]
fn with_active_svg_font_family<R>(explicit: &str, f: impl FnOnce(&str) -> R) -> R {
    if !explicit.is_empty() {
        return f(explicit);
    }
    ACTIVE_SVG_FONT_FAMILY.with(|cell| f(&cell.borrow()))
}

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
fn str_needs_chunk_isolation(s: &str) -> bool {
    s.chars()
        .any(|c| is_math_symbol_fallback_char(c) || is_math_alphanumeric_char(c))
}

#[inline]
pub(crate) fn svg_text_needs_chunk_isolation(raw_text: &str) -> bool {
    let lines = if active_svg_text_mode() == TextMode::Plain {
        parse_plain_text_lines(raw_text)
    } else {
        parse_mathtext_lines(raw_text)
    };
    lines
        .iter()
        .any(|line| line.iter().any(|run| str_needs_chunk_isolation(&run.text)))
}

#[allow(clippy::too_many_arguments)]
fn write_svg_positioned_segments(
    out: &mut String,
    text: &str,
    cur_x: &mut f64,
    font_size: f64,
    bold: bool,
    italic: bool,
    font_family: &str,
    extra_tspan_attrs: &str,
) {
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_chunk_isolated_text_with_pivot_styled(
    out: &mut String,
    text: &str,
    x: f64,
    y: f64,
    pivot_x: f64,
    pivot_y: f64,
    font_size: f64,
    weight: FontWeight,
    italic: bool,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
    linespacing: Option<f64>,
    halo: Option<(Color, f64)>,
    font_family: &str,
) {
    let lines = if active_svg_text_mode() == TextMode::Plain {
        parse_plain_text_lines(text)
    } else {
        parse_mathtext_lines(text)
    };
    if lines.is_empty() {
        return;
    }
    let bold = matches!(weight, FontWeight::Bold);
    let ls = linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let n = lines.len();
    let line_step_pt = ls * font_size;

    let baseline_y = svg_baseline_y(y, font_size);
    let _ = write!(
        out,
        "<text x=\"{x:.2}\" y=\"{baseline_y:.2}\" font-size=\"{font_size:.2}\""
    );
    if let Some(w) = font_weight_str(weight) {
        let _ = write!(out, " font-weight=\"{w}\"");
    }
    if italic {
        out.push_str(" font-style=\"italic\"");
    }
    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
    push_opacity_attr(out, "fill-opacity", color.a);
    if let Some((hc, hw)) = halo.filter(|(hc, hw)| hc.a > 0.0 && hw.is_finite() && *hw > 0.0) {
        let _ = write!(
            out,
            " paint-order=\"stroke\" stroke=\"{}\" stroke-width=\"{hw:.2}\" stroke-linejoin=\"round\"",
            hc.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", hc.a);
    }
    out.push_str(" text-anchor=\"start\"");
    if rotation_deg.abs() > 1e-6 && rotation_deg.is_finite() {
        let _ = write!(
            out,
            " transform=\"rotate({rotation_deg:.2}, {pivot_x:.2}, {pivot_y:.2})\""
        );
    }
    out.push('>');

    with_active_svg_font_family(font_family, |fam| {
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
                        MathRunStyle::Normal => font_size,
                        MathRunStyle::Superscript | MathRunStyle::Subscript => {
                            (font_size * 0.70).max(1.0)
                        }
                    };
                    measure_plain_run_width(
                        &run.text,
                        run_fs,
                        bold,
                        run.effective_italic(italic),
                        fam,
                    )
                })
                .sum();
            let mut cur_x = match align {
                TextAlign::Left => x,
                TextAlign::Center => x - 0.5 * line_w,
                TextAlign::Right => x - line_w,
            };
            for run in line {
                let run_fs = match run.style {
                    MathRunStyle::Normal => font_size,
                    MathRunStyle::Superscript | MathRunStyle::Subscript => {
                        (font_size * 0.70).max(1.0)
                    }
                };
                let run_y = line_y + svg_math_run_offset_pt(run.style, font_size);
                let run_italic = run.effective_italic(italic);
                let mut extra = String::new();
                // Always emit explicit `y` on every positioned `<tspan>` so normal runs
                // following a superscript/subscript reset back to the line baseline.
                let _ = write!(extra, " y=\"{run_y:.2}\"");
                if run.style != MathRunStyle::Normal {
                    let _ = write!(extra, " font-size=\"{run_fs:.2}\"");
                }
                if run_italic != italic {
                    let st = if run_italic { "italic" } else { "normal" };
                    let _ = write!(extra, " font-style=\"{st}\"");
                }
                write_svg_positioned_segments(
                    out, &run.text, &mut cur_x, run_fs, bold, run_italic, fam, &extra,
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
fn write_svg_escaped_text(out: &mut String, s: &str) {
    if !s.chars().any(|c| {
        is_combining_mark(c) || is_math_alphanumeric_char(c) || is_math_symbol_fallback_char(c)
    }) {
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

/// Render rich 2D mathtext (`\frac`, `\sqrt`, `\overline`, `\underline`, matrices, extensible
/// delimiters, math alphabets, wide accents, explicit spacing) as a positioned SVG `<g>` group.
#[allow(clippy::too_many_arguments)]
pub fn push_rich_mathtext_svg(
    out: &mut String,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
    linespacing: Option<f64>,
    halo: Option<(Color, f64)>,
    font_family: &str,
) {
    push_rich_mathtext_svg_with_pivot_styled(
        out,
        text,
        x,
        y,
        x,
        y,
        font_size,
        weight,
        false,
        color,
        align,
        rotation_deg,
        linespacing,
        halo,
        font_family,
    );
}

/// Render rich 2D mathtext with explicit base `italic` style around `(x, y)`.
#[allow(clippy::too_many_arguments)]
pub fn push_rich_mathtext_svg_styled(
    out: &mut String,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    italic: bool,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
    linespacing: Option<f64>,
    halo: Option<(Color, f64)>,
    font_family: &str,
) {
    push_rich_mathtext_svg_with_pivot_styled(
        out,
        text,
        x,
        y,
        x,
        y,
        font_size,
        weight,
        italic,
        color,
        align,
        rotation_deg,
        linespacing,
        halo,
        font_family,
    );
}

/// Same as [`push_rich_mathtext_svg`], rotating around an explicit pivot `(pivot_x, pivot_y)`
/// with explicit base `italic` style (used by annotations with non-center vertical alignment so
/// glyphs and bbox share one pivot).
#[allow(clippy::too_many_arguments)]
pub fn push_rich_mathtext_svg_with_pivot_styled(
    out: &mut String,
    text: &str,
    x: f64,
    y: f64,
    pivot_x: f64,
    pivot_y: f64,
    font_size: f64,
    weight: FontWeight,
    italic: bool,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
    linespacing: Option<f64>,
    halo: Option<(Color, f64)>,
    font_family: &str,
) {
    let ls = linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let bold = matches!(weight, FontWeight::Bold);
    let layout = with_active_svg_font_family(font_family, |fam| {
        layout_mathtext_with_linespacing_styled(text, font_size, bold, italic, ls, fam)
    });
    if layout.lines.is_empty() {
        return;
    }

    let rotated = rotation_deg.is_finite() && rotation_deg.abs() > 1e-6;
    if rotated {
        let _ = writeln!(
            out,
            "<g transform=\"rotate({rotation_deg:.2}, {pivot_x:.2}, {pivot_y:.2})\">"
        );
    } else {
        out.push_str("<g>\n");
    }

    let rgb = color.to_svg_rgb();
    let halo_active = halo.filter(|(hc, hw)| hc.a > 0.0 && hw.is_finite() && *hw > 0.0);

    for (line_idx, line) in layout.lines.iter().enumerate() {
        let base_y = y + layout.line_baselines_pt[line_idx];
        let start_x = match align {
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
            } else if matches!(weight, FontWeight::Medium) {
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
            push_opacity_attr(out, "fill-opacity", color.a);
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
                    _ => font_family,
                };
                with_active_svg_font_family(span_fam_override, |fam| {
                    write_svg_positioned_segments(
                        out,
                        &span.text,
                        &mut cur_x,
                        span.font_size_pt,
                        span.font_style.is_bold(),
                        span.font_style.is_italic(),
                        fam,
                        "",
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
                    push_opacity_attr(out, "stroke-opacity", color.a);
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
                    push_opacity_attr(out, "stroke-opacity", color.a);
                    out.push_str("/>\n");
                }
                MathPrimitive::Dot { cx, cy, radius } => {
                    let _ = write!(
                        out,
                        "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{radius:.2}\" fill=\"{rgb}\"",
                        start_x + cx,
                        base_y + cy
                    );
                    push_opacity_attr(out, "fill-opacity", color.a);
                    out.push_str("/>\n");
                }
            }
        }
    }

    out.push_str("</g>\n");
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
pub fn write_svg_text_body(out: &mut String, raw_text: &str, x: f64, font_size: f64) {
    write_svg_text_body_with_linespacing_styled(out, raw_text, x, font_size, None, false);
}

#[allow(dead_code)]
pub fn write_svg_text_body_with_linespacing(
    out: &mut String,
    raw_text: &str,
    x: f64,
    font_size: f64,
    linespacing: Option<f64>,
) {
    write_svg_text_body_with_linespacing_styled(out, raw_text, x, font_size, linespacing, false);
}

pub fn write_svg_text_body_with_linespacing_styled(
    out: &mut String,
    raw_text: &str,
    x: f64,
    font_size: f64,
    linespacing: Option<f64>,
    base_italic: bool,
) {
    let lines = if active_svg_text_mode() == TextMode::Plain {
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

pub fn push_positioned_text_halo(
    out: &mut String,
    pt: &PositionedText,
    halo_color: Color,
    halo_width: f64,
) {
    if pt.text.is_empty() || !pt.x.is_finite() || !pt.y.is_finite() {
        return;
    }
    if svg_has_rich_mathtext(&pt.text) {
        push_rich_mathtext_svg(
            out,
            &pt.text,
            pt.x,
            pt.y,
            pt.font_size,
            pt.weight,
            pt.color,
            pt.align,
            pt.rotation_deg,
            None,
            Some((halo_color, halo_width)),
            "",
        );
        return;
    }
    if svg_text_needs_chunk_isolation(&pt.text) {
        push_chunk_isolated_text_with_pivot_styled(
            out,
            &pt.text,
            pt.x,
            pt.y,
            pt.x,
            pt.y,
            pt.font_size,
            pt.weight,
            false,
            pt.color,
            pt.align,
            pt.rotation_deg,
            None,
            Some((halo_color, halo_width)),
            "",
        );
        return;
    }
    let anchor = text_anchor_str(pt.align);
    let baseline_y = svg_baseline_y(pt.y, pt.font_size);
    let _ = write!(
        out,
        "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{:.2}\"",
        pt.x, baseline_y, pt.font_size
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
    let _ = write!(out, " text-anchor=\"{anchor}\"");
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
    push_text_styled(
        out,
        text,
        x,
        y,
        font_size,
        weight,
        false,
        color,
        align,
        rotation_deg,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn push_text_styled(
    out: &mut String,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    italic: bool,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
) {
    if text.is_empty() || !x.is_finite() || !y.is_finite() {
        return;
    }
    if svg_has_rich_mathtext(text) {
        push_rich_mathtext_svg_styled(
            out,
            text,
            x,
            y,
            font_size,
            weight,
            italic,
            color,
            align,
            rotation_deg,
            None,
            None,
            "",
        );
        return;
    }
    if svg_text_needs_chunk_isolation(text) {
        push_chunk_isolated_text_with_pivot_styled(
            out,
            text,
            x,
            y,
            x,
            y,
            font_size,
            weight,
            italic,
            color,
            align,
            rotation_deg,
            None,
            None,
            "",
        );
        return;
    }
    let anchor = text_anchor_str(align);
    let baseline_y = svg_baseline_y(y, font_size);
    let _ = write!(
        out,
        "<text x=\"{x:.2}\" y=\"{baseline_y:.2}\" font-size=\"{font_size:.2}\""
    );
    if let Some(w) = font_weight_str(weight) {
        let _ = write!(out, " font-weight=\"{w}\"");
    }
    if italic {
        out.push_str(" font-style=\"italic\"");
    }
    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
    push_opacity_attr(out, "fill-opacity", color.a);
    let _ = write!(out, " text-anchor=\"{anchor}\"");
    if rotation_deg.abs() > 1e-6 && rotation_deg.is_finite() {
        let _ = write!(
            out,
            " transform=\"rotate({rotation_deg:.2}, {x:.2}, {y:.2})\""
        );
    }
    out.push('>');
    write_svg_text_body_with_linespacing_styled(out, text, x, font_size, None, italic);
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
