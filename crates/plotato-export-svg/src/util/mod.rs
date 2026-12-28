mod chrome;
mod fallback;
mod mathtext;
mod text;

pub use chrome::{AdaptiveChromeCtx, is_neutral_dark_ink};
pub(crate) use chrome::{
    AdaptiveChromeGuard, ChromeKind, adaptive_chrome_active, adaptive_chrome_ctx, chrome_mark,
    chrome_tag_since, emit_chrome,
};
pub(crate) use fallback::{push_chunk_isolated_text, svg_text_needs_chunk_isolation};
pub(crate) use mathtext::push_rich_mathtext_svg;
pub(crate) use text::{
    SvgTextStyle, push_positioned_text, push_positioned_text_halo, push_text, svg_baseline_y,
    write_svg_text_body, write_svg_text_body_with_linespacing_styled,
};

use plotato_core::{ColorNorm, ScaleKind, TextMode, scale_normalize};
use plotato_layout::Rect;
use plotato_style::{FontWeight, LineStyle, TextAlign, has_rich_mathtext};
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;

thread_local! {
    static ACTIVE_SVG_FONT_FAMILY: RefCell<String> = const { RefCell::new(String::new()) };
    static ACTIVE_SVG_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
    static SKIP_ANNOTATION_BBOX: Cell<bool> = const { Cell::new(false) };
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
pub(super) fn with_active_svg_font_family<R>(explicit: &str, f: impl FnOnce(&str) -> R) -> R {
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
    let a = if alpha.is_finite() {
        plotato_core::render_math::effective_alpha(f64::from(alpha), 1.0) as f32
    } else {
        alpha.clamp(0.0, 1.0)
    };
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
    let (dashes, _) =
        plotato_core::render_math::resolve_dashes_pt(linestyle, linewidth, dash_pattern);
    if !dashes.is_empty() {
        out.push_str(" stroke-dasharray=\"");
        for (i, d) in dashes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d:.2}");
        }
        out.push('"');
    }
    if let Some(off) = dash_offset.filter(|v| v.is_finite()) {
        let _ = write!(out, " stroke-dashoffset=\"{off:.2}\"");
    }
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
