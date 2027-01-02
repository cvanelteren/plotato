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
    SvgTextStyle, push_font_family_attr, push_positioned_text, push_positioned_text_halo,
    push_text, svg_baseline_y, write_svg_text_body, write_svg_text_body_with_linespacing_styled,
};

use plotato_core::{ColorNorm, ScaleKind, TextMode, scale_normalize};
use plotato_layout::Rect;
use plotato_style::fmt_fast::{push_fixed2, push_fixed3_f32};
use plotato_style::{FontWeight, LineStyle, TextAlign, has_rich_mathtext};
use std::cell::{Cell, RefCell};

thread_local! {
    static ACTIVE_SVG_FONT_FAMILY: RefCell<String> = const { RefCell::new(String::new()) };
    static ACTIVE_SVG_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
    static SKIP_ANNOTATION_BBOX: Cell<bool> = const { Cell::new(false) };
    static ACTIVE_SVG_CANVAS_SIZE: Cell<(f64, f64)> = const { Cell::new((0.0, 0.0)) };
}

pub(crate) struct ActiveSvgCanvasSizeGuard {
    prev: (f64, f64),
}

impl ActiveSvgCanvasSizeGuard {
    pub(crate) fn set(size_pt: (f64, f64)) -> Self {
        let prev = ACTIVE_SVG_CANVAS_SIZE.with(|cell| cell.replace(size_pt));
        Self { prev }
    }
}

impl Drop for ActiveSvgCanvasSizeGuard {
    fn drop(&mut self) {
        ACTIVE_SVG_CANVAS_SIZE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_svg_canvas_size() -> (f64, f64) {
    ACTIVE_SVG_CANVAS_SIZE.with(Cell::get)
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
pub(crate) fn write_escaped_xml(out: &mut String, s: &str) {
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

pub(crate) fn font_weight_str(weight: FontWeight) -> Option<&'static str> {
    match weight {
        FontWeight::Normal => None,
        FontWeight::Medium => Some("500"),
        FontWeight::Bold => Some("bold"),
    }
}

pub(crate) fn text_anchor_str(align: TextAlign) -> &'static str {
    match align {
        TextAlign::Left => "start",
        TextAlign::Center => "middle",
        TextAlign::Right => "end",
    }
}

#[inline]
pub(crate) fn push_opacity_attr(out: &mut String, attr_name: &str, alpha: f32) {
    let a = if alpha.is_finite() {
        plotato_core::render_math::effective_alpha(f64::from(alpha), 1.0) as f32
    } else {
        alpha.clamp(0.0, 1.0)
    };
    if a < 0.999 {
        out.push(' ');
        out.push_str(attr_name);
        out.push_str("=\"");
        push_fixed3_f32(out, a);
        out.push('"');
    }
}

#[inline]
pub(crate) fn push_svg_cmd_xy(out: &mut String, cmd: &str, x: f64, y: f64) {
    out.push_str(cmd);
    push_fixed2(out, x);
    out.push(' ');
    push_fixed2(out, y);
}

#[inline]
pub(crate) fn push_svg_point_pair(out: &mut String, x: f64, y: f64) {
    push_fixed2(out, x);
    out.push(',');
    push_fixed2(out, y);
}

pub(crate) fn push_dash_attr(out: &mut String, linestyle: LineStyle, linewidth: f64) {
    let dashes = linestyle.dash_array(linewidth);
    if dashes.is_empty() {
        return;
    }
    out.push_str(" stroke-dasharray=\"");
    for (i, &d) in dashes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_fixed2(out, d);
    }
    out.push('"');
}

pub(crate) fn push_custom_dash_attr(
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
        for (i, &d) in dashes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_fixed2(out, d);
        }
        out.push('"');
    }
    if let Some(off) = dash_offset.filter(|v| v.is_finite()) {
        out.push_str(" stroke-dashoffset=\"");
        push_fixed2(out, off);
        out.push('"');
    }
}

pub(crate) struct DataMapper2D<'a> {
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
    pub(crate) fn map_x_norm(&self, x: f64) -> f64 {
        let t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if self.invert_x { 1.0 - t } else { t }
    }

    #[inline]
    pub(crate) fn map_y_norm(&self, y: f64) -> f64 {
        let t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if self.invert_y { 1.0 - t } else { t }
    }

    #[inline]
    pub(crate) fn map_x(&self, x: f64) -> f64 {
        let tx = self.map_x_norm(x);
        self.plot_box.x + tx * self.plot_box.width
    }

    #[inline]
    pub(crate) fn map_y(&self, y: f64) -> f64 {
        let ty = self.map_y_norm(y);
        self.plot_box.y + (1.0 - ty) * self.plot_box.height
    }

    #[inline]
    pub(crate) fn map_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        plotato_core::render_math::finite_point_2d(self.map_x(x), self.map_y(y))
    }
}

pub(crate) use plotato_core::marks::resolve_vmin_vmax;
