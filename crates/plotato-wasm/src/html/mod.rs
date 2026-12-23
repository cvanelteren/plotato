//! Zero-dependency standalone interactive HTML5 exporter for Plotato.
//!
//! Generates a single self-contained HTML document with:
//! - Scoped unique container IDs (safe for Jupyter `_repr_html_()` and multi-plot pages)
//! - Crisp embedded UltraPlot vector SVG from `plotato-export-svg`
//! - Safely escaped `<script type="application/json">` interaction payload
//! - Inline CSS + vanilla JS controller for:
//!   1. Live hover tooltips & hairline crosshair
//!   2. Cursor-centered scroll-wheel zoom & click-and-drag pan on 2D axes
//!   3. Interactive legend item toggling
//!   4. HiDPI 60 FPS `<canvas>` 3D orbit & zoom with Lambert shading & bounding cube
//!   5. Minimal UltraPlot toolbar (Reset View, Toggle Crosshair, Download SVG)

mod metadata;
mod payload;
mod scene3d;
mod svg_annotate;
mod template;
#[cfg(test)]
#[path = "tests.rs"]
mod unit_tests;

use crate::WasmError;
use metadata::extract_metadata;
use plotato_core::FigureSpec;
use plotato_export_svg::render_svg_with_layout;
use plotato_layout::{LayoutResult, solve_layout};
use plotato_style::Color;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use svg_annotate::annotate_and_scope_svg;
use template::{INTERACTIVE_JS, build_embed_fragment, wrap_html_document};

/// Options controlling embeddable HTML fragment generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbedHtmlOptions {
    /// When `true` (default), inline the interactive JS runtime (idempotently defining
    /// `window.__plotatoInitEmbed`) and invoke it for this figure. When `false`, omit the
    /// shared runtime JS and emit only a lightweight `window.__plotatoInitEmbed(...)` call
    /// (for pages that include [`embed_runtime_js()`] once in `<head>` or a shared `<script>`).
    pub include_js: bool,
    /// Optional stage/container background color override. When `None`, uses
    /// `layout.theme.figure_facecolor`. Transparent colors (`alpha <= 0.0`) emit
    /// CSS `transparent` instead of `#000000`.
    pub facecolor: Option<Color>,
    /// When `true`, enable interactive linked cross-panel brushing by default so
    /// box/lasso selections in one subplot highlight matching point indices across
    /// all matching-length series in other subplots.
    pub linked_brush: bool,
}

impl Default for EmbedHtmlOptions {
    fn default() -> Self {
        Self {
            include_js: true,
            facecolor: None,
            linked_brush: false,
        }
    }
}

/// Return the shared zero-dependency JavaScript runtime defining `window.__plotatoInitEmbed`.
pub fn embed_runtime_js() -> &'static str {
    INTERACTIVE_JS
}

fn color_to_css(c: Color) -> String {
    if c.a <= 0.0 {
        "transparent".to_string()
    } else if c.a < 1.0 {
        let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
        format!("rgba({r}, {g}, {b}, {:.3})", c.a.clamp(0.0, 1.0))
    } else {
        c.to_svg_rgb()
    }
}

static INSTANCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Render a `FigureSpec` into a self-contained, collision-free embeddable HTML fragment
/// (`<div class="plotato-embed" ...>...</div>`) with no `<!doctype html>`/`<html>`/`<body>`.
pub fn render_embed_html_impl(spec: &FigureSpec) -> Result<String, WasmError> {
    render_embed_html_with_options_impl(spec, &EmbedHtmlOptions::default())
}

/// Render a `FigureSpec` into an embeddable HTML fragment with explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options_impl(
    spec: &FigureSpec,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    let layout = solve_layout(spec)?;
    render_embed_html_with_options_and_layout_impl(spec, &layout, options)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` into a self-contained, collision-free
/// embeddable HTML fragment.
pub fn render_embed_html_with_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    render_embed_html_with_options_and_layout_impl(spec, layout, &EmbedHtmlOptions::default())
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` and explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options_and_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    let eff_layout: Cow<'_, LayoutResult> = if let Some(fc) = options.facecolor {
        let mut cloned = layout.clone();
        cloned.theme.figure_facecolor = fc;
        Cow::Owned(cloned)
    } else {
        Cow::Borrowed(layout)
    };
    let raw_svg = render_svg_with_layout(spec, &eff_layout)?;
    let uid = make_unique_container_id(spec, &eff_layout);

    let payload = extract_metadata(spec, &eff_layout, &uid, options.linked_brush)?;
    let annotated_svg = annotate_and_scope_svg(spec, &eff_layout, &raw_svg, &uid)?;

    let raw_json = serde_json::to_string(&payload)?;
    let safe_json = escape_json_for_html_script(&raw_json);

    let count_2d = payload.axes.iter().filter(|a| !a.is_3d).count();
    let has_2d = count_2d > 0;
    let has_3d = payload.axes.iter().any(|a| a.is_3d);

    Ok(build_embed_fragment(
        &uid,
        spec,
        &eff_layout,
        &annotated_svg,
        &safe_json,
        has_2d,
        has_3d,
        count_2d > 1,
        options,
    ))
}

/// Render a `FigureSpec` into a self-contained zero-dependency interactive HTML5 document.
pub fn render_interactive_html_impl(spec: &FigureSpec) -> Result<String, WasmError> {
    let layout = solve_layout(spec)?;
    render_interactive_html_with_layout_impl(spec, &layout)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` into a standalone interactive HTML5 document.
pub fn render_interactive_html_with_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    let fragment = render_embed_html_with_layout_impl(spec, layout)?;
    Ok(wrap_html_document(spec, layout, &fragment))
}

fn make_unique_container_id(spec: &FigureSpec, layout: &LayoutResult) -> String {
    let seq = INSTANCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut hash, &layout.figure_width_pt.to_bits().to_le_bytes());
    mix(&mut hash, &layout.figure_height_pt.to_bits().to_le_bytes());
    mix(&mut hash, &spec.axes.len().to_le_bytes());
    if let Some(title) = &spec.suptitle {
        mix(&mut hash, title.as_bytes());
    }
    for ax in &spec.axes {
        mix(&mut hash, &ax.id.to_le_bytes());
        mix(&mut hash, &ax.series.len().to_le_bytes());
        if let Some(t) = &ax.config.title {
            mix(&mut hash, t.as_bytes());
        }
    }
    format!("mp-fig-{seq:x}-{:08x}", (hash & 0xffff_ffff) as u32)
}

/// Escape `<`, `>`, `&`, and line/paragraph separators so JSON embedded inside
/// `<script type="application/json">` can never break out via `</script>`.
pub(crate) fn escape_json_for_html_script(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 16);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

fn write_escaped_attr(out: &mut String, s: &str) {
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

fn escape_html_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}
