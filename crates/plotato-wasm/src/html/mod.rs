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

mod interactive;
mod metadata;
mod payload;
mod scene3d;
mod svg_annotate;
mod template;
#[cfg(test)]
#[path = "tests.rs"]
mod unit_tests;

pub use interactive::MAX_COMPILED_HTML_STATES;

use crate::WasmError;
use metadata::extract_metadata;
use plotato_core::{FigureSpec, is_dark_theme};
use plotato_export_svg::{render_svg_with_layout, render_svg_with_layout_adaptive_chrome};
use plotato_layout::{AxesLayout as LayoutAxes, LayoutResult, solve_layout};
use plotato_style::Color;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use svg_annotate::annotate_and_scope_svg;
use template::{EmbedFragmentInput, INTERACTIVE_JS, build_embed_fragment, wrap_html_document};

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
    /// When `true` (default), enable the **adaptive host theme**: if neither `facecolor`
    /// nor an explicit figure facecolor (`FigureSpec::theme_override.figure_facecolor`)
    /// is set, the theme is light, and its figure facecolor is the stock opaque white,
    /// the embed renders with a transparent outer background, tags default-ink outer
    /// chrome (spines, ticks, tick/axis labels, outer titles, suptitle, outer colorbars
    /// and legends) so it follows the host's `currentColor` / dark mode, and makes the
    /// toolbar, HUD, and tooltips dark-mode aware. Inner plot content is never restyled.
    /// Set `false` to always render the theme's opaque figure background (as the
    /// standalone [`render_interactive_html_impl`] document does).
    ///
    /// **Migration:** this field was added after `include_js` / `facecolor` /
    /// `linked_brush`; build options with struct update syntax
    /// (`EmbedHtmlOptions { linked_brush: true, ..EmbedHtmlOptions::default() }`) so
    /// future fields never break downstream code.
    pub adaptive_theme: bool,
}

impl Default for EmbedHtmlOptions {
    fn default() -> Self {
        Self {
            include_js: true,
            facecolor: None,
            linked_brush: false,
            adaptive_theme: true,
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
    let adaptive = is_adaptive_embed(spec, layout, options);
    let eff_layout: Cow<'_, LayoutResult> = if let Some(fc) = options.facecolor {
        let mut cloned = layout.clone();
        cloned.theme.figure_facecolor = fc;
        Cow::Owned(cloned)
    } else if adaptive {
        let mut cloned = layout.clone();
        cloned.theme.figure_facecolor = Color::TRANSPARENT;
        Cow::Owned(cloned)
    } else {
        Cow::Borrowed(layout)
    };
    let raw_svg = if adaptive {
        render_svg_with_layout_adaptive_chrome(spec, &eff_layout)?
    } else {
        render_svg_with_layout(spec, &eff_layout)?
    };
    let uid = make_unique_container_id(spec, &eff_layout);

    let chrome_ctx = adaptive.then(|| plotato_export_svg::AdaptiveChromeCtx::from_spec(spec));
    let mut payload = extract_metadata(spec, &eff_layout, &uid, options.linked_brush, chrome_ctx)?;
    if adaptive {
        // Keep publication-white PNG downloads for the adaptive (transparent) stage.
        payload.figure_facecolor = layout.theme.figure_facecolor.to_svg_rgb();
    }
    let annotated_svg = annotate_and_scope_svg(spec, &eff_layout, &raw_svg, &uid)?;

    let raw_json = serde_json::to_string(&payload)?;
    let safe_json = escape_json_for_html_script(&raw_json);

    let count_2d = payload.axes.iter().filter(|a| !a.is_3d).count();
    let has_2d = count_2d > 0;
    let has_3d = payload.axes.iter().any(|a| a.is_3d);

    Ok(build_embed_fragment(&EmbedFragmentInput {
        uid: &uid,
        spec,
        layout: &eff_layout,
        annotated_svg: &annotated_svg,
        safe_json: &safe_json,
        has_2d,
        has_3d,
        has_multi_2d: count_2d > 1,
        options,
        adaptive,
    }))
}

/// Decide whether an embed uses the adaptive host theme (see [`EmbedHtmlOptions::adaptive_theme`]).
pub(crate) fn is_adaptive_embed(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &EmbedHtmlOptions,
) -> bool {
    if !options.adaptive_theme || options.facecolor.is_some() {
        return false;
    }
    if spec
        .theme_override
        .as_ref()
        .is_some_and(|ov| ov.figure_facecolor.is_some())
    {
        return false;
    }
    let theme = &layout.theme;
    // Respect intentionally tinted / transparent / dark theme backgrounds; all supported
    // projections (Cartesian, WCS, polar, Geo, Taylor, 3D, Globe3D) tag outer chrome.
    theme.figure_facecolor == Color::WHITE
        && !is_dark_theme(theme)
        && spec.axes.iter().all(axes_tree_supports_adaptive_chrome)
        && layout
            .axes
            .iter()
            .all(|al| insets_stay_on_host_face(spec, al, theme))
        && layout
            .axes
            .iter()
            .all(|al| interior_chrome_stays_on_face(spec, al, theme))
}

/// `false` when a Cartesian axes (or one of its panels) has an active tick/label side anchored
/// inside the plot box (centered or interior `zero` spine, active side moved onto the face):
/// zoom/pan can regenerate those interior labels across the face edge onto the host page, so
/// keep the opaque embed.
fn interior_chrome_stays_on_face(
    spec: &FigureSpec,
    al: &LayoutAxes,
    theme: &plotato_style::Theme,
) -> bool {
    let own = match spec.axes_ref(al.axes_id) {
        Some(ax) if matches!(ax.projection, plotato_core::AxesProjection::Cartesian2D) => {
            !plotato_export_svg::chrome::has_interior_active_side(ax, al, theme)
        }
        _ => true,
    };
    own && al
        .panels
        .iter()
        .all(|p| interior_chrome_stays_on_face(spec, &p.axes, theme))
}

/// `true` when every inset (recursively, including panels) and its outer tick/axis labels
/// sit inside its host's plot face. Insets whose chrome overhangs onto the host background
/// (e.g. `broken_axis` segments) have inner (fixed-ink) labels on the page, so such
/// figures fall back to the classic opaque embed rather than risk low-contrast labels.
fn insets_stay_on_host_face(
    spec: &FigureSpec,
    al: &LayoutAxes,
    theme: &plotato_style::Theme,
) -> bool {
    const TOL: f64 = 0.5;
    let pb = al.plot_box;
    let inside = |r: plotato_layout::Rect| {
        r.x >= pb.x - TOL
            && r.y >= pb.y - TOL
            && r.x + r.width <= pb.right() + TOL
            && r.y + r.height <= pb.bottom() + TOL
    };
    al.insets.iter().all(|inset| {
        let ia = &inset.axes;
        // Measure the inset's actual chrome (resolved tick anchors, measured tick-label
        // strings, titles, axis labels); anything unmodelled falls back conservatively.
        let extent = spec
            .axes_ref(ia.axes_id)
            .and_then(|ax| plotato_export_svg::chrome::cartesian_chrome_extent(ax, ia, theme));
        extent.is_some_and(|ext| inside(ext) && inside(ia.plot_box) && inside(ia.outer_box))
            && insets_stay_on_host_face(spec, ia, theme)
    }) && al
        .panels
        .iter()
        .all(|p| insets_stay_on_host_face(spec, &p.axes, theme))
}

fn axes_tree_supports_adaptive_chrome(ax: &plotato_core::AxesSpec) -> bool {
    use plotato_core::AxesProjection;
    matches!(
        ax.projection,
        AxesProjection::Cartesian2D
            | AxesProjection::Wcs(_)
            | AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Taylor { .. }
            | AxesProjection::ThreeD(_)
            | AxesProjection::Globe3D { .. }
    ) && ax
        .panels
        .iter()
        .all(|p| axes_tree_supports_adaptive_chrome(&p.axes))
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
    // Standalone documents own their page background, so keep the theme's opaque figure
    // background and non-adaptive chrome.
    let fragment = render_embed_html_with_options_and_layout_impl(
        spec,
        layout,
        &EmbedHtmlOptions {
            adaptive_theme: false,
            ..EmbedHtmlOptions::default()
        },
    )?;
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
