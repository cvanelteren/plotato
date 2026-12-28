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
use payload::HexColor;
use plotato_core::{AxesProjection, AxisBelow, FigureSpec, SeriesSpec, is_dark_theme};
use plotato_export_svg::{render_svg_with_layout, render_svg_with_layout_adaptive_chrome};
use plotato_layout::{AxesLayout as LayoutAxes, LayoutResult, solve_layout};
use plotato_style::{Color, HatchPattern};
use std::borrow::Cow;
use std::io::Write as IoWrite;
use std::sync::atomic::{AtomicU64, Ordering};
use template::{
    EmbedFragmentInput, INTERACTIVE_JS, write_embed_fragment_into, write_html_document_footer,
    write_html_document_header,
};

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

fn axes_has_hatch(ax: &plotato_core::AxesSpec) -> bool {
    if ax.config.hatch != HatchPattern::None {
        return true;
    }
    ax.series.iter().any(|s| match s {
        SeriesSpec::Bar { hatch, .. }
        | SeriesSpec::Histogram { hatch, .. }
        | SeriesSpec::BoxPlot { hatch, .. }
        | SeriesSpec::FillBetween { hatch, .. } => *hatch != HatchPattern::None,
        _ => false,
    })
}

fn series_point_estimate(s: &SeriesSpec) -> usize {
    match s {
        SeriesSpec::Line { x, .. }
        | SeriesSpec::Scatter { x, .. }
        | SeriesSpec::ErrorBar { x, .. }
        | SeriesSpec::Stem { x, .. }
        | SeriesSpec::FillBetween { x, .. } => x.len(),
        SeriesSpec::Bar { positions, .. } => positions.len(),
        _ => 0,
    }
}

fn can_skeleton_skip_axes(ax: &plotato_core::AxesSpec) -> bool {
    matches!(ax.projection, AxesProjection::Cartesian2D)
        && ax.series.len() >= 2
        && ax.patches.is_empty()
        && ax.twin_x.is_none()
        && ax.twin_y.is_none()
        && ax.extra_twins.is_empty()
        && ax.panels.is_empty()
        && ax.insets.is_empty()
        && ax.config.axisbelow != AxisBelow::Line
        && !metadata::is_pie_only_axes(ax)
        && !axes_has_hatch(ax)
}

/// When heavy multi-series 2D axes will be replaced per-series by `render_per_series_groups`,
/// avoid rendering those series twice by replacing them with an empty placeholder Line in the
/// initial full-figure SVG pass (only when the skipped points outweigh any cloning cost).
fn build_svg_skeleton_spec(spec: &FigureSpec) -> Option<FigureSpec> {
    let mut skipped_pts = 0usize;
    let mut kept_pts = 0usize;
    let mut any_skippable = false;
    for ax in &spec.axes {
        let pts: usize = ax.series.iter().map(series_point_estimate).sum();
        if can_skeleton_skip_axes(ax) && pts >= 512 {
            skipped_pts += pts;
            any_skippable = true;
        } else {
            kept_pts += pts;
        }
    }
    if !any_skippable || skipped_pts < kept_pts {
        return None;
    }
    let mut skel = FigureSpec {
        spec_version: spec.spec_version.clone(),
        schema_version: spec.schema_version,
        theme: spec.theme.clone(),
        size_in: spec.size_in,
        dpi: spec.dpi,
        grid: spec.grid.clone(),
        axes: Vec::with_capacity(spec.axes.len()),
        guides: spec.guides.clone(),
        suptitle: spec.suptitle.clone(),
        suptitle_color: spec.suptitle_color,
        suptitle_x: spec.suptitle_x,
        suptitle_y: spec.suptitle_y,
        suptitle_ha: spec.suptitle_ha,
        suptitle_va: spec.suptitle_va,
        abc: spec.abc.clone(),
        annotations: spec.annotations.clone(),
        custom_colormaps: spec.custom_colormaps.clone(),
        theme_override: spec.theme_override.clone(),
        text_mode: spec.text_mode,
        typst_preamble: spec.typst_preamble.clone(),
        interactive: None,
    };
    for ax in &spec.axes {
        let pts: usize = ax.series.iter().map(series_point_estimate).sum();
        if can_skeleton_skip_axes(ax) && pts >= 512 {
            let mut empty_ax = plotato_core::AxesSpec::new(ax.id, ax.cell);
            empty_ax.projection = ax.projection.clone();
            empty_ax.config = ax.config.clone();
            empty_ax.annotations = ax.annotations.clone();
            // Empty Line ensures `render_axes_2d` still emits the clip `<g>` placeholder.
            empty_ax.add_line(Vec::new(), Vec::new(), None, &spec.theme);
            skel.axes.push(empty_ax);
        } else {
            skel.axes.push(ax.clone());
        }
    }
    Some(skel)
}

fn render_embed_html_into(
    out: &mut String,
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &EmbedHtmlOptions,
) -> Result<(), WasmError> {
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
    let skeleton = build_svg_skeleton_spec(spec);
    let svg_spec = skeleton.as_ref().unwrap_or(spec);
    let raw_svg = if adaptive {
        render_svg_with_layout_adaptive_chrome(svg_spec, &eff_layout)?
    } else {
        render_svg_with_layout(svg_spec, &eff_layout)?
    };
    let uid = make_unique_container_id(spec, &eff_layout);

    let chrome_ctx = adaptive.then(|| plotato_export_svg::AdaptiveChromeCtx::from_spec(spec));
    let mut payload = extract_metadata(spec, &eff_layout, &uid, options.linked_brush, chrome_ctx)?;
    if adaptive {
        // Keep publication-white PNG downloads for the adaptive (transparent) stage.
        payload.figure_facecolor = HexColor::from_color(layout.theme.figure_facecolor);
    }

    let count_2d = payload.axes.iter().filter(|a| !a.is_3d).count();
    let has_2d = count_2d > 0;
    let has_3d = payload.axes.iter().any(|a| a.is_3d);

    write_embed_fragment_into(
        out,
        &EmbedFragmentInput {
            uid: &uid,
            spec,
            layout: &eff_layout,
            raw_svg: &raw_svg,
            payload: &payload,
            has_2d,
            has_3d,
            has_multi_2d: count_2d > 1,
            options,
            adaptive,
        },
    )
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` and explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options_and_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    let mut out = String::new();
    render_embed_html_into(&mut out, spec, layout, options)?;
    Ok(out)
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
    let mut out = String::with_capacity(INTERACTIVE_JS.len() + 32_768);
    write_html_document_header(&mut out, spec, layout);
    render_embed_html_into(
        &mut out,
        spec,
        layout,
        &EmbedHtmlOptions {
            adaptive_theme: false,
            ..EmbedHtmlOptions::default()
        },
    )?;
    write_html_document_footer(&mut out);
    Ok(out)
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

/// Streaming `std::io::Write` adapter that escapes `<`, `>`, `&`, and U+2028/U+2029 directly
/// into an output byte buffer as `serde_json::to_writer` emits UTF-8 JSON bytes.
struct HtmlScriptEscapingWriter<'a> {
    out: &'a mut Vec<u8>,
    pending: [u8; 2],
    pending_len: usize,
}

impl<'a> HtmlScriptEscapingWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            pending: [0; 2],
            pending_len: 0,
        }
    }

    fn finish(mut self) {
        if self.pending_len > 0 {
            self.out
                .extend_from_slice(&self.pending[..self.pending_len]);
            self.pending_len = 0;
        }
    }
}

impl IoWrite for HtmlScriptEscapingWriter<'_> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut idx = 0usize;
        if self.pending_len > 0 {
            while idx < buf.len() && self.pending_len > 0 {
                if self.pending_len == 1 {
                    if buf[idx] == 0x80 {
                        self.pending[1] = 0x80;
                        self.pending_len = 2;
                        idx += 1;
                    } else {
                        self.out.push(0xE2);
                        self.pending_len = 0;
                    }
                } else {
                    match buf[idx] {
                        0xA8 => {
                            self.out.extend_from_slice(b"\\u2028");
                            idx += 1;
                        }
                        0xA9 => {
                            self.out.extend_from_slice(b"\\u2029");
                            idx += 1;
                        }
                        _ => {
                            self.out.extend_from_slice(&[0xE2, 0x80]);
                        }
                    }
                    self.pending_len = 0;
                }
            }
        }
        let len = buf.len();
        let mut flush_start = idx;
        while idx < len {
            match buf[idx] {
                b'<' => {
                    self.out.extend_from_slice(&buf[flush_start..idx]);
                    self.out.extend_from_slice(b"\\u003c");
                    idx += 1;
                    flush_start = idx;
                }
                b'>' => {
                    self.out.extend_from_slice(&buf[flush_start..idx]);
                    self.out.extend_from_slice(b"\\u003e");
                    idx += 1;
                    flush_start = idx;
                }
                b'&' => {
                    self.out.extend_from_slice(&buf[flush_start..idx]);
                    self.out.extend_from_slice(b"\\u0026");
                    idx += 1;
                    flush_start = idx;
                }
                0xE2 => {
                    if idx + 2 < len {
                        if buf[idx + 1] == 0x80 && (buf[idx + 2] == 0xA8 || buf[idx + 2] == 0xA9) {
                            self.out.extend_from_slice(&buf[flush_start..idx]);
                            if buf[idx + 2] == 0xA8 {
                                self.out.extend_from_slice(b"\\u2028");
                            } else {
                                self.out.extend_from_slice(b"\\u2029");
                            }
                            idx += 3;
                            flush_start = idx;
                        } else {
                            idx += 1;
                        }
                    } else if idx + 1 == len {
                        self.out.extend_from_slice(&buf[flush_start..idx]);
                        self.pending[0] = 0xE2;
                        self.pending_len = 1;
                        return Ok(len);
                    } else if buf[idx + 1] == 0x80 {
                        self.out.extend_from_slice(&buf[flush_start..idx]);
                        self.pending = [0xE2, 0x80];
                        self.pending_len = 2;
                        return Ok(len);
                    } else {
                        idx += 1;
                    }
                }
                _ => idx += 1,
            }
        }
        if flush_start < len {
            self.out.extend_from_slice(&buf[flush_start..len]);
        }
        Ok(len)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Serialize `value` directly into `out` as JSON escaped for `<script type="application/json">`.
pub(super) fn write_escaped_json_into<T: serde::Serialize>(
    out: &mut String,
    value: &T,
    reserve_hint: usize,
) -> Result<(), WasmError> {
    let mut bytes = Vec::with_capacity(reserve_hint.max(256));
    let mut writer = HtmlScriptEscapingWriter::new(&mut bytes);
    serde_json::to_writer(&mut writer, value)?;
    writer.finish();
    let json = std::str::from_utf8(&bytes)
        .map_err(|e| WasmError::InvalidViewport(format!("non-utf8 json payload emitted: {e}")))?;
    out.push_str(json);
    Ok(())
}

/// Escape `<`, `>`, `&`, and line/paragraph separators so JSON embedded inside
/// `<script type="application/json">` can never break out via `</script>`.
#[cfg(test)]
pub(crate) fn escape_json_for_html_script(json: &str) -> String {
    let mut out = Vec::with_capacity(json.len() + 16);
    let mut writer = HtmlScriptEscapingWriter::new(&mut out);
    let _ = writer.write(json.as_bytes());
    writer.finish();
    String::from_utf8(out).unwrap_or_default()
}

fn write_escaped_attr(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut flush_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            b'\'' => "&apos;",
            _ => continue,
        };
        out.push_str(&s[flush_start..i]);
        out.push_str(esc);
        flush_start = i + 1;
    }
    if flush_start < bytes.len() {
        out.push_str(&s[flush_start..]);
    }
}

fn write_escaped_html_text(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut flush_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            b'\'' => "&#39;",
            _ => continue,
        };
        out.push_str(&s[flush_start..i]);
        out.push_str(esc);
        flush_start = i + 1;
    }
    if flush_start < bytes.len() {
        out.push_str(&s[flush_start..]);
    }
}
