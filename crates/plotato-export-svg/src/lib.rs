//! Publication vector SVG exporter for Plotato.

mod axes;
pub mod chrome;
mod display_list;
mod geo;
mod guides;
mod hatch;
mod markers;
mod polar;
mod polar_patches;
mod scene3d;
mod scene3d_layers;
mod series2d;
mod util;

pub use crate::axes::taylor_diagram_rect;
use crate::axes::{render_all_figure_insets, render_axes};
#[doc(hidden)]
pub use crate::geo::{ClippedOrthoPoly, orthographic_clip_polygon, orthographic_clip_polyline};
use crate::guides::{render_colorbar, render_legend, write_colorbar_gradient_def};
use crate::hatch::HatchRegistry;
pub use crate::util::{AdaptiveChromeCtx, is_neutral_dark_ink};
use crate::util::{
    AdaptiveChromeGuard, ChromeKind, adaptive_chrome_ctx, emit_chrome, push_opacity_attr,
    push_positioned_text, write_escaped_xml,
};
use plotato_core::{
    AxesProjection, AxesSpec, BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput,
    TextMode,
};
use plotato_layout::{AxesLayout, LayoutError, LayoutResult, Rect, solve_layout_with_text_mode};
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use std::fmt::Write as _;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SvgError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] plotato_style::StyleError),
    #[error("core error: {0}")]
    Core(plotato_core::CoreError),
    #[error("image encoding error: {0}")]
    Encoding(String),
}

impl From<plotato_core::CoreError> for SvgError {
    fn from(err: plotato_core::CoreError) -> Self {
        match err {
            plotato_core::CoreError::Style(se) => Self::Style(se),
            other => Self::Core(other),
        }
    }
}

/// Pluggable SVG [`RenderBackend`] implementation.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgBackend;

impl RenderBackend for SvgBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Svg
    }

    fn name(&self) -> &'static str {
        "svg"
    }

    fn render(&self, spec: &FigureSpec, _options: &RenderOptions) -> Result<RenderOutput, String> {
        let svg = render_svg(spec).map_err(|e| e.to_string())?;
        Ok(RenderOutput::Svg(svg))
    }
}

fn write_axes_clip_defs(out: &mut String, al: &AxesLayout, clip_id: &str) {
    let pb = al.plot_box;
    let _ = writeln!(
        out,
        "<clipPath id=\"{clip_id}\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath>",
        pb.x, pb.y, pb.width, pb.height
    );
    for (p_idx, panel) in al.panels.iter().enumerate() {
        let panel_clip = format!("{clip_id}-p{p_idx}");
        write_axes_clip_defs(out, &panel.axes, &panel_clip);
    }
    for (i_idx, inset) in al.insets.iter().enumerate() {
        let inset_clip = format!("{clip_id}-i{i_idx}");
        write_axes_clip_defs(out, &inset.axes, &inset_clip);
    }
}

#[inline]
fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

pub fn render_svg(spec: &FigureSpec) -> Result<String, SvgError> {
    let eff_mode = native_fallback_text_mode(spec.text_mode);
    let layout = solve_layout_with_text_mode(spec, eff_mode)?;
    render_svg_with_layout_and_mode(spec, &layout, eff_mode)
}

pub fn render_svg_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, SvgError> {
    render_svg_with_layout_and_mode(spec, layout, native_fallback_text_mode(spec.text_mode))
}

/// Render SVG for adaptive (host-themed) HTML embeds.
///
/// Identical to [`render_svg_with_layout`] except that **outer chrome** drawn in the
/// theme's default ink (spines, outward ticks, tick labels, axis labels, outer titles/abc,
/// spanning labels, suptitle, outer colorbars, and outer legends) carries
/// `class="plt-chrome-text"` / `class="plt-chrome-stroke"` / `class="plt-chrome-face"`
/// attributes so host CSS can restyle it (e.g. `currentColor` on dark pages). Inner
/// plot content, inset axes, and any explicit user color are never tagged. Presentation
/// attributes are unchanged, so the SVG still renders identically without CSS.
pub fn render_svg_with_layout_adaptive_chrome(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, SvgError> {
    let _guard = AdaptiveChromeGuard::set(Some(AdaptiveChromeCtx::from_spec(spec)));
    render_svg_with_layout_and_mode(spec, layout, native_fallback_text_mode(spec.text_mode))
}

/// `true` when `r` lies (within a small tolerance) inside some top-level axes plot box.
fn rect_inside_any_axes(layout: &LayoutResult, r: Rect) -> bool {
    const TOL: f64 = 0.5;
    layout.axes.iter().any(|al| {
        let pb = al.plot_box;
        r.x >= pb.x - TOL
            && r.y >= pb.y - TOL
            && r.x + r.width <= pb.right() + TOL
            && r.y + r.height <= pb.bottom() + TOL
    })
}

/// Render SVG vector geometry for `plotato-export-typst`'s underlay, preserving
/// `spec.text_mode` (including `TextMode::Typst`) while omitting annotation bbox
/// `<rect>` elements so Typst draws annotation boxes natively around its own measured math/text.
pub fn render_svg_for_typst_underlay(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, SvgError> {
    let _skip_bbox_guard = util::SkipAnnotationBboxGuard::set(true);
    render_svg_with_layout_and_mode(spec, layout, spec.text_mode)
}

fn layout_or_spec_contains_cjk(spec: &FigureSpec, layout: &LayoutResult) -> bool {
    if spec
        .suptitle
        .as_deref()
        .is_some_and(plotato_style::contains_cjk)
    {
        return true;
    }
    if spec
        .annotations
        .iter()
        .any(|a| plotato_style::contains_cjk(&a.text))
    {
        return true;
    }
    if layout
        .suptitle
        .as_ref()
        .is_some_and(|t| plotato_style::contains_cjk(&t.text))
        || layout
            .span_labels
            .iter()
            .any(|t| plotato_style::contains_cjk(&t.text))
    {
        return true;
    }
    for leg in &layout.legends {
        if leg
            .title
            .as_ref()
            .is_some_and(|t| plotato_style::contains_cjk(&t.text))
            || leg
                .items
                .iter()
                .any(|it| plotato_style::contains_cjk(&it.entry.label))
        {
            return true;
        }
    }
    for cb in &layout.colorbars {
        if cb
            .label
            .as_ref()
            .is_some_and(|t| plotato_style::contains_cjk(&t.text))
            || cb
                .ticks
                .major
                .iter()
                .any(|t| plotato_style::contains_cjk(&t.label))
        {
            return true;
        }
    }
    for ax in &spec.axes {
        if ax
            .config
            .title
            .as_deref()
            .is_some_and(plotato_style::contains_cjk)
            || ax
                .config
                .xlabel
                .as_deref()
                .is_some_and(plotato_style::contains_cjk)
            || ax
                .config
                .ylabel
                .as_deref()
                .is_some_and(plotato_style::contains_cjk)
            || ax
                .config
                .zlabel
                .as_deref()
                .is_some_and(plotato_style::contains_cjk)
            || ax
                .annotations
                .iter()
                .any(|a| plotato_style::contains_cjk(&a.text))
        {
            return true;
        }
    }
    for al in &layout.axes {
        if al
            .x_ticks
            .major
            .iter()
            .any(|t| plotato_style::contains_cjk(&t.label))
            || al
                .y_ticks
                .major
                .iter()
                .any(|t| plotato_style::contains_cjk(&t.label))
        {
            return true;
        }
    }
    false
}

fn estimate_axes_svg_capacity(ax: &AxesSpec) -> usize {
    let mut cap = 2048usize;
    if matches!(
        ax.projection,
        AxesProjection::Geo { .. } | AxesProjection::Globe3D { .. } | AxesProjection::ThreeD(_)
    ) {
        cap = cap.saturating_add(131_072);
    }
    for s in &ax.series {
        if let Some(sv) = s.as_scatter_view() {
            cap = cap.saturating_add(sv.x.len().min(sv.y.len()).saturating_mul(76));
        } else if let Some((x, y, _, _)) = s.as_line_xy_color() {
            cap = cap.saturating_add(x.len().min(y.len()).saturating_mul(22));
        } else if s.is_filled_raster_or_contour() {
            cap = cap.saturating_add(262_144);
        } else {
            cap = cap.saturating_add(4096);
        }
    }
    for panel in &ax.panels {
        cap = cap.saturating_add(estimate_axes_svg_capacity(&panel.axes));
    }
    for inset in &ax.insets {
        cap = cap.saturating_add(estimate_axes_svg_capacity(&inset.axes));
    }
    cap
}

fn estimate_svg_body_capacity(spec: &FigureSpec) -> usize {
    let mut cap = 8192usize;
    for ax in &spec.axes {
        cap = cap.saturating_add(estimate_axes_svg_capacity(ax));
    }
    cap.min(32 * 1024 * 1024)
}

fn render_svg_with_layout_and_mode(
    spec: &FigureSpec,
    layout: &LayoutResult,
    text_mode: TextMode,
) -> Result<String, SvgError> {
    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;
    let theme = &layout.theme;
    let mut hatches = HatchRegistry::new();
    let mut body = String::with_capacity(estimate_svg_body_capacity(spec));

    let mut font_stack = if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    };
    if layout_or_spec_contains_cjk(spec, layout) {
        font_stack.push_str(
            ", Noto Sans CJK SC, Noto Sans CJK JP, IBM Plex Sans JP, IBM Plex Sans TC, NanumSquare, PingFang SC, Hiragino Sans, Microsoft YaHei",
        );
    }
    let _svg_font_guard = util::ActiveSvgFontGuard::set(&font_stack);
    let _svg_text_mode_guard = util::ActiveSvgTextModeGuard::set(text_mode);
    let _svg_canvas_guard = util::ActiveSvgCanvasSizeGuard::set((w, h));
    body.push_str("<g font-family=\"");
    write_escaped_xml(&mut body, &font_stack);
    body.push_str("\">\n");

    // Figure background
    let fig_bg = theme.figure_facecolor;
    if fig_bg.a > 0.0 {
        body.push_str("<rect x=\"0.00\" y=\"0.00\" width=\"");
        push_fixed2(&mut body, w);
        body.push_str("\" height=\"");
        push_fixed2(&mut body, h);
        body.push_str("\" fill=\"");
        push_svg_rgb(&mut body, fig_bg);
        body.push('"');
        push_opacity_attr(&mut body, "fill-opacity", fig_bg.a);
        body.push_str("/>\n");
    }

    // Axes (grid hosts, panels, and non-figure insets)
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            render_axes(&mut body, spec, ax, al, theme, &mut hatches)?;
        }
    }

    // Figure-relative overlays (`bounds_in_figure == true`) rendered AFTER all grid hosts
    // in global monotonic creation order (`inset.axes.id`) so deleting/reparenting a host
    // never reverses stacking order between overlays.
    render_all_figure_insets(&mut body, spec, layout, theme, &mut hatches)?;

    // Colorbars & Legends
    let chrome_ctx = adaptive_chrome_ctx();
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        let outer = !rect_inside_any_axes(layout, cb.frame_rect.unwrap_or(cb.bar_rect));
        let outward = cb.tick_dir.unwrap_or(plotato_style::TickDirection::Out)
            == plotato_style::TickDirection::Out;
        // Outline, tick marks, tick labels and title are gated independently by their own
        // ink role, so e.g. an rc edge color keeps the outline fixed while text still adapts.
        // A framed (inset-style) colorbar sits on its own painted frame and never adapts.
        let roles = match chrome_ctx {
            Some(ctx) if outer && cb.frame_rect.is_none() => guides::ColorbarChrome {
                edge: chrome::edge_ink_adaptive(&ctx, theme),
                ticks: outward && chrome::tick_ink_adaptive(theme),
                tick_labels: chrome::tick_ink_adaptive(theme),
                label: chrome::label_ink_adaptive(&ctx, theme),
            },
            _ => guides::ColorbarChrome::default(),
        };
        render_colorbar(
            &mut body,
            idx,
            cb,
            spec,
            theme,
            (layout.figure_width_pt, layout.figure_height_pt),
            roles,
        );
    }
    for leg in &layout.legends {
        let outer = chrome_ctx.is_some() && !rect_inside_any_axes(layout, leg.box_rect);
        render_legend(&mut body, leg, theme, &mut hatches, outer);
    }

    // Spanning labels & Suptitle
    let span_ok = chrome_ctx.is_some_and(|ctx| chrome::label_ink_adaptive(&ctx, theme));
    for span_lbl in &layout.span_labels {
        emit_chrome(&mut body, ChromeKind::Text, span_ok, |body| {
            push_positioned_text(body, span_lbl);
        });
    }
    if let Some(suptitle) = &layout.suptitle {
        let ok = chrome_ctx.is_some_and(|ctx| chrome::suptitle_ink_adaptive(&ctx, theme));
        emit_chrome(&mut body, ChromeKind::Text, ok, |body| {
            push_positioned_text(body, suptitle);
        });
    }
    for ann in &spec.annotations {
        axes::render_single_annotation(&mut body, ann, ann.x * w, (1.0 - ann.y) * h, theme);
    }

    body.push_str("</g>\n</svg>\n");

    let mut out = String::with_capacity(body.len() + hatches.defs().len() + 1024);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.2}pt\" height=\"{h:.2}pt\" viewBox=\"0 0 {w:.2} {h:.2}\">"
    );

    // <defs>: per-axes (and nested panel/inset) clipPaths, colorbar gradients, and hatch patterns
    out.push_str("<defs>\n");
    for al in &layout.axes {
        let clip_id = format!("clip-ax-{}", al.axes_id);
        write_axes_clip_defs(&mut out, al, &clip_id);
    }
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        write_colorbar_gradient_def(&mut out, idx, cb, spec)?;
    }
    out.push_str(hatches.defs());
    out.push_str("</defs>\n");
    out.push_str(&body);

    Ok(out)
}

#[cfg(test)]
mod tests;
