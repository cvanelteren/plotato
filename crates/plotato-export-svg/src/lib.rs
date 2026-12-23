//! Publication vector SVG exporter for Plotato.

mod axes;
mod geo;
mod guides;
mod hatch;
mod markers;
mod polar;
mod scene3d;
mod series2d;
mod util;

pub use crate::axes::taylor_diagram_rect;
use crate::axes::{render_all_figure_insets, render_axes};
use crate::guides::{render_colorbar, render_legend, write_colorbar_gradient_def};
use crate::hatch::HatchRegistry;
use crate::util::{push_opacity_attr, push_positioned_text, write_escaped_xml};
use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput, TextMode};
use plotato_layout::{AxesLayout, LayoutError, LayoutResult, solve_layout_with_text_mode};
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

fn render_svg_with_layout_and_mode(
    spec: &FigureSpec,
    layout: &LayoutResult,
    text_mode: TextMode,
) -> Result<String, SvgError> {
    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;
    let theme = &layout.theme;
    let mut hatches = HatchRegistry::new();
    let mut body = String::with_capacity(8192);

    let font_stack = if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    };
    let _svg_font_guard = util::ActiveSvgFontGuard::set(&font_stack);
    let _svg_text_mode_guard = util::ActiveSvgTextModeGuard::set(text_mode);
    body.push_str("<g font-family=\"");
    write_escaped_xml(&mut body, &font_stack);
    body.push_str("\">\n");

    // Figure background
    let fig_bg = theme.figure_facecolor;
    if fig_bg.a > 0.0 {
        let _ = write!(
            body,
            "<rect x=\"0.00\" y=\"0.00\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"{}\"",
            fig_bg.to_svg_rgb()
        );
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
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        render_colorbar(
            &mut body,
            idx,
            cb,
            spec,
            theme,
            layout.figure_width_pt,
            layout.figure_height_pt,
        );
    }
    for leg in &layout.legends {
        render_legend(&mut body, leg, theme, &mut hatches);
    }

    // Spanning labels & Suptitle
    for span_lbl in &layout.span_labels {
        push_positioned_text(&mut body, span_lbl);
    }
    if let Some(suptitle) = &layout.suptitle {
        push_positioned_text(&mut body, suptitle);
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
