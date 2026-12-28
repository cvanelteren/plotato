//! Publication PDF exporter for Plotato powered by `krilla`.

mod draw;
mod fast_pack;
mod font;

use krilla::page::PageSettings;
use krilla::{Document, SerializeSettings};
use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput, TextMode};
use plotato_layout::{LayoutError, LayoutResult, solve_layout_with_text_mode};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PdfError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] plotato_style::StyleError),
    #[error("pdf generation error: {0}")]
    Generation(String),
}

/// Pluggable PDF rendering backend powered by `krilla`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PdfBackend;

impl RenderBackend for PdfBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Pdf
    }

    fn name(&self) -> &'static str {
        "pdf"
    }

    fn render(&self, spec: &FigureSpec, _options: &RenderOptions) -> Result<RenderOutput, String> {
        render_pdf(spec)
            .map(RenderOutput::Pdf)
            .map_err(|e| e.to_string())
    }
}

pub fn render_pdf(spec: &FigureSpec) -> Result<Vec<u8>, PdfError> {
    render_pdf_with_compression(spec, true)
}

#[inline]
fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

/// Render `spec` to PDF bytes, optionally disabling Flate content-stream compression
/// (`compress = false`) for faster export at the cost of larger output size.
pub fn render_pdf_with_compression(spec: &FigureSpec, compress: bool) -> Result<Vec<u8>, PdfError> {
    let eff_mode = native_fallback_text_mode(spec.text_mode);
    let layout = solve_layout_with_text_mode(spec, eff_mode)?;
    render_pdf_with_layout_and_compression(spec, &layout, compress)
}

pub fn render_pdf_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<Vec<u8>, PdfError> {
    render_pdf_with_layout_and_compression(spec, layout, true)
}

/// Render `spec` with a pre-solved `layout` to PDF bytes, controlling Flate content-stream
/// compression via `compress`.
pub fn render_pdf_with_layout_and_compression(
    spec: &FigureSpec,
    layout: &LayoutResult,
    compress: bool,
) -> Result<Vec<u8>, PdfError> {
    let width = layout.figure_width_pt as f32;
    let height = layout.figure_height_pt as f32;
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err(PdfError::Generation(format!(
            "invalid page dimensions: {}x{} pt",
            layout.figure_width_pt, layout.figure_height_pt
        )));
    }

    let page_settings = PageSettings::from_wh(width, height).ok_or_else(|| {
        PdfError::Generation(format!(
            "krilla rejected page dimensions: {width}x{height} pt"
        ))
    })?;

    let _pdf_text_mode_guard =
        font::ActivePdfTextModeGuard::set(native_fallback_text_mode(spec.text_mode));
    let fonts = if layout.theme.font_families.is_empty()
        || (layout.theme.font_families.len() == 5
            && layout.theme.font_families[0] == "TeX Gyre Heros"
            && layout.theme.font_families[1] == "DejaVu Sans"
            && layout.theme.font_families[2] == "Helvetica"
            && layout.theme.font_families[3] == "Arial"
            && layout.theme.font_families[4] == "sans-serif")
    {
        font::load_default_fonts()?
    } else {
        let family_spec = layout.theme.font_families.join(", ");
        font::load_fonts_for_family(&family_spec)?
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let deferred_scope = fast_pack::DeferredImageScope::enter();
        let serialize_settings = SerializeSettings {
            compress_content_streams: false,
            xmp_metadata: false,
            enable_tagging: false,
            ..SerializeSettings::default()
        };
        let mut document = Document::new_with(serialize_settings);
        {
            let mut page = document.start_page_with(page_settings);
            let mut surface = page.surface();
            draw::render_page(&mut surface, spec, layout, fonts)?;
            surface.finish();
            page.finish();
        }
        let deferred_images = deferred_scope.take();
        let raw_pdf = document
            .finish()
            .map_err(|e| PdfError::Generation(format!("krilla finish failed: {e:?}")))?;
        fast_pack::fast_pack_pdf(raw_pdf, compress, deferred_images)
    }

    #[cfg(target_arch = "wasm32")]
    {
        let serialize_settings = SerializeSettings {
            compress_content_streams: compress,
            xmp_metadata: false,
            enable_tagging: false,
            ..SerializeSettings::default()
        };
        let mut document = Document::new_with(serialize_settings);
        {
            let mut page = document.start_page_with(page_settings);
            let mut surface = page.surface();
            draw::render_page(&mut surface, spec, layout, fonts)?;
            surface.finish();
            page.finish();
        }

        document
            .finish()
            .map_err(|e| PdfError::Generation(format!("krilla finish failed: {e:?}")))
    }
}

#[cfg(test)]
mod tests;
