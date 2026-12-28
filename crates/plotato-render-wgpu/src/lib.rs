//! Native GPU 2D & 3D renderer for Plotato powered by `wgpu` with hardware Z-buffer.

#[cfg(feature = "wgpu")]
pub mod compute;
#[cfg(feature = "wgpu")]
mod context;
mod cpu;
mod cpu_direct;
#[cfg(feature = "wgpu")]
mod interactive;
#[cfg(feature = "wgpu")]
mod scene;
#[cfg(feature = "wgpu")]
pub(crate) mod scene3d_gpu;
#[cfg(feature = "wgpu")]
mod tessellate;
#[cfg(feature = "wgpu")]
mod tessellate_v2;
#[cfg(feature = "wgpu")]
mod tessellate_v3;
mod text;

#[cfg(feature = "wgpu")]
use plotato_core::{BackendKind, RenderBackend, RenderOutput};
use plotato_core::{FigureSpec, RenderOptions, TextMode};
use plotato_layout::LayoutError;
#[cfg(feature = "wgpu")]
use plotato_layout::{LayoutResult, solve_layout_with_text_mode};
use thiserror::Error;

#[cfg(feature = "wgpu")]
pub use context::{GpuContext, MarkerInstance, Vertex2D, Vertex3D};
pub use cpu::{
    CpuRasterBackend, render_png_cpu, render_png_cpu_with_layout, render_rgba_cpu,
    render_rgba_cpu_svg_fallback, render_rgba_cpu_with_layout,
};
pub use cpu_direct::{can_render_direct_cpu, render_rgba_cpu_direct};
#[cfg(feature = "wgpu")]
pub use interactive::RetainedGpuScene;
#[cfg(feature = "wgpu")]
pub use scene::{
    Batch2DKind, DrawBatch2D, DrawBatch3D, DrawBatchGlobe, DrawBatchImage, DrawBatchMarkers,
    SceneCache, SceneItem,
};
#[cfg(feature = "wgpu")]
pub use tessellate_v3::taylor_circle_geometry;
pub use text::TextLabel;

#[derive(Debug, Error)]
pub enum WgpuError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] plotato_style::StyleError),
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    #[error("GPU device error: {0}")]
    Device(String),
    #[error("image encoding error: {0}")]
    Encoding(String),
    #[error("svg export error: {0}")]
    Svg(#[from] plotato_export_svg::SvgError),
    #[error("cpu rasterization error: {0}")]
    CpuRaster(String),
}

#[derive(Debug, Clone)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Native non-Typst rasterizers render `TextMode::Typst` strings verbatim without Typst
/// compilation, so treat `Typst` as `Plain` consistently for layout, boxes, arrows, and glyphs.
#[inline]
pub(crate) fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

/// Render `spec` at `dpi` into an RGBA8 image using the cached `wgpu` GPU pipeline.
#[cfg(feature = "wgpu")]
pub fn render_rgba(spec: &FigureSpec, dpi: f64) -> Result<RgbaImage, WgpuError> {
    let layout = solve_layout_with_text_mode(spec, native_fallback_text_mode(spec.text_mode))?;
    render_rgba_with_layout(spec, &layout, dpi)
}

/// Render `spec` with a pre-solved `layout` at `dpi` into an RGBA8 image.
#[cfg(feature = "wgpu")]
pub fn render_rgba_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    let options = RenderOptions::quality(dpi);
    let cache = SceneCache::build_with_options(spec, layout, &options)?;
    cache.render_rgba_with_msaa(dpi, options.msaa)
}

/// Render `spec` at `dpi` and encode as RGBA8 PNG bytes.
#[cfg(feature = "wgpu")]
pub fn render_png(spec: &FigureSpec, dpi: f64) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba(spec, dpi)?;
    encode_png(&img)
}

/// Render `spec` with explicit `RenderOptions` (Fast vs Quality MSAA, decimation, instancing).
#[cfg(feature = "wgpu")]
pub fn render_rgba_with_options(
    spec: &FigureSpec,
    options: &RenderOptions,
) -> Result<RgbaImage, WgpuError> {
    let layout = solve_layout_with_text_mode(spec, native_fallback_text_mode(spec.text_mode))?;
    render_rgba_with_layout_and_options(spec, &layout, options)
}

/// Render `spec` with a pre-solved `layout` and explicit `RenderOptions` (avoids redundant layout).
#[cfg(feature = "wgpu")]
pub fn render_rgba_with_layout_and_options(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &RenderOptions,
) -> Result<RgbaImage, WgpuError> {
    let cache = SceneCache::build_with_options(spec, layout, options)?;
    cache.render_rgba_with_msaa(options.dpi, options.msaa)
}

/// Render `spec` directly to BGRA8 pixels (zero-swap fast path for `gpui::RenderImage`).
#[cfg(feature = "wgpu")]
pub fn render_bgra_with_layout_and_options(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &RenderOptions,
) -> Result<RgbaImage, WgpuError> {
    let cache = SceneCache::build_with_options(spec, layout, options)?;
    cache.render_bgra_with_msaa(options.dpi, options.msaa)
}

/// Render `spec` with explicit `RenderOptions` and encode as RGBA8 PNG bytes.
#[cfg(feature = "wgpu")]
pub fn render_png_with_options(
    spec: &FigureSpec,
    options: &RenderOptions,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_with_options(spec, options)?;
    encode_png(&img)
}

/// Returns `true` when `err` indicates that no usable hardware/fallback GPU adapter or device
/// is available, so automatic raster rendering should fall back to the pure-Rust CPU rasterizer.
#[inline]
pub fn is_gpu_unavailable_error(err: &WgpuError) -> bool {
    match err {
        WgpuError::NoAdapter => true,
        WgpuError::Device(msg) => {
            msg.starts_with("request_device failed:") || msg.contains("no suitable GPU adapter")
        }
        _ => false,
    }
}

#[cfg(feature = "wgpu")]
pub(crate) fn render_rgba_auto_with_gpu_fn<F>(
    spec: &FigureSpec,
    options: &RenderOptions,
    try_gpu: F,
) -> Result<RgbaImage, WgpuError>
where
    F: FnOnce(&FigureSpec, &LayoutResult, &RenderOptions) -> Result<RgbaImage, WgpuError>,
{
    let layout = solve_layout_with_text_mode(spec, native_fallback_text_mode(spec.text_mode))?;
    match try_gpu(spec, &layout, options) {
        Ok(img) => Ok(img),
        Err(ref e) if is_gpu_unavailable_error(e) => {
            render_rgba_cpu_with_layout(spec, &layout, options.dpi)
        }
        Err(e) => Err(e),
    }
}

/// Render `spec` with `options` using `wgpu`, transparently falling back to the pure-Rust CPU
/// rasterizer when no suitable GPU adapter/device is available (or when compiled without `wgpu`).
pub fn render_rgba_auto_with_options(
    spec: &FigureSpec,
    options: &RenderOptions,
) -> Result<RgbaImage, WgpuError> {
    #[cfg(feature = "wgpu")]
    {
        render_rgba_auto_with_gpu_fn(spec, options, |spec, layout, opts| {
            GpuContext::shared()?;
            render_rgba_with_layout_and_options(spec, layout, opts)
        })
    }
    #[cfg(not(feature = "wgpu"))]
    {
        render_rgba_cpu(spec, options.dpi)
    }
}

/// Render `spec` with `options` to RGBA8 PNG bytes using `wgpu`, transparently falling back
/// to the pure-Rust CPU rasterizer when no suitable GPU adapter/device is available
/// (or when compiled without `wgpu`).
pub fn render_png_auto_with_options(
    spec: &FigureSpec,
    options: &RenderOptions,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_auto_with_options(spec, options)?;
    encode_png(&img)
}

#[cfg(feature = "wgpu")]
fn normalize_render_options(spec: &FigureSpec, options: &RenderOptions) -> RenderOptions {
    let dpi = if options.dpi.is_finite() && options.dpi > 0.0 {
        options.dpi
    } else {
        spec.dpi
    };
    RenderOptions { dpi, ..*options }
}

/// Fast swappable GPU [`RenderBackend`] (1x analytical SDF anti-aliasing, instanced markers, line decimation).
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone, Copy, Default)]
pub struct WgpuFastBackend;

#[cfg(feature = "wgpu")]
impl RenderBackend for WgpuFastBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::WgpuFast
    }

    fn name(&self) -> &'static str {
        "wgpu-fast"
    }

    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String> {
        let effective = normalize_render_options(spec, options);
        render_png_with_options(spec, &effective)
            .map(RenderOutput::Png)
            .map_err(|e| e.to_string())
    }
}

/// High-quality swappable GPU [`RenderBackend`] (4x MSAA, instanced SDF markers, line decimation).
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone, Copy, Default)]
pub struct WgpuQualityBackend;

#[cfg(feature = "wgpu")]
impl RenderBackend for WgpuQualityBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::WgpuQuality
    }

    fn name(&self) -> &'static str {
        "wgpu-quality"
    }

    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String> {
        let effective = normalize_render_options(spec, options);
        render_png_with_options(spec, &effective)
            .map(RenderOutput::Png)
            .map_err(|e| e.to_string())
    }
}

/// Render `spec` with a pre-solved `layout` at `dpi` and encode as RGBA8 PNG bytes.
#[cfg(feature = "wgpu")]
pub fn render_png_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_with_layout(spec, layout, dpi)?;
    encode_png(&img)
}

/// Encode an `RgbaImage` as RGBA8 PNG bytes using fast DEFLATE compression.
pub fn encode_png(image: &RgbaImage) -> Result<Vec<u8>, WgpuError> {
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| WgpuError::Encoding("image dimensions overflow".to_string()))?;
    if image.pixels.len() != expected {
        return Err(WgpuError::Encoding(format!(
            "pixel buffer length {} != expected {} ({}x{}x4)",
            image.pixels.len(),
            expected,
            image.width,
            image.height
        )));
    }
    let mut out = Vec::with_capacity((expected / 8).max(4096));
    {
        let mut encoder = png::Encoder::new(&mut out, image.width, image.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::Up);
        let mut writer = encoder
            .write_header()
            .map_err(|e| WgpuError::Encoding(e.to_string()))?;
        writer
            .write_image_data(&image.pixels)
            .map_err(|e| WgpuError::Encoding(e.to_string()))?;
    }
    Ok(out)
}

#[cfg(all(test, feature = "wgpu"))]
mod tests;
