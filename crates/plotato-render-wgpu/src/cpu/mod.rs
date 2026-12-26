//! Pure-Rust CPU rasterizer backend powered by `plotato-export-svg` + `resvg` (`usvg` + `tiny-skia`).
//!
//! Renders any Plotato figure directly to RGBA8 / PNG with zero GPU initialization overhead
//! (no Vulkan/Metal/DX12 adapter discovery or shader compilation) and full visual parity
//! with Plotato's vector SVG backend across 2D, 3D, Geo, WCS, Polar, Ternary, Taylor,
//! Cards, Patches, Hatches, Gradients, and Text.

use std::sync::Arc;

use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput};
use plotato_layout::{LayoutResult, solve_layout_with_text_mode};
use plotato_style::pt_to_px;
use resvg::{tiny_skia, usvg};

use crate::{RgbaImage, WgpuError, encode_png};

mod fonts;

pub(crate) use fonts::FAST_FONT_GROUPS;
use fonts::{
    FAST_MATH_FONT_DB, build_fast_math_font_db, is_all_default_sans, select_font_db,
    select_full_font_db,
};

#[inline]
pub(crate) fn unpremultiply_rgba_in_place(pixels: &mut [u8]) {
    for px in pixels.chunks_exact_mut(4) {
        let a = px[3];
        if a == 255 {
            continue;
        }
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else {
            let a32 = a as u32;
            let half = a32 >> 1;
            px[0] = (((px[0] as u32) * 255 + half) / a32).min(255) as u8;
            px[1] = (((px[1] as u32) * 255 + half) / a32).min(255) as u8;
            px[2] = (((px[2] as u32) * 255 + half) / a32).min(255) as u8;
        }
    }
}

/// Render `spec` at `dpi` into a straight RGBA8 image using the pure-Rust CPU rasterizer
/// (`plotato-export-svg` + `resvg` / `tiny-skia`).
///
/// This path never initializes a GPU adapter or `wgpu` device.
pub fn render_rgba_cpu(spec: &FigureSpec, dpi: f64) -> Result<RgbaImage, WgpuError> {
    let layout =
        solve_layout_with_text_mode(spec, crate::native_fallback_text_mode(spec.text_mode))?;
    render_rgba_cpu_with_layout(spec, &layout, dpi)
}

/// Render `spec` with a pre-solved `layout` at `dpi` into a straight RGBA8 image on CPU.
///
/// Eligible 2D Cartesian figures take the direct `tiny-skia` + `fontdue` fast path
/// ([`crate::cpu_direct::render_rgba_cpu_direct`]); all other figures fall back seamlessly
/// to the full `plotato-export-svg` + `resvg` pipeline ([`render_rgba_cpu_svg_fallback`]).
pub fn render_rgba_cpu_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    if crate::cpu_direct::can_render_direct_cpu(spec, layout) {
        return crate::cpu_direct::render_rgba_cpu_direct(spec, layout, dpi);
    }
    render_rgba_cpu_svg_fallback(spec, layout, dpi)
}

/// Render `spec` with a pre-solved `layout` at `dpi` via the full `plotato-export-svg` +
/// `resvg` (`usvg` + `tiny-skia`) pipeline.
#[doc(hidden)]
pub fn render_rgba_cpu_svg_fallback(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(WgpuError::CpuRaster(format!(
            "dpi must be positive and finite, got {dpi}"
        )));
    }

    let width_f = pt_to_px(layout.figure_width_pt, dpi).round();
    let height_f = pt_to_px(layout.figure_height_pt, dpi).round();
    if !width_f.is_finite() || !height_f.is_finite() || width_f < 1.0 || height_f < 1.0 {
        return Err(WgpuError::CpuRaster(format!(
            "invalid figure dimensions: {}x{} pt at {dpi} DPI",
            layout.figure_width_pt, layout.figure_height_pt
        )));
    }
    let width = width_f as u32;
    let height = height_f as u32;

    let svg = plotato_export_svg::render_svg_with_layout(spec, layout)?;
    let needs_cjk = plotato_style::contains_cjk(&svg);
    let needs_math_or_mono = svg.contains("DejaVu Math TeX Gyre")
        || svg.contains("DejaVu Sans Mono")
        || svg.contains("TeX Gyre Termes Math")
        || svg.contains("Noto Sans Math")
        || svg
            .chars()
            .any(|c| matches!(c, '\u{2190}'..='\u{2BFF}' | '\u{1D400}'..='\u{1D7FF}'));
    let cached_fonts = if needs_cjk {
        select_full_font_db()
    } else if needs_math_or_mono
        && plotato_style::font_registry_generation() == 0
        && is_all_default_sans(&layout.theme.font_families)
    {
        Arc::clone(FAST_MATH_FONT_DB.get_or_init(build_fast_math_font_db))
    } else {
        select_font_db(&layout.theme.font_families)
    };

    let opts = usvg::Options {
        dpi: dpi as f32,
        font_family: cached_fonts.default_family.clone(),
        fontdb: Arc::clone(&cached_fonts.db),
        ..usvg::Options::default()
    };

    let tree = usvg::Tree::from_str(&svg, &opts)
        .map_err(|e| WgpuError::CpuRaster(format!("SVG parse failed: {e}")))?;

    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or_else(|| {
        WgpuError::CpuRaster(format!("failed to allocate {width}x{height} RGBA pixmap"))
    })?;

    let tree_size = tree.size();
    let sx = width as f32 / tree_size.width().max(1e-3);
    let sy = height as f32 / tree_size.height().max(1e-3);

    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );

    let mut pixels = pixmap.take();
    if layout.theme.figure_facecolor.a < 0.999 {
        unpremultiply_rgba_in_place(&mut pixels);
    }

    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// Render `spec` at `dpi` and encode as RGBA8 PNG bytes using the pure-Rust CPU rasterizer.
pub fn render_png_cpu(spec: &FigureSpec, dpi: f64) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_cpu(spec, dpi)?;
    encode_png(&img)
}

/// Render `spec` with a pre-solved `layout` at `dpi` and encode as RGBA8 PNG bytes on CPU.
pub fn render_png_cpu_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_cpu_with_layout(spec, layout, dpi)?;
    encode_png(&img)
}

/// Pure-Rust CPU [`RenderBackend`] powered by `plotato-export-svg` and `resvg` (`tiny-skia`).
///
/// Produces RGBA8 PNG bytes without initializing a GPU context.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuRasterBackend;

impl RenderBackend for CpuRasterBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String> {
        let dpi = if options.dpi.is_finite() && options.dpi > 0.0 {
            options.dpi
        } else {
            spec.dpi
        };
        let layout =
            solve_layout_with_text_mode(spec, crate::native_fallback_text_mode(spec.text_mode))
                .map_err(|e| e.to_string())?;
        let img = if crate::cpu_direct::can_render_direct_cpu(spec, &layout) {
            crate::cpu_direct::render_rgba_cpu_direct_with_decimation(
                spec,
                &layout,
                dpi,
                options.decimate_lines,
            )
            .map_err(|e| e.to_string())?
        } else {
            render_rgba_cpu_svg_fallback(spec, &layout, dpi).map_err(|e| e.to_string())?
        };
        encode_png(&img)
            .map(RenderOutput::Png)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
pub(crate) static TEST_FONT_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests;
