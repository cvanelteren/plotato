//! Direct `tiny-skia` + `fontdue` CPU rasterizer fast path.
//!
//! Bypasses SVG string formatting, XML parsing, and `usvg` tree construction for eligible
//! 2D Cartesian figures, feeding unrounded `f32` pixel coordinates straight into `tiny-skia`
//! with:
//! - Auto-vectorizable branchless SoA coordinate projection loops (for linear scales)
//! - A single reusable rectangular `tiny_skia::Mask` per figure for axes plot-box clipping
//! - A pre-rendered `tiny_skia::Pixmap` marker stamp cache for uniform scatter/marker series
//! - Direct premultiplied RGBA `Pixmap` blitting for `Image` heatmaps (zero PNG/base64 round-trip)
//! - Cached `fontdue` text compositing via `crate::text::composite_labels_with_family`
//!
//! Any figure containing unsupported projections, panels, insets, secondary axes, external
//! images, hatches, or specialized series variants returns `false` from
//! [`can_render_direct_cpu`] and falls back seamlessly to the `plotato-export-svg` + `resvg`
//! pipeline in [`crate::cpu`].

mod axes;
mod guides;
mod patches;
mod primitives;
mod series_1d;
mod series_2d;

use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, LegendSwatchKind, PatchSpec, ScaleKind, SeriesSpec,
};
use plotato_layout::{LayoutResult, PositionedText, Rect};
use plotato_style::{HatchPattern, Theme, pt_to_px};
use resvg::tiny_skia::{Mask, Pixmap};

use crate::text::TextLabel;
use crate::{RgbaImage, WgpuError};

#[cfg(feature = "wgpu")]
pub(crate) use series_2d::downsample_rgba_coverage;

use axes::render_axes_direct;
use guides::{render_colorbar_direct, render_legend_direct};
use patches::render_single_annotation_direct;
use primitives::{flush_labels_to_pixmap, push_positioned_label, to_skia_color};

pub(super) const COLORBAR_STOPS: usize = 32;
pub(super) const DENSE_BEVEL_THRESHOLD: usize = 2_000;

#[inline]
fn is_supported_scale(scale: &ScaleKind) -> bool {
    matches!(
        scale,
        ScaleKind::Linear | ScaleKind::Log { .. } | ScaleKind::Symlog { .. }
    )
}

#[inline]
pub(super) fn is_inside_rect(pt: &PositionedText, pb: Rect) -> bool {
    pt.x >= pb.x && pt.x <= pb.right() && pt.y >= pb.y && pt.y <= pb.bottom()
}

#[inline]
fn is_patch_supported(patch: &PatchSpec) -> bool {
    match patch {
        PatchSpec::HLine { .. } | PatchSpec::VLine { .. } | PatchSpec::Arrow { .. } => true,
        PatchSpec::HSpan { hatch, .. }
        | PatchSpec::VSpan { hatch, .. }
        | PatchSpec::Rect { hatch, .. }
        | PatchSpec::Circle { hatch, .. }
        | PatchSpec::Polygon { hatch, .. } => *hatch == HatchPattern::None,
    }
}

fn is_series_supported(spec: &FigureSpec, theme: &Theme, series: &SeriesSpec) -> bool {
    match series {
        SeriesSpec::Line { .. } => true,
        SeriesSpec::Scatter {
            c_values, colormap, ..
        } => {
            if c_values.is_some() {
                let cmap_name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                spec.resolve_colormap(cmap_name).is_ok()
            } else {
                true
            }
        }
        SeriesSpec::Bar { hatch, .. }
        | SeriesSpec::FillBetween { hatch, .. }
        | SeriesSpec::Histogram { hatch, .. } => *hatch == HatchPattern::None,
        SeriesSpec::Image { colormap, .. } | SeriesSpec::QuadMesh { colormap, .. } => {
            spec.resolve_colormap(colormap).is_ok()
        }
        SeriesSpec::GeoRaster {
            rgba: Some(_),
            source_crs: None,
            affine: None,
            ..
        } => true,
        SeriesSpec::ErrorBar { .. } => true,
        _ => false,
    }
}

fn can_render_twin_axes_direct(spec: &FigureSpec, theme: &Theme, twin: &AxesSpec) -> bool {
    if !matches!(twin.projection, AxesProjection::Cartesian2D) {
        return false;
    }
    if !twin.panels.is_empty()
        || !twin.insets.is_empty()
        || twin.twin_x.is_some()
        || twin.twin_y.is_some()
        || !twin.extra_twins.is_empty()
        || !twin.config.secondary_axes.is_empty()
        || twin.external_image.is_some()
        || twin.config.hatch != HatchPattern::None
    {
        return false;
    }
    if !is_supported_scale(&twin.config.xscale) || !is_supported_scale(&twin.config.yscale) {
        return false;
    }
    if !twin.patches.iter().all(is_patch_supported) {
        return false;
    }
    twin.series
        .iter()
        .all(|s| is_series_supported(spec, theme, s))
}

fn is_legend_swatch_supported(kind: &LegendSwatchKind) -> bool {
    match kind {
        LegendSwatchKind::Line { .. }
        | LegendSwatchKind::Marker { .. }
        | LegendSwatchKind::Patch => true,
        LegendSwatchKind::Tuple(subs) => subs.iter().all(|s| {
            s.hatch.is_none_or(|h| h == HatchPattern::None) && is_legend_swatch_supported(&s.kind)
        }),
    }
}

/// Strict, conservative eligibility gate for the direct `tiny-skia` CPU rasterizer.
///
/// Returns `true` ONLY when every element in `spec` and `layout` is faithfully rendered
/// by [`render_rgba_cpu_direct`]. Returns `false` for any unsupported feature so the
/// caller falls back seamlessly to the full `SVG -> resvg` pipeline.
pub fn can_render_direct_cpu(spec: &FigureSpec, layout: &LayoutResult) -> bool {
    for al in &layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            return false;
        };

        // Cartesian 2D only (rejects 3D, Polar, Geo, Globe3D, WCS, Taylor, etc.)
        if !matches!(ax.projection, AxesProjection::Cartesian2D) {
            return false;
        }

        // Reject unsupported nested/auxiliary axes structures or external image overlays
        if !ax.panels.is_empty()
            || !al.panels.is_empty()
            || !ax.insets.is_empty()
            || !al.insets.is_empty()
            || !ax.config.secondary_axes.is_empty()
            || !al.secondary_axes.is_empty()
            || ax.external_image.is_some()
        {
            return false;
        }

        // Validate twin_x, twin_y, and extra_twins layout alignment & eligibility
        if ax.twin_x.is_some() != al.twin_x.is_some()
            || ax.twin_y.is_some() != al.twin_y.is_some()
            || ax.extra_twins.len() != al.extra_twins.len()
        {
            return false;
        }
        if let Some(tx) = ax.twin_x.as_deref()
            && !can_render_twin_axes_direct(spec, &layout.theme, tx)
        {
            return false;
        }
        if let Some(ty) = ax.twin_y.as_deref()
            && !can_render_twin_axes_direct(spec, &layout.theme, ty)
        {
            return false;
        }
        for twin in &ax.extra_twins {
            if !can_render_twin_axes_direct(spec, &layout.theme, twin) {
                return false;
            }
        }

        // Reject axes-level or patch-level hatches
        if ax.config.hatch != HatchPattern::None || !ax.patches.iter().all(is_patch_supported) {
            return false;
        }

        // Supported Cartesian scales only
        if !is_supported_scale(&ax.config.xscale) || !is_supported_scale(&ax.config.yscale) {
            return false;
        }

        // Strict series allowlist
        if !ax
            .series
            .iter()
            .all(|s| is_series_supported(spec, &layout.theme, s))
        {
            return false;
        }
    }

    // Colorbars
    for cb in &layout.colorbars {
        if spec.resolve_colormap(&cb.colormap).is_err() {
            return false;
        }
    }

    // Legends
    for leg in &layout.legends {
        for item in &leg.items {
            let eff_hatch = item
                .hatch
                .or(item.entry.hatch)
                .unwrap_or(HatchPattern::None);
            if eff_hatch != HatchPattern::None {
                return false;
            }
            if !is_legend_swatch_supported(&item.entry.kind) {
                return false;
            }
        }
    }

    true
}

/// Render an eligible 2D Cartesian `FigureSpec` + pre-solved `LayoutResult` directly onto a
/// single `tiny_skia::Pixmap`, compositing text via the cached `fontdue` text rasterizer.
pub fn render_rgba_cpu_direct(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    render_rgba_cpu_direct_with_decimation(spec, layout, dpi, true)
}

/// Render an eligible 2D Cartesian figure directly via `tiny-skia`, controlling whether
/// dense polylines apply screen-space decimation/thinning (`decimate_lines`).
pub(crate) fn render_rgba_cpu_direct_with_decimation(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
    decimate_lines: bool,
) -> Result<RgbaImage, WgpuError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(WgpuError::CpuRaster(format!(
            "dpi must be positive and finite, got {dpi}"
        )));
    }
    let _text_mode_guard =
        crate::text::ActiveWgpuTextModeGuard::set(crate::native_fallback_text_mode(spec.text_mode));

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

    let mut pixmap = Pixmap::new(width, height).ok_or_else(|| {
        WgpuError::CpuRaster(format!("failed to allocate {width}x{height} RGBA pixmap"))
    })?;

    let theme = &layout.theme;
    let fig_bg = theme.figure_facecolor;
    if fig_bg.a > 0.0 {
        pixmap.fill(to_skia_color(fig_bg, 1.0));
    }

    let sx = (width as f64) / layout.figure_width_pt.max(1e-3);
    let sy = (height as f64) / layout.figure_height_pt.max(1e-3);
    let scale = (0.5 * (sx + sy)) as f32;

    let font_stack = if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    };

    let mut clip_mask = Mask::new(width, height).ok_or_else(|| {
        WgpuError::CpuRaster(format!("failed to allocate {width}x{height} clip mask"))
    })?;
    let mut labels: Vec<TextLabel> = Vec::with_capacity(64);

    // 1. Axes
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            render_axes_direct(
                &mut pixmap,
                &mut clip_mask,
                &mut labels,
                spec,
                ax,
                al,
                theme,
                sx,
                sy,
                scale,
                dpi,
                &font_stack,
                decimate_lines,
            )?;
        }
    }

    // 2. Colorbars & Legends (flush earlier text before framed overlays so painter's order holds)
    for cb in &layout.colorbars {
        if cb.frame_rect.is_some() {
            flush_labels_to_pixmap(&mut pixmap, &mut labels, dpi, &font_stack)?;
        }
        render_colorbar_direct(
            &mut pixmap,
            &mut labels,
            cb,
            spec,
            theme,
            layout.figure_width_pt,
            layout.figure_height_pt,
            sx,
            sy,
            scale,
        )?;
    }
    for leg in &layout.legends {
        if leg.frameon {
            flush_labels_to_pixmap(&mut pixmap, &mut labels, dpi, &font_stack)?;
        }
        render_legend_direct(&mut pixmap, &mut labels, leg, theme, sx, sy, scale);
    }

    // 3. Spanning labels, Suptitle, and Figure-level annotations
    for sl in &layout.span_labels {
        push_positioned_label(&mut labels, sl);
    }
    if let Some(st) = &layout.suptitle {
        push_positioned_label(&mut labels, st);
    }
    for ann in &spec.annotations {
        render_single_annotation_direct(
            &mut pixmap,
            &mut labels,
            ann,
            ann.x * layout.figure_width_pt,
            (1.0 - ann.y) * layout.figure_height_pt,
            theme,
            sx,
            sy,
            scale,
            dpi,
            &font_stack,
        )?;
    }

    // Flush remaining labels onto the premultiplied Pixmap, then convert to straight RGBA8
    flush_labels_to_pixmap(&mut pixmap, &mut labels, dpi, &font_stack)?;
    let mut pixels = pixmap.take();
    if fig_bg.a < 0.999 {
        crate::cpu::unpremultiply_rgba_in_place(&mut pixels);
    }

    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}
