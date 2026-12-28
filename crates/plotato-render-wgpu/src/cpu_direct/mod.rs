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
mod contour_par;
mod display_list;
mod geo;
mod guides;
mod hatch;
mod patches;
mod polar;
mod primitives;
mod scene3d;
mod scene3d_layers;
mod series_1d;
mod series_2d;
mod sink;

use std::cell::RefCell;

use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, LegendSwatchKind, PatchSpec, ScaleKind, SeriesSpec,
};
use plotato_layout::{LayoutResult, PositionedText, Rect};
use plotato_style::{Theme, pt_to_px};
use resvg::tiny_skia::{IntSize, Mask, Pixmap};

use crate::text::TextLabel;
use crate::{RgbaImage, WgpuError};

#[cfg(feature = "wgpu")]
pub(crate) use series_2d::downsample_rgba_coverage;

use axes::render_axes_direct;
use geo::{
    GeoAxesInput, GeoDirectOptions, is_geo_patch_supported, is_geo_series_supported,
    render_axes_geo_direct,
};
use guides::{render_colorbar_direct, render_legend_direct};
use patches::render_single_annotation_direct;
use polar::{is_polar_series_supported, render_axes_polar_direct};
use primitives::{flush_labels_to_pixmap, push_positioned_label, to_skia_color};
use scene3d::{is_3d_series_supported, render_axes_3d_direct};

pub(super) const COLORBAR_STOPS: usize = 32;
pub(super) const DENSE_BEVEL_THRESHOLD: usize = 2_000;
const MAX_SCRATCH_MASK_BYTES: usize = 16 * 1024 * 1024;

thread_local! {
    static SCRATCH_CLIP_MASK: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct ScratchMaskGuard {
    mask: Option<Mask>,
}

impl ScratchMaskGuard {
    fn acquire(width: u32, height: u32) -> Option<Self> {
        let size = IntSize::from_wh(width, height)?;
        let len = (width as usize).checked_mul(height as usize)?;
        let mut buf = SCRATCH_CLIP_MASK.with(|cell| cell.borrow_mut().split_off(0));
        if buf.len() >= len {
            buf.truncate(len);
        } else {
            buf.resize(len, 0);
        }
        let mask = Mask::from_vec(buf, size)?;
        Some(Self { mask: Some(mask) })
    }

    #[inline]
    fn as_mut(&mut self) -> Option<&mut Mask> {
        self.mask.as_mut()
    }
}

impl Drop for ScratchMaskGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if let Some(mask) = self.mask.take() {
            let buf = mask.take();
            if buf.capacity() <= MAX_SCRATCH_MASK_BYTES {
                SCRATCH_CLIP_MASK.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    if buf.capacity() >= slot.capacity() {
                        *slot = buf;
                    }
                });
            }
        }
    }
}

fn allocate_filled_pixmap(width: u32, height: u32, fig_bg: plotato_style::Color) -> Option<Pixmap> {
    let size = IntSize::from_wh(width, height)?;
    let len = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if fig_bg.a <= 0.0 {
        return Pixmap::new(width, height);
    }
    let pm = to_skia_color(fig_bg, 1.0).to_color_u8().premultiply();
    let px = [pm.red(), pm.green(), pm.blue(), pm.alpha()];
    let buf = if px[0] == px[1] && px[1] == px[2] && px[2] == px[3] {
        vec![px[0]; len]
    } else {
        let mut v = vec![0u8; len];
        for chunk in v.as_chunks_mut::<4>().0 {
            *chunk = px;
        }
        v
    };
    Pixmap::from_vec(buf, size)
}

#[derive(Clone, Copy)]
pub(super) struct RenderCtx<'a> {
    pub(super) theme: &'a Theme,
    pub(super) sx: f64,
    pub(super) sy: f64,
    pub(super) scale: f32,
    pub(super) dpi: f64,
    pub(super) font_stack: &'a str,
    pub(super) decimate_lines: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ClipCtx<'a> {
    pub(super) box_px: (f32, f32, f32, f32),
    pub(super) mask: &'a Mask,
}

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
    matches!(
        patch,
        PatchSpec::HLine { .. }
            | PatchSpec::VLine { .. }
            | PatchSpec::Arrow { .. }
            | PatchSpec::HSpan { .. }
            | PatchSpec::VSpan { .. }
            | PatchSpec::Rect { .. }
            | PatchSpec::Circle { .. }
            | PatchSpec::Polygon { .. }
    )
}

fn is_series_supported(spec: &FigureSpec, theme: &Theme, series: &SeriesSpec) -> bool {
    match series {
        SeriesSpec::Line { .. }
        | SeriesSpec::Bar { .. }
        | SeriesSpec::FillBetween { .. }
        | SeriesSpec::Histogram { .. }
        | SeriesSpec::BoxPlot { .. }
        | SeriesSpec::ViolinPlot { .. }
        | SeriesSpec::ErrorBar { .. }
        | SeriesSpec::DisplayList { .. } => true,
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
        SeriesSpec::Image { colormap, .. } | SeriesSpec::Contour { colormap, .. } => {
            spec.resolve_colormap(colormap).is_ok()
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            nrows,
            ncols,
            colormap,
            ..
        } => {
            x_edges.len() == ncols + 1
                && y_edges.len() == nrows + 1
                && spec.resolve_colormap(colormap).is_ok()
        }
        SeriesSpec::GeoRaster {
            rgba: Some(_),
            source_crs: None,
            affine: None,
            ..
        } => true,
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
        LegendSwatchKind::Tuple(subs) => subs.iter().all(|s| is_legend_swatch_supported(&s.kind)),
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

        match &ax.projection {
            AxesProjection::Cartesian2D => {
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
                if !ax.patches.iter().all(is_patch_supported) {
                    return false;
                }
                if !is_supported_scale(&ax.config.xscale) || !is_supported_scale(&ax.config.yscale)
                {
                    return false;
                }
                if !ax
                    .series
                    .iter()
                    .all(|s| is_series_supported(spec, &layout.theme, s))
                {
                    return false;
                }
            }
            AxesProjection::Polar => {
                if ax.twin_x.is_some()
                    || ax.twin_y.is_some()
                    || !ax.extra_twins.is_empty()
                    || !ax.patches.is_empty()
                    || !ax.annotations.is_empty()
                {
                    return false;
                }
                if !ax
                    .series
                    .iter()
                    .all(|s| is_polar_series_supported(spec, &layout.theme, s))
                {
                    return false;
                }
            }
            AxesProjection::Geo { .. } => {
                if ax.twin_x.is_some()
                    || ax.twin_y.is_some()
                    || !ax.extra_twins.is_empty()
                    || !ax.annotations.is_empty()
                    || !ax.patches.iter().all(is_geo_patch_supported)
                {
                    return false;
                }
                if !ax
                    .series
                    .iter()
                    .all(|s| is_geo_series_supported(spec, &layout.theme, s))
                {
                    return false;
                }
            }
            AxesProjection::ThreeD(_) => {
                if ax.twin_x.is_some()
                    || ax.twin_y.is_some()
                    || !ax.extra_twins.is_empty()
                    || !ax.patches.is_empty()
                    || !ax.annotations.is_empty()
                {
                    return false;
                }
                if !ax
                    .series
                    .iter()
                    .all(|s| is_3d_series_supported(spec, &layout.theme, s))
                {
                    return false;
                }
            }
            _ => return false,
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

    let theme = &layout.theme;
    let fig_bg = theme.figure_facecolor;
    let mut pixmap = allocate_filled_pixmap(width, height, fig_bg).ok_or_else(|| {
        WgpuError::CpuRaster(format!("failed to allocate {width}x{height} RGBA pixmap"))
    })?;

    let sx = (width as f64) / layout.figure_width_pt.max(1e-3);
    let sy = (height as f64) / layout.figure_height_pt.max(1e-3);
    let scale = (0.5 * (sx + sy)) as f32;

    let font_stack = if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    };

    let mut clip_mask_guard = ScratchMaskGuard::acquire(width, height).ok_or_else(|| {
        WgpuError::CpuRaster(format!("failed to allocate {width}x{height} clip mask"))
    })?;
    let Some(clip_mask) = clip_mask_guard.as_mut() else {
        return Err(WgpuError::CpuRaster(format!(
            "failed to acquire {width}x{height} clip mask"
        )));
    };
    let mut labels: Vec<TextLabel> = Vec::with_capacity(64);
    let ctx = RenderCtx {
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack: &font_stack,
        decimate_lines,
    };

    // 1. Axes (clip_mask is maintained all-zero across axes calls and on guard drop)
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            let res = match &ax.projection {
                AxesProjection::Cartesian2D => {
                    render_axes_direct(&mut pixmap, clip_mask, &mut labels, spec, ax, al, &ctx)
                }
                AxesProjection::Polar => {
                    let r = render_axes_polar_direct(
                        &mut pixmap,
                        clip_mask,
                        &mut labels,
                        spec,
                        ax,
                        al,
                        &ctx,
                    );
                    clip_mask.data_mut().fill(0);
                    r
                }
                AxesProjection::Geo {
                    projection,
                    show_coastlines,
                    show_graticules,
                    show_borders,
                    show_rivers,
                    ocean_color,
                    land_color,
                    center_lon,
                    lonlim,
                    latlim,
                    boundinglat,
                    lon_step,
                    lat_step,
                    show_lakes,
                    round_boundary,
                    show_minor_graticules,
                    coast_color,
                    border_color,
                    river_color,
                    lake_color,
                    show_innerborders,
                    innerborders_color,
                    lon_lines,
                    lat_lines,
                    ..
                } => {
                    let opts = GeoDirectOptions {
                        projection: *projection,
                        show_coastlines: *show_coastlines,
                        show_graticules: *show_graticules,
                        show_borders: *show_borders,
                        show_rivers: *show_rivers,
                        ocean_color: *ocean_color,
                        land_color: *land_color,
                        center_lon: *center_lon,
                        lonlim: *lonlim,
                        latlim: *latlim,
                        boundinglat: *boundinglat,
                        lon_step: *lon_step,
                        lat_step: *lat_step,
                        lon_lines: lon_lines.as_deref(),
                        lat_lines: lat_lines.as_deref(),
                        show_lakes: *show_lakes,
                        round_boundary: *round_boundary,
                        show_minor_graticules: *show_minor_graticules,
                        coast_color: *coast_color,
                        border_color: *border_color,
                        river_color: *river_color,
                        lake_color: *lake_color,
                        show_innerborders: *show_innerborders,
                        innerborders_color: *innerborders_color,
                    };
                    let input = GeoAxesInput {
                        spec,
                        ax,
                        al,
                        opts: &opts,
                    };
                    let r =
                        render_axes_geo_direct(&mut pixmap, clip_mask, &mut labels, &input, &ctx);
                    clip_mask.data_mut().fill(0);
                    r
                }
                AxesProjection::ThreeD(cam) => {
                    render_axes_3d_direct(&mut pixmap, &mut labels, spec, ax, al, cam, &ctx)
                }
                _ => Ok(()),
            };
            if let Err(err) = res {
                clip_mask.data_mut().fill(0);
                return Err(err);
            }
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
            (layout.figure_width_pt, layout.figure_height_pt),
            &ctx,
        )?;
    }
    for leg in &layout.legends {
        if leg.frameon {
            flush_labels_to_pixmap(&mut pixmap, &mut labels, dpi, &font_stack)?;
        }
        render_legend_direct(&mut pixmap, &mut labels, leg, &ctx);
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
            (
                ann.x * layout.figure_width_pt,
                (1.0 - ann.y) * layout.figure_height_pt,
            ),
            &ctx,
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
