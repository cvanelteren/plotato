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
mod polar_patches;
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

pub(super) struct ScratchMaskGuard {
    mask: Option<Mask>,
}

impl ScratchMaskGuard {
    pub(super) fn acquire(width: u32, height: u32) -> Option<Self> {
        let size = IntSize::from_wh(width, height)?;
        let len = (width as usize).checked_mul(height as usize)?;
        let mut buf = SCRATCH_CLIP_MASK.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        if buf.len() >= len {
            buf.truncate(len);
        } else {
            buf.resize(len, 0);
        }
        let mask = Mask::from_vec(buf, size)?;
        Some(Self { mask: Some(mask) })
    }

    #[inline]
    pub(super) fn as_mut(&mut self) -> Option<&mut Mask> {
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
                    || !ax.patches.iter().all(is_patch_supported)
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
                    || ax.annotations.iter().any(|a| !a.in_axes_fraction)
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
    render_rgba_cpu_direct_inner(spec, layout, dpi, decimate_lines, true)
}

fn render_rgba_cpu_direct_inner(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
    decimate_lines: bool,
    allow_parallel_axes: bool,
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

    // 1. Axes: parallelize disjoint 2D Cartesian subplots on native targets; otherwise
    //    render sequentially with a single reusable clip mask kept all-zero across calls.
    #[cfg(not(target_arch = "wasm32"))]
    let rendered_parallel = if allow_parallel_axes {
        axes::parallel::try_render_axes_parallel(
            &mut pixmap,
            &mut labels,
            spec,
            &layout.axes,
            fig_bg,
            &ctx,
        )?
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let rendered_parallel = {
        let _ = allow_parallel_axes;
        false
    };

    if !rendered_parallel {
        let mut clip_mask_guard = ScratchMaskGuard::acquire(width, height).ok_or_else(|| {
            WgpuError::CpuRaster(format!("failed to allocate {width}x{height} clip mask"))
        })?;
        let Some(clip_mask) = clip_mask_guard.as_mut() else {
            return Err(WgpuError::CpuRaster(format!(
                "failed to acquire {width}x{height} clip mask"
            )));
        };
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
                        let r = render_axes_geo_direct(
                            &mut pixmap,
                            clip_mask,
                            &mut labels,
                            &input,
                            &ctx,
                        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{
        BoxGroupData, ColorbarExtend, GuideTarget, Interpolation, LegendLocation, PatchSpec, Side,
        ViolinGroupData, ViolinSide,
    };
    use plotato_layout::solve_layout;
    use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};

    fn build_pub_2x2() -> FigureSpec {
        let mut fig = FigureSpec::subplots(2, 2)
            .with_size_in(8.0, 6.0)
            .with_suptitle("Publication 2x2 Multi-Subplot Benchmark");
        let xs: Vec<f64> = (0..500).map(|i| i as f64 * 0.02).collect();
        let ys1: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        let ys2: Vec<f64> = xs.iter().map(|&x| x.cos()).collect();
        let ys3: Vec<f64> = xs.iter().map(|&x| 0.5 * (2.0 * x + 0.4).sin()).collect();
        fig.add_line(0, xs.clone(), ys1.clone(), Some("sin(x)"))
            .unwrap();
        fig.add_line(0, xs.clone(), ys2.clone(), Some("cos(x)"))
            .unwrap();
        fig.add_line(0, xs.clone(), ys3, Some("0.5 sin(2x)"))
            .unwrap();
        fig.axes_mut(0)
            .unwrap()
            .set_title("Harmonic Waves")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Amplitude ($A$)");
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

        let sx: Vec<f64> = (0..250).map(|i| i as f64 * 0.04).collect();
        let sy: Vec<f64> = sx
            .iter()
            .map(|&x| x.sin() + 0.2 * (7.0 * x).cos())
            .collect();
        fig.add_scatter(1, sx, sy, Some("Observations")).unwrap();
        fig.add_line(1, xs.clone(), ys1, Some("Model")).unwrap();
        fig.axes_mut(1)
            .unwrap()
            .set_title("Scatter & Model")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Signal ($y$)");
        fig.add_legend(GuideTarget::Axes(1), LegendLocation::UpperRight, None, None);

        let bx: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let by: Vec<f64> = bx
            .iter()
            .map(|&x| 1.5 + 2.0 * (x * 0.6).sin().abs())
            .collect();
        fig.axes_mut(2)
            .unwrap()
            .add_bar(bx, by, 0.7, Some("Counts"), &Theme::ultraplot())
            .set_title("Category Counts")
            .set_xlabel("Bin ($k$)")
            .set_ylabel("Count ($N$)");

        let n = 40usize;
        let mut data = Vec::with_capacity(n * n);
        for r in 0..n {
            for c in 0..n {
                let x = -3.0 + 6.0 * (c as f64) / ((n - 1) as f64);
                let y = -3.0 + 6.0 * (r as f64) / ((n - 1) as f64);
                data.push((x * x + y * y).sqrt().cos() * (-0.15 * (x * x + y * y)).exp());
            }
        }
        fig.axes_mut(3)
            .unwrap()
            .add_series(SeriesSpec::Image {
                data,
                nrows: n,
                ncols: n,
                extent: Some([-3.0, 3.0, -3.0, 3.0]),
                colormap: "Viridis".into(),
                vmin: Some(-1.0),
                vmax: Some(1.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            })
            .set_title("2D Field")
            .set_xlabel("X ($x$)")
            .set_ylabel("Y ($y$)");
        fig.add_colorbar(
            GuideTarget::Axes(3),
            Side::Right,
            "Viridis",
            -1.0,
            1.0,
            Some("Intensity ($I$)"),
        );
        fig
    }

    fn build_marksink_tier12() -> FigureSpec {
        let mut fig = FigureSpec::subplots(2, 2)
            .with_size_in(8.0, 6.0)
            .with_suptitle("MarkSink Tier 1+2 Multi-Panel");
        let c1 = Color::from_hex("#2b5b84").unwrap();
        let c2 = Color::from_hex("#c85a32").unwrap();
        let c3 = Color::from_hex("#2a7b76").unwrap();

        // 0: ErrorBar + FillBetween + HLine
        let x: Vec<f64> = (0..24).map(|i| i as f64 * 0.5).collect();
        let y: Vec<f64> = x.iter().map(|&v| 3.0 + (v * 0.7).sin() * 1.4).collect();
        let y_lo: Vec<f64> = y.iter().map(|&v| v - 0.5).collect();
        let y_hi: Vec<f64> = y.iter().map(|&v| v + 0.5).collect();
        let yerr: Vec<f64> = (0..24).map(|i| 0.25 + 0.1 * ((i % 4) as f64)).collect();
        fig.axes_mut(0)
            .unwrap()
            .add_series(SeriesSpec::FillBetween {
                x: x.clone(),
                y1: y_lo,
                y2: y_hi,
                color: c3,
                alpha: 0.25,
                edgecolor: Some(c3),
                edgewidth: 0.8,
                hatch: HatchPattern::None,
                label: Some("Band".into()),
                zorder: 1,
            });
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::ErrorBar {
            x,
            y,
            xerr: None,
            yerr: Some(yerr),
            xerr_low: None,
            yerr_low: None,
            color: c1,
            ecolor: Some(c2),
            linewidth: 1.4,
            elinewidth: Some(1.0),
            capsize: 2.5,
            capthick: Some(1.0),
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Obs".into()),
            zorder: 2,
        });
        fig.axes_mut(0).unwrap().add_patch(PatchSpec::HLine {
            y: 3.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: c2,
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        fig.axes_mut(0)
            .unwrap()
            .set_title("ErrorBar & Band")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Value ($y$)");

        // 1: BoxPlot
        let groups: Vec<BoxGroupData> = (0..5)
            .map(|g| BoxGroupData {
                label: Some(format!("G{g}")),
                values: (0..40)
                    .map(|i| 2.0 + g as f64 + ((i * 7 + g * 3) % 19) as f64 * 0.25)
                    .collect(),
            })
            .collect();
        fig.axes_mut(1).unwrap().add_series(SeriesSpec::BoxPlot {
            groups,
            positions: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            width: 0.65,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: c1,
            edgecolor: c2,
            alpha: 0.85,
            label: None,
            hatch: HatchPattern::None,
            zorder: 2,
        });
        fig.axes_mut(1)
            .unwrap()
            .set_title("BoxPlot")
            .set_xlabel("Group")
            .set_ylabel("Score");

        // 2: ViolinPlot
        let vgroups: Vec<ViolinGroupData> = (0..4)
            .map(|g| ViolinGroupData {
                label: Some(format!("V{g}")),
                values: (0..48)
                    .map(|i| {
                        1.5 + g as f64 * 1.2
                            + (i as f64 * 0.31).sin() * 1.4
                            + (i as f64 * 0.13).cos()
                    })
                    .collect(),
            })
            .collect();
        fig.axes_mut(2).unwrap().add_series(SeriesSpec::ViolinPlot {
            groups: vgroups,
            positions: vec![1.0, 2.0, 3.0, 4.0],
            width: 0.75,
            horizontal: false,
            side: ViolinSide::Both,
            show_box: true,
            show_median: true,
            color: c3,
            edgecolor: c1,
            alpha: 0.75,
            label: None,
            zorder: 2,
        });
        fig.axes_mut(2)
            .unwrap()
            .set_title("ViolinPlot")
            .set_xlabel("Cohort")
            .set_ylabel("Density");

        // 3: Contourf + Contour
        let gn = 25usize;
        let gx: Vec<f64> = (0..gn)
            .map(|i| -2.5 + 5.0 * i as f64 / (gn - 1) as f64)
            .collect();
        let mut gz = Vec::with_capacity(gn * gn);
        for &y in &gx {
            for &x in &gx {
                gz.push((-(x * x + y * y) * 0.35).exp() * (x * 1.4).cos());
            }
        }
        fig.axes_mut(3).unwrap().add_series(SeriesSpec::Contour {
            x: gx.clone(),
            y: gx.clone(),
            z: gz.clone(),
            nrows: gn,
            ncols: gn,
            levels: vec![-0.6, -0.3, 0.0, 0.3, 0.6],
            filled: true,
            colormap: "Viridis".into(),
            vmin: Some(-0.8),
            vmax: Some(0.8),
            extend: ColorbarExtend::Neither,
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        fig.axes_mut(3)
            .unwrap()
            .set_title("Contour Field")
            .set_xlabel("X ($x$)")
            .set_ylabel("Y ($y$)");
        fig
    }

    fn build_grid_nxn(n: usize) -> FigureSpec {
        let mut fig = FigureSpec::subplots(n, n)
            .with_size_in(3.0 * n as f64, 2.4 * n as f64)
            .with_suptitle(format!("Multi-Subplot {n}x{n} Grid"));
        let xs: Vec<f64> = (0..400).map(|i| i as f64 * 0.025).collect();
        for idx in 0..(n * n) {
            let phase = idx as f64 * 0.35;
            let y1: Vec<f64> = xs.iter().map(|&x| (x + phase).sin()).collect();
            let y2: Vec<f64> = xs.iter().map(|&x| 0.7 * (1.5 * x - phase).cos()).collect();
            fig.add_line(idx, xs.clone(), y1, Some("sin")).unwrap();
            fig.add_line(idx, xs.clone(), y2, Some("cos")).unwrap();
            fig.axes_mut(idx)
                .unwrap()
                .set_title(format!("Panel {}", idx + 1))
                .set_xlabel("Time ($t$)")
                .set_ylabel("Signal ($y$)");
            fig.add_legend(
                GuideTarget::Axes(idx),
                LegendLocation::UpperRight,
                None,
                None,
            );
        }
        fig
    }

    fn pixel_diff_stats(a: &RgbaImage, b: &RgbaImage) -> (usize, u8) {
        assert_eq!(a.width, b.width);
        assert_eq!(a.height, b.height);
        assert_eq!(a.pixels.len(), b.pixels.len());
        let mut diff_pixels = 0usize;
        let mut max_delta = 0u8;
        for (pa, pb) in a
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.pixels.as_chunks::<4>().0.iter())
        {
            if pa != pb {
                diff_pixels += 1;
                for c in 0..4 {
                    max_delta = max_delta.max(pa[c].abs_diff(pb[c]));
                }
            }
        }
        (diff_pixels, max_delta)
    }

    #[test]
    fn parallel_multi_subplot_matches_sequential_bit_for_bit() {
        let dpi = 150.0;
        let mut cases: Vec<(&str, FigureSpec)> = vec![
            ("pub_2x2", build_pub_2x2()),
            ("marksink_tier12", build_marksink_tier12()),
            ("grid_3x3", build_grid_nxn(3)),
            ("grid_4x4", build_grid_nxn(4)),
        ];

        // Transparent background 2x2
        let mut trans_2x2 = build_pub_2x2();
        trans_2x2.theme.figure_facecolor = Color::rgba(0.0, 0.0, 0.0, 0.0);
        cases.push(("pub_2x2_transparent", trans_2x2));

        // Dark theme + Plain text mode 2x2
        let mut dark_plain = build_pub_2x2();
        dark_plain.theme = Theme::dark();
        dark_plain.text_mode = plotato_core::TextMode::Plain;
        cases.push(("pub_2x2_dark_plain", dark_plain));

        // Twin-X 1x2 multi-subplot
        let mut twin_1x2 = FigureSpec::subplots(1, 2).with_size_in(8.0, 3.4);
        let xs: Vec<f64> = (0..60).map(|i| i as f64 * 0.1).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        let yt: Vec<f64> = xs.iter().map(|&x| 20.0 + 10.0 * x.cos()).collect();
        let theme = twin_1x2.theme.clone();
        for idx in 0..2 {
            twin_1x2
                .add_line(idx, xs.clone(), ys.clone(), Some("A"))
                .unwrap();
            let mut tx = AxesSpec::new(
                100 + idx,
                plotato_core::GridCell {
                    row: 0,
                    col: idx,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            tx.twin_kind = Some(plotato_core::TwinKind::TwinX);
            tx.set_ylabel("Temp");
            tx.add_line(xs.clone(), yt.clone(), Some("T"), &theme);
            twin_1x2.axes_mut(idx).unwrap().twin_x = Some(Box::new(tx));
        }
        cases.push(("twin_1x2", twin_1x2));

        for (name, spec) in cases {
            let layout = solve_layout(&spec).unwrap();
            assert!(
                can_render_direct_cpu(&spec, &layout),
                "{name} should use cpu_direct"
            );
            let par = render_rgba_cpu_direct_inner(&spec, &layout, dpi, true, true).unwrap();
            let seq = render_rgba_cpu_direct_inner(&spec, &layout, dpi, true, false).unwrap();
            let diff = pixel_diff_stats(&par, &seq);
            assert_eq!(
                diff,
                (0, 0),
                "{name}: parallel vs sequential pixel diff was {diff:?}"
            );
        }
    }

    #[test]
    fn overlapping_axes_falls_back_sequentially_with_zero_pixel_diff() {
        let spec = build_pub_2x2();
        let mut layout = solve_layout(&spec).unwrap();
        // Force axes[1] plot_box to overlap axes[0] plot_box to exercise overlap guard.
        layout.axes[1].plot_box = layout.axes[0].plot_box;
        let par = render_rgba_cpu_direct_inner(&spec, &layout, 120.0, true, true).unwrap();
        let seq = render_rgba_cpu_direct_inner(&spec, &layout, 120.0, true, false).unwrap();
        assert_eq!(pixel_diff_stats(&par, &seq), (0, 0));
    }
}
