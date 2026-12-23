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

use plotato_core::{
    AnnotationSpec, AxesProjection, AxesSpec, ColorNorm, ColorbarExtend, FigureSpec, Interpolation,
    LegendEntry, LegendSwatchKind, PatchSpec, ScaleKind, SeriesSpec, Side, StepMode, TickLoc,
    TwinKind, compute_histogram, scale_normalize,
};
use plotato_layout::{
    AxesLayout, ColorbarLayout, LayoutResult, LegendLayout, PositionedText, Rect, TwinAxisLayout,
    resolve_spine_coord, resolve_x_tick_label_sides, resolve_x_tick_sides,
    resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    Color, Colormap, DEFAULT_LINESPACING, FontWeight, HatchPattern, LineStyle, MarkerShape,
    TextAlign, TextVAlign, Theme, TickDirection, clip_arrow_tail_to_text_bbox_styled_for_mode,
    estimate_text_size, measure_text_size_for_mode_styled, pt_to_px,
    valign_center_y_with_linespacing,
};
use resvg::tiny_skia::{
    BlendMode, Color as SkiaColor, ColorU8, FillRule, FilterQuality, GradientStop, LineCap,
    LineJoin, LinearGradient, Mask, Paint, Path, PathBuilder, Pixmap, PixmapPaint, Point,
    Rect as SkiaRect, Shader, SpreadMode, Stroke, StrokeDash, Transform,
};

use crate::text::TextLabel;
use crate::{RgbaImage, WgpuError};

const COLORBAR_STOPS: usize = 32;
const DENSE_BEVEL_THRESHOLD: usize = 2_000;

#[inline]
fn is_supported_scale(scale: &ScaleKind) -> bool {
    matches!(
        scale,
        ScaleKind::Linear | ScaleKind::Log { .. } | ScaleKind::Symlog { .. }
    )
}

#[inline]
fn is_inside_rect(pt: &PositionedText, pb: Rect) -> bool {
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

#[inline]
fn to_skia_color(c: Color, alpha_mult: f32) -> SkiaColor {
    let a = (c.a * alpha_mult).clamp(0.0, 1.0);
    SkiaColor::from_rgba(
        c.r.clamp(0.0, 1.0),
        c.g.clamp(0.0, 1.0),
        c.b.clamp(0.0, 1.0),
        a,
    )
    .unwrap_or(SkiaColor::TRANSPARENT)
}

#[inline]
fn solid_paint(c: Color, alpha_mult: f32, anti_alias: bool) -> Paint<'static> {
    Paint {
        shader: Shader::SolidColor(to_skia_color(c, alpha_mult)),
        blend_mode: BlendMode::SourceOver,
        anti_alias,
        force_hq_pipeline: false,
        ..Paint::default()
    }
}

#[inline]
fn make_stroke_custom(
    width_px: f32,
    cap: LineCap,
    join: LineJoin,
    linestyle: LineStyle,
    linewidth_pt: f64,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    scale: f32,
) -> Stroke {
    let custom = dash_pattern.and_then(plotato_style::normalize_dash_pattern);
    let dashes = custom.unwrap_or_else(|| linestyle.dash_array(linewidth_pt));
    let dash = if dashes.is_empty() {
        None
    } else {
        let scaled: Vec<f32> = dashes
            .into_iter()
            .map(|d| (d as f32 * scale).max(0.5))
            .collect();
        let total: f32 = scaled.iter().sum();
        let off = dash_offset
            .filter(|v| v.is_finite())
            .map(|v| {
                let raw = (v as f32) * scale;
                if total > 0.0 {
                    raw.rem_euclid(total)
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        StrokeDash::new(scaled, off)
    };
    Stroke {
        width: width_px,
        line_cap: cap,
        line_join: join,
        dash,
        ..Stroke::default()
    }
}

#[inline]
fn make_stroke(
    width_px: f32,
    cap: LineCap,
    join: LineJoin,
    linestyle: LineStyle,
    linewidth_pt: f64,
    scale: f32,
) -> Stroke {
    make_stroke_custom(
        width_px,
        cap,
        join,
        linestyle,
        linewidth_pt,
        None,
        None,
        scale,
    )
}

#[inline]
fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. } => *zorder,
        _ => 0,
    }
}

/// Fast coordinate mapper from data space directly to pixel coordinates (`f32`/`f64`)
/// and point coordinates (`f64`). Precomputes affine coefficients for linear scales so
/// tight SoA slice loops auto-vectorize cleanly.
struct DirectMapper<'a> {
    plot_box: Rect,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
    color_norm: &'a ColorNorm,
    sx: f64,
    sy: f64,
    // Precomputed linear affine coefficients:
    // px = (x - origin) * mul + offset (avoids f64 catastrophic cancellation on large offsets)
    linear_x: Option<(f64, f64, f64)>,
    linear_y: Option<(f64, f64, f64)>,
}

impl<'a> DirectMapper<'a> {
    fn new(
        plot_box: Rect,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        xscale: &'a ScaleKind,
        yscale: &'a ScaleKind,
        invert_x: bool,
        invert_y: bool,
        color_norm: &'a ColorNorm,
        sx: f64,
        sy: f64,
    ) -> Self {
        let pb_x_px = plot_box.x * sx;
        let pb_w_px = plot_box.width * sx;
        let pb_y_px = plot_box.y * sy;
        let pb_h_px = plot_box.height * sy;

        let linear_x = if matches!(xscale, ScaleKind::Linear) {
            let span = x_bounds.1 - x_bounds.0;
            if span.is_finite() && span.abs() >= 1e-30 {
                let inv = pb_w_px / span;
                if !invert_x {
                    Some((x_bounds.0, inv, pb_x_px))
                } else {
                    Some((x_bounds.0, -inv, pb_x_px + pb_w_px))
                }
            } else {
                Some((0.0, 0.0, pb_x_px + 0.5 * pb_w_px))
            }
        } else {
            None
        };

        let linear_y = if matches!(yscale, ScaleKind::Linear) {
            let span = y_bounds.1 - y_bounds.0;
            if span.is_finite() && span.abs() >= 1e-30 {
                let inv = pb_h_px / span;
                if !invert_y {
                    Some((y_bounds.0, -inv, pb_y_px + pb_h_px))
                } else {
                    Some((y_bounds.0, inv, pb_y_px))
                }
            } else {
                Some((0.0, 0.0, pb_y_px + 0.5 * pb_h_px))
            }
        } else {
            None
        };

        Self {
            plot_box,
            x_bounds,
            y_bounds,
            xscale,
            yscale,
            invert_x,
            invert_y,
            color_norm,
            sx,
            sy,
            linear_x,
            linear_y,
        }
    }

    #[inline]
    fn map_x_pt(&self, x: f64) -> f64 {
        let t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        let tx = if self.invert_x { 1.0 - t } else { t };
        self.plot_box.x + tx * self.plot_box.width
    }

    #[inline]
    fn map_y_pt(&self, y: f64) -> f64 {
        let t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        let ty = if self.invert_y { 1.0 - t } else { t };
        self.plot_box.y + (1.0 - ty) * self.plot_box.height
    }

    #[inline]
    fn map_x_px(&self, x: f64) -> f32 {
        if let Some((origin, mul, offset)) = self.linear_x {
            ((x - origin) * mul + offset) as f32
        } else {
            (self.map_x_pt(x) * self.sx) as f32
        }
    }

    #[inline]
    fn map_y_px(&self, y: f64) -> f32 {
        if let Some((origin, mul, offset)) = self.linear_y {
            ((y - origin) * mul + offset) as f32
        } else {
            (self.map_y_pt(y) * self.sy) as f32
        }
    }

    #[inline]
    fn map_point_pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let px = self.map_x_pt(x);
        let py = self.map_y_pt(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    #[inline]
    fn map_point_px(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        let px = self.map_x_px(x);
        let py = self.map_y_px(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    /// Branchless, auto-vectorizable SoA projection of `x[..n]` and `y[..n]` into pixel `f32`
    /// slices. Non-finite inputs naturally propagate `NaN`/`Inf` into the output slices.
    fn project_soa_px(&self, x: &[f64], y: &[f64], n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut xs_px = vec![0.0_f32; n];
        let mut ys_px = vec![0.0_f32; n];

        if let Some((origin, mul, offset)) = self.linear_x {
            for (dst, &xv) in xs_px.iter_mut().zip(&x[..n]) {
                *dst = ((xv - origin) * mul + offset) as f32;
            }
        } else {
            for (dst, &xv) in xs_px.iter_mut().zip(&x[..n]) {
                *dst = (self.map_x_pt(xv) * self.sx) as f32;
            }
        }

        if let Some((origin, mul, offset)) = self.linear_y {
            for (dst, &yv) in ys_px.iter_mut().zip(&y[..n]) {
                *dst = ((yv - origin) * mul + offset) as f32;
            }
        } else {
            for (dst, &yv) in ys_px.iter_mut().zip(&y[..n]) {
                *dst = (self.map_y_pt(yv) * self.sy) as f32;
            }
        }

        (xs_px, ys_px)
    }

    #[inline]
    fn map_val_with_log_base_fallback_px(&self, v: f64, is_x: bool) -> f32 {
        let mapped = if is_x {
            self.map_x_px(v)
        } else {
            self.map_y_px(v)
        };
        if mapped.is_finite() {
            return mapped;
        }
        if v == 0.0 {
            if is_x {
                if self.invert_x {
                    (self.plot_box.right() * self.sx) as f32
                } else {
                    (self.plot_box.x * self.sx) as f32
                }
            } else if self.invert_y {
                (self.plot_box.y * self.sy) as f32
            } else {
                (self.plot_box.bottom() * self.sy) as f32
            }
        } else {
            f32::NAN
        }
    }
}

fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    let resolved_min = vmin.filter(|v| v.is_finite()).unwrap_or(lo);
    let resolved_max = vmax.filter(|v| v.is_finite()).unwrap_or(hi);
    (resolved_min, resolved_max)
}

#[inline]
fn push_positioned_label(labels: &mut Vec<TextLabel>, pt: &PositionedText) {
    if pt.text.is_empty() {
        return;
    }
    labels.push(TextLabel {
        text: pt.text.clone(),
        x_pt: pt.x,
        y_pt: pt.y,
        font_size_pt: pt.font_size,
        weight: pt.weight,
        color: pt.color,
        align: pt.align,
        rotation_deg: pt.rotation_deg,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
    });
}

#[inline]
fn stroke_segment(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: Color,
    alpha_mult: f32,
    stroke: &Stroke,
    mask: Option<&Mask>,
) {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let eff_a = (color.a * alpha_mult).clamp(0.0, 1.0);
    if eff_a <= 0.0 || stroke.width <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    if let Some(path) = pb.finish() {
        let paint = solid_paint(color, alpha_mult, true);
        pixmap.stroke_path(&path, &paint, stroke, Transform::identity(), mask);
    }
}

fn build_rounded_rect_path(x: f32, y: f32, w: f32, h: f32, rx: f32) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = rx.min(0.5 * w).min(0.5 * h).max(0.0);
    if r <= 1e-3 {
        let rect = SkiaRect::from_xywh(x, y, w, h)?;
        return Some(PathBuilder::from_rect(rect));
    }
    // Kappa for circular quarter-arc cubic Bezier approximation
    let k = r * 0.552_284_8;
    let x1 = x + w;
    let y1 = y + h;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x1 - r, y);
    pb.cubic_to(x1 - r + k, y, x1, y + r - k, x1, y + r);
    pb.line_to(x1, y1 - r);
    pb.cubic_to(x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1);
    pb.line_to(x + r, y1);
    pb.cubic_to(x + r - k, y1, x, y1 - r + k, x, y1 - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

fn build_ellipse_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<Path> {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return None;
    }
    if (rx - ry).abs() < 1e-3 {
        return PathBuilder::from_circle(cx, cy, rx);
    }
    let kx = rx * 0.552_284_8;
    let ky = ry * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    pb.close();
    pb.finish()
}

fn fill_and_stroke_rect_px(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    fill: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth_px: f32,
    alpha: f32,
    anti_alias: bool,
    mask: Option<&Mask>,
) {
    if w <= 0.0 || h <= 0.0 || !x.is_finite() || !y.is_finite() {
        return;
    }
    let Some(rect) = SkiaRect::from_xywh(x, y, w, h) else {
        return;
    };
    if fill_alpha > 0.0 {
        let mut c = fill;
        c.a = fill_alpha;
        let paint = solid_paint(c, 1.0, anti_alias);
        pixmap.fill_rect(rect, &paint, Transform::identity(), mask);
    }
    if let Some(ec) = edgecolor
        && edgewidth_px > 0.0
    {
        let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
        if stroke_a > 0.0 {
            let path = PathBuilder::from_rect(rect);
            let paint = solid_paint(ec, alpha, anti_alias);
            let stroke = Stroke {
                width: edgewidth_px,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
        }
    }
}

/// Draw a single marker at pixel center `(cx, cy)` with pixel diameter `size_px`.
#[allow(clippy::too_many_arguments)]
fn draw_marker_px(
    pixmap: &mut Pixmap,
    shape: MarkerShape,
    cx: f32,
    cy: f32,
    size_px: f32,
    fill: Color,
    edgecolor: Option<Color>,
    edgewidth_px: f32,
    alpha: f32,
    mask: Option<&Mask>,
) {
    if shape == MarkerShape::None || !cx.is_finite() || !cy.is_finite() || size_px <= 0.0 {
        return;
    }
    let r = 0.5 * size_px;
    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
    if fill_alpha <= 0.0 && edgecolor.is_none() {
        return;
    }

    let fill_and_stroke = |pixmap: &mut Pixmap, path: &Path| {
        if fill_alpha > 0.0 {
            let paint = solid_paint(fill, alpha, true);
            pixmap.fill_path(path, &paint, FillRule::Winding, Transform::identity(), mask);
        }
        if let Some(ec) = edgecolor
            && edgewidth_px > 0.0
        {
            let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
            if stroke_a > 0.0 {
                let paint = solid_paint(ec, alpha, true);
                let stroke = Stroke {
                    width: edgewidth_px,
                    line_join: LineJoin::Miter,
                    ..Stroke::default()
                };
                pixmap.stroke_path(path, &paint, &stroke, Transform::identity(), mask);
            }
        }
    };

    match shape {
        MarkerShape::None => {}
        MarkerShape::Circle => {
            if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Square => {
            let side = 1.75 * r;
            let half = 0.5 * side;
            if let Some(rect) = SkiaRect::from_xywh(cx - half, cy - half, side, side) {
                let path = PathBuilder::from_rect(rect);
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleUp => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.866_025_4;
            let dy_bot = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy - r_tri);
            pb.line_to(cx + dx, cy + dy_bot);
            pb.line_to(cx - dx, cy + dy_bot);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleDown => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.866_025_4;
            let dy_top = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy + r_tri);
            pb.line_to(cx + dx, cy - dy_top);
            pb.line_to(cx - dx, cy - dy_top);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Diamond => {
            let r_d = r * 1.12;
            let mut pb = PathBuilder::new();
            pb.move_to(cx, cy - r_d);
            pb.line_to(cx + r_d, cy);
            pb.line_to(cx, cy + r_d);
            pb.line_to(cx - r_d, cy);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Plus => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, col_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let mut pb = PathBuilder::new();
            pb.move_to(cx - r, cy);
            pb.line_to(cx + r, cy);
            pb.move_to(cx, cy - r);
            pb.line_to(cx, cy + r);
            if let Some(path) = pb.finish()
                && col_alpha > 0.0
            {
                let paint = solid_paint(col, alpha, true);
                let stroke = Stroke {
                    width: stroke_w,
                    line_cap: LineCap::Butt,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
            }
        }
        MarkerShape::Cross => {
            let d = r * 0.78;
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, col_alpha) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, (ec.a * alpha).clamp(0.0, 1.0))
            } else {
                (fill, fill_alpha)
            };
            let mut pb = PathBuilder::new();
            pb.move_to(cx - d, cy - d);
            pb.line_to(cx + d, cy + d);
            pb.move_to(cx - d, cy + d);
            pb.line_to(cx + d, cy - d);
            if let Some(path) = pb.finish()
                && col_alpha > 0.0
            {
                let paint = solid_paint(col, alpha, true);
                let stroke = Stroke {
                    width: stroke_w,
                    line_cap: LineCap::Butt,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
            }
        }
        MarkerShape::Star => {
            let r_outer = r * 1.2;
            let r_inner = r * 0.48;
            let mut pb = PathBuilder::new();
            for i in 0..10 {
                let rad = if i % 2 == 0 { r_outer } else { r_inner };
                let angle =
                    -std::f32::consts::FRAC_PI_2 + (i as f32) * (std::f32::consts::PI / 5.0);
                let px = cx + rad * angle.cos();
                let py = cy + rad * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Hexagon => {
            let r_hex = r * 1.08;
            let mut pb = PathBuilder::new();
            for i in 0..6 {
                let angle =
                    -std::f32::consts::FRAC_PI_6 + (i as f32) * (std::f32::consts::PI / 3.0);
                let px = cx + r_hex * angle.cos();
                let py = cy + r_hex * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::HalfCircleLeft => {
            if fill_alpha > 0.0 {
                // Left semicircle from top (cx, cy - r) counter-clockwise to bottom (cx, cy + r)
                let k = r * 0.552_284_8;
                let mut pb = PathBuilder::new();
                pb.move_to(cx, cy - r);
                pb.cubic_to(cx - k, cy - r, cx - r, cy - k, cx - r, cy);
                pb.cubic_to(cx - r, cy + k, cx - k, cy + r, cx, cy + r);
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(fill, alpha, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        mask,
                    );
                }
            }
            if let Some(ec) = edgecolor
                && edgewidth_px > 0.0
            {
                let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
                if stroke_a > 0.0
                    && let Some(path) = PathBuilder::from_circle(cx, cy, r)
                {
                    let paint = solid_paint(ec, alpha, true);
                    let stroke = Stroke {
                        width: edgewidth_px,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
                }
            }
        }
        MarkerShape::HLine => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, a_mult) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, alpha)
            } else {
                (fill, alpha)
            };
            let stroke = Stroke {
                width: stroke_w,
                line_cap: LineCap::Butt,
                ..Stroke::default()
            };
            stroke_segment(pixmap, cx - r, cy, cx + r, cy, col, a_mult, &stroke, mask);
        }
        MarkerShape::VLine => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, a_mult) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, alpha)
            } else {
                (fill, alpha)
            };
            let stroke = Stroke {
                width: stroke_w,
                line_cap: LineCap::Butt,
                ..Stroke::default()
            };
            stroke_segment(pixmap, cx, cy - r, cx, cy + r, col, a_mult, &stroke, mask);
        }
        MarkerShape::XFilled => {
            let h = r * 0.5;
            let a = r;
            let pts = [
                (cx - h, cy - a),
                (cx, cy - h),
                (cx + h, cy - a),
                (cx + a, cy - h),
                (cx + h, cy),
                (cx + a, cy + h),
                (cx + h, cy + a),
                (cx, cy + h),
                (cx - h, cy + a),
                (cx - a, cy + h),
                (cx - h, cy),
                (cx - a, cy - h),
            ];
            let mut pb = PathBuilder::new();
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::PlusFilled => {
            let t = r / 3.0;
            let a = r;
            let pts = [
                (cx - t, cy - a),
                (cx + t, cy - a),
                (cx + t, cy - t),
                (cx + a, cy - t),
                (cx + a, cy + t),
                (cx + t, cy + t),
                (cx + t, cy + a),
                (cx - t, cy + a),
                (cx - t, cy + t),
                (cx - a, cy + t),
                (cx - a, cy - t),
                (cx - t, cy - t),
            ];
            let mut pb = PathBuilder::new();
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleRight => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.866_025_4;
            let dx_left = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx + r_tri, cy);
            pb.line_to(cx - dx_left, cy + dy);
            pb.line_to(cx - dx_left, cy - dy);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriangleLeft => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.866_025_4;
            let dx_right = r_tri * 0.55;
            let mut pb = PathBuilder::new();
            pb.move_to(cx - r_tri, cy);
            pb.line_to(cx + dx_right, cy - dy);
            pb.line_to(cx + dx_right, cy + dy);
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Pentagon => {
            let r_p = r * 1.1;
            let mut pb = PathBuilder::new();
            for i in 0..5 {
                let angle =
                    -std::f32::consts::FRAC_PI_2 + (i as f32) * (2.0 * std::f32::consts::PI / 5.0);
                let px = cx + r_p * angle.cos();
                let py = cy + r_p * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Octagon => {
            let r_o = r * 1.05;
            let mut pb = PathBuilder::new();
            for i in 0..8 {
                let angle = std::f32::consts::FRAC_PI_8 + (i as f32) * std::f32::consts::FRAC_PI_4;
                let px = cx + r_o * angle.cos();
                let py = cy + r_o * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Point => {
            if let Some(path) = PathBuilder::from_circle(cx, cy, r * 0.45) {
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::Pixel => {
            let half = r * 0.35;
            let side = 2.0 * half;
            if let Some(rect) = SkiaRect::from_xywh(cx - half, cy - half, side, side) {
                let path = PathBuilder::from_rect(rect);
                fill_and_stroke(pixmap, &path);
            }
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let stroke_w = (r * 0.45).max(edgewidth_px).max(0.8);
            let (col, a_mult) = if let Some(ec) = edgecolor
                && (ec.a * alpha) > 0.0
            {
                (ec, alpha)
            } else {
                (fill, alpha)
            };
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + r), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - r), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - r, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + r, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            let stroke = Stroke {
                width: stroke_w,
                line_cap: LineCap::Butt,
                ..Stroke::default()
            };
            for &(px, py) in &prongs {
                stroke_segment(pixmap, cx, cy, px, py, col, a_mult, &stroke, mask);
            }
        }
    }
}

/// Pre-rendered marker stamp for fast blitting of uniform-size, uniform-color markers.
struct MarkerStamp {
    pixmap: Pixmap,
    half: i32,
}

impl MarkerStamp {
    fn build(
        shape: MarkerShape,
        size_px: f32,
        fill: Color,
        edgecolor: Option<Color>,
        edgewidth_px: f32,
        alpha: f32,
    ) -> Option<Self> {
        if shape == MarkerShape::None || !size_px.is_finite() || size_px <= 0.0 || size_px > 64.0 {
            return None;
        }
        let r = 0.5 * size_px;
        let half = (r * 1.3 + edgewidth_px + 2.0).ceil() as i32;
        let dim = (2 * half + 1) as u32;
        let mut stamp = Pixmap::new(dim, dim)?;
        let center = half as f32 + 0.5;
        draw_marker_px(
            &mut stamp,
            shape,
            center,
            center,
            size_px,
            fill,
            edgecolor,
            edgewidth_px,
            alpha,
            None,
        );
        Some(Self {
            pixmap: stamp,
            half,
        })
    }

    /// Fast premultiplied SourceOver blit for stamps strictly inside the unclipped interior
    /// of the plot box (zero mask sampling, skips transparent pixels, fast copy for opaque pixels).
    #[inline]
    fn blit_interior_unchecked(&self, dst: &mut Pixmap, dst_x: i32, dst_y: i32) {
        let sw = self.pixmap.width() as usize;
        let sh = self.pixmap.height() as usize;
        let dw = dst.width() as usize;
        let src_data = self.pixmap.data();
        let dst_data = dst.data_mut();
        let dx0 = dst_x as usize;
        let dy0 = dst_y as usize;

        for sy in 0..sh {
            let src_row = &src_data[sy * sw * 4..(sy + 1) * sw * 4];
            let dst_off = ((dy0 + sy) * dw + dx0) * 4;
            let dst_row = &mut dst_data[dst_off..dst_off + sw * 4];
            for (sp, dp) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                let sa = sp[3] as u32;
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    dp.copy_from_slice(sp);
                } else {
                    let inv_a = 255 - sa;
                    dp[0] = (sp[0] as u32 + ((dp[0] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dp[1] = (sp[1] as u32 + ((dp[1] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dp[2] = (sp[2] as u32 + ((dp[2] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dp[3] = (sa + ((dp[3] as u32 * inv_a + 127) / 255)).min(255) as u8;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_stamped_markers(
    pixmap: &mut Pixmap,
    stamp: &MarkerStamp,
    xs_px: &[f32],
    ys_px: &[f32],
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) {
    let (cx0, cy0, cx1, cy1) = clip_box_px;
    let sw = stamp.pixmap.width() as i32;
    let sh = stamp.pixmap.height() as i32;
    let inner_x0 = (cx0.ceil() as i32).max(0);
    let inner_y0 = (cy0.ceil() as i32).max(0);
    let inner_x1 = (cx1.floor() as i32).min(pixmap.width() as i32);
    let inner_y1 = (cy1.floor() as i32).min(pixmap.height() as i32);
    let outer_x0 = (cx0.floor() as i32) - sw;
    let outer_y0 = (cy0.floor() as i32) - sh;
    let outer_x1 = cx1.ceil() as i32;
    let outer_y1 = cy1.ceil() as i32;
    let paint = PixmapPaint::default();

    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let dst_x = (px - 0.5).round() as i32 - stamp.half;
        let dst_y = (py - 0.5).round() as i32 - stamp.half;
        if dst_x < outer_x0 || dst_x > outer_x1 || dst_y < outer_y0 || dst_y > outer_y1 {
            continue;
        }
        if dst_x >= inner_x0
            && dst_x + sw <= inner_x1
            && dst_y >= inner_y0
            && dst_y + sh <= inner_y1
        {
            stamp.blit_interior_unchecked(pixmap, dst_x, dst_y);
        } else {
            pixmap.draw_pixmap(
                dst_x,
                dst_y,
                stamp.pixmap.as_ref(),
                &paint,
                Transform::identity(),
                Some(clip_mask),
            );
        }
    }
}

/// Exact screen-space min/max pixel-column decimation for dense monotonic-X finite lines.
///
/// Reduces e.g. 100,000 points over a 400 px plot box to <= 1,600 vertices (first, min, max,
/// last per pixel column) while preserving every single vertical spike pixel-for-pixel,
/// including spikes within `stroke_pad_px` (`0.5 * lw_px + 2 px`) outside the left/right
/// plot edges whose thick stroke ink still overlaps the clipped plot box.
fn try_build_minmax_decimated_path(
    xs_px: &[f32],
    ys_px: &[f32],
    pb_x_px: f32,
    pb_w_px: f32,
    stroke_pad_px: f32,
) -> Option<Path> {
    let n = xs_px.len();
    if !pb_w_px.is_finite() || pb_w_px <= 0.0 || !stroke_pad_px.is_finite() {
        return None;
    }
    let pad = stroke_pad_px.max(2.0);
    let band_left = pb_x_px - pad;
    let band_right = pb_x_px + pb_w_px + pad;
    let band_w = band_right - band_left;
    let num_buckets = (band_w.ceil() as usize).max(1);
    if n <= 2 * num_buckets || !band_w.is_finite() || band_w <= 0.0 {
        return None;
    }

    let mut non_dec = true;
    let mut non_inc = true;
    let mut prev_x = xs_px[0];
    if !prev_x.is_finite() || !ys_px[0].is_finite() {
        return None;
    }
    for (&xi, &yi) in xs_px[1..].iter().zip(&ys_px[1..]) {
        if !xi.is_finite() || !yi.is_finite() {
            return None;
        }
        if xi < prev_x {
            non_dec = false;
        }
        if xi > prev_x {
            non_inc = false;
        }
        if !non_dec && !non_inc {
            return None;
        }
        prev_x = xi;
    }

    #[derive(Clone, Copy)]
    struct Bucket {
        first: (f32, f32),
        min_y: (f32, f32),
        max_y: (f32, f32),
        last: (f32, f32),
        min_idx: usize,
        max_idx: usize,
        count: u32,
    }

    let mut buckets = vec![
        Bucket {
            first: (0.0, 0.0),
            min_y: (0.0, 0.0),
            max_y: (0.0, 0.0),
            last: (0.0, 0.0),
            min_idx: 0,
            max_idx: 0,
            count: 0,
        };
        num_buckets
    ];

    let inv_col_w = (num_buckets as f32) / band_w;
    let max_col = num_buckets - 1;
    let mut left_anchor: Option<(f32, f32)> = None;
    let mut right_anchor: Option<(f32, f32)> = None;

    for (i, (&px, &py)) in xs_px.iter().zip(ys_px.iter()).enumerate() {
        if px < band_left {
            if non_dec || left_anchor.is_none() {
                left_anchor = Some((px, py));
            }
        } else if px > band_right {
            if !non_dec || right_anchor.is_none() {
                right_anchor = Some((px, py));
            }
        } else {
            let col = (((px - band_left).max(0.0) * inv_col_w) as usize).min(max_col);
            let b = &mut buckets[col];
            if b.count == 0 {
                b.first = (px, py);
                b.min_y = (px, py);
                b.max_y = (px, py);
                b.last = (px, py);
                b.min_idx = i;
                b.max_idx = i;
                b.count = 1;
            } else {
                if py < b.min_y.1 {
                    b.min_y = (px, py);
                    b.min_idx = i;
                }
                if py > b.max_y.1 {
                    b.max_y = (px, py);
                    b.max_idx = i;
                }
                b.last = (px, py);
                b.count += 1;
            }
        }
    }

    let mut pb = PathBuilder::new();
    let mut started = false;
    let mut last_emitted: Option<(f32, f32)> = None;
    let mut emit = |pt: (f32, f32)| {
        if let Some((lx, ly)) = last_emitted
            && (pt.0 - lx).abs() < 1e-4
            && (pt.1 - ly).abs() < 1e-4
        {
            return;
        }
        if !started {
            pb.move_to(pt.0, pt.1);
            started = true;
        } else {
            pb.line_to(pt.0, pt.1);
        }
        last_emitted = Some(pt);
    };

    if non_dec {
        if let Some(p) = left_anchor {
            emit(p);
        }
        for b in &buckets {
            if b.count == 0 {
                continue;
            }
            emit(b.first);
            if b.count > 1 {
                if b.min_idx <= b.max_idx {
                    emit(b.min_y);
                    emit(b.max_y);
                } else {
                    emit(b.max_y);
                    emit(b.min_y);
                }
                emit(b.last);
            }
        }
        if let Some(p) = right_anchor {
            emit(p);
        }
    } else {
        if let Some(p) = right_anchor {
            emit(p);
        }
        for b in buckets.iter().rev() {
            if b.count == 0 {
                continue;
            }
            emit(b.first);
            if b.count > 1 {
                if b.min_idx <= b.max_idx {
                    emit(b.min_y);
                    emit(b.max_y);
                } else {
                    emit(b.max_y);
                    emit(b.min_y);
                }
                emit(b.last);
            }
        }
        if let Some(p) = left_anchor {
            emit(p);
        }
    }

    if started { pb.finish() } else { None }
}

#[allow(clippy::too_many_arguments)]
fn render_line_direct(
    pixmap: &mut Pixmap,
    x: &[f64],
    y: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    capstyle: Option<plotato_style::LineCap>,
    marker: MarkerShape,
    markersize: f64,
    markerfacecolor: Option<Color>,
    markeredgecolor: Option<Color>,
    markeredgewidth: Option<f64>,
    alpha: f32,
    step: StepMode,
    mapper: &DirectMapper<'_>,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let (xs_px, ys_px) = mapper.project_soa_px(x, y, n);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && eff_alpha > 0.0 {
        let lw_px = (linewidth as f32) * scale;
        let stroke_pad_px = (0.5 * lw_px + 2.0).max(2.0);
        let mut decimated_path = None;
        if decimate_lines
            && step == StepMode::None
            && linestyle == LineStyle::Solid
            && !has_custom_dash
        {
            decimated_path = try_build_minmax_decimated_path(
                &xs_px,
                &ys_px,
                clip_box_px.0,
                clip_box_px.2 - clip_box_px.0,
                stroke_pad_px,
            );
        }

        let built_path = if let Some(path) = decimated_path {
            Some(path)
        } else {
            let mut pb = PathBuilder::new();
            let mut has_segments = false;
            let mut prev_pt: Option<(f32, f32)> = None;
            let mut pending_pt: Option<(f32, f32)> = None;
            let mut seg_len = 0usize;
            let mut seg_start: (f32, f32) = (0.0, 0.0);
            let thin_tol = if decimate_lines
                && step == StepMode::None
                && linestyle == LineStyle::Solid
                && !has_custom_dash
                && n > 4_000
            {
                0.35_f32
            } else {
                0.0_f32
            };

            match step {
                StepMode::None => {
                    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
                        if px.is_finite() && py.is_finite() {
                            if let Some((ax, ay)) = prev_pt {
                                if thin_tol > 0.0 && (px - ax).abs() + (py - ay).abs() < thin_tol {
                                    // Preserve the latest skipped endpoint so short runs (e.g.
                                    // 2-point NaN-separated strokes) and run endings are never dropped.
                                    pending_pt = Some((px, py));
                                    continue;
                                }
                                if seg_len == 1 {
                                    pb.move_to(seg_start.0, seg_start.1);
                                }
                                pb.line_to(px, py);
                                has_segments = true;
                                seg_len += 1;
                                prev_pt = Some((px, py));
                                pending_pt = None;
                            } else {
                                seg_start = (px, py);
                                seg_len = 1;
                                prev_pt = Some((px, py));
                                pending_pt = None;
                            }
                        } else {
                            if let Some((ex, ey)) = pending_pt.take() {
                                if seg_len == 1 {
                                    pb.move_to(seg_start.0, seg_start.1);
                                }
                                pb.line_to(ex, ey);
                                has_segments = true;
                            }
                            prev_pt = None;
                            seg_len = 0;
                        }
                    }
                    if let Some((ex, ey)) = pending_pt.take() {
                        if seg_len == 1 {
                            pb.move_to(seg_start.0, seg_start.1);
                        }
                        pb.line_to(ex, ey);
                        has_segments = true;
                    }
                }
                StepMode::Pre | StepMode::Post | StepMode::Mid => {
                    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
                        if px.is_finite() && py.is_finite() {
                            if let Some((ax, ay)) = prev_pt {
                                if seg_len == 1 {
                                    pb.move_to(seg_start.0, seg_start.1);
                                }
                                match step {
                                    StepMode::Pre => {
                                        pb.line_to(ax, py);
                                        pb.line_to(px, py);
                                    }
                                    StepMode::Post => {
                                        pb.line_to(px, ay);
                                        pb.line_to(px, py);
                                    }
                                    StepMode::Mid => {
                                        let mx = 0.5 * (ax + px);
                                        pb.line_to(mx, ay);
                                        pb.line_to(mx, py);
                                        pb.line_to(px, py);
                                    }
                                    StepMode::None => unreachable!(),
                                }
                                has_segments = true;
                                seg_len += 1;
                                prev_pt = Some((px, py));
                            } else {
                                seg_start = (px, py);
                                seg_len = 1;
                                prev_pt = Some((px, py));
                            }
                        } else {
                            prev_pt = None;
                            seg_len = 0;
                        }
                    }
                }
            }

            if has_segments { pb.finish() } else { None }
        };

        if let Some(path) = built_path {
            let paint = solid_paint(color, alpha, true);
            let join = if n >= DENSE_BEVEL_THRESHOLD && step == StepMode::None {
                LineJoin::Bevel
            } else {
                LineJoin::Round
            };
            let skia_cap = match capstyle {
                Some(plotato_style::LineCap::Butt) => LineCap::Butt,
                Some(plotato_style::LineCap::Round) => LineCap::Round,
                Some(plotato_style::LineCap::Square) => LineCap::Square,
                None if has_custom_dash => LineCap::Butt,
                None => LineCap::Round,
            };
            let stroke = make_stroke_custom(
                (linewidth as f32) * scale,
                skia_cap,
                join,
                linestyle,
                linewidth,
                dash_pattern,
                dash_offset,
                scale,
            );
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(clip_mask),
            );
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let mfc = markerfacecolor.unwrap_or(color);
        let mec = markeredgecolor;
        let mew_pt = markeredgewidth
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
        let size_px = (markersize as f32) * scale;
        let mew_px = (mew_pt as f32) * scale;

        if n >= 8
            && let Some(stamp) = MarkerStamp::build(marker, size_px, mfc, mec, mew_px, alpha)
        {
            blit_stamped_markers(pixmap, &stamp, &xs_px, &ys_px, clip_box_px, clip_mask);
        } else {
            for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
                if px.is_finite() && py.is_finite() {
                    draw_marker_px(
                        pixmap,
                        marker,
                        px,
                        py,
                        size_px,
                        mfc,
                        mec,
                        mew_px,
                        alpha,
                        Some(clip_mask),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_scatter_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let (xs_px, ys_px) = mapper.project_soa_px(x, y, n);
    let default_area = theme.marker_size * theme.marker_size;
    let edgewidth_px = (edgewidth as f32) * scale;

    // Fast path: uniform-size, uniform-color scatter uses a single pre-rendered marker stamp.
    if c_values.is_none() && sizes.len() <= 1 {
        let area = sizes.first().copied().unwrap_or(default_area);
        if !area.is_finite() || area <= 0.0 {
            return Ok(());
        }
        let diam_px = (area.sqrt() as f32) * scale;
        if let Some(stamp) =
            MarkerStamp::build(marker, diam_px, color, edgecolor, edgewidth_px, alpha)
        {
            blit_stamped_markers(pixmap, &stamp, &xs_px, &ys_px, clip_box_px, clip_mask);
            return Ok(());
        }
    }

    let cmap_ctx = if let Some(cv) = c_values {
        let cmap_name = colormap.unwrap_or(&theme.cmap_sequential);
        let cmap = spec
            .resolve_colormap(cmap_name)
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    for i in 0..n {
        let px = xs_px[i];
        let py = ys_px[i];
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let area = if sizes.is_empty() {
            default_area
        } else if sizes.len() == 1 {
            sizes[0]
        } else {
            sizes.get(i).copied().unwrap_or(default_area)
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let diam_px = (area.sqrt() as f32) * scale;
        let pt_color = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(mapper.color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        draw_marker_px(
            pixmap,
            marker,
            px,
            py,
            diam_px,
            pt_color,
            edgecolor,
            edgewidth_px,
            alpha,
            Some(clip_mask),
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_bar_direct(
    pixmap: &mut Pixmap,
    positions: &[f64],
    heights: &[f64],
    bottoms: Option<&[f64]>,
    width: f64,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    scale: f32,
    clip_mask: &Mask,
) {
    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth_px = (edgewidth as f32) * scale;

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x_px(pos - half_w),
                mapper.map_val_with_log_base_fallback_px(b, false),
                mapper.map_x_px(pos + half_w),
                mapper.map_y_px(b + h),
            )
        } else {
            (
                mapper.map_val_with_log_base_fallback_px(b, true),
                mapper.map_y_px(pos - half_w),
                mapper.map_x_px(b + h),
                mapper.map_y_px(pos + half_w),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        fill_and_stroke_rect_px(
            pixmap,
            rx,
            ry,
            rw,
            rh,
            color,
            fill_alpha,
            edgecolor,
            edgewidth_px,
            alpha,
            true,
            Some(clip_mask),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_histogram_direct(
    pixmap: &mut Pixmap,
    values: &[f64],
    bins: usize,
    range: Option<(f64, f64)>,
    density: bool,
    cumulative: bool,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth_px = (theme.patch_linewidth as f32) * scale;

    for (i, &c) in hist.counts.iter().enumerate() {
        let e0 = hist.edges[i];
        let e1 = hist.edges[i + 1];
        if !e0.is_finite() || !e1.is_finite() || !c.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x_px(e0),
                mapper.map_val_with_log_base_fallback_px(0.0, false),
                mapper.map_x_px(e1),
                mapper.map_y_px(c),
            )
        } else {
            (
                mapper.map_val_with_log_base_fallback_px(0.0, true),
                mapper.map_y_px(e0),
                mapper.map_x_px(c),
                mapper.map_y_px(e1),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        fill_and_stroke_rect_px(
            pixmap,
            rx,
            ry,
            rw,
            rh,
            color,
            fill_alpha,
            edgecolor,
            edgewidth_px,
            alpha,
            true,
            Some(clip_mask),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_fill_between_direct(
    pixmap: &mut Pixmap,
    x: &[f64],
    y1: &[f64],
    y2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    mapper: &DirectMapper<'_>,
    scale: f32,
    clip_mask: &Mask,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth_px = (edgewidth as f32) * scale;

    // SoA branchless projection for x, y1, y2
    let (xs_px, y1s_px) = mapper.project_soa_px(x, y1, n);
    let mut y2s_px = vec![0.0_f32; n];
    if let Some((origin, mul, offset)) = mapper.linear_y {
        for (dst, &yv) in y2s_px.iter_mut().zip(&y2[..n]) {
            *dst = ((yv - origin) * mul + offset) as f32;
        }
    } else {
        for (dst, &yv) in y2s_px.iter_mut().zip(&y2[..n]) {
            *dst = (mapper.map_y_pt(yv) * mapper.sy) as f32;
        }
    }

    let mut run_start: Option<usize> = None;
    let emit_run = |pixmap: &mut Pixmap, start: usize, end: usize| {
        if end.saturating_sub(start) < 2 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(xs_px[start], y1s_px[start]);
        for i in (start + 1)..end {
            pb.line_to(xs_px[i], y1s_px[i]);
        }
        for i in (start..end).rev() {
            pb.line_to(xs_px[i], y2s_px[i]);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            if fill_alpha > 0.0 {
                let paint = solid_paint(color, alpha, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
            if let Some(ec) = edgecolor
                && edgewidth_px > 0.0
            {
                let stroke_a = (ec.a * alpha).clamp(0.0, 1.0);
                if stroke_a > 0.0 {
                    let paint = solid_paint(ec, alpha, true);
                    let stroke = Stroke {
                        width: edgewidth_px,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(
                        &path,
                        &paint,
                        &stroke,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
            }
        }
    };

    for i in 0..n {
        let valid = xs_px[i].is_finite() && y1s_px[i].is_finite() && y2s_px[i].is_finite();
        if valid {
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(s) = run_start.take() {
            emit_run(pixmap, s, i);
        }
    }
    if let Some(s) = run_start {
        emit_run(pixmap, s, n);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_errorbar_direct(
    pixmap: &mut Pixmap,
    x: &[f64],
    y: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    xerr_low: Option<&[f64]>,
    yerr_low: Option<&[f64]>,
    color: Color,
    ecolor: Option<Color>,
    linewidth: f64,
    elinewidth: Option<f64>,
    capsize: f64,
    capthick: Option<f64>,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let err_col = ecolor.unwrap_or(color);
    let err_alpha = (err_col.a * alpha).clamp(0.0, 1.0);
    let stem_lw = elinewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| linewidth.max(0.8));
    let cap_lw = capthick
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(stem_lw);
    let stem_lw_px = (stem_lw as f32) * scale;
    let cap_lw_px = (cap_lw as f32) * scale;
    let cap_px = (capsize as f32) * scale;

    if linewidth > 0.0 && eff_alpha > 0.0 {
        render_line_direct(
            pixmap,
            x,
            y,
            color,
            linewidth,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            alpha,
            StepMode::None,
            mapper,
            scale,
            clip_box_px,
            clip_mask,
            decimate_lines,
        );
    }

    if err_alpha > 0.0 {
        let mut stem_pb = PathBuilder::new();
        let mut cap_pb = PathBuilder::new();
        let mut has_stems = false;
        let mut has_caps = false;
        for i in 0..n {
            let Some((px, py)) = mapper.map_point_px(x[i], y[i]) else {
                continue;
            };
            let x_up = xerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let x_dn = match xerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => x_up,
            };
            if (x_up.is_some() || x_dn.is_some())
                && let (Some((x_lo, _)), Some((x_hi, _))) = (
                    mapper.map_point_px(x[i] - x_dn.unwrap_or(0.0), y[i]),
                    mapper.map_point_px(x[i] + x_up.unwrap_or(0.0), y[i]),
                )
            {
                if stem_lw_px > 0.0 {
                    stem_pb.move_to(x_lo, py);
                    stem_pb.line_to(x_hi, py);
                    has_stems = true;
                }
                if cap_px > 0.0 && cap_lw_px > 0.0 {
                    if x_dn.is_some() {
                        cap_pb.move_to(x_lo, py - cap_px);
                        cap_pb.line_to(x_lo, py + cap_px);
                        has_caps = true;
                    }
                    if x_up.is_some() {
                        cap_pb.move_to(x_hi, py - cap_px);
                        cap_pb.line_to(x_hi, py + cap_px);
                        has_caps = true;
                    }
                }
            }
            let y_up = yerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let y_dn = match yerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => y_up,
            };
            if (y_up.is_some() || y_dn.is_some())
                && let (Some((_, y_lo)), Some((_, y_hi))) = (
                    mapper.map_point_px(x[i], y[i] - y_dn.unwrap_or(0.0)),
                    mapper.map_point_px(x[i], y[i] + y_up.unwrap_or(0.0)),
                )
            {
                if stem_lw_px > 0.0 {
                    stem_pb.move_to(px, y_lo);
                    stem_pb.line_to(px, y_hi);
                    has_stems = true;
                }
                if cap_px > 0.0 && cap_lw_px > 0.0 {
                    if y_dn.is_some() {
                        cap_pb.move_to(px - cap_px, y_lo);
                        cap_pb.line_to(px + cap_px, y_lo);
                        has_caps = true;
                    }
                    if y_up.is_some() {
                        cap_pb.move_to(px - cap_px, y_hi);
                        cap_pb.line_to(px + cap_px, y_hi);
                        has_caps = true;
                    }
                }
            }
        }
        let paint = solid_paint(err_col, alpha, true);
        if has_stems && let Some(path) = stem_pb.finish() {
            let stroke = Stroke {
                width: stem_lw_px,
                line_cap: LineCap::Round,
                ..Stroke::default()
            };
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(clip_mask),
            );
        }
        if has_caps && let Some(path) = cap_pb.finish() {
            let stroke = Stroke {
                width: cap_lw_px,
                line_cap: LineCap::Round,
                ..Stroke::default()
            };
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(clip_mask),
            );
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let size_px = (markersize as f32) * scale;
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point_px(x[i], y[i]) {
                draw_marker_px(
                    pixmap,
                    marker,
                    px,
                    py,
                    size_px,
                    color,
                    None,
                    0.0,
                    alpha,
                    Some(clip_mask),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_image_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    origin_lower: bool,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || data.len() != nrows * ncols {
        return Ok(());
    }
    let cmap = spec
        .resolve_colormap(colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let [xmin, xmax, ymin, ymax] =
        extent.unwrap_or([-0.5, ncols as f64 - 0.5, -0.5, nrows as f64 - 0.5]);

    let Some((cx0, cy0)) = mapper.map_point_px(xmin, ymin) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point_px(xmax, ymax) else {
        return Ok(());
    };

    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);

    // Precompute a 256-entry premultiplied RGBA8 lookup table once per image.
    let mut premul_lut = [[0u8; 4]; 256];
    for (idx, entry) in premul_lut.iter_mut().enumerate() {
        let t = idx as f64 / 255.0;
        let rgba = cmap.sample(t).to_rgba8();
        let a = ((rgba[3] as f32) * eff_alpha).round().clamp(0.0, 255.0) as u8;
        let pm = ColorU8::from_rgba(rgba[0], rgba[1], rgba[2], a).premultiply();
        *entry = [pm.red(), pm.green(), pm.blue(), pm.alpha()];
    }

    let Some(mut img_pm) = Pixmap::new(ncols as u32, nrows as u32) else {
        return Ok(());
    };
    let dst = img_pm.data_mut();

    // Tight, auto-vectorizable branchless normalization path for Linear ColorNorm.
    let linear_span = if matches!(mapper.color_norm, ColorNorm::Linear) {
        let span = hi - lo;
        if span.is_finite() && span.abs() >= 1e-30 {
            Some(255.0 / span)
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    let mut norm_row = vec![0.0_f32; ncols];
    for py_r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        let src_slice = &data[src_r * ncols..(src_r + 1) * ncols];
        let dst_row = &mut dst[py_r * ncols * 4..(py_r + 1) * ncols * 4];

        if let Some(scale255) = linear_span {
            // Auto-vectorizable slice normalization loop (SoA)
            if scale255 == 0.0 {
                for (t_out, &v) in norm_row.iter_mut().zip(src_slice.iter()) {
                    *t_out = if v.is_finite() { 127.5 } else { f32::NAN };
                }
            } else {
                for (t_out, &v) in norm_row.iter_mut().zip(src_slice.iter()) {
                    *t_out = ((v - lo) * scale255) as f32;
                }
            }
            if !flip_x {
                for (px_out, &scaled) in dst_row.chunks_exact_mut(4).zip(norm_row.iter()) {
                    if scaled.is_finite() {
                        let lut_idx = (scaled.clamp(0.0, 255.0).round() as usize).min(255);
                        px_out.copy_from_slice(&premul_lut[lut_idx]);
                    } else {
                        px_out.copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            } else {
                for (px_out, &scaled) in dst_row.chunks_exact_mut(4).zip(norm_row.iter().rev()) {
                    if scaled.is_finite() {
                        let lut_idx = (scaled.clamp(0.0, 255.0).round() as usize).min(255);
                        px_out.copy_from_slice(&premul_lut[lut_idx]);
                    } else {
                        px_out.copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
        } else {
            for px_c in 0..ncols {
                let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
                let val = src_slice[src_c];
                let out_px = &mut dst_row[px_c * 4..(px_c + 1) * 4];
                if !val.is_finite() {
                    out_px.copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let t = mapper.color_norm.normalize(val, lo, hi).clamp(0.0, 1.0);
                    let lut_idx = ((t * 255.0).round() as usize).min(255);
                    out_px.copy_from_slice(&premul_lut[lut_idx]);
                }
            }
        }
    }

    let paint = PixmapPaint {
        opacity: 1.0,
        blend_mode: BlendMode::SourceOver,
        quality: match interpolation {
            Interpolation::Nearest => FilterQuality::Nearest,
            Interpolation::Bilinear => FilterQuality::Bilinear,
        },
    };
    let ts = Transform::from_scale(rw / (ncols as f32), rh / (nrows as f32)).post_translate(rx, ry);
    pixmap.draw_pixmap(0, 0, img_pm.as_ref(), &paint, ts, Some(clip_mask));
    Ok(())
}

/// Coverage- and max-alpha-preserving box downsampler for straight RGBA8 rasters.
///
/// Averages RGB weighted by source alpha over each destination pixel footprint `[r0..r1) × [c0..c1)`
/// and preserves `max_alpha` so sparse single-pixel hot spots and thin stripes never vanish.
pub(crate) fn downsample_rgba_coverage(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 || src.len() != src_w * src_h * 4 {
        return vec![0u8; dst_w * dst_h * 4];
    }
    if dst_w == src_w && dst_h == src_h {
        return src.to_vec();
    }
    let mut out = vec![0u8; dst_w * dst_h * 4];
    for dr in 0..dst_h {
        let r0 = (dr * src_h) / dst_h;
        let r1 = (((dr + 1) * src_h) / dst_h).max(r0 + 1).min(src_h);
        for dc in 0..dst_w {
            let c0 = (dc * src_w) / dst_w;
            let c1 = (((dc + 1) * src_w) / dst_w).max(c0 + 1).min(src_w);
            let mut sum_r = 0u64;
            let mut sum_g = 0u64;
            let mut sum_b = 0u64;
            let mut sum_w = 0u64;
            let mut max_a = 0u8;
            for sr in r0..r1 {
                let row_off = sr * src_w;
                for sc in c0..c1 {
                    let idx = (row_off + sc) * 4;
                    let a = src[idx + 3];
                    if a > 0 {
                        let w = a as u64;
                        sum_r += (src[idx] as u64) * w;
                        sum_g += (src[idx + 1] as u64) * w;
                        sum_b += (src[idx + 2] as u64) * w;
                        sum_w += w;
                        if a > max_a {
                            max_a = a;
                        }
                    }
                }
            }
            if max_a > 0 && sum_w > 0 {
                let o = (dr * dst_w + dc) * 4;
                out[o] = ((sum_r + sum_w / 2) / sum_w).min(255) as u8;
                out[o + 1] = ((sum_g + sum_w / 2) / sum_w).min(255) as u8;
                out[o + 2] = ((sum_b + sum_w / 2) / sum_w).min(255) as u8;
                out[o + 3] = max_a;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_geo_raster_rgba_direct(
    pixmap: &mut Pixmap,
    buf: &[u8],
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DirectMapper<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || buf.len() != nrows * ncols * 4 {
        return Ok(());
    }
    let Some((cx0, cy0)) = mapper.map_point_px(x_bounds.0, y_bounds.0) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point_px(x_bounds.1, y_bounds.1) else {
        return Ok(());
    };
    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    // GeoRaster row 0 is at y_bounds.1 (top / origin_lower = false).
    let flip_y = cy0 < cy1;

    // When downsampling onto fewer screen pixels, use a coverage/max-alpha box reducer so
    // sparse single-pixel hot spots and odd-column stripes are never erased by nearest sampling.
    let target_w = (rw.ceil() as usize).max(1);
    let target_h = (rh.ceil() as usize).max(1);
    let reduced_storage: Vec<u8>;
    let (eff_buf, eff_cols, eff_rows): (&[u8], usize, usize) =
        if ncols > target_w || nrows > target_h {
            let dw = ncols.min(target_w);
            let dh = nrows.min(target_h);
            reduced_storage = downsample_rgba_coverage(buf, ncols, nrows, dw, dh);
            (&reduced_storage, dw, dh)
        } else {
            (buf, ncols, nrows)
        };

    let Some(mut img_pm) = Pixmap::new(eff_cols as u32, eff_rows as u32) else {
        return Ok(());
    };
    let dst = img_pm.data_mut();
    let unit_alpha = eff_alpha >= 0.9999;

    if !flip_x && !flip_y && unit_alpha {
        for (src_px, dst_px) in eff_buf.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
            let a = src_px[3];
            if a == 0 {
                dst_px.copy_from_slice(&[0, 0, 0, 0]);
            } else if a == 255 {
                dst_px.copy_from_slice(src_px);
            } else {
                let pm = ColorU8::from_rgba(src_px[0], src_px[1], src_px[2], a).premultiply();
                dst_px.copy_from_slice(&[pm.red(), pm.green(), pm.blue(), pm.alpha()]);
            }
        }
    } else {
        for py_r in 0..eff_rows {
            let src_r = if flip_y { eff_rows - 1 - py_r } else { py_r };
            let dst_row = &mut dst[py_r * eff_cols * 4..(py_r + 1) * eff_cols * 4];
            for px_c in 0..eff_cols {
                let src_c = if flip_x { eff_cols - 1 - px_c } else { px_c };
                let s_idx = (src_r * eff_cols + src_c) * 4;
                let a = if unit_alpha {
                    eff_buf[s_idx + 3]
                } else {
                    ((eff_buf[s_idx + 3] as f32) * eff_alpha)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                let d_px = &mut dst_row[px_c * 4..(px_c + 1) * 4];
                if a == 0 {
                    d_px.copy_from_slice(&[0, 0, 0, 0]);
                } else if a == 255 {
                    d_px.copy_from_slice(&[
                        eff_buf[s_idx],
                        eff_buf[s_idx + 1],
                        eff_buf[s_idx + 2],
                        255,
                    ]);
                } else {
                    let pm = ColorU8::from_rgba(
                        eff_buf[s_idx],
                        eff_buf[s_idx + 1],
                        eff_buf[s_idx + 2],
                        a,
                    )
                    .premultiply();
                    d_px.copy_from_slice(&[pm.red(), pm.green(), pm.blue(), pm.alpha()]);
                }
            }
        }
    }

    let paint = PixmapPaint {
        opacity: 1.0,
        blend_mode: BlendMode::SourceOver,
        quality: match interpolation {
            Interpolation::Nearest => FilterQuality::Nearest,
            Interpolation::Bilinear => FilterQuality::Bilinear,
        },
    };
    let ts = Transform::from_scale(rw / (eff_cols as f32), rh / (eff_rows as f32))
        .post_translate(rx, ry);
    pixmap.draw_pixmap(0, 0, img_pm.as_ref(), &paint, ts, Some(clip_mask));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_quadmesh_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    scale: f32,
    mapper: &DirectMapper<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if nrows == 0
        || ncols == 0
        || x_edges.len() != ncols + 1
        || y_edges.len() != nrows + 1
        || z.len() != nrows * ncols
    {
        return Ok(());
    }
    let cmap = spec
        .resolve_colormap(colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    let x_px: Vec<f32> = x_edges.iter().map(|&v| mapper.map_x_px(v)).collect();
    let y_px: Vec<f32> = y_edges.iter().map(|&v| mapper.map_y_px(v)).collect();

    for r in 0..nrows {
        let cy0 = y_px[r];
        let cy1 = y_px[r + 1];
        if !cy0.is_finite() || !cy1.is_finite() {
            continue;
        }
        let ry = cy0.min(cy1);
        let rh = (cy1 - cy0).abs();
        if rh <= 0.0 {
            continue;
        }
        for c in 0..ncols {
            let val = z[r * ncols + c];
            if !val.is_finite() {
                continue;
            }
            let cx0 = x_px[c];
            let cx1 = x_px[c + 1];
            if !cx0.is_finite() || !cx1.is_finite() {
                continue;
            }
            let rx = cx0.min(cx1);
            let rw = (cx1 - cx0).abs();
            if rw <= 0.0 {
                continue;
            }
            let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
            let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
            if fill_alpha > 0.0 {
                fill_and_stroke_rect_px(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    col,
                    fill_alpha,
                    None,
                    0.0,
                    eff_alpha,
                    false,
                    Some(clip_mask),
                );
            }
        }
    }

    if let Some(ec) = active_ec {
        let stroke_a = (ec.a * eff_alpha).clamp(0.0, 1.0);
        let lw_px = (eff_lw as f32) * scale;
        if stroke_a > 0.0 && lw_px > 0.0 {
            let paint = solid_paint(ec, eff_alpha, true);
            let stroke = Stroke {
                width: lw_px,
                ..Stroke::default()
            };
            let mut pb = PathBuilder::new();
            for r in 0..nrows {
                let cy0 = y_px[r];
                let cy1 = y_px[r + 1];
                if !cy0.is_finite() || !cy1.is_finite() {
                    continue;
                }
                let ry = cy0.min(cy1);
                let rh = (cy1 - cy0).abs();
                if rh <= 0.0 {
                    continue;
                }
                for c in 0..ncols {
                    let val = z[r * ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let cx0 = x_px[c];
                    let cx1 = x_px[c + 1];
                    if !cx0.is_finite() || !cx1.is_finite() {
                        continue;
                    }
                    let rx = cx0.min(cx1);
                    let rw = (cx1 - cx0).abs();
                    if rw <= 0.0 {
                        continue;
                    }
                    if let Some(rect) = SkiaRect::from_xywh(rx, ry, rw, rh) {
                        pb.push_rect(rect);
                    }
                }
            }
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
    Ok(())
}

fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

#[inline]
fn tick_endpoints(pos: f64, size: f64, dir: TickDirection, positive_outward: bool) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

#[inline]
fn is_bg_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

#[allow(clippy::too_many_arguments)]
fn render_single_series_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) -> Result<(), WgpuError> {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            ..
        } => {
            render_line_direct(
                pixmap,
                x,
                y,
                *color,
                *linewidth,
                *linestyle,
                dash_pattern.as_deref(),
                *dash_offset,
                *capstyle,
                *marker,
                *markersize,
                *markerfacecolor,
                *markeredgecolor,
                *markeredgewidth,
                *alpha,
                *step,
                mapper,
                scale,
                clip_box_px,
                clip_mask,
                decimate_lines,
            );
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            render_scatter_direct(
                pixmap,
                spec,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
                theme,
                scale,
                clip_box_px,
                clip_mask,
            )?;
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            render_bar_direct(
                pixmap,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *horizontal,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
                scale,
                clip_mask,
            );
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            render_histogram_direct(
                pixmap,
                values,
                *bins,
                *range,
                *density,
                *cumulative,
                *horizontal,
                *color,
                *edgecolor,
                *alpha,
                mapper,
                theme,
                scale,
                clip_mask,
            );
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            ..
        } => {
            render_fill_between_direct(
                pixmap, x, y1, y2, *color, *alpha, *edgecolor, *edgewidth, mapper, scale, clip_mask,
            );
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
            marker,
            markersize,
            alpha,
            ..
        } => {
            render_errorbar_direct(
                pixmap,
                x,
                y,
                xerr.as_deref(),
                yerr.as_deref(),
                xerr_low.as_deref(),
                yerr_low.as_deref(),
                *color,
                *ecolor,
                *linewidth,
                *elinewidth,
                *capsize,
                *capthick,
                *marker,
                *markersize,
                *alpha,
                mapper,
                scale,
                clip_box_px,
                clip_mask,
                decimate_lines,
            );
        }
        SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            ..
        } => {
            render_image_direct(
                pixmap,
                spec,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                *origin_lower,
                *interpolation,
                *alpha,
                mapper,
                clip_mask,
            )?;
        }
        SeriesSpec::GeoRaster {
            rgba: Some(buf),
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster_rgba_direct(
                pixmap,
                buf,
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                *interpolation,
                *alpha,
                mapper,
                clip_mask,
            )?;
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            render_quadmesh_direct(
                pixmap, spec, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, *alpha,
                *edgecolor, *linewidth, scale, mapper, clip_mask,
            )?;
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_single_ref_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    clip_mask: &Mask,
) {
    let pb = mapper.plot_box;
    match patch {
        PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            let y0 = mapper.map_y_px(*ymin);
            let y1 = mapper.map_y_px(*ymax);
            let x0 = ((pb.x + xmin_frac * pb.width) * sx) as f32;
            let x1 = ((pb.x + xmax_frac * pb.width) * sx) as f32;
            if y0.is_finite() && y1.is_finite() && x0.is_finite() && x1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
                fill_and_stroke_rect_px(
                    pixmap,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *color,
                    fill_alpha,
                    eff_ec,
                    (lw as f32) * scale,
                    *alpha,
                    true,
                    Some(clip_mask),
                );
            }
        }
        PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            let x0 = mapper.map_x_px(*xmin);
            let x1 = mapper.map_x_px(*xmax);
            let y0 = ((pb.y + (1.0 - ymin_frac) * pb.height) * sy) as f32;
            let y1 = ((pb.y + (1.0 - ymax_frac) * pb.height) * sy) as f32;
            if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
                fill_and_stroke_rect_px(
                    pixmap,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *color,
                    fill_alpha,
                    eff_ec,
                    (lw as f32) * scale,
                    *alpha,
                    true,
                    Some(clip_mask),
                );
            }
        }
        PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let py = mapper.map_y_px(*y);
            let x0 = ((pb.x + xmin_frac * pb.width) * sx) as f32;
            let x1 = ((pb.x + xmax_frac * pb.width) * sx) as f32;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if py.is_finite()
                && x0.is_finite()
                && x1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let stroke = make_stroke(
                    (*linewidth as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    *linestyle,
                    *linewidth,
                    scale,
                );
                stroke_segment(
                    pixmap,
                    x0,
                    py,
                    x1,
                    py,
                    *color,
                    *alpha,
                    &stroke,
                    Some(clip_mask),
                );
            }
        }
        PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let px = mapper.map_x_px(*x);
            let y0 = ((pb.y + (1.0 - ymin_frac) * pb.height) * sy) as f32;
            let y1 = ((pb.y + (1.0 - ymax_frac) * pb.height) * sy) as f32;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if px.is_finite()
                && y0.is_finite()
                && y1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let stroke = make_stroke(
                    (*linewidth as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    *linestyle,
                    *linewidth,
                    scale,
                );
                stroke_segment(
                    pixmap,
                    px,
                    y0,
                    px,
                    y1,
                    *color,
                    *alpha,
                    &stroke,
                    Some(clip_mask),
                );
            }
        }
        _ => {}
    }
}

#[inline]
fn flush_labels_to_pixmap(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if labels.is_empty() {
        return Ok(());
    }
    let w = pixmap.width();
    let h = pixmap.height();
    crate::text::composite_labels_premul_with_family(
        pixmap.data_mut(),
        w,
        h,
        labels,
        dpi,
        font_stack,
        None,
    )?;
    labels.clear();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_single_shape_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    match patch {
        PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            if let (Some((x0, y0)), Some((x1, y1))) = (
                mapper.map_point_px(*x, *y),
                mapper.map_point_px(*x + *width, *y + *height),
            ) {
                let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                fill_and_stroke_rect_px(
                    pixmap,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *facecolor,
                    fill_alpha,
                    *edgecolor,
                    (*edgewidth as f32) * scale,
                    *alpha,
                    true,
                    Some(clip_mask),
                );
            }
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            if let (Some((px, py)), Some((rx_px_pt, _)), Some((_, ry_px_pt))) = (
                mapper.map_point_px(*cx, *cy),
                mapper.map_point_px(*cx + *radius, *cy),
                mapper.map_point_px(*cx, *cy + *radius),
            ) {
                let rx = (rx_px_pt - px).abs();
                let ry = (ry_px_pt - py).abs();
                if let Some(path) = build_ellipse_path(px, py, rx, ry) {
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                    if fill_alpha > 0.0 {
                        let paint = solid_paint(*facecolor, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let paint = solid_paint(*ec, *alpha, true);
                            let stroke = Stroke {
                                width: (*edgewidth as f32) * scale,
                                ..Stroke::default()
                            };
                            pixmap.stroke_path(
                                &path,
                                &paint,
                                &stroke,
                                Transform::identity(),
                                Some(clip_mask),
                            );
                        }
                    }
                }
            }
        }
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let mapped: Vec<(f32, f32)> = points
                .iter()
                .filter_map(|&[px, py]| mapper.map_point_px(px, py))
                .collect();
            if mapped.len() >= 3 {
                let mut pb = PathBuilder::new();
                pb.move_to(mapped[0].0, mapped[0].1);
                for &(mx, my) in &mapped[1..] {
                    pb.line_to(mx, my);
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                    if fill_alpha > 0.0 {
                        let paint = solid_paint(*facecolor, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let paint = solid_paint(*ec, *alpha, true);
                            let stroke = Stroke {
                                width: (*edgewidth as f32) * scale,
                                line_join: LineJoin::Round,
                                ..Stroke::default()
                            };
                            pixmap.stroke_path(
                                &path,
                                &paint,
                                &stroke,
                                Transform::identity(),
                                Some(clip_mask),
                            );
                        }
                    }
                }
            }
        }
        PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            linewidth,
            head_length,
            head_width,
            font_size,
            clip_text,
            clip_ha,
            clip_va,
            clip_pad_pt,
            clip_rotation_deg,
            clip_bold,
            clip_italic,
            clip_linespacing,
            ..
        } => {
            if let (Some((tx, ty)), Some((sx_pt, sy_pt))) = (
                mapper.map_point_pt(*x, *y),
                mapper.map_point_pt(xytext[0], xytext[1]),
            ) {
                let dx = tx - sx_pt;
                let dy = ty - sy_pt;
                let len = dx.hypot(dy);
                let has_shaft = *linewidth > 0.0;
                let lw = linewidth.max(0.6);
                if len > 1e-3 && len.is_finite() && color.a > 0.0 {
                    let ux = dx / len;
                    let uy = dy / len;
                    let perp_x = -uy;
                    let perp_y = ux;
                    let hl = if has_shaft {
                        head_length.max(2.0).min(len * 0.7)
                    } else {
                        head_length.max(2.0)
                    };
                    let hw = 0.5 * head_width.max(1.5);
                    let shaft_x = tx - ux * hl;
                    let shaft_y = ty - uy * hl;

                    let (mut csx, mut csy) = (sx_pt, sy_pt);
                    if has_shaft
                        && let Some(ctext) = clip_text
                            .as_deref()
                            .or(text.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        let eff_ha = clip_ha.unwrap_or_else(|| {
                            if clip_text.is_none() {
                                if dx > 2.0 {
                                    TextAlign::Right
                                } else if dx < -2.0 {
                                    TextAlign::Left
                                } else {
                                    TextAlign::Center
                                }
                            } else {
                                TextAlign::Left
                            }
                        });
                        let eff_va = clip_va.unwrap_or(TextVAlign::Center);
                        let eff_pad = clip_pad_pt.map(|p| p + 1.5).unwrap_or(2.5);
                        let font_stack = theme.font_family_stack();
                        let (nx, ny) = clip_arrow_tail_to_text_bbox_styled_for_mode(
                            sx_pt,
                            sy_pt,
                            tx,
                            ty,
                            ctext,
                            font_size.unwrap_or(theme.font_size),
                            *clip_bold,
                            *clip_italic,
                            *clip_linespacing,
                            clip_rotation_deg.unwrap_or(0.0),
                            eff_ha,
                            eff_va,
                            eff_pad,
                            font_stack.as_ref(),
                            crate::text::active_wgpu_text_mode().into(),
                        );
                        let max_move = (len - hl).max(0.0);
                        if (nx - sx_pt).hypot(ny - sy_pt) < max_move {
                            csx = nx;
                            csy = ny;
                        } else {
                            csx = shaft_x;
                            csy = shaft_y;
                        }
                    }

                    if has_shaft && (shaft_x - csx).hypot(shaft_y - csy) > 0.25 {
                        let stroke = Stroke {
                            width: (lw as f32) * scale,
                            line_cap: LineCap::Round,
                            ..Stroke::default()
                        };
                        stroke_segment(
                            pixmap,
                            (csx * sx) as f32,
                            (csy * sy) as f32,
                            (shaft_x * sx) as f32,
                            (shaft_y * sy) as f32,
                            *color,
                            1.0,
                            &stroke,
                            Some(clip_mask),
                        );
                    }

                    let bx1 = shaft_x + perp_x * hw;
                    let by1 = shaft_y + perp_y * hw;
                    let bx2 = shaft_x - perp_x * hw;
                    let by2 = shaft_y - perp_y * hw;
                    let mut pb = PathBuilder::new();
                    pb.move_to((tx * sx) as f32, (ty * sy) as f32);
                    pb.line_to((bx1 * sx) as f32, (by1 * sy) as f32);
                    pb.line_to((bx2 * sx) as f32, (by2 * sy) as f32);
                    pb.close();
                    if let Some(path) = pb.finish() {
                        let paint = solid_paint(*color, 1.0, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }

                if let Some(lbl) = text.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    let align = if dx > 2.0 {
                        TextAlign::Right
                    } else if dx < -2.0 {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };
                    let (ox, oy) = if len > 1e-3 {
                        (-2.5 * dx / len, -2.5 * dy / len)
                    } else {
                        (0.0, 0.0)
                    };
                    let arrow_label = TextLabel {
                        text: lbl.to_string(),
                        x_pt: sx_pt + ox,
                        y_pt: sy_pt + oy,
                        font_size_pt: font_size.unwrap_or(theme.font_size),
                        weight: FontWeight::Normal,
                        color: *color,
                        align,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    };
                    let w = pixmap.width();
                    let h = pixmap.height();
                    crate::text::composite_labels_premul_with_family(
                        pixmap.data_mut(),
                        w,
                        h,
                        &[arrow_label],
                        dpi,
                        font_stack,
                        Some(clip_mask.data()),
                    )?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_shape_patches_direct(
    pixmap: &mut Pixmap,
    patches: &[PatchSpec],
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    for patch in patches {
        if patch.zorder().is_some() || patch.is_reference() {
            continue;
        }
        render_single_shape_patch_direct(
            pixmap, patch, mapper, theme, sx, sy, scale, dpi, font_stack, clip_mask,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_axes_series_and_patches_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) -> Result<(), WgpuError> {
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();

    // 1. Default-zorder reference patches drawn behind series (unless bg raster promotes HLine/VLine)
    for patch in &ax.patches {
        if patch.zorder().is_some() {
            continue;
        }
        let draw_underlay = if max_bg_raster_z.is_some() {
            matches!(patch, PatchSpec::HSpan { .. } | PatchSpec::VSpan { .. })
        } else {
            patch.is_reference()
        };
        if draw_underlay {
            render_single_ref_patch_direct(pixmap, patch, mapper, theme, sx, sy, scale, clip_mask);
        }
    }

    // 2. Interleaved series + explicit-zorder ref/shape patches (+ bg-raster default HLine/VLine)
    let mut items: Vec<(i32, u8, usize)> = Vec::with_capacity(ax.series.len() + ax.patches.len());
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, patch) in ax.patches.iter().enumerate() {
        if let Some(z) = patch.zorder() {
            let kind = if patch.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        } else if let Some(bg_z) = max_bg_raster_z
            && matches!(patch, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
        {
            items.push((bg_z, 2, j));
        }
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));

    for (_, kind, idx) in items {
        match kind {
            1 => {
                render_single_series_direct(
                    pixmap,
                    spec,
                    &ax.series[idx],
                    mapper,
                    theme,
                    scale,
                    clip_box_px,
                    clip_mask,
                    decimate_lines,
                )?;
            }
            3 => {
                render_single_shape_patch_direct(
                    pixmap,
                    &ax.patches[idx],
                    mapper,
                    theme,
                    sx,
                    sy,
                    scale,
                    dpi,
                    font_stack,
                    clip_mask,
                )?;
            }
            _ => {
                render_single_ref_patch_direct(
                    pixmap,
                    &ax.patches[idx],
                    mapper,
                    theme,
                    sx,
                    sy,
                    scale,
                    clip_mask,
                );
            }
        }
    }

    // 3. Default-zorder shape patches drawn on top of series
    render_shape_patches_direct(
        pixmap,
        &ax.patches,
        mapper,
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack,
        clip_mask,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_single_annotation_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ann: &AnnotationSpec,
    px: f64,
    py: f64,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return Ok(());
    }
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let col = ann.color.unwrap_or(theme.label_color);
    let rot = if ann.rotation_deg.abs() > 1e-6 && ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_LINESPACING);
    let cy = valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
    let theme_font_stack = theme.font_family_stack();

    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        // Flush earlier labels onto pixmap so opaque/semi-transparent annotation boxes
        // strictly occlude previously painted text in painter's order.
        flush_labels_to_pixmap(pixmap, labels, dpi, font_stack)?;

        let (tw, th) = measure_text_size_for_mode_styled(
            &ann.text,
            fs,
            matches!(ann.font_weight, FontWeight::Bold),
            ann.italic,
            ls,
            theme_font_stack.as_ref(),
            crate::text::active_wgpu_text_mode().into(),
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad >= 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let rx = match ann.align {
            TextAlign::Left => px - pad,
            TextAlign::Center => px - 0.5 * tw - pad,
            TextAlign::Right => px - tw - pad,
        };
        let ry = cy - 0.5 * th - pad;
        let rw = tw + 2.0 * pad;
        let rh = th + 2.0 * pad;
        let corner_r_pt = match ann.bbox_radius_pt.filter(|v| v.is_finite() && *v >= 0.0) {
            None => 1.5_f64.min(0.5 * rw.min(rh)),
            Some(r) => r.min(0.5 * rw.min(rh)),
        };
        if let Some(path) = build_rounded_rect_path(
            (rx * sx) as f32,
            (ry * sy) as f32,
            (rw * sx) as f32,
            (rh * sy) as f32,
            (corner_r_pt as f32) * scale,
        ) {
            let ts = if rot != 0.0 {
                Transform::from_rotate_at(rot as f32, (px * sx) as f32, (py * sy) as f32)
            } else {
                Transform::identity()
            };
            if let Some(fc) = ann.bbox_facecolor
                && fc.a > 0.0
            {
                let paint = solid_paint(fc, 1.0, true);
                pixmap.fill_path(&path, &paint, FillRule::Winding, ts, None);
            }
            let bbox_lw = ann
                .bbox_linewidth
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| theme.axes_linewidth.max(0.6));
            if let Some(ec) = ann.bbox_edgecolor
                && ec.a > 0.0
                && bbox_lw > 0.0
            {
                let paint = solid_paint(ec, 1.0, true);
                let stroke = Stroke {
                    width: (bbox_lw as f32) * scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, ts, None);
            }
        }
    }

    // Rotate both plain text and rich mathtext around the exact same anchor pivot (px, py)
    // as the bbox so rotated non-center-valign labels stay strictly inside their box.
    let (label_x, label_y) = if rot != 0.0 && (cy - py).abs() > 1e-6 {
        let (sin_t, cos_t) = rot.to_radians().sin_cos();
        let dy = cy - py;
        (px - dy * sin_t, py + dy * cos_t)
    } else {
        (px, cy)
    };

    labels.push(TextLabel {
        text: ann.text.clone(),
        x_pt: label_x,
        y_pt: label_y,
        font_size_pt: fs,
        weight: ann.font_weight,
        color: col,
        align: ann.align,
        rotation_deg: rot,
        border_color: ann.border_color,
        border_width_pt: if ann.border_width.is_finite() && ann.border_width > 0.0 {
            ann.border_width
        } else {
            0.0
        },
        bbox: None,
        linespacing: ann.linespacing,
        italic: ann.italic,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_axes_annotations_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    invert_x: bool,
    invert_y: bool,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if ax.annotations.is_empty() {
        return Ok(());
    }
    let mapper = DirectMapper::new(
        al.plot_box,
        x_bounds,
        y_bounds,
        xscale,
        yscale,
        invert_x,
        invert_y,
        &ax.config.color_norm,
        sx,
        sy,
    );
    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            mapper.map_point_pt(ann.x, ann.y)
        };
        if let Some((px, py)) = pos {
            render_single_annotation_direct(
                pixmap, labels, ann, px, py, theme, sx, sy, scale, dpi, font_stack,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_twin_chrome_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    host_ax: &AxesSpec,
    al: &AxesLayout,
    twin: &AxesSpec,
    tl: &TwinAxisLayout,
    kind: TwinKind,
    theme: &Theme,
    host_left_drawn: bool,
    host_right_drawn: bool,
    host_top_drawn: bool,
    host_bottom_drawn: bool,
    sx: f64,
    sy: f64,
    scale: f32,
) {
    let pb = al.plot_box;
    match kind {
        TwinKind::TwinX => {
            let twin_mapper = DirectMapper::new(
                pb,
                al.x_bounds,
                tl.bounds,
                &host_ax.config.xscale,
                &twin.config.yscale,
                host_ax.config.invert_x,
                twin.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            );
            let side = tl.side.unwrap_or(Side::Right);
            let is_left = side == Side::Left;
            let default_x = if is_left { pb.x } else { pb.right() };
            let spine_x = tl
                .spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord(pb, side, &twin.config.spine_offsets));
            let is_offset = (spine_x - default_x).abs() > 1e-6;
            let draw_spine = twin
                .config
                .spines
                .map(|s| if is_left { s.left } else { s.right })
                .unwrap_or(true);
            let host_drew_same = if is_left {
                host_left_drawn
            } else {
                host_right_drawn
            };
            let side_spine_ov = if is_left {
                twin.config.spine_color_left
            } else {
                twin.config.spine_color_right
            };
            let spine_col = side_spine_ov
                .or(twin.config.y_color)
                .unwrap_or(theme.axes_edgecolor);
            if draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || twin.config.y_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0
            {
                let st = Stroke {
                    width: (theme.axes_linewidth as f32) * scale,
                    line_cap: LineCap::Square,
                    ..Stroke::default()
                };
                stroke_segment(
                    pixmap,
                    (spine_x * sx) as f32,
                    (pb.y * sy) as f32,
                    (spine_x * sx) as f32,
                    (pb.bottom() * sy) as f32,
                    spine_col,
                    1.0,
                    &st,
                    None,
                );
            }

            let tick_col = twin
                .config
                .tick_color_y
                .or(twin.config.y_color)
                .unwrap_or(theme.tick_color);
            let minor_tick_col = twin.config.tick_minor_color_y.unwrap_or(tick_col);
            let tick_label_col = twin
                .config
                .tick_label_color_y
                .or(twin.config.y_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = twin.config.tick_dir_y.unwrap_or(theme.tick_direction);
            let major_len = twin
                .config
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = twin
                .config
                .ytick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len =
                if let Some(v) = twin.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
                    v.max(0.0)
                } else if twin.config.ytick_len_pt.is_some() {
                    major_len * 0.6
                } else {
                    theme.tick_minor_size
                };
            let minor_w = if twin.config.ytick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = twin
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let positive_outward = !is_left;

            if major_len > 0.0 && major_w > 0.0 && tick_col.a > 0.0 {
                let (x1, x2) = tick_endpoints(spine_x, major_len, tick_dir, positive_outward);
                let x1_px = (x1 * sx) as f32;
                let x2_px = (x2 * sx) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for t in &tl.ticks.major {
                    let py_pt = twin_mapper.map_y_pt(t.value);
                    if !py_pt.is_finite() || py_pt < pb.y - 0.5 || py_pt > pb.bottom() + 0.5 {
                        continue;
                    }
                    let py = (py_pt * sy) as f32;
                    tpb.move_to(x1_px, py);
                    tpb.line_to(x2_px, py);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (major_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            for t in &tl.ticks.major {
                let py_pt = twin_mapper.map_y_pt(t.value);
                if !py_pt.is_finite()
                    || py_pt < pb.y - 0.5
                    || py_pt > pb.bottom() + 0.5
                    || t.label.is_empty()
                {
                    continue;
                }
                let (label_x, align) = if is_left {
                    (spine_x - tick_out - theme.tick_major_pad, TextAlign::Right)
                } else {
                    (spine_x + tick_out + theme.tick_major_pad, TextAlign::Left)
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: tick_fs,
                    weight: FontWeight::Normal,
                    color: tick_label_col,
                    align,
                    rotation_deg: twin.config.tick_rotation_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }

            if twin
                .config
                .minor_ticks_y
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
                && minor_tick_col.a > 0.0
            {
                let (x1, x2) = tick_endpoints(spine_x, minor_len, tick_dir, positive_outward);
                let x1_px = (x1 * sx) as f32;
                let x2_px = (x2 * sx) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for &mv in &tl.ticks.minor {
                    let py_pt = twin_mapper.map_y_pt(mv);
                    if !py_pt.is_finite() || py_pt < pb.y - 0.5 || py_pt > pb.bottom() + 0.5 {
                        continue;
                    }
                    let py = (py_pt * sy) as f32;
                    tpb.move_to(x1_px, py);
                    tpb.line_to(x2_px, py);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(minor_tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (minor_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            if let Some(lbl) = &tl.label {
                push_positioned_label(labels, lbl);
            }
        }
        TwinKind::TwinY => {
            let twin_mapper = DirectMapper::new(
                pb,
                tl.bounds,
                al.y_bounds,
                &twin.config.xscale,
                &host_ax.config.yscale,
                twin.config.invert_x,
                host_ax.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            );
            let side = tl.side.unwrap_or(Side::Top);
            let is_bottom = side == Side::Bottom;
            let default_y = if is_bottom { pb.bottom() } else { pb.y };
            let spine_y = tl
                .spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord(pb, side, &twin.config.spine_offsets));
            let is_offset = (spine_y - default_y).abs() > 1e-6;
            let draw_spine = twin
                .config
                .spines
                .map(|s| if is_bottom { s.bottom } else { s.top })
                .unwrap_or(true);
            let host_drew_same = if is_bottom {
                host_bottom_drawn
            } else {
                host_top_drawn
            };
            let side_spine_ov = if is_bottom {
                twin.config.spine_color_bottom
            } else {
                twin.config.spine_color_top
            };
            let spine_col = side_spine_ov
                .or(twin.config.x_color)
                .unwrap_or(theme.axes_edgecolor);
            if draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || twin.config.x_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0
            {
                let st = Stroke {
                    width: (theme.axes_linewidth as f32) * scale,
                    line_cap: LineCap::Square,
                    ..Stroke::default()
                };
                stroke_segment(
                    pixmap,
                    (pb.x * sx) as f32,
                    (spine_y * sy) as f32,
                    (pb.right() * sx) as f32,
                    (spine_y * sy) as f32,
                    spine_col,
                    1.0,
                    &st,
                    None,
                );
            }

            let tick_col = twin
                .config
                .tick_color_x
                .or(twin.config.x_color)
                .unwrap_or(theme.tick_color);
            let minor_tick_col = twin.config.tick_minor_color_x.unwrap_or(tick_col);
            let tick_label_col = twin
                .config
                .tick_label_color_x
                .or(twin.config.x_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = twin.config.tick_dir_x.unwrap_or(theme.tick_direction);
            let major_len = twin
                .config
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = twin
                .config
                .xtick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len =
                if let Some(v) = twin.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
                    v.max(0.0)
                } else if twin.config.xtick_len_pt.is_some() {
                    major_len * 0.6
                } else {
                    theme.tick_minor_size
                };
            let minor_w = if twin.config.xtick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = twin
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let positive_outward = is_bottom;

            if major_len > 0.0 && major_w > 0.0 && tick_col.a > 0.0 {
                let (y1, y2) = tick_endpoints(spine_y, major_len, tick_dir, positive_outward);
                let y1_px = (y1 * sy) as f32;
                let y2_px = (y2 * sy) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for t in &tl.ticks.major {
                    let px_pt = twin_mapper.map_x_pt(t.value);
                    if !px_pt.is_finite() || px_pt < pb.x - 0.5 || px_pt > pb.right() + 0.5 {
                        continue;
                    }
                    let px = (px_pt * sx) as f32;
                    tpb.move_to(px, y1_px);
                    tpb.line_to(px, y2_px);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (major_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            for t in &tl.ticks.major {
                let px_pt = twin_mapper.map_x_pt(t.value);
                if !px_pt.is_finite()
                    || px_pt < pb.x - 0.5
                    || px_pt > pb.right() + 0.5
                    || t.label.is_empty()
                {
                    continue;
                }
                let (_, th) = estimate_text_size(&t.label, tick_fs, false);
                let anchor_y = if is_bottom {
                    spine_y + tick_out + theme.tick_major_pad + 0.5 * th
                } else {
                    spine_y - tick_out - theme.tick_major_pad - 0.5 * th
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: anchor_y,
                    font_size_pt: tick_fs,
                    weight: FontWeight::Normal,
                    color: tick_label_col,
                    align: TextAlign::Center,
                    rotation_deg: twin.config.tick_rotation_x,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }

            if twin
                .config
                .minor_ticks_x
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
                && minor_tick_col.a > 0.0
            {
                let (y1, y2) = tick_endpoints(spine_y, minor_len, tick_dir, positive_outward);
                let y1_px = (y1 * sy) as f32;
                let y2_px = (y2 * sy) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for &mv in &tl.ticks.minor {
                    let px_pt = twin_mapper.map_x_pt(mv);
                    if !px_pt.is_finite() || px_pt < pb.x - 0.5 || px_pt > pb.right() + 0.5 {
                        continue;
                    }
                    let px = (px_pt * sx) as f32;
                    tpb.move_to(px, y1_px);
                    tpb.line_to(px, y2_px);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(minor_tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (minor_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            if let Some(lbl) = &tl.label {
                push_positioned_label(labels, lbl);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_styled_positioned_label_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    t: &PositionedText,
    bg: Color,
    theme: &Theme,
    border: bool,
    bbox: bool,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if t.text.is_empty() {
        return Ok(());
    }
    if bbox {
        flush_labels_to_pixmap(pixmap, labels, dpi, font_stack)?;
        let theme_font_stack = theme.font_family_stack();
        let (tw, th) = measure_text_size_for_mode_styled(
            &t.text,
            t.font_size,
            t.weight == FontWeight::Bold,
            false,
            DEFAULT_LINESPACING,
            theme_font_stack.as_ref(),
            crate::text::active_wgpu_text_mode().into(),
        );
        let pad_x = 3.0;
        let pad_y = 1.8;
        let bx = match t.align {
            TextAlign::Left => t.x - pad_x,
            TextAlign::Center => t.x - 0.5 * tw - pad_x,
            TextAlign::Right => t.x - tw - pad_x,
        };
        let by = t.y - 0.5 * th - pad_y;
        let bw = tw + 2.0 * pad_x;
        let bh = th + 2.0 * pad_y;
        if let Some(path) = build_rounded_rect_path(
            (bx * sx) as f32,
            (by * sy) as f32,
            (bw * sx) as f32,
            (bh * sy) as f32,
            1.5 * scale,
        ) {
            let paint = solid_paint(bg, 0.92, true);
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            if theme.axes_edgecolor.a > 0.0 {
                let stroke_paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                let stroke = Stroke {
                    width: 0.5 * scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);
            }
        }
    }
    labels.push(TextLabel {
        text: t.text.clone(),
        x_pt: t.x,
        y_pt: t.y,
        font_size_pt: t.font_size,
        weight: t.weight,
        color: t.color,
        align: t.align,
        rotation_deg: t.rotation_deg,
        border_color: if border { Some(bg) } else { None },
        border_width_pt: if border { 2.5 } else { 0.0 },
        bbox: None,
        linespacing: None,
        italic: false,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_axes_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    decimate_lines: bool,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let pb_x_px = (pb.x * sx) as f32;
    let pb_y_px = (pb.y * sy) as f32;
    let pb_w_px = (pb.width * sx) as f32;
    let pb_h_px = (pb.height * sy) as f32;
    let clip_box_px = (pb_x_px, pb_y_px, pb_x_px + pb_w_px, pb_y_px + pb_h_px);

    let mapper = DirectMapper::new(
        pb,
        al.x_bounds,
        al.y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        &ax.config.color_norm,
        sx,
        sy,
    );

    // 1. Axes background rect
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0
        && let Some(rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px)
    {
        let paint = solid_paint(bg, 1.0, false);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }

    // Build single rectangular clip mask for this axes plot_box (reused across axes!)
    clip_mask.data_mut().fill(0);
    if let Some(clip_rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px) {
        let clip_path = PathBuilder::from_rect(clip_rect);
        clip_mask.fill_path(&clip_path, FillRule::Winding, true, Transform::identity());
    }

    // 2. Gridlines (minor + major) inside clip_mask (per-axis X/Y style support)
    let show_grid_x = ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.grid_y.unwrap_or(theme.axes_grid);
    let show_minor_grid_x = al.grid_minor_x;
    let show_minor_grid_y = al.grid_minor_y;
    let eff_grid_ls_base = al
        .grid_linestyle
        .or(ax.config.grid_linestyle)
        .unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = al
        .grid_linewidth
        .or(ax.config.grid_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = al
        .grid_alpha
        .or(ax.config.grid_alpha)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = al
        .grid_linestyle_x
        .or(ax.config.grid_linestyle_x)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_x = al
        .grid_linewidth_x
        .or(ax.config.grid_linewidth_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x_val = al
        .grid_alpha_x
        .or(ax.config.grid_alpha_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = al
        .grid_color_x
        .or(ax.config.grid_color_x)
        .unwrap_or(eff_grid_color_base);

    let grid_ls_y = al
        .grid_linestyle_y
        .or(ax.config.grid_linestyle_y)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_y = al
        .grid_linewidth_y
        .or(ax.config.grid_linewidth_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y_val = al
        .grid_alpha_y
        .or(ax.config.grid_alpha_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = al
        .grid_color_y
        .or(ax.config.grid_color_y)
        .unwrap_or(eff_grid_color_base);

    if show_minor_grid_x
        && grid_ls_x != LineStyle::None
        && grid_alpha_x_val > 0.0
        && grid_lw_x > 0.0
    {
        let grid_alpha = (grid_color_x.a * grid_alpha_x_val).clamp(0.0, 1.0);
        let minor_alpha = (grid_alpha * 0.45).clamp(0.0, 1.0);
        let minor_lw = (grid_lw_x * 0.75).max(0.25);
        if minor_alpha > 0.0 {
            let mut mpb = PathBuilder::new();
            let mut has_minor = false;
            for &mv in &al.x_ticks.minor {
                let x_pt = mapper.map_x_pt(mv);
                if x_pt.is_finite() && x_pt >= pb.x - 0.5 && x_pt <= pb.right() + 0.5 {
                    let px = (x_pt * sx) as f32;
                    mpb.move_to(px, pb_y_px);
                    mpb.line_to(px, pb_y_px + pb_h_px);
                    has_minor = true;
                }
            }
            if has_minor && let Some(path) = mpb.finish() {
                let mut gc = grid_color_x;
                gc.a = minor_alpha;
                let paint = solid_paint(gc, 1.0, true);
                let stroke = make_stroke(
                    (minor_lw as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    grid_ls_x,
                    minor_lw,
                    scale,
                );
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
    if show_minor_grid_y
        && grid_ls_y != LineStyle::None
        && grid_alpha_y_val > 0.0
        && grid_lw_y > 0.0
    {
        let grid_alpha = (grid_color_y.a * grid_alpha_y_val).clamp(0.0, 1.0);
        let minor_alpha = (grid_alpha * 0.45).clamp(0.0, 1.0);
        let minor_lw = (grid_lw_y * 0.75).max(0.25);
        if minor_alpha > 0.0 {
            let mut mpb = PathBuilder::new();
            let mut has_minor = false;
            for &mv in &al.y_ticks.minor {
                let y_pt = mapper.map_y_pt(mv);
                if y_pt.is_finite() && y_pt >= pb.y - 0.5 && y_pt <= pb.bottom() + 0.5 {
                    let py = (y_pt * sy) as f32;
                    mpb.move_to(pb_x_px, py);
                    mpb.line_to(pb_x_px + pb_w_px, py);
                    has_minor = true;
                }
            }
            if has_minor && let Some(path) = mpb.finish() {
                let mut gc = grid_color_y;
                gc.a = minor_alpha;
                let paint = solid_paint(gc, 1.0, true);
                let stroke = make_stroke(
                    (minor_lw as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    grid_ls_y,
                    minor_lw,
                    scale,
                );
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
    if show_grid_x && grid_ls_x != LineStyle::None && grid_alpha_x_val > 0.0 && grid_lw_x > 0.0 {
        let grid_alpha = (grid_color_x.a * grid_alpha_x_val).clamp(0.0, 1.0);
        if grid_alpha > 0.0 {
            let mut gpb = PathBuilder::new();
            let mut has_major = false;
            for t in &al.x_ticks.major {
                let x_pt = mapper.map_x_pt(t.value);
                if x_pt.is_finite() && x_pt >= pb.x - 0.5 && x_pt <= pb.right() + 0.5 {
                    let px = (x_pt * sx) as f32;
                    gpb.move_to(px, pb_y_px);
                    gpb.line_to(px, pb_y_px + pb_h_px);
                    has_major = true;
                }
            }
            if has_major && let Some(path) = gpb.finish() {
                let mut gc = grid_color_x;
                gc.a = grid_alpha;
                let paint = solid_paint(gc, 1.0, true);
                let stroke = make_stroke(
                    (grid_lw_x as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    grid_ls_x,
                    grid_lw_x,
                    scale,
                );
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
    if show_grid_y && grid_ls_y != LineStyle::None && grid_alpha_y_val > 0.0 && grid_lw_y > 0.0 {
        let grid_alpha = (grid_color_y.a * grid_alpha_y_val).clamp(0.0, 1.0);
        if grid_alpha > 0.0 {
            let mut gpb = PathBuilder::new();
            let mut has_major = false;
            for t in &al.y_ticks.major {
                let y_pt = mapper.map_y_pt(t.value);
                if y_pt.is_finite() && y_pt >= pb.y - 0.5 && y_pt <= pb.bottom() + 0.5 {
                    let py = (y_pt * sy) as f32;
                    gpb.move_to(pb_x_px, py);
                    gpb.line_to(pb_x_px + pb_w_px, py);
                    has_major = true;
                }
            }
            if has_major && let Some(path) = gpb.finish() {
                let mut gc = grid_color_y;
                gc.a = grid_alpha;
                let paint = solid_paint(gc, 1.0, true);
                let stroke = make_stroke(
                    (grid_lw_y as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    grid_ls_y,
                    grid_lw_y,
                    scale,
                );
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }

    // 3. Host series + patches + twin_x/twin_y/extra_twins series & patches inside clip_mask
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
    render_axes_series_and_patches_direct(
        pixmap,
        spec,
        ax,
        &mapper,
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack,
        clip_box_px,
        clip_mask,
        decimate_lines,
    )?;

    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = DirectMapper::new(
            pb,
            al.x_bounds,
            tx_layout.bounds,
            &ax.config.xscale,
            &tx.config.yscale,
            ax.config.invert_x,
            tx.config.invert_y,
            &tx.config.color_norm,
            sx,
            sy,
        );
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            tx,
            &twin_mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = DirectMapper::new(
            pb,
            ty_layout.bounds,
            al.y_bounds,
            &ty.config.xscale,
            &ax.config.yscale,
            ty.config.invert_x,
            ax.config.invert_y,
            &ty.config.color_norm,
            sx,
            sy,
        );
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            ty,
            &twin_mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let twin_mapper = match kind {
            TwinKind::TwinX => DirectMapper::new(
                pb,
                al.x_bounds,
                tl.bounds,
                &ax.config.xscale,
                &twin.config.yscale,
                ax.config.invert_x,
                twin.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            ),
            TwinKind::TwinY => DirectMapper::new(
                pb,
                tl.bounds,
                al.y_bounds,
                &twin.config.xscale,
                &ax.config.yscale,
                twin.config.invert_x,
                ax.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            ),
        };
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            twin,
            &twin_mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }

    // 4. Spines (exact parity with plotato-export-svg, including twin_x/twin_y defaults)
    let spines = ax.config.spines.unwrap_or(theme.axes_spines);
    let twin_x_on_default_right = has_twin_x
        && al.twin_x.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Right) == Side::Right
                && tl
                    .spine_pos_pt
                    .is_none_or(|p| (p - pb.right()).abs() <= 1e-6)
        });
    let twin_y_on_default_top = has_twin_y
        && al.twin_y.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Top) == Side::Top
                && tl.spine_pos_pt.is_none_or(|p| (p - pb.y).abs() <= 1e-6)
        });
    let draw_right = spines.right
        || (twin_x_on_default_right
            && ax
                .twin_x
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.right)
                .unwrap_or(true));
    let draw_top = spines.top
        || (twin_y_on_default_top
            && ax
                .twin_y
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.top)
                .unwrap_or(true));
    let x_sb = al.spine_x_bounds.or(ax.config.x_bounds);
    let y_sb = al.spine_y_bounds.or(ax.config.y_bounds);
    let (sx0, sx1) = if let Some((bx0, bx1)) = x_sb {
        let mx0 = mapper.map_x_pt(bx0);
        let mx1 = mapper.map_x_pt(bx1);
        if mx0.is_finite() && mx1.is_finite() {
            (
                mx0.min(mx1).clamp(pb.x, pb.right()),
                mx0.max(mx1).clamp(pb.x, pb.right()),
            )
        } else {
            (pb.x, pb.right())
        }
    } else {
        (pb.x, pb.right())
    };
    let (sy0, sy1) = if let Some((by0, by1)) = y_sb {
        let my0 = mapper.map_y_pt(by0);
        let my1 = mapper.map_y_pt(by1);
        if my0.is_finite() && my1.is_finite() {
            (
                my0.min(my1).clamp(pb.y, pb.bottom()),
                my0.max(my1).clamp(pb.y, pb.bottom()),
            )
        } else {
            (pb.y, pb.bottom())
        }
    } else {
        (pb.y, pb.bottom())
    };

    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = mapper.map_y_pt(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = mapper.map_x_pt(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let edge_col = theme.axes_edgecolor;
    let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
    let raw_spine_lw = al
        .spine_linewidth
        .or(ax.config.spine_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.axes_linewidth);
    let resolve_side_lw = |side_ov: Option<f64>| -> f64 {
        let raw = side_ov
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(raw_spine_lw);
        if raw.is_finite() && raw > 0.0 {
            raw.min(max_spine_lw)
        } else {
            0.0
        }
    };
    let lw_left = resolve_side_lw(al.spine_lw_left.or(ax.config.spine_lw_left));
    let lw_right = resolve_side_lw(al.spine_lw_right.or(ax.config.spine_lw_right));
    let lw_bottom = resolve_side_lw(al.spine_lw_bottom.or(ax.config.spine_lw_bottom));
    let lw_top = resolve_side_lw(al.spine_lw_top.or(ax.config.spine_lw_top));
    let all_spines_col = if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
        ax.config.x_color
    } else {
        None
    };
    let x_edge_col = ax.config.x_color.unwrap_or(edge_col);
    let y_edge_col = ax.config.y_color.unwrap_or(edge_col);
    let x_tick_col = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_col = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_minor_tick_col = ax.config.tick_minor_color_x.unwrap_or(x_tick_col);
    let y_minor_tick_col = ax.config.tick_minor_color_y.unwrap_or(y_tick_col);
    let x_tick_label_col = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_label_col = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let y_on_right = al.y_tick_loc == Some(Side::Right);

    let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let left_spine_x = if has_left_offset {
        resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
    } else if y_spine_centered {
        y_spine_x
    } else {
        pb.x
    };
    let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);
    let bottom_spine_y = if has_bottom_offset {
        resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
    } else if x_spine_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);

    {
        let make_spine_stroke = |w: f64| Stroke {
            width: (w as f32) * scale,
            line_cap: LineCap::Square,
            ..Stroke::default()
        };
        let left_c = ax.config.spine_color_left.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if y_on_right { edge_col } else { y_edge_col })
        });
        let right_c = ax.config.spine_color_right.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if y_on_right { y_edge_col } else { edge_col })
        });
        let bottom_c = ax.config.spine_color_bottom.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if x_on_top { edge_col } else { x_edge_col })
        });
        let top_c = ax.config.spine_color_top.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if x_on_top { x_edge_col } else { edge_col })
        });

        if sy1 > sy0 && lw_left > 0.0 {
            let st = make_spine_stroke(lw_left);
            if y_spine_centered && !has_left_offset {
                let c = ax.config.spine_color_left.unwrap_or(y_edge_col);
                if spines.left && c.a > 0.0 {
                    stroke_segment(
                        pixmap,
                        (y_spine_x * sx) as f32,
                        (sy0 * sy) as f32,
                        (y_spine_x * sx) as f32,
                        (sy1 * sy) as f32,
                        c,
                        1.0,
                        &st,
                        None,
                    );
                }
            } else if spines.left && left_c.a > 0.0 {
                stroke_segment(
                    pixmap,
                    (left_spine_x * sx) as f32,
                    (sy0 * sy) as f32,
                    (left_spine_x * sx) as f32,
                    (sy1 * sy) as f32,
                    left_c,
                    1.0,
                    &st,
                    None,
                );
            }
        }
        if sx1 > sx0 {
            if lw_bottom > 0.0 {
                let st = make_spine_stroke(lw_bottom);
                if x_spine_centered && !has_bottom_offset {
                    let c = ax.config.spine_color_bottom.unwrap_or(x_edge_col);
                    if spines.bottom && c.a > 0.0 {
                        stroke_segment(
                            pixmap,
                            (sx0 * sx) as f32,
                            (x_spine_y * sy) as f32,
                            (sx1 * sx) as f32,
                            (x_spine_y * sy) as f32,
                            c,
                            1.0,
                            &st,
                            None,
                        );
                    }
                } else if spines.bottom && bottom_c.a > 0.0 {
                    stroke_segment(
                        pixmap,
                        (sx0 * sx) as f32,
                        (bottom_spine_y * sy) as f32,
                        (sx1 * sx) as f32,
                        (bottom_spine_y * sy) as f32,
                        bottom_c,
                        1.0,
                        &st,
                        None,
                    );
                }
            }
            if draw_top && lw_top > 0.0 && top_c.a > 0.0 {
                let st = make_spine_stroke(lw_top);
                stroke_segment(
                    pixmap,
                    (sx0 * sx) as f32,
                    (top_spine_y * sy) as f32,
                    (sx1 * sx) as f32,
                    (top_spine_y * sy) as f32,
                    top_c,
                    1.0,
                    &st,
                    None,
                );
            }
        }
        if sy1 > sy0 && draw_right && lw_right > 0.0 && right_c.a > 0.0 {
            let st = make_spine_stroke(lw_right);
            stroke_segment(
                pixmap,
                (right_spine_x * sx) as f32,
                (sy0 * sy) as f32,
                (right_spine_x * sx) as f32,
                (sy1 * sy) as f32,
                right_c,
                1.0,
                &st,
                None,
            );
        }
    }

    // 5. Major & minor ticks + tick labels
    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = al.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = al.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        al.xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        al.ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = al
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = al
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);

    let x_major_pt: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x_pt(t.value))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_major_pt: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y_pt(t.value))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_pt, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_pt, pb.height);

    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = al.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = al.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if al.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if al.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };

    let x_minor_pt: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x_pt(v))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_minor_pt: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y_pt(v))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_pt, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_pt, pb.height);

    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_x_font = al.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = al.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        al.show_x_ticklabels,
        al.x_tick_loc,
        al.xtick_loc,
        al.xtick_label_loc,
    );
    let x_bot_y = if al.x_tick_loc.is_none() && x_spine_centered && !has_bottom_offset {
        x_spine_y
    } else {
        bottom_spine_y
    };
    let x_top_y = top_spine_y;

    // Batch X major tick strokes
    if major_len_x > 0.0 && major_w_x > 0.0 && x_tick_col.a > 0.0 && (x_ticks_bot || x_ticks_top) {
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for (draw_side, base_y, pos_outward) in
            [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)]
        {
            if !draw_side {
                continue;
            }
            let (y1, y2) = tick_endpoints(base_y, major_len_x, dir_x, pos_outward);
            let y1_px = (y1 * sy) as f32;
            let y2_px = (y2 * sy) as f32;
            for &px_pt in &x_major_pt {
                let px = (px_pt * sx) as f32;
                tpb.move_to(px, y1_px);
                tpb.line_to(px, y2_px);
                has_ticks = true;
            }
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(x_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w_x as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
    if x_lbls_bot || x_lbls_top {
        let rot = al.tick_rotation_x;
        let cos_t = rot.to_radians().cos().abs();
        for t in &al.x_ticks.major {
            let px_pt = mapper.map_x_pt(t.value);
            if !px_pt.is_finite() || px_pt < sx0 - 0.5 || px_pt > sx1 + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, tick_bold_x);
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t,
                    font_size_pt: tick_fs_x,
                    weight: tick_w_x_font,
                    color: x_tick_label_col,
                    align: aln,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t,
                    font_size_pt: tick_fs_x,
                    weight: tick_w_x_font,
                    color: x_tick_label_col,
                    align: aln,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    // X minor ticks
    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && x_minor_tick_col.a > 0.0
        && !x_minor_pt.is_empty()
        && (x_ticks_bot || x_ticks_top)
    {
        let mut tpb = PathBuilder::new();
        for (draw_side, base_y, pos_outward) in
            [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)]
        {
            if !draw_side {
                continue;
            }
            let (y1, y2) = tick_endpoints(base_y, minor_len_x, dir_x, pos_outward);
            let y1_px = (y1 * sy) as f32;
            let y2_px = (y2 * sy) as f32;
            for &px_pt in &x_minor_pt {
                let px = (px_pt * sx) as f32;
                tpb.move_to(px, y1_px);
                tpb.line_to(px, y2_px);
            }
        }
        if let Some(path) = tpb.finish() {
            let paint = solid_paint(x_minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w_x as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(al.y_tick_loc, al.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        al.show_y_ticklabels,
        al.y_tick_loc,
        al.ytick_loc,
        al.ytick_label_loc,
    );
    let y_left_x = if al.y_tick_loc.is_none() && y_spine_centered && !has_left_offset {
        y_spine_x
    } else {
        left_spine_x
    };
    let y_right_x = right_spine_x;

    // Batch Y major tick strokes
    if major_len_y > 0.0 && major_w_y > 0.0 && y_tick_col.a > 0.0 && (y_ticks_left || y_ticks_right)
    {
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for (draw_side, base_x, pos_outward) in [
            (y_ticks_left, y_left_x, false),
            (y_ticks_right, y_right_x, true),
        ] {
            if !draw_side {
                continue;
            }
            let (x1, x2) = tick_endpoints(base_x, major_len_y, dir_y, pos_outward);
            let x1_px = (x1 * sx) as f32;
            let x2_px = (x2 * sx) as f32;
            for &py_pt in &y_major_pt {
                let py = (py_pt * sy) as f32;
                tpb.move_to(x1_px, py);
                tpb.line_to(x2_px, py);
                has_ticks = true;
            }
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(y_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w_y as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
    if y_lbls_left || y_lbls_right {
        for t in &al.y_ticks.major {
            let py_pt = mapper.map_y_pt(t.value);
            if !py_pt.is_finite() || py_pt < sy0 - 0.5 || py_pt > sy1 + 0.5 || t.label.is_empty() {
                continue;
            }
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: y_left_x - out_off - theme.tick_major_pad,
                    y_pt: py_pt,
                    font_size_pt: tick_fs_y,
                    weight: tick_w_y_font,
                    color: y_tick_label_col,
                    align: TextAlign::Right,
                    rotation_deg: al.tick_rotation_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: y_right_x + out_off + theme.tick_major_pad,
                    y_pt: py_pt,
                    font_size_pt: tick_fs_y,
                    weight: tick_w_y_font,
                    color: y_tick_label_col,
                    align: TextAlign::Left,
                    rotation_deg: al.tick_rotation_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    // Y minor ticks
    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && y_minor_tick_col.a > 0.0
        && !y_minor_pt.is_empty()
        && (y_ticks_left || y_ticks_right)
    {
        let mut tpb = PathBuilder::new();
        for (draw_side, base_x, pos_outward) in [
            (y_ticks_left, y_left_x, false),
            (y_ticks_right, y_right_x, true),
        ] {
            if !draw_side {
                continue;
            }
            let (x1, x2) = tick_endpoints(base_x, minor_len_y, dir_y, pos_outward);
            let x1_px = (x1 * sx) as f32;
            let x2_px = (x2 * sx) as f32;
            for &py_pt in &y_minor_pt {
                let py = (py_pt * sy) as f32;
                tpb.move_to(x1_px, py);
                tpb.line_to(x2_px, py);
            }
        }
        if let Some(path) = tpb.finish() {
            let paint = solid_paint(y_minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w_y as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    // 6. Twin-X, Twin-Y, and extra_twins spines, ticks, tick labels & axis labels
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_twin_chrome_direct(
            pixmap,
            labels,
            ax,
            al,
            tx,
            tx_layout,
            TwinKind::TwinX,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
            sx,
            sy,
            scale,
        );
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_twin_chrome_direct(
            pixmap,
            labels,
            ax,
            al,
            ty,
            ty_layout,
            TwinKind::TwinY,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
            sx,
            sy,
            scale,
        );
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        render_twin_chrome_direct(
            pixmap,
            labels,
            ax,
            al,
            twin,
            tl,
            kind,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
            sx,
            sy,
            scale,
        );
    }

    // 7. Annotations (host + twins, using combined host+twin shared-axis transforms)
    render_axes_annotations_direct(
        pixmap,
        labels,
        ax,
        al,
        al.x_bounds,
        al.y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack,
    )?;
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_axes_annotations_direct(
            pixmap,
            labels,
            tx,
            al,
            al.x_bounds,
            tl.bounds,
            &ax.config.xscale,
            &tx.config.yscale,
            ax.config.invert_x,
            tx.config.invert_y,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_axes_annotations_direct(
            pixmap,
            labels,
            ty,
            al,
            tl.bounds,
            al.y_bounds,
            &ty.config.xscale,
            &ax.config.yscale,
            ty.config.invert_x,
            ax.config.invert_y,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => {
                render_axes_annotations_direct(
                    pixmap,
                    labels,
                    twin,
                    al,
                    al.x_bounds,
                    tl.bounds,
                    &ax.config.xscale,
                    &twin.config.yscale,
                    ax.config.invert_x,
                    twin.config.invert_y,
                    theme,
                    sx,
                    sy,
                    scale,
                    dpi,
                    font_stack,
                )?;
            }
            TwinKind::TwinY => {
                render_axes_annotations_direct(
                    pixmap,
                    labels,
                    twin,
                    al,
                    tl.bounds,
                    al.y_bounds,
                    &twin.config.xscale,
                    &ax.config.yscale,
                    twin.config.invert_x,
                    ax.config.invert_y,
                    theme,
                    sx,
                    sy,
                    scale,
                    dpi,
                    font_stack,
                )?;
            }
        }
    }

    // 8. Axes labels, outer titles/abc, and inner titles/abc (drawn last on top)
    if let Some(xlabel) = &al.xlabel {
        push_positioned_label(labels, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned_label(labels, ylabel);
    }
    if let Some(title) = &al.title
        && !is_inside_rect(title, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            title,
            bg,
            theme,
            al.title_border,
            al.title_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    for t in &al.extra_titles {
        if !is_inside_rect(t, pb) {
            push_styled_positioned_label_direct(
                pixmap,
                labels,
                t,
                bg,
                theme,
                al.title_border,
                al.title_bbox,
                sx,
                sy,
                scale,
                dpi,
                font_stack,
            )?;
        }
    }
    if let Some(abc) = &al.abc_label
        && !is_inside_rect(abc, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            abc,
            bg,
            theme,
            al.abc_border,
            al.abc_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    if let Some(title) = &al.title
        && is_inside_rect(title, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            title,
            bg,
            theme,
            al.title_border || !al.title_bbox,
            al.title_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    for t in &al.extra_titles {
        if is_inside_rect(t, pb) {
            push_styled_positioned_label_direct(
                pixmap,
                labels,
                t,
                bg,
                theme,
                al.title_border || !al.title_bbox,
                al.title_bbox,
                sx,
                sy,
                scale,
                dpi,
                font_stack,
            )?;
        }
    }
    if let Some(abc) = &al.abc_label
        && is_inside_rect(abc, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            abc,
            bg,
            theme,
            true,
            al.abc_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Colorbar & Legend rendering (matching plotato-export-svg/src/guides.rs)
// ---------------------------------------------------------------------------

#[inline]
fn sample_cmap(cmap: &Colormap, t: f64, reverse: bool) -> Color {
    let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
    cmap.sample(if reverse { 1.0 - clamped } else { clamped })
}

fn clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
    let mut clean: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|b| b.is_finite())
        .collect();
    if clean.len() < 2 {
        return None;
    }
    if !clean.windows(2).all(|w| w[0] <= w[1]) {
        clean.sort_by(|a, b| a.total_cmp(b));
    }
    clean.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0));
    if clean.len() < 2 {
        return None;
    }
    Some(clean)
}

fn colorbar_value_to_frac(v: f64, vmin: f64, vmax: f64, norm: &ColorNorm) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match norm {
        ColorNorm::Boundary(edges) | ColorNorm::Segmented(edges) => {
            if let Some(clean) = clean_sorted_boundaries(edges) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
        }
        ColorNorm::Discrete { boundaries, inner } => {
            if let Some(clean) = clean_sorted_boundaries(boundaries) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
            return colorbar_value_to_frac(v, vmin, vmax, inner);
        }
        _ => {}
    }

    if !vmin.is_finite() || !vmax.is_finite() {
        return None;
    }
    let (lo, hi) = if vmin <= vmax {
        (vmin, vmax)
    } else {
        (vmax, vmin)
    };
    let span = hi - lo;
    if span.abs() < 1e-30 {
        return ((v - lo).abs() <= 1e-12 * lo.abs().max(1.0)).then_some(0.5);
    }
    let raw_u = (v - lo) / span;
    if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
        return None;
    }
    let u = match norm {
        ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. }
            if vcenter.is_finite() =>
        {
            raw_u
        }
        ColorNorm::Power { .. } => raw_u,
        _ => norm.normalize(v, lo, hi),
    };
    Some(u.clamp(0.0, 1.0))
}

fn adjust_colorbar_rect_and_label(
    mut bar_rect: Rect,
    horizontal: bool,
    label: Option<&PositionedText>,
    fig_w: f64,
    fig_h: f64,
) -> (Rect, Option<PositionedText>) {
    let Some(orig_lbl) = label else {
        return (bar_rect, None);
    };
    let mut lbl = orig_lbl.clone();
    if !fig_w.is_finite() || !fig_h.is_finite() || fig_w <= 8.0 || fig_h <= 8.0 {
        return (bar_rect, Some(lbl));
    }
    let margin = 2.0;
    let (tw, th) = estimate_text_size(&lbl.text, lbl.font_size, lbl.weight == FontWeight::Bold);
    let (sin_r, cos_r) = lbl.rotation_deg.to_radians().sin_cos();
    let box_w = tw * cos_r.abs() + th * sin_r.abs();
    let box_h = tw * sin_r.abs() + th * cos_r.abs();
    let (left_ext, right_ext) = match lbl.align {
        TextAlign::Left => (0.5 * th * sin_r.abs(), box_w - 0.5 * th * sin_r.abs()),
        TextAlign::Right => (box_w - 0.5 * th * sin_r.abs(), 0.5 * th * sin_r.abs()),
        TextAlign::Center => (0.5 * box_w, 0.5 * box_w),
    };
    let half_h = 0.5 * box_h;

    if horizontal {
        if lbl.x > bar_rect.right() && lbl.x + right_ext > fig_w - margin {
            let overflow = (lbl.x + right_ext) - (fig_w - margin);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.width -= shrink;
            lbl.x -= shrink;
        } else if lbl.x < bar_rect.x && lbl.x - left_ext < margin {
            let overflow = margin - (lbl.x - left_ext);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.x += shrink;
            bar_rect.width -= shrink;
            lbl.x += shrink;
        }
    } else if lbl.y < bar_rect.y && lbl.y - half_h < margin {
        let overflow = margin - (lbl.y - half_h);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.y += shrink;
        bar_rect.height -= shrink;
        lbl.y += shrink;
    } else if lbl.y > bar_rect.bottom() && lbl.y + half_h > fig_h - margin {
        let overflow = (lbl.y + half_h) - (fig_h - margin);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.height -= shrink;
        lbl.y -= shrink;
    }

    let min_x = margin + left_ext;
    let max_x = fig_w - margin - right_ext;
    if min_x <= max_x {
        lbl.x = lbl.x.clamp(min_x, max_x);
    }
    let min_y = margin + half_h;
    let max_y = fig_h - margin - half_h;
    if min_y <= max_y {
        lbl.y = lbl.y.clamp(min_y, max_y);
    }
    (bar_rect, Some(lbl))
}

fn build_colorbar_stops(
    cmap: &Colormap,
    reverse: bool,
    norm: &ColorNorm,
    lo: f64,
    hi: f64,
) -> Vec<GradientStop> {
    let span = hi - lo;
    let valid_span = lo.is_finite() && hi.is_finite() && span.abs() >= 1e-30;
    let mut stops = Vec::with_capacity(COLORBAR_STOPS + 2);
    let push_stop = |stops: &mut Vec<GradientStop>, t: f64, col: Color| {
        stops.push(GradientStop::new(
            t.clamp(0.0, 1.0) as f32,
            to_skia_color(col, 1.0),
        ));
    };

    match norm {
        ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. }
            if valid_span && vcenter.is_finite() =>
        {
            let mut ts: Vec<f64> = (0..COLORBAR_STOPS)
                .map(|s| s as f64 / (COLORBAR_STOPS - 1) as f64)
                .collect();
            let tc = ((vcenter - lo) / span).clamp(0.0, 1.0);
            if tc > 0.0 && tc < 1.0 {
                ts.push(tc);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
            for t in ts {
                let val = lo + t * span;
                let norm_t = norm.normalize(val, lo, hi);
                push_stop(&mut stops, t, sample_cmap(cmap, norm_t, reverse));
            }
        }
        ColorNorm::Power { .. } if valid_span => {
            for s in 0..COLORBAR_STOPS {
                let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                let val = lo + t * span;
                let norm_t = norm.normalize(val, lo, hi);
                push_stop(&mut stops, t, sample_cmap(cmap, norm_t, reverse));
            }
        }
        _ => {
            for s in 0..COLORBAR_STOPS {
                let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                push_stop(&mut stops, t, sample_cmap(cmap, t, reverse));
            }
        }
    }
    stops
}

#[allow(clippy::too_many_arguments)]
fn render_colorbar_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
    theme: &Theme,
    fig_w: f64,
    fig_h: f64,
    sx: f64,
    sy: f64,
    scale: f32,
) -> Result<(), WgpuError> {
    let cmap = spec
        .resolve_colormap(&cb.colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;

    if let Some(fr) = cb.frame_rect
        && let Some(path) = build_rounded_rect_path(
            (fr.x * sx) as f32,
            (fr.y * sy) as f32,
            (fr.width * sx) as f32,
            (fr.height * sy) as f32,
            1.5 * scale,
        )
    {
        let paint = solid_paint(theme.axes_facecolor, cb.frame_alpha, true);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        if theme.axes_linewidth > 0.0 && theme.axes_edgecolor.a > 0.0 {
            let stroke_paint = solid_paint(theme.axes_edgecolor, 1.0, true);
            let stroke = Stroke {
                width: (theme.axes_linewidth as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);
        }
    }

    let (r, adjusted_label) = if cb.frame_rect.is_some() {
        (cb.bar_rect, cb.label.clone())
    } else {
        adjust_colorbar_rect_and_label(cb.bar_rect, cb.horizontal, cb.label.as_ref(), fig_w, fig_h)
    };

    let has_min = matches!(cb.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let has_max = matches!(cb.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let (thickness, length) = if cb.horizontal {
        (r.height, r.width)
    } else {
        (r.width, r.height)
    };
    let cap_len = if has_min || has_max {
        if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
            custom_cap.min(length * 0.35)
        } else {
            (thickness * 0.7).min(length * 0.18).max(0.0)
        }
    } else {
        0.0
    };
    let body = if cb.horizontal {
        let bx = r.x + if has_min { cap_len } else { 0.0 };
        let br = r.right() - if has_max { cap_len } else { 0.0 };
        Rect::new(bx, r.y, (br - bx).max(1.0), r.height)
    } else {
        let by = r.y + if has_max { cap_len } else { 0.0 };
        let bb = r.bottom() - if has_min { cap_len } else { 0.0 };
        Rect::new(r.x, by, r.width, (bb - by).max(1.0))
    };

    let (lo_v, hi_v) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    let discrete_bands: Option<(Vec<f64>, Option<&ColorNorm>)> = match &cb.norm {
        ColorNorm::Discrete { boundaries, inner } => {
            clean_sorted_boundaries(boundaries).map(|clean| (clean, Some(inner.as_ref())))
        }
        ColorNorm::Boundary(boundaries) => {
            clean_sorted_boundaries(boundaries).map(|clean| (clean, None))
        }
        _ => None,
    };

    let bx_px = (body.x * sx) as f32;
    let by_px = (body.y * sy) as f32;
    let bw_px = (body.width * sx) as f32;
    let bh_px = (body.height * sy) as f32;

    if let Some((clean, inner_opt)) = &discrete_bands {
        let n_bins = clean.len() - 1;
        let lo_b = clean[0];
        let hi_b = clean[n_bins];
        for i in 0..n_bins {
            let lo_u = i as f64 / n_bins as f64;
            let hi_u = (i + 1) as f64 / n_bins as f64;
            let col = if let Some(inner) = inner_opt {
                let center = 0.5 * (clean[i] + clean[i + 1]);
                let raw_t = if (hi_b - lo_b).abs() < 1e-30 {
                    inner.normalize(center, lo_v, hi_v)
                } else {
                    inner.normalize(center, lo_b, hi_b)
                };
                sample_cmap(&cmap, raw_t, cb.reverse)
            } else {
                cmap.sample_discrete_bin(i, n_bins, cb.reverse)
            };
            let (rx, ry, rw, rh) = if cb.horizontal {
                (
                    ((body.x + lo_u * body.width) * sx) as f32,
                    by_px,
                    (((hi_u - lo_u) * body.width) * sx) as f32,
                    bh_px,
                )
            } else {
                (
                    bx_px,
                    ((body.bottom() - hi_u * body.height) * sy) as f32,
                    bw_px,
                    (((hi_u - lo_u) * body.height) * sy) as f32,
                )
            };
            fill_and_stroke_rect_px(
                pixmap, rx, ry, rw, rh, col, col.a, None, 0.0, 1.0, false, None,
            );
        }
    } else if let Some(rect) = SkiaRect::from_xywh(bx_px, by_px, bw_px, bh_px) {
        let stops = build_colorbar_stops(&cmap, cb.reverse, &cb.norm, lo_v, hi_v);
        let (start, end) = if cb.horizontal {
            (
                Point::from_xy(bx_px, by_px),
                Point::from_xy(bx_px + bw_px, by_px),
            )
        } else {
            (
                Point::from_xy(bx_px, by_px + bh_px),
                Point::from_xy(bx_px, by_px),
            )
        };
        if let Some(grad) =
            LinearGradient::new(start, end, stops, SpreadMode::Pad, Transform::identity())
        {
            let paint = Paint {
                shader: grad,
                blend_mode: BlendMode::SourceOver,
                anti_alias: false,
                force_hq_pipeline: false,
                ..Paint::default()
            };
            pixmap.fill_rect(rect, &paint, Transform::identity(), None);
        }
    }

    if !has_min && !has_max && theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
        if let Some(rect) = SkiaRect::from_xywh(bx_px, by_px, bw_px, bh_px) {
            let path = PathBuilder::from_rect(rect);
            let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
            let stroke = Stroke {
                width: (theme.axes_linewidth as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    } else if has_min || has_max {
        let min_col = sample_cmap(&cmap, 0.0, cb.reverse);
        let max_col = sample_cmap(&cmap, 1.0, cb.reverse);
        if cb.extend_rect {
            if cb.horizontal {
                if has_min {
                    fill_and_stroke_rect_px(
                        pixmap,
                        (r.x * sx) as f32,
                        by_px,
                        ((body.x - r.x).max(0.0) * sx) as f32,
                        bh_px,
                        min_col,
                        min_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
                if has_max {
                    fill_and_stroke_rect_px(
                        pixmap,
                        (body.right() * sx) as f32,
                        by_px,
                        ((r.right() - body.right()).max(0.0) * sx) as f32,
                        bh_px,
                        max_col,
                        max_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
            } else {
                if has_min {
                    fill_and_stroke_rect_px(
                        pixmap,
                        bx_px,
                        (body.bottom() * sy) as f32,
                        bw_px,
                        ((r.bottom() - body.bottom()).max(0.0) * sy) as f32,
                        min_col,
                        min_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
                if has_max {
                    fill_and_stroke_rect_px(
                        pixmap,
                        bx_px,
                        (r.y * sy) as f32,
                        bw_px,
                        ((body.y - r.y).max(0.0) * sy) as f32,
                        max_col,
                        max_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
            }
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
                if let Some(rect) = SkiaRect::from_xywh(
                    (r.x * sx) as f32,
                    (r.y * sy) as f32,
                    (r.width * sx) as f32,
                    (r.height * sy) as f32,
                ) {
                    let path = PathBuilder::from_rect(rect);
                    let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                    let stroke = Stroke {
                        width: (theme.axes_linewidth as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        } else {
            let fill_tri = |pixmap: &mut Pixmap, pts: [(f64, f64); 3], fill: Color| {
                let mut pb = PathBuilder::new();
                pb.move_to((pts[0].0 * sx) as f32, (pts[0].1 * sy) as f32);
                pb.line_to((pts[1].0 * sx) as f32, (pts[1].1 * sy) as f32);
                pb.line_to((pts[2].0 * sx) as f32, (pts[2].1 * sy) as f32);
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(fill, 1.0, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            };
            if cb.horizontal {
                if has_min {
                    fill_tri(
                        pixmap,
                        [
                            (r.x, body.center_y()),
                            (body.x, body.y),
                            (body.x, body.bottom()),
                        ],
                        min_col,
                    );
                }
                if has_max {
                    fill_tri(
                        pixmap,
                        [
                            (r.right(), body.center_y()),
                            (body.right(), body.y),
                            (body.right(), body.bottom()),
                        ],
                        max_col,
                    );
                }
            } else {
                if has_min {
                    fill_tri(
                        pixmap,
                        [
                            (body.center_x(), r.bottom()),
                            (body.x, body.bottom()),
                            (body.right(), body.bottom()),
                        ],
                        min_col,
                    );
                }
                if has_max {
                    fill_tri(
                        pixmap,
                        [
                            (body.center_x(), r.y),
                            (body.x, body.y),
                            (body.right(), body.y),
                        ],
                        max_col,
                    );
                }
            }
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
                let mut perim: Vec<(f64, f64)> = Vec::with_capacity(6);
                if cb.horizontal {
                    perim.push((body.x, body.y));
                    perim.push((body.right(), body.y));
                    if has_max {
                        perim.push((r.right(), body.center_y()));
                    }
                    perim.push((body.right(), body.bottom()));
                    perim.push((body.x, body.bottom()));
                    if has_min {
                        perim.push((r.x, body.center_y()));
                    }
                } else {
                    perim.push((body.x, body.y));
                    if has_max {
                        perim.push((body.center_x(), r.y));
                    }
                    perim.push((body.right(), body.y));
                    perim.push((body.right(), body.bottom()));
                    if has_min {
                        perim.push((body.center_x(), r.bottom()));
                    }
                    perim.push((body.x, body.bottom()));
                }
                let mut pb = PathBuilder::new();
                for (k, &(px, py)) in perim.iter().enumerate() {
                    if k == 0 {
                        pb.move_to((px * sx) as f32, (py * sy) as f32);
                    } else {
                        pb.line_to((px * sx) as f32, (py * sy) as f32);
                    }
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                    let stroke = Stroke {
                        width: (theme.axes_linewidth as f32) * scale,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        }
    }

    if cb.draw_edges
        && let Some((clean, _)) = &discrete_bands
    {
        let n_bins = clean.len() - 1;
        let edge_stroke = Stroke {
            width: (theme.axes_linewidth.max(0.5) as f32) * scale,
            ..Stroke::default()
        };
        let mut draw_divider = |u: f64| {
            if cb.horizontal {
                let tx = ((body.x + u * body.width) * sx) as f32;
                stroke_segment(
                    pixmap,
                    tx,
                    by_px,
                    tx,
                    by_px + bh_px,
                    theme.axes_edgecolor,
                    1.0,
                    &edge_stroke,
                    None,
                );
            } else {
                let ty = ((body.bottom() - u * body.height) * sy) as f32;
                stroke_segment(
                    pixmap,
                    bx_px,
                    ty,
                    bx_px + bw_px,
                    ty,
                    theme.axes_edgecolor,
                    1.0,
                    &edge_stroke,
                    None,
                );
            }
        };
        for i in 1..n_bins {
            draw_divider(i as f64 / n_bins as f64);
        }
        if has_min {
            draw_divider(0.0);
        }
        if has_max {
            draw_divider(1.0);
        }
    }

    // Colorbar ticks & tick labels
    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    };
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };
    let tick_stroke = Stroke {
        width: (tick_w as f32) * scale,
        ..Stroke::default()
    };

    let mut mapped_ticks: Vec<(f64, &str)> = cb
        .ticks
        .major
        .iter()
        .filter_map(|t| {
            colorbar_value_to_frac(t.value, cb.vmin, cb.vmax, &cb.norm)
                .map(|u| (u, t.label.as_str()))
        })
        .collect();
    mapped_ticks.sort_by(|a, b| a.0.total_cmp(&b.0));

    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let mut last_horiz_right = f64::NEG_INFINITY;
    let mut last_vert_top = f64::INFINITY;
    for (u, lbl_text) in mapped_ticks {
        let (tw, th) = estimate_text_size(lbl_text, tick_fs, false);
        match tick_side {
            Side::Right => {
                let ty = body.bottom() - u * body.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(body.right(), tick_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
                        tick_col,
                        1.0,
                        &tick_stroke,
                        None,
                    );
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: body.right() + outward_len + tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Left => {
                let ty = body.bottom() - u * body.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(body.x, tick_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
                        tick_col,
                        1.0,
                        &tick_stroke,
                        None,
                    );
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: body.x - outward_len - tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Bottom => {
                let tx = body.x + u * body.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(body.bottom(), tick_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
                        tick_col,
                        1.0,
                        &tick_stroke,
                        None,
                    );
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: body.bottom() + outward_len + tick_pad + 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Top => {
                let tx = body.x + u * body.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(body.y, tick_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
                        tick_col,
                        1.0,
                        &tick_stroke,
                        None,
                    );
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: body.y - outward_len - tick_pad - 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        let minor_stroke = Stroke {
            width: (theme.tick_minor_width as f32) * scale,
            ..Stroke::default()
        };
        for &mv in &cb.ticks.minor {
            let Some(u) = colorbar_value_to_frac(mv, cb.vmin, cb.vmax, &cb.norm) else {
                continue;
            };
            match tick_side {
                Side::Right => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = tick_endpoints(body.right(), minor_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
                Side::Left => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = tick_endpoints(body.x, minor_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
                Side::Bottom => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = tick_endpoints(body.bottom(), minor_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
                Side::Top => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = tick_endpoints(body.y, minor_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
            }
        }
    }

    if let Some(lbl) = &adjusted_label {
        push_positioned_label(labels, lbl);
    }
    Ok(())
}

fn swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_legend_swatch_direct(
    pixmap: &mut Pixmap,
    sr: Rect,
    entry: &LegendEntry,
    item_edge: Option<Color>,
    item_ms: Option<f64>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
) {
    let cy_px = (sr.center_y() * sy) as f32;
    let col = entry.color;
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 && col.a > 0.0 {
                let stroke = make_stroke(
                    (*linewidth as f32) * scale,
                    LineCap::Round,
                    LineJoin::Round,
                    *linestyle,
                    *linewidth,
                    scale,
                );
                stroke_segment(
                    pixmap,
                    (sr.x * sx) as f32,
                    cy_px,
                    (sr.right() * sx) as f32,
                    cy_px,
                    col,
                    1.0,
                    &stroke,
                    None,
                );
            }
            if *marker != MarkerShape::None {
                let msize = item_ms
                    .unwrap_or(theme.marker_size)
                    .min((sr.height * 1.15).max(3.5));
                let mfc = entry.markerfacecolor.unwrap_or(col);
                let edge_w = entry
                    .markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if item_edge.is_some() {
                        theme.patch_linewidth.max(0.5)
                    } else {
                        0.0
                    });
                draw_marker_px(
                    pixmap,
                    *marker,
                    (sr.center_x() * sx) as f32,
                    cy_px,
                    (msize as f32) * scale,
                    mfc,
                    item_edge,
                    (edge_w as f32) * scale,
                    1.0,
                    None,
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = item_ms
                .unwrap_or(theme.marker_size)
                .min((sr.height * 1.1).max(3.5));
            let mfc = entry.markerfacecolor.unwrap_or(col);
            let edge_w = entry
                .markeredgewidth
                .filter(|w| w.is_finite() && *w >= 0.0)
                .unwrap_or(if item_edge.is_some() {
                    theme.patch_linewidth.max(0.5)
                } else {
                    0.0
                });
            draw_marker_px(
                pixmap,
                *marker,
                (sr.center_x() * sx) as f32,
                cy_px,
                (msize as f32) * scale,
                mfc,
                item_edge,
                (edge_w as f32) * scale,
                1.0,
                None,
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = item_edge.unwrap_or(theme.patch_edgecolor);
            let ec_opt = if edge_col.a > 0.0 && theme.patch_linewidth > 0.0 {
                Some(edge_col)
            } else {
                None
            };
            fill_and_stroke_rect_px(
                pixmap,
                (sr.x * sx) as f32,
                (sr.y * sy) as f32,
                (sr.width * sx) as f32,
                (sr.height * sy) as f32,
                col,
                col.a,
                ec_opt,
                (theme.patch_linewidth as f32) * scale,
                1.0,
                true,
                None,
            );
        }
        LegendSwatchKind::Tuple(sub_entries) => {
            let n = sub_entries.len();
            if n == 0 {
                return;
            }
            let first_tag = swatch_kind_tag(&sub_entries[0].kind);
            let homogeneous = n > 1
                && sub_entries
                    .iter()
                    .all(|s| swatch_kind_tag(&s.kind) == first_tag);
            for (k, sub) in sub_entries.iter().enumerate() {
                let sub_rect = if homogeneous {
                    let sub_w = sr.width / (n as f64);
                    Rect::new(sr.x + (k as f64) * sub_w, sr.y, sub_w, sr.height)
                } else {
                    sr
                };
                render_legend_swatch_direct(
                    pixmap,
                    sub_rect,
                    sub,
                    sub.edgecolor,
                    sub.markersize.filter(|s| s.is_finite() && *s > 0.0),
                    theme,
                    sx,
                    sy,
                    scale,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_legend_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    legend: &LegendLayout,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }

    if legend.frameon {
        let r = legend.box_rect;
        let rx_pt = if legend.fancybox {
            3.5_f64.min(0.5 * r.width.min(r.height))
        } else {
            0.0
        };
        let rx_px = (rx_pt as f32) * scale;
        if legend.shadow
            && let Some(shadow_path) = build_rounded_rect_path(
                ((r.x + 2.0) * sx) as f32,
                ((r.y + 2.0) * sy) as f32,
                (r.width * sx) as f32,
                (r.height * sy) as f32,
                rx_px,
            )
        {
            let paint = solid_paint(Color::rgba(0.0, 0.0, 0.0, 0.18), 1.0, true);
            pixmap.fill_path(
                &shadow_path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
        if let Some(frame_path) = build_rounded_rect_path(
            (r.x * sx) as f32,
            (r.y * sy) as f32,
            (r.width * sx) as f32,
            (r.height * sy) as f32,
            rx_px,
        ) {
            let fill_alpha = (legend.facecolor.a * legend.framealpha).clamp(0.0, 1.0);
            if fill_alpha > 0.0 {
                let mut fc = legend.facecolor;
                fc.a = fill_alpha;
                let paint = solid_paint(fc, 1.0, true);
                pixmap.fill_path(
                    &frame_path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            if legend.edgecolor.a > 0.0 && theme.axes_linewidth > 0.0 {
                let paint = solid_paint(legend.edgecolor, 1.0, true);
                let stroke = Stroke {
                    width: (theme.axes_linewidth as f32) * scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&frame_path, &paint, &stroke, Transform::identity(), None);
            }
        }
    }

    if let Some(title) = &legend.title {
        push_positioned_label(labels, title);
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let item_edge = item.edgecolor.or(item.entry.edgecolor);
        let item_ms = item
            .markersize
            .or(item.entry.markersize)
            .filter(|s| s.is_finite() && *s > 0.0);
        render_legend_swatch_direct(
            pixmap,
            sr,
            &item.entry,
            item_edge,
            item_ms,
            theme,
            sx,
            sy,
            scale,
        );
        if !item.entry.label.is_empty() {
            labels.push(TextLabel {
                text: item.entry.label.clone(),
                x_pt: item.label_x,
                y_pt: item.label_y,
                font_size_pt: legend.fontsize,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Left,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }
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
