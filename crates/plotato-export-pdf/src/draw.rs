//! Vector and raster PDF drawing primitives for Plotato via `krilla`.

use std::borrow::Cow;
use std::f64::consts::TAU;

use glam::Vec3;
use krilla::color::rgb;
use krilla::geom::{Path, PathBuilder, Rect as KRect, Size, Transform};
use krilla::image::Image;
use krilla::num::NormalizedF32;
use krilla::paint::{Fill, FillRule, LineCap, LineJoin, Stroke, StrokeDash};
use krilla::surface::Surface;
use plotato_core::{
    AnnotationSpec, AxesProjection, AxesSpec, Camera3D, ColorNorm, ColorbarExtend, FigureSpec,
    FormatterSpec, Interpolation, LegendSwatchKind, PatchSpec, ScaleKind, SeriesSpec, Side,
    StepMode, TickLoc, compute_box_stats, compute_contours, compute_hexbin, compute_histogram,
    compute_streamlines, compute_ticks, compute_ticks_with_spec, compute_tricontour_filled_bands,
    compute_tricontours, compute_violin_stats, delaunay_triangulate, format_tick_with_spec,
    scale_forward, scale_inverse, scale_normalize,
};
use plotato_geo::{
    GeoProjection, WcsSpec, geo_tick_labels, graticule_lines, graticule_lines_shifted,
    lonlat_to_sphere3d, project_lonlat, project_lonlat_shifted, project_polyline_lonlat_shifted,
    projection_bounds, projection_extent_boundary, projection_extent_bounds, world_borders,
    world_coastlines, world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::{
    AxesLayout, ColorbarLayout, LayoutResult, LegendLayout, Rect, resolve_x_tick_label_sides,
    resolve_x_tick_sides, resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign,
    Theme, TickDirection, clip_arrow_tail_to_text_bbox_styled_for_mode, estimate_text_size,
};

use crate::PdfError;
use crate::font::{
    FontPack, draw_annotation_styled, draw_positioned_text, draw_positioned_text_with_halo,
    draw_text_anchored,
};

pub(crate) fn render_page(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    layout: &LayoutResult,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let theme = &layout.theme;

    // 1. Figure background
    if theme.figure_facecolor.a > 0.0 {
        fill_rect(
            surface,
            Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt),
            theme.figure_facecolor,
        );
    }

    // 2. Render each axes (and recursively attached panels)
    for ax_layout in &layout.axes {
        let Some(ax_spec) = spec.axes_ref(ax_layout.axes_id) else {
            continue;
        };
        render_axes(surface, spec, ax_spec, ax_layout, theme, fonts)?;
    }

    // 3. Suptitle & spanning labels
    if let Some(ref sup) = layout.suptitle {
        draw_positioned_text(surface, fonts, sup);
    }
    for span in &layout.span_labels {
        draw_positioned_text(surface, fonts, span);
    }

    // 4. Colorbars
    for cb in &layout.colorbars {
        render_colorbar(surface, spec, cb, theme, fonts);
    }

    // 5. Legends
    for leg in &layout.legends {
        render_legend(surface, leg, theme, fonts);
    }

    // 6. Figure-level annotations (`fig.text`)
    for ann in &spec.annotations {
        let px = ann.x * layout.figure_width_pt;
        let py = (1.0 - ann.y) * layout.figure_height_pt;
        draw_annotation(surface, fonts, ann, px, py, theme);
    }

    Ok(())
}

fn render_axes(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ax_layout: &AxesLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    match &ax_spec.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            render_axes_2d(surface, spec, ax_spec, ax_layout, theme, fonts)?;
        }
        AxesProjection::ThreeD(cam) => {
            render_axes_3d(surface, spec, ax_spec, ax_layout, cam, theme, fonts)?;
        }
        AxesProjection::Polar => {
            render_axes_polar(surface, spec, ax_spec, ax_layout, theme, fonts)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
        } => {
            let geo_cfg = GeoRenderConfig {
                projection: *projection,
                show_coastlines: *show_coastlines,
                show_graticules: *show_graticules,
                ocean_color: *ocean_color,
                land_color: *land_color,
                show_borders: *show_borders,
                show_rivers: *show_rivers,
                center_lon: *center_lon,
                lonlim: *lonlim,
                latlim: *latlim,
                boundinglat: *boundinglat,
                lon_step: *lon_step,
                lat_step: *lat_step,
                show_labels: *show_labels,
                show_lon_labels: *show_lon_labels,
                show_lat_labels: *show_lat_labels,
                dms: *dms,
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
            render_axes_geo(surface, spec, ax_spec, ax_layout, &geo_cfg, theme, fonts)?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
        } => {
            render_axes_globe3d(
                surface,
                spec,
                ax_spec,
                ax_layout,
                camera,
                *show_coastlines,
                *show_graticules,
                *ocean_color,
                *land_color,
                *show_borders,
                *show_rivers,
                theme,
                fonts,
            )?;
        }
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            render_axes_taylor(
                surface,
                spec,
                ax_spec,
                ax_layout,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
                theme,
                fonts,
            )?;
        }
    }

    for (inset_spec, inset_layout) in ax_spec.insets.iter().zip(ax_layout.insets.iter()) {
        let ind_lw = inset_spec
            .indicator_linewidth
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.9);
        let ind_fc = inset_spec.indicator_facecolor.filter(|fc| fc.a > 0.0);
        if let Some(ind_rect) = inset_layout.indicator_rect {
            let stroke = (inset_spec.indicator_color.a > 0.0)
                .then_some((inset_spec.indicator_color, ind_lw));
            if ind_fc.is_some() || stroke.is_some() {
                fill_stroke_rect(surface, ind_rect, ind_fc, stroke);
            }
        }
        if !inset_layout.connectors.is_empty() && inset_spec.indicator_color.a > 0.0 {
            let conn_col = inset_spec.indicator_color;
            let dash: Vec<f64> = if inset_spec.indicator_dashed {
                LineStyle::Dashed.dash_array(ind_lw)
            } else {
                Vec::new()
            };
            for &(p0, p1) in &inset_layout.connectors {
                stroke_line(
                    surface,
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    conn_col,
                    ind_lw,
                    &dash,
                    LineCap::Butt,
                );
            }
        }
        render_axes(
            surface,
            spec,
            &inset_spec.axes,
            &inset_layout.axes,
            theme,
            fonts,
        )?;
    }

    for (panel_spec, panel_layout) in ax_spec.panels.iter().zip(ax_layout.panels.iter()) {
        render_axes(
            surface,
            spec,
            &panel_spec.axes,
            &panel_layout.axes,
            theme,
            fonts,
        )?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Paint, Path & Balanced Clip Helpers
// ---------------------------------------------------------------------------

#[inline]
fn to_rgb_opacity(c: Color) -> (rgb::Color, NormalizedF32) {
    let [r, g, b, _] = c.to_rgba8();
    let op = NormalizedF32::new(c.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE);
    (rgb::Color::new(r, g, b), op)
}

#[inline]
fn make_fill(c: Color) -> Fill {
    let (rgb_c, opacity) = to_rgb_opacity(c);
    Fill {
        paint: rgb_c.into(),
        opacity,
        rule: FillRule::NonZero,
    }
}

fn make_stroke(c: Color, width: f64, dash: &[f64], cap: LineCap, join: LineJoin) -> Option<Stroke> {
    make_stroke_with_offset(c, width, dash, 0.0, cap, join)
}

fn make_stroke_with_offset(
    c: Color,
    width: f64,
    dash: &[f64],
    dash_offset: f64,
    cap: LineCap,
    join: LineJoin,
) -> Option<Stroke> {
    if c.a <= 0.0 || !width.is_finite() || width <= 0.0 {
        return None;
    }
    let (rgb_c, opacity) = to_rgb_opacity(c);
    let dash_arr: Vec<f32> = dash
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v as f32)
        .collect();
    let offset = if dash_offset.is_finite() {
        dash_offset as f32
    } else {
        0.0
    };
    let stroke_dash = if dash_arr.is_empty() {
        None
    } else {
        Some(StrokeDash {
            array: dash_arr,
            offset,
        })
    };
    Some(Stroke {
        paint: rgb_c.into(),
        width: width as f32,
        miter_limit: 10.0,
        line_cap: cap,
        line_join: join,
        opacity,
        dash: stroke_dash,
    })
}

#[inline]
fn to_krilla_cap(cap: plotato_style::LineCap) -> LineCap {
    match cap {
        plotato_style::LineCap::Butt => LineCap::Butt,
        plotato_style::LineCap::Round => LineCap::Round,
        plotato_style::LineCap::Square => LineCap::Square,
    }
}

fn resolve_line_dash_and_cap(
    linestyle: LineStyle,
    linewidth: f64,
    dash_pattern: Option<&[f64]>,
    capstyle: Option<plotato_style::LineCap>,
) -> (Vec<f64>, LineCap) {
    let custom = dash_pattern.and_then(plotato_style::normalize_dash_pattern);
    let dash = custom.unwrap_or_else(|| linestyle.dash_array(linewidth));
    let cap = capstyle.map(to_krilla_cap).unwrap_or_else(|| {
        if dash.is_empty() {
            LineCap::Round
        } else {
            LineCap::Butt
        }
    });
    (dash, cap)
}

fn krect(r: Rect) -> Option<KRect> {
    if !r.x.is_finite()
        || !r.y.is_finite()
        || !r.width.is_finite()
        || !r.height.is_finite()
        || r.width <= 0.0
        || r.height <= 0.0
    {
        return None;
    }
    KRect::from_xywh(r.x as f32, r.y as f32, r.width as f32, r.height as f32)
}

fn fill_rect(surface: &mut Surface<'_>, r: Rect, color: Color) {
    if color.a <= 0.0 {
        return;
    }
    let Some(kr) = krect(r) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.push_rect(kr);
    if let Some(path) = pb.finish() {
        surface.set_fill(Some(make_fill(color)));
        surface.set_stroke(None);
        surface.draw_path(&path);
    }
}

fn fill_stroke_rect(
    surface: &mut Surface<'_>,
    r: Rect,
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    let Some(kr) = krect(r) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.push_rect(kr);
    let Some(path) = pb.finish() else {
        return;
    };
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Butt, LineJoin::Miter));
    if f.is_none() && s.is_none() {
        return;
    }
    surface.set_fill(f);
    surface.set_stroke(s);
    surface.draw_path(&path);
}

fn stroke_line(
    surface: &mut Surface<'_>,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    color: Color,
    width: f64,
    dash: &[f64],
    cap: LineCap,
) {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let Some(stroke) = make_stroke(color, width, dash, cap, LineJoin::Miter) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.move_to(x0 as f32, y0 as f32);
    pb.line_to(x1 as f32, y1 as f32);
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

fn stroke_polyline(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    color: Color,
    width: f64,
    dash: &[f64],
    closed: bool,
) {
    let cap = if dash.is_empty() {
        LineCap::Round
    } else {
        LineCap::Butt
    };
    stroke_polyline_styled(surface, pts, color, width, dash, 0.0, cap, closed);
}

#[allow(clippy::too_many_arguments)]
fn stroke_polyline_styled(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    color: Color,
    width: f64,
    dash: &[f64],
    dash_offset: f64,
    cap: LineCap,
    closed: bool,
) {
    if pts.len() < 2 {
        return;
    }
    let Some(stroke) =
        make_stroke_with_offset(color, width, dash, dash_offset, cap, LineJoin::Round)
    else {
        return;
    };
    let mut pb = PathBuilder::new();
    let mut started = false;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if !started {
            pb.move_to(p[0] as f32, p[1] as f32);
            started = true;
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
    }
    if !started {
        return;
    }
    if closed {
        pb.close();
    }
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

fn build_polygon_path(pts: &[[f64; 2]]) -> Option<Path> {
    if pts.len() < 3 {
        return None;
    }
    let mut pb = PathBuilder::new();
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(p[0] as f32, p[1] as f32);
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if count < 3 {
        return None;
    }
    pb.close();
    pb.finish()
}

#[inline]
fn push_polygon_to_builder(pb: &mut PathBuilder, pts: &[[f64; 2]]) {
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(p[0] as f32, p[1] as f32);
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if count >= 3 {
        pb.close();
    }
}

/// Color-bucketed vector path batcher for high-density PDF primitives (scatter, quadmesh, contours).
/// Groups identically colored shapes into a single `krilla::Path` to collapse tens of thousands of
/// PDF draw calls and graphics-state transitions into at most ~256 calls without losing vector fidelity.
struct ColorPathBatcher {
    index: std::collections::HashMap<[u8; 4], usize>,
    buckets: Vec<(Color, PathBuilder)>,
}

impl ColorPathBatcher {
    fn with_capacity(cap: usize) -> Self {
        Self {
            index: std::collections::HashMap::with_capacity(cap),
            buckets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn bucket_mut(&mut self, color: Color) -> &mut PathBuilder {
        let key = color.to_rgba8();
        if let Some(&idx) = self.index.get(&key) {
            &mut self.buckets[idx].1
        } else {
            let idx = self.buckets.len();
            self.index.insert(key, idx);
            self.buckets.push((color, PathBuilder::new()));
            &mut self.buckets[idx].1
        }
    }

    fn flush_fill_stroke(
        self,
        surface: &mut Surface<'_>,
        edge: Option<(Color, f64)>,
        seam_stroke_width: Option<f64>,
    ) {
        let fixed_stroke =
            edge.and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
        for (color, pb) in self.buckets {
            if let Some(path) = pb.finish() {
                let f = (color.a > 0.0).then(|| make_fill(color));
                let s = if let Some(sw) = seam_stroke_width {
                    make_stroke(color, sw, &[], LineCap::Round, LineJoin::Round)
                } else {
                    fixed_stroke.clone()
                };
                if f.is_none() && s.is_none() {
                    continue;
                }
                surface.set_fill(f);
                surface.set_stroke(s);
                surface.draw_path(&path);
            }
        }
    }

    fn flush_stroke(self, surface: &mut Surface<'_>, width: f64) {
        for (color, pb) in self.buckets {
            if let Some(path) = pb.finish()
                && let Some(s) = make_stroke(color, width, &[], LineCap::Round, LineJoin::Round)
            {
                surface.set_fill(None);
                surface.set_stroke(Some(s));
                surface.draw_path(&path);
            }
        }
    }
}

/// Above this point count, scatter layers are rasterized at high DPI inside the PDF while all
/// axes, spines, ticks, labels, legends, and colorbars stay 100% lossless vector — eliminating
/// multi-megabyte PDF path streams and keeping 50k+ scatter export in line with SVG/WGPU (~20 ms).
const PDF_SCATTER_RASTER_THRESHOLD: usize = 3_000;

#[inline]
fn blend_premul_pixel(buf: &mut [u8], idx: usize, sr: u32, sg: u32, sb: u32, sa: u32, cov: u32) {
    let a = (sa * cov + 127) / 255;
    if a == 0 {
        return;
    }
    if a >= 255 {
        buf[idx] = sr as u8;
        buf[idx + 1] = sg as u8;
        buf[idx + 2] = sb as u8;
        buf[idx + 3] = 255;
        return;
    }
    let inv = 255 - a;
    buf[idx] = ((sr * a + buf[idx] as u32 * inv + 127) / 255) as u8;
    buf[idx + 1] = ((sg * a + buf[idx + 1] as u32 * inv + 127) / 255) as u8;
    buf[idx + 2] = ((sb * a + buf[idx + 2] as u32 * inv + 127) / 255) as u8;
    buf[idx + 3] = (a + (buf[idx + 3] as u32 * inv + 127) / 255).min(255) as u8;
}

/// Rasterize dense scatter markers into a crisp 240 DPI RGBA layer and embed inside `plot_box`.
fn rasterize_dense_scatter_to_pdf<I>(
    surface: &mut Surface<'_>,
    plot_box: Rect,
    shape: MarkerShape,
    edge: Option<(Color, f64)>,
    points: I,
) where
    I: IntoIterator<Item = (f64, f64, f64, Color)>,
{
    if shape == MarkerShape::None || plot_box.width <= 0.0 || plot_box.height <= 0.0 {
        return;
    }
    let scale = (240.0 / 72.0_f64).min(1536.0 / plot_box.width.max(plot_box.height).max(1.0));
    let w = (plot_box.width * scale).ceil().clamp(1.0, 2048.0) as usize;
    let h = (plot_box.height * scale).ceil().clamp(1.0, 2048.0) as usize;
    let sx = w as f64 / plot_box.width;
    let sy = h as f64 / plot_box.height;
    let s_avg = 0.5 * (sx + sy);

    let mut buf = vec![0_u8; w * h * 4];
    let edge_rgba = edge.map(|(ec, ew)| {
        let [er, eg, eb, ea] = ec.to_rgba8();
        (
            er as u32,
            eg as u32,
            eb as u32,
            ea as u32,
            (ew * s_avg).max(0.75) as f32,
        )
    });

    let mut any_drawn = false;
    for (cx, cy, r_pt, fill) in points {
        let [fr, fg, fb, fa] = fill.to_rgba8();
        if fa == 0 && edge_rgba.is_none() {
            continue;
        }
        let px = ((cx - plot_box.x) * sx) as f32;
        let py = ((cy - plot_box.y) * sy) as f32;
        let rp = (r_pt * s_avg).max(0.5) as f32;
        let pad = rp + edge_rgba.map(|e| e.4).unwrap_or(0.0) + 1.5;

        let x0 = ((px - pad).floor() as isize).max(0) as usize;
        let x1 = ((px + pad).ceil() as isize).min((w - 1) as isize);
        let y0 = ((py - pad).floor() as isize).max(0) as usize;
        let y1 = ((py + pad).ceil() as isize).min((h - 1) as isize);
        if x1 < x0 as isize || y1 < y0 as isize {
            continue;
        }
        let x1 = x1 as usize;
        let y1 = y1 as usize;
        any_drawn = true;

        let fr = fr as u32;
        let fg = fg as u32;
        let fb = fb as u32;
        let fa = fa as u32;

        match shape {
            MarkerShape::Circle
            | MarkerShape::Hexagon
            | MarkerShape::Star
            | MarkerShape::Pentagon
            | MarkerShape::Octagon => {
                let r_in = (rp - 0.5).max(0.0);
                let r_out = rp + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                let edge_in = edge_rgba.map(|e| (rp - e.4).max(0.0));
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let idx = (row + ix) * 4;
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        if let (Some((er, eg, eb, ea, _)), Some(ein)) = (edge_rgba, edge_in)
                            && d2 >= ein * ein
                        {
                            blend_premul_pixel(&mut buf, idx, er, eg, eb, ea, cov);
                        } else {
                            blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                        }
                    }
                }
            }
            MarkerShape::Square => {
                let r_out = rp + 0.5;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    if dy > r_out {
                        continue;
                    }
                    let cov_y = (r_out - dy).clamp(0.0, 1.0);
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        if dx > r_out {
                            continue;
                        }
                        let cov = (cov_y.min((r_out - dx).clamp(0.0, 1.0)) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Diamond => {
                let r_out = rp + 0.7;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        let d = dx + dy;
                        if d > r_out {
                            continue;
                        }
                        let cov = ((r_out - d).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::TriangleUp | MarkerShape::TriangleDown => {
                let flip = if shape == MarkerShape::TriangleDown {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py) * flip;
                    if dy < -rp || dy > 0.5 * rp {
                        continue;
                    }
                    let half_w = (dy + rp) * 0.577_350_3;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        if dx > half_w + 0.5 {
                            continue;
                        }
                        let cov = ((half_w + 0.5 - dx).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Plus | MarkerShape::Cross => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let hit = if shape == MarkerShape::Plus {
                            (dx.abs() <= rp && dy.abs() <= half_t)
                                || (dy.abs() <= rp && dx.abs() <= half_t)
                        } else {
                            let u = (dx + dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let v = (dx - dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let d = rp * 0.95;
                            (u.abs() <= d && v.abs() <= half_t)
                                || (v.abs() <= d && u.abs() <= half_t)
                        };
                        if hit {
                            let idx = (row + ix) * 4;
                            blend_premul_pixel(&mut buf, idx, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::HLine | MarkerShape::VLine => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let hit = if shape == MarkerShape::HLine {
                            dx.abs() <= rp && dy.abs() <= half_t
                        } else {
                            dy.abs() <= rp && dx.abs() <= half_t
                        };
                        if hit {
                            let idx = (row + ix) * 4;
                            blend_premul_pixel(&mut buf, idx, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::HalfCircleLeft => {
                let r_in = (rp - 0.5).max(0.0);
                let r_out = rp + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                let edge_in = edge_rgba.map(|e| (rp - e.4).max(0.0));
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let idx = (row + ix) * 4;
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        if let (Some((er, eg, eb, ea, _)), Some(ein)) = (edge_rgba, edge_in)
                            && d2 >= ein * ein
                        {
                            blend_premul_pixel(&mut buf, idx, er, eg, eb, ea, cov);
                        } else if dx <= 0.0 {
                            blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                        }
                    }
                }
            }
            MarkerShape::TriangleLeft | MarkerShape::TriangleRight => {
                let flip = if shape == MarkerShape::TriangleLeft {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px) * flip;
                        if dx < -0.5 * rp || dx > rp {
                            continue;
                        }
                        let half_h = (rp - dx) * 0.577_350_3;
                        if dy > half_h + 0.5 {
                            continue;
                        }
                        let cov = ((half_h + 0.5 - dy).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::XFilled | MarkerShape::PlusFilled => {
                let half_t = if shape == MarkerShape::PlusFilled {
                    rp / 3.0
                } else {
                    rp * 0.353_553_4
                };
                let ew = edge_rgba.map(|e| e.4).unwrap_or(0.0);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let (ax, ay) = if shape == MarkerShape::PlusFilled {
                            (dx.abs(), dy.abs())
                        } else {
                            let u = (dx + dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let v = (dx - dy) * std::f32::consts::FRAC_1_SQRT_2;
                            (u.abs(), v.abs())
                        };
                        let in_shape = (ax <= rp && ay <= half_t) || (ay <= rp && ax <= half_t);
                        if !in_shape {
                            continue;
                        }
                        let idx = (row + ix) * 4;
                        let on_edge = ew > 0.0
                            && !((ax <= (rp - ew).max(0.0) && ay <= (half_t - ew).max(0.0))
                                || (ay <= (rp - ew).max(0.0) && ax <= (half_t - ew).max(0.0)));
                        if let Some((er, eg, eb, ea, _)) = edge_rgba
                            && on_edge
                        {
                            blend_premul_pixel(&mut buf, idx, er, eg, eb, ea, 255);
                        } else {
                            blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, 255);
                        }
                    }
                }
            }
            MarkerShape::Point => {
                let rp_sm = (rp * 0.45).max(0.5);
                let r_in = (rp_sm - 0.5).max(0.0);
                let r_out = rp_sm + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Pixel => {
                let r_out = (rp * 0.35).max(0.5) + 0.5;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    if dy > r_out {
                        continue;
                    }
                    let cov_y = (r_out - dy).clamp(0.0, 1.0);
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        if dx > r_out {
                            continue;
                        }
                        let cov = (cov_y.min((r_out - dx).clamp(0.0, 1.0)) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::TriDown
            | MarkerShape::TriUp
            | MarkerShape::TriLeft
            | MarkerShape::TriRight => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                let s = rp * 0.866_025_4;
                let h = rp * 0.5;
                let prongs: [(f32, f32); 3] = match shape {
                    MarkerShape::TriDown => [(0.0, rp), (s, -h), (-s, -h)],
                    MarkerShape::TriUp => [(0.0, -rp), (s, h), (-s, h)],
                    MarkerShape::TriLeft => [(-rp, 0.0), (h, -s), (h, s)],
                    MarkerShape::TriRight => [(rp, 0.0), (-h, -s), (-h, s)],
                    _ => unreachable!(),
                };
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let hit = prongs.iter().any(|&(vx, vy)| {
                            let len2 = (vx * vx + vy * vy).max(1e-6);
                            let t = ((dx * vx + dy * vy) / len2).clamp(0.0, 1.0);
                            let ex = dx - t * vx;
                            let ey = dy - t * vy;
                            ex * ex + ey * ey <= half_t * half_t
                        });
                        if hit {
                            let idx = (row + ix) * 4;
                            blend_premul_pixel(&mut buf, idx, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::None => {}
        }
    }

    if !any_drawn {
        return;
    }

    // Un-premultiply to straight RGBA8 for krilla::image::Image::from_rgba8
    for px in buf.chunks_exact_mut(4) {
        let a = px[3] as u32;
        if a > 0 && a < 255 {
            let half = a / 2;
            px[0] = ((px[0] as u32 * 255 + half) / a).min(255) as u8;
            px[1] = ((px[1] as u32 * 255 + half) / a).min(255) as u8;
            px[2] = ((px[2] as u32 * 255 + half) / a).min(255) as u8;
        }
    }

    if let Some(dest_size) = Size::from_wh(plot_box.width as f32, plot_box.height as f32) {
        let img = Image::from_rgba8(buf, w as u32, h as u32);
        surface.push_transform(&Transform::from_translate(
            plot_box.x as f32,
            plot_box.y as f32,
        ));
        surface.draw_image(img, dest_size);
        surface.pop();
    }
}

#[inline]
fn push_marker_to_builder(pb: &mut PathBuilder, x: f32, y: f32, r: f32, shape: MarkerShape) {
    match shape {
        MarkerShape::None => {}
        MarkerShape::Plus => {
            pb.move_to(x - r, y);
            pb.line_to(x + r, y);
            pb.move_to(x, y - r);
            pb.line_to(x, y + r);
        }
        MarkerShape::Cross => {
            let d = r * 0.72;
            pb.move_to(x - d, y - d);
            pb.line_to(x + d, y + d);
            pb.move_to(x - d, y + d);
            pb.line_to(x + d, y - d);
        }
        MarkerShape::Circle => push_circle_path(pb, x, y, r),
        MarkerShape::Square => {
            if let Some(kr) = KRect::from_xywh(x - r, y - r, 2.0 * r, 2.0 * r) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::TriangleUp => {
            let dx = r * 0.866_025_4;
            let dy = r * 0.5;
            pb.move_to(x, y - r);
            pb.line_to(x + dx, y + dy);
            pb.line_to(x - dx, y + dy);
            pb.close();
        }
        MarkerShape::TriangleDown => {
            let dx = r * 0.866_025_4;
            let dy = r * 0.5;
            pb.move_to(x, y + r);
            pb.line_to(x + dx, y - dy);
            pb.line_to(x - dx, y - dy);
            pb.close();
        }
        MarkerShape::Diamond => {
            pb.move_to(x, y - r);
            pb.line_to(x + r, y);
            pb.line_to(x, y + r);
            pb.line_to(x - r, y);
            pb.close();
        }
        MarkerShape::Star => {
            let outer = r * 1.15;
            let inner = outer * 0.42;
            for k in 0..10 {
                let rad = if k % 2 == 0 { outer } else { inner };
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::PI / 5.0;
                let px = x + rad * ang.cos();
                let py = y + rad * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Hexagon => {
            for k in 0..6 {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_3;
                let px = x + r * ang.cos();
                let py = y + r * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::HalfCircleLeft => push_half_circle_left_path(pb, x, y, r),
        MarkerShape::HLine => {
            let hh = (r * 0.22).max(0.4);
            if let Some(kr) = KRect::from_xywh(x - r, y - hh, 2.0 * r, 2.0 * hh) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::VLine => {
            let hw = (r * 0.22).max(0.4);
            if let Some(kr) = KRect::from_xywh(x - hw, y - r, 2.0 * hw, 2.0 * r) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::XFilled => {
            let h = r * 0.5;
            let pts = [
                (x - h, y - r),
                (x, y - h),
                (x + h, y - r),
                (x + r, y - h),
                (x + h, y),
                (x + r, y + h),
                (x + h, y + r),
                (x, y + h),
                (x - h, y + r),
                (x - r, y + h),
                (x - h, y),
                (x - r, y - h),
            ];
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
        }
        MarkerShape::PlusFilled => {
            let t = r / 3.0;
            let pts = [
                (x - t, y - r),
                (x + t, y - r),
                (x + t, y - t),
                (x + r, y - t),
                (x + r, y + t),
                (x + t, y + t),
                (x + t, y + r),
                (x - t, y + r),
                (x - t, y + t),
                (x - r, y + t),
                (x - r, y - t),
                (x - t, y - t),
            ];
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
        }
        MarkerShape::TriangleRight => {
            let rt = r * 1.15;
            let dy = rt * 0.866_025_4;
            let dx = rt * 0.55;
            pb.move_to(x + rt, y);
            pb.line_to(x - dx, y + dy);
            pb.line_to(x - dx, y - dy);
            pb.close();
        }
        MarkerShape::TriangleLeft => {
            let rt = r * 1.15;
            let dy = rt * 0.866_025_4;
            let dx = rt * 0.55;
            pb.move_to(x - rt, y);
            pb.line_to(x + dx, y - dy);
            pb.line_to(x + dx, y + dy);
            pb.close();
        }
        MarkerShape::Pentagon => {
            let rp = r * 1.1;
            for k in 0..5 {
                let ang =
                    -std::f32::consts::FRAC_PI_2 + (k as f32) * (2.0 * std::f32::consts::PI / 5.0);
                let px = x + rp * ang.cos();
                let py = y + rp * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Octagon => {
            let ro = r * 1.05;
            for k in 0..8 {
                let ang = std::f32::consts::FRAC_PI_8 + (k as f32) * std::f32::consts::FRAC_PI_4;
                let px = x + ro * ang.cos();
                let py = y + ro * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Point => push_circle_path(pb, x, y, r * 0.45),
        MarkerShape::Pixel => {
            let h = r * 0.35;
            if let Some(kr) = KRect::from_xywh(x - h, y - h, 2.0 * h, 2.0 * h) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::TriDown => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x, y + r);
            pb.move_to(x, y);
            pb.line_to(x + s, y - h);
            pb.move_to(x, y);
            pb.line_to(x - s, y - h);
        }
        MarkerShape::TriUp => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x, y - r);
            pb.move_to(x, y);
            pb.line_to(x + s, y + h);
            pb.move_to(x, y);
            pb.line_to(x - s, y + h);
        }
        MarkerShape::TriLeft => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x - r, y);
            pb.move_to(x, y);
            pb.line_to(x + h, y - s);
            pb.move_to(x, y);
            pb.line_to(x + h, y + s);
        }
        MarkerShape::TriRight => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x + r, y);
            pb.move_to(x, y);
            pb.line_to(x - h, y - s);
            pb.move_to(x, y);
            pb.line_to(x - h, y + s);
        }
    }
}

fn push_half_circle_left_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    const K: f32 = 0.552_284_8;
    let kr = K * r;
    pb.move_to(cx, cy - r);
    pb.cubic_to(cx - kr, cy - r, cx - r, cy - kr, cx - r, cy);
    pb.cubic_to(cx - r, cy + kr, cx - kr, cy + r, cx, cy + r);
    pb.close();
}

fn fill_stroke_polygon(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round));
    if f.is_none() && s.is_none() {
        return;
    }
    let Some(path) = build_polygon_path(pts) else {
        return;
    };
    surface.set_fill(f);
    surface.set_stroke(s);
    surface.draw_path(&path);
}

fn push_ellipse_path(pb: &mut PathBuilder, cx: f32, cy: f32, rx: f32, ry: f32) {
    const K: f32 = 0.552_284_8;
    let krx = K * rx;
    let kry = K * ry;
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + kry, cx + krx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - krx, cy + ry, cx - rx, cy + kry, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - kry, cx - krx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + krx, cy - ry, cx + rx, cy - kry, cx + rx, cy);
    pb.close();
}

#[inline]
fn push_circle_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    push_ellipse_path(pb, cx, cy, r, r);
}

fn build_circle_path(cx: f64, cy: f64, r: f64) -> Option<Path> {
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r <= 0.0 {
        return None;
    }
    let mut pb = PathBuilder::new();
    push_circle_path(&mut pb, cx as f32, cy as f32, r as f32);
    pb.finish()
}

fn fill_stroke_ellipse(
    surface: &mut Surface<'_>,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return;
    }
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round));
    if f.is_none() && s.is_none() {
        return;
    }
    let mut pb = PathBuilder::new();
    push_ellipse_path(&mut pb, cx as f32, cy as f32, rx as f32, ry as f32);
    if let Some(path) = pb.finish() {
        surface.set_fill(f);
        surface.set_stroke(s);
        surface.draw_path(&path);
    }
}

fn draw_marker(
    surface: &mut Surface<'_>,
    cx: f64,
    cy: f64,
    radius: f64,
    shape: MarkerShape,
    fill: Color,
    edge: Option<(Color, f64)>,
) {
    if shape == MarkerShape::None
        || !cx.is_finite()
        || !cy.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
    {
        return;
    }
    let x = cx as f32;
    let y = cy as f32;
    let r = radius as f32;

    match shape {
        MarkerShape::None => {}
        MarkerShape::Plus => {
            let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx - radius,
                cy,
                cx + radius,
                cy,
                col,
                sw,
                &[],
                LineCap::Round,
            );
            stroke_line(
                surface,
                cx,
                cy - radius,
                cx,
                cy + radius,
                col,
                sw,
                &[],
                LineCap::Round,
            );
        }
        MarkerShape::Cross => {
            let d = radius * 0.72;
            let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx - d,
                cy - d,
                cx + d,
                cy + d,
                col,
                sw,
                &[],
                LineCap::Round,
            );
            stroke_line(
                surface,
                cx - d,
                cy + d,
                cx + d,
                cy - d,
                col,
                sw,
                &[],
                LineCap::Round,
            );
        }
        MarkerShape::HLine => {
            let sw = edge
                .map(|(_, w)| w)
                .unwrap_or((radius * 0.45).max(1.1))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx - radius,
                cy,
                cx + radius,
                cy,
                col,
                sw,
                &[],
                LineCap::Butt,
            );
        }
        MarkerShape::VLine => {
            let sw = edge
                .map(|(_, w)| w)
                .unwrap_or((radius * 0.45).max(1.1))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx,
                cy - radius,
                cx,
                cy + radius,
                col,
                sw,
                &[],
                LineCap::Butt,
            );
        }
        MarkerShape::HalfCircleLeft => {
            if fill.a > 0.0 {
                let mut pb = PathBuilder::new();
                push_half_circle_left_path(&mut pb, x, y, r);
                if let Some(path) = pb.finish() {
                    surface.set_fill(Some(make_fill(fill)));
                    surface.set_stroke(None);
                    surface.draw_path(&path);
                }
            }
            if let Some((ec, ew)) = edge
                && let Some(s) = make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
            {
                let mut pb = PathBuilder::new();
                push_circle_path(&mut pb, x, y, r);
                if let Some(path) = pb.finish() {
                    surface.set_fill(None);
                    surface.set_stroke(Some(s));
                    surface.draw_path(&path);
                }
            }
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let sw = edge
                .map(|(_, w)| w)
                .unwrap_or((radius * 0.45).max(1.1))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            let s = radius * 0.866_025_4;
            let h = radius * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + radius), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - radius), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - radius, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + radius, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            for &(px, py) in &prongs {
                stroke_line(surface, cx, cy, px, py, col, sw, &[], LineCap::Butt);
            }
        }
        _ => {
            let mut pb = PathBuilder::new();
            push_marker_to_builder(&mut pb, x, y, r, shape);
            if let Some(path) = pb.finish() {
                let f = (fill.a > 0.0).then(|| make_fill(fill));
                let s = edge
                    .and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
                if f.is_some() || s.is_some() {
                    surface.set_fill(f);
                    surface.set_stroke(s);
                    surface.draw_path(&path);
                }
            }
        }
    }
}

fn with_path_clip<F>(surface: &mut Surface<'_>, path: Option<&Path>, f: F) -> Result<(), PdfError>
where
    F: FnOnce(&mut Surface<'_>) -> Result<(), PdfError>,
{
    if let Some(p) = path {
        surface.push_clip_path(p, &FillRule::NonZero);
        let res = f(surface);
        surface.pop();
        res
    } else {
        f(surface)
    }
}

fn with_rect_clip<F>(surface: &mut Surface<'_>, rect: Rect, f: F) -> Result<(), PdfError>
where
    F: FnOnce(&mut Surface<'_>) -> Result<(), PdfError>,
{
    let path = krect(rect).and_then(|kr| {
        let mut pb = PathBuilder::new();
        pb.push_rect(kr);
        pb.finish()
    });
    with_path_clip(surface, path.as_ref(), f)
}

#[inline]
fn effective_hatch(item: HatchPattern, axes_hatch: HatchPattern) -> HatchPattern {
    if !item.is_none() { item } else { axes_hatch }
}

#[inline]
fn hatch_stroke_color(edgecolor: Option<Color>, alpha: f32, theme: &Theme) -> Color {
    let base = edgecolor
        .filter(|c| c.a > 0.0)
        .unwrap_or(theme.patch_edgecolor);
    base.with_alpha(base.a * alpha * 0.85)
}

fn polygon_bounds(pts: &[[f64; 2]]) -> Option<Rect> {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &[x, y] in pts {
        if x.is_finite() && y.is_finite() {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite() {
        Some(Rect::new(
            xmin,
            ymin,
            (xmax - xmin).max(0.0),
            (ymax - ymin).max(0.0),
        ))
    } else {
        None
    }
}

const MAX_HATCH_LINES: usize = 4_096;
const MAX_HATCH_DOTS: usize = 25_000;

fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || x1 <= x0
        || y1 <= y0
    {
        return None;
    }
    Some(Rect::new(x0, y0, x1 - x0, y1 - y0))
}

fn draw_hatch_primitives(
    surface: &mut Surface<'_>,
    bounds: Rect,
    clip_bounds: Option<Rect>,
    hatch: HatchPattern,
    color: Color,
) {
    if hatch.is_none() || color.a <= 0.0 || bounds.width <= 0.0 || bounds.height <= 0.0 {
        return;
    }
    let bounds = match clip_bounds {
        Some(clip) => match intersect_rect(bounds, clip) {
            Some(clamped) => clamped,
            None => return,
        },
        None => bounds,
    };
    if !bounds.x.is_finite()
        || !bounds.y.is_finite()
        || !bounds.width.is_finite()
        || !bounds.height.is_finite()
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return;
    }

    let step = 5.0_f64;
    let x0 = bounds.x;
    let y0 = bounds.y;
    let x1 = bounds.right();
    let y1 = bounds.bottom();
    let w = bounds.width;
    let h = bounds.height;

    if matches!(hatch, HatchPattern::Dots) {
        let est_dots = ((w / step) + 2.0) * ((h / step) + 2.0);
        let eff_step = if est_dots > MAX_HATCH_DOTS as f64 {
            step * (est_dots / MAX_HATCH_DOTS as f64).sqrt()
        } else {
            step
        };
        let mut pb = PathBuilder::new();
        let r = 0.65_f32;
        let mut row = 0usize;
        let mut count = 0usize;
        let mut cy = y0 + 0.5 * eff_step;
        while cy < y1 + eff_step && count < MAX_HATCH_DOTS {
            let x_off = if row.is_multiple_of(2) {
                0.0
            } else {
                0.5 * eff_step
            };
            let mut cx = x0 + 0.5 * eff_step + x_off;
            while cx < x1 + eff_step && count < MAX_HATCH_DOTS {
                push_circle_path(&mut pb, cx as f32, cy as f32, r);
                cx += eff_step;
                count += 1;
            }
            cy += eff_step;
            row += 1;
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(Some(make_fill(color)));
            surface.set_stroke(None);
            surface.draw_path(&path);
        }
        return;
    }

    let mut pb = PathBuilder::new();
    let mut has_segments = false;

    if matches!(hatch, HatchPattern::Slash | HatchPattern::Cross) {
        let diag_span = w + 2.0 * h;
        let eff_step = step.max(diag_span / MAX_HATCH_LINES as f64);
        let mut d = -h;
        let mut count = 0usize;
        while d <= w + h && count < MAX_HATCH_LINES {
            pb.move_to((x0 + d) as f32, y1 as f32);
            pb.line_to((x0 + d + h) as f32, y0 as f32);
            has_segments = true;
            d += eff_step;
            count += 1;
        }
    }
    if matches!(hatch, HatchPattern::BackSlash | HatchPattern::Cross) {
        let diag_span = w + 2.0 * h;
        let eff_step = step.max(diag_span / MAX_HATCH_LINES as f64);
        let mut d = -h;
        let mut count = 0usize;
        while d <= w + h && count < MAX_HATCH_LINES {
            pb.move_to((x0 + d) as f32, y0 as f32);
            pb.line_to((x0 + d + h) as f32, y1 as f32);
            has_segments = true;
            d += eff_step;
            count += 1;
        }
    }
    if matches!(hatch, HatchPattern::Horizontal | HatchPattern::Plus) {
        let eff_step = step.max(h / MAX_HATCH_LINES as f64);
        let mut y = y0 + 0.5 * eff_step;
        let mut count = 0usize;
        while y < y1 && count < MAX_HATCH_LINES {
            pb.move_to(x0 as f32, y as f32);
            pb.line_to(x1 as f32, y as f32);
            has_segments = true;
            y += eff_step;
            count += 1;
        }
    }
    if matches!(hatch, HatchPattern::Vertical | HatchPattern::Plus) {
        let eff_step = step.max(w / MAX_HATCH_LINES as f64);
        let mut x = x0 + 0.5 * eff_step;
        let mut count = 0usize;
        while x < x1 && count < MAX_HATCH_LINES {
            pb.move_to(x as f32, y0 as f32);
            pb.line_to(x as f32, y1 as f32);
            has_segments = true;
            x += eff_step;
            count += 1;
        }
    }

    if has_segments
        && let Some(path) = pb.finish()
        && let Some(stroke) = make_stroke(color, 0.55, &[], LineCap::Butt, LineJoin::Miter)
    {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

fn draw_hatch_in_rect(
    surface: &mut Surface<'_>,
    rect: Rect,
    clip_bounds: Rect,
    hatch: HatchPattern,
    color: Color,
) -> Result<(), PdfError> {
    if hatch.is_none() || color.a <= 0.0 || rect.width <= 0.0 || rect.height <= 0.0 {
        return Ok(());
    }
    let Some(clamped) = intersect_rect(rect, clip_bounds) else {
        return Ok(());
    };
    with_rect_clip(surface, clamped, |surface| {
        draw_hatch_primitives(surface, clamped, None, hatch, color);
        Ok(())
    })
}

fn draw_hatch_in_path(
    surface: &mut Surface<'_>,
    path: Option<&Path>,
    bounds: Rect,
    clip_bounds: Rect,
    hatch: HatchPattern,
    color: Color,
) -> Result<(), PdfError> {
    if hatch.is_none()
        || path.is_none()
        || color.a <= 0.0
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return Ok(());
    }
    let Some(clamped) = intersect_rect(bounds, clip_bounds) else {
        return Ok(());
    };
    with_path_clip(surface, path, |surface| {
        draw_hatch_primitives(surface, clamped, None, hatch, color);
        Ok(())
    })
}

fn resolve_colormap(spec: &FigureSpec, name: &str, fallback: &str) -> Colormap {
    spec.resolve_colormap(name)
        .or_else(|_| spec.resolve_colormap(fallback))
        .unwrap_or_else(|_| Colormap::by_name("Fire").expect("built-in Fire colormap"))
}

fn draw_annotation(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    ann: &AnnotationSpec,
    x: f64,
    y: f64,
    theme: &Theme,
) {
    draw_annotation_styled(
        surface,
        fonts,
        &ann.text,
        x,
        y,
        ann.font_size.unwrap_or(theme.font_size),
        ann.font_weight,
        ann.italic,
        ann.color.unwrap_or(theme.label_color),
        ann.align,
        ann.valign,
        ann.linespacing,
        ann.rotation_deg,
        ann.border_color,
        ann.border_width,
        ann.bbox_facecolor,
        ann.bbox_edgecolor,
        ann.bbox_pad,
        ann.bbox_radius_pt,
        ann.bbox_linewidth,
        theme.axes_linewidth,
    );
}

fn finite_minmax(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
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
        (0.0, 1.0)
    } else if (hi - lo).abs() < 1e-15 {
        (lo - 0.5, hi + 0.5)
    } else {
        (lo, hi)
    }
}

fn draw_arrowhead(
    surface: &mut Surface<'_>,
    p_tail: [f64; 2],
    p_tip: [f64; 2],
    color: Color,
    head_length: f64,
    head_width: f64,
    max_len_frac: f64,
) -> Option<[f64; 2]> {
    let dx = p_tip[0] - p_tail[0];
    let dy = p_tip[1] - p_tail[1];
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-3 {
        return None;
    }
    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;
    let hl = head_length.min(len * max_len_frac);
    let base = [p_tip[0] - ux * hl, p_tip[1] - uy * hl];
    let head_poly = [
        p_tip,
        [
            base[0] + nx * 0.5 * head_width,
            base[1] + ny * 0.5 * head_width,
        ],
        [
            base[0] - nx * 0.5 * head_width,
            base[1] - ny * 0.5 * head_width,
        ],
    ];
    fill_stroke_polygon(surface, &head_poly, Some(color), None);
    Some(base)
}

// ---------------------------------------------------------------------------
// 2D Coordinate Mapping & Rendering
// ---------------------------------------------------------------------------

struct DataMapper2D<'a> {
    plot_box: Rect,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
}

impl<'a> DataMapper2D<'a> {
    fn from_axes(ax: &'a AxesSpec, layout: &AxesLayout) -> Self {
        Self {
            plot_box: layout.plot_box,
            x_bounds: layout.x_bounds,
            y_bounds: layout.y_bounds,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
        }
    }

    #[inline]
    fn map_x(&self, x: f64) -> Option<f64> {
        let t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if !t.is_finite() {
            return None;
        }
        let tx = if self.invert_x { 1.0 - t } else { t };
        Some(self.plot_box.x + tx * self.plot_box.width)
    }

    #[inline]
    fn map_y(&self, y: f64) -> Option<f64> {
        let t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if !t.is_finite() {
            return None;
        }
        let ty = if self.invert_y { 1.0 - t } else { t };
        Some(self.plot_box.y + (1.0 - ty) * self.plot_box.height)
    }

    #[inline]
    fn map_point(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        Some([self.map_x(x)?, self.map_y(y)?])
    }
}

fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

fn render_axes_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let mapper = DataMapper2D::from_axes(ax, ax_layout);
    let pie_only = is_pie_only(ax);

    // 1. Axes facecolor
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    fill_rect(surface, pb, bg);

    // 2. Grid lines (inside plot_box, under series; skipped for WCS which draws curved sky grid on top)
    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
    let default_grid = if pie_only || is_wcs {
        false
    } else {
        theme.axes_grid
    };
    let grid_x = !is_wcs && ax.config.grid_x.unwrap_or(default_grid);
    let grid_y = !is_wcs && ax.config.grid_y.unwrap_or(default_grid);
    let grid_minor_x = !is_wcs && !pie_only && ax_layout.grid_minor_x;
    let grid_minor_y = !is_wcs && !pie_only && ax_layout.grid_minor_y;
    let eff_grid_ls_base = ax_layout
        .grid_linestyle
        .or(ax.config.grid_linestyle)
        .unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = ax_layout
        .grid_linewidth
        .or(ax.config.grid_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = ax_layout
        .grid_alpha
        .or(ax.config.grid_alpha)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = ax_layout
        .grid_linestyle_x
        .or(ax.config.grid_linestyle_x)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_x = ax_layout
        .grid_linewidth_x
        .or(ax.config.grid_linewidth_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x = ax_layout
        .grid_alpha_x
        .or(ax.config.grid_alpha_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = ax_layout
        .grid_color_x
        .or(ax.config.grid_color_x)
        .unwrap_or(eff_grid_color_base);

    let grid_ls_y = ax_layout
        .grid_linestyle_y
        .or(ax.config.grid_linestyle_y)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_y = ax_layout
        .grid_linewidth_y
        .or(ax.config.grid_linewidth_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y = ax_layout
        .grid_alpha_y
        .or(ax.config.grid_alpha_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = ax_layout
        .grid_color_y
        .or(ax.config.grid_color_y)
        .unwrap_or(eff_grid_color_base);

    if grid_minor_x && grid_ls_x != LineStyle::None && grid_lw_x > 0.0 {
        let gm_color = grid_color_x.with_alpha(grid_color_x.a * grid_alpha_x * 0.5);
        let gm_lw = (grid_lw_x * 0.65).max(0.25);
        let gm_dash = grid_ls_x.dash_array(gm_lw);
        for &v in &ax_layout.x_ticks.minor {
            if let Some(cx) = mapper.map_x(v)
                && cx >= pb.x - 0.5
                && cx <= pb.right() + 0.5
            {
                stroke_line(
                    surface,
                    cx,
                    pb.y,
                    cx,
                    pb.bottom(),
                    gm_color,
                    gm_lw,
                    &gm_dash,
                    LineCap::Butt,
                );
            }
        }
    }
    if grid_minor_y && grid_ls_y != LineStyle::None && grid_lw_y > 0.0 {
        let gm_color = grid_color_y.with_alpha(grid_color_y.a * grid_alpha_y * 0.5);
        let gm_lw = (grid_lw_y * 0.65).max(0.25);
        let gm_dash = grid_ls_y.dash_array(gm_lw);
        for &v in &ax_layout.y_ticks.minor {
            if let Some(cy) = mapper.map_y(v)
                && cy >= pb.y - 0.5
                && cy <= pb.bottom() + 0.5
            {
                stroke_line(
                    surface,
                    pb.x,
                    cy,
                    pb.right(),
                    cy,
                    gm_color,
                    gm_lw,
                    &gm_dash,
                    LineCap::Butt,
                );
            }
        }
    }
    if grid_x && grid_ls_x != LineStyle::None && grid_lw_x > 0.0 {
        let gcolor = grid_color_x.with_alpha(grid_color_x.a * grid_alpha_x);
        let gdash = grid_ls_x.dash_array(grid_lw_x);
        for t in &ax_layout.x_ticks.major {
            if let Some(cx) = mapper.map_x(t.value)
                && cx >= pb.x - 0.5
                && cx <= pb.right() + 0.5
            {
                stroke_line(
                    surface,
                    cx,
                    pb.y,
                    cx,
                    pb.bottom(),
                    gcolor,
                    grid_lw_x,
                    &gdash,
                    LineCap::Butt,
                );
            }
        }
    }
    if grid_y && grid_ls_y != LineStyle::None && grid_lw_y > 0.0 {
        let gcolor = grid_color_y.with_alpha(grid_color_y.a * grid_alpha_y);
        let gdash = grid_ls_y.dash_array(grid_lw_y);
        for t in &ax_layout.y_ticks.major {
            if let Some(cy) = mapper.map_y(t.value)
                && cy >= pb.y - 0.5
                && cy <= pb.bottom() + 0.5
            {
                stroke_line(
                    surface,
                    pb.x,
                    cy,
                    pb.right(),
                    cy,
                    gcolor,
                    grid_lw_y,
                    &gdash,
                    LineCap::Butt,
                );
            }
        }
    }

    // 3. Series, patches, annotations & twin series clipped to plot_box
    with_rect_clip(surface, pb, |surface| {
        // Host series + patches interleaved by zorder
        render_interleaved_series_and_patches_2d(surface, spec, ax, &mapper, theme, fonts)?;
        render_annotations_2d(surface, &ax.annotations, &mapper, pb, theme, fonts);
        if let AxesProjection::Wcs(wcs) = &ax.projection {
            render_wcs_overlays(surface, ax, ax_layout, wcs, &mapper, theme, fonts);
        }

        // Twin X (right Y-axis) series & patches
        if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), ax_layout.twin_x.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ax_layout.x_bounds,
                y_bounds: tx_layout.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
            };
            render_interleaved_series_and_patches_2d(
                surface,
                spec,
                tx,
                &twin_mapper,
                theme,
                fonts,
            )?;
            render_annotations_2d(surface, &tx.annotations, &twin_mapper, pb, theme, fonts);
        }

        // Twin Y (top X-axis) series & patches
        if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), ax_layout.twin_y.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ty_layout.bounds,
                y_bounds: ax_layout.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
            };
            render_interleaved_series_and_patches_2d(
                surface,
                spec,
                ty,
                &twin_mapper,
                theme,
                fonts,
            )?;
            render_annotations_2d(surface, &ty.annotations, &twin_mapper, pb, theme, fonts);
        }

        // Extra twins series & patches
        for (twin, tl) in ax.extra_twins.iter().zip(ax_layout.extra_twins.iter()) {
            let kind = tl
                .kind
                .or(twin.twin_kind)
                .unwrap_or(plotato_core::TwinKind::TwinX);
            let twin_mapper = match kind {
                plotato_core::TwinKind::TwinX => DataMapper2D {
                    plot_box: pb,
                    x_bounds: ax_layout.x_bounds,
                    y_bounds: tl.bounds,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                },
                plotato_core::TwinKind::TwinY => DataMapper2D {
                    plot_box: pb,
                    x_bounds: tl.bounds,
                    y_bounds: ax_layout.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                },
            };
            render_interleaved_series_and_patches_2d(
                surface,
                spec,
                twin,
                &twin_mapper,
                theme,
                fonts,
            )?;
            render_annotations_2d(surface, &twin.annotations, &twin_mapper, pb, theme, fonts);
        }

        Ok(())
    })?;

    // 4. Spines, ticks & tick labels
    if !pie_only || ax.config.spines.is_some() {
        let mut spines = ax.config.spines.unwrap_or(theme.axes_spines);
        if ax.twin_x.is_some() && ax.config.spines.is_none() {
            spines.right = true;
        }
        if ax.twin_y.is_some() && ax.config.spines.is_none() {
            spines.top = true;
        }
        let lw = ax_layout
            .spine_linewidth
            .or(ax.config.spine_linewidth)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.axes_linewidth);
        let lw_left = ax_layout
            .spine_lw_left
            .or(ax.config.spine_lw_left)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let lw_right = ax_layout
            .spine_lw_right
            .or(ax.config.spine_lw_right)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let lw_bottom = ax_layout
            .spine_lw_bottom
            .or(ax.config.spine_lw_bottom)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let lw_top = ax_layout
            .spine_lw_top
            .or(ax.config.spine_lw_top)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let ec = theme.axes_edgecolor;

        // Spine clipping bounds in canvas points
        let x_sb = ax_layout.spine_x_bounds.or(ax.config.x_bounds);
        let y_sb = ax_layout.spine_y_bounds.or(ax.config.y_bounds);
        let (sx0, sx1, x_clipped) = if let Some((lo, hi)) = x_sb
            && let (Some(p0), Some(p1)) = (mapper.map_x(lo), mapper.map_x(hi))
        {
            (
                p0.min(p1).clamp(pb.x, pb.right()),
                p0.max(p1).clamp(pb.x, pb.right()),
                true,
            )
        } else {
            (pb.x, pb.right(), false)
        };
        let (sy0, sy1, y_clipped) = if let Some((lo, hi)) = y_sb
            && let (Some(p0), Some(p1)) = (mapper.map_y(lo), mapper.map_y(hi))
        {
            (
                p0.min(p1).clamp(pb.y, pb.bottom()),
                p0.max(p1).clamp(pb.y, pb.bottom()),
                true,
            )
        } else {
            (pb.y, pb.bottom(), false)
        };

        let x_loc = ax_layout
            .x_spine_loc
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let y_loc = ax_layout
            .y_spine_loc
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());

        let (draw_x_bottom, draw_x_top, y_xspine) = match x_loc.as_deref() {
            Some("zero") => {
                let yz = mapper
                    .map_y(0.0)
                    .map(|y| y.clamp(pb.y, pb.bottom()))
                    .unwrap_or(pb.bottom());
                (true, ax.twin_y.is_some(), yz)
            }
            Some("center") => (true, ax.twin_y.is_some(), pb.center_y()),
            Some("top") => (false, true, pb.y),
            Some("neither" | "none") => (false, ax.twin_y.is_some(), pb.bottom()),
            _ => (spines.bottom, spines.top, pb.bottom()),
        };

        let (draw_y_left, draw_y_right, x_yspine) = match y_loc.as_deref() {
            Some("zero") => {
                let xz = mapper
                    .map_x(0.0)
                    .map(|x| x.clamp(pb.x, pb.right()))
                    .unwrap_or(pb.x);
                (true, ax.twin_x.is_some(), xz)
            }
            Some("center") => (true, ax.twin_x.is_some(), pb.center_x()),
            Some("right") => (false, true, pb.right()),
            Some("neither" | "none") => (false, ax.twin_x.is_some(), pb.x),
            _ => (spines.left, spines.right, pb.x),
        };

        let all_spines_col =
            if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
                ax.config.x_color
            } else {
                None
            };
        let x_ec = ax.config.x_color.unwrap_or(ec);
        let y_ec = ax.config.y_color.unwrap_or(ec);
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
        let x_tick_on_top = match ax_layout.x_tick_loc {
            Some(Side::Top) => true,
            Some(Side::Bottom) => false,
            _ => matches!(x_loc.as_deref(), Some("top")),
        };
        let y_tick_on_right = match ax_layout.y_tick_loc {
            Some(Side::Right) => true,
            Some(Side::Left) => false,
            _ => matches!(y_loc.as_deref(), Some("right")),
        };

        let x_cap = if x_clipped {
            LineCap::Butt
        } else {
            LineCap::Square
        };
        let y_cap = if y_clipped {
            LineCap::Butt
        } else {
            LineCap::Square
        };

        if draw_y_left && sy1 > sy0 && lw_left > 0.0 {
            let lc = ax.config.spine_color_left.unwrap_or_else(|| {
                all_spines_col.unwrap_or(if y_tick_on_right { ec } else { y_ec })
            });
            stroke_line(
                surface,
                x_yspine,
                sy0,
                x_yspine,
                sy1,
                lc,
                lw_left,
                &[],
                y_cap,
            );
        }
        if draw_y_right && sy1 > sy0 && lw_right > 0.0 {
            let rc = ax.config.spine_color_right.unwrap_or_else(|| {
                all_spines_col.unwrap_or(if y_tick_on_right { y_ec } else { ec })
            });
            stroke_line(
                surface,
                pb.right(),
                sy0,
                pb.right(),
                sy1,
                rc,
                lw_right,
                &[],
                y_cap,
            );
        }
        if draw_x_bottom && sx1 > sx0 && lw_bottom > 0.0 {
            let bc = ax
                .config
                .spine_color_bottom
                .unwrap_or_else(|| all_spines_col.unwrap_or(if x_tick_on_top { ec } else { x_ec }));
            stroke_line(
                surface,
                sx0,
                y_xspine,
                sx1,
                y_xspine,
                bc,
                lw_bottom,
                &[],
                x_cap,
            );
        }
        if draw_x_top && sx1 > sx0 && lw_top > 0.0 {
            let tc = ax
                .config
                .spine_color_top
                .unwrap_or_else(|| all_spines_col.unwrap_or(if x_tick_on_top { x_ec } else { ec }));
            stroke_line(surface, sx0, pb.y, sx1, pb.y, tc, lw_top, &[], x_cap);
        }

        let dir_x = ax_layout.tick_dir_x.unwrap_or(theme.tick_direction);
        let dir_y = ax_layout.tick_dir_y.unwrap_or(theme.tick_direction);
        let hide_x_ticks = ax_layout.xtick_loc == Some(TickLoc::Neither);
        let hide_y_ticks = ax_layout.ytick_loc == Some(TickLoc::Neither);
        let major_len_x = if hide_x_ticks {
            0.0
        } else {
            ax_layout
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size)
        };
        let major_len_y = if hide_y_ticks {
            0.0
        } else {
            ax_layout
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size)
        };
        let major_w_x = ax_layout
            .xtick_width_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.tick_major_width);
        let major_w_y = ax_layout
            .ytick_width_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.tick_major_width);
        let minor_len_x = if hide_x_ticks {
            0.0
        } else if let Some(v) = ax_layout.xtick_minor_len_pt.filter(|v| v.is_finite()) {
            v.max(0.0)
        } else if ax_layout.xtick_len_pt.is_some() {
            major_len_x * 0.6
        } else {
            theme.tick_minor_size
        };
        let minor_len_y = if hide_y_ticks {
            0.0
        } else if let Some(v) = ax_layout.ytick_minor_len_pt.filter(|v| v.is_finite()) {
            v.max(0.0)
        } else if ax_layout.ytick_len_pt.is_some() {
            major_len_y * 0.6
        } else {
            theme.tick_minor_size
        };
        let minor_w_x = if ax_layout.xtick_width_pt.is_some() {
            (major_w_x * 0.75).max(0.25)
        } else {
            theme.tick_minor_width
        };
        let minor_w_y = if ax_layout.ytick_width_pt.is_some() {
            (major_w_y * 0.75).max(0.25)
        } else {
            theme.tick_minor_width
        };
        let tick_in_out = |size: f64, dir: TickDirection| -> (f64, f64) {
            match dir {
                TickDirection::Out => (0.0, size),
                TickDirection::In => (size, 0.0),
                TickDirection::InOut => (0.5 * size, 0.5 * size),
            }
        };
        let out_reserve_dir = |size: f64, dir: TickDirection| -> f64 {
            match dir {
                TickDirection::Out | TickDirection::InOut => size,
                TickDirection::In => 0.0,
            }
        };
        let (tick_in_x, tick_out_x) = tick_in_out(major_len_x, dir_x);
        let (minor_in_x, minor_out_x) = tick_in_out(minor_len_x, dir_x);
        let out_reserve_x = out_reserve_dir(major_len_x, dir_x);
        let (tick_in_y, tick_out_y) = tick_in_out(major_len_y, dir_y);
        let (minor_in_y, minor_out_y) = tick_in_out(minor_len_y, dir_y);
        let out_reserve_y = out_reserve_dir(major_len_y, dir_y);

        let tick_fs_x = ax_layout
            .tick_label_size_x
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.tick_label_size);
        let tick_fs_y = ax_layout
            .tick_label_size_y
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.tick_label_size);
        let tick_w_x_font = ax_layout.tick_label_weight_x.unwrap_or(FontWeight::Normal);
        let tick_w_y_font = ax_layout.tick_label_weight_y.unwrap_or(FontWeight::Normal);

        let (x_ticks_bot, x_ticks_top) =
            resolve_x_tick_sides(ax_layout.x_tick_loc, ax_layout.xtick_loc);
        let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
            ax_layout.show_x_ticklabels,
            ax_layout.x_tick_loc,
            ax_layout.xtick_loc,
            ax_layout.xtick_label_loc,
        );
        let draw_x_ticks_bot = x_ticks_bot
            && (draw_x_bottom
                || ax_layout.x_tick_loc == Some(Side::Bottom)
                || matches!(ax_layout.xtick_loc, Some(TickLoc::Bottom | TickLoc::Both)));
        let draw_x_ticks_top = x_ticks_top
            && (draw_x_top
                || ax_layout.x_tick_loc == Some(Side::Top)
                || matches!(ax_layout.xtick_loc, Some(TickLoc::Top | TickLoc::Both)));

        // Host X ticks
        for (draw_side, x_tick_y, is_top) in [
            (draw_x_ticks_bot, y_xspine, false),
            (draw_x_ticks_top, pb.y, true),
        ] {
            if !draw_side {
                continue;
            }
            let (ty0, ty1) = if is_top {
                (x_tick_y - tick_out_x, x_tick_y + tick_in_x)
            } else {
                (x_tick_y - tick_in_x, x_tick_y + tick_out_x)
            };
            let (my0, my1) = if is_top {
                (x_tick_y - minor_out_x, x_tick_y + minor_in_x)
            } else {
                (x_tick_y - minor_in_x, x_tick_y + minor_out_x)
            };
            if major_len_x > 0.0 {
                for tick in &ax_layout.x_ticks.major {
                    if let Some(cx) = mapper.map_x(tick.value)
                        && cx >= sx0 - 0.5
                        && cx <= sx1 + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            ty0,
                            cx,
                            ty1,
                            x_tick_col,
                            major_w_x,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) && minor_len_x > 0.0 {
                for &v in &ax_layout.x_ticks.minor {
                    if let Some(cx) = mapper.map_x(v)
                        && cx >= sx0 - 0.5
                        && cx <= sx1 + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            my0,
                            cx,
                            my1,
                            x_minor_tick_col,
                            minor_w_x,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
        }
        if x_lbls_bot || x_lbls_top {
            let rot = ax_layout.tick_rotation_x;
            let theta = rot.to_radians().abs();
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            for tick in &ax_layout.x_ticks.major {
                if tick.label.is_empty() {
                    continue;
                }
                if let Some(cx) = mapper.map_x(tick.value)
                    && cx >= sx0 - 1.0
                    && cx <= sx1 + 1.0
                {
                    let tw = fonts.measure_line_width(&tick.label, tick_fs_x, tick_w_x_font);
                    let th = tick_fs_x * 1.22;
                    let proj_h = tw * sin_t + th * cos_t;
                    if x_lbls_bot {
                        let ty = y_xspine + out_reserve_x + theme.tick_major_pad + 0.5 * proj_h;
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            cx,
                            ty,
                            tick_fs_x,
                            tick_w_x_font,
                            x_tick_label_col,
                            TextAlign::Center,
                            -rot,
                        );
                    }
                    if x_lbls_top {
                        let ty = pb.y - out_reserve_x - theme.tick_major_pad - 0.5 * proj_h;
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            cx,
                            ty,
                            tick_fs_x,
                            tick_w_x_font,
                            x_tick_label_col,
                            TextAlign::Center,
                            -rot,
                        );
                    }
                }
            }
        }

        // Host Y ticks
        let (y_ticks_left, y_ticks_right) =
            resolve_y_tick_sides(ax_layout.y_tick_loc, ax_layout.ytick_loc);
        let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
            ax_layout.show_y_ticklabels,
            ax_layout.y_tick_loc,
            ax_layout.ytick_loc,
            ax_layout.ytick_label_loc,
        );
        let draw_y_ticks_left = y_ticks_left
            && (draw_y_left
                || ax_layout.y_tick_loc == Some(Side::Left)
                || matches!(ax_layout.ytick_loc, Some(TickLoc::Left | TickLoc::Both)));
        let draw_y_ticks_right = y_ticks_right
            && (draw_y_right
                || ax_layout.y_tick_loc == Some(Side::Right)
                || matches!(ax_layout.ytick_loc, Some(TickLoc::Right | TickLoc::Both)));
        for (draw_side, y_tick_x, is_right) in [
            (draw_y_ticks_left, x_yspine, false),
            (draw_y_ticks_right, pb.right(), true),
        ] {
            if !draw_side {
                continue;
            }
            let (tx0, tx1) = if is_right {
                (y_tick_x - tick_in_y, y_tick_x + tick_out_y)
            } else {
                (y_tick_x - tick_out_y, y_tick_x + tick_in_y)
            };
            let (mx0, mx1) = if is_right {
                (y_tick_x - minor_in_y, y_tick_x + minor_out_y)
            } else {
                (y_tick_x - minor_out_y, y_tick_x + minor_in_y)
            };
            if major_len_y > 0.0 {
                for tick in &ax_layout.y_ticks.major {
                    if let Some(cy) = mapper.map_y(tick.value)
                        && cy >= sy0 - 0.5
                        && cy <= sy1 + 0.5
                    {
                        stroke_line(
                            surface,
                            tx0,
                            cy,
                            tx1,
                            cy,
                            y_tick_col,
                            major_w_y,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) && minor_len_y > 0.0 {
                for &v in &ax_layout.y_ticks.minor {
                    if let Some(cy) = mapper.map_y(v)
                        && cy >= sy0 - 0.5
                        && cy <= sy1 + 0.5
                    {
                        stroke_line(
                            surface,
                            mx0,
                            cy,
                            mx1,
                            cy,
                            y_minor_tick_col,
                            minor_w_y,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
        }
        if y_lbls_left || y_lbls_right {
            let rot_y = ax_layout.tick_rotation_y;
            let rotated_y = rot_y.is_finite() && rot_y.abs() > 1e-4;
            let theta_y = rot_y.to_radians().abs();
            let cos_y = theta_y.cos();
            let sin_y = theta_y.sin();
            for tick in &ax_layout.y_ticks.major {
                if tick.label.is_empty() {
                    continue;
                }
                if let Some(cy) = mapper.map_y(tick.value)
                    && cy >= sy0 - 1.0
                    && cy <= sy1 + 1.0
                {
                    for (show_side, y_tick_x, is_right) in [
                        (y_lbls_left, x_yspine, false),
                        (y_lbls_right, pb.right(), true),
                    ] {
                        if !show_side {
                            continue;
                        }
                        if rotated_y {
                            let tw =
                                fonts.measure_line_width(&tick.label, tick_fs_y, tick_w_y_font);
                            let th = tick_fs_y * 1.22;
                            let proj_w = tw * cos_y + th * sin_y;
                            let cx_lbl = if is_right {
                                y_tick_x + out_reserve_y + theme.tick_major_pad + 0.5 * proj_w
                            } else {
                                y_tick_x - out_reserve_y - theme.tick_major_pad - 0.5 * proj_w
                            };
                            draw_text_anchored(
                                surface,
                                fonts,
                                &tick.label,
                                cx_lbl,
                                cy,
                                tick_fs_y,
                                tick_w_y_font,
                                y_tick_label_col,
                                TextAlign::Center,
                                -rot_y,
                            );
                        } else {
                            let (label_x, align) = if is_right {
                                (
                                    y_tick_x + out_reserve_y + theme.tick_major_pad,
                                    TextAlign::Left,
                                )
                            } else {
                                (
                                    y_tick_x - out_reserve_y - theme.tick_major_pad,
                                    TextAlign::Right,
                                )
                            };
                            draw_text_anchored(
                                surface,
                                fonts,
                                &tick.label,
                                label_x,
                                cy,
                                tick_fs_y,
                                tick_w_y_font,
                                y_tick_label_col,
                                align,
                                0.0,
                            );
                        }
                    }
                }
            }
        }

        // Twin X ticks, tick labels & right ylabel
        if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), ax_layout.twin_x.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ax_layout.x_bounds,
                y_bounds: tx_layout.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
            };
            let tx_accent = tx.config.y_color;
            if let Some(sc) = tx.config.spine_color_right.or(tx_accent)
                && theme.axes_linewidth > 0.0
                && sc.a > 0.0
            {
                stroke_line(
                    surface,
                    pb.right(),
                    pb.y,
                    pb.right(),
                    pb.bottom(),
                    sc,
                    theme.axes_linewidth,
                    &[],
                    LineCap::Square,
                );
            }
            let tx_tick_col = tx
                .config
                .tick_color_y
                .or(tx_accent)
                .unwrap_or(theme.tick_color);
            let tx_minor_tick_col = tx.config.tick_minor_color_y.unwrap_or(tx_tick_col);
            let tx_tick_label_col = tx
                .config
                .tick_label_color_y
                .or(tx_accent)
                .unwrap_or(theme.tick_color);
            let tx_tick_fs = tx
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let (tw_tick_in, tw_tick_out) =
                tick_in_out(theme.tick_major_size, theme.tick_direction);
            let (tw_min_in, tw_min_out) = tick_in_out(theme.tick_minor_size, theme.tick_direction);
            let tw_out_reserve = out_reserve_dir(theme.tick_major_size, theme.tick_direction);
            let label_x = pb.right() + tw_out_reserve + theme.tick_major_pad;
            for tick in &tx_layout.ticks.major {
                if let Some(cy) = twin_mapper.map_y(tick.value)
                    && cy >= pb.y - 0.5
                    && cy <= pb.bottom() + 0.5
                {
                    stroke_line(
                        surface,
                        pb.right() - tw_tick_in,
                        cy,
                        pb.right() + tw_tick_out,
                        cy,
                        tx_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                    if !tick.label.is_empty() {
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            label_x,
                            cy,
                            tx_tick_fs,
                            FontWeight::Normal,
                            tx_tick_label_col,
                            TextAlign::Left,
                            0.0,
                        );
                    }
                }
            }
            if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
                for &v in &tx_layout.ticks.minor {
                    if let Some(cy) = twin_mapper.map_y(v)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            pb.right() - tw_min_in,
                            cy,
                            pb.right() + tw_min_out,
                            cy,
                            tx_minor_tick_col,
                            theme.tick_minor_width,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if let Some(ref lbl) = tx_layout.label {
                draw_positioned_text(surface, fonts, lbl);
            }
        }

        // Twin Y ticks, tick labels & top xlabel
        if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), ax_layout.twin_y.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ty_layout.bounds,
                y_bounds: ax_layout.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
            };
            let ty_accent = ty.config.x_color;
            if let Some(sc) = ty.config.spine_color_top.or(ty_accent)
                && theme.axes_linewidth > 0.0
                && sc.a > 0.0
            {
                stroke_line(
                    surface,
                    pb.x,
                    pb.y,
                    pb.right(),
                    pb.y,
                    sc,
                    theme.axes_linewidth,
                    &[],
                    LineCap::Square,
                );
            }
            let ty_tick_col = ty
                .config
                .tick_color_x
                .or(ty_accent)
                .unwrap_or(theme.tick_color);
            let ty_minor_tick_col = ty.config.tick_minor_color_x.unwrap_or(ty_tick_col);
            let ty_tick_label_col = ty
                .config
                .tick_label_color_x
                .or(ty_accent)
                .unwrap_or(theme.tick_color);
            let ty_tick_fs = ty
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let (tw_tick_in, tw_tick_out) =
                tick_in_out(theme.tick_major_size, theme.tick_direction);
            let (tw_min_in, tw_min_out) = tick_in_out(theme.tick_minor_size, theme.tick_direction);
            let tw_out_reserve = out_reserve_dir(theme.tick_major_size, theme.tick_direction);
            let th = ty_tick_fs * 1.22;
            let label_y = pb.y - tw_out_reserve - theme.tick_major_pad - 0.5 * th;
            for tick in &ty_layout.ticks.major {
                if let Some(cx) = twin_mapper.map_x(tick.value)
                    && cx >= pb.x - 0.5
                    && cx <= pb.right() + 0.5
                {
                    stroke_line(
                        surface,
                        cx,
                        pb.y - tw_tick_out,
                        cx,
                        pb.y + tw_tick_in,
                        ty_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                    if !tick.label.is_empty() {
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            cx,
                            label_y,
                            ty_tick_fs,
                            FontWeight::Normal,
                            ty_tick_label_col,
                            TextAlign::Center,
                            0.0,
                        );
                    }
                }
            }
            if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
                for &v in &ty_layout.ticks.minor {
                    if let Some(cx) = twin_mapper.map_x(v)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            pb.y - tw_min_out,
                            cx,
                            pb.y + tw_min_in,
                            ty_minor_tick_col,
                            theme.tick_minor_width,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if let Some(ref lbl) = ty_layout.label {
                draw_positioned_text(surface, fonts, lbl);
            }
        }
    }

    // 4b. Secondary axes (outward ticks, tick labels, and positioned label)
    if !ax_layout.secondary_axes.is_empty() {
        render_secondary_axes(surface, ax_layout, &mapper, theme, fonts);
    }

    // 5. Labels & titles
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

fn render_secondary_axes(
    surface: &mut Surface<'_>,
    ax_layout: &AxesLayout,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = ax_layout.plot_box;
    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_mark_x = match ax_layout.tick_dir_x.unwrap_or(theme.tick_direction) {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_mark_y = match ax_layout.tick_dir_y.unwrap_or(theme.tick_direction) {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_fs_x = ax_layout
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax_layout
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_ticks_on_top = ax_layout.x_tick_loc == Some(Side::Top);
    let y_ticks_on_right = ax_layout.y_tick_loc == Some(Side::Right);

    let host_x_tick_space = if ax_layout.show_x_ticklabels && !ax_layout.x_ticks.major.is_empty() {
        let theta = ax_layout.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = ax_layout
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, tick_fs_x, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark_x + theme.tick_major_pad + max_h
    } else if !ax_layout.x_ticks.major.is_empty() {
        tick_mark_x
    } else {
        0.0
    };
    let host_y_tick_space = if ax_layout.show_y_ticklabels && !ax_layout.y_ticks.major.is_empty() {
        let theta = ax_layout.tick_rotation_y.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_w = ax_layout
            .y_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, tick_fs_y, false);
                tw * cos_t + th * sin_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark_y + theme.tick_major_pad + max_w
    } else if !ax_layout.y_ticks.major.is_empty() {
        tick_mark_y
    } else {
        0.0
    };

    let mut top_off = if x_ticks_on_top {
        host_x_tick_space
    } else {
        0.0
    } + if let Some(ref ty) = ax_layout.twin_y {
        let ts = if ty.ticks.major.is_empty() {
            0.0
        } else {
            let max_h = ty
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        };
        let ls = ty
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut right_off = if y_ticks_on_right {
        host_y_tick_space
    } else {
        0.0
    } + if let Some(ref tx) = ax_layout.twin_x {
        let ts = if tx.ticks.major.is_empty() {
            0.0
        } else {
            let max_w = tx
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };
        let ls = tx
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut bottom_off = {
        let ts = if x_ticks_on_top {
            0.0
        } else {
            host_x_tick_space
        };
        let ls = ax_layout
            .xlabel
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, l.font_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    };

    let mut left_off = {
        let ts = if y_ticks_on_right {
            0.0
        } else {
            host_y_tick_space
        };
        let ls = ax_layout
            .ylabel
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, l.font_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    };

    let out_tick = theme.tick_major_size;
    let lw = theme.axes_linewidth;
    let ec = theme.axes_edgecolor;

    for sec in &ax_layout.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };
        let label_space = sec
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);

        match sec.side {
            Side::Top => {
                let y_spine = pb.y - top_off;
                stroke_line(
                    surface,
                    pb.x,
                    y_spine,
                    pb.right(),
                    y_spine,
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cx) = mapper.map_x(*host_val)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            y_spine - out_tick,
                            cx,
                            y_spine,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                            let ty = y_spine - out_tick - theme.tick_major_pad - 0.5 * th;
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                cx,
                                ty,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Center,
                                0.0,
                            );
                        }
                    }
                }
                top_off += tick_space + label_space;
            }
            Side::Bottom => {
                let y_spine = pb.bottom() + bottom_off;
                stroke_line(
                    surface,
                    pb.x,
                    y_spine,
                    pb.right(),
                    y_spine,
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cx) = mapper.map_x(*host_val)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            y_spine,
                            cx,
                            y_spine + out_tick,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                            let ty = y_spine + out_tick + theme.tick_major_pad + 0.5 * th;
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                cx,
                                ty,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Center,
                                0.0,
                            );
                        }
                    }
                }
                bottom_off += tick_space + label_space;
            }
            Side::Right => {
                let x_spine = pb.right() + right_off;
                stroke_line(
                    surface,
                    x_spine,
                    pb.y,
                    x_spine,
                    pb.bottom(),
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                let lx = x_spine + out_tick + theme.tick_major_pad;
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cy) = mapper.map_y(*host_val)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            x_spine,
                            cy,
                            x_spine + out_tick,
                            cy,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                lx,
                                cy,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Left,
                                0.0,
                            );
                        }
                    }
                }
                right_off += tick_space + label_space;
            }
            Side::Left => {
                let x_spine = pb.x - left_off;
                stroke_line(
                    surface,
                    x_spine,
                    pb.y,
                    x_spine,
                    pb.bottom(),
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                let lx = x_spine - out_tick - theme.tick_major_pad;
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cy) = mapper.map_y(*host_val)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            x_spine - out_tick,
                            cy,
                            x_spine,
                            cy,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                lx,
                                cy,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Right,
                                0.0,
                            );
                        }
                    }
                }
                left_off += tick_space + label_space;
            }
        }

        if let Some(ref lbl) = sec.label {
            draw_positioned_text(surface, fonts, lbl);
        }
    }
}

fn draw_styled_positioned_text(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    t: &plotato_layout::PositionedText,
    border: bool,
    bbox: bool,
) {
    if bbox {
        let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
            &t.text,
            t.font_size,
            t.weight == FontWeight::Bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            &fonts.family_spec,
            crate::font::active_pdf_text_mode().into(),
        );
        let pad_x = 2.5;
        let pad_y = 1.5;
        let bx = match t.align {
            TextAlign::Left => t.x - pad_x,
            TextAlign::Center => t.x - 0.5 * tw - pad_x,
            TextAlign::Right => t.x - tw - pad_x,
        };
        let by = t.y - 0.5 * th - pad_y;
        let r = Rect::new(bx, by, tw + 2.0 * pad_x, th + 2.0 * pad_y);
        let pts = rounded_rect_points(r, 1.5);
        fill_stroke_polygon(
            surface,
            &pts,
            Some(Color::WHITE.with_alpha(0.82)),
            Some((Color::BLACK.with_alpha(0.65), 0.5)),
        );
    }
    if border {
        draw_positioned_text_with_halo(surface, fonts, t, Color::WHITE, 2.5);
    } else {
        draw_positioned_text(surface, fonts, t);
    }
}

fn rounded_rect_points(r: Rect, radius: f64) -> Vec<[f64; 2]> {
    let rx = radius.clamp(0.0, 0.5 * r.width.min(r.height));
    if rx <= 1e-4 {
        return vec![
            [r.x, r.y],
            [r.right(), r.y],
            [r.right(), r.bottom()],
            [r.x, r.bottom()],
        ];
    }
    let segs = 6usize;
    let mut pts = Vec::with_capacity(4 * (segs + 1));
    let corners = [
        (r.right() - rx, r.y + rx, -std::f64::consts::FRAC_PI_2, 0.0),
        (
            r.right() - rx,
            r.bottom() - rx,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ),
        (
            r.x + rx,
            r.bottom() - rx,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ),
        (
            r.x + rx,
            r.y + rx,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
    ];
    for (cx, cy, a0, a1) in corners {
        for k in 0..=segs {
            let a = a0 + (a1 - a0) * (k as f64) / (segs as f64);
            pts.push([cx + rx * a.cos(), cy + rx * a.sin()]);
        }
    }
    pts
}

fn draw_axes_texts(surface: &mut Surface<'_>, ax_layout: &AxesLayout, fonts: &FontPack) {
    if let Some(ref t) = ax_layout.title {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    for t in &ax_layout.extra_titles {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    if let Some(ref abc) = ax_layout.abc_label {
        let pb = ax_layout.plot_box;
        let inside_plot =
            abc.x >= pb.x && abc.x <= pb.right() && abc.y >= pb.y && abc.y <= pb.bottom();
        draw_styled_positioned_text(
            surface,
            fonts,
            abc,
            ax_layout.abc_border || inside_plot,
            ax_layout.abc_bbox,
        );
    }
    if let Some(ref xl) = ax_layout.xlabel {
        draw_positioned_text(surface, fonts, xl);
    }
    if let Some(ref yl) = ax_layout.ylabel {
        draw_positioned_text(surface, fonts, yl);
    }
}

fn render_annotations_2d(
    surface: &mut Surface<'_>,
    annotations: &[plotato_core::AnnotationSpec],
    mapper: &DataMapper2D<'_>,
    pb: Rect,
    theme: &Theme,
    fonts: &FontPack,
) {
    for ann in annotations {
        let pos = if ann.in_axes_fraction {
            Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
        } else {
            mapper.map_point(ann.x, ann.y)
        };
        if let Some([ax_x, ax_y]) = pos {
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }
}

// ---------------------------------------------------------------------------
// PatchSpec Rendering (all 8 variants)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
fn render_single_ref_line_2d(
    surface: &mut Surface<'_>,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
) {
    let pb = mapper.plot_box;
    match patch {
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
            if let Some(cy) = mapper.map_y(*y)
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
            {
                let x0 = pb.x + xmin_frac * pb.width;
                let x1 = pb.x + xmax_frac * pb.width;
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    x0,
                    cy,
                    x1,
                    cy,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    LineCap::Butt,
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
            if let Some(cx) = mapper.map_x(*x)
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
            {
                let y0 = pb.bottom() - ymin_frac * pb.height;
                let y1 = pb.bottom() - ymax_frac * pb.height;
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    cx,
                    y0,
                    cx,
                    y1,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    LineCap::Butt,
                );
            }
        }
        _ => {}
    }
}

fn render_interleaved_series_and_patches_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Image { .. }
                    | SeriesSpec::QuadMesh { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::Contour { filled: true, .. }
            ) && series_zorder(s) <= 1
        })
        .map(series_zorder)
        .max();

    if max_bg_raster_z.is_some() {
        let span_refs: Vec<PatchSpec> = ax
            .patches
            .iter()
            .filter(|p| {
                matches!(
                    p,
                    PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
                )
            })
            .cloned()
            .collect();
        if !span_refs.is_empty() {
            render_patches_2d(surface, &span_refs, mapper, ax.config.hatch, theme, fonts)?;
        }
    } else {
        render_reference_patches_2d(surface, &ax.patches, mapper, ax.config.hatch, theme, fonts)?;
    }

    let mut items: Vec<(i32, u8, usize)> = Vec::with_capacity(ax.series.len() + ax.patches.len());
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, p) in ax.patches.iter().enumerate() {
        if let Some(z) = p.zorder() {
            let kind = if p.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        } else if let Some(bg_z) = max_bg_raster_z
            && matches!(p, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
        {
            items.push((bg_z, 2, j));
        }
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));
    for (_, kind, idx) in items {
        if kind == 1 {
            render_series_2d(
                surface,
                spec,
                &ax.series[idx],
                mapper,
                &ax.config.color_norm,
                ax.config.hatch,
                theme,
                fonts,
            )?;
        } else {
            render_patches_2d(
                surface,
                std::slice::from_ref(&ax.patches[idx]),
                mapper,
                ax.config.hatch,
                theme,
                fonts,
            )?;
        }
    }

    render_shape_patches_2d(surface, &ax.patches, mapper, ax.config.hatch, theme, fonts)?;
    Ok(())
}

fn render_reference_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| {
            matches!(
                p,
                PatchSpec::HSpan { zorder: None, .. }
                    | PatchSpec::VSpan { zorder: None, .. }
                    | PatchSpec::HLine { zorder: None, .. }
                    | PatchSpec::VLine { zorder: None, .. }
            )
        })
        .cloned()
        .collect();
    if refs.is_empty() {
        return Ok(());
    }
    render_patches_2d(surface, &refs, mapper, axes_hatch, theme, fonts)
}

fn render_shape_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let shape_only: Vec<&PatchSpec> = patches
        .iter()
        .filter(|p| p.zorder().is_none() && !p.is_reference())
        .collect();
    if shape_only.is_empty() {
        return Ok(());
    }
    let cloned: Vec<PatchSpec> = shape_only.into_iter().cloned().collect();
    render_patches_2d(surface, &cloned, mapper, axes_hatch, theme, fonts)
}

fn render_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = mapper.plot_box;
    for patch in patches {
        match patch {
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
                if let Some(cy) = mapper.map_y(*y)
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let x0 = pb.x + xmin_frac * pb.width;
                    let x1 = pb.x + xmax_frac * pb.width;
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_line(
                        surface,
                        x0,
                        cy,
                        x1,
                        cy,
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        LineCap::Butt,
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
                if let Some(cx) = mapper.map_x(*x)
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let y0 = pb.bottom() - ymin_frac * pb.height;
                    let y1 = pb.bottom() - ymax_frac * pb.height;
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_line(
                        surface,
                        cx,
                        y0,
                        cx,
                        y1,
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        LineCap::Butt,
                    );
                }
            }
            PatchSpec::HSpan {
                ymin,
                ymax,
                xmin_frac,
                xmax_frac,
                color,
                alpha,
                edgecolor,
                linewidth,
                hatch,
                ..
            } => {
                if let (Some(y0), Some(y1)) = (mapper.map_y(*ymin), mapper.map_y(*ymax)) {
                    let x0 = pb.x + xmin_frac * pb.width;
                    let x1 = pb.x + xmax_frac * pb.width;
                    let rect = Rect::new(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && lw > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), lw));
                    fill_stroke_rect(surface, rect, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(
                            surface,
                            rect,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_rect(surface, rect, None, stroke);
                    }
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
                hatch,
                ..
            } => {
                if let (Some(x0), Some(x1)) = (mapper.map_x(*xmin), mapper.map_x(*xmax)) {
                    let y0 = pb.bottom() - ymin_frac * pb.height;
                    let y1 = pb.bottom() - ymax_frac * pb.height;
                    let rect = Rect::new(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && lw > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), lw));
                    fill_stroke_rect(surface, rect, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(
                            surface,
                            rect,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_rect(surface, rect, None, stroke);
                    }
                }
            }
            PatchSpec::Rect {
                x,
                y,
                width,
                height,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                if let (Some(p0), Some(p1)) = (
                    mapper.map_point(*x, *y),
                    mapper.map_point(*x + *width, *y + *height),
                ) {
                    let rect = Rect::new(
                        p0[0].min(p1[0]),
                        p0[1].min(p1[1]),
                        (p1[0] - p0[0]).abs(),
                        (p1[1] - p0[1]).abs(),
                    );
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_rect(surface, rect, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(
                            surface,
                            rect,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_rect(surface, rect, None, stroke);
                    }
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
                hatch,
                ..
            } => {
                if let (Some(pc), Some(px), Some(py)) = (
                    mapper.map_point(*cx, *cy),
                    mapper.map_point(*cx + *radius, *cy),
                    mapper.map_point(*cx, *cy + *radius),
                ) {
                    let rx = (px[0] - pc[0]).abs();
                    let ry = (py[1] - pc[1]).abs();
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_ellipse(surface, pc[0], pc[1], rx, ry, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() && rx > 0.0 && ry > 0.0 {
                        let mut pb_ell = PathBuilder::new();
                        push_ellipse_path(
                            &mut pb_ell,
                            pc[0] as f32,
                            pc[1] as f32,
                            rx as f32,
                            ry as f32,
                        );
                        let ell_path = pb_ell.finish();
                        let bounds = Rect::new(pc[0] - rx, pc[1] - ry, 2.0 * rx, 2.0 * ry);
                        draw_hatch_in_path(
                            surface,
                            ell_path.as_ref(),
                            bounds,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_ellipse(surface, pc[0], pc[1], rx, ry, None, stroke);
                    }
                }
            }
            PatchSpec::Polygon {
                points,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                let mut mapped = Vec::with_capacity(points.len());
                for p in points {
                    if let Some(mp) = mapper.map_point(p[0], p[1]) {
                        mapped.push(mp);
                    }
                }
                let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                let stroke = edgecolor
                    .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                    .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                fill_stroke_polygon(surface, &mapped, fill, None);
                let eff_hatch = effective_hatch(*hatch, axes_hatch);
                if !eff_hatch.is_none()
                    && let Some(bounds) = polygon_bounds(&mapped)
                {
                    let poly_path = build_polygon_path(&mapped);
                    draw_hatch_in_path(
                        surface,
                        poly_path.as_ref(),
                        bounds,
                        pb,
                        eff_hatch,
                        hatch_stroke_color(*edgecolor, *alpha, theme),
                    )?;
                }
                if stroke.is_some() {
                    fill_stroke_polygon(surface, &mapped, None, stroke);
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
                if let (Some(p_tail), Some(p_tip)) = (
                    mapper.map_point(xytext[0], xytext[1]),
                    mapper.map_point(*x, *y),
                ) {
                    if *linewidth > 0.0 {
                        let lw = linewidth.max(0.5);
                        if let Some(base) = draw_arrowhead(
                            surface,
                            p_tail,
                            p_tip,
                            *color,
                            head_length.max(1.5),
                            head_width.max(1.5),
                            0.65,
                        ) {
                            let mut tail = p_tail;
                            if let Some(ctext) = clip_text
                                .as_deref()
                                .or(text.as_deref())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                let dx = p_tip[0] - p_tail[0];
                                let dy = p_tip[1] - p_tail[1];
                                let len = dx.hypot(dy).max(1.0);
                                let ux = dx / len;
                                let eff_ha = clip_ha.unwrap_or_else(|| {
                                    if clip_text.is_none() {
                                        if ux > 0.25 {
                                            TextAlign::Right
                                        } else if ux < -0.25 {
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
                                    p_tail[0],
                                    p_tail[1],
                                    p_tip[0],
                                    p_tip[1],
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
                                    crate::font::active_pdf_text_mode().into(),
                                );
                                let max_move = (base[0] - p_tail[0]).hypot(base[1] - p_tail[1]);
                                if (nx - p_tail[0]).hypot(ny - p_tail[1]) < max_move {
                                    tail = [nx, ny];
                                } else {
                                    tail = base;
                                }
                            }
                            if (base[0] - tail[0]).hypot(base[1] - tail[1]) > 0.25 {
                                stroke_line(
                                    surface,
                                    tail[0],
                                    tail[1],
                                    base[0],
                                    base[1],
                                    *color,
                                    lw,
                                    &[],
                                    LineCap::Butt,
                                );
                            }
                        }
                    } else {
                        draw_arrowhead(
                            surface,
                            p_tail,
                            p_tip,
                            *color,
                            head_length.max(1.5),
                            head_width.max(1.5),
                            f64::INFINITY,
                        );
                    }
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        let dx = p_tip[0] - p_tail[0];
                        let dy = p_tip[1] - p_tail[1];
                        let len = dx.hypot(dy).max(1.0);
                        let ux = dx / len;
                        let uy = dy / len;
                        let align = if ux > 0.25 {
                            TextAlign::Right
                        } else if ux < -0.25 {
                            TextAlign::Left
                        } else {
                            TextAlign::Center
                        };
                        draw_text_anchored(
                            surface,
                            fonts,
                            txt,
                            p_tail[0] - ux * 3.0,
                            p_tail[1] - uy * 3.0,
                            font_size.unwrap_or(theme.font_size),
                            FontWeight::Normal,
                            *color,
                            align,
                            0.0,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2D Series Rendering
// ---------------------------------------------------------------------------

fn render_series_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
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
            let c = color.with_alpha(color.a * alpha);
            let n = x.len().min(y.len());
            let mut mapped_pts: Vec<[f64; 2]> = Vec::new();
            let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
            let mut cur: Vec<[f64; 2]> = Vec::new();

            for i in 0..n {
                if let Some(pt) = mapper.map_point(x[i], y[i]) {
                    mapped_pts.push(pt);
                    cur.push(pt);
                } else if !cur.is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                segments.push(cur);
            }

            let has_custom_dash = dash_pattern
                .as_ref()
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            if (*linestyle != LineStyle::None || has_custom_dash) && *linewidth > 0.0 {
                let (dash, cap) = resolve_line_dash_and_cap(
                    *linestyle,
                    *linewidth,
                    dash_pattern.as_deref(),
                    *capstyle,
                );
                let off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
                for seg in segments {
                    let expanded = expand_step(&seg, *step);
                    stroke_polyline_styled(
                        surface, &expanded, c, *linewidth, &dash, off, cap, false,
                    );
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r = 0.5 * *markersize;
                let mfc_base = markerfacecolor.unwrap_or(*color);
                let mfc = mfc_base.with_alpha(mfc_base.a * alpha);
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if markeredgecolor.is_some() { 0.8 } else { 0.0 });
                let medge = markeredgecolor
                    .filter(|ec| ec.a > 0.0 && mew > 0.0)
                    .map(|ec| (ec.with_alpha(ec.a * alpha), mew));
                for pt in mapped_pts {
                    draw_marker(surface, pt[0], pt[1], r, *marker, mfc, medge);
                }
            }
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
            let n = x.len().min(y.len());
            let cmap = c_values.as_ref().map(|_| {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                resolve_colormap(spec, name, &theme.cmap_sequential)
            });
            let (cmin, cmax) = if let Some(cv) = c_values {
                let (dmin, dmax) = finite_minmax(cv);
                (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
            } else {
                (0.0, 1.0)
            };
            let default_area = theme.marker_size * theme.marker_size;
            let edge = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), *edgewidth));

            if *marker != MarkerShape::None {
                let sample_fill = |i: usize| -> Option<Color> {
                    if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            return None;
                        }
                        let t = color_norm.normalize(val, cmin, cmax);
                        let q = (t.clamp(0.0, 1.0) * 255.0).round() / 255.0;
                        let base = cm.sample(q);
                        Some(base.with_alpha(base.a * alpha))
                    } else {
                        Some(color.with_alpha(color.a * alpha))
                    }
                };
                if n > PDF_SCATTER_RASTER_THRESHOLD {
                    let pts = (0..n).filter_map(|i| {
                        let [cx, cy] = mapper.map_point(x[i], y[i])?;
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            return None;
                        }
                        let fill = sample_fill(i)?;
                        Some((cx, cy, 0.5 * area.sqrt(), fill))
                    });
                    rasterize_dense_scatter_to_pdf(surface, mapper.plot_box, *marker, edge, pts);
                } else {
                    let is_stroke_only = matches!(
                        marker,
                        MarkerShape::Plus
                            | MarkerShape::Cross
                            | MarkerShape::TriDown
                            | MarkerShape::TriUp
                            | MarkerShape::TriLeft
                            | MarkerShape::TriRight
                    );
                    let is_half_circle = *marker == MarkerShape::HalfCircleLeft;
                    let mut batcher =
                        ColorPathBatcher::with_capacity(if c_values.is_some() { 256 } else { 1 });
                    let mut ring_pb = (is_half_circle && edge.is_some()).then(PathBuilder::new);
                    for i in 0..n {
                        let Some([cx, cy]) = mapper.map_point(x[i], y[i]) else {
                            continue;
                        };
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
                        let Some(fill) = sample_fill(i) else {
                            continue;
                        };
                        let r = 0.5 * area.sqrt();
                        let bucket_col = if is_stroke_only {
                            edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill)
                        } else {
                            fill
                        };
                        let pb = batcher.bucket_mut(bucket_col);
                        push_marker_to_builder(pb, cx as f32, cy as f32, r as f32, *marker);
                        if let Some(ref mut rpb) = ring_pb {
                            push_circle_path(rpb, cx as f32, cy as f32, r as f32);
                        }
                    }
                    if is_stroke_only {
                        let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
                        batcher.flush_stroke(surface, sw);
                    } else if is_half_circle {
                        batcher.flush_fill_stroke(surface, None, None);
                        if let (Some(rpb), Some((ec, ew))) = (ring_pb, edge)
                            && let Some(path) = rpb.finish()
                            && let Some(s) =
                                make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
                        {
                            surface.set_fill(None);
                            surface.set_stroke(Some(s));
                            surface.draw_path(&path);
                        }
                    } else {
                        batcher.flush_fill_stroke(surface, edge, None);
                    }
                }
            }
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
            hatch,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            let fill = color.with_alpha(color.a * alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), *edgewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, *alpha, theme);

            for i in 0..n {
                let pos = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
                    continue;
                }
                let (x0, x1, y0, y1) = if *horizontal {
                    (b, b + h, pos - half_w, pos + half_w)
                } else {
                    (pos - half_w, pos + half_w, b, b + h)
                };
                let (Some(p0), Some(p1)) = (mapper.map_point(x0, y0), mapper.map_point(x1, y1))
                else {
                    continue;
                };
                let rx = p0[0].min(p1[0]);
                let ry = p0[1].min(p1[1]);
                let rw = (p0[0] - p1[0]).abs();
                let rh = (p0[1] - p1[1]).abs();
                let bar_rect = Rect::new(rx, ry, rw, rh);
                fill_stroke_rect(surface, bar_rect, Some(fill), None);
                if !eff_hatch.is_none() {
                    draw_hatch_in_rect(surface, bar_rect, mapper.plot_box, eff_hatch, hcol)?;
                }
                if stroke.is_some() {
                    fill_stroke_rect(surface, bar_rect, None, stroke);
                }
            }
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
            hatch,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let fill = color.with_alpha(color.a * alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && theme.patch_linewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), theme.patch_linewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, *alpha, theme);

            for (i, &count) in hist.counts.iter().enumerate() {
                if !count.is_finite() || count == 0.0 {
                    continue;
                }
                let e0 = hist.edges[i];
                let e1 = hist.edges[i + 1];
                let (x0, x1, y0, y1) = if *horizontal {
                    (0.0, count, e0, e1)
                } else {
                    (e0, e1, 0.0, count)
                };
                let (Some(p0), Some(p1)) = (mapper.map_point(x0, y0), mapper.map_point(x1, y1))
                else {
                    continue;
                };
                let rx = p0[0].min(p1[0]);
                let ry = p0[1].min(p1[1]);
                let rw = (p0[0] - p1[0]).abs();
                let rh = (p0[1] - p1[1]).abs();
                let bin_rect = Rect::new(rx, ry, rw, rh);
                fill_stroke_rect(surface, bin_rect, Some(fill), None);
                if !eff_hatch.is_none() {
                    draw_hatch_in_rect(surface, bin_rect, mapper.plot_box, eff_hatch, hcol)?;
                }
                if stroke.is_some() {
                    fill_stroke_rect(surface, bin_rect, None, stroke);
                }
            }
        }

        SeriesSpec::BoxPlot {
            groups,
            positions,
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            let fill = color.with_alpha(color.a * alpha);
            let edge = edgecolor.with_alpha(edgecolor.a * alpha);
            let lw = theme.patch_linewidth.max(0.7);
            let half_w = 0.5 * width.abs();
            let cap_hw = 0.25 * width.abs();
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(Some(*edgecolor), *alpha, theme);

            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                let stats = compute_box_stats(&g.values);

                let map_cv = |c: f64, v: f64| -> Option<[f64; 2]> {
                    if *horizontal {
                        mapper.map_point(v, c)
                    } else {
                        mapper.map_point(c, v)
                    }
                };

                if let (Some(a), Some(b)) = (map_cv(pos, stats.min_whisker), map_cv(pos, stats.q1))
                {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        edge,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
                if let (Some(a), Some(b)) = (map_cv(pos, stats.q3), map_cv(pos, stats.max_whisker))
                {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        edge,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
                for wval in [stats.min_whisker, stats.max_whisker] {
                    if let (Some(a), Some(b)) =
                        (map_cv(pos - cap_hw, wval), map_cv(pos + cap_hw, wval))
                    {
                        stroke_line(
                            surface,
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                            edge,
                            lw,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
                if let (Some(p0), Some(p1)) = (
                    map_cv(pos - half_w, stats.q1),
                    map_cv(pos + half_w, stats.q3),
                ) {
                    let rx = p0[0].min(p1[0]);
                    let ry = p0[1].min(p1[1]);
                    let rw = (p0[0] - p1[0]).abs().max(0.5);
                    let rh = (p0[1] - p1[1]).abs().max(0.5);
                    let box_rect = Rect::new(rx, ry, rw, rh);
                    fill_stroke_rect(surface, box_rect, Some(fill), None);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(surface, box_rect, mapper.plot_box, eff_hatch, hcol)?;
                    }
                    fill_stroke_rect(surface, box_rect, None, Some((edge, lw)));
                }
                if let (Some(a), Some(b)) = (
                    map_cv(pos - half_w, stats.median),
                    map_cv(pos + half_w, stats.median),
                ) {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        edge,
                        (lw * 1.6).max(1.2),
                        &[],
                        LineCap::Butt,
                    );
                }
                if *show_means && let Some(m) = map_cv(pos, stats.mean) {
                    draw_marker(
                        surface,
                        m[0],
                        m[1],
                        0.45 * theme.marker_size,
                        MarkerShape::Diamond,
                        Color::WHITE,
                        Some((edge, lw)),
                    );
                }
                if *show_fliers {
                    for &fv in &stats.fliers {
                        if let Some(fp) = map_cv(pos, fv) {
                            draw_marker(
                                surface,
                                fp[0],
                                fp[1],
                                0.38 * theme.marker_size,
                                MarkerShape::Circle,
                                Color::TRANSPARENT,
                                Some((edge, lw)),
                            );
                        }
                    }
                }
            }
        }

        SeriesSpec::ViolinPlot {
            groups,
            positions,
            width,
            horizontal,
            side,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            let fill = color.with_alpha(color.a * alpha);
            let edge = edgecolor.with_alpha(edgecolor.a * alpha);
            let lw = theme.patch_linewidth.max(0.7);
            let half_w = 0.5 * width.abs();

            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                let vstats = compute_violin_stats(&g.values, 64);
                let max_d = vstats
                    .density
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
                    .max(1e-12);

                let map_cv = |c: f64, v: f64| -> Option<[f64; 2]> {
                    if *horizontal {
                        mapper.map_point(v, c)
                    } else {
                        mapper.map_point(c, v)
                    }
                };

                let mut poly: Vec<[f64; 2]> = Vec::with_capacity(vstats.grid.len() * 2);
                for (&val, &dens) in vstats.grid.iter().zip(&vstats.density) {
                    let off_lo = match side {
                        plotato_core::ViolinSide::High => 0.0,
                        plotato_core::ViolinSide::Both | plotato_core::ViolinSide::Low => {
                            (dens / max_d) * half_w
                        }
                    };
                    if let Some(p) = map_cv(pos - off_lo, val) {
                        poly.push(p);
                    }
                }
                for (&val, &dens) in vstats.grid.iter().zip(&vstats.density).rev() {
                    let off_hi = match side {
                        plotato_core::ViolinSide::Low => 0.0,
                        plotato_core::ViolinSide::Both | plotato_core::ViolinSide::High => {
                            (dens / max_d) * half_w
                        }
                    };
                    if let Some(p) = map_cv(pos + off_hi, val) {
                        poly.push(p);
                    }
                }
                fill_stroke_polygon(surface, &poly, Some(fill), Some((edge, lw)));

                let box_hw = 0.08 * width.abs();
                let (box_lo, box_hi, center_pos) = match side {
                    plotato_core::ViolinSide::Both => (pos - box_hw, pos + box_hw, pos),
                    plotato_core::ViolinSide::Low => (pos - box_hw, pos, pos - 0.5 * box_hw),
                    plotato_core::ViolinSide::High => (pos, pos + box_hw, pos + 0.5 * box_hw),
                };
                if *show_box {
                    let bs = &vstats.box_stats;
                    if let (Some(a), Some(b)) = (
                        map_cv(center_pos, bs.min_whisker),
                        map_cv(center_pos, bs.max_whisker),
                    ) {
                        stroke_line(
                            surface,
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                            edge,
                            lw,
                            &[],
                            LineCap::Round,
                        );
                    }
                    if let (Some(p0), Some(p1)) = (map_cv(box_lo, bs.q1), map_cv(box_hi, bs.q3)) {
                        let rx = p0[0].min(p1[0]);
                        let ry = p0[1].min(p1[1]);
                        let rw = (p0[0] - p1[0]).abs().max(1.2);
                        let rh = (p0[1] - p1[1]).abs().max(1.2);
                        fill_stroke_rect(surface, Rect::new(rx, ry, rw, rh), Some(edge), None);
                    }
                }
                if *show_median && let Some(mp) = map_cv(center_pos, vstats.box_stats.median) {
                    draw_marker(
                        surface,
                        mp[0],
                        mp[1],
                        0.42 * theme.marker_size,
                        MarkerShape::Circle,
                        Color::WHITE,
                        Some((edge, lw)),
                    );
                }
            }
        }

        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let fill = color.with_alpha(color.a * alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * alpha), *edgewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, *alpha, theme);

            let mut top: Vec<[f64; 2]> = Vec::new();
            let mut bot: Vec<[f64; 2]> = Vec::new();

            let flush = |surface: &mut Surface<'_>,
                         top: &mut Vec<[f64; 2]>,
                         bot: &mut Vec<[f64; 2]>|
             -> Result<(), PdfError> {
                if top.len() >= 2 {
                    let mut poly = std::mem::take(top);
                    poly.extend(bot.drain(..).rev());
                    fill_stroke_polygon(surface, &poly, Some(fill), None);
                    if !eff_hatch.is_none()
                        && let Some(bounds) = polygon_bounds(&poly)
                    {
                        let poly_path = build_polygon_path(&poly);
                        draw_hatch_in_path(
                            surface,
                            poly_path.as_ref(),
                            bounds,
                            mapper.plot_box,
                            eff_hatch,
                            hcol,
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_polygon(surface, &poly, None, stroke);
                    }
                } else {
                    top.clear();
                    bot.clear();
                }
                Ok(())
            };

            for i in 0..n {
                if let (Some(pt1), Some(pt2)) =
                    (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i]))
                {
                    top.push(pt1);
                    bot.push(pt2);
                } else {
                    flush(surface, &mut top, &mut bot)?;
                }
            }
            flush(surface, &mut top, &mut bot)?;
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
            let n = x.len().min(y.len());
            let c = color.with_alpha(color.a * alpha);
            let ec_base = ecolor.unwrap_or(*color);
            let ec = ec_base.with_alpha(ec_base.a * alpha);
            let stem_lw = elinewidth
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| linewidth.max(0.8));
            let cap_lw = capthick
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(stem_lw);
            let cap = capsize.max(0.0);

            // Connecting data line (split on NaN/Inf) matching SVG, WGPU, and CPU direct
            if *linewidth > 0.0 && c.a > 0.0 {
                let mut seg: Vec<[f64; 2]> = Vec::new();
                for i in 0..n {
                    if let Some(pt) = mapper.map_point(x[i], y[i]) {
                        seg.push(pt);
                    } else if seg.len() >= 2 {
                        stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                        seg.clear();
                    } else {
                        seg.clear();
                    }
                }
                if seg.len() >= 2 {
                    stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                }
            }

            for i in 0..n {
                let Some(center) = mapper.map_point(x[i], y[i]) else {
                    continue;
                };
                let x_up = xerr
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|v| v.is_finite() && *v >= 0.0);
                let x_dn = match xerr_low {
                    Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                    None => x_up,
                };
                if (x_up.is_some() || x_dn.is_some())
                    && let (Some(p0), Some(p1)) = (
                        mapper.map_point(x[i] - x_dn.unwrap_or(0.0), y[i]),
                        mapper.map_point(x[i] + x_up.unwrap_or(0.0), y[i]),
                    )
                {
                    if stem_lw > 0.0 {
                        stroke_line(
                            surface,
                            p0[0],
                            p0[1],
                            p1[0],
                            p1[1],
                            ec,
                            stem_lw,
                            &[],
                            LineCap::Butt,
                        );
                    }
                    if cap > 0.0 && cap_lw > 0.0 {
                        if x_dn.is_some() {
                            stroke_line(
                                surface,
                                p0[0],
                                p0[1] - cap,
                                p0[0],
                                p0[1] + cap,
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                        if x_up.is_some() {
                            stroke_line(
                                surface,
                                p1[0],
                                p1[1] - cap,
                                p1[0],
                                p1[1] + cap,
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                let y_up = yerr
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .filter(|v| v.is_finite() && *v >= 0.0);
                let y_dn = match yerr_low {
                    Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                    None => y_up,
                };
                if (y_up.is_some() || y_dn.is_some())
                    && let (Some(p0), Some(p1)) = (
                        mapper.map_point(x[i], y[i] - y_dn.unwrap_or(0.0)),
                        mapper.map_point(x[i], y[i] + y_up.unwrap_or(0.0)),
                    )
                {
                    if stem_lw > 0.0 {
                        stroke_line(
                            surface,
                            p0[0],
                            p0[1],
                            p1[0],
                            p1[1],
                            ec,
                            stem_lw,
                            &[],
                            LineCap::Butt,
                        );
                    }
                    if cap > 0.0 && cap_lw > 0.0 {
                        if y_dn.is_some() {
                            stroke_line(
                                surface,
                                p0[0] - cap,
                                p0[1],
                                p0[0] + cap,
                                p0[1],
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                        if y_up.is_some() {
                            stroke_line(
                                surface,
                                p1[0] - cap,
                                p1[1],
                                p1[0] + cap,
                                p1[1],
                                ec,
                                cap_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                if *marker != MarkerShape::None && *markersize > 0.0 {
                    draw_marker(
                        surface,
                        center[0],
                        center[1],
                        0.5 * *markersize,
                        *marker,
                        c,
                        None,
                    );
                }
            }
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
            if *nrows == 0 || *ncols == 0 || data.len() != nrows * ncols {
                return Ok(());
            }
            let [xmin, xmax, ymin, ymax] =
                extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
            let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
                mapper.map_x(xmin),
                mapper.map_x(xmax),
                mapper.map_y(ymin),
                mapper.map_y(ymax),
            ) else {
                return Ok(());
            };
            let dest_x = x0.min(x1);
            let dest_y = y0.min(y1);
            let dest_w = (x1 - x0).abs();
            let dest_h = (y1 - y0).abs();
            let Some(dest_size) = Size::from_wh(dest_w as f32, dest_h as f32) else {
                return Ok(());
            };

            let x_flipped = x1 < x0;
            let y_flipped = y0 < y1;
            let read_from_bottom = *origin_lower ^ y_flipped;

            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(data);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);

            let mut rgba = vec![0_u8; nrows * ncols * 4];
            for py in 0..*nrows {
                let src_r = if read_from_bottom {
                    *nrows - 1 - py
                } else {
                    py
                };
                for px in 0..*ncols {
                    let src_c = if x_flipped { *ncols - 1 - px } else { px };
                    let val = data[src_r * *ncols + src_c];
                    let out_idx = (py * *ncols + px) * 4;
                    if !val.is_finite() {
                        rgba[out_idx..out_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let c = cmap.sample(color_norm.normalize(val, lo, hi));
                        let [r8, g8, b8, a8] = c.with_alpha(c.a * a_mul).to_rgba8();
                        rgba[out_idx] = r8;
                        rgba[out_idx + 1] = g8;
                        rgba[out_idx + 2] = b8;
                        rgba[out_idx + 3] = a8;
                    }
                }
            }

            let mut png_bytes = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut png_bytes, *ncols as u32, *nrows as u32);
                encoder.set_color(png::ColorType::Rgba);
                encoder.set_depth(png::BitDepth::Eight);
                let mut writer = encoder
                    .write_header()
                    .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
                writer
                    .write_image_data(&rgba)
                    .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
            }

            let krilla_img = Image::from_png(
                png_bytes.into(),
                matches!(interpolation, Interpolation::Bilinear),
            )
            .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

            surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
            surface.draw_image(krilla_img, dest_size);
            surface.pop();
        }

        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster_pdf(
                surface,
                spec,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                *interpolation,
                *alpha,
                mapper,
                color_norm,
                theme,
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
            if *nrows == 0
                || *ncols == 0
                || x_edges.len() != *ncols + 1
                || y_edges.len() != *nrows + 1
                || z.len() != *nrows * *ncols
            {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
            let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

            let mut batcher = ColorPathBatcher::with_capacity(256);
            let mut edge_pb = active_ec.map(|_| PathBuilder::new());
            let mapped_x: Vec<Option<f64>> = x_edges.iter().map(|&v| mapper.map_x(v)).collect();
            let mapped_y: Vec<Option<f64>> = y_edges.iter().map(|&v| mapper.map_y(v)).collect();

            for r in 0..*nrows {
                let (Some(cy0), Some(cy1)) = (mapped_y[r], mapped_y[r + 1]) else {
                    continue;
                };
                let ry = cy0.min(cy1);
                let rh = (cy1 - cy0).abs();
                if rh <= 0.0 {
                    continue;
                }
                for c in 0..*ncols {
                    let val = z[r * *ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let (Some(cx0), Some(cx1)) = (mapped_x[c], mapped_x[c + 1]) else {
                        continue;
                    };
                    let rx = cx0.min(cx1);
                    let rw = (cx1 - cx0).abs();
                    if rw <= 0.0 {
                        continue;
                    }
                    let col = cmap.sample(color_norm.normalize(val, lo, hi));
                    let fill = col.with_alpha(col.a * a_mul);
                    if fill.a <= 0.0 {
                        continue;
                    }
                    if let Some(kr) = krect(Rect::new(rx, ry, rw + 0.12, rh + 0.12)) {
                        batcher.bucket_mut(fill).push_rect(kr);
                    }
                    if let Some(pb) = edge_pb.as_mut()
                        && let Some(kr) = krect(Rect::new(rx, ry, rw, rh))
                    {
                        pb.push_rect(kr);
                    }
                }
            }
            batcher.flush_fill_stroke(surface, None, None);
            if let (Some(ec), Some(pb)) = (active_ec, edge_pb)
                && let Some(path) = pb.finish()
                && let Some(stroke) = make_stroke(
                    ec.with_alpha(ec.a * a_mul),
                    eff_lw,
                    &[],
                    LineCap::Butt,
                    LineJoin::Miter,
                )
            {
                surface.set_fill(None);
                surface.set_stroke(Some(stroke));
                surface.draw_path(&path);
            }
        }

        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let resolved_levels: Vec<f64> = if levels.is_empty() {
                let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    nice
                } else {
                    let n = 8usize;
                    (0..n)
                        .map(|i| lo + (i as f64 + 0.5) / n as f64 * (hi - lo))
                        .collect()
                }
            } else {
                levels.iter().copied().filter(|v| v.is_finite()).collect()
            };
            if resolved_levels.is_empty() {
                return Ok(());
            }

            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return Ok(());
            }

            if *filled {
                let mut sorted_levels = resolved_levels.clone();
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }

                let mut mapped_grid: Vec<Option<([f64; 2], f64)>> =
                    Vec::with_capacity(*nrows * *ncols);
                for r in 0..*nrows {
                    for c in 0..*ncols {
                        let idx = r * *ncols + c;
                        let v = z[idx];
                        if !v.is_finite() {
                            mapped_grid.push(None);
                            continue;
                        }
                        let (dx, dy) = if is_1d {
                            (x[c], y[r])
                        } else {
                            (x[idx], y[idx])
                        };
                        mapped_grid.push(mapper.map_point(dx, dy).map(|pt| (pt, v)));
                    }
                }

                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = sorted_levels[0];
                let last = *sorted_levels.last().unwrap();
                let lo_sentinel = dmin.min(first) - 1e6;
                let hi_sentinel = dmax.max(last) + 1e6;
                let n_inner = sorted_levels.len() - 1;
                let mut bands: Vec<(f64, f64, Color)> =
                    Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
                if extend_min {
                    bands.push((lo_sentinel, first, cmap.sample(0.0)));
                }
                for band in 0..n_inner {
                    let b_lo = sorted_levels[band];
                    let b_hi = sorted_levels[band + 1];
                    let mid = 0.5 * (b_lo + b_hi);
                    bands.push((b_lo, b_hi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                if extend_max {
                    bands.push((last, hi_sentinel, cmap.sample(1.0)));
                }

                let last_band_idx = bands.len() - 1;
                for (band_idx, &(b_lo, b_hi, col)) in bands.iter().enumerate() {
                    let fill_col = col.with_alpha(col.a * *alpha);
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    for r in 0..(*nrows - 1) {
                        let row0 = r * *ncols;
                        let row1 = (r + 1) * *ncols;
                        let mut run_x_min = 0.0_f64;
                        let mut run_x_max = 0.0_f64;
                        let mut run_y_min = 0.0_f64;
                        let mut run_y_max = 0.0_f64;
                        let mut in_run = false;

                        let flush_run = |pb: &mut PathBuilder,
                                         in_run: &mut bool,
                                         x0: f64,
                                         x1: f64,
                                         y0: f64,
                                         y1: f64| {
                            if *in_run {
                                if let Some(kr) =
                                    krect(Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)))
                                {
                                    pb.push_rect(kr);
                                }
                                *in_run = false;
                            }
                        };

                        for c in 0..(*ncols - 1) {
                            let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                                mapped_grid[row0 + c],
                                mapped_grid[row0 + c + 1],
                                mapped_grid[row1 + c + 1],
                                mapped_grid[row1 + c],
                            ) else {
                                flush_run(
                                    &mut pb,
                                    &mut in_run,
                                    run_x_min,
                                    run_x_max,
                                    run_y_min,
                                    run_y_max,
                                );
                                continue;
                            };
                            let cmin = p0.1.min(p1.1).min(p2.1).min(p3.1);
                            let cmax = p0.1.max(p1.1).max(p2.1).max(p3.1);
                            let cell_completely_outside = if extend_min && band_idx == 0 {
                                cmin >= first
                            } else if extend_max && band_idx == last_band_idx {
                                cmax <= last
                            } else {
                                cmax < b_lo || cmin > b_hi
                            };
                            if cell_completely_outside {
                                flush_run(
                                    &mut pb,
                                    &mut in_run,
                                    run_x_min,
                                    run_x_max,
                                    run_y_min,
                                    run_y_max,
                                );
                                continue;
                            }
                            let cell_completely_inside = if extend_min && band_idx == 0 {
                                cmax <= first
                            } else if extend_max && band_idx == last_band_idx {
                                cmin >= last
                            } else {
                                cmin >= b_lo && cmax <= b_hi
                            };
                            if cell_completely_inside {
                                if is_1d {
                                    let cx0 = p0.0[0].min(p1.0[0]);
                                    let cx1 = p0.0[0].max(p1.0[0]);
                                    let cy0 = p0.0[1].min(p3.0[1]);
                                    let cy1 = p0.0[1].max(p3.0[1]);
                                    if !in_run {
                                        run_x_min = cx0;
                                        run_x_max = cx1;
                                        run_y_min = cy0;
                                        run_y_max = cy1;
                                        in_run = true;
                                    } else {
                                        run_x_min = run_x_min.min(cx0);
                                        run_x_max = run_x_max.max(cx1);
                                        run_y_min = run_y_min.min(cy0);
                                        run_y_max = run_y_max.max(cy1);
                                    }
                                } else {
                                    push_polygon_to_builder(&mut pb, &[p0.0, p1.0, p2.0, p3.0]);
                                }
                                continue;
                            }
                            flush_run(
                                &mut pb,
                                &mut in_run,
                                run_x_min,
                                run_x_max,
                                run_y_min,
                                run_y_max,
                            );
                            for tri in [[p0, p1, p2], [p0, p2, p3]] {
                                let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                                let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                                if extend_min && band_idx == 0 {
                                    if tmin >= first {
                                        continue;
                                    }
                                } else if extend_max && band_idx == last_band_idx {
                                    if tmax <= last {
                                        continue;
                                    }
                                } else if tmax < b_lo || tmin > b_hi {
                                    continue;
                                }
                                let clipped = clip_tri_scalar_band(&tri, b_lo, b_hi);
                                if clipped.len() >= 3 {
                                    push_polygon_to_builder(&mut pb, &clipped);
                                }
                            }
                        }
                        flush_run(
                            &mut pb,
                            &mut in_run,
                            run_x_min,
                            run_x_max,
                            run_y_min,
                            run_y_max,
                        );
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let contours = compute_contours(x, y, z, *nrows, *ncols, &resolved_levels);
                let lw = linewidth.max(0.4);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                let custom_ls = linestyles.as_deref().filter(|v| !v.is_empty());
                for (level_idx, cl) in contours.into_iter().enumerate() {
                    let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
                    if level_ls == Some(LineStyle::None) {
                        continue;
                    }
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha(col.a * *alpha);
                    let dash: Vec<f64> = if let Some(ls) = level_ls {
                        ls.dash_array(lw)
                    } else if neg_dashed && cl.level < 0.0 {
                        vec![4.5, 3.0]
                    } else {
                        Vec::new()
                    };
                    for poly in cl.polylines {
                        let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
                        for [dx, dy] in poly {
                            if let Some(p) = mapper.map_point(dx, dy) {
                                mapped.push(p);
                            }
                        }
                        stroke_polyline(surface, &mapped, stroke_col, lw, &dash, false);
                    }
                }
            }
        }

        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let c = color.with_alpha(color.a * alpha);
            let lw = linewidth.max(0.5);

            let data_scale = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
                s
            } else {
                let max_mag = (0..n)
                    .filter_map(|i| {
                        let m = (u[i] * u[i] + v[i] * v[i]).sqrt();
                        m.is_finite().then_some(m)
                    })
                    .fold(0.0_f64, f64::max)
                    .max(1e-12);
                let span_x = (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
                let span_y = (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
                0.08 * span_x.min(span_y) / max_mag
            };

            let hl = (head_length * lw).clamp(2.5, 14.0);
            let hw = (head_width * lw).clamp(1.8, 10.0);

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let (Some(p0), Some(p1)) = (
                    mapper.map_point(x[i], y[i]),
                    mapper.map_point(x[i] + u[i] * data_scale, y[i] + v[i] * data_scale),
                ) else {
                    continue;
                };
                if let Some(base) = draw_arrowhead(surface, p0, p1, c, hl, hw, 0.65) {
                    stroke_line(
                        surface,
                        p0[0],
                        p0[1],
                        base[0],
                        base[1],
                        c,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }

        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            let cells = compute_hexbin(x, y, *gridsize);
            if cells.is_empty() {
                return Ok(());
            }
            let mut dmin = f64::INFINITY;
            let mut dmax = f64::NEG_INFINITY;
            for cell in &cells {
                let c = cell.count as f64;
                dmin = dmin.min(c);
                dmax = dmax.max(c);
            }
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let a_mul = alpha.clamp(0.0, 1.0);

            for cell in &cells {
                let t = norm.normalize(cell.count as f64, lo, hi);
                let col = cmap.sample(t);
                let fill = col.with_alpha(col.a * a_mul);
                let mut pts = [[0.0_f64; 2]; 6];
                let mut valid = true;
                for (k, v) in cell.vertices.iter().enumerate() {
                    if let Some(p) = mapper.map_point(v[0], v[1]) {
                        pts[k] = p;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    fill_stroke_polygon(surface, &pts, Some(fill), Some((fill, 0.2)));
                }
            }
        }

        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let lc = line_color.with_alpha(line_color.a * *alpha);
            let mc = marker_color.with_alpha(marker_color.a * *alpha);
            let lw = linewidth.max(0.4);

            if baseline.is_finite() {
                let mut xmin = f64::INFINITY;
                let mut xmax = f64::NEG_INFINITY;
                for &xi in &x[..n] {
                    if xi.is_finite() {
                        xmin = xmin.min(xi);
                        xmax = xmax.max(xi);
                    }
                }
                if xmin.is_finite() && xmax.is_finite() {
                    if (xmax - xmin).abs() < 1e-12 {
                        if let Some(by) = mapper.map_y(*baseline) {
                            let pb = mapper.plot_box;
                            stroke_line(
                                surface,
                                pb.x,
                                by,
                                pb.right(),
                                by,
                                theme.axes_edgecolor.with_alpha(0.65 * *alpha),
                                (lw * 0.85).max(0.5),
                                &[],
                                LineCap::Butt,
                            );
                        }
                    } else if let (Some(b0), Some(b1)) = (
                        mapper.map_point(xmin, *baseline),
                        mapper.map_point(xmax, *baseline),
                    ) {
                        stroke_line(
                            surface,
                            b0[0],
                            b0[1],
                            b1[0],
                            b1[1],
                            theme.axes_edgecolor.with_alpha(0.65 * *alpha),
                            (lw * 0.85).max(0.5),
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }

            let base_val = if baseline.is_finite() { *baseline } else { 0.0 };
            for i in 0..n {
                let (Some(p0), Some(p1)) = (
                    mapper.map_point(x[i], base_val),
                    mapper.map_point(x[i], y[i]),
                ) else {
                    continue;
                };
                stroke_line(
                    surface,
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    lc,
                    lw,
                    &[],
                    LineCap::Round,
                );
                if *markersize > 0.0 {
                    draw_marker(
                        surface,
                        p1[0],
                        p1[1],
                        0.5 * *markersize,
                        MarkerShape::Circle,
                        mc,
                        None,
                    );
                }
            }
        }

        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            alpha,
            ..
        } => {
            render_pie_series(
                surface,
                mapper.plot_box,
                values,
                labels,
                colors,
                explode,
                *start_angle_deg,
                *show_pct,
                *alpha,
                theme,
                fonts,
            );
        }

        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            ..
        } => {
            let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
            if streamlines.is_empty() {
                return Ok(());
            }
            let lw = linewidth.max(0.4);
            let a_mul = alpha.clamp(0.0, 1.0);
            let hl = (5.0 * arrow_size.max(0.4)).clamp(2.5, 14.0);
            let hw = (3.6 * arrow_size.max(0.4)).clamp(1.8, 10.0);

            let cmap = if color.is_none() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                Some(resolve_colormap(spec, name, &theme.cmap_sequential))
            } else {
                None
            };
            let (smin, smax) = if cmap.is_some() {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for sl in &streamlines {
                    for &sp in &sl.speeds {
                        if sp.is_finite() {
                            lo = lo.min(sp);
                            hi = hi.max(sp);
                        }
                    }
                }
                if !lo.is_finite() || !hi.is_finite() {
                    (0.0, 1.0)
                } else if (hi - lo).abs() < 1e-15 {
                    (lo - 0.5, hi + 0.5)
                } else {
                    (lo, hi)
                }
            } else {
                (0.0, 1.0)
            };

            for sl in &streamlines {
                let mut pts: Vec<[f64; 2]> = Vec::with_capacity(sl.points.len());
                let mut spds: Vec<f64> = Vec::with_capacity(sl.speeds.len());
                for (pt, &sp) in sl.points.iter().zip(sl.speeds.iter()) {
                    if let Some(mp) = mapper.map_point(pt[0], pt[1]) {
                        pts.push(mp);
                        spds.push(sp);
                    }
                }
                if pts.len() < 2 {
                    continue;
                }

                if let Some(ref cm) = cmap {
                    for i in 0..(pts.len() - 1) {
                        let s_avg = 0.5 * (spds[i] + spds[i + 1]);
                        let c = cm.sample(color_norm.normalize(s_avg, smin, smax));
                        let seg_c = c.with_alpha(c.a * a_mul);
                        stroke_line(
                            surface,
                            pts[i][0],
                            pts[i][1],
                            pts[i + 1][0],
                            pts[i + 1][1],
                            seg_c,
                            lw,
                            &[],
                            LineCap::Round,
                        );
                    }
                } else if let Some(c) = color {
                    let line_c = c.with_alpha(c.a * a_mul);
                    stroke_polyline(surface, &pts, line_c, lw, &[], false);
                }

                // Midpoint arrowhead along streamline direction
                let mid_idx = (pts.len() / 2).clamp(1, pts.len() - 1);
                let p_prev = pts[mid_idx - 1];
                let p_curr = pts[mid_idx];
                let arrow_col = if let Some(ref cm) = cmap {
                    let s_mid = 0.5 * (spds[mid_idx - 1] + spds[mid_idx]);
                    let c = cm.sample(color_norm.normalize(s_mid, smin, smax));
                    c.with_alpha(c.a * a_mul)
                } else {
                    color.unwrap_or(Color::BLACK).with_alpha(a_mul)
                };
                let dx = p_curr[0] - p_prev[0];
                let dy = p_curr[1] - p_prev[1];
                let seg_len = dx.hypot(dy);
                if seg_len > 1e-3 {
                    let ux = dx / seg_len;
                    let uy = dy / seg_len;
                    let tip = [p_curr[0] + ux * 0.5 * hl, p_curr[1] + uy * 0.5 * hl];
                    draw_arrowhead(surface, p_prev, tip, arrow_col, hl, hw, 0.95);
                }
            }
        }

        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let c = color.with_alpha(color.a * *alpha);
            let lw = linewidth.max(0.5);
            let len = length_pt.max(4.0);
            let span_x = (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
            let span_y = (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
            let eps_scale = 1e-4 * span_x.min(span_y);

            for i in 0..n {
                let (xi, yi, ui, vi) = (x[i], y[i], u[i], v[i]);
                if !xi.is_finite() || !yi.is_finite() || !ui.is_finite() || !vi.is_finite() {
                    continue;
                }
                let Some(p0) = mapper.map_point(xi, yi) else {
                    continue;
                };
                let spd = ui.hypot(vi);
                let tangent = if spd > 1e-12 {
                    let step = eps_scale / spd;
                    mapper
                        .map_point(xi + ui * step, yi + vi * step)
                        .and_then(|p_tip| {
                            let dx = p_tip[0] - p0[0];
                            let dy = p_tip[1] - p0[1];
                            let d = dx.hypot(dy);
                            (d > 1e-9).then_some([dx / d, dy / d])
                        })
                        .unwrap_or([ui / spd, -vi / spd])
                } else {
                    [1.0, 0.0]
                };
                draw_wind_barb(surface, p0, tangent, spd, len, lw, c);
            }
        }

        SeriesSpec::TriColor {
            x,
            y,
            z,
            triangles,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(&z[..n]);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * a_mul), *edgewidth));

            for &[i0, i1, i2] in tris.iter() {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= n || u1 >= n || u2 >= n {
                    continue;
                }
                let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
                if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    continue;
                }
                let (Some(p0), Some(p1), Some(p2)) = (
                    mapper.map_point(x[u0], y[u0]),
                    mapper.map_point(x[u1], y[u1]),
                    mapper.map_point(x[u2], y[u2]),
                ) else {
                    continue;
                };
                let z_face = (z0 + z1 + z2) / 3.0;
                let col = cmap.sample(color_norm.normalize(z_face, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill), stroke);
            }
        }

        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(&z[..n]);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let resolved_levels: Vec<f64> = if levels.is_empty() {
                let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    nice
                } else {
                    let nb = 8usize;
                    if *filled {
                        (0..=nb)
                            .map(|i| lo + (i as f64 / nb as f64) * (hi - lo))
                            .collect()
                    } else {
                        (0..nb)
                            .map(|i| lo + (i as f64 + 0.5) / nb as f64 * (hi - lo))
                            .collect()
                    }
                }
            } else {
                levels.iter().copied().filter(|v| v.is_finite()).collect()
            };
            if resolved_levels.is_empty() {
                return Ok(());
            }

            if *filled {
                let mut sorted_levels = resolved_levels;
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }
                let bands = compute_tricontour_filled_bands(
                    &x[..n],
                    &y[..n],
                    &z[..n],
                    &tris,
                    &sorted_levels,
                );
                for (band_idx, band_tris) in bands {
                    let mid = 0.5 * (sorted_levels[band_idx] + sorted_levels[band_idx + 1]);
                    let col = cmap.sample(color_norm.normalize(mid, lo, hi));
                    let fill_col = col.with_alpha(col.a * *alpha);
                    for tri in band_tris {
                        if let (Some(p0), Some(p1), Some(p2)) = (
                            mapper.map_point(tri[0][0], tri[0][1]),
                            mapper.map_point(tri[1][0], tri[1][1]),
                            mapper.map_point(tri[2][0], tri[2][1]),
                        ) {
                            fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill_col), None);
                        }
                    }
                }
            } else {
                let contours =
                    compute_tricontours(&x[..n], &y[..n], &z[..n], &tris, &resolved_levels);
                let lw = linewidth.max(0.4);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contours {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha(col.a * *alpha);
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in cl.polylines {
                        let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
                        for [dx, dy] in poly {
                            if let Some(p) = mapper.map_point(dx, dy) {
                                mapped.push(p);
                            }
                        }
                        stroke_polyline(surface, &mapped, stroke_col, lw, dash, false);
                    }
                }
            }
        }

        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {}
    }

    Ok(())
}

fn draw_wind_barb(
    surface: &mut Surface<'_>,
    p0: [f64; 2],
    downwind_dir: [f64; 2],
    speed: f64,
    length_pt: f64,
    lw: f64,
    color: Color,
) {
    if !speed.is_finite() || color.a <= 0.0 {
        return;
    }
    let rounded = ((speed + 2.5) / 5.0).floor().max(0.0) as usize * 5;
    if rounded < 5 {
        let r = (0.14 * length_pt).clamp(1.2, 4.0);
        fill_stroke_ellipse(surface, p0[0], p0[1], r, r, None, Some((color, lw)));
        return;
    }

    // Staff points upwind (-downwind_dir); barbs extend to the left looking downwind.
    let sx = -downwind_dir[0];
    let sy = -downwind_dir[1];
    let nx = downwind_dir[1];
    let ny = -downwind_dir[0];

    let p_end = [p0[0] + sx * length_pt, p0[1] + sy * length_pt];
    stroke_line(
        surface,
        p0[0],
        p0[1],
        p_end[0],
        p_end[1],
        color,
        lw,
        &[],
        LineCap::Round,
    );

    let n_pennants = rounded / 50;
    let rem = rounded % 50;
    let n_full = rem / 10;
    let n_half = (rem % 10) / 5;

    let step = 0.14 * length_pt;
    let barb_len = 0.40 * length_pt;
    let slant = 0.12 * length_pt;
    let mut dist_from_tip = 0.0_f64;

    for _ in 0..n_pennants {
        let base_tip = [p_end[0] - sx * dist_from_tip, p_end[1] - sy * dist_from_tip];
        let base_back = [
            p_end[0] - sx * (dist_from_tip + step),
            p_end[1] - sy * (dist_from_tip + step),
        ];
        let apex = [base_tip[0] + nx * barb_len, base_tip[1] + ny * barb_len];
        fill_stroke_polygon(surface, &[base_tip, base_back, apex], Some(color), None);
        dist_from_tip += 1.35 * step;
    }

    for _ in 0..n_full {
        let base = [p_end[0] - sx * dist_from_tip, p_end[1] - sy * dist_from_tip];
        let tip = [
            base[0] + sx * slant + nx * barb_len,
            base[1] + sy * slant + ny * barb_len,
        ];
        stroke_line(
            surface,
            base[0],
            base[1],
            tip[0],
            tip[1],
            color,
            lw,
            &[],
            LineCap::Round,
        );
        dist_from_tip += step;
    }

    if n_half > 0 {
        if n_pennants == 0 && n_full == 0 {
            dist_from_tip += 0.85 * step;
        }
        let base = [p_end[0] - sx * dist_from_tip, p_end[1] - sy * dist_from_tip];
        let tip = [
            base[0] + 0.5 * (sx * slant + nx * barb_len),
            base[1] + 0.5 * (sy * slant + ny * barb_len),
        ];
        stroke_line(
            surface,
            base[0],
            base[1],
            tip[0],
            tip[1],
            color,
            lw,
            &[],
            LineCap::Round,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pie_series(
    surface: &mut Surface<'_>,
    pb: Rect,
    values: &[f64],
    labels: &[String],
    colors: &[Color],
    explode: &[f64],
    start_angle_deg: f64,
    show_pct: bool,
    alpha: f32,
    theme: &Theme,
    fonts: &FontPack,
) {
    let total: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return;
    }

    let cx = pb.center_x();
    let cy = pb.center_y();
    let max_explode = explode
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);
    let has_labels = labels.iter().any(|l| !l.trim().is_empty());
    let base_scale = if has_labels { 0.31 } else { 0.42 };
    let radius = pb.width.min(pb.height) * base_scale / (1.0 + max_explode).max(1.0);
    if radius <= 1.0 {
        return;
    }

    let a_mul = alpha.clamp(0.0, 1.0);
    let edge_col = Color::WHITE.with_alpha(a_mul);
    let edge_w = theme.patch_linewidth.max(0.8);
    let mut angle = start_angle_deg.to_radians();

    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let sweep = frac * TAU;
        let theta0 = angle;
        let theta1 = angle + sweep;
        angle = theta1;
        let mid = 0.5 * (theta0 + theta1);

        let exp_dist = explode
            .get(i)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
            * radius;
        let wcx = cx + exp_dist * mid.cos();
        let wcy = cy - exp_dist * mid.sin();

        let base_col = colors
            .get(i)
            .copied()
            .unwrap_or_else(|| theme.cycle.color_at(i));
        let fill = base_col.with_alpha(base_col.a * a_mul);

        if frac >= 0.999_999 {
            fill_stroke_ellipse(
                surface,
                wcx,
                wcy,
                radius,
                radius,
                Some(fill),
                Some((edge_col, edge_w)),
            );
        } else {
            let n_arc = ((sweep.to_degrees() / 3.0).ceil() as usize).clamp(4, 120);
            let mut wedge = Vec::with_capacity(n_arc + 2);
            wedge.push([wcx, wcy]);
            for k in 0..=n_arc {
                let th = theta0 + sweep * (k as f64) / (n_arc as f64);
                wedge.push([wcx + radius * th.cos(), wcy - radius * th.sin()]);
            }
            fill_stroke_polygon(surface, &wedge, Some(fill), Some((edge_col, edge_w)));
        }

        if show_pct && frac >= 0.02 {
            let pct_str = format!("{:.1}%", frac * 100.0);
            let r_pct = if frac >= 0.999_999 {
                0.0
            } else {
                0.62 * radius
            };
            let px = wcx + r_pct * mid.cos();
            let py = wcy - r_pct * mid.sin();
            let lum = 0.299 * base_col.r + 0.587 * base_col.g + 0.114 * base_col.b;
            let pct_col = if lum < 0.55 {
                Color::WHITE.with_alpha(a_mul)
            } else {
                theme.label_color.with_alpha(a_mul)
            };
            draw_text_anchored(
                surface,
                fonts,
                &pct_str,
                px,
                py,
                (theme.font_size * 0.88).max(6.0),
                FontWeight::Medium,
                pct_col,
                TextAlign::Center,
                0.0,
            );
        }

        if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let r_lbl = 1.14 * radius;
            let lx = wcx + r_lbl * mid.cos();
            let ly = wcy - r_lbl * mid.sin();
            let align = if mid.cos() > 0.15 {
                TextAlign::Left
            } else if mid.cos() < -0.15 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            draw_text_anchored(
                surface,
                fonts,
                lbl,
                lx,
                ly,
                theme.font_size,
                FontWeight::Normal,
                theme.label_color,
                align,
                0.0,
            );
        }
    }
}

fn expand_step(pts: &[[f64; 2]], mode: StepMode) -> Vec<[f64; 2]> {
    if pts.len() < 2 || mode == StepMode::None {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 3);
    out.push(pts[0]);
    for w in pts.windows(2) {
        let a = w[0];
        let b = w[1];
        match mode {
            StepMode::None => {}
            StepMode::Pre => {
                out.push([a[0], b[1]]);
            }
            StepMode::Post => {
                out.push([b[0], a[1]]);
            }
            StepMode::Mid => {
                let mx = 0.5 * (a[0] + b[0]);
                out.push([mx, a[1]]);
                out.push([mx, b[1]]);
            }
        }
        out.push(b);
    }
    out
}

/// Clip a triangle `[(pt, scalar); 3]` against `lo <= scalar <= hi` via Sutherland-Hodgman.
fn clip_tri_scalar_band(tri: &[([f64; 2], f64); 3], lo: f64, hi: f64) -> Vec<[f64; 2]> {
    fn clip_halfplane(
        poly: &[([f64; 2], f64)],
        threshold: f64,
        keep_ge: bool,
    ) -> Vec<([f64; 2], f64)> {
        if poly.is_empty() {
            return Vec::new();
        }
        let inside = |v: f64| {
            if keep_ge {
                v >= threshold
            } else {
                v <= threshold
            }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        let n = poly.len();
        for i in 0..n {
            let (pa, va) = poly[i];
            let (pb, vb) = poly[(i + 1) % n];
            let ina = inside(va);
            let inb = inside(vb);
            let interp = || -> ([f64; 2], f64) {
                let denom = vb - va;
                let t = if denom.abs() < 1e-15 {
                    0.5
                } else {
                    ((threshold - va) / denom).clamp(0.0, 1.0)
                };
                (
                    [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    threshold,
                )
            };
            match (ina, inb) {
                (true, true) => out.push((pb, vb)),
                (true, false) => out.push(interp()),
                (false, true) => {
                    out.push(interp());
                    out.push((pb, vb));
                }
                (false, false) => {}
            }
        }
        out
    }

    let step1 = clip_halfplane(tri, lo, true);
    let step2 = clip_halfplane(&step1, hi, false);
    step2.into_iter().map(|(p, _)| p).collect()
}

// ---------------------------------------------------------------------------
// WCS Overlays, Beam & Scalebar Rendering
// ---------------------------------------------------------------------------

fn render_wcs_overlays(
    surface: &mut Surface<'_>,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    wcs: &WcsSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = mapper.plot_box;
    let has_img = ax.series.iter().any(|s| {
        matches!(
            s,
            SeriesSpec::Image { .. } | SeriesSpec::GeoRaster { .. } | SeriesSpec::QuadMesh { .. }
        )
    });

    // 1. Primary celestial coordinate grid
    if wcs.show_grid && wcs.grid_alpha > 0.0 {
        let ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
        if ls != LineStyle::None {
            let base_col = wcs
                .grid_color_hex
                .as_deref()
                .and_then(|h| Color::from_hex(h).ok())
                .unwrap_or_else(|| {
                    if has_img {
                        Color::WHITE
                    } else {
                        theme.grid_color
                    }
                });
            let gcol = base_col.with_alpha((base_col.a * wcs.grid_alpha).clamp(0.0, 1.0));
            let glw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
                wcs.grid_linewidth
            } else {
                theme.grid_linewidth.max(0.55)
            };
            let gdash = ls.dash_array(glw);
            let wcs_grid = plotato_geo::compute_wcs_grid(
                wcs,
                ax_layout.x_bounds,
                ax_layout.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            for line in &wcs_grid.grid_polylines {
                let mut pts = Vec::with_capacity(line.len());
                for &(px, py) in line {
                    if let Some(mp) = mapper.map_point(px, py) {
                        pts.push(mp);
                    }
                }
                if pts.len() >= 2 {
                    stroke_polyline(surface, &pts, gcol, glw, &gdash, false);
                }
            }
        }
    }

    // 2. Secondary celestial coordinate frame overlays
    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dotted);
        if ls == LineStyle::None {
            continue;
        }
        let base_col = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img {
                    Color::from_rgba8(0xFF, 0xD1, 0x66, 255)
                } else {
                    Color::from_rgba8(0xC8, 0x5A, 0x32, 255)
                }
            });
        let ocol = base_col.with_alpha((base_col.a * overlay.grid_alpha).clamp(0.0, 1.0));
        let olw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            0.6
        };
        let odash = ls.dash_array(olw);
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs,
            overlay,
            ax_layout.x_bounds,
            ax_layout.y_bounds,
            ax.config.invert_x,
            ax.config.invert_y,
            4,
        );
        for line in &og.grid_polylines {
            let mut pts = Vec::with_capacity(line.len());
            for &(px, py) in line {
                if let Some(mp) = mapper.map_point(px, py) {
                    pts.push(mp);
                }
            }
            if pts.len() >= 2 {
                stroke_polyline(surface, &pts, ocol, olw, &odash, false);
            }
        }
    }

    let cx_px = 0.5 * (ax_layout.x_bounds.0 + ax_layout.x_bounds.1);
    let cy_px = 0.5 * (ax_layout.y_bounds.0 + ax_layout.y_bounds.1);
    let x_span_px = (ax_layout.x_bounds.1 - ax_layout.x_bounds.0)
        .abs()
        .max(1e-12);
    let y_span_px = (ax_layout.y_bounds.1 - ax_layout.y_bounds.0)
        .abs()
        .max(1e-12);
    let pt_per_px_x = pb.width / x_span_px;
    let pt_per_px_y = pb.height / y_span_px;
    let pt_per_px = 0.5 * (pt_per_px_x + pt_per_px_y);

    // 3. Telescope synthesized beam ellipse
    if let Some(ref beam) = wcs.beam
        && beam.major_deg.is_finite()
        && beam.minor_deg.is_finite()
        && beam.major_deg > 0.0
        && beam.minor_deg > 0.0
    {
        let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(cx_px, cy_px);
        let det = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
        let (ex_px, ey_px) = if det < 0.0 {
            (-ny_px, nx_px)
        } else {
            (ny_px, -nx_px)
        };

        let (ncx, ncy) = if let (Some(p0), Some(pn)) = (
            mapper.map_point(cx_px, cy_px),
            mapper.map_point(cx_px + nx_px, cy_px + ny_px),
        ) {
            let dx = pn[0] - p0[0];
            let dy = pn[1] - p0[1];
            let len = dx.hypot(dy).max(1e-12);
            (dx / len, dy / len)
        } else {
            (0.0, -1.0)
        };

        let (ecx, ecy) = if let (Some(p0), Some(pe)) = (
            mapper.map_point(cx_px, cy_px),
            mapper.map_point(cx_px + ex_px, cy_px + ey_px),
        ) {
            let dx = pe[0] - p0[0];
            let dy = pe[1] - p0[1];
            let len = dx.hypot(dy).max(1e-12);
            (dx / len, dy / len)
        } else {
            (-1.0, 0.0)
        };

        let pa = beam.pa_deg.to_radians();
        let (spa, cpa) = pa.sin_cos();
        let ux = cpa * ncx + spa * ecx;
        let uy = cpa * ncy + spa * ecy;
        let ulen = ux.hypot(uy).max(1e-12);
        let u_maj = (ux / ulen, uy / ulen);
        let u_min = (-u_maj.1, u_maj.0);

        let a_pt = (0.5 * (beam.major_deg / deg_per_px) * pt_per_px).max(1.5);
        let b_pt = (0.5 * (beam.minor_deg / deg_per_px) * pt_per_px).max(1.2);
        let half_w = (a_pt * u_maj.0).hypot(b_pt * u_min.0);
        let half_h = (a_pt * u_maj.1).hypot(b_pt * u_min.1);

        let pad_pt = (beam.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height)).max(4.0);
        let box_pad = if beam.frame { 3.5 } else { 0.0 };
        let c_low = beam.corner.to_ascii_lowercase();
        let bcx = if c_low.contains("right") {
            pb.right() - pad_pt - box_pad - half_w
        } else {
            pb.x + pad_pt + box_pad + half_w
        };
        let bcy = if c_low.contains("top") {
            pb.y + pad_pt + box_pad + half_h
        } else {
            pb.bottom() - pad_pt - box_pad - half_h
        };

        if beam.frame {
            let frame_rect = Rect::new(
                bcx - half_w - box_pad,
                bcy - half_h - box_pad,
                2.0 * (half_w + box_pad),
                2.0 * (half_h + box_pad),
            );
            fill_stroke_rect(
                surface,
                frame_rect,
                Some(theme.legend_facecolor.with_alpha(0.85)),
                Some((theme.axes_edgecolor, 0.6)),
            );
        }

        let fc = beam
            .facecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !beam.frame {
                    Color::WHITE.with_alpha(0.82)
                } else {
                    theme.axes_edgecolor.with_alpha(0.38)
                }
            });
        let ec = beam
            .edgecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !beam.frame {
                    Color::WHITE
                } else {
                    theme.axes_edgecolor
                }
            });

        const STEPS: usize = 48;
        let mut pts = Vec::with_capacity(STEPS);
        for k in 0..STEPS {
            let t = (k as f64 / STEPS as f64) * TAU;
            let (st, ct) = t.sin_cos();
            pts.push([
                bcx + a_pt * ct * u_maj.0 + b_pt * st * u_min.0,
                bcy + a_pt * ct * u_maj.1 + b_pt * st * u_min.1,
            ]);
        }
        fill_stroke_polygon(surface, &pts, Some(fc), Some((ec, 0.75)));
    }

    // 4. Angular sky scalebar
    if let Some(ref sb) = wcs.scalebar
        && sb.length_deg.is_finite()
        && sb.length_deg > 0.0
    {
        let (deg_per_px, _) = wcs.local_scale_and_north(cx_px, cy_px);
        let bar_len_pt = ((sb.length_deg / deg_per_px) * pt_per_px_x).clamp(4.0, 0.8 * pb.width);
        let lbl_text = sb
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| plotato_geo::format_angular_length(sb.length_deg));
        let font_sz = theme.tick_label_size;
        let (tw, th) = estimate_text_size(&lbl_text, font_sz, false);
        let lw = if sb.linewidth.is_finite() && sb.linewidth > 0.0 {
            sb.linewidth
        } else {
            1.8
        };
        let fg = sb
            .color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !sb.frame {
                    Color::WHITE
                } else {
                    theme.axes_edgecolor
                }
            });

        let pad_pt = (sb.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height)).max(4.0);
        let box_pad = if sb.frame { 4.0 } else { 0.0 };
        let gap = 2.5;
        let content_w = bar_len_pt.max(tw);
        let content_h = th + gap + lw.max(2.0);
        let box_w = content_w + 2.0 * box_pad;
        let box_h = content_h + 2.0 * box_pad;

        let c_low = sb.corner.to_ascii_lowercase();
        let bx = if c_low.contains("left") {
            pb.x + pad_pt
        } else {
            pb.right() - pad_pt - box_w
        };
        let by = if c_low.contains("top") {
            pb.y + pad_pt
        } else {
            pb.bottom() - pad_pt - box_h
        };

        if sb.frame {
            fill_stroke_rect(
                surface,
                Rect::new(bx, by, box_w, box_h),
                Some(theme.legend_facecolor.with_alpha(0.85)),
                Some((theme.axes_edgecolor, 0.6)),
            );
        }

        let mid_x = bx + 0.5 * box_w;
        draw_text_anchored(
            surface,
            fonts,
            &lbl_text,
            mid_x,
            by + box_pad + 0.5 * th,
            font_sz,
            FontWeight::Normal,
            fg,
            TextAlign::Center,
            0.0,
        );
        let bar_y = by + box_pad + th + gap + 0.5 * lw;
        stroke_line(
            surface,
            mid_x - 0.5 * bar_len_pt,
            bar_y,
            mid_x + 0.5 * bar_len_pt,
            bar_y,
            fg,
            lw,
            &[],
            LineCap::Butt,
        );
    }
}

// ---------------------------------------------------------------------------
// Taylor Diagram Projection Rendering
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum TaylorThetaUnit {
    Corr,
    Deg,
    Rad,
}

impl TaylorThetaUnit {
    fn from_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("deg" | "degree" | "degrees") => Self::Deg,
            Some("rad" | "radian" | "radians") => Self::Rad,
            _ => Self::Corr,
        }
    }
}

fn format_taylor_corr_val(c: f64) -> String {
    if c.abs() < 1e-9 {
        "0.0".to_string()
    } else if (c * 10.0 - (c * 10.0).round()).abs() < 1e-5 {
        format!("{c:.1}")
    } else if (c * 100.0 - (c * 100.0).round()).abs() < 1e-5 {
        format!("{c:.2}")
    } else {
        let s = format!("{c:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn format_taylor_angle_tick(theta: f64, unit: TaylorThetaUnit) -> String {
    match unit {
        TaylorThetaUnit::Corr => format_taylor_corr_val(theta.cos()),
        TaylorThetaUnit::Deg => {
            let deg = theta.to_degrees();
            if (deg - deg.round()).abs() < 0.05 {
                format!("{}°", deg.round() as i64)
            } else {
                format!("{deg:.1}°")
            }
        }
        TaylorThetaUnit::Rad => {
            if theta.abs() < 1e-6 {
                "0.0".to_string()
            } else {
                format!("{theta:.2}")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_axes_taylor(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&str>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let q = quadrant.clamp(1, 4);
    let unit = TaylorThetaUnit::from_opt(theta_unit);
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| ax_layout.y_bounds.1.abs().max(ax_layout.x_bounds.1.abs()))
        .max(1e-12);

    let top_pad = (theme.tick_label_size * 2.2).min(0.14 * pb.height);
    let right_pad = (theme.tick_label_size * 2.8).min(0.16 * pb.width);
    let bot_pad = (theme.tick_label_size * 1.6).min(0.12 * pb.height);
    let (ox, oy, r_outer, taylor_box, x_bounds, y_bounds) = match q {
        1 => {
            let left_pad = (theme.tick_label_size * 2.8).min(0.18 * pb.width);
            let max_r_w = pb.width - left_pad - right_pad;
            let max_r_h = pb.height - top_pad - bot_pad;
            let r = max_r_w.min(max_r_h).max(8.0);
            let ox = pb.x + left_pad;
            let oy = pb.bottom() - bot_pad;
            (
                ox,
                oy,
                r,
                Rect::new(ox, oy - r, r, r),
                (0.0, smax),
                (0.0, smax),
            )
        }
        2 => {
            let left_pad = right_pad;
            let max_r_w = 0.5 * (pb.width - left_pad - right_pad);
            let max_r_h = pb.height - top_pad - bot_pad;
            let r = max_r_w.min(max_r_h).max(8.0);
            let ox = pb.center_x();
            let oy = pb.bottom() - bot_pad;
            (
                ox,
                oy,
                r,
                Rect::new(ox - r, oy - r, 2.0 * r, r),
                (-smax, smax),
                (0.0, smax),
            )
        }
        _ => {
            let h_pad = (theme.tick_label_size * 2.8).min(0.16 * pb.width);
            let v_pad = (theme.tick_label_size * 2.2).min(0.16 * pb.height);
            let max_r_w = 0.5 * (pb.width - 2.0 * h_pad);
            let max_r_h = 0.5 * (pb.height - 2.0 * v_pad);
            let r = max_r_w.min(max_r_h).max(8.0);
            let ox = pb.center_x();
            let oy = pb.center_y();
            (
                ox,
                oy,
                r,
                Rect::new(ox - r, oy - r, 2.0 * r, 2.0 * r),
                (-smax, smax),
                (-smax, smax),
            )
        }
    };

    let max_ang = (q as f64) * std::f64::consts::FRAC_PI_2;
    let arc_steps = (q as usize) * 80;
    let mut sector_pts = Vec::with_capacity(arc_steps + 2);
    if q == 1 || q == 3 {
        sector_pts.push([ox, oy]);
    }
    for k in 0..=arc_steps {
        let theta = max_ang * (k as f64 / arc_steps as f64);
        sector_pts.push([ox + r_outer * theta.cos(), oy - r_outer * theta.sin()]);
    }
    let sector_path = build_polygon_path(&sector_pts);

    // Build outer arc tick angles according to `corr_ticks`, `theta_unit`, and `quadrant`
    let arc_thetas: Vec<f64> = if !corr_ticks.is_empty() {
        let mut thetas = Vec::new();
        for &c in corr_ticks {
            if !c.is_finite() {
                continue;
            }
            let th = c.clamp(-1.0, 1.0).acos();
            if th <= max_ang + 1e-6 {
                thetas.push(th);
            }
            if q >= 3 && c > -1.0 + 1e-6 && c < 1.0 - 1e-6 {
                let th2 = TAU - th;
                if th2 <= max_ang + 1e-6 {
                    thetas.push(th2);
                }
            }
        }
        thetas.sort_by(|a, b| a.total_cmp(b));
        thetas.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        thetas
    } else if unit == TaylorThetaUnit::Deg {
        let step_deg = if q == 1 { 15.0 } else { 30.0 };
        let max_deg = max_ang.to_degrees();
        let mut thetas = Vec::new();
        let mut deg = 0.0;
        while deg <= max_deg + 1e-6 {
            if q == 4 && (deg - 360.0).abs() < 1e-6 {
                break;
            }
            thetas.push(deg.to_radians());
            deg += step_deg;
        }
        thetas
    } else {
        let base_corrs: &[f64] = match q {
            1 => &[0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0],
            _ => &[
                -1.0, -0.99, -0.95, -0.9, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9,
                0.95, 0.99, 1.0,
            ],
        };
        let mut thetas = Vec::new();
        for &c in base_corrs {
            let th = c.clamp(-1.0, 1.0).acos();
            if th <= max_ang + 1e-6 {
                thetas.push(th);
            }
            if q >= 3 && c > -1.0 + 1e-6 && c < 1.0 - 1e-6 {
                let th2 = TAU - th;
                if th2 <= max_ang + 1e-6 {
                    thetas.push(th2);
                }
            }
        }
        thetas.sort_by(|a, b| a.total_cmp(b));
        thetas.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        thetas
    };

    // 1. Sector background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        fill_stroke_polygon(surface, &sector_pts, Some(bg), None);
    }

    let std_ticks = compute_ticks_with_spec(
        0.0,
        smax,
        &ScaleKind::Linear,
        5,
        ax.config.x_locator.as_ref(),
        ax.config.x_formatter.as_ref(),
    );
    let grid_col = theme
        .grid_color
        .with_alpha((theme.grid_color.a * theme.grid_alpha).max(0.12));

    // 2. Clipped concentric std arcs, correlation spokes, and RMSD arcs
    with_path_clip(surface, sector_path.as_ref(), |surface| {
        for t in &std_ticks.major {
            if t.value <= 1e-12 || t.value >= smax - 1e-9 {
                continue;
            }
            let rad = (t.value / smax) * r_outer;
            let mut arc = Vec::with_capacity(arc_steps + 1);
            for k in 0..=arc_steps {
                let theta = max_ang * (k as f64 / arc_steps as f64);
                arc.push([ox + rad * theta.cos(), oy - rad * theta.sin()]);
            }
            stroke_polyline(surface, &arc, grid_col, theme.grid_linewidth, &[], false);
        }

        // Radial correlation spokes
        if !corr_ticks.is_empty() {
            for &theta in &arc_thetas {
                if theta <= 1e-6 || (theta - max_ang).abs() <= 1e-6 {
                    continue;
                }
                stroke_line(
                    surface,
                    ox,
                    oy,
                    ox + r_outer * theta.cos(),
                    oy - r_outer * theta.sin(),
                    grid_col,
                    theme.grid_linewidth,
                    &[],
                    LineCap::Butt,
                );
            }
        } else {
            let spoke_corrs: &[f64] = if q == 1 {
                &[0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
            } else {
                &[
                    -0.99, -0.95, -0.9, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95,
                    0.99,
                ]
            };
            for &c in spoke_corrs {
                let th = c.clamp(-1.0, 1.0).acos();
                if th > 1e-6 && th < max_ang - 1e-6 {
                    stroke_line(
                        surface,
                        ox,
                        oy,
                        ox + r_outer * th.cos(),
                        oy - r_outer * th.sin(),
                        grid_col,
                        theme.grid_linewidth,
                        &[],
                        LineCap::Butt,
                    );
                }
                if q >= 3 && c > -1.0 + 1e-6 && c < 1.0 - 1e-6 {
                    let th2 = TAU - th;
                    if th2 < max_ang - 1e-6 {
                        stroke_line(
                            surface,
                            ox,
                            oy,
                            ox + r_outer * th2.cos(),
                            oy - r_outer * th2.sin(),
                            grid_col,
                            theme.grid_linewidth,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
        }

        // Cardinal crosshairs inside multi-quadrant diagrams
        if q >= 3 {
            for &card in &[
                0.0_f64,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::PI,
                1.5 * std::f64::consts::PI,
            ] {
                if card <= max_ang + 1e-6 {
                    stroke_line(
                        surface,
                        ox,
                        oy,
                        ox + r_outer * card.cos(),
                        oy - r_outer * card.sin(),
                        grid_col,
                        theme.grid_linewidth,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }

        if show_rmsd && let Some(rs) = ref_std.filter(|v| v.is_finite() && *v > 0.0) {
            let rx = ox + (rs / smax) * r_outer;
            let max_rmsd = if q >= 2 { smax + rs } else { smax.hypot(rs) };
            let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
            let rmsd_col = Color::from_rgba8(0x2A, 0x7B, 0x76, 175);
            let rmsd_lw = theme.grid_linewidth.max(0.65);
            let rmsd_dash = LineStyle::Dashed.dash_array(rmsd_lw);
            let rmsd_sweep = if q >= 3 { TAU } else { std::f64::consts::PI };
            let rmsd_steps = if q >= 3 { 160usize } else { 96usize };

            for t in &rmsd_ticks.major {
                if t.value <= 1e-12 || !t.value.is_finite() {
                    continue;
                }
                let rad = (t.value / smax) * r_outer;
                let mut arc = Vec::with_capacity(rmsd_steps + 1);
                for k in 0..=rmsd_steps {
                    let theta = rmsd_sweep * (k as f64 / rmsd_steps as f64);
                    arc.push([rx + rad * theta.cos(), oy - rad * theta.sin()]);
                }
                stroke_polyline(surface, &arc, rmsd_col, rmsd_lw, &rmsd_dash, false);

                if !t.label.is_empty() {
                    for &deg in &[135.0_f64, 115.0, 90.0, 60.0, 45.0] {
                        let a = deg.to_radians();
                        let lx = rx + rad * a.cos();
                        let ly = oy - rad * a.sin();
                        let dist_o = (lx - ox).hypot(ly - oy);
                        let rel_ang = (oy - ly).atan2(lx - ox).rem_euclid(TAU);
                        if dist_o < r_outer - 8.0
                            && rel_ang <= max_ang - 0.05
                            && (q >= 2 || lx > ox + 6.0)
                        {
                            draw_text_anchored(
                                surface,
                                fonts,
                                &t.label,
                                lx,
                                ly,
                                (theme.tick_label_size * 0.82).max(5.5),
                                FontWeight::Normal,
                                rmsd_col,
                                TextAlign::Center,
                                0.0,
                            );
                            break;
                        }
                    }
                }
            }
        }

        Ok(())
    })?;

    // 3. Series, patches, and annotations plotted in Cartesian (x, y) space
    let taylor_mapper = DataMapper2D {
        plot_box: taylor_box,
        x_bounds,
        y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    with_rect_clip(surface, pb, |surface| {
        render_interleaved_series_and_patches_2d(surface, spec, ax, &taylor_mapper, theme, fonts)?;
        render_annotations_2d(surface, &ax.annotations, &taylor_mapper, pb, theme, fonts);
        Ok(())
    })?;

    // 4. Sector border
    stroke_polyline(
        surface,
        &sector_pts,
        theme.axes_edgecolor,
        theme.axes_linewidth,
        &[],
        true,
    );

    // 5. Std ticks & labels along primary axes
    let tick_len = theme.tick_major_size;
    let ty_bot = oy + tick_len + theme.tick_major_pad + 0.5 * theme.tick_label_size;
    for t in &std_ticks.major {
        if t.value < -1e-12 || t.value > smax + 1e-9 {
            continue;
        }
        let d = (t.value / smax) * r_outer;
        let tx = ox + d;
        stroke_line(
            surface,
            tx,
            oy,
            tx,
            oy + tick_len,
            theme.tick_color,
            theme.tick_major_width,
            &[],
            LineCap::Butt,
        );
        if !t.label.is_empty() {
            draw_text_anchored(
                surface,
                fonts,
                &t.label,
                tx,
                ty_bot,
                theme.tick_label_size,
                FontWeight::Normal,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        }

        if (q == 2 || q == 3 || q == 4) && t.value > 1e-9 {
            let tx_neg = ox - d;
            stroke_line(
                surface,
                tx_neg,
                oy,
                tx_neg,
                oy + tick_len,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !t.label.is_empty() {
                draw_text_anchored(
                    surface,
                    fonts,
                    &t.label,
                    tx_neg,
                    ty_bot,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            }
        }

        if q == 1 && t.value > 1e-9 {
            let ly = oy - d;
            stroke_line(
                surface,
                ox - tick_len,
                ly,
                ox,
                ly,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !t.label.is_empty() {
                draw_text_anchored(
                    surface,
                    fonts,
                    &t.label,
                    ox - tick_len - theme.tick_major_pad,
                    ly,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Right,
                    0.0,
                );
            }
        }

        if q == 3 && t.value > 1e-9 {
            let ly = oy + d;
            stroke_line(
                surface,
                ox,
                ly,
                ox + tick_len,
                ly,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !t.label.is_empty() {
                draw_text_anchored(
                    surface,
                    fonts,
                    &t.label,
                    ox + tick_len + theme.tick_major_pad,
                    ly,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Left,
                    0.0,
                );
            }
        }
    }

    // 6. Correlation ticks & labels along outer arc
    if corr_ticks.is_empty() && unit != TaylorThetaUnit::Deg {
        let minor_corrs: &[f64] = if q == 1 {
            &[0.1, 0.3, 0.5, 0.7]
        } else {
            &[-0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7]
        };
        for &c in minor_corrs {
            let th = c.acos();
            if th <= max_ang + 1e-6 {
                let (sa, ca) = th.sin_cos();
                stroke_line(
                    surface,
                    ox + (r_outer - theme.tick_minor_size) * ca,
                    oy - (r_outer - theme.tick_minor_size) * sa,
                    ox + r_outer * ca,
                    oy - r_outer * sa,
                    theme.tick_color,
                    theme.tick_minor_width,
                    &[],
                    LineCap::Butt,
                );
            }
            if q >= 3 {
                let th2 = TAU - th;
                if th2 <= max_ang + 1e-6 {
                    let (sa, ca) = th2.sin_cos();
                    stroke_line(
                        surface,
                        ox + (r_outer - theme.tick_minor_size) * ca,
                        oy - (r_outer - theme.tick_minor_size) * sa,
                        ox + r_outer * ca,
                        oy - r_outer * sa,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }

    let corr_lbl_r = r_outer + theme.tick_major_pad + 3.0;
    for &theta in &arc_thetas {
        let (sa, ca) = theta.sin_cos();
        stroke_line(
            surface,
            ox + (r_outer - tick_len) * ca,
            oy - (r_outer - tick_len) * sa,
            ox + r_outer * ca,
            oy - r_outer * sa,
            theme.tick_color,
            theme.tick_major_width,
            &[],
            LineCap::Butt,
        );
        let lbl = format_taylor_angle_tick(theta, unit);
        let lx = ox + corr_lbl_r * ca;
        let ly = oy - corr_lbl_r * sa - 0.32 * theme.tick_label_size * sa;
        let align = if ca > 0.35 {
            TextAlign::Left
        } else if ca < -0.35 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        draw_text_anchored(
            surface,
            fonts,
            &lbl,
            lx,
            ly,
            (theme.tick_label_size * 0.92).max(6.0),
            FontWeight::Normal,
            theme.tick_color,
            align,
            0.0,
        );
    }

    // Correlation axis label along outer arc
    let default_corr_title = match unit {
        TaylorThetaUnit::Corr => "Correlation",
        TaylorThetaUnit::Deg => "Angle (deg)",
        TaylorThetaUnit::Rad => "Angle (rad)",
    };
    let corr_title = match corr_label {
        Some(s) => s.trim(),
        None => default_corr_title,
    };
    if !corr_title.is_empty() {
        if q == 1 {
            let a45 = std::f64::consts::FRAC_PI_4;
            let r_title = r_outer + theme.tick_label_size * 2.1;
            draw_text_anchored(
                surface,
                fonts,
                corr_title,
                ox + r_title * a45.cos(),
                oy - r_title * a45.sin(),
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                45.0,
            );
        } else {
            draw_text_anchored(
                surface,
                fonts,
                corr_title,
                ox,
                (oy - r_outer - theme.tick_label_size * 1.85).max(pb.y + 4.0),
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                0.0,
            );
        }
    }

    // 7. Titles / labels
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

// ---------------------------------------------------------------------------
// Polar Projection Rendering
// ---------------------------------------------------------------------------

fn push_circle_ccw_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    const K: f32 = 0.552_284_8;
    let kr = K * r;
    pb.move_to(cx + r, cy);
    pb.cubic_to(cx + r, cy - kr, cx + kr, cy - r, cx, cy - r);
    pb.cubic_to(cx - kr, cy - r, cx - r, cy - kr, cx - r, cy);
    pb.cubic_to(cx - r, cy + kr, cx - kr, cy + r, cx, cy + r);
    pb.cubic_to(cx + kr, cy + r, cx + r, cy + kr, cx + r, cy);
    pb.close();
}

fn format_polar_deg_label(deg: f64, formatter: Option<&FormatterSpec>) -> String {
    let norm_deg = deg.rem_euclid(360.0);
    if let Some(fmt) = formatter {
        match fmt {
            FormatterSpec::Degree { dms, is_lon } => {
                return format_tick_with_spec(
                    norm_deg,
                    &ScaleKind::Linear,
                    45.0,
                    &FormatterSpec::Degree {
                        dms: *dms,
                        is_lon: *is_lon,
                    },
                    0,
                );
            }
            FormatterSpec::Null => return String::new(),
            _ => {}
        }
    }
    if (norm_deg - norm_deg.round()).abs() < 1e-4 {
        let d = (norm_deg.round() as i64).rem_euclid(360);
        format!("{d}°")
    } else {
        let s = format!("{norm_deg:.1}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}°")
    }
}

fn render_axes_polar(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let polar = &ax.config.polar;
    let theta0_rad = polar.theta0_deg.to_radians();
    let theta_dir = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let to_canvas_rad = |theta_rad: f64| -> f64 { theta0_rad + theta_dir * theta_rad };

    let (a0_deg, a1_deg, is_full_circle) = match polar.thetalim {
        Some((t0, t1)) if t0.is_finite() && t1.is_finite() && (t1 - t0).abs() > 1e-6 => {
            let lo = t0.min(t1);
            let hi = t0.max(t1);
            (lo, hi, (hi - lo) >= 360.0 - 1e-6)
        }
        _ => (0.0, 360.0, true),
    };

    let r_bound_min = ax_layout.y_bounds.0;
    let mut r_max = ax_layout.y_bounds.1;
    let r_origin = if polar.r_scale_log {
        let cand = polar
            .r0
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= r_bound_min.max(1e-12))
            .unwrap_or(r_bound_min);
        if cand > 0.0 && cand.is_finite() {
            cand
        } else {
            (r_max.abs() * 1e-3).max(1e-6)
        }
    } else {
        polar
            .r0
            .filter(|v| v.is_finite() && *v <= r_bound_min)
            .unwrap_or(r_bound_min)
    };
    if polar.r_scale_log && (!r_max.is_finite() || r_max <= r_origin) {
        r_max = r_origin * 10.0;
    }

    let r_frac = |r: f64| -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if polar.r_scale_log {
            if r <= 0.0 {
                return None;
            }
            let ln_lo = r_origin.ln();
            let ln_hi = r_max.ln();
            let span = (ln_hi - ln_lo).max(1e-12);
            Some(((r.ln() - ln_lo) / span).max(0.0))
        } else {
            let span = (r_max - r_origin).abs().max(1e-12);
            Some(((r - r_origin) / span).max(0.0))
        }
    };
    let r_inner_frac = if r_origin < r_bound_min {
        r_frac(r_bound_min).unwrap_or(0.0).clamp(0.0, 0.92)
    } else {
        0.0
    };

    let min_dim = pb.width.min(pb.height);
    let inset = (theme.tick_label_size * 2.5).min(0.18 * min_dim);
    let has_theta_label = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let bot_extra = if has_theta_label {
        (theme.label_size + theme.label_pad * 0.6).min(0.12 * pb.height)
    } else {
        0.0
    };
    let avail = Rect::new(
        pb.x + inset,
        pb.y + inset,
        (pb.width - 2.0 * inset).max(8.0),
        (pb.height - 2.0 * inset - bot_extra).max(8.0),
    );

    let (cx, cy, r_outer) = if is_full_circle {
        let r = 0.5 * avail.width.min(avail.height).max(16.0);
        (avail.center_x(), avail.center_y(), r)
    } else {
        let mut ux_min = f64::INFINITY;
        let mut ux_max = f64::NEG_INFINITY;
        let mut vy_min = f64::INFINITY;
        let mut vy_max = f64::NEG_INFINITY;
        if r_inner_frac <= 1e-6 {
            ux_min = 0.0;
            ux_max = 0.0;
            vy_min = 0.0;
            vy_max = 0.0;
        }
        let n_sample = 72usize;
        for k in 0..=n_sample {
            let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_sample as f64);
            let ang = to_canvas_rad(deg.to_radians());
            let (sa, ca) = ang.sin_cos();
            ux_min = ux_min.min(ca);
            ux_max = ux_max.max(ca);
            vy_min = vy_min.min(-sa);
            vy_max = vy_max.max(-sa);
            if r_inner_frac > 1e-6 {
                ux_min = ux_min.min(r_inner_frac * ca);
                ux_max = ux_max.max(r_inner_frac * ca);
                vy_min = vy_min.min(-r_inner_frac * sa);
                vy_max = vy_max.max(-r_inner_frac * sa);
            }
        }
        let ux_span = (ux_max - ux_min).max(0.15);
        let vy_span = (vy_max - vy_min).max(0.15);
        let r = (avail.width / ux_span).min(avail.height / vy_span).max(8.0);
        let cx = avail.center_x() - 0.5 * (ux_min + ux_max) * r;
        let cy = avail.center_y() - 0.5 * (vy_min + vy_max) * r;
        (cx, cy, r)
    };
    let r_inner_rad = r_inner_frac * r_outer;

    let map_polar = |theta: f64, r: f64| -> Option<[f64; 2]> {
        if !theta.is_finite() {
            return None;
        }
        let frac = r_frac(r)?;
        let rad = frac * r_outer;
        let ang = to_canvas_rad(theta);
        Some([cx + rad * ang.cos(), cy - rad * ang.sin()])
    };

    // Build sector / annulus boundary & clip path
    let n_arc = (((a1_deg - a0_deg).abs() / 2.5).ceil() as usize).clamp(24, 180);
    let sector_pts: Option<Vec<[f64; 2]>> = if is_full_circle {
        None
    } else {
        let mut pts = Vec::with_capacity(if r_inner_rad > 1e-6 {
            2 * n_arc + 2
        } else {
            n_arc + 2
        });
        if r_inner_rad <= 1e-6 {
            pts.push([cx, cy]);
        }
        for k in 0..=n_arc {
            let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_arc as f64);
            let ang = to_canvas_rad(deg.to_radians());
            pts.push([cx + r_outer * ang.cos(), cy - r_outer * ang.sin()]);
        }
        if r_inner_rad > 1e-6 {
            for k in (0..=n_arc).rev() {
                let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_arc as f64);
                let ang = to_canvas_rad(deg.to_radians());
                pts.push([cx + r_inner_rad * ang.cos(), cy - r_inner_rad * ang.sin()]);
            }
        }
        Some(pts)
    };
    let clip_path: Option<Path> = if let Some(ref pts) = sector_pts {
        build_polygon_path(pts)
    } else if r_inner_rad > 1e-6 {
        let mut path_b = PathBuilder::new();
        push_circle_path(&mut path_b, cx as f32, cy as f32, r_outer as f32);
        push_circle_ccw_path(&mut path_b, cx as f32, cy as f32, r_inner_rad as f32);
        path_b.finish()
    } else {
        build_circle_path(cx, cy, r_outer)
    };

    // 1. Background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        if let Some(ref pts) = sector_pts {
            fill_stroke_polygon(surface, pts, Some(bg), None);
        } else if r_inner_rad > 1e-6 {
            if let Some(ref p) = clip_path {
                surface.set_fill(Some(make_fill(bg)));
                surface.set_stroke(None);
                surface.draw_path(p);
            }
        } else {
            fill_stroke_ellipse(surface, cx, cy, r_outer, r_outer, Some(bg), None);
        }
    }

    // 2. Concentric rings & radial spokes
    let grid_col = theme
        .grid_color
        .with_alpha((theme.grid_color.a * theme.grid_alpha).max(0.12));
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);

    let ring_vals: Vec<(f64, String)> = if polar.r_scale_log
        && matches!(ax.config.yscale, ScaleKind::Linear)
        && ax.config.yticks.is_none()
        && ax.config.y_locator.is_none()
    {
        let log_ticks = compute_ticks(r_origin, r_max, &ScaleKind::Log { base: 10.0 }, 5);
        log_ticks
            .major
            .into_iter()
            .filter(|t| t.value > r_origin * (1.0 + 1e-9) && t.value <= r_max * (1.0 + 1e-9))
            .map(|t| (t.value, t.label))
            .collect()
    } else if !ax_layout.y_ticks.major.is_empty() {
        ax_layout
            .y_ticks
            .major
            .iter()
            .filter(|t| {
                let lo = if r_inner_frac > 1e-6 {
                    r_bound_min
                } else {
                    r_origin
                };
                t.value > lo + 1e-12 && t.value <= r_max + 1e-9
            })
            .map(|t| (t.value, t.label.clone()))
            .collect()
    } else {
        (1..=4)
            .map(|k| {
                let f = k as f64 / 4.0;
                let v = if polar.r_scale_log {
                    (r_origin.ln() + f * (r_max.ln() - r_origin.ln())).exp()
                } else {
                    r_origin + f * (r_max - r_origin)
                };
                (v, format!("{v:.2}"))
            })
            .collect()
    };

    if show_rings {
        for (val, _) in &ring_vals {
            let Some(frac) = r_frac(*val) else {
                continue;
            };
            if frac > r_inner_frac + 0.01 && frac < 0.995 {
                let rad = frac * r_outer;
                if is_full_circle {
                    fill_stroke_ellipse(
                        surface,
                        cx,
                        cy,
                        rad,
                        rad,
                        None,
                        Some((grid_col, theme.grid_linewidth)),
                    );
                } else {
                    let arc_pts: Vec<[f64; 2]> = (0..=n_arc)
                        .map(|k| {
                            let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_arc as f64);
                            let ang = to_canvas_rad(deg.to_radians());
                            [cx + rad * ang.cos(), cy - rad * ang.sin()]
                        })
                        .collect();
                    stroke_polyline(
                        surface,
                        &arc_pts,
                        grid_col,
                        theme.grid_linewidth,
                        &[],
                        false,
                    );
                }
            }
        }
    }

    // Radial spokes + degree labels outside circle/sector
    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(45.0);
    let spoke_degs: Vec<f64> = if is_full_circle {
        let mut degs = Vec::new();
        let mut k = 0i32;
        loop {
            let d = (k as f64) * step_deg;
            if d >= 360.0 - 1e-6 {
                break;
            }
            degs.push(d);
            k += 1;
            if k > 360 {
                break;
            }
        }
        degs
    } else {
        let k_min = (a0_deg / step_deg).ceil() as i32;
        let k_max = (a1_deg / step_deg).floor() as i32;
        (k_min..=k_max).map(|k| (k as f64) * step_deg).collect()
    };

    let polar_accent = ax.config.x_color.or(ax.config.y_color);
    let polar_edge_col = polar_accent.unwrap_or(theme.axes_edgecolor);
    let polar_theta_tick_col = polar_accent.unwrap_or(theme.tick_color);
    let polar_r_tick_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let polar_r_lbl_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.label_color);
    let polar_theta_lbl_col = polar_accent.unwrap_or(theme.label_color);

    let deg_pad = theme.tick_major_pad + 3.0;
    for deg in spoke_degs {
        let ang = to_canvas_rad(deg.to_radians());
        let cos_a = ang.cos();
        let sin_a = ang.sin();
        if show_spokes {
            stroke_line(
                surface,
                cx + r_inner_rad * cos_a,
                cy - r_inner_rad * sin_a,
                cx + r_outer * cos_a,
                cy - r_outer * sin_a,
                grid_col,
                theme.grid_linewidth,
                &[],
                LineCap::Butt,
            );
        }

        let r_lbl = r_outer + deg_pad;
        let lx = cx + r_lbl * cos_a;
        let ly = cy - r_lbl * sin_a - 0.32 * theme.tick_label_size * sin_a;
        let align = if cos_a > 0.35 {
            TextAlign::Left
        } else if cos_a < -0.35 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        let label = format_polar_deg_label(deg, ax.config.x_formatter.as_ref());
        if !label.is_empty() {
            draw_text_anchored(
                surface,
                fonts,
                &label,
                lx,
                ly,
                theme.tick_label_size,
                FontWeight::Normal,
                polar_theta_tick_col,
                align,
                0.0,
            );
        }
    }

    // Radial tick labels: for partial sectors, place outside start spoke into open cutout
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let r_lbl_data_deg = if !is_full_circle {
        a0_deg
    } else {
        polar.r_label_pos_deg
    };
    let r_lbl_ang = to_canvas_rad(r_lbl_data_deg.to_radians());
    let (ext_nx, ext_ny, r_align) = if !is_full_circle {
        let nx = dir_sign * r_lbl_ang.sin();
        let ny = dir_sign * r_lbl_ang.cos();
        let al = if nx < -0.3 {
            TextAlign::Right
        } else if nx > 0.3 {
            TextAlign::Left
        } else {
            TextAlign::Center
        };
        (nx, ny, al)
    } else {
        (0.0, 0.0, TextAlign::Center)
    };
    let ext_pad = if !is_full_circle { 5.5 } else { 0.0 };
    let r_lbl_fs = theme.tick_label_size * 0.9;
    let thin_radial = r_outer < 55.0;
    let min_r_sep = (r_lbl_fs * 1.45).max(11.5);
    let mut last_r_px: Option<f64> = None;
    let mut placed_r_boxes: Vec<(f64, f64, f64, f64)> = Vec::new();
    let min_frac = if !is_full_circle && r_inner_frac > 0.01 {
        r_inner_frac - 0.01
    } else {
        r_inner_frac + 0.05
    };
    for (val, lbl) in &ring_vals {
        let Some(frac) = r_frac(*val) else {
            continue;
        };
        if frac >= min_frac && frac <= 1.0 + 1e-6 && !lbl.is_empty() {
            let rad = frac * r_outer;
            let lx = cx + rad * r_lbl_ang.cos() + ext_nx * ext_pad;
            let ly = cy - rad * r_lbl_ang.sin() + ext_ny * ext_pad
                - if is_full_circle { 2.0 } else { 0.0 };
            if thin_radial {
                if let Some(prev_r) = last_r_px
                    && (rad - prev_r).abs() < min_r_sep
                {
                    continue;
                }
                let (tw, th) = estimate_text_size(lbl, r_lbl_fs, false);
                let (x0, y0, x1, y1) = (lx - 0.5 * tw, ly - 0.5 * th, lx + 0.5 * tw, ly + 0.5 * th);
                if placed_r_boxes.iter().any(|&(ox0, oy0, ox1, oy1)| {
                    x0 < ox1 + 2.0 && x1 + 2.0 > ox0 && y0 < oy1 + 1.5 && y1 + 1.5 > oy0
                }) {
                    continue;
                }
                placed_r_boxes.push((x0, y0, x1, y1));
                last_r_px = Some(rad);
            }
            draw_text_anchored(
                surface,
                fonts,
                lbl,
                lx,
                ly,
                r_lbl_fs,
                FontWeight::Normal,
                polar_r_tick_col,
                r_align,
                0.0,
            );
        }
    }

    let polar_mapper = PolarMapperPdf {
        cx,
        cy,
        r_outer,
        r_origin,
        r_max,
        r_scale_log: polar.r_scale_log,
        theta0_rad,
        theta_dir,
        a0_deg,
        a1_deg,
        is_full_circle,
    };

    // 3. Polar data series, patches & annotations clipped to outer circle/sector
    with_path_clip(surface, clip_path.as_ref(), |surface| {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        for idx in order {
            render_polar_series(
                surface,
                spec,
                &ax.series[idx],
                &polar_mapper,
                &ax.config.color_norm,
                theme,
            );
        }

        // Patches mapped to polar coordinates
        for patch in &ax.patches {
            match patch {
                PatchSpec::HLine {
                    y,
                    color,
                    linewidth,
                    linestyle,
                    alpha,
                    ..
                } => {
                    if let Some(frac) = r_frac(*y)
                        && frac > 0.0
                        && *linestyle != LineStyle::None
                        && *linewidth > 0.0
                    {
                        let rad = frac * r_outer;
                        let n_seg = 96usize;
                        let pts: Vec<[f64; 2]> = (0..=n_seg)
                            .map(|k| {
                                let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_seg as f64);
                                let a = to_canvas_rad(deg.to_radians());
                                [cx + rad * a.cos(), cy - rad * a.sin()]
                            })
                            .collect();
                        let dash = linestyle.dash_array(*linewidth);
                        stroke_polyline(
                            surface,
                            &pts,
                            color.with_alpha(color.a * *alpha),
                            *linewidth,
                            &dash,
                            is_full_circle,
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
                    let r_start = r_inner_rad + ymin_frac * (r_outer - r_inner_rad);
                    let r_end = r_inner_rad + ymax_frac * (r_outer - r_inner_rad);
                    let a = to_canvas_rad(*x);
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_line(
                        surface,
                        cx + r_start * a.cos(),
                        cy - r_start * a.sin(),
                        cx + r_end * a.cos(),
                        cy - r_end * a.sin(),
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        LineCap::Butt,
                    );
                }
                PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    ..
                } => {
                    let pts: Vec<[f64; 2]> = points
                        .iter()
                        .filter_map(|p| map_polar(p[0], p[1]))
                        .collect();
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_polygon(surface, &pts, fill, stroke);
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
                    ..
                } => {
                    if let (Some(p_tail), Some(p_tip)) =
                        (map_polar(xytext[0], xytext[1]), map_polar(*x, *y))
                    {
                        if *linewidth > 0.0 {
                            if let Some(base) = draw_arrowhead(
                                surface,
                                p_tail,
                                p_tip,
                                *color,
                                head_length.max(1.5),
                                head_width.max(1.5),
                                0.65,
                            ) {
                                stroke_line(
                                    surface,
                                    p_tail[0],
                                    p_tail[1],
                                    base[0],
                                    base[1],
                                    *color,
                                    linewidth.max(0.5),
                                    &[],
                                    LineCap::Butt,
                                );
                            }
                        } else {
                            draw_arrowhead(
                                surface,
                                p_tail,
                                p_tip,
                                *color,
                                head_length.max(1.5),
                                head_width.max(1.5),
                                f64::INFINITY,
                            );
                        }
                        if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                            draw_text_anchored(
                                surface,
                                fonts,
                                txt,
                                p_tail[0],
                                p_tail[1],
                                font_size.unwrap_or(theme.font_size),
                                FontWeight::Normal,
                                *color,
                                TextAlign::Center,
                                0.0,
                            );
                        }
                    }
                }
                PatchSpec::HSpan {
                    ymin,
                    ymax,
                    color,
                    alpha,
                    edgecolor,
                    ..
                } => {
                    let r_a = r_frac(*ymin).unwrap_or(0.0) * r_outer;
                    let r_b = r_frac(*ymax).unwrap_or(0.0) * r_outer;
                    let (ri, ro) = (r_a.min(r_b), r_a.max(r_b));
                    let n_seg = 96usize;
                    let mut poly = Vec::with_capacity((n_seg + 1) * 2);
                    for k in 0..=n_seg {
                        let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_seg as f64);
                        let a = to_canvas_rad(deg.to_radians());
                        poly.push([cx + ro * a.cos(), cy - ro * a.sin()]);
                    }
                    for k in (0..=n_seg).rev() {
                        let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_seg as f64);
                        let a = to_canvas_rad(deg.to_radians());
                        poly.push([cx + ri * a.cos(), cy - ri * a.sin()]);
                    }
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && theme.patch_linewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), theme.patch_linewidth));
                    fill_stroke_polygon(surface, &poly, fill, stroke);
                }
                PatchSpec::VSpan {
                    xmin,
                    xmax,
                    ymin_frac,
                    ymax_frac,
                    color,
                    alpha,
                    edgecolor,
                    ..
                } => {
                    let r_start = r_inner_rad + ymin_frac * (r_outer - r_inner_rad);
                    let r_end = r_inner_rad + ymax_frac * (r_outer - r_inner_rad);
                    let n_arc_span = 24usize;
                    let mut poly = Vec::with_capacity((n_arc_span + 1) * 2);
                    for k in 0..=n_arc_span {
                        let a = to_canvas_rad(xmin + (xmax - xmin) * k as f64 / n_arc_span as f64);
                        poly.push([cx + r_end * a.cos(), cy - r_end * a.sin()]);
                    }
                    for k in (0..=n_arc_span).rev() {
                        let a = to_canvas_rad(xmin + (xmax - xmin) * k as f64 / n_arc_span as f64);
                        poly.push([cx + r_start * a.cos(), cy - r_start * a.sin()]);
                    }
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && theme.patch_linewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), theme.patch_linewidth));
                    fill_stroke_polygon(surface, &poly, fill, stroke);
                }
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
                    let corners = [
                        [*x, *y],
                        [*x + *width, *y],
                        [*x + *width, *y + *height],
                        [*x, *y + *height],
                    ];
                    let pts: Vec<[f64; 2]> = corners
                        .iter()
                        .filter_map(|p| map_polar(p[0], p[1]))
                        .collect();
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_polygon(surface, &pts, fill, stroke);
                }
                PatchSpec::Circle {
                    cx: pcx,
                    cy: pcy,
                    radius,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    ..
                } => {
                    if let Some(center) = map_polar(*pcx, *pcy) {
                        let span = (r_max - r_origin).abs().max(1e-12);
                        let rad = (radius / span) * r_outer;
                        let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                        let stroke = edgecolor
                            .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                            .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                        fill_stroke_ellipse(surface, center[0], center[1], rad, rad, fill, stroke);
                    }
                }
            }
        }

        // Annotations
        for ann in &ax.annotations {
            let pos = if ann.in_axes_fraction {
                Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
            } else {
                map_polar(ann.x, ann.y)
            };
            if let Some([ax_x, ax_y]) = pos {
                draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
            }
        }

        Ok(())
    })?;

    // 4. Outer circle / sector border (controlled by `show_r_border`)
    if polar.show_r_border {
        if let Some(ref pts) = sector_pts {
            stroke_polyline(
                surface,
                pts,
                polar_edge_col,
                theme.axes_linewidth,
                &[],
                true,
            );
        } else {
            fill_stroke_ellipse(
                surface,
                cx,
                cy,
                r_outer,
                r_outer,
                None,
                Some((polar_edge_col, theme.axes_linewidth)),
            );
            if r_inner_rad > 1e-6 {
                fill_stroke_ellipse(
                    surface,
                    cx,
                    cy,
                    r_inner_rad,
                    r_inner_rad,
                    None,
                    Some((polar_edge_col, theme.axes_linewidth)),
                );
            }
        }
    }

    // 4b. Radial and angular labels from PolarConfig
    if let Some(rlbl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mid_r = 0.5 * (r_inner_rad + r_outer);
        let ux = r_lbl_ang.cos();
        let uy = -r_lbl_ang.sin();
        // Perpendicular offset away from the radial tick numbers
        let px_off = -uy;
        let py_off = ux;
        let perp = theme.tick_label_size * 1.15;
        let lx = cx + mid_r * ux + perp * px_off;
        let ly = cy + mid_r * uy + perp * py_off;
        let mut rot_deg = -r_lbl_ang.to_degrees();
        rot_deg = ((rot_deg + 180.0).rem_euclid(360.0)) - 180.0;
        if rot_deg > 90.0 {
            rot_deg -= 180.0;
        } else if rot_deg <= -90.0 {
            rot_deg += 180.0;
        }
        draw_text_anchored(
            surface,
            fonts,
            rlbl,
            lx,
            ly,
            theme.label_size,
            FontWeight::Normal,
            polar_r_lbl_col,
            TextAlign::Center,
            rot_deg,
        );
    }

    if let Some(tlbl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let ty = (pb.bottom() - 0.45 * theme.label_size)
            .max(avail.bottom() + deg_pad + theme.tick_label_size * 1.0);
        draw_text_anchored(
            surface,
            fonts,
            tlbl,
            pb.center_x(),
            ty,
            theme.label_size,
            FontWeight::Normal,
            polar_theta_lbl_col,
            TextAlign::Center,
            0.0,
        );
    }

    // 5. Titles / labels
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

struct PolarMapperPdf {
    cx: f64,
    cy: f64,
    r_outer: f64,
    r_origin: f64,
    r_max: f64,
    r_scale_log: bool,
    theta0_rad: f64,
    theta_dir: f64,
    a0_deg: f64,
    a1_deg: f64,
    is_full_circle: bool,
}

impl PolarMapperPdf {
    #[inline]
    fn screen_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    #[inline]
    fn r_frac(&self, r: f64) -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if self.r_scale_log {
            if r <= 0.0 {
                return None;
            }
            let ln_lo = self.r_origin.ln();
            let ln_hi = self.r_max.ln();
            let span = (ln_hi - ln_lo).max(1e-12);
            Some(((r.ln() - ln_lo) / span).max(0.0))
        } else {
            let span = (self.r_max - self.r_origin).abs().max(1e-12);
            Some(((r - self.r_origin) / span).max(0.0))
        }
    }

    #[inline]
    fn r_to_px(&self, r: f64) -> Option<f64> {
        Some(self.r_frac(r)? * self.r_outer)
    }

    #[inline]
    fn map_point(&self, theta_rad: f64, r: f64) -> Option<[f64; 2]> {
        if !theta_rad.is_finite() {
            return None;
        }
        let rad = self.r_to_px(r)?;
        let ang = self.screen_angle(theta_rad);
        let px = self.cx + rad * ang.cos();
        let py = self.cy - rad * ang.sin();
        if px.is_finite() && py.is_finite() {
            Some([px, py])
        } else {
            None
        }
    }
}

fn append_polar_subdivided_edge(
    pts_out: &mut Vec<[f64; 2]>,
    a: [f64; 2],
    b: [f64; 2],
    mapper: &PolarMapperPdf,
) -> bool {
    let dtheta = (b[0] - a[0]).abs();
    let steps = ((dtheta / 0.15).ceil() as usize).clamp(1, 16);
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let th = a[0] + t * (b[0] - a[0]);
        let rv = a[1] + t * (b[1] - a[1]);
        if let Some(mp) = mapper.map_point(th, rv) {
            pts_out.push(mp);
        } else {
            return false;
        }
    }
    true
}

fn render_polar_series(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    polar_mapper: &PolarMapperPdf,
    color_norm: &ColorNorm,
    theme: &Theme,
) {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let c = color.with_alpha(color.a * *alpha);
            let n = x.len().min(y.len());
            let mut mapped_pts = Vec::new();
            let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
            let mut cur: Vec<[f64; 2]> = Vec::new();

            for i in 0..n {
                if let Some(pt) = polar_mapper.map_point(x[i], y[i]) {
                    mapped_pts.push(pt);
                    cur.push(pt);
                } else if !cur.is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                segments.push(cur);
            }

            if *linestyle != LineStyle::None && *linewidth > 0.0 {
                let dash = linestyle.dash_array(*linewidth);
                for seg in segments {
                    stroke_polyline(surface, &seg, c, *linewidth, &dash, false);
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r = 0.5 * *markersize;
                for pt in mapped_pts {
                    draw_marker(surface, pt[0], pt[1], r, *marker, c, None);
                }
            }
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
            let n = x.len().min(y.len());
            let cmap = c_values.as_ref().map(|_| {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                resolve_colormap(spec, name, &theme.cmap_sequential)
            });
            let (cmin, cmax) = if let Some(cv) = c_values {
                let (dmin, dmax) = finite_minmax(cv);
                (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
            } else {
                (0.0, 1.0)
            };
            let default_area = theme.marker_size * theme.marker_size;
            let edge = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * *alpha), *edgewidth));

            if *marker != MarkerShape::None {
                let is_stroke_only = matches!(
                    marker,
                    MarkerShape::Plus
                        | MarkerShape::Cross
                        | MarkerShape::TriDown
                        | MarkerShape::TriUp
                        | MarkerShape::TriLeft
                        | MarkerShape::TriRight
                );
                let mut batcher =
                    ColorPathBatcher::with_capacity(if c_values.is_some() { 256 } else { 1 });
                for i in 0..n {
                    let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) else {
                        continue;
                    };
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
                    let r = 0.5 * area.sqrt();
                    let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            continue;
                        }
                        let base = cm.sample(color_norm.normalize(val, cmin, cmax));
                        base.with_alpha(base.a * *alpha)
                    } else {
                        color.with_alpha(color.a * *alpha)
                    };
                    let bucket_col = if is_stroke_only {
                        edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill)
                    } else {
                        fill
                    };
                    push_marker_to_builder(
                        batcher.bucket_mut(bucket_col),
                        px as f32,
                        py as f32,
                        r as f32,
                        *marker,
                    );
                }
                if is_stroke_only {
                    let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
                    batcher.flush_stroke(surface, sw);
                } else {
                    batcher.flush_fill_stroke(surface, edge, None);
                }
            }
        }

        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            color,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            let fill = color.with_alpha(color.a * *alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * *alpha), *edgewidth));

            for i in 0..n {
                let th = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                if !th.is_finite() || !h.is_finite() || !b.is_finite() {
                    continue;
                }
                let r0 = b.min(b + h);
                let r1 = b.max(b + h);
                let th0 = th - half_w;
                let th1 = th + half_w;
                let n_arc = ((width.abs().to_degrees() / 4.0).ceil() as usize).clamp(3, 32);
                let mut poly = Vec::with_capacity((n_arc + 1) * 2);
                for k in 0..=n_arc {
                    let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
                    if let Some(p) = polar_mapper.map_point(a, r1) {
                        poly.push(p);
                    }
                }
                if r0.abs() > 1e-12 {
                    for k in (0..=n_arc).rev() {
                        let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
                        if let Some(p) = polar_mapper.map_point(a, r0) {
                            poly.push(p);
                        }
                    }
                } else if let Some(origin) = polar_mapper
                    .map_point(th, 0.0)
                    .or_else(|| polar_mapper.map_point(th, polar_mapper.r_origin))
                {
                    poly.push(origin);
                }
                fill_stroke_polygon(surface, &poly, Some(fill), stroke);
            }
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
            let n = x.len().min(y1.len()).min(y2.len());
            let fill = color.with_alpha(color.a * *alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * *alpha), *edgewidth));

            let mut top: Vec<[f64; 2]> = Vec::new();
            let mut bot: Vec<[f64; 2]> = Vec::new();

            let flush =
                |surface: &mut Surface<'_>, top: &mut Vec<[f64; 2]>, bot: &mut Vec<[f64; 2]>| {
                    if top.len() >= 2 {
                        let mut poly = std::mem::take(top);
                        poly.extend(bot.drain(..).rev());
                        fill_stroke_polygon(surface, &poly, Some(fill), stroke);
                    } else {
                        top.clear();
                        bot.clear();
                    }
                };

            for i in 0..n {
                if let (Some(p1), Some(p2)) = (
                    polar_mapper.map_point(x[i], y1[i]),
                    polar_mapper.map_point(x[i], y2[i]),
                ) {
                    top.push(p1);
                    bot.push(p2);
                } else {
                    flush(surface, &mut top, &mut bot);
                }
            }
            flush(surface, &mut top, &mut bot);
        }

        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            color,
            linewidth,
            capsize,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return;
            }
            let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
            let c = color.with_alpha(eff_alpha);
            let lw = linewidth.max(0.8);

            // Optional connecting data line
            if *linewidth > 0.0 && eff_alpha > 0.0 {
                let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
                let mut cur: Vec<[f64; 2]> = Vec::new();
                for i in 0..n {
                    if let Some(pt) = polar_mapper.map_point(x[i], y[i]) {
                        cur.push(pt);
                    } else if !cur.is_empty() {
                        segments.push(std::mem::take(&mut cur));
                    }
                }
                if !cur.is_empty() {
                    segments.push(cur);
                }
                for seg in segments {
                    stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                }
            }

            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                if polar_mapper.map_point(x[i], y[i]).is_none() {
                    continue;
                }
                let ang = polar_mapper.screen_angle(x[i]);
                let et_x = polar_mapper.theta_dir * -ang.sin();
                let et_y = polar_mapper.theta_dir * -ang.cos();

                // Radial error whiskers (yerr) along constant theta with perpendicular caps
                if let Some(ye) = yerr.as_deref()
                    && let Some(&err) = ye.get(i)
                    && err.is_finite()
                    && err >= 0.0
                {
                    let p_lo = polar_mapper
                        .map_point(x[i], y[i] - err)
                        .or_else(|| polar_mapper.map_point(x[i], polar_mapper.r_origin));
                    let p_hi = polar_mapper.map_point(x[i], y[i] + err);
                    if let (Some([x0, y0]), Some([x1, y1])) = (p_lo, p_hi) {
                        stroke_line(surface, x0, y0, x1, y1, c, lw, &[], LineCap::Round);
                        if *capsize > 0.0 {
                            stroke_line(
                                surface,
                                x0 - capsize * et_x,
                                y0 - capsize * et_y,
                                x0 + capsize * et_x,
                                y0 + capsize * et_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                            stroke_line(
                                surface,
                                x1 - capsize * et_x,
                                y1 - capsize * et_y,
                                x1 + capsize * et_x,
                                y1 + capsize * et_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                        }
                    }
                }

                // Angular error arcs (xerr) at constant r with radial caps
                if let Some(xe) = xerr.as_deref()
                    && let Some(&err) = xe.get(i)
                    && err.is_finite()
                    && err > 0.0
                    && let Some(pr) = polar_mapper.r_to_px(y[i])
                    && pr > 0.25
                {
                    let sa0 = polar_mapper.screen_angle(x[i] - err);
                    let sa1 = polar_mapper.screen_angle(x[i] + err);
                    let (ta, tb) = if sa0 <= sa1 { (sa0, sa1) } else { (sa1, sa0) };
                    let sweep = (tb - ta).abs();
                    if sweep >= TAU - 2e-4 {
                        fill_stroke_ellipse(
                            surface,
                            polar_mapper.cx,
                            polar_mapper.cy,
                            pr,
                            pr,
                            None,
                            Some((c, lw)),
                        );
                    } else {
                        let steps = ((sweep / 0.08).ceil() as usize).clamp(4, 96);
                        let mut arc_pts = Vec::with_capacity(steps + 1);
                        for s in 0..=steps {
                            let a = ta + (tb - ta) * (s as f64 / steps as f64);
                            arc_pts.push([
                                polar_mapper.cx + pr * a.cos(),
                                polar_mapper.cy - pr * a.sin(),
                            ]);
                        }
                        stroke_polyline(surface, &arc_pts, c, lw, &[], false);
                        if *capsize > 0.0 {
                            let [x0, y0] = arc_pts[0];
                            let [x1, y1] = *arc_pts.last().unwrap();
                            let (er0_x, er0_y) = (ta.cos(), -ta.sin());
                            let (er1_x, er1_y) = (tb.cos(), -tb.sin());
                            stroke_line(
                                surface,
                                x0 - capsize * er0_x,
                                y0 - capsize * er0_y,
                                x0 + capsize * er0_x,
                                y0 + capsize * er0_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                            stroke_line(
                                surface,
                                x1 - capsize * er1_x,
                                y1 - capsize * er1_y,
                                x1 + capsize * er1_x,
                                y1 + capsize * er1_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                        }
                    }
                }
            }

            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r_m = 0.5 * *markersize;
                for i in 0..n {
                    if let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) {
                        draw_marker(surface, px, py, r_m, *marker, c, None);
                    }
                }
            }
        }

        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return;
            }
            let lw = linewidth.max(0.5);
            let lc = line_color.with_alpha((line_color.a * *alpha).clamp(0.0, 1.0));
            let mc = marker_color.with_alpha((marker_color.a * *alpha).clamp(0.0, 1.0));
            let base_r = if baseline.is_finite() && polar_mapper.r_to_px(*baseline).is_some() {
                *baseline
            } else {
                polar_mapper.r_origin
            };

            // Optional baseline circle or sector arc when baseline lies outside the pole
            if let Some(pr_base) = polar_mapper.r_to_px(base_r)
                && pr_base > 0.5
            {
                let base_col = lc.with_alpha((lc.a * 0.75).clamp(0.0, 1.0));
                let base_lw = (lw * 0.85).max(0.5);
                if base_col.a > 0.0 {
                    if polar_mapper.is_full_circle {
                        fill_stroke_ellipse(
                            surface,
                            polar_mapper.cx,
                            polar_mapper.cy,
                            pr_base,
                            pr_base,
                            None,
                            Some((base_col, base_lw)),
                        );
                    } else {
                        let span_deg = (polar_mapper.a1_deg - polar_mapper.a0_deg).abs();
                        let n_seg = ((span_deg / 2.5).ceil() as usize).clamp(16, 180);
                        let arc_pts: Vec<[f64; 2]> = (0..=n_seg)
                            .map(|k| {
                                let deg = polar_mapper.a0_deg
                                    + (polar_mapper.a1_deg - polar_mapper.a0_deg)
                                        * (k as f64 / n_seg as f64);
                                let a = polar_mapper.screen_angle(deg.to_radians());
                                [
                                    polar_mapper.cx + pr_base * a.cos(),
                                    polar_mapper.cy - pr_base * a.sin(),
                                ]
                            })
                            .collect();
                        stroke_polyline(surface, &arc_pts, base_col, base_lw, &[], false);
                    }
                }
            }

            for i in 0..n {
                if let (Some(p0), Some(p1)) = (
                    polar_mapper.map_point(x[i], base_r),
                    polar_mapper.map_point(x[i], y[i]),
                ) {
                    stroke_line(
                        surface,
                        p0[0],
                        p0[1],
                        p1[0],
                        p1[1],
                        lc,
                        lw,
                        &[],
                        LineCap::Round,
                    );
                    if *markersize > 0.0 {
                        draw_marker(
                            surface,
                            p1[0],
                            p1[1],
                            0.5 * *markersize,
                            MarkerShape::Circle,
                            mc,
                            None,
                        );
                    }
                }
            }
        }

        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return;
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return;
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (zmin, zmax) = finite_minmax(z);

            let mut resolved_levels: Vec<f64> =
                levels.iter().copied().filter(|v| v.is_finite()).collect();
            resolved_levels.sort_by(|a, b| a.total_cmp(b));
            resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            if resolved_levels.is_empty() || (*filled && resolved_levels.len() < 2) {
                let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    resolved_levels = nice;
                } else {
                    let n_auto = 8usize;
                    let span = if (zmax - zmin).abs() < 1e-15 {
                        1.0
                    } else {
                        zmax - zmin
                    };
                    resolved_levels = (0..=n_auto)
                        .map(|i| zmin + span * (i as f64 / n_auto as f64))
                        .collect();
                }
            }
            if resolved_levels.is_empty() {
                return;
            }

            let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
            let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

            if *filled {
                let n_inner = resolved_levels.len().saturating_sub(1);
                if n_inner == 0 {
                    return;
                }
                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = resolved_levels[0];
                let last = resolved_levels[n_inner];
                let lo_sentinel = zmin.min(first) - 1e6;
                let hi_sentinel = zmax.max(last) + 1e6;

                let mut bands: Vec<(f64, f64, Color)> =
                    Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
                if extend_min {
                    bands.push((lo_sentinel, first, cmap.sample(0.0)));
                }
                for b in 0..n_inner {
                    let blo = resolved_levels[b];
                    let bhi = resolved_levels[b + 1];
                    let mid = 0.5 * (blo + bhi);
                    bands.push((blo, bhi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                if extend_max {
                    bands.push((last, hi_sentinel, cmap.sample(1.0)));
                }

                let mut band_builders: Vec<PathBuilder> =
                    (0..bands.len()).map(|_| PathBuilder::new()).collect();
                let last_band_idx = bands.len() - 1;

                let get_pt = |row: usize, col: usize| -> ([f64; 2], f64) {
                    let v = z[row * *ncols + col];
                    if is_1d {
                        ([x[col], y[row]], v)
                    } else {
                        let idx = row * *ncols + col;
                        ([x[idx], y[idx]], v)
                    }
                };

                for row in 0..(*nrows - 1) {
                    for col in 0..(*ncols - 1) {
                        let (p0, v0) = get_pt(row, col);
                        let (p1, v1) = get_pt(row, col + 1);
                        let (p2, v2) = get_pt(row + 1, col + 1);
                        let (p3, v3) = get_pt(row + 1, col);
                        if !v0.is_finite()
                            || !v1.is_finite()
                            || !v2.is_finite()
                            || !v3.is_finite()
                            || !p0[0].is_finite()
                            || !p0[1].is_finite()
                            || !p1[0].is_finite()
                            || !p1[1].is_finite()
                            || !p2[0].is_finite()
                            || !p2[1].is_finite()
                            || !p3[0].is_finite()
                            || !p3[1].is_finite()
                        {
                            continue;
                        }

                        let tris = [
                            [(p0, v0), (p1, v1), (p2, v2)],
                            [(p0, v0), (p2, v2), (p3, v3)],
                        ];
                        for tri in &tris {
                            let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                            let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                            for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                                if extend_min && b == 0 {
                                    if tmin >= first {
                                        continue;
                                    }
                                } else if extend_max && b == last_band_idx {
                                    if tmax <= last {
                                        continue;
                                    }
                                } else if tmax < blo || tmin > bhi {
                                    continue;
                                }
                                let poly = clip_tri_scalar_band(tri, blo, bhi);
                                if poly.len() < 3 {
                                    continue;
                                }
                                let Some(first_pt) = polar_mapper.map_point(poly[0][0], poly[0][1])
                                else {
                                    continue;
                                };
                                let mut mapped = Vec::with_capacity(poly.len() * 2);
                                mapped.push(first_pt);
                                let mut all_ok = true;
                                for k in 0..poly.len() {
                                    let a = poly[k];
                                    let b_pt = poly[(k + 1) % poly.len()];
                                    if !append_polar_subdivided_edge(
                                        &mut mapped,
                                        a,
                                        b_pt,
                                        polar_mapper,
                                    ) {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if all_ok && mapped.len() >= 3 {
                                    push_polygon_to_builder(&mut band_builders[b], &mapped);
                                }
                            }
                        }
                    }
                }

                for ((_, _, col), pb) in bands.into_iter().zip(band_builders) {
                    let fill_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let contour_levels = compute_contours(x, y, z, *nrows, *ncols, &resolved_levels);
                let lw = linewidth.max(0.5);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contour_levels {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if stroke_col.a <= 0.0 {
                        continue;
                    }
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in &cl.polylines {
                        if poly.len() < 2 {
                            continue;
                        }
                        let mut cur: Vec<[f64; 2]> = Vec::new();
                        let mut prev_raw: Option<[f64; 2]> = None;
                        for &[th, rv] in poly {
                            if let Some(mp) = polar_mapper.map_point(th, rv) {
                                if let Some([pth, prv]) = prev_raw {
                                    let steps =
                                        (((th - pth).abs() / 0.15).ceil() as usize).clamp(1, 16);
                                    for s in 1..=steps {
                                        let t = s as f64 / steps as f64;
                                        if let Some(sp) = polar_mapper
                                            .map_point(pth + t * (th - pth), prv + t * (rv - prv))
                                        {
                                            cur.push(sp);
                                        }
                                    }
                                } else {
                                    cur.push(mp);
                                }
                                prev_raw = Some([th, rv]);
                            } else {
                                if cur.len() >= 2 {
                                    stroke_polyline(surface, &cur, stroke_col, lw, dash, false);
                                }
                                cur.clear();
                                prev_raw = None;
                            }
                        }
                        if cur.len() >= 2 {
                            stroke_polyline(surface, &cur, stroke_col, lw, dash, false);
                        }
                    }
                }
            }
        }

        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return;
            }
            let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
            if eff_alpha <= 0.0 {
                return;
            }
            let c = color.with_alpha(eff_alpha);

            let mut max_mag = 0.0_f64;
            for i in 0..n {
                if u[i].is_finite() && v[i].is_finite() {
                    max_mag = max_mag.max(u[i].hypot(v[i]));
                }
            }
            if max_mag <= 0.0 {
                return;
            }

            let target_max_pt = ((2.0 * polar_mapper.r_outer) / ((n as f64).sqrt().max(2.0) * 1.4))
                .clamp(10.0, 26.0);
            let lw = linewidth.max(0.6);
            let r_span = (polar_mapper.r_max - polar_mapper.r_origin)
                .abs()
                .max(1e-12);
            let r_px_per_unit = polar_mapper.r_outer / r_span;
            let hl = head_length.max(1.5);
            let hw = head_width.max(1.0);

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) else {
                    continue;
                };

                let ang = polar_mapper.screen_angle(x[i]);
                let er = [ang.cos(), -ang.sin()];
                let et = [
                    polar_mapper.theta_dir * -ang.sin(),
                    polar_mapper.theta_dir * -ang.cos(),
                ];

                let [tx, ty] = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
                    if let Some([ex, ey]) = polar_mapper.map_point(x[i] + u[i] * s, y[i] + v[i] * s)
                        && (ex - px).hypot(ey - py) > 1e-3
                    {
                        [ex, ey]
                    } else {
                        let factor = s * r_px_per_unit;
                        [
                            px + (u[i] * et[0] + v[i] * er[0]) * factor,
                            py + (u[i] * et[1] + v[i] * er[1]) * factor,
                        ]
                    }
                } else {
                    let factor = target_max_pt / max_mag;
                    [
                        px + (u[i] * et[0] + v[i] * er[0]) * factor,
                        py + (u[i] * et[1] + v[i] * er[1]) * factor,
                    ]
                };

                if let Some(base) = draw_arrowhead(surface, [px, py], [tx, ty], c, hl, hw, 0.65) {
                    stroke_line(
                        surface,
                        px,
                        py,
                        base[0],
                        base[1],
                        c,
                        lw,
                        &[],
                        LineCap::Round,
                    );
                }
            }
        }

        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Geo Projection Rendering
// ---------------------------------------------------------------------------

struct GeoRenderConfig {
    projection: GeoProjection,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Option<Color>,
    land_color: Option<Color>,
    show_borders: bool,
    show_rivers: bool,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    lon_step: Option<f64>,
    lat_step: Option<f64>,
    show_labels: bool,
    show_lon_labels: Option<bool>,
    show_lat_labels: Option<bool>,
    dms: bool,
    show_lakes: bool,
    round_boundary: bool,
    show_minor_graticules: Option<bool>,
    coast_color: Option<Color>,
    border_color: Option<Color>,
    river_color: Option<Color>,
    lake_color: Option<Color>,
    show_innerborders: bool,
    innerborders_color: Option<Color>,
}

fn render_axes_geo(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cfg: &GeoRenderConfig,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let projection = cfg.projection;
    let center_lon = cfg.center_lon;
    let mapper = DataMapper2D::from_axes(ax, ax_layout);
    let boundary_proj = projection_extent_boundary(
        projection,
        center_lon,
        cfg.lonlim,
        cfg.latlim,
        cfg.boundinglat,
        cfg.round_boundary,
    );
    let boundary_pts: Vec<[f64; 2]> = boundary_proj
        .iter()
        .filter_map(|p| mapper.map_point(p[0], p[1]))
        .collect();
    let boundary_path = build_polygon_path(&boundary_pts);

    let default_grat_step = if matches!(projection, GeoProjection::Orthographic { .. }) {
        20.0
    } else {
        30.0
    };
    let grat_lon_step = cfg
        .lon_step
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_grat_step);
    let grat_lat_step = cfg
        .lat_step
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_grat_step);

    // 1. Ocean background fill inside projection boundary
    let ocean = cfg
        .ocean_color
        .or(ax.config.facecolor)
        .unwrap_or(theme.axes_facecolor);
    if ocean.a > 0.0 {
        fill_stroke_polygon(surface, &boundary_pts, Some(ocean), None);
    }

    // 2. Clipped map layers & lon/lat data overlays
    with_path_clip(surface, boundary_path.as_ref(), |surface| {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        let is_filled_geo_grid = |s: &SeriesSpec| {
            matches!(
                s,
                SeriesSpec::QuadMesh { .. }
                    | SeriesSpec::Image { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::Contour { filled: true, .. }
                    | SeriesSpec::TriColor { .. }
                    | SeriesSpec::TriContour { filled: true, .. }
                    | SeriesSpec::HexBin { .. }
            )
        };

        // Filled 2D gridded overlays underneath land polygons & coastlines
        for &idx in &order {
            if is_filled_geo_grid(&ax.series[idx]) {
                render_geo_series(
                    surface,
                    spec,
                    &ax.series[idx],
                    projection,
                    center_lon,
                    &mapper,
                    &ax.config.color_norm,
                    ax.config.hatch,
                    theme,
                    fonts,
                )?;
            }
        }

        // Optional land polygon fill drawn above gridded overlays
        if let Some(lc) = cfg.land_color.filter(|c| c.a > 0.0) {
            render_geo_land_fill(surface, projection, center_lon, lc, &mapper);
        }

        // Optional bundled world lakes
        if cfg.show_lakes {
            let lake_fill = cfg
                .lake_color
                .or(cfg.ocean_color)
                .unwrap_or_else(|| Color::from_rgba8(0xB8, 0xD8, 0xEB, 255));
            let lake_stroke = cfg.show_coastlines.then(|| {
                (
                    cfg.coast_color
                        .unwrap_or_else(|| theme.axes_edgecolor.with_alpha(0.75)),
                    0.35,
                )
            });
            render_geo_lakes_fill(
                surface,
                projection,
                center_lon,
                lake_fill,
                lake_stroke,
                &mapper,
            );
        }

        // World rivers
        if cfg.show_rivers {
            let river_col = cfg
                .river_color
                .unwrap_or_else(|| Color::from_rgba8(0x4A, 0x90, 0xD9, 255));
            render_geo_polylines(
                surface,
                world_rivers(),
                projection,
                center_lon,
                &mapper,
                river_col,
                0.5,
            );
        }

        // World international borders
        if cfg.show_borders {
            let border_col = cfg
                .border_color
                .unwrap_or_else(|| Color::from_rgba8(0x64, 0x74, 0x8B, 255));
            render_geo_polylines(
                surface,
                world_borders(),
                projection,
                center_lon,
                &mapper,
                border_col,
                0.45,
            );
        }

        // Sub-national administrative borders (states / provinces)
        if cfg.show_innerborders {
            let inner_col = cfg
                .innerborders_color
                .unwrap_or_else(|| Color::from_rgba8(0x80, 0x80, 0x80, 255));
            render_geo_polylines(
                surface,
                world_innerborders(),
                projection,
                center_lon,
                &mapper,
                inner_col,
                0.45,
            );
        }

        // World coastlines on top of land & filled 2D fields
        if cfg.show_coastlines {
            let coast_col = cfg
                .coast_color
                .unwrap_or_else(|| theme.axes_edgecolor.with_alpha(0.75));
            if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                for poly in world_coastlines() {
                    let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
                    for seg in &clipped.arcs {
                        let mapped: Vec<[f64; 2]> = seg
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        stroke_polyline(surface, &mapped, coast_col, 0.65, &[], false);
                    }
                }
            } else {
                for poly in world_coastlines() {
                    for seg in project_polyline_lonlat_shifted(poly, projection, center_lon) {
                        let mapped: Vec<[f64; 2]> = seg
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        stroke_polyline(surface, &mapped, coast_col, 0.65, &[], false);
                    }
                }
            }
        }

        // Graticule grid (honoring lon_step, lat_step, show_minor_graticules, and regional bounds)
        if cfg.show_graticules {
            let grat_col = theme.grid_color.with_alpha(0.18);
            let show_minor = cfg.show_minor_graticules.unwrap_or(true);
            if show_minor {
                let minor_col = theme.grid_color.with_alpha(0.14);
                for line in graticule_lines_shifted(
                    projection,
                    center_lon,
                    grat_lon_step * 0.5,
                    grat_lat_step * 0.5,
                    cfg.lonlim,
                    cfg.latlim,
                    cfg.boundinglat,
                ) {
                    let mapped: Vec<[f64; 2]> = line
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, minor_col, 0.40, &[], false);
                }
            }
            for line in graticule_lines_shifted(
                projection,
                center_lon,
                grat_lon_step,
                grat_lat_step,
                cfg.lonlim,
                cfg.latlim,
                cfg.boundinglat,
            ) {
                let mapped: Vec<[f64; 2]> = line
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(surface, &mapped, grat_col, 0.5, &[], false);
            }
        }

        // Projected polygon patches (e.g. choropleths) above land/graticules and below point/line overlays
        for patch in &ax.patches {
            if matches!(patch, PatchSpec::Polygon { .. }) {
                render_geo_patch(
                    surface, patch, projection, center_lon, &mapper, theme, fonts,
                );
            }
        }

        // Line / scatter / quiver / barbs / streamplot / fill-between / line-contour overlays on top of coastlines
        for &idx in &order {
            if !is_filled_geo_grid(&ax.series[idx]) {
                render_geo_series(
                    surface,
                    spec,
                    &ax.series[idx],
                    projection,
                    center_lon,
                    &mapper,
                    &ax.config.color_norm,
                    ax.config.hatch,
                    theme,
                    fonts,
                )?;
            }
        }

        // Annotations (axes fraction or lon/lat)
        for ann in &ax.annotations {
            let pos = if ann.in_axes_fraction {
                let pb = mapper.plot_box;
                Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
            } else {
                project_lonlat_shifted(ann.x, ann.y, projection, center_lon)
                    .and_then(|p| mapper.map_point(p[0], p[1]))
            };
            if let Some([ax_x, ax_y]) = pos {
                draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
            }
        }

        // Non-polygon patches in lon/lat
        for patch in &ax.patches {
            if !matches!(patch, PatchSpec::Polygon { .. }) {
                render_geo_patch(
                    surface, patch, projection, center_lon, &mapper, theme, fonts,
                );
            }
        }

        Ok(())
    })?;

    // 3. Projection boundary border
    let geo_edge_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.axes_edgecolor);
    if boundary_pts.len() >= 3 {
        stroke_polyline(
            surface,
            &boundary_pts,
            geo_edge_col,
            theme.axes_linewidth,
            &[],
            true,
        );
    }

    // 3b. Meridian and parallel tick labels around the map boundary
    if cfg.show_labels || cfg.show_lon_labels == Some(true) || cfg.show_lat_labels == Some(true) {
        let want_lon = cfg.show_lon_labels.unwrap_or(cfg.show_labels);
        let want_lat = cfg.show_lat_labels.unwrap_or(cfg.show_labels);
        let ticks = geo_tick_labels(
            projection,
            center_lon,
            grat_lon_step,
            grat_lat_step,
            cfg.lonlim,
            cfg.latlim,
            cfg.boundinglat,
            cfg.dms,
        );
        let (bxmin, bxmax, bymin, bymax) = projection_extent_bounds(
            projection,
            center_lon,
            cfg.lonlim,
            cfg.latlim,
            cfg.boundinglat,
        );
        let [map_cx, map_cy] = mapper
            .map_point(0.5 * (bxmin + bxmax), 0.5 * (bymin + bymax))
            .unwrap_or([ax_layout.plot_box.center_x(), ax_layout.plot_box.center_y()]);
        let polar_rim = projection.is_polar() && cfg.lonlim.is_none() && cfg.latlim.is_none();
        let collapses_poles = matches!(
            projection,
            GeoProjection::Mollweide
                | GeoProjection::Hammer
                | GeoProjection::Aitoff
                | GeoProjection::Sinusoidal
                | GeoProjection::InterruptedGoodeHomolosine { .. }
                | GeoProjection::Polyconic { .. }
                | GeoProjection::Bonne { .. }
        ) && cfg.lonlim.is_none()
            && cfg.latlim.is_none();
        let fs = (theme.tick_label_size * 0.88).max(5.5);
        let pad = theme.tick_major_pad.max(3.0);
        let mut placed_boxes: Vec<(f64, f64, f64, f64)> = Vec::new();

        for tick in ticks {
            if tick.is_lon && !want_lon {
                continue;
            }
            if !tick.is_lon && !want_lat {
                continue;
            }
            if !polar_rim && (tick.side == 1 || tick.side == 3) {
                continue;
            }
            if tick.label.is_empty() {
                continue;
            }
            let Some([px, py]) = mapper.map_point(tick.x, tick.y) else {
                continue;
            };
            let (tw, th) = estimate_text_size(&tick.label, fs, false);
            let (lx, ly, align) = if polar_rim {
                let dx = px - map_cx;
                let dy = py - map_cy;
                let d = dx.hypot(dy).max(1e-6);
                let ux = dx / d;
                let uy = dy / d;
                let align = if ux > 0.35 {
                    TextAlign::Left
                } else if ux < -0.35 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (
                    px + (pad + 1.5) * ux,
                    py + (pad + 1.5) * uy + 0.35 * th * uy,
                    align,
                )
            } else if collapses_poles && tick.is_lon {
                (px, py + 0.5 * th + 2.0, TextAlign::Center)
            } else {
                match tick.side {
                    0 => (px, py + pad + 0.5 * th, TextAlign::Center),
                    1 => (px, py - pad - 0.5 * th, TextAlign::Center),
                    2 => (px - pad, py, TextAlign::Right),
                    _ => (px + pad, py, TextAlign::Left),
                }
            };

            let x0 = match align {
                TextAlign::Left => lx,
                TextAlign::Center => lx - 0.5 * tw,
                TextAlign::Right => lx - tw,
            };
            let box_rect = (x0, ly - 0.5 * th, x0 + tw, ly + 0.5 * th);
            let overlaps = placed_boxes.iter().any(|&(ax0, ay0, ax1, ay1)| {
                box_rect.0 < ax1 + 2.0
                    && box_rect.2 + 2.0 > ax0
                    && box_rect.1 < ay1 + 1.5
                    && box_rect.3 + 1.5 > ay0
            });
            if overlaps {
                continue;
            }
            placed_boxes.push(box_rect);

            let geo_tick_col = if tick.is_lon {
                ax.config
                    .x_color
                    .or(ax.config.y_color)
                    .unwrap_or(theme.tick_color)
            } else {
                ax.config
                    .y_color
                    .or(ax.config.x_color)
                    .unwrap_or(theme.tick_color)
            };

            if !polar_rim {
                let tick_len = 2.5;
                match tick.side {
                    0 => stroke_line(
                        surface,
                        px,
                        py,
                        px,
                        py + tick_len,
                        geo_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    ),
                    1 => stroke_line(
                        surface,
                        px,
                        py - tick_len,
                        px,
                        py,
                        geo_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    ),
                    2 => stroke_line(
                        surface,
                        px - tick_len,
                        py,
                        px,
                        py,
                        geo_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    ),
                    _ => stroke_line(
                        surface,
                        px,
                        py,
                        px + tick_len,
                        py,
                        geo_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    ),
                }
            }

            draw_text_anchored(
                surface,
                fonts,
                &tick.label,
                lx,
                ly,
                fs,
                FontWeight::Normal,
                geo_tick_col,
                align,
                0.0,
            );
        }
    }

    // 4. Titles / labels
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

fn has_non_meridian_seam(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Healpix { .. }
            | GeoProjection::Spilhaus
            | GeoProjection::ObliqueMercator { .. }
            | GeoProjection::TwoPointEquidistant { .. }
    )
}

fn project_seam_safe_polygon_rings(
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
    let mut segs = project_polyline_lonlat_shifted(poly, projection, center_lon);
    if segs.is_empty() {
        return Vec::new();
    }
    let (xmin, xmax, ymin, ymax) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax - xmin).abs().max(1e-6);
    let jump_y = 0.45 * (ymax - ymin).abs().max(1e-6);
    let is_jump =
        |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() > jump_x || (a[1] - b[1]).abs() > jump_y;
    if segs.len() >= 2
        && let (Some(&first_pt), Some(&last_pt)) = (
            segs.first().and_then(|s| s.first()),
            segs.last().and_then(|s| s.last()),
        )
        && !is_jump(last_pt, first_pt)
        && let Some(mut tail) = segs.pop()
    {
        let head = segs.remove(0);
        tail.extend(head);
        segs.insert(0, tail);
    }
    segs.into_iter()
        .filter(|seg| {
            seg.len() >= 3
                && seg
                    .first()
                    .zip(seg.last())
                    .is_some_and(|(&a, &b)| !is_jump(a, b))
        })
        .collect()
}

fn render_geo_land_fill(
    surface: &mut Surface<'_>,
    projection: GeoProjection,
    center_lon: f64,
    land_color: Color,
    mapper: &DataMapper2D<'_>,
) {
    match projection {
        GeoProjection::Orthographic {
            center_lon: ortho_lon,
            center_lat: ortho_lat,
        } => {
            for poly in world_coastlines() {
                let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
                for ring in &clipped.fills {
                    let mapped: Vec<[f64; 2]> = ring
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    fill_stroke_polygon(surface, &mapped, Some(land_color), None);
                }
            }
        }
        _ if has_non_meridian_seam(projection) => {
            for poly in world_coastlines() {
                for ring in project_seam_safe_polygon_rings(poly, projection, center_lon) {
                    let mapped: Vec<[f64; 2]> = ring
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    fill_stroke_polygon(surface, &mapped, Some(land_color), None);
                }
            }
        }
        _ if projection.effective_center_lon(center_lon).abs() > 1e-6 => {
            for poly in world_coastlines() {
                for seg in project_polyline_lonlat_shifted(poly, projection, center_lon) {
                    if seg.len() >= 3 {
                        let mapped: Vec<[f64; 2]> = seg
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        fill_stroke_polygon(surface, &mapped, Some(land_color), None);
                    }
                }
            }
        }
        _ => {
            for poly in world_coastlines() {
                let mapped: Vec<[f64; 2]> = poly
                    .iter()
                    .filter_map(|&(lon, lat)| {
                        project_lonlat_shifted(lon, lat, projection, center_lon)
                            .and_then(|p| mapper.map_point(p[0], p[1]))
                    })
                    .collect();
                fill_stroke_polygon(surface, &mapped, Some(land_color), None);
            }
        }
    }
}

fn render_geo_lakes_fill(
    surface: &mut Surface<'_>,
    projection: GeoProjection,
    center_lon: f64,
    fill_color: Color,
    stroke: Option<(Color, f64)>,
    mapper: &DataMapper2D<'_>,
) {
    if fill_color.a <= 0.0 && stroke.is_none() {
        return;
    }
    let fill = (fill_color.a > 0.0).then_some(fill_color);
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        for lake in world_lakes() {
            let clipped = orthographic_clip_polygon(lake, ortho_lon, ortho_lat);
            for ring in &clipped.fills {
                let mapped: Vec<[f64; 2]> = ring
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                fill_stroke_polygon(surface, &mapped, fill, None);
            }
            if let Some((sc, sw)) = stroke {
                for seg in &clipped.arcs {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, sc, sw, &[], false);
                }
            }
        }
    } else {
        for lake in world_lakes() {
            for seg in project_polyline_lonlat_shifted(lake, projection, center_lon) {
                if seg.len() >= 3 {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    fill_stroke_polygon(surface, &mapped, fill, stroke);
                }
            }
        }
    }
}

struct OrthoBasis {
    view_dir: [f64; 3],
    east: [f64; 3],
    north: [f64; 3],
}

impl OrthoBasis {
    fn new(center_lon: f64, center_lat: f64) -> Option<Self> {
        if !center_lon.is_finite() || !center_lat.is_finite() {
            return None;
        }
        let lon0 = center_lon.to_radians();
        let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
        Some(Self {
            view_dir: [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()],
            east: [-lon0.sin(), lon0.cos(), 0.0],
            north: [
                -lat0.sin() * lon0.cos(),
                -lat0.sin() * lon0.sin(),
                lat0.cos(),
            ],
        })
    }

    #[inline]
    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    fn project(&self, p: [f64; 3]) -> [f64; 2] {
        [Self::dot3(p, self.east), Self::dot3(p, self.north)]
    }

    #[inline]
    fn horizon_intersection(&self, a: [f64; 3], da: f64, b: [f64; 3], db: f64) -> [f64; 2] {
        let denom = da - db;
        let t = if denom.abs() < 1e-15 {
            0.5
        } else {
            (da / denom).clamp(0.0, 1.0)
        };
        let p = [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ];
        let q = self.project(p);
        let len = q[0].hypot(q[1]).max(1e-12);
        [q[0] / len, q[1] / len]
    }

    #[inline]
    fn inverse_horizon_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        let p3 = [
            x * self.east[0] + y * self.north[0],
            x * self.east[1] + y * self.north[1],
            x * self.east[2] + y * self.north[2],
        ];
        let lat_deg = p3[2].clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = p3[1].atan2(p3[0]).to_degrees();
        (lon_deg, lat_deg)
    }
}

struct ClippedOrthoPoly {
    fills: Vec<Vec<[f64; 2]>>,
    arcs: Vec<Vec<[f64; 2]>>,
}

fn render_geo_polylines(
    surface: &mut Surface<'_>,
    lines: &[&[(f64, f64)]],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    color: Color,
    width: f64,
) {
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        for line in lines {
            for seg in orthographic_clip_polyline(line, ortho_lon, ortho_lat) {
                let mapped: Vec<[f64; 2]> = seg
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(surface, &mapped, color, width, &[], false);
            }
        }
    } else {
        for line in lines {
            for seg in project_polyline_lonlat_shifted(line, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = seg
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(surface, &mapped, color, width, &[], false);
            }
        }
    }
}

fn point_in_poly_lonlat(lon_deg: f64, lat_deg: f64, poly: &[(f64, f64)]) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || poly.len() < 3 {
        return false;
    }
    if lat_deg <= -89.999 && poly.iter().any(|&(_, lat)| lat <= -89.9) {
        return true;
    }
    let lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % n];
        if (y1 > lat_deg) != (y2 > lat_deg) {
            let x_intersect = x1 + (lat_deg - y1) * (x2 - x1) / (y2 - y1);
            if lon < x_intersect {
                inside = !inside;
            }
        }
    }
    inside
}

fn poly_signed_area_lonlat(poly: &[(f64, f64)]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum
}

fn orthographic_clip_polygon(
    poly: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> ClippedOrthoPoly {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    };

    let mut n = poly.len();
    if n >= 2
        && (poly[0].0 - poly[n - 1].0).abs() < 1e-9
        && (poly[0].1 - poly[n - 1].1).abs() < 1e-9
    {
        n -= 1;
    }
    if n < 3 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    let pts3: Vec<[f64; 3]> = poly[..n]
        .iter()
        .map(|&(lon, lat)| lonlat_to_sphere3d(lon, lat, 1.0))
        .collect();
    let dots: Vec<f64> = pts3
        .iter()
        .map(|&p| OrthoBasis::dot3(p, basis.view_dir))
        .collect();

    if dots.iter().all(|&d| d < 0.0) {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    if dots.iter().all(|&d| d >= 0.0) {
        let mut ring: Vec<[f64; 2]> = pts3.iter().map(|&p| basis.project(p)).collect();
        ring.push(ring[0]);

        let mut arcs = Vec::new();
        let mut cur_arc: Vec<[f64; 2]> = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            if poly[i].1 <= -89.9 || poly[j].1 <= -89.9 {
                if cur_arc.len() >= 2 {
                    arcs.push(std::mem::take(&mut cur_arc));
                } else {
                    cur_arc.clear();
                }
                continue;
            }
            if cur_arc.is_empty() {
                cur_arc.push(ring[i]);
            }
            cur_arc.push(ring[j]);
        }
        if cur_arc.len() >= 2 {
            arcs.push(cur_arc);
        }

        return ClippedOrthoPoly {
            fills: vec![ring],
            arcs,
        };
    }

    let start = dots.iter().position(|&d| d < 0.0).unwrap_or(0);
    let mut front_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut stroke_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur_arc: Vec<[f64; 2]> = Vec::new();
    let mut cur_stroke: Vec<[f64; 2]> = Vec::new();

    for k in 0..n {
        let i = (start + k) % n;
        let j = (start + k + 1) % n;
        let da = dots[i];
        let db = dots[j];
        let pa = pts3[i];
        let pb = pts3[j];
        let is_pole_cut = poly[i].1 <= -89.9 || poly[j].1 <= -89.9;

        if da < 0.0 && db >= 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            let q_b = basis.project(pb);
            cur_arc = vec![q_int];
            if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                cur_arc.push(q_b);
            }
            if !is_pole_cut {
                cur_stroke = vec![q_int];
                if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                    cur_stroke.push(q_b);
                }
            } else {
                cur_stroke.clear();
            }
        } else if da >= 0.0 && db >= 0.0 {
            let q_b = basis.project(pb);
            if cur_arc
                .last()
                .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_b);
            }
            if is_pole_cut {
                if cur_stroke.len() >= 2 {
                    stroke_arcs.push(std::mem::take(&mut cur_stroke));
                } else {
                    cur_stroke.clear();
                }
            } else {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_b);
                }
            }
        } else if da >= 0.0 && db < 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            if cur_arc
                .last()
                .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_int);
            }
            if cur_arc.len() >= 2 {
                front_arcs.push(std::mem::take(&mut cur_arc));
            } else {
                cur_arc.clear();
            }
            if !is_pole_cut {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_int);
                }
            }
            if cur_stroke.len() >= 2 {
                stroke_arcs.push(std::mem::take(&mut cur_stroke));
            } else {
                cur_stroke.clear();
            }
        }
    }

    let m = front_arcs.len();
    if m == 0 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: stroke_arcs,
        };
    }

    let k2 = 2 * m;
    let mut angles = Vec::with_capacity(k2);
    for arc in &front_arcs {
        let p0 = arc[0];
        let p1 = *arc.last().unwrap();
        angles.push(p0[1].atan2(p0[0]).rem_euclid(TAU));
        angles.push(p1[1].atan2(p1[0]).rem_euclid(TAU));
    }

    let mut sorted: Vec<usize> = (0..k2).collect();
    sorted.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));

    let ring_slice = &poly[..n];
    let mut even_score = 0.0_f64;
    let mut odd_score = 0.0_f64;
    for idx in 0..k2 {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let d_ccw = (angles[v] - angles[u]).rem_euclid(TAU);
        if d_ccw <= 1e-12 {
            continue;
        }
        // Test multiple samples along the limb interval against THIS polygon only
        // (never against unrelated continents via global `point_in_land`).
        for frac in [0.25_f64, 0.50, 0.75] {
            let sample_a = angles[u] + frac * d_ccw;
            let (slon, slat) = basis.inverse_horizon_lonlat(sample_a.cos(), sample_a.sin());
            if point_in_poly_lonlat(slon, slat, ring_slice) {
                if idx.is_multiple_of(2) {
                    even_score += d_ccw / 3.0;
                } else {
                    odd_score += d_ccw / 3.0;
                }
            }
        }
    }

    let start_parity = if (even_score - odd_score).abs() < 1e-12 {
        if m == 1 {
            let d0 = (angles[sorted[1]] - angles[sorted[0]]).rem_euclid(TAU);
            let d1 = TAU - d0;
            if d0 <= d1 { 0 } else { 1 }
        } else {
            // Tie-break using exact polygon winding (CW -> entry-to-exit CCW intervals).
            let expect_entry_u = poly_signed_area_lonlat(ring_slice) <= 0.0;
            let mut w_even = 0usize;
            let mut w_odd = 0usize;
            for idx in 0..k2 {
                let u_is_entry = sorted[idx].is_multiple_of(2);
                let v_is_exit = !sorted[(idx + 1) % k2].is_multiple_of(2);
                let matches_interior = if expect_entry_u {
                    u_is_entry && v_is_exit
                } else {
                    !u_is_entry && !v_is_exit
                };
                if matches_interior {
                    if idx.is_multiple_of(2) {
                        w_even += 1;
                    } else {
                        w_odd += 1;
                    }
                }
            }
            if w_even >= w_odd { 0 } else { 1 }
        }
    } else if even_score > odd_score {
        0
    } else {
        1
    };

    let mut partner = vec![(0usize, 0.0_f64); k2];
    for idx in (start_parity..k2).step_by(2) {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let d_ccw = (angles[v] - angles[u]).rem_euclid(TAU);
        partner[u] = (v, d_ccw);
        partner[v] = (u, -d_ccw);
    }

    let mut visited = vec![false; m];
    let mut fills = Vec::new();
    for start_arc in 0..m {
        if visited[start_arc] {
            continue;
        }
        let mut ring = Vec::new();
        let mut cur_ep = 2 * start_arc;
        loop {
            let cur_arc = cur_ep / 2;
            if visited[cur_arc] {
                break;
            }
            visited[cur_arc] = true;
            if cur_ep.is_multiple_of(2) {
                ring.extend_from_slice(&front_arcs[cur_arc]);
            } else {
                ring.extend(front_arcs[cur_arc].iter().rev().copied());
            }
            let exit_ep = cur_ep ^ 1;
            let (next_ep, sweep) = partner[exit_ep];
            let a0 = angles[exit_ep];
            let n_steps = ((sweep.abs().to_degrees() / 3.0).ceil() as usize).clamp(1, 64);
            for step in 1..n_steps {
                let a = a0 + sweep * (step as f64) / (n_steps as f64);
                ring.push([a.cos(), a.sin()]);
            }
            cur_ep = next_ep;
        }
        if ring.len() >= 3 {
            fills.push(ring);
        }
    }

    ClippedOrthoPoly {
        fills,
        arcs: stroke_arcs,
    }
}

fn orthographic_clip_polyline(
    pts: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> Vec<Vec<[f64; 2]>> {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return Vec::new();
    };
    let mut segs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();

    for pair in pts.windows(2) {
        let (lon0, lat0) = pair[0];
        let (lon1, lat1) = pair[1];
        if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            continue;
        }
        let pa = lonlat_to_sphere3d(lon0, lat0, 1.0);
        let pb = lonlat_to_sphere3d(lon1, lat1, 1.0);
        let da = OrthoBasis::dot3(pa, basis.view_dir);
        let db = OrthoBasis::dot3(pb, basis.view_dir);

        if da >= 0.0 && db >= 0.0 {
            if cur.is_empty() {
                cur.push(basis.project(pa));
            }
            cur.push(basis.project(pb));
        } else if da >= 0.0 && db < 0.0 {
            if cur.is_empty() {
                cur.push(basis.project(pa));
            }
            cur.push(basis.horizon_intersection(pa, da, pb, db));
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        } else if da < 0.0 && db >= 0.0 {
            cur.clear();
            cur.push(basis.horizon_intersection(pa, da, pb, db));
            cur.push(basis.project(pb));
        } else if cur.len() >= 2 {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

#[inline]
fn geo_local_tangent(
    lon: f64,
    lat: f64,
    sx: f64,
    sy: f64,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> ([f64; 2], [f64; 2]) {
    let eps = 0.05;
    let dl = if lon + eps > 180.0 { -eps } else { eps };
    let da = if lat + eps > 89.5 { -eps } else { eps };
    let ex_dir = project_lonlat_shifted(lon + dl, lat, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|[px, py]| {
            let sign = dl.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            [dx / l, dy / l]
        })
        .unwrap_or([1.0, 0.0]);
    let ny_dir = project_lonlat_shifted(lon, lat + da, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|[px, py]| {
            let sign = da.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            [dx / l, dy / l]
        })
        .unwrap_or([0.0, -1.0]);
    (ex_dir, ny_dir)
}

fn project_geo_polyline_with_speeds(
    pts: &[[f64; 2]],
    speeds: &[f64],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<([f64; 2], f64)>> {
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        let Some(basis) = OrthoBasis::new(ortho_lon, ortho_lat) else {
            return Vec::new();
        };
        let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
        let mut cur: Vec<([f64; 2], f64)> = Vec::new();
        for idx in 0..pts.len().saturating_sub(1) {
            let [lon0, lat0] = pts[idx];
            let [lon1, lat1] = pts[idx + 1];
            let s0 = speeds.get(idx).copied().unwrap_or(0.0);
            let s1 = speeds.get(idx + 1).copied().unwrap_or(s0);
            if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                continue;
            }
            let pa = lonlat_to_sphere3d(lon0, lat0, 1.0);
            let pb = lonlat_to_sphere3d(lon1, lat1, 1.0);
            let da = OrthoBasis::dot3(pa, basis.view_dir);
            let db = OrthoBasis::dot3(pb, basis.view_dir);
            if da >= 0.0 && db >= 0.0 {
                if cur.is_empty() {
                    cur.push((basis.project(pa), s0));
                }
                cur.push((basis.project(pb), s1));
            } else if da >= 0.0 && db < 0.0 {
                if cur.is_empty() {
                    cur.push((basis.project(pa), s0));
                }
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((
                    basis.horizon_intersection(pa, da, pb, db),
                    s0 + t * (s1 - s0),
                ));
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            } else if da < 0.0 && db >= 0.0 {
                cur.clear();
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((
                    basis.horizon_intersection(pa, da, pb, db),
                    s0 + t * (s1 - s0),
                ));
                cur.push((basis.project(pb), s1));
            } else if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            segs.push(cur);
        }
        return segs;
    }

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-6);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-6);
    let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
    let mut cur: Vec<([f64; 2], f64)> = Vec::new();
    for (idx, &[lon, lat]) in pts.iter().enumerate() {
        let sp = speeds.get(idx).copied().unwrap_or(0.0);
        if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon) {
            if let Some(&(prev, _)) = cur.last()
                && ((p[0] - prev[0]).abs() > jump_x || (p[1] - prev[1]).abs() > jump_y)
            {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            cur.push((p, sp));
        } else if cur.len() >= 2 {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

fn draw_geo_stream_arrow(
    surface: &mut Surface<'_>,
    mapped: &[[f64; 2]],
    head_len: f64,
    head_hw: f64,
    col: Color,
    alpha: f32,
) {
    if mapped.len() < 2 {
        return;
    }
    let mid = mapped.len() / 2;
    let [ax, ay] = mapped[mid];
    let prev = mapped[mid.saturating_sub(1)];
    let next = mapped[(mid + 1).min(mapped.len() - 1)];
    let dx = next[0] - prev[0];
    let dy = next[1] - prev[1];
    let len = dx.hypot(dy);
    if len <= 1e-3 || !len.is_finite() {
        return;
    }
    let fa = (col.a * alpha).clamp(0.0, 1.0);
    if fa <= 0.0 {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let perp_x = -uy;
    let perp_y = ux;
    let tip = [ax + 0.5 * head_len * ux, ay + 0.5 * head_len * uy];
    let base_x = ax - 0.5 * head_len * ux;
    let base_y = ay - 0.5 * head_len * uy;
    let b1 = [base_x + perp_x * head_hw, base_y + perp_y * head_hw];
    let b2 = [base_x - perp_x * head_hw, base_y - perp_y * head_hw];
    fill_stroke_polygon(surface, &[tip, b1, b2], Some(col.with_alpha(fa)), None);
}

#[allow(clippy::too_many_arguments)]
fn render_geo_series(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let (px_min, px_max, py_min, py_max) = projection_bounds(projection);
    let jump_thresh = 0.45 * (px_max - px_min).abs().max(1e-6);
    let jump_thresh_y = 0.45 * (py_max - py_min).abs().max(1e-6);
    let is_wrap_jump = |a: [f64; 2], b: [f64; 2]| -> bool {
        (b[0] - a[0]).abs() > jump_thresh || (b[1] - a[1]).abs() > jump_thresh_y
    };

    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let c = color.with_alpha(color.a * *alpha);
            let pairs: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();
            if *linestyle != LineStyle::None && *linewidth > 0.0 {
                let dash = linestyle.dash_array(*linewidth);
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                };
                for seg in segs {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, c, *linewidth, &dash, false);
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r = 0.5 * *markersize;
                for &(lon, lat) in &pairs {
                    if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon)
                        && let Some(mp) = mapper.map_point(p[0], p[1])
                    {
                        draw_marker(surface, mp[0], mp[1], r, *marker, c, None);
                    }
                }
            }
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
            let n = x.len().min(y.len());
            let cmap = c_values.as_ref().map(|_| {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                resolve_colormap(spec, name, &theme.cmap_sequential)
            });
            let (cmin, cmax) = if let Some(cv) = c_values {
                let (dmin, dmax) = finite_minmax(cv);
                (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
            } else {
                (0.0, 1.0)
            };
            let default_area = theme.marker_size * theme.marker_size;
            let edge = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * *alpha), *edgewidth));

            if *marker != MarkerShape::None {
                let is_stroke_only = matches!(
                    marker,
                    MarkerShape::Plus
                        | MarkerShape::Cross
                        | MarkerShape::TriDown
                        | MarkerShape::TriUp
                        | MarkerShape::TriLeft
                        | MarkerShape::TriRight
                );
                let mut batcher =
                    ColorPathBatcher::with_capacity(if c_values.is_some() { 256 } else { 1 });
                for i in 0..n {
                    let Some(proj_pt) = project_lonlat_shifted(x[i], y[i], projection, center_lon)
                    else {
                        continue;
                    };
                    let Some([cx, cy]) = mapper.map_point(proj_pt[0], proj_pt[1]) else {
                        continue;
                    };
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
                    let r = 0.5 * area.sqrt();
                    let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            continue;
                        }
                        let base = cm.sample(color_norm.normalize(val, cmin, cmax));
                        base.with_alpha(base.a * *alpha)
                    } else {
                        color.with_alpha(color.a * *alpha)
                    };
                    let bucket_col = if is_stroke_only {
                        edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill)
                    } else {
                        fill
                    };
                    push_marker_to_builder(
                        batcher.bucket_mut(bucket_col),
                        cx as f32,
                        cy as f32,
                        r as f32,
                        *marker,
                    );
                }
                if is_stroke_only {
                    let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
                    batcher.flush_stroke(surface, sw);
                } else {
                    batcher.flush_fill_stroke(surface, edge, None);
                }
            }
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
            ..
        } => {
            if *nrows == 0
                || *ncols == 0
                || x_edges.len() != *ncols + 1
                || y_edges.len() != *nrows + 1
                || z.len() != *nrows * *ncols
            {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);

            // Precompute projected corners once instead of 4x per cell
            let nc1 = *ncols + 1;
            let nr1 = *nrows + 1;
            let mut corners: Vec<Option<([f64; 2], [f64; 2])>> = Vec::with_capacity(nr1 * nc1);
            for &lat in y_edges {
                for &lon in x_edges {
                    let entry = project_lonlat_shifted(lon, lat, projection, center_lon)
                        .and_then(|p| mapper.map_point(p[0], p[1]).map(|m| (p, m)));
                    corners.push(entry);
                }
            }

            let mut batcher = ColorPathBatcher::with_capacity(256);
            for r in 0..*nrows {
                let row0 = r * nc1;
                let row1 = (r + 1) * nc1;
                for c in 0..*ncols {
                    let val = z[r * *ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let (Some((p0, m0)), Some((p1, m1)), Some((p2, m2)), Some((p3, m3))) = (
                        corners[row0 + c],
                        corners[row0 + c + 1],
                        corners[row1 + c + 1],
                        corners[row1 + c],
                    ) else {
                        continue;
                    };
                    if is_wrap_jump(p0, p1)
                        || is_wrap_jump(p1, p2)
                        || is_wrap_jump(p2, p3)
                        || is_wrap_jump(p3, p0)
                    {
                        continue;
                    }
                    let col = cmap.sample(color_norm.normalize(val, lo, hi));
                    let fill = col.with_alpha(col.a * a_mul);
                    if fill.a <= 0.0 {
                        continue;
                    }
                    push_polygon_to_builder(batcher.bucket_mut(fill), &[m0, m1, m2, m3]);
                }
            }
            let seam_sw = (a_mul >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(surface, None, seam_sw);
        }

        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let resolved_levels: Vec<f64> = if levels.is_empty() {
                let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    nice
                } else {
                    let nb = 8usize;
                    if *filled {
                        (0..=nb)
                            .map(|i| lo + (i as f64 / nb as f64) * (hi - lo))
                            .collect()
                    } else {
                        (0..nb)
                            .map(|i| lo + (i as f64 + 0.5) / nb as f64 * (hi - lo))
                            .collect()
                    }
                }
            } else {
                levels.iter().copied().filter(|v| v.is_finite()).collect()
            };
            if resolved_levels.is_empty() {
                return Ok(());
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return Ok(());
            }

            if *filled {
                let mut sorted_levels = resolved_levels.clone();
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }
                let mut projected_grid: Vec<Option<([f64; 2], [f64; 2], f64)>> =
                    Vec::with_capacity(*nrows * *ncols);
                for r in 0..*nrows {
                    for c in 0..*ncols {
                        let idx = r * *ncols + c;
                        let v = z[idx];
                        if !v.is_finite() {
                            projected_grid.push(None);
                            continue;
                        }
                        let (lon, lat) = if is_1d {
                            (x[c], y[r])
                        } else {
                            (x[idx], y[idx])
                        };
                        let entry = project_lonlat_shifted(lon, lat, projection, center_lon)
                            .and_then(|proj_p| {
                                mapper
                                    .map_point(proj_p[0], proj_p[1])
                                    .map(|canvas_p| (proj_p, canvas_p, v))
                            });
                        projected_grid.push(entry);
                    }
                }
                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = sorted_levels[0];
                let last = *sorted_levels.last().unwrap();
                let lo_sentinel = dmin.min(first) - 1e6;
                let hi_sentinel = dmax.max(last) + 1e6;
                let n_inner = sorted_levels.len() - 1;
                let mut bands: Vec<(f64, f64, Color)> =
                    Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
                if extend_min {
                    bands.push((lo_sentinel, first, cmap.sample(0.0)));
                }
                for band in 0..n_inner {
                    let b_lo = sorted_levels[band];
                    let b_hi = sorted_levels[band + 1];
                    let mid = 0.5 * (b_lo + b_hi);
                    bands.push((b_lo, b_hi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                if extend_max {
                    bands.push((last, hi_sentinel, cmap.sample(1.0)));
                }

                let last_band_idx = bands.len() - 1;
                for (band_idx, &(b_lo, b_hi, col)) in bands.iter().enumerate() {
                    let fill_col = col.with_alpha(col.a * *alpha);
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    for r in 0..(*nrows - 1) {
                        let row0 = r * *ncols;
                        let row1 = (r + 1) * *ncols;
                        for c in 0..(*ncols - 1) {
                            let (
                                Some((pr0, m0, v0)),
                                Some((pr1, m1, v1)),
                                Some((pr2, m2, v2)),
                                Some((pr3, m3, v3)),
                            ) = (
                                projected_grid[row0 + c],
                                projected_grid[row0 + c + 1],
                                projected_grid[row1 + c + 1],
                                projected_grid[row1 + c],
                            )
                            else {
                                continue;
                            };
                            if is_wrap_jump(pr0, pr1)
                                || is_wrap_jump(pr1, pr2)
                                || is_wrap_jump(pr2, pr3)
                                || is_wrap_jump(pr3, pr0)
                            {
                                continue;
                            }
                            for tri in [
                                [(m0, v0), (m1, v1), (m2, v2)],
                                [(m0, v0), (m2, v2), (m3, v3)],
                            ] {
                                let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                                let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                                if extend_min && band_idx == 0 {
                                    if tmin >= first {
                                        continue;
                                    }
                                } else if extend_max && band_idx == last_band_idx {
                                    if tmax <= last {
                                        continue;
                                    }
                                } else if tmax < b_lo || tmin > b_hi {
                                    continue;
                                }
                                let clipped = clip_tri_scalar_band(&tri, b_lo, b_hi);
                                if clipped.len() >= 3 {
                                    push_polygon_to_builder(&mut pb, &clipped);
                                }
                            }
                        }
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let contours = compute_contours(x, y, z, *nrows, *ncols, &resolved_levels);
                let lw = linewidth.max(0.4);
                let custom_ls = linestyles.as_deref().filter(|v| !v.is_empty());
                for (level_idx, cl) in contours.into_iter().enumerate() {
                    let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
                    if level_ls == Some(LineStyle::None) {
                        continue;
                    }
                    let dash = level_ls.map(|ls| ls.dash_array(lw)).unwrap_or_default();
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha(col.a * *alpha);
                    for poly in cl.polylines {
                        let pairs: Vec<(f64, f64)> =
                            poly.into_iter().map(|p| (p[0], p[1])).collect();
                        let segs = if let GeoProjection::Orthographic {
                            center_lon: ortho_lon,
                            center_lat: ortho_lat,
                        } = projection
                        {
                            orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                        } else {
                            project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                        };
                        for seg in segs {
                            let mapped: Vec<[f64; 2]> = seg
                                .iter()
                                .filter_map(|p| mapper.map_point(p[0], p[1]))
                                .collect();
                            stroke_polyline(surface, &mapped, stroke_col, lw, &dash, false);
                        }
                    }
                }
            }
        }

        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let c = color.with_alpha(color.a * *alpha);
            let lw = linewidth.max(0.5);
            let data_scale = scale.filter(|s| s.is_finite() && *s > 0.0).unwrap_or(1.0);
            let hl = (head_length * lw).clamp(2.5, 14.0);
            let hw = (head_width * lw).clamp(1.8, 10.0);

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let (Some(p0), Some(p1)) = (
                    project_lonlat_shifted(x[i], y[i], projection, center_lon),
                    project_lonlat_shifted(
                        x[i] + u[i] * data_scale,
                        y[i] + v[i] * data_scale,
                        projection,
                        center_lon,
                    ),
                ) else {
                    continue;
                };
                if (p1[0] - p0[0]).abs() > jump_thresh {
                    continue;
                }
                let (Some(m0), Some(m1)) = (
                    mapper.map_point(p0[0], p0[1]),
                    mapper.map_point(p1[0], p1[1]),
                ) else {
                    continue;
                };
                if let Some(base) = draw_arrowhead(surface, m0, m1, c, hl, hw, 0.65) {
                    stroke_line(
                        surface,
                        m0[0],
                        m0[1],
                        base[0],
                        base[1],
                        c,
                        lw,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }

        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let mut proj_x = Vec::with_capacity(n);
            let mut proj_y = Vec::with_capacity(n);
            for i in 0..n {
                if let Some([px, py]) = project_lonlat_shifted(x[i], y[i], projection, center_lon) {
                    proj_x.push(px);
                    proj_y.push(py);
                }
            }
            let cells = compute_hexbin(&proj_x, &proj_y, *gridsize);
            if cells.is_empty() {
                return Ok(());
            }
            let mut dmin = f64::INFINITY;
            let mut dmax = f64::NEG_INFINITY;
            for cell in &cells {
                let c = cell.count as f64;
                dmin = dmin.min(c);
                dmax = dmax.max(c);
            }
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(dmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(dmax);
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            for cell in &cells {
                let t = norm.normalize(cell.count as f64, lo, hi);
                let col = cmap.sample(t);
                let fill = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0));
                if fill.a <= 0.0 {
                    continue;
                }
                let mut pts = [[0.0_f64; 2]; 6];
                let mut valid = true;
                for (k, &[vx, vy]) in cell.vertices.iter().enumerate() {
                    if let Some(mp) = mapper.map_point(vx, vy) {
                        pts[k] = mp;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    fill_stroke_polygon(surface, &pts, Some(fill), Some((fill, 0.35)));
                }
            }
        }

        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            ..
        } => {
            let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
            if streamlines.is_empty() {
                return Ok(());
            }
            let cmap = colormap
                .as_deref()
                .map(|name| resolve_colormap(spec, name, &theme.cmap_sequential));
            let (smin, smax) = if cmap.is_some() {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for st in &streamlines {
                    for &sp in &st.speeds {
                        if sp.is_finite() {
                            lo = lo.min(sp);
                            hi = hi.max(sp);
                        }
                    }
                }
                if !lo.is_finite() || !hi.is_finite() {
                    (0.0, 1.0)
                } else {
                    (lo, hi)
                }
            } else {
                (0.0, 1.0)
            };
            let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));
            let lw = linewidth.max(0.5);
            let a_mul = alpha.clamp(0.0, 1.0);
            let head_len = arrow_size.max(3.5);
            let head_hw = 0.42 * head_len;

            for st in &streamlines {
                if st.points.len() < 2 {
                    continue;
                }
                if let Some(ref cm) = cmap {
                    let proj_segs = project_geo_polyline_with_speeds(
                        &st.points, &st.speeds, projection, center_lon,
                    );
                    for seg in proj_segs {
                        let mut mapped: Vec<([f64; 2], f64)> = Vec::with_capacity(seg.len());
                        for (p, sp) in seg {
                            if let Some(mp) = mapper.map_point(p[0], p[1]) {
                                mapped.push((mp, sp));
                            }
                        }
                        if mapped.len() < 2 {
                            continue;
                        }
                        for w in mapped.windows(2) {
                            let sp = 0.5 * (w[0].1 + w[1].1);
                            let col = cm.sample(color_norm.normalize(sp, smin, smax));
                            let sc = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0));
                            stroke_line(
                                surface,
                                w[0].0[0],
                                w[0].0[1],
                                w[1].0[0],
                                w[1].0[1],
                                sc,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                        }
                        if *arrow_size > 0.0 {
                            let mid = mapped.len() / 2;
                            let acol = cm.sample(color_norm.normalize(mapped[mid].1, smin, smax));
                            let pts_xy: Vec<[f64; 2]> = mapped.iter().map(|&(mp, _)| mp).collect();
                            draw_geo_stream_arrow(surface, &pts_xy, head_len, head_hw, acol, a_mul);
                        }
                    }
                } else {
                    let pairs: Vec<(f64, f64)> = st.points.iter().map(|p| (p[0], p[1])).collect();
                    let segs = if let GeoProjection::Orthographic {
                        center_lon: ortho_lon,
                        center_lat: ortho_lat,
                    } = projection
                    {
                        orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                    } else {
                        project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                    };
                    let line_c = base_col.with_alpha((base_col.a * a_mul).clamp(0.0, 1.0));
                    for seg in segs {
                        let mapped: Vec<[f64; 2]> = seg
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        if mapped.len() < 2 {
                            continue;
                        }
                        stroke_polyline(surface, &mapped, line_c, lw, &[], false);
                        if *arrow_size > 0.0 {
                            draw_geo_stream_arrow(
                                surface, &mapped, head_len, head_hw, base_col, a_mul,
                            );
                        }
                    }
                }
            }
        }

        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            if n < 2 {
                return Ok(());
            }
            let a_mul = alpha.clamp(0.0, 1.0);
            let fill = color.with_alpha((color.a * a_mul).clamp(0.0, 1.0));
            let stroke = edgecolor
                .filter(|ec| (ec.a * a_mul) > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha((ec.a * a_mul).clamp(0.0, 1.0)), *edgewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, a_mul, theme);

            let mut run_top: Vec<[f64; 2]> = Vec::new();
            let mut run_bot: Vec<[f64; 2]> = Vec::new();
            let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

            let flush_run = |surface: &mut Surface<'_>,
                             top: &mut Vec<[f64; 2]>,
                             bot: &mut Vec<[f64; 2]>|
             -> Result<(), PdfError> {
                if top.len() >= 2 {
                    let mut poly = std::mem::take(top);
                    poly.extend(bot.drain(..).rev());
                    if fill.a > 0.0 {
                        fill_stroke_polygon(surface, &poly, Some(fill), None);
                    }
                    if !eff_hatch.is_none()
                        && let Some(bounds) = polygon_bounds(&poly)
                    {
                        let poly_path = build_polygon_path(&poly);
                        draw_hatch_in_path(
                            surface,
                            poly_path.as_ref(),
                            bounds,
                            mapper.plot_box,
                            eff_hatch,
                            hcol,
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_polygon(surface, &poly, None, stroke);
                    }
                } else {
                    top.clear();
                    bot.clear();
                }
                Ok(())
            };

            for i in 0..n {
                let Some(p1) = project_lonlat_shifted(x[i], y1[i], projection, center_lon) else {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                };
                let Some(p2) = project_lonlat_shifted(x[i], y2[i], projection, center_lon) else {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                };
                if is_wrap_jump(p1, p2) {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                }
                let (Some(s1), Some(s2)) = (
                    mapper.map_point(p1[0], p1[1]),
                    mapper.map_point(p2[0], p2[1]),
                ) else {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                };
                if let Some((prev1, prev2)) = prev_proj
                    && (is_wrap_jump(prev1, p1) || is_wrap_jump(prev2, p2))
                {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                }
                run_top.push(s1);
                run_bot.push(s2);
                prev_proj = Some((p1, p2));
            }
            flush_run(surface, &mut run_top, &mut run_bot)?;
        }

        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
            if eff_alpha <= 0.0 {
                return Ok(());
            }
            let c = color.with_alpha(eff_alpha);
            let lw = linewidth.max(0.5);
            let len_pt = length_pt.max(6.0);

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let Some(pr0) = project_lonlat_shifted(x[i], y[i], projection, center_lon) else {
                    continue;
                };
                let Some([px, py]) = mapper.map_point(pr0[0], pr0[1]) else {
                    continue;
                };

                let speed = u[i].hypot(v[i]);
                if !speed.is_finite() {
                    continue;
                }
                let units = (speed / 5.0).round().clamp(0.0, 200.0) as usize;

                if units == 0 {
                    let r = (len_pt * 0.16).clamp(1.8, 3.5);
                    fill_stroke_ellipse(surface, px, py, r, r, None, Some((c, lw)));
                    continue;
                }

                let (ex_dir, ny_dir) =
                    geo_local_tangent(x[i], y[i], px, py, projection, center_lon, mapper);
                let wx = u[i] * ex_dir[0] + v[i] * ny_dir[0];
                let wy = u[i] * ex_dir[1] + v[i] * ny_dir[1];
                let wlen = wx.hypot(wy);
                if wlen < 1e-12 || !wlen.is_finite() {
                    continue;
                }
                let dx = wx / wlen;
                let dy = wy / wlen;
                // Shaft extends from station into the wind (-dx, -dy); barbs sit on the left of wind.
                let sx = -dx;
                let sy = -dy;
                let bx_dir = dy;
                let by_dir = -dx;

                let tip_x = px + sx * len_pt;
                let tip_y = py + sy * len_pt;
                stroke_line(surface, px, py, tip_x, tip_y, c, lw, &[], LineCap::Round);

                let n50 = units / 10;
                let rem = units % 10;
                let n10 = rem / 2;
                let n5 = rem % 2;

                let barb_len = len_pt * 0.40;
                let slant = len_pt * 0.14;
                let total_weight = n50 as f64 * 1.6 + (n10 + n5) as f64;
                let unit_step = if total_weight > 0.0 {
                    (len_pt * 0.14).min((len_pt * 0.76) / total_weight)
                } else {
                    len_pt * 0.14
                };

                let mut cursor = len_pt;
                for _ in 0..n50 {
                    let pos2 = (cursor - 1.3 * unit_step).max(0.0);
                    let b1 = [px + sx * cursor, py + sy * cursor];
                    let b2 = [px + sx * pos2, py + sy * pos2];
                    let apex = [
                        b1[0] + sx * slant + bx_dir * barb_len,
                        b1[1] + sy * slant + by_dir * barb_len,
                    ];
                    fill_stroke_polygon(surface, &[b1, b2, apex], Some(c), None);
                    cursor = (pos2 - 0.3 * unit_step).max(0.0);
                }

                for _ in 0..n10 {
                    let bx = px + sx * cursor;
                    let by = py + sy * cursor;
                    let fx = bx + sx * slant + bx_dir * barb_len;
                    let fy = by + sy * slant + by_dir * barb_len;
                    stroke_line(surface, bx, by, fx, fy, c, lw, &[], LineCap::Round);
                    cursor = (cursor - unit_step).max(0.0);
                }

                if n5 == 1 {
                    let pos = if n50 == 0 && n10 == 0 {
                        0.82 * len_pt
                    } else {
                        cursor
                    };
                    let bx = px + sx * pos;
                    let by = py + sy * pos;
                    let fx = bx + sx * (0.5 * slant) + bx_dir * (0.5 * barb_len);
                    let fy = by + sy * (0.5 * slant) + by_dir * (0.5 * barb_len);
                    stroke_line(surface, bx, by, fx, fy, c, lw, &[], LineCap::Round);
                }
            }
        }

        SeriesSpec::TriColor {
            x,
            y,
            z,
            triangles,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(&z[..n]);
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(dmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            let stroke = edgecolor
                .filter(|ec| (ec.a * a_mul) > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha((ec.a * a_mul).clamp(0.0, 1.0)), *edgewidth));
            let mut batcher = ColorPathBatcher::with_capacity(256);
            for &[i0, i1, i2] in tris.iter() {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= n || u1 >= n || u2 >= n {
                    continue;
                }
                let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
                if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    continue;
                }
                let (Some(pr0), Some(pr1), Some(pr2)) = (
                    project_lonlat_shifted(x[u0], y[u0], projection, center_lon),
                    project_lonlat_shifted(x[u1], y[u1], projection, center_lon),
                    project_lonlat_shifted(x[u2], y[u2], projection, center_lon),
                ) else {
                    continue;
                };
                let min_px = pr0[0].min(pr1[0]).min(pr2[0]);
                let max_px = pr0[0].max(pr1[0]).max(pr2[0]);
                let min_py = pr0[1].min(pr1[1]).min(pr2[1]);
                let max_py = pr0[1].max(pr1[1]).max(pr2[1]);
                if max_px - min_px > jump_thresh || max_py - min_py > jump_thresh_y {
                    continue;
                }
                let (Some(p0), Some(p1), Some(p2)) = (
                    mapper.map_point(pr0[0], pr0[1]),
                    mapper.map_point(pr1[0], pr1[1]),
                    mapper.map_point(pr2[0], pr2[1]),
                ) else {
                    continue;
                };
                let col = cmap.sample(color_norm.normalize((z0 + z1 + z2) / 3.0, lo, hi));
                let fill = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0));
                if stroke.is_some() {
                    fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill), stroke);
                } else if fill.a > 0.0 {
                    push_polygon_to_builder(batcher.bucket_mut(fill), &[p0, p1, p2]);
                }
            }
            if stroke.is_none() {
                let seam_sw = (a_mul >= 0.99).then_some(0.2);
                batcher.flush_fill_stroke(surface, None, seam_sw);
            }
        }

        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (zmin, zmax) = finite_minmax(&z[..n]);
            let mut resolved_levels: Vec<f64> =
                levels.iter().copied().filter(|v| v.is_finite()).collect();
            resolved_levels.sort_by(|a, b| a.total_cmp(b));
            resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            if resolved_levels.is_empty() || (*filled && resolved_levels.len() < 2) {
                let n_auto = 8usize;
                let span = if (zmax - zmin).abs() < 1e-15 {
                    1.0
                } else {
                    zmax - zmin
                };
                resolved_levels = (0..=n_auto)
                    .map(|i| zmin + span * (i as f64 / n_auto as f64))
                    .collect();
            }
            if resolved_levels.is_empty() {
                return Ok(());
            }
            let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
            let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

            if *filled {
                let n_inner = resolved_levels.len().saturating_sub(1);
                if n_inner == 0 {
                    return Ok(());
                }
                let first = resolved_levels[0];
                let last = resolved_levels[n_inner];
                let lo_sentinel = zmin.min(first) - 1e6;
                let hi_sentinel = zmax.max(last) + 1e6;
                let mut bands: Vec<(f64, f64, Color)> = Vec::with_capacity(n_inner + 2);
                bands.push((lo_sentinel, first, cmap.sample(0.0)));
                for b in 0..n_inner {
                    let blo = resolved_levels[b];
                    let bhi = resolved_levels[b + 1];
                    let mid = 0.5 * (blo + bhi);
                    bands.push((blo, bhi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                bands.push((last, hi_sentinel, cmap.sample(1.0)));

                let mut band_builders: Vec<PathBuilder> =
                    (0..bands.len()).map(|_| PathBuilder::new()).collect();
                let last_band_idx = bands.len() - 1;

                for &[i0, i1, i2] in tris.iter() {
                    let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                    if u0 >= n || u1 >= n || u2 >= n {
                        continue;
                    }
                    let (v0, v1, v2) = (z[u0], z[u1], z[u2]);
                    let (p0, p1, p2) = ([x[u0], y[u0]], [x[u1], y[u1]], [x[u2], y[u2]]);
                    if !v0.is_finite()
                        || !v1.is_finite()
                        || !v2.is_finite()
                        || !p0[0].is_finite()
                        || !p0[1].is_finite()
                        || !p1[0].is_finite()
                        || !p1[1].is_finite()
                        || !p2[0].is_finite()
                        || !p2[1].is_finite()
                    {
                        continue;
                    }
                    let (Some(q0), Some(q1), Some(q2)) = (
                        project_lonlat_shifted(p0[0], p0[1], projection, center_lon),
                        project_lonlat_shifted(p1[0], p1[1], projection, center_lon),
                        project_lonlat_shifted(p2[0], p2[1], projection, center_lon),
                    ) else {
                        continue;
                    };
                    let t_min_px = q0[0].min(q1[0]).min(q2[0]);
                    let t_max_px = q0[0].max(q1[0]).max(q2[0]);
                    let t_min_py = q0[1].min(q1[1]).min(q2[1]);
                    let t_max_py = q0[1].max(q1[1]).max(q2[1]);
                    if t_max_px - t_min_px > jump_thresh || t_max_py - t_min_py > jump_thresh_y {
                        continue;
                    }

                    let tri = [(p0, v0), (p1, v1), (p2, v2)];
                    let tmin = v0.min(v1).min(v2);
                    let tmax = v0.max(v1).max(v2);
                    for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                        if b == 0 {
                            if tmin >= first {
                                continue;
                            }
                        } else if b == last_band_idx {
                            if tmax <= last {
                                continue;
                            }
                        } else if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let poly = clip_tri_scalar_band(&tri, blo, bhi);
                        if poly.len() < 3 {
                            continue;
                        }
                        let mut proj_pts = Vec::with_capacity(poly.len());
                        let mut min_px = f64::INFINITY;
                        let mut max_px = f64::NEG_INFINITY;
                        let mut min_py = f64::INFINITY;
                        let mut max_py = f64::NEG_INFINITY;
                        let mut all_ok = true;
                        for &[plon, plat] in &poly {
                            if let Some([px, py]) =
                                project_lonlat_shifted(plon, plat, projection, center_lon)
                            {
                                min_px = min_px.min(px);
                                max_px = max_px.max(px);
                                min_py = min_py.min(py);
                                max_py = max_py.max(py);
                                proj_pts.push([px, py]);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if !all_ok
                            || max_px - min_px > jump_thresh
                            || max_py - min_py > jump_thresh_y
                        {
                            continue;
                        }
                        let mut mapped = Vec::with_capacity(proj_pts.len());
                        for &[px, py] in &proj_pts {
                            if let Some(mp) = mapper.map_point(px, py) {
                                mapped.push(mp);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && mapped.len() >= 3 {
                            push_polygon_to_builder(&mut band_builders[b], &mapped);
                        }
                    }
                }

                for ((_, _, col), pb) in bands.into_iter().zip(band_builders) {
                    let fill_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
                for &[i0, i1, i2] in tris.iter() {
                    let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                    if u0 >= n || u1 >= n || u2 >= n {
                        continue;
                    }
                    if !z[u0].is_finite() || !z[u1].is_finite() || !z[u2].is_finite() {
                        continue;
                    }
                    if let (Some(q0), Some(q1), Some(q2)) = (
                        project_lonlat_shifted(x[u0], y[u0], projection, center_lon),
                        project_lonlat_shifted(x[u1], y[u1], projection, center_lon),
                        project_lonlat_shifted(x[u2], y[u2], projection, center_lon),
                    ) {
                        let min_px = q0[0].min(q1[0]).min(q2[0]);
                        let max_px = q0[0].max(q1[0]).max(q2[0]);
                        let min_py = q0[1].min(q1[1]).min(q2[1]);
                        let max_py = q0[1].max(q1[1]).max(q2[1]);
                        if max_px - min_px > jump_thresh || max_py - min_py > jump_thresh_y {
                            continue;
                        }
                    }
                    valid_tris.push([i0, i1, i2]);
                }

                let contours =
                    compute_tricontours(&x[..n], &y[..n], &z[..n], &valid_tris, &resolved_levels);
                let lw = linewidth.max(0.5);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contours {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if stroke_col.a <= 0.0 {
                        continue;
                    }
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in cl.polylines {
                        let pairs: Vec<(f64, f64)> = poly.iter().map(|p| (p[0], p[1])).collect();
                        let segs = if let GeoProjection::Orthographic {
                            center_lon: ortho_lon,
                            center_lat: ortho_lat,
                        } = projection
                        {
                            orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                        } else {
                            project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                        };
                        for seg in segs {
                            let mapped: Vec<[f64; 2]> = seg
                                .iter()
                                .filter_map(|p| mapper.map_point(p[0], p[1]))
                                .collect();
                            stroke_polyline(surface, &mapped, stroke_col, lw, dash, false);
                        }
                    }
                }
            }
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
            alpha,
            ..
        } => {
            if *nrows == 0 || *ncols == 0 || data.len() != *nrows * *ncols {
                return Ok(());
            }
            let [xmin, xmax, ymin, ymax] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
            if matches!(projection, GeoProjection::PlateCarree)
                && center_lon.abs() < 1e-9
                && xmin >= -180.0
                && xmax <= 180.0
                && xmax > xmin
            {
                render_series_2d(
                    surface,
                    spec,
                    series,
                    mapper,
                    color_norm,
                    HatchPattern::None,
                    theme,
                    fonts,
                )?;
            } else {
                let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
                let (dmin, dmax) = finite_minmax(data);
                let lo = vmin.unwrap_or(dmin);
                let hi = vmax.unwrap_or(dmax);
                let a_mul = alpha.clamp(0.0, 1.0);
                let dlon = (xmax - xmin) / *ncols as f64;
                let dlat = (ymax - ymin) / *nrows as f64;

                for r in 0..*nrows {
                    let (lat0, lat1) = if *origin_lower {
                        (ymin + r as f64 * dlat, ymin + (r + 1) as f64 * dlat)
                    } else {
                        (ymax - (r + 1) as f64 * dlat, ymax - r as f64 * dlat)
                    };
                    for c in 0..*ncols {
                        let val = data[r * *ncols + c];
                        if !val.is_finite() {
                            continue;
                        }
                        let lon0 = xmin + c as f64 * dlon;
                        let lon1 = xmin + (c + 1) as f64 * dlon;
                        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                            project_lonlat_shifted(lon0, lat0, projection, center_lon),
                            project_lonlat_shifted(lon1, lat0, projection, center_lon),
                            project_lonlat_shifted(lon1, lat1, projection, center_lon),
                            project_lonlat_shifted(lon0, lat1, projection, center_lon),
                        ) else {
                            continue;
                        };
                        if is_wrap_jump(p0, p1)
                            || is_wrap_jump(p1, p2)
                            || is_wrap_jump(p2, p3)
                            || is_wrap_jump(p3, p0)
                        {
                            continue;
                        }
                        let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
                            mapper.map_point(p0[0], p0[1]),
                            mapper.map_point(p1[0], p1[1]),
                            mapper.map_point(p2[0], p2[1]),
                            mapper.map_point(p3[0], p3[1]),
                        ) else {
                            continue;
                        };
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        let fill = col.with_alpha(col.a * a_mul);
                        let seam_stroke = (a_mul >= 0.99).then_some((fill, 0.2));
                        fill_stroke_polygon(surface, &[m0, m1, m2, m3], Some(fill), seam_stroke);
                    }
                }
            }
        }

        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster_pdf(
                surface,
                spec,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                *interpolation,
                *alpha,
                mapper,
                color_norm,
                theme,
            )?;
        }

        _ => {}
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_raster_pdf(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    values: &[f64],
    src_rgba: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    theme: &Theme,
) -> Result<(), PdfError> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
        mapper.map_x(x_bounds.0),
        mapper.map_x(x_bounds.1),
        mapper.map_y(y_bounds.0),
        mapper.map_y(y_bounds.1),
    ) else {
        return Ok(());
    };
    let dest_x = x0.min(x1);
    let dest_y = y0.min(y1);
    let dest_w = (x1 - x0).abs();
    let dest_h = (y1 - y0).abs();
    let Some(dest_size) = Size::from_wh(dest_w as f32, dest_h as f32) else {
        return Ok(());
    };

    let x_flipped = x1 < x0;
    let y_flipped = y0 < y1;
    let a_mul = alpha.clamp(0.0, 1.0);
    if a_mul <= 0.0 {
        return Ok(());
    }

    let mut rgba = vec![0_u8; nrows * ncols * 4];
    if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        for py in 0..nrows {
            let src_r = if y_flipped { nrows - 1 - py } else { py };
            for px in 0..ncols {
                let src_c = if x_flipped { ncols - 1 - px } else { px };
                let in_idx = (src_r * ncols + src_c) * 4;
                let out_idx = (py * ncols + px) * 4;
                rgba[out_idx] = buf[in_idx];
                rgba[out_idx + 1] = buf[in_idx + 1];
                rgba[out_idx + 2] = buf[in_idx + 2];
                rgba[out_idx + 3] = ((buf[in_idx + 3] as f32) * a_mul).round() as u8;
            }
        }
    } else {
        if values.len() != nrows * ncols {
            return Ok(());
        }
        let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
        let (dmin, dmax) = finite_minmax(values);
        let lo = vmin.unwrap_or(dmin);
        let hi = vmax.unwrap_or(dmax);
        for py in 0..nrows {
            let src_r = if y_flipped { nrows - 1 - py } else { py };
            for px in 0..ncols {
                let src_c = if x_flipped { ncols - 1 - px } else { px };
                let val = values[src_r * ncols + src_c];
                let out_idx = (py * ncols + px) * 4;
                if !val.is_finite() {
                    rgba[out_idx..out_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let c = cmap.sample(color_norm.normalize(val, lo, hi));
                    let [r8, g8, b8, a8] = c.with_alpha(c.a * a_mul).to_rgba8();
                    rgba[out_idx] = r8;
                    rgba[out_idx + 1] = g8;
                    rgba[out_idx + 2] = b8;
                    rgba[out_idx + 3] = a8;
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, ncols as u32, nrows as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
    }

    let krilla_img = Image::from_png(
        png_bytes.into(),
        matches!(interpolation, Interpolation::Bilinear),
    )
    .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

    surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
    surface.draw_image(krilla_img, dest_size);
    surface.pop();
    Ok(())
}

fn render_geo_patch(
    surface: &mut Surface<'_>,
    patch: &PatchSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let map_lonlat = |lon: f64, lat: f64| -> Option<[f64; 2]> {
        project_lonlat_shifted(lon, lat, projection, center_lon)
            .and_then(|p| mapper.map_point(p[0], p[1]))
    };

    match patch {
        PatchSpec::HLine {
            y,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let pts: Vec<(f64, f64)> = (-180..=180)
                .step_by(4)
                .map(|lon| (lon as f64, *y))
                .collect();
            let dash = linestyle.dash_array(*linewidth);
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = seg
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(
                    surface,
                    &mapped,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    false,
                );
            }
        }
        PatchSpec::VLine {
            x,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let pts: Vec<(f64, f64)> = (-85..=85).step_by(3).map(|lat| (*x, lat as f64)).collect();
            let dash = linestyle.dash_array(*linewidth);
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = seg
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(
                    surface,
                    &mapped,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    false,
                );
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
            if points.len() < 3 {
                return;
            }
            let fill_col = facecolor.with_alpha(facecolor.a * *alpha);
            let fill = (fill_col.a > 0.0).then_some(fill_col);
            let stroke = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
            let lonlat: Vec<(f64, f64)> = points.iter().map(|p| (p[0], p[1])).collect();
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } => {
                    let clipped = orthographic_clip_polygon(&lonlat, ortho_lon, ortho_lat);
                    for ring in &clipped.fills {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        if mapped.len() >= 3 {
                            fill_stroke_polygon(surface, &mapped, fill, stroke);
                        }
                    }
                }
                _ if has_non_meridian_seam(projection) => {
                    for ring in project_seam_safe_polygon_rings(&lonlat, projection, center_lon) {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        if mapped.len() >= 3 {
                            fill_stroke_polygon(surface, &mapped, fill, stroke);
                        }
                    }
                }
                _ if !projection.is_polar()
                    && projection.effective_center_lon(center_lon).abs() > 1e-6 =>
                {
                    let eff_clon = projection.effective_center_lon(center_lon);
                    let shifted: Vec<(f64, f64)> = lonlat
                        .iter()
                        .map(|&(lon, lat)| (lon - eff_clon, lat))
                        .collect();
                    for k in -1..=1 {
                        let band_lo = (k as f64) * 360.0 - 180.0;
                        let band_hi = (k as f64) * 360.0 + 180.0;
                        let clip_ge = |poly: &[(f64, f64)], lo: f64| -> Vec<(f64, f64)> {
                            let mut out = Vec::with_capacity(poly.len() + 2);
                            for i in 0..poly.len() {
                                let a = poly[i];
                                let b = poly[(i + 1) % poly.len()];
                                let a_in = a.0 >= lo;
                                let b_in = b.0 >= lo;
                                if a_in != b_in {
                                    let d = b.0 - a.0;
                                    let t = if d.abs() < 1e-12 {
                                        0.5
                                    } else {
                                        ((lo - a.0) / d).clamp(0.0, 1.0)
                                    };
                                    out.push((lo, a.1 + t * (b.1 - a.1)));
                                }
                                if b_in {
                                    out.push(b);
                                }
                            }
                            out
                        };
                        let clip_le = |poly: &[(f64, f64)], hi: f64| -> Vec<(f64, f64)> {
                            let mut out = Vec::with_capacity(poly.len() + 2);
                            for i in 0..poly.len() {
                                let a = poly[i];
                                let b = poly[(i + 1) % poly.len()];
                                let a_in = a.0 <= hi;
                                let b_in = b.0 <= hi;
                                if a_in != b_in {
                                    let d = b.0 - a.0;
                                    let t = if d.abs() < 1e-12 {
                                        0.5
                                    } else {
                                        ((hi - a.0) / d).clamp(0.0, 1.0)
                                    };
                                    out.push((hi, a.1 + t * (b.1 - a.1)));
                                }
                                if b_in {
                                    out.push(b);
                                }
                            }
                            out
                        };
                        let clipped = clip_le(&clip_ge(&shifted, band_lo), band_hi);
                        if clipped.len() < 3 {
                            continue;
                        }
                        let mapped: Vec<[f64; 2]> = clipped
                            .iter()
                            .filter_map(|&(slon, lat)| {
                                let local =
                                    (slon - (k as f64) * 360.0).clamp(-179.999999, 179.999999);
                                map_lonlat(local + eff_clon, lat)
                            })
                            .collect();
                        if mapped.len() >= 3 {
                            fill_stroke_polygon(surface, &mapped, fill, stroke);
                        }
                    }
                }
                _ => {
                    let mapped: Vec<[f64; 2]> = points
                        .iter()
                        .filter_map(|p| map_lonlat(p[0], p[1]))
                        .collect();
                    if mapped.len() >= 3 {
                        fill_stroke_polygon(surface, &mapped, fill, stroke);
                    }
                }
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
            let n_seg = 48usize;
            let mapped: Vec<[f64; 2]> = (0..n_seg)
                .filter_map(|k| {
                    let a = TAU * k as f64 / n_seg as f64;
                    map_lonlat(
                        cx + radius * a.cos(),
                        (cy + radius * a.sin()).clamp(-89.9, 89.9),
                    )
                })
                .collect();
            let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
            let stroke = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
            fill_stroke_polygon(surface, &mapped, fill, stroke);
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
            ..
        } => {
            if let (Some(p_tail), Some(p_tip)) =
                (map_lonlat(xytext[0], xytext[1]), map_lonlat(*x, *y))
            {
                if *linewidth > 0.0 {
                    if let Some(base) = draw_arrowhead(
                        surface,
                        p_tail,
                        p_tip,
                        *color,
                        head_length.max(1.5),
                        head_width.max(1.5),
                        0.65,
                    ) {
                        stroke_line(
                            surface,
                            p_tail[0],
                            p_tail[1],
                            base[0],
                            base[1],
                            *color,
                            linewidth.max(0.5),
                            &[],
                            LineCap::Butt,
                        );
                    }
                } else {
                    draw_arrowhead(
                        surface,
                        p_tail,
                        p_tip,
                        *color,
                        head_length.max(1.5),
                        head_width.max(1.5),
                        f64::INFINITY,
                    );
                }
                if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                    draw_text_anchored(
                        surface,
                        fonts,
                        txt,
                        p_tail[0],
                        p_tail[1],
                        font_size.unwrap_or(theme.font_size),
                        FontWeight::Normal,
                        *color,
                        TextAlign::Center,
                        0.0,
                    );
                }
            }
        }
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
            let corners = [
                [*x, *y],
                [*x + *width, *y],
                [*x + *width, *y + *height],
                [*x, *y + *height],
            ];
            let mapped: Vec<[f64; 2]> = corners
                .iter()
                .filter_map(|p| map_lonlat(p[0], p[1]))
                .collect();
            let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
            let stroke = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
            fill_stroke_polygon(surface, &mapped, fill, stroke);
        }
        PatchSpec::HSpan { .. } | PatchSpec::VSpan { .. } => {}
    }
}

// ---------------------------------------------------------------------------
// Globe3D Rendering (Crisp Vector Orthographic Projection)
// ---------------------------------------------------------------------------

fn globe_disc_rect(plot_box: Rect) -> Rect {
    let size = plot_box.width.min(plot_box.height).max(0.0);
    let radius_pt = 0.44 * size; // ~88% diameter inside square plot_box
    let cx = plot_box.center_x();
    let cy = plot_box.center_y();
    Rect::new(
        cx - radius_pt,
        cy - radius_pt,
        2.0 * radius_pt,
        2.0 * radius_pt,
    )
}

fn map_globe_3d_unit(x: f64, y: f64, z: f64) -> Option<[f64; 3]> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let norm = (x * x + y * y + z * z).sqrt();
    if norm <= 1.5 {
        if norm < 1e-12 {
            None
        } else {
            Some([x / norm, y / norm, z / norm])
        }
    } else {
        Some(lonlat_to_sphere3d(x, y, 1.0))
    }
}

#[allow(clippy::too_many_arguments)]
fn render_axes_globe3d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Color,
    land_color: Color,
    show_borders: bool,
    show_rivers: bool,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    fill_rect(surface, pb, bg);

    let disc_box = globe_disc_rect(pb);
    let radius_pt = 0.5 * disc_box.width;
    if !radius_pt.is_finite() || radius_pt <= 0.0 {
        draw_axes_texts(surface, ax_layout, fonts);
        return Ok(());
    }
    let cx = disc_box.center_x();
    let cy = disc_box.center_y();
    let circle_path = build_circle_path(cx, cy, radius_pt);

    let projection = GeoProjection::Orthographic {
        center_lon: cam.azim_deg,
        center_lat: cam.elev_deg,
    };
    let mapper = DataMapper2D {
        plot_box: disc_box,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };

    // 1. Clean circular ocean disc
    if ocean_color.a > 0.0
        && let Some(ref cp) = circle_path
    {
        surface.set_fill(Some(make_fill(ocean_color)));
        surface.set_stroke(None);
        surface.draw_path(cp);
    }

    // 2. Clipped globe interior: graticules, land polygons, coastlines, borders, rivers, data overlays
    with_path_clip(surface, circle_path.as_ref(), |surface| {
        if show_graticules {
            let grat_col = theme.grid_color.with_alpha(0.22);
            for line in graticule_lines(projection, 20.0, 20.0) {
                let mapped: Vec<[f64; 2]> = line
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(surface, &mapped, grat_col, 0.45, &[], false);
            }
        }

        if show_coastlines {
            let coast_col = Color::from_rgba8(0x4A, 0x55, 0x68, 255);
            for poly in world_coastlines() {
                let clipped = orthographic_clip_polygon(poly, cam.azim_deg, cam.elev_deg);
                if land_color.a > 0.0 {
                    for ring in &clipped.fills {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        fill_stroke_polygon(surface, &mapped, Some(land_color), None);
                    }
                }
                for seg in &clipped.arcs {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, coast_col, 0.55, &[], false);
                }
            }
        }

        if show_borders {
            let border_col = Color::from_rgba8(0x64, 0x74, 0x8B, 255);
            render_geo_polylines(
                surface,
                world_borders(),
                projection,
                0.0,
                &mapper,
                border_col,
                0.45,
            );
        }

        if show_rivers {
            let river_col = Color::from_rgba8(0x4A, 0x90, 0xD9, 255);
            render_geo_polylines(
                surface,
                world_rivers(),
                projection,
                0.0,
                &mapper,
                river_col,
                0.5,
            );
        }

        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        let basis = OrthoBasis::new(cam.azim_deg, cam.elev_deg);

        for idx in order {
            match &ax.series[idx] {
                SeriesSpec::Line3D {
                    x,
                    y,
                    z,
                    color,
                    linewidth,
                    alpha,
                    ..
                } => {
                    if let Some(ref b) = basis {
                        let n = x.len().min(y.len()).min(z.len());
                        let c = color.with_alpha(color.a * *alpha);
                        let mut seg: Vec<[f64; 2]> = Vec::new();
                        for i in 0..n {
                            if let Some(u) = map_globe_3d_unit(x[i], y[i], z[i])
                                && OrthoBasis::dot3(u, b.view_dir) >= 0.0
                            {
                                let p = b.project(u);
                                if let Some(mp) = mapper.map_point(p[0], p[1]) {
                                    seg.push(mp);
                                    continue;
                                }
                            }
                            if seg.len() >= 2 {
                                stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                            }
                            seg.clear();
                        }
                        if seg.len() >= 2 {
                            stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                        }
                    }
                }
                SeriesSpec::Scatter3D {
                    x,
                    y,
                    z,
                    sizes,
                    color,
                    c_values,
                    colormap,
                    vmin,
                    vmax,
                    alpha,
                    ..
                } => {
                    if let Some(ref b) = basis {
                        let n = x.len().min(y.len()).min(z.len());
                        let cmap = c_values.as_ref().map(|_| {
                            let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                            resolve_colormap(spec, name, &theme.cmap_sequential)
                        });
                        let (cmin, cmax) = if let Some(cv) = c_values {
                            let (dmin, dmax) = finite_minmax(cv);
                            (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
                        } else {
                            (0.0, 1.0)
                        };
                        let default_area = theme.marker_size * theme.marker_size;
                        for i in 0..n {
                            let Some(u) = map_globe_3d_unit(x[i], y[i], z[i]) else {
                                continue;
                            };
                            if OrthoBasis::dot3(u, b.view_dir) < 0.0 {
                                continue;
                            }
                            let p = b.project(u);
                            let Some([sx, sy]) = mapper.map_point(p[0], p[1]) else {
                                continue;
                            };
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
                            let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                                let val = cv.get(i).copied().unwrap_or(f64::NAN);
                                if !val.is_finite() {
                                    continue;
                                }
                                let base =
                                    cm.sample(ax.config.color_norm.normalize(val, cmin, cmax));
                                base.with_alpha(base.a * *alpha)
                            } else {
                                color.with_alpha(color.a * *alpha)
                            };
                            draw_marker(
                                surface,
                                sx,
                                sy,
                                0.5 * area.sqrt(),
                                MarkerShape::Circle,
                                fill,
                                Some((theme.axes_edgecolor.with_alpha(0.3 * *alpha), 0.3)),
                            );
                        }
                    }
                }
                series => {
                    render_geo_series(
                        surface,
                        spec,
                        series,
                        projection,
                        0.0,
                        &mapper,
                        &ax.config.color_norm,
                        ax.config.hatch,
                        theme,
                        fonts,
                    )?;
                }
            }
        }

        for ann in &ax.annotations {
            let pos = if ann.in_axes_fraction {
                Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
            } else {
                project_lonlat(ann.x, ann.y, projection).and_then(|p| mapper.map_point(p[0], p[1]))
            };
            if let Some([ax_x, ax_y]) = pos {
                draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
            }
        }

        for patch in &ax.patches {
            render_geo_patch(surface, patch, projection, 0.0, &mapper, theme, fonts);
        }

        Ok(())
    })?;

    // 3. Sharp outer circular horizon border
    let globe_border_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(Color::from_rgba8(0x22, 0x25, 0x2A, 255));
    if let Some(ref cp) = circle_path
        && let Some(stroke) =
            make_stroke(globe_border_col, 0.85, &[], LineCap::Round, LineJoin::Round)
    {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(cp);
    }

    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

// ---------------------------------------------------------------------------
// 3D Axes Rendering (Camera3D + Wireframe Box + Painter's Sort)
// ---------------------------------------------------------------------------

enum Primitive3D {
    Quad {
        pts: [[f64; 2]; 4],
        fill: Color,
        stroke: Option<(Color, f64)>,
        depth: f64,
    },
    Tri {
        pts: [[f64; 2]; 3],
        fill: Color,
        stroke: Option<(Color, f64)>,
        depth: f64,
    },
    Segment {
        a: [f64; 2],
        b: [f64; 2],
        color: Color,
        width: f64,
        depth: f64,
    },
    Circle {
        c: [f64; 2],
        r: f64,
        fill: Color,
        stroke: Option<(Color, f64)>,
        depth: f64,
    },
}

impl Primitive3D {
    fn depth(&self) -> f64 {
        match self {
            Self::Quad { depth, .. }
            | Self::Tri { depth, .. }
            | Self::Segment { depth, .. }
            | Self::Circle { depth, .. } => *depth,
        }
    }
}

fn render_axes_3d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let z_bounds = ax_layout.z_bounds.unwrap_or((-1.0, 1.0));

    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    fill_rect(surface, pb, bg);

    let proj = |nx: f32, ny: f32, nz: f32| -> [f64; 3] {
        cam.project_normalized(Vec3::new(nx, ny, nz), pb.x, pb.y, pb.width, pb.height)
    };
    let map_norm = |x: f64, y: f64, z: f64| -> Option<Vec3> {
        let tx = scale_normalize(
            x,
            ax_layout.x_bounds.0,
            ax_layout.x_bounds.1,
            &ax.config.xscale,
        );
        let ty = scale_normalize(
            y,
            ax_layout.y_bounds.0,
            ax_layout.y_bounds.1,
            &ax.config.yscale,
        );
        let tz = scale_normalize(z, z_bounds.0, z_bounds.1, &ax.config.zscale);
        if !tx.is_finite() || !ty.is_finite() || !tz.is_finite() {
            return None;
        }
        let nx = if ax.config.invert_x { 1.0 - tx } else { tx } - 0.5;
        let ny = if ax.config.invert_y { 1.0 - ty } else { ty } - 0.5;
        let nz = tz - 0.5;
        Some(Vec3::new(nx as f32, ny as f32, nz as f32))
    };

    // 1. Back panes and grid on the 3 cube faces facing away from the camera
    let eye = cam.eye_position();
    let faces: [([f32; 3], Vec3, [[f32; 3]; 4]); 6] = [
        (
            [-0.5, 0.0, 0.0],
            Vec3::NEG_X,
            [
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.5, 0.0, 0.0],
            Vec3::X,
            [
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.0, -0.5, 0.0],
            Vec3::NEG_Y,
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.5, 0.0],
            Vec3::Y,
            [
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -0.5],
            Vec3::NEG_Z,
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 0.0, 0.5],
            Vec3::Z,
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
    ];

    let pane_fill = Color::rgba(0.0, 0.0, 0.0, 0.03);
    let grid_col = theme.grid_color.with_alpha(0.10);

    let mut is_back = [false; 6];
    for (fi, (center, normal, corners)) in faces.iter().enumerate() {
        let to_eye = eye - Vec3::from_array(*center);
        if normal.dot(to_eye) < 0.0 {
            is_back[fi] = true;
            let pts: [[f64; 2]; 4] = [
                {
                    let p = proj(corners[0][0], corners[0][1], corners[0][2]);
                    [p[0], p[1]]
                },
                {
                    let p = proj(corners[1][0], corners[1][1], corners[1][2]);
                    [p[0], p[1]]
                },
                {
                    let p = proj(corners[2][0], corners[2][1], corners[2][2]);
                    [p[0], p[1]]
                },
                {
                    let p = proj(corners[3][0], corners[3][1], corners[3][2]);
                    [p[0], p[1]]
                },
            ];
            fill_stroke_polygon(surface, &pts, Some(pane_fill), None);
        }
    }

    if is_back[4] || is_back[5] {
        let z_plane = if is_back[4] { -0.5 } else { 0.5 };
        for t in &ax_layout.x_ticks.major {
            if let Some(n) = map_norm(t.value, ax_layout.y_bounds.0, z_bounds.0) {
                let a = proj(n.x, -0.5, z_plane);
                let b = proj(n.x, 0.5, z_plane);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
        for t in &ax_layout.y_ticks.major {
            if let Some(n) = map_norm(ax_layout.x_bounds.0, t.value, z_bounds.0) {
                let a = proj(-0.5, n.y, z_plane);
                let b = proj(0.5, n.y, z_plane);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
    }
    if is_back[0] || is_back[1] {
        let x_plane = if is_back[0] { -0.5 } else { 0.5 };
        for t in &ax_layout.y_ticks.major {
            if let Some(n) = map_norm(ax_layout.x_bounds.0, t.value, z_bounds.0) {
                let a = proj(x_plane, n.y, -0.5);
                let b = proj(x_plane, n.y, 0.5);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
        if let Some(ref zt) = ax_layout.z_ticks {
            for t in &zt.major {
                if let Some(n) = map_norm(ax_layout.x_bounds.0, ax_layout.y_bounds.0, t.value) {
                    let a = proj(x_plane, -0.5, n.z);
                    let b = proj(x_plane, 0.5, n.z);
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        grid_col,
                        0.5,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }
    if is_back[2] || is_back[3] {
        let y_plane = if is_back[2] { -0.5 } else { 0.5 };
        for t in &ax_layout.x_ticks.major {
            if let Some(n) = map_norm(t.value, ax_layout.y_bounds.0, z_bounds.0) {
                let a = proj(n.x, y_plane, -0.5);
                let b = proj(n.x, y_plane, 0.5);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
        if let Some(ref zt) = ax_layout.z_ticks {
            for t in &zt.major {
                if let Some(n) = map_norm(ax_layout.x_bounds.0, ax_layout.y_bounds.0, t.value) {
                    let a = proj(-0.5, y_plane, n.z);
                    let b = proj(0.5, y_plane, n.z);
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        grid_col,
                        0.5,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }

    // 2. Wireframe bounding cube edges
    let cube_verts = [
        [-0.5_f32, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let proj_verts: Vec<[f64; 3]> = cube_verts.iter().map(|v| proj(v[0], v[1], v[2])).collect();
    let cube_edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in cube_edges {
        stroke_line(
            surface,
            proj_verts[i][0],
            proj_verts[i][1],
            proj_verts[j][0],
            proj_verts[j][1],
            theme.axes_edgecolor.with_alpha(0.65),
            theme.axes_linewidth,
            &[],
            LineCap::Round,
        );
    }

    // 3. Collect 3D primitives and painter's sort back-to-front
    let mut prims: Vec<Primitive3D> = Vec::new();
    let light_dir = Vec3::new(0.4, 0.3, 0.85).normalize();

    for series in &ax.series {
        match series {
            SeriesSpec::Surface3D {
                x,
                y,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                wireframe,
                alpha,
                ..
            } => {
                if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                    continue;
                }
                let is_1d = x.len() == *ncols && y.len() == *nrows;
                let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
                if !is_1d && !is_2d {
                    continue;
                }
                let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
                let (dmin, dmax) = finite_minmax(z);
                let lo = vmin.unwrap_or(dmin);
                let hi = vmax.unwrap_or(dmax);
                let a_mul = alpha.clamp(0.0, 1.0);

                let get_pt = |r: usize, c: usize| -> Option<(Vec3, [f64; 3], f64)> {
                    let zv = z[r * *ncols + c];
                    let (xv, yv) = if is_1d {
                        (x[c], y[r])
                    } else {
                        let idx = r * *ncols + c;
                        (x[idx], y[idx])
                    };
                    let n = map_norm(xv, yv, zv)?;
                    let p = proj(n.x, n.y, n.z);
                    Some((n, p, zv))
                };

                for r in 0..(*nrows - 1) {
                    for c in 0..(*ncols - 1) {
                        let (
                            Some((n0, p0, z0)),
                            Some((n1, p1, z1)),
                            Some((n2, p2, z2)),
                            Some((n3, p3, z3)),
                        ) = (
                            get_pt(r, c),
                            get_pt(r, c + 1),
                            get_pt(r + 1, c + 1),
                            get_pt(r + 1, c),
                        )
                        else {
                            continue;
                        };
                        let z_avg = 0.25 * (z0 + z1 + z2 + z3);
                        let base = cmap.sample(ax.config.color_norm.normalize(z_avg, lo, hi));
                        let normal = (n2 - n0).cross(n3 - n1).normalize_or_zero();
                        let shade = (0.84 + 0.16 * normal.dot(light_dir).abs()).clamp(0.0, 1.0);
                        let shaded = Color::rgba(
                            base.r * shade,
                            base.g * shade,
                            base.b * shade,
                            base.a * a_mul,
                        );
                        let depth = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]);
                        let stroke = if *wireframe {
                            Some((theme.axes_edgecolor.with_alpha(0.45 * a_mul), 0.4))
                        } else {
                            Some((shaded, 0.2))
                        };
                        prims.push(Primitive3D::Quad {
                            pts: [
                                [p0[0], p0[1]],
                                [p1[0], p1[1]],
                                [p2[0], p2[1]],
                                [p3[0], p3[1]],
                            ],
                            fill: shaded,
                            stroke,
                            depth,
                        });
                    }
                }
            }

            SeriesSpec::Scatter3D {
                x,
                y,
                z,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(z.len());
                let cmap = c_values.as_ref().map(|_| {
                    let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                    resolve_colormap(spec, name, &theme.cmap_sequential)
                });
                let (cmin, cmax) = if let Some(cv) = c_values {
                    let (dmin, dmax) = finite_minmax(cv);
                    (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
                } else {
                    (0.0, 1.0)
                };
                let default_area = theme.marker_size * theme.marker_size;

                for i in 0..n {
                    let Some(norm_p) = map_norm(x[i], y[i], z[i]) else {
                        continue;
                    };
                    let p = proj(norm_p.x, norm_p.y, norm_p.z);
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
                    let r = 0.5 * area.sqrt();
                    let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            continue;
                        }
                        let base = cm.sample(ax.config.color_norm.normalize(val, cmin, cmax));
                        base.with_alpha(base.a * alpha)
                    } else {
                        color.with_alpha(color.a * alpha)
                    };
                    prims.push(Primitive3D::Circle {
                        c: [p[0], p[1]],
                        r,
                        fill,
                        stroke: Some((theme.axes_edgecolor.with_alpha(0.3 * alpha), 0.3)),
                        depth: p[2],
                    });
                }
            }

            SeriesSpec::Line3D {
                x,
                y,
                z,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(z.len());
                let c = color.with_alpha(color.a * alpha);
                let mut prev: Option<[f64; 3]> = None;
                for i in 0..n {
                    if let Some(norm_p) = map_norm(x[i], y[i], z[i]) {
                        let cur = proj(norm_p.x, norm_p.y, norm_p.z);
                        if let Some(p0) = prev {
                            prims.push(Primitive3D::Segment {
                                a: [p0[0], p0[1]],
                                b: [cur[0], cur[1]],
                                color: c,
                                width: *linewidth,
                                depth: 0.5 * (p0[2] + cur[2]),
                            });
                        }
                        prev = Some(cur);
                    } else {
                        prev = None;
                    }
                }
            }

            SeriesSpec::Mesh3D {
                vertices,
                indices,
                vertex_colors,
                face_color,
                alpha,
                ..
            } => {
                let a_mul = alpha.clamp(0.0, 1.0);
                for tri in indices {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    let (Some(v0), Some(v1), Some(v2)) =
                        (vertices.get(i0), vertices.get(i1), vertices.get(i2))
                    else {
                        continue;
                    };
                    let (Some(n0), Some(n1), Some(n2)) = (
                        map_norm(v0[0], v0[1], v0[2]),
                        map_norm(v1[0], v1[1], v1[2]),
                        map_norm(v2[0], v2[1], v2[2]),
                    ) else {
                        continue;
                    };
                    let p0 = proj(n0.x, n0.y, n0.z);
                    let p1 = proj(n1.x, n1.y, n1.z);
                    let p2 = proj(n2.x, n2.y, n2.z);
                    let base = if let Some(vc) = vertex_colors {
                        let c0 = vc[i0];
                        let c1 = vc[i1];
                        let c2 = vc[i2];
                        Color::rgba(
                            (c0.r + c1.r + c2.r) / 3.0,
                            (c0.g + c1.g + c2.g) / 3.0,
                            (c0.b + c1.b + c2.b) / 3.0,
                            (c0.a + c1.a + c2.a) / 3.0,
                        )
                    } else {
                        *face_color
                    };
                    let normal = (n1 - n0).cross(n2 - n0).normalize_or_zero();
                    let shade = (0.82 + 0.18 * normal.dot(light_dir).abs()).clamp(0.0, 1.0);
                    let shaded = Color::rgba(
                        base.r * shade,
                        base.g * shade,
                        base.b * shade,
                        base.a * a_mul,
                    );
                    prims.push(Primitive3D::Tri {
                        pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                        fill: shaded,
                        stroke: Some((shaded, 0.2)),
                        depth: (p0[2] + p1[2] + p2[2]) / 3.0,
                    });
                }
            }

            _ => {}
        }
    }

    prims.sort_by(|a, b| b.depth().total_cmp(&a.depth()));

    with_rect_clip(surface, pb, |surface| {
        for prim in prims {
            match prim {
                Primitive3D::Quad {
                    pts, fill, stroke, ..
                } => {
                    fill_stroke_polygon(surface, &pts, Some(fill), stroke);
                }
                Primitive3D::Tri {
                    pts, fill, stroke, ..
                } => {
                    fill_stroke_polygon(surface, &pts, Some(fill), stroke);
                }
                Primitive3D::Segment {
                    a, b, color, width, ..
                } => {
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        color,
                        width,
                        &[],
                        LineCap::Round,
                    );
                }
                Primitive3D::Circle {
                    c, r, fill, stroke, ..
                } => {
                    draw_marker(surface, c[0], c[1], r, MarkerShape::Circle, fill, stroke);
                }
            }
        }
        Ok(())
    })?;

    render_3d_axis_labels(surface, ax, ax_layout, cam, theme, fonts);

    if let Some(ref t) = ax_layout.title {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    for t in &ax_layout.extra_titles {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    if let Some(ref abc) = ax_layout.abc_label {
        let pb = ax_layout.plot_box;
        let inside_plot =
            abc.x >= pb.x && abc.x <= pb.right() && abc.y >= pb.y && abc.y <= pb.bottom();
        draw_styled_positioned_text(
            surface,
            fonts,
            abc,
            ax_layout.abc_border || inside_plot,
            ax_layout.abc_bbox,
        );
    }

    Ok(())
}

fn render_3d_axis_labels(
    surface: &mut Surface<'_>,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = ax_layout.plot_box;
    let z_bounds = ax_layout.z_bounds.unwrap_or((-1.0, 1.0));
    let center = cam.project_normalized(Vec3::ZERO, pb.x, pb.y, pb.width, pb.height);
    let proj = |v: Vec3| cam.project_normalized(v, pb.x, pb.y, pb.width, pb.height);

    let x_y = {
        let p_neg = proj(Vec3::new(0.0, -0.5, -0.5));
        let p_pos = proj(Vec3::new(0.0, 0.5, -0.5));
        if p_neg[1] >= p_pos[1] {
            -0.5_f32
        } else {
            0.5_f32
        }
    };
    let x_dir = {
        let m = proj(Vec3::new(0.0, x_y, -0.5));
        let dx = m[0] - center[0];
        let dy = m[1] - center[1];
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        [dx / len, dy / len]
    };
    for t in &ax_layout.x_ticks.major {
        let tx = scale_normalize(
            t.value,
            ax_layout.x_bounds.0,
            ax_layout.x_bounds.1,
            &ax.config.xscale,
        );
        if !tx.is_finite() {
            continue;
        }
        let nx = (if ax.config.invert_x { 1.0 - tx } else { tx } - 0.5) as f32;
        let p = proj(Vec3::new(nx, x_y, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            &t.label,
            p[0] + x_dir[0] * 8.0,
            p[1] + x_dir[1] * 8.0,
            theme.tick_label_size * 0.9,
            FontWeight::Normal,
            theme.tick_color,
            TextAlign::Center,
            0.0,
        );
    }
    if let Some(ref lbl) = ax.config.xlabel {
        let m = proj(Vec3::new(0.0, x_y, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            lbl,
            m[0] + x_dir[0] * 20.0,
            m[1] + x_dir[1] * 20.0,
            theme.label_size * 0.95,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            0.0,
        );
    }

    let y_x = {
        let p_neg = proj(Vec3::new(-0.5, 0.0, -0.5));
        let p_pos = proj(Vec3::new(0.5, 0.0, -0.5));
        if p_neg[1] >= p_pos[1] {
            -0.5_f32
        } else {
            0.5_f32
        }
    };
    let y_dir = {
        let m = proj(Vec3::new(y_x, 0.0, -0.5));
        let dx = m[0] - center[0];
        let dy = m[1] - center[1];
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        [dx / len, dy / len]
    };
    for t in &ax_layout.y_ticks.major {
        let ty = scale_normalize(
            t.value,
            ax_layout.y_bounds.0,
            ax_layout.y_bounds.1,
            &ax.config.yscale,
        );
        if !ty.is_finite() {
            continue;
        }
        let ny = (if ax.config.invert_y { 1.0 - ty } else { ty } - 0.5) as f32;
        let p = proj(Vec3::new(y_x, ny, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            &t.label,
            p[0] + y_dir[0] * 8.0,
            p[1] + y_dir[1] * 8.0,
            theme.tick_label_size * 0.9,
            FontWeight::Normal,
            theme.tick_color,
            TextAlign::Center,
            0.0,
        );
    }
    if let Some(ref lbl) = ax.config.ylabel {
        let m = proj(Vec3::new(y_x, 0.0, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            lbl,
            m[0] + y_dir[0] * 20.0,
            m[1] + y_dir[1] * 20.0,
            theme.label_size * 0.95,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            0.0,
        );
    }

    let z_corners = [[-0.5_f32, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let z_corner = *z_corners
        .iter()
        .max_by(|a, b| {
            let pa = proj(Vec3::new(a[0], a[1], 0.0))[0];
            let pb_x = proj(Vec3::new(b[0], b[1], 0.0))[0];
            pa.total_cmp(&pb_x)
        })
        .unwrap();
    if let Some(ref zt) = ax_layout.z_ticks {
        for t in &zt.major {
            let tz = scale_normalize(t.value, z_bounds.0, z_bounds.1, &ax.config.zscale);
            if !tz.is_finite() {
                continue;
            }
            let nz = (tz - 0.5) as f32;
            let p = proj(Vec3::new(z_corner[0], z_corner[1], nz));
            draw_text_anchored(
                surface,
                fonts,
                &t.label,
                p[0] + 6.0,
                p[1],
                theme.tick_label_size * 0.9,
                FontWeight::Normal,
                theme.tick_color,
                TextAlign::Left,
                0.0,
            );
        }
    }
    if let Some(ref lbl) = ax.config.zlabel {
        let m = proj(Vec3::new(z_corner[0], z_corner[1], 0.0));
        draw_text_anchored(
            surface,
            fonts,
            lbl,
            m[0] + 24.0,
            m[1],
            theme.label_size * 0.95,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            -90.0,
        );
    }
}

// ---------------------------------------------------------------------------
// Colorbars & Legends
// ---------------------------------------------------------------------------

fn render_colorbar(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    cb: &ColorbarLayout,
    theme: &Theme,
    fonts: &FontPack,
) {
    if let Some(fr) = cb.frame_rect {
        let mut bg = theme.axes_facecolor;
        bg.a = cb.frame_alpha;
        fill_stroke_rect(
            surface,
            fr,
            Some(bg),
            Some((theme.axes_edgecolor, theme.axes_linewidth)),
        );
    }
    let full = cb.bar_rect;
    if full.width <= 0.0 || full.height <= 0.0 {
        return;
    }
    let has_min = matches!(cb.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let has_max = matches!(cb.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let thickness = if cb.horizontal {
        full.height
    } else {
        full.width
    };
    let full_len = if cb.horizontal {
        full.width
    } else {
        full.height
    };
    let cap_len = if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0)
    {
        custom_cap.min(0.35 * full_len)
    } else {
        (0.65 * thickness).min(0.18 * full_len)
    };
    let min_in = if has_min { cap_len } else { 0.0 };
    let max_in = if has_max { cap_len } else { 0.0 };
    let rect = if cb.horizontal {
        Rect::new(
            full.x + min_in,
            full.y,
            (full.width - min_in - max_in).max(1.0),
            full.height,
        )
    } else {
        Rect::new(
            full.x,
            full.y + max_in,
            full.width,
            (full.height - min_in - max_in).max(1.0),
        )
    };
    let cmap = resolve_colormap(spec, &cb.colormap, &theme.cmap_sequential);
    let tick_scale = match &cb.norm {
        ColorNorm::Log if cb.vmin > 0.0 && cb.vmax > 0.0 => ScaleKind::Log { base: 10.0 },
        ColorNorm::SymLog {
            linthresh,
            linscale,
            base,
        } => ScaleKind::Symlog {
            linthresh: *linthresh,
            linscale: *linscale,
            base: *base,
        },
        _ => ScaleKind::Linear,
    };
    const SLICES: usize = 128;

    let fwd_min = scale_forward(cb.vmin, &tick_scale);
    let fwd_max = scale_forward(cb.vmax, &tick_scale);
    let pos_of_value = |v: f64| -> Option<f64> {
        let f = scale_normalize(v, cb.vmin, cb.vmax, &tick_scale);
        f.is_finite().then_some(f)
    };

    let sample_at_pos = |pos_frac: f64| -> Color {
        let val = if !matches!(tick_scale, ScaleKind::Linear)
            && fwd_min.is_finite()
            && fwd_max.is_finite()
            && (fwd_max - fwd_min).abs() >= 1e-30
        {
            scale_inverse(fwd_min + pos_frac * (fwd_max - fwd_min), &tick_scale)
        } else {
            cb.vmin + pos_frac * (cb.vmax - cb.vmin)
        };
        let t = cb.norm.normalize(val, cb.vmin, cb.vmax);
        let t = if cb.reverse { 1.0 - t } else { t };
        cmap.sample(t)
    };

    let _ = with_rect_clip(surface, rect, |surface| {
        let discrete_spec = match &cb.norm {
            ColorNorm::Boundary(edges) => Some((edges.as_slice(), None)),
            ColorNorm::Discrete { boundaries, inner } => {
                Some((boundaries.as_slice(), Some(inner.as_ref())))
            }
            _ => None,
        };
        if let Some((edges, inner_opt)) = discrete_spec
            && edges.len() >= 2
        {
            let mut clean: Vec<f64> = edges.iter().copied().filter(|v| v.is_finite()).collect();
            if !clean.windows(2).all(|w| w[0] <= w[1]) {
                clean.sort_by(|a, b| a.total_cmp(b));
            }
            let span = cb.vmax - cb.vmin;
            let valid_span = span.is_finite() && span.abs() >= 1e-30;
            if clean.len() >= 2 {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                for b in 0..n_bins {
                    let col = if let Some(inner) = inner_opt {
                        let center = 0.5 * (clean[b] + clean[b + 1]);
                        let raw_t = if (hi - lo).abs() < 1e-30 {
                            inner.normalize(center, cb.vmin, cb.vmax)
                        } else {
                            inner.normalize(center, lo, hi)
                        };
                        let t = if cb.reverse { 1.0 - raw_t } else { raw_t };
                        cmap.sample(t)
                    } else {
                        cmap.sample_discrete_bin(b, n_bins, cb.reverse)
                    };
                    let (f0, f1) = if valid_span
                        && let (Some(a), Some(c)) =
                            (pos_of_value(clean[b]), pos_of_value(clean[b + 1]))
                    {
                        let a = a.clamp(0.0, 1.0);
                        let c = c.clamp(0.0, 1.0);
                        if a <= c { (a, c) } else { (c, a) }
                    } else {
                        (b as f64 / n_bins as f64, (b + 1) as f64 / n_bins as f64)
                    };
                    if (f1 - f0) <= 1e-9 {
                        continue;
                    }
                    if cb.horizontal {
                        let x0 = rect.x + f0 * rect.width;
                        fill_rect(
                            surface,
                            Rect::new(x0, rect.y, (f1 - f0) * rect.width + 0.2, rect.height),
                            col,
                        );
                    } else {
                        let y1 = rect.bottom() - f0 * rect.height;
                        let y0 = rect.bottom() - f1 * rect.height;
                        fill_rect(
                            surface,
                            Rect::new(rect.x, y0, rect.width, (y1 - y0).abs() + 0.2),
                            col,
                        );
                    }
                }
                if cb.draw_edges {
                    let edge_lw = theme.axes_linewidth.max(0.5);
                    for (idx, &edge_v) in clean.iter().enumerate() {
                        let is_outer_lo = idx == 0;
                        let is_outer_hi = idx == n_bins;
                        if (is_outer_lo && !has_min) || (is_outer_hi && !has_max) {
                            continue;
                        }
                        let f = if valid_span && let Some(p) = pos_of_value(edge_v) {
                            p.clamp(0.0, 1.0)
                        } else {
                            idx as f64 / n_bins as f64
                        };
                        if cb.horizontal {
                            let ex = rect.x + f * rect.width;
                            stroke_line(
                                surface,
                                ex,
                                rect.y,
                                ex,
                                rect.bottom(),
                                theme.axes_edgecolor,
                                edge_lw,
                                &[],
                                LineCap::Butt,
                            );
                        } else {
                            let ey = rect.bottom() - f * rect.height;
                            stroke_line(
                                surface,
                                rect.x,
                                ey,
                                rect.right(),
                                ey,
                                theme.axes_edgecolor,
                                edge_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                return Ok(());
            }
        }
        if cb.horizontal {
            let sw = rect.width / SLICES as f64;
            for i in 0..SLICES {
                let p = (i as f64 + 0.5) / SLICES as f64;
                let x = rect.x + i as f64 * sw;
                fill_rect(
                    surface,
                    Rect::new(x, rect.y, sw + 0.35, rect.height),
                    sample_at_pos(p),
                );
            }
        } else {
            let sh = rect.height / SLICES as f64;
            for i in 0..SLICES {
                // Top of vertical bar is vmax (p -> 1), bottom is vmin (p -> 0)
                let p = 1.0 - (i as f64 + 0.5) / SLICES as f64;
                let y = rect.y + i as f64 * sh;
                fill_rect(
                    surface,
                    Rect::new(rect.x, y, rect.width, sh + 0.35),
                    sample_at_pos(p),
                );
            }
        }
        Ok(())
    });

    if cb.extend_rect {
        if has_min {
            let min_rect = if cb.horizontal {
                Rect::new(full.x, rect.y, (rect.x - full.x).max(0.0), rect.height)
            } else {
                Rect::new(
                    rect.x,
                    rect.bottom(),
                    rect.width,
                    (full.bottom() - rect.bottom()).max(0.0),
                )
            };
            fill_rect(surface, min_rect, sample_at_pos(0.0));
        }
        if has_max {
            let max_rect = if cb.horizontal {
                Rect::new(
                    rect.right(),
                    rect.y,
                    (full.right() - rect.right()).max(0.0),
                    rect.height,
                )
            } else {
                Rect::new(rect.x, full.y, rect.width, (rect.y - full.y).max(0.0))
            };
            fill_rect(surface, max_rect, sample_at_pos(1.0));
        }
        if theme.colorbar_frameon {
            fill_stroke_rect(
                surface,
                full,
                None,
                Some((theme.axes_edgecolor, theme.axes_linewidth)),
            );
        }
    } else {
        if has_min {
            let min_pts: [[f64; 2]; 3] = if cb.horizontal {
                [
                    [rect.x, rect.y],
                    [rect.x, rect.bottom()],
                    [full.x, rect.center_y()],
                ]
            } else {
                [
                    [rect.x, rect.bottom()],
                    [rect.right(), rect.bottom()],
                    [rect.center_x(), full.bottom()],
                ]
            };
            fill_stroke_polygon(surface, &min_pts, Some(sample_at_pos(0.0)), None);
        }
        if has_max {
            let max_pts: [[f64; 2]; 3] = if cb.horizontal {
                [
                    [rect.right(), rect.y],
                    [rect.right(), rect.bottom()],
                    [full.right(), rect.center_y()],
                ]
            } else {
                [
                    [rect.x, rect.y],
                    [rect.right(), rect.y],
                    [rect.center_x(), full.y],
                ]
            };
            fill_stroke_polygon(surface, &max_pts, Some(sample_at_pos(1.0)), None);
        }

        if theme.colorbar_frameon {
            if cb.extend == ColorbarExtend::Neither {
                fill_stroke_rect(
                    surface,
                    rect,
                    None,
                    Some((theme.axes_edgecolor, theme.axes_linewidth)),
                );
            } else {
                let mut outline: Vec<[f64; 2]> = Vec::with_capacity(6);
                if cb.horizontal {
                    outline.push([rect.x, rect.y]);
                    outline.push([rect.right(), rect.y]);
                    if has_max {
                        outline.push([full.right(), rect.center_y()]);
                    }
                    outline.push([rect.right(), rect.bottom()]);
                    outline.push([rect.x, rect.bottom()]);
                    if has_min {
                        outline.push([full.x, rect.center_y()]);
                    }
                } else {
                    outline.push([rect.x, rect.y]);
                    if has_max {
                        outline.push([rect.center_x(), full.y]);
                    }
                    outline.push([rect.right(), rect.y]);
                    outline.push([rect.right(), rect.bottom()]);
                    if has_min {
                        outline.push([rect.center_x(), full.bottom()]);
                    }
                    outline.push([rect.x, rect.bottom()]);
                }
                stroke_polyline(
                    surface,
                    &outline,
                    theme.axes_edgecolor,
                    theme.axes_linewidth,
                    &[],
                    true,
                );
            }
        }
    }

    let span = cb.vmax - cb.vmin;
    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    };
    let cb_tick_endpoints = |pos: f64, len: f64, positive_outward: bool| -> (f64, f64) {
        let sign = if positive_outward { 1.0 } else { -1.0 };
        match tick_dir {
            TickDirection::Out => (pos, pos + sign * len),
            TickDirection::In => (pos - sign * len, pos),
            TickDirection::InOut => (pos - 0.5 * sign * len, pos + 0.5 * sign * len),
        }
    };
    let pad = theme.tick_major_pad;
    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };

    for tick in &cb.ticks.major {
        if !tick.value.is_finite() || !span.is_finite() {
            continue;
        }
        let raw_frac = if span.abs() < 1e-30 {
            if (tick.value - cb.vmin).abs() <= 1e-12 * cb.vmin.abs().max(1.0) {
                0.5
            } else {
                continue;
            }
        } else {
            let Some(f) = pos_of_value(tick.value) else {
                continue;
            };
            f
        };
        if !(-1e-6..=1.0 + 1e-6).contains(&raw_frac) {
            continue;
        }
        let frac = raw_frac.clamp(0.0, 1.0);

        match tick_side {
            Side::Right => {
                let ty = rect.bottom() - frac * rect.height;
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(rect.right(), tick_len, true);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    rect.right() + outward_len + pad,
                    ty,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Left,
                    0.0,
                );
            }
            Side::Left => {
                let ty = rect.bottom() - frac * rect.height;
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(rect.x, tick_len, false);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    rect.x - outward_len - pad,
                    ty,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Right,
                    0.0,
                );
            }
            Side::Bottom => {
                let tx = rect.x + frac * rect.width;
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(rect.bottom(), tick_len, true);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                let th = tick_fs * 1.22;
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    tx,
                    rect.bottom() + outward_len + pad + 0.5 * th,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            }
            Side::Top => {
                let tx = rect.x + frac * rect.width;
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(rect.y, tick_len, false);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                let th = tick_fs * 1.22;
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    tx,
                    rect.y - outward_len - pad - 0.5 * th,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 && span.is_finite() && span.abs() >= 1e-30 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        for &mv in &cb.ticks.minor {
            if !mv.is_finite() {
                continue;
            }
            let Some(raw_frac) = pos_of_value(mv) else {
                continue;
            };
            if !(-1e-6..=1.0 + 1e-6).contains(&raw_frac) {
                continue;
            }
            let frac = raw_frac.clamp(0.0, 1.0);
            match tick_side {
                Side::Right => {
                    let ty = rect.bottom() - frac * rect.height;
                    let (x1, x2) = cb_tick_endpoints(rect.right(), minor_len, true);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Left => {
                    let ty = rect.bottom() - frac * rect.height;
                    let (x1, x2) = cb_tick_endpoints(rect.x, minor_len, false);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Bottom => {
                    let tx = rect.x + frac * rect.width;
                    let (y1, y2) = cb_tick_endpoints(rect.bottom(), minor_len, true);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Top => {
                    let tx = rect.x + frac * rect.width;
                    let (y1, y2) = cb_tick_endpoints(rect.y, minor_len, false);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }

    if let Some(ref lbl) = cb.label {
        draw_positioned_text(surface, fonts, lbl);
    }
}

fn pdf_swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

fn render_legend_swatch_pdf(
    surface: &mut Surface<'_>,
    sr: Rect,
    entry: &plotato_core::LegendEntry,
    item_edge: Option<Color>,
    item_ms: Option<f64>,
    item_hatch: Option<HatchPattern>,
    theme: &Theme,
) {
    let col = entry.color;
    let m_fill = entry.markerfacecolor.unwrap_or(col);
    let m_ew = entry
        .markeredgewidth
        .filter(|w| w.is_finite() && *w >= 0.0)
        .unwrap_or_else(|| theme.patch_linewidth.max(0.4));
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 {
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    sr.x,
                    sr.center_y(),
                    sr.right(),
                    sr.center_y(),
                    col,
                    *linewidth,
                    &dash,
                    LineCap::Butt,
                );
            }
            if *marker != MarkerShape::None {
                let r = item_ms
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(|s| 0.5 * s)
                    .unwrap_or_else(|| (0.38 * sr.height).min(3.0));
                let edge = item_edge
                    .filter(|ec| ec.a > 0.0 && m_ew > 0.0)
                    .map(|ec| (ec, m_ew));
                draw_marker(
                    surface,
                    sr.center_x(),
                    sr.center_y(),
                    r,
                    *marker,
                    m_fill,
                    edge,
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let shape = if *marker == MarkerShape::None {
                MarkerShape::Circle
            } else {
                *marker
            };
            let r = item_ms
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| 0.5 * s)
                .unwrap_or_else(|| (0.42 * sr.height).min(3.4));
            let edge = item_edge
                .filter(|ec| ec.a > 0.0 && m_ew > 0.0)
                .map(|ec| (ec, m_ew));
            draw_marker(
                surface,
                sr.center_x(),
                sr.center_y(),
                r,
                shape,
                m_fill,
                edge,
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = item_edge.unwrap_or(theme.patch_edgecolor);
            fill_stroke_rect(surface, sr, Some(col), None);
            if let Some(h) = item_hatch
                && !h.is_none()
            {
                let _ = draw_hatch_in_rect(
                    surface,
                    sr,
                    sr,
                    h,
                    hatch_stroke_color(Some(edge_col), col.a, theme),
                );
            }
            if edge_col.a > 0.0 && theme.patch_linewidth > 0.0 {
                fill_stroke_rect(surface, sr, None, Some((edge_col, theme.patch_linewidth)));
            }
        }
        LegendSwatchKind::Tuple(sub_entries) => {
            let n = sub_entries.len();
            if n == 0 {
                return;
            }
            let first_tag = pdf_swatch_kind_tag(&sub_entries[0].kind);
            let homogeneous = n > 1
                && sub_entries
                    .iter()
                    .all(|s| pdf_swatch_kind_tag(&s.kind) == first_tag);
            for (k, sub) in sub_entries.iter().enumerate() {
                let sub_rect = if homogeneous {
                    let sub_w = sr.width / (n as f64);
                    Rect::new(sr.x + (k as f64) * sub_w, sr.y, sub_w, sr.height)
                } else {
                    sr
                };
                render_legend_swatch_pdf(
                    surface,
                    sub_rect,
                    sub,
                    sub.edgecolor,
                    sub.markersize,
                    sub.hatch,
                    theme,
                );
            }
        }
    }
}

fn render_legend(surface: &mut Surface<'_>, leg: &LegendLayout, theme: &Theme, fonts: &FontPack) {
    if leg.frameon {
        let r = leg.box_rect;
        let rx = if leg.fancybox { 3.5 } else { 0.0 };
        if leg.shadow {
            let sh = Rect::new(r.x + 2.0, r.y + 2.0, r.width, r.height);
            let shadow_col = Color::BLACK.with_alpha(0.18);
            if rx > 0.0 {
                let pts = rounded_rect_points(sh, rx);
                fill_stroke_polygon(surface, &pts, Some(shadow_col), None);
            } else {
                fill_rect(surface, sh, shadow_col);
            }
        }
        let fill = leg.facecolor.with_alpha(leg.facecolor.a * leg.framealpha);
        if rx > 0.0 {
            let pts = rounded_rect_points(r, rx);
            fill_stroke_polygon(
                surface,
                &pts,
                Some(fill),
                Some((leg.edgecolor, theme.axes_linewidth)),
            );
        } else {
            fill_stroke_rect(
                surface,
                r,
                Some(fill),
                Some((leg.edgecolor, theme.axes_linewidth)),
            );
        }
    }

    if let Some(ref title) = leg.title {
        draw_positioned_text(surface, fonts, title);
    }

    for item in &leg.items {
        let sr = item.swatch_rect;
        let item_edge = item.edgecolor.or(item.entry.edgecolor);
        let item_ms = item.markersize.or(item.entry.markersize);
        let item_hatch = item.hatch.or(item.entry.hatch);
        render_legend_swatch_pdf(
            surface,
            sr,
            &item.entry,
            item_edge,
            item_ms,
            item_hatch,
            theme,
        );

        draw_text_anchored(
            surface,
            fonts,
            &item.entry.label,
            item.label_x,
            item.label_y,
            leg.fontsize,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Left,
            0.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring_signed_area_2d(pts: &[[f64; 2]]) -> f64 {
        let n = pts.len();
        if n < 3 {
            return 0.0;
        }
        let mut s = 0.0_f64;
        for i in 0..n {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % n];
            s += p0[0] * p1[1] - p1[0] * p0[1];
        }
        0.5 * s
    }

    #[test]
    fn orthographic_clip_polygon_closes_short_limb_without_pole_bridging() {
        let views = [
            (0.0, 20.0),
            (0.0, 45.0),
            (-55.0, 28.0),
            (-20.0, 35.0),
            (60.0, 20.0),
            (100.0, 30.0),
            (-150.0, 45.0),
            (30.0, -30.0),
        ];

        for (clon, clat) in views {
            for (idx, poly) in world_coastlines().iter().enumerate() {
                let clipped = orthographic_clip_polygon(poly, clon, clat);
                for ring in &clipped.fills {
                    assert!(
                        ring.len() >= 3,
                        "view ({clon}, {clat}) poly[{idx}] ring too short"
                    );
                    let area = ring_signed_area_2d(ring);
                    // All Natural Earth polygons are CW (negative signed area in lon/lat).
                    // If a ring accidentally closed along the complementary long limb arc,
                    // its signed area would invert to positive (spanning most of the disc).
                    assert!(
                        area <= 1e-4,
                        "view ({clon}, {clat}) poly[{idx}] inverted winding area={area:.4} (bridged complementary limb!)"
                    );
                }
            }
        }
    }
}
