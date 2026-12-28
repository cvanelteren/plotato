//! `GeoSink` implementation rasterizing geographic series and patches directly via `tiny-skia`.

use plotato_core::geo_plots::marks::{
    GeoFillStyle, GeoLineStyle, GeoProfile, GeoRasterRef, GeoSink,
};
use plotato_core::{CoreError, GeoProjection};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};
use resvg::tiny_skia::{FillRule, LineCap, LineJoin, Mask, PathBuilder, Pixmap, Stroke, Transform};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::hatch::{fill_path_with_hatch, resolve_hatch, resolve_hatch_color};
use crate::cpu_direct::primitives::{
    DashSpec, DirectMapper, MarkerStyle, draw_marker_px, make_stroke, make_stroke_custom,
    solid_paint,
};
use crate::cpu_direct::series_2d::{GeoRasterDraw, render_geo_raster_rgba_direct};

use super::layers::{append_mapped_polyline, append_projected_rings_to_pb};

pub(super) struct CpuGeoSink<'a> {
    pixmap: &'a mut Pixmap,
    mapper: &'a DirectMapper<'a>,
    theme: &'a Theme,
    projection: GeoProjection,
    scale: f32,
    max_jump_px: f32,
    clip_mask: &'a Mask,
    mesh_edge: Option<(Color, f64)>,
    band_builders: Vec<(PathBuilder, bool)>,
    level_builders: Vec<(PathBuilder, bool)>,
}

impl<'a> CpuGeoSink<'a> {
    pub(super) fn new(
        pixmap: &'a mut Pixmap,
        mapper: &'a DirectMapper<'a>,
        ctx: &'a RenderCtx<'a>,
        projection: GeoProjection,
        max_jump_px: f32,
        clip_mask: &'a Mask,
    ) -> Self {
        Self {
            pixmap,
            mapper,
            theme: ctx.theme,
            projection,
            scale: ctx.scale,
            max_jump_px,
            clip_mask,
            mesh_edge: None,
            band_builders: Vec::new(),
            level_builders: Vec::new(),
        }
    }
}

impl GeoSink for CpuGeoSink<'_> {
    const PROFILE: GeoProfile = GeoProfile::CPU;

    fn map_proj(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        self.mapper
            .map_point_px(px, py)
            .map(|(x, y)| [x as f64, y as f64])
    }

    fn max_jump_px(&self) -> Option<f32> {
        Some(self.max_jump_px)
    }

    fn resolve_hatch(&self, series_hatch: HatchPattern, axes_hatch: HatchPattern) -> HatchPattern {
        resolve_hatch(series_hatch, axes_hatch)
    }

    fn stroke_geo_polylines(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>) {
        let mut pb = PathBuilder::new();
        let mut has_any = false;
        for seg in segs {
            if append_mapped_polyline(&mut pb, seg, self.mapper, self.max_jump_px) {
                has_any = true;
            }
        }
        if has_any && let Some(path) = pb.finish() {
            let paint = solid_paint(style.color, style.alpha, true);
            let has_custom_dash = style
                .dash_pattern
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            let is_dashed =
                has_custom_dash || !style.linestyle.dash_array(style.linewidth).is_empty();
            let skia_cap = match style.capstyle {
                Some(plotato_style::LineCap::Butt) => LineCap::Butt,
                Some(plotato_style::LineCap::Round) => LineCap::Round,
                Some(plotato_style::LineCap::Square) => LineCap::Square,
                None if is_dashed => LineCap::Butt,
                None => LineCap::Round,
            };
            let stroke = make_stroke_custom(
                (style.linewidth as f32) * self.scale,
                skia_cap,
                LineJoin::Round,
                DashSpec {
                    linestyle: style.linestyle,
                    linewidth_pt: style.linewidth,
                    pattern: style.dash_pattern,
                    offset: style.dash_offset,
                },
                self.scale,
            );
            self.pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(self.clip_mask),
            );
        }
    }

    fn emit_marker(
        &mut self,
        pos: [f64; 2],
        shape: MarkerShape,
        diam_pt: f64,
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        let (mec, mew) = match edge {
            Some((c, w)) => (Some(c), w),
            None => (None, 0.0),
        };
        let style = MarkerStyle {
            size_px: (diam_pt as f32) * self.scale,
            fill,
            edgecolor: mec,
            edgewidth_px: (mew as f32) * self.scale,
            alpha,
        };
        draw_marker_px(
            self.pixmap,
            shape,
            (pos[0] as f32, pos[1] as f32),
            style,
            Some(self.clip_mask),
        );
    }

    fn emit_scatter(
        &mut self,
        points: &[([f64; 2], f64, Color)],
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        _has_c_values: bool,
    ) {
        let ew_px = (edgewidth as f32) * self.scale;
        for &(pos, diam, col) in points {
            let style = MarkerStyle {
                size_px: (diam as f32) * self.scale,
                fill: col,
                edgecolor,
                edgewidth_px: ew_px,
                alpha,
            };
            draw_marker_px(
                self.pixmap,
                marker,
                (pos[0] as f32, pos[1] as f32),
                style,
                Some(self.clip_mask),
            );
        }
    }

    fn fill_between_run(
        &mut self,
        top: &[[f64; 2]],
        bot: &[[f64; 2]],
        style: &GeoFillStyle,
    ) -> Result<(), CoreError> {
        let mut pb = PathBuilder::new();
        pb.move_to(top[0][0] as f32, top[0][1] as f32);
        for &[px, py] in &top[1..] {
            pb.line_to(px as f32, py as f32);
        }
        for &[px, py] in bot.iter().rev() {
            pb.line_to(px as f32, py as f32);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            let fa = (style.color.a * style.alpha).clamp(0.0, 1.0);
            if fa > 0.0 {
                let paint = solid_paint(style.color, style.alpha, true);
                self.pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
            if !style.hatch.is_none() {
                let hc = resolve_hatch_color(style.color, fa, style.edgecolor, self.theme);
                fill_path_with_hatch(
                    self.pixmap,
                    &path,
                    style.hatch,
                    hc,
                    style.alpha,
                    self.scale,
                    Some(self.clip_mask),
                );
            }
            if let Some(ec) = style.edgecolor
                && style.edgewidth > 0.0
                && ec.a * style.alpha > 0.0
            {
                let paint = solid_paint(ec, style.alpha, true);
                let stroke = Stroke {
                    width: (style.edgewidth as f32) * self.scale,
                    ..Stroke::default()
                };
                self.pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
        }
        Ok(())
    }

    fn quadmesh_begin(
        &mut self,
        edgecolor: Option<Color>,
        linewidth: f64,
        _alpha: f32,
        _is_image: bool,
    ) {
        self.mesh_edge = edgecolor.map(|c| (c, linewidth));
    }

    fn quadmesh_quad(&mut self, pts: &[[f64; 2]; 4], color: Color, alpha: f32) {
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0][0] as f32, pts[0][1] as f32);
        pb.line_to(pts[1][0] as f32, pts[1][1] as f32);
        pb.line_to(pts[2][0] as f32, pts[2][1] as f32);
        pb.line_to(pts[3][0] as f32, pts[3][1] as f32);
        pb.close();
        if let Some(path) = pb.finish() {
            if color.a * alpha > 0.0 {
                let paint = solid_paint(color, alpha, true);
                self.pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
            if let Some((ec, eff_lw)) = self.mesh_edge
                && eff_lw > 0.0
                && ec.a * alpha > 0.0
            {
                let paint = solid_paint(ec, alpha, true);
                let stroke = Stroke {
                    width: (eff_lw as f32) * self.scale,
                    ..Stroke::default()
                };
                self.pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
        }
    }

    fn quadmesh_end(&mut self) {
        self.mesh_edge = None;
    }

    fn geo_raster(&mut self, r: GeoRasterRef<'_>) -> Result<(), CoreError> {
        if let Some(buf) = r.rgba {
            let draw = GeoRasterDraw {
                buf,
                nrows: r.nrows,
                ncols: r.ncols,
                x_bounds: r.x_bounds,
                y_bounds: r.y_bounds,
                interpolation: r.interpolation,
                alpha: r.alpha,
            };
            render_geo_raster_rgba_direct(self.pixmap, draw, self.mapper, self.clip_mask)
                .map_err(|e| CoreError::InvalidSpec(e.to_string()))?;
        }
        Ok(())
    }

    fn filled_contour_begin(&mut self, n_bands: usize) {
        self.band_builders = (0..n_bands).map(|_| (PathBuilder::new(), false)).collect();
    }

    fn filled_contour_poly(
        &mut self,
        band_idx: usize,
        pts: &[[f64; 2]],
        _color: Color,
        _alpha: f32,
    ) {
        let (ref mut pb, ref mut has_any) = self.band_builders[band_idx];
        pb.move_to(pts[0][0] as f32, pts[0][1] as f32);
        for &[px, py] in &pts[1..] {
            pb.line_to(px as f32, py as f32);
        }
        pb.close();
        *has_any = true;
    }

    fn filled_contour_end(&mut self, band_colors: &[Color], alpha: f32) {
        for ((pb, has_any), &col) in self.band_builders.drain(..).zip(band_colors) {
            if has_any
                && col.a * alpha > 0.0
                && let Some(path) = pb.finish()
            {
                let paint = solid_paint(col, alpha, true);
                self.pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
        }
    }

    fn line_contour_begin(&mut self, n_levels: usize) {
        self.level_builders = (0..n_levels).map(|_| (PathBuilder::new(), false)).collect();
    }

    fn line_contour_level(
        &mut self,
        level_idx: usize,
        segs: &[Vec<[f64; 2]>],
        _style: &GeoLineStyle<'_>,
    ) {
        if let Some((pb, has_any)) = self.level_builders.get_mut(level_idx) {
            for seg in segs {
                if append_mapped_polyline(pb, seg, self.mapper, self.max_jump_px) {
                    *has_any = true;
                }
            }
        }
    }

    fn line_contour_end(&mut self, levels: &[(Color, LineStyle)], linewidth: f64, alpha: f32) {
        let lw_px = (linewidth as f32) * self.scale;
        for ((pb, has_any), &(col, ls)) in self.level_builders.drain(..).zip(levels) {
            if !has_any || ls == LineStyle::None || col.a * alpha <= 0.0 {
                continue;
            }
            if let Some(path) = pb.finish() {
                let paint = solid_paint(col, alpha, true);
                let stroke = make_stroke(
                    lw_px,
                    LineCap::Round,
                    LineJoin::Round,
                    ls,
                    linewidth,
                    self.scale,
                );
                self.pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
        }
    }

    fn patch_polygon(
        &mut self,
        rings: &[Vec<[f64; 2]>],
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        hatch: HatchPattern,
    ) {
        let mut pb = PathBuilder::new();
        if append_projected_rings_to_pb(
            &mut pb,
            rings,
            self.projection,
            self.mapper,
            self.max_jump_px,
        ) && let Some(path) = pb.finish()
        {
            let fa = (facecolor.a * alpha).clamp(0.0, 1.0);
            if fa > 0.0 {
                let paint = solid_paint(facecolor, alpha, true);
                self.pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
            if !hatch.is_none() {
                let hc = resolve_hatch_color(facecolor, fa, edgecolor, self.theme);
                fill_path_with_hatch(
                    self.pixmap,
                    &path,
                    hatch,
                    hc,
                    alpha,
                    self.scale,
                    Some(self.clip_mask),
                );
            }
            if let Some(ec) = edgecolor
                && edgewidth > 0.0
                && ec.a * alpha > 0.0
            {
                let paint = solid_paint(ec, alpha, true);
                let stroke = Stroke {
                    width: (edgewidth as f32) * self.scale,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                self.pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
        }
    }

    fn patch_screen_circle(
        &mut self,
        center: [f64; 2],
        radius_pt: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
    ) {
        let r_px = (radius_pt as f32).max(1.0) * self.scale;
        let style = MarkerStyle {
            size_px: 2.0 * r_px,
            fill: facecolor,
            edgecolor,
            edgewidth_px: (edgewidth as f32) * self.scale,
            alpha,
        };
        draw_marker_px(
            self.pixmap,
            MarkerShape::Circle,
            (center[0] as f32, center[1] as f32),
            style,
            Some(self.clip_mask),
        );
    }
}
