//! Direct `tiny-skia` CPU rasterization of `AxesProjection::Geo` axes and series,
//! matching `plotato-export-svg/src/geo/` map layers, graticules, and overlays.

use plotato_core::geo_plots::marks::{
    GeoCtx, GeoFillStyle, GeoLineStyle, GeoProfile, GeoRasterRef, GeoSink, is_cpu_direct_geo_grid,
    is_cpu_direct_geo_series_supported, try_lower_geo_patch, try_lower_geo_series,
};
use plotato_core::{
    AxesSpec, CoreError, FigureSpec, GeoProjection, PatchSpec, ScaleKind, SeriesSpec,
};
use plotato_geo::geo_marks::{
    project_geo_coastline_strokes, project_geo_feature_lines, project_geo_polygon,
    resolve_graticule_steps,
};
use plotato_geo::{
    graticule_lines_with_explicit, has_non_meridian_seam, minor_graticule_lines_with_explicit,
    projection_extent_boundary, world_borders, world_coastlines, world_innerborders, world_lakes,
    world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, MarkerShape, Theme};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::hatch::{fill_path_with_hatch, resolve_hatch, resolve_hatch_color};
use super::primitives::{
    DirectMapper, draw_marker_px, make_stroke, make_stroke_custom, push_positioned_label,
    series_zorder, solid_paint,
};
use super::series_2d::render_geo_raster_rgba_direct;

#[derive(Debug, Clone, Copy)]
pub(super) struct GeoDirectOptions<'a> {
    pub projection: GeoProjection,
    pub show_coastlines: bool,
    pub show_graticules: bool,
    pub show_borders: bool,
    pub show_rivers: bool,
    pub ocean_color: Option<Color>,
    pub land_color: Option<Color>,
    pub center_lon: f64,
    pub lonlim: Option<(f64, f64)>,
    pub latlim: Option<(f64, f64)>,
    pub boundinglat: Option<f64>,
    pub lon_step: Option<f64>,
    pub lat_step: Option<f64>,
    pub lon_lines: Option<&'a [f64]>,
    pub lat_lines: Option<&'a [f64]>,
    pub show_lakes: bool,
    pub round_boundary: bool,
    pub show_minor_graticules: Option<bool>,
    pub coast_color: Option<Color>,
    pub border_color: Option<Color>,
    pub river_color: Option<Color>,
    pub lake_color: Option<Color>,
    pub show_innerborders: bool,
    pub innerborders_color: Option<Color>,
}

pub(super) fn is_geo_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    is_cpu_direct_geo_series_supported(spec, theme, series)
}

pub(super) fn is_geo_patch_supported(patch: &PatchSpec) -> bool {
    matches!(patch, PatchSpec::Polygon { .. } | PatchSpec::Circle { .. })
}

fn build_closed_geo_path(pts: &[[f64; 2]], mapper: &DirectMapper<'_>) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let mut count = 0usize;
    for &[x, y] in pts {
        if let Some((px, py)) = mapper.map_point_px(x, y) {
            if count == 0 {
                pb.move_to(px, py);
            } else {
                pb.line_to(px, py);
            }
            count += 1;
        }
    }
    if count >= 3 {
        pb.close();
        pb.finish()
    } else {
        None
    }
}

fn append_mapped_polyline(
    pb: &mut PathBuilder,
    pts: &[[f64; 2]],
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
) -> bool {
    let mut any = false;
    let mut prev: Option<(f32, f32)> = None;
    for &[x, y] in pts {
        if let Some((px, py)) = mapper.map_point_px(x, y) {
            if let Some((lx, ly)) = prev {
                if (px - lx).hypot(py - ly) <= max_jump_px {
                    pb.line_to(px, py);
                    any = true;
                } else {
                    pb.move_to(px, py);
                }
            } else {
                pb.move_to(px, py);
            }
            prev = Some((px, py));
        } else {
            prev = None;
        }
    }
    any
}

fn append_projected_rings_to_pb(
    pb: &mut PathBuilder,
    rings: &[Vec<[f64; 2]>],
    projection: GeoProjection,
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
) -> bool {
    let check_jump = !matches!(projection, GeoProjection::Orthographic { .. })
        && has_non_meridian_seam(projection);
    let mut added = false;
    for ring in rings {
        let mapped: Vec<(f32, f32)> = ring
            .iter()
            .filter_map(|&[x, y]| mapper.map_point_px(x, y))
            .collect();
        if mapped.len() < 3 {
            continue;
        }
        if check_jump {
            let mut has_huge_jump = false;
            for w in mapped.windows(2) {
                if (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) > max_jump_px {
                    has_huge_jump = true;
                    break;
                }
            }
            let first = mapped[0];
            let last = mapped[mapped.len() - 1];
            if has_huge_jump || (last.0 - first.0).hypot(last.1 - first.1) > max_jump_px {
                continue;
            }
        }
        pb.move_to(mapped[0].0, mapped[0].1);
        for &(px, py) in &mapped[1..] {
            pb.line_to(px, py);
        }
        pb.close();
        added = true;
    }
    added
}

fn render_geo_feature_lines_direct(
    pixmap: &mut Pixmap,
    lines: &[&[(f64, f64)]],
    geo: GeoCtx,
    mapper: &DirectMapper<'_>,
    style: (Color, f64),
    scale_jump: (f32, f32),
    clip_mask: &Mask,
) {
    let (color, lw_pt) = style;
    let (scale, max_jump_px) = scale_jump;
    if color.a <= 0.0 || lw_pt <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    let mut has_any = false;
    for seg in project_geo_feature_lines(lines, geo.projection, geo.center_lon, None) {
        if append_mapped_polyline(&mut pb, &seg, mapper, max_jump_px) {
            has_any = true;
        }
    }
    if has_any && let Some(path) = pb.finish() {
        let paint = solid_paint(color, 1.0, true);
        let stroke = Stroke {
            width: (lw_pt as f32) * scale,
            line_cap: LineCap::Round,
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

struct CpuGeoSink<'a> {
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
    fn new(
        pixmap: &'a mut Pixmap,
        mapper: &'a DirectMapper<'a>,
        theme: &'a Theme,
        projection: GeoProjection,
        scale: f32,
        max_jump_px: f32,
        clip_mask: &'a Mask,
    ) -> Self {
        Self {
            pixmap,
            mapper,
            theme,
            projection,
            scale,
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
                style.linestyle,
                style.linewidth,
                style.dash_pattern,
                style.dash_offset,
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
        draw_marker_px(
            self.pixmap,
            shape,
            pos[0] as f32,
            pos[1] as f32,
            (diam_pt as f32) * self.scale,
            fill,
            mec,
            (mew as f32) * self.scale,
            alpha,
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
            draw_marker_px(
                self.pixmap,
                marker,
                pos[0] as f32,
                pos[1] as f32,
                (diam as f32) * self.scale,
                col,
                edgecolor,
                ew_px,
                alpha,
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
            render_geo_raster_rgba_direct(
                self.pixmap,
                buf,
                r.nrows,
                r.ncols,
                r.x_bounds,
                r.y_bounds,
                r.interpolation,
                r.alpha,
                self.mapper,
                self.clip_mask,
            )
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
        draw_marker_px(
            self.pixmap,
            MarkerShape::Circle,
            center[0] as f32,
            center[1] as f32,
            2.0 * r_px,
            facecolor,
            edgecolor,
            (edgewidth as f32) * self.scale,
            alpha,
            Some(self.clip_mask),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_geo_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    opts: &GeoDirectOptions<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
) -> Result<(), WgpuError> {
    let mapper = DirectMapper::new(
        al.plot_box,
        al.x_bounds,
        al.y_bounds,
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        ax.config.invert_x,
        ax.config.invert_y,
        &ax.config.color_norm,
        sx,
        sy,
    );

    let projection = opts.projection;
    let center_lon = opts.center_lon;
    let boundary = projection_extent_boundary(
        projection,
        center_lon,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
        opts.round_boundary,
    );
    let Some(boundary_path) = build_closed_geo_path(&boundary, &mapper) else {
        return Ok(());
    };

    let max_jump_px = ((al.plot_box.width.max(al.plot_box.height) * sx.max(sy)) * 0.45) as f32;
    let geo = GeoCtx {
        projection,
        center_lon,
        lonlim: opts.lonlim,
        latlim: opts.latlim,
        boundinglat: opts.boundinglat,
        round_boundary: opts.round_boundary,
        extent_clip: false,
    };

    clip_mask.data_mut().fill(0);
    clip_mask.fill_path(
        &boundary_path,
        FillRule::Winding,
        true,
        Transform::identity(),
    );

    // 1. Ocean fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let ocean = opts.ocean_color.unwrap_or(bg);
    if ocean.a > 0.0 {
        let paint = solid_paint(ocean, 1.0, true);
        pixmap.fill_path(
            &boundary_path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    let (lon_step, lat_step) = resolve_graticule_steps(
        projection,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
        opts.lon_step,
        opts.lat_step,
    );

    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    // 2. Filled 2D gridded overlays underneath land polygons
    for &idx in &series_order {
        if is_cpu_direct_geo_grid(&ax.series[idx]) {
            let mut sink = CpuGeoSink::new(
                pixmap,
                &mapper,
                theme,
                projection,
                scale,
                max_jump_px,
                clip_mask,
            );
            try_lower_geo_series(
                spec,
                &ax.series[idx],
                geo,
                &ax.config.color_norm,
                ax.config.hatch,
                theme,
                &mut sink,
            )
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        }
    }

    // 3. Land fill
    if opts.land_color.is_some() || opts.show_coastlines {
        let land = opts.land_color.unwrap_or_else(|| {
            if bg_lum < 0.35 {
                bg.lerp(Color::WHITE, 0.35)
            } else {
                Color::BLACK
            }
        });
        if land.a > 0.0 {
            let mut pb = PathBuilder::new();
            let mut has_land = false;
            for poly in world_coastlines() {
                let projected = project_geo_polygon(poly, projection, center_lon, None, true);
                if append_projected_rings_to_pb(
                    &mut pb,
                    &projected.fills,
                    projection,
                    &mapper,
                    max_jump_px,
                ) {
                    has_land = true;
                }
            }
            if has_land && let Some(path) = pb.finish() {
                let paint = solid_paint(land, 1.0, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }

    // 4. Lakes
    if opts.show_lakes {
        let lake_col = opts.lake_color.unwrap_or(ocean);
        if lake_col.a > 0.0 {
            let mut pb = PathBuilder::new();
            let mut has_lakes = false;
            for lake in world_lakes() {
                let projected = project_geo_polygon(lake, projection, center_lon, None, true);
                if append_projected_rings_to_pb(
                    &mut pb,
                    &projected.fills,
                    projection,
                    &mapper,
                    max_jump_px,
                ) {
                    has_lakes = true;
                }
            }
            if has_lakes && let Some(path) = pb.finish() {
                let paint = solid_paint(lake_col, 1.0, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }

    // 5. Rivers, borders, innerborders, coastlines
    if opts.show_rivers {
        let river_col = opts
            .river_color
            .unwrap_or_else(|| Color::from_rgba8(0x4a, 0x90, 0xd9, 255));
        render_geo_feature_lines_direct(
            pixmap,
            world_rivers(),
            geo,
            &mapper,
            (river_col, 0.50),
            (scale, max_jump_px),
            clip_mask,
        );
    }
    if opts.show_borders {
        let border_col = opts
            .border_color
            .unwrap_or_else(|| Color::from_rgba8(0x64, 0x74, 0x8b, 255));
        render_geo_feature_lines_direct(
            pixmap,
            world_borders(),
            geo,
            &mapper,
            (border_col, 0.40),
            (scale, max_jump_px),
            clip_mask,
        );
    }
    if opts.show_innerborders {
        let inner_col = opts
            .innerborders_color
            .unwrap_or_else(|| Color::from_rgba8(0x80, 0x80, 0x80, 255));
        render_geo_feature_lines_direct(
            pixmap,
            world_innerborders(),
            geo,
            &mapper,
            (inner_col, 0.45),
            (scale, max_jump_px),
            clip_mask,
        );
    }
    if opts.show_coastlines {
        let coast_col = opts.coast_color.unwrap_or(theme.axes_edgecolor);
        let coast_alpha = if opts.coast_color.is_some() {
            coast_col.a
        } else {
            (coast_col.a * 0.78).clamp(0.0, 1.0)
        };
        if coast_alpha > 0.0 {
            let mut pb = PathBuilder::new();
            let mut has_any = false;
            for seg in project_geo_coastline_strokes(projection, center_lon, opts.show_lakes, None)
            {
                if append_mapped_polyline(&mut pb, &seg, &mapper, max_jump_px) {
                    has_any = true;
                }
            }
            if has_any && let Some(path) = pb.finish() {
                let mut cc = coast_col;
                cc.a = coast_alpha;
                let paint = solid_paint(cc, 1.0, true);
                let stroke = Stroke {
                    width: 0.55 * scale,
                    line_cap: LineCap::Round,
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

    // 6. Graticules
    if opts.show_graticules {
        if opts.show_minor_graticules.unwrap_or(true) {
            let minor_grat = minor_graticule_lines_with_explicit(
                projection,
                center_lon,
                lon_step,
                lat_step,
                opts.lon_lines,
                opts.lat_lines,
                opts.lonlim,
                opts.latlim,
                opts.boundinglat,
            );
            let mut pb = PathBuilder::new();
            let mut has_any = false;
            for seg in &minor_grat {
                if append_mapped_polyline(&mut pb, seg, &mapper, max_jump_px) {
                    has_any = true;
                }
            }
            if has_any && let Some(path) = pb.finish() {
                let mut gc = theme.grid_color;
                gc.a = 0.14;
                let paint = solid_paint(gc, 1.0, true);
                let stroke = Stroke {
                    width: 0.4 * scale,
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
        let grat = graticule_lines_with_explicit(
            projection,
            center_lon,
            lon_step,
            lat_step,
            opts.lon_lines,
            opts.lat_lines,
            opts.lonlim,
            opts.latlim,
            opts.boundinglat,
        );
        let mut pb = PathBuilder::new();
        let mut has_any = false;
        for seg in &grat {
            if append_mapped_polyline(&mut pb, seg, &mapper, max_jump_px) {
                has_any = true;
            }
        }
        if has_any && let Some(path) = pb.finish() {
            let gcol = theme.grid_color;
            let galpha = (gcol.a * 0.24).clamp(0.05, 0.45);
            let mut gc = gcol;
            gc.a = galpha;
            let paint = solid_paint(gc, 1.0, true);
            let stroke = make_stroke_custom(
                0.45 * scale,
                LineCap::Butt,
                LineJoin::Miter,
                LineStyle::Dashed,
                0.45,
                Some(&[2.0, 2.0]),
                None,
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

    // 7. Projected polygon patches
    for patch in &ax.patches {
        if matches!(patch, PatchSpec::Polygon { .. }) {
            let mut sink = CpuGeoSink::new(
                pixmap,
                &mapper,
                theme,
                projection,
                scale,
                max_jump_px,
                clip_mask,
            );
            try_lower_geo_patch(patch, geo, theme, &mut sink);
        }
    }

    // 8. Non-filled overlays on top of coastlines
    for &idx in &series_order {
        if !is_cpu_direct_geo_grid(&ax.series[idx]) {
            let mut sink = CpuGeoSink::new(
                pixmap,
                &mapper,
                theme,
                projection,
                scale,
                max_jump_px,
                clip_mask,
            );
            try_lower_geo_series(
                spec,
                &ax.series[idx],
                geo,
                &ax.config.color_norm,
                ax.config.hatch,
                theme,
                &mut sink,
            )
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        }
    }

    // 9. Non-polygon patches
    for patch in &ax.patches {
        if !matches!(patch, PatchSpec::Polygon { .. }) {
            let mut sink = CpuGeoSink::new(
                pixmap,
                &mapper,
                theme,
                projection,
                scale,
                max_jump_px,
                clip_mask,
            );
            try_lower_geo_patch(patch, geo, theme, &mut sink);
        }
    }

    // 10. Projection boundary outline
    let edge_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.axes_edgecolor);
    if theme.axes_linewidth > 0.0 && edge_col.a > 0.0 {
        let paint = solid_paint(edge_col, 1.0, true);
        let stroke = Stroke {
            width: (theme.axes_linewidth as f32) * scale,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&boundary_path, &paint, &stroke, Transform::identity(), None);
    }

    // 11. Pre-solved collision-free Geo lon/lat edge labels and outward tick marks
    if !al.geo_labels.is_empty() {
        let tick_len = 2.5;
        let tick_w = theme.tick_major_width;
        for lbl in &al.geo_labels {
            if lbl.draw_tick_mark && tick_w > 0.0 && lbl.color.a > 0.0 {
                let mut tpb = PathBuilder::new();
                tpb.move_to((lbl.anchor_x * sx) as f32, (lbl.anchor_y * sy) as f32);
                tpb.line_to(
                    ((lbl.anchor_x + lbl.normal[0] * tick_len) * sx) as f32,
                    ((lbl.anchor_y + lbl.normal[1] * tick_len) * sy) as f32,
                );
                if let Some(tpath) = tpb.finish() {
                    let paint = solid_paint(lbl.color, 1.0, true);
                    let stroke = Stroke {
                        width: (tick_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&tpath, &paint, &stroke, Transform::identity(), None);
                }
            }
            labels.push(TextLabel {
                text: lbl.text.clone(),
                x_pt: lbl.x,
                y_pt: lbl.y,
                font_size_pt: lbl.font_size,
                weight: FontWeight::Normal,
                color: lbl.color,
                align: lbl.align,
                rotation_deg: lbl.rotation_deg,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    // 12. Titles & ABC labels
    if let Some(title) = &al.title {
        push_positioned_label(labels, title);
    }
    for t in &al.extra_titles {
        push_positioned_label(labels, t);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned_label(labels, abc);
    }

    Ok(())
}
