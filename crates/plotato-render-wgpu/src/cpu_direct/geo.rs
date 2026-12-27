//! Direct `tiny-skia` CPU rasterization of `AxesProjection::Geo` axes and series,
//! matching `plotato-export-svg/src/geo/` map layers, graticules, and overlays.

use plotato_core::{
    AxesSpec, ColorbarExtend, FigureSpec, GeoProjection, PatchSpec, ScaleKind, SeriesSpec,
    compute_contours, compute_ticks,
};
use plotato_geo::{
    geo_tick_labels, graticule_lines_shifted, prepare_geo_grid_1d, prepare_geo_quadmesh_strips,
    prepare_polygon_for_projection, project_lonlat_shifted, project_polyline_lonlat_shifted,
    projection_bounds, projection_extent_boundary, projection_extent_bounds,
    try_extract_rectilinear_1d, world_borders, world_coastlines, world_innerborders, world_lakes,
    world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{
    Color, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, estimate_text_size,
};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use plotato_export_svg::{orthographic_clip_polygon, orthographic_clip_polyline};

use crate::WgpuError;
use crate::text::TextLabel;

use super::hatch::{fill_path_with_hatch, resolve_hatch, resolve_hatch_color};
use super::primitives::{
    DirectMapper, clip_tri_to_band_stack, draw_marker_px, make_stroke, make_stroke_custom,
    push_positioned_label, resolve_vmin_vmax, series_zorder, solid_paint,
};
use super::series_2d::render_geo_raster_rgba_direct;

#[derive(Debug, Clone, Copy)]
pub(super) struct GeoDirectOptions {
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
    pub show_labels: bool,
    pub show_lon_labels: Option<bool>,
    pub show_lat_labels: Option<bool>,
    pub dms: bool,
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
    match series {
        SeriesSpec::Line { .. } | SeriesSpec::FillBetween { .. } => true,
        SeriesSpec::Scatter {
            c_values, colormap, ..
        } => {
            if c_values.is_some() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                spec.resolve_colormap(name).is_ok()
            } else {
                true
            }
        }
        SeriesSpec::QuadMesh { colormap, .. }
        | SeriesSpec::Contour { colormap, .. }
        | SeriesSpec::Image { colormap, .. } => spec.resolve_colormap(colormap).is_ok(),
        SeriesSpec::GeoRaster {
            rgba: Some(_),
            source_crs: None,
            affine: None,
            ..
        } => true,
        _ => false,
    }
}

pub(super) fn is_geo_patch_supported(patch: &PatchSpec) -> bool {
    matches!(patch, PatchSpec::Polygon { .. } | PatchSpec::Circle { .. })
}

fn resolve_geo_step(explicit: Option<f64>, span_deg: Option<f64>, default_step: f64) -> f64 {
    if let Some(s) = explicit
        && s.is_finite()
        && s > 0.0
    {
        return s;
    }
    if let Some(span) = span_deg
        && span.is_finite()
        && span > 0.0
    {
        if span <= 6.0 {
            return 1.0;
        }
        if span <= 14.0 {
            return 2.0;
        }
        if span <= 30.0 {
            return 5.0;
        }
        if span <= 60.0 {
            return 10.0;
        }
        if span <= 100.0 {
            return 15.0;
        }
        if span <= 160.0 {
            return 20.0;
        }
    }
    default_step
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

fn append_land_polygon_to_pb(
    pb: &mut PathBuilder,
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut added = false;
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
        for ring in &clipped.fills {
            let mapped: Vec<(f32, f32)> = ring
                .iter()
                .filter_map(|&[x, y]| mapper.map_point_px(x, y))
                .collect();
            if mapped.len() >= 3 {
                pb.move_to(mapped[0].0, mapped[0].1);
                for &(px, py) in &mapped[1..] {
                    pb.line_to(px, py);
                }
                pb.close();
                added = true;
            }
        }
        return added;
    }

    if has_non_meridian_seam(projection) {
        for ring in project_seam_safe_polygon_rings(poly, projection, center_lon) {
            let mapped: Vec<(f32, f32)> = ring
                .iter()
                .filter_map(|&[x, y]| mapper.map_point_px(x, y))
                .collect();
            if mapped.len() < 3 {
                continue;
            }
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
            pb.move_to(first.0, first.1);
            for &(px, py) in &mapped[1..] {
                pb.line_to(px, py);
            }
            pb.close();
            added = true;
        }
        return added;
    }

    // Pure-Rust antimeridian splitting, polar-cap closure, and polar seam cleanup.
    for piece in prepare_polygon_for_projection(poly, projection, center_lon) {
        let mapped: Vec<(f32, f32)> = piece
            .iter()
            .filter_map(|&(lon, lat)| {
                let [x, y] = project_lonlat_shifted(lon, lat, projection, center_lon)?;
                mapper.map_point_px(x, y)
            })
            .collect();
        if mapped.len() < 3 {
            continue;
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
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    color: Color,
    lw_pt: f64,
    scale: f32,
    max_jump_px: f32,
    clip_mask: &Mask,
) {
    if color.a <= 0.0 || lw_pt <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    let mut has_any = false;
    for line in lines {
        let segs = if let GeoProjection::Orthographic {
            center_lon: ortho_lon,
            center_lat: ortho_lat,
        } = projection
        {
            orthographic_clip_polyline(line, ortho_lon, ortho_lat)
        } else {
            project_polyline_lonlat_shifted(line, projection, center_lon)
        };
        for seg in &segs {
            if append_mapped_polyline(&mut pb, seg, mapper, max_jump_px) {
                has_any = true;
            }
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

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_geo_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    opts: &GeoDirectOptions,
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
    let ext_bounds = projection_extent_bounds(
        projection,
        center_lon,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
    );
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

    // Build projection clip mask
    clip_mask.data_mut().fill(0);
    clip_mask.fill_path(
        &boundary_path,
        FillRule::Winding,
        true,
        Transform::identity(),
    );

    // 1. Ocean fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.7152 * 0.0 + 0.0722 * bg.b;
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

    let default_step = if matches!(projection, GeoProjection::Orthographic { .. }) {
        20.0
    } else {
        30.0
    };
    let lon_span = opts
        .lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0);
    let lat_span = opts
        .latlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0)
        .or_else(|| {
            opts.boundinglat
                .filter(|b| b.is_finite())
                .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
        });
    let lon_step = resolve_geo_step(opts.lon_step, lon_span, default_step);
    let lat_step = resolve_geo_step(opts.lat_step, lat_span, default_step);

    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let is_filled_geo_grid = |s: &SeriesSpec| {
        matches!(
            s,
            SeriesSpec::QuadMesh { .. }
                | SeriesSpec::Image { .. }
                | SeriesSpec::GeoRaster { .. }
                | SeriesSpec::Contour { filled: true, .. }
        )
    };

    // 2. Filled 2D gridded overlays underneath land polygons
    for &idx in &series_order {
        if is_filled_geo_grid(&ax.series[idx]) {
            render_geo_series_direct(
                pixmap,
                spec,
                &ax.series[idx],
                projection,
                center_lon,
                &mapper,
                theme,
                ax.config.hatch,
                scale,
                max_jump_px,
                clip_mask,
            )?;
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
                if append_land_polygon_to_pb(
                    &mut pb,
                    poly,
                    projection,
                    center_lon,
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
                if append_land_polygon_to_pb(
                    &mut pb,
                    lake,
                    projection,
                    center_lon,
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
            projection,
            center_lon,
            &mapper,
            river_col,
            0.50,
            scale,
            max_jump_px,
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
            projection,
            center_lon,
            &mapper,
            border_col,
            0.40,
            scale,
            max_jump_px,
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
            projection,
            center_lon,
            &mapper,
            inner_col,
            0.45,
            scale,
            max_jump_px,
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
            if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                for poly in world_coastlines() {
                    let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
                    for seg in &clipped.arcs {
                        if append_mapped_polyline(&mut pb, seg, &mapper, max_jump_px) {
                            has_any = true;
                        }
                    }
                }
            } else {
                for poly in world_coastlines() {
                    let segs = project_polyline_lonlat_shifted(poly, projection, center_lon);
                    for seg in &segs {
                        if append_mapped_polyline(&mut pb, seg, &mapper, max_jump_px) {
                            has_any = true;
                        }
                    }
                }
            }
            if opts.show_lakes {
                for lake in world_lakes() {
                    let segs = if let GeoProjection::Orthographic {
                        center_lon: ortho_lon,
                        center_lat: ortho_lat,
                    } = projection
                    {
                        orthographic_clip_polyline(lake, ortho_lon, ortho_lat)
                    } else {
                        project_polyline_lonlat_shifted(lake, projection, center_lon)
                    };
                    for seg in &segs {
                        if append_mapped_polyline(&mut pb, seg, &mapper, max_jump_px) {
                            has_any = true;
                        }
                    }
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
            let minor_grat = graticule_lines_shifted(
                projection,
                center_lon,
                lon_step * 0.5,
                lat_step * 0.5,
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
        let grat = graticule_lines_shifted(
            projection,
            center_lon,
            lon_step,
            lat_step,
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
            render_geo_patch_direct(
                pixmap,
                patch,
                projection,
                center_lon,
                &mapper,
                theme,
                scale,
                max_jump_px,
                clip_mask,
            );
        }
    }

    // 8. Non-filled overlays on top of coastlines
    for &idx in &series_order {
        if !is_filled_geo_grid(&ax.series[idx]) {
            render_geo_series_direct(
                pixmap,
                spec,
                &ax.series[idx],
                projection,
                center_lon,
                &mapper,
                theme,
                ax.config.hatch,
                scale,
                max_jump_px,
                clip_mask,
            )?;
        }
    }

    // 9. Non-polygon patches
    for patch in &ax.patches {
        if !matches!(patch, PatchSpec::Polygon { .. }) {
            render_geo_patch_direct(
                pixmap,
                patch,
                projection,
                center_lon,
                &mapper,
                theme,
                scale,
                max_jump_px,
                clip_mask,
            );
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

    // 11. Geo lon/lat labels
    let show_lon = opts.show_lon_labels.unwrap_or(opts.show_labels);
    let show_lat = opts.show_lat_labels.unwrap_or(opts.show_labels);
    if show_lon || show_lat {
        let tick_labels = geo_tick_labels(
            projection,
            center_lon,
            lon_step,
            lat_step,
            opts.lonlim,
            opts.latlim,
            opts.boundinglat,
            opts.dms,
        );
        let (map_cx, map_cy) = mapper
            .map_point_pt(
                0.5 * (ext_bounds.0 + ext_bounds.1),
                0.5 * (ext_bounds.2 + ext_bounds.3),
            )
            .unwrap_or_else(|| (al.plot_box.center_x(), al.plot_box.center_y()));
        let tick_fs = (theme.tick_label_size * 0.92).max(6.5);
        let pad = theme.tick_major_pad.max(3.0) + 1.5;
        let is_polar_rim = projection.is_polar() && opts.lonlim.is_none() && opts.latlim.is_none();
        let collapses_poles = matches!(
            projection,
            GeoProjection::Mollweide
                | GeoProjection::Hammer
                | GeoProjection::Aitoff
                | GeoProjection::Sinusoidal
                | GeoProjection::InterruptedGoodeHomolosine { .. }
                | GeoProjection::Polyconic { .. }
                | GeoProjection::Bonne { .. }
        ) && opts.lonlim.is_none()
            && opts.latlim.is_none();

        let mut placed_geo_labels: Vec<(f64, f64, f64, f64)> = Vec::new();
        for tl in &tick_labels {
            if (tl.is_lon && !show_lon) || (!tl.is_lon && !show_lat) {
                continue;
            }
            if !is_polar_rim && (tl.side == 1 || tl.side == 3) {
                continue;
            }
            let Some((px_pt, py_pt)) = mapper.map_point_pt(tl.x, tl.y) else {
                continue;
            };
            let (tw, th) = estimate_text_size(&tl.label, tick_fs, false);
            let (x_pt, y_pt, align) = if is_polar_rim {
                let dx = px_pt - map_cx;
                let dy = py_pt - map_cy;
                let dist = dx.hypot(dy).max(1e-6);
                let ux = dx / dist;
                let uy = dy / dist;
                let mut py = py_pt + uy * pad;
                if uy.abs() > 0.7 {
                    py += uy.signum() * 0.35 * th;
                }
                let align = if ux > 0.25 {
                    TextAlign::Left
                } else if ux < -0.25 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (px_pt + ux * pad, py, align)
            } else if collapses_poles && tl.is_lon {
                (px_pt, py_pt + 0.5 * th + 2.0, TextAlign::Center)
            } else {
                match tl.side {
                    0 => (px_pt, py_pt + pad + 0.5 * th, TextAlign::Center),
                    1 => (px_pt, py_pt - pad - 0.5 * th, TextAlign::Center),
                    2 => (px_pt - pad, py_pt, TextAlign::Right),
                    _ => (px_pt + pad, py_pt, TextAlign::Left),
                }
            };
            let (x0, x1) = match align {
                TextAlign::Left => (x_pt, x_pt + tw),
                TextAlign::Right => (x_pt - tw, x_pt),
                TextAlign::Center => (x_pt - 0.5 * tw, x_pt + 0.5 * tw),
            };
            let (y0, y1) = (y_pt - 0.55 * th, y_pt + 0.55 * th);
            if placed_geo_labels.iter().any(|&(ox0, oy0, ox1, oy1)| {
                x0 < ox1 + 3.0 && x1 + 3.0 > ox0 && y0 < oy1 + 2.0 && y1 + 2.0 > oy0
            }) {
                continue;
            }
            placed_geo_labels.push((x0, y0, x1, y1));
            let tick_col = if tl.is_lon {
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
            labels.push(TextLabel {
                text: tl.label.clone(),
                x_pt,
                y_pt,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_col,
                align,
                rotation_deg: 0.0,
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

#[allow(clippy::too_many_arguments)]
fn render_geo_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    max_jump_px: f32,
    clip_mask: &Mask,
) {
    match patch {
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            let pts_tuples: Vec<(f64, f64)> = points.iter().map(|&[lon, lat]| (lon, lat)).collect();
            let mut pb = PathBuilder::new();
            if append_land_polygon_to_pb(
                &mut pb,
                &pts_tuples,
                projection,
                center_lon,
                mapper,
                max_jump_px,
            ) && let Some(path) = pb.finish()
            {
                let fa = (facecolor.a * alpha).clamp(0.0, 1.0);
                if fa > 0.0 {
                    let paint = solid_paint(*facecolor, *alpha, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
                if !hatch.is_none() {
                    let hc = resolve_hatch_color(*facecolor, fa, *edgecolor, theme);
                    fill_path_with_hatch(pixmap, &path, *hatch, hc, *alpha, scale, Some(clip_mask));
                }
                if let Some(ec) = edgecolor
                    && *edgewidth > 0.0
                    && ec.a * alpha > 0.0
                {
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
            if let Some([px_proj, py_proj]) =
                project_lonlat_shifted(*cx, *cy, projection, center_lon)
                && let Some((px, py)) = mapper.map_point_px(px_proj, py_proj)
            {
                let r_px = (*radius as f32).max(1.0) * scale;
                draw_marker_px(
                    pixmap,
                    MarkerShape::Circle,
                    px,
                    py,
                    2.0 * r_px,
                    *facecolor,
                    *edgecolor,
                    (*edgewidth as f32) * scale,
                    *alpha,
                    Some(clip_mask),
                );
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn render_geo_series_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    series: &SeriesSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    axes_hatch: plotato_style::HatchPattern,
    scale: f32,
    max_jump_px: f32,
    clip_mask: &Mask,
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
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let lonlat: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();
            let segs = if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                orthographic_clip_polyline(&lonlat, ortho_lon, ortho_lat)
            } else {
                project_polyline_lonlat_shifted(&lonlat, projection, center_lon)
            };
            let eff_a = (color.a * alpha).clamp(0.0, 1.0);
            let has_custom_dash = dash_pattern
                .as_ref()
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            if (*linestyle != LineStyle::None || has_custom_dash) && *linewidth > 0.0 && eff_a > 0.0
            {
                let mut pb = PathBuilder::new();
                let mut has_any = false;
                for seg in &segs {
                    if append_mapped_polyline(&mut pb, seg, mapper, max_jump_px) {
                        has_any = true;
                    }
                }
                if has_any && let Some(path) = pb.finish() {
                    let paint = solid_paint(*color, *alpha, true);
                    let is_dashed = has_custom_dash || !linestyle.dash_array(*linewidth).is_empty();
                    let skia_cap = match capstyle {
                        Some(plotato_style::LineCap::Butt) => LineCap::Butt,
                        Some(plotato_style::LineCap::Round) => LineCap::Round,
                        Some(plotato_style::LineCap::Square) => LineCap::Square,
                        None if is_dashed => LineCap::Butt,
                        None => LineCap::Round,
                    };
                    let stroke = make_stroke_custom(
                        (*linewidth as f32) * scale,
                        skia_cap,
                        LineJoin::Round,
                        *linestyle,
                        *linewidth,
                        dash_pattern.as_deref(),
                        *dash_offset,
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
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let mfc = markerfacecolor.unwrap_or(*color);
                let mec = *markeredgecolor;
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
                for i in 0..n {
                    if let Some([gx, gy]) =
                        project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        && let Some((px, py)) = mapper.map_point_px(gx, gy)
                    {
                        draw_marker_px(
                            pixmap,
                            *marker,
                            px,
                            py,
                            (*markersize as f32) * scale,
                            mfc,
                            mec,
                            (mew as f32) * scale,
                            *alpha,
                            Some(clip_mask),
                        );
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
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                let cm = spec
                    .resolve_colormap(name)
                    .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cm, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            let ew_px = (*edgewidth as f32) * scale;
            for i in 0..n {
                let Some([gx, gy]) = project_lonlat_shifted(x[i], y[i], projection, center_lon)
                else {
                    continue;
                };
                let Some((px, py)) = mapper.map_point_px(gx, gy) else {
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
                let pt_col = if let Some((cv, ref cm, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cm.sample(mapper.color_norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                draw_marker_px(
                    pixmap,
                    *marker,
                    px,
                    py,
                    (area.sqrt() as f32) * scale,
                    pt_col,
                    *edgecolor,
                    ew_px,
                    *alpha,
                    Some(clip_mask),
                );
            }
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
            let x_edges: Vec<f64> = (0..=*ncols)
                .map(|c| xmin + (xmax - xmin) * (c as f64 / *ncols as f64))
                .collect();
            let y_edges: Vec<f64> = (0..=*nrows)
                .map(|r| ymin + (ymax - ymin) * (r as f64 / *nrows as f64))
                .collect();
            let z_oriented: Vec<f64> = if *origin_lower {
                data.clone()
            } else {
                let mut flipped = Vec::with_capacity(data.len());
                for r in 0..*nrows {
                    let src_r = *nrows - 1 - r;
                    flipped.extend_from_slice(&data[src_r * *ncols..(src_r + 1) * *ncols]);
                }
                flipped
            };
            render_geo_quadmesh_direct(
                pixmap,
                spec,
                &x_edges,
                &y_edges,
                &z_oriented,
                *nrows,
                *ncols,
                colormap,
                *vmin,
                *vmax,
                *alpha,
                None,
                None,
                projection,
                center_lon,
                mapper,
                scale,
                max_jump_px,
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
            render_geo_quadmesh_direct(
                pixmap,
                spec,
                x_edges,
                y_edges,
                z,
                *nrows,
                *ncols,
                colormap,
                *vmin,
                *vmax,
                *alpha,
                *edgecolor,
                *linewidth,
                projection,
                center_lon,
                mapper,
                scale,
                max_jump_px,
                clip_mask,
            )?;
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
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return Ok(());
            }
            let cmap = spec
                .resolve_colormap(colormap)
                .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
            let (zmin, zmax) = resolve_vmin_vmax(z, None, None);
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
                    let span = if (zmax - zmin).abs() < 1e-15 {
                        1.0
                    } else {
                        zmax - zmin
                    };
                    resolved_levels = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
                }
            }
            let lo = vmin
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| resolved_levels.first().copied().unwrap_or(zmin));
            let hi = vmax
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| resolved_levels.last().copied().unwrap_or(zmax));
            let eff_a = alpha.clamp(0.0, 1.0);
            let rect_1d = if is_1d {
                Some((x.to_vec(), y.to_vec()))
            } else {
                try_extract_rectilinear_1d(x, y, *nrows, *ncols)
            };
            if *filled {
                let n_inner = resolved_levels.len().saturating_sub(1);
                if n_inner == 0 {
                    return Ok(());
                }
                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = resolved_levels[0];
                let last = resolved_levels[n_inner];
                let mut bands: Vec<(f64, f64, Color)> = Vec::new();
                if extend_min {
                    bands.push((zmin.min(first) - 1e6, first, cmap.sample(0.0)));
                }
                for b in 0..n_inner {
                    let blo = resolved_levels[b];
                    let bhi = resolved_levels[b + 1];
                    let col = cmap.sample(mapper.color_norm.normalize(0.5 * (blo + bhi), lo, hi));
                    bands.push((blo, bhi, col));
                }
                if extend_max {
                    bands.push((last, zmax.max(last) + 1e6, cmap.sample(1.0)));
                }
                let mut band_builders: Vec<(PathBuilder, bool)> = (0..bands.len())
                    .map(|_| (PathBuilder::new(), false))
                    .collect();
                let mut emit_filled_grid =
                    |gx: &[f64],
                     gy: &[f64],
                     gz: &[f64],
                     g_rows: usize,
                     g_cols: usize,
                     g_is_1d: bool| {
                        let get_pt = |r: usize, c: usize| -> Option<([f64; 2], f64)> {
                            let v = gz[r * g_cols + c];
                            if !v.is_finite() {
                                return None;
                            }
                            let (lon, lat) = if g_is_1d {
                                (gx[c], gy[r])
                            } else {
                                let idx = r * g_cols + c;
                                (gx[idx], gy[idx])
                            };
                            let [gx_p, gy_p] =
                                project_lonlat_shifted(lon, lat, projection, center_lon)?;
                            let (px, py) = mapper.map_point_px(gx_p, gy_p)?;
                            Some(([px as f64, py as f64], v))
                        };
                        for r in 0..(g_rows - 1) {
                            for c in 0..(g_cols - 1) {
                                let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                                    get_pt(r, c),
                                    get_pt(r, c + 1),
                                    get_pt(r + 1, c + 1),
                                    get_pt(r + 1, c),
                                ) else {
                                    continue;
                                };
                                let max_j = max_jump_px as f64;
                                if (p1.0[0] - p0.0[0]).hypot(p1.0[1] - p0.0[1]) > max_j
                                    || (p2.0[0] - p1.0[0]).hypot(p2.0[1] - p1.0[1]) > max_j
                                    || (p3.0[0] - p2.0[0]).hypot(p3.0[1] - p2.0[1]) > max_j
                                    || (p0.0[0] - p3.0[0]).hypot(p0.0[1] - p3.0[1]) > max_j
                                {
                                    continue;
                                }
                                for tri in [[p0, p1, p2], [p0, p2, p3]] {
                                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                                    for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                                        if tmax < blo || tmin > bhi {
                                            continue;
                                        }
                                        let mut poly = [(0.0_f64, 0.0_f64); 8];
                                        let n_pts =
                                            clip_tri_to_band_stack(&tri, blo, bhi, &mut poly);
                                        if n_pts < 3 {
                                            continue;
                                        }
                                        let (ref mut pb, ref mut has_any) = band_builders[b];
                                        pb.move_to(poly[0].0 as f32, poly[0].1 as f32);
                                        for pt in &poly[1..n_pts] {
                                            pb.line_to(pt.0 as f32, pt.1 as f32);
                                        }
                                        pb.close();
                                        *has_any = true;
                                    }
                                }
                            }
                        }
                    };
                if let Some((ref lons_1d, ref lats_1d)) = rect_1d {
                    for grid_band in prepare_geo_grid_1d(
                        lons_1d, lats_1d, z, *nrows, *ncols, projection, center_lon,
                    ) {
                        if grid_band.ncols >= 2 {
                            emit_filled_grid(
                                &grid_band.lons,
                                &grid_band.lats,
                                &grid_band.z,
                                grid_band.nrows,
                                grid_band.ncols,
                                true,
                            );
                        }
                    }
                } else {
                    emit_filled_grid(x, y, z, *nrows, *ncols, false);
                }
                for ((pb, has_any), (_, _, col)) in band_builders.into_iter().zip(bands.into_iter())
                {
                    if has_any
                        && col.a * eff_a > 0.0
                        && let Some(path) = pb.finish()
                    {
                        let paint = solid_paint(col, eff_a, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }
            } else if *linewidth > 0.0 {
                let lw_px = (*linewidth as f32) * scale;
                let mut level_builders: Vec<(PathBuilder, bool)> = (0..resolved_levels.len())
                    .map(|_| (PathBuilder::new(), false))
                    .collect();
                let mut emit_contour_lines =
                    |gx: &[f64], gy: &[f64], gz: &[f64], g_rows: usize, g_cols: usize| {
                        let contour_levels =
                            compute_contours(gx, gy, gz, g_rows, g_cols, &resolved_levels);
                        for (lvl_idx, cl) in contour_levels.iter().enumerate() {
                            if cl.polylines.is_empty() || lvl_idx >= level_builders.len() {
                                continue;
                            }
                            let (ref mut pb, ref mut has_any) = level_builders[lvl_idx];
                            for pl in &cl.polylines {
                                let lonlat: Vec<(f64, f64)> =
                                    pl.iter().map(|&[lon, lat]| (lon, lat)).collect();
                                let segs = if let GeoProjection::Orthographic {
                                    center_lon: ortho_lon,
                                    center_lat: ortho_lat,
                                } = projection
                                {
                                    orthographic_clip_polyline(&lonlat, ortho_lon, ortho_lat)
                                } else {
                                    project_polyline_lonlat_shifted(&lonlat, projection, center_lon)
                                };
                                for seg in &segs {
                                    if append_mapped_polyline(pb, seg, mapper, max_jump_px) {
                                        *has_any = true;
                                    }
                                }
                            }
                        }
                    };
                if let Some((ref lons_1d, ref lats_1d)) = rect_1d {
                    for grid_band in prepare_geo_grid_1d(
                        lons_1d, lats_1d, z, *nrows, *ncols, projection, center_lon,
                    ) {
                        if grid_band.ncols >= 2 {
                            emit_contour_lines(
                                &grid_band.lons,
                                &grid_band.lats,
                                &grid_band.z,
                                grid_band.nrows,
                                grid_band.ncols,
                            );
                        }
                    }
                } else {
                    emit_contour_lines(x, y, z, *nrows, *ncols);
                }
                for (lvl_idx, ((pb, has_any), &lvl)) in level_builders
                    .into_iter()
                    .zip(resolved_levels.iter())
                    .enumerate()
                {
                    if !has_any {
                        continue;
                    }
                    let col = cmap.sample(mapper.color_norm.normalize(lvl, lo, hi));
                    let ls = linestyles
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .map(|s| s[lvl_idx % s.len()])
                        .unwrap_or(LineStyle::Solid);
                    if ls == LineStyle::None || col.a * eff_a <= 0.0 {
                        continue;
                    }
                    if let Some(path) = pb.finish() {
                        let paint = solid_paint(col, eff_a, true);
                        let stroke = make_stroke(
                            lw_px,
                            LineCap::Round,
                            LineJoin::Round,
                            ls,
                            *linewidth,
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
            let mut top_pts = Vec::with_capacity(n);
            let mut bot_pts = Vec::with_capacity(n);
            for i in 0..n {
                if let (Some([gx1, gy1]), Some([gx2, gy2])) = (
                    project_lonlat_shifted(x[i], y1[i], projection, center_lon),
                    project_lonlat_shifted(x[i], y2[i], projection, center_lon),
                ) && let (Some(p1), Some(p2)) =
                    (mapper.map_point_px(gx1, gy1), mapper.map_point_px(gx2, gy2))
                {
                    top_pts.push(p1);
                    bot_pts.push(p2);
                }
            }
            if top_pts.len() >= 2 {
                let mut pb = PathBuilder::new();
                pb.move_to(top_pts[0].0, top_pts[0].1);
                for &(px, py) in &top_pts[1..] {
                    pb.line_to(px, py);
                }
                for &(px, py) in bot_pts.iter().rev() {
                    pb.line_to(px, py);
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let fa = (color.a * alpha).clamp(0.0, 1.0);
                    if fa > 0.0 {
                        let paint = solid_paint(*color, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    let eff_h = resolve_hatch(*hatch, axes_hatch);
                    if !eff_h.is_none() {
                        let hc = resolve_hatch_color(*color, fa, *edgecolor, theme);
                        fill_path_with_hatch(
                            pixmap,
                            &path,
                            eff_h,
                            hc,
                            *alpha,
                            scale,
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                        && ec.a * alpha > 0.0
                    {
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
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_quadmesh_direct(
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
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    scale: f32,
    max_jump_px: f32,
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
    let eff_a = alpha.clamp(0.0, 1.0);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.0);
    let strips = prepare_geo_quadmesh_strips(x_edges, ncols, projection, center_lon);
    for r in 0..nrows {
        let lat0 = y_edges[r];
        let lat1 = y_edges[r + 1];
        for strip in &strips {
            let val = z[r * ncols + strip.src_col];
            if !val.is_finite() {
                continue;
            }
            let corners = [
                (strip.lon0, lat0),
                (strip.lon1, lat0),
                (strip.lon1, lat1),
                (strip.lon0, lat1),
            ];
            let mut pts = [(0.0_f32, 0.0_f32); 4];
            let mut ok = true;
            for (k, &(lon, lat)) in corners.iter().enumerate() {
                if let Some([gx, gy]) = project_lonlat_shifted(lon, lat, projection, center_lon)
                    && let Some(p) = mapper.map_point_px(gx, gy)
                {
                    pts[k] = p;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            if (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1) > max_jump_px
                || (pts[2].0 - pts[1].0).hypot(pts[2].1 - pts[1].1) > max_jump_px
                || (pts[3].0 - pts[2].0).hypot(pts[3].1 - pts[2].1) > max_jump_px
                || (pts[0].0 - pts[3].0).hypot(pts[0].1 - pts[3].1) > max_jump_px
            {
                continue;
            }
            let mut pb = PathBuilder::new();
            pb.move_to(pts[0].0, pts[0].1);
            pb.line_to(pts[1].0, pts[1].1);
            pb.line_to(pts[2].0, pts[2].1);
            pb.line_to(pts[3].0, pts[3].1);
            pb.close();
            if let Some(path) = pb.finish() {
                let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
                if col.a * eff_a > 0.0 {
                    let paint = solid_paint(col, eff_a, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
                if let Some(ec) = edgecolor
                    && eff_lw > 0.0
                    && ec.a * eff_a > 0.0
                {
                    let paint = solid_paint(ec, eff_a, true);
                    let stroke = Stroke {
                        width: (eff_lw as f32) * scale,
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
    Ok(())
}
