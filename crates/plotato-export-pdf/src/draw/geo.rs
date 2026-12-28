//! Geographic projection framing, coastlines/land/lakes, orthographic clipping, and helpers.

use super::axes_2d::*;
use super::geo_series::*;
use super::prelude::*;
use super::primitives::*;

// ---------------------------------------------------------------------------
// Geo Projection Rendering
// ---------------------------------------------------------------------------

pub(super) struct GeoRenderConfig<'a> {
    pub(super) projection: GeoProjection,
    pub(super) show_coastlines: bool,
    pub(super) show_graticules: bool,
    pub(super) ocean_color: Option<Color>,
    pub(super) land_color: Option<Color>,
    pub(super) show_borders: bool,
    pub(super) show_rivers: bool,
    pub(super) center_lon: f64,
    pub(super) lonlim: Option<(f64, f64)>,
    pub(super) latlim: Option<(f64, f64)>,
    pub(super) boundinglat: Option<f64>,
    pub(super) lon_step: Option<f64>,
    pub(super) lat_step: Option<f64>,
    pub(super) lon_lines: Option<&'a [f64]>,
    pub(super) lat_lines: Option<&'a [f64]>,
    pub(super) show_lakes: bool,
    pub(super) round_boundary: bool,
    pub(super) show_minor_graticules: Option<bool>,
    pub(super) coast_color: Option<Color>,
    pub(super) border_color: Option<Color>,
    pub(super) river_color: Option<Color>,
    pub(super) lake_color: Option<Color>,
    pub(super) show_innerborders: bool,
    pub(super) innerborders_color: Option<Color>,
}

pub(super) fn render_axes_geo(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cfg: &GeoRenderConfig<'_>,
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

    let lon_span = cfg
        .lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0);
    let lat_span = cfg
        .latlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0)
        .or_else(|| {
            cfg.boundinglat
                .filter(|b| b.is_finite())
                .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
        });
    let grat_lon_step = plotato_geo::resolve_geo_graticule_step(cfg.lon_step, lon_span, projection);
    let grat_lat_step = plotato_geo::resolve_geo_graticule_step(cfg.lat_step, lat_span, projection);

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
                    | SeriesSpec::GeoMesh { .. }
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
                    cfg.lonlim,
                    cfg.latlim,
                    cfg.boundinglat,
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

        // Graticule grid (honoring lon_step, lat_step, lon_lines, lat_lines, show_minor_graticules, and regional bounds)
        if cfg.show_graticules {
            let grat_col = theme.grid_color.with_alpha(0.18);
            let show_minor = cfg.show_minor_graticules.unwrap_or(true);
            if show_minor {
                let minor_col = theme.grid_color.with_alpha(0.14);
                for line in plotato_geo::minor_graticule_lines_with_explicit(
                    projection,
                    center_lon,
                    grat_lon_step,
                    grat_lat_step,
                    cfg.lon_lines,
                    cfg.lat_lines,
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
            for line in plotato_geo::graticule_lines_with_explicit(
                projection,
                center_lon,
                grat_lon_step,
                grat_lat_step,
                cfg.lon_lines,
                cfg.lat_lines,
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
                    cfg.lonlim,
                    cfg.latlim,
                    cfg.boundinglat,
                    &mapper,
                    &ax.config.color_norm,
                    ax.config.hatch,
                    theme,
                    fonts,
                )?;
            }
        }

        // Clipped annotations (axes fraction or lon/lat)
        for ann in &ax.annotations {
            if !ann.effective_clip_on() {
                continue;
            }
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

    // Unclipped annotations (outside geo boundary clip)
    for ann in &ax.annotations {
        if ann.effective_clip_on() {
            continue;
        }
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

    // 3b. Pre-solved collision-free meridian and parallel edge labels around the curved map boundary
    if !ax_layout.geo_labels.is_empty() {
        let tick_len = 2.5;
        for lbl in &ax_layout.geo_labels {
            if lbl.draw_tick_mark && theme.tick_major_width > 0.0 && lbl.color.a > 0.0 {
                stroke_line(
                    surface,
                    lbl.anchor_x,
                    lbl.anchor_y,
                    lbl.anchor_x + lbl.normal[0] * tick_len,
                    lbl.anchor_y + lbl.normal[1] * tick_len,
                    lbl.color,
                    theme.tick_major_width,
                    &[],
                    LineCap::Butt,
                );
            }
            draw_text_anchored(
                surface,
                fonts,
                &lbl.text,
                lbl.x,
                lbl.y,
                lbl.font_size,
                FontWeight::Normal,
                lbl.color,
                lbl.align,
                lbl.rotation_deg,
            );
        }
    }

    // 4. Titles / labels
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

pub(super) use plotato_geo::{
    OrthoBasis, has_non_meridian_seam, orthographic_clip_polygon, orthographic_clip_polyline,
    project_seam_safe_polygon_rings,
};

pub(super) fn render_geo_land_fill(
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
        _ => {
            for poly in world_coastlines() {
                for piece in
                    plotato_geo::prepare_polygon_for_projection(poly, projection, center_lon)
                {
                    let mapped: Vec<[f64; 2]> = piece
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
}

pub(super) fn render_geo_lakes_fill(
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
    } else if has_non_meridian_seam(projection) {
        for lake in world_lakes() {
            for ring in project_seam_safe_polygon_rings(lake, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = ring
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                fill_stroke_polygon(surface, &mapped, fill, stroke);
            }
        }
    } else {
        for lake in world_lakes() {
            for piece in plotato_geo::prepare_polygon_for_projection(lake, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = piece
                    .iter()
                    .filter_map(|&(lon, lat)| {
                        project_lonlat_shifted(lon, lat, projection, center_lon)
                            .and_then(|p| mapper.map_point(p[0], p[1]))
                    })
                    .collect();
                if mapped.len() >= 3 {
                    fill_stroke_polygon(surface, &mapped, fill, stroke);
                }
            }
        }
    }
}

pub(super) fn render_geo_polylines(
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
