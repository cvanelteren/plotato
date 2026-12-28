//! Geographic projection framing, coastlines/land/lakes, orthographic clipping, and helpers.

use super::axes_2d::*;
use super::geo_series::*;
use super::prelude::*;
use super::primitives::*;
use plotato_core::geo_plots::marks::{GeoCtx, is_filled_geo_grid};
use plotato_geo::geo_marks::{
    project_geo_coastline_strokes, project_geo_feature_lines, project_geo_polygon,
    resolve_graticule_steps,
};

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

    let (grat_lon_step, grat_lat_step) = resolve_graticule_steps(
        projection,
        cfg.lonlim,
        cfg.latlim,
        cfg.boundinglat,
        cfg.lon_step,
        cfg.lat_step,
    );

    // 1. Ocean background fill inside projection boundary
    let ocean = cfg
        .ocean_color
        .or(ax.config.facecolor)
        .unwrap_or(theme.axes_facecolor);
    if ocean.a > 0.0 {
        fill_stroke_polygon(surface, &boundary_pts, Some(ocean), None);
    }

    // 2. Clipped map layers & lon/lat data overlays
    let geo = GeoCtx {
        projection,
        center_lon,
        lonlim: cfg.lonlim,
        latlim: cfg.latlim,
        boundinglat: cfg.boundinglat,
        round_boundary: true,
        extent_clip: false,
    };
    let patch_geo = GeoCtx {
        projection,
        center_lon,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        round_boundary: true,
        extent_clip: false,
    };
    with_path_clip(surface, boundary_path.as_ref(), |surface| {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));

        // Filled 2D gridded overlays underneath land polygons & coastlines
        for &idx in &order {
            if is_filled_geo_grid(&ax.series[idx]) {
                render_geo_series(
                    surface,
                    spec,
                    &ax.series[idx],
                    geo,
                    &mapper,
                    (&ax.config.color_norm, ax.config.hatch, theme, fonts),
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

        if cfg.show_coastlines {
            let coast_col = cfg
                .coast_color
                .unwrap_or_else(|| theme.axes_edgecolor.with_alpha(0.75));
            let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(256);
            if coast_col.a >= 1.0 {
                let mut pb_coast = PathBuilder::new();
                for seg in project_geo_coastline_strokes(projection, center_lon, false, None) {
                    mapped.clear();
                    mapped.extend(seg.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
                    if mapped.len() >= 2 {
                        push_polyline_to_builder(&mut pb_coast, &mapped, false);
                    }
                }
                stroke_builder(
                    surface,
                    pb_coast,
                    coast_col,
                    0.65,
                    &[],
                    LineCap::Round,
                    LineJoin::Round,
                );
            } else {
                for seg in project_geo_coastline_strokes(projection, center_lon, false, None) {
                    mapped.clear();
                    mapped.extend(seg.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
                    stroke_polyline(surface, &mapped, coast_col, 0.65, &[], false);
                }
            }
        }

        if cfg.show_graticules {
            let grat_col = theme.grid_color.with_alpha(0.18);
            let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(256);
            if cfg.show_minor_graticules.unwrap_or(true) {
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
                    mapped.clear();
                    mapped.extend(line.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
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
                mapped.clear();
                mapped.extend(line.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
                stroke_polyline(surface, &mapped, grat_col, 0.5, &[], false);
            }
        }

        for patch in &ax.patches {
            if matches!(patch, PatchSpec::Polygon { .. }) {
                render_geo_patch(
                    surface,
                    spec,
                    patch,
                    patch_geo,
                    &mapper,
                    (&ax.config.color_norm, theme, fonts),
                );
            }
        }

        for &idx in &order {
            if !is_filled_geo_grid(&ax.series[idx]) {
                render_geo_series(
                    surface,
                    spec,
                    &ax.series[idx],
                    geo,
                    &mapper,
                    (&ax.config.color_norm, ax.config.hatch, theme, fonts),
                )?;
            }
        }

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

        for patch in &ax.patches {
            if !matches!(patch, PatchSpec::Polygon { .. }) {
                render_geo_patch(
                    surface,
                    spec,
                    patch,
                    patch_geo,
                    &mapper,
                    (&ax.config.color_norm, theme, fonts),
                );
            }
        }

        Ok(())
    })?;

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

    if !ax_layout.geo_labels.is_empty() {
        let tick_len = 2.5;
        for lbl in &ax_layout.geo_labels {
            if lbl.draw_tick_mark && theme.tick_major_width > 0.0 && lbl.color.a > 0.0 {
                stroke_line(
                    surface,
                    [lbl.anchor_x, lbl.anchor_y],
                    [
                        lbl.anchor_x + lbl.normal[0] * tick_len,
                        lbl.anchor_y + lbl.normal[1] * tick_len,
                    ],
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
                [lbl.x, lbl.y],
                AnchoredTextStyle {
                    font_size: lbl.font_size,
                    weight: FontWeight::Normal,
                    color: lbl.color,
                    align: lbl.align,
                    rotation_deg: lbl.rotation_deg,
                },
            );
        }
    }

    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

pub(super) use plotato_geo::{OrthoBasis, orthographic_clip_polygon};

pub(super) fn render_geo_land_fill(
    surface: &mut Surface<'_>,
    projection: GeoProjection,
    center_lon: f64,
    land_color: Color,
    mapper: &DataMapper2D<'_>,
) {
    if land_color.a <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(256);
    for poly in world_coastlines() {
        let projected = project_geo_polygon(poly, projection, center_lon, None, true);
        for ring in &projected.fills {
            mapped.clear();
            mapped.extend(ring.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
            if mapped.len() >= 3 {
                push_polygon_to_builder(&mut pb, &mapped);
            }
        }
    }
    if let Some(path) = pb.finish() {
        surface.set_fill(Some(make_fill(land_color)));
        surface.set_stroke(None);
        surface.draw_path(&path);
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
    let is_ortho = matches!(projection, GeoProjection::Orthographic { .. });
    let mut pb_fill = PathBuilder::new();
    let mut pb_ortho = (is_ortho && stroke.is_some()).then(PathBuilder::new);
    let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(128);
    for lake in world_lakes() {
        let projected = project_geo_polygon(lake, projection, center_lon, None, true);
        for ring in &projected.fills {
            mapped.clear();
            mapped.extend(ring.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
            if mapped.len() >= 3 {
                push_polygon_to_builder(&mut pb_fill, &mapped);
            }
        }
        if let Some(ref mut pbo) = pb_ortho {
            for seg in &projected.ortho_arcs {
                mapped.clear();
                mapped.extend(seg.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
                if mapped.len() >= 2 {
                    push_polyline_to_builder(pbo, &mapped, false);
                }
            }
        }
    }
    if let Some(path) = pb_fill.finish() {
        let f = fill.map(make_fill);
        let s = if is_ortho {
            None
        } else {
            stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round))
        };
        if f.is_some() || s.is_some() {
            surface.set_fill(f);
            surface.set_stroke(s);
            surface.draw_path(&path);
        }
    }
    if let (Some(pbo), Some((sc, sw))) = (pb_ortho, stroke) {
        stroke_builder(surface, pbo, sc, sw, &[], LineCap::Round, LineJoin::Round);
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
    let mut pb = PathBuilder::new();
    let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(256);
    for seg in project_geo_feature_lines(lines, projection, center_lon, None) {
        mapped.clear();
        mapped.extend(seg.iter().filter_map(|p| mapper.map_point(p[0], p[1])));
        if mapped.len() >= 2 {
            push_polyline_to_builder(&mut pb, &mapped, false);
        }
    }
    stroke_builder(
        surface,
        pb,
        color,
        width,
        &[],
        LineCap::Round,
        LineJoin::Round,
    );
}
