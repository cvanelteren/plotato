//! Geographic projection framing, coastlines, borders, rivers, lakes, graticules, and dispatch.

use plotato_core::geo_plots::marks::{GeoCtx, is_filled_geo_grid};
use plotato_core::{AxesSpec, GeoProjection, PatchSpec};
use plotato_geo::geo_marks::{
    project_geo_coastline_strokes, project_geo_feature_lines, project_geo_polygon,
    resolve_graticule_steps,
};
use plotato_geo::{
    graticule_lines_with_explicit, minor_graticule_lines_with_explicit, projection_extent_boundary,
    projection_extent_bounds, world_borders, world_coastlines, world_innerborders, world_lakes,
    world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight};

use crate::WgpuError;
use crate::tessellate::{DataMapper2D, SceneBuilder, color_to_arr, series_zorder};
use crate::text::TextLabel;

use super::cartesian::push_polygon_ear_clip;
use super::geo_series::{tessellate_geo_patch, tessellate_geo_series};

pub(crate) struct GeoRenderParams<'a> {
    pub projection: GeoProjection,
    pub show_coastlines: bool,
    pub show_graticules: bool,
    pub ocean_color: Option<Color>,
    pub land_color: Option<Color>,
    pub show_borders: bool,
    pub show_rivers: bool,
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

pub(crate) fn tessellate_axes_geo(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    params: &GeoRenderParams<'_>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let projection = params.projection;
    let center_lon = params.center_lon;
    let _extent_bounds = projection_extent_bounds(
        projection,
        center_lon,
        params.lonlim,
        params.latlim,
        params.boundinglat,
    );
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &plotato_core::ScaleKind::Linear,
        yscale: &plotato_core::ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };
    let geo = GeoCtx {
        projection,
        center_lon,
        lonlim: params.lonlim,
        latlim: params.latlim,
        boundinglat: params.boundinglat,
        round_boundary: params.round_boundary,
        extent_clip: true,
    };

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));

    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let eff_ocean = params.ocean_color.unwrap_or(bg);
    let eff_land = params.land_color.unwrap_or_else(|| {
        if bg_lum < 0.35 {
            bg.lerp(Color::WHITE, 0.35)
        } else {
            Color::BLACK
        }
    });
    let eff_lake = params
        .lake_color
        .or(params.ocean_color)
        .unwrap_or(eff_ocean);

    // 1. Fill projection boundary with ocean color
    let boundary_map = projection_extent_boundary(
        projection,
        center_lon,
        params.lonlim,
        params.latlim,
        params.boundinglat,
        params.round_boundary,
    );
    let boundary_px: Vec<(f64, f64)> = boundary_map
        .iter()
        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
        .collect();
    if boundary_px.len() >= 3 {
        push_polygon_ear_clip(&mut sb.b2, &boundary_px, color_to_arr(eff_ocean, 1.0));
    }

    let (lon_step, lat_step) = resolve_graticule_steps(
        projection,
        params.lonlim,
        params.latlim,
        params.boundinglat,
        params.lon_step,
        params.lat_step,
    );

    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    // 2. Filled 2D gridded overlays underneath land polygons & coastlines
    for &idx in &order {
        if is_filled_geo_grid(&ax.series[idx]) {
            tessellate_geo_series(sb, ax, &ax.series[idx], geo, &mapper)?;
        }
    }

    // 3. Land polygons & lakes above filled gridded overlays
    let mut ortho_coast_strokes: Vec<Vec<[f64; 2]>> = Vec::new();
    let clip = geo.clip();
    let fill_geo_polys =
        |sb: &mut SceneBuilder<'_>,
         polys: &[&[(f64, f64)]],
         fill_col: [f32; 4],
         collect_arcs: &mut Option<&mut Vec<Vec<[f64; 2]>>>| {
            for &poly in polys {
                let projected = project_geo_polygon(poly, projection, center_lon, clip, true);
                for ring in projected.fills {
                    let pts: Vec<(f64, f64)> = ring
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if pts.len() >= 3 {
                        push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                    }
                }
                if let Some(arcs) = collect_arcs {
                    arcs.extend(projected.ortho_arcs);
                }
            }
        };
    if (params.land_color.is_some() || params.show_coastlines) && eff_land.a > 0.0 {
        let land_col = color_to_arr(eff_land, 1.0);
        let mut arcs_ref = if params.show_coastlines {
            Some(&mut ortho_coast_strokes)
        } else {
            None
        };
        fill_geo_polys(sb, world_coastlines(), land_col, &mut arcs_ref);
    }
    if params.show_lakes {
        let lake_col = color_to_arr(eff_lake, 1.0);
        let mut no_arcs = None;
        fill_geo_polys(sb, world_lakes(), lake_col, &mut no_arcs);
    }

    // 3b-3c2. Rivers, international borders, sub-national inner borders
    let stroke_feature_lines =
        |sb: &mut SceneBuilder<'_>, lines: &[&[(f64, f64)]], lw: f64, col: [f32; 4]| {
            for seg in project_geo_feature_lines(lines, projection, center_lon, clip) {
                let pts: Vec<(f64, f64)> = seg
                    .iter()
                    .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                    .collect();
                if pts.len() >= 2 {
                    sb.b2.push_solid_polyline(&pts, lw, col);
                }
            }
        };
    if params.show_rivers {
        let river_col = params
            .river_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x4A, 0x90, 0xD9, 255), 0.9));
        stroke_feature_lines(sb, world_rivers(), 0.5, river_col);
    }
    if params.show_borders {
        let border_col = params
            .border_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x64, 0x74, 0x8B, 255), 0.85));
        stroke_feature_lines(sb, world_borders(), 0.4, border_col);
    }
    if params.show_innerborders {
        let inner_col = params
            .innerborders_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x80, 0x80, 0x80, 255), 0.85));
        stroke_feature_lines(sb, world_innerborders(), 0.45, inner_col);
    }

    // 3d. World coastline strokes
    if params.show_coastlines {
        let coast_stroke = params
            .coast_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(theme.axes_edgecolor, 0.78));
        let segs = if matches!(projection, GeoProjection::Orthographic { .. })
            && !ortho_coast_strokes.is_empty()
        {
            ortho_coast_strokes
        } else {
            project_geo_coastline_strokes(projection, center_lon, false, clip)
        };
        for seg in segs {
            let pts: Vec<(f64, f64)> = seg
                .iter()
                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                .collect();
            if pts.len() >= 2 {
                sb.b2.push_solid_polyline(&pts, 0.6, coast_stroke);
            }
        }
    }

    // 3e. Graticule lines
    if params.show_graticules {
        let grat_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.24));
        let grat_lw = theme.grid_linewidth.clamp(0.45, 0.65);
        let minor_col = color_to_arr(theme.grid_color, 0.14);
        if params.show_minor_graticules.unwrap_or(true) {
            for seg in minor_graticule_lines_with_explicit(
                projection,
                center_lon,
                lon_step,
                lat_step,
                params.lon_lines,
                params.lat_lines,
                params.lonlim,
                params.latlim,
                params.boundinglat,
            ) {
                let pts: Vec<(f64, f64)> = seg
                    .iter()
                    .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                    .collect();
                if pts.len() >= 2 {
                    sb.b2.push_solid_polyline(&pts, 0.40, minor_col);
                }
            }
        }
        for seg in graticule_lines_with_explicit(
            projection,
            center_lon,
            lon_step,
            lat_step,
            params.lon_lines,
            params.lat_lines,
            params.lonlim,
            params.latlim,
            params.boundinglat,
        ) {
            let pts: Vec<(f64, f64)> = seg
                .iter()
                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                .collect();
            if pts.len() >= 2 {
                sb.b2.push_solid_polyline(&pts, grat_lw, grat_col);
            }
        }
    }

    // 3f. Projected polygon patches (e.g. choropleths)
    for patch in &ax.patches {
        if matches!(patch, PatchSpec::Polygon { .. }) {
            tessellate_geo_patch(sb, patch, geo, &mapper);
        }
    }

    // 4. Projected non-filled data series sorted by zorder
    for idx in order {
        if !is_filled_geo_grid(&ax.series[idx]) {
            tessellate_geo_series(sb, ax, &ax.series[idx], geo, &mapper)?;
        }
    }

    // 4b. Non-polygon lon/lat patches (HLine, VLine, Circle)
    for patch in &ax.patches {
        if !matches!(patch, PatchSpec::Polygon { .. }) {
            tessellate_geo_patch(sb, patch, geo, &mapper);
        }
    }

    // 5. Stroke projection boundary crisp on top
    if boundary_px.len() >= 2 {
        let geo_edge_col = ax
            .config
            .x_color
            .or(ax.config.y_color)
            .unwrap_or(theme.axes_edgecolor);
        sb.b2.push_solid_polyline(
            &boundary_px,
            theme.axes_linewidth,
            color_to_arr(geo_edge_col, 1.0),
        );
    }
    sb.flush_2d();

    // 6. Pre-solved collision-free meridian / parallel edge labels and outward tick marks
    if !al.geo_labels.is_empty() {
        let tick_len = 2.5;
        let has_tick_marks =
            theme.tick_major_width > 0.0 && al.geo_labels.iter().any(|l| l.draw_tick_mark);
        if has_tick_marks {
            sb.begin_2d(None);
            for lbl in &al.geo_labels {
                if lbl.draw_tick_mark && lbl.color.a > 0.0 {
                    let x2 = lbl.anchor_x + lbl.normal[0] * tick_len;
                    let y2 = lbl.anchor_y + lbl.normal[1] * tick_len;
                    sb.b2.push_solid_polyline(
                        &[(lbl.anchor_x, lbl.anchor_y), (x2, y2)],
                        theme.tick_major_width,
                        color_to_arr(lbl.color, 1.0),
                    );
                }
            }
            sb.flush_2d();
        }
        for lbl in &al.geo_labels {
            sb.labels.push(TextLabel {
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

    Ok(())
}
