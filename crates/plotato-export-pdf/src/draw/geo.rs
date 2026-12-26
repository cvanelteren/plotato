//! Geographic projection framing, coastlines/land/lakes, orthographic clipping, and helpers.

use super::axes_2d::*;
use super::geo_series::*;
use super::prelude::*;
use super::primitives::*;

// ---------------------------------------------------------------------------
// Geo Projection Rendering
// ---------------------------------------------------------------------------

pub(super) struct GeoRenderConfig {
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
    pub(super) show_labels: bool,
    pub(super) show_lon_labels: Option<bool>,
    pub(super) show_lat_labels: Option<bool>,
    pub(super) dms: bool,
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

pub(super) fn has_non_meridian_seam(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Healpix { .. }
            | GeoProjection::Spilhaus
            | GeoProjection::ObliqueMercator { .. }
            | GeoProjection::TwoPointEquidistant { .. }
    )
}

pub(super) fn project_seam_safe_polygon_rings(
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

pub(super) struct OrthoBasis {
    pub(super) view_dir: [f64; 3],
    pub(super) east: [f64; 3],
    pub(super) north: [f64; 3],
}

impl OrthoBasis {
    pub(super) fn new(center_lon: f64, center_lat: f64) -> Option<Self> {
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
    pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    pub(super) fn project(&self, p: [f64; 3]) -> [f64; 2] {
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

pub(super) struct ClippedOrthoPoly {
    pub(super) fills: Vec<Vec<[f64; 2]>>,
    pub(super) arcs: Vec<Vec<[f64; 2]>>,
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

pub(super) fn point_in_poly_lonlat(lon_deg: f64, lat_deg: f64, poly: &[(f64, f64)]) -> bool {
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

pub(super) fn poly_signed_area_lonlat(poly: &[(f64, f64)]) -> f64 {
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

pub(super) fn orthographic_clip_polygon(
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

pub(super) fn orthographic_clip_polyline(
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
pub(super) fn geo_local_tangent(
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

pub(super) fn project_geo_polyline_with_speeds(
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

pub(super) fn draw_geo_stream_arrow(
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
