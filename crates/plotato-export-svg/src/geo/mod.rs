//! Map layers, graticules and labels for geographic axes.

mod fields;
mod orthographic;
mod paths;
mod series;
mod vectors;

use crate::SvgError;
use crate::util::{
    ChromeKind, DataMapper2D, adaptive_chrome_ctx, emit_chrome, push_opacity_attr, push_text,
};
pub(crate) use orthographic::globe_disc_rect;
pub use orthographic::{
    ClippedOrthoPoly, orthographic_clip_polygon, orthographic_clip_polyline, render_axes_globe_3d,
};
use paths::{
    append_land_polygon_path, append_mapped_polyline, build_closed_path, render_geo_feature_lines,
    render_geo_patch,
};
use plotato_core::{AxesSpec, FigureSpec, PatchSpec, ScaleKind, SeriesSpec};
use plotato_geo::{
    GeoProjection, geo_tick_labels, graticule_lines_shifted, project_polyline_lonlat_shifted,
    projection_extent_boundary, projection_extent_bounds, world_borders, world_coastlines,
    world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, TextAlign, Theme, estimate_text_size};
use series::render_geo_series;
use std::collections::HashSet;
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy)]
pub struct GeoRenderOptions {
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

pub fn render_axes_geo(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    opts: &GeoRenderOptions,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
) -> Result<(), SvgError> {
    let mapper = DataMapper2D {
        plot_box: al.plot_box,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };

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
    let boundary_d = build_closed_path(&boundary, &mapper);
    if boundary_d.is_empty() {
        return Ok(());
    }

    let geo_clip_id = format!("{clip_id}-geo");
    let _ = writeln!(
        out,
        "<defs><clipPath id=\"{geo_clip_id}\"><path d=\"{boundary_d}\"/></clipPath></defs>"
    );

    // 1. Ocean fill inside projection boundary (white / axes facecolor unless explicitly colored)
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let ocean = opts.ocean_color.unwrap_or(bg);
    if ocean.a > 0.0 {
        let _ = write!(
            out,
            "<path d=\"{boundary_d}\" fill=\"{}\" stroke=\"none\"",
            ocean.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", ocean.a);
        out.push_str("/>\n");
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

    // 2. Clipped map content: gridded ocean overlays, land/lakes, rivers/borders/coastlines, graticules, non-filled overlays
    let _ = writeln!(out, "<g clip-path=\"url(#{geo_clip_id})\">");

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

    let mut geo_hatch_seen: HashSet<String> = HashSet::new();

    // Filled 2D gridded overlays underneath land polygons & coastlines so continents overlay gridded ocean data
    for &idx in series_order {
        if is_filled_geo_grid(&ax.series[idx]) {
            render_geo_series(
                out,
                spec,
                &ax.series[idx],
                projection,
                center_lon,
                &mapper,
                theme,
                ax.config.hatch,
                clip_id,
                &mut geo_hatch_seen,
            )?;
        }
    }

    if opts.land_color.is_some() || opts.show_coastlines {
        let land = opts.land_color.unwrap_or_else(|| {
            if bg_lum < 0.35 {
                bg.lerp(Color::WHITE, 0.35)
            } else {
                Color::BLACK
            }
        });

        // Filled land polygons drawn above gridded overlays
        if land.a > 0.0 {
            let mut land_d = String::new();
            for poly in world_coastlines() {
                append_land_polygon_path(&mut land_d, poly, projection, center_lon, &mapper);
            }
            if !land_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{land_d}\" fill=\"{}\" stroke=\"none\"",
                    land.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", land.a);
                out.push_str("/>\n");
            }
        }
    }

    if opts.show_lakes {
        let lake_col = opts.lake_color.unwrap_or(ocean);
        if lake_col.a > 0.0 {
            let mut lake_d = String::new();
            for lake in world_lakes() {
                append_land_polygon_path(&mut lake_d, lake, projection, center_lon, &mapper);
            }
            if !lake_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{lake_d}\" fill=\"{}\" stroke=\"none\"",
                    lake_col.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", lake_col.a);
                out.push_str("/>\n");
            }
        }
    }

    if opts.show_rivers {
        let river_col = opts
            .river_color
            .unwrap_or_else(|| Color::from_rgba8(0x4a, 0x90, 0xd9, 255));
        render_geo_feature_lines(
            out,
            world_rivers(),
            projection,
            center_lon,
            &mapper,
            river_col,
            0.50,
        );
    }

    if opts.show_borders {
        let border_col = opts
            .border_color
            .unwrap_or_else(|| Color::from_rgba8(0x64, 0x74, 0x8b, 255));
        render_geo_feature_lines(
            out,
            world_borders(),
            projection,
            center_lon,
            &mapper,
            border_col,
            0.40,
        );
    }

    if opts.show_innerborders {
        let inner_col = opts
            .innerborders_color
            .unwrap_or_else(|| Color::from_rgba8(0x80, 0x80, 0x80, 255));
        render_geo_feature_lines(
            out,
            world_innerborders(),
            projection,
            center_lon,
            &mapper,
            inner_col,
            0.45,
        );
    }

    if opts.show_coastlines {
        let coast_col = opts.coast_color.unwrap_or(theme.axes_edgecolor);
        let coast_alpha = if opts.coast_color.is_some() {
            coast_col.a
        } else {
            (coast_col.a * 0.78).clamp(0.0, 1.0)
        };
        // Stroked coastlines on top of land & filled 2D fields
        if coast_alpha > 0.0 {
            let mut coast_d = String::new();
            if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                for poly in world_coastlines() {
                    let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
                    for seg in &clipped.arcs {
                        append_mapped_polyline(&mut coast_d, seg, &mapper);
                    }
                }
            } else {
                for poly in world_coastlines() {
                    let segs = project_polyline_lonlat_shifted(poly, projection, center_lon);
                    for seg in &segs {
                        append_mapped_polyline(&mut coast_d, seg, &mapper);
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
                        append_mapped_polyline(&mut coast_d, seg, &mapper);
                    }
                }
            }
            if !coast_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{coast_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.55\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    coast_col.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", coast_alpha);
                out.push_str("/>\n");
            }
        }
    }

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
            let mut minor_d = String::new();
            for seg in &minor_grat {
                append_mapped_polyline(&mut minor_d, seg, &mapper);
            }
            if !minor_d.is_empty() {
                let _ = writeln!(
                    out,
                    "<path d=\"{minor_d}\" fill=\"none\" stroke=\"{}\" stroke-opacity=\"0.14\" stroke-width=\"0.4\"/>",
                    theme.grid_color.to_svg_rgb(),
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
        let mut grat_d = String::new();
        for seg in &grat {
            append_mapped_polyline(&mut grat_d, seg, &mapper);
        }
        if !grat_d.is_empty() {
            let gcol = theme.grid_color;
            let galpha = (gcol.a * 0.24).clamp(0.05, 0.45);
            let _ = write!(
                out,
                "<path d=\"{grat_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.45\" stroke-dasharray=\"2.0,2.0\"",
                gcol.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", galpha);
            out.push_str("/>\n");
        }
    }

    // Projected polygon patches (e.g. choropleths) drawn above land/graticules and below point/line overlays
    for patch in &ax.patches {
        if matches!(patch, PatchSpec::Polygon { .. }) {
            render_geo_patch(out, patch, projection, center_lon, &mapper);
        }
    }

    // Line / scatter / quiver / barbs / streamplot / fill-between / line-contour overlays on top of coastlines
    for &idx in series_order {
        if !is_filled_geo_grid(&ax.series[idx]) {
            render_geo_series(
                out,
                spec,
                &ax.series[idx],
                projection,
                center_lon,
                &mapper,
                theme,
                ax.config.hatch,
                clip_id,
                &mut geo_hatch_seen,
            )?;
        }
    }

    // Non-polygon lon/lat patches (HLine, VLine, Circle, Arrow, etc.) on top of overlays
    for patch in &ax.patches {
        if !matches!(patch, PatchSpec::Polygon { .. }) {
            render_geo_patch(out, patch, projection, center_lon, &mapper);
        }
    }

    out.push_str("</g>\n");

    // 3. Projection boundary border on top
    let chrome_ctx = adaptive_chrome_ctx();
    let geo_explicit_ink = ax.config.x_color.is_some() || ax.config.y_color.is_some();
    let border_chrome_ok = !geo_explicit_ink
        && chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let tick_chrome_ok =
        !geo_explicit_ink && chrome_ctx.is_some() && crate::chrome::tick_ink_adaptive(theme);
    let edge_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.axes_edgecolor);
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        emit_chrome(out, ChromeKind::Stroke, border_chrome_ok, |out| {
            let _ = write!(
                out,
                "<path d=\"{boundary_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\" stroke-linejoin=\"round\"",
                edge_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", edge_col.a);
            out.push_str("/>\n");
        });
    }

    // 4. Meridian & parallel tick labels cleanly outside the map boundary
    let emit_lon_labels = opts.show_lon_labels.unwrap_or(opts.show_labels);
    let emit_lat_labels = opts.show_lat_labels.unwrap_or(opts.show_labels);
    if emit_lon_labels || emit_lat_labels {
        let ticks = geo_tick_labels(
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
            .map_point(
                0.5 * (ext_bounds.0 + ext_bounds.1),
                0.5 * (ext_bounds.2 + ext_bounds.3),
            )
            .unwrap_or_else(|| (al.plot_box.center_x(), al.plot_box.center_y()));
        let fs = (theme.tick_label_size * 0.92).max(6.5);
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
        for tick in &ticks {
            if (tick.is_lon && !emit_lon_labels) || (!tick.is_lon && !emit_lat_labels) {
                continue;
            }
            if !is_polar_rim && (tick.side == 1 || tick.side == 3) {
                continue;
            }
            let Some((sx, sy)) = mapper.map_point(tick.x, tick.y) else {
                continue;
            };
            let (tw, th) = estimate_text_size(&tick.label, fs, false);
            let (lx, ly, align) = if is_polar_rim {
                let dx = sx - map_cx;
                let dy = sy - map_cy;
                let dist = dx.hypot(dy).max(1e-6);
                let ux = dx / dist;
                let uy = dy / dist;
                let mut py = sy + uy * pad;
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
                (sx + ux * pad, py, align)
            } else if collapses_poles && tick.is_lon {
                (sx, sy + 0.5 * th + 2.0, TextAlign::Center)
            } else {
                match tick.side {
                    0 => (sx, sy + pad + 0.5 * th, TextAlign::Center),
                    1 => (sx, sy - pad - 0.5 * th, TextAlign::Center),
                    2 => (sx - pad, sy, TextAlign::Right),
                    _ => (sx + pad, sy, TextAlign::Left),
                }
            };
            let (x0, x1) = match align {
                TextAlign::Left => (lx, lx + tw),
                TextAlign::Right => (lx - tw, lx),
                TextAlign::Center => (lx - 0.5 * tw, lx + 0.5 * tw),
            };
            let (y0, y1) = (ly - 0.55 * th, ly + 0.55 * th);
            if placed_geo_labels.iter().any(|&(ox0, oy0, ox1, oy1)| {
                x0 < ox1 + 3.0 && x1 + 3.0 > ox0 && y0 < oy1 + 2.0 && y1 + 2.0 > oy0
            }) {
                continue;
            }
            placed_geo_labels.push((x0, y0, x1, y1));
            let tick_col = if tick.is_lon {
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
            emit_chrome(out, ChromeKind::Text, tick_chrome_ok, |out| {
                push_text(
                    out,
                    &tick.label,
                    lx,
                    ly,
                    fs,
                    FontWeight::Normal,
                    tick_col,
                    align,
                    0.0,
                );
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn country_choropleth_renders_projected_polygons_on_geo_axes() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = plotato_core::AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: false,
            show_graticules: true,
            show_borders: false,
            show_rivers: false,
            ocean_color: None,
            land_color: None,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };
        let theme = Theme::default();
        let cfg = plotato_core::ChoroplethConfig::default();
        plotato_core::apply_country_choropleth(
            &mut fig.axes[0],
            &[("USA", 1.0), ("FRA", 2.0), ("JPN", 3.0)],
            &cfg,
            &theme,
        )
        .unwrap();

        let svg = crate::render_svg(&fig).unwrap();
        assert!(!svg.contains("NaN"));
        assert!(svg.contains("#e4e0d8"), "expected missing country fill");
        assert!(svg.contains("#440154"), "expected low Viridis fill");
        assert!(svg.contains("#fde725"), "expected high Viridis fill");
    }
}
