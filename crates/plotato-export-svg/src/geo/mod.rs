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
    GeoProjection, graticule_lines_with_explicit, minor_graticule_lines_with_explicit,
    project_polyline_lonlat_shifted, projection_extent_boundary, resolve_geo_graticule_step,
    world_borders, world_coastlines, world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, Theme};
use series::render_geo_series;
use std::collections::HashSet;
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy)]
pub struct GeoRenderOptions<'a> {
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

pub fn render_axes_geo(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    opts: &GeoRenderOptions<'_>,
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
    let lon_step = resolve_geo_graticule_step(opts.lon_step, lon_span, projection);
    let lat_step = resolve_geo_graticule_step(opts.lat_step, lat_span, projection);

    // 2. Clipped map content: gridded ocean overlays, land/lakes, rivers/borders/coastlines, graticules, non-filled overlays
    let _ = writeln!(out, "<g clip-path=\"url(#{geo_clip_id})\">");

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
                opts.lonlim,
                opts.latlim,
                opts.boundinglat,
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
                opts.lonlim,
                opts.latlim,
                opts.boundinglat,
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

    // 4. Pre-solved collision-free meridian & parallel edge labels outside the curved map boundary
    if !al.geo_labels.is_empty() {
        let tick_len = 2.5;
        let tick_w = theme.tick_major_width;
        for lbl in &al.geo_labels {
            if lbl.draw_tick_mark && tick_w > 0.0 && lbl.color.a > 0.0 {
                let x2 = lbl.anchor_x + lbl.normal[0] * tick_len;
                let y2 = lbl.anchor_y + lbl.normal[1] * tick_len;
                emit_chrome(out, ChromeKind::Stroke, tick_chrome_ok, |out| {
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"",
                        lbl.anchor_x,
                        lbl.anchor_y,
                        x2,
                        y2,
                        lbl.color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", lbl.color.a);
                    out.push_str("/>\n");
                });
            }
            emit_chrome(out, ChromeKind::Text, tick_chrome_ok, |out| {
                push_text(
                    out,
                    &lbl.text,
                    lbl.x,
                    lbl.y,
                    lbl.font_size,
                    FontWeight::Normal,
                    lbl.color,
                    lbl.align,
                    lbl.rotation_deg,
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
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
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
