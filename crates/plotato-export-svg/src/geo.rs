use crate::SvgError;
use crate::hatch::{resolve_hatch, resolve_hatch_color};
use crate::markers::push_marker;
use crate::series2d::clip_tri_to_band;
use crate::util::{DataMapper2D, push_dash_attr, push_opacity_attr, push_text, resolve_vmin_vmax};
use plotato_core::{
    AxesSpec, Camera3D, ColorNorm, ColorbarExtend, FigureSpec, PatchSpec, ScaleKind, SeriesSpec,
    compute_contours, compute_hexbin, compute_streamlines, compute_tricontours,
    delaunay_triangulate,
};
use plotato_geo::{
    GeoProjection, geo_tick_labels, graticule_lines, graticule_lines_shifted, lonlat_to_sphere3d,
    project_lonlat_shifted, project_polyline_lonlat_shifted, projection_bounds,
    projection_extent_boundary, projection_extent_bounds, world_borders, world_coastlines,
    world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, estimate_text_size,
};
use std::collections::HashSet;
use std::f64::consts::TAU;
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
    let edge_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.axes_edgecolor);
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        let _ = write!(
            out,
            "<path d=\"{boundary_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\" stroke-linejoin=\"round\"",
            edge_col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", edge_col.a);
        out.push_str("/>\n");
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
        }
    }

    Ok(())
}

fn build_closed_path(pts: &[[f64; 2]], mapper: &DataMapper2D<'_>) -> String {
    let mut d = String::new();
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                let _ = write!(d, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(d, " L {sx:.2} {sy:.2}");
            }
        }
    }
    if started {
        d.push_str(" Z");
    }
    d
}

fn append_mapped_polyline(out: &mut String, pts: &[[f64; 2]], mapper: &DataMapper2D<'_>) {
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
        } else {
            started = false;
        }
    }
}

fn clip_poly_lon_ge(poly: &[(f64, f64)], lo: f64) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let a_in = a.0 >= lo;
        let b_in = b.0 >= lo;
        if a_in != b_in {
            let denom = b.0 - a.0;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((lo - a.0) / denom).clamp(0.0, 1.0)
            };
            out.push((lo, a.1 + t * (b.1 - a.1)));
        }
        if b_in {
            out.push(b);
        }
    }
    out
}

fn clip_poly_lon_le(poly: &[(f64, f64)], hi: f64) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let a_in = a.0 <= hi;
        let b_in = b.0 <= hi;
        if a_in != b_in {
            let denom = b.0 - a.0;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((hi - a.0) / denom).clamp(0.0, 1.0)
            };
            out.push((hi, a.1 + t * (b.1 - a.1)));
        }
        if b_in {
            out.push(b);
        }
    }
    out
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

fn append_land_polygon_path(
    out: &mut String,
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if poly.len() < 3 {
        return;
    }

    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
        for ring in &clipped.fills {
            append_closed_ring(out, ring, mapper);
        }
        return;
    }

    if has_non_meridian_seam(projection) {
        for ring in project_seam_safe_polygon_rings(poly, projection, center_lon) {
            append_closed_ring(out, &ring, mapper);
        }
        return;
    }

    let eff_clon = projection.effective_center_lon(center_lon);
    if eff_clon.abs() > 1e-6 && !projection.is_polar() {
        let mut n = poly.len();
        if n >= 2
            && (poly[0].0 - poly[n - 1].0).abs() < 1e-9
            && (poly[0].1 - poly[n - 1].1).abs() < 1e-9
        {
            n -= 1;
        }
        if n < 3 {
            return;
        }
        let shifted: Vec<(f64, f64)> = poly[..n]
            .iter()
            .map(|&(lon, lat)| (lon - eff_clon, lat))
            .collect();
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        for &(lon, _) in &shifted {
            min_lon = min_lon.min(lon);
            max_lon = max_lon.max(lon);
        }
        for k in -1..=1 {
            let band_lo = (k as f64) * 360.0 - 180.0;
            let band_hi = (k as f64) * 360.0 + 180.0;
            if max_lon < band_lo - 1e-9 || min_lon > band_hi + 1e-9 {
                continue;
            }
            let clipped = clip_poly_lon_le(&clip_poly_lon_ge(&shifted, band_lo), band_hi);
            if clipped.len() < 3 {
                continue;
            }
            let mut ring = Vec::with_capacity(clipped.len());
            for &(slon, lat) in &clipped {
                let local = (slon - (k as f64) * 360.0).clamp(-179.999999, 179.999999);
                if let Some(p) =
                    project_lonlat_shifted(local + eff_clon, lat, projection, center_lon)
                {
                    ring.push(p);
                }
            }
            if ring.len() >= 3 {
                append_closed_ring(out, &ring, mapper);
            }
        }
        return;
    }

    // Standard unshifted or polar projection: project all vertices directly in loop order.
    let mut started = false;
    let mut count = 0usize;
    for &(lon, lat) in poly {
        if let Some([px, py]) = project_lonlat_shifted(lon, lat, projection, center_lon)
            && let Some((sx, sy)) = mapper.map_point(px, py)
        {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
            count += 1;
        }
    }
    if started && count >= 3 {
        out.push_str(" Z");
    }
}

fn append_closed_ring(out: &mut String, ring: &[[f64; 2]], mapper: &DataMapper2D<'_>) {
    if ring.len() < 3 {
        return;
    }
    let mut started = false;
    let mut count = 0usize;
    for &[px, py] in ring {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
            count += 1;
        }
    }
    if started && count >= 3 {
        out.push_str(" Z");
    }
}

fn render_geo_patch(
    out: &mut String,
    patch: &PatchSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    match patch {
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
            let lonlat: Vec<(f64, f64)> = points.iter().map(|&[lon, lat]| (lon, lat)).collect();
            let mut d = String::new();
            append_land_polygon_path(&mut d, &lonlat, projection, center_lon, mapper);
            if d.is_empty() {
                return;
            }
            let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
            let _ = write!(out, "<path d=\"{d}\"");
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if let Some(ec) = edgecolor
                && *edgewidth > 0.0
            {
                let sa = (ec.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                }
            }
            out.push_str("/>\n");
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
            if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || *radius <= 0.0 {
                return;
            }
            let n_seg = 48usize;
            let lonlat: Vec<(f64, f64)> = (0..n_seg)
                .map(|k| {
                    let a = TAU * k as f64 / n_seg as f64;
                    (
                        cx + radius * a.cos(),
                        (cy + radius * a.sin()).clamp(-89.9, 89.9),
                    )
                })
                .collect();
            let mut d = String::new();
            append_land_polygon_path(&mut d, &lonlat, projection, center_lon, mapper);
            if d.is_empty() {
                return;
            }
            let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
            let _ = write!(out, "<path d=\"{d}\"");
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if let Some(ec) = edgecolor
                && *edgewidth > 0.0
            {
                let sa = (ec.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                }
            }
            out.push_str("/>\n");
        }
        PatchSpec::HLine {
            y,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if *linewidth <= 0.0 || sa <= 0.0 || *linestyle == LineStyle::None {
                return;
            }
            let pts: Vec<(f64, f64)> = (-180..=180)
                .step_by(4)
                .map(|lon| (lon as f64, *y))
                .collect();
            let mut d = String::new();
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                append_mapped_polyline(&mut d, &seg, mapper);
            }
            if !d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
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
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if *linewidth <= 0.0 || sa <= 0.0 || *linestyle == LineStyle::None {
                return;
            }
            let pts: Vec<(f64, f64)> = (-85..=85).step_by(3).map(|lat| (*x, lat as f64)).collect();
            let mut d = String::new();
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                append_mapped_polyline(&mut d, &seg, mapper);
            }
            if !d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
        }
        _ => {}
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

/// Exact front-hemisphere clip of a spherical `(lon_deg, lat_deg)` polygon under Orthographic
/// projection, closing horizon crossings smoothly along the circular limb inside land.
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
            // Skip artificial pole-cut segments in Antarctica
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

    let mut even_score = 0.0_f64;
    let mut odd_score = 0.0_f64;
    for idx in 0..k2 {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let d_ccw = if idx + 1 < k2 {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        if d_ccw <= 1e-12 {
            continue;
        }
        let mut hits = 0usize;
        for &frac in &[0.25_f64, 0.50, 0.75] {
            let mid = angles[u] + frac * d_ccw;
            let (mlon, mlat) = basis.inverse_horizon_lonlat(mid.cos(), mid.sin());
            if point_in_single_poly(mlon, mlat, poly) {
                hits += 1;
            }
        }
        if hits > 0 {
            let w = (hits as f64 / 3.0) * d_ccw;
            if idx % 2 == 0 {
                even_score += w;
            } else {
                odd_score += w;
            }
        }
    }

    let start_parity = if m == 1 && (even_score - odd_score).abs() < 1e-12 {
        let d0 = (angles[sorted[1]] - angles[sorted[0]]).max(0.0);
        let d1 = (TAU - d0).max(0.0);
        if d0 <= d1 { 0 } else { 1 }
    } else if even_score >= odd_score {
        0
    } else {
        1
    };

    let mut partner = vec![(0usize, 0.0_f64); k2];
    for idx in (start_parity..k2).step_by(2) {
        let next_idx = (idx + 1) % k2;
        let u = sorted[idx];
        let v = sorted[next_idx];
        let d_ccw = if next_idx > idx {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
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

#[allow(clippy::too_many_arguments)]
fn render_geo_series(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    clip_id: &str,
    geo_hatch_seen: &mut HashSet<String>,
) -> Result<(), SvgError> {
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
            let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
            let has_custom_dash = dash_pattern
                .as_ref()
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            if (*linestyle != LineStyle::None || has_custom_dash)
                && *linewidth > 0.0
                && eff_alpha > 0.0
            {
                let pts: Vec<(f64, f64)> =
                    x[..n].iter().copied().zip(y[..n].iter().copied()).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pts, projection, center_lon)
                };
                let mut path_d = String::new();
                for seg in &segs {
                    append_mapped_polyline(&mut path_d, seg, mapper);
                }
                if !path_d.is_empty() {
                    let linecap = capstyle.map_or(
                        if has_custom_dash { "butt" } else { "round" },
                        plotato_style::LineCap::as_svg_str,
                    );
                    let _ = write!(
                        out,
                        "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"{linecap}\" stroke-linejoin=\"round\"",
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", eff_alpha);
                    crate::util::push_custom_dash_attr(
                        out,
                        *linestyle,
                        *linewidth,
                        dash_pattern.as_deref(),
                        *dash_offset,
                    );
                    out.push_str("/>\n");
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let mfc = markerfacecolor.unwrap_or(*color);
                let mec = *markeredgecolor;
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
                for i in 0..n {
                    if let Some([px, py]) =
                        project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        && let Some((sx, sy)) = mapper.map_point(px, py)
                    {
                        push_marker(out, *marker, sx, sy, *markersize, mfc, mec, mew, *alpha);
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
            if *marker == MarkerShape::None {
                return Ok(());
            }
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                let cmap =
                    spec.resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cmap, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            for i in 0..n {
                let Some([px, py]) = project_lonlat_shifted(x[i], y[i], projection, center_lon)
                else {
                    continue;
                };
                let Some((sx, sy)) = mapper.map_point(px, py) else {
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
                let diam = area.sqrt();
                let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cmap.sample(mapper.color_norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                push_marker(
                    out, *marker, sx, sy, diam, pt_col, *edgecolor, *edgewidth, *alpha,
                );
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
            render_geo_quiver(
                out,
                x,
                y,
                u,
                v,
                *color,
                *scale,
                *linewidth,
                *head_length,
                *head_width,
                *alpha,
                projection,
                center_lon,
                mapper,
            );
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
            render_geo_quadmesh(
                out, spec, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, *alpha,
                projection, center_lon, mapper,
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
            render_geo_image(
                out,
                spec,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                *origin_lower,
                *alpha,
                projection,
                center_lon,
                mapper,
            )?;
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
            crate::series2d::render_geo_raster(
                out,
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
            alpha,
            ..
        } => {
            render_geo_contour(
                out, spec, x, y, z, *nrows, *ncols, levels, *filled, *extend, colormap, *vmin,
                *vmax, *linewidth, *alpha, projection, center_lon, mapper,
            )?;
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
            render_geo_barbs(
                out, x, y, u, v, *color, *length_pt, *linewidth, *alpha, projection, center_lon,
                mapper,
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
            render_geo_streamplot(
                out,
                spec,
                x,
                y,
                u,
                v,
                *nrows,
                *ncols,
                *density,
                *color,
                colormap.as_deref(),
                *linewidth,
                *arrow_size,
                *alpha,
                projection,
                center_lon,
                mapper,
                theme,
            )?;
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
            render_geo_fill_between(
                out,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                resolve_hatch(*hatch, ax_hatch),
                projection,
                center_lon,
                mapper,
                theme,
                clip_id,
                geo_hatch_seen,
            );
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
            render_geo_tricontour(
                out,
                spec,
                x,
                y,
                z,
                triangles.as_deref(),
                levels,
                *filled,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                *alpha,
                projection,
                center_lon,
                mapper,
            )?;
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
            render_geo_tricolor(
                out,
                spec,
                x,
                y,
                z,
                triangles.as_deref(),
                colormap,
                *vmin,
                *vmax,
                *edgecolor,
                *edgewidth,
                *alpha,
                projection,
                center_lon,
                mapper,
            )?;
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
            render_geo_hexbin(
                out, spec, x, y, *gridsize, colormap, *vmin, *vmax, norm, *alpha, projection,
                center_lon, mapper,
            )?;
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_quadmesh(
    out: &mut String,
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
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0
        || ncols == 0
        || x_edges.len() != ncols + 1
        || y_edges.len() != nrows + 1
        || z.len() != nrows * ncols
    {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    out.push_str("<g shape-rendering=\"crispEdges\">\n");
    for r in 0..nrows {
        for c in 0..ncols {
            let val = z[r * ncols + c];
            if !val.is_finite() {
                continue;
            }
            let Some(p0) = project_lonlat_shifted(x_edges[c], y_edges[r], projection, center_lon)
            else {
                continue;
            };
            let Some(p1) =
                project_lonlat_shifted(x_edges[c + 1], y_edges[r], projection, center_lon)
            else {
                continue;
            };
            let Some(p2) =
                project_lonlat_shifted(x_edges[c + 1], y_edges[r + 1], projection, center_lon)
            else {
                continue;
            };
            let Some(p3) =
                project_lonlat_shifted(x_edges[c], y_edges[r + 1], projection, center_lon)
            else {
                continue;
            };
            let min_px = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
            let max_px = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
            if max_px - min_px > jump_x {
                continue;
            }
            let min_py = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
            let max_py = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
            if max_py - min_py > jump_y {
                continue;
            }
            let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                mapper.map_point(p0[0], p0[1]),
                mapper.map_point(p1[0], p1[1]),
                mapper.map_point(p2[0], p2[1]),
                mapper.map_point(p3[0], p3[1]),
            ) else {
                continue;
            };
            let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
            let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let rgb = col.to_svg_rgb();
            let _ = write!(
                out,
                "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
                s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            let _ = write!(out, " stroke=\"{rgb}\" stroke-width=\"0.25\"");
            push_opacity_attr(out, "stroke-opacity", fill_alpha);
            out.push_str("/>\n");
        }
    }
    out.push_str("</g>\n");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_image(
    out: &mut String,
    spec: &FigureSpec,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    origin_lower: bool,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0 || ncols == 0 || data.len() != nrows * ncols {
        return Ok(());
    }
    let [xmin, xmax, ymin, ymax] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
    let x_edges: Vec<f64> = (0..=ncols)
        .map(|c| xmin + (xmax - xmin) * (c as f64 / ncols as f64))
        .collect();
    let y_edges: Vec<f64> = (0..=nrows)
        .map(|r| ymin + (ymax - ymin) * (r as f64 / nrows as f64))
        .collect();
    let z_oriented: Vec<f64> = if origin_lower {
        data.to_vec()
    } else {
        let mut flipped = Vec::with_capacity(data.len());
        for r in 0..nrows {
            let src_r = nrows - 1 - r;
            flipped.extend_from_slice(&data[src_r * ncols..(src_r + 1) * ncols]);
        }
        flipped
    };
    render_geo_quadmesh(
        out,
        spec,
        &x_edges,
        &y_edges,
        &z_oriented,
        nrows,
        ncols,
        colormap,
        vmin,
        vmax,
        alpha,
        projection,
        center_lon,
        mapper,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_geo_contour(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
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

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_inner = resolved_levels.len().saturating_sub(1);
        if n_inner == 0 {
            return Ok(());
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
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, hi_sentinel, cmap.sample(1.0)));
        }

        let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
        let jump_x = 0.45 * (xmax_p - xmin_p);
        let jump_y = 0.45 * (ymax_p - ymin_p);
        let mut band_paths = vec![String::new(); bands.len()];
        let last_band_idx = bands.len() - 1;

        let get_pt = |r: usize, c: usize| -> ([f64; 2], f64) {
            let v = z[r * ncols + c];
            if is_1d {
                ([x[c], y[r]], v)
            } else {
                let idx = r * ncols + c;
                ([x[idx], y[idx]], v)
            }
        };

        for r in 0..(nrows - 1) {
            for c in 0..(ncols - 1) {
                let (p0, v0) = get_pt(r, c);
                let (p1, v1) = get_pt(r, c + 1);
                let (p2, v2) = get_pt(r + 1, c + 1);
                let (p3, v3) = get_pt(r + 1, c);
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
                        let poly = clip_tri_to_band(tri, blo, bhi);
                        if poly.len() < 3 {
                            continue;
                        }
                        let mut proj_pts = Vec::with_capacity(poly.len());
                        let mut min_px = f64::INFINITY;
                        let mut max_px = f64::NEG_INFINITY;
                        let mut min_py = f64::INFINITY;
                        let mut max_py = f64::NEG_INFINITY;
                        let mut all_ok = true;
                        for &(lon, lat) in &poly {
                            if let Some([px, py]) =
                                project_lonlat_shifted(lon, lat, projection, center_lon)
                            {
                                min_px = min_px.min(px);
                                max_px = max_px.max(px);
                                min_py = min_py.min(py);
                                max_py = max_py.max(py);
                                proj_pts.push((px, py));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if !all_ok || max_px - min_px > jump_x || max_py - min_py > jump_y {
                            continue;
                        }
                        let mut mapped = Vec::with_capacity(proj_pts.len());
                        for &(px, py) in &proj_pts {
                            if let Some(mp) = mapper.map_point(px, py) {
                                mapped.push(mp);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if !all_ok || mapped.len() < 3 {
                            continue;
                        }
                        let path = &mut band_paths[b];
                        if !path.is_empty() {
                            path.push(' ');
                        }
                        let _ = write!(path, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                        for &(mx, my) in &mapped[1..] {
                            let _ = write!(path, " L {mx:.2} {my:.2}");
                        }
                        path.push_str(" Z");
                    }
                }
            }
        }

        for ((_, _, col), path_d) in bands.into_iter().zip(band_paths) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str("/>\n");
        }
    } else {
        let contour_levels = compute_contours(x, y, z, nrows, ncols, &resolved_levels);
        let lw = linewidth.max(0.5);
        for cl in contour_levels {
            let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
            let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for poly in &cl.polylines {
                let pts: Vec<(f64, f64)> = poly.iter().map(|&[px, py]| (px, py)).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pts, projection, center_lon)
                };
                for seg in &segs {
                    append_mapped_polyline(&mut path_d, seg, mapper);
                }
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    col.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                out.push_str("/>\n");
            }
        }
    }

    Ok(())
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
) -> ((f64, f64), (f64, f64)) {
    let eps = 0.05;
    let dl = if lon + eps > 180.0 { -eps } else { eps };
    let da = if lat + eps > 89.5 { -eps } else { eps };
    let ex_dir = project_lonlat_shifted(lon + dl, lat, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = dl.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((1.0, 0.0));
    let ny_dir = project_lonlat_shifted(lon, lat + da, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = da.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((0.0, -1.0));
    (ex_dir, ny_dir)
}

#[allow(clippy::too_many_arguments)]
fn render_geo_quiver(
    out: &mut String,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt = (mapper.plot_box.width.min(mapper.plot_box.height)
        / ((n as f64).sqrt().max(2.0) * 1.4))
        .clamp(10.0, 26.0);
    let lw = linewidth.max(0.6);

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((sx, sy)) = mapper.map_point(p0x, p0y) else {
            continue;
        };

        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some([p1x, p1y]) =
                project_lonlat_shifted(lon[i] + u[i] * s, lat[i] + v[i] * s, projection, center_lon)
                && let Some((ex, ey)) = mapper.map_point(p1x, p1y)
            {
                (ex, ey)
            } else {
                continue;
            }
        } else {
            let (ex_dir, ny_dir) =
                geo_local_tangent(lon[i], lat[i], sx, sy, projection, center_lon, mapper);

            let factor = target_max_pt / max_mag;
            let vec_x = (u[i] * ex_dir.0 + v[i] * ny_dir.0) * factor;
            let vec_y = (u[i] * ex_dir.1 + v[i] * ny_dir.1) * factor;
            (sx + vec_x, sy + vec_y)
        };

        let dx = tx - sx;
        let dy = ty - sy;
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let perp_x = -uy;
        let perp_y = ux;
        let hl = head_length.max(1.5).min(len * 0.65);
        let hw = 0.5 * head_width.max(1.0);
        let shaft_x = tx - ux * hl;
        let shaft_y = ty - uy * hl;

        let _ = write!(
            out,
            "<line x1=\"{sx:.2}\" y1=\"{sy:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", eff_alpha);
        out.push_str("/>\n");

        let bx1 = shaft_x + perp_x * hw;
        let by1 = shaft_y + perp_y * hw;
        let bx2 = shaft_x - perp_x * hw;
        let by2 = shaft_y - perp_y * hw;
        let _ = write!(
            out,
            "<polygon points=\"{tx:.2},{ty:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", eff_alpha);
        out.push_str("/>\n");
    }
}

#[allow(clippy::too_many_arguments)]
fn push_geo_simple_line(
    out: &mut String,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    color: Color,
    width: f64,
    alpha: f32,
) {
    if alpha <= 0.0 || !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
        return;
    }
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", alpha);
    out.push_str("/>\n");
}

fn ensure_geo_hatch_pattern(
    out: &mut String,
    clip_id: &str,
    seen: &mut HashSet<String>,
    hatch: HatchPattern,
    color: Color,
    alpha: f32,
) -> Option<String> {
    if hatch.is_none() {
        return None;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return None;
    }
    let slug = match hatch {
        HatchPattern::None => return None,
        HatchPattern::Slash => "slash",
        HatchPattern::BackSlash => "backslash",
        HatchPattern::Cross => "cross",
        HatchPattern::Plus => "plus",
        HatchPattern::Horizontal => "horiz",
        HatchPattern::Vertical => "vert",
        HatchPattern::Dots => "dots",
    };
    let [r8, g8, b8, _] = color.to_rgba8();
    let a8 = (eff_alpha * 255.0).round() as u8;
    let id = format!("{clip_id}-gh-{slug}-{r8:02x}{g8:02x}{b8:02x}-{a8:02x}");

    if seen.insert(id.clone()) {
        let rgb = color.to_svg_rgb();
        let opacity_attr = if eff_alpha < 0.999 {
            format!(" stroke-opacity=\"{eff_alpha:.3}\"")
        } else {
            String::new()
        };
        let fill_opacity_attr = if eff_alpha < 0.999 {
            format!(" fill-opacity=\"{eff_alpha:.3}\"")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "<defs><pattern id=\"{id}\" width=\"6.00\" height=\"6.00\" patternUnits=\"userSpaceOnUse\">"
        );
        match hatch {
            HatchPattern::None => {}
            HatchPattern::Slash => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::BackSlash => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Cross => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50 M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Horizontal => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 0.00,3.00 L 6.00,3.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Vertical => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Plus => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 0.00,3.00 L 6.00,3.00 M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Dots => {
                let _ = writeln!(
                    out,
                    "  <circle cx=\"1.50\" cy=\"1.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/><circle cx=\"4.50\" cy=\"4.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/>"
                );
            }
        }
        out.push_str("</pattern></defs>\n");
    }

    Some(id)
}

#[allow(clippy::too_many_arguments)]
fn render_geo_barbs(
    out: &mut String,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let len_pt = length_pt.max(6.0);
    let lw = linewidth.max(0.5);
    let rgb = color.to_svg_rgb();

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((px, py)) = mapper.map_point(p0x, p0y) else {
            continue;
        };

        let speed = u[i].hypot(v[i]);
        if !speed.is_finite() {
            continue;
        }
        let units = (speed / 5.0).round().clamp(0.0, 200.0) as usize;

        if units == 0 {
            let r = (len_pt * 0.16).clamp(1.8, 3.5);
            let _ = write!(
                out,
                "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{r:.2}\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"{lw:.2}\""
            );
            push_opacity_attr(out, "stroke-opacity", eff_alpha);
            out.push_str("/>\n");
            continue;
        }

        let (ex_dir, ny_dir) =
            geo_local_tangent(lon[i], lat[i], px, py, projection, center_lon, mapper);
        let wx = u[i] * ex_dir.0 + v[i] * ny_dir.0;
        let wy = u[i] * ex_dir.1 + v[i] * ny_dir.1;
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
        push_geo_simple_line(out, px, py, tip_x, tip_y, color, lw, eff_alpha);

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
            let b1x = px + sx * cursor;
            let b1y = py + sy * cursor;
            let b2x = px + sx * pos2;
            let b2y = py + sy * pos2;
            let apx = b1x + sx * slant + bx_dir * barb_len;
            let apy = b1y + sy * slant + by_dir * barb_len;
            let _ = write!(
                out,
                "<polygon points=\"{b1x:.2},{b1y:.2} {b2x:.2},{b2y:.2} {apx:.2},{apy:.2}\" fill=\"{rgb}\""
            );
            push_opacity_attr(out, "fill-opacity", eff_alpha);
            out.push_str("/>\n");
            cursor = (pos2 - 0.3 * unit_step).max(0.0);
        }

        for _ in 0..n10 {
            let bx = px + sx * cursor;
            let by = py + sy * cursor;
            let fx = bx + sx * slant + bx_dir * barb_len;
            let fy = by + sy * slant + by_dir * barb_len;
            push_geo_simple_line(out, bx, by, fx, fy, color, lw, eff_alpha);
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
            push_geo_simple_line(out, bx, by, fx, fy, color, lw, eff_alpha);
        }
    }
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
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);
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

#[allow(clippy::too_many_arguments)]
fn emit_geo_stream_arrow(
    out: &mut String,
    mapped: &[(f64, f64)],
    head_len: f64,
    head_hw: f64,
    col: Color,
    alpha: f32,
) {
    if mapped.len() < 2 {
        return;
    }
    let mid = mapped.len() / 2;
    let (ax, ay) = mapped[mid];
    let prev = mapped[mid.saturating_sub(1)];
    let next = mapped[(mid + 1).min(mapped.len() - 1)];
    let dx = next.0 - prev.0;
    let dy = next.1 - prev.1;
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
    let tip_x = ax + 0.5 * head_len * ux;
    let tip_y = ay + 0.5 * head_len * uy;
    let base_x = ax - 0.5 * head_len * ux;
    let base_y = ay - 0.5 * head_len * uy;
    let bx1 = base_x + perp_x * head_hw;
    let by1 = base_y + perp_y * head_hw;
    let bx2 = base_x - perp_x * head_hw;
    let by2 = base_y - perp_y * head_hw;
    let _ = write!(
        out,
        "<polygon points=\"{tip_x:.2},{tip_y:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
        col.to_svg_rgb()
    );
    push_opacity_attr(out, "fill-opacity", fa);
    out.push_str("/>\n");
}

#[allow(clippy::too_many_arguments)]
fn render_geo_streamplot(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
    color: Option<Color>,
    colormap: Option<&str>,
    linewidth: f64,
    arrow_size: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), SvgError> {
    let streams = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streams.is_empty() {
        return Ok(());
    }
    let cmap = match colormap {
        Some(name) => Some(spec.resolve_colormap(name)?),
        None => None,
    };
    let (smin, smax) = if cmap.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for st in &streams {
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
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;

    for st in &streams {
        if st.points.len() < 2 {
            continue;
        }
        if let Some(ref cm) = cmap {
            let proj_segs =
                project_geo_polyline_with_speeds(&st.points, &st.speeds, projection, center_lon);
            for seg in proj_segs {
                let mut mapped: Vec<(f64, f64, f64)> = Vec::with_capacity(seg.len());
                for (p, sp) in seg {
                    if let Some((mx, my)) = mapper.map_point(p[0], p[1]) {
                        mapped.push((mx, my, sp));
                    }
                }
                if mapped.len() < 2 {
                    continue;
                }
                for w in mapped.windows(2) {
                    let sp = 0.5 * (w[0].2 + w[1].2);
                    let col = cm.sample(mapper.color_norm.normalize(sp, smin, smax));
                    let sa = (col.a * alpha).clamp(0.0, 1.0);
                    push_geo_simple_line(out, w[0].0, w[0].1, w[1].0, w[1].1, col, lw, sa);
                }
                if arrow_size > 0.0 {
                    let mid = mapped.len() / 2;
                    let acol = cm.sample(mapper.color_norm.normalize(mapped[mid].2, smin, smax));
                    let pts_xy: Vec<(f64, f64)> =
                        mapped.iter().map(|&(mx, my, _)| (mx, my)).collect();
                    emit_geo_stream_arrow(out, &pts_xy, head_len, head_hw, acol, alpha);
                }
            }
        } else {
            let pts: Vec<(f64, f64)> = st.points.iter().map(|&[px, py]| (px, py)).collect();
            let proj_segs = if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
            } else {
                project_polyline_lonlat_shifted(&pts, projection, center_lon)
            };
            let sa = (base_col.a * alpha).clamp(0.0, 1.0);
            for seg in proj_segs {
                let mut mapped: Vec<(f64, f64)> = Vec::with_capacity(seg.len());
                for &[px, py] in &seg {
                    if let Some(mp) = mapper.map_point(px, py) {
                        mapped.push(mp);
                    }
                }
                if mapped.len() < 2 {
                    continue;
                }
                if sa > 0.0 {
                    let mut path_d = String::new();
                    let _ = write!(path_d, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                    for &(mx, my) in &mapped[1..] {
                        let _ = write!(path_d, " L {mx:.2} {my:.2}");
                    }
                    let _ = write!(
                        out,
                        "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                        base_col.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                    out.push_str("/>\n");
                }
                if arrow_size > 0.0 {
                    emit_geo_stream_arrow(out, &mapped, head_len, head_hw, base_col, alpha);
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_fill_between(
    out: &mut String,
    lon: &[f64],
    lat1: &[f64],
    lat2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    clip_id: &str,
    geo_hatch_seen: &mut HashSet<String>,
) {
    let n = lon.len().min(lat1.len()).min(lat2.len());
    if n < 2 {
        return;
    }

    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = ensure_geo_hatch_pattern(out, clip_id, geo_hatch_seen, hatch, hatch_col, alpha);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();
    let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

    let flush_run = |out: &mut String, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            let mut path_d = String::new();
            let _ = write!(path_d, "M {:.2} {:.2}", top[0].0, top[0].1);
            for &(px, py) in &top[1..] {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            for &(px, py) in bot.iter().rev() {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            path_d.push_str(" Z");

            if let Some(pat_id) = hatch_id.as_deref() {
                if fill_alpha > 0.0 {
                    let _ = write!(out, "<path d=\"{path_d}\" fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    out.push_str(" stroke=\"none\"/>\n");
                }
                let _ = write!(out, "<path d=\"{path_d}\" fill=\"url(#{pat_id})\"");
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let sa = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            } else {
                let _ = write!(out, "<path d=\"{path_d}\"");
                if fill_alpha > 0.0 {
                    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                } else {
                    out.push_str(" fill=\"none\"");
                }
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let sa = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        let Some(p1) = project_lonlat_shifted(lon[i], lat1[i], projection, center_lon) else {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        let Some(p2) = project_lonlat_shifted(lon[i], lat2[i], projection, center_lon) else {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if (p1[0] - p2[0]).abs() > jump_x || (p1[1] - p2[1]).abs() > jump_y {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        }
        let (Some(s1), Some(s2)) = (
            mapper.map_point(p1[0], p1[1]),
            mapper.map_point(p2[0], p2[1]),
        ) else {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if let Some((prev1, prev2)) = prev_proj
            && ((p1[0] - prev1[0]).abs() > jump_x
                || (p1[1] - prev1[1]).abs() > jump_y
                || (p2[0] - prev2[0]).abs() > jump_x
                || (p2[1] - prev2[1]).abs() > jump_y)
        {
            flush_run(out, &mut run_top, &mut run_bot);
        }
        run_top.push(s1);
        run_bot.push(s2);
        prev_proj = Some((p1, p2));
    }
    flush_run(out, &mut run_top, &mut run_bot);
}

#[allow(clippy::too_many_arguments)]
fn render_geo_tricontour(
    out: &mut String,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);
    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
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

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    if filled {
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
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            bands.push((blo, bhi, col));
        }
        bands.push((last, hi_sentinel, cmap.sample(1.0)));

        let mut band_paths = vec![String::new(); bands.len()];
        let last_band_idx = bands.len() - 1;

        for &[i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let (v0, v1, v2) = (z[u0], z[u1], z[u2]);
            let (p0, p1, p2) = ([lon[u0], lat[u0]], [lon[u1], lat[u1]], [lon[u2], lat[u2]]);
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
            if t_max_px - t_min_px > jump_x || t_max_py - t_min_py > jump_y {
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
                let poly = clip_tri_to_band(&tri, blo, bhi);
                if poly.len() < 3 {
                    continue;
                }
                let mut proj_pts = Vec::with_capacity(poly.len());
                let mut min_px = f64::INFINITY;
                let mut max_px = f64::NEG_INFINITY;
                let mut min_py = f64::INFINITY;
                let mut max_py = f64::NEG_INFINITY;
                let mut all_ok = true;
                for &(plon, plat) in &poly {
                    if let Some([px, py]) =
                        project_lonlat_shifted(plon, plat, projection, center_lon)
                    {
                        min_px = min_px.min(px);
                        max_px = max_px.max(px);
                        min_py = min_py.min(py);
                        max_py = max_py.max(py);
                        proj_pts.push((px, py));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok || max_px - min_px > jump_x || max_py - min_py > jump_y {
                    continue;
                }
                let mut mapped = Vec::with_capacity(proj_pts.len());
                for &(px, py) in &proj_pts {
                    if let Some(mp) = mapper.map_point(px, py) {
                        mapped.push(mp);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok || mapped.len() < 3 {
                    continue;
                }
                let path = &mut band_paths[b];
                if !path.is_empty() {
                    path.push(' ');
                }
                let _ = write!(path, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                for &(mx, my) in &mapped[1..] {
                    let _ = write!(path, " L {mx:.2} {my:.2}");
                }
                path.push_str(" Z");
            }
        }

        for ((_, _, col), path_d) in bands.into_iter().zip(band_paths) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str("/>\n");
        }
    } else {
        let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
        for &[i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            if !z[u0].is_finite() || !z[u1].is_finite() || !z[u2].is_finite() {
                continue;
            }
            if let (Some(q0), Some(q1), Some(q2)) = (
                project_lonlat_shifted(lon[u0], lat[u0], projection, center_lon),
                project_lonlat_shifted(lon[u1], lat[u1], projection, center_lon),
                project_lonlat_shifted(lon[u2], lat[u2], projection, center_lon),
            ) {
                let min_px = q0[0].min(q1[0]).min(q2[0]);
                let max_px = q0[0].max(q1[0]).max(q2[0]);
                let min_py = q0[1].min(q1[1]).min(q2[1]);
                let max_py = q0[1].max(q1[1]).max(q2[1]);
                if max_px - min_px > jump_x || max_py - min_py > jump_y {
                    continue;
                }
            }
            valid_tris.push([i0, i1, i2]);
        }

        let contour_levels =
            compute_tricontours(&lon[..n], &lat[..n], &z[..n], &valid_tris, &resolved_levels);
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        for cl in contour_levels {
            let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
            let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for poly in &cl.polylines {
                let pts: Vec<(f64, f64)> = poly.iter().map(|&[px, py]| (px, py)).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pts, projection, center_lon)
                };
                for seg in &segs {
                    append_mapped_polyline(&mut path_d, seg, mapper);
                }
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    col.to_svg_rgb()
                );
                if neg_dashed && cl.level < 0.0 {
                    out.push_str(" stroke-dasharray=\"4.5,3\"");
                }
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                out.push_str("/>\n");
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_tricolor(
    out: &mut String,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let has_edges = edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0) && edgewidth > 0.0;
    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    if !has_edges {
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }
    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }
        let (Some(q0), Some(q1), Some(q2)) = (
            project_lonlat_shifted(lon[u0], lat[u0], projection, center_lon),
            project_lonlat_shifted(lon[u1], lat[u1], projection, center_lon),
            project_lonlat_shifted(lon[u2], lat[u2], projection, center_lon),
        ) else {
            continue;
        };
        let min_px = q0[0].min(q1[0]).min(q2[0]);
        let max_px = q0[0].max(q1[0]).max(q2[0]);
        let min_py = q0[1].min(q1[1]).min(q2[1]);
        let max_py = q0[1].max(q1[1]).max(q2[1]);
        if max_px - min_px > jump_x || max_py - min_py > jump_y {
            continue;
        }
        let (Some(s0), Some(s1), Some(s2)) = (
            mapper.map_point(q0[0], q0[1]),
            mapper.map_point(q1[0], q1[1]),
            mapper.map_point(q2[0], q2[1]),
        ) else {
            continue;
        };

        let z_mean = (z0 + z1 + z2) / 3.0;
        let col = cmap.sample(mapper.color_norm.normalize(z_mean, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);

        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"",
            s0.0, s0.1, s1.0, s1.1, s2.0, s2.1
        );
        if fill_alpha > 0.0 {
            let _ = write!(out, " fill=\"{}\"", col.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fill_alpha);
        } else {
            out.push_str(" fill=\"none\"");
        }
        if has_edges && let Some(ec) = edgecolor {
            let sa = (ec.a * eff_alpha).clamp(0.0, 1.0);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", sa);
        }
        out.push_str("/>\n");
    }
    if !has_edges {
        out.push_str("</g>\n");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_hexbin(
    out: &mut String,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    gridsize: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len());
    if n == 0 {
        return Ok(());
    }
    let mut proj_x = Vec::with_capacity(n);
    let mut proj_y = Vec::with_capacity(n);
    for i in 0..n {
        if let Some([px, py]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon) {
            proj_x.push(px);
            proj_y.push(py);
        }
    }
    let cells = compute_hexbin(&proj_x, &proj_y, gridsize);
    if cells.is_empty() {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    out.push_str("<g shape-rendering=\"crispEdges\">\n");
    for cell in &cells {
        let t = norm.normalize(cell.count as f64, lo, hi);
        let col = cmap.sample(t);
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            continue;
        }
        let mut pts = [(0.0, 0.0); 6];
        let mut ok = true;
        for (idx, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = mapper.map_point(vx, vy) {
                pts[idx] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let rgb = col.to_svg_rgb();
        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
            pts[0].0,
            pts[0].1,
            pts[1].0,
            pts[1].1,
            pts[2].0,
            pts[2].1,
            pts[3].0,
            pts[3].1,
            pts[4].0,
            pts[4].1,
            pts[5].0,
            pts[5].1,
        );
        push_opacity_attr(out, "fill-opacity", fill_alpha);
        let _ = write!(out, " stroke=\"{rgb}\" stroke-width=\"0.35\"");
        push_opacity_attr(out, "stroke-opacity", fill_alpha);
        out.push_str("/>\n");
    }
    out.push_str("</g>\n");
    Ok(())
}

pub(crate) fn globe_disc_rect(plot_box: Rect) -> Rect {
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

#[allow(clippy::too_many_arguments)]
pub fn render_axes_globe_3d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    camera: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
    show_borders: bool,
    show_rivers: bool,
    ocean_color: Color,
    land_color: Color,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
            pb.x,
            pb.y,
            pb.width,
            pb.height,
            bg.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", bg.a);
        out.push_str("/>\n");
    }

    let disc_box = globe_disc_rect(pb);
    let radius_pt = 0.5 * disc_box.width;
    if !radius_pt.is_finite() || radius_pt <= 0.0 {
        return Ok(());
    }
    let cx = disc_box.center_x();
    let cy = disc_box.center_y();

    let projection = GeoProjection::Orthographic {
        center_lon: camera.azim_deg,
        center_lat: camera.elev_deg,
    };
    let mapper = DataMapper2D {
        plot_box: disc_box,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
        color_norm: &ax.config.color_norm,
    };

    let globe_clip_id = format!("{clip_id}-globe");
    let grad_id = format!("{clip_id}-globe-ocean");
    let hi_col = ocean_color.lerp(Color::WHITE, 0.22);
    let mid_col = ocean_color;
    let rim_col = ocean_color.lerp(Color::from_rgba8(15, 23, 42, 255), 0.14);

    let _ = write!(
        out,
        "<defs>\n  <clipPath id=\"{globe_clip_id}\"><circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\"/></clipPath>\n  <radialGradient id=\"{grad_id}\" cx=\"38%\" cy=\"34%\" r=\"65%\">\n    <stop offset=\"0%\" stop-color=\"{}\"",
        hi_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    let _ = write!(
        out,
        "/>\n    <stop offset=\"65%\" stop-color=\"{}\"",
        mid_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    let _ = write!(
        out,
        "/>\n    <stop offset=\"100%\" stop-color=\"{}\"",
        rim_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    out.push_str("/>\n  </radialGradient>\n</defs>\n");

    // 1. Ocean circular disc with subtle publication radial highlight
    if ocean_color.a > 0.0 {
        let _ = writeln!(
            out,
            "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\" fill=\"url(#{grad_id})\" stroke=\"none\"/>"
        );
    }

    // 2. Clipped globe interior: graticules, land polygons, coastlines, data overlays
    let _ = writeln!(out, "<g clip-path=\"url(#{globe_clip_id})\">");

    if show_graticules {
        let grat = graticule_lines(projection, 20.0, 20.0);
        let mut grat_d = String::new();
        for seg in &grat {
            append_mapped_polyline(&mut grat_d, seg, &mapper);
        }
        if !grat_d.is_empty() {
            let gcol = theme.grid_color;
            let _ = write!(
                out,
                "<path d=\"{grat_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.45\"",
                gcol.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", 0.22);
            out.push_str("/>\n");
        }
    }

    if show_coastlines {
        let mut land_d = String::new();
        let mut coast_d = String::new();
        for poly in world_coastlines() {
            let clipped = orthographic_clip_polygon(poly, camera.azim_deg, camera.elev_deg);
            if land_color.a > 0.0 {
                for ring in &clipped.fills {
                    append_closed_ring(&mut land_d, ring, &mapper);
                }
            }
            for seg in &clipped.arcs {
                append_mapped_polyline(&mut coast_d, seg, &mapper);
            }
        }
        if !land_d.is_empty() {
            let _ = write!(
                out,
                "<path d=\"{land_d}\" fill=\"{}\" stroke=\"none\"",
                land_color.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", land_color.a);
            out.push_str("/>\n");
        }
        if !coast_d.is_empty() {
            let coast_col = Color::from_rgba8(0x4A, 0x55, 0x68, 255);
            let _ = writeln!(
                out,
                "<path d=\"{coast_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.55\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
                coast_col.to_svg_rgb()
            );
        }
    }

    if show_rivers {
        render_geo_feature_lines(
            out,
            world_rivers(),
            projection,
            0.0,
            &mapper,
            Color::from_rgba8(0x4a, 0x90, 0xd9, 255),
            0.50,
        );
    }

    if show_borders {
        render_geo_feature_lines(
            out,
            world_borders(),
            projection,
            0.0,
            &mapper,
            Color::from_rgba8(0x64, 0x74, 0x8b, 255),
            0.40,
        );
    }

    // Data overlays projected onto the front hemisphere
    let basis = OrthoBasis::new(camera.azim_deg, camera.elev_deg);
    let mut globe_hatch_seen: HashSet<String> = HashSet::new();
    for &idx in series_order {
        let s = &ax.series[idx];
        match s {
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
                    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
                    if *linewidth > 0.0 && eff_alpha > 0.0 && n >= 2 {
                        let mut path_d = String::new();
                        let mut started = false;
                        for i in 0..n {
                            if let Some(u) = map_globe_3d_unit(x[i], y[i], z[i])
                                && OrthoBasis::dot3(u, b.view_dir) >= 0.0
                            {
                                let p = b.project(u);
                                if let Some((sx, sy)) = mapper.map_point(p[0], p[1]) {
                                    if !started {
                                        if !path_d.is_empty() {
                                            path_d.push(' ');
                                        }
                                        let _ = write!(path_d, "M {sx:.2} {sy:.2}");
                                        started = true;
                                    } else {
                                        let _ = write!(path_d, " L {sx:.2} {sy:.2}");
                                    }
                                    continue;
                                }
                            }
                            started = false;
                        }
                        if !path_d.is_empty() {
                            let _ = write!(
                                out,
                                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                                color.to_svg_rgb()
                            );
                            push_opacity_attr(out, "stroke-opacity", eff_alpha);
                            out.push_str("/>\n");
                        }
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
                    let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                        let cmap = spec.resolve_colormap(
                            colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                        )?;
                        let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                        Some((cv, cmap, lo, hi))
                    } else {
                        None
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
                        let Some((sx, sy)) = mapper.map_point(p[0], p[1]) else {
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
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let val = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !val.is_finite() {
                                continue;
                            }
                            cmap.sample(mapper.color_norm.normalize(val, lo, hi))
                        } else {
                            *color
                        };
                        push_marker(
                            out,
                            MarkerShape::Circle,
                            sx,
                            sy,
                            area.sqrt(),
                            pt_col,
                            Some(theme.axes_edgecolor),
                            0.35,
                            *alpha,
                        );
                    }
                }
            }
            _ => {
                render_geo_series(
                    out,
                    spec,
                    s,
                    projection,
                    0.0,
                    &mapper,
                    theme,
                    ax.config.hatch,
                    clip_id,
                    &mut globe_hatch_seen,
                )?;
            }
        }
    }

    out.push_str("</g>\n");

    // 3. Sharp outer circular horizon border
    let border_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(Color::from_rgba8(0x22, 0x25, 0x2A, 255));
    let _ = writeln!(
        out,
        "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.85\"/>",
        border_col.to_svg_rgb()
    );

    Ok(())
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

fn render_geo_feature_lines(
    out: &mut String,
    lines: &[&[(f64, f64)]],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    stroke_col: Color,
    stroke_width: f64,
) {
    if stroke_col.a <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    let mut path_d = String::new();
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        for line in lines {
            let segs = orthographic_clip_polyline(line, ortho_lon, ortho_lat);
            for seg in &segs {
                append_mapped_polyline(&mut path_d, seg, mapper);
            }
        }
    } else {
        for line in lines {
            let segs = project_polyline_lonlat_shifted(line, projection, center_lon);
            for seg in &segs {
                append_mapped_polyline(&mut path_d, seg, mapper);
            }
        }
    }
    if !path_d.is_empty() {
        let _ = write!(
            out,
            "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
            stroke_col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", stroke_col.a);
        out.push_str("/>\n");
    }
}

fn point_in_single_poly(lon_deg: f64, lat_deg: f64, poly: &[(f64, f64)]) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
        return false;
    }
    if lat_deg <= -89.99 && poly.iter().any(|&(_, lat)| lat <= -89.9) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn poly_signed_area_2d(ring: &[[f64; 2]]) -> f64 {
        let mut area = 0.0;
        for w in ring.windows(2) {
            area += w[0][0] * w[1][1] - w[1][0] * w[0][1];
        }
        if let (Some(first), Some(last)) = (ring.first(), ring.last()) {
            area += last[0] * first[1] - first[0] * last[1];
        }
        0.5 * area
    }

    #[test]
    fn orthographic_clip_polygon_closes_along_short_limb_without_slivers() {
        let coastlines = world_coastlines();
        // Test many camera centers including default (-55, 28), Europe/Atlantic views near Greenland,
        // polar views, and equatorial views.
        for &clat in &[-60.0, -30.0, 0.0, 15.0, 25.0, 28.0, 45.0, 70.0] {
            for clon in (-180..=165).step_by(15) {
                let clon = clon as f64;
                let basis = OrthoBasis::new(clon, clat).unwrap();
                for (p_idx, poly) in coastlines.iter().enumerate() {
                    let max_poly_lat = poly
                        .iter()
                        .map(|&(_, lat)| lat)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let clipped = orthographic_clip_polygon(poly, clon, clat);
                    for ring in &clipped.fills {
                        let area = poly_signed_area_2d(ring).abs();
                        assert!(
                            area < 0.65 * std::f64::consts::PI,
                            "polygon {p_idx} at ({clon}, {clat}) produced oversized clipped ring area {area:.3}"
                        );
                        if max_poly_lat < 84.5 {
                            for &[x, y] in ring {
                                let zc = (1.0 - x * x - y * y).max(0.0).sqrt();
                                let p3z =
                                    x * basis.east[2] + y * basis.north[2] + zc * basis.view_dir[2];
                                let pt_lat = p3z.clamp(-1.0, 1.0).asin().to_degrees();
                                assert!(
                                    pt_lat <= 85.0,
                                    "polygon {p_idx} (max_lat={max_poly_lat:.2}) at ({clon}, {clat}) bridged near north pole (lat={pt_lat:.2})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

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
