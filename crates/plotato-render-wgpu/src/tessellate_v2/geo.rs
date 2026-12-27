//! Geographic projection framing, coastlines, borders, rivers, lakes, graticules, and dispatch.

use std::f64::consts::TAU;

use plotato_core::{AxesSpec, GeoProjection, PatchSpec, SeriesSpec};
use plotato_geo::{
    graticule_lines_with_explicit, minor_graticule_lines_with_explicit, project_lonlat_shifted,
    project_polyline_lonlat_shifted, projection_bounds, projection_extent_boundary,
    projection_extent_bounds, resolve_geo_graticule_step, transform_vector, world_borders,
    world_coastlines, world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax, series_zorder,
    tessellate_geo_raster,
};
use crate::tessellate_v3::{
    effective_hatch, orthographic_clip_polygon, orthographic_clip_polyline,
};
use crate::text::TextLabel;

use super::cartesian::{push_arrow_2d, push_polygon_ear_clip};
use super::geo_series::{
    tessellate_geo_barbs, tessellate_geo_contour, tessellate_geo_fill_between,
    tessellate_geo_hexbin, tessellate_geo_mesh, tessellate_geo_quadmesh, tessellate_geo_streamplot,
    tessellate_geo_tricolor, tessellate_geo_tricontour,
};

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

pub(super) fn geo_effective_lat_range(
    proj: GeoProjection,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> (f64, f64) {
    let (def0, def1) = match proj {
        GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::NorthPolarAeqd { .. }
        | GeoProjection::NorthPolarLaea { .. }
        | GeoProjection::NorthPolarGnomonic { .. } => (0.0, 90.0),
        GeoProjection::SouthPolarStereo { .. }
        | GeoProjection::SouthPolarAeqd { .. }
        | GeoProjection::SouthPolarLaea { .. }
        | GeoProjection::SouthPolarGnomonic { .. } => (-90.0, 0.0),
        _ => (-90.0, 90.0),
    };
    let (mut lat0, mut lat1) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-90.0, 90.0), a.max(b).clamp(-90.0, 90.0))
        }
        _ => (def0, def1),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat0 = lat0.max(blat.clamp(def0, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat1 = lat1.min(blat.clamp(-89.9, def1));
            }
            _ => {}
        }
    }
    (lat0, lat1)
}

fn clip_poly_half_plane(
    poly: &[(f64, f64)],
    is_lat: bool,
    bound: f64,
    keep_ge: bool,
) -> Vec<(f64, f64)> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let inside = |p: (f64, f64)| -> bool {
        let v = if is_lat { p.1 } else { p.0 };
        if keep_ge { v >= bound } else { v <= bound }
    };
    let intersect = |a: (f64, f64), b: (f64, f64)| -> (f64, f64) {
        let va = if is_lat { a.1 } else { a.0 };
        let vb = if is_lat { b.1 } else { b.0 };
        let dv = vb - va;
        let t = if dv.abs() < 1e-12 {
            0.5
        } else {
            ((bound - va) / dv).clamp(0.0, 1.0)
        };
        (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    };

    let mut out = Vec::with_capacity(poly.len());
    let mut prev = *poly.last().unwrap();
    let mut prev_in = inside(prev);
    for &cur in poly {
        let cur_in = inside(cur);
        if cur_in {
            if !prev_in {
                out.push(intersect(prev, cur));
            }
            out.push(cur);
        } else if prev_in {
            out.push(intersect(prev, cur));
        }
        prev = cur;
        prev_in = cur_in;
    }
    out
}

fn clip_poly_to_lonlat_box(
    poly: &[(f64, f64)],
    lon_clip: Option<(f64, f64)>,
    lat_clip: Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
    let mut cur = poly.to_vec();
    if let Some((lat0, lat1)) = lat_clip {
        cur = clip_poly_half_plane(&cur, true, lat0, true);
        cur = clip_poly_half_plane(&cur, true, lat1, false);
    }
    if let Some((lon0, lon1)) = lon_clip {
        cur = clip_poly_half_plane(&cur, false, lon0, true);
        cur = clip_poly_half_plane(&cur, false, lon1, false);
    }
    cur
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

fn prepare_geo_polygons(
    poly: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round_boundary: bool,
) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let prepared = plotato_geo::prepare_polygon_for_projection(poly, proj, center_lon);
    if prepared.is_empty() {
        return Vec::new();
    }

    let clip_boundary = round_boundary
        && (lonlim.is_some() || latlim.is_some() || boundinglat.is_some() || proj.is_polar());
    let lat_clip =
        if clip_boundary && (latlim.is_some() || boundinglat.is_some() || proj.is_polar()) {
            Some(geo_effective_lat_range(proj, latlim, boundinglat))
        } else {
            None
        };
    let lon_clip = if clip_boundary {
        lonlim.and_then(|(a, b)| {
            if a.is_finite() && b.is_finite() {
                Some((a.min(b), a.max(b)))
            } else {
                None
            }
        })
    } else {
        None
    };

    if let Some((lon0, lon1)) = lon_clip {
        let mut results = Vec::new();
        let shifts: &[f64] = if lon0 < -180.0 || lon1 > 180.0 {
            &[-360.0, 0.0, 360.0]
        } else {
            &[0.0]
        };
        for piece in &prepared {
            for &shift in shifts {
                let shifted: Vec<(f64, f64)> =
                    piece.iter().map(|&(lon, lat)| (lon + shift, lat)).collect();
                let clipped = clip_poly_to_lonlat_box(&shifted, Some((lon0, lon1)), lat_clip);
                if clipped.len() >= 3 {
                    results.push(clipped);
                }
            }
        }
        return results;
    }

    if let Some(lat_range) = lat_clip {
        let mut results = Vec::with_capacity(prepared.len());
        for piece in prepared {
            let clipped = clip_poly_to_lonlat_box(&piece, None, Some(lat_range));
            if clipped.len() >= 3 {
                results.push(clipped);
            }
        }
        return results;
    }

    prepared
}

fn clip_geo_polylines_for_render(
    poly: &[(f64, f64)],
    proj: GeoProjection,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round_boundary: bool,
) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 2 {
        return Vec::new();
    }
    let clip_boundary = round_boundary
        && (lonlim.is_some() || latlim.is_some() || boundinglat.is_some() || proj.is_polar());
    if !clip_boundary {
        return vec![poly.to_vec()];
    }
    let lat_clip = if latlim.is_some() || boundinglat.is_some() || proj.is_polar() {
        Some(geo_effective_lat_range(proj, latlim, boundinglat))
    } else {
        None
    };
    let lon_clip = lonlim.and_then(|(a, b)| {
        if a.is_finite() && b.is_finite() {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });

    let clip_seg = |p0: (f64, f64), p1: (f64, f64)| -> Option<((f64, f64), (f64, f64))> {
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let mut clip_dim = |p: f64, d: f64, min_v: f64, max_v: f64| -> bool {
            if d.abs() < 1e-12 {
                return p >= min_v && p <= max_v;
            }
            let a = (min_v - p) / d;
            let b = (max_v - p) / d;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            t0 <= t1
        };
        if let Some((lon0, lon1)) = lon_clip
            && !clip_dim(p0.0, dx, lon0, lon1)
        {
            return None;
        }
        if let Some((lat0, lat1)) = lat_clip
            && !clip_dim(p0.1, dy, lat0, lat1)
        {
            return None;
        }
        Some((
            (p0.0 + t0 * dx, p0.1 + t0 * dy),
            (p0.0 + t1 * dx, p0.1 + t1 * dy),
        ))
    };

    let shifts: &[f64] = match lon_clip {
        Some((lon0, lon1)) if lon0 < -180.0 || lon1 > 180.0 => &[-360.0, 0.0, 360.0],
        _ => &[0.0],
    };
    let mut out = Vec::new();
    for &shift in shifts {
        let mut cur = Vec::new();
        for w in poly.windows(2) {
            let a = (w[0].0 + shift, w[0].1);
            let b = (w[1].0 + shift, w[1].1);
            if let Some((ca, cb)) = clip_seg(a, b) {
                if cur.is_empty() {
                    cur.push(ca);
                } else if let Some(&(lx, ly)) = cur.last()
                    && ((lx - ca.0).abs() > 1e-7 || (ly - ca.1).abs() > 1e-7)
                {
                    if cur.len() >= 2 {
                        out.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur.push(ca);
                }
                cur.push(cb);
            } else if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            out.push(cur);
        }
    }
    out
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
    let mut boundary_px = Vec::with_capacity(boundary_map.len());
    for &[mx, my] in &boundary_map {
        if let Some(p) = mapper.map_point(mx, my) {
            boundary_px.push(p);
        }
    }
    if boundary_px.len() >= 3 {
        push_polygon_ear_clip(&mut sb.b2, &boundary_px, color_to_arr(eff_ocean, 1.0));
    }

    let lon_span = params
        .lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0);
    let lat_span = params
        .latlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0)
        .or_else(|| {
            params
                .boundinglat
                .filter(|b| b.is_finite())
                .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
        });
    let lon_step = resolve_geo_graticule_step(params.lon_step, lon_span, projection);
    let lat_step = resolve_geo_graticule_step(params.lat_step, lat_span, projection);

    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let norm = &ax.config.color_norm;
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

    // 2. Draw filled 2D gridded overlays (Contourf, QuadMesh, Image, TriColor, filled TriContour, HexBin) underneath land polygons & coastlines
    for &idx in &order {
        if !is_filled_geo_grid(&ax.series[idx]) {
            continue;
        }
        match &ax.series[idx] {
            SeriesSpec::Contour {
                x,
                y,
                z,
                nrows,
                ncols,
                levels,
                filled: true,
                extend,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_contour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    levels,
                    true,
                    *extend,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    !sb.options.msaa,
                    projection,
                    center_lon,
                    &mapper,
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
                edgecolor,
                linewidth,
                ..
            } => {
                tessellate_geo_quadmesh(
                    &mut sb.b2, sb.spec, x_edges, y_edges, z, *nrows, *ncols, false, colormap,
                    *vmin, *vmax, norm, *alpha, *edgecolor, *linewidth, projection, center_lon,
                    &mapper,
                );
            }
            SeriesSpec::GeoMesh {
                lons,
                lats,
                cell_offsets,
                values,
                colormap,
                vmin,
                vmax,
                alpha,
                edgecolor,
                linewidth,
                ..
            } => {
                tessellate_geo_mesh(
                    &mut sb.b2,
                    sb.spec,
                    lons,
                    lats,
                    cell_offsets,
                    values,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *alpha,
                    *edgecolor,
                    *linewidth,
                    projection,
                    center_lon,
                    &mapper,
                );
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
                if *nrows > 0 && *ncols > 0 {
                    let [x0, x1, y0, y1] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
                    let x_edges: Vec<f64> = (0..=*ncols)
                        .map(|c| x0 + (x1 - x0) * (c as f64) / (*ncols as f64))
                        .collect();
                    let y_edges: Vec<f64> = (0..=*nrows)
                        .map(|r| y0 + (y1 - y0) * (r as f64) / (*nrows as f64))
                        .collect();
                    tessellate_geo_quadmesh(
                        &mut sb.b2,
                        sb.spec,
                        &x_edges,
                        &y_edges,
                        data,
                        *nrows,
                        *ncols,
                        !*origin_lower,
                        colormap,
                        *vmin,
                        *vmax,
                        norm,
                        *alpha,
                        None,
                        None,
                        projection,
                        center_lon,
                        &mapper,
                    );
                }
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
                source_crs,
                affine,
                ..
            } => {
                tessellate_geo_raster(
                    sb,
                    values,
                    rgba.as_deref(),
                    *nrows,
                    *ncols,
                    *x_bounds,
                    *y_bounds,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *interpolation,
                    *alpha,
                    *source_crs,
                    *affine,
                    &mapper,
                )?;
            }
            SeriesSpec::TriContour {
                x,
                y,
                z,
                triangles,
                levels,
                filled: true,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_tricontour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    triangles.as_deref(),
                    levels,
                    true,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    projection,
                    center_lon,
                    &mapper,
                );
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
                tessellate_geo_tricolor(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    triangles.as_deref(),
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            SeriesSpec::HexBin {
                x,
                y,
                gridsize,
                colormap,
                vmin,
                vmax,
                norm: hb_norm,
                alpha,
                ..
            } => {
                tessellate_geo_hexbin(
                    &mut sb.b2, sb.spec, x, y, *gridsize, colormap, *vmin, *vmax, hb_norm, *alpha,
                    projection, center_lon, &mapper,
                );
            }
            _ => {}
        }
    }

    // 3. World land polygons drawn ABOVE filled 2D gridded overlays so continents overlay gridded ocean data
    let mut ortho_coast_strokes: Vec<Vec<[f64; 2]>> = Vec::new();
    let fill_geo_polys =
        |sb: &mut SceneBuilder<'_>,
         polys: &[&[(f64, f64)]],
         fill_col: [f32; 4],
         collect_ortho_arcs: &mut Option<&mut Vec<Vec<[f64; 2]>>>| {
            for &poly in polys {
                match projection {
                    GeoProjection::Orthographic {
                        center_lon: ortho_clon,
                        center_lat: ortho_clat,
                    } => {
                        let clipped = orthographic_clip_polygon(poly, ortho_clon, ortho_clat);
                        for ring in clipped.fills {
                            let pts: Vec<(f64, f64)> = ring
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 3 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                        }
                        if let Some(arcs) = collect_ortho_arcs {
                            arcs.extend(clipped.arcs);
                        }
                    }
                    _ if has_non_meridian_seam(projection) => {
                        for ring in project_seam_safe_polygon_rings(poly, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = ring
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 3 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                        }
                    }
                    _ => {
                        for ring in prepare_geo_polygons(
                            poly,
                            projection,
                            center_lon,
                            params.lonlim,
                            params.latlim,
                            params.boundinglat,
                            params.round_boundary,
                        ) {
                            let mut pts = Vec::with_capacity(ring.len());
                            for &(lon, lat) in &ring {
                                if let Some([mx, my]) =
                                    project_lonlat_shifted(lon, lat, projection, center_lon)
                                    && let Some(p) = mapper.map_point(mx, my)
                                {
                                    pts.push(p);
                                }
                            }
                            if pts.len() >= 3 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                        }
                    }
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

    // 3a-lakes. Major world lakes right after land polygons
    if params.show_lakes {
        let lake_col = color_to_arr(eff_lake, 1.0);
        let mut no_arcs = None;
        fill_geo_polys(sb, world_lakes(), lake_col, &mut no_arcs);
    }

    // 3b. World rivers (default #4A90D9, 0.5 pt)
    if params.show_rivers {
        let river_col = params
            .river_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_hex("#4A90D9").unwrap(), 0.9));
        for &poly in world_rivers() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    for seg in orthographic_clip_polyline(poly, ortho_clon, ortho_clat) {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_solid_polyline(&pts, 0.5, river_col);
                        }
                    }
                }
                _ => {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.5, river_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3c. World borders (default #64748B, 0.4 pt)
    if params.show_borders {
        let border_col = params
            .border_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_hex("#64748B").unwrap(), 0.85));
        for &poly in world_borders() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    for seg in orthographic_clip_polyline(poly, ortho_clon, ortho_clat) {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_solid_polyline(&pts, 0.4, border_col);
                        }
                    }
                }
                _ => {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.4, border_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3c2. Sub-national inner borders (default #808080, 0.45 pt)
    if params.show_innerborders {
        let inner_col = params
            .innerborders_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x80, 0x80, 0x80, 255), 0.85));
        for &poly in world_innerborders() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    for seg in orthographic_clip_polyline(poly, ortho_clon, ortho_clat) {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_solid_polyline(&pts, 0.45, inner_col);
                        }
                    }
                }
                _ => {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.45, inner_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3d. World coastline strokes on top of land/lakes/filled fields/rivers/borders
    if params.show_coastlines {
        let coast_stroke = params
            .coast_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(theme.axes_edgecolor, 0.78));
        match projection {
            GeoProjection::Orthographic {
                center_lon: ortho_clon,
                center_lat: ortho_clat,
            } => {
                if ortho_coast_strokes.is_empty() {
                    for &poly in world_coastlines() {
                        let clipped = orthographic_clip_polygon(poly, ortho_clon, ortho_clat);
                        ortho_coast_strokes.extend(clipped.arcs);
                    }
                }
                for seg in ortho_coast_strokes {
                    let pts: Vec<(f64, f64)> = seg
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if pts.len() >= 2 {
                        sb.b2.push_solid_polyline(&pts, 0.6, coast_stroke);
                    }
                }
            }
            _ => {
                for &poly in world_coastlines() {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.6, coast_stroke);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3e. Graticule lines (honoring explicit lon_lines/lat_lines, adaptive step, and minor gridlines)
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

    // 3f. Projected polygon patches (e.g. choropleths) above land/graticules and below point/line overlays
    let tessellate_geo_polygon_ring =
        |sb: &mut SceneBuilder<'_>,
         lonlat: &[(f64, f64)],
         fill_col: [f32; 4],
         edge_col: Option<([f32; 4], f64)>| {
            if lonlat.len() < 3 {
                return;
            }
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    let clipped = orthographic_clip_polygon(lonlat, ortho_clon, ortho_clat);
                    for ring in clipped.fills {
                        let mut pts: Vec<(f64, f64)> = ring
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 3 {
                            if fill_col[3] > 0.0 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                            if let Some((ec, ew)) = edge_col {
                                pts.push(pts[0]);
                                sb.b2.push_solid_polyline(&pts, ew, ec);
                            }
                        }
                    }
                }
                _ if has_non_meridian_seam(projection) => {
                    for ring in project_seam_safe_polygon_rings(lonlat, projection, center_lon) {
                        let mut pts: Vec<(f64, f64)> = ring
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 3 {
                            if fill_col[3] > 0.0 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                            if let Some((ec, ew)) = edge_col {
                                pts.push(pts[0]);
                                sb.b2.push_solid_polyline(&pts, ew, ec);
                            }
                        }
                    }
                }
                _ => {
                    for ring in prepare_geo_polygons(
                        lonlat,
                        projection,
                        center_lon,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        let mut pts = Vec::with_capacity(ring.len() + 1);
                        for &(lon, lat) in &ring {
                            if let Some([mx, my]) =
                                project_lonlat_shifted(lon, lat, projection, center_lon)
                                && let Some(p) = mapper.map_point(mx, my)
                            {
                                pts.push(p);
                            }
                        }
                        if pts.len() >= 3 {
                            if fill_col[3] > 0.0 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                            if let Some((ec, ew)) = edge_col {
                                pts.push(pts[0]);
                                sb.b2.push_solid_polyline(&pts, ew, ec);
                            }
                        }
                    }
                }
            }
        };

    for patch in &ax.patches {
        if let PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } = patch
        {
            let lonlat: Vec<(f64, f64)> = points.iter().map(|&[lon, lat]| (lon, lat)).collect();
            let fill_col = color_to_arr(*facecolor, *alpha);
            let edge_col = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (color_to_arr(c, *alpha), *edgewidth));
            tessellate_geo_polygon_ring(sb, &lonlat, fill_col, edge_col);
        }
    }

    // 4. Projected non-filled data series (Line, Scatter, line Contour, Quiver) sorted by zorder
    for idx in order {
        if is_filled_geo_grid(&ax.series[idx]) {
            continue;
        }
        match &ax.series[idx] {
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let lonlat_pts: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 {
                    let segs = if let GeoProjection::Orthographic {
                        center_lon: ortho_clon,
                        center_lat: ortho_clat,
                    } = projection
                    {
                        orthographic_clip_polyline(&lonlat_pts, ortho_clon, ortho_clat)
                    } else {
                        project_polyline_lonlat_shifted(&lonlat_pts, projection, center_lon)
                    };
                    for seg in segs {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_polyline(&pts, *linewidth, *linestyle, lcol);
                        }
                    }
                }
                if *marker != MarkerShape::None && *markersize > 0.0 {
                    let m_fill = markerfacecolor.unwrap_or(*color);
                    let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
                    let m_ew = match (m_edge, *markeredgewidth) {
                        (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
                        (Some(_), _) => sb.theme.patch_linewidth.max(0.8),
                        (None, _) => 0.0,
                    };
                    for &(lon, lat) in &lonlat_pts {
                        if let Some([mx, my]) =
                            project_lonlat_shifted(lon, lat, projection, center_lon)
                            && let Some((px, py)) = mapper.map_point(mx, my)
                        {
                            sb.b2.push_marker(
                                *marker,
                                px,
                                py,
                                *markersize,
                                m_fill,
                                m_edge,
                                m_ew,
                                *alpha,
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
                if *marker == MarkerShape::None {
                    continue;
                }
                let n = x.len().min(y.len());
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let cmap = resolve_cmap(
                        sb.spec,
                        colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                    );
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                if sb.options.instanced_markers
                    && let Some(shape_id) = marker_shape_id(*marker)
                {
                    let inst_start = sb.marker_instances.len() as u32;
                    let explicit_ec = edgecolor
                        .map(|ec| color_to_arr(ec, *alpha))
                        .filter(|arr| arr[3] > 0.0);
                    let ec_arr = explicit_ec
                        .filter(|_| edgewidth.is_finite() && *edgewidth > 0.0)
                        .unwrap_or([0.0; 4]);
                    let ew = if ec_arr[3] > 0.0 {
                        *edgewidth as f32
                    } else {
                        0.0
                    };
                    for i in 0..n {
                        let Some([mx, my]) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx, my) else {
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
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        let raw_fill = color_to_arr(pt_col, *alpha);
                        let eff_fill = if marker.is_stroke_only()
                            && let Some(ec) = explicit_ec
                        {
                            ec
                        } else {
                            raw_fill
                        };
                        sb.marker_instances.push(MarkerInstance {
                            cx: px as f32,
                            cy: py as f32,
                            radius: (0.5 * area.sqrt()) as f32,
                            shape_id,
                            fill_color: eff_fill,
                            edge_color: ec_arr,
                            edge_width: ew,
                        });
                    }
                    let inst_end = sb.marker_instances.len() as u32;
                    sb.push_marker_instances(Some(pb), inst_start, inst_end);
                } else {
                    for i in 0..n {
                        let Some([mx, my]) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx, my) else {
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
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        sb.b2.push_marker(
                            *marker,
                            px,
                            py,
                            area.sqrt(),
                            pt_col,
                            *edgecolor,
                            *edgewidth,
                            *alpha,
                        );
                    }
                }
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
                tessellate_geo_contour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    levels,
                    *filled,
                    *extend,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    !sb.options.msaa,
                    projection,
                    center_lon,
                    &mapper,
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
                edgecolor,
                linewidth,
                ..
            } => {
                tessellate_geo_quadmesh(
                    &mut sb.b2, sb.spec, x_edges, y_edges, z, *nrows, *ncols, false, colormap,
                    *vmin, *vmax, norm, *alpha, *edgecolor, *linewidth, projection, center_lon,
                    &mapper,
                );
            }
            SeriesSpec::GeoMesh {
                lons,
                lats,
                cell_offsets,
                values,
                colormap,
                vmin,
                vmax,
                alpha,
                edgecolor,
                linewidth,
                ..
            } => {
                tessellate_geo_mesh(
                    &mut sb.b2,
                    sb.spec,
                    lons,
                    lats,
                    cell_offsets,
                    values,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *alpha,
                    *edgecolor,
                    *linewidth,
                    projection,
                    center_lon,
                    &mapper,
                );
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
                if *nrows > 0 && *ncols > 0 && nrows.checked_mul(*ncols) == Some(data.len()) {
                    let [xmin, xmax, ymin, ymax] =
                        extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
                    let x_edges: Vec<f64> = (0..=*ncols)
                        .map(|c| xmin + (c as f64 / *ncols as f64) * (xmax - xmin))
                        .collect();
                    let y_edges: Vec<f64> = (0..=*nrows)
                        .map(|r| ymin + (r as f64 / *nrows as f64) * (ymax - ymin))
                        .collect();
                    tessellate_geo_quadmesh(
                        &mut sb.b2,
                        sb.spec,
                        &x_edges,
                        &y_edges,
                        data,
                        *nrows,
                        *ncols,
                        !*origin_lower,
                        colormap,
                        *vmin,
                        *vmax,
                        norm,
                        *alpha,
                        None,
                        None,
                        projection,
                        center_lon,
                        &mapper,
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
                let n = x.len().min(y.len()).min(u.len()).min(v.len());
                let col = color_to_arr(*color, *alpha);
                let mut max_mag = 0.0_f64;
                for i in 0..n {
                    if u[i].is_finite() && v[i].is_finite() {
                        max_mag = max_mag.max(u[i].hypot(v[i]));
                    }
                }
                if max_mag > 0.0 && col[3] > 0.0 {
                    let target_max_pt = (pb.width.min(pb.height)
                        / ((n as f64).sqrt().max(2.0) * 1.4))
                        .clamp(10.0, 26.0);
                    let sx_scale =
                        pb.width / (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
                    let sy_scale =
                        pb.height / (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
                    let sx_sign = if mapper.invert_x { -1.0 } else { 1.0 };
                    let sy_sign = if mapper.invert_y { 1.0 } else { -1.0 };
                    for i in 0..n {
                        if !u[i].is_finite() || !v[i].is_finite() {
                            continue;
                        }
                        let mag = u[i].hypot(v[i]);
                        if !mag.is_finite() || mag <= 1e-12 {
                            continue;
                        }
                        let Some([mx0, my0]) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx0, my0) else {
                            continue;
                        };
                        let Some([ut, vt]) =
                            transform_vector(x[i], y[i], u[i], v[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let vx_s = ut * sx_scale * sx_sign;
                        let vy_s = vt * sy_scale * sy_sign;
                        let vlen = vx_s.hypot(vy_s);
                        if !vlen.is_finite() || vlen <= 1e-12 {
                            continue;
                        }
                        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0)
                        {
                            (px + vx_s * s, py + vy_s * s)
                        } else {
                            let desired = (mag / max_mag) * target_max_pt;
                            (px + (vx_s / vlen) * desired, py + (vy_s / vlen) * desired)
                        };
                        push_arrow_2d(
                            &mut sb.b2,
                            px,
                            py,
                            tx,
                            ty,
                            *linewidth,
                            *head_length,
                            *head_width,
                            col,
                        );
                    }
                }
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
                increments,
                flip_barb,
                c_values,
                colormap,
                vmin,
                vmax,
                ..
            } => {
                tessellate_geo_barbs(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    u,
                    v,
                    *color,
                    *length_pt,
                    *linewidth,
                    *alpha,
                    *increments,
                    flip_barb.as_ref(),
                    c_values.as_deref(),
                    colormap.as_deref(),
                    *vmin,
                    *vmax,
                    norm,
                    projection,
                    center_lon,
                    &mapper,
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
                vmin,
                vmax,
                linewidth_range,
                linewidth_field,
                ..
            } => {
                tessellate_geo_streamplot(
                    &mut sb.b2,
                    sb.spec,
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
                    *vmin,
                    *vmax,
                    *linewidth_range,
                    linewidth_field.as_deref(),
                    norm,
                    projection,
                    center_lon,
                    params.lonlim,
                    params.latlim,
                    params.boundinglat,
                    &mapper,
                    theme,
                );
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
                tessellate_geo_fill_between(
                    &mut sb.b2,
                    x,
                    y1,
                    y2,
                    *color,
                    *alpha,
                    *edgecolor,
                    *edgewidth,
                    effective_hatch(*hatch, ax.config.hatch),
                    projection,
                    center_lon,
                    &mapper,
                    theme,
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
                tessellate_geo_tricontour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    triangles.as_deref(),
                    levels,
                    *filled,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            _ => {}
        }
    }

    // 4b. Non-polygon lon/lat patches (HLine, VLine, Circle) on top of overlays
    for patch in &ax.patches {
        match patch {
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
                if cx.is_finite() && cy.is_finite() && radius.is_finite() && *radius > 0.0 {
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
                    let fill_col = color_to_arr(*facecolor, *alpha);
                    let edge_col = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (color_to_arr(c, *alpha), *edgewidth));
                    tessellate_geo_polygon_ring(sb, &lonlat, fill_col, edge_col);
                }
            }
            PatchSpec::HLine {
                y,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                let col = color_to_arr(*color, *alpha);
                if *linewidth > 0.0 && col[3] > 0.0 && *linestyle != LineStyle::None {
                    let pts: Vec<(f64, f64)> = (-180..=180)
                        .step_by(4)
                        .map(|lon| (lon as f64, *y))
                        .collect();
                    for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                        let mapped: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if mapped.len() >= 2 {
                            sb.b2.push_polyline(&mapped, *linewidth, *linestyle, col);
                        }
                    }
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
                let col = color_to_arr(*color, *alpha);
                if *linewidth > 0.0 && col[3] > 0.0 && *linestyle != LineStyle::None {
                    let pts: Vec<(f64, f64)> =
                        (-85..=85).step_by(3).map(|lat| (*x, lat as f64)).collect();
                    for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                        let mapped: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if mapped.len() >= 2 {
                            sb.b2.push_polyline(&mapped, *linewidth, *linestyle, col);
                        }
                    }
                }
            }
            _ => {}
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
