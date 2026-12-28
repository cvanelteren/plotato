//! Pure-geometry geographic projection, graticule, feature-line, and polygon helpers
//! shared across all rendering backends without depending on `plotato-core` or GPU crates.

pub mod clip_extent;

use std::borrow::Cow;
use std::f64::consts::TAU;

pub use clip_extent::{
    GeoExtentClip, clip_geo_polylines_for_extent, geo_effective_lat_range,
    prepare_geo_polygons_clipped,
};

use crate::{
    GeoProjection, OrthoBasis, PreparedProjection, has_non_meridian_seam,
    orthographic_clip_polygon, orthographic_clip_polygon_arcs_with_basis,
    orthographic_clip_polyline, orthographic_clip_polyline_with_basis,
    prepare_polygon_for_projection, project_polyline_lonlat_shifted, project_polyline_prepared,
    project_seam_safe_polygon_rings, projection_bounds, resolve_geo_graticule_step,
    world_coastlines, world_lakes,
};

/// Resolve `(lon_step, lat_step)` graticule intervals from optional overrides and map extent.
pub fn resolve_graticule_steps(
    projection: GeoProjection,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    lon_step: Option<f64>,
    lat_step: Option<f64>,
) -> (f64, f64) {
    let lon_span = lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0);
    let lat_span = latlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0)
        .or_else(|| {
            boundinglat
                .filter(|b| b.is_finite())
                .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
        });
    (
        resolve_geo_graticule_step(lon_step, lon_span, projection),
        resolve_geo_graticule_step(lat_step, lat_span, projection),
    )
}

/// Return projected seam-jump thresholds `(jump_x, jump_y)` for `projection`.
#[inline]
pub fn geo_jump_thresholds(projection: GeoProjection, min_span: f64) -> (f64, f64) {
    let (xmin, xmax, ymin, ymax) = projection_bounds(projection);
    (
        0.45 * (xmax - xmin).abs().max(min_span),
        0.45 * (ymax - ymin).abs().max(min_span),
    )
}

/// Project a single lon/lat polyline using orthographic horizon clipping when `projection`
/// is [`GeoProjection::Orthographic`] and seam-splitting projection otherwise.
pub fn project_geo_polyline(
    pts: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        orthographic_clip_polyline(pts, ortho_lon, ortho_lat)
    } else {
        project_polyline_lonlat_shifted(pts, projection, center_lon)
    }
}

/// Project a batch of geographic feature polylines (rivers, borders, innerborders).
pub fn project_geo_feature_lines(
    lines: &[&[(f64, f64)]],
    projection: GeoProjection,
    center_lon: f64,
    extent_clip: Option<GeoExtentClip>,
) -> Vec<Vec<[f64; 2]>> {
    let mut out = Vec::with_capacity(lines.len());
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        if let Some(basis) = OrthoBasis::new(ortho_lon, ortho_lat) {
            for &line in lines {
                out.extend(orthographic_clip_polyline_with_basis(line, &basis));
            }
        }
    } else {
        let prep = PreparedProjection::new(projection, center_lon);
        let bounds = projection_bounds(projection);
        if let Some(clip) = extent_clip {
            for &line in lines {
                for piece in clip_geo_polylines_for_extent(line, projection, clip) {
                    out.extend(project_polyline_prepared(&piece, &prep, center_lon, bounds));
                }
            }
        } else {
            for &line in lines {
                out.extend(project_polyline_prepared(line, &prep, center_lon, bounds));
            }
        }
    }
    out
}

/// Project coastline (and optionally lake) boundary stroke segments for `projection`.
pub fn project_geo_coastline_strokes(
    projection: GeoProjection,
    center_lon: f64,
    include_lakes: bool,
    extent_clip: Option<GeoExtentClip>,
) -> Vec<Vec<[f64; 2]>> {
    let coastlines = world_coastlines();
    let mut out = Vec::with_capacity(coastlines.len());
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        if let Some(basis) = OrthoBasis::new(ortho_lon, ortho_lat) {
            for &poly in coastlines {
                out.extend(orthographic_clip_polygon_arcs_with_basis(poly, &basis));
            }
            if include_lakes {
                for &lake in world_lakes() {
                    out.extend(orthographic_clip_polyline_with_basis(lake, &basis));
                }
            }
        }
        return out;
    }

    let prep = PreparedProjection::new(projection, center_lon);
    let bounds = projection_bounds(projection);
    if let Some(clip) = extent_clip {
        for &poly in coastlines {
            for piece in clip_geo_polylines_for_extent(poly, projection, clip) {
                out.extend(project_polyline_prepared(&piece, &prep, center_lon, bounds));
            }
        }
    } else {
        for &poly in coastlines {
            out.extend(project_polyline_prepared(poly, &prep, center_lon, bounds));
        }
    }
    if include_lakes {
        for &lake in world_lakes() {
            out.extend(project_polyline_prepared(lake, &prep, center_lon, bounds));
        }
    }
    out
}

/// Projected fill rings and optional orthographic boundary arcs for a geographic polygon.
pub struct ProjectedGeoPolygon {
    pub fills: Vec<Vec<[f64; 2]>>,
    pub ortho_arcs: Vec<Vec<[f64; 2]>>,
}

/// Project a geographic polygon ring into seam-safe fill rings (and orthographic arcs when applicable).
pub fn project_geo_polygon(
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
    extent_clip: Option<GeoExtentClip>,
    use_non_meridian_seam: bool,
) -> ProjectedGeoPolygon {
    if poly.len() < 3 {
        return ProjectedGeoPolygon {
            fills: Vec::new(),
            ortho_arcs: Vec::new(),
        };
    }
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
        return ProjectedGeoPolygon {
            fills: clipped.fills,
            ortho_arcs: clipped.arcs,
        };
    }
    if use_non_meridian_seam && has_non_meridian_seam(projection) {
        return ProjectedGeoPolygon {
            fills: project_seam_safe_polygon_rings(poly, projection, center_lon),
            ortho_arcs: Vec::new(),
        };
    }
    let pieces = match extent_clip {
        Some(clip) => prepare_geo_polygons_clipped(poly, projection, center_lon, clip),
        None => prepare_polygon_for_projection(poly, projection, center_lon),
    };
    let prep = PreparedProjection::new(projection, center_lon);
    let mut fills = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let mut ring = Vec::with_capacity(piece.len());
        for &(lon, lat) in &piece {
            if let Some(p) = prep.project(lon, lat) {
                ring.push(p);
            }
        }
        if ring.len() >= 3 {
            fills.push(ring);
        }
    }
    ProjectedGeoPolygon {
        fills,
        ortho_arcs: Vec::new(),
    }
}

/// Build uniform `(x_edges, y_edges)` for an `nrows x ncols` image over `extent`.
pub fn geo_image_edges(
    extent: Option<[f64; 4]>,
    nrows: usize,
    ncols: usize,
    default_extent: [f64; 4],
) -> (Vec<f64>, Vec<f64>) {
    let [xmin, xmax, ymin, ymax] = extent.unwrap_or(default_extent);
    let x_edges = (0..=ncols)
        .map(|c| xmin + (xmax - xmin) * (c as f64 / ncols as f64))
        .collect();
    let y_edges = (0..=nrows)
        .map(|r| ymin + (ymax - ymin) * (r as f64 / nrows as f64))
        .collect();
    (x_edges, y_edges)
}

/// Flip rows of a row-major `nrows x ncols` grid when `origin_lower` is `false`.
pub fn orient_geo_grid(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    origin_lower: bool,
) -> Cow<'_, [f64]> {
    if origin_lower {
        Cow::Borrowed(data)
    } else {
        let mut flipped = Vec::with_capacity(data.len());
        for r in 0..nrows {
            let src_r = nrows - 1 - r;
            flipped.extend_from_slice(&data[src_r * ncols..(src_r + 1) * ncols]);
        }
        Cow::Owned(flipped)
    }
}

/// Sample a lon/lat circle polygon (`n_seg` vertices) clamped to `[-89.9, 89.9]` latitude.
pub fn geo_circle_lonlat(cx: f64, cy: f64, radius: f64, n_seg: usize) -> Vec<(f64, f64)> {
    (0..n_seg)
        .map(|k| {
            let a = TAU * k as f64 / n_seg as f64;
            (
                cx + radius * a.cos(),
                (cy + radius * a.sin()).clamp(-89.9, 89.9),
            )
        })
        .collect()
}

/// Sample a parallel polyline at constant latitude `lat` from -180 to 180 in 4-degree steps.
pub fn geo_hline_lonlat(lat: f64) -> Vec<(f64, f64)> {
    (-180..=180)
        .step_by(4)
        .map(|lon| (lon as f64, lat))
        .collect()
}

/// Sample a meridian polyline at constant longitude `lon` from -85 to 85 in 3-degree steps.
pub fn geo_vline_lonlat(lon: f64) -> Vec<(f64, f64)> {
    (-85..=85).step_by(3).map(|lat| (lon, lat as f64)).collect()
}
