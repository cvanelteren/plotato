use super::sample::*;
use crate::crs::InputCrs;
use crate::projections::{GeoProjection, projection_extent_bounds};

/// Precomputed source coordinate sampler (either geographic extent fast-path or projected/affine).
#[derive(Debug, Clone, Copy)]
enum SourceMapper {
    GeographicExtent(GeoRasterExtent),
    GeographicAffine(AffineInverse),
    ProjectedAffine {
        crs: InputCrs,
        inv: AffineInverse,
        /// Optional conservative WGS84 bounding box `(lon_min, lon_max, lat_min, lat_max)`
        /// for O(1) rejection of out-of-footprint scanline pixels.
        wgs84_bbox: Option<(f64, f64, f64, f64)>,
    },
}

impl SourceMapper {
    fn new(
        extent: GeoRasterExtent,
        source_crs: InputCrs,
        affine: Option<[f64; 6]>,
        src_rows: usize,
        src_cols: usize,
    ) -> Option<Self> {
        if !source_crs.is_valid() || src_rows == 0 || src_cols == 0 {
            return None;
        }
        let compute_bbox = || -> Option<(f64, f64, f64, f64)> {
            // Geostationary full-disk / limb scans may have off-Earth corners, so skip
            // the heuristic edge-sampled bbox filter and evaluate the exact O(1) projection.
            if matches!(source_crs, InputCrs::Geostationary { .. }) {
                return None;
            }
            let b = source_raster_wgs84_bounds(src_rows, src_cols, extent, source_crs, affine)?;
            // Skip bbox optimization if near poles or crossing antimeridian
            if b.lat_min < -84.0 || b.lat_max > 84.0 || (b.lon_max - b.lon_min) > 170.0 {
                return None;
            }
            Some((
                b.lon_min - 2.0,
                b.lon_max + 2.0,
                (b.lat_min - 2.0).max(-90.0),
                (b.lat_max + 2.0).min(90.0),
            ))
        };
        match (source_crs, affine) {
            (InputCrs::Geographic, None) => {
                extent.is_valid().then_some(Self::GeographicExtent(extent))
            }
            (InputCrs::Geographic, Some(gt)) => {
                AffineInverse::from_gdal(gt, true, src_cols).map(Self::GeographicAffine)
            }
            (crs, Some(gt)) => {
                AffineInverse::from_gdal(gt, false, src_cols).map(|inv| Self::ProjectedAffine {
                    crs,
                    inv,
                    wgs84_bbox: compute_bbox(),
                })
            }
            (crs, None) => AffineInverse::from_extent(extent, src_rows, src_cols).map(|inv| {
                Self::ProjectedAffine {
                    crs,
                    inv,
                    wgs84_bbox: compute_bbox(),
                }
            }),
        }
    }

    #[inline]
    fn lonlat_to_uv(
        &self,
        lon: f64,
        lat: f64,
        src_rows: usize,
        src_cols: usize,
    ) -> Option<(f64, f64, bool)> {
        match *self {
            Self::GeographicExtent(ext) => {
                lonlat_to_fractional_rc(lon, lat, ext, src_rows, src_cols)
            }
            Self::GeographicAffine(inv) => {
                if let Some((u, v)) = inv.xy_to_uv(lon, lat, src_rows, src_cols) {
                    return Some((u, v, inv.wrap_x));
                }
                if let Some((u, v)) = inv.xy_to_uv(lon + 360.0, lat, src_rows, src_cols) {
                    return Some((u, v, inv.wrap_x));
                }
                if let Some((u, v)) = inv.xy_to_uv(lon - 360.0, lat, src_rows, src_cols) {
                    return Some((u, v, inv.wrap_x));
                }
                None
            }
            Self::ProjectedAffine {
                crs,
                inv,
                wgs84_bbox,
            } => {
                if let Some((lon_lo, lon_hi, lat_lo, lat_hi)) = wgs84_bbox {
                    if lat < lat_lo || lat > lat_hi {
                        return None;
                    }
                    if lon < lon_lo || lon > lon_hi {
                        let lon_p = lon + 360.0;
                        let lon_m = lon - 360.0;
                        if (lon_p < lon_lo || lon_p > lon_hi) && (lon_m < lon_lo || lon_m > lon_hi)
                        {
                            return None;
                        }
                    }
                }
                let (sx, sy) = crs.forward(lon, lat)?;
                let (u, v) = inv.xy_to_uv(sx, sy, src_rows, src_cols).or_else(|| {
                    if matches!(crs, InputCrs::WebMercator) {
                        inv.xy_to_uv(sx + WEB_MERCATOR_WORLD_WIDTH, sy, src_rows, src_cols)
                            .or_else(|| {
                                inv.xy_to_uv(sx - WEB_MERCATOR_WORLD_WIDTH, sy, src_rows, src_cols)
                            })
                    } else if matches!(crs, InputCrs::RotatedPole { .. }) {
                        inv.xy_to_uv(sx + 360.0, sy, src_rows, src_cols)
                            .or_else(|| inv.xy_to_uv(sx - 360.0, sy, src_rows, src_cols))
                    } else {
                        None
                    }
                })?;
                Some((u, v, false))
            }
        }
    }
}

/// Compute the approximate WGS84 `(lon_min, lon_max, lat_min, lat_max)` bounding box of a
/// source raster defined by `(src_rows, src_cols)`, `extent`, `source_crs`, and optional
/// 6-element GDAL `affine`.
pub fn source_raster_wgs84_bounds(
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    source_crs: InputCrs,
    affine: Option<[f64; 6]>,
) -> Option<GeoRasterExtent> {
    if src_rows == 0 || src_cols == 0 || !source_crs.is_valid() {
        return None;
    }
    if source_crs.is_geographic() && affine.is_none() {
        return extent.is_valid().then_some(GeoRasterExtent::new(
            extent.lon_min.min(extent.lon_max),
            extent.lon_min.max(extent.lon_max),
            extent.lat_min.min(extent.lat_max),
            extent.lat_min.max(extent.lat_max),
        ));
    }

    let gt = if let Some(a) = affine {
        if a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        a
    } else {
        if !extent.is_valid() {
            return None;
        }
        [
            extent.lon_min,
            (extent.lon_max - extent.lon_min) / (src_cols as f64),
            0.0,
            extent.lat_max,
            0.0,
            (extent.lat_min - extent.lat_max) / (src_rows as f64),
        ]
    };

    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;

    let steps = 16usize;
    let mut sample_pt = |c_frac: f64, r_frac: f64| {
        let col = c_frac * (src_cols as f64);
        let row = r_frac * (src_rows as f64);
        let sx = gt[0] + col * gt[1] + row * gt[2];
        let sy = gt[3] + col * gt[4] + row * gt[5];
        if let Some((lon, lat)) = source_crs.inverse(sx, sy)
            && lon.is_finite()
            && lat.is_finite()
        {
            lon_min = lon_min.min(lon);
            lon_max = lon_max.max(lon);
            lat_min = lat_min.min(lat);
            lat_max = lat_max.max(lat);
        }
    };

    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        sample_pt(t, 0.0);
        sample_pt(t, 1.0);
        sample_pt(0.0, t);
        sample_pt(1.0, t);
    }
    // Include interior grid points so polar caps covering the pole get lat = ±90
    for r in 1..4 {
        for c in 1..4 {
            sample_pt((c as f64) / 4.0, (r as f64) / 4.0);
        }
    }

    // Analytically test North and South Poles via inverse affine so pole-containing rasters
    // (e.g. rotated/skewed EPSG:3413 or EPSG:3031) never truncate the polar cap on ordinary axes.
    if let Some(inv) = AffineInverse::from_gdal(gt, source_crs.is_geographic(), src_cols) {
        for pole_lat in [90.0_f64, -90.0_f64] {
            if let Some((px, py)) = source_crs.forward(0.0, pole_lat)
                && inv.xy_to_uv(px, py, src_rows, src_cols).is_some()
            {
                lon_min = -180.0;
                lon_max = 180.0;
                if pole_lat > 0.0 {
                    lat_max = 90.0;
                } else {
                    lat_min = -90.0;
                }
            }
        }
    }

    let bounds = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
    bounds.is_valid().then_some(bounds)
}

/// Reproject a 2D scalar raster in any built-in [`InputCrs`] with an optional 6-element
/// GDAL/GeoTIFF affine geotransform `[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`
/// directly onto any of the 51 built-in [`GeoProjection`]s in a single pass.
///
/// Single-pass inverse-projection scanline mapping:
/// `(out_x, out_y) -> inverse_output_proj -> (lon, lat) -> source_crs.forward -> (src_x, src_y) -> inverse_affine -> (col, row)`.
#[allow(clippy::too_many_arguments)]
pub fn reproject_scalar_raster_crs(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    source_crs: InputCrs,
    affine: Option<[f64; 6]>,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> ReprojectedRaster {
    let eff_clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let (x_min, x_max, y_min, y_max) =
        projection_extent_bounds(*proj, eff_clon, target_lonlim, target_latlim, boundinglat);

    let total = out_rows.saturating_mul(out_cols);
    let mut values = vec![f64::NAN; total];
    let mut valid_mask = vec![false; total];

    let Some(mapper) = SourceMapper::new(extent, source_crs, affine, src_rows, src_cols) else {
        return ReprojectedRaster {
            width: out_cols,
            height: out_rows,
            values,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    };

    if src_rows == 0
        || src_cols == 0
        || out_rows == 0
        || out_cols == 0
        || src.len() != src_rows.saturating_mul(src_cols)
        || !x_min.is_finite()
        || !x_max.is_finite()
        || !y_min.is_finite()
        || !y_max.is_finite()
        || x_max <= x_min
        || y_max <= y_min
    {
        return ReprojectedRaster {
            width: out_cols,
            height: out_rows,
            values,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    }

    let dx = (x_max - x_min) / (out_cols as f64);
    let dy = (y_max - y_min) / (out_rows as f64);
    let tol = roundtrip_tol(*proj);

    for py in 0..out_rows {
        let y = y_max - ((py as f64) + 0.5) * dy;
        let row_offset = py * out_cols;
        for px in 0..out_cols {
            let x = x_min + ((px as f64) + 0.5) * dx;
            let Some((lon, lat)) = inverse_and_verify(x, y, *proj, eff_clon, tol) else {
                continue;
            };
            if !within_target_domain(lon, lat, *proj, target_lonlim, target_latlim, boundinglat) {
                continue;
            }
            let Some((u, v, wrap_x)) = mapper.lonlat_to_uv(lon, lat, src_rows, src_cols) else {
                continue;
            };
            if let Some(val) =
                sample_scalar(src, (src_rows, src_cols), (u, v), wrap_x, interp, nodata)
            {
                let idx = row_offset + px;
                values[idx] = val;
                valid_mask[idx] = true;
            }
        }
    }

    ReprojectedRaster {
        width: out_cols,
        height: out_rows,
        values,
        valid_mask,
        x_bounds: (x_min, x_max),
        y_bounds: (y_min, y_max),
    }
}

/// Reproject a 2D scalar lat/lon raster into any of the 51 built-in [`GeoProjection`]s,
/// honoring an axes `center_lon` shift and optional polar `boundinglat`.
#[allow(clippy::too_many_arguments)]
pub fn reproject_scalar_raster_shifted(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> ReprojectedRaster {
    reproject_scalar_raster_crs(
        src,
        src_rows,
        src_cols,
        extent,
        InputCrs::Geographic,
        None,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        center_lon,
        boundinglat,
        interp,
        nodata,
    )
}

/// Reproject a 2D scalar lat/lon raster into any of the 51 built-in [`GeoProjection`]s
/// via inverse-projection scanlines.
///
/// Outside-projection, outside-limb, out-of-extent, and nodata pixels are returned as
/// `f64::NAN` with `valid_mask[i] = false` so renderers composite them transparently.
#[allow(clippy::too_many_arguments)]
pub fn reproject_scalar_raster(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> ReprojectedRaster {
    reproject_scalar_raster_shifted(
        src,
        src_rows,
        src_cols,
        extent,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        0.0,
        None,
        interp,
        nodata,
    )
}

/// Reproject a straight RGBA8 raster in any built-in [`InputCrs`] with an optional 6-element
/// GDAL/GeoTIFF affine geotransform directly onto any of the 51 built-in [`GeoProjection`]s.
#[allow(clippy::too_many_arguments)]
pub fn reproject_rgba_raster_crs(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    source_crs: InputCrs,
    affine: Option<[f64; 6]>,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    interp: RasterInterp,
) -> ReprojectedRgbaRaster {
    let eff_clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let (x_min, x_max, y_min, y_max) =
        projection_extent_bounds(*proj, eff_clon, target_lonlim, target_latlim, boundinglat);

    let total = out_rows.saturating_mul(out_cols);
    let mut rgba = vec![0u8; total.saturating_mul(4)];
    let mut valid_mask = vec![false; total];

    let Some(mapper) = SourceMapper::new(extent, source_crs, affine, src_rows, src_cols) else {
        return ReprojectedRgbaRaster {
            width: out_cols,
            height: out_rows,
            rgba,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    };

    let expected_src = src_rows.saturating_mul(src_cols).saturating_mul(4);
    if src_rows == 0
        || src_cols == 0
        || out_rows == 0
        || out_cols == 0
        || src_rgba.len() != expected_src
        || !x_min.is_finite()
        || !x_max.is_finite()
        || !y_min.is_finite()
        || !y_max.is_finite()
        || x_max <= x_min
        || y_max <= y_min
    {
        return ReprojectedRgbaRaster {
            width: out_cols,
            height: out_rows,
            rgba,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    }

    let dx = (x_max - x_min) / (out_cols as f64);
    let dy = (y_max - y_min) / (out_rows as f64);
    let tol = roundtrip_tol(*proj);

    for py in 0..out_rows {
        let y = y_max - ((py as f64) + 0.5) * dy;
        let row_offset = py * out_cols;
        for px in 0..out_cols {
            let x = x_min + ((px as f64) + 0.5) * dx;
            let Some((lon, lat)) = inverse_and_verify(x, y, *proj, eff_clon, tol) else {
                continue;
            };
            if !within_target_domain(lon, lat, *proj, target_lonlim, target_latlim, boundinglat) {
                continue;
            }
            let Some((u, v, wrap_x)) = mapper.lonlat_to_uv(lon, lat, src_rows, src_cols) else {
                continue;
            };
            if let Some(px_rgba) = sample_rgba(src_rgba, src_rows, src_cols, u, v, wrap_x, interp) {
                let idx = row_offset + px;
                let base = idx * 4;
                rgba[base..base + 4].copy_from_slice(&px_rgba);
                valid_mask[idx] = true;
            }
        }
    }

    ReprojectedRgbaRaster {
        width: out_cols,
        height: out_rows,
        rgba,
        valid_mask,
        x_bounds: (x_min, x_max),
        y_bounds: (y_min, y_max),
    }
}

/// Reproject a straight RGBA8 satellite / basemap raster (`src_rows * src_cols * 4` bytes)
/// into any of the 51 built-in [`GeoProjection`]s, honoring an axes `center_lon` shift and
/// optional polar `boundinglat`.
#[allow(clippy::too_many_arguments)]
pub fn reproject_rgba_raster_shifted(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    interp: RasterInterp,
) -> ReprojectedRgbaRaster {
    reproject_rgba_raster_crs(
        src_rgba,
        src_rows,
        src_cols,
        extent,
        InputCrs::Geographic,
        None,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        center_lon,
        boundinglat,
        interp,
    )
}

/// Reproject a straight RGBA8 satellite / basemap raster (`src_rows * src_cols * 4` bytes)
/// into any of the 51 built-in [`GeoProjection`]s.
#[allow(clippy::too_many_arguments)]
pub fn reproject_rgba_raster(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    interp: RasterInterp,
) -> ReprojectedRgbaRaster {
    reproject_rgba_raster_shifted(
        src_rgba,
        src_rows,
        src_cols,
        extent,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        0.0,
        None,
        interp,
    )
}
