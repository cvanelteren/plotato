use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, Interpolation, SeriesSpec};
use plotato_geo::{
    GeoProjection, GeoRasterExtent, InputCrs, RasterInterp, reproject_rgba_raster_crs,
    reproject_scalar_raster_crs, source_raster_wgs84_bounds,
};
use plotato_style::Theme;
use serde::{Deserialize, Serialize};

/// Configuration for native pure-Rust reprojected geospatial rasters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoRasterConfig {
    /// Built-in colormap name (e.g. `"Viridis"`, `"Plasma"`, `"RdBu_r"`).
    /// Empty string falls back to `theme.cmap_sequential`.
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Resampling kernel (`RasterInterp::Bilinear` or `RasterInterp::Nearest`).
    pub interp: RasterInterp,
    /// Optional sentinel nodata value to mask out alongside `NaN`/`±Inf`.
    pub nodata: Option<f64>,
    /// Reprojected output height in pixels (default `256`).
    pub out_rows: usize,
    /// Reprojected output width in pixels (default `512`).
    pub out_cols: usize,
    /// Global raster opacity `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional series label.
    pub label: Option<String>,
    /// Layering hint (default `1`).
    pub zorder: i32,
    /// Input CRS of the source raster (default [`InputCrs::Geographic`]).
    #[serde(default)]
    pub source_crs: InputCrs,
    /// Optional 6-element GDAL/GeoTIFF affine geotransform
    /// `[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`.
    #[serde(default)]
    pub affine: Option<[f64; 6]>,
}

impl Default for GeoRasterConfig {
    fn default() -> Self {
        Self {
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            interp: RasterInterp::Bilinear,
            nodata: None,
            out_rows: 256,
            out_cols: 512,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs: InputCrs::Geographic,
            affine: None,
        }
    }
}

fn validate_geo_raster_geometry(
    kind: &str,
    extent: GeoRasterExtent,
    cfg: &GeoRasterConfig,
) -> Result<(), CoreError> {
    if !cfg.source_crs.is_valid() {
        return Err(CoreError::InvalidSpec(format!(
            "{kind} source_crs parameters are invalid: {:?}",
            cfg.source_crs
        )));
    }
    if let Some(gt) = cfg.affine {
        if gt.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidSpec(format!(
                "{kind} affine geotransform must be finite, got {gt:?}"
            )));
        }
        let det = gt[1] * gt[5] - gt[2] * gt[4];
        if !det.is_finite() || det.abs() <= 1e-24 {
            return Err(CoreError::InvalidSpec(format!(
                "{kind} affine geotransform is singular (det={det}): {gt:?}"
            )));
        }
    } else if !extent.is_valid() {
        return Err(CoreError::InvalidSpec(format!(
            "{kind} extent must be finite with non-zero span, got {extent:?}"
        )));
    }
    Ok(())
}

/// Reproject a 2D geographic scalar raster onto `ax`'s map projection (all 51 built-in
/// projections) via inverse-projection scanlines and append a transparent-masked
/// [`SeriesSpec::GeoRaster`] series.
///
/// Outside-projection, outside-limb, out-of-extent, and nodata pixels are stored as `NaN`
/// so SVG, PDF, CPU PNG, and WGPU renderers composite them 100% transparently with zero
/// opaque corner artifacts.
///
/// Returns the resolved `(vmin, vmax)` normalization bounds for colorbar binding.
pub fn apply_geo_raster(
    ax: &mut AxesSpec,
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    cfg: &GeoRasterConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if src_rows == 0 || src_cols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "geo_raster requires non-zero source shape, got {src_rows}x{src_cols}"
        )));
    }
    let expected = src_rows.checked_mul(src_cols).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "geo_raster source shape {src_rows}x{src_cols} overflows"
        ))
    })?;
    if src.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_raster data length ({}) != nrows*ncols ({expected})",
            src.len()
        )));
    }
    validate_geo_raster_geometry("geo_raster", extent, cfg)?;
    if cfg.out_rows == 0 || cfg.out_cols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "geo_raster out_shape must be non-zero, got {}x{}",
            cfg.out_rows, cfg.out_cols
        )));
    }
    if let Some(v) = cfg.vmin
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_raster vmin must be finite, got {v}"
        )));
    }
    if let Some(v) = cfg.vmax
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_raster vmax must be finite, got {v}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };

    let (proj, center_lon, lonlim, latlim, boundinglat) = match ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            ..
        } => (projection, center_lon, lonlim, latlim, boundinglat),
        _ => {
            let wgs_ext =
                source_raster_wgs84_bounds(src_rows, src_cols, extent, cfg.source_crs, cfg.affine)
                    .unwrap_or(GeoRasterExtent::global());
            (
                GeoProjection::PlateCarree,
                0.0,
                Some((
                    wgs_ext.lon_min.min(wgs_ext.lon_max),
                    wgs_ext.lon_min.max(wgs_ext.lon_max),
                )),
                Some((
                    wgs_ext.lat_min.min(wgs_ext.lat_max),
                    wgs_ext.lat_min.max(wgs_ext.lat_max),
                )),
                None,
            )
        }
    };

    let reproj = reproject_scalar_raster_crs(
        src,
        src_rows,
        src_cols,
        extent,
        cfg.source_crs,
        cfg.affine,
        &proj,
        cfg.out_cols,
        cfg.out_rows,
        lonlim,
        latlim,
        center_lon,
        boundinglat,
        cfg.interp,
        cfg.nodata,
    );

    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for &v in &reproj.values {
        if v.is_finite() {
            data_min = data_min.min(v);
            data_max = data_max.max(v);
        }
    }
    if !data_min.is_finite() || !data_max.is_finite() {
        for &v in src {
            let is_nd = cfg
                .nodata
                .is_some_and(|nd| !nd.is_nan() && (v - nd).abs() <= 1e-12 * nd.abs().max(1.0));
            if v.is_finite() && !is_nd {
                data_min = data_min.min(v);
                data_max = data_max.max(v);
            }
        }
    }
    let vmin = cfg
        .vmin
        .unwrap_or(if data_min.is_finite() { data_min } else { 0.0 });
    let vmax = cfg
        .vmax
        .unwrap_or(if data_max.is_finite() { data_max } else { 1.0 });

    let interpolation = match cfg.interp {
        RasterInterp::Nearest => Interpolation::Nearest,
        RasterInterp::Bilinear => Interpolation::Bilinear,
    };

    ax.add_series(SeriesSpec::GeoRaster {
        values: reproj.values,
        rgba: None,
        nrows: reproj.height,
        ncols: reproj.width,
        x_bounds: reproj.x_bounds,
        y_bounds: reproj.y_bounds,
        colormap: cmap_name,
        vmin: Some(vmin),
        vmax: Some(vmax),
        interpolation,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: cfg.label.clone(),
        zorder: cfg.zorder,
        source_crs: (!cfg.source_crs.is_geographic()).then_some(cfg.source_crs),
        affine: cfg.affine,
    });

    Ok((vmin, vmax))
}

/// Reproject a straight RGBA8 geographic raster (`src_rows * src_cols * 4` bytes) onto
/// `ax`'s map projection and append a [`SeriesSpec::GeoRaster`] series.
pub fn apply_geo_rgba_raster(
    ax: &mut AxesSpec,
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    cfg: &GeoRasterConfig,
) -> Result<(), CoreError> {
    if src_rows == 0 || src_cols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "geo_rgba_raster requires non-zero source shape, got {src_rows}x{src_cols}"
        )));
    }
    let expected = src_rows
        .checked_mul(src_cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "geo_rgba_raster source shape {src_rows}x{src_cols}x4 overflows"
            ))
        })?;
    if src_rgba.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_rgba_raster buffer length ({}) != nrows*ncols*4 ({expected})",
            src_rgba.len()
        )));
    }
    validate_geo_raster_geometry("geo_rgba_raster", extent, cfg)?;
    if cfg.out_rows == 0 || cfg.out_cols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "geo_rgba_raster out_shape must be non-zero, got {}x{}",
            cfg.out_rows, cfg.out_cols
        )));
    }

    let (proj, center_lon, lonlim, latlim, boundinglat) = match ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            ..
        } => (projection, center_lon, lonlim, latlim, boundinglat),
        _ => {
            let wgs_ext =
                source_raster_wgs84_bounds(src_rows, src_cols, extent, cfg.source_crs, cfg.affine)
                    .unwrap_or(GeoRasterExtent::global());
            (
                GeoProjection::PlateCarree,
                0.0,
                Some((
                    wgs_ext.lon_min.min(wgs_ext.lon_max),
                    wgs_ext.lon_min.max(wgs_ext.lon_max),
                )),
                Some((
                    wgs_ext.lat_min.min(wgs_ext.lat_max),
                    wgs_ext.lat_min.max(wgs_ext.lat_max),
                )),
                None,
            )
        }
    };

    let reproj = reproject_rgba_raster_crs(
        src_rgba,
        src_rows,
        src_cols,
        extent,
        cfg.source_crs,
        cfg.affine,
        &proj,
        cfg.out_cols,
        cfg.out_rows,
        lonlim,
        latlim,
        center_lon,
        boundinglat,
        cfg.interp,
    );

    let interpolation = match cfg.interp {
        RasterInterp::Nearest => Interpolation::Nearest,
        RasterInterp::Bilinear => Interpolation::Bilinear,
    };

    ax.add_series(SeriesSpec::GeoRaster {
        values: Vec::new(),
        rgba: Some(reproj.rgba),
        nrows: reproj.height,
        ncols: reproj.width,
        x_bounds: reproj.x_bounds,
        y_bounds: reproj.y_bounds,
        colormap: String::new(),
        vmin: None,
        vmax: None,
        interpolation,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: cfg.label.clone(),
        zorder: cfg.zorder,
        source_crs: (!cfg.source_crs.is_geographic()).then_some(cfg.source_crs),
        affine: cfg.affine,
    });

    Ok(())
}
