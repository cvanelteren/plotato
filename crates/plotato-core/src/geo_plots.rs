//! Native pure-Rust geographic choropleth engine.
//!
//! Renders country-level choropleths (backed by the bundled public-domain Natural Earth
//! 110m country polygons in [`plotato_geo::world_countries`]), GeoJSON choropleths
//! (backed by [`plotato_geo::parse_geojson_features`]), and arbitrary polygon-ring
//! choropleths onto any Plotato [`AxesSpec`] via [`PatchSpec::Polygon`] primitives so
//! SVG, PDF, and WGPU backends project and render them identically.

use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, Interpolation, PatchSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_geo::{
    GeoProjection, GeoRasterExtent, InputCrs, RasterInterp, reproject_rgba_raster_crs,
    reproject_scalar_raster_crs, source_raster_wgs84_bounds,
};
use plotato_style::{Color, Colormap, HatchPattern, Theme};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Configuration for native Rust geographic choropleth maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChoroplethConfig {
    /// Built-in colormap name (e.g. `"Viridis"`, `"Plasma"`, `"YlGnBu"`, `"RdBu_r"`).
    /// Empty string falls back to `theme.cmap_sequential`.
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Optional polygon border stroke color. Defaults to a subtle theme-aware separator.
    pub edgecolor: Option<Color>,
    /// Polygon border stroke width in points (default `0.45`; set `0.0` to disable edges).
    pub edgewidth: f64,
    /// Fill opacity `[0.0, 1.0]` for features with finite values (default `0.95`).
    pub alpha: f32,
    /// Fill color for features with missing / `NaN` values.
    /// Defaults to `#e4e0d8` on light themes and `#2b313c` on dark themes.
    pub missing_color: Option<Color>,
    /// Fill opacity `[0.0, 1.0]` for missing / `NaN` features (default `1.0`).
    pub missing_alpha: f32,
    /// Layering hint for choropleth polygons (default `2`).
    pub zorder: i32,
}

impl Default for ChoroplethConfig {
    fn default() -> Self {
        Self {
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            edgecolor: None,
            edgewidth: 0.45,
            alpha: 0.95,
            missing_color: None,
            missing_alpha: 1.0,
            zorder: 2,
        }
    }
}

fn clip_ring_lon_ge(ring: &[(f64, f64)], lo: f64) -> Vec<(f64, f64)> {
    if ring.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ring.len() + 2);
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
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

fn clip_ring_lon_le(ring: &[(f64, f64)], hi: f64) -> Vec<(f64, f64)> {
    if ring.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ring.len() + 2);
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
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

fn dedup_ring(pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for pt in pts {
        if !pt.0.is_finite() || !pt.1.is_finite() {
            continue;
        }
        let is_dup = out
            .last()
            .is_some_and(|&(px, py)| (px - pt.0).abs() < 1e-9 && (py - pt.1).abs() < 1e-9);
        if !is_dup {
            out.push(pt);
        }
    }
    if out.len() >= 2
        && (out[0].0 - out[out.len() - 1].0).abs() < 1e-9
        && (out[0].1 - out[out.len() - 1].1).abs() < 1e-9
    {
        out.pop();
    }
    out
}

/// Split a polygon ring cleanly at the `±180°` antimeridian when any non-polar edge
/// jumps across `±180°` or when longitudes extend outside `[-180°, 180°]` (e.g. `[0°, 360°]`).
///
/// Polar cap closing edges (such as Antarctica's `(180°, -90°) -> (-180°, -90°)`) are
/// preserved intact so polar continents render cleanly on global map projections.
pub(crate) fn split_antimeridian_ring(ring: &[(f64, f64)]) -> Vec<Vec<(f64, f64)>> {
    let base = dedup_ring(ring.to_vec());
    if base.len() < 3 {
        return Vec::new();
    }

    let n = base.len();
    let mut crosses_antimeridian = false;
    let mut outside_standard_range = false;
    for i in 0..n {
        let a = base[i];
        let b = base[(i + 1) % n];
        if a.0 < -180.001 || a.0 > 180.001 {
            outside_standard_range = true;
        }
        let is_polar_cap_edge = a.1.abs() >= 89.5 && b.1.abs() >= 89.5;
        if !is_polar_cap_edge && (b.0 - a.0).abs() > 180.0 {
            crosses_antimeridian = true;
        }
    }

    if !crosses_antimeridian && !outside_standard_range {
        return vec![base];
    }

    // Unwrap longitudes continuously along the ring to form a contiguous polygon in unwrapped lon.
    let mut unwrapped = Vec::with_capacity(n);
    unwrapped.push(base[0]);
    for &(lon, lat) in &base[1..] {
        let prev_lon = unwrapped.last().unwrap().0;
        let mut d = lon - prev_lon;
        while d > 180.0 {
            d -= 360.0;
        }
        while d < -180.0 {
            d += 360.0;
        }
        unwrapped.push((prev_lon + d, lat));
    }

    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    for &(lon, _) in &unwrapped {
        min_lon = min_lon.min(lon);
        max_lon = max_lon.max(lon);
    }
    if !min_lon.is_finite() || !max_lon.is_finite() {
        return Vec::new();
    }

    let k_min = ((min_lon + 180.0) / 360.0).floor() as i32;
    let k_max = ((max_lon + 180.0) / 360.0).floor() as i32;
    let mut pieces = Vec::new();
    for k in k_min..=k_max {
        let band_lo = (k as f64) * 360.0 - 180.0;
        let band_hi = (k as f64) * 360.0 + 180.0;
        if max_lon < band_lo - 1e-9 || min_lon > band_hi + 1e-9 {
            continue;
        }
        let clipped = clip_ring_lon_le(&clip_ring_lon_ge(&unwrapped, band_lo), band_hi);
        let shift = (k as f64) * 360.0;
        let shifted: Vec<(f64, f64)> = clipped
            .into_iter()
            .map(|(lon, lat)| ((lon - shift).clamp(-180.0, 180.0), lat.clamp(-90.0, 90.0)))
            .collect();
        let clean = dedup_ring(shifted);
        if clean.len() >= 3 {
            pieces.push(clean);
        }
    }
    pieces
}

fn default_missing_color(theme: &Theme) -> Color {
    if is_dark_theme(theme) {
        Color::from_rgba8(0x2b, 0x31, 0x3c, 255)
    } else {
        Color::from_rgba8(0xe4, 0xe0, 0xd8, 255)
    }
}

fn default_edge_color(theme: &Theme) -> Color {
    if is_dark_theme(theme) {
        Color::from_rgba8(0x16, 0x1b, 0x22, 220)
    } else {
        Color::from_rgba8(0xff, 0xff, 0xff, 220)
    }
}

/// Apply a choropleth over arbitrary polygon rings and per-feature scalar values.
///
/// Each feature's polygon rings are split cleanly at the antimeridian when needed,
/// colored via `cfg.colormap` (normalized with `ax.config.color_norm` over `(vmin, vmax)`),
/// and appended to `ax` as [`PatchSpec::Polygon`] primitives. Features with non-finite
/// (`NaN` / `±Inf`) values are rendered using `cfg.missing_color` (default `#e4e0d8` on
/// light themes, `#2b313c` on dark themes).
///
/// Returns the `(vmin, vmax)` bounds used for colormap normalization.
pub fn apply_choropleth(
    ax: &mut AxesSpec,
    rings_per_feature: &[Vec<Vec<(f64, f64)>>],
    values: &[f64],
    cfg: &ChoroplethConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if rings_per_feature.len() != values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "choropleth features ({}) and values ({}) must have equal length",
            rings_per_feature.len(),
            values.len()
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.as_str()
    } else {
        cfg.colormap.as_str()
    };
    let cmap = Colormap::by_name(cmap_name)?;

    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            data_min = data_min.min(v);
            data_max = data_max.max(v);
        }
    }

    let vmin = cfg
        .vmin
        .filter(|v| v.is_finite())
        .unwrap_or(if data_min.is_finite() { data_min } else { 0.0 });
    let vmax = cfg
        .vmax
        .filter(|v| v.is_finite())
        .unwrap_or(if data_max.is_finite() { data_max } else { 1.0 });

    let missing_col = cfg
        .missing_color
        .unwrap_or_else(|| default_missing_color(theme));
    let edgecolor = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        Some(cfg.edgecolor.unwrap_or_else(|| default_edge_color(theme)))
    } else {
        None
    };
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        cfg.edgewidth
    } else {
        0.0
    };
    let fill_alpha = cfg.alpha.clamp(0.0, 1.0);
    let missing_alpha = cfg.missing_alpha.clamp(0.0, 1.0);

    for (rings, &val) in rings_per_feature.iter().zip(values.iter()) {
        let (facecolor, alpha) = if val.is_finite() {
            let t = ax.config.color_norm.normalize(val, vmin, vmax);
            (cmap.sample(t), fill_alpha)
        } else {
            (missing_col, missing_alpha)
        };

        for ring in rings {
            for piece in split_antimeridian_ring(ring) {
                if piece.len() < 3 {
                    continue;
                }
                let points: Vec<[f64; 2]> =
                    piece.into_iter().map(|(lon, lat)| [lon, lat]).collect();
                ax.add_patch(PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                    exclude_from_bounds: false,
                });
            }
        }
    }

    Ok((vmin, vmax))
}

/// Apply a global country choropleth using all ~177 bundled Natural Earth 110m countries.
///
/// Each `(country_query, value)` pair is matched via [`plotato_geo::find_country`]
/// (accepting ISO-A3, ISO-A2, canonical names, and common aliases like `"UK"`, `"USA"`,
/// `"Holland"`). Matched countries with finite values are colored via `cfg.colormap`;
/// unmatched countries and countries with `NaN` values are filled with `cfg.missing_color`.
///
/// Returns the `(vmin, vmax)` bounds used for colormap normalization.
pub fn apply_country_choropleth(
    ax: &mut AxesSpec,
    country_values: &[(&str, f64)],
    cfg: &ChoroplethConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let mut by_iso3: HashMap<&'static str, f64> = HashMap::with_capacity(country_values.len());
    for &(query, val) in country_values {
        if let Some(rec) = plotato_geo::find_country(query) {
            by_iso3.insert(rec.iso_a3.as_str(), val);
        }
    }

    let countries = plotato_geo::world_countries();
    let mut rings_per_feature = Vec::with_capacity(countries.len());
    let mut values = Vec::with_capacity(countries.len());
    for rec in countries {
        rings_per_feature.push(rec.rings.clone());
        values.push(
            by_iso3
                .get(rec.iso_a3.as_str())
                .copied()
                .unwrap_or(f64::NAN),
        );
    }

    apply_choropleth(ax, &rings_per_feature, &values, cfg, theme)
}

fn extract_property_f64(props: &serde_json::Map<String, Value>, key: &str) -> f64 {
    match props.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Parse a GeoJSON document (`FeatureCollection`, `Feature`, `Polygon`, `MultiPolygon`,
/// or `GeometryCollection`) and apply a choropleth keyed by `value_property`.
///
/// Features missing `value_property` or holding non-numeric / `null` values are rendered
/// with `cfg.missing_color`. Returns the `(vmin, vmax)` bounds used for normalization.
pub fn apply_geojson_choropleth(
    ax: &mut AxesSpec,
    geojson: &str,
    value_property: &str,
    cfg: &ChoroplethConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let features = plotato_geo::parse_geojson_features(geojson).map_err(CoreError::InvalidSpec)?;
    let mut rings_per_feature = Vec::with_capacity(features.len());
    let mut values = Vec::with_capacity(features.len());
    for feat in features {
        let val = extract_property_f64(&feat.properties, value_property);
        rings_per_feature.push(feat.rings);
        values.push(val);
    }
    apply_choropleth(ax, &rings_per_feature, &values, cfg, theme)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    fn test_axes() -> AxesSpec {
        AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )
    }

    #[test]
    fn country_choropleth_draws_all_bundled_countries_and_colors_matches() {
        let mut ax = test_axes();
        let theme = Theme::default();
        let cfg = ChoroplethConfig::default();

        let (vmin, vmax) = apply_country_choropleth(
            &mut ax,
            &[
                ("USA", 10.0),
                ("FRA", 25.0),
                ("NOR", 40.0),
                ("UK", 50.0),
                ("Holland", 30.0),
            ],
            &cfg,
            &theme,
        )
        .unwrap();

        assert_eq!(vmin, 10.0);
        assert_eq!(vmax, 50.0);

        let expected_rings: usize = plotato_geo::world_countries()
            .iter()
            .map(|c| c.rings.len())
            .sum();
        assert_eq!(ax.patches.len(), expected_rings);
        assert!(ax.patches.len() >= 177);

        let missing = Color::from_rgba8(0xe4, 0xe0, 0xd8, 255);
        let cmap = Colormap::by_name("Viridis").unwrap();
        let low_col = cmap.sample(0.0);
        let high_col = cmap.sample(1.0);

        let mut saw_missing = false;
        let mut saw_low = false;
        let mut saw_high = false;
        for patch in &ax.patches {
            if let PatchSpec::Polygon { facecolor, .. } = patch {
                if *facecolor == missing {
                    saw_missing = true;
                }
                if *facecolor == low_col {
                    saw_low = true;
                }
                if *facecolor == high_col {
                    saw_high = true;
                }
            }
        }
        assert!(saw_missing, "unmatched countries should use missing_color");
        assert!(saw_low, "minimum country should map to cmap(0.0)");
        assert!(saw_high, "maximum country should map to cmap(1.0)");
    }

    #[test]
    fn dark_theme_uses_dark_missing_color() {
        let mut ax = test_axes();
        let theme = Theme::dark();
        let cfg = ChoroplethConfig::default();
        let (vmin, vmax) = apply_country_choropleth(&mut ax, &[], &cfg, &theme).unwrap();
        assert_eq!((vmin, vmax), (0.0, 1.0));
        let expected_dark_missing = Color::from_rgba8(0x2b, 0x31, 0x3c, 255);
        for patch in &ax.patches {
            match patch {
                PatchSpec::Polygon { facecolor, .. } => {
                    assert_eq!(*facecolor, expected_dark_missing);
                }
                other => panic!("unexpected patch variant: {other:?}"),
            }
        }
    }

    #[test]
    fn geojson_choropleth_handles_values_nan_and_missing_properties() {
        let mut ax = test_axes();
        let theme = Theme::default();
        let cfg = ChoroplethConfig {
            colormap: "Plasma".to_string(),
            ..ChoroplethConfig::default()
        };
        let geojson = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"score": 100.0},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-10, 40], [0, 40], [0, 50], [-10, 50], [-10, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"score": 200.0},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 40], [10, 40], [10, 50], [0, 50], [0, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"score": null},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[10, 40], [20, 40], [20, 50], [10, 50], [10, 40]]]
                    }
                }
            ]
        }"#;

        let (vmin, vmax) =
            apply_geojson_choropleth(&mut ax, geojson, "score", &cfg, &theme).unwrap();
        assert_eq!((vmin, vmax), (100.0, 200.0));
        assert_eq!(ax.patches.len(), 3);

        let missing = Color::from_rgba8(0xe4, 0xe0, 0xd8, 255);
        let plasma = Colormap::by_name("Plasma").unwrap();
        match &ax.patches[0] {
            PatchSpec::Polygon { facecolor, .. } => assert_eq!(*facecolor, plasma.sample(0.0)),
            _ => panic!("expected Polygon"),
        }
        match &ax.patches[1] {
            PatchSpec::Polygon { facecolor, .. } => assert_eq!(*facecolor, plasma.sample(1.0)),
            _ => panic!("expected Polygon"),
        }
        match &ax.patches[2] {
            PatchSpec::Polygon { facecolor, .. } => assert_eq!(*facecolor, missing),
            _ => panic!("expected Polygon"),
        }
    }

    #[test]
    fn antimeridian_crossing_ring_splits_cleanly_without_wrap_streaks() {
        let fiji_box = vec![
            (175.0, -18.0),
            (-175.0, -18.0),
            (-175.0, -16.0),
            (175.0, -16.0),
        ];
        let pieces = split_antimeridian_ring(&fiji_box);
        assert_eq!(pieces.len(), 2, "expected east and west split pieces");
        for piece in &pieces {
            assert!(piece.len() >= 3);
            for w in piece.windows(2) {
                assert!(
                    (w[1].0 - w[0].0).abs() <= 10.0,
                    "unexpected horizontal jump in split piece: {:?} -> {:?}",
                    w[0],
                    w[1]
                );
            }
        }
    }

    #[test]
    fn empty_and_mismatched_inputs_behave_cleanly() {
        let mut ax = test_axes();
        let theme = Theme::default();
        let cfg = ChoroplethConfig::default();

        // Empty input succeeds with default bounds and emits zero patches.
        let (vmin, vmax) = apply_choropleth(&mut ax, &[], &[], &cfg, &theme).unwrap();
        assert_eq!((vmin, vmax), (0.0, 1.0));
        assert!(ax.patches.is_empty());

        // Mismatched lengths return DataLengthMismatch error.
        let err = apply_choropleth(&mut ax, &[vec![]], &[], &cfg, &theme).unwrap_err();
        assert!(matches!(err, CoreError::DataLengthMismatch(_)));

        // All-NaN values use missing_color without failing.
        let ring = vec![vec![(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]];
        let (vmin, vmax) = apply_choropleth(&mut ax, &[ring], &[f64::NAN], &cfg, &theme).unwrap();
        assert_eq!((vmin, vmax), (0.0, 1.0));
        assert_eq!(ax.patches.len(), 1);
    }
}
