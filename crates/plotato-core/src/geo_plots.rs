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
    GeoProjection, GeoRasterExtent, HealpixOrder, InputCrs, RasterInterp, centers_to_corners_2d,
    healpix_cell_polygons, npix_to_nside, rasterize_healpix_map, reproject_rgba_raster_crs,
    reproject_scalar_raster_crs, source_raster_wgs84_bounds, tri_mesh_to_cells,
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

/// Split a polygon ring cleanly at the `±180°` antimeridian (or close polar caps) when
/// any non-polar edge jumps across `±180°`, when longitudes extend outside `[-180°, 180°]`
/// (e.g. `[0°, 360°]`), or when the ring encloses the North or South Pole.
pub(crate) fn split_antimeridian_ring(ring: &[(f64, f64)]) -> Vec<Vec<(f64, f64)>> {
    plotato_geo::split_polygon_antimeridian(ring, 0.0)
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

    let geo_ctx = match ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } => Some((projection, center_lon)),
        _ => None,
    };

    for (rings, &val) in rings_per_feature.iter().zip(values.iter()) {
        let (facecolor, alpha) = if val.is_finite() {
            let t = ax.config.color_norm.normalize(val, vmin, vmax);
            (cmap.sample(t), fill_alpha)
        } else {
            (missing_col, missing_alpha)
        };

        for ring in rings {
            let pieces = match geo_ctx {
                Some((proj, center_lon)) => {
                    plotato_geo::prepare_polygon_for_projection(ring, proj, center_lon)
                }
                None => split_antimeridian_ring(ring),
            };
            for piece in pieces {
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

/// Parse a GeoJSON or TopoJSON document (`FeatureCollection`, `Feature`, `Polygon`,
/// `MultiPolygon`, `GeometryCollection`, or TopoJSON `Topology`) and apply a choropleth
/// keyed by `value_property`.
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
    let features =
        plotato_geo::parse_geo_features_auto(geojson, None).map_err(CoreError::InvalidSpec)?;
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

/// Configuration for unstructured spherical polygon/cell meshes (`SeriesSpec::GeoMesh`,
/// e.g., MPAS/Voronoi, ICON/Triangular, H3 hexagonal grids, and vector HEALPix cells)
/// and curvilinear 2D grids (`SeriesSpec::QuadMesh`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoMeshConfig {
    /// Built-in or custom colormap name (empty falls back to `theme.cmap_sequential`).
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Fill opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional cell outline color (`None` disables explicit cell borders).
    pub edgecolor: Option<Color>,
    /// Optional cell border width in points (`None` defaults to `0.4` when `edgecolor` is set).
    pub linewidth: Option<f64>,
    /// Optional series label.
    pub label: Option<String>,
    /// Layering hint (default `1`).
    pub zorder: i32,
}

impl Default for GeoMeshConfig {
    fn default() -> Self {
        Self {
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        }
    }
}

/// Configuration for native pure-Rust HEALPix spherical pixel map rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealpixConfig {
    /// HEALPix pixel ordering (`HealpixOrder::Ring` or `HealpixOrder::Nested`).
    pub order: HealpixOrder,
    /// Built-in or custom colormap name (empty falls back to `theme.cmap_sequential`).
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// When `true` (default), directly rasterize pixels via inverse projection into a
    /// [`SeriesSpec::GeoRaster`] (`O(out_rows * out_cols)`, fast even for `Nside >= 1024`).
    /// When `false`, emit vector spherical diamond cells via [`SeriesSpec::GeoMesh`].
    pub rasterize: bool,
    /// Output raster height in pixels when `rasterize == true` (default `256`).
    pub out_rows: usize,
    /// Output raster width in pixels when `rasterize == true` (default `512`).
    pub out_cols: usize,
    /// Segments per HEALPix diamond edge when `rasterize == false` (default `2`).
    pub boundary_step: usize,
    /// Optional sentinel nodata value masked alongside `NaN`/`Inf`.
    pub nodata: Option<f64>,
    /// Global opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional cell outline color (used when `rasterize == false`).
    pub edgecolor: Option<Color>,
    /// Optional cell border width in points (used when `rasterize == false`).
    pub linewidth: Option<f64>,
    /// Optional series label.
    pub label: Option<String>,
    /// Layering hint (default `1`).
    pub zorder: i32,
}

impl Default for HealpixConfig {
    fn default() -> Self {
        Self {
            order: HealpixOrder::Ring,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            rasterize: true,
            out_rows: 256,
            out_cols: 512,
            boundary_step: 2,
            nodata: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        }
    }
}

fn resolve_finite_bounds(
    values: &[f64],
    vmin: Option<f64>,
    vmax: Option<f64>,
    nodata: Option<f64>,
) -> (f64, f64) {
    let mut lo_data = f64::INFINITY;
    let mut hi_data = f64::NEG_INFINITY;
    for &v in values {
        let is_nd =
            nodata.is_some_and(|nd| !nd.is_nan() && (v - nd).abs() <= 1e-12 * nd.abs().max(1.0));
        if v.is_finite() && !is_nd {
            lo_data = lo_data.min(v);
            hi_data = hi_data.max(v);
        }
    }
    let lo = vmin
        .filter(|v| v.is_finite())
        .unwrap_or(if lo_data.is_finite() { lo_data } else { 0.0 });
    let hi = vmax
        .filter(|v| v.is_finite())
        .unwrap_or(if hi_data.is_finite() { hi_data } else { 1.0 });
    (lo, hi)
}

/// Append a curvilinear 2D grid `(lon2d, lat2d, values)` as a [`SeriesSpec::QuadMesh`].
///
/// Accepts EITHER explicit corner grids of shape `(nrows + 1, ncols + 1)` OR cell-center
/// grids of shape `(nrows, ncols)` (automatically extrapolated to `(nrows + 1, ncols + 1)`
/// with spherical antimeridian unwrapping on Geo axes).
///
/// Returns the resolved `(vmin, vmax)` normalization bounds.
#[allow(clippy::too_many_arguments)]
pub fn apply_curvilinear_quadmesh(
    ax: &mut AxesSpec,
    lon2d: &[f64],
    lat2d: &[f64],
    values: &[f64],
    nrows: usize,
    ncols: usize,
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if nrows == 0 || ncols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "curvilinear quadmesh requires non-zero shape, got {nrows}x{ncols}"
        )));
    }
    let n_cells = nrows.checked_mul(ncols).ok_or_else(|| {
        CoreError::InvalidSpec(format!("curvilinear quadmesh {nrows}x{ncols} overflows"))
    })?;
    if values.len() != n_cells {
        return Err(CoreError::DataLengthMismatch(format!(
            "curvilinear quadmesh values.len() ({}) != nrows*ncols ({n_cells})",
            values.len()
        )));
    }
    let n_corners = (nrows + 1).checked_mul(ncols + 1).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "curvilinear quadmesh corners ({}+1)x({}+1) overflows",
            nrows, ncols
        ))
    })?;

    let is_geo = matches!(ax.projection, AxesProjection::Geo { .. });
    let (x_edges, y_edges) = if lon2d.len() == n_corners && lat2d.len() == n_corners {
        (lon2d.to_vec(), lat2d.to_vec())
    } else if lon2d.len() == n_cells && lat2d.len() == n_cells {
        centers_to_corners_2d(lon2d, lat2d, nrows, ncols, is_geo).ok_or_else(|| {
            CoreError::InvalidSpec(
                "curvilinear quadmesh failed to extrapolate cell centers to corners".to_string(),
            )
        })?
    } else {
        return Err(CoreError::DataLengthMismatch(format!(
            "curvilinear quadmesh expects lon2d/lat2d len {} (corners) or {} (centers), got {} and {}",
            n_corners,
            n_cells,
            lon2d.len(),
            lat2d.len()
        )));
    };

    if let Some(lw) = cfg.linewidth
        && (!lw.is_finite() || lw < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "curvilinear quadmesh linewidth must be finite and >= 0, got {lw}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };
    let (lo, hi) = resolve_finite_bounds(values, cfg.vmin, cfg.vmax, None);

    ax.add_series(SeriesSpec::QuadMesh {
        x_edges,
        y_edges,
        z: values.to_vec(),
        nrows,
        ncols,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        alpha: cfg.alpha.clamp(0.0, 1.0),
        edgecolor: cfg.edgecolor,
        linewidth: cfg.linewidth,
        label: cfg.label.clone(),
        zorder: cfg.zorder,
    });
    Ok((lo, hi))
}

/// Append an unstructured spherical polygon/cell mesh in flat CSR layout `(lons, lats, cell_offsets, values)`
/// as a [`SeriesSpec::GeoMesh`].
///
/// Supports MPAS/Voronoi polygons, ICON/triangular cells, H3 hexagons, and arbitrary spherical N-gons.
/// Returns the resolved `(vmin, vmax)` normalization bounds.
pub fn apply_geo_mesh(
    ax: &mut AxesSpec,
    lons: Vec<f64>,
    lats: Vec<f64>,
    cell_offsets: Vec<usize>,
    values: Vec<f64>,
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if lons.len() != lats.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_mesh lons.len() ({}) != lats.len() ({})",
            lons.len(),
            lats.len()
        )));
    }
    if cell_offsets.len() != values.len() + 1 {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_mesh cell_offsets.len() ({}) != values.len() + 1 ({})",
            cell_offsets.len(),
            values.len() + 1
        )));
    }
    if cell_offsets.first().copied() != Some(0)
        || cell_offsets.last().copied() != Some(lons.len())
        || cell_offsets.windows(2).any(|w| w[1] < w[0])
    {
        return Err(CoreError::InvalidSpec(
            "geo_mesh cell_offsets must start at 0, be non-decreasing, and end at lons.len()"
                .to_string(),
        ));
    }
    if let Some(lw) = cfg.linewidth
        && (!lw.is_finite() || lw < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_mesh linewidth must be finite and >= 0, got {lw}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };
    let (lo, hi) = resolve_finite_bounds(&values, cfg.vmin, cfg.vmax, None);

    ax.add_series(SeriesSpec::GeoMesh {
        lons,
        lats,
        cell_offsets,
        values,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        alpha: cfg.alpha.clamp(0.0, 1.0),
        edgecolor: cfg.edgecolor,
        linewidth: cfg.linewidth,
        label: cfg.label.clone(),
        zorder: cfg.zorder,
    });
    Ok((lo, hi))
}

/// Append an unstructured spherical cell mesh from per-cell vertex rings `cells[i] = &[(lon, lat)]`
/// and per-cell scalar `values`.
pub fn apply_geo_mesh_rings(
    ax: &mut AxesSpec,
    cells: &[Vec<(f64, f64)>],
    values: &[f64],
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if cells.len() != values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_mesh cells.len() ({}) != values.len() ({})",
            cells.len(),
            values.len()
        )));
    }
    let total_verts: usize = cells.iter().map(Vec::len).sum();
    let mut lons = Vec::with_capacity(total_verts);
    let mut lats = Vec::with_capacity(total_verts);
    let mut cell_offsets = Vec::with_capacity(cells.len() + 1);
    cell_offsets.push(0);
    for ring in cells {
        for &(lon, lat) in ring {
            lons.push(lon);
            lats.push(lat);
        }
        cell_offsets.push(lons.len());
    }
    apply_geo_mesh(ax, lons, lats, cell_offsets, values.to_vec(), cfg, theme)
}

/// Append a triangular spherical mesh (e.g. ICON atmosphere/ocean grid) from `(lons, lats, triangles, values)`.
///
/// Accepts EITHER per-triangle `values.len() == triangles.len()` OR per-vertex `values.len() == lons.len()`.
pub fn apply_geo_trimesh(
    ax: &mut AxesSpec,
    lons: &[f64],
    lats: &[f64],
    triangles: &[[u32; 3]],
    values: &[f64],
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let (cl, ca, offsets, vals) =
        tri_mesh_to_cells(lons, lats, triangles, values).ok_or_else(|| {
            CoreError::DataLengthMismatch(format!(
                "geo_trimesh incompatible inputs: verts={}, tris={}, values={}",
                lons.len(),
                triangles.len(),
                values.len()
            ))
        })?;
    apply_geo_mesh(ax, cl, ca, offsets, vals, cfg, theme)
}

/// Render a HEALPix spherical pixel map (`values.len() == 12 * nside^2`, RING or NESTED) onto `ax`.
///
/// In default rasterized mode (`cfg.rasterize == true`), directly rasterizes HEALPix pixels
/// in a single pure-Rust inverse-projection scanline pass (`O(out_rows * out_cols)`), emitting
/// a transparent-masked [`SeriesSpec::GeoRaster`]. When `cfg.rasterize == false`, computes
/// exact spherical HEALPix pixel boundaries and emits a [`SeriesSpec::GeoMesh`].
///
/// Returns the resolved `(vmin, vmax)` normalization bounds.
pub fn apply_healpix(
    ax: &mut AxesSpec,
    values: &[f64],
    cfg: &HealpixConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let nside = npix_to_nside(values.len()).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "healpix values length ({}) must equal 12 * nside^2 for a power-of-2 nside",
            values.len()
        ))
    })?;
    if let Some(v) = cfg.vmin
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "healpix vmin must be finite, got {v}"
        )));
    }
    if let Some(v) = cfg.vmax
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "healpix vmax must be finite, got {v}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };

    if !cfg.rasterize {
        let (lons, lats, offsets) =
            healpix_cell_polygons(nside, cfg.order, cfg.boundary_step.max(1)).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "healpix failed to generate spherical boundaries for nside={nside}"
                ))
            })?;
        let cleaned_vals: Vec<f64> = values
            .iter()
            .map(|&v| {
                let is_nd = cfg
                    .nodata
                    .is_some_and(|nd| !nd.is_nan() && (v - nd).abs() <= 1e-12 * nd.abs().max(1.0));
                if v.is_finite() && !is_nd { v } else { f64::NAN }
            })
            .collect();
        let mesh_cfg = GeoMeshConfig {
            colormap: cmap_name,
            vmin: cfg.vmin,
            vmax: cfg.vmax,
            alpha: cfg.alpha,
            edgecolor: cfg.edgecolor,
            linewidth: cfg.linewidth,
            label: cfg.label.clone(),
            zorder: cfg.zorder,
        };
        return apply_geo_mesh(ax, lons, lats, offsets, cleaned_vals, &mesh_cfg, theme);
    }

    if cfg.out_rows == 0 || cfg.out_cols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "healpix out_shape must be non-zero, got {}x{}",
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
        _ => (GeoProjection::PlateCarree, 0.0, None, None, None),
    };

    let reproj = rasterize_healpix_map(
        values,
        cfg.order,
        &proj,
        cfg.out_cols,
        cfg.out_rows,
        lonlim,
        latlim,
        center_lon,
        boundinglat,
        cfg.nodata,
    )
    .ok_or_else(|| {
        CoreError::InvalidSpec("healpix rasterization failed for target projection".to_string())
    })?;

    let (lo, hi) = resolve_finite_bounds(&reproj.values, cfg.vmin, cfg.vmax, None);
    let (lo, hi) = if !reproj.values.iter().any(|v| v.is_finite()) {
        resolve_finite_bounds(values, cfg.vmin, cfg.vmax, cfg.nodata)
    } else {
        (lo, hi)
    };

    ax.add_series(SeriesSpec::GeoRaster {
        values: reproj.values,
        rgba: None,
        nrows: reproj.height,
        ncols: reproj.width,
        x_bounds: reproj.x_bounds,
        y_bounds: reproj.y_bounds,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        interpolation: Interpolation::Nearest,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: cfg.label.clone(),
        zorder: cfg.zorder,
        source_crs: None,
        affine: None,
    });

    Ok((lo, hi))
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
