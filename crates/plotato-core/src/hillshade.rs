//! Native pure-Rust terrain hillshading and 3D draped elevation relief builders.
//!
//! Connects [`plotato_geo::hillshade`] (Horn 1981 single-source & Swiss multi-directional
//! shaded relief) with Plotato's split sea-level hypsometric colormaps (`topo_hypsometric`,
//! `swiss_relief`, `ocean_bathy`, `etopo_editorial`) and [`ColorNorm::SeaLevel`], emitting
//! transparent-masked [`SeriesSpec::GeoRaster`] layers on both 2D Cartesian and Geo axes
//! and vertex-colored [`SeriesSpec::Surface3D`] relief meshes on 3D axes.

use std::collections::HashMap;

use crate::CoreError;
use crate::camera::Camera3D;
use crate::geo_plots::{GeoRasterConfig, apply_geo_rgba_raster};
use crate::norm::ColorNorm;
use crate::spec::{AxesProjection, AxesSpec, Interpolation, SeriesSpec};
use plotato_geo::{
    BlendMode, GeoRasterExtent, InputCrs, LightSource, RasterInterp, blend_rgba, compute_hillshade,
};
use plotato_style::{Color, Colormap, Theme, is_hypsometric_colormap};
use serde::{Deserialize, Serialize};

/// Configuration for 2D / Geo terrain hillshading (`apply_hillshade`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillshadeConfig {
    /// Optional colormap name draped under the hillshade (`Some("topo_hypsometric")` by default).
    /// Set to `None` (or empty string) for pure monochrome grayscale relief.
    pub colormap: Option<String>,
    /// Optional explicit lower elevation bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper elevation bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Optional color normalization. When `None` and `colormap` is one of the split hypsometric
    /// palettes (`topo_hypsometric`, `swiss_relief`, `ocean_bathy`, `etopo_editorial`) with data
    /// spanning `0.0`, automatically anchors with [`ColorNorm::SeaLevel { sea_level: 0.0 }`].
    pub color_norm: Option<ColorNorm>,
    /// Illumination model (defaults to Swiss multi-directional relief at `azdeg=315, altdeg=45`).
    pub light: LightSource,
    /// Compositing blend mode (`Hsv`, `Overlay`, `Soft`, `Multiply`).
    pub blend_mode: BlendMode,
    /// Vertical exaggeration multiplier applied to terrain slopes (default `1.0`).
    pub vert_exag: f64,
    /// Horizontal cell spacing along X / East (default `1.0`).
    pub dx: f64,
    /// Horizontal cell spacing along Y / North (default `1.0`).
    pub dy: f64,
    /// Shading contrast fraction (`0.0` = unshaded base color, `1.0` = full relief; default `1.0`).
    pub fraction: f64,
    /// Spatial extent `[xmin, xmax, ymin, ymax]` (data coords on 2D axes; lon/lat or source CRS
    /// bounds on Geo axes). Defaults to `[0, ncols, 0, nrows]` on 2D axes and global
    /// `[-180, 180, -90, 90]` on Geo axes.
    pub extent: Option<[f64; 4]>,
    /// `false` = north-up (`origin="upper"`, row 0 at top); `true` = south-up (`origin="lower"`).
    pub origin_lower: bool,
    /// Raster resampling kernel (`Bilinear` or `Nearest`).
    pub interp: RasterInterp,
    /// Optional sentinel nodata value masked alongside `NaN`/`Inf`.
    pub nodata: Option<f64>,
    /// Reprojected output height in pixels on Geo axes (default `256`).
    pub out_rows: usize,
    /// Reprojected output width in pixels on Geo axes (default `512`).
    pub out_cols: usize,
    /// Global raster opacity `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional series label.
    pub label: Option<String>,
    /// Layering hint (default `1`).
    pub zorder: i32,
    /// Source CRS when plotting on Geo axes (default [`InputCrs::Geographic`]).
    #[serde(default)]
    pub source_crs: InputCrs,
    /// Optional 6-element GDAL affine geotransform on Geo axes.
    #[serde(default)]
    pub affine: Option<[f64; 6]>,
}

impl Default for HillshadeConfig {
    fn default() -> Self {
        Self {
            colormap: Some("topo_hypsometric".to_string()),
            vmin: None,
            vmax: None,
            color_norm: None,
            light: LightSource::swiss(315.0, 45.0),
            blend_mode: BlendMode::Soft,
            vert_exag: 1.0,
            dx: 1.0,
            dy: 1.0,
            fraction: 1.0,
            extent: None,
            origin_lower: false,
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

/// Configuration for 3D draped shaded elevation relief (`apply_drape_terrain`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrapeTerrainConfig {
    /// Optional colormap draped onto the 3D elevation mesh (default `Some("topo_hypsometric")`).
    /// Set to `None` (or empty string) for monochrome shaded relief.
    pub colormap: Option<String>,
    /// Optional lower elevation bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional upper elevation bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Optional color normalization (auto-selects [`ColorNorm::SeaLevel`] for split hypsometric
    /// colormaps spanning `0.0` when `None`).
    pub color_norm: Option<ColorNorm>,
    /// Illumination model (defaults to Swiss multi-directional relief at `azdeg=315, altdeg=45`).
    pub light: LightSource,
    /// Compositing blend mode (`Hsv`, `Overlay`, `Soft`, `Multiply`).
    pub blend_mode: BlendMode,
    /// Vertical exaggeration factor for hillshade gradient computation (default `1.0`).
    pub vert_exag: f64,
    /// Optional explicit X spacing override (inferred automatically from `x` grid when `None`).
    pub dx: Option<f64>,
    /// Optional explicit Y spacing override (inferred automatically from `y` grid when `None`).
    pub dy: Option<f64>,
    /// Shading contrast fraction (default `1.0`).
    pub fraction: f64,
    /// Overlay mesh wireframe grid lines (default `false`).
    pub wireframe: bool,
    /// Surface opacity `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional series label.
    pub label: Option<String>,
}

impl Default for DrapeTerrainConfig {
    fn default() -> Self {
        Self {
            colormap: Some("topo_hypsometric".to_string()),
            vmin: None,
            vmax: None,
            color_norm: None,
            light: LightSource::swiss(315.0, 45.0),
            blend_mode: BlendMode::Soft,
            vert_exag: 1.0,
            dx: None,
            dy: None,
            fraction: 1.0,
            wireframe: false,
            alpha: 1.0,
            label: None,
        }
    }
}

#[inline]
fn is_nodata_val(v: f64, nodata: Option<f64>) -> bool {
    if !v.is_finite() {
        return true;
    }
    if let Some(nd) = nodata
        && nd.is_finite()
    {
        let tol = 1e-12 * nd.abs().max(1.0);
        if (v - nd).abs() <= tol {
            return true;
        }
    }
    false
}

fn resolve_cmap_ref(
    name: &str,
    custom_cmaps: &HashMap<String, Vec<[u8; 4]>>,
) -> Result<Colormap, CoreError> {
    if let Some(lut) = custom_cmaps.get(name) {
        return Ok(Colormap::from_rgba_lut(name, lut.clone()));
    }
    Colormap::by_name(name).map_err(CoreError::Style)
}

fn flip_rgba_rows(rgba: &[u8], nrows: usize, ncols: usize) -> Vec<u8> {
    let row_bytes = ncols * 4;
    let mut out = vec![0u8; rgba.len()];
    for r in 0..nrows {
        let src_start = (nrows - 1 - r) * row_bytes;
        let dst_start = r * row_bytes;
        out[dst_start..dst_start + row_bytes]
            .copy_from_slice(&rgba[src_start..src_start + row_bytes]);
    }
    out
}

/// Compute a straight RGBA8 hillshaded relief image (`nrows * ncols * 4`) from a 2D elevation grid.
///
/// When `colormap` is `Some(cmap)`, elevations are normalized with `eff_norm` into `cmap` and
/// composited with the hillshade intensity via `blend_mode`. When `colormap` is `None`, pure
/// grayscale illumination `[g, g, g, 255]` is produced. Non-finite or `nodata` pixels become
/// transparent `[0, 0, 0, 0]`.
///
/// Returns `(rgba_bytes, resolved_vmin, resolved_vmax, effective_color_norm)`.
#[allow(clippy::too_many_arguments)]
pub fn shade_elevation_rgba(
    elevation: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: Option<&Colormap>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: Option<&ColorNorm>,
    light: &LightSource,
    blend_mode: BlendMode,
    vert_exag: f64,
    dx: f64,
    dy: f64,
    fraction: f64,
    nodata: Option<f64>,
    origin_lower: bool,
) -> Result<(Vec<u8>, f64, f64, ColorNorm), CoreError> {
    if nrows == 0 || ncols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "hillshade requires non-zero shape, got {nrows}x{ncols}"
        )));
    }
    let expected = nrows.checked_mul(ncols).ok_or_else(|| {
        CoreError::InvalidSpec(format!("hillshade shape {nrows}x{ncols} overflows"))
    })?;
    if elevation.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "hillshade elevation length ({}) != nrows*ncols ({expected})",
            elevation.len()
        )));
    }
    if let Some(v) = vmin
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "hillshade vmin must be finite, got {v}"
        )));
    }
    if let Some(v) = vmax
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "hillshade vmax must be finite, got {v}"
        )));
    }

    // Mask nodata values to NaN so gradients & colors treat them uniformly as transparent.
    let mut cleaned = Vec::with_capacity(expected);
    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for &v in elevation {
        if is_nodata_val(v, nodata) {
            cleaned.push(f64::NAN);
        } else {
            data_min = data_min.min(v);
            data_max = data_max.max(v);
            cleaned.push(v);
        }
    }

    let lo = vmin.unwrap_or(if data_min.is_finite() { data_min } else { 0.0 });
    let hi = vmax.unwrap_or(if data_max.is_finite() { data_max } else { 1.0 });

    let eff_norm = if let Some(n) = color_norm {
        n.clone()
    } else if let Some(cm) = colormap
        && is_hypsometric_colormap(&cm.name)
        && lo < 0.0
        && hi > 0.0
    {
        ColorNorm::sea_level()
    } else {
        ColorNorm::Linear
    };

    let intensity = compute_hillshade(
        &cleaned,
        nrows,
        ncols,
        light,
        vert_exag,
        dx,
        dy,
        origin_lower,
    )
    .map_err(CoreError::InvalidSpec)?;

    if let Some(cmap) = colormap {
        let mut base_rgba = vec![0u8; expected * 4];
        for (idx, &v) in cleaned.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let t = eff_norm.normalize(v, lo, hi);
            let px = cmap.sample(t).to_rgba8();
            let base = idx * 4;
            base_rgba[base..base + 4].copy_from_slice(&px);
        }
        let shaded = blend_rgba(
            &base_rgba, &intensity, nrows, ncols, blend_mode, fraction, light,
        )
        .map_err(CoreError::InvalidSpec)?;
        Ok((shaded, lo, hi, eff_norm))
    } else {
        let mut gray_rgba = vec![0u8; expected * 4];
        for (idx, &iv) in intensity.iter().enumerate() {
            if !iv.is_finite() {
                continue;
            }
            let i_eff = (0.5 + fraction * (iv.clamp(0.0, 1.0) - 0.5)).clamp(0.0, 1.0);
            let g = (i_eff * 255.0).round() as u8;
            let base = idx * 4;
            gray_rgba[base] = g;
            gray_rgba[base + 1] = g;
            gray_rgba[base + 2] = g;
            gray_rgba[base + 3] = 255;
        }
        Ok((gray_rgba, lo, hi, eff_norm))
    }
}

/// Compute pure-Rust terrain hillshading and attach it to `ax` (works on BOTH regular 2D
/// Cartesian axes and projected Geo axes across all 51 built-in projections).
///
/// Returns `(vmin, vmax)` used for colormap normalization (suitable for colorbar binding).
pub fn apply_hillshade(
    ax: &mut AxesSpec,
    elevation: &[f64],
    nrows: usize,
    ncols: usize,
    cfg: &HillshadeConfig,
    custom_cmaps: &HashMap<String, Vec<[u8; 4]>>,
    _theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if !cfg.alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "hillshade alpha must be finite, got {}",
            cfg.alpha
        )));
    }
    let cmap_opt = match cfg.colormap.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(name) => Some(resolve_cmap_ref(name, custom_cmaps)?),
    };
    let explicit_or_axes_norm = cfg.color_norm.as_ref().or_else(|| {
        if ax.config.color_norm != ColorNorm::Linear {
            Some(&ax.config.color_norm)
        } else {
            None
        }
    });

    let (rgba, lo, hi, eff_norm) = shade_elevation_rgba(
        elevation,
        nrows,
        ncols,
        cmap_opt.as_ref(),
        cfg.vmin,
        cfg.vmax,
        explicit_or_axes_norm,
        &cfg.light,
        cfg.blend_mode,
        cfg.vert_exag,
        cfg.dx,
        cfg.dy,
        cfg.fraction,
        cfg.nodata,
        cfg.origin_lower,
    )?;

    if cfg.color_norm.is_some() || matches!(eff_norm, ColorNorm::SeaLevel { .. }) {
        ax.config.color_norm = eff_norm;
    }

    // GeoRaster stores row 0 at top (north / y_bounds.1). Flip if source was origin_lower.
    let rgba_top_down = if cfg.origin_lower {
        flip_rgba_rows(&rgba, nrows, ncols)
    } else {
        rgba
    };

    if matches!(ax.projection, AxesProjection::Geo { .. }) {
        let extent = match cfg.extent {
            Some([x0, x1, y0, y1]) => GeoRasterExtent::new(x0, x1, y0, y1),
            None => GeoRasterExtent::global(),
        };
        let geo_cfg = GeoRasterConfig {
            colormap: cfg.colormap.clone().unwrap_or_default(),
            vmin: Some(lo),
            vmax: Some(hi),
            interp: cfg.interp,
            nodata: cfg.nodata,
            out_rows: cfg.out_rows,
            out_cols: cfg.out_cols,
            alpha: cfg.alpha.clamp(0.0, 1.0),
            label: cfg.label.clone(),
            zorder: cfg.zorder,
            source_crs: cfg.source_crs,
            affine: cfg.affine,
        };
        apply_geo_rgba_raster(ax, &rgba_top_down, nrows, ncols, extent, &geo_cfg)?;
    } else {
        let (x_bounds, y_bounds) = match cfg.extent {
            Some([x0, x1, y0, y1]) => {
                if !x0.is_finite()
                    || !x1.is_finite()
                    || !y0.is_finite()
                    || !y1.is_finite()
                    || x0 == x1
                    || y0 == y1
                {
                    return Err(CoreError::InvalidSpec(format!(
                        "hillshade extent must be finite with non-zero span, got {:?}",
                        cfg.extent
                    )));
                }
                ((x0, x1), (y0, y1))
            }
            None => ((0.0, ncols as f64), (0.0, nrows as f64)),
        };
        let interpolation = match cfg.interp {
            RasterInterp::Nearest => Interpolation::Nearest,
            RasterInterp::Bilinear => Interpolation::Bilinear,
        };
        ax.add_series(SeriesSpec::GeoRaster {
            values: Vec::new(),
            rgba: Some(rgba_top_down),
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap: cfg.colormap.clone().unwrap_or_default(),
            vmin: Some(lo),
            vmax: Some(hi),
            interpolation,
            alpha: cfg.alpha.clamp(0.0, 1.0),
            label: cfg.label.clone(),
            zorder: cfg.zorder,
            source_crs: None,
            affine: None,
        });
    }

    Ok((lo, hi))
}

fn infer_grid_spacing_and_origin(
    x: &[f64],
    y: &[f64],
    nrows: usize,
    ncols: usize,
) -> (f64, f64, bool) {
    let is_1d = x.len() == ncols && y.len() == nrows;
    let (dx_est, dy_est, y_ascending) = if is_1d {
        let mut dx_sum = 0.0;
        let mut dx_cnt = 0usize;
        for c in 0..(ncols - 1) {
            let d = (x[c + 1] - x[c]).abs();
            if d.is_finite() && d > 1e-15 {
                dx_sum += d;
                dx_cnt += 1;
            }
        }
        let mut dy_sum = 0.0;
        let mut dy_cnt = 0usize;
        for r in 0..(nrows - 1) {
            let d = (y[r + 1] - y[r]).abs();
            if d.is_finite() && d > 1e-15 {
                dy_sum += d;
                dy_cnt += 1;
            }
        }
        let y_asc = y[nrows - 1] >= y[0];
        (
            if dx_cnt > 0 {
                dx_sum / dx_cnt as f64
            } else {
                1.0
            },
            if dy_cnt > 0 {
                dy_sum / dy_cnt as f64
            } else {
                1.0
            },
            y_asc,
        )
    } else {
        let mut dx_sum = 0.0;
        let mut dx_cnt = 0usize;
        let mid_r = nrows / 2;
        for c in 0..(ncols - 1) {
            let d = (x[mid_r * ncols + c + 1] - x[mid_r * ncols + c]).abs();
            if d.is_finite() && d > 1e-15 {
                dx_sum += d;
                dx_cnt += 1;
            }
        }
        let mut dy_sum = 0.0;
        let mut dy_cnt = 0usize;
        let mid_c = ncols / 2;
        for r in 0..(nrows - 1) {
            let d = (y[(r + 1) * ncols + mid_c] - y[r * ncols + mid_c]).abs();
            if d.is_finite() && d > 1e-15 {
                dy_sum += d;
                dy_cnt += 1;
            }
        }
        let y_asc = y[(nrows - 1) * ncols + mid_c] >= y[mid_c];
        (
            if dx_cnt > 0 {
                dx_sum / dx_cnt as f64
            } else {
                1.0
            },
            if dy_cnt > 0 {
                dy_sum / dy_cnt as f64
            } else {
                1.0
            },
            y_asc,
        )
    };
    (dx_est, dy_est, y_ascending)
}

/// Drape pure-Rust hillshaded hypsometric coloring onto a 3D surface mesh (`SeriesSpec::Surface3D`)
/// across SVG, PDF, CPU PNG, and WGPU outputs.
///
/// Automatically promotes `Cartesian2D` axes to [`AxesProjection::ThreeD`] and infers `dx`, `dy`,
/// and row orientation from `(x, y)` when not explicitly overridden in `cfg`.
///
/// Returns `(vmin, vmax)` used for colormap normalization.
#[allow(clippy::too_many_arguments)]
pub fn apply_drape_terrain(
    ax: &mut AxesSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    cfg: &DrapeTerrainConfig,
    custom_cmaps: &HashMap<String, Vec<[u8; 4]>>,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if nrows < 2 || ncols < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "drape_terrain requires at least a 2x2 grid, got {nrows}x{ncols}"
        )));
    }
    let expected = nrows.checked_mul(ncols).ok_or_else(|| {
        CoreError::InvalidSpec(format!("drape_terrain shape {nrows}x{ncols} overflows"))
    })?;
    let ok_1d = x.len() == ncols && y.len() == nrows;
    let ok_2d = x.len() == expected && y.len() == expected;
    if z.len() != expected || (!ok_1d && !ok_2d) {
        return Err(CoreError::DataLengthMismatch(format!(
            "drape_terrain: incompatible x={}, y={}, z={} for {nrows}x{ncols}",
            x.len(),
            y.len(),
            z.len()
        )));
    }
    if !cfg.alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "drape_terrain alpha must be finite, got {}",
            cfg.alpha
        )));
    }

    let (auto_dx, auto_dy, origin_lower) = infer_grid_spacing_and_origin(x, y, nrows, ncols);
    let dx = cfg.dx.unwrap_or(auto_dx);
    let dy = cfg.dy.unwrap_or(auto_dy);

    let cmap_opt = match cfg.colormap.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(name) => Some(resolve_cmap_ref(name, custom_cmaps)?),
    };
    let explicit_or_axes_norm = cfg.color_norm.as_ref().or_else(|| {
        if ax.config.color_norm != ColorNorm::Linear {
            Some(&ax.config.color_norm)
        } else {
            None
        }
    });

    let (rgba, lo, hi, eff_norm) = shade_elevation_rgba(
        z,
        nrows,
        ncols,
        cmap_opt.as_ref(),
        cfg.vmin,
        cfg.vmax,
        explicit_or_axes_norm,
        &cfg.light,
        cfg.blend_mode,
        cfg.vert_exag,
        dx,
        dy,
        cfg.fraction,
        None,
        origin_lower,
    )?;

    if cfg.color_norm.is_some() || matches!(eff_norm, ColorNorm::SeaLevel { .. }) {
        ax.config.color_norm = eff_norm;
    }

    let vertex_colors: Vec<Color> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, a]| Color::from_rgba8(r, g, b, a))
        .collect();

    if matches!(ax.projection, AxesProjection::Cartesian2D) {
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
    }

    let cmap_name = cfg
        .colormap
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&theme.cmap_sequential)
        .to_string();

    ax.add_series(SeriesSpec::Surface3D {
        x: x.to_vec(),
        y: y.to_vec(),
        z: z.to_vec(),
        nrows,
        ncols,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        wireframe: cfg.wireframe,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: cfg.label.clone(),
        vertex_colors: Some(vertex_colors),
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
    fn hillshade_auto_selects_sea_level_norm_and_emits_rgba_georaster() {
        let mut ax = test_axes();
        let theme = Theme::default();
        let custom = HashMap::new();
        let nrows = 16;
        let ncols = 24;
        let mut elev = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            for c in 0..ncols {
                // West half ocean (-3000..-100 m), East half land (+100..+3500 m)
                let t = c as f64 / (ncols - 1) as f64;
                elev[r * ncols + c] = -3000.0 + 6500.0 * t;
            }
        }
        let (lo, hi) = apply_hillshade(
            &mut ax,
            &elev,
            nrows,
            ncols,
            &HillshadeConfig::default(),
            &custom,
            &theme,
        )
        .unwrap();
        assert!((lo - (-3000.0)).abs() < 1e-9);
        assert!((hi - 3500.0).abs() < 1e-9);
        assert_eq!(ax.config.color_norm, ColorNorm::SeaLevel { sea_level: 0.0 });
        assert_eq!(ax.series.len(), 1);
        match &ax.series[0] {
            SeriesSpec::GeoRaster {
                rgba: Some(buf),
                nrows: nr,
                ncols: nc,
                ..
            } => {
                assert_eq!((*nr, *nc), (nrows, ncols));
                assert_eq!(buf.len(), nrows * ncols * 4);
                // Far-west ocean pixel is blue-dominant (B > R)
                let ocean_px = &buf[0..4];
                assert!(ocean_px[2] > ocean_px[0], "ocean px={ocean_px:?}");
            }
            other => panic!("expected GeoRaster with rgba, got {other:?}"),
        }
    }

    #[test]
    fn drape_terrain_creates_vertex_colored_surface3d() {
        let mut ax = test_axes();
        let theme = Theme::default();
        let custom = HashMap::new();
        let nrows = 10;
        let ncols = 12;
        let x: Vec<f64> = (0..ncols).map(|c| c as f64 * 100.0).collect();
        let y: Vec<f64> = (0..nrows).map(|r| r as f64 * 100.0).collect();
        let mut z = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            for c in 0..ncols {
                z[r * ncols + c] = -500.0 + 2000.0 * ((c as f64 / 11.0) * (r as f64 / 9.0));
            }
        }
        let (lo, hi) = apply_drape_terrain(
            &mut ax,
            &x,
            &y,
            &z,
            nrows,
            ncols,
            &DrapeTerrainConfig::default(),
            &custom,
            &theme,
        )
        .unwrap();
        assert!((lo - (-500.0)).abs() < 1e-9);
        assert!((hi - 1500.0).abs() < 1e-9);
        assert!(matches!(ax.projection, AxesProjection::ThreeD(_)));
        match &ax.series[0] {
            SeriesSpec::Surface3D {
                vertex_colors: Some(vc),
                ..
            } => {
                assert_eq!(vc.len(), nrows * ncols);
            }
            other => panic!("expected Surface3D with vertex_colors, got {other:?}"),
        }
    }
}
