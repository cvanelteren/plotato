//! Client-side pure-Rust Datashader raster aggregation for WebAssembly and native builds.
//!
//! Bins large 2D point clouds directly into an RGBA8 pixel buffer (`width * height * 4`)
//! using Plotato's pure-Rust `plotato_core::datashade` engine with zero GPU dependency.

use crate::WasmError;
use plotato_core::ScaleKind;
use plotato_core::datashade::{
    DatashadeAgg, DatashadeConfig, DatashadeHow, aggregate_points, try_shade_grid,
};
use plotato_style::Colormap;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Optional shading and binning configuration accepted by client-side Datashader APIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientDatashadeOptions {
    /// Transfer function: `"eq_hist"` (default), `"log"`, `"cbrt"`, `"linear"`, `"sqrt"`, or `"power(<gamma>)"`.
    pub how: String,
    /// Optional explicit horizontal data range `[xmin, xmax]`.
    pub x_range: Option<[f64; 2]>,
    /// Optional explicit vertical data range `[ymin, ymax]`.
    pub y_range: Option<[f64; 2]>,
    /// Optional explicit lower color-scale bound.
    pub vmin: Option<f64>,
    /// Optional explicit upper color-scale bound.
    pub vmax: Option<f64>,
    /// Fixed circular morphological spreading radius in pixels (`0` disables spreading).
    pub spread_px: usize,
    /// Automatically spread sparse rasters up to `max_spread_px`.
    pub dynspread: bool,
    /// Maximum spread radius when `dynspread` is enabled.
    pub max_spread_px: usize,
    /// Global opacity multiplier in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Minimum alpha for non-empty pixels in `[0.0, 1.0]`.
    pub min_alpha: f32,
}

impl Default for ClientDatashadeOptions {
    fn default() -> Self {
        Self {
            how: "eq_hist".to_string(),
            x_range: None,
            y_range: None,
            vmin: None,
            vmax: None,
            spread_px: 0,
            dynspread: false,
            max_spread_px: 3,
            alpha: 1.0,
            min_alpha: 0.15,
        }
    }
}

/// Detailed output returned by [`datashade_scatter_detailed`], combining the straight RGBA8
/// raster buffer with resolved data bounds and summary statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatashadeBufferOutput {
    /// Straight RGBA8 pixel buffer in top-down row-major order (`width * height * 4` bytes).
    /// Empty cells are `[0, 0, 0, 0]`.
    pub rgba: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub x_bounds: [f64; 2],
    pub y_bounds: [f64; 2],
    pub vmin: f64,
    pub vmax: f64,
    pub total_binned: u64,
    pub colormap: String,
}

/// Metadata summary of a client-side Datashader pass (serialized to JSON without copying pixel bytes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatashadeBufferMeta {
    pub width: usize,
    pub height: usize,
    pub x_bounds: [f64; 2],
    pub y_bounds: [f64; 2],
    pub vmin: f64,
    pub vmax: f64,
    pub total_binned: u64,
    pub colormap: String,
    pub byte_len: usize,
}

impl DatashadeBufferOutput {
    pub fn meta(&self) -> DatashadeBufferMeta {
        DatashadeBufferMeta {
            width: self.width,
            height: self.height,
            x_bounds: self.x_bounds,
            y_bounds: self.y_bounds,
            vmin: self.vmin,
            vmax: self.vmax,
            total_binned: self.total_binned,
            colormap: self.colormap.clone(),
            byte_len: self.rgba.len(),
        }
    }
}

/// Fast 2D density binning and colormapping of a `(xs, ys)` point cloud directly into an
/// RGBA8 pixel buffer (`width * height * 4` bytes, top-down row-major).
pub fn datashade_scatter(
    xs: &[f64],
    ys: &[f64],
    width: usize,
    height: usize,
    colormap: &str,
) -> Result<Vec<u8>, WasmError> {
    let out = datashade_scatter_detailed(
        xs,
        ys,
        width,
        height,
        colormap,
        &ClientDatashadeOptions::default(),
    )?;
    Ok(out.rgba)
}

/// Extended 2D density binning returning the RGBA8 buffer alongside resolved data bounds and
/// summary metadata.
pub fn datashade_scatter_detailed(
    xs: &[f64],
    ys: &[f64],
    width: usize,
    height: usize,
    colormap: &str,
    options: &ClientDatashadeOptions,
) -> Result<DatashadeBufferOutput, WasmError> {
    let cmap_name = if colormap.trim().is_empty() {
        "viridis"
    } else {
        colormap.trim()
    };
    let cmap = Colormap::by_name(cmap_name)?;
    let how = DatashadeHow::from_str(&options.how)?;

    let cfg = DatashadeConfig {
        nx: width,
        ny: height,
        x_range: options.x_range.map(|[a, b]| (a, b)),
        y_range: options.y_range.map(|[a, b]| (a, b)),
        vmin: options.vmin,
        vmax: options.vmax,
        agg: DatashadeAgg::Count,
        how,
        cmap: cmap.name.clone(),
        spread_px: options.spread_px,
        dynspread: options.dynspread,
        max_spread_px: options.max_spread_px,
        alpha: options.alpha,
        min_alpha: options.min_alpha,
        xscale: ScaleKind::Linear,
        yscale: ScaleKind::Linear,
        zorder: None,
        label: None,
    };

    let grid = aggregate_points(xs, ys, None, &cfg)?;
    let shaded = try_shade_grid(&grid, &cmap, &cfg)?;

    Ok(DatashadeBufferOutput {
        rgba: shaded.rgba,
        width: shaded.nx,
        height: shaded.ny,
        x_bounds: [shaded.x_bounds.0, shaded.x_bounds.1],
        y_bounds: [shaded.y_bounds.0, shaded.y_bounds.1],
        vmin: shaded.vmin,
        vmax: shaded.vmax,
        total_binned: shaded.total_binned,
        colormap: shaded.cmap,
    })
}

/// Parse optional JSON options and run [`datashade_scatter_detailed`].
pub fn datashade_scatter_with_options_json(
    xs: &[f64],
    ys: &[f64],
    width: usize,
    height: usize,
    colormap: &str,
    options_json: Option<&str>,
) -> Result<DatashadeBufferOutput, WasmError> {
    let options = match options_json.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => serde_json::from_str::<ClientDatashadeOptions>(raw)?,
        None => ClientDatashadeOptions::default(),
    };
    datashade_scatter_detailed(xs, ys, width, height, colormap, &options)
}
