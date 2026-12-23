//! High-speed pure-Rust Datashader-style raster aggregation and shading engine.
//!
//! Aggregates millions of 2D points, polylines, or categorical point clouds onto a
//! pixel grid in a single cache-friendly pass, maps pixel intensities through
//! perceptual transfer functions (`eq_hist`, `log`, `cbrt`, `linear`, `power`),
//! applies optional circular morphological spreading (`spread_px` / `dynspread`),
//! and attaches the resulting transparent-background RGBA raster directly onto a
//! [`FigureSpec`] via [`SeriesSpec::GeoRaster`] so SVG, PDF, CPU direct, WGPU,
//! Typst, and HTML backends render identically with zero vertical-flip drift.

use crate::CoreError;
use crate::scale::{ScaleKind, scale_forward, scale_inverse};
use crate::spec::{FigureSpec, Interpolation, SeriesSpec};
use plotato_style::Colormap;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Minimum allowed raster dimension (pixels).
pub const MIN_DATASHADE_DIM: usize = 1;
/// Maximum allowed raster dimension (pixels).
pub const MAX_DATASHADE_DIM: usize = 8192;

/// Per-pixel reduction operation for datashaded rasterization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DatashadeAgg {
    /// Count of points or rasterized line hits per pixel.
    #[default]
    Count,
    /// Sum of per-point `values` per pixel.
    Sum,
    /// Arithmetic mean of per-point `values` per pixel.
    Mean,
    /// Minimum of per-point `values` per pixel.
    Min,
    /// Maximum of per-point `values` per pixel.
    Max,
    /// Population standard deviation of per-point `values` per pixel (Welford online algorithm).
    Std,
    /// Indicator (`1.0`) for any pixel receiving at least one hit.
    Any,
}

impl DatashadeAgg {
    /// Canonical lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Min => "min",
            Self::Max => "max",
            Self::Std => "std",
            Self::Any => "any",
        }
    }

    /// Returns `true` if this aggregation requires a `values` array.
    #[inline]
    pub const fn requires_values(self) -> bool {
        matches!(
            self,
            Self::Sum | Self::Mean | Self::Min | Self::Max | Self::Std
        )
    }
}

impl fmt::Display for DatashadeAgg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DatashadeAgg {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "count" => Ok(Self::Count),
            "sum" => Ok(Self::Sum),
            "mean" | "avg" => Ok(Self::Mean),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "std" | "stddev" => Ok(Self::Std),
            "any" => Ok(Self::Any),
            other => Err(CoreError::InvalidSpec(format!(
                "unknown datashade agg '{other}'; expected one of: count, sum, mean, min, max, std, any"
            ))),
        }
    }
}

/// Intensity transfer function applied before colormap lookup.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatashadeHow {
    /// Histogram equalization (rank/CDF mapping over populated pixels).
    #[default]
    EqHist,
    /// Logarithmic transfer (`ln(1 + x - xmin)` for non-negative data; `asinh` for signed data).
    Log,
    /// Cube-root transfer (`x^(1/3)`).
    Cbrt,
    /// Linear normalization over `[vmin, vmax]`.
    Linear,
    /// Power-law gamma transfer (`((x - vmin) / (vmax - vmin))^gamma`, `gamma > 0`).
    Power(f64),
}

impl DatashadeHow {
    /// Canonical lowercase identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EqHist => "eq_hist",
            Self::Log => "log",
            Self::Cbrt => "cbrt",
            Self::Linear => "linear",
            Self::Power(_) => "power",
        }
    }
}

impl fmt::Display for DatashadeHow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Power(g) => write!(f, "power({g})"),
            other => f.write_str(other.as_str()),
        }
    }
}

impl FromStr for DatashadeHow {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "eq_hist" | "eqhist" | "hist" | "histeq" => Ok(Self::EqHist),
            "log" | "log1p" => Ok(Self::Log),
            "cbrt" | "cube_root" => Ok(Self::Cbrt),
            "linear" | "lin" => Ok(Self::Linear),
            "sqrt" => Ok(Self::Power(0.5)),
            "power" => Ok(Self::Power(0.5)),
            _ => {
                let inner = lower
                    .strip_prefix("power:")
                    .or_else(|| {
                        lower
                            .strip_prefix("power(")
                            .and_then(|rest| rest.strip_suffix(')'))
                    })
                    .map(str::trim);
                if let Some(gamma_str) = inner
                    && let Ok(gamma) = gamma_str.parse::<f64>()
                    && gamma.is_finite()
                    && gamma > 0.0
                {
                    return Ok(Self::Power(gamma));
                }
                Err(CoreError::InvalidSpec(format!(
                    "unknown datashade how '{s}'; expected eq_hist, log, cbrt, linear, sqrt, or power(<gamma>)"
                )))
            }
        }
    }
}

/// Configuration for datashaded raster aggregation and shading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatashadeConfig {
    /// Horizontal raster resolution in pixels (`1..=8192`, default `600`).
    pub nx: usize,
    /// Vertical raster resolution in pixels (`1..=8192`, default `400`).
    pub ny: usize,
    /// Optional explicit x-axis data bounds `(xmin, xmax)`. Auto-computed when `None`.
    pub x_range: Option<(f64, f64)>,
    /// Optional explicit y-axis data bounds `(ymin, ymax)`. Auto-computed when `None`.
    pub y_range: Option<(f64, f64)>,
    /// Optional explicit lower color-scale bound. Auto-computed from grid when `None`.
    #[serde(default)]
    pub vmin: Option<f64>,
    /// Optional explicit upper color-scale bound. Auto-computed from grid when `None`.
    #[serde(default)]
    pub vmax: Option<f64>,
    /// Per-pixel reduction operation (default [`DatashadeAgg::Count`]).
    pub agg: DatashadeAgg,
    /// Intensity transfer function (default [`DatashadeHow::EqHist`]).
    pub how: DatashadeHow,
    /// Colormap name resolved against Plotato's built-in and custom colormaps (default `"viridis"`).
    pub cmap: String,
    /// Fixed circular morphological dilation radius in pixels (default `0`).
    pub spread_px: usize,
    /// Automatically choose a small spread radius `1..=max_spread_px` when sparse (default `false`).
    pub dynspread: bool,
    /// Maximum spread radius used when `dynspread` is enabled (default `3`).
    pub max_spread_px: usize,
    /// Global opacity multiplier clamped to `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Minimum opacity for non-empty pixels so faint tails remain visible (default `0.15`).
    /// Empty cells are always 100% transparent `[0, 0, 0, 0]`.
    pub min_alpha: f32,
    /// X-axis coordinate scale applied during binning (default [`ScaleKind::Linear`]).
    pub xscale: ScaleKind,
    /// Y-axis coordinate scale applied during binning (default [`ScaleKind::Linear`]).
    pub yscale: ScaleKind,
    /// Optional explicit layer z-order (default `1`).
    pub zorder: Option<i32>,
    /// Optional series label.
    pub label: Option<String>,
}

impl Default for DatashadeConfig {
    fn default() -> Self {
        Self {
            nx: 600,
            ny: 400,
            x_range: None,
            y_range: None,
            vmin: None,
            vmax: None,
            agg: DatashadeAgg::Count,
            how: DatashadeHow::EqHist,
            cmap: "viridis".to_string(),
            spread_px: 0,
            dynspread: false,
            max_spread_px: 3,
            alpha: 1.0,
            min_alpha: 0.15,
            xscale: ScaleKind::Linear,
            yscale: ScaleKind::Linear,
            zorder: None,
            label: None,
        }
    }
}

/// Aggregated 2D raster grid in top-down row-major order (`row 0 = y_max`, `row ny - 1 = y_min`).
#[derive(Debug, Clone, PartialEq)]
pub struct DatashadeGrid {
    /// Row-major `ny * nx` aggregated scalar values (`f64::NAN` for empty cells).
    pub values: Vec<f64>,
    /// Row-major `ny * nx` hit counts per pixel.
    pub counts: Vec<u64>,
    /// Grid width in pixels.
    pub nx: usize,
    /// Grid height in pixels.
    pub ny: usize,
    /// Data-space horizontal bounds `(x_min, x_max)`.
    pub x_bounds: (f64, f64),
    /// Data-space vertical bounds `(y_min, y_max)`.
    pub y_bounds: (f64, f64),
    /// Minimum finite aggregated pixel value (or `0.0` when empty).
    pub vmin: f64,
    /// Maximum finite aggregated pixel value (or `1.0` when empty).
    pub vmax: f64,
    /// Total number of finite in-bounds points (or rasterized line pixel hits) binned.
    pub total_binned: u64,
    /// Aggregation mode used to produce this grid.
    pub agg: DatashadeAgg,
}

/// Shaded RGBA8 raster buffer in top-down row-major order (`row 0 = y_max`).
#[derive(Debug, Clone, PartialEq)]
pub struct DatashadeRgba {
    /// Straight RGBA8 pixel data (`ny * nx * 4`); empty cells are `[0, 0, 0, 0]`.
    pub rgba: Vec<u8>,
    /// Image width in pixels.
    pub nx: usize,
    /// Image height in pixels.
    pub ny: usize,
    /// Data-space horizontal bounds `(x_min, x_max)`.
    pub x_bounds: (f64, f64),
    /// Data-space vertical bounds `(y_min, y_max)`.
    pub y_bounds: (f64, f64),
    /// Minimum color-scale value.
    pub vmin: f64,
    /// Maximum color-scale value.
    pub vmax: f64,
    /// Total number of binned points/hits.
    pub total_binned: u64,
    /// Resolved colormap name (or `"categorical"` for categorical compositing).
    pub cmap: String,
    /// Optional 256-entry (or `N`-entry for `N >= 256` categories) colorbar LUT accurately
    /// matching the applied transfer function.
    pub colorbar_lut: Option<Vec<[u8; 4]>>,
    /// When `true`, `colorbar_lut` is sampled on a logarithmic coordinate `vmin * (vmax/vmin)^u`
    /// so the matching colorbar should use `ColorNorm::Log`.
    pub colorbar_log_scale: bool,
}

/// Metadata returned when attaching a datashaded layer onto a [`FigureSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct DatashadeResult {
    pub vmin: f64,
    pub vmax: f64,
    pub total_binned: u64,
    pub extent: (f64, f64, f64, f64),
    pub nx: usize,
    pub ny: usize,
    pub cmap: String,
    /// Index of the emitted `SeriesSpec::GeoRaster` on the target axes.
    pub series_index: usize,
    /// Whether the registered colorbar LUT is sampled in log-space (`ColorNorm::Log`).
    pub colorbar_log_scale: bool,
}

/// Returns `true` when `v` lies strictly inside the valid domain of `scale`.
#[inline]
fn in_scale_domain(v: f64, scale: &ScaleKind) -> bool {
    if !v.is_finite() {
        return false;
    }
    match scale {
        ScaleKind::Log { .. } | ScaleKind::Inverse => v > 0.0,
        ScaleKind::Logit => v > 0.0 && v < 1.0,
        ScaleKind::MercatorLat { thresh } => v > -*thresh && v < *thresh,
        ScaleKind::SineLat => (-90.0..=90.0).contains(&v),
        _ => true,
    }
}

fn validate_config(cfg: &DatashadeConfig) -> Result<(), CoreError> {
    if cfg.nx < MIN_DATASHADE_DIM || cfg.nx > MAX_DATASHADE_DIM {
        return Err(CoreError::InvalidSpec(format!(
            "datashade nx must be in {MIN_DATASHADE_DIM}..={MAX_DATASHADE_DIM}, got {}",
            cfg.nx
        )));
    }
    if cfg.ny < MIN_DATASHADE_DIM || cfg.ny > MAX_DATASHADE_DIM {
        return Err(CoreError::InvalidSpec(format!(
            "datashade ny must be in {MIN_DATASHADE_DIM}..={MAX_DATASHADE_DIM}, got {}",
            cfg.ny
        )));
    }
    cfg.nx
        .checked_mul(cfg.ny)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "datashade raster dimensions {}x{} overflow buffer size",
                cfg.nx, cfg.ny
            ))
        })?;
    if !cfg.alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "datashade alpha must be finite, got {}",
            cfg.alpha
        )));
    }
    if !cfg.min_alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "datashade min_alpha must be finite, got {}",
            cfg.min_alpha
        )));
    }
    if let Some(vmin) = cfg.vmin
        && !vmin.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade vmin must be finite, got {vmin}"
        )));
    }
    if let Some(vmax) = cfg.vmax
        && !vmax.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade vmax must be finite, got {vmax}"
        )));
    }
    if let (Some(vmin), Some(vmax)) = (cfg.vmin, cfg.vmax)
        && vmin > vmax
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade vmin ({vmin}) must be <= vmax ({vmax})"
        )));
    }
    if let DatashadeHow::Power(gamma) = cfg.how
        && (!gamma.is_finite() || gamma <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade power gamma must be finite and > 0, got {gamma}"
        )));
    }
    if let Some((lo, hi)) = cfg.x_range
        && (!lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade x_range must be finite with lo < hi, got ({lo}, {hi})"
        )));
    }
    if let Some((lo, hi)) = cfg.y_range
        && (!lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade y_range must be finite with lo < hi, got ({lo}, {hi})"
        )));
    }
    Ok(())
}

fn validate_point_inputs<'a>(
    x: &[f64],
    y: &[f64],
    values: Option<&'a [f64]>,
    agg: DatashadeAgg,
) -> Result<Option<&'a [f64]>, CoreError> {
    if x.len() != y.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "datashade x.len() ({}) != y.len() ({})",
            x.len(),
            y.len()
        )));
    }
    if let Some(vals) = values {
        if vals.len() != x.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "datashade values.len() ({}) != x.len() ({})",
                vals.len(),
                x.len()
            )));
        }
        Ok(Some(vals))
    } else if agg.requires_values() {
        Err(CoreError::InvalidSpec(format!(
            "datashade agg '{}' requires a values array",
            agg.as_str()
        )))
    } else {
        Ok(None)
    }
}

/// Expand a degenerate (`lo == hi`) data bound cleanly according to `scale`.
fn expand_degenerate_range(v: f64, scale: &ScaleKind) -> (f64, f64) {
    match scale {
        ScaleKind::Linear => {
            let margin = (v.abs() * 0.05).max(0.5);
            (v - margin, v + margin)
        }
        ScaleKind::Log { .. } => {
            let lo = (v * 0.5).max(f64::MIN_POSITIVE);
            let hi = (v * 2.0).max(lo * 2.0);
            (lo, hi)
        }
        _ => {
            let tv = scale_forward(v, scale);
            if tv.is_finite() {
                let lo = scale_inverse(tv - 0.5, scale);
                let hi = scale_inverse(tv + 0.5, scale);
                if lo.is_finite()
                    && hi.is_finite()
                    && lo < hi
                    && in_scale_domain(lo, scale)
                    && in_scale_domain(hi, scale)
                {
                    return (lo, hi);
                }
            }
            let margin = (v.abs() * 0.05).max(0.5);
            (v - margin, v + margin)
        }
    }
}

fn default_empty_range(scale: &ScaleKind) -> (f64, f64) {
    match scale {
        ScaleKind::Log { .. } | ScaleKind::Inverse => (0.1, 10.0),
        ScaleKind::Logit => (0.1, 0.9),
        _ => (0.0, 1.0),
    }
}

struct ResolvedBounds {
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    has_data: bool,
}

fn resolve_bounds(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    require_finite_values: bool,
    cfg: &DatashadeConfig,
) -> Result<ResolvedBounds, CoreError> {
    let linear_x = matches!(cfg.xscale, ScaleKind::Linear);
    let linear_y = matches!(cfg.yscale, ScaleKind::Linear);

    let (x_bounds, y_bounds, has_data) = match (cfg.x_range, cfg.y_range) {
        (Some(xr), Some(yr)) => (xr, yr, !x.is_empty()),
        (xr_opt, yr_opt) => {
            let mut xmin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            let mut ymin = f64::INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            let mut any_valid = false;

            if linear_x && linear_y {
                if require_finite_values {
                    let vals = values.unwrap_or(&[]);
                    for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                        if xi.is_finite() && yi.is_finite() && vi.is_finite() {
                            if xi < xmin {
                                xmin = xi;
                            }
                            if xi > xmax {
                                xmax = xi;
                            }
                            if yi < ymin {
                                ymin = yi;
                            }
                            if yi > ymax {
                                ymax = yi;
                            }
                            any_valid = true;
                        }
                    }
                } else {
                    for (&xi, &yi) in x.iter().zip(y.iter()) {
                        if xi.is_finite() && yi.is_finite() {
                            if xi < xmin {
                                xmin = xi;
                            }
                            if xi > xmax {
                                xmax = xi;
                            }
                            if yi < ymin {
                                ymin = yi;
                            }
                            if yi > ymax {
                                ymax = yi;
                            }
                            any_valid = true;
                        }
                    }
                }
            } else {
                for i in 0..x.len() {
                    let xi = x[i];
                    let yi = y[i];
                    if require_finite_values && !values.is_some_and(|v| v[i].is_finite()) {
                        continue;
                    }
                    if !in_scale_domain(xi, &cfg.xscale) || !in_scale_domain(yi, &cfg.yscale) {
                        continue;
                    }
                    let tx = scale_forward(xi, &cfg.xscale);
                    let ty = scale_forward(yi, &cfg.yscale);
                    if tx.is_finite() && ty.is_finite() {
                        if xi < xmin {
                            xmin = xi;
                        }
                        if xi > xmax {
                            xmax = xi;
                        }
                        if yi < ymin {
                            ymin = yi;
                        }
                        if yi > ymax {
                            ymax = yi;
                        }
                        any_valid = true;
                    }
                }
            }

            let xr = match xr_opt {
                Some(r) => r,
                None if any_valid => {
                    if xmin == xmax {
                        expand_degenerate_range(xmin, &cfg.xscale)
                    } else {
                        (xmin, xmax)
                    }
                }
                None => default_empty_range(&cfg.xscale),
            };
            let yr = match yr_opt {
                Some(r) => r,
                None if any_valid => {
                    if ymin == ymax {
                        expand_degenerate_range(ymin, &cfg.yscale)
                    } else {
                        (ymin, ymax)
                    }
                }
                None => default_empty_range(&cfg.yscale),
            };
            (xr, yr, any_valid)
        }
    };

    if !in_scale_domain(x_bounds.0, &cfg.xscale) || !in_scale_domain(x_bounds.1, &cfg.xscale) {
        return Err(CoreError::InvalidSpec(format!(
            "datashade x_bounds {:?} are outside the domain of xscale {:?}",
            x_bounds, cfg.xscale
        )));
    }
    if !in_scale_domain(y_bounds.0, &cfg.yscale) || !in_scale_domain(y_bounds.1, &cfg.yscale) {
        return Err(CoreError::InvalidSpec(format!(
            "datashade y_bounds {:?} are outside the domain of yscale {:?}",
            y_bounds, cfg.yscale
        )));
    }

    let tx0 = scale_forward(x_bounds.0, &cfg.xscale);
    let tx1 = scale_forward(x_bounds.1, &cfg.xscale);
    let ty0 = scale_forward(y_bounds.0, &cfg.yscale);
    let ty1 = scale_forward(y_bounds.1, &cfg.yscale);

    if !tx0.is_finite() || !tx1.is_finite() || tx0 >= tx1 {
        return Err(CoreError::InvalidSpec(format!(
            "datashade x_bounds {:?} are invalid under xscale {:?}",
            x_bounds, cfg.xscale
        )));
    }
    if !ty0.is_finite() || !ty1.is_finite() || ty0 >= ty1 {
        return Err(CoreError::InvalidSpec(format!(
            "datashade y_bounds {:?} are invalid under yscale {:?}",
            y_bounds, cfg.yscale
        )));
    }

    Ok(ResolvedBounds {
        x_bounds,
        y_bounds,
        tx0,
        tx1,
        ty0,
        ty1,
        has_data,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_grid(
    values: Vec<f64>,
    counts: Vec<u64>,
    nx: usize,
    ny: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    total_binned: u64,
    agg: DatashadeAgg,
    cfg_vmin: Option<f64>,
    cfg_vmax: Option<f64>,
) -> DatashadeGrid {
    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for (&v, &c) in values.iter().zip(counts.iter()) {
        if c > 0 && v.is_finite() {
            if v < data_min {
                data_min = v;
            }
            if v > data_max {
                data_max = v;
            }
        }
    }
    if !data_min.is_finite() || !data_max.is_finite() {
        data_min = 0.0;
        data_max = 1.0;
    }
    let mut vmin = cfg_vmin.unwrap_or(data_min);
    let mut vmax = cfg_vmax.unwrap_or(data_max);
    if vmin > vmax {
        std::mem::swap(&mut vmin, &mut vmax);
    }
    DatashadeGrid {
        values,
        counts,
        nx,
        ny,
        x_bounds,
        y_bounds,
        vmin,
        vmax,
        total_binned,
        agg,
    }
}

/// Aggregate 2D point cloud `(x, y)` (with optional `values`) onto a `ny × nx` raster grid.
///
/// Row `0` corresponds to `y_bounds.1` (top / north) and row `ny - 1` corresponds to
/// `y_bounds.0` (bottom / south), matching Plotato's [`SeriesSpec::GeoRaster`] orientation.
pub fn aggregate_points(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeGrid, CoreError> {
    validate_config(cfg)?;
    let vals_opt = validate_point_inputs(x, y, values, cfg.agg)?;
    let bounds = resolve_bounds(x, y, vals_opt, cfg.agg.requires_values(), cfg)?;

    let nx = cfg.nx;
    let ny = cfg.ny;
    let n_cells = nx * ny;

    if !bounds.has_data || x.is_empty() {
        return Ok(DatashadeGrid {
            values: vec![f64::NAN; n_cells],
            counts: vec![0u64; n_cells],
            nx,
            ny,
            x_bounds: bounds.x_bounds,
            y_bounds: bounds.y_bounds,
            vmin: cfg.vmin.unwrap_or(0.0),
            vmax: cfg.vmax.unwrap_or(1.0),
            total_binned: 0,
            agg: cfg.agg,
        });
    }

    let tx0 = bounds.tx0;
    let tx1 = bounds.tx1;
    let ty0 = bounds.ty0;
    let ty1 = bounds.ty1;
    let inv_dx = (nx as f64) / (tx1 - tx0);
    let inv_dy = (ny as f64) / (ty1 - ty0);
    let nx_max = nx - 1;
    let ny_max = ny - 1;
    let linear_both =
        matches!(cfg.xscale, ScaleKind::Linear) && matches!(cfg.yscale, ScaleKind::Linear);

    let mut counts = vec![0u64; n_cells];
    let mut total_binned = 0u64;

    macro_rules! map_coords {
        ($xi:expr, $yi:expr) => {{
            if linear_both {
                if $xi >= tx0 && $xi <= tx1 && $yi >= ty0 && $yi <= ty1 {
                    let col = ((($xi - tx0) * inv_dx) as usize).min(nx_max);
                    let iy = ((($yi - ty0) * inv_dy) as usize).min(ny_max);
                    Some((ny_max - iy) * nx + col)
                } else {
                    None
                }
            } else if in_scale_domain($xi, &cfg.xscale) && in_scale_domain($yi, &cfg.yscale) {
                let tx = scale_forward($xi, &cfg.xscale);
                let ty = scale_forward($yi, &cfg.yscale);
                if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 {
                    let col = (((tx - tx0) * inv_dx) as usize).min(nx_max);
                    let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
                    Some((ny_max - iy) * nx + col)
                } else {
                    None
                }
            } else {
                None
            }
        }};
    }

    let out_values = match cfg.agg {
        DatashadeAgg::Count => {
            if linear_both {
                // Ultra-tight branchless hot loop for 10M+ point linear count aggregation.
                for (&xi, &yi) in x.iter().zip(y.iter()) {
                    if xi >= tx0 && xi <= tx1 && yi >= ty0 && yi <= ty1 {
                        let col = (((xi - tx0) * inv_dx) as usize).min(nx_max);
                        let iy = (((yi - ty0) * inv_dy) as usize).min(ny_max);
                        let idx = (ny_max - iy) * nx + col;
                        counts[idx] += 1;
                        total_binned += 1;
                    }
                }
            } else {
                for (&xi, &yi) in x.iter().zip(y.iter()) {
                    if let Some(idx) = map_coords!(xi, yi) {
                        counts[idx] += 1;
                        total_binned += 1;
                    }
                }
            }
            counts
                .iter()
                .map(|&c| if c > 0 { c as f64 } else { f64::NAN })
                .collect()
        }
        DatashadeAgg::Any => {
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                if let Some(idx) = map_coords!(xi, yi) {
                    counts[idx] += 1;
                    total_binned += 1;
                }
            }
            counts
                .iter()
                .map(|&c| if c > 0 { 1.0 } else { f64::NAN })
                .collect()
        }
        DatashadeAgg::Sum => {
            let vals = vals_opt.expect("validated values for Sum");
            let mut sums = vec![0.0_f64; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    counts[idx] += 1;
                    sums[idx] += vi;
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    sums[i] = f64::NAN;
                }
            }
            sums
        }
        DatashadeAgg::Mean => {
            let vals = vals_opt.expect("validated values for Mean");
            let mut mean = vec![0.0_f64; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    let c = counts[idx] + 1;
                    counts[idx] = c;
                    mean[idx] += (vi - mean[idx]) / (c as f64);
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    mean[i] = f64::NAN;
                }
            }
            mean
        }
        DatashadeAgg::Min => {
            let vals = vals_opt.expect("validated values for Min");
            let mut mins = vec![f64::INFINITY; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    counts[idx] += 1;
                    if vi < mins[idx] {
                        mins[idx] = vi;
                    }
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    mins[i] = f64::NAN;
                }
            }
            mins
        }
        DatashadeAgg::Max => {
            let vals = vals_opt.expect("validated values for Max");
            let mut maxs = vec![f64::NEG_INFINITY; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    counts[idx] += 1;
                    if vi > maxs[idx] {
                        maxs[idx] = vi;
                    }
                    total_binned += 1;
                }
            }
            for i in 0..n_cells {
                if counts[i] == 0 {
                    maxs[i] = f64::NAN;
                }
            }
            maxs
        }
        DatashadeAgg::Std => {
            let vals = vals_opt.expect("validated values for Std");
            // Welford online variance algorithm (numerically stable for 1e9 + tiny).
            let mut mean = vec![0.0_f64; n_cells];
            let mut m2 = vec![0.0_f64; n_cells];
            for ((&xi, &yi), &vi) in x.iter().zip(y.iter()).zip(vals.iter()) {
                if vi.is_finite()
                    && let Some(idx) = map_coords!(xi, yi)
                {
                    let c = counts[idx] + 1;
                    counts[idx] = c;
                    let delta = vi - mean[idx];
                    let new_mean = mean[idx] + delta / (c as f64);
                    let delta2 = vi - new_mean;
                    mean[idx] = new_mean;
                    m2[idx] += delta * delta2;
                    total_binned += 1;
                }
            }
            let mut stds = vec![f64::NAN; n_cells];
            for i in 0..n_cells {
                let c = counts[i];
                if c > 0 {
                    stds[i] = (m2[i] / (c as f64)).max(0.0).sqrt();
                }
            }
            stds
        }
    };

    Ok(finalize_grid(
        out_values,
        counts,
        nx,
        ny,
        bounds.x_bounds,
        bounds.y_bounds,
        total_binned,
        cfg.agg,
        cfg.vmin,
        cfg.vmax,
    ))
}

/// Liang-Barsky parametric segment clipping against `[xmin, xmax] × [ymin, ymax]`.
///
/// Returns `Some((cx0, cy0, cx1, cy1, t0, t1))` when the segment intersects the box.
#[inline]
fn liang_barsky_clip(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ];

    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }

    let cx0 = (x0 + t0 * dx).clamp(xmin, xmax);
    let cy0 = (y0 + t0 * dy).clamp(ymin, ymax);
    let cx1 = (x0 + t1 * dx).clamp(xmin, xmax);
    let cy1 = (y0 + t1 * dy).clamp(ymin, ymax);
    Some((cx0, cy0, cx1, cy1, t0, t1))
}

/// Mutable pixel accumulator supporting all [`DatashadeAgg`] modes for line rasterization.
struct GridAccumulator {
    agg: DatashadeAgg,
    counts: Vec<u64>,
    primary: Vec<f64>,
    m2: Vec<f64>,
    total_binned: u64,
}

impl GridAccumulator {
    fn new(agg: DatashadeAgg, n_cells: usize) -> Self {
        let primary = match agg {
            DatashadeAgg::Count | DatashadeAgg::Any => Vec::new(),
            DatashadeAgg::Sum | DatashadeAgg::Mean | DatashadeAgg::Std => vec![0.0; n_cells],
            DatashadeAgg::Min => vec![f64::INFINITY; n_cells],
            DatashadeAgg::Max => vec![f64::NEG_INFINITY; n_cells],
        };
        let m2 = if agg == DatashadeAgg::Std {
            vec![0.0; n_cells]
        } else {
            Vec::new()
        };
        Self {
            agg,
            counts: vec![0u64; n_cells],
            primary,
            m2,
            total_binned: 0,
        }
    }

    #[inline]
    fn push(&mut self, idx: usize, val: f64) {
        self.total_binned += 1;
        match self.agg {
            DatashadeAgg::Count | DatashadeAgg::Any => {
                self.counts[idx] += 1;
            }
            DatashadeAgg::Sum => {
                self.counts[idx] += 1;
                self.primary[idx] += val;
            }
            DatashadeAgg::Mean => {
                let c = self.counts[idx] + 1;
                self.counts[idx] = c;
                self.primary[idx] += (val - self.primary[idx]) / (c as f64);
            }
            DatashadeAgg::Min => {
                self.counts[idx] += 1;
                if val < self.primary[idx] {
                    self.primary[idx] = val;
                }
            }
            DatashadeAgg::Max => {
                self.counts[idx] += 1;
                if val > self.primary[idx] {
                    self.primary[idx] = val;
                }
            }
            DatashadeAgg::Std => {
                let c = self.counts[idx] + 1;
                self.counts[idx] = c;
                let delta = val - self.primary[idx];
                let new_mean = self.primary[idx] + delta / (c as f64);
                let delta2 = val - new_mean;
                self.primary[idx] = new_mean;
                self.m2[idx] += delta * delta2;
            }
        }
    }

    fn finish(self, n_cells: usize) -> (Vec<f64>, Vec<u64>, u64) {
        let counts = self.counts;
        let total = self.total_binned;
        let values = match self.agg {
            DatashadeAgg::Count => counts
                .iter()
                .map(|&c| if c > 0 { c as f64 } else { f64::NAN })
                .collect(),
            DatashadeAgg::Any => counts
                .iter()
                .map(|&c| if c > 0 { 1.0 } else { f64::NAN })
                .collect(),
            DatashadeAgg::Sum | DatashadeAgg::Mean | DatashadeAgg::Min | DatashadeAgg::Max => {
                let mut out = self.primary;
                for i in 0..n_cells {
                    if counts[i] == 0 {
                        out[i] = f64::NAN;
                    }
                }
                out
            }
            DatashadeAgg::Std => {
                let mut out = vec![f64::NAN; n_cells];
                for i in 0..n_cells {
                    if counts[i] > 0 {
                        out[i] = (self.m2[i] / (counts[i] as f64)).max(0.0).sqrt();
                    }
                }
                out
            }
        };
        (values, counts, total)
    }
}

/// Rasterize polylines `(x, y)` (splitting cleanly on `NaN`/`Inf`) onto a `ny × nx` grid.
///
/// Segments are clipped against the grid bounds via Liang-Barsky before integer Bresenham
/// stepping, and shared interior vertices between consecutive segments in the same polyline
/// are deduplicated so vertices are never double-counted.
pub fn aggregate_lines(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeGrid, CoreError> {
    validate_config(cfg)?;
    let vals_opt = validate_point_inputs(x, y, values, cfg.agg)?;
    let bounds = resolve_bounds(x, y, vals_opt, cfg.agg.requires_values(), cfg)?;

    let nx = cfg.nx;
    let ny = cfg.ny;
    let n_cells = nx * ny;

    if !bounds.has_data || x.is_empty() {
        return Ok(DatashadeGrid {
            values: vec![f64::NAN; n_cells],
            counts: vec![0u64; n_cells],
            nx,
            ny,
            x_bounds: bounds.x_bounds,
            y_bounds: bounds.y_bounds,
            vmin: cfg.vmin.unwrap_or(0.0),
            vmax: cfg.vmax.unwrap_or(1.0),
            total_binned: 0,
            agg: cfg.agg,
        });
    }

    let tx0 = bounds.tx0;
    let tx1 = bounds.tx1;
    let ty0 = bounds.ty0;
    let ty1 = bounds.ty1;
    let inv_dx = (nx as f64) / (tx1 - tx0);
    let inv_dy = (ny as f64) / (ty1 - ty0);
    let nx_max = nx - 1;
    let ny_max = ny - 1;
    let linear_both =
        matches!(cfg.xscale, ScaleKind::Linear) && matches!(cfg.yscale, ScaleKind::Linear);
    let need_vals = cfg.agg.requires_values();

    let to_pixel = |tx: f64, ty: f64| -> (isize, isize) {
        let col = (((tx - tx0) * inv_dx) as usize).min(nx_max) as isize;
        let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
        let row = (ny_max - iy) as isize;
        (col, row)
    };

    let mut acc = GridAccumulator::new(cfg.agg, n_cells);

    if x.len() == 1 {
        let valid_domain = linear_both
            || (in_scale_domain(x[0], &cfg.xscale) && in_scale_domain(y[0], &cfg.yscale));
        if valid_domain {
            let tx = if linear_both {
                x[0]
            } else {
                scale_forward(x[0], &cfg.xscale)
            };
            let ty = if linear_both {
                y[0]
            } else {
                scale_forward(y[0], &cfg.yscale)
            };
            let v = vals_opt.map_or(1.0, |vs| vs[0]);
            if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 && (!need_vals || v.is_finite()) {
                let (c, r) = to_pixel(tx, ty);
                acc.push((r as usize) * nx + (c as usize), v);
            }
        }
        let (values, counts, total_binned) = acc.finish(n_cells);
        return Ok(finalize_grid(
            values,
            counts,
            nx,
            ny,
            bounds.x_bounds,
            bounds.y_bounds,
            total_binned,
            cfg.agg,
            cfg.vmin,
            cfg.vmax,
        ));
    }

    let mut prev_end_pixel: Option<(isize, isize)> = None;

    for i in 0..(x.len() - 1) {
        let ax_raw = x[i];
        let ay_raw = y[i];
        let bx_raw = x[i + 1];
        let by_raw = y[i + 1];

        let (ax, ay, bx, by) = if linear_both {
            (ax_raw, ay_raw, bx_raw, by_raw)
        } else {
            if !in_scale_domain(ax_raw, &cfg.xscale)
                || !in_scale_domain(ay_raw, &cfg.yscale)
                || !in_scale_domain(bx_raw, &cfg.xscale)
                || !in_scale_domain(by_raw, &cfg.yscale)
            {
                prev_end_pixel = None;
                continue;
            }
            (
                scale_forward(ax_raw, &cfg.xscale),
                scale_forward(ay_raw, &cfg.yscale),
                scale_forward(bx_raw, &cfg.xscale),
                scale_forward(by_raw, &cfg.yscale),
            )
        };

        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            prev_end_pixel = None;
            continue;
        }

        let (va, vb) = if let Some(vs) = vals_opt {
            let a = vs[i];
            let b = vs[i + 1];
            if need_vals && (!a.is_finite() || !b.is_finite()) {
                prev_end_pixel = None;
                continue;
            }
            (a, b)
        } else {
            (1.0, 1.0)
        };

        let Some((cx0, cy0, cx1, cy1, t0, t1)) =
            liang_barsky_clip(ax, ay, bx, by, tx0, tx1, ty0, ty1)
        else {
            prev_end_pixel = None;
            continue;
        };

        let (mut c0, mut r0) = to_pixel(cx0, cy0);
        let (c1, r1) = to_pixel(cx1, cy1);
        let skip_first = t0 == 0.0 && prev_end_pixel == Some((c0, r0));

        let dc = (c1 - c0).abs();
        let dr = (r1 - r0).abs();
        let sc: isize = if c0 < c1 { 1 } else { -1 };
        let sr: isize = if r0 < r1 { 1 } else { -1 };
        let steps = dc.max(dr);
        let mut err = dc - dr;

        let v_start = va + t0 * (vb - va);
        let v_end = va + t1 * (vb - va);

        for step in 0..=steps {
            if !(step == 0 && skip_first) {
                let frac = if steps == 0 {
                    0.0
                } else {
                    (step as f64) / (steps as f64)
                };
                let val = if need_vals {
                    v_start + frac * (v_end - v_start)
                } else {
                    1.0
                };
                acc.push((r0 as usize) * nx + (c0 as usize), val);
            }
            if c0 == c1 && r0 == r1 {
                break;
            }
            let e2 = 2 * err;
            if e2 > -dr {
                err -= dr;
                c0 += sc;
            }
            if e2 < dc {
                err += dc;
                r0 += sr;
            }
        }

        prev_end_pixel = if t1 == 1.0 { Some((c1, r1)) } else { None };
    }

    let (values, counts, total_binned) = acc.finish(n_cells);
    Ok(finalize_grid(
        values,
        counts,
        nx,
        ny,
        bounds.x_bounds,
        bounds.y_bounds,
        total_binned,
        cfg.agg,
        cfg.vmin,
        cfg.vmax,
    ))
}

/// Evaluate a scalar transfer function for a single value `v` over `[vmin, vmax]` (used for
/// both pixel shading and exact colorbar LUT generation).
#[inline]
fn eval_analytic_transfer(v: f64, vmin: f64, vmax: f64, how: DatashadeHow) -> f64 {
    let span = vmax - vmin;
    if !span.is_finite() || span <= 0.0 {
        return 1.0;
    }
    match how {
        DatashadeHow::Linear | DatashadeHow::EqHist => ((v - vmin) / span).clamp(0.0, 1.0),
        DatashadeHow::Log => {
            if vmin > 0.0 {
                let lo_ln = vmin.ln();
                let hi_ln = vmax.ln();
                let ln_span = hi_ln - lo_ln;
                if ln_span > 0.0 && ln_span.is_finite() {
                    ((v.max(vmin).ln() - lo_ln) / ln_span).clamp(0.0, 1.0)
                } else {
                    ((v - vmin) / span).clamp(0.0, 1.0)
                }
            } else if vmin == 0.0 {
                let denom = span.ln_1p();
                if denom > 0.0 && denom.is_finite() {
                    ((v - vmin).max(0.0).ln_1p() / denom).clamp(0.0, 1.0)
                } else {
                    ((v - vmin) / span).clamp(0.0, 1.0)
                }
            } else {
                let scale = (span * 0.05).max(f64::MIN_POSITIVE);
                let a_lo = (vmin / scale).asinh();
                let a_hi = (vmax / scale).asinh();
                let a_span = a_hi - a_lo;
                if a_span > 0.0 && a_span.is_finite() {
                    (((v / scale).asinh() - a_lo) / a_span).clamp(0.0, 1.0)
                } else {
                    ((v - vmin) / span).clamp(0.0, 1.0)
                }
            }
        }
        DatashadeHow::Cbrt => {
            let c_lo = vmin.cbrt();
            let c_hi = vmax.cbrt();
            let c_span = c_hi - c_lo;
            if c_span > 0.0 && c_span.is_finite() {
                ((v.cbrt() - c_lo) / c_span).clamp(0.0, 1.0)
            } else {
                ((v - vmin) / span).clamp(0.0, 1.0)
            }
        }
        DatashadeHow::Power(gamma) => {
            let u = ((v - vmin) / span).clamp(0.0, 1.0);
            if gamma.is_finite() && gamma > 0.0 {
                u.powf(gamma).clamp(0.0, 1.0)
            } else {
                u
            }
        }
    }
}

/// Result of transfer computation: per-pixel normalized `[0, 1]` intensities (`f32::NAN` for
/// empty cells) plus an optional 256-entry warped colorbar transfer curve `t_bar[k] ∈ [0, 1]`
/// for linearly spaced colorbar positions `k = 0..256`.
struct TransferOutput {
    norm: Vec<f32>,
    cbar_curve: Option<[f64; 256]>,
    cbar_log_scale: bool,
}

/// Compute normalized intensities `t ∈ [0, 1]` for every populated pixel (`counts[i] > 0`).
/// Empty pixels receive `f32::NAN`.
fn compute_transfer(
    values: &[f64],
    counts: &[u64],
    vmin: f64,
    vmax: f64,
    how: DatashadeHow,
) -> TransferOutput {
    let n = values.len();
    let mut norm = vec![f32::NAN; n];

    let mut valid_indices = Vec::new();
    for i in 0..n {
        if counts[i] > 0 && values[i].is_finite() {
            valid_indices.push(i);
        }
    }
    let n_valid = valid_indices.len();
    if n_valid == 0 {
        return TransferOutput {
            norm,
            cbar_curve: None,
            cbar_log_scale: false,
        };
    }

    let span = vmax - vmin;
    if !span.is_finite() || span <= 0.0 {
        // Uniform single-value grid (e.g. `Any` or equal counts): shade at full intensity,
        // and return a uniform colorbar curve at 1.0 so the colorbar matches the pixel hue.
        for &i in &valid_indices {
            norm[i] = 1.0;
        }
        return TransferOutput {
            norm,
            cbar_curve: Some([1.0; 256]),
            cbar_log_scale: false,
        };
    }

    match how {
        DatashadeHow::EqHist => {
            // For positive skewed distributions (`vmax / vmin >= 20`), sample the EqHist
            // colorbar LUT along a logarithmic guide coordinate so small counts (e.g. count=2
            // when vmax=10000) resolve cleanly on the colorbar rather than collapsing into bin 0.
            let use_log_cbar = vmin > 0.0 && (vmax / vmin) >= 20.0;
            let log_lo = if use_log_cbar { vmin.ln() } else { 0.0 };
            let log_span = if use_log_cbar {
                vmax.ln() - log_lo
            } else {
                0.0
            };
            let cbar_val_at = |k: usize| -> f64 {
                let u = k as f64 / 255.0;
                if use_log_cbar {
                    (log_lo + u * log_span).exp()
                } else {
                    vmin + u * span
                }
            };

            if n_valid <= 1_000_000 {
                let mut pairs: Vec<(f64, usize)> =
                    valid_indices.iter().map(|&i| (values[i], i)).collect();
                pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

                let first_val = pairs[0].0;
                let mut first_end = 1usize;
                while first_end < n_valid && pairs[first_end].0 == first_val {
                    first_end += 1;
                }
                let last_val = pairs[n_valid - 1].0;
                let mut last_start = n_valid - 1;
                while last_start > 0 && pairs[last_start - 1].0 == last_val {
                    last_start -= 1;
                }
                let lo_rank = 0.5 * ((first_end - 1) as f64);
                let hi_rank = 0.5 * ((last_start + n_valid - 1) as f64);
                let rank_span = hi_rank - lo_rank;

                let mut knots: Vec<(f64, f64)> = Vec::new();
                let mut start = 0usize;
                while start < n_valid {
                    let v = pairs[start].0;
                    let mut end = start + 1;
                    while end < n_valid && pairs[end].0 == v {
                        end += 1;
                    }
                    let mid = 0.5 * ((start + end - 1) as f64);
                    let t = if rank_span > 0.0 {
                        ((mid - lo_rank) / rank_span).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    knots.push((v, t));
                    for &(_, idx) in &pairs[start..end] {
                        norm[idx] = t as f32;
                    }
                    start = end;
                }

                let mut curve = [0.0_f64; 256];
                for (k, slot) in curve.iter_mut().enumerate() {
                    let vk = cbar_val_at(k);
                    let pos = knots.partition_point(|&(kv, _)| kv < vk);
                    *slot = if pos == 0 {
                        knots[0].1
                    } else if pos >= knots.len() {
                        knots[knots.len() - 1].1
                    } else {
                        let (v0, t0) = knots[pos - 1];
                        let (v1, t1) = knots[pos];
                        let dv = v1 - v0;
                        if dv > 0.0 {
                            (t0 + ((vk - v0) / dv) * (t1 - t0)).clamp(0.0, 1.0)
                        } else {
                            t1
                        }
                    };
                }
                TransferOutput {
                    norm,
                    cbar_curve: Some(curve),
                    cbar_log_scale: use_log_cbar,
                }
            } else {
                // Fast 4096-bin fine CDF histogram for gigantic rasters (> 1M valid pixels).
                const NBINS: usize = 4096;
                let mut hist = vec![0u64; NBINS];
                let inv_span = ((NBINS - 1) as f64) / span;
                for &i in &valid_indices {
                    let b = (((values[i] - vmin) * inv_span).clamp(0.0, (NBINS - 1) as f64)
                        as usize)
                        .min(NBINS - 1);
                    hist[b] += 1;
                }
                let mut cdf = vec![0.0_f64; NBINS];
                let mut acc = 0u64;
                for b in 0..NBINS {
                    acc += hist[b];
                    cdf[b] = acc as f64;
                }
                let c_lo = cdf.iter().copied().find(|&c| c > 0.0).unwrap_or(0.0);
                let c_hi = (n_valid as f64).max(c_lo + 1.0);
                let c_span = c_hi - c_lo;
                for &i in &valid_indices {
                    let b = (((values[i] - vmin) * inv_span).clamp(0.0, (NBINS - 1) as f64)
                        as usize)
                        .min(NBINS - 1);
                    norm[i] = ((cdf[b] - c_lo) / c_span).clamp(0.0, 1.0) as f32;
                }
                let mut curve = [0.0_f64; 256];
                for (k, slot) in curve.iter_mut().enumerate() {
                    let vk = cbar_val_at(k);
                    let b = (((vk - vmin) * inv_span).clamp(0.0, (NBINS - 1) as f64) as usize)
                        .min(NBINS - 1);
                    *slot = ((cdf[b] - c_lo) / c_span).clamp(0.0, 1.0);
                }
                TransferOutput {
                    norm,
                    cbar_curve: Some(curve),
                    cbar_log_scale: use_log_cbar,
                }
            }
        }
        DatashadeHow::Linear => {
            let inv_span = 1.0 / span;
            for &i in &valid_indices {
                norm[i] = ((values[i] - vmin) * inv_span).clamp(0.0, 1.0) as f32;
            }
            TransferOutput {
                norm,
                cbar_curve: None,
                cbar_log_scale: false,
            }
        }
        DatashadeHow::Log => {
            for &i in &valid_indices {
                norm[i] = eval_analytic_transfer(values[i], vmin, vmax, how) as f32;
            }
            if vmin > 0.0 {
                // Multiplicative log matches `ColorNorm::Log` exactly — no warped LUT needed.
                TransferOutput {
                    norm,
                    cbar_curve: None,
                    cbar_log_scale: true,
                }
            } else {
                let mut curve = [0.0_f64; 256];
                for (k, slot) in curve.iter_mut().enumerate() {
                    let vk = vmin + (k as f64 / 255.0) * span;
                    *slot = eval_analytic_transfer(vk, vmin, vmax, how);
                }
                TransferOutput {
                    norm,
                    cbar_curve: Some(curve),
                    cbar_log_scale: false,
                }
            }
        }
        DatashadeHow::Cbrt | DatashadeHow::Power(_) => {
            for &i in &valid_indices {
                norm[i] = eval_analytic_transfer(values[i], vmin, vmax, how) as f32;
            }
            let mut curve = [0.0_f64; 256];
            for (k, slot) in curve.iter_mut().enumerate() {
                let vk = vmin + (k as f64 / 255.0) * span;
                *slot = eval_analytic_transfer(vk, vmin, vmax, how);
            }
            TransferOutput {
                norm,
                cbar_curve: Some(curve),
                cbar_log_scale: false,
            }
        }
    }
}

/// Choose an automatic circular dilation radius `0..=max_spread_px` based on 8-neighbor
/// occupancy sparsity (matching Datashader's `tf.dynspread`).
fn compute_dynspread_radius(rgba: &[u8], nx: usize, ny: usize, max_spread_px: usize) -> usize {
    if max_spread_px == 0 || nx == 0 || ny == 0 {
        return 0;
    }
    let mut populated = 0u64;
    let mut connected = 0u64;
    for r in 0..ny {
        let r_lo = r.saturating_sub(1);
        let r_hi = (r + 1).min(ny - 1);
        for c in 0..nx {
            if rgba[(r * nx + c) * 4 + 3] == 0 {
                continue;
            }
            populated += 1;
            let c_lo = c.saturating_sub(1);
            let c_hi = (c + 1).min(nx - 1);
            let mut has_neighbor = false;
            'nbr: for nr in r_lo..=r_hi {
                for nc in c_lo..=c_hi {
                    if (nr != r || nc != c) && rgba[(nr * nx + nc) * 4 + 3] > 0 {
                        has_neighbor = true;
                        break 'nbr;
                    }
                }
            }
            if has_neighbor {
                connected += 1;
            }
        }
    }
    if populated == 0 {
        return 0;
    }
    let frac = (connected as f64) / (populated as f64);
    if frac >= 0.5 {
        0
    } else if frac < 0.05 {
        max_spread_px
    } else if frac < 0.20 {
        2usize.min(max_spread_px)
    } else {
        1usize.min(max_spread_px)
    }
}

/// Circular morphological dilation that preserves original peaks and smoothly composites
/// neighbor colors onto surrounding transparent cells without dark-halo artifacts.
fn apply_circular_spread(rgba: &[u8], nx: usize, ny: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || nx == 0 || ny == 0 {
        return rgba.to_vec();
    }
    let r_i = radius as isize;
    let r2 = r_i * r_i;
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    for dr in -r_i..=r_i {
        for dc in -r_i..=r_i {
            if dr * dr + dc * dc <= r2 && (dr != 0 || dc != 0) {
                offsets.push((dr, dc));
            }
        }
    }

    let n_cells = nx * ny;
    let mut sum_r = vec![0.0_f32; n_cells];
    let mut sum_g = vec![0.0_f32; n_cells];
    let mut sum_b = vec![0.0_f32; n_cells];
    let mut sum_w = vec![0.0_f32; n_cells];
    let mut max_a = vec![0u8; n_cells];

    for r in 0..ny {
        let row_off = r * nx;
        for c in 0..nx {
            let src_idx = (row_off + c) * 4;
            let sa = rgba[src_idx + 3];
            if sa == 0 {
                continue;
            }
            let sr = rgba[src_idx] as f32;
            let sg = rgba[src_idx + 1] as f32;
            let sb = rgba[src_idx + 2] as f32;
            let w = sa as f32;

            for &(dr, dc) in &offsets {
                let nr = (r as isize) + dr;
                let nc = (c as isize) + dc;
                if nr >= 0 && nr < (ny as isize) && nc >= 0 && nc < (nx as isize) {
                    let dst = (nr as usize) * nx + (nc as usize);
                    sum_r[dst] += sr * w;
                    sum_g[dst] += sg * w;
                    sum_b[dst] += sb * w;
                    sum_w[dst] += w;
                    if sa > max_a[dst] {
                        max_a[dst] = sa;
                    }
                }
            }
        }
    }

    let mut out = rgba.to_vec();
    for i in 0..n_cells {
        let base = i * 4;
        if out[base + 3] == 0 && max_a[i] > 0 && sum_w[i] > 0.0 {
            let inv_w = 1.0 / sum_w[i];
            out[base] = (sum_r[i] * inv_w).round().clamp(0.0, 255.0) as u8;
            out[base + 1] = (sum_g[i] * inv_w).round().clamp(0.0, 255.0) as u8;
            out[base + 2] = (sum_b[i] * inv_w).round().clamp(0.0, 255.0) as u8;
            out[base + 3] = max_a[i];
        }
    }
    out
}

/// Shade a [`DatashadeGrid`] into a straight RGBA8 raster buffer with transparent empty pixels.
pub fn shade_grid(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    how: DatashadeHow,
    spread_px: usize,
    dynspread: bool,
    alpha: f32,
) -> DatashadeRgba {
    shade_grid_inner(grid, cmap, how, spread_px, dynspread, 3, alpha, 0.15)
}

/// Shade a [`DatashadeGrid`] using all shading parameters from [`DatashadeConfig`].
pub fn shade_grid_with_options(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    cfg: &DatashadeConfig,
) -> DatashadeRgba {
    shade_grid_inner(
        grid,
        cmap,
        cfg.how,
        cfg.spread_px,
        cfg.dynspread,
        cfg.max_spread_px,
        cfg.alpha,
        cfg.min_alpha,
    )
}

/// Validated shading helper returning `Err` on invalid `gamma`, `alpha`, or `min_alpha`.
pub fn try_shade_grid(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    cfg: &DatashadeConfig,
) -> Result<DatashadeRgba, CoreError> {
    if !cfg.alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "datashade alpha must be finite, got {}",
            cfg.alpha
        )));
    }
    if !cfg.min_alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "datashade min_alpha must be finite, got {}",
            cfg.min_alpha
        )));
    }
    if let DatashadeHow::Power(gamma) = cfg.how
        && (!gamma.is_finite() || gamma <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "datashade power gamma must be finite and > 0, got {gamma}"
        )));
    }
    Ok(shade_grid_with_options(grid, cmap, cfg))
}

#[allow(clippy::too_many_arguments)]
fn shade_grid_inner(
    grid: &DatashadeGrid,
    cmap: &Colormap,
    how: DatashadeHow,
    spread_px: usize,
    dynspread: bool,
    max_spread_px: usize,
    alpha: f32,
    min_alpha: f32,
) -> DatashadeRgba {
    let nx = grid.nx;
    let ny = grid.ny;
    let n_cells = nx * ny;
    let eff_alpha = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let eff_min_alpha = if min_alpha.is_finite() {
        min_alpha.clamp(0.0, 1.0)
    } else {
        0.15
    };

    let mut rgba = vec![0u8; n_cells * 4];
    if grid.total_binned == 0 || eff_alpha <= 0.0 {
        return DatashadeRgba {
            rgba,
            nx,
            ny,
            x_bounds: grid.x_bounds,
            y_bounds: grid.y_bounds,
            vmin: grid.vmin,
            vmax: grid.vmax,
            total_binned: grid.total_binned,
            cmap: cmap.name.clone(),
            colorbar_lut: None,
            colorbar_log_scale: false,
        };
    }

    let transfer = compute_transfer(&grid.values, &grid.counts, grid.vmin, grid.vmax, how);
    let norm = transfer.norm;
    let colorbar_log_scale = transfer.cbar_log_scale;

    // Precompute a 256-entry colormap LUT once.
    let mut lut = [[0u8; 4]; 256];
    for (idx, slot) in lut.iter_mut().enumerate() {
        *slot = cmap.sample(idx as f64 / 255.0).to_rgba8();
    }

    let colorbar_lut = transfer.cbar_curve.map(|curve| {
        let mut out = Vec::with_capacity(256);
        for &t in &curve {
            let idx = ((t.clamp(0.0, 1.0) * 255.0).round() as usize).min(255);
            let [r, g, b, _] = lut[idx];
            out.push([r, g, b, 255]);
        }
        out
    });

    let alpha_span = 1.0 - eff_min_alpha;
    for i in 0..n_cells {
        let t = norm[i];
        if t.is_finite() {
            let lut_idx = ((t * 255.0).round() as usize).min(255);
            let [r, g, b, ca] = lut[lut_idx];
            let a_f = (eff_min_alpha + alpha_span * t) * eff_alpha * ((ca as f32) / 255.0);
            let mut a8 = (a_f.clamp(0.0, 1.0) * 255.0).round() as u8;
            if eff_alpha > 0.0 && eff_min_alpha > 0.0 && ca > 0 {
                a8 = a8.max(1);
            }
            let base = i * 4;
            rgba[base] = r;
            rgba[base + 1] = g;
            rgba[base + 2] = b;
            rgba[base + 3] = a8;
        }
    }

    let radius = if spread_px > 0 {
        spread_px
    } else if dynspread {
        compute_dynspread_radius(&rgba, nx, ny, max_spread_px)
    } else {
        0
    };
    if radius > 0 {
        rgba = apply_circular_spread(&rgba, nx, ny, radius);
    }

    DatashadeRgba {
        rgba,
        nx,
        ny,
        x_bounds: grid.x_bounds,
        y_bounds: grid.y_bounds,
        vmin: grid.vmin,
        vmax: grid.vmax,
        total_binned: grid.total_binned,
        cmap: cmap.name.clone(),
        colorbar_lut,
        colorbar_log_scale,
    }
}

/// Build a discrete RGBA LUT representing `colors` for categorical colorbars.
///
/// Preserves the exact per-category colors 1:1 so discrete colorbar rendering indexes
/// each category band without interpolating across adjacent categories.
fn build_categorical_colorbar_lut(colors: &[[u8; 4]]) -> Option<Vec<[u8; 4]>> {
    if colors.is_empty() {
        return None;
    }
    Some(
        colors
            .iter()
            .map(|&[r, g, b, a]| [r, g, b, if a == 0 { 0 } else { 255 }])
            .collect(),
    )
}

/// Aggregate and shade categorical 2D points `(x, y, categories)` with per-category RGBA colors.
///
/// Accumulates alpha-weighted RGB sums and total pixel density in a single O(N) pass,
/// maps total density through `cfg.how` to determine pixel opacity, and composites distinct
/// category colors cleanly with transparent empty cells.
pub fn aggregate_categorical_points(
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
) -> Result<DatashadeRgba, CoreError> {
    validate_config(cfg)?;
    if x.len() != y.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "datashade x.len() ({}) != y.len() ({})",
            x.len(),
            y.len()
        )));
    }
    if categories.len() != x.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "datashade categories.len() ({}) != x.len() ({})",
            categories.len(),
            x.len()
        )));
    }
    if colors.is_empty() && !x.is_empty() {
        return Err(CoreError::InvalidSpec(
            "datashade categorical colors must be non-empty".to_string(),
        ));
    }

    // Validate all category indices upfront (including out-of-view points).
    let n_colors = colors.len();
    for &cat in categories {
        if (cat as usize) >= n_colors {
            return Err(CoreError::InvalidSpec(format!(
                "datashade category index {cat} out of bounds for {n_colors} colors"
            )));
        }
    }

    let bounds = resolve_bounds(x, y, None, false, cfg)?;
    let nx = cfg.nx;
    let ny = cfg.ny;
    let n_cells = nx * ny;
    let cbar_lut = build_categorical_colorbar_lut(colors);

    if !bounds.has_data || x.is_empty() {
        return Ok(DatashadeRgba {
            rgba: vec![0u8; n_cells * 4],
            nx,
            ny,
            x_bounds: bounds.x_bounds,
            y_bounds: bounds.y_bounds,
            vmin: 0.0,
            vmax: n_colors.max(1) as f64,
            total_binned: 0,
            cmap: "categorical".to_string(),
            colorbar_lut: cbar_lut,
            colorbar_log_scale: false,
        });
    }

    let tx0 = bounds.tx0;
    let tx1 = bounds.tx1;
    let ty0 = bounds.ty0;
    let ty1 = bounds.ty1;
    let inv_dx = (nx as f64) / (tx1 - tx0);
    let inv_dy = (ny as f64) / (ty1 - ty0);
    let nx_max = nx - 1;
    let ny_max = ny - 1;
    let linear_both =
        matches!(cfg.xscale, ScaleKind::Linear) && matches!(cfg.yscale, ScaleKind::Linear);

    let mut counts = vec![0u64; n_cells];
    let mut sum_r = vec![0.0_f64; n_cells];
    let mut sum_g = vec![0.0_f64; n_cells];
    let mut sum_b = vec![0.0_f64; n_cells];
    let mut sum_w = vec![0.0_f64; n_cells];
    let mut total_binned = 0u64;

    for i in 0..x.len() {
        let xi = x[i];
        let yi = y[i];
        let (tx, ty) = if linear_both {
            (xi, yi)
        } else {
            if !in_scale_domain(xi, &cfg.xscale) || !in_scale_domain(yi, &cfg.yscale) {
                continue;
            }
            (
                scale_forward(xi, &cfg.xscale),
                scale_forward(yi, &cfg.yscale),
            )
        };
        if tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1 {
            let cat = categories[i] as usize;
            let [r, g, b, a] = colors[cat];
            let w = (a as f64) / 255.0;
            let col = (((tx - tx0) * inv_dx) as usize).min(nx_max);
            let iy = (((ty - ty0) * inv_dy) as usize).min(ny_max);
            let idx = (ny_max - iy) * nx + col;
            counts[idx] += 1;
            sum_r[idx] += (r as f64) * w;
            sum_g[idx] += (g as f64) * w;
            sum_b[idx] += (b as f64) * w;
            sum_w[idx] += w;
            total_binned += 1;
        }
    }

    let count_vals: Vec<f64> = counts
        .iter()
        .map(|&c| if c > 0 { c as f64 } else { f64::NAN })
        .collect();
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &c in &counts {
        if c > 0 {
            let cf = c as f64;
            if cf < vmin {
                vmin = cf;
            }
            if cf > vmax {
                vmax = cf;
            }
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        vmin = 0.0;
        vmax = 1.0;
    }

    let eff_alpha = cfg.alpha.clamp(0.0, 1.0);
    let eff_min_alpha = cfg.min_alpha.clamp(0.0, 1.0);
    let alpha_span = 1.0 - eff_min_alpha;
    let mut rgba = vec![0u8; n_cells * 4];

    if total_binned > 0 && eff_alpha > 0.0 {
        let norm = compute_transfer(&count_vals, &counts, vmin, vmax, cfg.how).norm;
        for i in 0..n_cells {
            let c = counts[i];
            if c > 0 && norm[i].is_finite() && sum_w[i] > 0.0 {
                let inv_w = 1.0 / sum_w[i];
                let r = (sum_r[i] * inv_w).round().clamp(0.0, 255.0) as u8;
                let g = (sum_g[i] * inv_w).round().clamp(0.0, 255.0) as u8;
                let b = (sum_b[i] * inv_w).round().clamp(0.0, 255.0) as u8;
                let mean_cat_a = (sum_w[i] / (c as f64)) as f32;
                let a_f = (eff_min_alpha + alpha_span * norm[i]) * eff_alpha * mean_cat_a;
                let mut a8 = (a_f.clamp(0.0, 1.0) * 255.0).round() as u8;
                if eff_alpha > 0.0 && eff_min_alpha > 0.0 && mean_cat_a > 0.0 {
                    a8 = a8.max(1);
                }
                let base = i * 4;
                rgba[base] = r;
                rgba[base + 1] = g;
                rgba[base + 2] = b;
                rgba[base + 3] = a8;
            }
        }

        let radius = if cfg.spread_px > 0 {
            cfg.spread_px
        } else if cfg.dynspread {
            compute_dynspread_radius(&rgba, nx, ny, cfg.max_spread_px)
        } else {
            0
        };
        if radius > 0 {
            rgba = apply_circular_spread(&rgba, nx, ny, radius);
        }
    }

    Ok(DatashadeRgba {
        rgba,
        nx,
        ny,
        x_bounds: bounds.x_bounds,
        y_bounds: bounds.y_bounds,
        vmin,
        vmax,
        total_binned,
        cmap: "categorical".to_string(),
        colorbar_lut: cbar_lut,
        colorbar_log_scale: false,
    })
}

fn resolve_effective_config(
    spec: &FigureSpec,
    axes_id: usize,
    cfg: &DatashadeConfig,
) -> Result<DatashadeConfig, CoreError> {
    let ax = spec
        .axes_ref(axes_id)
        .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes_id {axes_id}")))?;
    let mut eff = cfg.clone();
    if matches!(eff.xscale, ScaleKind::Linear) && !matches!(ax.config.xscale, ScaleKind::Linear) {
        eff.xscale = ax.config.xscale.clone();
    }
    if matches!(eff.yscale, ScaleKind::Linear) && !matches!(ax.config.yscale, ScaleKind::Linear) {
        eff.yscale = ax.config.yscale.clone();
    }
    if eff.x_range.is_none()
        && let Some((lo, hi)) = ax.config.xlim
        && lo.is_finite()
        && hi.is_finite()
        && lo < hi
        && in_scale_domain(lo, &eff.xscale)
        && in_scale_domain(hi, &eff.xscale)
    {
        eff.x_range = Some((lo, hi));
    }
    if eff.y_range.is_none()
        && let Some((lo, hi)) = ax.config.ylim
        && lo.is_finite()
        && hi.is_finite()
        && lo < hi
        && in_scale_domain(lo, &eff.yscale)
        && in_scale_domain(hi, &eff.yscale)
    {
        eff.y_range = Some((lo, hi));
    }
    Ok(eff)
}

fn register_datashade_colorbar_lut(
    spec: &mut FigureSpec,
    axes_id: usize,
    prefix: &str,
    lut: Vec<[u8; 4]>,
) -> String {
    let mut idx = 0usize;
    loop {
        let candidate = format!("__datashade_{prefix}_{axes_id}_{idx}");
        if !spec.custom_colormaps.contains_key(&candidate) {
            spec.custom_colormaps.insert(candidate.clone(), lut);
            return candidate;
        }
        idx += 1;
    }
}

/// Resolve a colormap reference (`name`, supporting exact-key precedence, case-insensitive
/// lookup, and `_r` / `_s` suffix combinations matching `FigureSpec::resolve_colormap`) to its
/// canonical key inside `spec.custom_colormaps`, if any.
fn resolve_custom_cmap_key<'a>(spec: &'a FigureSpec, name: &str) -> Option<&'a str> {
    let trimmed = name.trim();
    let lookup_key = |key: &str| -> Option<&'a str> {
        spec.custom_colormaps
            .get_key_value(key)
            .map(|(k, _)| k.as_str())
            .or_else(|| {
                spec.custom_colormaps
                    .keys()
                    .find(|k| k.eq_ignore_ascii_case(key))
                    .map(String::as_str)
            })
    };

    if let Some(exact) = lookup_key(trimmed) {
        return Some(exact);
    }
    let mut base = trimmed;
    let mut rev = false;
    let mut shift = false;
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            rev = !rev;
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            shift = !shift;
            base = b;
        } else {
            break;
        }
    }
    if rev || shift {
        return lookup_key(base);
    }
    None
}

fn series_colormap_name(s: &SeriesSpec) -> Option<&str> {
    match s {
        SeriesSpec::GeoRaster { colormap, .. }
        | SeriesSpec::Image { colormap, .. }
        | SeriesSpec::QuadMesh { colormap, .. }
        | SeriesSpec::Contour { colormap, .. }
        | SeriesSpec::Surface3D { colormap, .. }
        | SeriesSpec::HexBin { colormap, .. }
        | SeriesSpec::TriColor { colormap, .. }
        | SeriesSpec::TriContour { colormap, .. } => Some(colormap.as_str()),
        SeriesSpec::Scatter { colormap, .. }
        | SeriesSpec::Scatter3D { colormap, .. }
        | SeriesSpec::StreamPlot { colormap, .. } => colormap.as_deref(),
        _ => None,
    }
}

fn collect_axes_custom_cmaps(
    spec: &FigureSpec,
    ax: &crate::spec::AxesSpec,
    skip_series: Option<(usize, usize)>,
    out: &mut std::collections::HashSet<String>,
) {
    for (s_idx, s) in ax.series.iter().enumerate() {
        if skip_series == Some((ax.id, s_idx)) {
            continue;
        }
        if let Some(cmap_ref) = series_colormap_name(s)
            && let Some(resolved) = resolve_custom_cmap_key(spec, cmap_ref)
        {
            out.insert(resolved.to_string());
        }
    }
    if let Some(tx) = &ax.twin_x {
        collect_axes_custom_cmaps(spec, tx, skip_series, out);
    }
    if let Some(ty) = &ax.twin_y {
        collect_axes_custom_cmaps(spec, ty, skip_series, out);
    }
    for twin in &ax.extra_twins {
        collect_axes_custom_cmaps(spec, twin, skip_series, out);
    }
    for panel in &ax.panels {
        collect_axes_custom_cmaps(spec, &panel.axes, skip_series, out);
    }
    for inset in &ax.insets {
        collect_axes_custom_cmaps(spec, &inset.axes, skip_series, out);
    }
}

fn collect_referenced_custom_cmaps(
    spec: &FigureSpec,
    skip_series: Option<(usize, usize)>,
    extra_refs: &[&str],
) -> std::collections::HashSet<String> {
    let mut live = std::collections::HashSet::new();
    for ax in &spec.axes {
        collect_axes_custom_cmaps(spec, ax, skip_series, &mut live);
    }
    for g in &spec.guides {
        if let crate::spec::GuideSpec::Colorbar { colormap, .. } = g
            && let Some(resolved) = resolve_custom_cmap_key(spec, colormap)
        {
            live.insert(resolved.to_string());
        }
    }
    for extra in extra_refs {
        if let Some(resolved) = resolve_custom_cmap_key(spec, extra) {
            live.insert(resolved.to_string());
        }
    }
    live
}

/// Remove any `__datashade_*` custom colormaps not referenced by any remaining series,
/// nested axes (twins/panels/insets), materialized guides, or `protected` external keys
/// (resolving `_r` / `_s` suffixes and case-insensitive aliases).
pub fn prune_unused_datashade_colormaps_with_protected(
    spec: &mut FigureSpec,
    protected: &[String],
) {
    let extra_refs: Vec<&str> = protected.iter().map(String::as_str).collect();
    let live = collect_referenced_custom_cmaps(spec, None, &extra_refs);
    let candidates: Vec<String> = spec
        .custom_colormaps
        .keys()
        .filter(|k| k.starts_with("__datashade_"))
        .cloned()
        .collect();
    for key in candidates {
        if !live.contains(&key) {
            spec.custom_colormaps.remove(&key);
        }
    }
}

/// Remove any `__datashade_*` custom colormaps not referenced by any remaining series or guide.
pub fn prune_unused_datashade_colormaps(spec: &mut FigureSpec) {
    prune_unused_datashade_colormaps_with_protected(spec, &[]);
}

fn attach_shaded_series(
    spec: &mut FigureSpec,
    axes_id: usize,
    shaded: DatashadeRgba,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    cbar_prefix: &str,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    // Validate axes_id and replace_idx BEFORE mutating spec.custom_colormaps so a
    // rejected replacement leaves FigureSpec completely unchanged. Resolve any aliased
    // prior colormap name (`_r`/`_s`/uppercase) to its canonical stored key.
    let prev_custom_cmap: Option<String> = {
        let ax = spec
            .axes_ref(axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes_id {axes_id}")))?;
        if let Some(idx) = replace_idx {
            if idx >= ax.series.len() {
                return Err(CoreError::InvalidSpec(format!(
                    "datashade replace_idx {idx} out of bounds for {} series",
                    ax.series.len()
                )));
            }
            series_colormap_name(&ax.series[idx])
                .and_then(|raw| resolve_custom_cmap_key(spec, raw))
                .filter(|k| k.starts_with("__datashade_"))
                .map(str::to_string)
        } else {
            None
        }
    };

    let expected_prefix = format!("__datashade_{cbar_prefix}_");
    let effective_cmap = if let Some(lut) = shaded.colorbar_lut {
        let referenced_elsewhere = prev_custom_cmap.as_ref().map(|_| {
            let extra_refs: Vec<&str> = protected_cmaps.iter().map(String::as_str).collect();
            collect_referenced_custom_cmaps(spec, replace_idx.map(|i| (axes_id, i)), &extra_refs)
        });
        let can_reuse_inplace = prev_custom_cmap.as_deref().is_some_and(|k| {
            k.starts_with(&expected_prefix)
                && referenced_elsewhere
                    .as_ref()
                    .is_none_or(|live| !live.contains(k))
        });
        if can_reuse_inplace && let Some(reuse_key) = prev_custom_cmap {
            // Overwrite the exclusively owned compatible LUT slot in place so repeated
            // set_xlim/set_ylim refreshes never accumulate unbounded custom_colormaps entries.
            spec.custom_colormaps.insert(reuse_key.clone(), lut);
            reuse_key
        } else {
            if let Some(old_key) = prev_custom_cmap
                && referenced_elsewhere
                    .as_ref()
                    .is_none_or(|live| !live.contains(&old_key))
            {
                spec.custom_colormaps.remove(&old_key);
            }
            register_datashade_colorbar_lut(spec, axes_id, cbar_prefix, lut)
        }
    } else {
        if let Some(old_key) = prev_custom_cmap {
            let mut extra_refs: Vec<&str> = protected_cmaps.iter().map(String::as_str).collect();
            extra_refs.push(shaded.cmap.as_str());
            let live = collect_referenced_custom_cmaps(
                spec,
                replace_idx.map(|i| (axes_id, i)),
                &extra_refs,
            );
            if !live.contains(&old_key) {
                spec.custom_colormaps.remove(&old_key);
            }
        }
        shaded.cmap.clone()
    };

    let series = SeriesSpec::GeoRaster {
        values: Vec::new(),
        rgba: Some(shaded.rgba),
        nrows: shaded.ny,
        ncols: shaded.nx,
        x_bounds: shaded.x_bounds,
        y_bounds: shaded.y_bounds,
        colormap: effective_cmap.clone(),
        vmin: Some(shaded.vmin),
        vmax: Some(shaded.vmax),
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: cfg.label.clone(),
        zorder: cfg.zorder.unwrap_or(1),
        source_crs: None,
        affine: None,
    };

    let ax = spec
        .axes_mut(axes_id)
        .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes_id {axes_id}")))?;
    let series_index = if let Some(idx) = replace_idx {
        if idx >= ax.series.len() {
            return Err(CoreError::InvalidSpec(format!(
                "datashade replace_idx {idx} out of bounds for {} series",
                ax.series.len()
            )));
        }
        ax.series[idx] = series;
        idx
    } else {
        let idx = ax.series.len();
        ax.add_series(series);
        idx
    };

    Ok(DatashadeResult {
        vmin: shaded.vmin,
        vmax: shaded.vmax,
        total_binned: shaded.total_binned,
        extent: (
            shaded.x_bounds.0,
            shaded.x_bounds.1,
            shaded.y_bounds.0,
            shaded.y_bounds.1,
        ),
        nx: shaded.nx,
        ny: shaded.ny,
        cmap: effective_cmap,
        series_index,
        colorbar_log_scale: shaded.colorbar_log_scale,
    })
}

/// Aggregate, shade, and attach a datashaded point cloud onto subplot `axes_id` of `spec`.
pub fn apply_datashade_points(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_points_at(spec, axes_id, x, y, values, cfg, None)
}

/// Aggregate, shade, and attach (or replace at `replace_idx`) a datashaded point cloud.
pub fn apply_datashade_points_at(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_points_at_protected(spec, axes_id, x, y, values, cfg, replace_idx, &[])
}

/// Like [`apply_datashade_points_at`], preserving any custom colormap key listed in `protected_cmaps`.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_points_at_protected(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    let eff = resolve_effective_config(spec, axes_id, cfg)?;
    let cmap = spec.resolve_colormap(&eff.cmap)?;
    let grid = aggregate_points(x, y, values, &eff)?;
    let shaded = shade_grid_with_options(&grid, &cmap, &eff);
    attach_shaded_series(
        spec,
        axes_id,
        shaded,
        &eff,
        replace_idx,
        "cbar",
        protected_cmaps,
    )
}

/// Aggregate, shade, and attach datashaded polylines onto subplot `axes_id` of `spec`.
pub fn apply_datashade_lines(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_lines_at(spec, axes_id, x, y, values, cfg, None)
}

/// Aggregate, shade, and attach (or replace at `replace_idx`) datashaded polylines.
pub fn apply_datashade_lines_at(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_lines_at_protected(spec, axes_id, x, y, values, cfg, replace_idx, &[])
}

/// Like [`apply_datashade_lines_at`], preserving any custom colormap key listed in `protected_cmaps`.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_lines_at_protected(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    let eff = resolve_effective_config(spec, axes_id, cfg)?;
    let cmap = spec.resolve_colormap(&eff.cmap)?;
    let grid = aggregate_lines(x, y, values, &eff)?;
    let shaded = shade_grid_with_options(&grid, &cmap, &eff);
    attach_shaded_series(
        spec,
        axes_id,
        shaded,
        &eff,
        replace_idx,
        "cbar",
        protected_cmaps,
    )
}

/// Aggregate, shade, and attach a categorical datashaded point cloud onto subplot `axes_id`.
pub fn apply_datashade_categorical(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_categorical_at(spec, axes_id, x, y, categories, colors, cfg, None)
}

/// Aggregate, shade, and attach (or replace at `replace_idx`) a categorical datashaded layer.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_categorical_at(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_categorical_at_protected(
        spec,
        axes_id,
        x,
        y,
        categories,
        colors,
        cfg,
        replace_idx,
        &[],
    )
}

/// Like [`apply_datashade_categorical_at`], preserving any custom colormap key listed in `protected_cmaps`.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_categorical_at_protected(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    let eff = resolve_effective_config(spec, axes_id, cfg)?;
    let shaded = aggregate_categorical_points(x, y, categories, colors, &eff)?;
    attach_shaded_series(
        spec,
        axes_id,
        shaded,
        &eff,
        replace_idx,
        "cat",
        protected_cmaps,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_top_left_and_bottom_right_exact() {
        let cfg = DatashadeConfig {
            nx: 10,
            ny: 8,
            x_range: Some((0.0, 10.0)),
            y_range: Some((0.0, 8.0)),
            ..DatashadeConfig::default()
        };
        let x = [0.0, 10.0];
        let y = [8.0, 0.0];
        let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
        assert_eq!(grid.total_binned, 2);
        assert_eq!(
            grid.counts[0], 1,
            "(x_min, y_max) must land in row 0, col 0"
        );
        assert_eq!(
            grid.counts[(cfg.ny - 1) * cfg.nx + (cfg.nx - 1)],
            1,
            "(x_max, y_min) must land in bottom-right"
        );
        assert_eq!(grid.counts.iter().sum::<u64>(), grid.total_binned);
    }

    #[test]
    fn count_conservation_and_nan_inf_exclusion() {
        let cfg = DatashadeConfig {
            nx: 20,
            ny: 20,
            x_range: Some((0.0, 10.0)),
            y_range: Some((0.0, 10.0)),
            ..DatashadeConfig::default()
        };
        let x = [0.0, 5.0, 10.0, f64::NAN, f64::INFINITY, -1.0, 11.0, 2.5];
        let y = [0.0, 5.0, 10.0, 5.0, 5.0, 5.0, 5.0, f64::NEG_INFINITY];
        let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
        assert_eq!(grid.total_binned, 3);
        assert_eq!(grid.counts.iter().sum::<u64>(), 3);
    }

    #[test]
    fn welford_std_accurate_on_large_offset() {
        let cfg = DatashadeConfig {
            nx: 4,
            ny: 4,
            x_range: Some((0.0, 1.0)),
            y_range: Some((0.0, 1.0)),
            agg: DatashadeAgg::Std,
            ..DatashadeConfig::default()
        };
        let x = [0.5, 0.5, 0.5];
        let y = [0.5, 0.5, 0.5];
        let v = [1e9, 1e9 + 1.0, 1e9 + 2.0];
        let grid = aggregate_points(&x, &y, Some(&v), &cfg).unwrap();
        let expected = (2.0_f64 / 3.0).sqrt();
        let got = grid.values.iter().copied().find(|z| z.is_finite()).unwrap();
        assert!(
            (got - expected).abs() < 1e-12,
            "Welford std lost precision: got {got}, expected {expected}"
        );
    }

    #[test]
    fn all_aggs_satisfy_ordering_and_validation() {
        let x = [0.5, 0.5, 0.5, 0.5];
        let y = [0.5, 0.5, 0.5, 0.5];
        let v = [2.0, 4.0, 6.0, 8.0];
        let base = DatashadeConfig {
            nx: 4,
            ny: 4,
            x_range: Some((0.0, 1.0)),
            y_range: Some((0.0, 1.0)),
            ..DatashadeConfig::default()
        };

        for agg in [
            DatashadeAgg::Sum,
            DatashadeAgg::Mean,
            DatashadeAgg::Min,
            DatashadeAgg::Max,
            DatashadeAgg::Std,
        ] {
            let mut c = base.clone();
            c.agg = agg;
            assert!(aggregate_points(&x, &y, None, &c).is_err());
        }

        let get_cell = |agg: DatashadeAgg| -> f64 {
            let mut c = base.clone();
            c.agg = agg;
            let g = aggregate_points(&x, &y, Some(&v), &c).unwrap();
            g.values.into_iter().find(|z| z.is_finite()).unwrap()
        };

        assert_eq!(get_cell(DatashadeAgg::Count), 4.0);
        assert_eq!(get_cell(DatashadeAgg::Sum), 20.0);
        assert_eq!(get_cell(DatashadeAgg::Mean), 5.0);
        assert_eq!(get_cell(DatashadeAgg::Min), 2.0);
        assert_eq!(get_cell(DatashadeAgg::Max), 8.0);
        assert_eq!(get_cell(DatashadeAgg::Any), 1.0);
        assert!((get_cell(DatashadeAgg::Std) - 5.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn line_aggregation_breaks_on_nan_clips_offscreen_and_dedups_vertices() {
        let cfg = DatashadeConfig {
            nx: 100,
            ny: 10,
            x_range: Some((0.0, 100.0)),
            y_range: Some((0.0, 10.0)),
            ..DatashadeConfig::default()
        };
        let x = [0.0, 10.0, 20.0, f64::NAN, 80.0, 100.0];
        let y = [5.0, 5.0, 5.0, f64::NAN, 5.0, 5.0];
        let grid = aggregate_lines(&x, &y, None, &cfg).unwrap();

        for r in 0..cfg.ny {
            for c in 30..70 {
                assert_eq!(
                    grid.counts[r * cfg.nx + c],
                    0,
                    "NaN gap must not be bridged at (r={r}, c={c})"
                );
            }
        }
        let max_hit = grid.counts.iter().copied().max().unwrap();
        assert_eq!(
            max_hit, 1,
            "shared polyline vertex must not be double-counted"
        );

        let x_huge = [-1e12, 1e12];
        let y_huge = [5.0, 5.0];
        let grid_huge = aggregate_lines(&x_huge, &y_huge, None, &cfg).unwrap();
        assert_eq!(grid_huge.total_binned, cfg.nx as u64);
    }

    #[test]
    fn categorical_quadrants_transparent_empty_and_alpha_weighting() {
        let cfg = DatashadeConfig {
            nx: 20,
            ny: 20,
            x_range: Some((0.0, 10.0)),
            y_range: Some((0.0, 10.0)),
            ..DatashadeConfig::default()
        };
        let x = [1.0, 9.0];
        let y = [9.0, 1.0];
        let cats = [0u32, 1u32];
        let colors = [[255, 0, 0, 255], [0, 0, 255, 255]];
        let shaded = aggregate_categorical_points(&x, &y, &cats, &colors, &cfg).unwrap();
        assert_eq!(shaded.total_binned, 2);

        let mid = (10 * cfg.nx + 10) * 4;
        assert_eq!(&shaded.rgba[mid..mid + 4], &[0, 0, 0, 0]);

        // Transparent blue category must NOT tint opaque red!
        let cfg1 = DatashadeConfig {
            nx: 1,
            ny: 1,
            x_range: Some((0.0, 1.0)),
            y_range: Some((0.0, 1.0)),
            ..DatashadeConfig::default()
        };
        let mixed = aggregate_categorical_points(
            &[0.5, 0.5],
            &[0.5, 0.5],
            &[0, 1],
            &[[255, 0, 0, 255], [0, 0, 255, 0]],
            &cfg1,
        )
        .unwrap();
        assert_eq!(&mixed.rgba[..3], &[255, 0, 0]);

        // Out-of-view invalid category index must still be rejected upfront.
        assert!(
            aggregate_categorical_points(&[5.0], &[0.5], &[8], &colors, &cfg1).is_err(),
            "out-of-range category index must be rejected even when out of bounds"
        );
    }

    #[test]
    fn logit_open_domain_excludes_boundary_and_outside_points() {
        let cfg = DatashadeConfig {
            nx: 5,
            ny: 1,
            x_range: None,
            y_range: Some((0.0, 1.0)),
            xscale: ScaleKind::Logit,
            ..DatashadeConfig::default()
        };
        let g =
            aggregate_points(&[-1.0, 0.0, 0.1, 0.5, 0.9, 1.0, 2.0], &[0.5; 7], None, &cfg).unwrap();
        assert_eq!(g.total_binned, 3);
        assert_eq!(g.x_bounds, (0.1, 0.9));
        assert_eq!(g.counts, vec![1, 0, 1, 0, 1]);
    }

    #[test]
    fn tiny_nonzero_span_and_invalid_gamma_handled_cleanly() {
        let cfg = DatashadeConfig {
            nx: 2,
            ny: 1,
            x_range: Some((0.0, 1.0)),
            y_range: Some((0.0, 1.0)),
            agg: DatashadeAgg::Mean,
            how: DatashadeHow::Linear,
            ..DatashadeConfig::default()
        };
        let g = aggregate_points(&[0.0, 1.0], &[0.0, 0.0], Some(&[0.0, 1e-18]), &cfg).unwrap();
        let cmap = Colormap::by_name("viridis").unwrap();
        let shaded = shade_grid_with_options(&g, &cmap, &cfg);
        assert_eq!(shaded.rgba[3], 38);
        assert_eq!(shaded.rgba[7], 255);

        // Raw shade_grid with invalid Power(-1.0) degrades safely to monotonic linear (no inversion)
        let bad_raw = shade_grid(&g, &cmap, DatashadeHow::Power(-1.0), 0, false, 1.0);
        assert_eq!(bad_raw.rgba[3], 38);
        assert_eq!(bad_raw.rgba[7], 255);

        // try_shade_grid rejects invalid Power(-1.0) explicitly
        let mut bad_cfg = cfg.clone();
        bad_cfg.how = DatashadeHow::Power(-1.0);
        assert!(try_shade_grid(&g, &cmap, &bad_cfg).is_err());
    }

    #[test]
    fn spread_and_dynspread_dilate_isolated_point() {
        let cfg_none = DatashadeConfig {
            nx: 30,
            ny: 30,
            x_range: Some((0.0, 10.0)),
            y_range: Some((0.0, 10.0)),
            spread_px: 0,
            dynspread: false,
            ..DatashadeConfig::default()
        };
        let x = [5.0];
        let y = [5.0];
        let cmap = Colormap::by_name("viridis").unwrap();
        let grid = aggregate_points(&x, &y, None, &cfg_none).unwrap();

        let s0 = shade_grid(&grid, &cmap, DatashadeHow::EqHist, 0, false, 1.0);
        let s_fixed = shade_grid(&grid, &cmap, DatashadeHow::EqHist, 2, false, 1.0);
        let s_dyn = shade_grid(&grid, &cmap, DatashadeHow::EqHist, 0, true, 1.0);

        let nonzero = |buf: &[u8]| buf.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert_eq!(nonzero(&s0.rgba), 1);
        assert!(nonzero(&s_fixed.rgba) >= 13);
        assert!(nonzero(&s_dyn.rgba) > 1);
    }

    #[test]
    fn eq_hist_and_all_transfer_functions_monotonic() {
        let x: Vec<f64> = (0..100)
            .flat_map(|k| std::iter::repeat_n(k as f64, k + 1))
            .collect();
        let y = vec![5.0; x.len()];
        let cfg = DatashadeConfig {
            nx: 100,
            ny: 10,
            x_range: Some((0.0, 100.0)),
            y_range: Some((0.0, 10.0)),
            ..DatashadeConfig::default()
        };
        let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
        for how in [
            DatashadeHow::EqHist,
            DatashadeHow::Log,
            DatashadeHow::Cbrt,
            DatashadeHow::Linear,
            DatashadeHow::Power(0.5),
        ] {
            let norm = compute_transfer(&grid.values, &grid.counts, grid.vmin, grid.vmax, how).norm;
            let mut prev = -1.0_f32;
            let mid_row = 4;
            for c in 0..cfg.nx {
                let t = norm[mid_row * cfg.nx + c];
                if t.is_finite() {
                    assert!(
                        t >= prev - 1e-6,
                        "{how:?} transfer was not monotonic: {t} < {prev} at col {c}"
                    );
                    prev = t;
                }
            }
        }
    }

    #[test]
    fn log_scale_binning_aligns_decades() {
        let cfg = DatashadeConfig {
            nx: 30,
            ny: 10,
            x_range: Some((1.0, 1000.0)),
            y_range: Some((0.0, 10.0)),
            xscale: ScaleKind::Log { base: 10.0 },
            ..DatashadeConfig::default()
        };
        let x = [1.0, 10.0, 100.0, 1000.0];
        let y = [5.0, 5.0, 5.0, 5.0];
        let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
        assert_eq!(grid.total_binned, 4);
        let hit_cols: Vec<usize> = (0..cfg.nx)
            .filter(|&c| (0..cfg.ny).any(|r| grid.counts[r * cfg.nx + c] > 0))
            .collect();
        assert_eq!(hit_cols, vec![0, 10, 20, 29]);
    }

    #[test]
    fn multiplicative_log_skewed_eqhist_257_cats_and_bounded_lut_reuse() {
        let cmap = Colormap::by_name("viridis").unwrap();

        // Multiplicative log transfer matches geometric midpoint for [100, 1000, 10000] and [1, 10, 100]
        let cfg_log = DatashadeConfig {
            nx: 3,
            ny: 1,
            x_range: Some((0.0, 1.0)),
            y_range: Some((0.0, 1.0)),
            agg: DatashadeAgg::Mean,
            how: DatashadeHow::Log,
            min_alpha: 1.0,
            ..DatashadeConfig::default()
        };
        let g1 = aggregate_points(
            &[0.0, 0.5, 1.0],
            &[0.5; 3],
            Some(&[1.0, 10.0, 100.0]),
            &cfg_log,
        )
        .unwrap();
        let g2 = aggregate_points(
            &[0.0, 0.5, 1.0],
            &[0.5; 3],
            Some(&[100.0, 1000.0, 10000.0]),
            &cfg_log,
        )
        .unwrap();
        let s1 = shade_grid_with_options(&g1, &cmap, &cfg_log);
        let s2 = shade_grid_with_options(&g2, &cmap, &cfg_log);
        assert_eq!(&s1.rgba[4..8], &s2.rgba[4..8]);
        assert_eq!(&s1.rgba[4..7], &[32, 144, 140]);
        assert!(s1.colorbar_log_scale && s1.colorbar_lut.is_none());

        // Extreme skew EqHist [1, 2, 10000] uses log-spaced colorbar LUT so count 2 resolves accurately
        let mut x_skew = Vec::with_capacity(10003);
        x_skew.push(0.15);
        x_skew.extend_from_slice(&[0.5, 0.5]);
        x_skew.extend(std::iter::repeat_n(0.85, 10000));
        let y_skew = vec![0.5; x_skew.len()];
        let cfg_skew = DatashadeConfig {
            nx: 3,
            ny: 1,
            x_range: Some((0.0, 1.0)),
            y_range: Some((0.0, 1.0)),
            min_alpha: 1.0,
            ..DatashadeConfig::default()
        };
        let g_skew = aggregate_points(&x_skew, &y_skew, None, &cfg_skew).unwrap();
        let s_skew = shade_grid_with_options(&g_skew, &cmap, &cfg_skew);
        assert!(s_skew.colorbar_log_scale);
        let lut = s_skew.colorbar_lut.as_ref().unwrap();
        let u_2 = 2.0_f64.ln() / 10000.0_f64.ln();
        let idx_2 = (u_2 * 255.0).round() as usize;
        assert!(
            idx_2 >= 15,
            "log-spaced LUT index for count=2 must not collapse to 0"
        );
        for ch in 0..3 {
            let diff = (lut[idx_2][ch] as i32 - s_skew.rgba[4 + ch] as i32).abs();
            assert!(
                diff <= 3,
                "log-spaced LUT at count=2 drifted on ch {ch}: {:?} vs {:?}",
                &lut[idx_2][..3],
                &s_skew.rgba[4..7]
            );
        }

        // 257-category palette preserves the final blue stop in the LUT
        let mut pal = vec![[255, 0, 0, 255]; 256];
        pal.push([0, 0, 255, 255]);
        let lut_cat = build_categorical_colorbar_lut(&pal).unwrap();
        assert_eq!(lut_cat.len(), 257);
        assert_eq!(lut_cat[256], [0, 0, 255, 255]);

        // 100 in-place refreshes reuse a single custom_colormaps key
        let mut spec = FigureSpec::subplots(1, 1);
        let cfg_r = DatashadeConfig {
            nx: 3,
            ny: 3,
            ..DatashadeConfig::default()
        };
        let r0 = apply_datashade_points_at(
            &mut spec,
            0,
            &[0.0, 0.5, 1.0],
            &[0.0, 0.5, 1.0],
            None,
            &cfg_r,
            None,
        )
        .unwrap();
        for i in 0..100 {
            let mut c = cfg_r.clone();
            c.x_range = Some((0.0, 1.0 + (i % 2) as f64));
            let ri = apply_datashade_points_at(
                &mut spec,
                0,
                &[0.0, 0.5, 1.0],
                &[0.0, 0.5, 1.0],
                None,
                &c,
                Some(r0.series_index),
            )
            .unwrap();
            assert_eq!(ri.cmap, r0.cmap);
        }
        assert_eq!(spec.custom_colormaps.len(), 1);
    }

    #[test]
    fn round3_discrete_categorical_lut_and_recursive_nested_pruning() {
        // Exact 1:1 categorical LUT and discrete sampling across odd/large palette sizes
        for n in [2usize, 3, 129, 256, 257, 300] {
            let pal: Vec<[u8; 4]> = (0..n)
                .map(|i| {
                    let h = (i * 0x9E3779) % (1 << 24);
                    [
                        ((h >> 16) & 0xFF) as u8,
                        ((h >> 8) & 0xFF) as u8,
                        (h & 0xFF) as u8,
                        255,
                    ]
                })
                .collect();
            let lut = build_categorical_colorbar_lut(&pal).unwrap();
            assert_eq!(lut.len(), n);
            let cm = Colormap::from_rgba_lut("__datashade_cat_0_0", lut);
            for (i, &expected) in pal.iter().enumerate() {
                assert_eq!(cm.sample_discrete_bin(i, n, false).to_rgba8(), expected);
            }
        }

        // Recursive pruning protects nested twins, panels, insets, and explicit protected keys
        let mut spec = FigureSpec::subplots(1, 2);
        let cell0 = crate::spec::GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        };
        let panel_id = spec.next_axes_id();
        let mut panel_ax = crate::spec::AxesSpec::new(panel_id, cell0.clone());
        let inset_id = panel_id + 1;
        let mut inset_ax = crate::spec::AxesSpec::new(inset_id, cell0.clone());
        let twin_id = inset_id + 1;
        let mut twin_ax = crate::spec::AxesSpec::new(twin_id, cell0);

        for (ax, key) in [
            (&mut panel_ax, "__datashade_cbar_panel"),
            (&mut inset_ax, "__datashade_cbar_inset"),
            (&mut twin_ax, "__datashade_cbar_twin"),
        ] {
            spec.custom_colormaps
                .insert(key.to_string(), vec![[255, 0, 0, 255]; 4]);
            ax.series.push(SeriesSpec::GeoRaster {
                values: Vec::new(),
                rgba: Some(vec![255, 0, 0, 255]),
                nrows: 1,
                ncols: 1,
                x_bounds: (0.0, 1.0),
                y_bounds: (0.0, 1.0),
                colormap: key.to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 1,
                source_crs: None,
                affine: None,
            });
        }
        spec.axes[0].panels.push(crate::spec::PanelSpec {
            side: crate::spec::Side::Right,
            width_pt: 72.0,
            pad_pt: 8.0,
            axes: Box::new(panel_ax),
            share: false,
        });
        spec.axes[0].insets.push(crate::spec::InsetSpec {
            bounds_frac: [0.1, 0.1, 0.5, 0.5],
            indicate_zoom: false,
            indicator_color: plotato_style::Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
        spec.axes[0].twin_x = Some(Box::new(twin_ax));

        spec.custom_colormaps.insert(
            "__datashade_cbar_queued".to_string(),
            vec![[0, 255, 0, 255]; 4],
        );
        spec.custom_colormaps.insert(
            "__datashade_cbar_stale".to_string(),
            vec![[0, 0, 255, 255]; 4],
        );

        prune_unused_datashade_colormaps_with_protected(
            &mut spec,
            &["__datashade_cbar_queued".to_string()],
        );
        assert!(spec.custom_colormaps.contains_key("__datashade_cbar_panel"));
        assert!(spec.custom_colormaps.contains_key("__datashade_cbar_inset"));
        assert!(spec.custom_colormaps.contains_key("__datashade_cbar_twin"));
        assert!(
            spec.custom_colormaps
                .contains_key("__datashade_cbar_queued")
        );
        assert!(!spec.custom_colormaps.contains_key("__datashade_cbar_stale"));
    }

    #[test]
    fn round5_direct_replace_pruning_and_bad_index_atomicity() {
        for lines in [false, true] {
            let mut fig = FigureSpec::subplots(1, 1);
            let mut cfg = DatashadeConfig {
                nx: 3,
                ny: 1,
                ..Default::default()
            };
            let x = [1.0, 2.0, 2.0];
            let y = [0.5; 3];
            let start = if lines {
                apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap()
            } else {
                apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap()
            };
            for i in 0..100 {
                cfg.x_range = Some(if i % 2 == 0 { (5.0, 6.0) } else { (1.0, 2.0) });
                if lines {
                    apply_datashade_lines_at(
                        &mut fig,
                        0,
                        &x,
                        &y,
                        None,
                        &cfg,
                        Some(start.series_index),
                    )
                    .unwrap();
                } else {
                    apply_datashade_points_at(
                        &mut fig,
                        0,
                        &x,
                        &y,
                        None,
                        &cfg,
                        Some(start.series_index),
                    )
                    .unwrap();
                }
            }
            assert_eq!(fig.axes[0].series.len(), 1);
            assert!(fig.custom_colormaps.len() <= 1);
        }

        // Rejected replace_idx leaves FigureSpec and custom_colormaps completely unmodified
        let mut fig = FigureSpec::subplots(1, 1);
        let cfg = DatashadeConfig {
            nx: 3,
            ny: 1,
            ..Default::default()
        };
        let before = fig.to_json().unwrap();
        let err = apply_datashade_points_at(
            &mut fig,
            0,
            &[1.0, 2.0, 2.0],
            &[0.5; 3],
            None,
            &cfg,
            Some(99),
        );
        assert!(err.is_err());
        assert!(fig.custom_colormaps.is_empty());
        assert_eq!(before, fig.to_json().unwrap());
    }

    #[test]
    fn round6_scalar_to_categorical_replacement_uses_cat_prefix_and_prunes_old() {
        let x = [1.0, 2.0, 2.0];
        let y = [0.5; 3];
        let pal = [[255, 0, 0, 255], [0, 0, 255, 255]];
        let cats = [0u32, 1, 1];
        let cfg = DatashadeConfig {
            nx: 3,
            ny: 1,
            ..Default::default()
        };
        for previous in ["fresh", "cat", "point", "line"] {
            let mut fig = FigureSpec::subplots(1, 1);
            let initial = match previous {
                "point" => {
                    Some(apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap())
                }
                "line" => {
                    Some(apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap())
                }
                "cat" => Some(
                    apply_datashade_categorical_at(&mut fig, 0, &x, &y, &cats, &pal, &cfg, None)
                        .unwrap(),
                ),
                _ => None,
            };
            let idx = initial.map(|m| m.series_index);
            let m = apply_datashade_categorical_at(&mut fig, 0, &x, &y, &cats, &pal, &cfg, idx)
                .unwrap();
            assert!(
                m.cmap.starts_with("__datashade_cat_"),
                "{previous} -> categorical produced unexpected key {}",
                m.cmap
            );
            assert_eq!(fig.custom_colormaps.len(), 1);
            let cmap = fig.resolve_colormap(&m.cmap).unwrap();
            let colors: Vec<_> = (0..2)
                .map(|i| cmap.sample_discrete_bin(i, 2, false).to_rgba8())
                .collect();
            assert_eq!(colors.as_slice(), pal.as_slice());
        }
    }

    #[test]
    fn round7_suffix_case_aliases_and_self_referencing_linear_replacement() {
        let x = [0.0, 0.4, 0.4, 1.0];
        let y = [0.8, 0.4, 0.4, 0.0];
        let ids = [0u32, 1, 1, 2];
        let pal = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];

        // Suffix & case aliases protect the underlying custom LUT during pruning
        for alias_fn in [
            |k: &str| format!("{k}_r"),
            |k: &str| format!("{k}_s"),
            |k: &str| format!("{k}_r_s"),
            |k: &str| k.to_ascii_uppercase(),
            |k: &str| format!("{}_R_S", k.to_ascii_uppercase()),
        ] {
            let mut fig = FigureSpec::subplots(1, 1);
            let cfg = DatashadeConfig {
                nx: 5,
                ny: 4,
                ..Default::default()
            };
            let res = apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap();
            let alias = alias_fn(&res.cmap);
            fig.axes[0].series.clear();
            prune_unused_datashade_colormaps_with_protected(&mut fig, std::slice::from_ref(&alias));
            assert!(
                fig.custom_colormaps.contains_key(&res.cmap),
                "protected alias {alias} should preserve {}",
                res.cmap
            );
            prune_unused_datashade_colormaps(&mut fig);
            assert!(!fig.custom_colormaps.contains_key(&res.cmap));
        }

        // Replacing a layer with cfg.cmap == previous.cmap and DatashadeHow::Linear preserves it
        for start_kind in ["points", "lines", "cat"] {
            let mut fig = FigureSpec::subplots(1, 1);
            let cfg0 = DatashadeConfig {
                nx: 5,
                ny: 4,
                ..Default::default()
            };
            let prev = match start_kind {
                "points" => {
                    apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg0, None).unwrap()
                }
                "lines" => {
                    apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg0, None).unwrap()
                }
                _ => apply_datashade_categorical_at(&mut fig, 0, &x, &y, &ids, &pal, &cfg0, None)
                    .unwrap(),
            };
            let cfg1 = DatashadeConfig {
                nx: 5,
                ny: 4,
                how: DatashadeHow::Linear,
                cmap: prev.cmap.clone(),
                ..Default::default()
            };
            let next = apply_datashade_points_at(
                &mut fig,
                0,
                &x,
                &y,
                None,
                &cfg1,
                Some(prev.series_index),
            )
            .unwrap();
            assert_eq!(next.cmap, prev.cmap);
            assert!(fig.resolve_colormap(&next.cmap).is_ok());
            assert!(fig.validate().is_ok());
        }
    }

    #[test]
    fn round8_shared_table_ownership_and_canonical_alias_cleanup() {
        let x = [0.0, 0.4, 0.4, 1.0];
        let y = [0.8, 0.4, 0.4, 0.0];

        // Replacing a borrower layer that shares axes 0's colormap must NOT overwrite axes 0's LUT
        let mut fig = FigureSpec::subplots(1, 2);
        let cfg_src = DatashadeConfig {
            nx: 5,
            ny: 4,
            ..Default::default()
        };
        let source = apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg_src, None).unwrap();
        let old_lut = fig.custom_colormaps[&source.cmap].clone();
        let cfg_borrow = DatashadeConfig {
            nx: 5,
            ny: 4,
            how: DatashadeHow::Linear,
            cmap: source.cmap.clone(),
            ..Default::default()
        };
        let borrower =
            apply_datashade_points_at(&mut fig, 1, &x, &y, None, &cfg_borrow, None).unwrap();
        assert_eq!(borrower.cmap, source.cmap);
        let cfg_magma = DatashadeConfig {
            nx: 5,
            ny: 4,
            cmap: "magma".to_string(),
            ..Default::default()
        };
        let changed = apply_datashade_points_at(
            &mut fig,
            1,
            &x,
            &y,
            None,
            &cfg_magma,
            Some(borrower.series_index),
        )
        .unwrap();
        assert_ne!(changed.cmap, source.cmap);
        assert_eq!(fig.custom_colormaps[&source.cmap], old_lut);

        // Repeated uppercase and reversed alias replacements stay bounded at 1 LUT without manual pruning
        let mut f = FigureSpec::subplots(1, 1);
        let mut src = apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_src, None).unwrap();
        for _ in 0..50 {
            let cfg_up = DatashadeConfig {
                nx: 5,
                ny: 4,
                how: DatashadeHow::Linear,
                cmap: src.cmap.to_ascii_uppercase(),
                ..Default::default()
            };
            apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_up, Some(0)).unwrap();
            let cfg_rev = DatashadeConfig {
                nx: 5,
                ny: 4,
                how: DatashadeHow::Linear,
                cmap: format!("{}_r", src.cmap),
                ..Default::default()
            };
            apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_rev, Some(0)).unwrap();
            let cfg_mag = DatashadeConfig {
                nx: 5,
                ny: 4,
                how: DatashadeHow::Linear,
                cmap: "magma".to_string(),
                ..Default::default()
            };
            apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_mag, Some(0)).unwrap();
            assert!(f.custom_colormaps.is_empty());
            src = apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_src, Some(0)).unwrap();
        }
        assert_eq!(f.custom_colormaps.len(), 1);
    }
}
