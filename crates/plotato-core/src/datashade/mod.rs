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

mod aggregate;
mod attach;
pub mod binner;
mod shade;

pub use aggregate::*;
pub use attach::*;
pub use binner::{FixedPointJob, PointBinner};
pub use shade::*;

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

#[cfg(test)]
mod tests;
