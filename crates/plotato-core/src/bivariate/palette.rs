use crate::CoreError;
use plotato_style::Color;
use serde::{Deserialize, Serialize};

/// Built-in or custom perceptual 2D color palette for bivariate choropleths.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum BivariatePalette {
    /// Classic Joshua Stevens blue-pink bivariate palette (light gray -> pink X, cyan/blue Y, deep violet X+Y).
    #[default]
    StevensBluePink,
    /// Perceptual teal-purple bivariate palette (light gray -> teal X, violet Y, deep indigo X+Y).
    JoshuaTealPurple,
    /// Earthy brown-teal bivariate palette (warm cream -> ochre-brown X, sea-teal Y, deep slate-teal X+Y).
    BrownTeal,
    /// Custom palette specified either as 4 corner colors `[c00, c10, c01, c11]` or an explicit `n x n` matrix `[y][x]`.
    Custom(Vec<Vec<Color>>),
}

impl BivariatePalette {
    /// Parse a built-in palette name (case-insensitive).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "stevens_blue_pink" | "stevens" | "blue_pink" | "pink_blue" | "classic" => {
                Ok(Self::StevensBluePink)
            }
            "joshua_teal_purple" | "teal_purple" | "purple_teal" | "joshua" => {
                Ok(Self::JoshuaTealPurple)
            }
            "brown_teal" | "teal_brown" | "earth_teal" => Ok(Self::BrownTeal),
            other => Err(CoreError::InvalidSpec(format!(
                "unknown bivariate palette {other:?}; expected 'stevens_blue_pink', 'joshua_teal_purple', 'brown_teal', or custom colors"
            ))),
        }
    }

    /// Construct a custom palette from 4 corner colors `[low_low, high_x_low_y, low_x_high_y, high_high]`.
    pub fn from_corners(c00: Color, c10: Color, c01: Color, c11: Color) -> Self {
        Self::Custom(vec![vec![c00, c10], vec![c01, c11]])
    }

    /// Resolve this palette onto an `n x n` color grid indexed as `grid[y_bin][x_bin]`.
    pub fn resolve_grid(&self, n: usize) -> Result<Vec<Vec<Color>>, CoreError> {
        if !(2..=5).contains(&n) {
            return Err(CoreError::InvalidSpec(format!(
                "bivariate n_bins must be in 2..=5 (typically 3 or 4), got {n}"
            )));
        }
        let base_3x3: [[&str; 3]; 3] = match self {
            Self::StevensBluePink => [
                ["#e8e8e8", "#dfb0d6", "#be64ac"],
                ["#ace4e4", "#a5add3", "#8c62aa"],
                ["#5ac8c8", "#5698b9", "#3b4994"],
            ],
            Self::JoshuaTealPurple => [
                ["#e8e8e8", "#99d5c9", "#2a9d8f"],
                ["#cbb6dc", "#8f8db2", "#3a6d7c"],
                ["#9b5de5", "#6b4c9a", "#2b235a"],
            ],
            Self::BrownTeal => [
                ["#e8e8e8", "#cbb8a0", "#997248"],
                ["#a7d3d4", "#80968c", "#5e5d47"],
                ["#48a9a6", "#397471", "#234242"],
            ],
            Self::Custom(rows) => {
                if rows.is_empty() || rows.iter().any(|r| r.is_empty()) {
                    return Err(CoreError::InvalidSpec(
                        "custom bivariate palette must be non-empty".to_string(),
                    ));
                }
                let src_h = rows.len();
                let src_w = rows[0].len();
                if rows.iter().any(|r| r.len() != src_w) {
                    return Err(CoreError::InvalidSpec(
                        "custom bivariate palette rows must all have equal length".to_string(),
                    ));
                }
                if src_h == n && src_w == n {
                    return Ok(rows.clone());
                }
                return Ok(resample_color_grid(rows, n));
            }
        };

        let mut base = Vec::with_capacity(3);
        for row in base_3x3 {
            let mut r = Vec::with_capacity(3);
            for hex in row {
                r.push(Color::from_hex(hex)?);
            }
            base.push(r);
        }
        if n == 3 {
            Ok(base)
        } else {
            Ok(resample_color_grid(&base, n))
        }
    }
}

fn resample_color_grid(src: &[Vec<Color>], n: usize) -> Vec<Vec<Color>> {
    let sh = src.len();
    let sw = src[0].len();
    let mut out = Vec::with_capacity(n);
    for iy in 0..n {
        let fy = if n > 1 {
            (iy as f64) / ((n - 1) as f64) * ((sh - 1) as f64)
        } else {
            0.0
        };
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = (fy - (y0 as f64)).clamp(0.0, 1.0) as f32;
        let mut row = Vec::with_capacity(n);
        for ix in 0..n {
            let fx = if n > 1 {
                (ix as f64) / ((n - 1) as f64) * ((sw - 1) as f64)
            } else {
                0.0
            };
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = (fx - (x0 as f64)).clamp(0.0, 1.0) as f32;
            let top = src[y0][x0].lerp(src[y0][x1], tx);
            let bot = src[y1][x0].lerp(src[y1][x1], tx);
            row.push(top.lerp(bot, ty));
        }
        out.push(row);
    }
    out
}

/// 2D binning scheme for bivariate choropleths.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum BivariateBinning {
    /// Independent empirical quantile cuts along X and Y (default).
    #[default]
    Quantile,
    /// Independent equal-interval cuts across `[min, max]` along X and Y.
    Equal,
    /// Explicit bin thresholds along X and Y (`n - 1` interior cuts or `n + 1` full edges).
    Manual {
        x_breaks: Vec<f64>,
        y_breaks: Vec<f64>,
    },
}

/// Shape of the automatic 2D inset legend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BivariateLegendShape {
    Square,
    #[default]
    Diamond,
}

impl BivariateLegendShape {
    /// Parse `"square"` or `"diamond"`.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "square" | "grid" | "rect" => Ok(Self::Square),
            "diamond" | "rotated" | "rhombus" => Ok(Self::Diamond),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid bivariate legend_shape {other:?}; expected 'square' or 'diamond'"
            ))),
        }
    }
}

/// Configuration for [`apply_bivariate_choropleth`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BivariateChoroplethConfig {
    /// Grid dimension (`3` for 3x3, `4` for 4x4; valid range `2..=5`).
    pub n_bins: usize,
    /// Bivariate perceptual color palette.
    pub palette: BivariatePalette,
    /// Binning strategy (`Quantile`, `Equal`, or `Manual`).
    pub binning: BivariateBinning,
    /// Optional polygon outline stroke color.
    pub edgecolor: Option<Color>,
    /// Polygon outline stroke width in pt (default `0.45`).
    pub edgewidth: f64,
    /// Fill opacity `[0.0, 1.0]` for valid features (default `0.95`).
    pub alpha: f32,
    /// Fill color for features with missing / `NaN` values in X or Y.
    pub missing_color: Option<Color>,
    /// Fill opacity for missing features (default `1.0`).
    pub missing_alpha: f32,
    /// Whether to attach an automatic 2D inset legend (default `true`).
    pub show_legend: bool,
    /// Legend geometry (`Diamond` or `Square`, default `Diamond`).
    pub legend_shape: BivariateLegendShape,
    /// Optional explicit inset legend bounds `[x, y, w, h]` in axes-fraction coordinates.
    pub legend_bounds: Option<[f64; 4]>,
    /// Named anchor for automatic legend placement (`"lower left"`, `"lower right"`, `"upper left"`, `"upper right"`).
    pub legend_loc: String,
    /// Legend inset width/height fraction when `legend_bounds` is `None` (default `0.26`).
    pub legend_size: f64,
    /// Legend X-axis label (default `"X"`).
    pub x_label: String,
    /// Legend Y-axis label (default `"Y"`).
    pub y_label: String,
    /// Optional font size in pt for legend axis labels (default `Some(7.5)`).
    pub legend_fontsize: Option<f64>,
    /// Optional legend backdrop color (`None` = transparent).
    pub legend_bg_color: Option<Color>,
    /// Layering hint (default `2`).
    pub zorder: i32,
}

impl Default for BivariateChoroplethConfig {
    fn default() -> Self {
        Self {
            n_bins: 3,
            palette: BivariatePalette::StevensBluePink,
            binning: BivariateBinning::Quantile,
            edgecolor: None,
            edgewidth: 0.45,
            alpha: 0.95,
            missing_color: None,
            missing_alpha: 1.0,
            show_legend: true,
            legend_shape: BivariateLegendShape::Diamond,
            legend_bounds: None,
            legend_loc: "lower left".to_string(),
            legend_size: 0.26,
            x_label: "X".to_string(),
            y_label: "Y".to_string(),
            legend_fontsize: Some(7.5),
            legend_bg_color: None,
            zorder: 2,
        }
    }
}

/// Output metadata from a bivariate choropleth computation.
#[derive(Debug, Clone, PartialEq)]
pub struct BivariateChoroplethResult {
    pub n_bins: usize,
    pub x_edges: Vec<f64>,
    pub y_edges: Vec<f64>,
    pub bins: Vec<Option<(usize, usize)>>,
    pub palette_hex: Vec<Vec<String>>,
}

fn compute_1d_edges(
    values: &[f64],
    n_bins: usize,
    mode: &BivariateBinning,
    manual: Option<&[f64]>,
) -> Result<Vec<f64>, CoreError> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    finite.sort_by(|a, b| a.total_cmp(b));
    let (vmin, vmax) = if finite.is_empty() {
        (0.0, 1.0)
    } else {
        (finite[0], finite[finite.len() - 1])
    };

    if let Some(breaks) = manual {
        if breaks.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidSpec(
                "manual bivariate breaks must be finite".to_string(),
            ));
        }
        let mut sorted = breaks.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        if sorted.len() == n_bins + 1 {
            return Ok(sorted);
        }
        if sorted.len() == n_bins - 1 {
            let mut edges = Vec::with_capacity(n_bins + 1);
            edges.push(vmin.min(sorted[0]));
            edges.extend(sorted);
            let last = edges.last().copied().unwrap_or(vmax);
            edges.push(vmax.max(last));
            return Ok(edges);
        }
        return Err(CoreError::InvalidSpec(format!(
            "manual breaks length ({}) must be n_bins-1 ({}) or n_bins+1 ({})",
            sorted.len(),
            n_bins - 1,
            n_bins + 1
        )));
    }

    let mut edges = Vec::with_capacity(n_bins + 1);
    match mode {
        BivariateBinning::Equal => {
            let span = if vmax > vmin { vmax - vmin } else { 1.0 };
            for k in 0..=n_bins {
                edges.push(vmin + span * (k as f64) / (n_bins as f64));
            }
        }
        BivariateBinning::Quantile | BivariateBinning::Manual { .. } => {
            if finite.is_empty() {
                for k in 0..=n_bins {
                    edges.push((k as f64) / (n_bins as f64));
                }
            } else {
                edges.push(finite[0]);
                let last_idx = finite.len() - 1;
                for k in 1..n_bins {
                    let pos = (k as f64) / (n_bins as f64) * (last_idx as f64);
                    let lo = pos.floor() as usize;
                    let hi = (lo + 1).min(last_idx);
                    let frac = pos - (lo as f64);
                    edges.push(finite[lo] * (1.0 - frac) + finite[hi] * frac);
                }
                edges.push(finite[last_idx]);
            }
        }
    }
    Ok(edges)
}

#[inline]
fn assign_bin(val: f64, edges: &[f64], n_bins: usize) -> usize {
    // Interior cutpoints are edges[1..n_bins]
    let mut b = 0usize;
    for cut in &edges[1..n_bins] {
        if val > *cut {
            b += 1;
        } else {
            break;
        }
    }
    b.min(n_bins - 1)
}

/// Computed 2D bivariate bin edges and per-feature `(x_bin, y_bin)` assignments.
pub type BivariateBinResult = (Vec<f64>, Vec<f64>, Vec<Option<(usize, usize)>>);

/// Compute 2D bin edges and per-feature `(x_bin, y_bin)` indices for bivariate choropleths.
pub fn compute_bivariate_bins(
    x_values: &[f64],
    y_values: &[f64],
    n_bins: usize,
    binning: &BivariateBinning,
) -> Result<BivariateBinResult, CoreError> {
    if x_values.len() != y_values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bivariate x_values ({}) and y_values ({}) must have equal length",
            x_values.len(),
            y_values.len()
        )));
    }
    if !(2..=5).contains(&n_bins) {
        return Err(CoreError::InvalidSpec(format!(
            "bivariate n_bins must be in 2..=5, got {n_bins}"
        )));
    }

    let (x_man, y_man) = match binning {
        BivariateBinning::Manual { x_breaks, y_breaks } => {
            (Some(x_breaks.as_slice()), Some(y_breaks.as_slice()))
        }
        _ => (None, None),
    };
    let x_edges = compute_1d_edges(x_values, n_bins, binning, x_man)?;
    let y_edges = compute_1d_edges(y_values, n_bins, binning, y_man)?;

    let bins = x_values
        .iter()
        .zip(y_values.iter())
        .map(|(&x, &y)| {
            if x.is_finite() && y.is_finite() {
                Some((
                    assign_bin(x, &x_edges, n_bins),
                    assign_bin(y, &y_edges, n_bins),
                ))
            } else {
                None
            }
        })
        .collect();

    Ok((x_edges, y_edges, bins))
}
