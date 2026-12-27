//! Pure-Rust bivariate choropleth engine with 3x3 / 4x4 perceptual palettes,
//! quantile/equal/manual 2D binning, and automatic square or 45-degree diamond inset legends.

use crate::CoreError;
use crate::geo_plots::split_antimeridian_ring;
use crate::spec::{AnnotationSpec, AxesSpec, InsetSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_geo::{NaturalEarthResolution, load_natural_earth_countries, parse_geo_features_auto};
use plotato_style::{
    Color, FontWeight, HatchPattern, SpineVisibility, TextAlign, TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::path::Path;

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

fn resolve_legend_bounds(cfg: &BivariateChoroplethConfig) -> [f64; 4] {
    if let Some(b) = cfg.legend_bounds {
        return b;
    }
    let sz = cfg.legend_size.clamp(0.14, 0.48);
    let pad = 0.03;
    match cfg.legend_loc.trim().to_ascii_lowercase().as_str() {
        "lr" | "lower right" | "bottom right" => [1.0 - sz - pad, pad, sz, sz],
        "ul" | "upper left" | "top left" => [pad, 1.0 - sz - pad, sz, sz],
        "ur" | "upper right" | "top right" => [1.0 - sz - pad, 1.0 - sz - pad, sz, sz],
        _ => [pad, pad, sz, sz], // "ll" | "lower left"
    }
}

/// Append a crisp 2D bivariate inset legend (square or 45-degree rotated diamond)
/// with directional axis arrows and labels onto `ax`.
pub fn add_bivariate_legend_inset(
    ax: &mut AxesSpec,
    grid: &[Vec<Color>],
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
) {
    let n = grid.len();
    if n < 2 {
        return;
    }

    let bounds = resolve_legend_bounds(cfg);
    let dark = is_dark_theme(theme);
    let ink = if dark {
        Color::from_rgba8(0xf1, 0xf5, 0xf9, 255)
    } else {
        Color::from_rgba8(0x1e, 0x29, 0x3b, 255)
    };
    let divider = if dark {
        Color::from_rgba8(0x16, 0x1b, 0x22, 210)
    } else {
        Color::from_rgba8(0xff, 0xff, 0xff, 220)
    };

    let mut overlay = AxesSpec::new(ax.id * 1000 + ax.insets.len() + 201, ax.cell);
    overlay.config.axis_on = false;
    overlay.config.frame_on = false;
    overlay.config.grid_x = Some(false);
    overlay.config.grid_y = Some(false);
    overlay.config.facecolor = Some(cfg.legend_bg_color.unwrap_or(Color::TRANSPARENT));
    overlay.config.spines = Some(SpineVisibility {
        top: false,
        right: false,
        bottom: false,
        left: false,
    });
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.aspect = Some(1.0);

    let fs = cfg.legend_fontsize.unwrap_or(7.5).clamp(5.0, 14.0);

    match cfg.legend_shape {
        BivariateLegendShape::Square => {
            let g0 = 0.29;
            let g1 = 0.92;
            let span = g1 - g0;
            let cell = span / (n as f64);

            for (iy, row) in grid.iter().enumerate() {
                for (ix, &col) in row.iter().enumerate() {
                    let x0 = g0 + (ix as f64) * cell;
                    let y0 = g0 + (iy as f64) * cell;
                    overlay.patches.push(PatchSpec::Polygon {
                        points: vec![
                            [x0, y0],
                            [x0 + cell, y0],
                            [x0 + cell, y0 + cell],
                            [x0, y0 + cell],
                        ],
                        facecolor: col,
                        edgecolor: Some(divider),
                        edgewidth: 0.55,
                        alpha: 1.0,
                        hatch: HatchPattern::None,
                        zorder: None,
                        exclude_from_bounds: false,
                    });
                }
            }

            // Crisp outer frame around grid
            overlay.patches.push(PatchSpec::Polygon {
                points: vec![[g0, g0], [g1, g0], [g1, g1], [g0, g1]],
                facecolor: Color::TRANSPARENT,
                edgecolor: Some(ink),
                edgewidth: 0.65,
                alpha: 0.85,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });

            // X arrow along bottom edge, Y arrow along left edge
            overlay.patches.push(PatchSpec::Arrow {
                x: g1 + 0.02,
                y: g0 - 0.06,
                xytext: [g0, g0 - 0.06],
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });
            overlay.patches.push(PatchSpec::Arrow {
                x: g0 - 0.06,
                y: g1 + 0.02,
                xytext: [g0 - 0.06, g0],
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });

            let mid = 0.5 * (g0 + g1);
            if !cfg.x_label.trim().is_empty() {
                overlay
                    .annotations
                    .push(make_legend_label(&cfg.x_label, mid, 0.08, ink, fs, 0.0));
            }
            if !cfg.y_label.trim().is_empty() {
                overlay.annotations.push(make_legend_label(
                    &cfg.y_label,
                    0.08,
                    mid,
                    ink,
                    fs,
                    -90.0,
                ));
            }
        }
        BivariateLegendShape::Diamond => {
            // Rotated 45-degree diamond:
            // Bottom vertex = Low-Low (0,0)
            // Right vertex  = High-X Low-Y (n-1, 0)
            // Left vertex   = Low-X High-Y (0, n-1)
            // Top vertex    = High-High (n-1, n-1)
            let cx = 0.50;
            let cy = 0.56;
            let side = 0.42;
            let cell = side / (n as f64);
            let ux = [FRAC_1_SQRT_2 * cell, FRAC_1_SQRT_2 * cell];
            let uy = [-FRAC_1_SQRT_2 * cell, FRAC_1_SQRT_2 * cell];
            let half_diag = side * FRAC_1_SQRT_2;
            let origin = [cx, cy - half_diag];

            for (iy, row) in grid.iter().enumerate() {
                for (ix, &col) in row.iter().enumerate() {
                    let fx = ix as f64;
                    let fy = iy as f64;
                    let pt = |a: f64, b: f64| {
                        [
                            origin[0] + a * ux[0] + b * uy[0],
                            origin[1] + a * ux[1] + b * uy[1],
                        ]
                    };
                    overlay.patches.push(PatchSpec::Polygon {
                        points: vec![
                            pt(fx, fy),
                            pt(fx + 1.0, fy),
                            pt(fx + 1.0, fy + 1.0),
                            pt(fx, fy + 1.0),
                        ],
                        facecolor: col,
                        edgecolor: Some(divider),
                        edgewidth: 0.55,
                        alpha: 1.0,
                        hatch: HatchPattern::None,
                        zorder: None,
                        exclude_from_bounds: false,
                    });
                }
            }

            let nf = n as f64;
            let v_bot = origin;
            let v_right = [origin[0] + nf * ux[0], origin[1] + nf * ux[1]];
            let v_top = [
                origin[0] + nf * ux[0] + nf * uy[0],
                origin[1] + nf * ux[1] + nf * uy[1],
            ];
            let v_left = [origin[0] + nf * uy[0], origin[1] + nf * uy[1]];

            overlay.patches.push(PatchSpec::Polygon {
                points: vec![v_bot, v_right, v_top, v_left],
                facecolor: Color::TRANSPARENT,
                edgecolor: Some(ink),
                edgewidth: 0.65,
                alpha: 0.85,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });

            // Directional X arrow parallel to lower-right edge (outward normal (+1, -1)/sqrt(2))
            let off_a = 0.055;
            let nx_r = [FRAC_1_SQRT_2 * off_a, -FRAC_1_SQRT_2 * off_a];
            let x_start = [v_bot[0] + nx_r[0], v_bot[1] + nx_r[1]];
            let x_end = [v_right[0] + nx_r[0], v_right[1] + nx_r[1]];
            overlay.patches.push(PatchSpec::Arrow {
                x: x_end[0],
                y: x_end[1],
                xytext: x_start,
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });

            // Directional Y arrow parallel to lower-left edge (outward normal (-1, -1)/sqrt(2))
            let nx_l = [-FRAC_1_SQRT_2 * off_a, -FRAC_1_SQRT_2 * off_a];
            let y_start = [v_bot[0] + nx_l[0], v_bot[1] + nx_l[1]];
            let y_end = [v_left[0] + nx_l[0], v_left[1] + nx_l[1]];
            overlay.patches.push(PatchSpec::Arrow {
                x: y_end[0],
                y: y_end[1],
                xytext: y_start,
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });

            // Labels centered outside the arrows, tilted parallel to diamond edges
            let off_l = 0.175;
            if !cfg.x_label.trim().is_empty() {
                let mx = 0.5 * (v_bot[0] + v_right[0]) + FRAC_1_SQRT_2 * off_l;
                let my = 0.5 * (v_bot[1] + v_right[1]) - FRAC_1_SQRT_2 * off_l;
                overlay
                    .annotations
                    .push(make_legend_label(&cfg.x_label, mx, my, ink, fs, -45.0));
            }
            if !cfg.y_label.trim().is_empty() {
                let mx = 0.5 * (v_bot[0] + v_left[0]) - FRAC_1_SQRT_2 * off_l;
                let my = 0.5 * (v_bot[1] + v_left[1]) - FRAC_1_SQRT_2 * off_l;
                overlay
                    .annotations
                    .push(make_legend_label(&cfg.y_label, mx, my, ink, fs, 45.0));
            }
        }
    }

    ax.insets.push(InsetSpec {
        bounds_frac: bounds,
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::TRANSPARENT,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(overlay),
    });
}

fn make_legend_label(
    text: &str,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    rotation_deg: f64,
) -> AnnotationSpec {
    AnnotationSpec {
        text: text.to_string(),
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: Some(false),
    }
}

/// Apply a bivariate choropleth over arbitrary polygon rings and paired `(x_values, y_values)`.
pub fn apply_bivariate_choropleth(
    ax: &mut AxesSpec,
    rings_per_feature: &[Vec<Vec<(f64, f64)>>],
    x_values: &[f64],
    y_values: &[f64],
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
) -> Result<BivariateChoroplethResult, CoreError> {
    if rings_per_feature.len() != x_values.len() || x_values.len() != y_values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bivariate features ({}), x_values ({}), and y_values ({}) must have equal length",
            rings_per_feature.len(),
            x_values.len(),
            y_values.len()
        )));
    }

    let grid = cfg.palette.resolve_grid(cfg.n_bins)?;
    let (x_edges, y_edges, bins) =
        compute_bivariate_bins(x_values, y_values, cfg.n_bins, &cfg.binning)?;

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

    for (rings, bin_opt) in rings_per_feature.iter().zip(bins.iter()) {
        let (facecolor, alpha) = match *bin_opt {
            Some((bx, by)) => (grid[by][bx], fill_alpha),
            None => (missing_col, missing_alpha),
        };
        for ring in rings {
            for piece in split_antimeridian_ring(ring) {
                if piece.len() < 3 {
                    continue;
                }
                let points: Vec<[f64; 2]> = piece.into_iter().map(|(lo, la)| [lo, la]).collect();
                ax.add_patch(PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    hatch: HatchPattern::None,
                    zorder: Some(cfg.zorder),
                    exclude_from_bounds: false,
                });
            }
        }
    }

    if cfg.show_legend {
        add_bivariate_legend_inset(ax, &grid, cfg, theme);
    }

    let palette_hex = grid
        .iter()
        .map(|row| row.iter().map(|c| c.to_hex()).collect())
        .collect();

    Ok(BivariateChoroplethResult {
        n_bins: cfg.n_bins,
        x_edges,
        y_edges,
        bins,
        palette_hex,
    })
}

/// Apply a country-level bivariate choropleth using Natural Earth countries
/// (with optional `50m`/`10m` cache and automatic offline fallback to bundled `110m`).
pub fn apply_country_bivariate_choropleth(
    ax: &mut AxesSpec,
    country_xy: &[(&str, f64, f64)],
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
    resolution: NaturalEarthResolution,
    cache_dir: Option<&Path>,
) -> Result<BivariateChoroplethResult, CoreError> {
    let loaded =
        load_natural_earth_countries(resolution, cache_dir).map_err(CoreError::InvalidSpec)?;
    let countries = loaded.countries;

    let mut by_key: HashMap<String, (f64, f64)> = HashMap::with_capacity(country_xy.len());
    for &(query, xv, yv) in country_xy {
        if let Some(rec) = plotato_geo::find_country(query) {
            by_key.insert(rec.iso_a3.to_ascii_uppercase(), (xv, yv));
        } else {
            by_key.insert(query.trim().to_ascii_uppercase(), (xv, yv));
        }
    }

    let mut rings_per_feature = Vec::with_capacity(countries.len());
    let mut xs = Vec::with_capacity(countries.len());
    let mut ys = Vec::with_capacity(countries.len());
    for rec in &countries {
        rings_per_feature.push(rec.rings.clone());
        let found = by_key
            .get(&rec.iso_a3.to_ascii_uppercase())
            .or_else(|| by_key.get(&rec.iso_a2.to_ascii_uppercase()))
            .or_else(|| by_key.get(&rec.name.to_ascii_uppercase()));
        let (xv, yv) = found.copied().unwrap_or((f64::NAN, f64::NAN));
        xs.push(xv);
        ys.push(yv);
    }

    apply_bivariate_choropleth(ax, &rings_per_feature, &xs, &ys, cfg, theme)
}

fn prop_f64(props: &serde_json::Map<String, Value>, key: &str) -> f64 {
    match props.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Apply a bivariate choropleth from a GeoJSON or TopoJSON string keyed by `x_property` and `y_property`.
pub fn apply_geojson_bivariate_choropleth(
    ax: &mut AxesSpec,
    geo_json: &str,
    x_property: &str,
    y_property: &str,
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
) -> Result<BivariateChoroplethResult, CoreError> {
    let features = parse_geo_features_auto(geo_json, None).map_err(CoreError::InvalidSpec)?;
    let mut rings = Vec::with_capacity(features.len());
    let mut xs = Vec::with_capacity(features.len());
    let mut ys = Vec::with_capacity(features.len());
    for feat in features {
        xs.push(prop_f64(&feat.properties, x_property));
        ys.push(prop_f64(&feat.properties, y_property));
        rings.push(feat.rings);
    }
    apply_bivariate_choropleth(ax, &rings, &xs, &ys, cfg, theme)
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
    fn bivariate_3x3_and_4x4_binning_and_legends() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, f64::NAN];
        let ys = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 5.0];

        let (xe, ye, bins) =
            compute_bivariate_bins(&xs, &ys, 3, &BivariateBinning::Quantile).unwrap();
        assert_eq!(xe.len(), 4);
        assert_eq!(ye.len(), 4);
        assert_eq!(bins[0], Some((0, 2)));
        assert_eq!(bins[4], Some((1, 1)));
        assert_eq!(bins[8], Some((2, 0)));
        assert_eq!(bins[9], None);

        // Equal binning on 4x4
        let (xe4, ye4, bins4) =
            compute_bivariate_bins(&xs[..9], &ys[..9], 4, &BivariateBinning::Equal).unwrap();
        assert_eq!(xe4.len(), 5);
        assert_eq!(ye4.len(), 5);
        assert_eq!(bins4[0], Some((0, 3)));
        assert_eq!(bins4[8], Some((3, 0)));

        // Manual binning
        let manual = BivariateBinning::Manual {
            x_breaks: vec![3.0, 6.0],
            y_breaks: vec![3.0, 6.0],
        };
        let (_, _, mbins) = compute_bivariate_bins(&xs[..9], &ys[..9], 3, &manual).unwrap();
        assert_eq!(mbins[0], Some((0, 2)));
        assert_eq!(mbins[4], Some((1, 1)));
        assert_eq!(mbins[8], Some((2, 0)));
    }

    #[test]
    fn bivariate_choropleth_emits_polygons_and_diamond_square_legends() {
        let mut ax = test_axes();
        let theme = Theme::default();
        let cfg = BivariateChoroplethConfig {
            n_bins: 4,
            palette: BivariatePalette::JoshuaTealPurple,
            legend_shape: BivariateLegendShape::Diamond,
            x_label: "Income".to_string(),
            y_label: "Education".to_string(),
            ..BivariateChoroplethConfig::default()
        };
        let res = apply_country_bivariate_choropleth(
            &mut ax,
            &[
                ("USA", 80.0, 90.0),
                ("FRA", 70.0, 75.0),
                ("BRA", 40.0, 50.0),
                ("JPN", 85.0, 88.0),
                ("IND", 25.0, 35.0),
            ],
            &cfg,
            &theme,
            NaturalEarthResolution::Res110m,
            None,
        )
        .unwrap();
        assert_eq!(res.n_bins, 4);
        assert_eq!(res.palette_hex.len(), 4);
        assert_eq!(res.palette_hex[0].len(), 4);
        assert_eq!(ax.insets.len(), 1);
        // 4x4 cells + 1 outer border + 2 arrows = 19 patches
        assert_eq!(ax.insets[0].axes.patches.len(), 19);
        assert_eq!(ax.insets[0].axes.annotations.len(), 2);
    }
}
