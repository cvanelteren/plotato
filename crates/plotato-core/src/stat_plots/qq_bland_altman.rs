use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme};
use serde::{Deserialize, Serialize};

use super::{make_annotation, norm_pdf, norm_ppf, sorted_quantile};

// ===========================================================================
// 3. Normal Q-Q Plot
// ===========================================================================

/// Configuration for a publication-grade Normal Q-Q plot ([`apply_qqplot`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QqPlotConfig {
    /// Use robust Q1–Q3 quartile reference line when `true` (default, matching R `qqline`),
    /// or ordinary least-squares (OLS) fit when `false`.
    pub quartile_line: bool,
    /// Draw pointwise normal confidence envelope around the reference line (default `true`).
    pub show_ci: bool,
    /// Confidence level in `(0, 1)` for the pointwise envelope (default `0.95`).
    pub ci_level: f64,
    /// Empirical quantile scatter marker color (default theme primary cycle color).
    pub point_color: Option<Color>,
    /// Reference line color (default crimson/accent).
    pub line_color: Option<Color>,
    /// Confidence envelope fill color (default matches `line_color` at low alpha).
    pub band_color: Option<Color>,
    /// Marker area in `pt^2` (default `20.0`).
    pub marker_size: f64,
    /// Reference line width in pt (default `1.4`).
    pub linewidth: f64,
    /// Scatter point opacity in `[0.0, 1.0]` (default `0.82`).
    pub alpha: f32,
    /// Confidence envelope fill opacity in `[0.0, 1.0]` (default `0.18`).
    pub band_alpha: f32,
}

impl Default for QqPlotConfig {
    fn default() -> Self {
        Self {
            quartile_line: true,
            show_ci: true,
            ci_level: 0.95,
            point_color: None,
            line_color: None,
            band_color: None,
            marker_size: 20.0,
            linewidth: 1.4,
            alpha: 0.82,
            band_alpha: 0.18,
        }
    }
}

/// Emit a native publication-ready Normal Q-Q plot into `ax`.
///
/// Uses Blom's normal plotting positions (`ppoints`) and the pure-Rust Acklam
/// inverse normal CDF ([`norm_ppf`]), plots empirical sorted quantiles vs
/// theoretical standard normal quantiles, adds a Q1–Q3 quartile or OLS reference
/// line, and optionally draws a pointwise confidence envelope via
/// [`SeriesSpec::FillBetween`].
pub fn apply_qqplot(
    ax: &mut AxesSpec,
    samples: &[f64],
    cfg: &QqPlotConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if !cfg.ci_level.is_finite() || cfg.ci_level <= 0.0 || cfg.ci_level >= 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "qqplot: ci_level must be in (0, 1), got {}",
            cfg.ci_level
        )));
    }

    let mut y_sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if y_sorted.len() < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "qqplot: requires at least 2 finite samples, got {}",
            y_sorted.len()
        )));
    }
    y_sorted.sort_by(f64::total_cmp);

    let n = y_sorted.len();
    let nf = n as f64;
    // R `ppoints` / Blom's normal plotting positions.
    let a = if n <= 10 { 0.375 } else { 0.5 };
    let denom = nf + 1.0 - 2.0 * a;

    let mut probs = Vec::with_capacity(n);
    let mut z_theo = Vec::with_capacity(n);
    for i in 0..n {
        let p = ((i as f64) + 1.0 - a) / denom;
        probs.push(p);
        z_theo.push(norm_ppf(p));
    }

    // Fit reference line y = slope * z + intercept.
    let compute_ols = || -> (f64, f64) {
        let z_mean = z_theo.iter().sum::<f64>() / nf;
        let y_mean = y_sorted.iter().sum::<f64>() / nf;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (&z, &y) in z_theo.iter().zip(y_sorted.iter()) {
            let dz = z - z_mean;
            sxx += dz * dz;
            sxy += dz * (y - y_mean);
        }
        let slope = if sxx > 1e-15 { sxy / sxx } else { 0.0 };
        let intercept = y_mean - slope * z_mean;
        (slope, intercept)
    };

    let (slope, intercept) = if cfg.quartile_line {
        let q25 = sorted_quantile(&y_sorted, 0.25);
        let q75 = sorted_quantile(&y_sorted, 0.75);
        let z25 = norm_ppf(0.25);
        let z75 = norm_ppf(0.75);
        let s = (q75 - q25) / (z75 - z25);
        if s.is_finite() && s > 1e-12 {
            (s, q25 - s * z25)
        } else {
            compute_ols()
        }
    } else {
        compute_ols()
    };

    let dark = is_dark_theme(theme);
    let point_color = cfg
        .point_color
        .unwrap_or_else(|| ax.next_cycle_color(theme));
    let line_color = cfg.line_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xf0, 0x6a, 0x5c)
        } else {
            Color::from_srgb_u8(0xd6, 0x45, 0x41)
        }
    });
    let band_color = cfg.band_color.unwrap_or(line_color);

    // 1. Optional pointwise confidence envelope (drawn underneath reference line & points).
    if cfg.show_ci {
        let z_crit = norm_ppf(0.5 + 0.5 * cfg.ci_level);
        let mut y_lo = Vec::with_capacity(n);
        let mut y_hi = Vec::with_capacity(n);
        for (&p, &z) in probs.iter().zip(z_theo.iter()) {
            let y_hat = slope * z + intercept;
            let pdf = norm_pdf(z).max(1e-12);
            let se = (slope.abs() / pdf) * (p * (1.0 - p) / nf).sqrt();
            y_lo.push(y_hat - z_crit * se);
            y_hi.push(y_hat + z_crit * se);
        }
        let ci_pct = (cfg.ci_level * 100.0).round() as i32;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::FillBetween {
            x: z_theo.clone(),
            y1: y_lo,
            y2: y_hi,
            color: band_color,
            alpha: cfg.band_alpha.clamp(0.0, 1.0),
            edgecolor: None,
            edgewidth: 0.0,
            label: Some(format!("{ci_pct}% CI")),
            hatch: HatchPattern::None,
            zorder,
        });
    }

    // 2. Reference line across the theoretical quantile range.
    let z0 = z_theo[0];
    let z1 = z_theo[n - 1];
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.4
    };
    let zorder_line = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Line {
        x: vec![z0, z1],
        y: vec![slope * z0 + intercept, slope * z1 + intercept],
        label: Some("Reference".to_string()),
        color: line_color,
        linewidth: lw,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: 0.92,
        step: StepMode::None,
        zorder: zorder_line,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });

    // 3. Empirical vs theoretical quantile scatter points.
    let size = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        20.0
    };
    let zorder_pts = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Scatter {
        x: z_theo,
        y: y_sorted,
        sizes: vec![size],
        color: point_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: Some(theme.axes_facecolor),
        edgewidth: 0.4,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: Some("Sample".to_string()),
        zorder: zorder_pts,
        source_len: None,
        source_indices: None,
    });

    if ax.config.xlabel.is_none() {
        ax.config.xlabel = Some("Theoretical Quantiles".to_string());
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some("Sample Quantiles".to_string());
    }

    Ok(())
}

// ===========================================================================
// 4. Bland-Altman Method Comparison Plot
// ===========================================================================

/// Configuration for a publication-grade Bland-Altman method comparison plot
/// ([`apply_bland_altman`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlandAltmanConfig {
    /// Standard-deviation multiplier for limits of agreement (default `1.96` for 95% LOA).
    pub loa_sd: f64,
    /// Draw subtle shaded band between lower and upper LOA (default `true`).
    pub show_band: bool,
    /// Draw clean right-edge numeric text annotations for Mean bias and ±LOA (default `true`).
    pub show_annotations: bool,
    /// Number of decimal places for numeric annotations (default `2`).
    pub decimals: usize,
    /// Scatter point color (default theme primary cycle color).
    pub point_color: Option<Color>,
    /// Mean bias solid horizontal line color (default steel blue / teal).
    pub mean_color: Option<Color>,
    /// Limits-of-agreement dashed line color (default crimson / ember).
    pub loa_color: Option<Color>,
    /// Shaded LOA band fill color (default matches `loa_color`).
    pub band_color: Option<Color>,
    /// Scatter marker area in `pt^2` (default `24.0`).
    pub marker_size: f64,
    /// Scatter point opacity in `[0.0, 1.0]` (default `0.80`).
    pub alpha: f32,
    /// Shaded LOA band opacity in `[0.0, 1.0]` (default `0.10`).
    pub band_alpha: f32,
    /// Font size in pt for right-edge annotations (default `7.8`).
    pub fontsize: f64,
}

impl Default for BlandAltmanConfig {
    fn default() -> Self {
        Self {
            loa_sd: 1.96,
            show_band: true,
            show_annotations: true,
            decimals: 2,
            point_color: None,
            mean_color: None,
            loa_color: None,
            band_color: None,
            marker_size: 24.0,
            alpha: 0.80,
            band_alpha: 0.10,
            fontsize: 7.8,
        }
    }
}

/// Emit a native publication-ready Bland-Altman method-comparison plot into `ax`.
///
/// Plots `(m1 + m2) / 2` on the x-axis vs `m1 - m2` on the y-axis, adds a solid
/// horizontal mean-bias line, dashed `bias ± loa_sd * sd` limits-of-agreement
/// lines, an optional shaded LOA [`PatchSpec::HSpan`], clean right-edge numeric
/// annotations (`Mean`, `+1.96 SD`, `-1.96 SD`), and clean axis labels.
pub fn apply_bland_altman(
    ax: &mut AxesSpec,
    m1: &[f64],
    m2: &[f64],
    cfg: &BlandAltmanConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if m1.len() != m2.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bland_altman: m1 length ({}) != m2 length ({})",
            m1.len(),
            m2.len()
        )));
    }
    if !cfg.loa_sd.is_finite() || cfg.loa_sd <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "bland_altman: loa_sd must be finite and > 0, got {}",
            cfg.loa_sd
        )));
    }

    let mut means = Vec::with_capacity(m1.len());
    let mut diffs = Vec::with_capacity(m1.len());
    for (&a, &b) in m1.iter().zip(m2.iter()) {
        if a.is_finite() && b.is_finite() {
            means.push(0.5 * (a + b));
            diffs.push(a - b);
        }
    }
    if means.len() < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "bland_altman: requires at least 2 finite paired observations, got {}",
            means.len()
        )));
    }

    let n = means.len() as f64;
    let bias = diffs.iter().sum::<f64>() / n;
    let var = diffs
        .iter()
        .map(|&d| {
            let delta = d - bias;
            delta * delta
        })
        .sum::<f64>()
        / (n - 1.0);
    let sd = var.max(0.0).sqrt();
    let upper_loa = bias + cfg.loa_sd * sd;
    let lower_loa = bias - cfg.loa_sd * sd;

    let dark = is_dark_theme(theme);
    let point_color = cfg
        .point_color
        .unwrap_or_else(|| ax.next_cycle_color(theme));
    let mean_color = cfg.mean_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x5e, 0xc2, 0xb0)
        } else {
            Color::from_srgb_u8(0x2b, 0x5b, 0x84)
        }
    });
    let loa_color = cfg.loa_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xf0, 0x6a, 0x5c)
        } else {
            Color::from_srgb_u8(0xc0, 0x39, 0x2b)
        }
    });
    let band_color = cfg.band_color.unwrap_or(loa_color);

    // 1. Subtle shaded LOA band.
    if cfg.show_band {
        ax.patches.push(PatchSpec::HSpan {
            ymin: lower_loa,
            ymax: upper_loa,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: band_color,
            alpha: cfg.band_alpha.clamp(0.0, 1.0),
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
    }

    // 2. Solid mean bias line + dashed ±LOA lines.
    ax.patches.push(PatchSpec::HLine {
        y: bias,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: mean_color,
        linewidth: 1.4,
        linestyle: LineStyle::Solid,
        alpha: 0.92,
        label: Some("Mean bias".to_string()),
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });
    ax.patches.push(PatchSpec::HLine {
        y: upper_loa,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: loa_color,
        linewidth: 1.1,
        linestyle: LineStyle::Dashed,
        alpha: 0.85,
        label: Some(format!("±{:.2} SD", cfg.loa_sd)),
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });
    ax.patches.push(PatchSpec::HLine {
        y: lower_loa,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: loa_color,
        linewidth: 1.1,
        linestyle: LineStyle::Dashed,
        alpha: 0.85,
        label: None,
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });

    let x_min = means.iter().copied().fold(f64::INFINITY, f64::min);
    let x_max = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let d_min = diffs.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = diffs.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let x_span = (x_max - x_min).max(1e-3);
    let y_lo = d_min.min(lower_loa);
    let y_hi = d_max.max(upper_loa);
    let y_span = (y_hi - y_lo).max(1e-3);

    // 3. Scatter of paired (mean, difference).
    let size = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        24.0
    };
    let zorder = ax.series.len() as i32;
    ax.series.push(SeriesSpec::Scatter {
        x: means,
        y: diffs,
        sizes: vec![size],
        color: point_color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: Some(theme.axes_facecolor),
        edgewidth: 0.4,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: Some("Observations".to_string()),
        zorder,
        source_len: None,
        source_indices: None,
    });

    // 4. Right-edge numeric annotations (Mean, +1.96 SD, -1.96 SD).
    if cfg.show_annotations {
        let decimals = cfg.decimals.min(6);
        let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
            cfg.fontsize
        } else {
            7.8
        };
        let label_x = x_max + 0.25 * x_span;
        let y_off = 0.03 * y_span;

        ax.annotations.push(make_annotation(
            format!("Mean: {bias:.decimals$}"),
            label_x,
            bias + y_off,
            mean_color,
            fontsize,
            TextAlign::Right,
        ));
        ax.annotations.push(make_annotation(
            format!("+{:.2} SD: {upper_loa:.decimals$}", cfg.loa_sd),
            label_x,
            upper_loa + y_off,
            loa_color,
            fontsize,
            TextAlign::Right,
        ));
        ax.annotations.push(make_annotation(
            format!("-{:.2} SD: {lower_loa:.decimals$}", cfg.loa_sd),
            label_x,
            lower_loa - 1.5 * y_off,
            loa_color,
            fontsize,
            TextAlign::Right,
        ));

        if ax.config.xlim.is_none() {
            ax.config.xlim = Some((x_min - 0.06 * x_span, x_max + 0.28 * x_span));
        }
    }
    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((y_lo - 0.16 * y_span, y_hi + 0.16 * y_span));
    }

    if ax.config.xlabel.is_none() {
        ax.config.xlabel = Some("Mean of Methods".to_string());
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some("Difference (Method 1 - Method 2)".to_string());
    }

    Ok(())
}
