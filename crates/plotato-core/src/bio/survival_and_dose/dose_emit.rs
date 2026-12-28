use super::super::clinical_and_struct::{
    bio_clean_nonneg, bio_clean_pos, bio_push_line, bio_push_scatter, bio_validate_pos,
};
use super::hill_fit::{HillFit, aggregate_dose_levels, fit_4pl_hill};
use super::kaplan_meier::make_badge_annotation;
use crate::CoreError;
use crate::scale::ScaleKind;
use crate::spec::{AxesSpec, SeriesSpec, StepMode};
use plotato_style::{Color, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};

/// Input dose-response dataset for [`apply_dose_response`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseCurveInput {
    pub label: String,
    pub doses: Vec<f64>,
    pub responses: Vec<f64>,
    pub color: Option<Color>,
    pub marker: Option<MarkerShape>,
}

impl DoseCurveInput {
    /// Construct a dose-response curve with automatic theme color and marker assignment.
    pub fn new(label: impl Into<String>, doses: Vec<f64>, responses: Vec<f64>) -> Self {
        Self {
            label: label.into(),
            doses,
            responses,
            color: None,
            marker: None,
        }
    }

    /// Override the stroke and marker color for this compound / condition.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Override the marker shape for replicate and mean points.
    pub fn with_marker(mut self, marker: MarkerShape) -> Self {
        self.marker = Some(marker);
        self
    }
}

/// Visual and fitting configuration for [`apply_dose_response`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseResponseConfig {
    /// Number of evenly spaced points (in $\log_{10}$-dose space) along each fitted 4PL curve (default `200`).
    pub curve_points: usize,
    /// Show individual replicate measurements as translucent scatter markers (default `true`).
    pub show_replicates: bool,
    /// Show dose-aggregated mean and error bars (default `true`).
    pub show_errorbars: bool,
    /// Use SEM (`SD / sqrt(n)`) instead of sample SD for dose error bars (default `false` -> SD).
    pub use_sem: bool,
    /// Draw dashed $\text{IC}_{50}$ drop lines to the axes (default `true`).
    pub show_ic50_lines: bool,
    /// Show an axes-fraction annotation badge summarizing $\text{IC}_{50}$, Hill slope, and $R^2$ (default `true`).
    pub show_ic50_badge: bool,
    /// Optional concentration unit shown in the default x-axis label and $\text{IC}_{50}$ badge (e.g. `Some("nM")`).
    pub dose_unit: Option<String>,
    /// Fitted curve linewidth in pt (default `2.0`).
    pub linewidth: f64,
    /// Marker area in `pt^2` for individual replicate scatter points (default `18.0`).
    pub replicate_size: f64,
    /// Marker diameter in pt for dose-mean error bar markers (default `5.0`).
    pub mean_marker_size: f64,
    /// Error-bar cap width in pt (default `3.0`).
    pub capsize: f64,
    /// Font size in pt for the $\text{IC}_{50}$ summary badge (default `8.0`).
    pub fontsize: f64,
    /// Optional base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for DoseResponseConfig {
    fn default() -> Self {
        Self {
            curve_points: 200,
            show_replicates: true,
            show_errorbars: true,
            use_sem: false,
            show_ic50_lines: true,
            show_ic50_badge: true,
            dose_unit: None,
            linewidth: 2.0,
            replicate_size: 18.0,
            mean_marker_size: 5.0,
            capsize: 3.0,
            fontsize: 8.0,
            zorder: None,
        }
    }
}

fn format_dose_value(val: f64, unit: Option<&str>) -> String {
    let num = if val.abs() < 1e-2 || val.abs() >= 1e4 {
        format!("{val:.2e}")
    } else if val.abs() < 1.0 {
        format!("{val:.3}")
    } else if val.abs() < 100.0 {
        format!("{val:.2}")
    } else {
        format!("{val:.1}")
    };
    match unit.map(str::trim).filter(|u| !u.is_empty()) {
        Some(u) => format!("{num} {u}"),
        None => num,
    }
}

/// Emit a publication-grade 4PL / Hill dose-response plot into `ax` on a $\log_{10}$
/// concentration axis, with replicate scatter, mean $\pm$ SD/SEM error bars, smooth
/// fitted 4PL curves, dashed $\text{IC}_{50}$ drop lines, and an $\text{IC}_{50}$ summary badge.
pub fn apply_dose_response(
    ax: &mut AxesSpec,
    curves: &[DoseCurveInput],
    cfg: &DoseResponseConfig,
    theme: &Theme,
) -> Result<Vec<HillFit>, CoreError> {
    if curves.is_empty() {
        return Err(CoreError::InvalidSpec(
            "apply_dose_response: at least one dose-response curve is required".to_string(),
        ));
    }
    if cfg.curve_points < 8 {
        return Err(CoreError::InvalidSpec(format!(
            "apply_dose_response: curve_points must be >= 8, got {}",
            cfg.curve_points
        )));
    }
    bio_validate_pos("apply_dose_response", "linewidth", cfg.linewidth)?;

    const DEFAULT_MARKERS: [MarkerShape; 6] = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::TriangleUp,
        MarkerShape::Diamond,
        MarkerShape::TriangleDown,
        MarkerShape::Hexagon,
    ];

    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();
    let z_base = cfg.zorder.unwrap_or(4);
    let rep_size = bio_clean_pos(cfg.replicate_size, 18.0);
    let mean_ms = bio_clean_nonneg(cfg.mean_marker_size, 5.0);
    let capsize = bio_clean_nonneg(cfg.capsize, 3.0);
    let fontsize = bio_clean_pos(cfg.fontsize, 8.0);

    // First pass: fit all curves, evaluate in-range curve trajectories, and establish
    // shared domain bounds strictly from observed data and in-range evaluated curves
    // (never from unbounded extrapolated asymptotes).
    let pad_u = 0.30;
    let n_pts = cfg.curve_points;
    let mut fits = Vec::with_capacity(curves.len());
    let mut valid_datasets: Vec<Vec<(f64, f64)>> = Vec::with_capacity(curves.len());
    let mut evaluated_curves: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(curves.len());
    let mut global_u_min = f64::INFINITY;
    let mut global_u_max = f64::NEG_INFINITY;
    let mut global_y_min = f64::INFINITY;
    let mut global_y_max = f64::NEG_INFINITY;

    for curve in curves {
        let fit = fit_4pl_hill(&curve.doses, &curve.responses)?;
        let mut pts = Vec::with_capacity(curve.doses.len());
        let mut c_u_lo = f64::INFINITY;
        let mut c_u_hi = f64::NEG_INFINITY;
        for (&d, &y) in curve.doses.iter().zip(curve.responses.iter()) {
            if d.is_finite() && d > 0.0 && y.is_finite() {
                let u = d.log10();
                c_u_lo = c_u_lo.min(u);
                c_u_hi = c_u_hi.max(u);
                global_u_min = global_u_min.min(u);
                global_u_max = global_u_max.max(u);
                global_y_min = global_y_min.min(y);
                global_y_max = global_y_max.max(y);
                pts.push((u, y));
            }
        }
        let c_u_min = c_u_lo - pad_u;
        let c_u_max = c_u_hi + pad_u;
        let mut cx = Vec::with_capacity(n_pts);
        let mut cy = Vec::with_capacity(n_pts);
        for k in 0..n_pts {
            let frac = (k as f64) / ((n_pts - 1) as f64);
            let u = c_u_min + frac * (c_u_max - c_u_min);
            let dose = 10.0_f64.powf(u);
            let pred = fit.predict(dose);
            cx.push(dose);
            cy.push(pred);
            if pred.is_finite() {
                global_y_min = global_y_min.min(pred);
                global_y_max = global_y_max.max(pred);
            }
        }
        fits.push(fit);
        valid_datasets.push(pts);
        evaluated_curves.push((cx, cy));
    }

    let x_left = 10.0_f64.powf(global_u_min - pad_u);
    let x_right = 10.0_f64.powf(global_u_max + pad_u);
    let y_span = (global_y_max - global_y_min).max(1e-6);
    let y_floor = global_y_min - 0.06 * y_span;
    let y_ceil = global_y_max + 0.08 * y_span;

    let mut badge_lines = Vec::with_capacity(curves.len());

    for (i, (((curve, fit), pts), (cx, cy))) in curves
        .iter()
        .zip(fits.iter())
        .zip(valid_datasets.iter())
        .zip(evaluated_curves)
        .enumerate()
    {
        let color = curve.color.unwrap_or_else(|| cycle.color_at(i));
        let marker = curve
            .marker
            .unwrap_or(DEFAULT_MARKERS[i % DEFAULT_MARKERS.len()]);

        // 1. Replicate scatter points.
        if cfg.show_replicates && !pts.is_empty() {
            let rx: Vec<f64> = pts.iter().map(|&(u, _)| 10.0_f64.powf(u)).collect();
            let ry: Vec<f64> = pts.iter().map(|&(_, y)| y).collect();
            bio_push_scatter(
                ax,
                rx,
                ry,
                rep_size,
                color,
                marker,
                None,
                0.0,
                0.42,
                None,
                z_base + 1,
            );
        }

        // 2. Dose-aggregated mean +/- SD (or SEM) error bars.
        let levels = aggregate_dose_levels(pts);
        if cfg.show_errorbars && !levels.is_empty() {
            let mx: Vec<f64> = levels
                .iter()
                .map(|&(u, _, _, _)| 10.0_f64.powf(u))
                .collect();
            let my: Vec<f64> = levels.iter().map(|&(_, y, _, _)| y).collect();
            let yerr: Vec<f64> = levels
                .iter()
                .map(|&(_, _, sd, n)| {
                    if cfg.use_sem && n > 1 {
                        sd / (n as f64).sqrt()
                    } else {
                        sd
                    }
                })
                .collect();
            ax.series.push(SeriesSpec::ErrorBar {
                x: mx,
                y: my,
                xerr: None,
                yerr: Some(yerr),
                xerr_low: None,
                yerr_low: None,
                color,
                ecolor: None,
                linewidth: 1.2,
                elinewidth: None,
                capsize,
                capthick: None,
                marker,
                markersize: mean_ms,
                alpha: 0.95,
                label: None,
                zorder: z_base + 3,
            });
        }

        // 3. Smooth fitted 4PL curve in log10-dose space.
        let lbl = (!curve.label.trim().is_empty()).then(|| curve.label.clone());
        bio_push_line(
            ax,
            cx,
            cy,
            color,
            cfg.linewidth,
            LineStyle::Solid,
            1.0,
            lbl,
            StepMode::None,
            z_base + 4,
        );

        // 4. Dashed IC50 drop lines (only when a non-flat transition exists and IC50
        // lies within the plotted dose and response domain).
        let has_transition =
            (fit.top - fit.bottom).abs() > 1e-12 * fit.top.abs().max(fit.bottom.abs()).max(1.0);
        let ic50_in_range = fit.ic50.is_finite() && fit.ic50 >= x_left && fit.ic50 <= x_right;
        let y_mid = 0.5 * (fit.bottom + fit.top);
        if cfg.show_ic50_lines
            && has_transition
            && ic50_in_range
            && y_mid.is_finite()
            && y_mid >= y_floor
            && y_mid <= y_ceil
        {
            bio_push_line(
                ax,
                vec![x_left, fit.ic50, fit.ic50],
                vec![y_mid, y_mid, y_floor],
                color,
                1.0,
                LineStyle::Dashed,
                0.68,
                None,
                StepMode::None,
                z_base + 2,
            );
        }

        // 5. IC50 badge summary line (no circular/middle dots).
        let param_name = if fit.hill_slope >= 0.0 {
            "IC$_{50}$"
        } else {
            "EC$_{50}$"
        };
        let summary_text = if !has_transition {
            format!("{param_name} = N/A, $R^2$ = {:.3}", fit.r_squared)
        } else {
            let unit = cfg.dose_unit.as_deref();
            let val_part = if !ic50_in_range {
                if fit.ic50 > x_right {
                    format!("> {}", format_dose_value(x_right, unit))
                } else {
                    format!("< {}", format_dose_value(x_left, unit))
                }
            } else {
                format!("= {}", format_dose_value(fit.ic50, unit))
            };
            format!(
                "{param_name} {val_part}, $h$ = {:.2}, $R^2$ = {:.3}",
                fit.hill_slope, fit.r_squared
            )
        };
        let line = if curves.len() == 1 || curve.label.trim().is_empty() {
            summary_text
        } else {
            format!("{}: {summary_text}", curve.label.trim())
        };
        badge_lines.push(line);
    }

    if cfg.show_ic50_badge && !badge_lines.is_empty() {
        // Place badge in lower-left for inhibitory curves (descending) and upper-left for stimulatory.
        let predominantly_inhibitory =
            fits.iter().filter(|f| f.hill_slope >= 0.0).count() * 2 >= fits.len();
        let (y_frac, valign) = if predominantly_inhibitory {
            (0.06, TextVAlign::Bottom)
        } else {
            (0.94, TextVAlign::Top)
        };
        ax.annotations.push(make_badge_annotation(
            badge_lines.join("\n"),
            (0.04, y_frac),
            TextAlign::Left,
            valign,
            fontsize,
            ax,
            theme,
        ));
    }

    // Configure log10 concentration axis and default labels.
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.ylim.get_or_insert((y_floor, y_ceil));
    ax.config.xlabel.get_or_insert_with(|| {
        match cfg
            .dose_unit
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
        {
            Some(u) => format!("Concentration ($c$, {u})"),
            None => "Concentration ($c$)".to_string(),
        }
    });
    ax.config
        .ylabel
        .get_or_insert_with(|| "Response ($y$)".to_string());

    Ok(fits)
}
