//! IR spectra with functional-group band regions.

use super::*;

// ---------------------------------------------------------------------------
// 3. IR Spectrum
// ---------------------------------------------------------------------------

/// Vertical axis convention for infrared spectra.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum IrMode {
    /// Percent transmittance (`%T`, absorption troughs pointing down from ~100%).
    #[default]
    Transmittance,
    /// Absorbance (`A`, absorption peaks pointing up from ~0).
    Absorbance,
}

impl IrMode {
    /// Parse an IR mode from a human-friendly name (`"transmittance"`, `"%t"`, `"absorbance"`, `"a"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "transmittance" | "t" | "%t" | "pct_t" | "percent_transmittance" => {
                Ok(Self::Transmittance)
            }
            "absorbance" | "a" | "abs" => Ok(Self::Absorbance),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid IR mode {other:?}; expected 'transmittance' or 'absorbance'"
            ))),
        }
    }
}

/// Diagnostic functional-group wavenumber band for IR shading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrBandRegion {
    /// Lower wavenumber bound in cm^-1.
    pub lo_cm1: f64,
    /// Upper wavenumber bound in cm^-1.
    pub hi_cm1: f64,
    /// Functional group label (e.g. `"O-H / N-H"`, `"C=O"`, `"Fingerprint"`).
    pub label: String,
    /// Optional fill color for the vertical band.
    pub color: Option<Color>,
}

impl IrBandRegion {
    /// Construct a functional-group region band.
    pub fn new(lo_cm1: f64, hi_cm1: f64, label: impl Into<String>, color: Option<Color>) -> Self {
        Self {
            lo_cm1,
            hi_cm1,
            label: label.into(),
            color,
        }
    }
}

/// Standard textbook IR functional-group regions (O-H / N-H, C-H, C=O, Fingerprint).
pub fn default_ir_functional_groups() -> Vec<IrBandRegion> {
    vec![
        IrBandRegion::new(3200.0, 3650.0, "O-H / N-H", Some(DEFAULT_IR_OH_COLOR)),
        IrBandRegion::new(2850.0, 3100.0, "C-H", Some(DEFAULT_IR_CH_COLOR)),
        IrBandRegion::new(1650.0, 1800.0, "C=O", Some(DEFAULT_IR_CO_COLOR)),
        IrBandRegion::new(
            400.0,
            1500.0,
            "Fingerprint",
            Some(DEFAULT_IR_FINGERPRINT_COLOR),
        ),
    ]
}

/// Configuration for [`apply_ir_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrSpectrumConfig {
    /// Transmittance (`%T`, downward peaks) or Absorbance (`A`, upward peaks).
    pub mode: IrMode,
    /// Spectrum trace color (defaults to deep slate `#1e3a5f`).
    pub color: Option<Color>,
    /// Spectrum trace linewidth in pt (default `1.2`).
    pub linewidth: f64,
    /// Invert wavenumber x-axis (`4000 -> 400 cm^-1`, default `true`).
    pub invert_x: bool,
    /// Shade diagnostic functional-group regions (default `true`).
    pub show_functional_groups: bool,
    /// Optional custom functional-group bands (`None` uses [`default_ir_functional_groups`]).
    pub functional_groups: Option<Vec<IrBandRegion>>,
    /// Opacity for functional-group vertical shading bands (default `0.13`).
    pub band_alpha: f32,
    /// Automatically pick and label prominent IR absorption bands (default `true`).
    pub auto_pick_peaks: bool,
    /// Minimum peak prominence (`None` defaults to `0.06 * y_span`).
    pub peak_prominence: Option<f64>,
    /// Minimum wavenumber spacing between labeled peaks (`None` defaults to `0.03 * x_span`).
    pub peak_min_distance_cm1: Option<f64>,
    /// Maximum number of labeled peaks (default `10`).
    pub max_peaks: usize,
    /// Font size in pt for peak wavenumber callouts (default `7.5`).
    pub peak_label_fontsize: f64,
    /// Color for peak wavenumber callouts and leader lines (defaults to `theme.label_color`).
    pub peak_color: Option<Color>,
    /// Optional legend label for the IR spectrum line.
    pub label: Option<String>,
    /// Default x-axis label when `ax.config.xlabel` is `None`.
    pub xlabel: Option<String>,
    /// Optional y-axis label override (`None` chooses `%T` or `A` from `mode`).
    pub ylabel: Option<String>,
    /// Base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for IrSpectrumConfig {
    fn default() -> Self {
        Self {
            mode: IrMode::Transmittance,
            color: None,
            linewidth: 1.2,
            invert_x: true,
            show_functional_groups: true,
            functional_groups: None,
            band_alpha: 0.13,
            auto_pick_peaks: true,
            peak_prominence: None,
            peak_min_distance_cm1: None,
            max_peaks: 10,
            peak_label_fontsize: 7.5,
            peak_color: None,
            label: None,
            xlabel: Some("Wavenumber ($\\tilde{\\nu}$, cm$^{-1}$)".to_string()),
            ylabel: None,
            zorder: None,
        }
    }
}

/// Summary of analytical outputs computed by [`apply_ir_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrSpectrumResult {
    /// Original indices of detected absorption bands in `wavenumber_cm1` / `response`.
    pub peak_indices: Vec<usize>,
    /// Deconflicted wavenumber label positions (cm^-1).
    pub peak_label_cm1: Vec<f64>,
}

/// Emit a publication-grade infrared spectrum into `ax`.
///
/// Supports transmittance (`%T`, downward absorption bands from 100%) and
/// absorbance (`A`, upward bands), inverts the wavenumber x-axis (`4000 -> 400 cm^-1`),
/// shades diagnostic functional-group regions (O-H, C-H, C=O, Fingerprint), and
/// annotates prominent band wavenumbers with deconflicted leader lines.
pub fn apply_ir_spectrum(
    ax: &mut AxesSpec,
    wavenumber_cm1: &[f64],
    response: &[f64],
    cfg: &IrSpectrumConfig,
    theme: &Theme,
) -> Result<IrSpectrumResult, CoreError> {
    validate_same_len(
        "ir_spectrum",
        "wavenumber",
        wavenumber_cm1.len(),
        "response",
        response.len(),
    )?;
    validate_positive_finite("ir_spectrum linewidth", cfg.linewidth)?;

    ax.config.invert_x = cfg.invert_x;
    if ax.config.xlabel.is_none() {
        ax.config.xlabel = cfg.xlabel.clone();
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = cfg.ylabel.clone().or_else(|| {
            Some(match cfg.mode {
                IrMode::Transmittance => "Transmittance ($T$, %)".to_string(),
                IrMode::Absorbance => "Absorbance ($A$)".to_string(),
            })
        });
    }

    let Some((xmin, xmax, ymin, ymax)) = finite_bounds_xy(wavenumber_cm1, response) else {
        return Ok(IrSpectrumResult {
            peak_indices: Vec::new(),
            peak_label_cm1: Vec::new(),
        });
    };

    let x_span = (xmax - xmin).abs().max(1e-9);
    let y_span = (ymax - ymin).abs().max(1e-9);
    let base_z = cfg.zorder.unwrap_or(4);
    let spec_color = cfg.color.unwrap_or(DEFAULT_IR_COLOR);
    let peak_color = cfg.peak_color.unwrap_or(theme.label_color);
    let fs = sanitize_positive(cfg.peak_label_fontsize, 7.5);

    let (eff_xmin, eff_xmax) = effective_x_bounds(ax, xmin, xmax);
    let eff_x_span = (eff_xmax - eff_xmin).abs().max(1e-9);
    let peak_label_h = 0.075 * (fs / 7.5).clamp(0.7, 2.2) * y_span;

    let (mut y_lo, mut y_hi) = match cfg.mode {
        IrMode::Transmittance => (
            (ymin - 0.18 * y_span).min(ymin),
            ymax.max(100.0) + 0.12 * y_span,
        ),
        IrMode::Absorbance => (ymin.min(0.0) - 0.04 * y_span, ymax + 0.22 * y_span),
    };

    // 1. Functional-group region band shading (annotations emitted after peak layout).
    struct PendingIrBandLabel {
        mid_x: f64,
        label: String,
        color: Color,
    }
    let mut pending_band_labels: Vec<PendingIrBandLabel> = Vec::new();
    if cfg.show_functional_groups {
        let bands = cfg
            .functional_groups
            .clone()
            .unwrap_or_else(default_ir_functional_groups);
        let alpha = cfg.band_alpha.clamp(0.0, 1.0);

        for (i, band) in bands.into_iter().enumerate() {
            if !band.lo_cm1.is_finite() || !band.hi_cm1.is_finite() {
                continue;
            }
            let (lo, hi) = (band.lo_cm1.min(band.hi_cm1), band.lo_cm1.max(band.hi_cm1));
            let (vis_lo, vis_hi) = (lo.max(xmin), hi.min(xmax));
            if vis_hi <= vis_lo {
                continue;
            }
            let band_color = band.color.unwrap_or_else(|| theme.cycle.color_at(i));

            ax.patches.push(PatchSpec::VSpan {
                xmin: vis_lo,
                xmax: vis_hi,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: band_color,
                alpha,
                edgecolor: None,
                label: None,
                hatch: HatchPattern::None,
                linewidth: None,
                zorder: Some(base_z - 2),
            });

            if !band.label.trim().is_empty() {
                pending_band_labels.push(PendingIrBandLabel {
                    mid_x: 0.5 * (vis_lo + vis_hi),
                    label: band.label,
                    color: band_color,
                });
            }
        }
    }

    // 2. Crisp IR spectrum line.
    ax.series.push(make_line_series(
        wavenumber_cm1.to_vec(),
        response.to_vec(),
        spec_color,
        cfg.linewidth,
        LineStyle::Solid,
        1.0,
        cfg.label.clone(),
        base_z,
    ));

    // 3. Peak picking (inverted for Transmittance troughs) + deconflicted wavenumber callouts.
    let mut peak_indices = Vec::new();
    let mut peak_label_cm1 = Vec::new();
    let mut max_abs_peak_top = ymax;
    if cfg.auto_pick_peaks && cfg.max_peaks > 0 {
        let prom = cfg
            .peak_prominence
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.06 * y_span);
        let min_dx = cfg
            .peak_min_distance_cm1
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.03 * x_span);

        peak_indices = match cfg.mode {
            IrMode::Transmittance => {
                let inverted: Vec<f64> = response
                    .iter()
                    .map(|&v| if v.is_finite() { -v } else { f64::NAN })
                    .collect();
                pick_peaks(wavenumber_cm1, &inverted, prom, min_dx, cfg.max_peaks)
            }
            IrMode::Absorbance => pick_peaks(wavenumber_cm1, response, prom, min_dx, cfg.max_peaks),
        };

        if !peak_indices.is_empty() {
            let labels: Vec<String> = peak_indices
                .iter()
                .map(|&i| format!("{:.0}", wavenumber_cm1[i]))
                .collect();
            let dir = match cfg.mode {
                IrMode::Transmittance => -1.0,
                IrMode::Absorbance => 1.0,
            };
            let (placed, _, extents) = emit_peak_leader_callouts(
                ax,
                wavenumber_cm1,
                response,
                &peak_indices,
                labels,
                min_dx,
                eff_xmin,
                eff_xmax,
                y_span,
                fs,
                peak_label_h,
                dir,
                0.11,
                peak_color,
                base_z + 1,
            );
            peak_label_cm1 = placed;
            for &(_, _, outer_y) in &extents {
                match cfg.mode {
                    IrMode::Transmittance => y_lo = y_lo.min(outer_y - 0.015 * y_span),
                    IrMode::Absorbance => {
                        max_abs_peak_top = max_abs_peak_top.max(outer_y);
                        y_hi = y_hi.max(outer_y + 0.02 * y_span);
                    }
                }
            }
        }
    }

    // 4. Deconflicted functional-group band labels.
    if !pending_band_labels.is_empty() {
        pending_band_labels.sort_by(|a, b| a.mid_x.total_cmp(&b.mid_x));
        let band_fs = (fs - 0.5).max(6.5);
        let band_label_h = 0.075 * (band_fs / 7.5).clamp(0.7, 2.2) * y_span;
        let max_band_chars = pending_band_labels
            .iter()
            .map(|b| b.label.chars().count())
            .max()
            .unwrap_or(4);
        let band_min_sep = estimate_label_min_sep(eff_x_span, band_fs, max_band_chars);
        let raw_xs: Vec<f64> = pending_band_labels.iter().map(|b| b.mid_x).collect();
        let placed_xs =
            deconflict_label_positions_bounded(&raw_xs, band_min_sep, eff_xmin, eff_xmax);
        let needs_stagger = pending_band_labels.len() > 1
            && placed_xs
                .windows(2)
                .any(|w| w[1] - w[0] < band_min_sep * 0.95);
        let n_rows = if needs_stagger { 2.0 } else { 1.0 };

        if matches!(cfg.mode, IrMode::Absorbance) {
            y_hi = y_hi.max(max_abs_peak_top + n_rows * band_label_h + 0.06 * y_span);
        } else if needs_stagger {
            y_hi = y_hi.max(ymax.max(100.0) + 0.12 * y_span + band_label_h);
        }

        let band_label_y = y_hi - 0.02 * (y_hi - y_lo);
        for (idx, (band, &lx)) in pending_band_labels
            .into_iter()
            .zip(placed_xs.iter())
            .enumerate()
        {
            let row_offset = if needs_stagger {
                ((idx % 2) as f64) * (band_label_h * 1.15)
            } else {
                0.0
            };
            ax.annotations.push(make_annotation(
                band.label,
                (lx, band_label_y - row_offset),
                band.color,
                band_fs,
                TextAlign::Center,
                TextVAlign::Top,
                FontWeight::Medium,
                false,
            ));
        }
    }

    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((y_lo, y_hi));
    }

    Ok(IrSpectrumResult {
        peak_indices,
        peak_label_cm1,
    })
}
