//! Arrhenius and Eyring kinetics plots.

use super::*;

// ===========================================================================
// 4. Arrhenius & Eyring Kinetics Plots
// ===========================================================================

/// Kinetics linearization mode for [`apply_arrhenius`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrheniusMode {
    /// Natural-log Arrhenius plot: $\ln(k)$ vs $1000/T$ (default).
    #[default]
    ArrheniusLn,
    /// Base-10 log Arrhenius plot: $\log_{10}(k)$ vs $1000/T$.
    ArrheniusLog10,
    /// Eyring-Polanyi transition-state plot: $\ln(k/T)$ vs $1000/T$.
    Eyring,
}

impl ArrheniusMode {
    /// Parse a kinetics plot mode from a string (`"ln"`, `"log10"`, `"eyring"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ln" | "arrhenius" | "arrhenius_ln" | "natural" => Ok(Self::ArrheniusLn),
            "log10" | "arrhenius_log10" | "log" => Ok(Self::ArrheniusLog10),
            "eyring" | "eyring_polanyi" | "eyring-polanyi" => Ok(Self::Eyring),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid Arrhenius mode {other:?}; expected 'ln', 'log10', or 'eyring'"
            ))),
        }
    }
}

/// A single top-axis temperature tick mapped onto the bottom $1000/T$ coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopAxisTick {
    /// Position in bottom x-axis data coordinates ($1000 / T_{\mathrm{K}}$ in $\mathrm{K}^{-1}$).
    pub x_position: f64,
    /// Corresponding temperature in degrees Celsius.
    pub temp_c: f64,
    /// Formatted tick label (e.g. `"25"`, `"50"`, `"100"`).
    pub label: String,
}

/// Configuration for [`apply_arrhenius`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrheniusConfig {
    /// Plot linearization mode (`ArrheniusLn`, `ArrheniusLog10`, or `Eyring`).
    pub mode: ArrheniusMode,
    /// Data marker color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Optional separate color for the fitted line and confidence band (defaults to `color`).
    pub fit_color: Option<Color>,
    /// Scatter marker area in `pt^2` (default `38.0`).
    pub marker_size: f64,
    /// Fitted regression line width in pt (default `1.8`).
    pub linewidth: f64,
    /// Draw pointwise Student-$t$ confidence band around the regression line when $n \ge 3$
    /// (default `true`).
    pub show_confidence_band: bool,
    /// Two-sided confidence level in `(0, 1)` for the confidence band (default `0.95`).
    pub confidence_level: f64,
    /// Confidence band fill opacity in `[0.0, 1.0]` (default `0.20`).
    pub band_alpha: f32,
    /// Emit a kinetics summary badge with $E_{\mathrm{a}}$, $A$ (or $\Delta H^{\ddagger},
    /// \Delta S^{\ddagger}$), and $R^2$ (default `true`).
    pub show_badge: bool,
    /// Attach a `Side::Top` [`SecondaryAxisSpec`] displaying temperature in $^{\circ}$C
    /// (default `true`).
    pub show_top_celsius_axis: bool,
    /// Optional explicit Celsius tick temperatures for the top axis (auto-selected when `None`).
    pub top_celsius_ticks: Option<Vec<f64>>,
    /// Optional legend label for data points.
    pub data_label: Option<String>,
    /// Optional legend label for the regression line.
    pub fit_label: Option<String>,
    /// Font size in pt for the summary badge (default `8.0`).
    pub badge_fontsize: f64,
    /// Optional base z-order.
    pub zorder: Option<i32>,
}

impl Default for ArrheniusConfig {
    fn default() -> Self {
        Self {
            mode: ArrheniusMode::ArrheniusLn,
            color: None,
            fit_color: None,
            marker_size: 38.0,
            linewidth: 1.8,
            show_confidence_band: true,
            confidence_level: 0.95,
            band_alpha: 0.20,
            show_badge: true,
            show_top_celsius_axis: true,
            top_celsius_ticks: None,
            data_label: None,
            fit_label: None,
            badge_fontsize: 8.0,
            zorder: None,
        }
    }
}

/// Exact linear regression and kinetics summary returned by [`apply_arrhenius`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrheniusResult {
    /// Linearization mode used.
    pub mode: ArrheniusMode,
    /// Number of valid finite `(T_K > 0, k > 0)` observations used in the regression.
    pub n_points: usize,
    /// OLS slope $m$ of $y$ vs $1000/T$.
    pub slope: f64,
    /// OLS intercept $b$ at $1000/T = 0$.
    pub intercept: f64,
    /// Activation energy $E_{\mathrm{a}}$ in kJ/mol (equals $\Delta H^{\ddagger}$ in Eyring mode).
    pub ea_kj_mol: f64,
    /// Standard error of $E_{\mathrm{a}}$ in kJ/mol (present when $n \ge 3$).
    pub ea_se_kj_mol: Option<f64>,
    /// Pre-exponential factor $A$ (in Eyring mode, $(k_{\mathrm{B}}/h)\exp(\Delta S^{\ddagger}/R)$).
    pub pre_exponential: f64,
    /// Eyring activation enthalpy $\Delta H^{\ddagger}$ in kJ/mol (`Some` in Eyring mode).
    pub delta_h_kj_mol: Option<f64>,
    /// Eyring activation entropy $\Delta S^{\ddagger}$ in J/(mol K) (`Some` in Eyring mode).
    pub delta_s_j_mol_k: Option<f64>,
    /// Coefficient of determination $R^2 \in [0, 1]$.
    pub r_squared: f64,
    /// Top-axis temperature ($^{\circ}$C) tick positions sorted by ascending `x_position` ($1000/T$).
    pub top_celsius_ticks: Vec<TopAxisTick>,
}

/// Compute nice top-axis Celsius ticks spanning `[t_k_min, t_k_max]`, returned in
/// ascending `x_position = 1000 / (T_C + 273.15)` order (descending Celsius).
pub fn compute_arrhenius_celsius_ticks(
    t_k_min: f64,
    t_k_max: f64,
    custom_c: Option<&[f64]>,
) -> Vec<TopAxisTick> {
    if !t_k_min.is_finite() || !t_k_max.is_finite() || t_k_min <= 0.0 || t_k_max <= 0.0 {
        return Vec::new();
    }
    let (lo_k, hi_k) = if t_k_min <= t_k_max {
        (t_k_min, t_k_max)
    } else {
        (t_k_max, t_k_min)
    };

    let span_k = (hi_k - lo_k).abs();
    let (mut celsius_vals, decimals): (Vec<f64>, usize) = if let Some(custom) = custom_c {
        (
            custom
                .iter()
                .copied()
                .filter(|tc| tc.is_finite() && (*tc + KELVIN_OFFSET) > 0.0)
                .collect(),
            2,
        )
    } else {
        let lo_c = lo_k - KELVIN_OFFSET;
        if span_k <= 1e-9 {
            (vec![lo_c], 2)
        } else {
            const NICE_STEPS: [f64; 21] = [
                0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0,
                100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0,
            ];
            let target_step = span_k / 5.0;
            let step = NICE_STEPS
                .iter()
                .copied()
                .find(|&s| s >= target_step)
                .unwrap_or_else(|| {
                    let pow10 = 10.0_f64.powf(target_step.log10().floor());
                    let norm = target_step / pow10;
                    if norm <= 1.0 {
                        pow10
                    } else if norm <= 2.0 {
                        2.0 * pow10
                    } else if norm <= 5.0 {
                        5.0 * pow10
                    } else {
                        10.0 * pow10
                    }
                });

            let mut k = (lo_c / step).ceil();
            let mut vals = Vec::new();
            let mut guard = 0usize;
            while guard < 32 {
                let tc = k * step;
                let tk = tc + KELVIN_OFFSET;
                if tk > hi_k {
                    break;
                }
                if tk >= lo_k && tk > 0.0 {
                    vals.push(tc);
                }
                k += 1.0;
                guard += 1;
            }
            if vals.len() < 2 {
                // Guarantee interior ticks strictly within [lo_k, hi_k] so secondary-axis
                // clipping never drops all ticks on sub-1 K or narrow spans.
                vals.clear();
                for frac in [0.15_f64, 0.5, 0.85] {
                    let tc = lo_c + frac * span_k;
                    let tk = tc + KELVIN_OFFSET;
                    if tk >= lo_k && tk <= hi_k && tk > 0.0 {
                        vals.push(tc);
                    }
                }
            }
            let dec = if span_k >= 0.05 {
                2
            } else {
                ((-span_k.log10()).ceil() as usize + 1).clamp(2, 6)
            };
            (vals, dec)
        }
    };

    // Convert to TopAxisTick and sort by ascending x = 1000 / T_K.
    celsius_vals.retain(|tc| tc.is_finite() && (*tc + KELVIN_OFFSET) > 0.0);
    let mut ticks: Vec<TopAxisTick> = celsius_vals
        .into_iter()
        .map(|tc| {
            let tk = tc + KELVIN_OFFSET;
            let x_pos = 1000.0 / tk;
            let label = format_trimmed(tc, decimals);
            TopAxisTick {
                x_position: x_pos,
                temp_c: tc,
                label,
            }
        })
        .collect();
    ticks.sort_by(|a, b| a.x_position.total_cmp(&b.x_position));
    ticks.dedup_by(|a, b| (a.x_position - b.x_position).abs() <= 1e-12);
    ticks
}

/// Emit an Arrhenius or Eyring chemical kinetics plot into `ax`.
///
/// Transforms `(temperatures_k, rate_constants)` into `(1000/T, y)` where `y` is
/// $\ln(k)$, $\log_{10}(k)$, or $\ln(k/T)$, fits exact ordinary least squares,
/// computes $E_{\mathrm{a}}$ (kJ/mol) and pre-exponential factor $A$ (plus
/// $\Delta H^{\ddagger}$ and $\Delta S^{\ddagger}$ in Eyring mode), draws the data
/// markers, regression line, Student-$t$ confidence band, $R^2$ summary badge, and
/// optional top-axis temperature ($^{\circ}$C) secondary axis, and returns the fitted
/// parameters together with the top-axis tick positions.
pub fn apply_arrhenius(
    ax: &mut AxesSpec,
    temperatures_k: &[f64],
    rate_constants: &[f64],
    cfg: &ArrheniusConfig,
    theme: &Theme,
) -> Result<ArrheniusResult, CoreError> {
    validate_same_len(
        "arrhenius",
        "temperatures_k",
        temperatures_k.len(),
        "rate_constants",
        rate_constants.len(),
    )?;
    validate_positive_finite("arrhenius marker_size", cfg.marker_size)?;
    validate_positive_finite("arrhenius linewidth", cfg.linewidth)?;
    if !cfg.confidence_level.is_finite()
        || cfg.confidence_level <= 0.0
        || cfg.confidence_level >= 1.0
    {
        return Err(CoreError::InvalidSpec(format!(
            "arrhenius confidence_level must be in (0, 1), got {}",
            cfg.confidence_level
        )));
    }

    // Filter strictly valid positive finite (T_K, k) observations.
    let mut xs = Vec::with_capacity(temperatures_k.len());
    let mut ys = Vec::with_capacity(temperatures_k.len());
    let (mut t_k_min, mut t_k_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);

    for (&tk, &k) in temperatures_k.iter().zip(rate_constants.iter()) {
        if tk.is_finite() && tk > 0.0 && k.is_finite() && k > 0.0 {
            let x = 1000.0 / tk;
            let y = match cfg.mode {
                ArrheniusMode::ArrheniusLn => k.ln(),
                ArrheniusMode::ArrheniusLog10 => k.log10(),
                ArrheniusMode::Eyring => (k / tk).ln(),
            };
            if x.is_finite() && y.is_finite() {
                t_k_min = t_k_min.min(tk);
                t_k_max = t_k_max.max(tk);
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                xs.push(x);
                ys.push(y);
            }
        }
    }

    let n = xs.len();
    if n < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "arrhenius requires at least 2 finite points with T_K > 0 and k > 0, got {n}"
        )));
    }

    let ols = ols_linear_fit(&xs, &ys).ok_or_else(|| {
        CoreError::InvalidSpec(
            "arrhenius temperatures have zero variance; cannot fit linear regression".to_string(),
        )
    })?;
    let (slope, intercept, r_squared) = (ols.slope, ols.intercept, ols.r_squared);
    let nf = n as f64;
    let se_resid = (n >= 3).then(|| (ols.sse / (n - 2) as f64).sqrt());
    let se_slope = se_resid.map(|s| s / ols.sxx.sqrt());

    // Recover physical activation parameters.
    let (ea_kj_mol, ea_se_kj_mol, pre_exponential, delta_h_kj_mol, delta_s_j_mol_k) = match cfg.mode
    {
        ArrheniusMode::ArrheniusLn => (
            -slope * GAS_CONSTANT_R,
            se_slope.map(|sm| sm * GAS_CONSTANT_R),
            intercept.exp(),
            None,
            None,
        ),
        ArrheniusMode::ArrheniusLog10 => (
            -slope * GAS_CONSTANT_R * LN_10,
            se_slope.map(|sm| sm * GAS_CONSTANT_R * LN_10),
            10.0_f64.powf(intercept),
            None,
            None,
        ),
        ArrheniusMode::Eyring => {
            let dh = -slope * GAS_CONSTANT_R;
            let ds = GAS_CONSTANT_R * (intercept - (BOLTZMANN_KB / PLANCK_H).ln());
            (
                dh,
                se_slope.map(|sm| sm * GAS_CONSTANT_R),
                intercept.exp(),
                Some(dh),
                Some(ds),
            )
        }
    };

    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Linear;
    ax.config
        .xlabel
        .get_or_insert_with(|| "Inverse temperature ($1000/T$, K$^{-1}$)".to_string());
    if ax.config.ylabel.is_none() {
        let ylbl = match cfg.mode {
            ArrheniusMode::ArrheniusLn => "Natural log rate constant ($\\ln k$)",
            ArrheniusMode::ArrheniusLog10 => "Log rate constant ($\\log_{10} k$)",
            ArrheniusMode::Eyring => "Eyring ordinate ($\\ln(k/T)$)",
        };
        ax.config.ylabel = Some(ylbl.to_string());
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let fit_col = cfg.fit_color.unwrap_or(col);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);

    // Emit pointwise Student-t confidence band when n >= 3.
    if cfg.show_confidence_band
        && let Some(s_e) = se_resid
    {
        let t_crit = student_t_critical(cfg.confidence_level, n - 2);
        const N_GRID: usize = 64;
        let (mut gx, mut y_lo, mut y_hi) = (
            Vec::with_capacity(N_GRID + 1),
            Vec::with_capacity(N_GRID + 1),
            Vec::with_capacity(N_GRID + 1),
        );
        for k in 0..=N_GRID {
            let x0 = x_min + (k as f64) / (N_GRID as f64) * (x_max - x_min);
            let y_hat = slope * x0 + intercept;
            let half = t_crit * s_e * (1.0 / nf + (x0 - ols.mean_x).powi(2) / ols.sxx).sqrt();
            gx.push(x0);
            y_lo.push(y_hat - half);
            y_hi.push(y_hat + half);
        }
        ax.series.push(make_fill_between(
            gx,
            y_lo,
            y_hi,
            fit_col,
            cfg.band_alpha,
            base_z,
        ));
    }

    // Emit exact OLS regression line and experimental data scatter points.
    ax.series.push(make_line_series(
        vec![x_min, x_max],
        vec![slope * x_min + intercept, slope * x_max + intercept],
        fit_col,
        cfg.linewidth,
        LineStyle::Solid,
        0.95,
        cfg.fit_label.clone(),
        base_z + 1,
    ));
    ax.series.push(make_scatter_series(
        xs,
        ys,
        vec![cfg.marker_size; n],
        col,
        MarkerShape::Circle,
        Some(bg),
        1.0,
        0.95,
        cfg.data_label.clone(),
        base_z + 2,
    ));

    // Compute top-axis Celsius ticks and attach SecondaryAxisSpec.
    let top_celsius_ticks =
        compute_arrhenius_celsius_ticks(t_k_min, t_k_max, cfg.top_celsius_ticks.as_deref());
    if cfg.show_top_celsius_axis && !top_celsius_ticks.is_empty() {
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: top_celsius_ticks.iter().map(|t| t.x_position).collect(),
            tick_labels: top_celsius_ticks.iter().map(|t| t.label.clone()).collect(),
            label: Some("Temperature ($T$, $^{\\circ}$C)".to_string()),
        });
    }

    // Emit R^2 and kinetics parameters badge.
    if cfg.show_badge {
        let badge_fs = sanitize_positive(cfg.badge_fontsize, 8.0);
        let fmt_energy = |sym: &str, val: f64| match ea_se_kj_mol {
            Some(se) if se.is_finite() && se > 1e-6 => {
                format!("${sym} = {val:.2} \\pm {se:.2}$ kJ/mol")
            }
            _ => format!("${sym} = {val:.2}$ kJ/mol"),
        };
        let badge_text = match cfg.mode {
            ArrheniusMode::ArrheniusLn | ArrheniusMode::ArrheniusLog10 => {
                let ea_line = fmt_energy("E_{\\mathrm{a}}", ea_kj_mol);
                let a_str = if pre_exponential.is_finite() && pre_exponential > 0.0 {
                    format_sci_mathtext(pre_exponential)
                } else {
                    let log10_a = match cfg.mode {
                        ArrheniusMode::ArrheniusLn | ArrheniusMode::Eyring => intercept / LN_10,
                        ArrheniusMode::ArrheniusLog10 => intercept,
                    };
                    format_sci_from_log10(log10_a, false)
                };
                format!("{ea_line}\n$A = {a_str}$\n$R^2 = {r_squared:.4}$")
            }
            ArrheniusMode::Eyring => {
                let dh_line =
                    fmt_energy("\\Delta H^{\\ddagger}", delta_h_kj_mol.unwrap_or(ea_kj_mol));
                let ds = delta_s_j_mol_k.unwrap_or(0.0);
                format!(
                    "{dh_line}\n$\\Delta S^{{\\ddagger}} = {ds:.2}$ J/(mol K)\n$R^2 = {r_squared:.4}$"
                )
            }
        };
        let (bx, align) = if slope <= 0.0 {
            (0.96, TextAlign::Right)
        } else {
            (0.04, TextAlign::Left)
        };
        ax.annotations.push(make_badge_annotation(
            badge_text,
            bx,
            0.95,
            align,
            TextVAlign::Top,
            badge_fs,
            theme,
        ));
    }

    Ok(ArrheniusResult {
        mode: cfg.mode,
        n_points: n,
        slope,
        intercept,
        ea_kj_mol,
        ea_se_kj_mol,
        pre_exponential,
        delta_h_kj_mol,
        delta_s_j_mol_k,
        r_squared,
        top_celsius_ticks,
    })
}
