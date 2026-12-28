use super::super::*;

// ===========================================================================
// 3. EIS Bode Magnitude & Phase Helpers
// ===========================================================================

/// Configuration for [`apply_bode_magnitude`] and [`apply_bode_phase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodeConfig {
    /// Line and marker color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.6`).
    pub linewidth: f64,
    /// Marker shape (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Marker diameter in pt (default `3.5`).
    pub markersize: f64,
    /// Line style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label.
    pub label: Option<String>,
    /// For [`apply_bode_phase`]: negate phase angle so capacitive phase is positive
    /// ($-\phi \in [0^{\circ}, 90^{\circ}]$, default `true`).
    pub negate_phase: bool,
    /// For [`apply_bode_phase`]: draw a subtle dashed reference line at $45^{\circ}$
    /// (default `false`).
    pub show_45deg_line: bool,
    /// Enable major gridlines when not explicitly set on `ax` (default `true`).
    pub show_grid: bool,
    /// Impedance unit used in default magnitude axis label (default `"$\\Omega$"`).
    pub impedance_unit: String,
    /// Optional z-order.
    pub zorder: Option<i32>,
}

impl Default for BodeConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.6,
            marker: MarkerShape::Circle,
            markersize: 3.5,
            linestyle: LineStyle::Solid,
            alpha: 0.95,
            label: None,
            negate_phase: true,
            show_45deg_line: false,
            show_grid: true,
            impedance_unit: "$\\Omega$".to_string(),
            zorder: None,
        }
    }
}

/// Pure computed Bode data (filtered to finite positive frequencies).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodeData {
    /// Positive finite frequencies in Hz.
    pub frequencies: Vec<f64>,
    /// Impedance magnitudes $|Z| = \sqrt{(Z')^2 + (Z'')^2}$.
    pub magnitudes: Vec<f64>,
    /// Phase angles in degrees ($-\phi$ when `negate_phase` is `true`, otherwise $\phi$).
    pub phase_deg: Vec<f64>,
}

/// Summary output returned by [`apply_bode_magnitude`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodeMagnitudeResult {
    pub frequencies: Vec<f64>,
    pub magnitudes: Vec<f64>,
    pub min_magnitude: Option<f64>,
    pub max_magnitude: Option<f64>,
}

/// Summary output returned by [`apply_bode_phase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodePhaseResult {
    pub frequencies: Vec<f64>,
    pub phase_deg: Vec<f64>,
    pub peak_phase_deg: Option<f64>,
    pub peak_frequency_hz: Option<f64>,
}

/// Convert complex impedance `(frequencies, z_real, z_imag)` into Bode `(f, |Z|, phase_deg)`.
pub fn compute_bode_data(
    frequencies: &[f64],
    z_real: &[f64],
    z_imag: &[f64],
    negate_phase: bool,
) -> Result<BodeData, CoreError> {
    if frequencies.len() != z_real.len() || z_real.len() != z_imag.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bode length mismatch: frequencies={}, z_real={}, z_imag={}",
            frequencies.len(),
            z_real.len(),
            z_imag.len()
        )));
    }
    let sign = if negate_phase { -1.0 } else { 1.0 };
    let mut out_f = Vec::with_capacity(frequencies.len());
    let mut out_m = Vec::with_capacity(frequencies.len());
    let mut out_p = Vec::with_capacity(frequencies.len());

    for i in 0..frequencies.len() {
        let f = frequencies[i];
        let zr = z_real[i];
        let zi = z_imag[i];
        if f.is_finite() && f > 0.0 && zr.is_finite() && zi.is_finite() {
            let mag = zr.hypot(zi);
            let phi = sign * zi.atan2(zr).to_degrees();
            if mag.is_finite() && phi.is_finite() {
                out_f.push(f);
                out_m.push(mag);
                out_p.push(phi);
            }
        }
    }

    Ok(BodeData {
        frequencies: out_f,
        magnitudes: out_m,
        phase_deg: out_p,
    })
}

fn prepare_bode_axes(ax: &mut AxesSpec, yscale: ScaleKind, cfg: &BodeConfig) {
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.yscale = yscale;
    if cfg.show_grid {
        ax.config.grid_x.get_or_insert(true);
        ax.config.grid_y.get_or_insert(true);
    }
    ax.config
        .xlabel
        .get_or_insert_with(|| "Frequency ($f$, Hz)".to_string());
}

fn push_bode_series(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    cfg: &BodeConfig,
    theme: &Theme,
    zorder: i32,
) {
    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    ax.series.push(make_marker_line_series(
        x,
        y,
        col,
        cfg.linewidth,
        cfg.linestyle,
        cfg.marker,
        cfg.markersize,
        bg,
        0.65,
        cfg.alpha,
        cfg.label.clone(),
        zorder,
    ));
}

/// Emit an EIS Bode magnitude curve ($|Z|$ vs $f$ on log-log axes) into `ax`.
pub fn apply_bode_magnitude(
    ax: &mut AxesSpec,
    frequencies: &[f64],
    z_real: &[f64],
    z_imag: &[f64],
    cfg: &BodeConfig,
    theme: &Theme,
) -> Result<BodeMagnitudeResult, CoreError> {
    validate_positive_finite("bode linewidth", cfg.linewidth)?;
    validate_non_negative_finite("bode markersize", cfg.markersize)?;
    let data = compute_bode_data(frequencies, z_real, z_imag, cfg.negate_phase)?;
    prepare_bode_axes(ax, ScaleKind::Log { base: 10.0 }, cfg);
    set_unit_label(
        &mut ax.config.ylabel,
        "Impedance magnitude",
        "$|Z|$",
        &cfg.impedance_unit,
    );

    // Filter strictly positive magnitudes for log y-scale.
    let mut xs = Vec::with_capacity(data.frequencies.len());
    let mut ys = Vec::with_capacity(data.magnitudes.len());
    let (mut min_mag, mut max_mag) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&f, &m) in data.frequencies.iter().zip(data.magnitudes.iter()) {
        if m > 0.0 {
            xs.push(f);
            ys.push(m);
            min_mag = min_mag.min(m);
            max_mag = max_mag.max(m);
        }
    }

    if xs.is_empty() {
        return Ok(BodeMagnitudeResult {
            frequencies: Vec::new(),
            magnitudes: Vec::new(),
            min_magnitude: None,
            max_magnitude: None,
        });
    }

    let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);
    push_bode_series(ax, xs.clone(), ys.clone(), cfg, theme, zorder);

    Ok(BodeMagnitudeResult {
        frequencies: xs,
        magnitudes: ys,
        min_magnitude: Some(min_mag),
        max_magnitude: Some(max_mag),
    })
}

/// Emit an EIS Bode phase curve ($-\phi$ or $\phi$ in degrees vs $\log_{10} f$) into `ax`.
pub fn apply_bode_phase(
    ax: &mut AxesSpec,
    frequencies: &[f64],
    z_real: &[f64],
    z_imag: &[f64],
    cfg: &BodeConfig,
    theme: &Theme,
) -> Result<BodePhaseResult, CoreError> {
    validate_positive_finite("bode linewidth", cfg.linewidth)?;
    validate_non_negative_finite("bode markersize", cfg.markersize)?;
    let data = compute_bode_data(frequencies, z_real, z_imag, cfg.negate_phase)?;
    prepare_bode_axes(ax, ScaleKind::Linear, cfg);
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some(if cfg.negate_phase {
            "Phase angle ($-\\phi$, deg)".to_string()
        } else {
            "Phase angle ($\\phi$, deg)".to_string()
        });
    }

    if data.frequencies.is_empty() {
        return Ok(BodePhaseResult {
            frequencies: Vec::new(),
            phase_deg: Vec::new(),
            peak_phase_deg: None,
            peak_frequency_hz: None,
        });
    }

    let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);
    if cfg.show_45deg_line {
        let ref_y = if cfg.negate_phase { 45.0 } else { -45.0 };
        ax.patches.push(make_hline(
            ref_y,
            theme.axes_edgecolor,
            0.8,
            LineStyle::Dashed,
            0.45,
            zorder - 1,
        ));
    }

    let (mut peak_phase, mut peak_freq, mut best_abs) = (None, None, f64::NEG_INFINITY);
    for (&f, &p) in data.frequencies.iter().zip(data.phase_deg.iter()) {
        if p.abs() > best_abs {
            best_abs = p.abs();
            peak_phase = Some(p);
            peak_freq = Some(f);
        }
    }

    push_bode_series(
        ax,
        data.frequencies.clone(),
        data.phase_deg.clone(),
        cfg,
        theme,
        zorder,
    );

    Ok(BodePhaseResult {
        frequencies: data.frequencies,
        phase_deg: data.phase_deg,
        peak_phase_deg: peak_phase,
        peak_frequency_hz: peak_freq,
    })
}
