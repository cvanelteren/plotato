use super::super::*;

// ===========================================================================
// 2. EIS Nyquist Plot & Randles Semicircle Fit
// ===========================================================================

/// Configuration for [`apply_nyquist`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NyquistConfig {
    /// If `true` (default), negate input `z_imag` ($Z''$) to plot $-Z''$ on the y-axis.
    /// Set to `false` if the caller already passes $-Z''$.
    pub negate_imag: bool,
    /// Primary curve and marker color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.6`).
    pub linewidth: f64,
    /// Marker diameter in pt for `SeriesSpec::Line` markers (default `4.5`).
    pub markersize: f64,
    /// Marker shape on the Nyquist curve (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the impedance curve.
    pub label: Option<String>,
    /// Annotate decade-spaced frequency points when `frequencies` are supplied (default `true`).
    pub annotate_frequencies: bool,
    /// Maximum number of decade frequency callout labels to place (default `7`).
    pub max_frequency_labels: usize,
    /// Maximum log10-decade mismatch allowed when snapping a data point to an integer decade
    /// (default `0.30`).
    pub frequency_decade_tolerance: f64,
    /// Overlay an algebraic Randles semicircle fit ($R_{\mathrm{s}} + (R_{\mathrm{ct}} \parallel C_{\mathrm{dl}})$)
    /// (default `false`).
    pub fit_randles: bool,
    /// Optional upper $Z'$ cutoff for the Randles semicircle fit (useful when a low-frequency
    /// Warburg diffusion tail is present; when `None`, an automatic post-summit minimum detector
    /// excludes rising diffusion tails).
    pub randles_fit_max_z_real: Option<f64>,
    /// Optional color override for the Randles fit curve (defaults to warm copper accent).
    pub fit_color: Option<Color>,
    /// Show fit parameter summary badge when `fit_randles` succeeds (default `true`).
    pub show_fit_badge: bool,
    /// Impedance unit used in default axis labels and fit badge (default `"$\\Omega$"`).
    pub unit: String,
    /// Font size in pt for frequency callouts and fit badge (default `8.0`).
    pub label_fontsize: f64,
    /// Optional base z-order.
    pub zorder: Option<i32>,
}

impl Default for NyquistConfig {
    fn default() -> Self {
        Self {
            negate_imag: true,
            color: None,
            linewidth: 1.6,
            markersize: 4.5,
            marker: MarkerShape::Circle,
            alpha: 0.95,
            label: None,
            annotate_frequencies: true,
            max_frequency_labels: 7,
            frequency_decade_tolerance: 0.30,
            fit_randles: false,
            randles_fit_max_z_real: None,
            fit_color: None,
            show_fit_badge: true,
            unit: "$\\Omega$".to_string(),
            label_fontsize: 8.0,
            zorder: None,
        }
    }
}

/// A decade-spaced frequency callout placed on a Nyquist plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyCallout {
    /// Sample index in the input slices.
    pub index: usize,
    /// Frequency in Hz.
    pub frequency_hz: f64,
    /// Real impedance $Z'$.
    pub z_real: f64,
    /// Plotted vertical coordinate ($-Z''$ when `negate_imag == true`).
    pub neg_z_imag: f64,
    /// Formatted label string (e.g. `"100 kHz"`, `"1 kHz"`, `"10 Hz"`, `"0.1 Hz"`).
    pub label: String,
}

/// Fitted simplified Randles circuit parameters ($R_{\mathrm{s}} + (R_{\mathrm{ct}} \parallel C_{\mathrm{dl}})$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RandlesFit {
    /// Solution / series resistance $R_{\mathrm{s}} = x_c - r$.
    pub r_s: f64,
    /// Charge-transfer resistance $R_{\mathrm{ct}} = 2 r$.
    pub r_ct: f64,
    /// Estimated double-layer capacitance $C_{\mathrm{dl}}$ in Farads (when frequencies are given).
    pub c_dl: Option<f64>,
    /// Semicircle center real coordinate $x_c = R_{\mathrm{s}} + R_{\mathrm{ct}} / 2$.
    pub center_x: f64,
    /// Semicircle radius $r = R_{\mathrm{ct}} / 2$.
    pub radius: f64,
    /// Coefficient of determination $R^2$ of $-Z''$ predictions across the fitted semicircle points.
    pub r_squared: f64,
}

/// Summary output returned by [`apply_nyquist`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NyquistResult {
    /// Frequency callout labels placed along the curve.
    pub frequency_callouts: Vec<FrequencyCallout>,
    /// Optional fitted Randles semicircle parameters.
    pub randles_fit: Option<RandlesFit>,
}

/// Exact algebraic least-squares fit of an ideal Randles semicircle
/// $(x - x_c)^2 + y^2 = r^2$ on `(z_real, neg_z_imag)` points.
pub fn fit_randles_semicircle(
    z_real: &[f64],
    neg_z_imag: &[f64],
    frequencies: Option<&[f64]>,
    max_z_real: Option<f64>,
) -> Option<RandlesFit> {
    let n = z_real.len().min(neg_z_imag.len());
    if n < 3 {
        return None;
    }

    // Collect finite points with optional frequency, sorted by ascending z_real.
    let mut pts: Vec<(f64, f64, Option<f64>)> = Vec::with_capacity(n);
    for i in 0..n {
        let x = z_real[i];
        let y = neg_z_imag[i];
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if let Some(lim) = max_z_real
            && x > lim
        {
            continue;
        }
        let f = frequencies
            .and_then(|fs| fs.get(i).copied())
            .filter(|v| v.is_finite() && *v > 0.0);
        pts.push((x, y, f));
    }
    if pts.len() < 3 {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    // When no explicit max_z_real cutoff is given, detect and trim a rising low-frequency
    // Warburg diffusion tail after the first semicircle summit + trough.
    if max_z_real.is_none() && pts.len() >= 6 {
        let mut peak_y = pts[0].1;
        let mut peak_idx = 0usize;
        let mut passed_summit = false;
        let mut trough_y = f64::INFINITY;
        let mut trough_idx = 0usize;

        for (idx, &(_, y, _)) in pts.iter().enumerate().skip(1) {
            if !passed_summit {
                if y >= peak_y {
                    peak_y = y;
                    peak_idx = idx;
                } else if peak_idx > 0 && peak_y > 0.0 && (peak_y - y) > 0.05 * peak_y {
                    passed_summit = true;
                    trough_y = y;
                    trough_idx = idx;
                }
            } else if y <= trough_y {
                trough_y = y;
                trough_idx = idx;
            } else if (y - trough_y) > 0.05 * peak_y {
                pts.truncate(trough_idx + 1);
                break;
            }
        }
    }

    if pts.len() < 3 {
        return None;
    }

    // Centered and scale-normalized linear regression to prevent catastrophic cancellation
    // when R_s >> R_ct and to remain accurate across arbitrary impedance scales (e.g. micro-ohm).
    // With u_i = (x_i - mean_x) / scale, v_i = y_i / scale, d = (x_c - mean_x) / scale, r' = r / scale:
    //   (u_i - d)^2 + v_i^2 = r'^2  =>  w'_i = u_i^2 + v_i^2 = (2 * d) * u_i + (r'^2 - d^2).
    let nf = pts.len() as f64;
    let mean_x = pts.iter().map(|p| p.0).sum::<f64>() / nf;
    let scale = pts
        .iter()
        .map(|&(x, y, _)| (x - mean_x).abs().max(y.abs()))
        .fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale <= f64::MIN_POSITIVE {
        return None;
    }

    let us: Vec<f64> = pts.iter().map(|&(x, _, _)| (x - mean_x) / scale).collect();
    let ws: Vec<f64> = pts
        .iter()
        .zip(us.iter())
        .map(|(&(_, y, _), &u)| {
            let v = y / scale;
            u * u + v * v
        })
        .collect();
    let ols = ols_linear_fit(&us, &ws)?;
    let d_norm = 0.5 * ols.slope;
    let r_sq_norm = ols.intercept + d_norm * d_norm;
    if !r_sq_norm.is_finite() || r_sq_norm <= 0.0 {
        return None;
    }
    let radius = r_sq_norm.sqrt() * scale;
    let center_x = mean_x + d_norm * scale;
    let r_s = center_x - radius;
    let r_ct = 2.0 * radius;
    if !center_x.is_finite() || !radius.is_finite() || radius <= 0.0 || !r_s.is_finite() {
        return None;
    }

    // Evaluate R^2 against semicircle y predictions in normalized coordinates (scale-invariant).
    let mean_v = pts.iter().map(|p| p.1 / scale).sum::<f64>() / nf;
    let mut sse_norm = 0.0;
    let mut svv_norm = 0.0;
    for (&(_, y, _), &u) in pts.iter().zip(us.iter()) {
        let v = y / scale;
        let v_hat = (r_sq_norm - (u - d_norm).powi(2)).max(0.0).sqrt();
        sse_norm += (v - v_hat).powi(2);
        svv_norm += (v - mean_v).powi(2);
    }
    let r_squared = if svv_norm <= 1e-30 {
        if sse_norm <= 1e-30 { 1.0 } else { 0.0 }
    } else {
        (1.0 - sse_norm / svv_norm).clamp(0.0, 1.0)
    };

    // Estimate C_dl from the exact Randles identity:
    // (-Z'') / (Z' - R_s) = omega * R_ct * C_dl  =>  C_dl = ((-Z'') / (Z' - R_s)) / (2*pi*f * R_ct).
    let mut c_estimates: Vec<f64> = pts
        .iter()
        .filter_map(|&(x, y, f_opt)| {
            let f = f_opt?;
            let dx = x - r_s;
            if y > 0.05 * radius && dx > 0.05 * radius && r_ct > 1e-12 * scale {
                let c_est = (y / dx) / (2.0 * PI * f * r_ct);
                (c_est.is_finite() && c_est > 0.0).then_some(c_est)
            } else {
                None
            }
        })
        .collect();
    let c_dl = median_in_place(&mut c_estimates);

    Some(RandlesFit {
        r_s,
        r_ct,
        c_dl,
        center_x,
        radius,
        r_squared,
    })
}

/// Emit an EIS Nyquist plot ($-Z''$ vs $Z'$) into `ax` with forced equal aspect ratio
/// (`aspect = 1.0`), decade-spaced frequency callout labels, and optional Randles semicircle
/// fit overlay.
pub fn apply_nyquist(
    ax: &mut AxesSpec,
    z_real: &[f64],
    z_imag: &[f64],
    frequencies: Option<&[f64]>,
    cfg: &NyquistConfig,
    theme: &Theme,
) -> Result<NyquistResult, CoreError> {
    validate_same_len("nyquist", "z_real", z_real.len(), "z_imag", z_imag.len())?;
    if let Some(freqs) = frequencies {
        validate_same_len(
            "nyquist frequency",
            "frequencies",
            freqs.len(),
            "z_real",
            z_real.len(),
        )?;
    }
    validate_positive_finite("nyquist linewidth", cfg.linewidth)?;
    validate_non_negative_finite("nyquist markersize", cfg.markersize)?;

    // Force linear scales and equal aspect ratio (1:1 physical impedance units) so
    // semicircles remain circular even when reusing axes previously set to log scales.
    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Linear;
    ax.config.aspect = Some(1.0);

    let unit = cfg.unit.trim();
    set_unit_label(&mut ax.config.xlabel, "Real impedance", "$Z'$", unit);
    set_unit_label(
        &mut ax.config.ylabel,
        "Negative imaginary impedance",
        "$-Z''$",
        unit,
    );

    if z_real.is_empty() {
        return Ok(NyquistResult {
            frequency_callouts: Vec::new(),
            randles_fit: None,
        });
    }

    let sign = if cfg.negate_imag { -1.0 } else { 1.0 };
    let mut xs = Vec::with_capacity(z_real.len());
    let mut ys = Vec::with_capacity(z_real.len());
    let mut finite_indices = Vec::with_capacity(z_real.len());
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);

    let mut runs: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let (mut cur_x, mut cur_y) = (Vec::new(), Vec::new());

    for i in 0..z_real.len() {
        let xr = z_real[i];
        let yi = sign * z_imag[i];
        if xr.is_finite() && yi.is_finite() {
            xmin = xmin.min(xr);
            xmax = xmax.max(xr);
            ymin = ymin.min(yi);
            ymax = ymax.max(yi);
            xs.push(xr);
            ys.push(yi);
            finite_indices.push(i);
            cur_x.push(xr);
            cur_y.push(yi);
        } else if !cur_x.is_empty() {
            runs.push((std::mem::take(&mut cur_x), std::mem::take(&mut cur_y)));
        }
    }
    if !cur_x.is_empty() {
        runs.push((cur_x, cur_y));
    }

    if xs.is_empty() {
        return Ok(NyquistResult {
            frequency_callouts: Vec::new(),
            randles_fit: None,
        });
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);
    let font_size = sanitize_positive(cfg.label_fontsize, 8.0);

    // Emit crisp Nyquist curve + markers.
    let mut curve_label = cfg.label.clone();
    for (rx, ry) in runs {
        ax.series.push(make_marker_line_series(
            rx,
            ry,
            col,
            cfg.linewidth,
            LineStyle::Solid,
            cfg.marker,
            cfg.markersize,
            bg,
            0.75,
            alpha,
            curve_label.take(),
            base_z,
        ));
    }

    // Optional Randles semicircle fit overlay.
    let randles_fit = if cfg.fit_randles {
        let freq_subset: Option<Vec<f64>> =
            frequencies.map(|fs| finite_indices.iter().map(|&idx| fs[idx]).collect());
        let fit =
            fit_randles_semicircle(&xs, &ys, freq_subset.as_deref(), cfg.randles_fit_max_z_real);
        if let Some(rf) = fit {
            let fit_col = cfg.fit_color.unwrap_or_else(|| {
                if is_dark_theme(theme) {
                    FIT_ACCENT_DARK
                } else {
                    FIT_ACCENT_LIGHT
                }
            });
            const N_ARC: usize = 128;
            let mut fx = Vec::with_capacity(N_ARC + 1);
            let mut fy = Vec::with_capacity(N_ARC + 1);
            for k in 0..=N_ARC {
                let theta = PI * (1.0 - (k as f64) / (N_ARC as f64));
                fx.push(rf.center_x + rf.radius * theta.cos());
                fy.push(rf.radius * theta.sin());
            }
            ax.series.push(make_line_series(
                fx,
                fy,
                fit_col,
                (cfg.linewidth * 0.95).max(1.2),
                LineStyle::Dashed,
                0.90,
                Some("Randles fit".to_string()),
                base_z + 1,
            ));
            if cfg.show_fit_badge {
                let unit_str = if unit.is_empty() {
                    String::new()
                } else {
                    format!(" {unit}")
                };
                let mut badge = format!(
                    "$R_{{\\mathrm{{s}}}} = ${}{unit_str}\n$R_{{\\mathrm{{ct}}}} = ${}{unit_str}",
                    format_trimmed(rf.r_s, 2),
                    format_trimmed(rf.r_ct, 2)
                );
                if let Some(c) = rf.c_dl {
                    let (c_val, c_unit) = if c >= 1e-3 {
                        (c * 1e3, "mF")
                    } else if c >= 1e-6 {
                        (c * 1e6, "$\\mu$F")
                    } else if c >= 1e-9 {
                        (c * 1e9, "nF")
                    } else {
                        (c * 1e12, "pF")
                    };
                    badge.push_str(&format!(
                        "\n$C_{{\\mathrm{{dl}}}} = ${} {c_unit}",
                        format_trimmed(c_val, 2)
                    ));
                }
                badge.push_str(&format!("\n$R^2 = {:.4}$", rf.r_squared));
                ax.annotations.push(make_badge_annotation(
                    badge,
                    0.04,
                    0.95,
                    TextAlign::Left,
                    TextVAlign::Top,
                    font_size,
                    theme,
                ));
            }
        }
        fit
    } else {
        None
    };

    // Decade-spaced frequency callout labels.
    let mut frequency_callouts: Vec<FrequencyCallout> = Vec::new();
    if cfg.annotate_frequencies
        && cfg.max_frequency_labels > 0
        && let Some(freqs) = frequencies
    {
        let valid_f: Vec<(usize, f64, f64, f64)> = finite_indices
            .iter()
            .filter_map(|&idx| {
                let f = freqs[idx];
                (f.is_finite() && f > 0.0).then_some((idx, f, z_real[idx], sign * z_imag[idx]))
            })
            .collect();

        if !valid_f.is_empty() {
            let (mut min_log, mut max_log) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(_, f, _, _) in &valid_f {
                let lf = f.log10();
                min_log = min_log.min(lf);
                max_log = max_log.max(lf);
            }
            let (d_min, d_max) = (min_log.floor() as i32, max_log.ceil() as i32);
            let step = ((d_max - d_min + 1).max(1) as usize)
                .div_ceil(cfg.max_frequency_labels)
                .max(1) as i32;
            let tol = cfg.frequency_decade_tolerance.max(0.05);

            let x_span = (xmax - xmin).max(1e-12);
            let raw_y_span = ymax - ymin;
            let y_span = if raw_y_span > 1e-12 * x_span {
                raw_y_span
            } else {
                x_span
            };
            let off = 0.045 * y_span.min(x_span);
            let cx_ref = randles_fit.map_or(0.5 * (xmin + xmax), |rf| rf.center_x);
            let cy_ref = ymin.min(0.0);

            let mut used_indices: Vec<usize> = Vec::new();
            let (mut highlight_x, mut highlight_y) = (Vec::new(), Vec::new());
            let mut max_callout_y = ymax;

            let mut d = d_max;
            while d >= d_min {
                let target = d as f64;
                let mut best: Option<(usize, f64, f64, f64, f64)> = None;
                for &(idx, f, xr, yi) in &valid_f {
                    let dist = (f.log10() - target).abs();
                    if dist <= tol
                        && !used_indices.contains(&idx)
                        && best.is_none_or(|b| dist < b.4)
                    {
                        best = Some((idx, f, xr, yi, dist));
                    }
                }
                if let Some((idx, f, xr, yi, _)) = best {
                    used_indices.push(idx);
                    let lbl = format_frequency_hz(f);
                    highlight_x.push(xr);
                    highlight_y.push(yi);

                    let vx = xr - cx_ref;
                    let vy = (yi - cy_ref).max(0.15 * y_span);
                    let norm = vx.hypot(vy).max(1e-12);
                    let ox = xr + off * (vx / norm);
                    let oy = yi + off * (vy / norm);
                    max_callout_y = max_callout_y.max(oy);
                    let align = if vx < -0.15 * x_span {
                        TextAlign::Right
                    } else if vx > 0.15 * x_span {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };

                    ax.annotations.push(make_annotation(
                        lbl.clone(),
                        (ox, oy),
                        theme.label_color,
                        font_size,
                        align,
                        TextVAlign::Bottom,
                        FontWeight::Normal,
                        false,
                    ));
                    frequency_callouts.push(FrequencyCallout {
                        index: idx,
                        frequency_hz: f,
                        z_real: xr,
                        neg_z_imag: yi,
                        label: lbl,
                    });
                }
                d -= step;
            }

            if !frequency_callouts.is_empty() && ax.config.ylim.is_none() && raw_y_span > 1e-12 {
                let needed_above = (max_callout_y - ymax).max(0.0) + 0.12 * raw_y_span;
                let needed_margin = (needed_above / raw_y_span).clamp(0.05, 0.35);
                if needed_margin > ax.config.margin_y.unwrap_or(0.0) {
                    ax.config.margin_y = Some(needed_margin);
                }
            }

            if !highlight_x.is_empty() {
                let nh = highlight_x.len();
                let ms_area = ((cfg.markersize + 2.0).max(5.5)).powi(2);
                ax.series.push(make_scatter_series(
                    highlight_x,
                    highlight_y,
                    vec![ms_area; nh],
                    bg,
                    MarkerShape::Circle,
                    Some(col),
                    1.5,
                    1.0,
                    None,
                    base_z + 2,
                ));
            }
        }
    }

    Ok(NyquistResult {
        frequency_callouts,
        randles_fit,
    })
}
