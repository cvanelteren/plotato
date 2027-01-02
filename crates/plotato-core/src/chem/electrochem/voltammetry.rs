//! Cyclic voltammetry sweeps, peaks, and plots.

use super::*;

// ===========================================================================
// 1. Cyclic Voltammetry (CV)
// ===========================================================================

/// Plotting convention for cyclic voltammetry ([`apply_cyclic_voltammetry`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CvConvention {
    /// **IUPAC convention** (default): positive potential to the right (`invert_x = false`),
    /// oxidative / anodic current plotted positive upward (`invert_y = false`; input current
    /// values are negated on display when `cathodic_positive = true`).
    #[default]
    Iupac,
    /// **US (polarographic) convention**: negative potential to the right (`invert_x = true`),
    /// reductive / cathodic current plotted positive upward (`invert_y = false`; IUPAC-signed
    /// input current values are negated on display so cathodic current is positive upward and
    /// anodic current is negative downward).
    Us,
}

impl CvConvention {
    /// Parse a CV convention from a user-friendly string (`"iupac"` or `"us"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "iupac" | "european" | "eu" => Ok(Self::Iupac),
            "us" | "usa" | "polarographic" | "american" => Ok(Self::Us),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid CV convention {other:?}; expected 'iupac' or 'us'"
            ))),
        }
    }
}

/// Detected electrochemical peak on a cyclic voltammogram.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CvPeak {
    /// Peak potential ($E_{\mathrm{pa}}$ or $E_{\mathrm{pc}}$).
    pub potential: f64,
    /// Peak current ($I_{\mathrm{pa}}$ or $I_{\mathrm{pc}}$) in the input `current` array's
    /// sign convention (before any display sign negation applied for `CvConvention::Us` or
    /// `cathodic_positive`).
    pub current: f64,
    /// Index of the peak sample in the input arrays.
    pub index: usize,
}

/// Configuration for [`apply_cyclic_voltammetry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CyclicVoltammetryConfig {
    /// Axes convention (`Iupac` or `Us`, default [`CvConvention::Iupac`]).
    pub convention: CvConvention,
    /// Set to `true` only if the input `current` array already uses positive values for
    /// cathodic (reductive) current; default `false` assumes IUPAC-signed data
    /// (anodic/oxidative positive, cathodic/reductive negative).
    pub cathodic_positive: bool,
    /// Trace line and arrow color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.8`).
    pub linewidth: f64,
    /// Line opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the voltammogram trace.
    pub label: Option<String>,
    /// Number of evenly spaced directional scan arrows placed on each sweep
    /// (forward and reverse; default `2`).
    pub n_arrows_per_sweep: usize,
    /// Optional explicit normalized arc-length fractions in `(0.0, 1.0)` per sweep,
    /// overriding `n_arrows_per_sweep`.
    pub arrow_positions: Option<Vec<f64>>,
    /// Directional arrowhead size in pt (default `7.0`).
    pub arrow_size: f64,
    /// Detect and annotate anodic/cathodic peaks ($E_{\mathrm{pa}}, I_{\mathrm{pa}}$ and
    /// $E_{\mathrm{pc}}, I_{\mathrm{pc}}$) plus $\Delta E_{\mathrm{p}}$ and $E_{1/2}$
    /// (default `true`).
    pub annotate_peaks: bool,
    /// Draw a subtle dashed vertical line at $E_{1/2}$ when both peaks are detected
    /// (default `true`).
    pub show_e_half: bool,
    /// Draw a subtle horizontal zero-current baseline at $I = 0$ (default `true`).
    pub show_zero_line: bool,
    /// Show the summary badge with $\Delta E_{\mathrm{p}}$ and $E_{1/2}$ (default `true`).
    pub show_summary_badge: bool,
    /// Potential unit used in default axis label and annotations (default `"V"`).
    pub potential_unit: String,
    /// Current unit used in default axis label (default `"mA"`).
    pub current_unit: String,
    /// Optional reference electrode string appended to the default potential label
    /// (e.g. `Some("vs. Ag/AgCl")` -> `"Potential ($E$, V vs. Ag/AgCl)"`).
    pub reference_electrode: Option<String>,
    /// Font size in pt for peak callout labels and summary badge (default `8.0`).
    pub label_fontsize: f64,
    /// Optional base z-order.
    pub zorder: Option<i32>,
}

impl Default for CyclicVoltammetryConfig {
    fn default() -> Self {
        Self {
            convention: CvConvention::Iupac,
            cathodic_positive: false,
            color: None,
            linewidth: 1.8,
            alpha: 0.95,
            label: None,
            n_arrows_per_sweep: 2,
            arrow_positions: None,
            arrow_size: 7.0,
            annotate_peaks: true,
            show_e_half: true,
            show_zero_line: true,
            show_summary_badge: true,
            potential_unit: "V".to_string(),
            current_unit: "mA".to_string(),
            reference_electrode: None,
            label_fontsize: 8.0,
            zorder: None,
        }
    }
}

/// Summary metrics returned by [`apply_cyclic_voltammetry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CyclicVoltammetryResult {
    /// Detected anodic (oxidative) peak $(E_{\mathrm{pa}}, I_{\mathrm{pa}})$.
    pub anodic_peak: Option<CvPeak>,
    /// Detected cathodic (reductive) peak $(E_{\mathrm{pc}}, I_{\mathrm{pc}})$.
    pub cathodic_peak: Option<CvPeak>,
    /// Peak-to-peak separation $\Delta E_{\mathrm{p}} = |E_{\mathrm{pa}} - E_{\mathrm{pc}}|$.
    pub delta_ep: Option<f64>,
    /// Half-wave (formal) potential $E_{1/2} = \frac{1}{2}(E_{\mathrm{pa}} + E_{\mathrm{pc}})$.
    pub e_half: Option<f64>,
    /// Peak current magnitude ratio $|I_{\mathrm{pa}} / I_{\mathrm{pc}}|$ (when $I_{\mathrm{pc}} \ne 0$).
    pub peak_current_ratio: Option<f64>,
    /// Number of directional scan arrowheads emitted.
    pub arrows_emitted: usize,
    /// Convention applied to the axes.
    pub convention: CvConvention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SweepDir {
    /// Potential increasing ($\mathrm{d}E > 0$, oxidative scan).
    Oxidative,
    /// Potential decreasing ($\mathrm{d}E < 0$, reductive scan).
    Reductive,
}

struct CvSweep {
    dir: SweepDir,
    indices: Vec<usize>,
}

/// Split a contiguous slice of finite sample indices into forward/reverse sweeps
/// using hysteresis-protected potential reversal detection so tiny measurement noise
/// does not fragment the sweeps.
fn split_cv_sweeps(potential: &[f64], finite_run: &[usize], reversal_tol: f64) -> Vec<CvSweep> {
    if finite_run.len() < 2 {
        return Vec::new();
    }

    let mut sweeps: Vec<CvSweep> = Vec::new();
    let mut start_pos = 0usize;

    while start_pos + 1 < finite_run.len() {
        // Determine initial direction from the first meaningful displacement.
        let e0 = potential[finite_run[start_pos]];
        let mut dir: Option<SweepDir> = None;
        let mut pos = start_pos + 1;
        while pos < finite_run.len() {
            let de = potential[finite_run[pos]] - e0;
            if de.abs() > reversal_tol {
                dir = Some(if de > 0.0 {
                    SweepDir::Oxidative
                } else {
                    SweepDir::Reductive
                });
                break;
            }
            pos += 1;
        }
        let Some(cur_dir) = dir else {
            // Remaining segment has no change beyond reversal_tol; take net direction.
            let last_e = potential[finite_run[finite_run.len() - 1]];
            let fallback_dir = if last_e >= e0 {
                SweepDir::Oxidative
            } else {
                SweepDir::Reductive
            };
            sweeps.push(CvSweep {
                dir: fallback_dir,
                indices: finite_run[start_pos..].to_vec(),
            });
            break;
        };

        let dir_sign = match cur_dir {
            SweepDir::Oxidative => 1.0,
            SweepDir::Reductive => -1.0,
        };
        let mut ext_pos = start_pos;
        let mut ext_val = dir_sign * e0;
        let mut split_at: Option<usize> = None;

        for p in (start_pos + 1)..finite_run.len() {
            let v = dir_sign * potential[finite_run[p]];
            if v >= ext_val {
                ext_val = v;
                ext_pos = p;
            } else if (ext_val - v) > reversal_tol {
                split_at = Some(ext_pos);
                break;
            }
        }

        if let Some(turn_pos) = split_at {
            if turn_pos > start_pos {
                sweeps.push(CvSweep {
                    dir: cur_dir,
                    indices: finite_run[start_pos..=turn_pos].to_vec(),
                });
                start_pos = turn_pos;
            } else {
                // Degenerate reversal right at start; advance safely to avoid infinite loop.
                start_pos += 1;
            }
        } else {
            sweeps.push(CvSweep {
                dir: cur_dir,
                indices: finite_run[start_pos..].to_vec(),
            });
            break;
        }
    }

    sweeps
}

fn empty_cv_result(convention: CvConvention) -> CyclicVoltammetryResult {
    CyclicVoltammetryResult {
        anodic_peak: None,
        cathodic_peak: None,
        delta_ep: None,
        e_half: None,
        peak_current_ratio: None,
        arrows_emitted: 0,
        convention,
    }
}

/// Emit a cyclic voltammogram ($I$ vs $E$) into `ax`.
///
/// Plots the hysteresis loop, sets IUPAC or US axis orientation, places normalized
/// arc-length directional scan arrows along forward and reverse sweeps, detects and
/// annotates anodic ($E_{\mathrm{pa}}, I_{\mathrm{pa}}$) and cathodic
/// ($E_{\mathrm{pc}}, I_{\mathrm{pc}}$) peaks, and annotates $\Delta E_{\mathrm{p}}$
/// and $E_{1/2}$.
pub fn apply_cyclic_voltammetry(
    ax: &mut AxesSpec,
    potential: &[f64],
    current: &[f64],
    cfg: &CyclicVoltammetryConfig,
    theme: &Theme,
) -> Result<CyclicVoltammetryResult, CoreError> {
    validate_same_len(
        "cyclic voltammetry",
        "potential",
        potential.len(),
        "current",
        current.len(),
    )?;
    validate_positive_finite("cyclic voltammetry linewidth", cfg.linewidth)?;
    validate_non_negative_finite("cyclic voltammetry arrow_size", cfg.arrow_size)?;

    // Apply IUPAC vs US axis convention immediately so even empty plots reflect it.
    ax.config.invert_x = matches!(cfg.convention, CvConvention::Us);
    ax.config.invert_y = false;
    let flip_y = match cfg.convention {
        CvConvention::Iupac => cfg.cathodic_positive,
        CvConvention::Us => !cfg.cathodic_positive,
    };
    let plot_y_sign = if flip_y { -1.0 } else { 1.0 };

    // Default axis labels using math symbols in parentheses.
    if ax.config.xlabel.is_none() {
        let unit = cfg.potential_unit.trim();
        let ref_el = trimmed_non_empty(cfg.reference_electrode.as_deref());
        let lbl = match (unit.is_empty(), ref_el) {
            (false, Some(r)) => format!("Potential ($E$, {unit} {r})"),
            (false, None) => format!("Potential ($E$, {unit})"),
            (true, Some(r)) => format!("Potential ($E$, {r})"),
            (true, None) => "Potential ($E$)".to_string(),
        };
        ax.config.xlabel = Some(lbl);
    }
    set_unit_label(&mut ax.config.ylabel, "Current", "$I$", &cfg.current_unit);

    if potential.is_empty() {
        return Ok(empty_cv_result(cfg.convention));
    }

    let xscale = ax.config.xscale.clone();
    let yscale = ax.config.yscale.clone();

    // Partition into contiguous finite runs.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut cur_run: Vec<usize> = Vec::new();
    let (mut emin, mut emax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut imin, mut imax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut txmin, mut txmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut tymin, mut tymax) = (f64::INFINITY, f64::NEG_INFINITY);

    for i in 0..potential.len() {
        let e = potential[i];
        let curr = plot_y_sign * current[i];
        let tx = scale_forward(e, &xscale);
        let ty = scale_forward(curr, &yscale);
        if e.is_finite() && curr.is_finite() && tx.is_finite() && ty.is_finite() {
            emin = emin.min(e);
            emax = emax.max(e);
            imin = imin.min(curr);
            imax = imax.max(curr);
            txmin = txmin.min(tx);
            txmax = txmax.max(tx);
            tymin = tymin.min(ty);
            tymax = tymax.max(ty);
            cur_run.push(i);
        } else if !cur_run.is_empty() {
            runs.push(std::mem::take(&mut cur_run));
        }
    }
    if !cur_run.is_empty() {
        runs.push(cur_run);
    }

    if !emin.is_finite() || !imin.is_finite() {
        return Ok(empty_cv_result(cfg.convention));
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let dark = is_dark_theme(theme);
    let anodic_col = if dark {
        ANODIC_ACCENT_DARK
    } else {
        ANODIC_ACCENT_LIGHT
    };
    let cathodic_col = if dark {
        CATHODIC_ACCENT_DARK
    } else {
        CATHODIC_ACCENT_LIGHT
    };
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);
    let font_size = sanitize_positive(cfg.label_fontsize, 8.0);

    // Subtle zero-current baseline.
    if cfg.show_zero_line && imin <= 0.0 && imax >= 0.0 {
        ax.patches.push(make_hline(
            0.0,
            theme.axes_edgecolor,
            0.7,
            LineStyle::Dotted,
            0.45,
            base_z - 1,
        ));
    }

    // Emit hysteresis line segments.
    let mut trace_label = cfg.label.clone();
    for run in &runs {
        if run.len() < 2 {
            continue;
        }
        let sx: Vec<f64> = run.iter().map(|&i| potential[i]).collect();
        let sy: Vec<f64> = run.iter().map(|&i| plot_y_sign * current[i]).collect();
        ax.series.push(make_line_series(
            sx,
            sy,
            col,
            cfg.linewidth,
            LineStyle::Solid,
            alpha,
            trace_label.take(),
            base_z,
        ));
    }

    // Split runs into forward / reverse sweeps.
    let e_span = (emax - emin).max(1e-12);
    let i_span = (imax - imin).max(1e-12);
    let reversal_tol = 0.01 * e_span;
    let sweeps: Vec<CvSweep> = runs
        .iter()
        .flat_map(|run| split_cv_sweeps(potential, run, reversal_tol))
        .collect();

    // Place normalized arc-length directional scan arrows along each sweep.
    let fractions: Vec<f64> = if let Some(ref custom) = cfg.arrow_positions {
        custom
            .iter()
            .copied()
            .filter(|f| f.is_finite() && *f > 0.0 && *f < 1.0)
            .collect()
    } else if cfg.n_arrows_per_sweep > 0 {
        (1..=cfg.n_arrows_per_sweep)
            .map(|k| k as f64 / (cfg.n_arrows_per_sweep + 1) as f64)
            .collect()
    } else {
        Vec::new()
    };

    let tx_span = if (txmax - txmin) > 1e-12 {
        txmax - txmin
    } else {
        1.0
    };
    let ty_span = if (tymax - tymin) > 1e-12 {
        tymax - tymin
    } else {
        1.0
    };

    let mut arrows_emitted = 0usize;
    if !fractions.is_empty() && cfg.arrow_size > 0.0 {
        let arrow_color = col.with_alpha((col.a * alpha).clamp(0.0, 1.0));
        let head_len = cfg.arrow_size;
        let head_width = cfg.arrow_size * 0.72;

        for sweep in &sweeps {
            if sweep.indices.len() < 2 {
                continue;
            }
            let stx: Vec<f64> = sweep
                .indices
                .iter()
                .map(|&i| scale_forward(potential[i], &xscale))
                .collect();
            let sty: Vec<f64> = sweep
                .indices
                .iter()
                .map(|&i| scale_forward(plot_y_sign * current[i], &yscale))
                .collect();
            let mut cum = Vec::with_capacity(stx.len());
            cum.push(0.0);
            let mut seg_len = 0.0;
            for k in 1..stx.len() {
                seg_len += ((stx[k] - stx[k - 1]) / tx_span).hypot((sty[k] - sty[k - 1]) / ty_span);
                cum.push(seg_len);
            }
            if seg_len <= 1e-12 {
                continue;
            }

            for &frac in &fractions {
                let s_local = (frac * seg_len).clamp(0.0, seg_len);
                let ds = (0.005 * seg_len).max(1e-9);
                let s_minus = (s_local - ds).max(0.0);
                let s_plus = (s_local + ds).min(seg_len);
                if s_plus <= s_minus + 1e-15 {
                    continue;
                }
                let t_tail = interp_polyline(&stx, &sty, &cum, s_minus);
                let t_tip = interp_polyline(&stx, &sty, &cum, s_plus);
                let tail = (
                    scale_inverse(t_tail.0, &xscale),
                    scale_inverse(t_tail.1, &yscale),
                );
                let tip = (
                    scale_inverse(t_tip.0, &xscale),
                    scale_inverse(t_tip.1, &yscale),
                );
                if !tail.0.is_finite()
                    || !tail.1.is_finite()
                    || !tip.0.is_finite()
                    || !tip.1.is_finite()
                    || (tip.0 - tail.0).hypot(tip.1 - tail.1) <= 1e-15
                {
                    continue;
                }
                ax.patches.push(make_arrow(
                    tip,
                    tail,
                    arrow_color,
                    0.0,
                    head_len,
                    head_width,
                ));
                arrows_emitted += 1;
            }
        }
    }

    // Detect anodic and cathodic peaks.
    let anodic_sign = if cfg.cathodic_positive { -1.0 } else { 1.0 };
    let mut anodic_peak: Option<CvPeak> = None;
    let mut cathodic_peak: Option<CvPeak> = None;
    let update_peak = |slot: &mut Option<CvPeak>, best: &mut f64, score: f64, idx: usize| {
        if score > *best {
            *best = score;
            *slot = Some(CvPeak {
                potential: potential[idx],
                current: current[idx],
                index: idx,
            });
        }
    };

    if sweeps.is_empty() {
        // Degenerate fallback: require opposing current polarity so unipolar scans never invent peaks.
        let (mut best_a, mut best_c) = (0.0_f64, 0.0_f64);
        for run in &runs {
            for &idx in run {
                update_peak(
                    &mut anodic_peak,
                    &mut best_a,
                    anodic_sign * current[idx],
                    idx,
                );
                update_peak(
                    &mut cathodic_peak,
                    &mut best_c,
                    -anodic_sign * current[idx],
                    idx,
                );
            }
        }
    } else {
        let (mut best_a, mut best_c) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for sweep in &sweeps {
            for &idx in &sweep.indices {
                match sweep.dir {
                    SweepDir::Oxidative => {
                        update_peak(
                            &mut anodic_peak,
                            &mut best_a,
                            anodic_sign * current[idx],
                            idx,
                        );
                    }
                    SweepDir::Reductive => {
                        update_peak(
                            &mut cathodic_peak,
                            &mut best_c,
                            -anodic_sign * current[idx],
                            idx,
                        );
                    }
                }
            }
        }
    }

    let (delta_ep, e_half, peak_current_ratio) = match (anodic_peak, cathodic_peak) {
        (Some(a), Some(c)) => (
            Some((a.potential - c.potential).abs()),
            Some(0.5 * (a.potential + c.potential)),
            (c.current.abs() > 1e-15).then(|| (a.current / c.current).abs()),
        ),
        _ => (None, None, None),
    };

    // Emit peak markers, E_1/2 guide line, and annotations.
    if cfg.annotate_peaks {
        let anodic_visual_up = matches!(cfg.convention, CvConvention::Iupac);
        let dy_off = 0.055 * i_span;
        let pot_unit = cfg.potential_unit.trim();
        let unit_suffix = if pot_unit.is_empty() {
            String::new()
        } else {
            format!(" {pot_unit}")
        };

        for (peak_opt, pcol, visual_up, sub) in [
            (anodic_peak, anodic_col, anodic_visual_up, "pa"),
            (cathodic_peak, cathodic_col, !anodic_visual_up, "pc"),
        ] {
            if let Some(pk) = peak_opt {
                let plotted_y = plot_y_sign * pk.current;
                ax.series.push(make_scatter_series(
                    vec![pk.potential],
                    vec![plotted_y],
                    vec![38.0],
                    pcol,
                    MarkerShape::Circle,
                    Some(bg),
                    1.2,
                    1.0,
                    None,
                    base_z + 3,
                ));
                let (dy, valign) = if visual_up {
                    (dy_off, TextVAlign::Bottom)
                } else {
                    (-dy_off, TextVAlign::Top)
                };
                let lbl = format!(
                    "$E_{{\\mathrm{{{sub}}}}} = {}${unit_suffix}",
                    format_trimmed(pk.potential, 3)
                );
                ax.annotations.push(make_annotation(
                    lbl,
                    (pk.potential, plotted_y + dy),
                    pcol,
                    font_size,
                    TextAlign::Center,
                    valign,
                    FontWeight::Normal,
                    false,
                ));
            }
        }

        if cfg.show_e_half
            && let Some(eh) = e_half
        {
            ax.patches.push(PatchSpec::VLine {
                x: eh,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: theme.axes_edgecolor,
                linewidth: 0.9,
                linestyle: LineStyle::Dashed,
                alpha: 0.55,
                label: None,
                zorder: Some(base_z - 1),
                dash_pattern: None,
                dash_offset: None,
            });
        }

        if cfg.show_summary_badge
            && let (Some(dep), Some(eh)) = (delta_ep, e_half)
        {
            let conv_tag = match cfg.convention {
                CvConvention::Iupac => "IUPAC",
                CvConvention::Us => "US",
            };
            let dep_str = if pot_unit.eq_ignore_ascii_case("v") && dep < 1.0 {
                format!("{} mV", format_trimmed(dep * 1000.0, 1))
            } else {
                format!("{}{unit_suffix}", format_trimmed(dep, 3))
            };
            let badge = format!(
                "$\\Delta E_{{\\mathrm{{p}}}} = ${dep_str}\n$E_{{1/2}} = {}${unit_suffix}\n({conv_tag})",
                format_trimmed(eh, 3)
            );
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

    Ok(CyclicVoltammetryResult {
        anodic_peak,
        cathodic_peak,
        delta_ep,
        e_half,
        peak_current_ratio,
        arrows_emitted,
        convention: cfg.convention,
    })
}
