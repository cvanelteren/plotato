//! NMR spectra with integrals and multiplet trees.

use super::*;

// ---------------------------------------------------------------------------
// 2. NMR Spectrum
// ---------------------------------------------------------------------------

/// An integration region `(lo_ppm, hi_ppm)` for an NMR spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrIntegralRegion {
    /// Lower chemical shift bound in ppm.
    pub lo_ppm: f64,
    /// Upper chemical shift bound in ppm.
    pub hi_ppm: f64,
    /// Optional explicit label (e.g. `"3H"`). When `None`, formats the normalized numeric integral.
    pub label: Option<String>,
}

impl NmrIntegralRegion {
    /// Construct an integration region between two chemical shifts in ppm.
    pub fn new(lo_ppm: f64, hi_ppm: f64) -> Self {
        Self {
            lo_ppm,
            hi_ppm,
            label: None,
        }
    }

    /// Attach a custom integral annotation label (e.g. `"2H"`).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

/// J-coupling multiplet splitting tree specification placed above an NMR multiplet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrMultipletTree {
    /// Center chemical shift of the multiplet in ppm.
    pub center_ppm: f64,
    /// Coupling constants in Hz (e.g. `[7.1, 7.1, 7.1]` for a quartet, `[15.2, 6.8]` for a dd).
    pub couplings_hz: Vec<f64>,
    /// Spectrometer operating frequency in MHz (e.g. `400.0` or `500.0`).
    pub spectrometer_mhz: f64,
    /// Optional annotation above the splitting tree (e.g. `"q, J = 7.1 Hz"`).
    pub label: Option<String>,
}

impl NmrMultipletTree {
    /// Construct a J-coupling multiplet tree.
    pub fn new(center_ppm: f64, couplings_hz: Vec<f64>, spectrometer_mhz: f64) -> Self {
        Self {
            center_ppm,
            couplings_hz,
            spectrometer_mhz,
            label: None,
        }
    }

    /// Attach a label above the splitting tree root.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

/// Configuration for [`apply_nmr_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrSpectrumConfig {
    /// Spectrum trace color (defaults to publication navy `#1b365d`).
    pub color: Option<Color>,
    /// Spectrum trace linewidth in pt (default `1.1`).
    pub linewidth: f64,
    /// Invert chemical-shift x-axis so high ppm is on the left (default `true`).
    pub invert_x: bool,
    /// Automatically pick and label prominent peaks (default `true`).
    pub auto_pick_peaks: bool,
    /// Minimum peak prominence in intensity units (`None` defaults to `0.05 * y_span`).
    pub peak_prominence: Option<f64>,
    /// Minimum horizontal spacing between picked peaks in ppm (`None` defaults to `0.02 * x_span`).
    pub peak_min_distance_ppm: Option<f64>,
    /// Maximum number of picked peak labels (default `12`).
    pub max_peaks: usize,
    /// Decimal places for peak ppm labels (default `2`).
    pub peak_label_decimals: usize,
    /// Font size in pt for peak ppm callouts (default `7.5`).
    pub peak_label_fontsize: f64,
    /// Color for peak callouts and leader lines (defaults to `theme.label_color`).
    pub peak_color: Option<Color>,
    /// Optional integration regions to draw as stepped cumulative curves.
    pub integrals: Vec<NmrIntegralRegion>,
    /// Optional reference raw area corresponding to `1.0` integral unit.
    /// When `None`, normalizes the smallest positive integral region to `1.0`.
    pub integral_reference_area: Option<f64>,
    /// Color for integration curves and integral labels (defaults to crimson `#c0392b`).
    pub integral_color: Option<Color>,
    /// Linewidth in pt for integration curves (default `1.2`).
    pub integral_linewidth: f64,
    /// Baseline elevation of integration curves as a fraction of `y_span` (default `0.08`).
    pub integral_y_offset_frac: f64,
    /// Maximum vertical rise of the largest integration curve as a fraction of `y_span` (default `0.30`).
    pub integral_height_frac: f64,
    /// Optional J-coupling multiplet trees drawn above specified multiplets.
    pub multiplets: Vec<NmrMultipletTree>,
    /// Color for J-coupling multiplet trees (defaults to steel blue `#2b6cb0`).
    pub multiplet_color: Option<Color>,
    /// Linewidth in pt for multiplet tree branches (default `0.9`).
    pub multiplet_linewidth: f64,
    /// Draw a subtle `y = 0` baseline reference line (default `true`).
    pub show_baseline: bool,
    /// Optional legend label for the spectrum line.
    pub label: Option<String>,
    /// Default x-axis label when `ax.config.xlabel` is `None`.
    pub xlabel: Option<String>,
    /// Default y-axis label when `ax.config.ylabel` is `None`.
    pub ylabel: Option<String>,
    /// Base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for NmrSpectrumConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.1,
            invert_x: true,
            auto_pick_peaks: true,
            peak_prominence: None,
            peak_min_distance_ppm: None,
            max_peaks: 12,
            peak_label_decimals: 2,
            peak_label_fontsize: 7.5,
            peak_color: None,
            integrals: Vec::new(),
            integral_reference_area: None,
            integral_color: None,
            integral_linewidth: 1.2,
            integral_y_offset_frac: 0.08,
            integral_height_frac: 0.30,
            multiplets: Vec::new(),
            multiplet_color: None,
            multiplet_linewidth: 0.9,
            show_baseline: true,
            label: None,
            xlabel: Some("Chemical shift ($\\delta$, ppm)".to_string()),
            ylabel: Some("Intensity (arb. units)".to_string()),
            zorder: None,
        }
    }
}

/// Summary of analytical outputs computed by [`apply_nmr_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrSpectrumResult {
    /// Original indices of detected peaks in the input `ppm` / `intensity` slices.
    pub peak_indices: Vec<usize>,
    /// Deconflicted x-positions (ppm) assigned to each peak label.
    pub peak_label_ppm: Vec<f64>,
    /// Computed integration results `(lo_ppm, hi_ppm, raw_area, normalized_value)`.
    pub integrals: Vec<(f64, f64, f64, f64)>,
}

/// Emit a publication-grade 1D NMR spectrum into `ax`.
///
/// Automatically inverts the chemical-shift x-axis (high ppm on left to 0 ppm on
/// right), plots the spectrum trace, optionally picks and labels prominent peaks
/// with deconflicted leader lines, overlays stepped cumulative integration curves
/// with normalized integral numbers, and draws optional J-coupling multiplet trees.
pub fn apply_nmr_spectrum(
    ax: &mut AxesSpec,
    ppm: &[f64],
    intensity: &[f64],
    cfg: &NmrSpectrumConfig,
    theme: &Theme,
) -> Result<NmrSpectrumResult, CoreError> {
    validate_same_len(
        "nmr_spectrum",
        "ppm",
        ppm.len(),
        "intensity",
        intensity.len(),
    )?;
    validate_positive_finite("nmr_spectrum linewidth", cfg.linewidth)?;
    validate_positive_finite("nmr_spectrum integral_linewidth", cfg.integral_linewidth)?;
    validate_positive_finite("nmr_spectrum multiplet_linewidth", cfg.multiplet_linewidth)?;

    ax.config.invert_x = cfg.invert_x;
    if ax.config.xlabel.is_none() {
        ax.config.xlabel = cfg.xlabel.clone();
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = cfg.ylabel.clone();
    }

    let Some((xmin, xmax, ymin, ymax)) = finite_bounds_xy(ppm, intensity) else {
        return Ok(NmrSpectrumResult {
            peak_indices: Vec::new(),
            peak_label_ppm: Vec::new(),
            integrals: Vec::new(),
        });
    };

    let x_span = (xmax - xmin).abs().max(1e-9);
    let y_span = (ymax - ymin).abs().max(1e-9);
    let base_z = cfg.zorder.unwrap_or(4);
    let spec_color = cfg.color.unwrap_or(DEFAULT_NMR_COLOR);
    let peak_color = cfg.peak_color.unwrap_or(theme.label_color);
    let integral_color = cfg.integral_color.unwrap_or(DEFAULT_INTEGRAL_COLOR);
    let multiplet_color = cfg.multiplet_color.unwrap_or(DEFAULT_MULTIPLET_COLOR);
    let fs = sanitize_positive(cfg.peak_label_fontsize, 7.5);

    // 1. Optional subtle y = 0 baseline.
    if cfg.show_baseline && ymin <= 0.05 * y_span {
        ax.patches.push(make_hline(
            0.0,
            theme.axes_edgecolor,
            0.6,
            LineStyle::Solid,
            0.45,
            base_z - 1,
        ));
    }

    // 2. Crisp spectrum line.
    ax.series.push(make_line_series(
        ppm.to_vec(),
        intensity.to_vec(),
        spec_color,
        cfg.linewidth,
        LineStyle::Solid,
        1.0,
        cfg.label.clone(),
        base_z,
    ));

    let (mut top_y, mut bottom_y) = (ymax, ymin);
    let (eff_xmin, eff_xmax) = effective_x_bounds(ax, xmin, xmax);
    let eff_x_span = (eff_xmax - eff_xmin).abs().max(1e-9);
    let peak_label_h = 0.075 * (fs / 7.5).clamp(0.7, 2.2) * y_span;

    // 3. Peak picking + 1D label deconfliction + leader lines.
    let mut peak_indices = Vec::new();
    let mut peak_label_ppm = Vec::new();
    let mut peak_label_extents: Vec<(f64, f64, f64)> = Vec::new();
    let mut used_peak_min_sep = estimate_label_min_sep(eff_x_span, fs, 4);
    if cfg.auto_pick_peaks && cfg.max_peaks > 0 {
        let prom = cfg
            .peak_prominence
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.05 * y_span);
        let min_dx = cfg
            .peak_min_distance_ppm
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.02 * x_span);
        peak_indices = pick_peaks(ppm, intensity, prom, min_dx, cfg.max_peaks);

        if !peak_indices.is_empty() {
            let prec = cfg.peak_label_decimals.min(6);
            let labels: Vec<String> = peak_indices
                .iter()
                .map(|&i| format!("{:.prec$}", ppm[i]))
                .collect();
            let (placed, sep, extents) = emit_peak_leader_callouts(
                ax,
                ppm,
                intensity,
                &peak_indices,
                labels,
                min_dx,
                eff_xmin,
                eff_xmax,
                y_span,
                fs,
                peak_label_h,
                1.0,
                0.115,
                peak_color,
                base_z + 1,
            );
            for &(_, _, y_top) in &extents {
                top_y = top_y.max(y_top + 0.015 * y_span);
            }
            peak_label_ppm = placed;
            used_peak_min_sep = sep;
            peak_label_extents = extents;
        }
    }

    // 4. Stepped cumulative integration curves over specified (lo_ppm, hi_ppm) regions.
    let mut integral_results = Vec::new();
    if !cfg.integrals.is_empty() {
        // Build finite points sorted by descending ppm (left-to-right on inverted NMR axis).
        let mut sorted_pts: Vec<(f64, f64)> = ppm
            .iter()
            .zip(intensity.iter())
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|(&x, &y)| (x, y))
            .collect();
        sorted_pts.sort_by(|a, b| b.0.total_cmp(&a.0));

        struct RawIntegral {
            lo: f64,
            hi: f64,
            xs: Vec<f64>,
            cum: Vec<f64>,
            area: f64,
            label: Option<String>,
        }

        let mut computed: Vec<RawIntegral> = Vec::new();
        for reg in &cfg.integrals {
            if !reg.lo_ppm.is_finite() || !reg.hi_ppm.is_finite() {
                continue;
            }
            let (lo, hi) = if reg.lo_ppm <= reg.hi_ppm {
                (reg.lo_ppm, reg.hi_ppm)
            } else {
                (reg.hi_ppm, reg.lo_ppm)
            };
            if (hi - lo) <= 1e-12 {
                continue;
            }

            let region_pts: Vec<(f64, f64)> = sorted_pts
                .iter()
                .copied()
                .filter(|&(x, _)| x >= lo && x <= hi)
                .collect();
            if region_pts.len() < 2 {
                continue;
            }

            let mut xs = Vec::with_capacity(region_pts.len());
            let mut cum = Vec::with_capacity(region_pts.len());
            let mut acc = 0.0_f64;
            xs.push(region_pts[0].0);
            cum.push(0.0);
            for w in region_pts.windows(2) {
                let dx = (w[0].0 - w[1].0).abs();
                acc += 0.5 * (w[0].1 + w[1].1) * dx;
                xs.push(w[1].0);
                cum.push(acc);
            }
            let area = acc.abs();
            computed.push(RawIntegral {
                lo,
                hi,
                xs,
                cum,
                area,
                label: reg.label.clone(),
            });
        }

        if !computed.is_empty() {
            let max_area = computed
                .iter()
                .map(|r| r.area)
                .fold(0.0_f64, f64::max)
                .max(1e-12);
            let min_pos_area = computed
                .iter()
                .map(|r| r.area)
                .filter(|&a| a > 1e-12)
                .fold(f64::INFINITY, f64::min);
            let ref_area = cfg
                .integral_reference_area
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or_else(|| {
                    if min_pos_area.is_finite() {
                        min_pos_area
                    } else {
                        max_area
                    }
                });

            let y_base = ymin.min(0.0) + cfg.integral_y_offset_frac.max(0.0) * y_span;
            let height_scale = (cfg.integral_height_frac.max(0.05) * y_span) / max_area;
            let tick_h = 0.018 * y_span;

            let mut int_x = Vec::new();
            let mut int_y = Vec::new();
            let mut label_y_bottom = ymin;

            for r in &computed {
                let norm_val = if ref_area > 0.0 {
                    r.area / ref_area
                } else {
                    0.0
                };
                integral_results.push((r.lo, r.hi, r.area, norm_val));

                // Start tick, stepped cumulative curve, and end tick.
                if let (Some(&x0), Some(&c0)) = (r.xs.first(), r.cum.first()) {
                    int_x.push(x0);
                    int_y.push(y_base + c0 * height_scale - tick_h);
                }
                for (&xv, &cv) in r.xs.iter().zip(r.cum.iter()) {
                    int_x.push(xv);
                    int_y.push(y_base + cv * height_scale);
                    top_y = top_y.max(y_base + cv * height_scale + 0.05 * y_span);
                }
                if let (Some(&x_last), Some(&c_last)) = (r.xs.last(), r.cum.last()) {
                    int_x.push(x_last);
                    int_y.push(y_base + c_last * height_scale + tick_h);
                }
                int_x.push(f64::NAN);
                int_y.push(f64::NAN);

                let text = r.label.clone().unwrap_or_else(|| format!("{norm_val:.2}"));
                let y_lbl = ymin.min(0.0) - 0.04 * y_span;
                label_y_bottom = label_y_bottom.min(y_lbl - 0.06 * y_span);
                ax.annotations.push(make_annotation(
                    text,
                    (0.5 * (r.lo + r.hi), y_lbl),
                    integral_color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Top,
                    FontWeight::Medium,
                    false,
                ));
            }

            bottom_y = bottom_y.min(label_y_bottom);
            ax.series.push(make_line_series(
                int_x,
                int_y,
                integral_color,
                cfg.integral_linewidth,
                LineStyle::Solid,
                0.92,
                Some("Integral".to_string()),
                base_z + 2,
            ));
        }
    }

    // 5. Optional J-coupling multiplet trees.
    if !cfg.multiplets.is_empty() {
        let mut tree_x = Vec::new();
        let mut tree_y = Vec::new();

        for mp in &cfg.multiplets {
            if !mp.center_ppm.is_finite()
                || !mp.spectrometer_mhz.is_finite()
                || mp.spectrometer_mhz <= 0.0
            {
                continue;
            }

            let couplings_ppm: Vec<f64> = mp
                .couplings_hz
                .iter()
                .copied()
                .filter(|&j| j.is_finite() && j > 0.0)
                .take(MAX_MULTIPLET_DEPTH)
                .map(|j| j / mp.spectrometer_mhz)
                .collect();

            let half_width_ppm: f64 = 0.5 * couplings_ppm.iter().sum::<f64>();
            let search_pad = (half_width_ppm * 1.5).max(0.015 * x_span);
            let local_max_y = ppm
                .iter()
                .zip(intensity.iter())
                .filter(|(x, y)| {
                    x.is_finite() && y.is_finite() && (*x - mp.center_ppm).abs() <= search_pad
                })
                .map(|(_, &y)| y)
                .fold(ymin, f64::max);

            let n_levels = couplings_ppm.len();
            let leaf_drop = 0.035 * y_span;
            let level_step = 0.065 * y_span;
            let base_tree_bottom = local_max_y + 0.14 * y_span;
            let peak_check_pad = (half_width_ppm + 0.6 * used_peak_min_sep).max(search_pad);
            let nearby_peak_top = peak_label_extents
                .iter()
                .filter(|&&(px, lx, _)| {
                    (px - mp.center_ppm).abs() <= peak_check_pad
                        || (lx - mp.center_ppm).abs() <= peak_check_pad
                })
                .map(|&(_, _, y_top)| y_top)
                .fold(f64::NEG_INFINITY, f64::max);
            let tree_bottom = if nearby_peak_top.is_finite() {
                base_tree_bottom.max(nearby_peak_top + leaf_drop + 0.025 * y_span)
            } else {
                base_tree_bottom
            };
            let tree_top = tree_bottom + (n_levels.max(1) as f64) * level_step;

            let mut nodes = vec![mp.center_ppm];
            if couplings_ppm.is_empty() {
                // Singlet stem
                tree_x.extend_from_slice(&[mp.center_ppm, mp.center_ppm, f64::NAN]);
                tree_y.extend_from_slice(&[tree_top, tree_bottom - leaf_drop, f64::NAN]);
            } else {
                for (lvl, &j_ppm) in couplings_ppm.iter().enumerate() {
                    let y_parent = tree_top - (lvl as f64) * level_step;
                    let y_child = y_parent - level_step;
                    let mut next_nodes = Vec::with_capacity(nodes.len() * 2);
                    for &cx in &nodes {
                        let left = cx - 0.5 * j_ppm;
                        let right = cx + 0.5 * j_ppm;
                        tree_x.extend_from_slice(&[left, cx, right, f64::NAN]);
                        tree_y.extend_from_slice(&[y_child, y_parent, y_child, f64::NAN]);
                        next_nodes.push(left);
                        next_nodes.push(right);
                    }
                    nodes = next_nodes;
                }
                // Short vertical drops at leaf positions down toward multiplet peaks.
                for &lx in &nodes {
                    tree_x.extend_from_slice(&[lx, lx, f64::NAN]);
                    tree_y.extend_from_slice(&[tree_bottom, tree_bottom - leaf_drop, f64::NAN]);
                }
            }

            if let Some(lbl) = trimmed_non_empty(mp.label.as_deref()) {
                let y_lbl = tree_top + 0.02 * y_span;
                ax.annotations.push(make_annotation(
                    lbl.to_string(),
                    (mp.center_ppm, y_lbl),
                    multiplet_color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                    FontWeight::Medium,
                    false,
                ));
                top_y = top_y.max(y_lbl + peak_label_h + 0.015 * y_span);
            } else {
                top_y = top_y.max(tree_top + 0.06 * y_span);
            }
        }

        if !tree_x.is_empty() {
            ax.series.push(make_line_series(
                tree_x,
                tree_y,
                multiplet_color,
                cfg.multiplet_linewidth,
                LineStyle::Solid,
                0.9,
                None,
                base_z + 3,
            ));
        }
    }

    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((bottom_y - 0.04 * y_span, top_y + 0.04 * y_span));
    }

    Ok(NmrSpectrumResult {
        peak_indices,
        peak_label_ppm,
        integrals: integral_results,
    })
}
