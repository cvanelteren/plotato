use super::super::clinical_and_struct::{
    bio_clean_pos, bio_no_spines, bio_push_hline, bio_push_line, bio_push_scatter, bio_push_text,
    bio_validate_pos,
};
use super::kaplan_meier::{
    KmCurve, chi2_survival, expand_post_step_band, kaplan_meier_estimate, make_badge_annotation,
    quadratic_form_pinv,
};
use crate::CoreError;
use crate::spec::{AxesSpec, SeriesSpec, StepMode};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};

/// Exact $k$-sample Mantel-Cox log-rank test comparing survival distributions across groups.
///
/// Returns `Some((chi2_statistic, p_value))` with $\mathrm{df} = k - 1$ (or effective
/// covariance rank if a stratum is degenerate), where $p = Q(\mathrm{df}/2, \chi^2/2)$
/// is evaluated via the regularized upper incomplete gamma function. Returns `None` if
/// fewer than 2 non-empty valid groups are supplied, slice lengths mismatch, any finite
/// time is negative, or there are no events with positive variance.
pub fn log_rank_test(groups: &[(&[f64], &[bool])]) -> Option<(f64, f64)> {
    let k = groups.len();
    if k < 2 {
        return None;
    }

    let mut obs: Vec<(f64, bool, usize)> = Vec::new();
    let mut n_risk = vec![0usize; k];
    for (g, &(times, events)) in groups.iter().enumerate() {
        if times.len() != events.len() {
            return None;
        }
        for (&t, &e) in times.iter().zip(events.iter()) {
            if !t.is_finite() {
                continue;
            }
            if t < 0.0 {
                return None;
            }
            obs.push((t, e, g));
            n_risk[g] += 1;
        }
    }

    let active_groups = n_risk.iter().filter(|&&n| n > 0).count();
    if active_groups < 2 || obs.is_empty() {
        return None;
    }

    obs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut u = vec![0.0_f64; k];
    let mut v = vec![vec![0.0_f64; k]; k];
    let mut d_group = vec![0usize; k];
    let mut c_group = vec![0usize; k];
    let mut total_events = 0usize;

    let mut idx = 0;
    while idx < obs.len() {
        let t = obs[idx].0;
        d_group.fill(0);
        c_group.fill(0);
        while idx < obs.len() && obs[idx].0 == t {
            let (_, ev, g) = obs[idx];
            if ev {
                d_group[g] += 1;
            } else {
                c_group[g] += 1;
            }
            idx += 1;
        }

        let d_tot: usize = d_group.iter().sum();
        let n_tot: usize = n_risk.iter().sum();
        if d_tot > 0 && n_tot > 0 {
            total_events += d_tot;
            let n_tot_f = n_tot as f64;
            let d_tot_f = d_tot as f64;

            for g in 0..k {
                let p_g = (n_risk[g] as f64) / n_tot_f;
                u[g] += (d_group[g] as f64) - d_tot_f * p_g;
            }

            if n_tot > 1 {
                let factor = d_tot_f * ((n_tot - d_tot) as f64) / ((n_tot - 1) as f64);
                for g in 0..k {
                    let p_g = (n_risk[g] as f64) / n_tot_f;
                    v[g][g] += factor * p_g * (1.0 - p_g);
                    for h in (g + 1)..k {
                        let p_h = (n_risk[h] as f64) / n_tot_f;
                        let cov = -factor * p_g * p_h;
                        v[g][h] += cov;
                        v[h][g] += cov;
                    }
                }
            }
        }

        for g in 0..k {
            n_risk[g] = n_risk[g].saturating_sub(d_group[g] + c_group[g]);
        }
    }

    if total_events == 0 {
        return None;
    }

    let (chi2, df) = if k == 2 {
        let var = v[0][0];
        if !var.is_finite() || var <= 1e-15 {
            return None;
        }
        ((u[0] * u[0]) / var, 1usize)
    } else {
        // Route k >= 3 directly through symmetric Jacobi pseudoinverse so rank-deficient
        // covariance matrices (e.g. empty or pre-censored strata) always use exact rank
        // and remain strictly invariant under group permutations.
        quadratic_form_pinv(&v, &u)?
    };

    if !chi2.is_finite() || df == 0 {
        return None;
    }
    let pval = chi2_survival(chi2, df);
    if !pval.is_finite() {
        return None;
    }
    Some((chi2, pval))
}

/// Count the number of subjects still at risk (`time >= eval_time`) at each evaluation time.
///
/// Non-finite observation times are excluded; non-finite evaluation times yield `0`.
pub fn number_at_risk(times: &[f64], eval_times: &[f64]) -> Vec<usize> {
    let mut sorted: Vec<f64> = times.iter().copied().filter(|t| t.is_finite()).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let total = sorted.len();

    eval_times
        .iter()
        .map(|&t| {
            if !t.is_finite() {
                0
            } else {
                let before = sorted.partition_point(|&x| x < t);
                total - before
            }
        })
        .collect()
}

/// Input cohort for [`apply_kaplan_meier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmGroupInput {
    pub label: String,
    pub times: Vec<f64>,
    pub events: Vec<bool>,
    pub color: Option<Color>,
}

impl KmGroupInput {
    /// Construct a survival group with automatic theme color assignment.
    pub fn new(label: impl Into<String>, times: Vec<f64>, events: Vec<bool>) -> Self {
        Self {
            label: label.into(),
            times,
            events,
            color: None,
        }
    }

    /// Override the stroke/band color for this survival group.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }
}

/// Visual and statistical configuration for [`apply_kaplan_meier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmConfig {
    /// Significance level for pointwise Greenwood log-log CI (default `0.05` for 95% CI).
    pub alpha_ci: f64,
    /// Draw post-step shaded confidence bands (default `true`).
    pub show_ci: bool,
    /// Confidence band opacity in `[0.0, 1.0]` (default `0.18`).
    pub ci_alpha: f32,
    /// Draw `+` censoring tick markers along each survival curve (default `true`).
    pub show_censors: bool,
    /// Marker area in `pt^2` for `+` censoring ticks (default `28.0`).
    pub censor_size: f64,
    /// Draw dashed median survival drop lines from $S(t) = 0.5$ to the time axis (default `true`).
    pub show_median: bool,
    /// Draw Mantel-Cox log-rank $p$-value badge when 2 or more groups are plotted (default `true`).
    pub show_pvalue: bool,
    /// Survival step-curve linewidth in pt (default `2.0`).
    pub linewidth: f64,
    /// Font size in pt for the log-rank $p$-value badge (default `8.5`).
    pub fontsize: f64,
    /// Optional base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for KmConfig {
    fn default() -> Self {
        Self {
            alpha_ci: 0.05,
            show_ci: true,
            ci_alpha: 0.18,
            show_censors: true,
            censor_size: 28.0,
            show_median: true,
            show_pvalue: true,
            linewidth: 2.0,
            fontsize: 8.5,
            zorder: None,
        }
    }
}

/// Summary statistics and resolved colors returned by [`apply_kaplan_meier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KmSummary {
    pub curves: Vec<KmCurve>,
    pub log_rank_chi2: Option<f64>,
    pub log_rank_pvalue: Option<f64>,
    pub group_colors: Vec<Color>,
}

fn format_pvalue_badge(chi2: f64, pval: f64) -> String {
    if pval < 1e-4 {
        format!("Log-rank $p$ < 0.0001\n$\\chi^2$ = {chi2:.2}")
    } else if pval < 0.01 {
        format!("Log-rank $p$ = {pval:.4}\n$\\chi^2$ = {chi2:.2}")
    } else {
        format!("Log-rank $p$ = {pval:.3}\n$\\chi^2$ = {chi2:.2}")
    }
}

/// Emit Kaplan-Meier survival curves, post-step Greenwood confidence bands, `+` censoring
/// ticks, optional median survival drop lines, and an optional log-rank $p$-value badge
/// into `ax`.
pub fn apply_kaplan_meier(
    ax: &mut AxesSpec,
    groups: &[KmGroupInput],
    cfg: &KmConfig,
    theme: &Theme,
) -> Result<KmSummary, CoreError> {
    if groups.is_empty() {
        return Err(CoreError::InvalidSpec(
            "apply_kaplan_meier: at least one survival group is required".to_string(),
        ));
    }
    bio_validate_pos("apply_kaplan_meier", "linewidth", cfg.linewidth)?;
    bio_validate_pos("apply_kaplan_meier", "censor_size", cfg.censor_size)?;

    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();
    let z_base = cfg.zorder.unwrap_or(4);
    let ci_alpha = if cfg.ci_alpha.is_finite() {
        cfg.ci_alpha.clamp(0.0, 1.0)
    } else {
        0.18
    };
    let fontsize = bio_clean_pos(cfg.fontsize, 8.5);

    let mut curves = Vec::with_capacity(groups.len());
    let mut group_colors = Vec::with_capacity(groups.len());
    let mut max_time = 0.0_f64;
    let mut max_median: Option<f64> = None;

    for (i, grp) in groups.iter().enumerate() {
        let curve = kaplan_meier_estimate(&grp.times, &grp.events, cfg.alpha_ci)?;
        if let Some(&last_t) = curve.times.last()
            && last_t.is_finite()
        {
            max_time = max_time.max(last_t);
        }
        if let Some(med) = curve.median_survival {
            max_median = Some(max_median.map_or(med, |cur| cur.max(med)));
        }
        group_colors.push(grp.color.unwrap_or_else(|| cycle.color_at(i)));
        curves.push(curve);
    }

    // 1. Optional shared horizontal reference segment at S(t) = 0.5 up to the largest median.
    if cfg.show_median
        && let Some(med_hi) = max_median
    {
        bio_push_line(
            ax,
            vec![0.0, med_hi],
            vec![0.5, 0.5],
            theme.axes_edgecolor,
            0.9,
            LineStyle::Dashed,
            0.50,
            None,
            StepMode::None,
            z_base + 1,
        );
    }

    // 2. Per-group CI band, median drop line, survival step curve, and censoring ticks.
    for (i, (grp, curve)) in groups.iter().zip(curves.iter()).enumerate() {
        let color = group_colors[i];

        if cfg.show_ci && curve.times.len() >= 2 {
            let (bx, blo, bhi) = expand_post_step_band(&curve.times, &curve.ci_low, &curve.ci_high);
            if bx.len() >= 2 {
                ax.series.push(SeriesSpec::FillBetween {
                    x: bx,
                    y1: blo,
                    y2: bhi,
                    color,
                    alpha: ci_alpha,
                    edgecolor: None,
                    edgewidth: 0.0,
                    label: None,
                    hatch: HatchPattern::None,
                    zorder: z_base,
                });
            }
        }

        if cfg.show_median
            && let Some(med) = curve.median_survival
        {
            bio_push_line(
                ax,
                vec![med, med],
                vec![0.5, 0.0],
                color,
                1.0,
                LineStyle::Dashed,
                0.72,
                None,
                StepMode::None,
                z_base + 1,
            );
        }

        let lbl = (!grp.label.trim().is_empty()).then(|| grp.label.clone());
        bio_push_line(
            ax,
            curve.times.clone(),
            curve.survival.clone(),
            color,
            cfg.linewidth,
            LineStyle::Solid,
            1.0,
            lbl,
            StepMode::Post,
            z_base + 2,
        );

        if cfg.show_censors && !curve.censored_times.is_empty() {
            bio_push_scatter(
                ax,
                curve.censored_times.clone(),
                curve.censored_survival.clone(),
                cfg.censor_size,
                color,
                MarkerShape::Plus,
                Some(color),
                (cfg.linewidth * 0.75).max(1.0),
                1.0,
                None,
                z_base + 4,
            );
        }
    }

    // 3. Log-rank test & badge when >= 2 groups.
    let (log_rank_chi2, log_rank_pvalue) = if groups.len() >= 2 {
        let group_slices: Vec<(&[f64], &[bool])> = groups
            .iter()
            .map(|g| (g.times.as_slice(), g.events.as_slice()))
            .collect();
        match log_rank_test(&group_slices) {
            Some((chi2, pval)) => {
                if cfg.show_pvalue {
                    let badge = format_pvalue_badge(chi2, pval);
                    ax.annotations.push(make_badge_annotation(
                        badge,
                        (0.04, 0.06),
                        TextAlign::Left,
                        TextVAlign::Bottom,
                        fontsize,
                        ax,
                        theme,
                    ));
                }
                (Some(chi2), Some(pval))
            }
            None => (None, None),
        }
    } else {
        (None, None)
    };

    // 4. Clean axis defaults without overwriting caller overrides.
    ax.config.ylim.get_or_insert((-0.02, 1.04));
    if max_time > 0.0 {
        ax.config.xlim.get_or_insert((0.0, max_time * 1.04));
    }
    ax.config
        .xlabel
        .get_or_insert_with(|| "Time ($t$)".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Survival probability ($S(t)$)".to_string());

    Ok(KmSummary {
        curves,
        log_rank_chi2,
        log_rank_pvalue,
        group_colors,
    })
}

/// Populate a clean aligned bottom risk-table panel matching the Kaplan-Meier time axis.
///
/// Each cohort is drawn as a horizontal row ordered top-to-bottom (`group_names[0]` at
/// the top row), with centered at-risk counts positioned at each finite `eval_times`
/// coordinate and tinted with the corresponding cohort color.
pub fn apply_risk_table(
    ax: &mut AxesSpec,
    group_names: &[String],
    eval_times: &[f64],
    counts: &[Vec<usize>],
    colors: &[Color],
    theme: &Theme,
) {
    let n_rows = group_names.len().min(counts.len());
    if n_rows == 0 || eval_times.is_empty() {
        return;
    }

    let (min_t, max_t) = eval_times
        .iter()
        .copied()
        .filter(|t| t.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
            (lo.min(t), hi.max(t))
        });
    if !min_t.is_finite() || !max_t.is_finite() {
        return;
    }

    let font_size = theme.tick_label_size.max(7.5);
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();

    for (row_idx, row_counts) in counts.iter().take(n_rows).enumerate() {
        let y_row = (n_rows - 1 - row_idx) as f64;
        let row_color = colors
            .get(row_idx)
            .copied()
            .unwrap_or_else(|| cycle.color_at(row_idx));
        for (col_idx, &t) in eval_times.iter().enumerate() {
            if !t.is_finite() {
                continue;
            }
            if let Some(&n_at_risk) = row_counts.get(col_idx) {
                bio_push_text(
                    ax,
                    n_at_risk.to_string(),
                    t,
                    y_row,
                    row_color,
                    font_size,
                    TextAlign::Center,
                    TextVAlign::Center,
                    FontWeight::Medium,
                    0.0,
                );
            }
        }
    }

    // Subtle top rule separating the risk table from the main KM panel.
    bio_push_hline(
        ax,
        (n_rows as f64) - 0.45,
        theme.axes_edgecolor,
        0.6,
        LineStyle::Solid,
        0.25,
        1,
    );

    ax.config.ylim = Some((-0.6, (n_rows as f64) - 0.4));
    if ax.config.xlim.is_none() {
        if min_t >= 0.0 && max_t > 0.0 {
            ax.config.xlim = Some((0.0, max_t * 1.04));
        } else if (max_t - min_t).abs() > 1e-12 {
            let pad = 0.04 * (max_t - min_t);
            ax.config.xlim = Some((min_t - pad, max_t + pad));
        }
    }
    ax.config.yticks = Some((0..n_rows).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(group_names.iter().take(n_rows).rev().cloned().collect());
    ax.config.xticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config.xtick_len_pt = Some(0.0);
    ax.config.ytick_len_pt = Some(0.0);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.minor_ticks_x = Some(false);
    ax.config.minor_ticks_y = Some(false);
    ax.config.spines = Some(bio_no_spines());
    if ax.config.ltitle.is_none() && ax.config.title.is_none() {
        ax.config.ltitle = Some("Number at risk".to_string());
    }
}

// ===========================================================================
