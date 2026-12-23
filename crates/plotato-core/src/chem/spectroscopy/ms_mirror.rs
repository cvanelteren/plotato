//! Mass-spectrum mirror plots and side labels.

use super::*;

/// Configuration for [`apply_ms_mirror`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsMirrorConfig {
    /// Peak matching tolerance in Daltons / `m/z` units (default `0.02`).
    pub mz_tolerance: f64,
    /// Stick color for matched query peaks pointing UP (defaults to `#1f77b4`).
    pub query_matched_color: Option<Color>,
    /// Muted stick color for unmatched query peaks (defaults to `#98b2c6`).
    pub query_unmatched_color: Option<Color>,
    /// Stick color for matched reference peaks pointing DOWN (defaults to `#d62728`).
    pub ref_matched_color: Option<Color>,
    /// Muted stick color for unmatched reference peaks (defaults to `#d8a3a3`).
    pub ref_unmatched_color: Option<Color>,
    /// Linewidth in pt for matched peak sticks (default `1.6`).
    pub matched_linewidth: f64,
    /// Linewidth in pt for unmatched peak sticks (default `1.0`).
    pub unmatched_linewidth: f64,
    /// Opacity for unmatched peak sticks (default `0.55`).
    pub unmatched_alpha: f32,
    /// Display the cosine similarity badge in the top-right corner (default `true`).
    pub show_cosine_badge: bool,
    /// Annotate prominent peak `m/z` values on both query and reference halves (default `true`).
    pub show_peak_labels: bool,
    /// Maximum number of `m/z` labels per half (default `8`).
    pub max_labels_per_side: usize,
    /// Minimum normalized relative intensity (`0..=100`) required for peak labeling (default `10.0`).
    pub min_label_rel_intensity: f64,
    /// Decimal places for `m/z` peak labels (default `2`).
    pub peak_label_decimals: usize,
    /// Font size in pt for peak and badge annotations (default `7.5`).
    pub peak_label_fontsize: f64,
    /// Optional neutral-loss / `m/z` delta callout arrows.
    pub neutral_losses: Vec<MsNeutralLoss>,
    /// Color for neutral-loss callout arrows and delta text (defaults to `#b86b00`).
    pub neutral_loss_color: Option<Color>,
    /// Legend label for matched query sticks.
    pub query_label: Option<String>,
    /// Legend label for matched reference sticks.
    pub ref_label: Option<String>,
    /// Legend label for unmatched sticks.
    pub unmatched_label: Option<String>,
    /// Default x-axis label when `ax.config.xlabel` is `None`.
    pub xlabel: Option<String>,
    /// Default y-axis label when `ax.config.ylabel` is `None`.
    pub ylabel: Option<String>,
    /// Base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for MsMirrorConfig {
    fn default() -> Self {
        Self {
            mz_tolerance: 0.02,
            query_matched_color: None,
            query_unmatched_color: None,
            ref_matched_color: None,
            ref_unmatched_color: None,
            matched_linewidth: 1.6,
            unmatched_linewidth: 1.0,
            unmatched_alpha: 0.55,
            show_cosine_badge: true,
            show_peak_labels: true,
            max_labels_per_side: 8,
            min_label_rel_intensity: 10.0,
            peak_label_decimals: 2,
            peak_label_fontsize: 7.5,
            neutral_losses: Vec::new(),
            neutral_loss_color: None,
            query_label: Some("Query (matched)".to_string()),
            ref_label: Some("Reference (matched)".to_string()),
            unmatched_label: Some("Unmatched".to_string()),
            xlabel: Some("Mass-to-charge ratio ($m/z$)".to_string()),
            ylabel: Some("Relative intensity (%)".to_string()),
            zorder: None,
        }
    }
}

/// Summary of analytical outputs computed by [`apply_ms_mirror`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsMirrorResult {
    /// Exact spectral cosine similarity in `[0.0, 1.0]`.
    pub cosine_similarity: f64,
    /// Matched peak pairs within `mz_tolerance`.
    pub matched_peaks: Vec<MsPeakMatch>,
    /// Number of finite positive query peaks plotted.
    pub n_query_peaks: usize,
    /// Number of finite positive reference peaks plotted.
    pub n_ref_peaks: usize,
}

struct MsSideSticks {
    match_x: Vec<f64>,
    match_y: Vec<f64>,
    unmatch_x: Vec<f64>,
    unmatch_y: Vec<f64>,
    norm_peaks: Vec<(f64, f64, bool)>,
}

fn build_ms_side_sticks(
    mz: &[f64],
    intensity: &[f64],
    matched_peaks: &[MsPeakMatch],
    is_query: bool,
    mz_bounds: &mut (f64, f64),
) -> MsSideSticks {
    let mut is_matched = vec![false; mz.len()];
    for m in matched_peaks {
        let (idx, target_mz) = if is_query {
            (m.query_idx, m.query_mz)
        } else {
            (m.ref_idx, m.ref_mz)
        };
        is_matched[idx] = true;
        for (i, &mv) in mz.iter().enumerate() {
            if mv == target_mz && intensity[i].is_finite() && intensity[i] > 0.0 {
                is_matched[i] = true;
            }
        }
    }

    let mut out = MsSideSticks {
        match_x: Vec::new(),
        match_y: Vec::new(),
        unmatch_x: Vec::new(),
        unmatch_y: Vec::new(),
        norm_peaks: Vec::new(),
    };
    let max_int = max_positive_finite(mz, intensity);
    if max_int <= 0.0 {
        return out;
    }
    let sign = if is_query { 1.0 } else { -1.0 };
    for i in 0..mz.len() {
        let (m, y) = (mz[i], intensity[i]);
        if !m.is_finite() || !y.is_finite() || y <= 0.0 {
            continue;
        }
        let rel = 100.0 * (y / max_int);
        mz_bounds.0 = mz_bounds.0.min(m);
        mz_bounds.1 = mz_bounds.1.max(m);
        out.norm_peaks.push((m, rel, is_matched[i]));
        let (sx, sy) = if is_matched[i] {
            (&mut out.match_x, &mut out.match_y)
        } else {
            (&mut out.unmatch_x, &mut out.unmatch_y)
        };
        sx.extend_from_slice(&[m, m, f64::NAN]);
        sy.extend_from_slice(&[0.0, sign * rel, f64::NAN]);
    }
    out
}

/// Emit an MS/MS mirror (butterfly) stick spectrum comparing a query spectrum
/// (pointing UP, `+0..100%`) against a reference library spectrum (pointing DOWN,
/// `-100..0%`).
pub fn apply_ms_mirror(
    ax: &mut AxesSpec,
    query_mz: &[f64],
    query_int: &[f64],
    ref_mz: &[f64],
    ref_int: &[f64],
    cfg: &MsMirrorConfig,
    theme: &Theme,
) -> Result<MsMirrorResult, CoreError> {
    validate_same_len(
        "ms_mirror",
        "query_mz",
        query_mz.len(),
        "query_int",
        query_int.len(),
    )?;
    validate_same_len(
        "ms_mirror",
        "ref_mz",
        ref_mz.len(),
        "ref_int",
        ref_int.len(),
    )?;
    validate_non_negative_finite("ms_mirror mz_tolerance", cfg.mz_tolerance)?;
    validate_positive_finite("ms_mirror matched_linewidth", cfg.matched_linewidth)?;
    validate_positive_finite("ms_mirror unmatched_linewidth", cfg.unmatched_linewidth)?;

    if ax.config.xlabel.is_none() {
        ax.config.xlabel = cfg.xlabel.clone();
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = cfg.ylabel.clone();
    }

    let base_z = cfg.zorder.unwrap_or(4);
    let q_match_col = cfg.query_matched_color.unwrap_or(DEFAULT_MS_QUERY_MATCHED);
    let q_unmatch_col = cfg
        .query_unmatched_color
        .unwrap_or(DEFAULT_MS_QUERY_UNMATCHED);
    let r_match_col = cfg.ref_matched_color.unwrap_or(DEFAULT_MS_REF_MATCHED);
    let r_unmatch_col = cfg.ref_unmatched_color.unwrap_or(DEFAULT_MS_REF_UNMATCHED);
    let nl_col = cfg.neutral_loss_color.unwrap_or(DEFAULT_NEUTRAL_LOSS_COLOR);
    let fs = sanitize_positive(cfg.peak_label_fontsize, 7.5);

    let (cosine, matched_peaks) =
        ms_cosine_similarity(query_mz, query_int, ref_mz, ref_int, cfg.mz_tolerance);

    let mut mz_bounds = (f64::INFINITY, f64::NEG_INFINITY);
    let q_sticks = build_ms_side_sticks(query_mz, query_int, &matched_peaks, true, &mut mz_bounds);
    let r_sticks = build_ms_side_sticks(ref_mz, ref_int, &matched_peaks, false, &mut mz_bounds);
    let (mz_min, mz_max) = mz_bounds;

    // 1. Central mirror baseline (y = 0).
    ax.patches.push(make_hline(
        0.0,
        theme.axes_edgecolor,
        0.9,
        LineStyle::Solid,
        0.85,
        base_z + 2,
    ));

    // 2. Unmatched sticks first (muted, lower zorder), then matched sticks on top.
    let mut unmatch_lbl = cfg.unmatched_label.clone();
    for (sx, sy, col) in [
        (q_sticks.unmatch_x, q_sticks.unmatch_y, q_unmatch_col),
        (r_sticks.unmatch_x, r_sticks.unmatch_y, r_unmatch_col),
    ] {
        if !sx.is_empty() {
            ax.series.push(make_line_series(
                sx,
                sy,
                col,
                cfg.unmatched_linewidth,
                LineStyle::Solid,
                cfg.unmatched_alpha,
                unmatch_lbl.take(),
                base_z,
            ));
        }
    }
    for (sx, sy, col, lbl) in [
        (
            q_sticks.match_x,
            q_sticks.match_y,
            q_match_col,
            cfg.query_label.clone(),
        ),
        (
            r_sticks.match_x,
            r_sticks.match_y,
            r_match_col,
            cfg.ref_label.clone(),
        ),
    ] {
        if !sx.is_empty() {
            ax.series.push(make_line_series(
                sx,
                sy,
                col,
                cfg.matched_linewidth,
                LineStyle::Solid,
                1.0,
                lbl,
                base_z + 1,
            ));
        }
    }
    let (q_norm_peaks, r_norm_peaks) = (q_sticks.norm_peaks, r_sticks.norm_peaks);

    let (eff_xmin, eff_xmax) = if mz_min.is_finite() && mz_max.is_finite() {
        effective_x_bounds(ax, mz_min, mz_max)
    } else if let Some((x0, x1)) = ax.config.xlim
        && x0.is_finite()
        && x1.is_finite()
    {
        (x0.min(x1), x0.max(x1))
    } else {
        (0.0, 100.0)
    };
    let mz_span = (eff_xmax - eff_xmin).abs().max(1.0);
    let label_h = 10.5 * (fs / 7.5).clamp(0.7, 2.5);
    let right_zone_x = eff_xmin + 0.48 * mz_span;

    // 3. 2D height- and stick-aware top m/z peak labels on both query (+) and reference (-) halves.
    let mut q_label_extents = MsSideLabelExtents::default();
    let mut r_label_extents = MsSideLabelExtents::default();
    if cfg.show_peak_labels && cfg.max_labels_per_side > 0 {
        let min_rel = if cfg.min_label_rel_intensity.is_finite() {
            cfg.min_label_rel_intensity.max(0.0)
        } else {
            10.0
        };
        let prec = cfg.peak_label_decimals.min(4);

        q_label_extents = emit_ms_side_labels(
            ax,
            &q_norm_peaks,
            true,
            min_rel,
            cfg.max_labels_per_side,
            eff_xmin,
            eff_xmax,
            right_zone_x,
            prec,
            fs,
            q_match_col,
            theme.label_color,
            base_z + 3,
        );
        r_label_extents = emit_ms_side_labels(
            ax,
            &r_norm_peaks,
            false,
            min_rel,
            cfg.max_labels_per_side,
            eff_xmin,
            eff_xmax,
            right_zone_x,
            prec,
            fs,
            r_match_col,
            theme.label_color,
            base_z + 3,
        );
    }

    // Track highest content in the upper-right badge zone so the cosine badge stays collision-free.
    let mut right_zone_top = q_label_extents.right_zone_max_y_top;
    for &(m, rel, _) in &q_norm_peaks {
        if m >= right_zone_x {
            right_zone_top = right_zone_top.max(rel + 4.0);
        }
    }

    // 4. Optional neutral-loss / m/z delta callout arrows, placed strictly above peak labels.
    let mut y_bound = 122.0_f64
        .max(q_label_extents.max_y_top + 8.0)
        .max(r_label_extents.max_y_top + 8.0);
    if !cfg.neutral_losses.is_empty() {
        let mut guide_x = Vec::new();
        let mut guide_y = Vec::new();
        let mut q_tier = 0usize;
        let mut r_tier = 0usize;
        let nl_tier_step = (14.0 * (fs / 7.5).clamp(0.8, 2.2)).max(14.0);
        let q_nl_base = if q_label_extents.max_y_top > 0.0 {
            (q_label_extents.max_y_top + 7.5).max(118.0)
        } else {
            110.0
        };
        let r_nl_base = if r_label_extents.max_y_top > 0.0 {
            (r_label_extents.max_y_top + 7.5).max(118.0)
        } else {
            110.0
        };

        for nl in &cfg.neutral_losses {
            if !nl.from_mz.is_finite() || !nl.to_mz.is_finite() {
                continue;
            }
            let delta = (nl.from_mz - nl.to_mz).abs();
            if delta <= 1e-9 {
                continue;
            }
            let (tier, sign, base) = if nl.on_query {
                let t = q_tier;
                q_tier += 1;
                (t, 1.0_f64, q_nl_base)
            } else {
                let t = r_tier;
                r_tier += 1;
                (t, -1.0_f64, r_nl_base)
            };

            let y_arrow = sign * (base + (tier as f64) * nl_tier_step);
            let nl_text_top = y_arrow.abs() + 3.0 + label_h;
            y_bound = y_bound.max(nl_text_top + 6.0);
            if nl.on_query && nl.from_mz.max(nl.to_mz) >= right_zone_x {
                right_zone_top = right_zone_top.max(nl_text_top);
            }

            // Dotted vertical drop-guides down to matching peak tips (or baseline).
            let peaks = if nl.on_query {
                &q_norm_peaks
            } else {
                &r_norm_peaks
            };
            let h_from = nearest_peak_height(peaks, nl.from_mz, cfg.mz_tolerance.max(0.5)) * sign;
            let h_to = nearest_peak_height(peaks, nl.to_mz, cfg.mz_tolerance.max(0.5)) * sign;

            guide_x.extend_from_slice(&[
                nl.from_mz,
                nl.from_mz,
                f64::NAN,
                nl.to_mz,
                nl.to_mz,
                f64::NAN,
            ]);
            guide_y.extend_from_slice(&[h_from, y_arrow, f64::NAN, h_to, y_arrow, f64::NAN]);

            ax.patches.push(make_arrow(
                (nl.to_mz, y_arrow),
                (nl.from_mz, y_arrow),
                nl_col,
                1.0,
                5.0,
                3.6,
            ));

            let text = nl
                .label
                .clone()
                .unwrap_or_else(|| format!("-{delta:.2} Da"));
            ax.annotations.push(make_annotation(
                text,
                (0.5 * (nl.from_mz + nl.to_mz), y_arrow + sign * 3.0),
                nl_col,
                fs,
                TextAlign::Center,
                if nl.on_query {
                    TextVAlign::Bottom
                } else {
                    TextVAlign::Top
                },
                FontWeight::Medium,
                false,
            ));
        }

        if !guide_x.is_empty() {
            ax.series.push(make_line_series(
                guide_x,
                guide_y,
                nl_col,
                0.7,
                LineStyle::Dotted,
                0.7,
                None,
                base_z + 2,
            ));
        }
    }

    // 5. Cosine similarity badge in the upper-right corner, reserving vertical headroom.
    if cfg.show_cosine_badge {
        let badge_fs = (fs + 0.5).max(8.0);
        let badge_height_frac = (0.095 * (badge_fs / 8.0).clamp(0.8, 2.0)).min(0.22);
        let badge_bottom_frac = (0.95 - badge_height_frac - 0.02).max(0.65);
        let denom_frac = (2.0 * badge_bottom_frac - 1.0).max(0.30);
        if right_zone_top > 0.0 {
            y_bound = y_bound.max(right_zone_top / denom_frac);
        }

        let badge_text = format!("Cosine = {cosine:.3} ({} matched)", matched_peaks.len());
        let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
        let mut badge = make_annotation(
            badge_text,
            (0.97, 0.95),
            theme.label_color,
            badge_fs,
            TextAlign::Right,
            TextVAlign::Top,
            FontWeight::Medium,
            true,
        );
        badge.bbox_facecolor = Some(Color::rgba(bg.r, bg.g, bg.b, 0.88));
        badge.bbox_edgecolor = Some(theme.axes_edgecolor);
        badge.bbox_pad = 3.5;
        ax.annotations.push(badge);
    }

    // 6. Symmetric mirror y-limits and intuitive positive percentage tick labels.
    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((-y_bound, y_bound));
    }
    if ax.config.yticks.is_none() && ax.config.yticklabels.is_none() {
        ax.config.yticks = Some(vec![-100.0, -50.0, 0.0, 50.0, 100.0]);
        ax.config.yticklabels = Some(vec![
            "100".to_string(),
            "50".to_string(),
            "0".to_string(),
            "50".to_string(),
            "100".to_string(),
        ]);
    }

    Ok(MsMirrorResult {
        cosine_similarity: cosine,
        matched_peaks,
        n_query_peaks: q_norm_peaks.len(),
        n_ref_peaks: r_norm_peaks.len(),
    })
}

fn nearest_peak_height(peaks: &[(f64, f64, bool)], target_mz: f64, tol: f64) -> f64 {
    let mut best_err = f64::INFINITY;
    let mut best_h = 0.0;
    for &(m, rel, _) in peaks {
        let err = (m - target_mz).abs();
        if err <= tol && err < best_err {
            best_err = err;
            best_h = rel;
        }
    }
    best_h
}

#[derive(Debug, Clone, Copy, Default)]
struct MsSideLabelExtents {
    max_y_top: f64,
    right_zone_max_y_top: f64,
}

#[allow(clippy::too_many_arguments)]
fn emit_ms_side_labels(
    ax: &mut AxesSpec,
    peaks: &[(f64, f64, bool)],
    is_query: bool,
    min_rel: f64,
    max_labels: usize,
    x_min: f64,
    x_max: f64,
    right_zone_x: f64,
    prec: usize,
    font_size: f64,
    matched_color: Color,
    fallback_color: Color,
    zorder: i32,
) -> MsSideLabelExtents {
    let mut chosen: Vec<(f64, f64, bool)> = peaks
        .iter()
        .copied()
        .filter(|&(_, rel, _)| rel >= min_rel)
        .collect();
    if chosen.is_empty() {
        return MsSideLabelExtents::default();
    }
    // Place tallest peaks first so base peaks anchor directly above their own sticks.
    chosen.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
    chosen.truncate(max_labels);

    let labels: Vec<String> = chosen
        .iter()
        .map(|&(mz, _, _)| format!("{mz:.prec$}"))
        .collect();
    let mz_span = (x_max - x_min).abs().max(1.0);
    let max_chars = labels.iter().map(|s| s.chars().count()).max().unwrap_or(5);
    let box_w = estimate_label_min_sep(mz_span, font_size, max_chars);
    let box_h = 10.5 * (font_size / 7.5).clamp(0.7, 2.5);
    let stick_pad = 0.008 * mz_span;
    let x_pad = 0.04 * box_w;
    let y_pad = 1.8_f64;

    // Placed label boxes in unsigned vertical coordinates: (x_lo, x_hi, y_lo, y_hi).
    let mut placed_boxes: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(chosen.len());
    let mut placements: Vec<(f64, f64, bool, String, f64, f64)> = Vec::with_capacity(chosen.len());

    let collides = |lx: f64, y_lo: f64, boxes: &[(f64, f64, f64, f64)], peak_mz: f64| -> bool {
        let bx_lo = lx - 0.5 * box_w;
        let bx_hi = lx + 0.5 * box_w;
        let by_hi = y_lo + box_h;
        for &(ox_lo, ox_hi, oy_lo, oy_hi) in boxes {
            if bx_lo < ox_hi && bx_hi > ox_lo && y_lo < oy_hi && by_hi > oy_lo {
                return true;
            }
        }
        // Avoid colliding with taller adjacent sticks (skip the peak's own stick).
        for &(sm, srel, _) in peaks {
            if (sm - peak_mz).abs() <= 1e-9 {
                continue;
            }
            if sm >= bx_lo - stick_pad && sm <= bx_hi + stick_pad && y_lo < srel + 1.5 {
                return true;
            }
        }
        false
    };

    for (&(mz, rel, matched), text) in chosen.iter().zip(labels) {
        let ideal_x = mz.clamp(x_min, x_max);
        let ideal_y = rel + 5.0;

        let (best_x, best_y) = if !collides(ideal_x, ideal_y, &placed_boxes, mz) {
            (ideal_x, ideal_y)
        } else {
            let mut cand_xs: Vec<f64> = vec![ideal_x];
            for &mult in &[0.35, 0.7, 1.05, 1.4, 1.85, 2.3] {
                cand_xs.push((mz + mult * box_w).clamp(x_min, x_max));
                cand_xs.push((mz - mult * box_w).clamp(x_min, x_max));
            }
            // Add exact clearance x-positions just outside colliding boxes and tall sticks.
            for &(ox_lo, ox_hi, oy_lo, oy_hi) in &placed_boxes {
                if ideal_y < oy_hi && (ideal_y + box_h) > oy_lo {
                    cand_xs.push((ox_hi + 0.5 * box_w + x_pad).clamp(x_min, x_max));
                    cand_xs.push((ox_lo - 0.5 * box_w - x_pad).clamp(x_min, x_max));
                }
            }
            for &(sm, srel, _) in peaks {
                if (sm - mz).abs() > 1e-9 && ideal_y < srel + 1.5 && (sm - mz).abs() <= 1.6 * box_w
                {
                    cand_xs.push((sm + 0.5 * box_w + stick_pad + x_pad).clamp(x_min, x_max));
                    cand_xs.push((sm - 0.5 * box_w - stick_pad - x_pad).clamp(x_min, x_max));
                }
            }

            let mut cand_ys: Vec<f64> = vec![ideal_y, ideal_y + box_h + y_pad];
            for &(_, _, _, oy_hi) in &placed_boxes {
                if oy_hi + y_pad >= ideal_y {
                    cand_ys.push(oy_hi + y_pad);
                }
            }
            for &(sm, srel, _) in peaks {
                if (sm - mz).abs() <= 1.2 * box_w && srel + 3.0 >= ideal_y {
                    cand_ys.push(srel + 3.0);
                }
            }

            let mut best: Option<(f64, f64, f64)> = None; // (cost, x, y)
            for &cy in &cand_ys {
                for &cx in &cand_xs {
                    if collides(cx, cy, &placed_boxes, mz) {
                        continue;
                    }
                    let dx = (cx - mz) / box_w;
                    let dy = (cy - ideal_y) / box_h;
                    let cost = dx * dx + 1.5 * dy * dy;
                    let is_better = match best {
                        None => true,
                        Some((bc, bx, by)) => cost
                            .total_cmp(&bc)
                            .then_with(|| cy.total_cmp(&by))
                            .then_with(|| (cx - mz).abs().total_cmp(&(bx - mz).abs()))
                            .is_lt(),
                    };
                    if is_better {
                        best = Some((cost, cx, cy));
                    }
                }
            }

            match best {
                Some((_, cx, cy)) => (cx, cy),
                None => {
                    // Guaranteed collision-free fallback above all sticks and placed boxes.
                    let max_box_top = placed_boxes
                        .iter()
                        .map(|&(_, _, _, oy_hi)| oy_hi)
                        .fold(ideal_y, f64::max);
                    let max_stick = peaks
                        .iter()
                        .map(|&(_, srel, _)| srel + 3.0)
                        .fold(ideal_y, f64::max);
                    (ideal_x, max_box_top.max(max_stick) + y_pad)
                }
            }
        };

        placed_boxes.push((
            best_x - 0.5 * box_w,
            best_x + 0.5 * box_w,
            best_y,
            best_y + box_h,
        ));
        placements.push((mz, rel, matched, text, best_x, best_y));
    }

    // Emit annotations in deterministic ascending m/z order.
    placements.sort_by(|a, b| a.0.total_cmp(&b.0));

    let sign = if is_query { 1.0 } else { -1.0 };
    let valign = if is_query {
        TextVAlign::Bottom
    } else {
        TextVAlign::Top
    };

    let mut leader_x = Vec::new();
    let mut leader_y = Vec::new();
    let mut extents = MsSideLabelExtents::default();

    for (mz, rel, matched, text, lx, y_abs) in placements {
        let y_tip = sign * rel;
        let y_lbl = sign * y_abs;
        if (lx - mz).abs() > 1e-6 || (y_abs - (rel + 5.0)).abs() > 1.0 {
            leader_x.extend_from_slice(&[mz, lx, f64::NAN]);
            leader_y.extend_from_slice(&[y_tip + sign * 1.0, y_lbl - sign * 0.8, f64::NAN]);
        }
        ax.annotations.push(make_annotation(
            text,
            (lx, y_lbl),
            if matched {
                matched_color
            } else {
                fallback_color
            },
            font_size,
            TextAlign::Center,
            valign,
            if matched {
                FontWeight::Medium
            } else {
                FontWeight::Normal
            },
            false,
        ));

        let y_top = y_abs + box_h;
        extents.max_y_top = extents.max_y_top.max(y_top);
        if lx + 0.5 * box_w >= right_zone_x {
            extents.right_zone_max_y_top = extents.right_zone_max_y_top.max(y_top);
        }
    }

    if !leader_x.is_empty() {
        ax.series.push(make_line_series(
            leader_x,
            leader_y,
            fallback_color,
            0.6,
            LineStyle::Solid,
            0.55,
            None,
            zorder,
        ));
    }

    extents
}
