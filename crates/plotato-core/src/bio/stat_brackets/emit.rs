use super::super::clinical_and_struct::{
    bio_clean_nonneg, bio_clean_pos, bio_push_line, bio_push_text,
};
use super::packing::{estimate_data_y_bounds, resolve_bracket_label};
use super::{StatBracket, StatBracketConfig, pack_bracket_levels};
use crate::scale::{scale_forward, scale_inverse};
use crate::spec::{AxesSpec, StepMode};
use plotato_style::{TextAlign, TextVAlign, Theme};

/// Emit publication-ready statistical significance brackets and labels into `ax`.
///
/// For each visible bracket:
/// 1. Packs auto-placed brackets into non-overlapping vertical tiers via [`pack_bracket_levels`].
/// 2. Draws a crisp 4-point inverted-U polyline (`SeriesSpec::Line`) with downward ticks
///    at `x1` and `x2`.
/// 3. Places a centered significance annotation (`AnnotationSpec`) directly above the
///    horizontal bar using `TextAlign::Center` and `TextVAlign::Bottom`.
/// 4. When `cfg.auto_expand_ylim` is enabled, expands `ax.config.ylim` upward so all
///    brackets and significance labels sit cleanly inside the axes frame with headroom.
pub fn apply_stat_brackets(
    ax: &mut AxesSpec,
    brackets: &[StatBracket],
    cfg: &StatBracketConfig,
    theme: &Theme,
) {
    if brackets.is_empty() {
        return;
    }

    // Filter out non-finite x-coordinates and hidden non-significant brackets before packing.
    let visible: Vec<(&StatBracket, Option<String>)> = brackets
        .iter()
        .filter(|br| br.x1.is_finite() && br.x2.is_finite())
        .filter_map(|br| resolve_bracket_label(br, cfg).map(|lbl| (br, lbl)))
        .collect();
    if visible.is_empty() {
        return;
    }

    let xscale = ax.config.xscale.clone();
    let yscale = ax.config.yscale.clone();
    let fwd_y = |v: f64| {
        v.is_finite()
            .then(|| scale_forward(v, &yscale))
            .filter(|t| t.is_finite())
    };

    // Pack only brackets without a scale-valid explicit y-override so explicit brackets don't waste tiers,
    // while brackets with scale-invalid explicit y (e.g. y <= 0 on Log/Inverse) still get packed cleanly.
    let auto_indices: Vec<usize> = visible
        .iter()
        .enumerate()
        .filter_map(|(i, (br, _))| br.y.and_then(fwd_y).is_none().then_some(i))
        .collect();
    let auto_pairs: Vec<(f64, f64)> = auto_indices
        .iter()
        .map(|&i| (visible[i].0.x1, visible[i].0.x2))
        .collect();
    let auto_tiers = pack_bracket_levels(&auto_pairs);

    let mut tier_for_visible = vec![0usize; visible.len()];
    for (&vis_idx, &tier) in auto_indices.iter().zip(auto_tiers.iter()) {
        tier_for_visible[vis_idx] = tier;
    }

    // Estimate existing data y-range and compute spacing in transformed y-scale space.
    let (data_bounds, has_zero_bar) = estimate_data_y_bounds(ax, &yscale);

    let explicit_y_minmax = visible
        .iter()
        .filter_map(|(br, _)| br.y.filter(|&v| fwd_y(v).is_some()))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });

    let (ref_ymin, ref_ymax) = match data_bounds {
        Some(bounds) => bounds,
        None => match ax.config.ylim {
            Some((ylo, yhi)) if fwd_y(ylo).is_some() && fwd_y(yhi).is_some() => {
                (ylo.min(yhi), ylo.max(yhi))
            }
            _ if explicit_y_minmax.0.is_finite() && explicit_y_minmax.1.is_finite() => {
                explicit_y_minmax
            }
            Some((ylo, yhi)) => match (fwd_y(ylo).is_some(), fwd_y(yhi).is_some()) {
                (true, false) => (ylo, ylo),
                (false, true) => (yhi, yhi),
                _ => (0.0, 1.0),
            },
            None => (0.0, 1.0),
        },
    };

    let (t_min, t_max) = match (fwd_y(ref_ymin), fwd_y(ref_ymax)) {
        (Some(a), Some(b)) => (a.min(b), a.max(b)),
        (None, Some(b)) => (b, b),
        (Some(a), None) => (a, a),
        (None, None) => (0.0, 1.0),
    };

    // Use existing ylim span as a fallback if all data points share the same y-value.
    let mut t_span = (t_max - t_min).abs();
    if t_span <= 1e-12
        && let Some((ylo, yhi)) = ax.config.ylim
        && let (Some(ty0), Some(ty1)) = (fwd_y(ylo), fwd_y(yhi))
    {
        t_span = (ty1 - ty0).abs();
    }
    if !t_span.is_finite() || t_span <= 1e-12 {
        t_span = if t_max.abs() > 1e-9 {
            t_max.abs() * 0.25
        } else {
            1.0
        };
    }

    let t_tip_h = bio_clean_nonneg(cfg.tip_height_frac, 0.025) * t_span;
    let t_tier_step = bio_clean_nonneg(cfg.tier_step_frac, 0.09) * t_span;
    let base_frac = bio_clean_nonneg(cfg.base_offset_frac, 0.06);
    let t_text_off = bio_clean_nonneg(cfg.text_offset_frac, 0.015) * t_span;
    let headroom_frac = bio_clean_nonneg(cfg.top_headroom_frac, 0.08);

    let t_base = cfg
        .y_base
        .and_then(fwd_y)
        .unwrap_or(t_max + base_frac * t_span);

    let line_color = cfg.color.unwrap_or(theme.label_color);
    let text_color = cfg.text_color.unwrap_or(line_color);
    let linewidth = bio_clean_pos(cfg.linewidth, 0.9);
    let fontsize = bio_clean_pos(cfg.fontsize, 8.5);

    let mut highest_t = t_max;

    for (vis_idx, (br, label_opt)) in visible.iter().enumerate() {
        let (x_lo, x_hi) = (br.x1.min(br.x2), br.x1.max(br.x2));
        let t_bar =
            br.y.and_then(fwd_y)
                .unwrap_or_else(|| t_base + (tier_for_visible[vis_idx] as f64) * t_tier_step);

        let t_text = t_bar + t_text_off;
        let y_bar = scale_inverse(t_bar, &yscale);
        let y_tip = scale_inverse(t_bar - t_tip_h, &yscale);
        let y_text = scale_inverse(t_text, &yscale);

        if !y_bar.is_finite() || !y_tip.is_finite() {
            continue;
        }

        // Crisp 4-point inverted-U bracket polyline with downward ticks at x_lo and x_hi.
        bio_push_line(
            ax,
            vec![x_lo, x_lo, x_hi, x_hi],
            vec![y_tip, y_bar, y_bar, y_tip],
            line_color,
            linewidth,
            cfg.linestyle,
            1.0,
            None,
            StepMode::None,
            cfg.zorder,
        );

        let top_t_for_bracket = if let Some(text) = label_opt {
            if y_text.is_finite() {
                let tx_lo = scale_forward(x_lo, &xscale);
                let tx_hi = scale_forward(x_hi, &xscale);
                let x_mid = (tx_lo.is_finite() && tx_hi.is_finite())
                    .then(|| scale_inverse(0.5 * (tx_lo + tx_hi), &xscale))
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.5 * (x_lo + x_hi));
                bio_push_text(
                    ax,
                    text.clone(),
                    x_mid,
                    y_text,
                    text_color,
                    fontsize,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                    cfg.font_weight,
                    0.0,
                );
            }
            t_text
        } else {
            t_bar
        };

        highest_t = highest_t.max(top_t_for_bracket);
    }

    // Auto-expand ylim headroom so topmost brackets and labels are never clipped.
    if cfg.auto_expand_ylim {
        let needed_hi = scale_inverse(highest_t + headroom_frac * t_span, &yscale);
        if needed_hi.is_finite() {
            match ax.config.ylim {
                Some((ylo, yhi)) if ylo.is_finite() && yhi.is_finite() => {
                    if yhi >= ylo && needed_hi > yhi {
                        ax.config.ylim = Some((ylo, needed_hi));
                    } else if ylo > yhi && needed_hi > ylo {
                        ax.config.ylim = Some((needed_hi, yhi));
                    }
                }
                _ => {
                    let lo = if has_zero_bar
                        && ref_ymin == 0.0
                        && scale_forward(0.0, &yscale).is_finite()
                    {
                        0.0
                    } else {
                        let padded = scale_inverse(t_min - 0.05 * t_span, &yscale);
                        if padded.is_finite() { padded } else { ref_ymin }
                    };
                    if lo.is_finite() && needed_hi > lo {
                        ax.config.ylim = Some((lo, needed_hi));
                    }
                }
            }
        }
    }
}

// ============================================================================
