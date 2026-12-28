use super::super::*;
use super::AxesLintCtx;

pub(super) fn lint_axes_tick_overlaps(
    ctx: &AxesLintCtx<'_>,
    x_ticks_visible: bool,
    y_ticks_visible: bool,
    tick_fs_x: f64,
    tick_fs_y: f64,
    findings: &mut Vec<CheckFinding>,
) {
    let AxesLintCtx {
        spec,
        ax_spec,
        ax_l,
        ax_idx,
        prefix,
        fig_w,
        fig_h,
        font_stack,
        theme,
        ..
    } = *ctx;
    let mode = spec.text_mode;
    // --- Rule 7: Tick label overlap (rotation-aware for both X and Y) ---
    if x_ticks_visible && ax_l.x_ticks.major.len() >= 2 && ax_l.plot_box.width > 1.0 {
        let bold_x = matches!(ax_l.tick_label_weight_x, Some(FontWeight::Bold));
        let rot_rad = ax_l.tick_rotation_x.to_radians();
        let (sin_r, cos_r) = (rot_rad.sin().abs(), rot_rad.cos().abs());
        let mut positioned: Vec<(f64, f64, &str)> = Vec::new();
        for tick in &ax_l.x_ticks.major {
            if tick.label.trim().is_empty() {
                continue;
            }
            let mut frac = scale_normalize(
                tick.value,
                ax_l.x_bounds.0,
                ax_l.x_bounds.1,
                &ax_spec.config.xscale,
            );
            if !frac.is_finite() {
                continue;
            }
            if ax_spec.config.invert_x {
                frac = 1.0 - frac;
            }
            let px = ax_l.plot_box.x + frac * ax_l.plot_box.width;
            let (w_pt, h_pt) =
                measure_text_for_mode(&tick.label, tick_fs_x, bold_x, font_stack, mode);
            let eff_w = if ax_l.tick_rotation_x.abs() > 35.0 {
                (h_pt / sin_r.max(0.5)).min(w_pt * cos_r + h_pt * sin_r)
            } else {
                w_pt * cos_r + h_pt * sin_r
            };
            positioned.push((px, eff_w, &tick.label));
        }
        positioned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colliding_x = 0usize;
        for pair in positioned.windows(2) {
            let (px_a, w_a, _) = pair[0];
            let (px_b, w_b, _) = pair[1];
            if (px_a + 0.5 * w_a) > (px_b - 0.5 * w_b) - 0.5 {
                colliding_x += 1;
            }
        }
        if colliding_x > 0 {
            findings.push(CheckFinding {
                code: "tick_label_overlap".to_string(),
                severity: CheckSeverity::Warning,
                category: "layout".to_string(),
                message: format!(
                    "{prefix} has {colliding_x} overlapping adjacent x-tick label pair(s)."
                ),
                axes_index: Some(ax_idx),
                element: Some(format!("{prefix}.xtick_labels")),
                metric: Some(json!({
                    "colliding_pairs": colliding_x,
                    "tick_count": positioned.len(),
                })),
                suggestion: Some(
                    "Reduce x-tick count, shorten tick formatting, rotate tick labels (`xrotation=45`), or widen the figure."
                        .to_string(),
                ),
                details: json!({
                    "axes_scope": prefix,
                    "axis": "x",
                    "colliding_pairs": colliding_x,
                    "tick_count": positioned.len(),
                }),
            });
        }
        // Check x-tick labels for horizontal canvas clipping
        let xtick_y = if ax_l.xtick_label_loc == Some(TickLoc::Top) {
            ax_l.plot_box.y - theme.tick_major_size - 2.0 - 0.5 * tick_fs_x
        } else {
            ax_l.plot_box.bottom() + theme.tick_major_size + 2.0 + 0.5 * tick_fs_x
        };
        for &(px, eff_w, _) in &positioned {
            let tick_rect = Rect::new(
                px - 0.5 * eff_w,
                xtick_y - 0.5 * tick_fs_x,
                eff_w,
                tick_fs_x,
            );
            if rect_canvas_escape(tick_rect, fig_w, fig_h) > 2.5 {
                check_clip(
                    findings,
                    fig_w,
                    fig_h,
                    tick_rect,
                    format!("{prefix}.xtick_labels"),
                    Some(ax_idx),
                    false,
                );
                break;
            }
        }
    }

    if y_ticks_visible && ax_l.y_ticks.major.len() >= 2 && ax_l.plot_box.height > 1.0 {
        let bold_y = matches!(ax_l.tick_label_weight_y, Some(FontWeight::Bold));
        let rot_rad = ax_l.tick_rotation_y.to_radians();
        let (sin_r, cos_r) = (rot_rad.sin().abs(), rot_rad.cos().abs());
        let mut positioned: Vec<(f64, f64, &str)> = Vec::new();
        for tick in &ax_l.y_ticks.major {
            if tick.label.trim().is_empty() {
                continue;
            }
            let mut frac = scale_normalize(
                tick.value,
                ax_l.y_bounds.0,
                ax_l.y_bounds.1,
                &ax_spec.config.yscale,
            );
            if !frac.is_finite() {
                continue;
            }
            if ax_spec.config.invert_y {
                frac = 1.0 - frac;
            }
            let py = ax_l.plot_box.bottom() - frac * ax_l.plot_box.height;
            let (w_pt, h_pt) =
                measure_text_for_mode(&tick.label, tick_fs_y, bold_y, font_stack, mode);
            let eff_h = w_pt * sin_r + h_pt * cos_r;
            positioned.push((py, eff_h, &tick.label));
        }
        positioned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colliding_y = 0usize;
        for pair in positioned.windows(2) {
            let (py_a, h_a, _) = pair[0];
            let (py_b, h_b, _) = pair[1];
            if (py_a + 0.5 * h_a) > (py_b - 0.5 * h_b) - 0.5 {
                colliding_y += 1;
            }
        }
        if colliding_y > 0 {
            findings.push(CheckFinding {
                code: "tick_label_overlap".to_string(),
                severity: CheckSeverity::Warning,
                category: "layout".to_string(),
                message: format!(
                    "{prefix} has {colliding_y} overlapping adjacent y-tick label pair(s)."
                ),
                axes_index: Some(ax_idx),
                element: Some(format!("{prefix}.ytick_labels")),
                metric: Some(json!({
                    "colliding_pairs": colliding_y,
                    "tick_count": positioned.len(),
                })),
                suggestion: Some(
                    "Reduce y-tick count, adjust y-tick rotation, or increase figure height."
                        .to_string(),
                ),
                details: json!({
                    "axes_scope": prefix,
                    "axis": "y",
                    "colliding_pairs": colliding_y,
                    "tick_count": positioned.len(),
                }),
            });
        }
    }
}
