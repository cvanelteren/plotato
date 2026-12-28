use super::super::{
    make_annotation, make_arrow, make_hline, make_line_series, trimmed_non_empty,
    validate_non_negative_finite, validate_positive_finite,
};
use super::label_avoidance::{
    LevelBarBox, PlacedBox, ResolvedState, VerticalSide, estimate_box_size,
    place_bracket_label_with_collision_avoidance, place_with_collision_avoidance,
};
use super::model::{
    ConnectorStyle, EnergyDiagramConfig, EnergyPathway, format_energy_value, format_state_label,
    hermite_connector,
};
use crate::CoreError;
use crate::spec::AxesSpec;
use plotato_style::{Color, FontWeight, LineStyle, SpineVisibility, TextAlign, TextVAlign, Theme};

/// Validate [`EnergyDiagramConfig`] numeric parameters before emitting any primitives.
fn validate_config(cfg: &EnergyDiagramConfig) -> Result<(), CoreError> {
    validate_positive_finite("energy_diagram level_width", cfg.level_width)?;
    validate_positive_finite("energy_diagram level_linewidth", cfg.level_linewidth)?;
    validate_non_negative_finite(
        "energy_diagram connector_linewidth",
        cfg.connector_linewidth,
    )?;
    if !cfg.connector_alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "energy_diagram connector_alpha must be finite, got {}",
            cfg.connector_alpha
        )));
    }
    if cfg.smooth_samples < 4 {
        return Err(CoreError::InvalidSpec(format!(
            "energy_diagram smooth_samples must be >= 4, got {}",
            cfg.smooth_samples
        )));
    }
    validate_non_negative_finite("energy_diagram bracket_linewidth", cfg.bracket_linewidth)?;
    validate_non_negative_finite("energy_diagram bracket_head_size", cfg.bracket_head_size)?;
    validate_positive_finite("energy_diagram label_fontsize", cfg.label_fontsize)?;
    validate_positive_finite("energy_diagram value_fontsize", cfg.value_fontsize)?;
    validate_positive_finite("energy_diagram bracket_fontsize", cfg.bracket_fontsize)?;
    Ok(())
}

/// Emit a publication-ready reaction coordinate / potential energy surface diagram into `ax`.
///
/// Draws thick horizontal level bars for each finite state, connects consecutive states within
/// each pathway using [`ConnectorStyle::Dashed`], [`ConnectorStyle::Solid`], or
/// [`ConnectorStyle::Smooth`] (zero-slope Hermite cubic spline), places auto-formatted energy
/// values and state labels with deduplication and collision-avoidant offsets, renders optional
/// double-headed vertical [`EnergyBracket`] annotations, and configures clean left/bottom spines
/// with hidden reaction-coordinate x-ticks.
pub fn apply_energy_diagram(
    ax: &mut AxesSpec,
    pathways: &[EnergyPathway],
    cfg: &EnergyDiagramConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    validate_config(cfg)?;

    // Validate all bracket indices and x-offsets up front before mutating `ax`.
    for (b_idx, br) in cfg.brackets.iter().enumerate() {
        if !br.x_offset.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "energy_diagram bracket[{b_idx}] x_offset must be finite, got {}",
                br.x_offset
            )));
        }
        let Some(pw) = pathways.get(br.pathway) else {
            return Err(CoreError::InvalidSpec(format!(
                "energy_diagram bracket[{b_idx}] references pathway {} out of bounds (len={})",
                br.pathway,
                pathways.len()
            )));
        };
        if br.from_state >= pw.states.len() || br.to_state >= pw.states.len() {
            return Err(CoreError::InvalidSpec(format!(
                "energy_diagram bracket[{b_idx}] state indices ({}, {}) out of bounds for pathway {} (len={})",
                br.from_state,
                br.to_state,
                br.pathway,
                pw.states.len()
            )));
        }
    }

    if pathways.is_empty() {
        return Ok(());
    }

    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();
    let base_cycle_idx = ax.series.len();
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let hw = 0.5 * cfg.level_width;
    let conn_alpha = cfg.connector_alpha.clamp(0.0, 1.0);

    // Resolve per-pathway colors and collect finite states while preserving original indices.
    let mut pathway_colors: Vec<Color> = Vec::with_capacity(pathways.len());
    let mut auto_color_idx = 0usize;
    let mut resolved_per_pathway: Vec<Vec<ResolvedState<'_>>> = Vec::with_capacity(pathways.len());
    let mut all_bars: Vec<LevelBarBox> = Vec::new();

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for (p_idx, pw) in pathways.iter().enumerate() {
        let p_col = pw.color.unwrap_or_else(|| {
            let c = cycle.color_at(base_cycle_idx + auto_color_idx);
            auto_color_idx += 1;
            c
        });
        pathway_colors.push(p_col);

        let mut states_out = Vec::with_capacity(pw.states.len());
        for (s_idx, st) in pw.states.iter().enumerate() {
            if !st.energy.is_finite() {
                continue;
            }
            let x = match st.position {
                Some(pos) if pos.is_finite() => pos,
                Some(_) => continue,
                None => s_idx as f64,
            };
            let y = st.energy;
            let st_col = st.color.unwrap_or(p_col);

            x_min = x_min.min(x - hw);
            x_max = x_max.max(x + hw);
            y_min = y_min.min(y);
            y_max = y_max.max(y);

            all_bars.push(LevelBarBox {
                pathway_idx: p_idx,
                state_idx: s_idx,
                x_lo: x - hw,
                x_hi: x + hw,
                y,
            });
            states_out.push(ResolvedState {
                pathway_idx: p_idx,
                state_idx: s_idx,
                x,
                y,
                color: st_col,
                state: st,
            });
        }
        resolved_per_pathway.push(states_out);
    }

    if all_bars.is_empty() {
        return Ok(());
    }

    let x_span = (x_max - x_min).max(1.0);
    let raw_y_span = y_max - y_min;
    let y_span = if raw_y_span > 1e-12 {
        raw_y_span.max(1e-6)
    } else {
        1.0
    };
    let y_dedup_tol = (1e-6 * y_span).clamp(1e-12, 1e-6);
    let y_eps = (1e-9 * y_span).clamp(1e-12, 1e-9);

    // Optional subtle zero-energy reference line.
    if cfg.show_zero_line {
        ax.patches.push(make_hline(
            0.0,
            theme.axes_edgecolor,
            0.8,
            LineStyle::Dashed,
            0.45,
            base_z - 1,
        ));
    }

    // 1. Emit connectors behind level bars so thick level bars cleanly cap connector endpoints.
    if cfg.connector_linewidth > 0.0 {
        for (p_idx, pw) in pathways.iter().enumerate() {
            let states = &resolved_per_pathway[p_idx];
            if states.len() < 2 {
                continue;
            }
            let p_col = pathway_colors[p_idx];
            let conn_style = match cfg.connector_style {
                ConnectorStyle::Dashed if pw.linestyle == LineStyle::Solid => LineStyle::Dashed,
                _ => pw.linestyle,
            };
            if conn_style == LineStyle::None {
                continue;
            }

            for pair in states.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                let dx_centers = b.x - a.x;
                let (cx, cy) = if dx_centers.abs() - 2.0 * hw > 1e-12 {
                    let (x0, x1) = if dx_centers > 0.0 {
                        (a.x + hw, b.x - hw)
                    } else {
                        (a.x - hw, b.x + hw)
                    };
                    match cfg.connector_style {
                        ConnectorStyle::Smooth => {
                            hermite_connector(x0, a.y, x1, b.y, cfg.smooth_samples)
                        }
                        ConnectorStyle::Dashed | ConnectorStyle::Solid => {
                            (vec![x0, x1], vec![a.y, b.y])
                        }
                    }
                } else {
                    if (b.y - a.y).abs() <= y_eps {
                        continue;
                    }
                    let x_join = 0.5 * (a.x + b.x);
                    (vec![x_join, x_join], vec![a.y, b.y])
                };

                if cx.len() >= 2 {
                    ax.series.push(make_line_series(
                        cx,
                        cy,
                        p_col,
                        cfg.connector_linewidth,
                        conn_style,
                        conn_alpha,
                        None,
                        base_z,
                    ));
                }
            }
        }
    }

    // 2. Emit crisp thick horizontal level bars for every finite state.
    for (p_idx, pw) in pathways.iter().enumerate() {
        let mut legend_name = cfg
            .show_legend
            .then(|| trimmed_non_empty(pw.name.as_deref()).map(ToString::to_string))
            .flatten();

        for st in &resolved_per_pathway[p_idx] {
            ax.series.push(make_line_series(
                vec![st.x - hw, st.x + hw],
                vec![st.y, st.y],
                st.color,
                cfg.level_linewidth,
                LineStyle::Solid,
                1.0,
                legend_name.take(),
                base_z + 2 + (p_idx as i32),
            ));
        }
    }

    // 3. Emit auto-formatted energy values and state labels with deduplication and collision avoidance.
    let mut placed_boxes: Vec<PlacedBox> = Vec::new();
    let mut seen_values: Vec<(f64, f64, String, VerticalSide)> = Vec::new();
    let mut seen_labels: Vec<(f64, f64, String)> = Vec::new();
    let mut bounds = (x_min, x_max, y_min, y_max);
    let record_box =
        |bounds: &mut (f64, f64, f64, f64), placed: &mut Vec<PlacedBox>, pbox: PlacedBox| {
            bounds.0 = bounds.0.min(pbox.x_lo);
            bounds.1 = bounds.1.max(pbox.x_hi);
            bounds.2 = bounds.2.min(pbox.y_lo);
            bounds.3 = bounds.3.max(pbox.y_hi);
            placed.push(pbox);
        };

    let base_val_offset = 0.028 * y_span;
    let base_lbl_offset = 0.032 * y_span;

    for states in &resolved_per_pathway {
        for (local_i, st) in states.iter().enumerate() {
            let prev_y = local_i.checked_sub(1).map(|i| states[i].y);
            let next_y = states.get(local_i + 1).map(|s| s.y);
            let is_peak = st.state.is_transition_state
                || matches!((prev_y, next_y), (Some(py), Some(ny)) if st.y > py && st.y > ny);

            let mut val_side: Option<VerticalSide> = None;
            if cfg.show_values {
                let val_text = format_energy_value(st.y, cfg.value_decimals, cfg.show_sign);
                if let Some((_, _, _, side)) = seen_values.iter().find(|(sx, sy, txt, _)| {
                    (sx - st.x).abs() < 1e-6 && (sy - st.y).abs() < y_dedup_tol && txt == &val_text
                }) {
                    val_side = Some(*side);
                } else {
                    let (bw, bh) = estimate_box_size(
                        &val_text,
                        cfg.value_fontsize,
                        x_span,
                        y_span,
                        cfg.level_width,
                    );
                    let (ax_pos, ay, valign, pbox) = place_with_collision_avoidance(
                        st.x,
                        st.y,
                        st.pathway_idx,
                        st.state_idx,
                        VerticalSide::Above,
                        base_val_offset,
                        base_val_offset,
                        bw,
                        bh,
                        x_span,
                        y_span,
                        cfg.level_width,
                        &placed_boxes,
                        &all_bars,
                    );
                    let placed_side = match valign {
                        TextVAlign::Top => VerticalSide::Below,
                        _ => VerticalSide::Above,
                    };
                    val_side = Some(placed_side);
                    seen_values.push((st.x, st.y, val_text.clone(), placed_side));
                    record_box(&mut bounds, &mut placed_boxes, pbox);
                    ax.annotations.push(make_annotation(
                        val_text,
                        (ax_pos, ay),
                        st.color,
                        cfg.value_fontsize,
                        TextAlign::Center,
                        valign,
                        FontWeight::Medium,
                        false,
                    ));
                }
            }

            if cfg.show_labels
                && let Some(lbl_text) =
                    format_state_label(st.state, cfg.show_transition_state_dagger)
                && !seen_labels.iter().any(|(sx, sy, txt)| {
                    (sx - st.x).abs() < 1e-6 && (sy - st.y).abs() < y_dedup_tol && txt == &lbl_text
                })
            {
                seen_labels.push((st.x, st.y, lbl_text.clone()));
                let (bw, bh) = estimate_box_size(
                    &lbl_text,
                    cfg.label_fontsize,
                    x_span,
                    y_span,
                    cfg.level_width,
                );
                let extra = if cfg.show_values {
                    0.062 * y_span * (cfg.value_fontsize / 8.0)
                } else {
                    0.0
                };
                let above_offset = base_lbl_offset
                    + if val_side == Some(VerticalSide::Above) {
                        extra
                    } else {
                        0.0
                    };
                let below_offset = base_lbl_offset
                    + if val_side == Some(VerticalSide::Below) {
                        extra
                    } else {
                        0.0
                    };
                let (pref_side, pref_offset, alt_offset) = if is_peak {
                    (VerticalSide::Above, above_offset, below_offset)
                } else {
                    (VerticalSide::Below, below_offset, above_offset)
                };
                let (ax_pos, ay, valign, pbox) = place_with_collision_avoidance(
                    st.x,
                    st.y,
                    st.pathway_idx,
                    st.state_idx,
                    pref_side,
                    pref_offset,
                    alt_offset,
                    bw,
                    bh,
                    x_span,
                    y_span,
                    cfg.level_width,
                    &placed_boxes,
                    &all_bars,
                );
                record_box(&mut bounds, &mut placed_boxes, pbox);
                let weight = if st.state.is_transition_state {
                    FontWeight::Bold
                } else {
                    FontWeight::Normal
                };
                ax.annotations.push(make_annotation(
                    lbl_text,
                    (ax_pos, ay),
                    theme.label_color,
                    cfg.label_fontsize,
                    TextAlign::Center,
                    valign,
                    weight,
                    false,
                ));
            }
        }
    }

    // 4. Emit vertical double-headed energy brackets (e.g. DeltaG‡, DeltaH).
    for br in &cfg.brackets {
        let states = &resolved_per_pathway[br.pathway];
        let (Some(from_st), Some(to_st)) = (
            states.iter().find(|s| s.state_idx == br.from_state),
            states.iter().find(|s| s.state_idx == br.to_state),
        ) else {
            continue;
        };

        let x_bracket = to_st.x + br.x_offset;
        let (y_from, y_to) = (from_st.y, to_st.y);
        let b_col = cfg.bracket_color.unwrap_or(pathway_colors[br.pathway]);

        // Emit subtle dashed horizontal witness lines from state level bars to x_bracket.
        let guide_lw = (cfg.bracket_linewidth * 0.75).max(0.55);
        for &(sx, sy) in &[(from_st.x, y_from), (to_st.x, y_to)] {
            let edge_x = if x_bracket > sx + hw {
                Some(sx + hw)
            } else if x_bracket < sx - hw {
                Some(sx - hw)
            } else {
                None
            };
            if let Some(ex) = edge_x {
                ax.series.push(make_line_series(
                    vec![ex, x_bracket],
                    vec![sy, sy],
                    b_col,
                    guide_lw,
                    LineStyle::Dashed,
                    0.55,
                    None,
                    base_z + 1,
                ));
            }
        }

        // Emit double-headed vertical arrow meeting seamlessly at the midpoint.
        let y_mid = 0.5 * (y_from + y_to);
        if (y_to - y_from).abs() > y_eps && cfg.bracket_head_size > 0.0 {
            let head_len = cfg.bracket_head_size;
            let head_width = head_len * 0.72;
            for tip_y in [y_to, y_from] {
                ax.patches.push(make_arrow(
                    (x_bracket, tip_y),
                    (x_bracket, y_mid),
                    b_col,
                    cfg.bracket_linewidth,
                    head_len,
                    head_width,
                ));
            }
        }

        let label_text = if let Some(custom) = trimmed_non_empty(br.label.as_deref()) {
            custom.to_string()
        } else {
            let sym = cfg.energy_symbol.trim();
            let base_sym = if sym.is_empty() { r"\Delta G" } else { sym };
            let math_sym = if to_st.state.is_transition_state {
                format!("${base_sym}^\\ddagger$")
            } else {
                format!("${base_sym}$")
            };
            let val_str = format_energy_value(y_to - y_from, cfg.value_decimals, false);
            match trimmed_non_empty(cfg.units.as_deref()) {
                Some(u) => format!("{math_sym} = {val_str} {u}"),
                None => format!("{math_sym} = {val_str}"),
            }
        };

        let (bw, bh) = estimate_box_size(
            &label_text,
            cfg.bracket_fontsize,
            x_span,
            y_span,
            cfg.level_width,
        );
        let (lbl_x, lbl_y, align, pbox) = place_bracket_label_with_collision_avoidance(
            x_bracket,
            y_mid,
            br.x_offset < 0.0,
            bw,
            bh,
            x_span,
            y_span,
            cfg.level_width,
            &placed_boxes,
            &all_bars,
        );
        bounds.0 = bounds.0.min(x_bracket);
        bounds.1 = bounds.1.max(x_bracket);
        record_box(&mut bounds, &mut placed_boxes, pbox);

        let mut ann = make_annotation(
            label_text,
            (lbl_x, lbl_y),
            b_col,
            cfg.bracket_fontsize,
            align,
            TextVAlign::Center,
            FontWeight::Medium,
            false,
        );
        ann.bbox_facecolor = Some(bg.with_alpha(0.85));
        ann.bbox_pad = 1.5;
        ax.annotations.push(ann);
    }

    // 5. Configure clean spines, hidden reaction-coordinate x-ticks, axis labels, and padded limits.
    if cfg.clean_axes {
        ax.config.spines.get_or_insert(SpineVisibility {
            left: true,
            right: false,
            top: false,
            bottom: true,
        });
        ax.config.xticks.get_or_insert_with(Vec::new);
        ax.config.xticklabels.get_or_insert_with(Vec::new);
        ax.config.minor_ticks_x.get_or_insert(false);
        ax.config.grid_x.get_or_insert(false);
    }

    ax.config
        .xlabel
        .get_or_insert_with(|| "Reaction coordinate".to_string());
    if ax.config.ylabel.is_none() {
        let title = match cfg.energy_label.trim() {
            "" => "Energy",
            t => t,
        };
        let sym = cfg.energy_symbol.trim();
        let unit = trimmed_non_empty(cfg.units.as_deref());
        let ylabel = match (sym.is_empty(), unit) {
            (false, Some(u)) => format!("{title} (${sym}$, {u})"),
            (false, None) => format!("{title} (${sym}$)"),
            (true, Some(u)) => format!("{title} ({u})"),
            (true, None) => title.to_string(),
        };
        ax.config.ylabel = Some(ylabel);
    }

    let (content_x_min, content_x_max, content_y_min, content_y_max) = bounds;
    if ax.config.xlim.is_none() {
        let x_pad = (0.10 * (content_x_max - content_x_min).max(1.0)).max(0.25 * cfg.level_width);
        let (lo, hi) = (content_x_min - x_pad, content_x_max + x_pad);
        if lo.is_finite() && hi.is_finite() && hi > lo {
            ax.config.xlim = Some((lo, hi));
        }
    }
    if ax.config.ylim.is_none() {
        let cy_span = (content_y_max - content_y_min).max(y_span);
        let (lo, hi) = (
            content_y_min - 0.12 * cy_span,
            content_y_max + 0.14 * cy_span,
        );
        if lo.is_finite() && hi.is_finite() && hi > lo {
            ax.config.ylim = Some((lo, hi));
        }
    }

    Ok(())
}
