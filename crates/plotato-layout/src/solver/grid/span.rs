use super::super::*;

pub(in super::super) fn validate_spec(
    spec: &FigureSpec,
) -> Result<(Vec<f64>, Vec<f64>), LayoutError> {
    let grid = &spec.grid;
    if grid.nrows == 0 || grid.ncols == 0 {
        return Err(LayoutError::InvalidGrid(format!(
            "nrows ({}) and ncols ({}) must be >= 1",
            grid.nrows, grid.ncols
        )));
    }
    if let Some((w, h)) = spec.size_in {
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err(LayoutError::InvalidGrid(format!(
                "size_in ({w}, {h}) must be positive and finite"
            )));
        }
    } else if !grid.ref_width_in.is_finite()
        || grid.ref_width_in <= 0.0
        || !grid.ref_aspect.is_finite()
        || grid.ref_aspect <= 0.0
    {
        return Err(LayoutError::InvalidGrid(
            "ref_width_in and ref_aspect must be positive and finite".to_string(),
        ));
    }

    let width_ratios = if grid.width_ratios.is_empty() {
        vec![1.0; grid.ncols]
    } else if grid.width_ratios.len() != grid.ncols {
        return Err(LayoutError::InvalidGrid(format!(
            "width_ratios len ({}) != ncols ({})",
            grid.width_ratios.len(),
            grid.ncols
        )));
    } else {
        for &r in &grid.width_ratios {
            if !r.is_finite() || r <= 0.0 {
                return Err(LayoutError::InvalidGrid(
                    "width_ratios entries must be positive and finite".to_string(),
                ));
            }
        }
        grid.width_ratios.clone()
    };

    let height_ratios = if grid.height_ratios.is_empty() {
        vec![1.0; grid.nrows]
    } else if grid.height_ratios.len() != grid.nrows {
        return Err(LayoutError::InvalidGrid(format!(
            "height_ratios len ({}) != nrows ({})",
            grid.height_ratios.len(),
            grid.nrows
        )));
    } else {
        for &r in &grid.height_ratios {
            if !r.is_finite() || r <= 0.0 {
                return Err(LayoutError::InvalidGrid(
                    "height_ratios entries must be positive and finite".to_string(),
                ));
            }
        }
        grid.height_ratios.clone()
    };

    for ax in &spec.axes {
        let c = ax.cell;
        if c.rowspan == 0 || c.colspan == 0 {
            return Err(LayoutError::CellOutOfBounds(format!(
                "axes {} has zero rowspan or colspan",
                ax.id
            )));
        }
        if c.row + c.rowspan > grid.nrows || c.col + c.colspan > grid.ncols {
            return Err(LayoutError::CellOutOfBounds(format!(
                "axes {} cell ({}..{}, {}..{}) exceeds {}x{} grid",
                ax.id,
                c.row,
                c.row + c.rowspan,
                c.col,
                c.col + c.colspan,
                grid.nrows,
                grid.ncols
            )));
        }
    }

    Ok((width_ratios, height_ratios))
}

pub(in super::super) fn compute_panel_gap_pt(
    panel: &PanelSpec,
    host_ax: &AxesSpec,
    host_m: &AxesMetrics,
    theme: &Theme,
) -> f64 {
    let base_pad = if panel.pad_pt.is_finite() {
        panel.pad_pt.max(0.0)
    } else {
        0.0
    };
    if base_pad <= 0.0 {
        return 0.0;
    }
    let default_pad = theme.panel_pad_em * theme.font_size;
    let tick_mark = tick_mark_outward(theme);
    let (digit_w, tick_h) = measure_text("0", theme.tick_label_size, false, theme);
    let hide_panel_ticks = hides_cartesian_ticks(&panel.axes);
    let facing_clearance = match panel.side {
        Side::Right => {
            let host_overhang = host_m.last_xtick_half_w.max(0.5 * digit_w);
            let panel_overhang = 0.5 * digit_w;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share && !hide_panel_ticks {
                c = c.max(tick_mark + theme.tick_major_pad + 3.0 * digit_w);
            }
            c
        }
        Side::Left => {
            let host_overhang = host_m.first_xtick_half_w.max(0.5 * digit_w);
            let panel_overhang = 0.5 * digit_w;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share
                && host_m.ytick_space > 0.0
                && resolve_wcs_tick_placement(host_ax).y_tick_loc != Some(Side::Right)
            {
                c = c.max(host_m.ytick_space);
            }
            c
        }
        Side::Top => {
            let host_overhang = host_m.top_ytick_half_h.max(0.5 * tick_h);
            let panel_overhang = 0.5 * tick_h;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share && !hide_panel_ticks {
                c = c.max(tick_mark + theme.tick_major_pad + tick_h);
            }
            c
        }
        Side::Bottom => {
            let host_overhang = host_m.bot_ytick_half_h.max(0.5 * tick_h);
            let panel_overhang = 0.5 * tick_h;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share
                && host_m.xtick_space > 0.0
                && resolve_wcs_tick_placement(host_ax).x_tick_loc != Some(Side::Top)
            {
                c = c.max(host_m.xtick_space);
            }
            c
        }
    };
    base_pad.max(default_pad + facing_clearance)
}

pub(in super::super) fn panel_outer_extra_pt(panel: &PanelSpec, theme: &Theme) -> f64 {
    let ax = &panel.axes;
    match panel.side {
        Side::Top => {
            let is_bold_title = theme.title_weight == FontWeight::Bold;
            let mut title_h = 0.0_f64;
            for opt_t in [
                ax.config.title.as_deref(),
                ax.config.ltitle.as_deref(),
                ax.config.rtitle.as_deref(),
            ] {
                if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
                    let (_, h) = measure_text(t, theme.title_size, is_bold_title, theme);
                    title_h = title_h.max(h);
                }
            }
            let title_space = if title_h > 0.0 {
                effective_title_pad(ax, theme) + title_h
            } else {
                0.0
            };
            let top_ticks_space = if resolve_wcs_tick_placement(ax).x_tick_loc == Some(Side::Top) {
                let (_, tick_h) = measure_text("0", theme.tick_label_size, false, theme);
                tick_mark_outward(theme) + theme.tick_major_pad + tick_h
            } else {
                0.0
            };
            title_space + top_ticks_space
        }
        Side::Bottom => ax
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|t| theme.label_pad + measure_text(t, theme.label_size, false, theme).1)
            .unwrap_or(0.0),
        Side::Left | Side::Right => ax
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|t| theme.label_pad + measure_text(t, theme.label_size, false, theme).1)
            .unwrap_or(0.0),
    }
}

pub(in super::super) type SpanLabelDetection = (
    Option<(String, f64)>,
    Option<(String, f64)>,
    Vec<bool>,
    Vec<bool>,
);

pub(in super::super) fn detect_span_labels(
    spec: &FigureSpec,
    _bounds: &[ResolvedAxesBounds],
) -> SpanLabelDetection {
    let n = spec.axes.len();
    let mut keep_xlabel = vec![true; n];
    let mut keep_ylabel = vec![true; n];
    let mut span_x_text: Option<(String, f64)> = None;
    let mut span_y_text: Option<(String, f64)> = None;

    let share_x_lvl = spec.grid.share_x_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_x == ShareMode::None {
            0
        } else {
            3
        },
    );
    let share_y_lvl = spec.grid.share_y_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_y == ShareMode::None {
            0
        } else {
            3
        },
    );

    // At share >= 1 ("labels", "limits", True/3, "all"/4), suppress interior duplicate
    // xlabels/ylabels on axes that have a cartesian neighbor below (for x) or to the left (for y).
    if share_x_lvl >= 1 {
        for (idx, ax) in spec.axes.iter().enumerate() {
            if !matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) || is_pie_only(ax)
            {
                continue;
            }
            let has_xlabel = ax
                .config
                .xlabel
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            if !has_xlabel {
                continue;
            }
            let has_below_with_xlabel = spec.axes.iter().enumerate().any(|(j, other)| {
                j != idx
                    && matches!(
                        other.projection,
                        AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
                    )
                    && !is_pie_only(other)
                    && other.cell.row >= ax.cell.row + ax.cell.rowspan
                    && cells_overlap_cols(ax, other)
                    && other
                        .config
                        .xlabel
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
            });
            if has_below_with_xlabel {
                keep_xlabel[idx] = false;
            }
        }
    }

    if share_y_lvl >= 1 {
        for (idx, ax) in spec.axes.iter().enumerate() {
            if !matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) || is_pie_only(ax)
            {
                continue;
            }
            let has_ylabel = ax
                .config
                .ylabel
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            if !has_ylabel {
                continue;
            }
            let has_left_with_ylabel = spec.axes.iter().enumerate().any(|(j, other)| {
                j != idx
                    && matches!(
                        other.projection,
                        AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
                    )
                    && !is_pie_only(other)
                    && other.cell.col + other.cell.colspan <= ax.cell.col
                    && cells_overlap_rows(ax, other)
                    && other
                        .config
                        .ylabel
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
            });
            if has_left_with_ylabel {
                keep_ylabel[idx] = false;
            }
        }
    }

    let allow_span_x = spec.grid.span_x && spec.grid.share_x_level != Some(0);
    let allow_span_y = spec.grid.span_y && spec.grid.share_y_level != Some(0);

    if allow_span_x {
        let bottom_indices: Vec<usize> = spec
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| ax.cell.row + ax.cell.rowspan == spec.grid.nrows)
            .map(|(i, _)| i)
            .collect();

        if bottom_indices.len() >= 2 {
            let mut candidate: Option<(&str, f64)> = None;
            let mut valid = true;
            let mut match_count = 0usize;
            for &idx in &bottom_indices {
                let ax_i = &spec.axes[idx];
                match ax_i
                    .config
                    .xlabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(lbl) => {
                        let rot = effective_xlabel_rotation(ax_i);
                        if let Some((prev_lbl, prev_rot)) = candidate {
                            if prev_lbl != lbl || (prev_rot - rot).abs() > 1e-6 {
                                valid = false;
                                break;
                            }
                        } else {
                            candidate = Some((lbl, rot));
                        }
                        match_count += 1;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid
                && match_count >= 2
                && let Some((lbl, rot)) = candidate
            {
                span_x_text = Some((lbl.to_string(), rot));
                for &idx in &bottom_indices {
                    keep_xlabel[idx] = false;
                }
                // Suppress identical redundant xlabels on all other axes too (e.g. unshared span=True)
                for (idx, ax) in spec.axes.iter().enumerate() {
                    if ax.config.xlabel.as_deref().map(str::trim) == Some(lbl)
                        && (effective_xlabel_rotation(ax) - rot).abs() <= 1e-6
                    {
                        keep_xlabel[idx] = false;
                    }
                }
            }
        }
    }

    if allow_span_y {
        let left_indices: Vec<usize> = spec
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| ax.cell.col == 0)
            .map(|(i, _)| i)
            .collect();

        if left_indices.len() >= 2 {
            let mut candidate: Option<(&str, f64)> = None;
            let mut valid = true;
            let mut match_count = 0usize;
            for &idx in &left_indices {
                let ax_i = &spec.axes[idx];
                match ax_i
                    .config
                    .ylabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(lbl) => {
                        let rot = effective_ylabel_rotation(ax_i);
                        if let Some((prev_lbl, prev_rot)) = candidate {
                            if prev_lbl != lbl || (prev_rot - rot).abs() > 1e-6 {
                                valid = false;
                                break;
                            }
                        } else {
                            candidate = Some((lbl, rot));
                        }
                        match_count += 1;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid
                && match_count >= 2
                && let Some((lbl, rot)) = candidate
            {
                span_y_text = Some((lbl.to_string(), rot));
                for &idx in &left_indices {
                    keep_ylabel[idx] = false;
                }
                // Suppress identical redundant ylabels on all other axes too (e.g. unshared span=True)
                for (idx, ax) in spec.axes.iter().enumerate() {
                    if ax.config.ylabel.as_deref().map(str::trim) == Some(lbl)
                        && (effective_ylabel_rotation(ax) - rot).abs() <= 1e-6
                    {
                        keep_ylabel[idx] = false;
                    }
                }
            }
        }
    }

    (span_x_text, span_y_text, keep_xlabel, keep_ylabel)
}
