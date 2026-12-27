use super::*;

pub(super) fn validate_spec(spec: &FigureSpec) -> Result<(Vec<f64>, Vec<f64>), LayoutError> {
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

pub(super) fn compute_panel_gap_pt(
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

pub(super) fn panel_outer_extra_pt(panel: &PanelSpec, theme: &Theme) -> f64 {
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

#[allow(clippy::type_complexity)]
pub(super) fn detect_span_labels(
    spec: &FigureSpec,
    _bounds: &[ResolvedAxesBounds],
) -> (
    Option<(String, f64)>,
    Option<(String, f64)>,
    Vec<bool>,
    Vec<bool>,
) {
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

pub(super) fn fit_box_to_target_aspect(plot_box: Rect, target_box_aspect: f64) -> Rect {
    if !target_box_aspect.is_finite()
        || target_box_aspect <= 0.0
        || plot_box.width <= 0.0
        || plot_box.height <= 0.0
    {
        return plot_box;
    }
    let current_box_aspect = plot_box.width / plot_box.height;
    if current_box_aspect > target_box_aspect {
        let new_w = plot_box.height * target_box_aspect;
        let dx = 0.5 * (plot_box.width - new_w);
        Rect::new(plot_box.x + dx, plot_box.y, new_w, plot_box.height)
    } else {
        let new_h = plot_box.width / target_box_aspect;
        let dy = 0.5 * (plot_box.height - new_h);
        Rect::new(plot_box.x, plot_box.y + dy, plot_box.width, new_h)
    }
}

pub(super) fn adjust_plot_box_aspect(
    plot_box: Rect,
    aspect: Option<f64>,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> Rect {
    let Some(a) = aspect.filter(|v| v.is_finite() && *v > 0.0) else {
        return plot_box;
    };
    let x_span = (x_bounds.1 - x_bounds.0).abs();
    let y_span = (y_bounds.1 - y_bounds.0).abs();
    if x_span < 1e-12 || y_span < 1e-12 {
        return plot_box;
    }
    fit_box_to_target_aspect(plot_box, x_span / (a * y_span))
}

pub(super) fn adjust_plot_box_for_axes(
    cell_rect: Rect,
    ax: &AxesSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> Rect {
    if ax.config.aspect.is_some() {
        return adjust_plot_box_aspect(cell_rect, ax.config.aspect, x_bounds, y_bounds);
    }
    if matches!(
        ax.projection,
        AxesProjection::Polar | AxesProjection::Globe3D { .. }
    ) || is_pie_only(ax)
    {
        return fit_box_to_target_aspect(cell_rect, 1.0);
    }
    if let AxesProjection::Taylor { quadrant, .. } = &ax.projection {
        let target = if *quadrant == 2 { 2.0 } else { 1.0 };
        return fit_box_to_target_aspect(cell_rect, target);
    }
    if matches!(
        ax.projection,
        AxesProjection::Geo { .. } | AxesProjection::Wcs(_)
    ) {
        return adjust_plot_box_aspect(cell_rect, Some(1.0), x_bounds, y_bounds);
    }
    cell_rect
}

pub(super) fn build_panel_axes_layout(
    panel: &PanelSpec,
    panel_rb: &ResolvedAxesBounds,
    panel_box: Rect,
    theme: &Theme,
) -> AxesLayout {
    let ax = &panel.axes;
    let x_bar_cats = bar_category_ticks_for_axis(ax, false);
    let y_bar_cats = bar_category_ticks_for_axis(ax, true);
    let x_tick_fs = ax
        .config
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let y_tick_fs = ax
        .config
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_target = auto_tick_target(panel_box.width, x_tick_fs, true);
    let y_target = auto_tick_target(panel_box.height, y_tick_fs, false);
    let mut x_ticks = build_ticks(
        panel_rb.x_bounds,
        &ax.config.xscale,
        ax.config.xticks.as_ref(),
        ax.config.xticklabels.as_ref(),
        x_bar_cats,
        ax.config.x_locator.as_ref(),
        ax.config.x_formatter.as_ref(),
        x_target,
    );
    let mut y_ticks = build_ticks(
        panel_rb.y_bounds,
        &ax.config.yscale,
        ax.config.yticks.as_ref(),
        ax.config.yticklabels.as_ref(),
        y_bar_cats,
        ax.config.y_locator.as_ref(),
        ax.config.y_formatter.as_ref(),
        y_target,
    );
    filter_ticks_to_spine_bounds(&mut x_ticks, ax.config.x_bounds);
    filter_ticks_to_spine_bounds(&mut y_ticks, ax.config.y_bounds);
    let z_ticks = panel_rb
        .z_bounds
        .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 5));

    let show_x_ticklabels = panel_rb.show_x_ticklabels
        && !(panel.share && matches!(panel.side, Side::Top))
        && ax.config.xtick_label_loc != Some(TickLoc::Neither);
    let show_y_ticklabels = panel_rb.show_y_ticklabels
        && !(panel.share && matches!(panel.side, Side::Right))
        && ax.config.ytick_label_loc != Some(TickLoc::Neither);

    let tick_mark = tick_mark_outward(theme);
    let xtick_space = if show_x_ticklabels && !x_ticks.major.is_empty() {
        let max_h = x_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, x_tick_fs, false, theme).1)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else {
        0.0
    };
    let ytick_space = if show_y_ticklabels && !y_ticks.major.is_empty() {
        let max_w = y_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, y_tick_fs, false, theme).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else {
        0.0
    };
    let xtick_top = if ax.config.x_tick_loc == Some(Side::Top) {
        xtick_space
    } else {
        0.0
    };
    let xtick_bottom = if ax.config.x_tick_loc == Some(Side::Top) {
        0.0
    } else {
        xtick_space
    };

    let eff_title_weight = effective_title_weight(ax, theme);
    let eff_title_color = effective_title_color(ax, theme);
    let is_bold_title = eff_title_weight == FontWeight::Bold;
    let title_pad = effective_title_pad(ax, theme);
    let mut panel_top_title_h = 0.0_f64;
    for opt_t in [
        ax.config.title.as_deref(),
        ax.config.ltitle.as_deref(),
        ax.config.rtitle.as_deref(),
    ] {
        if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
            let (_, th) = measure_text(t, theme.title_size, is_bold_title, theme);
            panel_top_title_h = panel_top_title_h.max(th);
        }
    }
    let outer_ty = panel_box.y - xtick_top - title_pad - 0.5 * panel_top_title_h;

    let title = ax
        .config
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let tx = match ax.config.title_align {
                TextAlign::Left => panel_box.x,
                TextAlign::Center => panel_box.center_x(),
                TextAlign::Right => panel_box.right(),
            };
            PositionedText {
                text: text.to_string(),
                x: tx,
                y: outer_ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: ax.config.title_align,
                rotation_deg: 0.0,
            }
        });

    let mut extra_titles = Vec::new();
    if let Some(t) = ax
        .config
        .ltitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: panel_box.x,
            y: outer_ty,
            font_size: theme.title_size,
            weight: eff_title_weight,
            color: eff_title_color,
            align: TextAlign::Left,
            rotation_deg: 0.0,
        });
    }
    if let Some(t) = ax
        .config
        .rtitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: panel_box.right(),
            y: outer_ty,
            font_size: theme.title_size,
            weight: eff_title_weight,
            color: eff_title_color,
            align: TextAlign::Right,
            rotation_deg: 0.0,
        });
    }
    let in_pad = 5.0;
    let inner_specs: [(&Option<String>, f64, bool, TextAlign); 6] = [
        (
            &ax.config.ultitle,
            panel_box.x + in_pad,
            true,
            TextAlign::Left,
        ),
        (
            &ax.config.uctitle,
            panel_box.center_x(),
            true,
            TextAlign::Center,
        ),
        (
            &ax.config.urtitle,
            panel_box.right() - in_pad,
            true,
            TextAlign::Right,
        ),
        (
            &ax.config.lltitle,
            panel_box.x + in_pad,
            false,
            TextAlign::Left,
        ),
        (
            &ax.config.lctitle,
            panel_box.center_x(),
            false,
            TextAlign::Center,
        ),
        (
            &ax.config.lrtitle,
            panel_box.right() - in_pad,
            false,
            TextAlign::Right,
        ),
    ];
    for (opt_s, tx, is_top, align) in inner_specs {
        if let Some(t) = opt_s.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let (_, th) = measure_text(t, theme.title_size, is_bold_title, theme);
            let ty = if is_top {
                panel_box.y + in_pad + 0.5 * th
            } else {
                panel_box.bottom() - in_pad - 0.5 * th
            };
            extra_titles.push(PositionedText {
                text: t.to_string(),
                x: tx,
                y: ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align,
                rotation_deg: 0.0,
            });
        }
    }

    let xlabel = ax
        .config
        .xlabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let fs = ax
                .config
                .xlabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size);
            let rot = effective_xlabel_rotation(ax);
            let (lw, lh) = measure_text(text, fs, false, theme);
            let (_, rot_h) = rotated_label_extents(lw, lh, rot);
            PositionedText {
                text: text.to_string(),
                x: ax
                    .config
                    .xlabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| panel_box.x + f * panel_box.width)
                    .unwrap_or_else(|| panel_box.center_x()),
                y: panel_box.bottom()
                    + xtick_bottom
                    + effective_label_pad_x(ax, theme)
                    + 0.5 * rot_h,
                font_size: fs,
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .xlabel_color
                    .or(ax.config.x_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: rot,
            }
        });

    let ylabel = ax
        .config
        .ylabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let fs = ax
                .config
                .ylabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size);
            let rot = effective_ylabel_rotation(ax);
            let (lw, lh) = measure_text(text, fs, false, theme);
            let (rot_w, _) = rotated_label_extents(lw, lh, rot);
            PositionedText {
                text: text.to_string(),
                x: panel_box.x - ytick_space - effective_label_pad_y(ax, theme) - 0.5 * rot_w,
                y: ax
                    .config
                    .ylabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| panel_box.y + (1.0 - f) * panel_box.height)
                    .unwrap_or_else(|| panel_box.center_y()),
                font_size: fs,
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .ylabel_color
                    .or(ax.config.y_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: rot,
            }
        });

    AxesLayout {
        axes_id: ax.id,
        plot_box: panel_box,
        outer_box: panel_box,
        x_bounds: panel_rb.x_bounds,
        y_bounds: panel_rb.y_bounds,
        z_bounds: panel_rb.z_bounds,
        x_ticks,
        y_ticks,
        z_ticks,
        show_x_ticklabels,
        show_y_ticklabels,
        title,
        extra_titles,
        abc_label: None,
        xlabel,
        ylabel,
        twin_x: None,
        twin_y: None,
        extra_twins: Vec::new(),
        spine_offsets: ax.config.spine_offsets.clone(),
        panels: Vec::new(),
        insets: Vec::new(),
        secondary_axes: Vec::new(),
        grid_minor_x: ax.config.grid_minor_x.unwrap_or(false),
        grid_minor_y: ax.config.grid_minor_y.unwrap_or(false),
        tick_rotation_x: ax.config.tick_rotation_x,
        tick_rotation_y: ax.config.tick_rotation_y,
        spine_x_bounds: ax.config.x_bounds,
        spine_y_bounds: ax.config.y_bounds,
        x_spine_loc: ax.config.x_spine_loc.clone(),
        y_spine_loc: ax.config.y_spine_loc.clone(),
        x_tick_loc: ax.config.x_tick_loc,
        y_tick_loc: ax.config.y_tick_loc,
        xtick_loc: ax.config.xtick_loc,
        ytick_loc: ax.config.ytick_loc,
        xtick_label_loc: ax.config.xtick_label_loc,
        ytick_label_loc: ax.config.ytick_label_loc,
        tick_dir_x: ax.config.tick_dir_x,
        tick_dir_y: ax.config.tick_dir_y,
        tick_label_size_x: ax.config.tick_label_size_x,
        tick_label_size_y: ax.config.tick_label_size_y,
        tick_label_weight_x: ax.config.tick_label_weight_x,
        tick_label_weight_y: ax.config.tick_label_weight_y,
        xtick_len_pt: ax.config.xtick_len_pt,
        ytick_len_pt: ax.config.ytick_len_pt,
        xtick_minor_len_pt: ax.config.xtick_minor_len_pt,
        ytick_minor_len_pt: ax.config.ytick_minor_len_pt,
        xtick_width_pt: ax.config.xtick_width_pt,
        ytick_width_pt: ax.config.ytick_width_pt,
        title_border: ax.config.title_border,
        title_bbox: ax.config.title_bbox,
        abc_border: ax.config.abc_border,
        abc_bbox: ax.config.abc_bbox,
        grid_linestyle: ax.config.grid_linestyle,
        grid_linewidth: ax.config.grid_linewidth,
        grid_alpha: ax.config.grid_alpha,
        title_weight: ax.config.title_weight,
        title_color: ax.config.title_color,
        label_pad_x: ax.config.label_pad_x,
        label_pad_y: ax.config.label_pad_y,
        abc_size: ax.config.abc_size,
        abc_color: ax.config.abc_color,
        spine_linewidth: ax.config.spine_linewidth,
        spine_lw_bottom: ax.config.spine_lw_bottom,
        spine_lw_top: ax.config.spine_lw_top,
        spine_lw_left: ax.config.spine_lw_left,
        spine_lw_right: ax.config.spine_lw_right,
        grid_linestyle_x: ax.config.grid_linestyle_x,
        grid_linestyle_y: ax.config.grid_linestyle_y,
        grid_linewidth_x: ax.config.grid_linewidth_x,
        grid_linewidth_y: ax.config.grid_linewidth_y,
        grid_alpha_x: ax.config.grid_alpha_x,
        grid_alpha_y: ax.config.grid_alpha_y,
        grid_color_x: ax.config.grid_color_x,
        grid_color_y: ax.config.grid_color_y,
        geo_labels: crate::geo_labels::solve_geo_edge_labels(
            ax,
            panel_box,
            panel_rb.x_bounds,
            panel_rb.y_bounds,
            theme,
        ),
    }
}
