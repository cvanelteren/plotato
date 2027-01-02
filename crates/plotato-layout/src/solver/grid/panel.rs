use super::super::*;

pub(in super::super) fn fit_box_to_target_aspect(plot_box: Rect, target_box_aspect: f64) -> Rect {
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

pub(in super::super) fn adjust_plot_box_aspect(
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

pub(in super::super) fn adjust_plot_box_for_axes(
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

pub(in super::super) fn build_panel_axes_layout(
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
        figure_size_pt: (0.0, 0.0),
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
