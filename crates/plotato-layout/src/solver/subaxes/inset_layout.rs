use super::super::*;
use super::geo_connectors::compute_geo_zoom_connectors;
use super::insets::{compute_zoom_connectors, map_data_to_canvas_x, map_data_to_canvas_y};

pub(in crate::solver) fn build_inset_layout(
    host_ax: &AxesSpec,
    host_box: Rect,
    host_rb: &ResolvedAxesBounds,
    inset: &InsetSpec,
    inset_rb: &ResolvedAxesBounds,
    figure_rect: Rect,
    theme: &Theme,
) -> InsetLayout {
    let ref_box = if inset.bounds_in_figure {
        figure_rect
    } else {
        host_box
    };
    let [fx, fy, fw, fh] = inset.bounds_frac;
    let ix = ref_box.x + fx * ref_box.width;
    let iy = ref_box.y + (1.0 - fy - fh) * ref_box.height;
    let iw = (fw * ref_box.width).max(1.0);
    let ih = (fh * ref_box.height).max(1.0);
    let raw_inset_box = Rect::new(ix, iy, iw, ih);
    let ax = &inset.axes;
    let inset_box =
        adjust_plot_box_for_axes(raw_inset_box, ax, inset_rb.x_bounds, inset_rb.y_bounds);

    let (x_ticks, y_ticks) = if !ax.config.axis_on {
        (
            TickResult {
                major: Vec::new(),
                minor: Vec::new(),
                step: 1.0,
            },
            TickResult {
                major: Vec::new(),
                minor: Vec::new(),
                step: 1.0,
            },
        )
    } else {
        let x_bar_cats = bar_category_ticks_for_axis(ax, false);
        let y_bar_cats = bar_category_ticks_for_axis(ax, true);
        let x_target = ((inset_box.width / 28.0).floor() as usize).clamp(3, 4);
        let y_target = ((inset_box.height / 24.0).floor() as usize).clamp(3, 4);
        let mut x_ticks = build_ticks(
            inset_rb.x_bounds,
            &ax.config.xscale,
            ax.config.xticks.as_ref(),
            ax.config.xticklabels.as_ref(),
            x_bar_cats,
            ax.config.x_locator.as_ref(),
            ax.config.x_formatter.as_ref(),
            x_target,
        );
        let mut y_ticks = build_ticks(
            inset_rb.y_bounds,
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
        (x_ticks, y_ticks)
    };
    let z_ticks = inset_rb
        .z_bounds
        .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 4));

    let tick_mark = tick_mark_outward(theme);
    let xtick_space = if inset_rb.show_x_ticklabels && !x_ticks.major.is_empty() {
        let max_h = x_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).1)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else {
        0.0
    };
    let ytick_space = if inset_rb.show_y_ticklabels && !y_ticks.major.is_empty() {
        let max_w = y_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else {
        0.0
    };

    let eff_title_weight = effective_title_weight(ax, theme);
    let eff_title_color = effective_title_color(ax, theme);
    let eff_title_pad = effective_title_pad(ax, theme);
    let is_bold_title = eff_title_weight == FontWeight::Bold;

    let title = ax
        .config
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let (_, th) = measure_text(text, theme.title_size, is_bold_title, theme);
            let tx = match ax.config.title_align {
                TextAlign::Left => inset_box.x,
                TextAlign::Center => inset_box.center_x(),
                TextAlign::Right => inset_box.right(),
            };
            PositionedText {
                text: text.to_string(),
                x: tx,
                y: inset_box.y - eff_title_pad - 0.5 * th,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: ax.config.title_align,
                rotation_deg: 0.0,
            }
        });

    let mut extra_titles = Vec::new();
    let outer_title_h = [
        ax.config.title.as_deref(),
        ax.config.ltitle.as_deref(),
        ax.config.rtitle.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .filter(|s| !s.is_empty())
    .map(|t| measure_text(t, theme.title_size, is_bold_title, theme).1)
    .fold(0.0_f64, f64::max);
    let outer_ty = inset_box.y - eff_title_pad - 0.5 * outer_title_h;
    if let Some(t) = ax
        .config
        .ltitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: inset_box.x,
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
            x: inset_box.right(),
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
            inset_box.x + in_pad,
            true,
            TextAlign::Left,
        ),
        (
            &ax.config.uctitle,
            inset_box.center_x(),
            true,
            TextAlign::Center,
        ),
        (
            &ax.config.urtitle,
            inset_box.right() - in_pad,
            true,
            TextAlign::Right,
        ),
        (
            &ax.config.lltitle,
            inset_box.x + in_pad,
            false,
            TextAlign::Left,
        ),
        (
            &ax.config.lctitle,
            inset_box.center_x(),
            false,
            TextAlign::Center,
        ),
        (
            &ax.config.lrtitle,
            inset_box.right() - in_pad,
            false,
            TextAlign::Right,
        ),
    ];
    for (opt_s, tx, is_top, align) in inner_specs {
        if let Some(t) = opt_s.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let (_, th) = measure_text(t, theme.title_size, is_bold_title, theme);
            let ty = if is_top {
                inset_box.y + in_pad + 0.5 * th
            } else {
                inset_box.bottom() - in_pad - 0.5 * th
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

    let xlabel = if ax.config.axis_on {
        ax.config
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
                        .map(|f| inset_box.x + f * inset_box.width)
                        .unwrap_or_else(|| inset_box.center_x()),
                    y: inset_box.bottom()
                        + xtick_space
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
            })
    } else {
        None
    };

    let ylabel = if ax.config.axis_on {
        ax.config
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
                    x: inset_box.x - ytick_space - effective_label_pad_y(ax, theme) - 0.5 * rot_w,
                    y: ax
                        .config
                        .ylabel_pos
                        .filter(|v| v.is_finite())
                        .map(|f| inset_box.y + (1.0 - f) * inset_box.height)
                        .unwrap_or_else(|| inset_box.center_y()),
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
            })
    } else {
        None
    };

    let nested_insets: Vec<InsetLayout> = ax
        .insets
        .iter()
        .enumerate()
        .map(|(idx, child)| {
            build_inset_layout(
                ax,
                inset_box,
                inset_rb,
                child,
                &inset_rb.inset_bounds[idx],
                figure_rect,
                theme,
            )
        })
        .collect();

    let (indicator_rect, connectors) = if inset.indicate_zoom {
        if let (
            AxesProjection::Geo {
                projection: host_proj,
                center_lon: host_clon,
                ..
            },
            AxesProjection::Geo {
                lonlim: Some(lonlim),
                latlim: Some(latlim),
                ..
            },
        ) = (&host_ax.projection, &inset.axes.projection)
        {
            let conns = compute_geo_zoom_connectors(
                host_ax,
                host_box,
                host_rb,
                inset_box,
                (*host_proj, *host_clon),
                (*lonlim, *latlim),
            );
            (None, conns)
        } else {
            let cx0 = map_data_to_canvas_x(
                inset_rb.x_bounds.0,
                host_rb.x_bounds,
                &host_ax.config.xscale,
                host_ax.config.invert_x,
                host_box,
            );
            let cx1 = map_data_to_canvas_x(
                inset_rb.x_bounds.1,
                host_rb.x_bounds,
                &host_ax.config.xscale,
                host_ax.config.invert_x,
                host_box,
            );
            let cy0 = map_data_to_canvas_y(
                inset_rb.y_bounds.0,
                host_rb.y_bounds,
                &host_ax.config.yscale,
                host_ax.config.invert_y,
                host_box,
            );
            let cy1 = map_data_to_canvas_y(
                inset_rb.y_bounds.1,
                host_rb.y_bounds,
                &host_ax.config.yscale,
                host_ax.config.invert_y,
                host_box,
            );
            let rx0 = cx0.min(cx1).clamp(host_box.x, host_box.right());
            let rx1 = cx0.max(cx1).clamp(host_box.x, host_box.right());
            let ry0 = cy0.min(cy1).clamp(host_box.y, host_box.bottom());
            let ry1 = cy0.max(cy1).clamp(host_box.y, host_box.bottom());
            let ind = Rect::new(rx0, ry0, (rx1 - rx0).max(0.0), (ry1 - ry0).max(0.0));
            let conns = compute_zoom_connectors(ind, inset_box);
            (Some(ind), conns)
        }
    } else {
        (None, Vec::new())
    };

    let inset_axes_layout = AxesLayout {
        axes_id: ax.id,
        plot_box: inset_box,
        outer_box: inset_box,
        figure_size_pt: (figure_rect.width, figure_rect.height),
        x_bounds: inset_rb.x_bounds,
        y_bounds: inset_rb.y_bounds,
        z_bounds: inset_rb.z_bounds,
        x_ticks,
        y_ticks,
        z_ticks,
        show_x_ticklabels: ax.config.axis_on
            && inset_rb.show_x_ticklabels
            && ax.config.xtick_label_loc != Some(TickLoc::Neither),
        show_y_ticklabels: ax.config.axis_on
            && inset_rb.show_y_ticklabels
            && ax.config.ytick_label_loc != Some(TickLoc::Neither),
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
        insets: nested_insets,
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
            inset_box,
            inset_rb.x_bounds,
            inset_rb.y_bounds,
            theme,
        ),
    };

    InsetLayout {
        axes: Box::new(inset_axes_layout),
        indicator_rect,
        connectors,
    }
}
