use super::super::super::*;
use super::super::dimensions::SolvedDimensions;
use super::super::ticks::SolvedTicks;
use super::panels::{PanelBuildParams, build_axes_panels, build_extra_titles};

pub(in super::super) struct AxesBuildContext<'a> {
    pub(in super::super) spec: &'a FigureSpec,
    pub(in super::super) resolved_bounds: &'a [ResolvedAxesBounds],
    pub(in super::super) metrics: &'a [AxesMetrics],
    pub(in super::super) abc_texts: &'a [Option<String>],
    pub(in super::super) abc_locs: &'a [Option<AbcLocation>],
    pub(in super::super) keep_xlabel: &'a [bool],
    pub(in super::super) keep_ylabel: &'a [bool],
    pub(in super::super) dims: &'a SolvedDimensions,
    pub(in super::super) theme: &'a Theme,
    pub(in super::super) default_grid_minor: bool,
}

pub(in super::super) fn build_all_axes_layouts(
    ctx: &AxesBuildContext<'_>,
    ticks: SolvedTicks,
) -> Vec<AxesLayout> {
    let SolvedTicks {
        x_ticks_all,
        y_ticks_all,
        z_ticks_all,
        twin_x_ticks_all,
        twin_y_ticks_all,
        extra_twin_ticks_all,
        est_axes_dims: _,
    } = ticks;

    let n_axes = ctx.spec.axes.len();
    assert_eq!(
        x_ticks_all.len(),
        n_axes,
        "x_ticks_all length must match axes count"
    );
    assert_eq!(
        y_ticks_all.len(),
        n_axes,
        "y_ticks_all length must match axes count"
    );
    assert_eq!(
        z_ticks_all.len(),
        n_axes,
        "z_ticks_all length must match axes count"
    );

    let mut axes_layouts = Vec::with_capacity(n_axes);
    for (i, ((ax, x_ticks), (y_ticks, z_ticks))) in ctx
        .spec
        .axes
        .iter()
        .zip(x_ticks_all)
        .zip(y_ticks_all.into_iter().zip(z_ticks_all))
        .enumerate()
    {
        axes_layouts.push(build_single_axes_layout(
            ctx,
            i,
            ax,
            AxesTickBundle {
                x_ticks,
                y_ticks,
                z_ticks,
                twin_x_ticks: twin_x_ticks_all[i].as_ref(),
                twin_y_ticks: twin_y_ticks_all[i].as_ref(),
                extra_twin_ticks: &extra_twin_ticks_all[i],
            },
        ));
    }

    axes_layouts
}

struct AxesTickBundle<'a> {
    x_ticks: TickResult,
    y_ticks: TickResult,
    z_ticks: Option<TickResult>,
    twin_x_ticks: Option<&'a TickResult>,
    twin_y_ticks: Option<&'a TickResult>,
    extra_twin_ticks: &'a [(TwinKind, TickResult)],
}

fn build_single_axes_layout(
    ctx: &AxesBuildContext<'_>,
    i: usize,
    ax: &AxesSpec,
    ticks: AxesTickBundle<'_>,
) -> AxesLayout {
    let AxesTickBundle {
        x_ticks,
        y_ticks,
        z_ticks,
        twin_x_ticks,
        twin_y_ticks,
        extra_twin_ticks,
    } = ticks;
    let dims = ctx.dims;
    let theme = ctx.theme;
    let figure_width_pt = dims.figure_width_pt;
    let figure_height_pt = dims.figure_height_pt;

    let c_start = ax.cell.col;
    let c_end = ax.cell.col + ax.cell.colspan - 1;
    let r_start = ax.cell.row;
    let r_end = ax.cell.row + ax.cell.rowspan - 1;

    let px = dims.col_x[c_start];
    let py = dims.row_y[r_start];
    let pr = (dims.col_x[c_end] + dims.col_w[c_end]).min(figure_width_pt);
    let pb = (dims.row_y[r_end] + dims.row_h[r_end]).min(figure_height_pt);
    let cell_w = if pr - px >= 1.0 {
        pr - px
    } else {
        (pr - px).max(1.0).min((figure_width_pt - px).max(0.0))
    };
    let cell_h = if pb - py >= 1.0 {
        pb - py
    } else {
        (pb - py).max(1.0).min((figure_height_pt - py).max(0.0))
    };
    let cell_rect = Rect::new(px, py, cell_w, cell_h);

    let rb = &ctx.resolved_bounds[i];
    let plot_box = adjust_plot_box_for_axes(cell_rect, ax, rb.x_bounds, rb.y_bounds);
    let m = &ctx.metrics[i];
    let ax_abc_loc = ctx.abc_locs[i];

    let wp = resolve_wcs_tick_placement(ax);
    let (x_tick_bot, x_tick_top) = resolve_x_tick_sides(wp.x_tick_loc, ax.config.xtick_loc);
    let (x_lbl_bot, x_lbl_top) = resolve_x_tick_label_sides(
        wp.show_x_ticklabels,
        wp.x_tick_loc,
        ax.config.xtick_loc,
        ax.config.xtick_label_loc,
    );
    let (y_tick_left, y_tick_right) = resolve_y_tick_sides(wp.y_tick_loc, ax.config.ytick_loc);
    let (y_lbl_left, y_lbl_right) = resolve_y_tick_label_sides(
        wp.show_y_ticklabels,
        wp.y_tick_loc,
        ax.config.ytick_loc,
        ax.config.ytick_label_loc,
    );
    let x_ticks_on_top = (x_lbl_top || x_tick_top) && !(x_lbl_bot || x_tick_bot);
    let y_ticks_on_right = (y_lbl_right || y_tick_right) && !(y_lbl_left || y_tick_left);
    let xtick_bottom = if x_lbl_bot || x_tick_bot {
        m.xtick_space
    } else {
        0.0
    };
    let xtick_top = if x_lbl_top || x_tick_top {
        m.xtick_space
    } else {
        0.0
    };
    let ytick_left = if y_lbl_left || y_tick_left {
        m.ytick_space
    } else {
        0.0
    };
    let ytick_right = if y_lbl_right || y_tick_right {
        m.ytick_space
    } else {
        0.0
    };

    let outer_left_abc_space =
        if matches!(ax_abc_loc, Some(AbcLocation::OuterLeft)) && m.abc_w > 0.0 {
            ytick_left + 4.0 + m.abc_w
        } else {
            0.0
        };
    let outer_right_abc_space =
        if matches!(ax_abc_loc, Some(AbcLocation::OuterRight)) && m.abc_w > 0.0 {
            ytick_right + m.twin_x_space + 4.0 + m.abc_w
        } else {
            0.0
        };
    let chrome = m.side_chrome(ax);
    let above_plot = chrome.top + m.sec_axes.top + m.panels.top + m.guides.top;

    let ox = (plot_box.x
        - (chrome.left + m.sec_axes.left + m.panels.left + m.guides.left)
            .max(m.first_xtick_half_w)
            .max(outer_left_abc_space))
    .max(0.0);
    let oy = (plot_box.y - (above_plot + m.top_text_space).max(m.top_ytick_half_h)).max(0.0);
    let oright = (plot_box.right()
        + (chrome.right + m.sec_axes.right + m.panels.right + m.guides.right)
            .max(m.last_xtick_half_w)
            .max(outer_right_abc_space))
    .min(figure_width_pt);
    let obottom = (plot_box.bottom()
        + (chrome.bottom + m.sec_axes.bottom + m.panels.bottom + m.guides.bottom)
            .max(m.bot_ytick_half_h))
    .min(figure_height_pt);
    let outer_box = Rect::new(
        ox,
        oy,
        (oright - ox).max(plot_box.width),
        (obottom - oy).max(plot_box.height),
    );

    let title_pad = effective_title_pad(ax, theme);
    let has_top_panels = ax.panels.iter().any(|p| p.side == Side::Top);
    let title_deflected_below = !ax.config.title_above && has_top_panels;
    let title_base_y = if title_deflected_below {
        plot_box.y - xtick_top - m.extra_pad.top - m.twin_y_space - m.sec_axes.top
    } else {
        plot_box.y - above_plot
    };
    let outer_title_y = title_base_y - title_pad - 0.5 * m.top_text_h;

    let abc_label = ctx.abc_texts[i].as_ref().map(|text| {
        let loc = ax_abc_loc.unwrap_or(AbcLocation::UpperLeftOuter);
        let outer_y = outer_title_y;
        let side_y = if m.top_text_h > 0.0 {
            outer_y
        } else {
            plot_box.y + 0.5 * m.abc_h
        };
        let (x, y, align) = match loc {
            AbcLocation::UpperLeftOuter => (plot_box.x, outer_y, TextAlign::Left),
            AbcLocation::CenterOuter => (plot_box.center_x(), outer_y, TextAlign::Center),
            AbcLocation::UpperRightOuter => (plot_box.right(), outer_y, TextAlign::Right),
            AbcLocation::OuterLeft => (plot_box.x - ytick_left - 4.0, side_y, TextAlign::Right),
            AbcLocation::OuterRight => (
                plot_box.right() + ytick_right + m.twin_x_space + 4.0,
                side_y,
                TextAlign::Left,
            ),
            AbcLocation::UpperLeftInner => (
                plot_box.x + 5.0,
                plot_box.y + 5.0 + 0.5 * m.abc_h,
                TextAlign::Left,
            ),
            AbcLocation::UpperCenterInner => (
                plot_box.center_x(),
                plot_box.y + 5.0 + 0.5 * m.abc_h,
                TextAlign::Center,
            ),
            AbcLocation::UpperRightInner => (
                plot_box.right() - 5.0,
                plot_box.y + 5.0 + 0.5 * m.abc_h,
                TextAlign::Right,
            ),
            AbcLocation::LowerLeftInner => (
                plot_box.x + 5.0,
                plot_box.bottom() - 5.0 - 0.5 * m.abc_h,
                TextAlign::Left,
            ),
            AbcLocation::LowerCenterInner => (
                plot_box.center_x(),
                plot_box.bottom() - 5.0 - 0.5 * m.abc_h,
                TextAlign::Center,
            ),
            AbcLocation::LowerRightInner => (
                plot_box.right() - 5.0,
                plot_box.bottom() - 5.0 - 0.5 * m.abc_h,
                TextAlign::Right,
            ),
        };
        PositionedText {
            text: text.clone(),
            x,
            y,
            font_size: effective_abc_size(ax, theme),
            weight: theme.abc_weight,
            color: effective_abc_color(ax, theme),
            align,
            rotation_deg: 0.0,
        }
    });

    let eff_title_weight = effective_title_weight(ax, theme);
    let eff_title_color = effective_title_color(ax, theme);
    let eff_label_pad_x = effective_label_pad_x(ax, theme);
    let eff_label_pad_y = effective_label_pad_y(ax, theme);

    let title = ax
        .config
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let outer_abc_offset =
                if abc_label.is_some() && matches!(ax_abc_loc, Some(AbcLocation::UpperLeftOuter)) {
                    m.abc_w + 4.0
                } else {
                    0.0
                };
            let tx = match ax.config.title_align {
                TextAlign::Left => plot_box.x + outer_abc_offset,
                TextAlign::Center => plot_box.center_x(),
                TextAlign::Right => plot_box.right(),
            };
            let ty = outer_title_y;
            PositionedText {
                text: text.to_string(),
                x: tx,
                y: ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: ax.config.title_align,
                rotation_deg: 0.0,
            }
        });

    let bottom_spine_y = resolve_spine_coord(plot_box, Side::Bottom, &ax.config.spine_offsets);
    let top_spine_y = resolve_spine_coord(plot_box, Side::Top, &ax.config.spine_offsets);
    let left_spine_x = resolve_spine_coord(plot_box, Side::Left, &ax.config.spine_offsets);
    let right_spine_x = resolve_spine_coord(plot_box, Side::Right, &ax.config.spine_offsets);
    let xlabel_on_top = ax.config.xlabel_loc == Some(Side::Top);
    let ylabel_on_right = ax.config.ylabel_loc == Some(Side::Right);

    let mut xlabel = if ctx.keep_xlabel[i] && ax.config.axis_on {
        ax.config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| PositionedText {
                text: text.to_string(),
                x: ax
                    .config
                    .xlabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| plot_box.x + f * plot_box.width)
                    .unwrap_or_else(|| plot_box.center_x()),
                y: if xlabel_on_top {
                    top_spine_y
                        - xtick_top
                        - m.extra_pad.top
                        - m.twin_y_space
                        - eff_label_pad_x
                        - 0.5 * m.xlabel_h
                } else {
                    bottom_spine_y
                        + xtick_bottom
                        + m.extra_pad.bottom
                        + eff_label_pad_x
                        + 0.5 * m.xlabel_h
                },
                font_size: ax
                    .config
                    .xlabel_size
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .unwrap_or(theme.label_size),
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .xlabel_color
                    .or(ax.config.x_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: effective_xlabel_rotation(ax),
            })
    } else {
        None
    };

    let mut ylabel = if ctx.keep_ylabel[i] && ax.config.axis_on {
        ax.config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| PositionedText {
                text: text.to_string(),
                x: if ylabel_on_right {
                    right_spine_x
                        + ytick_right
                        + m.extra_pad.right
                        + m.twin_x_space
                        + eff_label_pad_y
                        + 0.5 * m.ylabel_h
                } else {
                    left_spine_x
                        - ytick_left
                        - m.extra_pad.left
                        - eff_label_pad_y
                        - 0.5 * m.ylabel_h
                },
                y: ax
                    .config
                    .ylabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| plot_box.y + (1.0 - f) * plot_box.height)
                    .unwrap_or_else(|| plot_box.center_y()),
                font_size: ax
                    .config
                    .ylabel_size
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .unwrap_or(theme.label_size),
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .ylabel_color
                    .or(ax.config.y_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: effective_ylabel_rotation(ax),
            })
    } else {
        None
    };

    let twin_x = match (ax.twin_x.as_deref(), rb.twin_x_bounds, twin_x_ticks) {
        (Some(tx), Some(tb), Some(ticks)) => Some(Box::new(build_twin_axis_layout(
            tx,
            TwinKind::TwinX,
            tb,
            ticks,
            plot_box,
            theme,
        ))),
        _ => None,
    };

    let twin_y = match (ax.twin_y.as_deref(), rb.twin_y_bounds, twin_y_ticks) {
        (Some(ty), Some(tb), Some(ticks)) => Some(Box::new(build_twin_axis_layout(
            ty,
            TwinKind::TwinY,
            tb,
            ticks,
            plot_box,
            theme,
        ))),
        _ => None,
    };

    let extra_twins: Vec<TwinAxisLayout> = ax
        .extra_twins
        .iter()
        .zip(rb.extra_twin_bounds.iter())
        .zip(extra_twin_ticks.iter())
        .map(|((twin, &(kind, tb)), (_, ticks))| {
            build_twin_axis_layout(twin, kind, tb, ticks, plot_box, theme)
        })
        .collect();

    let secondary_axes = build_secondary_axes_layouts(plot_box, m, theme);

    let (
        panel_layouts,
        outermost_left_x,
        outermost_bottom_y,
        has_shared_left_panels,
        has_shared_right_panels,
        has_shared_top_panels,
        has_shared_bottom_panels,
    ) = build_axes_panels(&PanelBuildParams {
        ax,
        rb,
        m,
        plot_box,
        x_ticks: &x_ticks,
        y_ticks: &y_ticks,
        xtick_top,
        x_ticks_on_top,
        y_ticks_on_right,
        title_deflected_below,
        theme,
    });

    if !ylabel_on_right && let (Some(lx), Some(yl)) = (outermost_left_x, ylabel.as_mut()) {
        yl.x = lx - m.ytick_space - eff_label_pad_y - 0.5 * m.ylabel_h;
    }
    if !xlabel_on_top && let (Some(by), Some(xl)) = (outermost_bottom_y, xlabel.as_mut()) {
        xl.y = by + m.xtick_space + eff_label_pad_x + 0.5 * m.xlabel_h;
    }
    let eff_show_y_ticklabels = rb.show_y_ticklabels
        && wp.show_y_ticklabels
        && !(if y_ticks_on_right {
            has_shared_right_panels
        } else {
            has_shared_left_panels
        });
    let eff_show_x_ticklabels = rb.show_x_ticklabels
        && wp.show_x_ticklabels
        && !(if x_ticks_on_top {
            has_shared_top_panels
        } else {
            has_shared_bottom_panels
        });

    let figure_rect = Rect::new(0.0, 0.0, figure_width_pt, figure_height_pt);
    let inset_layouts: Vec<InsetLayout> = ax
        .insets
        .iter()
        .enumerate()
        .map(|(ins_idx, inset)| {
            build_inset_layout(
                ax,
                plot_box,
                rb,
                inset,
                &rb.inset_bounds[ins_idx],
                figure_rect,
                theme,
            )
        })
        .collect();

    let extra_titles = build_extra_titles(
        ax,
        plot_box,
        outer_title_y,
        (abc_label.is_some(), ax_abc_loc, m.abc_w),
        (eff_title_weight, eff_title_color),
        theme,
    );

    AxesLayout {
        axes_id: ax.id,
        plot_box,
        outer_box,
        figure_size_pt: (figure_rect.width, figure_rect.height),
        x_bounds: rb.x_bounds,
        y_bounds: rb.y_bounds,
        z_bounds: rb.z_bounds,
        x_ticks,
        y_ticks,
        z_ticks,
        show_x_ticklabels: eff_show_x_ticklabels,
        show_y_ticklabels: eff_show_y_ticklabels,
        title,
        extra_titles,
        abc_label,
        xlabel,
        ylabel,
        twin_x,
        twin_y,
        extra_twins,
        spine_offsets: ax.config.spine_offsets.clone(),
        panels: panel_layouts,
        insets: inset_layouts,
        secondary_axes,
        grid_minor_x: ax.config.grid_minor_x.unwrap_or(ctx.default_grid_minor),
        grid_minor_y: ax.config.grid_minor_y.unwrap_or(ctx.default_grid_minor),
        tick_rotation_x: ax.config.tick_rotation_x,
        tick_rotation_y: ax.config.tick_rotation_y,
        spine_x_bounds: ax.config.x_bounds,
        spine_y_bounds: ax.config.y_bounds,
        x_spine_loc: ax.config.x_spine_loc.clone(),
        y_spine_loc: ax.config.y_spine_loc.clone(),
        x_tick_loc: wp.x_tick_loc,
        y_tick_loc: wp.y_tick_loc,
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
            plot_box,
            rb.x_bounds,
            rb.y_bounds,
            theme,
        ),
    }
}
