use super::super::*;
use super::overhang::measure_axes_annotation_overhang;

pub(super) struct GridReservations {
    pub(super) fig_guides_res: SideReservation,
    pub(super) max_fig_outer_horiz_legend_w: f64,
    pub(super) max_fig_outer_vert_legend_h: f64,
    pub(super) col_left_axes_pad: Vec<f64>,
    pub(super) col_right_axes_pad: Vec<f64>,
    pub(super) row_top_axes_pad: Vec<f64>,
    pub(super) row_bottom_axes_pad: Vec<f64>,
    pub(super) col_left_pad: Vec<f64>,
    pub(super) col_right_pad: Vec<f64>,
    pub(super) row_top_pad: Vec<f64>,
    pub(super) row_bottom_pad: Vec<f64>,
    pub(super) col_left_attach: Vec<f64>,
    pub(super) col_right_attach: Vec<f64>,
    pub(super) row_top_attach: Vec<f64>,
    pub(super) row_bottom_attach: Vec<f64>,
}

struct MeasuredGuideReservations {
    measured_guides: Vec<MeasuredGuide>,
    gridspan_col_left: Vec<Vec<f64>>,
    gridspan_col_right: Vec<Vec<f64>>,
    gridspan_row_top: Vec<Vec<f64>>,
    gridspan_row_bottom: Vec<Vec<f64>>,
    anchored_legend_overhang: Vec<SideReservation>,
    fig_guides_res: SideReservation,
    max_fig_outer_horiz_legend_w: f64,
    max_fig_outer_vert_legend_h: f64,
}

pub(super) struct ReservationInputs<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) resolved_bounds: &'a [ResolvedAxesBounds],
    pub(super) est_col_w: &'a [f64],
    pub(super) est_row_h: &'a [f64],
    pub(super) est_axes_dims: &'a [(f64, f64)],
    pub(super) abc_locs: &'a [Option<AbcLocation>],
    pub(super) theme: &'a Theme,
}

pub(super) fn compute_reservations(
    inputs: &ReservationInputs<'_>,
    metrics: &mut [AxesMetrics],
) -> Result<(Vec<MeasuredGuide>, GridReservations), LayoutError> {
    let guide_res = measure_and_pack_guides(
        inputs.spec,
        inputs.est_col_w,
        inputs.est_row_h,
        inputs.est_axes_dims,
        metrics,
        inputs.theme,
    )?;

    let gutters = compute_grid_gutters(
        inputs.spec,
        inputs.resolved_bounds,
        inputs.est_axes_dims,
        inputs.abc_locs,
        metrics,
        &guide_res,
        inputs.theme,
    );

    Ok((
        guide_res.measured_guides,
        GridReservations {
            fig_guides_res: guide_res.fig_guides_res,
            max_fig_outer_horiz_legend_w: guide_res.max_fig_outer_horiz_legend_w,
            max_fig_outer_vert_legend_h: guide_res.max_fig_outer_vert_legend_h,
            col_left_axes_pad: gutters.col_left_axes_pad,
            col_right_axes_pad: gutters.col_right_axes_pad,
            row_top_axes_pad: gutters.row_top_axes_pad,
            row_bottom_axes_pad: gutters.row_bottom_axes_pad,
            col_left_pad: gutters.col_left_pad,
            col_right_pad: gutters.col_right_pad,
            row_top_pad: gutters.row_top_pad,
            row_bottom_pad: gutters.row_bottom_pad,
            col_left_attach: gutters.col_left_attach,
            col_right_attach: gutters.col_right_attach,
            row_top_attach: gutters.row_top_attach,
            row_bottom_attach: gutters.row_bottom_attach,
        },
    ))
}

fn measure_and_pack_guides(
    spec: &FigureSpec,
    est_col_w: &[f64],
    est_row_h: &[f64],
    est_axes_dims: &[(f64, f64)],
    metrics: &mut [AxesMetrics],
    theme: &Theme,
) -> Result<MeasuredGuideReservations, LayoutError> {
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let n_axes = spec.axes.len();

    let mut measured_guides = Vec::new();
    let mut gridspan_col_left = vec![vec![0.0_f64; nrows]; ncols];
    let mut gridspan_col_right = vec![vec![0.0_f64; nrows]; ncols];
    let mut gridspan_row_top = vec![vec![0.0_f64; ncols]; nrows];
    let mut gridspan_row_bottom = vec![vec![0.0_f64; ncols]; nrows];
    let mut axes_guide_packers: Vec<SideTrackPackers> = vec![SideTrackPackers::default(); n_axes];
    let mut fig_guide_packers = SideTrackPackers::default();
    let mut anchored_legend_overhang: Vec<SideReservation> =
        vec![SideReservation::default(); n_axes];
    let mut fig_anchored_overhang = SideReservation::default();
    let est_grid_w: f64 = est_col_w.iter().sum::<f64>()
        + (ncols.saturating_sub(1) as f64) * spec.grid.inner_pad_pt.max(0.0);
    let est_grid_h: f64 = est_row_h.iter().sum::<f64>()
        + (nrows.saturating_sub(1) as f64) * spec.grid.inner_pad_pt.max(0.0);
    let mut fig_guides_res = SideReservation::default();
    let mut max_fig_outer_horiz_legend_w = 0.0_f64;
    let mut max_fig_outer_vert_legend_h = 0.0_f64;

    for guide in &spec.guides {
        match guide {
            GuideSpec::Colorbar {
                target,
                side,
                colormap,
                vmin,
                vmax,
                label,
                ticks,
                width_pt,
                pad_pt,
                extend,
                inset,
                norm,
                length_frac,
                draw_edges,
                reverse,
                tick_loc,
                locator,
                formatter,
                align,
                tick_len_pt,
                tick_dir,
                minor_ticks,
                label_loc,
                label_weight,
                label_rotation,
                extend_size_pt,
                extend_rect,
                label_size,
                tick_label_size,
                id: _,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
                let eff_pad = match (pad_pt, inset, rt) {
                    (None, None, ResolvedTarget::Figure) => Some(plotato_style::em_to_pt(
                        theme.colorbar_pad_em + 0.45,
                        theme.font_size,
                    )),
                    _ => *pad_pt,
                };
                let mc = measure_colorbar(
                    *side,
                    colormap,
                    *vmin,
                    *vmax,
                    norm.clone().unwrap_or_else(|| spec.colorbar_norm(target)),
                    *extend,
                    inset.as_ref(),
                    *length_frac,
                    *draw_edges,
                    *reverse,
                    *tick_loc,
                    *align,
                    *tick_len_pt,
                    *tick_dir,
                    *minor_ticks,
                    *label_loc,
                    *label_weight,
                    *label_rotation,
                    *extend_size_pt,
                    *extend_rect,
                    *label_size,
                    *tick_label_size,
                    label.as_deref(),
                    ticks.as_deref(),
                    locator.as_ref(),
                    formatter.as_ref(),
                    *width_pt,
                    eff_pad,
                    theme,
                );
                if mc.inset.is_none() {
                    let amount = mc.pad_pt + mc.total_extent_pt;
                    match rt {
                        ResolvedTarget::Axes(idx) => {
                            let par_len = match *side {
                                Side::Top | Side::Bottom => est_axes_dims[idx].0,
                                Side::Left | Side::Right => est_axes_dims[idx].1,
                            };
                            let span = colorbar_parallel_span(&mc, par_len);
                            axes_guide_packers[idx]
                                .for_side_mut(*side)
                                .place(span, amount);
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => reserve_gridspan_side(
                            *side,
                            (row_start, row_end, col_start, col_end),
                            amount,
                            &mut GridSpanBuffers {
                                col_left: &mut gridspan_col_left,
                                col_right: &mut gridspan_col_right,
                                row_top: &mut gridspan_row_top,
                                row_bottom: &mut gridspan_row_bottom,
                            },
                        ),
                        ResolvedTarget::Figure => {
                            let par_len = match *side {
                                Side::Top | Side::Bottom => est_grid_w,
                                Side::Left | Side::Right => est_grid_h,
                            };
                            let span = colorbar_parallel_span(&mc, par_len);
                            fig_guide_packers.for_side_mut(*side).place(span, amount);
                        }
                    }
                }
                let target_axes_id = match target {
                    GuideTarget::Axes(id) => Some(*id),
                    _ => None,
                };
                measured_guides.push(MeasuredGuide::Colorbar {
                    target: rt,
                    target_axes_id,
                    measured: mc,
                });
            }
            GuideSpec::Legend {
                target,
                loc,
                entries,
                title,
                ncols: leg_ncols,
                frameon,
                fontsize,
                order,
                center,
                alphabetize,
                reverse,
                facecolor,
                edgecolor,
                frame_alpha,
                align,
                fancybox,
                shadow,
                columnspacing_pt,
                pad_pt,
                borderpad_pt,
                handlelength_pt,
                handletextpad_pt,
                labelspacing_pt,
                bbox_to_anchor,
                bbox_to_anchor_size,
                label_color,
                title_color,
                id: _,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
                let target_axes_id = match target {
                    GuideTarget::Axes(id) => Some(*id),
                    _ => None,
                };
                let is_subaxes = matches!(
                    rt,
                    ResolvedTarget::Axes(idx)
                        if target_axes_id.is_some_and(|id| id != spec.axes[idx].id)
                );
                let ml = measure_legend(
                    *loc,
                    *align,
                    entries,
                    title.as_deref(),
                    *leg_ncols,
                    *frameon,
                    *fontsize,
                    order.as_deref(),
                    *center,
                    *alphabetize,
                    *reverse,
                    *facecolor,
                    *edgecolor,
                    *frame_alpha,
                    *fancybox,
                    *shadow,
                    crate::guides::LegendSpacingPt {
                        borderpad_pt: *borderpad_pt,
                        handlelength_pt: *handlelength_pt,
                        handletextpad_pt: *handletextpad_pt,
                        labelspacing_pt: *labelspacing_pt,
                        columnspacing_pt: *columnspacing_pt,
                        pad_pt: *pad_pt,
                    },
                    *bbox_to_anchor,
                    *bbox_to_anchor_size,
                    *label_color,
                    *title_color,
                    theme,
                );
                if !is_subaxes
                    && ml.bbox_to_anchor.is_some()
                    && (ml.box_width > 0.0 || ml.box_height > 0.0)
                {
                    match rt {
                        ResolvedTarget::Axes(idx) => {
                            let est_pb =
                                Rect::new(0.0, 0.0, est_axes_dims[idx].0, est_axes_dims[idx].1);
                            let est_ll = layout_legend(&ml, est_pb, theme);
                            let ov = &mut anchored_legend_overhang[idx];
                            ov.left = ov.left.max((-est_ll.box_rect.x).max(0.0));
                            ov.right = ov
                                .right
                                .max((est_ll.box_rect.right() - est_pb.width).max(0.0));
                            ov.top = ov.top.max((-est_ll.box_rect.y).max(0.0));
                            ov.bottom = ov
                                .bottom
                                .max((est_ll.box_rect.bottom() - est_pb.height).max(0.0));
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => {
                            let span_w: f64 = (col_start..=col_end).map(|c| est_col_w[c]).sum();
                            let span_h: f64 = (row_start..=row_end).map(|r| est_row_h[r]).sum();
                            let est_pb = Rect::new(0.0, 0.0, span_w, span_h);
                            let est_ll = layout_legend(&ml, est_pb, theme);
                            let ov_l = (-est_ll.box_rect.x).max(0.0);
                            let ov_r = (est_ll.box_rect.right() - span_w).max(0.0);
                            let ov_t = (-est_ll.box_rect.y).max(0.0);
                            let ov_b = (est_ll.box_rect.bottom() - span_h).max(0.0);
                            for r in row_start..=row_end {
                                gridspan_col_left[col_start][r] =
                                    gridspan_col_left[col_start][r].max(ov_l);
                                gridspan_col_right[col_end][r] =
                                    gridspan_col_right[col_end][r].max(ov_r);
                            }
                            for c in col_start..=col_end {
                                gridspan_row_top[row_start][c] =
                                    gridspan_row_top[row_start][c].max(ov_t);
                                gridspan_row_bottom[row_end][c] =
                                    gridspan_row_bottom[row_end][c].max(ov_b);
                            }
                        }
                        ResolvedTarget::Figure => {
                            let est_pb = Rect::new(0.0, 0.0, est_grid_w, est_grid_h);
                            let est_ll = layout_legend(&ml, est_pb, theme);
                            fig_anchored_overhang.left = fig_anchored_overhang
                                .left
                                .max((-est_ll.box_rect.x).max(0.0));
                            fig_anchored_overhang.right = fig_anchored_overhang
                                .right
                                .max((est_ll.box_rect.right() - est_grid_w).max(0.0));
                            fig_anchored_overhang.top =
                                fig_anchored_overhang.top.max((-est_ll.box_rect.y).max(0.0));
                            fig_anchored_overhang.bottom = fig_anchored_overhang
                                .bottom
                                .max((est_ll.box_rect.bottom() - est_grid_h).max(0.0));
                        }
                    }
                }
                if !is_subaxes
                    && ml.bbox_to_anchor.is_none()
                    && is_outer_legend(*loc)
                    && (ml.box_width > 0.0 || ml.box_height > 0.0)
                    && let Some(side) = legend_outer_side(*loc)
                {
                    let amount = ml.pad_pt
                        + match side {
                            Side::Left | Side::Right => ml.box_width,
                            Side::Top | Side::Bottom => ml.box_height,
                        };
                    match rt {
                        ResolvedTarget::Axes(idx) => {
                            let par_len = match side {
                                Side::Top | Side::Bottom => est_axes_dims[idx].0,
                                Side::Left | Side::Right => est_axes_dims[idx].1,
                            };
                            let span = legend_parallel_span(&ml, side, par_len);
                            axes_guide_packers[idx]
                                .for_side_mut(side)
                                .place(span, amount);
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => reserve_gridspan_side(
                            side,
                            (row_start, row_end, col_start, col_end),
                            amount,
                            &mut GridSpanBuffers {
                                col_left: &mut gridspan_col_left,
                                col_right: &mut gridspan_col_right,
                                row_top: &mut gridspan_row_top,
                                row_bottom: &mut gridspan_row_bottom,
                            },
                        ),
                        ResolvedTarget::Figure => {
                            let par_len = match side {
                                Side::Top | Side::Bottom => est_grid_w,
                                Side::Left | Side::Right => est_grid_h,
                            };
                            let span = legend_parallel_span(&ml, side, par_len);
                            fig_guide_packers.for_side_mut(side).place(span, amount);
                            match side {
                                Side::Top | Side::Bottom => {
                                    max_fig_outer_horiz_legend_w =
                                        max_fig_outer_horiz_legend_w.max(ml.box_width);
                                }
                                Side::Left | Side::Right => {
                                    max_fig_outer_vert_legend_h =
                                        max_fig_outer_vert_legend_h.max(ml.box_height);
                                }
                            }
                        }
                    }
                }
                measured_guides.push(MeasuredGuide::Legend {
                    target: rt,
                    target_axes_id,
                    measured: ml,
                });
            }
        }
    }

    for idx in 0..n_axes {
        metrics[idx].guides.left = axes_guide_packers[idx].left.total_depth();
        metrics[idx].guides.right = axes_guide_packers[idx].right.total_depth();
        metrics[idx].guides.top = axes_guide_packers[idx].top.total_depth();
        metrics[idx].guides.bottom = axes_guide_packers[idx].bottom.total_depth();
    }
    fig_guides_res.left = fig_guide_packers
        .left
        .total_depth()
        .max(fig_anchored_overhang.left);
    fig_guides_res.right = fig_guide_packers
        .right
        .total_depth()
        .max(fig_anchored_overhang.right);
    fig_guides_res.top = fig_guide_packers
        .top
        .total_depth()
        .max(fig_anchored_overhang.top);
    fig_guides_res.bottom = fig_guide_packers
        .bottom
        .total_depth()
        .max(fig_anchored_overhang.bottom);

    Ok(MeasuredGuideReservations {
        measured_guides,
        gridspan_col_left,
        gridspan_col_right,
        gridspan_row_top,
        gridspan_row_bottom,
        anchored_legend_overhang,
        fig_guides_res,
        max_fig_outer_horiz_legend_w,
        max_fig_outer_vert_legend_h,
    })
}

struct GridSpanBuffers<'a> {
    col_left: &'a mut [Vec<f64>],
    col_right: &'a mut [Vec<f64>],
    row_top: &'a mut [Vec<f64>],
    row_bottom: &'a mut [Vec<f64>],
}

fn reserve_gridspan_side(
    side: Side,
    span: (usize, usize, usize, usize),
    amount: f64,
    bufs: &mut GridSpanBuffers<'_>,
) {
    let (row_start, row_end, col_start, col_end) = span;
    let gridspan_col_left = &mut *bufs.col_left;
    let gridspan_col_right = &mut *bufs.col_right;
    let gridspan_row_top = &mut *bufs.row_top;
    let gridspan_row_bottom = &mut *bufs.row_bottom;
    match side {
        Side::Left => {
            let base = gridspan_col_left[col_start][row_start..=row_end]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            gridspan_col_left[col_start][row_start..=row_end].fill(base + amount);
        }
        Side::Right => {
            let base = gridspan_col_right[col_end][row_start..=row_end]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            gridspan_col_right[col_end][row_start..=row_end].fill(base + amount);
        }
        Side::Top => {
            let base = gridspan_row_top[row_start][col_start..=col_end]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            gridspan_row_top[row_start][col_start..=col_end].fill(base + amount);
        }
        Side::Bottom => {
            let base = gridspan_row_bottom[row_end][col_start..=col_end]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            gridspan_row_bottom[row_end][col_start..=col_end].fill(base + amount);
        }
    }
}

struct GridGutterVecs {
    col_left_axes_pad: Vec<f64>,
    col_right_axes_pad: Vec<f64>,
    row_top_axes_pad: Vec<f64>,
    row_bottom_axes_pad: Vec<f64>,
    col_left_pad: Vec<f64>,
    col_right_pad: Vec<f64>,
    row_top_pad: Vec<f64>,
    row_bottom_pad: Vec<f64>,
    col_left_attach: Vec<f64>,
    col_right_attach: Vec<f64>,
    row_top_attach: Vec<f64>,
    row_bottom_attach: Vec<f64>,
}

fn compute_grid_gutters(
    spec: &FigureSpec,
    resolved_bounds: &[ResolvedAxesBounds],
    est_axes_dims: &[(f64, f64)],
    abc_locs: &[Option<AbcLocation>],
    metrics: &[AxesMetrics],
    guide_res: &MeasuredGuideReservations,
    theme: &Theme,
) -> GridGutterVecs {
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;

    let mut col_left_axes_pad = vec![0.0_f64; ncols];
    let mut col_right_axes_pad = vec![0.0_f64; ncols];
    let mut row_top_axes_pad = vec![0.0_f64; nrows];
    let mut row_bottom_axes_pad = vec![0.0_f64; nrows];
    let mut col_left_attach = vec![0.0_f64; ncols];
    let mut col_right_attach = vec![0.0_f64; ncols];
    let mut row_top_attach = vec![0.0_f64; nrows];
    let mut row_bottom_attach = vec![0.0_f64; nrows];
    let mut row_max_above_plot = vec![0.0_f64; nrows];
    let mut row_max_top_text_space = vec![0.0_f64; nrows];

    for (i, ax) in spec.axes.iter().enumerate() {
        let m = &metrics[i];
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;
        let ax_abc_loc = abc_locs[i];

        let y_ticks_on_right = resolve_wcs_tick_placement(ax).y_tick_loc == Some(Side::Right);
        let ytick_left = if y_ticks_on_right { 0.0 } else { m.ytick_space };
        let ytick_right = if y_ticks_on_right { m.ytick_space } else { 0.0 };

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
        let ann_ov = measure_axes_annotation_overhang(
            ax,
            &resolved_bounds[i],
            est_axes_dims[i].0,
            est_axes_dims[i].1,
            theme,
        );

        let ov = &guide_res.anchored_legend_overhang[i];
        let left_need = (chrome.left + m.sec_axes.left + m.panels.left + m.guides.left)
            .max(m.first_xtick_half_w)
            .max(outer_left_abc_space)
            .max(ov.left)
            .max(ann_ov.left);
        let right_need = (chrome.right + m.sec_axes.right + m.panels.right + m.guides.right)
            .max(m.last_xtick_half_w)
            .max(outer_right_abc_space)
            .max(ov.right)
            .max(ann_ov.right);
        let above_plot = chrome.top + m.sec_axes.top + m.panels.top + m.guides.top;
        let top_need = (above_plot + m.top_text_space)
            .max(m.top_ytick_half_h)
            .max(ov.top)
            .max(ann_ov.top);
        let bottom_need = (chrome.bottom + m.sec_axes.bottom + m.panels.bottom + m.guides.bottom)
            .max(m.bot_ytick_half_h)
            .max(ov.bottom)
            .max(ann_ov.bottom);

        col_left_axes_pad[c_start] = col_left_axes_pad[c_start].max(left_need);
        col_right_axes_pad[c_end] = col_right_axes_pad[c_end].max(right_need);
        row_top_axes_pad[r_start] = row_top_axes_pad[r_start].max(top_need);
        row_bottom_axes_pad[r_end] = row_bottom_axes_pad[r_end].max(bottom_need);
        col_left_attach[c_start] = col_left_attach[c_start].max(m.panels.left + m.guides.left);
        col_right_attach[c_end] = col_right_attach[c_end].max(m.panels.right + m.guides.right);
        row_top_attach[r_start] = row_top_attach[r_start].max(m.panels.top + m.guides.top);
        row_bottom_attach[r_end] = row_bottom_attach[r_end].max(m.panels.bottom + m.guides.bottom);
        row_max_above_plot[r_start] = row_max_above_plot[r_start].max(above_plot);
        row_max_top_text_space[r_start] = row_max_top_text_space[r_start].max(m.top_text_space);
    }

    if spec.grid.align_row_titles {
        for r in 0..nrows {
            row_top_axes_pad[r] =
                row_top_axes_pad[r].max(row_max_above_plot[r] + row_max_top_text_space[r]);
        }
    }

    let col_left_pad: Vec<f64> = (0..ncols)
        .map(|c| {
            col_left_axes_pad[c]
                + guide_res.gridspan_col_left[c]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();
    let col_right_pad: Vec<f64> = (0..ncols)
        .map(|c| {
            col_right_axes_pad[c]
                + guide_res.gridspan_col_right[c]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();
    let row_top_pad: Vec<f64> = (0..nrows)
        .map(|r| {
            row_top_axes_pad[r]
                + guide_res.gridspan_row_top[r]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();
    let row_bottom_pad: Vec<f64> = (0..nrows)
        .map(|r| {
            row_bottom_axes_pad[r]
                + guide_res.gridspan_row_bottom[r]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();

    for c in 0..ncols {
        col_left_attach[c] += guide_res.gridspan_col_left[c]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        col_right_attach[c] += guide_res.gridspan_col_right[c]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
    }
    for r in 0..nrows {
        row_top_attach[r] += guide_res.gridspan_row_top[r]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        row_bottom_attach[r] += guide_res.gridspan_row_bottom[r]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
    }

    GridGutterVecs {
        col_left_axes_pad,
        col_right_axes_pad,
        row_top_axes_pad,
        row_bottom_axes_pad,
        col_left_pad,
        col_right_pad,
        row_top_pad,
        row_bottom_pad,
        col_left_attach,
        col_right_attach,
        row_top_attach,
        row_bottom_attach,
    }
}
