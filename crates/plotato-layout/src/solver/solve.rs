use super::*;

pub fn solve(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    let (width_ratios, height_ratios) = validate_spec(spec)?;
    let eff_theme = spec.effective_theme();
    let theme = &eff_theme;
    let default_grid_minor = theme.axes_grid_minor;
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let n_axes = spec.axes.len();

    // 1. Bounds & shared axis visibility
    let resolved_bounds = resolve_all_bounds(spec);

    // 2. Ticks per axes (plus twin_x / twin_y / extra_twins), sized to estimated axis length
    let mut col_left_frac = vec![0.0_f64; ncols];
    let mut col_right_frac = vec![0.0_f64; ncols];
    let mut row_top_frac = vec![0.0_f64; nrows];
    let mut row_bottom_frac = vec![0.0_f64; nrows];
    for ax in &spec.axes {
        let (fl, fr, ft, fb) = max_outward_fracs_for_axes(ax);
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;
        col_left_frac[c_start] = col_left_frac[c_start].max(fl);
        col_right_frac[c_end] = col_right_frac[c_end].max(fr);
        row_top_frac[r_start] = row_top_frac[r_start].max(ft);
        row_bottom_frac[r_end] = row_bottom_frac[r_end].max(fb);
    }
    let col_extra_frac_x: Vec<f64> = (0..ncols)
        .map(|c| col_left_frac[c] + col_right_frac[c])
        .collect();
    let row_extra_frac_y: Vec<f64> = (0..nrows)
        .map(|r| row_top_frac[r] + row_bottom_frac[r])
        .collect();

    let (est_col_w, est_row_h): (Vec<f64>, Vec<f64>) = if let Some((w_in, h_in)) = spec.size_in {
        let sum_wr: f64 = width_ratios.iter().sum();
        let sum_hr: f64 = height_ratios.iter().sum();
        let outer_p = spec.grid.outer_pad_pt.max(0.0);
        let inner_p = spec.grid.inner_pad_pt.max(0.0);
        let avail_w = (inches_to_pt(w_in)
            - 2.0 * outer_p
            - (ncols.saturating_sub(1) as f64) * inner_p
            - 36.0)
            .max(24.0);
        let avail_h = (inches_to_pt(h_in)
            - 2.0 * outer_p
            - (nrows.saturating_sub(1) as f64) * inner_p
            - 36.0)
            .max(24.0);
        let eff_sum_wr: f64 = width_ratios
            .iter()
            .enumerate()
            .map(|(c, r)| r * (1.0 + col_extra_frac_x[c]))
            .sum::<f64>()
            .max(sum_wr);
        let eff_sum_hr: f64 = height_ratios
            .iter()
            .enumerate()
            .map(|(r, h)| h * (1.0 + row_extra_frac_y[r]))
            .sum::<f64>()
            .max(sum_hr);
        (
            width_ratios
                .iter()
                .map(|r| avail_w * (r / eff_sum_wr))
                .collect(),
            height_ratios
                .iter()
                .map(|r| avail_h * (r / eff_sum_hr))
                .collect(),
        )
    } else {
        let ref_w = inches_to_pt(spec.grid.ref_width_in);
        let ref_h = ref_w / spec.grid.ref_aspect;
        (
            width_ratios.iter().map(|r| ref_w * r).collect(),
            height_ratios.iter().map(|r| ref_h * r).collect(),
        )
    };

    let mut x_ticks_all = Vec::with_capacity(n_axes);
    let mut y_ticks_all = Vec::with_capacity(n_axes);
    let mut z_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_x_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_y_ticks_all = Vec::with_capacity(n_axes);
    let mut extra_twin_ticks_all: Vec<Vec<(TwinKind, TickResult)>> = Vec::with_capacity(n_axes);
    let mut est_axes_dims: Vec<(f64, f64)> = Vec::with_capacity(n_axes);
    for (i, ax) in spec.axes.iter().enumerate() {
        let rb = &resolved_bounds[i];
        let x_bar_cats = bar_category_ticks_for_axis(ax, false);
        let y_bar_cats = bar_category_ticks_for_axis(ax, true);
        let est_w: f64 = (ax.cell.col..ax.cell.col + ax.cell.colspan)
            .map(|c| est_col_w[c])
            .sum();
        let est_h: f64 = (ax.cell.row..ax.cell.row + ax.cell.rowspan)
            .map(|r| est_row_h[r])
            .sum();
        est_axes_dims.push((est_w, est_h));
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
        let x_target = auto_tick_target(est_w, x_tick_fs, true);
        let y_target = auto_tick_target(est_h, y_tick_fs, false);
        let (xt, yt) = if let AxesProjection::Wcs(wcs) = &ax.projection {
            let wp = resolve_wcs_tick_placement(ax);
            let grid = plotato_geo::compute_wcs_grid(
                wcs,
                rb.x_bounds,
                rb.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            let x_spine_ticks = if wp.x_use_top_ticks {
                grid.top_ticks
            } else {
                grid.bottom_ticks
            };
            let y_spine_ticks = if wp.y_use_right_ticks {
                grid.right_ticks
            } else {
                grid.left_ticks
            };
            (
                TickResult {
                    major: x_spine_ticks
                        .into_iter()
                        .map(|t| Tick {
                            value: t.pixel_pos,
                            label: t.label,
                            is_major: true,
                        })
                        .collect(),
                    minor: Vec::new(),
                    step: 1.0,
                },
                TickResult {
                    major: y_spine_ticks
                        .into_iter()
                        .map(|t| Tick {
                            value: t.pixel_pos,
                            label: t.label,
                            is_major: true,
                        })
                        .collect(),
                    minor: Vec::new(),
                    step: 1.0,
                },
            )
        } else if !ax.config.axis_on {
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
            let mut xt = build_ticks(
                rb.x_bounds,
                &ax.config.xscale,
                ax.config.xticks.as_ref(),
                ax.config.xticklabels.as_ref(),
                x_bar_cats,
                ax.config.x_locator.as_ref(),
                ax.config.x_formatter.as_ref(),
                x_target,
            );
            let mut yt = build_ticks(
                rb.y_bounds,
                &ax.config.yscale,
                ax.config.yticks.as_ref(),
                ax.config.yticklabels.as_ref(),
                y_bar_cats,
                ax.config.y_locator.as_ref(),
                ax.config.y_formatter.as_ref(),
                y_target,
            );
            filter_ticks_to_spine_bounds(&mut xt, ax.config.x_bounds);
            filter_ticks_to_spine_bounds(&mut yt, ax.config.y_bounds);
            (xt, yt)
        };
        let zt = rb
            .z_bounds
            .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 5));
        let txt = match (ax.twin_x.as_deref(), rb.twin_x_bounds) {
            (Some(tx), Some(tb)) => Some(build_ticks(
                tb,
                &tx.config.yscale,
                tx.config.yticks.as_ref(),
                tx.config.yticklabels.as_ref(),
                bar_category_ticks_for_axis(tx, true),
                tx.config.y_locator.as_ref(),
                tx.config.y_formatter.as_ref(),
                y_target,
            )),
            _ => None,
        };
        let tyt = match (ax.twin_y.as_deref(), rb.twin_y_bounds) {
            (Some(ty), Some(tb)) => Some(build_ticks(
                tb,
                &ty.config.xscale,
                ty.config.xticks.as_ref(),
                ty.config.xticklabels.as_ref(),
                bar_category_ticks_for_axis(ty, false),
                ty.config.x_locator.as_ref(),
                ty.config.x_formatter.as_ref(),
                x_target,
            )),
            _ => None,
        };
        let extra_ticks: Vec<(TwinKind, TickResult)> = ax
            .extra_twins
            .iter()
            .zip(rb.extra_twin_bounds.iter())
            .map(|(twin, &(kind, tb))| {
                let tr = match kind {
                    TwinKind::TwinX => build_ticks(
                        tb,
                        &twin.config.yscale,
                        twin.config.yticks.as_ref(),
                        twin.config.yticklabels.as_ref(),
                        bar_category_ticks_for_axis(twin, true),
                        twin.config.y_locator.as_ref(),
                        twin.config.y_formatter.as_ref(),
                        y_target,
                    ),
                    TwinKind::TwinY => build_ticks(
                        tb,
                        &twin.config.xscale,
                        twin.config.xticks.as_ref(),
                        twin.config.xticklabels.as_ref(),
                        bar_category_ticks_for_axis(twin, false),
                        twin.config.x_locator.as_ref(),
                        twin.config.x_formatter.as_ref(),
                        x_target,
                    ),
                };
                (kind, tr)
            })
            .collect();
        x_ticks_all.push(xt);
        y_ticks_all.push(yt);
        z_ticks_all.push(zt);
        twin_x_ticks_all.push(txt);
        twin_y_ticks_all.push(tyt);
        extra_twin_ticks_all.push(extra_ticks);
    }

    // 3. ABC labels in row-major grid order (plus per-axes overrides)
    let mut order: Vec<usize> = (0..n_axes).collect();
    order.sort_by_key(|&i| (spec.axes[i].cell.row, spec.axes[i].cell.col, i));
    let mut seq_idx_of = vec![0usize; n_axes];
    for (seq_idx, &ax_idx) in order.iter().enumerate() {
        seq_idx_of[ax_idx] = seq_idx;
    }

    let mut abc_texts: Vec<Option<String>> = vec![None; n_axes];
    let default_abc_loc = spec.abc.as_ref().map(|a| a.loc);
    if let Some(abc_cfg) = &spec.abc {
        for (seq_idx, &ax_idx) in order.iter().enumerate() {
            abc_texts[ax_idx] = Some(format_abc_label(&abc_cfg.style, seq_idx));
        }
    }
    let mut abc_locs: Vec<Option<AbcLocation>> = vec![default_abc_loc; n_axes];
    for (i, ax) in spec.axes.iter().enumerate() {
        if let Some(ref ov) = ax.config.abc_override {
            let trimmed = ov.trim();
            abc_texts[i] = if trimmed.is_empty() {
                None
            } else if is_abc_style_template(trimmed) {
                Some(format_abc_label(trimmed, seq_idx_of[i]))
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(loc_ov) = ax.config.abc_loc_override {
            abc_locs[i] = Some(loc_ov);
        }
        if abc_texts[i].is_some() && abc_locs[i].is_none() {
            abc_locs[i] = Some(AbcLocation::UpperLeftOuter);
        }
    }

    // 4. Spanning x/y labels
    let (span_x_text, span_y_text, keep_xlabel, keep_ylabel) =
        detect_span_labels(spec, &resolved_bounds);

    // 5. Measure axes metrics
    let mut metrics: Vec<AxesMetrics> = (0..n_axes)
        .map(|i| {
            compute_axes_metrics(
                &spec.axes[i],
                resolved_bounds[i].x_bounds,
                resolved_bounds[i].y_bounds,
                est_axes_dims[i].0,
                est_axes_dims[i].1,
                &x_ticks_all[i],
                &y_ticks_all[i],
                twin_x_ticks_all[i].as_ref(),
                twin_y_ticks_all[i].as_ref(),
                &extra_twin_ticks_all[i],
                &resolved_bounds[i].inset_bounds,
                resolved_bounds[i].show_x_ticklabels
                    && resolve_wcs_tick_placement(&spec.axes[i]).show_x_ticklabels,
                resolved_bounds[i].show_y_ticklabels
                    && resolve_wcs_tick_placement(&spec.axes[i]).show_y_ticklabels,
                keep_xlabel[i],
                keep_ylabel[i],
                abc_texts[i].as_deref(),
                abc_locs[i],
                theme,
            )
        })
        .collect();

    // 6. Measure guides and assign to target reservations (using 1D interval track packing)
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
                        } => match side {
                            Side::Left => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_left[col_start][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_left[col_start][r] = base + amount;
                                }
                            }
                            Side::Right => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_right[col_end][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_right[col_end][r] = base + amount;
                                }
                            }
                            Side::Top => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_top[row_start][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_top[row_start][c] = base + amount;
                                }
                            }
                            Side::Bottom => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_bottom[row_end][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_bottom[row_end][c] = base + amount;
                                }
                            }
                        },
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
                bbox_to_anchor,
                bbox_to_anchor_size,
                label_color,
                title_color,
                id: _,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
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
                    *columnspacing_pt,
                    *pad_pt,
                    *bbox_to_anchor,
                    *bbox_to_anchor_size,
                    *label_color,
                    *title_color,
                    theme,
                );
                if ml.bbox_to_anchor.is_some() && (ml.box_width > 0.0 || ml.box_height > 0.0) {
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
                if ml.bbox_to_anchor.is_none()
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
                        } => match side {
                            Side::Left => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_left[col_start][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_left[col_start][r] = base + amount;
                                }
                            }
                            Side::Right => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_right[col_end][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_right[col_end][r] = base + amount;
                                }
                            }
                            Side::Top => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_top[row_start][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_top[row_start][c] = base + amount;
                                }
                            }
                            Side::Bottom => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_bottom[row_end][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_bottom[row_end][c] = base + amount;
                                }
                            }
                        },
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

    // 7. Compute per-column and per-row gutter reservations
    let mut col_left_axes_pad = vec![0.0_f64; ncols];
    let mut col_right_axes_pad = vec![0.0_f64; ncols];
    let mut row_top_axes_pad = vec![0.0_f64; nrows];
    let mut row_bottom_axes_pad = vec![0.0_f64; nrows];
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

        let ov = &anchored_legend_overhang[i];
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
        row_max_above_plot[r_start] = row_max_above_plot[r_start].max(above_plot);
        row_max_top_text_space[r_start] = row_max_top_text_space[r_start].max(m.top_text_space);
    }

    if spec.grid.align_row_titles {
        for r in 0..nrows {
            row_top_axes_pad[r] =
                row_top_axes_pad[r].max(row_max_above_plot[r] + row_max_top_text_space[r]);
        }
    }

    let mut col_left_pad: Vec<f64> = (0..ncols)
        .map(|c| {
            col_left_axes_pad[c] + gridspan_col_left[c].iter().copied().fold(0.0_f64, f64::max)
        })
        .collect();
    let mut col_right_pad: Vec<f64> = (0..ncols)
        .map(|c| {
            col_right_axes_pad[c]
                + gridspan_col_right[c]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();
    let mut row_top_pad: Vec<f64> = (0..nrows)
        .map(|r| row_top_axes_pad[r] + gridspan_row_top[r].iter().copied().fold(0.0_f64, f64::max))
        .collect();
    let mut row_bottom_pad: Vec<f64> = (0..nrows)
        .map(|r| {
            row_bottom_axes_pad[r]
                + gridspan_row_bottom[r]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();

    // 8. Outer figure margins (suptitle, span labels, grid super-labels, figure-level guides, outer_pad_pt)
    let outer_pad = spec.grid.outer_pad_pt.max(0.0);
    let mut left_pad = spec
        .grid
        .left_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut right_pad = spec
        .grid
        .right_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut top_pad = spec
        .grid
        .top_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut bottom_pad = spec
        .grid
        .bottom_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let inner_pad = spec.grid.inner_pad_pt.max(0.0);
    let explicit_wspace = spec
        .grid
        .wspace_pt
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0));
    let explicit_hspace = spec
        .grid
        .hspace_pt
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0));
    let has_explicit_wspace = explicit_wspace.is_some();
    let has_explicit_hspace = explicit_hspace.is_some();
    let mut wspace = explicit_wspace.unwrap_or(inner_pad);
    let mut hspace = explicit_hspace.unwrap_or(inner_pad);

    let suptitle_clean = spec
        .suptitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (suptitle_w, suptitle_h) = suptitle_clean
        .map(|s| {
            measure_text(
                s,
                theme.suptitle_size,
                theme.suptitle_weight == FontWeight::Bold,
                theme,
            )
        })
        .unwrap_or((0.0, 0.0));
    let mut suptitle_band = if suptitle_clean.is_some() {
        suptitle_h + theme.suptitle_pad
    } else {
        0.0
    };

    let span_x_h = span_x_text
        .as_ref()
        .map(|(s, rot)| {
            let (w, h) = measure_text(s, theme.label_size, false, theme);
            rotated_label_extents(w, h, *rot).1
        })
        .unwrap_or(0.0);
    let mut span_x_band = if span_x_text.is_some() {
        theme.label_pad + span_x_h
    } else {
        0.0
    };

    let span_y_h = span_y_text
        .as_ref()
        .map(|(s, rot)| {
            let (w, h) = measure_text(s, theme.label_size, false, theme);
            rotated_label_extents(w, h, *rot).0
        })
        .unwrap_or(0.0);
    let mut span_y_band = if span_y_text.is_some() {
        theme.label_pad + span_y_h
    } else {
        0.0
    };

    let grid_label_h = |labels: &[String]| -> f64 {
        labels
            .iter()
            .filter_map(|s| {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(measure_text(t, theme.label_size, true, theme).1)
                }
            })
            .fold(0.0_f64, f64::max)
    };
    let left_labels_h = grid_label_h(&spec.grid.left_labels);
    let right_labels_h = grid_label_h(&spec.grid.right_labels);
    let top_labels_h = grid_label_h(&spec.grid.top_labels);
    let bottom_labels_h = grid_label_h(&spec.grid.bottom_labels);

    let mut left_labels_band = if left_labels_h > 0.0 {
        theme.label_pad + left_labels_h
    } else {
        0.0
    };
    let mut right_labels_band = if right_labels_h > 0.0 {
        theme.label_pad + right_labels_h
    } else {
        0.0
    };
    let mut top_labels_band = if top_labels_h > 0.0 {
        theme.label_pad + top_labels_h
    } else {
        0.0
    };
    let mut bottom_labels_band = if bottom_labels_h > 0.0 {
        theme.label_pad + bottom_labels_h
    } else {
        0.0
    };

    let mut fig_left =
        left_pad + fig_guides_res.left + left_labels_band + span_y_band + col_left_pad[0];
    let mut fig_right =
        col_right_pad[ncols - 1] + right_labels_band + fig_guides_res.right + right_pad;
    let mut fig_top =
        top_pad + suptitle_band + fig_guides_res.top + top_labels_band + row_top_pad[0];
    let mut fig_bottom = row_bottom_pad[nrows - 1]
        + span_x_band
        + bottom_labels_band
        + fig_guides_res.bottom
        + bottom_pad;

    let mut inter_col_gaps: f64 = if has_explicit_wspace {
        (ncols.saturating_sub(1) as f64) * wspace
    } else {
        (0..ncols.saturating_sub(1))
            .map(|c| col_right_pad[c] + wspace + col_left_pad[c + 1])
            .sum()
    };
    let mut inter_row_gaps: f64 = if has_explicit_hspace {
        (nrows.saturating_sub(1) as f64) * hspace
    } else {
        (0..nrows.saturating_sub(1))
            .map(|r| row_bottom_pad[r] + hspace + row_top_pad[r + 1])
            .sum()
    };

    let mut chrome_sx = 1.0_f64;
    let mut chrome_sy = 1.0_f64;

    // 9. Determine column widths, row heights, and figure size
    let (col_w, row_h, mut figure_width_pt, mut figure_height_pt) = if let Some((w_in, h_in)) =
        spec.size_in
    {
        const MIN_CELL_PT: f64 = 10.0;
        let fw = inches_to_pt(w_in).max(1.0);
        let fh = inches_to_pt(h_in).max(1.0);
        let min_avail_w = (MIN_CELL_PT * ncols as f64).min(0.5 * fw);
        let min_avail_h = (MIN_CELL_PT * nrows as f64).min(0.5 * fh);

        let overhead_w = fig_left + inter_col_gaps + fig_right;
        let (pad_sx, c_sx) = if fw - overhead_w >= min_avail_w {
            (1.0, 1.0)
        } else {
            let pad_w = left_pad + right_pad + (ncols.saturating_sub(1) as f64) * wspace;
            let chrome_w = (overhead_w - pad_w).max(0.0);
            let budget_w = (fw - min_avail_w).max(0.0);
            if chrome_w <= budget_w {
                let psx = if pad_w > 0.0 {
                    ((budget_w - chrome_w) / pad_w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (psx, 1.0)
            } else {
                let csx = if chrome_w > 0.0 {
                    (budget_w / chrome_w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.0, csx)
            }
        };

        let overhead_h = fig_top + inter_row_gaps + fig_bottom;
        let (pad_sy, c_sy) = if fh - overhead_h >= min_avail_h {
            (1.0, 1.0)
        } else {
            let pad_h = top_pad + bottom_pad + (nrows.saturating_sub(1) as f64) * hspace;
            let chrome_h = (overhead_h - pad_h).max(0.0);
            let budget_h = (fh - min_avail_h).max(0.0);
            if chrome_h <= budget_h {
                let psy = if pad_h > 0.0 {
                    ((budget_h - chrome_h) / pad_h).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (psy, 1.0)
            } else {
                let csy = if chrome_h > 0.0 {
                    (budget_h / chrome_h).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.0, csy)
            }
        };

        chrome_sx = c_sx;
        chrome_sy = c_sy;

        if pad_sx < 1.0 || chrome_sx < 1.0 {
            left_pad *= pad_sx;
            right_pad *= pad_sx;
            wspace *= pad_sx;
            if chrome_sx < 1.0 {
                for v in &mut col_left_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_left_axes_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_axes_pad {
                    *v *= chrome_sx;
                }
                left_labels_band *= chrome_sx;
                right_labels_band *= chrome_sx;
                span_y_band *= chrome_sx;
                fig_guides_res.left *= chrome_sx;
                fig_guides_res.right *= chrome_sx;
            }
            fig_left =
                left_pad + fig_guides_res.left + left_labels_band + span_y_band + col_left_pad[0];
            fig_right =
                col_right_pad[ncols - 1] + right_labels_band + fig_guides_res.right + right_pad;
            inter_col_gaps = if has_explicit_wspace {
                (ncols.saturating_sub(1) as f64) * wspace
            } else {
                (0..ncols.saturating_sub(1))
                    .map(|c| col_right_pad[c] + wspace + col_left_pad[c + 1])
                    .sum()
            };
        }

        if pad_sy < 1.0 || chrome_sy < 1.0 {
            top_pad *= pad_sy;
            bottom_pad *= pad_sy;
            hspace *= pad_sy;
            if chrome_sy < 1.0 {
                for v in &mut row_top_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_top_axes_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_axes_pad {
                    *v *= chrome_sy;
                }
                suptitle_band *= chrome_sy;
                top_labels_band *= chrome_sy;
                bottom_labels_band *= chrome_sy;
                span_x_band *= chrome_sy;
                fig_guides_res.top *= chrome_sy;
                fig_guides_res.bottom *= chrome_sy;
            }
            fig_top =
                top_pad + suptitle_band + fig_guides_res.top + top_labels_band + row_top_pad[0];
            fig_bottom = row_bottom_pad[nrows - 1]
                + span_x_band
                + bottom_labels_band
                + fig_guides_res.bottom
                + bottom_pad;
            inter_row_gaps = if has_explicit_hspace {
                (nrows.saturating_sub(1) as f64) * hspace
            } else {
                (0..nrows.saturating_sub(1))
                    .map(|r| row_bottom_pad[r] + hspace + row_top_pad[r + 1])
                    .sum()
            };
        }

        let avail_w = (fw - fig_left - inter_col_gaps - fig_right).max(0.0);
        let avail_h = (fh - fig_top - inter_row_gaps - fig_bottom).max(0.0);
        let sum_wr: f64 = width_ratios.iter().sum();
        let sum_hr: f64 = height_ratios.iter().sum();
        let cw: Vec<f64> = width_ratios
            .iter()
            .map(|r| avail_w * (r / sum_wr))
            .collect();
        let rh: Vec<f64> = height_ratios
            .iter()
            .map(|r| avail_h * (r / sum_hr))
            .collect();
        (cw, rh, fw, fh)
    } else {
        let ref_w = inches_to_pt(spec.grid.ref_width_in);
        let ref_h = ref_w / spec.grid.ref_aspect;
        let cw: Vec<f64> = width_ratios.iter().map(|r| ref_w * r).collect();
        let rh: Vec<f64> = height_ratios.iter().map(|r| ref_h * r).collect();
        let total_cells_w: f64 = cw.iter().sum();
        let total_cells_h: f64 = rh.iter().sum();
        let mut fw = fig_left + total_cells_w + inter_col_gaps + fig_right;
        let mut fh = fig_top + total_cells_h + inter_row_gaps + fig_bottom;

        // Ensure figure-level outer legends or suptitle don't clip horizontally/vertically
        let min_fw = max_fig_outer_horiz_legend_w.max(suptitle_w) + left_pad + right_pad;
        if fw < min_fw {
            let extra = 0.5 * (min_fw - fw);
            fig_left += extra;
            fw = min_fw;
        }
        let min_fh = max_fig_outer_vert_legend_h + top_pad + bottom_pad;
        if fh < min_fh {
            let extra = 0.5 * (min_fh - fh);
            fig_top += extra;
            fh = min_fh;
        }
        (cw, rh, fw, fh)
    };

    // 10. Compute exact col_x and row_y
    let mut col_x = Vec::with_capacity(ncols);
    let mut cur_x = fig_left;
    for c in 0..ncols {
        col_x.push(cur_x);
        cur_x += col_w[c];
        if c + 1 < ncols {
            cur_x += if has_explicit_wspace {
                wspace
            } else {
                col_right_pad[c] + wspace + col_left_pad[c + 1]
            };
        }
    }

    let mut row_y = Vec::with_capacity(nrows);
    let mut cur_y = fig_top;
    for r in 0..nrows {
        row_y.push(cur_y);
        cur_y += row_h[r];
        if r + 1 < nrows {
            cur_y += if has_explicit_hspace {
                hspace
            } else {
                row_bottom_pad[r] + hspace + row_top_pad[r + 1]
            };
        }
    }

    // Clamp figure dimensions cleanly if size_in was tiny
    figure_width_pt = figure_width_pt.max(1.0);
    figure_height_pt = figure_height_pt.max(1.0);

    let grid_x0 = col_x[0];
    let grid_x1 = (col_x[ncols - 1] + col_w[ncols - 1]).min(figure_width_pt);
    let grid_y0 = row_y[0];
    let grid_y1 = (row_y[nrows - 1] + row_h[nrows - 1]).min(figure_height_pt);
    let grid_rect = Rect::new(
        grid_x0,
        grid_y0,
        (grid_x1 - grid_x0).max(0.0),
        (grid_y1 - grid_y0).max(0.0),
    );

    // 11. Build AxesLayout for every axes
    let mut axes_layouts = Vec::with_capacity(n_axes);
    for (i, ax) in spec.axes.iter().enumerate() {
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;

        let px = col_x[c_start];
        let py = row_y[r_start];
        let pr = (col_x[c_end] + col_w[c_end]).min(figure_width_pt);
        let pb = (row_y[r_end] + row_h[r_end]).min(figure_height_pt);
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

        let rb = &resolved_bounds[i];
        let plot_box = adjust_plot_box_for_axes(cell_rect, ax, rb.x_bounds, rb.y_bounds);
        let m = &metrics[i];
        let ax_abc_loc = abc_locs[i];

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

        let abc_label = abc_texts[i].as_ref().map(|text| {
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
                let outer_abc_offset = if abc_label.is_some()
                    && matches!(ax_abc_loc, Some(AbcLocation::UpperLeftOuter))
                {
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
        let left_spine_x = resolve_spine_coord(plot_box, Side::Left, &ax.config.spine_offsets);

        let xlabel = if keep_xlabel[i] && ax.config.axis_on {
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
                    y: bottom_spine_y
                        + xtick_bottom
                        + m.extra_pad.bottom
                        + eff_label_pad_x
                        + 0.5 * m.xlabel_h,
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

        let ylabel = if keep_ylabel[i] && ax.config.axis_on {
            ax.config
                .ylabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| PositionedText {
                    text: text.to_string(),
                    x: left_spine_x
                        - ytick_left
                        - m.extra_pad.left
                        - eff_label_pad_y
                        - 0.5 * m.ylabel_h,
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

        let twin_x = match (
            ax.twin_x.as_deref(),
            rb.twin_x_bounds,
            twin_x_ticks_all[i].as_ref(),
        ) {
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

        let twin_y = match (
            ax.twin_y.as_deref(),
            rb.twin_y_bounds,
            twin_y_ticks_all[i].as_ref(),
        ) {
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
            .zip(extra_twin_ticks_all[i].iter())
            .map(|((twin, &(kind, tb)), &(_, ref ticks))| {
                build_twin_axis_layout(twin, kind, tb, ticks, plot_box, theme)
            })
            .collect();

        let secondary_axes = build_secondary_axes_layouts(plot_box, m, theme);

        let mut panel_layouts = Vec::with_capacity(ax.panels.len());
        let last_left_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Left && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let last_right_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Right && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let last_top_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Top && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let last_bottom_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Bottom && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let has_shared_left_panels = last_left_panel.is_some();
        let has_shared_right_panels = last_right_panel.is_some();
        let has_shared_top_panels = last_top_panel.is_some();
        let has_shared_bottom_panels = last_bottom_panel.is_some();

        let mut p_right = plot_box.right() + m.twin_x_space + m.sec_axes.right;
        let mut p_left = plot_box.x - m.sec_axes.left;
        let mut p_top = plot_box.y
            - m.twin_y_space
            - m.sec_axes.top
            - if title_deflected_below {
                xtick_top + m.extra_pad.top + m.top_text_space
            } else {
                0.0
            };
        let mut p_bottom = plot_box.bottom() + m.sec_axes.bottom;
        let mut outermost_left_x: Option<f64> = None;
        let mut outermost_bottom_y: Option<f64> = None;
        for (p_idx, panel) in ax.panels.iter().enumerate() {
            let pw = if panel.width_pt.is_finite() {
                panel.width_pt.max(1.0)
            } else {
                1.0
            };
            let gap = compute_panel_gap_pt(panel, ax, m, theme);
            let outer_extra = panel_outer_extra_pt(panel, theme);
            let panel_box = match panel.side {
                Side::Right => {
                    let r = Rect::new(p_right + gap, plot_box.y, pw, plot_box.height);
                    p_right += gap + pw + outer_extra;
                    r
                }
                Side::Left => {
                    let r = Rect::new(p_left - gap - pw, plot_box.y, pw, plot_box.height);
                    p_left -= gap + pw + outer_extra;
                    if panel.share {
                        outermost_left_x = Some(r.x);
                    }
                    r
                }
                Side::Top => {
                    let r = Rect::new(plot_box.x, p_top - gap - pw, plot_box.width, pw);
                    p_top -= gap + pw + outer_extra;
                    r
                }
                Side::Bottom => {
                    let r = Rect::new(plot_box.x, p_bottom + gap, plot_box.width, pw);
                    p_bottom += gap + pw + outer_extra;
                    if panel.share {
                        outermost_bottom_y = Some(r.bottom());
                    }
                    r
                }
            };
            let mut p_axes =
                build_panel_axes_layout(panel, &rb.panel_bounds[p_idx], panel_box, theme);
            let same_y_bounds = (rb.panel_bounds[p_idx].y_bounds.0 - rb.y_bounds.0).abs() < 1e-9
                && (rb.panel_bounds[p_idx].y_bounds.1 - rb.y_bounds.1).abs() < 1e-9;
            let same_x_bounds = (rb.panel_bounds[p_idx].x_bounds.0 - rb.x_bounds.0).abs() < 1e-9
                && (rb.panel_bounds[p_idx].x_bounds.1 - rb.x_bounds.1).abs() < 1e-9;

            if matches!(panel.side, Side::Left | Side::Right)
                && panel.share
                && panel.axes.config.yticks.is_none()
                && panel.axes.config.y_locator.is_none()
                && same_y_bounds
            {
                p_axes.y_ticks = y_ticks_all[i].clone();
            }
            if matches!(panel.side, Side::Top | Side::Bottom)
                && panel.share
                && panel.axes.config.xticks.is_none()
                && panel.axes.config.x_locator.is_none()
                && same_x_bounds
            {
                p_axes.x_ticks = x_ticks_all[i].clone();
            }

            if panel.side == Side::Left && panel.share {
                if !y_ticks_on_right && Some(p_idx) == last_left_panel {
                    p_axes.show_y_ticklabels = rb.show_y_ticklabels;
                } else {
                    p_axes.show_y_ticklabels = false;
                }
            } else if panel.side == Side::Right && panel.share {
                if y_ticks_on_right && Some(p_idx) == last_right_panel {
                    p_axes.show_y_ticklabels = rb.show_y_ticklabels;
                    p_axes.y_tick_loc = Some(Side::Right);
                } else {
                    p_axes.show_y_ticklabels = false;
                }
            } else if panel.side == Side::Bottom && panel.share {
                if !x_ticks_on_top && Some(p_idx) == last_bottom_panel {
                    p_axes.show_x_ticklabels = rb.show_x_ticklabels;
                } else {
                    p_axes.show_x_ticklabels = false;
                }
            } else if panel.side == Side::Top && panel.share {
                if x_ticks_on_top && Some(p_idx) == last_top_panel {
                    p_axes.show_x_ticklabels = rb.show_x_ticklabels;
                    p_axes.x_tick_loc = Some(Side::Top);
                } else {
                    p_axes.show_x_ticklabels = false;
                }
            }
            panel_layouts.push(PanelLayout {
                side: panel.side,
                axes: Box::new(p_axes),
            });
        }
        let mut ylabel = ylabel;
        if let (Some(lx), Some(yl)) = (outermost_left_x, ylabel.as_mut()) {
            yl.x = lx - m.ytick_space - eff_label_pad_y - 0.5 * m.ylabel_h;
        }
        let mut xlabel = xlabel;
        if let (Some(by), Some(xl)) = (outermost_bottom_y, xlabel.as_mut()) {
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

        let mut extra_titles = Vec::new();
        let outer_ty = outer_title_y;
        let outer_abc_offset =
            if abc_label.is_some() && matches!(ax_abc_loc, Some(AbcLocation::UpperLeftOuter)) {
                m.abc_w + 4.0
            } else {
                0.0
            };
        if let Some(t) = ax
            .config
            .ltitle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            extra_titles.push(PositionedText {
                text: t.to_string(),
                x: plot_box.x + outer_abc_offset,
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
                x: plot_box.right(),
                y: outer_ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
            });
        }
        let in_pad = 5.0;
        let is_bold_t = eff_title_weight == FontWeight::Bold;
        let inner_specs: [(&Option<String>, f64, bool, TextAlign); 6] = [
            (
                &ax.config.ultitle,
                plot_box.x + in_pad,
                true,
                TextAlign::Left,
            ),
            (
                &ax.config.uctitle,
                plot_box.center_x(),
                true,
                TextAlign::Center,
            ),
            (
                &ax.config.urtitle,
                plot_box.right() - in_pad,
                true,
                TextAlign::Right,
            ),
            (
                &ax.config.lltitle,
                plot_box.x + in_pad,
                false,
                TextAlign::Left,
            ),
            (
                &ax.config.lctitle,
                plot_box.center_x(),
                false,
                TextAlign::Center,
            ),
            (
                &ax.config.lrtitle,
                plot_box.right() - in_pad,
                false,
                TextAlign::Right,
            ),
        ];
        for (opt_s, tx, is_top, align) in inner_specs {
            if let Some(t) = opt_s.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let (_, th) = measure_text(t, theme.title_size, is_bold_t, theme);
                let ty = if is_top {
                    plot_box.y + in_pad + 0.5 * th
                } else {
                    plot_box.bottom() - in_pad - 0.5 * th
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

        axes_layouts.push(AxesLayout {
            axes_id: ax.id,
            plot_box,
            outer_box,
            x_bounds: rb.x_bounds,
            y_bounds: rb.y_bounds,
            z_bounds: rb.z_bounds,
            x_ticks: x_ticks_all[i].clone(),
            y_ticks: y_ticks_all[i].clone(),
            z_ticks: z_ticks_all[i].clone(),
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
            grid_minor_x: ax.config.grid_minor_x.unwrap_or(default_grid_minor),
            grid_minor_y: ax.config.grid_minor_y.unwrap_or(default_grid_minor),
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
        });
    }

    // Align sibling titles & outer top abc labels per grid row when requested
    if spec.grid.align_row_titles {
        for r in 0..nrows {
            let mut min_top_edge = f64::INFINITY;
            let mut max_top_text_h = 0.0_f64;
            let mut row_indices = Vec::new();
            for (i, ax) in spec.axes.iter().enumerate() {
                let title_deflected_below =
                    !ax.config.title_above && ax.panels.iter().any(|p| p.side == Side::Top);
                if ax.cell.row == r && !title_deflected_below {
                    row_indices.push(i);
                    let m = &metrics[i];
                    let xtick_top = if resolve_wcs_tick_placement(ax).x_tick_loc == Some(Side::Top)
                    {
                        m.xtick_space
                    } else {
                        0.0
                    };
                    let top_edge = axes_layouts[i].plot_box.y
                        - ((xtick_top + m.twin_y_space).max(m.inset_overhang.top)
                            + m.sec_axes.top
                            + m.panels.top
                            + m.guides.top);
                    min_top_edge = min_top_edge.min(top_edge);
                    max_top_text_h = max_top_text_h.max(m.top_text_h);
                }
            }
            if !row_indices.is_empty() && max_top_text_h > 0.0 && min_top_edge.is_finite() {
                let aligned_y = min_top_edge - theme.title_pad - 0.5 * max_top_text_h;
                let top_bound = (aligned_y - 0.5 * max_top_text_h).max(0.0);
                for i in row_indices {
                    if let Some(t) = axes_layouts[i].title.as_mut() {
                        t.y = aligned_y;
                    }
                    let pb_y = axes_layouts[i].plot_box.y;
                    for et in &mut axes_layouts[i].extra_titles {
                        if et.y < pb_y {
                            et.y = aligned_y;
                        }
                    }
                    if matches!(
                        abc_locs[i],
                        Some(
                            AbcLocation::UpperLeftOuter
                                | AbcLocation::CenterOuter
                                | AbcLocation::UpperRightOuter
                        )
                    ) && let Some(a) = axes_layouts[i].abc_label.as_mut()
                    {
                        a.y = aligned_y;
                    } else if matches!(
                        abc_locs[i],
                        Some(AbcLocation::OuterLeft | AbcLocation::OuterRight)
                    ) && axes_layouts[i].title.is_some()
                        && let Some(a) = axes_layouts[i].abc_label.as_mut()
                    {
                        a.y = aligned_y;
                    }
                    if top_bound < axes_layouts[i].outer_box.y {
                        let old_bottom = axes_layouts[i].outer_box.bottom();
                        axes_layouts[i].outer_box.y = top_bound;
                        axes_layouts[i].outer_box.height =
                            (old_bottom - top_bound).max(axes_layouts[i].plot_box.height);
                    }
                }
            }
        }
    }

    // Align bottom x-labels horizontally across each row and left y-labels vertically across each column
    if spec.grid.align_labels {
        for r in 0..nrows {
            let mut max_y = f64::NEG_INFINITY;
            let mut row_indices = Vec::new();
            for (i, ax) in spec.axes.iter().enumerate() {
                if ax.cell.row + ax.cell.rowspan - 1 == r
                    && let Some(xl) = axes_layouts[i].xlabel.as_ref()
                {
                    max_y = max_y.max(xl.y);
                    row_indices.push(i);
                }
            }
            if row_indices.len() >= 2 && max_y.is_finite() {
                for i in row_indices {
                    if let Some(xl) = axes_layouts[i].xlabel.as_mut() {
                        xl.y = max_y;
                    }
                }
            }
        }
        for c in 0..ncols {
            let mut min_x = f64::INFINITY;
            let mut col_indices = Vec::new();
            for (i, ax) in spec.axes.iter().enumerate() {
                if ax.cell.col == c
                    && let Some(yl) = axes_layouts[i].ylabel.as_ref()
                {
                    min_x = min_x.min(yl.x);
                    col_indices.push(i);
                }
            }
            if col_indices.len() >= 2 && min_x.is_finite() {
                for i in col_indices {
                    if let Some(yl) = axes_layouts[i].ylabel.as_mut() {
                        yl.x = min_x;
                    }
                }
            }
        }
    }

    let scale_x = |v: f64| if chrome_sx < 1.0 { v * chrome_sx } else { v };
    let scale_y = |v: f64| if chrome_sy < 1.0 { v * chrome_sy } else { v };
    let scale_side = |side: Side, v: f64| match side {
        Side::Left | Side::Right => scale_x(v),
        Side::Top | Side::Bottom => scale_y(v),
    };

    // 12. Suptitle, spanning labels & row/column super-labels
    let suptitle = suptitle_clean.map(|text| {
        let align = spec.suptitle_ha.unwrap_or(TextAlign::Center);
        let sx = if let Some(fx) = spec.suptitle_x.filter(|v| v.is_finite()) {
            fx * figure_width_pt
        } else {
            match align {
                TextAlign::Left => left_pad,
                TextAlign::Right => figure_width_pt - right_pad,
                TextAlign::Center => {
                    let min_x = left_pad + 0.5 * suptitle_w;
                    let max_x = figure_width_pt - right_pad - 0.5 * suptitle_w;
                    let cx = if min_x <= max_x {
                        grid_rect.center_x().clamp(min_x, max_x)
                    } else {
                        0.5 * figure_width_pt
                    };
                    cx.clamp(0.0, figure_width_pt)
                }
            }
        };
        let sy = if let Some(fy) = spec.suptitle_y.filter(|v| v.is_finite()) {
            let anchor_y = (1.0 - fy) * figure_height_pt;
            let va = spec.suptitle_va.unwrap_or(plotato_style::TextVAlign::Top);
            match va {
                plotato_style::TextVAlign::Top => anchor_y + 0.5 * suptitle_h,
                plotato_style::TextVAlign::Center => anchor_y,
                plotato_style::TextVAlign::Bottom => anchor_y - 0.5 * suptitle_h,
                plotato_style::TextVAlign::Baseline => anchor_y - 0.34 * theme.suptitle_size,
            }
        } else {
            let raw_sy = match spec.suptitle_va {
                None | Some(plotato_style::TextVAlign::Top) => top_pad + scale_y(0.5 * suptitle_h),
                Some(plotato_style::TextVAlign::Center) => top_pad + scale_y(0.5 * suptitle_band),
                Some(plotato_style::TextVAlign::Bottom | plotato_style::TextVAlign::Baseline) => {
                    top_pad + scale_y((suptitle_band - 0.5 * suptitle_h).max(0.5 * suptitle_h))
                }
            };
            raw_sy.clamp(0.0, figure_height_pt)
        };
        let color = spec
            .suptitle_color
            .or_else(|| spec.theme_override.as_ref().and_then(|o| o.suptitle_color))
            .unwrap_or(theme.title_color);
        PositionedText {
            text: text.to_string(),
            x: sx,
            y: sy,
            font_size: theme.suptitle_size,
            weight: theme.suptitle_weight,
            color,
            align,
            rotation_deg: 0.0,
        }
    });

    let label_pad_x = scale_x(theme.label_pad);
    let label_pad_y = scale_y(theme.label_pad);

    let mut span_labels = Vec::new();
    if let Some((sx, sx_rot)) = span_x_text {
        span_labels.push(PositionedText {
            text: sx,
            x: grid_rect.center_x().clamp(0.0, figure_width_pt),
            y: (grid_y1 + row_bottom_pad[nrows - 1] + label_pad_y + scale_y(0.5 * span_x_h))
                .clamp(0.0, figure_height_pt),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: sx_rot,
        });
    }
    if let Some((sy, sy_rot)) = span_y_text {
        span_labels.push(PositionedText {
            text: sy,
            x: (grid_x0 - col_left_pad[0] - label_pad_x - scale_x(0.5 * span_y_h))
                .clamp(0.0, figure_width_pt),
            y: grid_rect.center_y().clamp(0.0, figure_height_pt),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: sy_rot,
        });
    }

    // Grid row/column super-labels (left_labels, right_labels, top_labels, bottom_labels)
    for (r, raw_lbl) in spec.grid.left_labels.iter().take(nrows).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (grid_x0
                    - col_left_pad[0]
                    - span_y_band
                    - label_pad_x
                    - scale_x(0.5 * left_labels_h))
                .clamp(0.0, figure_width_pt),
                y: (row_y[r] + 0.5 * row_h[r]).clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    for (r, raw_lbl) in spec.grid.right_labels.iter().take(nrows).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (grid_x1
                    + col_right_pad[ncols - 1]
                    + label_pad_x
                    + scale_x(0.5 * right_labels_h))
                .clamp(0.0, figure_width_pt),
                y: (row_y[r] + 0.5 * row_h[r]).clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    for (c, raw_lbl) in spec.grid.top_labels.iter().take(ncols).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (col_x[c] + 0.5 * col_w[c]).clamp(0.0, figure_width_pt),
                y: (grid_y0 - row_top_pad[0] - label_pad_y - scale_y(0.5 * top_labels_h))
                    .clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }
    for (c, raw_lbl) in spec.grid.bottom_labels.iter().take(ncols).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (col_x[c] + 0.5 * col_w[c]).clamp(0.0, figure_width_pt),
                y: (grid_y1
                    + row_bottom_pad[nrows - 1]
                    + span_x_band
                    + label_pad_y
                    + scale_y(0.5 * bottom_labels_h))
                .clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }

    // 13. Lay out all colorbars and legends with 1D interval track packing per (target, side)
    let axes_base_cursors: Vec<SideReservation> = (0..n_axes)
        .map(|i| {
            let m = &metrics[i];
            let ax = &spec.axes[i];
            let chrome = m.side_chrome(ax);
            let deflected_top =
                if !ax.config.title_above && ax.panels.iter().any(|p| p.side == Side::Top) {
                    m.top_text_space
                } else {
                    0.0
                };
            SideReservation {
                left: scale_x(chrome.left + m.sec_axes.left + m.panels.left),
                right: scale_x(chrome.right + m.sec_axes.right + m.panels.right),
                top: scale_y(chrome.top + m.sec_axes.top + m.panels.top + deflected_top),
                bottom: scale_y(chrome.bottom + m.sec_axes.bottom + m.panels.bottom),
            }
        })
        .collect();

    let mut gridspan_col_left_cursors: Vec<Vec<f64>> = (0..ncols)
        .map(|c| vec![col_left_axes_pad[c]; nrows])
        .collect();
    let mut gridspan_col_right_cursors: Vec<Vec<f64>> = (0..ncols)
        .map(|c| vec![col_right_axes_pad[c]; nrows])
        .collect();
    let mut gridspan_row_top_cursors: Vec<Vec<f64>> = (0..nrows)
        .map(|r| vec![row_top_axes_pad[r]; ncols])
        .collect();
    let mut gridspan_row_bottom_cursors: Vec<Vec<f64>> = (0..nrows)
        .map(|r| vec![row_bottom_axes_pad[r]; ncols])
        .collect();

    let fig_base_cursors = SideReservation {
        left: col_left_pad[0] + span_y_band + left_labels_band,
        right: col_right_pad[ncols - 1] + right_labels_band,
        top: row_top_pad[0] + top_labels_band,
        bottom: row_bottom_pad[nrows - 1] + span_x_band + bottom_labels_band,
    };

    // Pass 13a: Pack non-overlapping outer guides into tracks per (target, side) using final geometry
    let mut place_axes_packers: Vec<SideTrackPackers> = vec![SideTrackPackers::default(); n_axes];
    let mut place_fig_packers = SideTrackPackers::default();
    let mut guide_track_indices: Vec<Option<usize>> = Vec::with_capacity(measured_guides.len());
    for mg in &measured_guides {
        let track_idx = match mg {
            MeasuredGuide::Colorbar {
                target,
                target_axes_id,
                measured,
            } if measured.inset.is_none() => {
                let amount = scale_side(measured.side, measured.pad_pt + measured.total_extent_pt);
                match *target {
                    ResolvedTarget::Axes(idx) => {
                        let pb = target_axes_id
                            .and_then(|id| find_subaxes_plot_box(&axes_layouts[idx], id))
                            .unwrap_or(axes_layouts[idx].plot_box);
                        let par_len = match measured.side {
                            Side::Top | Side::Bottom => pb.width,
                            Side::Left | Side::Right => pb.height,
                        };
                        let span = colorbar_parallel_span(measured, par_len);
                        Some(
                            place_axes_packers[idx]
                                .for_side_mut(measured.side)
                                .place(span, amount),
                        )
                    }
                    ResolvedTarget::Figure => {
                        let par_len = match measured.side {
                            Side::Top | Side::Bottom => grid_rect.width,
                            Side::Left | Side::Right => grid_rect.height,
                        };
                        let span = colorbar_parallel_span(measured, par_len);
                        Some(
                            place_fig_packers
                                .for_side_mut(measured.side)
                                .place(span, amount),
                        )
                    }
                    ResolvedTarget::GridSpan { .. } => None,
                }
            }
            MeasuredGuide::Legend { target, measured }
                if measured.bbox_to_anchor.is_none()
                    && (measured.box_width > 0.0 || measured.box_height > 0.0) =>
            {
                if let Some(side) = legend_outer_side(measured.loc) {
                    let ext = match side {
                        Side::Left | Side::Right => measured.box_width,
                        Side::Top | Side::Bottom => measured.box_height,
                    };
                    let amount = scale_side(side, measured.pad_pt + ext);
                    match *target {
                        ResolvedTarget::Axes(idx) => {
                            let pb = axes_layouts[idx].plot_box;
                            let par_len = match side {
                                Side::Top | Side::Bottom => pb.width,
                                Side::Left | Side::Right => pb.height,
                            };
                            let span = legend_parallel_span(measured, side, par_len);
                            Some(
                                place_axes_packers[idx]
                                    .for_side_mut(side)
                                    .place(span, amount),
                            )
                        }
                        ResolvedTarget::Figure => {
                            let par_len = match side {
                                Side::Top | Side::Bottom => grid_rect.width,
                                Side::Left | Side::Right => grid_rect.height,
                            };
                            let span = legend_parallel_span(measured, side, par_len);
                            Some(place_fig_packers.for_side_mut(side).place(span, amount))
                        }
                        ResolvedTarget::GridSpan { .. } => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        guide_track_indices.push(track_idx);
    }

    let mut colorbars: Vec<ColorbarLayout> = Vec::new();
    let mut legends: Vec<LegendLayout> = Vec::new();

    // Pass 13b: Place guides at each track's resolved outward offset
    for (mg_idx, mg) in measured_guides.iter().enumerate() {
        match mg {
            MeasuredGuide::Colorbar {
                target,
                target_axes_id,
                measured,
            } => {
                let anchor_rect = if measured.inset.is_some() {
                    match *target {
                        ResolvedTarget::Axes(idx) => target_axes_id
                            .and_then(|id| find_subaxes_plot_box(&axes_layouts[idx], id))
                            .unwrap_or(axes_layouts[idx].plot_box),
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => {
                            let sx = col_x[col_start];
                            let sr = col_x[col_end] + col_w[col_end];
                            let sy = row_y[row_start];
                            let sb = row_y[row_end] + row_h[row_end];
                            Rect::new(sx, sy, sr - sx, sb - sy)
                        }
                        ResolvedTarget::Figure => grid_rect,
                    }
                } else {
                    match *target {
                        ResolvedTarget::Axes(idx) => {
                            let is_subaxes =
                                target_axes_id.is_some_and(|id| id != axes_layouts[idx].axes_id);
                            let pb = target_axes_id
                                .and_then(|id| find_subaxes_plot_box(&axes_layouts[idx], id))
                                .unwrap_or(axes_layouts[idx].plot_box);
                            let base = &axes_base_cursors[idx];
                            let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                            let track_off = place_axes_packers[idx]
                                .for_side(measured.side)
                                .track_offset(track_idx);
                            match measured.side {
                                Side::Left => {
                                    let off = if is_subaxes { 0.0 } else { base.left } + track_off;
                                    Rect::new(pb.x - off, pb.y, pb.width + off, pb.height)
                                }
                                Side::Right => {
                                    let off = if is_subaxes { 0.0 } else { base.right } + track_off;
                                    Rect::new(pb.x, pb.y, pb.width + off, pb.height)
                                }
                                Side::Top => {
                                    let off = if is_subaxes { 0.0 } else { base.top } + track_off;
                                    Rect::new(pb.x, pb.y - off, pb.width, pb.height + off)
                                }
                                Side::Bottom => {
                                    let off =
                                        if is_subaxes { 0.0 } else { base.bottom } + track_off;
                                    Rect::new(pb.x, pb.y, pb.width, pb.height + off)
                                }
                            }
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => {
                            let sx = col_x[col_start];
                            let sr = col_x[col_end] + col_w[col_end];
                            let sy = row_y[row_start];
                            let sb = row_y[row_end] + row_h[row_end];
                            let amount = scale_side(
                                measured.side,
                                measured.pad_pt + measured.total_extent_pt,
                            );

                            match measured.side {
                                Side::Left => {
                                    let off = (row_start..=row_end)
                                        .map(|r| gridspan_col_left_cursors[col_start][r])
                                        .fold(0.0_f64, f64::max);
                                    for r in row_start..=row_end {
                                        gridspan_col_left_cursors[col_start][r] = off + amount;
                                    }
                                    Rect::new(sx - off, sy, sr - sx + off, sb - sy)
                                }
                                Side::Right => {
                                    let off = (row_start..=row_end)
                                        .map(|r| gridspan_col_right_cursors[col_end][r])
                                        .fold(0.0_f64, f64::max);
                                    for r in row_start..=row_end {
                                        gridspan_col_right_cursors[col_end][r] = off + amount;
                                    }
                                    Rect::new(sx, sy, (sr - sx) + off, sb - sy)
                                }
                                Side::Top => {
                                    let off = (col_start..=col_end)
                                        .map(|c| gridspan_row_top_cursors[row_start][c])
                                        .fold(0.0_f64, f64::max);
                                    for c in col_start..=col_end {
                                        gridspan_row_top_cursors[row_start][c] = off + amount;
                                    }
                                    Rect::new(sx, sy - off, sr - sx, sb - sy + off)
                                }
                                Side::Bottom => {
                                    let off = (col_start..=col_end)
                                        .map(|c| gridspan_row_bottom_cursors[row_end][c])
                                        .fold(0.0_f64, f64::max);
                                    for c in col_start..=col_end {
                                        gridspan_row_bottom_cursors[row_end][c] = off + amount;
                                    }
                                    Rect::new(sx, sy, sr - sx, (sb - sy) + off)
                                }
                            }
                        }
                        ResolvedTarget::Figure => {
                            let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                            let track_off = place_fig_packers
                                .for_side(measured.side)
                                .track_offset(track_idx);
                            match measured.side {
                                Side::Left => {
                                    let off = fig_base_cursors.left + track_off;
                                    Rect::new(
                                        grid_rect.x - off,
                                        grid_rect.y,
                                        grid_rect.width + off,
                                        grid_rect.height,
                                    )
                                }
                                Side::Right => {
                                    let off = fig_base_cursors.right + track_off;
                                    Rect::new(
                                        grid_rect.x,
                                        grid_rect.y,
                                        grid_rect.width + off,
                                        grid_rect.height,
                                    )
                                }
                                Side::Top => {
                                    let off = fig_base_cursors.top + track_off;
                                    Rect::new(
                                        grid_rect.x,
                                        grid_rect.y - off,
                                        grid_rect.width,
                                        grid_rect.height + off,
                                    )
                                }
                                Side::Bottom => {
                                    let off = fig_base_cursors.bottom + track_off;
                                    Rect::new(
                                        grid_rect.x,
                                        grid_rect.y,
                                        grid_rect.width,
                                        grid_rect.height + off,
                                    )
                                }
                            }
                        }
                    }
                };
                let mut cb = if measured.inset.is_none() {
                    let side_scale = match measured.side {
                        Side::Left | Side::Right => chrome_sx,
                        Side::Top | Side::Bottom => chrome_sy,
                    };
                    if side_scale < 1.0 {
                        let mut scaled = measured.clone();
                        scaled.pad_pt *= side_scale;
                        layout_colorbar(&scaled, anchor_rect, theme)
                    } else {
                        layout_colorbar(measured, anchor_rect, theme)
                    }
                } else {
                    layout_colorbar(measured, anchor_rect, theme)
                };

                if measured.inset.is_none() {
                    let clamped_w = cb.bar_rect.width.min(figure_width_pt).max(0.0);
                    let clamped_h = cb.bar_rect.height.min(figure_height_pt).max(0.0);
                    let clamped_x = cb
                        .bar_rect
                        .x
                        .clamp(0.0, (figure_width_pt - clamped_w).max(0.0));
                    let clamped_y = cb
                        .bar_rect
                        .y
                        .clamp(0.0, (figure_height_pt - clamped_h).max(0.0));
                    if (clamped_x - cb.bar_rect.x).abs() > 1e-6
                        || (clamped_y - cb.bar_rect.y).abs() > 1e-6
                        || (clamped_w - cb.bar_rect.width).abs() > 1e-6
                        || (clamped_h - cb.bar_rect.height).abs() > 1e-6
                    {
                        let dx = clamped_x - cb.bar_rect.x;
                        let dy = clamped_y - cb.bar_rect.y;
                        cb.bar_rect = Rect::new(clamped_x, clamped_y, clamped_w, clamped_h);
                        if let Some(lbl) = cb.label.as_mut() {
                            lbl.x = (lbl.x + dx).clamp(0.0, figure_width_pt);
                            lbl.y = (lbl.y + dy).clamp(0.0, figure_height_pt);
                        }
                    } else if (chrome_sx < 1.0 || chrome_sy < 1.0)
                        && let Some(lbl) = cb.label.as_mut()
                    {
                        lbl.x = lbl.x.clamp(0.0, figure_width_pt);
                        lbl.y = lbl.y.clamp(0.0, figure_height_pt);
                    }
                }
                colorbars.push(cb);
            }
            MeasuredGuide::Legend { target, measured } => {
                if measured.box_width <= 0.0 && measured.box_height <= 0.0 {
                    continue;
                }
                let outer_side = if measured.bbox_to_anchor.is_some() {
                    None
                } else {
                    legend_outer_side(measured.loc)
                };
                let scaled_legend_owned;
                let eff_legend = if let Some(side) = outer_side {
                    let side_scale = match side {
                        Side::Left | Side::Right => chrome_sx,
                        Side::Top | Side::Bottom => chrome_sy,
                    };
                    if side_scale < 1.0 {
                        let mut s = measured.clone();
                        s.pad_pt *= side_scale;
                        scaled_legend_owned = s;
                        &scaled_legend_owned
                    } else {
                        measured
                    }
                } else {
                    measured
                };
                let mut ll = match (*target, outer_side) {
                    // Inner legend
                    (ResolvedTarget::Axes(idx), None) => {
                        layout_legend(eff_legend, axes_layouts[idx].plot_box, theme)
                    }
                    (
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        },
                        None,
                    ) => {
                        let sx = col_x[col_start];
                        let sr = col_x[col_end] + col_w[col_end];
                        let sy = row_y[row_start];
                        let sb = row_y[row_end] + row_h[row_end];
                        layout_legend(eff_legend, Rect::new(sx, sy, sr - sx, sb - sy), theme)
                    }
                    (ResolvedTarget::Figure, None) => layout_legend(eff_legend, grid_rect, theme),

                    // Outer legend
                    (ResolvedTarget::Axes(idx), Some(side)) => {
                        let pb = axes_layouts[idx].plot_box;
                        let base = &axes_base_cursors[idx];
                        let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                        let track_off = place_axes_packers[idx]
                            .for_side(side)
                            .track_offset(track_idx);
                        let anchor = match side {
                            Side::Left => {
                                let off = base.left + track_off;
                                Rect::new(pb.x - off, pb.y, pb.width + off, pb.height)
                            }
                            Side::Right => {
                                let off = base.right + track_off;
                                Rect::new(pb.x, pb.y, pb.width + off, pb.height)
                            }
                            Side::Top => {
                                let off = base.top + track_off;
                                Rect::new(pb.x, pb.y - off, pb.width, pb.height + off)
                            }
                            Side::Bottom => {
                                let off = base.bottom + track_off;
                                Rect::new(pb.x, pb.y, pb.width, pb.height + off)
                            }
                        };
                        layout_legend(eff_legend, anchor, theme)
                    }
                    (
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        },
                        Some(side),
                    ) => {
                        let sx = col_x[col_start];
                        let sr = col_x[col_end] + col_w[col_end];
                        let sy = row_y[row_start];
                        let sb = row_y[row_end] + row_h[row_end];
                        let ext = match side {
                            Side::Left | Side::Right => measured.box_width,
                            Side::Top | Side::Bottom => measured.box_height,
                        };
                        let amount = scale_side(side, measured.pad_pt + ext);
                        let anchor = match side {
                            Side::Left => {
                                let off = (row_start..=row_end)
                                    .map(|r| gridspan_col_left_cursors[col_start][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_left_cursors[col_start][r] = off + amount;
                                }
                                Rect::new(sx - off, sy, sr - sx + off, sb - sy)
                            }
                            Side::Right => {
                                let off = (row_start..=row_end)
                                    .map(|r| gridspan_col_right_cursors[col_end][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_right_cursors[col_end][r] = off + amount;
                                }
                                Rect::new(sx, sy, (sr - sx) + off, sb - sy)
                            }
                            Side::Top => {
                                let off = (col_start..=col_end)
                                    .map(|c| gridspan_row_top_cursors[row_start][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_top_cursors[row_start][c] = off + amount;
                                }
                                Rect::new(sx, sy - off, sr - sx, sb - sy + off)
                            }
                            Side::Bottom => {
                                let off = (col_start..=col_end)
                                    .map(|c| gridspan_row_bottom_cursors[row_end][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_bottom_cursors[row_end][c] = off + amount;
                                }
                                Rect::new(sx, sy, sr - sx, (sb - sy) + off)
                            }
                        };
                        layout_legend(eff_legend, anchor, theme)
                    }
                    (ResolvedTarget::Figure, Some(side)) => {
                        let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                        let track_off = place_fig_packers.for_side(side).track_offset(track_idx);
                        let anchor = match side {
                            Side::Left => {
                                let off = fig_base_cursors.left + track_off;
                                Rect::new(
                                    grid_rect.x - off,
                                    grid_rect.y,
                                    grid_rect.width + off,
                                    grid_rect.height,
                                )
                            }
                            Side::Right => {
                                let off = fig_base_cursors.right + track_off;
                                Rect::new(
                                    grid_rect.x,
                                    grid_rect.y,
                                    grid_rect.width + off,
                                    grid_rect.height,
                                )
                            }
                            Side::Top => {
                                let off = fig_base_cursors.top + track_off;
                                Rect::new(
                                    grid_rect.x,
                                    grid_rect.y - off,
                                    grid_rect.width,
                                    grid_rect.height + off,
                                )
                            }
                            Side::Bottom => {
                                let off = fig_base_cursors.bottom + track_off;
                                Rect::new(
                                    grid_rect.x,
                                    grid_rect.y,
                                    grid_rect.width,
                                    grid_rect.height + off,
                                )
                            }
                        };
                        layout_legend(eff_legend, anchor, theme)
                    }
                };

                // Clamp legend box inside figure canvas if outer/default legend overflows
                // (preserve exact user-specified bbox_to_anchor placement when set).
                if measured.bbox_to_anchor.is_none() {
                    let clamped_w = ll.box_rect.width.min(figure_width_pt).max(0.0);
                    let clamped_h = ll.box_rect.height.min(figure_height_pt).max(0.0);
                    let clamped_x = ll
                        .box_rect
                        .x
                        .clamp(0.0, (figure_width_pt - clamped_w).max(0.0));
                    let clamped_y = ll
                        .box_rect
                        .y
                        .clamp(0.0, (figure_height_pt - clamped_h).max(0.0));
                    if (clamped_x - ll.box_rect.x).abs() > 1e-6
                        || (clamped_y - ll.box_rect.y).abs() > 1e-6
                        || (clamped_w - ll.box_rect.width).abs() > 1e-6
                        || (clamped_h - ll.box_rect.height).abs() > 1e-6
                    {
                        let clamped_rect = Rect::new(clamped_x, clamped_y, clamped_w, clamped_h);
                        ll = layout_legend_in_box(eff_legend, clamped_rect, theme);
                    }
                }
                legends.push(ll);
            }
        }
    }

    Ok(LayoutResult {
        figure_width_pt,
        figure_height_pt,
        dpi: spec.dpi,
        theme: eff_theme,
        suptitle,
        axes: axes_layouts,
        span_labels,
        colorbars,
        legends,
    })
}

fn measure_axes_annotation_overhang(
    ax: &AxesSpec,
    rb: &ResolvedAxesBounds,
    est_w: f64,
    est_h: f64,
    theme: &Theme,
) -> SideReservation {
    let mut ov = SideReservation::default();
    accumulate_annotation_overhang(
        &ax.annotations,
        &ax.projection,
        rb.x_bounds,
        rb.y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        est_w,
        est_h,
        theme,
        &mut ov,
    );
    if let (Some(tx), Some(tb)) = (ax.twin_x.as_deref(), rb.twin_x_bounds) {
        accumulate_annotation_overhang(
            &tx.annotations,
            &ax.projection,
            rb.x_bounds,
            tb,
            &ax.config.xscale,
            &tx.config.yscale,
            ax.config.invert_x,
            tx.config.invert_y,
            est_w,
            est_h,
            theme,
            &mut ov,
        );
    }
    if let (Some(ty), Some(tb)) = (ax.twin_y.as_deref(), rb.twin_y_bounds) {
        accumulate_annotation_overhang(
            &ty.annotations,
            &ax.projection,
            tb,
            rb.y_bounds,
            &ty.config.xscale,
            &ax.config.yscale,
            ty.config.invert_x,
            ax.config.invert_y,
            est_w,
            est_h,
            theme,
            &mut ov,
        );
    }
    for (twin, &(kind, tb)) in ax.extra_twins.iter().zip(rb.extra_twin_bounds.iter()) {
        match kind {
            TwinKind::TwinX => accumulate_annotation_overhang(
                &twin.annotations,
                &ax.projection,
                rb.x_bounds,
                tb,
                &ax.config.xscale,
                &twin.config.yscale,
                ax.config.invert_x,
                twin.config.invert_y,
                est_w,
                est_h,
                theme,
                &mut ov,
            ),
            TwinKind::TwinY => accumulate_annotation_overhang(
                &twin.annotations,
                &ax.projection,
                tb,
                rb.y_bounds,
                &twin.config.xscale,
                &ax.config.yscale,
                twin.config.invert_x,
                ax.config.invert_y,
                est_w,
                est_h,
                theme,
                &mut ov,
            ),
        }
    }
    ov
}

#[allow(clippy::too_many_arguments)]
fn accumulate_annotation_overhang(
    annotations: &[plotato_core::AnnotationSpec],
    projection: &AxesProjection,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    invert_x: bool,
    invert_y: bool,
    est_w: f64,
    est_h: f64,
    theme: &Theme,
    ov: &mut SideReservation,
) {
    if annotations.is_empty()
        || !est_w.is_finite()
        || !est_h.is_finite()
        || est_w <= 0.0
        || est_h <= 0.0
    {
        return;
    }
    let stack = theme.font_family_stack();
    let mode = crate::active_layout_text_mode();
    for ann in annotations {
        if ann.text.is_empty() || ann.effective_clip_on() {
            continue;
        }
        let norm_pos = if ann.in_axes_fraction {
            if ann.x.is_finite() && ann.y.is_finite() {
                Some((ann.x, ann.y))
            } else {
                None
            }
        } else if matches!(
            projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) {
            let tx = plotato_core::scale_normalize(ann.x, x_bounds.0, x_bounds.1, xscale);
            let ty = plotato_core::scale_normalize(ann.y, y_bounds.0, y_bounds.1, yscale);
            if tx.is_finite() && ty.is_finite() {
                let nx = if invert_x { 1.0 - tx } else { tx };
                let ny = if invert_y { 1.0 - ty } else { ty };
                Some((nx, ny))
            } else {
                None
            }
        } else {
            None
        };
        let Some((nx, ny)) = norm_pos else {
            continue;
        };
        let anchor_outside = !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny);
        // Reserve layout overhang whenever clip_on=False is explicitly requested, or when
        // an axes-fraction annotation is placed strictly outside [0, 1] x [0, 1].
        if ann.clip_on != Some(false) && !(ann.in_axes_fraction && anchor_outside) {
            continue;
        }
        let px = nx * est_w;
        let py = (1.0 - ny) * est_h;
        let fs = ann
            .font_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.font_size);
        let bold = matches!(ann.font_weight, FontWeight::Bold);
        let ls = ann
            .linespacing
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(plotato_style::DEFAULT_LINESPACING);
        let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
            &ann.text,
            fs,
            bold,
            ann.italic,
            ls,
            stack.as_ref(),
            mode.into(),
        );
        let n_lines = ann.text.split('\n').count().max(1);
        let cy_offset =
            plotato_style::valign_center_y_with_linespacing(0.0, ann.valign, fs, n_lines, ls);
        let box_pad = if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
            let p = if ann.bbox_pad.is_finite() && ann.bbox_pad > 0.0 {
                ann.bbox_pad
            } else {
                0.0
            };
            let lw = ann
                .bbox_linewidth
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.75);
            p + 0.5 * lw
        } else {
            0.0
        };
        let (lx0, lx1) = match ann.align {
            TextAlign::Left => (-box_pad, tw + box_pad),
            TextAlign::Center => (-0.5 * tw - box_pad, 0.5 * tw + box_pad),
            TextAlign::Right => (-tw - box_pad, box_pad),
        };
        let ly0 = cy_offset - 0.5 * th - box_pad;
        let ly1 = cy_offset + 0.5 * th + box_pad;
        let rot = if ann.rotation_deg.is_finite() {
            ann.rotation_deg
        } else {
            0.0
        };
        let (sin_t, cos_t) = rot.to_radians().sin_cos();
        let corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)];
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (lx, ly) in corners {
            let rx = px + lx * cos_t - ly * sin_t;
            let ry = py + lx * sin_t + ly * cos_t;
            min_x = min_x.min(rx);
            max_x = max_x.max(rx);
            min_y = min_y.min(ry);
            max_y = max_y.max(ry);
        }
        const SAFETY_PT: f64 = 2.0;
        if min_x < 0.0 {
            ov.left = ov.left.max(-min_x + SAFETY_PT);
        }
        if max_x > est_w {
            ov.right = ov.right.max(max_x - est_w + SAFETY_PT);
        }
        if min_y < 0.0 {
            ov.top = ov.top.max(-min_y + SAFETY_PT);
        }
        if max_y > est_h {
            ov.bottom = ov.bottom.max(max_y - est_h + SAFETY_PT);
        }
    }
}
