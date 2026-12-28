use super::super::*;

#[allow(clippy::too_many_arguments)]
pub(in crate::solver) fn measure_insets_overhang(
    insets: &[InsetSpec],
    inset_bounds: &[ResolvedAxesBounds],
    parent_frac: [f64; 4],
    host_est_w: f64,
    host_est_h: f64,
    theme: &Theme,
    m: &mut AxesMetrics,
) {
    const EDGE_EPS: f64 = 1e-4;
    let [pfx, pfy, pfw, pfh] = parent_frac;
    let base_tick_mark = tick_mark_outward(theme);
    let is_bold_title = theme.title_weight == FontWeight::Bold;

    for (inset, inset_rb) in insets.iter().zip(inset_bounds.iter()) {
        if inset.bounds_in_figure {
            continue;
        }
        let [cfx, cfy, cfw, cfh] = inset.bounds_frac;
        let fx = pfx + cfx * pfw;
        let fy = pfy + cfy * pfh;
        let fw = cfw * pfw;
        let fh = cfh * pfh;

        let touches_left = fx <= EDGE_EPS;
        let touches_right = fx + fw >= 1.0 - EDGE_EPS;
        let touches_bottom = fy <= EDGE_EPS;
        let touches_top = fy + fh >= 1.0 - EDGE_EPS;

        let est_ix = fx * host_est_w;
        let est_iy = (1.0 - fy - fh) * host_est_h;
        let est_iw = (fw * host_est_w).max(1.0);
        let est_ih = (fh * host_est_h).max(1.0);
        let est_raw_box = Rect::new(est_ix, est_iy, est_iw, est_ih);
        let ax = &inset.axes;
        let est_box =
            adjust_plot_box_for_axes(est_raw_box, ax, inset_rb.x_bounds, inset_rb.y_bounds);

        if touches_left || touches_right || touches_bottom || touches_top {
            let dist_left = est_box.x;
            let dist_right = host_est_w - est_box.right();
            let dist_top = est_box.y;
            let dist_bottom = host_est_h - est_box.bottom();

            let x_bar_cats = bar_category_ticks_for_axis(ax, false);
            let y_bar_cats = bar_category_ticks_for_axis(ax, true);

            let xtick_len = if ax.config.xtick_loc == Some(TickLoc::Neither) {
                0.0
            } else {
                ax.config
                    .xtick_len_pt
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(theme.tick_major_size)
            };
            let ytick_len = if ax.config.ytick_loc == Some(TickLoc::Neither) {
                0.0
            } else {
                ax.config
                    .ytick_len_pt
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(theme.tick_major_size)
            };
            let tick_mark_x = tick_mark_outward_dir_len(
                ax.config.tick_dir_x.unwrap_or(theme.tick_direction),
                xtick_len,
            );
            let tick_mark_y = tick_mark_outward_dir_len(
                ax.config.tick_dir_y.unwrap_or(theme.tick_direction),
                ytick_len,
            );
            let tick_fs_x = ax
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let tick_fs_y = ax
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let hide_cartesian = hides_cartesian_ticks(ax);

            let rot_x = ax.config.tick_rotation_x;
            let theta_x = rot_x.to_radians().abs();
            let (sin_x, cos_x) = (theta_x.sin(), theta_x.cos());
            let rot_y = ax.config.tick_rotation_y;
            let theta_y = rot_y.to_radians().abs();
            let (sin_y, cos_y) = (theta_y.sin(), theta_y.cos());

            let mut layout_xtick_space = 0.0_f64;
            let mut render_xtick_space = 0.0_f64;
            let mut first_xtick_over = 0.0_f64;
            let mut last_xtick_over = 0.0_f64;

            // `build_inset_layout` clamps its auto tick target to `3..=4`; measure both
            // so post-gutter host resizing never causes actual inset ticks to exceed the reservation.
            for x_target in [3usize, 4] {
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
                filter_ticks_to_spine_bounds(&mut x_ticks, ax.config.x_bounds);
                if inset_rb.show_x_ticklabels && !x_ticks.major.is_empty() {
                    let max_layout_h = x_ticks
                        .major
                        .iter()
                        .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).1)
                        .fold(0.0_f64, f64::max);
                    layout_xtick_space = layout_xtick_space
                        .max(base_tick_mark + theme.tick_major_pad + max_layout_h);

                    let mut max_render_h = 0.0_f64;
                    for t in &x_ticks.major {
                        let (tw, th) = measure_text(&t.label, tick_fs_x, false, theme);
                        let proj_h = tw * sin_x + th * cos_x;
                        max_render_h = max_render_h.max(proj_h);
                    }
                    render_xtick_space =
                        render_xtick_space.max(tick_mark_x + theme.tick_major_pad + max_render_h);

                    let leftmost = if ax.config.invert_x {
                        x_ticks.major.last()
                    } else {
                        x_ticks.major.first()
                    };
                    if let Some(t) = leftmost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_x, false, theme);
                        let proj_w = tw * cos_x + th * sin_x;
                        let half_left = if rot_x.abs() <= 1e-6 {
                            0.5 * proj_w
                        } else if (ax.config.x_tick_loc == Some(Side::Top)) == (rot_x > 0.0) {
                            proj_w
                        } else {
                            0.0
                        };
                        first_xtick_over = first_xtick_over.max(half_left);
                    }
                    let rightmost = if ax.config.invert_x {
                        x_ticks.major.first()
                    } else {
                        x_ticks.major.last()
                    };
                    if let Some(t) = rightmost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_x, false, theme);
                        let proj_w = tw * cos_x + th * sin_x;
                        let half_right = if rot_x.abs() <= 1e-6 {
                            0.5 * proj_w
                        } else if (ax.config.x_tick_loc == Some(Side::Top)) == (rot_x < 0.0) {
                            proj_w
                        } else {
                            0.0
                        };
                        last_xtick_over = last_xtick_over.max(half_right);
                    }
                } else if !hide_cartesian && !x_ticks.major.is_empty() {
                    render_xtick_space = render_xtick_space.max(tick_mark_x);
                }
            }

            let mut layout_ytick_space = 0.0_f64;
            let mut render_ytick_space = 0.0_f64;
            let mut bot_ytick_over = 0.0_f64;
            let mut top_ytick_over = 0.0_f64;

            for y_target in [3usize, 4] {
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
                filter_ticks_to_spine_bounds(&mut y_ticks, ax.config.y_bounds);
                if inset_rb.show_y_ticklabels && !y_ticks.major.is_empty() {
                    let max_layout_w = y_ticks
                        .major
                        .iter()
                        .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).0)
                        .fold(0.0_f64, f64::max);
                    layout_ytick_space = layout_ytick_space
                        .max(base_tick_mark + theme.tick_major_pad + max_layout_w);

                    let mut max_render_w = 0.0_f64;
                    for t in &y_ticks.major {
                        let (tw, th) = measure_text(&t.label, tick_fs_y, false, theme);
                        let proj_w = tw * cos_y + th * sin_y;
                        max_render_w = max_render_w.max(proj_w);
                    }
                    render_ytick_space =
                        render_ytick_space.max(tick_mark_y + theme.tick_major_pad + max_render_w);

                    let bottommost = if ax.config.invert_y {
                        y_ticks.major.last()
                    } else {
                        y_ticks.major.first()
                    };
                    if let Some(t) = bottommost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_y, false, theme);
                        let proj_h = tw * sin_y + th * cos_y;
                        bot_ytick_over = bot_ytick_over.max(0.5 * proj_h);
                    }
                    let topmost = if ax.config.invert_y {
                        y_ticks.major.first()
                    } else {
                        y_ticks.major.last()
                    };
                    if let Some(t) = topmost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_y, false, theme);
                        let proj_h = tw * sin_y + th * cos_y;
                        top_ytick_over = top_ytick_over.max(0.5 * proj_h);
                    }
                } else if !hide_cartesian && !y_ticks.major.is_empty() {
                    render_ytick_space = render_ytick_space.max(tick_mark_y);
                }
            }

            let xlabel_space = ax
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
                    let (lw, lh) = measure_text(text, fs, false, theme);
                    let (_, rot_h) = rotated_label_extents(lw, lh, effective_xlabel_rotation(ax));
                    effective_label_pad_x(ax, theme) + rot_h
                })
                .unwrap_or(0.0);

            let ylabel_space = ax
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
                    let (lw, lh) = measure_text(text, fs, false, theme);
                    let (rot_w, _) = rotated_label_extents(lw, lh, effective_ylabel_rotation(ax));
                    effective_label_pad_y(ax, theme) + rot_w
                })
                .unwrap_or(0.0);

            let title_space = ax
                .config
                .title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| {
                    let (_, th) = measure_text(text, theme.title_size, is_bold_title, theme);
                    effective_title_pad(ax, theme) + th
                })
                .unwrap_or(0.0);

            let x_ticks_on_top = ax.config.x_tick_loc == Some(Side::Top);
            let y_ticks_on_right = ax.config.y_tick_loc == Some(Side::Right);

            let bottom_chrome = if x_ticks_on_top {
                if xlabel_space > 0.0 {
                    layout_xtick_space + xlabel_space
                } else {
                    0.0
                }
            } else {
                render_xtick_space.max(layout_xtick_space + xlabel_space)
            };
            let top_tick_chrome = if x_ticks_on_top {
                render_xtick_space.max(layout_xtick_space)
            } else {
                0.0
            };
            let top_chrome = top_tick_chrome.max(title_space);

            let left_chrome = if y_ticks_on_right {
                if ylabel_space > 0.0 {
                    layout_ytick_space + ylabel_space
                } else {
                    0.0
                }
            } else {
                render_ytick_space.max(layout_ytick_space + ylabel_space)
            };
            let right_chrome = if y_ticks_on_right {
                render_ytick_space.max(layout_ytick_space)
            } else {
                0.0
            };

            if touches_left {
                m.inset_overhang
                    .max_side(Side::Left, (left_chrome - dist_left).max(0.0));
                m.first_xtick_half_w = m
                    .first_xtick_half_w
                    .max((first_xtick_over - dist_left).max(0.0));
            }
            if touches_right {
                m.inset_overhang
                    .max_side(Side::Right, (right_chrome - dist_right).max(0.0));
                m.last_xtick_half_w = m
                    .last_xtick_half_w
                    .max((last_xtick_over - dist_right).max(0.0));
            }
            if touches_top {
                m.inset_overhang
                    .max_side(Side::Top, (top_chrome - dist_top).max(0.0));
                m.top_ytick_half_h = m.top_ytick_half_h.max((top_ytick_over - dist_top).max(0.0));
            }
            if touches_bottom {
                m.inset_overhang
                    .max_side(Side::Bottom, (bottom_chrome - dist_bottom).max(0.0));
                m.bot_ytick_half_h = m
                    .bot_ytick_half_h
                    .max((bot_ytick_over - dist_bottom).max(0.0));
            }
        }

        if !ax.insets.is_empty() && !inset_rb.inset_bounds.is_empty() {
            let child_parent_frac = if (est_box.x - est_raw_box.x).abs() < 1e-9
                && (est_box.y - est_raw_box.y).abs() < 1e-9
                && (est_box.width - est_raw_box.width).abs() < 1e-9
                && (est_box.height - est_raw_box.height).abs() < 1e-9
            {
                [fx, fy, fw, fh]
            } else {
                let hw = host_est_w.max(1.0);
                let hh = host_est_h.max(1.0);
                [
                    est_box.x / hw,
                    (host_est_h - est_box.bottom()) / hh,
                    est_box.width / hw,
                    est_box.height / hh,
                ]
            };
            measure_insets_overhang(
                &ax.insets,
                &inset_rb.inset_bounds,
                child_parent_frac,
                host_est_w,
                host_est_h,
                theme,
                m,
            );
        }
    }
}

pub(in crate::solver) fn map_data_to_canvas_x(
    val: f64,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
    plot_box: Rect,
) -> f64 {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    let fv = scale_forward(val, scale);
    let mut t = if f0.is_finite() && f1.is_finite() && fv.is_finite() && (f1 - f0).abs() > 1e-12 {
        (fv - f0) / (f1 - f0)
    } else {
        0.5
    };
    if invert {
        t = 1.0 - t;
    }
    plot_box.x + t * plot_box.width
}

pub(in crate::solver) fn map_data_to_canvas_y(
    val: f64,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
    plot_box: Rect,
) -> f64 {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    let fv = scale_forward(val, scale);
    let mut t = if f0.is_finite() && f1.is_finite() && fv.is_finite() && (f1 - f0).abs() > 1e-12 {
        (fv - f0) / (f1 - f0)
    } else {
        0.5
    };
    if invert {
        t = 1.0 - t;
    }
    plot_box.y + (1.0 - t) * plot_box.height
}

pub(in crate::solver) fn compute_zoom_connectors(
    ind: Rect,
    ins: Rect,
) -> Vec<([f64; 2], [f64; 2])> {
    let ind_tl = [ind.x, ind.y];
    let ind_tr = [ind.right(), ind.y];
    let ind_br = [ind.right(), ind.bottom()];
    let ind_bl = [ind.x, ind.bottom()];

    let ins_tl = [ins.x, ins.y];
    let ins_tr = [ins.right(), ins.y];
    let ins_br = [ins.right(), ins.bottom()];
    let ins_bl = [ins.x, ins.bottom()];

    if ins.x >= ind.right() {
        if ins.bottom() <= ind.y {
            vec![(ind_tl, ins_tl), (ind_br, ins_br)]
        } else if ins.y >= ind.bottom() {
            vec![(ind_tr, ins_tr), (ind_bl, ins_bl)]
        } else {
            vec![(ind_tr, ins_tl), (ind_br, ins_bl)]
        }
    } else if ins.right() <= ind.x {
        if ins.bottom() <= ind.y {
            vec![(ind_tr, ins_tr), (ind_bl, ins_bl)]
        } else if ins.y >= ind.bottom() {
            vec![(ind_tl, ins_tl), (ind_br, ins_br)]
        } else {
            vec![(ind_tl, ins_tr), (ind_bl, ins_br)]
        }
    } else if ins.bottom() <= ind.y {
        vec![(ind_tl, ins_bl), (ind_tr, ins_br)]
    } else if ins.y >= ind.bottom() {
        vec![(ind_bl, ins_tl), (ind_br, ins_tr)]
    } else {
        let dx = ins.center_x() - ind.center_x();
        let dy = ins.center_y() - ind.center_y();
        if (dx >= 0.0) == (dy <= 0.0) {
            vec![(ind_tl, ins_tl), (ind_br, ins_br)]
        } else {
            vec![(ind_tr, ins_tr), (ind_bl, ins_bl)]
        }
    }
}
