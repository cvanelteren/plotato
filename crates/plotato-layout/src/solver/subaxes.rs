use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn measure_insets_overhang(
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

pub(super) fn measure_secondary_axis(
    sec: &SecondaryAxisSpec,
    host_ax: &AxesSpec,
    tick_mark: f64,
    theme: &Theme,
    m: &mut AxesMetrics,
) -> SecondaryAxisMetric {
    let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
    let host_scale = if horizontal {
        &host_ax.config.xscale
    } else {
        &host_ax.config.yscale
    };

    let finite_vals: Vec<(usize, f64)> = sec
        .tick_values
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    let step = if finite_vals.len() >= 2 {
        (finite_vals[finite_vals.len() - 1].1 - finite_vals[0].1).abs()
            / (finite_vals.len() - 1) as f64
    } else {
        1.0
    };

    let ticks: Vec<(f64, String)> = finite_vals
        .into_iter()
        .map(|(idx, v)| {
            let lbl = sec
                .tick_labels
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format_tick(v, host_scale, step));
            (v, lbl)
        })
        .collect();

    let tick_space = if !ticks.is_empty() {
        if horizontal {
            let mut max_h = 0.0_f64;
            for (i, (_, lbl)) in ticks.iter().enumerate() {
                let (tw, th) = measure_text(lbl, theme.tick_label_size, false, theme);
                max_h = max_h.max(th);
                if i == 0 {
                    m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw);
                }
                if i + 1 == ticks.len() {
                    m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw);
                }
            }
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let mut max_w = 0.0_f64;
            for (i, (_, lbl)) in ticks.iter().enumerate() {
                let (tw, th) = measure_text(lbl, theme.tick_label_size, false, theme);
                max_w = max_w.max(tw);
                if i == 0 {
                    m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th);
                }
                if i + 1 == ticks.len() {
                    m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th);
                }
            }
            tick_mark + theme.tick_major_pad + max_w
        }
    } else {
        0.0
    };

    let label = sec
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (label_h, label_space) = if let Some(lbl) = label.as_deref() {
        let (_, h) = measure_text(lbl, theme.label_size, false, theme);
        (h, theme.label_pad + h)
    } else {
        (0.0, 0.0)
    };

    SecondaryAxisMetric {
        side: sec.side,
        ticks,
        tick_space,
        label,
        label_h,
        label_space,
    }
}

pub(super) fn map_data_to_canvas_x(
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

pub(super) fn map_data_to_canvas_y(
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

pub(super) fn compute_zoom_connectors(ind: Rect, ins: Rect) -> Vec<([f64; 2], [f64; 2])> {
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

#[allow(clippy::too_many_arguments)]
fn compute_geo_zoom_connectors(
    host_ax: &AxesSpec,
    host_box: Rect,
    host_rb: &ResolvedAxesBounds,
    inset_box: Rect,
    host_proj: plotato_geo::GeoProjection,
    host_clon: f64,
    lonlim: (f64, f64),
    latlim: (f64, f64),
) -> Vec<([f64; 2], [f64; 2])> {
    let (lon0, lon1) = (lonlim.0.min(lonlim.1), lonlim.0.max(lonlim.1));
    let (lat0, lat1) = (
        latlim.0.min(latlim.1).clamp(-89.9, 89.9),
        latlim.0.max(latlim.1).clamp(-89.9, 89.9),
    );
    let to_canvas = |lon: f64, lat: f64| -> Option<[f64; 2]> {
        let [px, py] = plotato_geo::project_lonlat_shifted(lon, lat, host_proj, host_clon)?;
        let sx = map_data_to_canvas_x(
            px,
            host_rb.x_bounds,
            &ScaleKind::Linear,
            host_ax.config.invert_x,
            host_box,
        );
        let sy = map_data_to_canvas_y(
            py,
            host_rb.y_bounds,
            &ScaleKind::Linear,
            host_ax.config.invert_y,
            host_box,
        );
        if sx.is_finite() && sy.is_finite() {
            Some([sx, sy])
        } else {
            None
        }
    };

    // Geographic ROI corners: 0=TL (lon0,lat1), 1=TR (lon1,lat1), 2=BR (lon1,lat0), 3=BL (lon0,lat0)
    let corner_geo = [(lon0, lat1), (lon1, lat1), (lon1, lat0), (lon0, lat0)];
    let mut corner_pt = [None; 4];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for (i, &(lo, la)) in corner_geo.iter().enumerate() {
        if let Some(p) = to_canvas(lo, la) {
            corner_pt[i] = Some(p);
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    if !min_x.is_finite() || !max_x.is_finite() {
        return Vec::new();
    }
    let ind = Rect::new(
        min_x,
        min_y,
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
    );
    let roi_tl = corner_pt[0].unwrap_or([ind.x, ind.y]);
    let roi_tr = corner_pt[1].unwrap_or([ind.right(), ind.y]);
    let roi_br = corner_pt[2].unwrap_or([ind.right(), ind.bottom()]);
    let roi_bl = corner_pt[3].unwrap_or([ind.x, ind.bottom()]);
    let roi_pts = [roi_tl, roi_tr, roi_br, roi_bl];

    let ins_tl = [inset_box.x, inset_box.y];
    let ins_tr = [inset_box.right(), inset_box.y];
    let ins_br = [inset_box.right(), inset_box.bottom()];
    let ins_bl = [inset_box.x, inset_box.bottom()];

    // Choose 2 non-crossing corner pairs `(roi_corner_idx, inset_corner_pt)`
    let pairs: [(usize, [f64; 2]); 2] = if inset_box.x >= ind.right() {
        if inset_box.bottom() <= ind.y {
            [(0, ins_tl), (2, ins_br)]
        } else if inset_box.y >= ind.bottom() {
            [(1, ins_tr), (3, ins_bl)]
        } else {
            [(1, ins_tl), (2, ins_bl)]
        }
    } else if inset_box.right() <= ind.x {
        if inset_box.bottom() <= ind.y {
            [(1, ins_tr), (3, ins_bl)]
        } else if inset_box.y >= ind.bottom() {
            [(0, ins_tl), (2, ins_br)]
        } else {
            [(0, ins_tr), (3, ins_br)]
        }
    } else if inset_box.bottom() <= ind.y {
        [(0, ins_bl), (1, ins_br)]
    } else if inset_box.y >= ind.bottom() {
        [(3, ins_tl), (2, ins_tr)]
    } else {
        let dx = inset_box.center_x() - ind.center_x();
        let dy = inset_box.center_y() - ind.center_y();
        if (dx >= 0.0) == (dy <= 0.0) {
            [(0, ins_tl), (2, ins_br)]
        } else {
            [(1, ins_tr), (3, ins_bl)]
        }
    };

    let unproject_canvas = |pt: [f64; 2]| -> Option<(f64, f64)> {
        if host_box.width <= 1e-9 || host_box.height <= 1e-9 {
            return None;
        }
        let mut tx = (pt[0] - host_box.x) / host_box.width;
        let mut ty = 1.0 - (pt[1] - host_box.y) / host_box.height;
        if host_ax.config.invert_x {
            tx = 1.0 - tx;
        }
        if host_ax.config.invert_y {
            ty = 1.0 - ty;
        }
        let px = host_rb.x_bounds.0 + tx * (host_rb.x_bounds.1 - host_rb.x_bounds.0);
        let py = host_rb.y_bounds.0 + ty * (host_rb.y_bounds.1 - host_rb.y_bounds.0);
        plotato_geo::inverse_project_lonlat_shifted(px, py, host_proj, host_clon)
    };

    let mut out = Vec::new();
    for (roi_idx, ins_pt) in pairs {
        let start_pt = roi_pts[roi_idx];
        let (rlon, rlat) = corner_geo[roi_idx];
        // Use geodesic leader curve when the inset corner also lies cleanly inside the projection
        let mut used_geodesic = false;
        if let Some((ilon, ilat)) = unproject_canvas(ins_pt) {
            let arcs = plotato_geo::geodesic_arc(rlon, rlat, ilon, ilat, 18);
            if arcs.len() == 1 && arcs[0].len() >= 2 {
                let mut poly: Vec<[f64; 2]> = Vec::with_capacity(arcs[0].len());
                let mut ok = true;
                for (k, &(lo, la)) in arcs[0].iter().enumerate() {
                    if k == 0 {
                        poly.push(start_pt);
                    } else if k + 1 == arcs[0].len() {
                        poly.push(ins_pt);
                    } else if let Some(cp) = to_canvas(lo, la) {
                        poly.push(cp);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && poly.len() >= 2 {
                    // Reject wild over-the-pole great circles when chord deviation is excessive
                    let chord_dx = ins_pt[0] - start_pt[0];
                    let chord_dy = ins_pt[1] - start_pt[1];
                    let chord_len = chord_dx.hypot(chord_dy).max(1e-6);
                    let mut max_dev = 0.0_f64;
                    for pt in &poly {
                        let cross = ((pt[0] - start_pt[0]) * chord_dy
                            - (pt[1] - start_pt[1]) * chord_dx)
                            .abs();
                        max_dev = max_dev.max(cross / chord_len);
                    }
                    if max_dev <= 0.18 * chord_len {
                        for w in poly.windows(2) {
                            out.push((w[0], w[1]));
                        }
                        used_geodesic = true;
                    }
                }
            }
        }
        if !used_geodesic {
            out.push((start_pt, ins_pt));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_inset_layout(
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
                host_ax, host_box, host_rb, inset_box, *host_proj, *host_clon, *lonlim, *latlim,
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

pub(super) fn build_secondary_axes_layouts(
    plot_box: Rect,
    m: &AxesMetrics,
    theme: &Theme,
) -> Vec<SecondaryAxisLayout> {
    let mut top_off = m.twin_y_space;
    let mut right_off = m.twin_x_space;
    let mut bottom_off = m.xtick_space + m.xlabel_space;
    let mut left_off = m.ytick_space + m.ylabel_space;

    let mut out = Vec::with_capacity(m.sec_axis_metrics.len());
    for sm in &m.sec_axis_metrics {
        let label = sm.label.as_ref().map(|text| match sm.side {
            Side::Top => PositionedText {
                text: text.clone(),
                x: plot_box.center_x(),
                y: plot_box.y - top_off - sm.tick_space - theme.label_pad - 0.5 * sm.label_h,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
            Side::Bottom => PositionedText {
                text: text.clone(),
                x: plot_box.center_x(),
                y: plot_box.bottom()
                    + bottom_off
                    + sm.tick_space
                    + theme.label_pad
                    + 0.5 * sm.label_h,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
            Side::Right => PositionedText {
                text: text.clone(),
                x: plot_box.right()
                    + right_off
                    + sm.tick_space
                    + theme.label_pad
                    + 0.5 * sm.label_h,
                y: plot_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            },
            Side::Left => PositionedText {
                text: text.clone(),
                x: plot_box.x - left_off - sm.tick_space - theme.label_pad - 0.5 * sm.label_h,
                y: plot_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            },
        });

        let total = sm.tick_space + sm.label_space;
        match sm.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }

        out.push(SecondaryAxisLayout {
            side: sm.side,
            ticks: sm.ticks.clone(),
            label,
        });
    }
    out
}
