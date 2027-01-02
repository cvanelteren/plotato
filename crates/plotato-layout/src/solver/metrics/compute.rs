use super::super::*;
use super::ticks::{AxesMetrics, resolve_wcs_tick_placement};

pub(in super::super) fn tick_mark_outward_dir_len(dir: TickDirection, len: f64) -> f64 {
    match dir {
        TickDirection::Out | TickDirection::InOut => len,
        TickDirection::In => 0.0,
    }
}

pub(in super::super) fn tick_mark_outward_dir(dir: TickDirection, theme: &Theme) -> f64 {
    tick_mark_outward_dir_len(dir, theme.tick_major_size)
}

pub(in super::super) fn tick_mark_outward(theme: &Theme) -> f64 {
    tick_mark_outward_dir(theme.tick_direction, theme)
}

pub(in super::super) fn effective_title_pad(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .title_pad_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.title_pad)
}

pub(in super::super) struct AxesMetricsInput<'a> {
    pub(in super::super) ax: &'a AxesSpec,
    pub(in super::super) x_bounds: (f64, f64),
    pub(in super::super) y_bounds: (f64, f64),
    pub(in super::super) est_w: f64,
    pub(in super::super) est_h: f64,
    pub(in super::super) x_ticks: &'a TickResult,
    pub(in super::super) y_ticks: &'a TickResult,
    pub(in super::super) z_ticks: Option<&'a TickResult>,
    pub(in super::super) twin_x_ticks: Option<&'a TickResult>,
    pub(in super::super) twin_y_ticks: Option<&'a TickResult>,
    pub(in super::super) extra_twin_ticks: &'a [(TwinKind, TickResult)],
    pub(in super::super) inset_bounds: &'a [ResolvedAxesBounds],
    pub(in super::super) show_x_ticklabels: bool,
    pub(in super::super) show_y_ticklabels: bool,
    pub(in super::super) keep_xlabel: bool,
    pub(in super::super) keep_ylabel: bool,
    pub(in super::super) abc_text: Option<&'a str>,
    pub(in super::super) abc_loc: Option<AbcLocation>,
    pub(in super::super) theme: &'a Theme,
}

pub(in super::super) fn compute_axes_metrics(input: &AxesMetricsInput<'_>) -> AxesMetrics {
    let AxesMetricsInput {
        ax,
        x_bounds,
        y_bounds,
        est_w,
        est_h,
        x_ticks,
        y_ticks,
        z_ticks,
        twin_x_ticks,
        twin_y_ticks,
        extra_twin_ticks,
        inset_bounds,
        show_x_ticklabels,
        show_y_ticklabels,
        keep_xlabel,
        keep_ylabel,
        abc_text,
        abc_loc,
        theme,
    } = *input;
    let mut m = AxesMetrics::default();
    let tick_mark = tick_mark_outward(theme);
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

    let tick_bold_x = ax.config.tick_label_weight_x == Some(FontWeight::Bold);
    let tick_bold_y = ax.config.tick_label_weight_y == Some(FontWeight::Bold);

    if show_x_ticklabels && !x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_h = 0.0_f64;
        for (i, t) in x_ticks.major.iter().enumerate() {
            let (tw, th) = measure_text(&t.label, tick_fs_x, tick_bold_x, theme);
            let proj_h = tw * sin_t + th * cos_t;
            let proj_w = tw * cos_t + th * sin_t;
            max_h = max_h.max(proj_h);
            if i == 0 {
                m.first_xtick_half_w = 0.5 * proj_w;
            }
            if i + 1 == x_ticks.major.len() {
                m.last_xtick_half_w = 0.5 * proj_w;
            }
        }
        m.xtick_space = tick_mark_x + theme.tick_major_pad + max_h;
    } else if !hide_cartesian && !x_ticks.major.is_empty() {
        m.xtick_space = tick_mark_x;
    }

    if show_y_ticklabels && !y_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_y.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_w = 0.0_f64;
        for (i, t) in y_ticks.major.iter().enumerate() {
            let (tw, th) = measure_text(&t.label, tick_fs_y, tick_bold_y, theme);
            let proj_w = tw * cos_t + th * sin_t;
            let proj_h = tw * sin_t + th * cos_t;
            max_w = max_w.max(proj_w);
            if i == 0 {
                m.bot_ytick_half_h = 0.5 * proj_h;
            }
            if i + 1 == y_ticks.major.len() {
                m.top_ytick_half_h = 0.5 * proj_h;
            }
        }
        m.ytick_space = tick_mark_y + theme.tick_major_pad + max_w;
    } else if !hide_cartesian && !y_ticks.major.is_empty() {
        m.ytick_space = tick_mark_y;
    }

    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let (pt, frac) = spine_outward_pt_and_frac(side, &ax.config.spine_offsets);
        let dim = match side {
            Side::Left | Side::Right => est_w,
            Side::Top | Side::Bottom => est_h,
        };
        m.main_spine_out.max_side(side, pt + frac * dim);
    }

    let mut account_twin = |twin: &AxesSpec, kind: TwinKind, ticks: &TickResult| {
        let side = twin_active_side(twin, kind);
        let (pt, frac) = spine_outward_pt_and_frac(side, &twin.config.spine_offsets);
        let dim = match side {
            Side::Left | Side::Right => est_w,
            Side::Top | Side::Bottom => est_h,
        };
        let outward = pt + frac * dim;
        let (tick_space, label_space, label_h) = measure_twin_chrome(twin, kind, ticks, theme);
        let tick_fs = match kind {
            TwinKind::TwinX => twin
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
            TwinKind::TwinY => twin
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
        };
        if !ticks.major.is_empty() {
            match kind {
                TwinKind::TwinX => {
                    let (_, th0) = measure_text(&ticks.major[0].label, tick_fs, false, theme);
                    let (_, th1) = measure_text(
                        &ticks.major[ticks.major.len() - 1].label,
                        tick_fs,
                        false,
                        theme,
                    );
                    m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th0);
                    m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th1);
                }
                TwinKind::TwinY => {
                    let (tw0, _) = measure_text(&ticks.major[0].label, tick_fs, false, theme);
                    let (tw1, _) = measure_text(
                        &ticks.major[ticks.major.len() - 1].label,
                        tick_fs,
                        false,
                        theme,
                    );
                    m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw0);
                    m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw1);
                }
            }
        }
        m.twin_side_space
            .max_side(side, outward + tick_space + label_space);
        (side, tick_space, label_space, label_h)
    };

    if let (Some(tx), Some(ticks)) = (ax.twin_x.as_deref(), twin_x_ticks) {
        let (side, tick_space, label_space, label_h) = account_twin(tx, TwinKind::TwinX, ticks);
        if side == Side::Right {
            m.twin_x_tick_space = tick_space;
            m.twin_x_label_space = label_space;
            m.twin_x_label_h = label_h;
            m.twin_x_space = tick_space + label_space;
        }
    }

    if let (Some(ty), Some(ticks)) = (ax.twin_y.as_deref(), twin_y_ticks) {
        let (side, tick_space, label_space, label_h) = account_twin(ty, TwinKind::TwinY, ticks);
        if side == Side::Top {
            m.twin_y_tick_space = tick_space;
            m.twin_y_label_space = label_space;
            m.twin_y_label_h = label_h;
            m.twin_y_space = tick_space + label_space;
        }
    }

    for (twin, (kind, ticks)) in ax.extra_twins.iter().zip(extra_twin_ticks.iter()) {
        account_twin(twin, *kind, ticks);
    }

    if keep_xlabel
        && ax.config.axis_on
        && let Some(lbl) = ax
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let fs = ax
            .config
            .xlabel_size
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.label_size);
        let (w, h) = measure_text(lbl, fs, false, theme);
        let (_, rot_h) = rotated_label_extents(w, h, effective_xlabel_rotation(ax));
        m.xlabel_h = rot_h;
        m.xlabel_space = effective_label_pad_x(ax, theme) + rot_h;
    }

    if keep_ylabel
        && ax.config.axis_on
        && !matches!(ax.projection, AxesProjection::ThreeD(_))
        && let Some(lbl) = ax
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let fs = ax
            .config
            .ylabel_size
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.label_size);
        let (w, h) = measure_text(lbl, fs, false, theme);
        let (rot_w, _) = rotated_label_extents(w, h, effective_ylabel_rotation(ax));
        m.ylabel_h = rot_w;
        m.ylabel_space = effective_label_pad_y(ax, theme) + rot_w;
    }

    if matches!(ax.projection, AxesProjection::ThreeD(_)) && ax.config.axis_on {
        let has_zlabel = ax
            .config
            .zlabel
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let mut max_z_tick_w = 18.0_f64;
        if let Some(zt) = z_ticks {
            for t in &zt.major {
                let (tw, _) = measure_text(&t.label, theme.tick_label_size, false, theme);
                max_z_tick_w = max_z_tick_w.max(tw);
            }
        }
        let side_gutter = tick_mark
            + theme.tick_major_pad
            + max_z_tick_w
            + if has_zlabel {
                theme.label_size + 14.0
            } else {
                4.0
            };
        m.extra_pad.left = m.extra_pad.left.max(side_gutter);
        m.extra_pad.right = m.extra_pad.right.max(side_gutter);
        let has_xy_label = ax
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
            || ax
                .config
                .ylabel
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
        let bot_gutter = tick_mark
            + theme.tick_major_pad
            + theme.tick_label_size
            + if has_xy_label {
                theme.label_size + 18.0
            } else {
                6.0
            };
        m.extra_pad.bottom = m.extra_pad.bottom.max(bot_gutter);
        m.xlabel_space = 0.0;
        m.ylabel_space = 0.0;
    }

    let is_bold_title = effective_title_weight(ax, theme) == FontWeight::Bold;
    for opt_t in [
        ax.config.title.as_deref(),
        ax.config.ltitle.as_deref(),
        ax.config.rtitle.as_deref(),
    ] {
        if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
            let (_, h) = measure_text(t, theme.title_size, is_bold_title, theme);
            m.title_h = m.title_h.max(h);
        }
    }

    if let Some(abc) = abc_text {
        let is_bold = theme.abc_weight == FontWeight::Bold;
        let (w, h) = measure_text(abc, effective_abc_size(ax, theme), is_bold, theme);
        m.abc_w = w;
        m.abc_h = h;
    }

    let outer_abc_h = if matches!(
        abc_loc,
        Some(AbcLocation::UpperLeftOuter | AbcLocation::CenterOuter | AbcLocation::UpperRightOuter)
    ) {
        m.abc_h
    } else {
        0.0
    };
    m.top_text_h = m.title_h.max(outer_abc_h);
    if m.top_text_h > 0.0 {
        m.top_text_space = effective_title_pad(ax, theme) + m.top_text_h;
    }

    for panel in &ax.panels {
        let w = if panel.width_pt.is_finite() {
            panel.width_pt.max(0.0)
        } else {
            0.0
        };
        let gap = compute_panel_gap_pt(panel, ax, &m, theme);
        let extra = panel_outer_extra_pt(panel, theme);
        m.panels.add(panel.side, (gap + w + extra).max(0.0));
    }

    for sec in &ax.config.secondary_axes {
        let sm = measure_secondary_axis(sec, ax, tick_mark, theme, &mut m);
        m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
        m.sec_axis_metrics.push(sm);
    }

    // Synthesize top/right secondary axes for WCS primary "bt"/"lr" ticklabel positions
    // and native WCS secondary frame overlays (`get_coords_overlay`)
    if let AxesProjection::Wcs(wcs) = &ax.projection {
        let wp = resolve_wcs_tick_placement(ax);
        let need_top = wp.x_extra_top_ticks && show_x_ticklabels;
        let need_right = wp.y_extra_right_ticks && show_y_ticklabels;
        if need_top || need_right {
            let grid = plotato_geo::compute_wcs_grid(
                wcs,
                x_bounds,
                y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            if need_top && !grid.top_ticks.is_empty() {
                let sec = SecondaryAxisSpec {
                    side: Side::Top,
                    tick_values: grid.top_ticks.iter().map(|t| t.pixel_pos).collect(),
                    tick_labels: grid.top_ticks.iter().map(|t| t.label.clone()).collect(),
                    label: None,
                };
                let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                m.sec_axis_metrics.push(sm);
            }
            if need_right && !grid.right_ticks.is_empty() {
                let sec = SecondaryAxisSpec {
                    side: Side::Right,
                    tick_values: grid.right_ticks.iter().map(|t| t.pixel_pos).collect(),
                    tick_labels: grid.right_ticks.iter().map(|t| t.label.clone()).collect(),
                    label: None,
                };
                let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                m.sec_axis_metrics.push(sm);
            }
        }
        if !wcs.overlays.is_empty() {
            for overlay in &wcs.overlays {
                let og = plotato_geo::compute_wcs_overlay_grid(
                    wcs,
                    overlay,
                    x_bounds,
                    y_bounds,
                    ax.config.invert_x,
                    ax.config.invert_y,
                    4,
                );
                let (top_label, right_label) = if og.swapped_top_right {
                    (overlay.label_lat.clone(), overlay.label_lon.clone())
                } else {
                    (overlay.label_lon.clone(), overlay.label_lat.clone())
                };
                if overlay.show_top_ticks && !og.top_ticks.is_empty() {
                    let sec = SecondaryAxisSpec {
                        side: Side::Top,
                        tick_values: og.top_ticks.iter().map(|t| t.pixel_pos).collect(),
                        tick_labels: og.top_ticks.iter().map(|t| t.label.clone()).collect(),
                        label: top_label,
                    };
                    let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                    m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                    m.sec_axis_metrics.push(sm);
                }
                if overlay.show_right_ticks && !og.right_ticks.is_empty() {
                    let sec = SecondaryAxisSpec {
                        side: Side::Right,
                        tick_values: og.right_ticks.iter().map(|t| t.pixel_pos).collect(),
                        tick_labels: og.right_ticks.iter().map(|t| t.label.clone()).collect(),
                        label: right_label,
                    };
                    let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                    m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                    m.sec_axis_metrics.push(sm);
                }
            }
        }
    }

    // Reserve outer tick-label gutter for Geo axes when meridian/parallel labels are enabled
    let (geo_l, geo_r, geo_t, geo_b) = crate::geo_labels::estimate_geo_label_padding(ax, theme);
    m.extra_pad.left += geo_l;
    m.extra_pad.right += geo_r;
    m.extra_pad.top += geo_t;
    m.extra_pad.bottom += geo_b;

    // Reserve extra top/right breathing room for Taylor correlation arc title
    if let AxesProjection::Taylor { corr_label, .. } = &ax.projection
        && corr_label
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
    {
        m.extra_pad.top += 12.0;
        m.extra_pad.right += 16.0;
    }

    if !ax.insets.is_empty() && !inset_bounds.is_empty() {
        measure_insets_overhang(
            &ax.insets,
            inset_bounds,
            [0.0, 0.0, 1.0, 1.0],
            est_w,
            est_h,
            theme,
            &mut m,
        );
    }

    m
}
