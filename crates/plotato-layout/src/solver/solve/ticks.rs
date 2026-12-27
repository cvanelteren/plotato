use super::super::*;

pub(super) struct SolvedTicks {
    pub(super) x_ticks_all: Vec<TickResult>,
    pub(super) y_ticks_all: Vec<TickResult>,
    pub(super) z_ticks_all: Vec<Option<TickResult>>,
    pub(super) twin_x_ticks_all: Vec<Option<TickResult>>,
    pub(super) twin_y_ticks_all: Vec<Option<TickResult>>,
    pub(super) extra_twin_ticks_all: Vec<Vec<(TwinKind, TickResult)>>,
    pub(super) est_axes_dims: Vec<(f64, f64)>,
}

pub(super) fn compute_all_ticks(
    spec: &FigureSpec,
    resolved_bounds: &[ResolvedAxesBounds],
    est_col_w: &[f64],
    est_row_h: &[f64],
    theme: &Theme,
) -> SolvedTicks {
    let n_axes = spec.axes.len();
    let mut x_ticks_all = Vec::with_capacity(n_axes);
    let mut y_ticks_all = Vec::with_capacity(n_axes);
    let mut z_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_x_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_y_ticks_all = Vec::with_capacity(n_axes);
    let mut extra_twin_ticks_all: Vec<Vec<(TwinKind, TickResult)>> = Vec::with_capacity(n_axes);
    let mut est_axes_dims: Vec<(f64, f64)> = Vec::with_capacity(n_axes);

    for (i, ax) in spec.axes.iter().enumerate() {
        let rb = &resolved_bounds[i];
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

        let (xt, yt, zt) = compute_host_ticks(ax, rb, x_target, y_target);
        let (txt, tyt, extra_ticks) = compute_twin_ticks(ax, rb, x_target, y_target);

        x_ticks_all.push(xt);
        y_ticks_all.push(yt);
        z_ticks_all.push(zt);
        twin_x_ticks_all.push(txt);
        twin_y_ticks_all.push(tyt);
        extra_twin_ticks_all.push(extra_ticks);
    }

    SolvedTicks {
        x_ticks_all,
        y_ticks_all,
        z_ticks_all,
        twin_x_ticks_all,
        twin_y_ticks_all,
        extra_twin_ticks_all,
        est_axes_dims,
    }
}

fn compute_host_ticks(
    ax: &AxesSpec,
    rb: &ResolvedAxesBounds,
    x_target: usize,
    y_target: usize,
) -> (TickResult, TickResult, Option<TickResult>) {
    let x_bar_cats = bar_category_ticks_for_axis(ax, false);
    let y_bar_cats = bar_category_ticks_for_axis(ax, true);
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
    (xt, yt, zt)
}

fn compute_twin_ticks(
    ax: &AxesSpec,
    rb: &ResolvedAxesBounds,
    x_target: usize,
    y_target: usize,
) -> (
    Option<TickResult>,
    Option<TickResult>,
    Vec<(TwinKind, TickResult)>,
) {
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
    (txt, tyt, extra_ticks)
}
