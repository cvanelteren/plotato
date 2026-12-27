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

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::Camera3D;

    #[test]
    fn compute_all_ticks_handles_host_twins_extra_twins_and_axis_off() {
        let mut spec = FigureSpec::subplots(1, 2);
        spec.axes[0].config.xlim = Some((0.0, 10.0));
        spec.axes[0].config.ylim = Some((-5.0, 5.0));
        spec.axes[0].config.x_bounds = Some((2.0, 8.0));

        let mut tx = AxesSpec::new(100, spec.axes[0].cell);
        tx.config.ylim = Some((0.0, 100.0));
        spec.axes[0].twin_x = Some(Box::new(tx));

        let mut ty = AxesSpec::new(101, spec.axes[0].cell);
        ty.config.xlim = Some((400.0, 700.0));
        spec.axes[0].twin_y = Some(Box::new(ty));

        let mut extra = AxesSpec::new(102, spec.axes[0].cell);
        extra.twin_kind = Some(TwinKind::TwinX);
        extra.config.ylim = Some((10.0, 20.0));
        spec.axes[0].extra_twins.push(extra);

        spec.axes[1].config.axis_on = false;
        spec.axes[1].config.xlim = Some((0.0, 1.0));
        spec.axes[1].config.ylim = Some((0.0, 1.0));

        let rb = resolve_all_bounds(&spec);
        let theme = spec.effective_theme();
        let solved = compute_all_ticks(&spec, &rb, &[180.0, 180.0], &[120.0], &theme);

        assert_eq!(solved.x_ticks_all.len(), 2);
        assert_eq!(solved.y_ticks_all.len(), 2);
        assert_eq!(solved.z_ticks_all.len(), 2);
        assert_eq!(solved.twin_x_ticks_all.len(), 2);
        assert_eq!(solved.twin_y_ticks_all.len(), 2);
        assert_eq!(solved.extra_twin_ticks_all.len(), 2);
        assert_eq!(solved.est_axes_dims, vec![(180.0, 120.0), (180.0, 120.0)]);

        assert!(!solved.x_ticks_all[0].major.is_empty());
        assert!(
            solved.x_ticks_all[0]
                .major
                .iter()
                .all(|t| t.value >= 2.0 - 1e-9 && t.value <= 8.0 + 1e-9),
            "host x ticks should respect spine x_bounds"
        );
        assert!(!solved.y_ticks_all[0].major.is_empty());
        assert!(solved.z_ticks_all[0].is_none());
        assert!(
            solved.twin_x_ticks_all[0]
                .as_ref()
                .is_some_and(|t| !t.major.is_empty())
        );
        assert!(
            solved.twin_y_ticks_all[0]
                .as_ref()
                .is_some_and(|t| !t.major.is_empty())
        );
        assert_eq!(solved.extra_twin_ticks_all[0].len(), 1);
        assert_eq!(solved.extra_twin_ticks_all[0][0].0, TwinKind::TwinX);
        assert!(!solved.extra_twin_ticks_all[0][0].1.major.is_empty());

        assert!(solved.x_ticks_all[1].major.is_empty());
        assert!(solved.y_ticks_all[1].major.is_empty());
        assert!(solved.twin_x_ticks_all[1].is_none());
        assert!(solved.twin_y_ticks_all[1].is_none());
        assert!(solved.extra_twin_ticks_all[1].is_empty());
    }

    #[test]
    fn compute_all_ticks_3d_z_ticks_and_shared_panel_tick_ownership() {
        let mut spec = FigureSpec::subplots(1, 2);
        spec.axes[0].config.xlim = Some((0.0, 10.0));
        spec.axes[0].config.ylim = Some((0.0, 20.0));
        let mut right_panel = AxesSpec::new(10, spec.axes[0].cell);
        right_panel.config.xlim = Some((0.0, 1.0));
        right_panel.config.ylim = Some((0.0, 20.0));
        spec.axes[0].panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 28.0,
            pad_pt: 4.0,
            axes: Box::new(right_panel),
            share: true,
        });

        spec.axes[1].projection = AxesProjection::ThreeD(Camera3D::default());
        spec.axes[1].config.xlim = Some((0.0, 1.0));
        spec.axes[1].config.ylim = Some((0.0, 2.0));
        spec.axes[1].config.zlim = Some((0.0, 3.0));

        let layout = super::super::solve(&spec).expect("layout solve should succeed");
        assert_eq!(layout.axes.len(), 2);
        assert!(!layout.axes[0].y_ticks.major.is_empty());
        assert_eq!(
            layout.axes[0].panels[0].axes.y_ticks.major.len(),
            layout.axes[0].y_ticks.major.len()
        );
        assert_eq!(
            layout.axes[0].panels[0].axes.y_ticks.major[0].label,
            layout.axes[0].y_ticks.major[0].label
        );
        assert!(
            layout.axes[1]
                .z_ticks
                .as_ref()
                .is_some_and(|zt| !zt.major.is_empty()),
            "3D axes must retain moved z_ticks"
        );
    }
}
