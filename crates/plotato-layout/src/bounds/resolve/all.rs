use super::super::collect::collect_axes_raw;
use super::super::{RawAxesData, ResolvedAxesBounds, hides_cartesian_ticks};
use super::single::{
    apply_margin, build_share_groups, cells_overlap_cols, cells_overlap_rows, effective_margin,
    resolve_polar_x_bounds, resolve_polar_y_bounds, resolve_single_axes_bounds, sanitize_lim,
};
use plotato_core::{AxesProjection, FigureSpec, ShareMode, Side, TwinKind};
use plotato_style::Theme;

/// Compute exact bounds, shared axis synchronization, and tick-label visibility for all axes.
pub fn resolve_all_bounds(spec: &FigureSpec) -> Vec<ResolvedAxesBounds> {
    if spec.axes.is_empty() {
        return Vec::new();
    }
    let eff_theme = spec.effective_theme();
    resolve_all_bounds_with_theme(spec, &eff_theme)
}

/// Compute exact bounds reusing a pre-resolved [`Theme`] to avoid duplicate theme construction.
pub(crate) fn resolve_all_bounds_with_theme(
    spec: &FigureSpec,
    eff_theme: &Theme,
) -> Vec<ResolvedAxesBounds> {
    let n = spec.axes.len();
    if n == 0 {
        return Vec::new();
    }
    let share_x_lvl = spec.grid.share_x_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_x == ShareMode::None {
            0
        } else {
            3
        },
    );
    let share_y_lvl = spec.grid.share_y_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_y == ShareMode::None {
            0
        } else {
            3
        },
    );
    let eff_share_x_mode = if share_x_lvl < 2 {
        ShareMode::None
    } else if share_x_lvl >= 4 {
        ShareMode::All
    } else if spec.grid.share_x == ShareMode::None {
        ShareMode::Auto
    } else {
        spec.grid.share_x
    };
    let eff_share_y_mode = if share_y_lvl < 2 {
        ShareMode::None
    } else if share_y_lvl >= 4 {
        ShareMode::All
    } else if spec.grid.share_y == ShareMode::None {
        ShareMode::Auto
    } else {
        spec.grid.share_y
    };

    let raw_data: Vec<RawAxesData> = spec
        .axes
        .iter()
        .map(|ax| {
            // Fast path: when all active limits are explicitly locked (e.g. during interactive
            // pan/zoom), no share group or auto-bounds pass will read `raw_data` for this axes.
            let skip_scan = match &ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    ax.config.xlim.is_some() && ax.config.ylim.is_some()
                }
                AxesProjection::ThreeD(_) => {
                    ax.config.xlim.is_some() && ax.config.ylim.is_some() && ax.config.zlim.is_some()
                }
                AxesProjection::Geo { .. } | AxesProjection::Globe3D { .. } => true,
                AxesProjection::Taylor { std_max, .. } => {
                    std_max.is_some() || (ax.config.xlim.is_some() && ax.config.ylim.is_some())
                }
                AxesProjection::Polar => ax.config.ylim.is_some(),
            };
            if skip_scan {
                RawAxesData {
                    x_raw: None,
                    y_raw: None,
                    z_raw: None,
                    has_3d: matches!(ax.projection, AxesProjection::ThreeD(_)),
                    has_tight_series: false,
                    anchor_x_min_zero: false,
                    anchor_x_max_zero: false,
                    anchor_y_min_zero: false,
                    anchor_y_max_zero: false,
                }
            } else {
                collect_axes_raw(ax)
            }
        })
        .collect();

    let mut x_bounds = vec![(0.0, 1.0); n];
    let mut y_bounds = vec![(0.0, 1.0); n];
    let mut z_bounds = vec![None; n];
    let mut show_x_ticklabels = vec![true; n];
    let mut show_y_ticklabels = vec![true; n];

    // Resolve Z bounds independently (never shared in 2D grid sharing)
    for i in 0..n {
        let ax = &spec.axes[i];
        let raw = &raw_data[i];
        if matches!(ax.projection, AxesProjection::Globe3D { .. }) {
            z_bounds[i] = Some(ax.config.zlim.map(sanitize_lim).unwrap_or((-1.0, 1.0)));
        } else if let Some(zlim) = ax.config.zlim {
            z_bounds[i] = Some(sanitize_lim(zlim));
        } else if raw.has_3d {
            let margin = ax.config.margin_y.unwrap_or(eff_theme.axes_ymargin);
            z_bounds[i] = Some(apply_margin(
                raw.z_raw,
                &ax.config.zscale,
                margin,
                false,
                false,
            ));
        }
    }

    // Resolve X bounds & tick label visibility per shared X group
    let x_groups = build_share_groups(&spec.axes, eff_share_x_mode, true);
    for group in &x_groups {
        let first_ax = &spec.axes[group[0]];
        let scale = &first_ax.config.xscale;

        // Check if any axes in group specifies explicit xlim
        let mut explicit_union: Option<(f64, f64)> = None;
        for &idx in group {
            if let Some(lim) = spec.axes[idx].config.xlim {
                let s = sanitize_lim(lim);
                explicit_union = Some(match explicit_union {
                    None => s,
                    Some((lo, hi)) => (lo.min(s.0), hi.max(s.1)),
                });
            }
        }

        let resolved = if let Some(lim) = explicit_union {
            lim
        } else {
            let mut raw_union: Option<(f64, f64)> = None;
            let mut all_tight = true;
            let mut any_data = false;
            let mut anchor_min = false;
            let mut anchor_max = false;
            let mut explicit_margin: Option<f64> = None;

            for &idx in group {
                let raw = &raw_data[idx];
                let ax = &spec.axes[idx];
                if let Some(m) = ax.config.margin_x {
                    explicit_margin = Some(explicit_margin.map_or(m, |prev| prev.max(m)));
                }
                if raw.x_raw.is_some() {
                    any_data = true;
                    if !raw.has_tight_series {
                        all_tight = false;
                    }
                    if let Some((lo, hi)) = raw.x_raw {
                        raw_union = Some(match raw_union {
                            None => (lo, hi),
                            Some((ulo, uhi)) => (ulo.min(lo), uhi.max(hi)),
                        });
                    }
                    anchor_min |= raw.anchor_x_min_zero;
                    anchor_max |= raw.anchor_x_max_zero;
                } else if !raw.has_tight_series {
                    all_tight = false;
                }
            }

            let margin = effective_margin(
                &first_ax.config,
                explicit_margin,
                eff_theme.axes_xmargin,
                any_data && all_tight,
            );
            let can_anchor_min = anchor_min
                && raw_union.is_some_and(|(lo, _)| lo >= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].x_raw.is_none_or(|(lo, _)| lo >= 0.0));
            let can_anchor_max = anchor_max
                && raw_union.is_some_and(|(_, hi)| hi <= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].x_raw.is_none_or(|(_, hi)| hi <= 0.0));

            apply_margin(raw_union, scale, margin, can_anchor_min, can_anchor_max)
        };

        for &idx in group {
            x_bounds[idx] = resolved;
        }

        // Hide interior X tick labels when shared at level >= 3 (group.len() > 1)
        if share_x_lvl >= 3 && group.len() > 1 {
            for &idx in group {
                let ax = &spec.axes[idx];
                let eff_x_loc = match &ax.projection {
                    plotato_core::AxesProjection::Wcs(wcs) => {
                        match wcs.ticklabel_position_lon.as_deref() {
                            Some(pos) => {
                                let s = pos.trim().to_ascii_lowercase();
                                if s.contains('t') && !s.contains('b') {
                                    Some(Side::Top)
                                } else {
                                    Some(Side::Bottom)
                                }
                            }
                            None => ax.config.x_tick_loc,
                        }
                    }
                    _ => ax.config.x_tick_loc,
                };
                if eff_x_loc == Some(Side::Top) {
                    let has_above_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.row + other.cell.rowspan <= ax.cell.row
                            && cells_overlap_cols(ax, other)
                    });
                    show_x_ticklabels[idx] = !has_above_in_group;
                } else {
                    let has_below_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.row >= ax.cell.row + ax.cell.rowspan
                            && cells_overlap_cols(ax, other)
                    });
                    show_x_ticklabels[idx] = !has_below_in_group;
                }
            }
        }
    }

    // Resolve Y bounds & tick label visibility per shared Y group
    let y_groups = build_share_groups(&spec.axes, eff_share_y_mode, false);
    for group in &y_groups {
        let first_ax = &spec.axes[group[0]];
        let scale = &first_ax.config.yscale;

        let mut explicit_union: Option<(f64, f64)> = None;
        for &idx in group {
            if let Some(lim) = spec.axes[idx].config.ylim {
                let s = sanitize_lim(lim);
                explicit_union = Some(match explicit_union {
                    None => s,
                    Some((lo, hi)) => (lo.min(s.0), hi.max(s.1)),
                });
            }
        }

        let resolved = if let Some(lim) = explicit_union {
            lim
        } else {
            let mut raw_union: Option<(f64, f64)> = None;
            let mut all_tight = true;
            let mut any_data = false;
            let mut anchor_min = false;
            let mut anchor_max = false;
            let mut explicit_margin: Option<f64> = None;

            for &idx in group {
                let raw = &raw_data[idx];
                let ax = &spec.axes[idx];
                if let Some(m) = ax.config.margin_y {
                    explicit_margin = Some(explicit_margin.map_or(m, |prev| prev.max(m)));
                }
                if raw.y_raw.is_some() {
                    any_data = true;
                    if !raw.has_tight_series {
                        all_tight = false;
                    }
                    if let Some((lo, hi)) = raw.y_raw {
                        raw_union = Some(match raw_union {
                            None => (lo, hi),
                            Some((ulo, uhi)) => (ulo.min(lo), uhi.max(hi)),
                        });
                    }
                    anchor_min |= raw.anchor_y_min_zero;
                    anchor_max |= raw.anchor_y_max_zero;
                } else if !raw.has_tight_series {
                    all_tight = false;
                }
            }

            let margin = effective_margin(
                &first_ax.config,
                explicit_margin,
                eff_theme.axes_ymargin,
                any_data && all_tight,
            );
            let can_anchor_min = anchor_min
                && raw_union.is_some_and(|(lo, _)| lo >= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].y_raw.is_none_or(|(lo, _)| lo >= 0.0));
            let can_anchor_max = anchor_max
                && raw_union.is_some_and(|(_, hi)| hi <= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].y_raw.is_none_or(|(_, hi)| hi <= 0.0));

            apply_margin(raw_union, scale, margin, can_anchor_min, can_anchor_max)
        };

        for &idx in group {
            y_bounds[idx] = resolved;
        }

        // Hide interior Y tick labels when shared at level >= 3 (group.len() > 1)
        if share_y_lvl >= 3 && group.len() > 1 {
            for &idx in group {
                let ax = &spec.axes[idx];
                let eff_y_loc = match &ax.projection {
                    plotato_core::AxesProjection::Wcs(wcs) => {
                        match wcs.ticklabel_position_lat.as_deref() {
                            Some(pos) => {
                                let s = pos.trim().to_ascii_lowercase();
                                if s.contains('r') && !s.contains('l') {
                                    Some(Side::Right)
                                } else {
                                    Some(Side::Left)
                                }
                            }
                            None => ax.config.y_tick_loc,
                        }
                    }
                    _ => ax.config.y_tick_loc,
                };
                if eff_y_loc == Some(Side::Right) {
                    let has_right_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.col >= ax.cell.col + ax.cell.colspan
                            && cells_overlap_rows(ax, other)
                    });
                    show_y_ticklabels[idx] = !has_right_in_group;
                } else {
                    let has_left_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.col + other.cell.colspan <= ax.cell.col
                            && cells_overlap_rows(ax, other)
                    });
                    show_y_ticklabels[idx] = !has_left_in_group;
                }
            }
        }
    }

    // Override projection-specific bounds & tick label visibility for Polar, Geo, Globe3D, and Pie
    for i in 0..n {
        let ax = &spec.axes[i];
        match &ax.projection {
            AxesProjection::Polar => {
                x_bounds[i] = resolve_polar_x_bounds(ax);
                y_bounds[i] = resolve_polar_y_bounds(ax, &raw_data[i], eff_theme);
            }
            AxesProjection::Geo {
                projection,
                center_lon,
                lonlim,
                latlim,
                boundinglat,
                ..
            } => {
                let (xmin, xmax, ymin, ymax) = plotato_geo::projection_extent_bounds(
                    *projection,
                    *center_lon,
                    *lonlim,
                    *latlim,
                    *boundinglat,
                );
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((xmin, xmax));
                y_bounds[i] = ax.config.ylim.map(sanitize_lim).unwrap_or((ymin, ymax));
            }
            AxesProjection::Globe3D { .. } => {
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
                y_bounds[i] = ax.config.ylim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            }
            AxesProjection::Taylor {
                quadrant, std_max, ..
            } => {
                let raw = &raw_data[i];
                let smax = std_max
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| {
                        let data_max = raw
                            .x_raw
                            .map(|(a, b)| a.abs().max(b.abs()))
                            .unwrap_or(0.0)
                            .max(raw.y_raw.map(|(a, b)| a.abs().max(b.abs())).unwrap_or(0.0));
                        if data_max > 0.0 { data_max * 1.15 } else { 1.5 }
                    });
                x_bounds[i] = ax
                    .config
                    .xlim
                    .map(sanitize_lim)
                    .unwrap_or(if *quadrant == 1 {
                        (0.0, smax)
                    } else {
                        (-smax, smax)
                    });
                y_bounds[i] = ax
                    .config
                    .ylim
                    .map(sanitize_lim)
                    .unwrap_or(if *quadrant >= 3 {
                        (-smax, smax)
                    } else {
                        (0.0, smax)
                    });
            }
            AxesProjection::Cartesian2D | AxesProjection::ThreeD(_) | AxesProjection::Wcs(_) => {}
        }
        if hides_cartesian_ticks(ax) {
            show_x_ticklabels[i] = false;
            show_y_ticklabels[i] = false;
        }
    }

    (0..n)
        .map(|i| {
            let ax = &spec.axes[i];
            let twin_x_bounds = ax
                .twin_x
                .as_deref()
                .map(|tx| resolve_single_axes_bounds(tx, eff_theme).y_bounds);
            let twin_y_bounds = ax
                .twin_y
                .as_deref()
                .map(|ty| resolve_single_axes_bounds(ty, eff_theme).x_bounds);
            let extra_twin_bounds = ax
                .extra_twins
                .iter()
                .map(|twin| {
                    let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
                    let tb = resolve_single_axes_bounds(twin, eff_theme);
                    let b = match kind {
                        TwinKind::TwinX => tb.y_bounds,
                        TwinKind::TwinY => tb.x_bounds,
                    };
                    (kind, b)
                })
                .collect();
            let panel_bounds = ax
                .panels
                .iter()
                .map(|p| {
                    let mut pb = resolve_single_axes_bounds(&p.axes, eff_theme);
                    if p.share
                        && share_x_lvl > 0
                        && matches!(p.side, Side::Top | Side::Bottom)
                        && p.axes.config.xlim.is_none()
                    {
                        pb.x_bounds = x_bounds[i];
                    }
                    if p.share
                        && share_y_lvl > 0
                        && matches!(p.side, Side::Left | Side::Right)
                        && p.axes.config.ylim.is_none()
                    {
                        pb.y_bounds = y_bounds[i];
                    }
                    pb
                })
                .collect();
            let inset_bounds = ax
                .insets
                .iter()
                .map(|ins| resolve_single_axes_bounds(&ins.axes, eff_theme))
                .collect();
            ResolvedAxesBounds {
                axes_id: ax.id,
                x_bounds: x_bounds[i],
                y_bounds: y_bounds[i],
                z_bounds: z_bounds[i],
                show_x_ticklabels: show_x_ticklabels[i],
                show_y_ticklabels: show_y_ticklabels[i],
                twin_x_bounds,
                twin_y_bounds,
                extra_twin_bounds,
                panel_bounds,
                inset_bounds,
            }
        })
        .collect()
}
