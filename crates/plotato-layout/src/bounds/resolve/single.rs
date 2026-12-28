use super::super::collect::collect_axes_raw;
use super::super::{RawAxesData, ResolvedAxesBounds, hides_cartesian_ticks, is_pie_only};
use plotato_core::{
    AxesConfig, AxesProjection, AxesSpec, ScaleKind, ShareMode, TwinKind, scale_forward,
    scale_inverse,
};
use plotato_style::Theme;
use std::f64::consts::TAU;

fn default_empty_bounds(scale: &ScaleKind) -> (f64, f64) {
    match scale {
        ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. } => {
            (0.1, 1.0)
        }
        ScaleKind::Logit => (0.01, 0.99),
        ScaleKind::SineLat => (-90.0, 90.0),
        ScaleKind::MercatorLat { thresh } => {
            let b = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (-b, b)
        }
        ScaleKind::Categorical(cats) if !cats.is_empty() => (-0.5, cats.len() as f64 - 0.5),
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: false, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime => (0.0, 1.0),
    }
}

fn clamp_scale_bounds(lo: f64, hi: f64, scale: &ScaleKind) -> (f64, f64) {
    match scale {
        ScaleKind::MercatorLat { thresh } => {
            let b = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (lo.clamp(-b, b), hi.clamp(-b, b))
        }
        ScaleKind::SineLat => (lo.clamp(-90.0, 90.0), hi.clamp(-90.0, 90.0)),
        ScaleKind::Linear
        | ScaleKind::Log { .. }
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Logit
        | ScaleKind::Power { .. }
        | ScaleKind::Inverse
        | ScaleKind::Exp { .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => (lo, hi),
    }
}

pub(super) fn apply_margin(
    raw: Option<(f64, f64)>,
    scale: &ScaleKind,
    margin: f64,
    anchor_min_zero: bool,
    anchor_max_zero: bool,
) -> (f64, f64) {
    let Some((d_min, d_max)) = raw else {
        return default_empty_bounds(scale);
    };
    let (lo, hi) = (d_min.min(d_max), d_min.max(d_max));
    let f_min = scale_forward(lo, scale);
    let f_max = scale_forward(hi, scale);
    if !f_min.is_finite() || !f_max.is_finite() {
        return default_empty_bounds(scale);
    }

    let span = f_max - f_min;
    if span.abs() < 1e-12 {
        // Constant or single-point data
        if anchor_min_zero && lo.abs() < 1e-12 {
            return (0.0, 1.0);
        }
        if anchor_max_zero && hi.abs() < 1e-12 {
            return (-1.0, 0.0);
        }
        let delta = if f_min.abs() > 1e-12 {
            (0.05 * f_min.abs()).max(1e-6)
        } else {
            0.05
        };
        let adj_hi = if matches!(scale, ScaleKind::Inverse) && f_max + delta >= 0.0 {
            0.5 * f_max
        } else {
            f_max + delta
        };
        let r_lo = scale_inverse(f_min - delta, scale);
        let r_hi = scale_inverse(adj_hi, scale);
        if r_lo.is_finite() && r_hi.is_finite() {
            return clamp_scale_bounds(r_lo, r_hi, scale);
        }
        return (lo, hi);
    }

    let m = margin.max(0.0);
    let m_lo = if anchor_min_zero && lo.abs() < 1e-12 {
        0.0
    } else {
        m
    };
    let m_hi = if anchor_max_zero && hi.abs() < 1e-12 {
        0.0
    } else {
        m
    };

    let new_f_min = f_min - m_lo * span;
    let mut new_f_max = f_max + m_hi * span;
    if matches!(scale, ScaleKind::Inverse) && new_f_max >= 0.0 {
        new_f_max = 0.5 * f_max;
    }
    let r_lo = scale_inverse(new_f_min, scale);
    let r_hi = scale_inverse(new_f_max, scale);
    if r_lo.is_finite() && r_hi.is_finite() {
        clamp_scale_bounds(r_lo, r_hi, scale)
    } else {
        (lo, hi)
    }
}

pub(super) fn sanitize_lim((a, b): (f64, f64)) -> (f64, f64) {
    if a.is_finite() && b.is_finite() {
        (a.min(b), a.max(b))
    } else {
        (0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ShareGroupKey {
    bucket: usize,
    scale: ScaleKind,
}

pub(super) fn build_share_groups(
    axes: &[AxesSpec],
    mode: ShareMode,
    is_x: bool,
) -> Vec<Vec<usize>> {
    if mode == ShareMode::None {
        let has_explicit_groups = axes.iter().any(|ax| {
            if is_x {
                ax.share_group_x.is_some()
            } else {
                ax.share_group_y.is_some()
            }
        });
        if !has_explicit_groups {
            return axes.iter().enumerate().map(|(idx, _)| vec![idx]).collect();
        }
        let mut groups: Vec<(ShareGroupKey, Vec<usize>)> = Vec::new();
        for (idx, ax) in axes.iter().enumerate() {
            let gid = if is_x {
                ax.share_group_x
            } else {
                ax.share_group_y
            };
            let eligible = matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) && !is_pie_only(ax);
            if let (Some(g), true) = (gid, eligible) {
                let scale = if is_x {
                    ax.config.xscale.clone()
                } else {
                    ax.config.yscale.clone()
                };
                let key = ShareGroupKey {
                    bucket: g as usize,
                    scale,
                };
                if let Some((_, members)) = groups.iter_mut().find(|(k, _)| k == &key) {
                    members.push(idx);
                } else {
                    groups.push((key, vec![idx]));
                }
            } else {
                groups.push((
                    ShareGroupKey {
                        bucket: usize::MAX - idx,
                        scale: ScaleKind::Linear,
                    },
                    vec![idx],
                ));
            }
        }
        return groups.into_iter().map(|(_, m)| m).collect();
    }

    let mut groups: Vec<(ShareGroupKey, Vec<usize>)> = Vec::new();
    for (idx, ax) in axes.iter().enumerate() {
        if !matches!(
            ax.projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) || is_pie_only(ax)
        {
            groups.push((
                ShareGroupKey {
                    bucket: usize::MAX - idx,
                    scale: ScaleKind::Linear,
                },
                vec![idx],
            ));
            continue;
        }
        let scale = if is_x {
            ax.config.xscale.clone()
        } else {
            ax.config.yscale.clone()
        };
        let bucket = match mode {
            ShareMode::None => unreachable!(),
            ShareMode::All => 0,
            ShareMode::Auto => {
                if is_x {
                    // Encode (col, col + colspan) uniquely
                    ax.cell.col * 100_000 + ax.cell.colspan
                } else {
                    ax.cell.row * 100_000 + ax.cell.rowspan
                }
            }
            ShareMode::Col => ax.cell.col * 100_000 + ax.cell.colspan,
            ShareMode::Row => ax.cell.row * 100_000 + ax.cell.rowspan,
        };
        let key = ShareGroupKey { bucket, scale };
        if let Some((_, members)) = groups.iter_mut().find(|(k, _)| k == &key) {
            members.push(idx);
        } else {
            groups.push((key, vec![idx]));
        }
    }
    groups.into_iter().map(|(_, m)| m).collect()
}

pub(crate) fn cells_overlap_cols(a: &AxesSpec, b: &AxesSpec) -> bool {
    a.cell.col < b.cell.col + b.cell.colspan && b.cell.col < a.cell.col + a.cell.colspan
}

pub(crate) fn cells_overlap_rows(a: &AxesSpec, b: &AxesSpec) -> bool {
    a.cell.row < b.cell.row + b.cell.rowspan && b.cell.row < a.cell.row + a.cell.rowspan
}

pub(super) fn effective_margin(
    cfg: &AxesConfig,
    explicit: Option<f64>,
    default_margin: f64,
    tight: bool,
) -> f64 {
    let _ = cfg;
    match explicit {
        Some(m) => m,
        None if tight => 0.0,
        None => default_margin,
    }
}

pub(super) fn resolve_polar_x_bounds(ax: &AxesSpec) -> (f64, f64) {
    if let Some(xlim) = ax.config.xlim {
        return sanitize_lim(xlim);
    }
    if let Some((t0_deg, t1_deg)) = ax.config.polar.thetalim
        && t0_deg.is_finite()
        && t1_deg.is_finite()
        && (t1_deg - t0_deg).abs() > 1e-9
    {
        return sanitize_lim((t0_deg.to_radians(), t1_deg.to_radians()));
    }
    (0.0, TAU)
}

pub(super) fn resolve_polar_y_bounds(
    ax: &AxesSpec,
    raw: &RawAxesData,
    theme: &Theme,
) -> (f64, f64) {
    if let Some(ylim) = ax.config.ylim {
        return sanitize_lim(ylim);
    }
    let r_min = ax.config.polar.r0.filter(|v| v.is_finite()).unwrap_or(0.0);
    let r_max = raw.y_raw.map(|(_, hi)| hi.max(r_min)).unwrap_or(r_min);
    if !r_max.is_finite() || (r_max - r_min).abs() <= 1e-12 {
        (r_min, r_min + 1.0)
    } else {
        let margin = ax.config.margin_y.unwrap_or(theme.axes_ymargin).max(0.0);
        let span = r_max - r_min;
        (r_min, r_max + span * margin)
    }
}

/// Resolve bounds for a single standalone axes (used for twin axes and attached panels).
pub fn resolve_single_axes_bounds(ax: &AxesSpec, theme: &Theme) -> ResolvedAxesBounds {
    let raw = collect_axes_raw(ax);
    let hide_ticks = hides_cartesian_ticks(ax);

    let (x_bounds, y_bounds, z_bounds) = match &ax.projection {
        AxesProjection::Polar => {
            let xb = resolve_polar_x_bounds(ax);
            let yb = resolve_polar_y_bounds(ax, &raw, theme);
            (xb, yb, None)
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
            let xb = ax.config.xlim.map(sanitize_lim).unwrap_or((xmin, xmax));
            let yb = ax.config.ylim.map(sanitize_lim).unwrap_or((ymin, ymax));
            (xb, yb, None)
        }
        AxesProjection::Globe3D { .. } => {
            let xb = ax.config.xlim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            let yb = ax.config.ylim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            let zb = Some(ax.config.zlim.map(sanitize_lim).unwrap_or((-1.0, 1.0)));
            (xb, yb, zb)
        }
        AxesProjection::Taylor {
            quadrant, std_max, ..
        } => {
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
            let xb = ax
                .config
                .xlim
                .map(sanitize_lim)
                .unwrap_or(if *quadrant == 1 {
                    (0.0, smax)
                } else {
                    (-smax, smax)
                });
            let yb = ax
                .config
                .ylim
                .map(sanitize_lim)
                .unwrap_or(if *quadrant >= 3 {
                    (-smax, smax)
                } else {
                    (0.0, smax)
                });
            (xb, yb, None)
        }
        AxesProjection::Cartesian2D | AxesProjection::ThreeD(_) | AxesProjection::Wcs(_) => {
            let xb = if let Some(lim) = ax.config.xlim {
                sanitize_lim(lim)
            } else {
                let m = effective_margin(
                    &ax.config,
                    ax.config.margin_x,
                    theme.axes_xmargin,
                    raw.x_raw.is_some() && raw.has_tight_series,
                );
                apply_margin(
                    raw.x_raw,
                    &ax.config.xscale,
                    m,
                    raw.anchor_x_min_zero,
                    raw.anchor_x_max_zero,
                )
            };
            let yb = if let Some(lim) = ax.config.ylim {
                sanitize_lim(lim)
            } else {
                let m = effective_margin(
                    &ax.config,
                    ax.config.margin_y,
                    theme.axes_ymargin,
                    raw.y_raw.is_some() && raw.has_tight_series,
                );
                apply_margin(
                    raw.y_raw,
                    &ax.config.yscale,
                    m,
                    raw.anchor_y_min_zero,
                    raw.anchor_y_max_zero,
                )
            };
            let zb = if let Some(zlim) = ax.config.zlim {
                Some(sanitize_lim(zlim))
            } else if raw.has_3d {
                let m = ax.config.margin_y.unwrap_or(theme.axes_ymargin);
                Some(apply_margin(raw.z_raw, &ax.config.zscale, m, false, false))
            } else {
                None
            };
            (xb, yb, zb)
        }
    };

    let twin_x_bounds = ax
        .twin_x
        .as_deref()
        .map(|tx| resolve_single_axes_bounds(tx, theme).y_bounds);
    let twin_y_bounds = ax
        .twin_y
        .as_deref()
        .map(|ty| resolve_single_axes_bounds(ty, theme).x_bounds);
    let extra_twin_bounds = ax
        .extra_twins
        .iter()
        .map(|twin| {
            let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
            let tb = resolve_single_axes_bounds(twin, theme);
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
        .map(|p| resolve_single_axes_bounds(&p.axes, theme))
        .collect();
    let inset_bounds = ax
        .insets
        .iter()
        .map(|ins| resolve_single_axes_bounds(&ins.axes, theme))
        .collect();

    ResolvedAxesBounds {
        axes_id: ax.id,
        x_bounds,
        y_bounds,
        z_bounds,
        show_x_ticklabels: !hide_ticks,
        show_y_ticklabels: !hide_ticks,
        twin_x_bounds,
        twin_y_bounds,
        extra_twin_bounds,
        panel_bounds,
        inset_bounds,
    }
}
