use super::MarkHit;
use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, ScaleKind, scale_forward, scale_inverse, scale_normalize,
};
use plotato_export_svg::taylor_diagram_rect;
use plotato_geo::project_lonlat_shifted;
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use std::f64::consts::TAU;

pub(super) struct ResolvedAxis<'a> {
    pub(super) ax: &'a AxesSpec,
    pub(super) plot_box: Rect,
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
    pub(super) xscale: &'a ScaleKind,
    pub(super) yscale: &'a ScaleKind,
    pub(super) invert_x: bool,
    pub(super) invert_y: bool,
}

pub(super) fn find_resolved_axis<'a>(
    spec: &'a FigureSpec,
    layout: &'a LayoutResult,
    axes_id: usize,
) -> Option<ResolvedAxis<'a>> {
    fn rec<'a>(
        spec: &'a FigureSpec,
        al: &'a AxesLayout,
        axes_id: usize,
    ) -> Option<ResolvedAxis<'a>> {
        if al.axes_id == axes_id {
            let ax = spec.axes_ref(axes_id)?;
            return Some(ResolvedAxis {
                ax,
                plot_box: al.plot_box,
                x_bounds: al.x_bounds,
                y_bounds: al.y_bounds,
                xscale: &ax.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
            });
        }
        if let Some(host_ax) = spec.axes_ref(al.axes_id) {
            if let (Some(tx), Some(tx_l)) = (host_ax.twin_x.as_deref(), al.twin_x.as_deref())
                && tx.id == axes_id
            {
                return Some(ResolvedAxis {
                    ax: tx,
                    plot_box: al.plot_box,
                    x_bounds: al.x_bounds,
                    y_bounds: tx_l.bounds,
                    xscale: &host_ax.config.xscale,
                    yscale: &tx.config.yscale,
                    invert_x: host_ax.config.invert_x,
                    invert_y: tx.config.invert_y,
                });
            }
            if let (Some(ty), Some(ty_l)) = (host_ax.twin_y.as_deref(), al.twin_y.as_deref())
                && ty.id == axes_id
            {
                return Some(ResolvedAxis {
                    ax: ty,
                    plot_box: al.plot_box,
                    x_bounds: ty_l.bounds,
                    y_bounds: al.y_bounds,
                    xscale: &ty.config.xscale,
                    yscale: &host_ax.config.yscale,
                    invert_x: ty.config.invert_x,
                    invert_y: host_ax.config.invert_y,
                });
            }
        }
        for p in &al.panels {
            if let Some(found) = rec(spec, &p.axes, axes_id) {
                return Some(found);
            }
        }
        for ins in &al.insets {
            if let Some(found) = rec(spec, &ins.axes, axes_id) {
                return Some(found);
            }
        }
        None
    }
    for al in &layout.axes {
        if let Some(found) = rec(spec, al, axes_id) {
            return Some(found);
        }
    }
    None
}

pub(super) fn taylor_bounds(
    ax: &AxesSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> ((f64, f64), (f64, f64)) {
    let (q, std_max) = match &ax.projection {
        AxesProjection::Taylor {
            quadrant, std_max, ..
        } => ((*quadrant).clamp(1, 4), *std_max),
        _ => (1, None),
    };
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| y_bounds.1.abs().max(x_bounds.1.abs()).max(1e-9));
    let xb = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let yb = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    (xb, yb)
}

pub(super) fn polar_geom(
    ax: &AxesSpec,
    pb: Rect,
    y_bounds: (f64, f64),
) -> (f64, f64, f64, f64, f64, bool, f64, f64) {
    let min_dim = pb.width.min(pb.height);
    let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
    let radius = (0.5 * min_dim - label_margin).max(8.0);
    let (r_min, r_max) = y_bounds;
    let polar = &ax.config.polar;
    let r_origin = polar
        .r0
        .filter(|v| v.is_finite())
        .map(|r0| r0.min(r_min))
        .unwrap_or(r_min);
    let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
    let theta0_rad = if polar.theta0_deg.is_finite() {
        polar.theta0_deg.to_radians()
    } else {
        0.0
    };
    let theta_dir = if polar.theta_dir.is_finite() && polar.theta_dir < 0.0 {
        -1.0
    } else {
        1.0
    };
    (
        pb.center_x(),
        pb.center_y(),
        radius,
        r_origin,
        r_max,
        r_scale_log,
        theta0_rad,
        theta_dir,
    )
}

pub(super) fn polar_log_lo(r_origin: f64, r_min: f64, r_max: f64) -> f64 {
    if r_origin > 0.0 {
        r_origin
    } else if r_min > 0.0 {
        r_min
    } else {
        (r_max * 1e-3).clamp(1e-12, 1.0)
    }
}

pub(super) fn data_to_screen_resolved(
    axis: &ResolvedAxis<'_>,
    x: f64,
    y: f64,
) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let pb = axis.plot_box;
    if !pb.width.is_finite() || !pb.height.is_finite() || pb.width <= 0.0 || pb.height <= 0.0 {
        return None;
    }
    match &axis.ax.projection {
        AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => None,
        AxesProjection::Polar => {
            let (cx, cy, radius, r_origin, r_max, r_scale_log, theta0_rad, theta_dir) =
                polar_geom(axis.ax, pb, axis.y_bounds);
            let pr = if r_scale_log {
                if y <= 0.0 || !r_max.is_finite() || r_max <= 0.0 {
                    return None;
                }
                let lo = polar_log_lo(r_origin, axis.y_bounds.0, r_max);
                let log_span = r_max.log10() - lo.log10();
                if !log_span.is_finite() || log_span.abs() < 1e-30 {
                    return None;
                }
                ((y.log10() - lo.log10()) / log_span).max(0.0) * radius
            } else {
                let span = r_max - r_origin;
                if !span.is_finite() || span.abs() < 1e-30 {
                    return None;
                }
                ((y - r_origin) / span).max(0.0) * radius
            };
            let ang = theta0_rad + theta_dir * x;
            let px = cx + pr * ang.cos();
            let py = cy - pr * ang.sin();
            (px.is_finite() && py.is_finite()).then_some((px, py))
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let rect = taylor_diagram_rect(pb, *quadrant);
            let (xb, yb) = taylor_bounds(axis.ax, axis.x_bounds, axis.y_bounds);
            let tx = scale_normalize(x, xb.0, xb.1, &ScaleKind::Linear);
            let ty = scale_normalize(y, yb.0, yb.1, &ScaleKind::Linear);
            let px = rect.x + tx * rect.width;
            let py = rect.y + (1.0 - ty) * rect.height;
            (px.is_finite() && py.is_finite()).then_some((px, py))
        }
        AxesProjection::Geo { .. } => {
            let mut tx = scale_normalize(x, axis.x_bounds.0, axis.x_bounds.1, &ScaleKind::Linear);
            if axis.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = scale_normalize(y, axis.y_bounds.0, axis.y_bounds.1, &ScaleKind::Linear);
            if axis.invert_y {
                ty = 1.0 - ty;
            }
            let px = pb.x + tx * pb.width;
            let py = pb.y + (1.0 - ty) * pb.height;
            (px.is_finite() && py.is_finite()).then_some((px, py))
        }
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            let mut tx = scale_normalize(x, axis.x_bounds.0, axis.x_bounds.1, axis.xscale);
            if axis.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = scale_normalize(y, axis.y_bounds.0, axis.y_bounds.1, axis.yscale);
            if axis.invert_y {
                ty = 1.0 - ty;
            }
            let px = pb.x + tx * pb.width;
            let py = pb.y + (1.0 - ty) * pb.height;
            (px.is_finite() && py.is_finite()).then_some((px, py))
        }
    }
}

pub(super) fn screen_to_data_resolved(
    axis: &ResolvedAxis<'_>,
    px: f64,
    py: f64,
) -> Option<(f64, f64)> {
    if !px.is_finite() || !py.is_finite() {
        return None;
    }
    let pb = axis.plot_box;
    if !pb.width.is_finite() || !pb.height.is_finite() || pb.width <= 0.0 || pb.height <= 0.0 {
        return None;
    }
    match &axis.ax.projection {
        AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => None,
        AxesProjection::Polar => {
            let (cx, cy, radius, r_origin, r_max, r_scale_log, theta0_rad, theta_dir) =
                polar_geom(axis.ax, pb, axis.y_bounds);
            let dx = px - cx;
            let dy = cy - py;
            let screen_ang = dy.atan2(dx);
            let theta = ((screen_ang - theta0_rad) * theta_dir).rem_euclid(TAU);
            let frac = dx.hypot(dy) / radius.max(1e-9);
            let r = if r_scale_log {
                if !r_max.is_finite() || r_max <= 0.0 {
                    return None;
                }
                let lo = polar_log_lo(r_origin, axis.y_bounds.0, r_max);
                let log_span = r_max.log10() - lo.log10();
                if !log_span.is_finite() || log_span.abs() < 1e-30 {
                    return None;
                }
                10.0_f64.powf(lo.log10() + frac * log_span)
            } else {
                r_origin + frac * (r_max - r_origin)
            };
            (theta.is_finite() && r.is_finite()).then_some((theta, r))
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let rect = taylor_diagram_rect(pb, *quadrant);
            if rect.width <= 0.0 || rect.height <= 0.0 {
                return None;
            }
            let (xb, yb) = taylor_bounds(axis.ax, axis.x_bounds, axis.y_bounds);
            let tx = (px - rect.x) / rect.width;
            let ty = 1.0 - (py - rect.y) / rect.height;
            let dx = xb.0 + tx * (xb.1 - xb.0);
            let dy = yb.0 + ty * (yb.1 - yb.0);
            (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
        }
        AxesProjection::Geo { .. } => {
            let mut tx = (px - pb.x) / pb.width;
            if axis.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = 1.0 - (py - pb.y) / pb.height;
            if axis.invert_y {
                ty = 1.0 - ty;
            }
            let dx = axis.x_bounds.0 + tx * (axis.x_bounds.1 - axis.x_bounds.0);
            let dy = axis.y_bounds.0 + ty * (axis.y_bounds.1 - axis.y_bounds.0);
            (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
        }
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            let mut tx = (px - pb.x) / pb.width;
            if axis.invert_x {
                tx = 1.0 - tx;
            }
            let fx0 = scale_forward(axis.x_bounds.0, axis.xscale);
            let fx1 = scale_forward(axis.x_bounds.1, axis.xscale);
            if !fx0.is_finite() || !fx1.is_finite() {
                return None;
            }
            let dx = scale_inverse(fx0 + tx * (fx1 - fx0), axis.xscale);

            let mut ty = 1.0 - (py - pb.y) / pb.height;
            if axis.invert_y {
                ty = 1.0 - ty;
            }
            let fy0 = scale_forward(axis.y_bounds.0, axis.yscale);
            let fy1 = scale_forward(axis.y_bounds.1, axis.yscale);
            if !fy0.is_finite() || !fy1.is_finite() {
                return None;
            }
            let dy = scale_inverse(fy0 + ty * (fy1 - fy0), axis.yscale);
            (dx.is_finite() && dy.is_finite()).then_some((dx, dy))
        }
    }
}

/// Convert SVG screen coordinates `(px, py)` on `axes_id` into data coordinates `(x, y)`.
///
/// Handles linear, log, symlog, reversed limits (`invert_x`/`invert_y` or `lo > hi`),
/// polar, Taylor, Geo (projected plane), and twin axes cleanly.
pub fn screen_to_data(
    spec: &FigureSpec,
    layout: &LayoutResult,
    axes_id: usize,
    px: f64,
    py: f64,
) -> Option<(f64, f64)> {
    let axis = find_resolved_axis(spec, layout, axes_id)?;
    screen_to_data_resolved(&axis, px, py)
}

/// Convert data coordinates `(x, y)` on `axes_id` into SVG screen coordinates `(px, py)`.
pub fn data_to_screen(
    spec: &FigureSpec,
    layout: &LayoutResult,
    axes_id: usize,
    x: f64,
    y: f64,
) -> Option<(f64, f64)> {
    let axis = find_resolved_axis(spec, layout, axes_id)?;
    data_to_screen_resolved(&axis, x, y)
}

#[derive(Clone, Copy)]
pub(super) enum FastAxisScale<'a> {
    Linear {
        offset: f64,
        slope: f64,
    },
    General {
        f0: f64,
        inv_span: f64,
        base: f64,
        dir_len: f64,
        scale: &'a ScaleKind,
    },
}

impl<'a> FastAxisScale<'a> {
    #[inline]
    fn new(
        bounds: (f64, f64),
        scale: &'a ScaleKind,
        start: f64,
        len: f64,
        flip: bool,
    ) -> Option<Self> {
        if matches!(
            scale,
            ScaleKind::Linear | ScaleKind::DateTime | ScaleKind::Categorical(_)
        ) {
            let span = bounds.1 - bounds.0;
            if !span.is_finite() || span.abs() < 1e-30 {
                return Some(Self::Linear {
                    offset: start + 0.5 * len,
                    slope: 0.0,
                });
            }
            let inv = 1.0 / span;
            if flip {
                Some(Self::Linear {
                    offset: start + len + bounds.0 * inv * len,
                    slope: -inv * len,
                })
            } else {
                Some(Self::Linear {
                    offset: start - bounds.0 * inv * len,
                    slope: inv * len,
                })
            }
        } else {
            let f0 = scale_forward(bounds.0, scale);
            let f1 = scale_forward(bounds.1, scale);
            if !f0.is_finite() || !f1.is_finite() {
                return None;
            }
            let span = f1 - f0;
            let inv_span = if span.abs() < 1e-30 { 0.0 } else { 1.0 / span };
            Some(Self::General {
                f0,
                inv_span,
                base: if flip { start + len } else { start },
                dir_len: if flip { -len } else { len },
                scale,
            })
        }
    }

    #[inline]
    fn map(&self, v: f64) -> Option<f64> {
        match *self {
            Self::Linear { offset, slope } => {
                let s = offset + v * slope;
                s.is_finite().then_some(s)
            }
            Self::General {
                f0,
                inv_span,
                base,
                dir_len,
                scale,
            } => {
                let fv = scale_forward(v, scale);
                let t = if inv_span == 0.0 {
                    0.5
                } else {
                    (fv - f0) * inv_span
                };
                let s = base + t * dir_len;
                s.is_finite().then_some(s)
            }
        }
    }
}

/// Precomputed per-axis screen mapper eliminating repeated scale bound transforms per mark.
pub(super) enum FastScreenMapper<'a> {
    Cartesian {
        x: FastAxisScale<'a>,
        y: FastAxisScale<'a>,
    },
    Fallback(&'a ResolvedAxis<'a>),
}

impl<'a> FastScreenMapper<'a> {
    pub(super) fn from_resolved(axis: &'a ResolvedAxis<'a>) -> Self {
        let pb = axis.plot_box;
        if pb.width.is_finite() && pb.height.is_finite() && pb.width > 0.0 && pb.height > 0.0 {
            match &axis.ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if let (Some(xm), Some(ym)) = (
                        FastAxisScale::new(
                            axis.x_bounds,
                            axis.xscale,
                            pb.x,
                            pb.width,
                            axis.invert_x,
                        ),
                        FastAxisScale::new(
                            axis.y_bounds,
                            axis.yscale,
                            pb.y,
                            pb.height,
                            !axis.invert_y,
                        ),
                    ) {
                        return Self::Cartesian { x: xm, y: ym };
                    }
                }
                AxesProjection::Geo { .. } => {
                    if let (Some(xm), Some(ym)) = (
                        FastAxisScale::new(
                            axis.x_bounds,
                            &ScaleKind::Linear,
                            pb.x,
                            pb.width,
                            axis.invert_x,
                        ),
                        FastAxisScale::new(
                            axis.y_bounds,
                            &ScaleKind::Linear,
                            pb.y,
                            pb.height,
                            !axis.invert_y,
                        ),
                    ) {
                        return Self::Cartesian { x: xm, y: ym };
                    }
                }
                _ => {}
            }
        }
        Self::Fallback(axis)
    }

    #[inline]
    pub(super) fn map_xy(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        match self {
            Self::Cartesian { x: xm, y: ym } => Some((xm.map(x)?, ym.map(y)?)),
            Self::Fallback(axis) => data_to_screen_resolved(axis, x, y),
        }
    }

    #[inline]
    pub(super) fn map_x_fast(&self, x: f64) -> Option<f64> {
        match self {
            Self::Cartesian { x: xm, .. } => xm.map(x),
            Self::Fallback(_) => None,
        }
    }

    #[inline]
    pub(super) fn map_y_fast(&self, y: f64) -> Option<f64> {
        match self {
            Self::Cartesian { y: ym, .. } => ym.map(y),
            Self::Fallback(_) => None,
        }
    }

    #[inline]
    pub(super) fn is_cartesian(&self) -> bool {
        matches!(self, Self::Cartesian { .. })
    }

    /// If both X and Y are linear, return `(ox, kx, oy, ky)` for direct data-space range rejection.
    #[inline]
    pub(super) fn linear_coeffs(&self) -> Option<(f64, f64, f64, f64)> {
        match *self {
            Self::Cartesian {
                x:
                    FastAxisScale::Linear {
                        offset: ox,
                        slope: kx,
                    },
                y:
                    FastAxisScale::Linear {
                        offset: oy,
                        slope: ky,
                    },
            } => Some((ox, kx, oy, ky)),
            _ => None,
        }
    }
}

/// Convert a screen-space interval `[center - radius, center + radius]` to a data-space
/// `[lo, hi]` acceptance interval for `screen = offset + data * slope` (with slight ULP pad).
#[inline]
pub(super) fn linear_data_window(offset: f64, slope: f64, center: f64, radius: f64) -> (f64, f64) {
    if slope == 0.0 || !slope.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let pad = radius * 1e-12 + 1e-12;
    let a = (center - radius - pad - offset) / slope;
    let b = (center + radius + pad - offset) / slope;
    if a <= b { (a, b) } else { (b, a) }
}

#[inline]
pub(super) fn dist_point_to_segment_sq(
    px: f64,
    py: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> (f64, f64) {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-18 {
        let dx = px - ax;
        let dy = py - ay;
        return (dx * dx + dy * dy, 0.0);
    }
    let t = (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0);
    let dx = px - (ax + t * abx);
    let dy = py - (ay + t * aby);
    (dx * dx + dy * dy, t)
}

#[inline]
pub(super) fn dist_point_to_segment(
    px: f64,
    py: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> (f64, f64) {
    let (d2, t) = dist_point_to_segment_sq(px, py, ax, ay, bx, by);
    (d2.sqrt(), t)
}

#[inline]
pub(super) fn dist_point_to_rect_sq(px: f64, py: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    let min_x = x0.min(x1);
    let max_x = x0.max(x1);
    let min_y = y0.min(y1);
    let max_y = y0.max(y1);
    let dx = if px < min_x {
        min_x - px
    } else if px > max_x {
        px - max_x
    } else {
        0.0
    };
    let dy = if py < min_y {
        min_y - py
    } else if py > max_y {
        py - max_y
    } else {
        0.0
    };
    dx * dx + dy * dy
}

pub(super) fn project_mark_xy(ax: &AxesSpec, raw_x: f64, raw_y: f64) -> Option<(f64, f64)> {
    match &ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } => {
            project_lonlat_shifted(raw_x, raw_y, *projection, *center_lon).map(|[px, py]| (px, py))
        }
        _ => Some((raw_x, raw_y)),
    }
}

pub(super) fn try_update_best(best: &mut Option<MarkHit>, candidate: MarkHit, radius_px: f64) {
    if !candidate.distance_px.is_finite() || candidate.distance_px > radius_px {
        return;
    }
    if best
        .as_ref()
        .is_none_or(|b| candidate.distance_px < b.distance_px)
    {
        *best = Some(candidate);
    }
}
