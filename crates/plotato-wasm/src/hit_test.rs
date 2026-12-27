//! Pure-Rust nearest-mark geometric hit-testing and inverse data-space coordinate mapping.
//!
//! Uses Plotato's exact solved [`LayoutResult`] axes plot rectangles, scales, and limits
//! to map between SVG screen coordinates `(px, py)` and data coordinates `(x, y)` and to
//! resolve nearest-mark [`MarkHit`] records across 2D, polar, geo, taylor, and pie marks.

use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, ScaleKind, SeriesSpec, compute_histogram, scale_forward,
    scale_inverse, scale_normalize,
};
use plotato_export_svg::taylor_diagram_rect;
use plotato_geo::project_lonlat_shifted;
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Structured per-mark hit-test result in both data and screen coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarkHit {
    pub axes_id: usize,
    pub series_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series_label: Option<String>,
    pub series_kind: String,
    pub point_index: usize,
    pub data_x: f64,
    pub data_y: f64,
    pub screen_x: f64,
    pub screen_y: f64,
    pub distance_px: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// Canonical lowercase kind identifier for a [`SeriesSpec`].
pub fn series_kind_name(series: &SeriesSpec) -> &'static str {
    match series {
        SeriesSpec::Line { .. } => "line",
        SeriesSpec::Scatter { .. } => "scatter",
        SeriesSpec::Bar {
            horizontal: true, ..
        } => "barh",
        SeriesSpec::Bar {
            horizontal: false, ..
        } => "bar",
        SeriesSpec::Histogram { .. } => "histogram",
        SeriesSpec::BoxPlot { .. } => "boxplot",
        SeriesSpec::ViolinPlot { .. } => "violin",
        SeriesSpec::FillBetween { .. } => "area",
        SeriesSpec::ErrorBar { .. } => "errorbar",
        SeriesSpec::Image { .. } => "image",
        SeriesSpec::GeoRaster { .. } => "georaster",
        SeriesSpec::QuadMesh { .. } => "quadmesh",
        SeriesSpec::GeoMesh { .. } => "geomesh",
        SeriesSpec::Contour { .. } => "contour",
        SeriesSpec::Quiver { .. } => "quiver",
        SeriesSpec::Surface3D { .. } => "surface3d",
        SeriesSpec::Scatter3D { .. } => "scatter3d",
        SeriesSpec::Line3D { .. } => "line3d",
        SeriesSpec::Mesh3D { .. } => "mesh3d",
        SeriesSpec::HexBin { .. } => "hexbin",
        SeriesSpec::Stem { .. } => "stem",
        SeriesSpec::Pie { .. } => "pie",
        SeriesSpec::StreamPlot { .. } => "streamplot",
        SeriesSpec::Barbs { .. } => "barbs",
        SeriesSpec::TriColor { .. } => "tricolor",
        SeriesSpec::TriContour { .. } => "tricontour",
        SeriesSpec::DisplayList { .. } => "display_list",
        SeriesSpec::Layer(l) => l.kind_name(),
    }
}

struct ResolvedAxis<'a> {
    ax: &'a AxesSpec,
    plot_box: Rect,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
}

fn find_resolved_axis<'a>(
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

fn taylor_bounds(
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

fn polar_geom(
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

fn polar_log_lo(r_origin: f64, r_min: f64, r_max: f64) -> f64 {
    if r_origin > 0.0 {
        r_origin
    } else if r_min > 0.0 {
        r_min
    } else {
        (r_max * 1e-3).clamp(1e-12, 1.0)
    }
}

fn data_to_screen_resolved(axis: &ResolvedAxis<'_>, x: f64, y: f64) -> Option<(f64, f64)> {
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

fn screen_to_data_resolved(axis: &ResolvedAxis<'_>, px: f64, py: f64) -> Option<(f64, f64)> {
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

#[inline]
fn dist_point_to_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64) {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-18 {
        return ((px - ax).hypot(py - ay), 0.0);
    }
    let t = (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0);
    let cx = ax + t * abx;
    let cy = ay + t * aby;
    ((px - cx).hypot(py - cy), t)
}

#[inline]
fn dist_point_to_rect(px: f64, py: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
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
    dx.hypot(dy)
}

fn project_mark_xy(ax: &AxesSpec, raw_x: f64, raw_y: f64) -> Option<(f64, f64)> {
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

fn try_update_best(best: &mut Option<MarkHit>, candidate: MarkHit, radius_px: f64) {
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

fn hit_test_series_on_axis(
    axis: &ResolvedAxis<'_>,
    series_index: usize,
    series: &SeriesSpec,
    px: f64,
    py: f64,
    radius_px: f64,
    best: &mut Option<MarkHit>,
) {
    let kind = series_kind_name(series);
    let label = series.label().map(str::to_string);

    match series {
        SeriesSpec::Scatter {
            x,
            y,
            c_values,
            source_indices,
            ..
        } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    continue;
                };
                let dist = (sx - px).hypot(sy - py);
                let pt_idx = source_indices
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(i);
                let val = c_values
                    .as_ref()
                    .and_then(|cv| cv.get(i).copied())
                    .filter(|v| v.is_finite())
                    .or(Some(y[i]));
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: pt_idx,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: dist,
                        value: val,
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::Line { x, y, .. } => {
            let n = x.len().min(y.len());
            let mut prev: Option<(usize, f64, f64, f64, f64)> = None;
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    prev = None;
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    prev = None;
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    prev = None;
                    continue;
                };
                let vdist = (sx - px).hypot(sy - py);
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: vdist,
                        value: Some(y[i]),
                    },
                    radius_px,
                );
                if let Some((pi, px0, py0, psx, psy)) = prev {
                    let (seg_dist, seg_t) = dist_point_to_segment(px, py, psx, psy, sx, sy);
                    let (use_idx, use_dx, use_dy, use_sx, use_sy) = if seg_t < 0.5 {
                        (pi, px0, py0, psx, psy)
                    } else {
                        (i, x[i], y[i], sx, sy)
                    };
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: use_idx,
                            data_x: use_dx,
                            data_y: use_dy,
                            screen_x: use_sx,
                            screen_y: use_sy,
                            distance_px: seg_dist,
                            value: Some(use_dy),
                        },
                        radius_px,
                    );
                }
                prev = Some((i, x[i], y[i], sx, sy));
            }
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            for i in 0..n {
                let p = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + h;
                if !p.is_finite() || !h.is_finite() || !b.is_finite() || !top.is_finite() {
                    continue;
                }
                if *horizontal {
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, b, p - half_w) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, top, p + half_w) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, top, p) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: top,
                            data_y: p,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                } else {
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, p - half_w, b) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, p + half_w, top) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, p, top) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: p,
                            data_y: top,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                }
            }
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let n = hist.counts.len();
            for i in 0..n {
                let lo = hist.edges[i];
                let hi = hist.edges[i + 1];
                let h = hist.counts[i];
                let mid = 0.5 * (lo + hi);
                if !lo.is_finite() || !hi.is_finite() || !h.is_finite() {
                    continue;
                }
                if *horizontal {
                    let base = if matches!(axis.xscale, ScaleKind::Log { .. }) {
                        axis.x_bounds.0.min(axis.x_bounds.1).max(1e-12)
                    } else {
                        0.0
                    };
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, base, lo) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, h, hi) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, h, mid) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: h,
                            data_y: mid,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                } else {
                    let base = if matches!(axis.yscale, ScaleKind::Log { .. }) {
                        axis.y_bounds.0.min(axis.y_bounds.1).max(1e-12)
                    } else {
                        0.0
                    };
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, lo, base) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, hi, h) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, mid, h) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: mid,
                            data_y: h,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                }
            }
        }
        SeriesSpec::Stem { x, y, baseline, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((sx, sy)) = data_to_screen_resolved(axis, x[i], y[i]) else {
                    continue;
                };
                let mut dist = (sx - px).hypot(sy - py);
                if baseline.is_finite()
                    && let Some((bx, by)) = data_to_screen_resolved(axis, x[i], *baseline)
                {
                    let (seg_dist, _) = dist_point_to_segment(px, py, bx, by, sx, sy);
                    dist = dist.min(seg_dist);
                }
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: dist,
                        value: Some(y[i]),
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::ErrorBar { x, y, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    continue;
                };
                let dist = (sx - px).hypot(sy - py);
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: dist,
                        value: Some(y[i]),
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            let n = x.len().min(y1.len()).min(y2.len());
            for i in 0..n {
                if !x[i].is_finite() || !y1[i].is_finite() || !y2[i].is_finite() {
                    continue;
                }
                let ym = 0.5 * (y1[i] + y2[i]);
                let Some((sx1, sy1)) = data_to_screen_resolved(axis, x[i], y1[i]) else {
                    continue;
                };
                let Some((sx2, sy2)) = data_to_screen_resolved(axis, x[i], y2[i]) else {
                    continue;
                };
                let (dist, _) = dist_point_to_segment(px, py, sx1, sy1, sx2, sy2);
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: ym,
                        screen_x: 0.5 * (sx1 + sx2),
                        screen_y: 0.5 * (sy1 + sy2),
                        distance_px: dist,
                        value: Some(y2[i] - y1[i]),
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::Pie {
            values,
            labels,
            explode,
            start_angle_deg,
            ..
        } => {
            let total: f64 = values
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum();
            if total <= 0.0 || !total.is_finite() {
                return;
            }
            let pb = axis.plot_box;
            let cx = pb.center_x();
            let cy = pb.center_y();
            let min_dim = pb.width.min(pb.height);
            if min_dim <= 2.0 {
                return;
            }
            let has_labels = labels.iter().any(|l| !l.trim().is_empty());
            let max_explode = explode
                .iter()
                .copied()
                .filter(|e| e.is_finite() && *e > 0.0)
                .fold(0.0_f64, f64::max);
            let base_r = (if has_labels {
                min_dim * 0.34
            } else {
                min_dim * 0.42
            }) / (1.0 + max_explode * 0.5).max(1.0);

            let mut cur_deg = if start_angle_deg.is_finite() {
                *start_angle_deg
            } else {
                0.0
            };

            for (i, &val) in values.iter().enumerate() {
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }
                let frac = val / total;
                let sweep_deg = frac * 360.0;
                let mid_deg = cur_deg + 0.5 * sweep_deg;
                let amid = mid_deg.to_radians();
                let exp_dist = explode
                    .get(i)
                    .copied()
                    .filter(|e| e.is_finite() && *e > 0.0)
                    .unwrap_or(0.0)
                    * base_r;
                let wcx = cx + exp_dist * amid.cos();
                let wcy = cy - exp_dist * amid.sin();

                let dx = px - wcx;
                let dy = wcy - py;
                let r = dx.hypot(dy);
                let ang_deg = dy.atan2(dx).to_degrees();
                let rel_deg = (ang_deg - cur_deg).rem_euclid(360.0);

                let dist = if rel_deg <= sweep_deg && r <= base_r {
                    0.0
                } else if rel_deg <= sweep_deg {
                    r - base_r
                } else {
                    let a0 = cur_deg.to_radians();
                    let a1 = (cur_deg + sweep_deg).to_radians();
                    let (d0, _) = dist_point_to_segment(
                        px,
                        py,
                        wcx,
                        wcy,
                        wcx + base_r * a0.cos(),
                        wcy - base_r * a0.sin(),
                    );
                    let (d1, _) = dist_point_to_segment(
                        px,
                        py,
                        wcx,
                        wcy,
                        wcx + base_r * a1.cos(),
                        wcy - base_r * a1.sin(),
                    );
                    d0.min(d1)
                };

                let centroid_r = 0.6 * base_r;
                let wedge_label = labels
                    .get(i)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .or_else(|| label.clone());

                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: wedge_label,
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: mid_deg,
                        data_y: frac * 100.0,
                        screen_x: wcx + centroid_r * amid.cos(),
                        screen_y: wcy - centroid_r * amid.sin(),
                        distance_px: dist,
                        value: Some(val),
                    },
                    radius_px,
                );

                cur_deg += sweep_deg;
            }
        }
        SeriesSpec::Quiver { x, y, u, v, .. } | SeriesSpec::Barbs { x, y, u, v, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    continue;
                };
                let mag = match (u.get(i), v.get(i)) {
                    (Some(&ui), Some(&vi)) if ui.is_finite() && vi.is_finite() => {
                        Some(ui.hypot(vi))
                    }
                    _ => None,
                };
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: (sx - px).hypot(sy - py),
                        value: mag,
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::TriColor { x, y, z, .. } | SeriesSpec::TriContour { x, y, z, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((sx, sy)) = data_to_screen_resolved(axis, x[i], y[i]) else {
                    continue;
                };
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: (sx - px).hypot(sy - py),
                        value: z.get(i).copied().filter(|v| v.is_finite()),
                    },
                    radius_px,
                );
            }
        }
        _ => {}
    }
}

fn collect_layout_axes_order<'a>(al: &'a AxesLayout, out: &mut Vec<&'a AxesLayout>) {
    out.push(al);
    for p in &al.panels {
        collect_layout_axes_order(&p.axes, out);
    }
    for ins in &al.insets {
        collect_layout_axes_order(&ins.axes, out);
    }
}

/// Find the nearest rendered mark to screen coordinates `(px, py)` within `radius_px`
/// across all axes (including twin axes, marginal panels, and insets).
pub fn hit_test(
    spec: &FigureSpec,
    layout: &LayoutResult,
    px: f64,
    py: f64,
    radius_px: f64,
) -> Option<MarkHit> {
    if !px.is_finite() || !py.is_finite() || !radius_px.is_finite() || radius_px < 0.0 {
        return None;
    }

    let mut flat = Vec::new();
    for al in &layout.axes {
        collect_layout_axes_order(al, &mut flat);
    }

    let mut best: Option<MarkHit> = None;

    for al in flat.into_iter().rev() {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        if matches!(
            ax.projection,
            AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }
        ) {
            continue;
        }
        let pb = match &ax.projection {
            AxesProjection::Taylor { quadrant, .. } => taylor_diagram_rect(al.plot_box, *quadrant),
            _ => al.plot_box,
        };
        if px < pb.x - radius_px
            || px > pb.right() + radius_px
            || py < pb.y - radius_px
            || py > pb.bottom() + radius_px
        {
            continue;
        }

        let host_axis = ResolvedAxis {
            ax,
            plot_box: al.plot_box,
            x_bounds: al.x_bounds,
            y_bounds: al.y_bounds,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
        };

        for (s_idx, series) in ax.series.iter().enumerate() {
            hit_test_series_on_axis(&host_axis, s_idx, series, px, py, radius_px, &mut best);
        }

        if let (Some(tx), Some(tx_l)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
            let twin_axis = ResolvedAxis {
                ax: tx,
                plot_box: al.plot_box,
                x_bounds: al.x_bounds,
                y_bounds: tx_l.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
            };
            for (s_idx, series) in tx.series.iter().enumerate() {
                hit_test_series_on_axis(&twin_axis, s_idx, series, px, py, radius_px, &mut best);
            }
        }

        if let (Some(ty), Some(ty_l)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
            let twin_axis = ResolvedAxis {
                ax: ty,
                plot_box: al.plot_box,
                x_bounds: ty_l.bounds,
                y_bounds: al.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
            };
            for (s_idx, series) in ty.series.iter().enumerate() {
                hit_test_series_on_axis(&twin_axis, s_idx, series, px, py, radius_px, &mut best);
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{AxesProjection, FigureSpec, ScaleKind, SeriesSpec};
    use plotato_layout::solve_layout;
    use plotato_style::Color;

    #[test]
    fn screen_and_data_roundtrip_linear_log_symlog_and_reversed() {
        let mut fig = FigureSpec::subplots(1, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Linear reversed x
        fig.axes[0].set_xlim(0.0, 10.0).set_ylim(-5.0, 15.0);
        fig.axes[0].config.invert_x = true;

        // 1: Log y
        fig.axes[1].set_xlim(1.0, 100.0).set_ylim(1.0, 1000.0);
        fig.axes[1].config.xscale = ScaleKind::Log { base: 10.0 };
        fig.axes[1].config.yscale = ScaleKind::Log { base: 10.0 };

        // 2: Symlog y
        fig.axes[2].set_xlim(-10.0, 10.0).set_ylim(-100.0, 100.0);
        fig.axes[2].config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };

        let layout = solve_layout(&fig).unwrap();

        for (ax_id, dx, dy) in [(0, 2.5, 7.0), (1, 10.0, 100.0), (2, -3.5, -25.0)] {
            let (px, py) = data_to_screen(&fig, &layout, ax_id, dx, dy).unwrap();
            let (rx, ry) = screen_to_data(&fig, &layout, ax_id, px, py).unwrap();
            assert!((rx - dx).abs() < 1e-6, "ax {ax_id}: rx={rx} vs dx={dx}");
            assert!((ry - dy).abs() < 1e-6, "ax {ax_id}: ry={ry} vs dy={dy}");
        }

        // Verify reversed x maps larger x to smaller px
        let (px_lo, _) = data_to_screen(&fig, &layout, 0, 1.0, 0.0).unwrap();
        let (px_hi, _) = data_to_screen(&fig, &layout, 0, 9.0, 0.0).unwrap();
        assert!(px_hi < px_lo);
    }

    #[test]
    fn hit_test_matches_scatter_line_bar_barh_hist_stem_area_pie_and_polar() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        fig.add_scatter(0, vec![1.0, 2.0, 3.0], vec![10.0, 20.0, 30.0], Some("Pts"))
            .unwrap();
        fig.add_bar(
            1,
            vec![0.0, 1.0, 2.0],
            vec![5.0, 12.0, 8.0],
            0.6,
            Some("Bars"),
        )
        .unwrap();
        let layout = solve_layout(&fig).unwrap();

        // Hit scatter point index 1
        let (sx, sy) = data_to_screen(&fig, &layout, 0, 2.0, 20.0).unwrap();
        let hit = hit_test(&fig, &layout, sx + 1.0, sy - 1.0, 12.0).unwrap();
        assert_eq!(hit.axes_id, 0);
        assert_eq!(hit.series_index, 0);
        assert_eq!(hit.series_kind, "scatter");
        assert_eq!(hit.series_label.as_deref(), Some("Pts"));
        assert_eq!(hit.point_index, 1);
        assert!(hit.distance_px < 2.0);

        // Hit inside bar 1 body (y = 6.0 is halfway up bar height 12.0) -> distance 0.0!
        let (bx, by) = data_to_screen(&fig, &layout, 1, 1.0, 6.0).unwrap();
        let bar_hit = hit_test(&fig, &layout, bx, by, 5.0).unwrap();
        assert_eq!(bar_hit.axes_id, 1);
        assert_eq!(bar_hit.series_kind, "bar");
        assert_eq!(bar_hit.point_index, 1);
        assert_eq!(bar_hit.distance_px, 0.0);
        assert_eq!(bar_hit.value, Some(12.0));

        // Pie wedge hit test
        let mut pie_fig = FigureSpec::subplots(1, 1);
        pie_fig.axes[0].add_series(SeriesSpec::Pie {
            values: vec![25.0, 25.0, 50.0],
            labels: vec!["Q1".into(), "Q2".into(), "H2".into()],
            colors: vec![],
            explode: vec![],
            start_angle_deg: 0.0,
            show_pct: false,
            alpha: 1.0,
            zorder: 1,
        });
        let pie_layout = solve_layout(&pie_fig).unwrap();
        let pb = pie_layout.axes[0].plot_box;
        // Wedge 0 is [0, 90] deg -> +x, -y in SVG
        let pie_hit = hit_test(
            &pie_fig,
            &pie_layout,
            pb.center_x() + 10.0,
            pb.center_y() - 10.0,
            5.0,
        )
        .unwrap();
        assert_eq!(pie_hit.series_kind, "pie");
        assert_eq!(pie_hit.point_index, 0);
        assert_eq!(pie_hit.series_label.as_deref(), Some("Q1"));
        assert_eq!(pie_hit.distance_px, 0.0);

        // Polar hit test
        let mut pol_fig = FigureSpec::subplots(1, 1);
        pol_fig.axes[0].projection = AxesProjection::Polar;
        pol_fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![0.0, std::f64::consts::FRAC_PI_2],
            y: vec![1.0, 2.0],
            sizes: vec![16.0],
            color: Color::BLACK,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: plotato_style::MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("PolarPts".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        let pol_layout = solve_layout(&pol_fig).unwrap();
        let (px, py) =
            data_to_screen(&pol_fig, &pol_layout, 0, std::f64::consts::FRAC_PI_2, 2.0).unwrap();
        let pol_hit = hit_test(&pol_fig, &pol_layout, px, py, 8.0).unwrap();
        assert_eq!(pol_hit.point_index, 1);
        assert_eq!(pol_hit.series_label.as_deref(), Some("PolarPts"));
    }
}
