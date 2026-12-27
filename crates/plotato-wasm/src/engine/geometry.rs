use super::{GeoBounds, InitialAxisLimits, TaylorReadout};
use plotato_core::reactive::UpdateTier;
use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, ScaleKind, SeriesSpec, scale_forward, scale_inverse,
    scale_normalize,
};
use plotato_export_svg::taylor_diagram_rect;
use plotato_geo::{GeoProjection, inverse_project_lonlat_shifted};
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use std::collections::HashMap;

pub(super) fn capture_axis_initial_limits(
    ax: &AxesSpec,
    out: &mut HashMap<usize, InitialAxisLimits>,
    overwrite: bool,
) {
    if overwrite || !out.contains_key(&ax.id) {
        let (lonlim, latlim, camera_3d) = match &ax.projection {
            AxesProjection::Geo { lonlim, latlim, .. } => (*lonlim, *latlim, None),
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                (None, None, Some(cam.clone()))
            }
            _ => (None, None, None),
        };
        out.insert(
            ax.id,
            InitialAxisLimits {
                xlim: ax.config.xlim,
                ylim: ax.config.ylim,
                lonlim,
                latlim,
                camera_3d,
            },
        );
    }
    for p in &ax.panels {
        capture_axis_initial_limits(&p.axes, out, overwrite);
    }
    for ins in &ax.insets {
        capture_axis_initial_limits(&ins.axes, out, overwrite);
    }
}

pub(super) fn capture_initial_limits(
    spec: &FigureSpec,
    out: &mut HashMap<usize, InitialAxisLimits>,
) {
    for ax in &spec.axes {
        capture_axis_initial_limits(ax, out, true);
    }
}

pub(super) fn capture_missing_initial_limits(
    spec: &FigureSpec,
    out: &mut HashMap<usize, InitialAxisLimits>,
) {
    for ax in &spec.axes {
        capture_axis_initial_limits(ax, out, false);
    }
}

pub(super) fn collect_all_axes<'a>(spec: &'a FigureSpec, out: &mut Vec<&'a AxesSpec>) {
    fn rec<'a>(ax: &'a AxesSpec, out: &mut Vec<&'a AxesSpec>) {
        out.push(ax);
        for p in &ax.panels {
            rec(&p.axes, out);
        }
        for ins in &ax.insets {
            rec(&ins.axes, out);
        }
    }
    for ax in &spec.axes {
        rec(ax, out);
    }
}

pub(super) fn collect_all_axes_ids(spec: &FigureSpec, out: &mut Vec<usize>) {
    let mut axes = Vec::new();
    collect_all_axes(spec, &mut axes);
    for ax in axes {
        out.push(ax.id);
    }
}

pub(super) fn collect_layout_axes_order<'a>(al: &'a AxesLayout, out: &mut Vec<&'a AxesLayout>) {
    out.push(al);
    for p in &al.panels {
        collect_layout_axes_order(&p.axes, out);
    }
    for ins in &al.insets {
        collect_layout_axes_order(&ins.axes, out);
    }
}

pub(super) fn find_layout_axes(layout: &LayoutResult, axes_id: usize) -> Option<&AxesLayout> {
    fn rec(al: &AxesLayout, axes_id: usize) -> Option<&AxesLayout> {
        if al.axes_id == axes_id {
            return Some(al);
        }
        for p in &al.panels {
            if let Some(found) = rec(&p.axes, axes_id) {
                return Some(found);
            }
        }
        for ins in &al.insets {
            if let Some(found) = rec(&ins.axes, axes_id) {
                return Some(found);
            }
        }
        None
    }
    for al in &layout.axes {
        if let Some(found) = rec(al, axes_id) {
            return Some(found);
        }
    }
    None
}

pub(super) fn projection_label(proj: &AxesProjection) -> &'static str {
    match proj {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => "cartesian",
        AxesProjection::Polar => "polar",
        AxesProjection::Geo { .. } => "geo",
        AxesProjection::Taylor { .. } => "taylor",
        AxesProjection::ThreeD(_) => "three_d",
        AxesProjection::Globe3D { .. } => "globe3d",
    }
}

pub(super) fn effective_hit_rect(ax: &AxesSpec, al: &AxesLayout) -> Rect {
    match &ax.projection {
        AxesProjection::Taylor { quadrant, .. } => taylor_diagram_rect(al.plot_box, *quadrant),
        _ => al.plot_box,
    }
}

pub(super) fn taylor_bounds(ax: &AxesSpec, al: &AxesLayout) -> ((f64, f64), (f64, f64)) {
    let (q, std_max) = match &ax.projection {
        AxesProjection::Taylor {
            quadrant, std_max, ..
        } => ((*quadrant).clamp(1, 4), *std_max),
        _ => (1, None),
    };
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| al.y_bounds.1.abs().max(al.x_bounds.1.abs()).max(1e-9));
    let x_bounds = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let y_bounds = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    (x_bounds, y_bounds)
}

pub(super) fn data_to_svg(ax: &AxesSpec, al: &AxesLayout, dx: f64, dy: f64) -> Option<(f64, f64)> {
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    match &ax.projection {
        AxesProjection::Polar => {
            let pb = al.plot_box;
            let cx = pb.x + 0.5 * pb.width;
            let cy = pb.y + 0.5 * pb.height;
            let min_dim = pb.width.min(pb.height);
            let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
            let max_r = (0.5 * min_dim - label_margin).max(8.0);
            let r0 = al.y_bounds.0;
            let r1 = al.y_bounds.1;
            let span = if (r1 - r0).abs() < 1e-30 {
                1.0
            } else {
                r1 - r0
            };
            let frac = (dy - r0) / span;
            Some((cx + frac * max_r * dx.cos(), cy - frac * max_r * dx.sin()))
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let rect = taylor_diagram_rect(al.plot_box, *quadrant);
            let (xb, yb) = taylor_bounds(ax, al);
            let tx = scale_normalize(dx, xb.0, xb.1, &ScaleKind::Linear);
            let ty = scale_normalize(dy, yb.0, yb.1, &ScaleKind::Linear);
            if !tx.is_finite() || !ty.is_finite() {
                return None;
            }
            Some((rect.x + tx * rect.width, rect.y + (1.0 - ty) * rect.height))
        }
        AxesProjection::Geo { .. } => {
            let pb = al.plot_box;
            let mut tx = scale_normalize(dx, al.x_bounds.0, al.x_bounds.1, &ScaleKind::Linear);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = scale_normalize(dy, al.y_bounds.0, al.y_bounds.1, &ScaleKind::Linear);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            if !tx.is_finite() || !ty.is_finite() {
                return None;
            }
            Some((pb.x + tx * pb.width, pb.y + (1.0 - ty) * pb.height))
        }
        _ => {
            let pb = al.plot_box;
            let mut tx = scale_normalize(dx, al.x_bounds.0, al.x_bounds.1, &ax.config.xscale);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = scale_normalize(dy, al.y_bounds.0, al.y_bounds.1, &ax.config.yscale);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            if !tx.is_finite() || !ty.is_finite() {
                return None;
            }
            Some((pb.x + tx * pb.width, pb.y + (1.0 - ty) * pb.height))
        }
    }
}

pub(super) fn svg_to_data(ax: &AxesSpec, al: &AxesLayout, sx: f64, sy: f64) -> (f64, f64) {
    match &ax.projection {
        AxesProjection::Polar => {
            let pb = al.plot_box;
            let cx = pb.x + 0.5 * pb.width;
            let cy = pb.y + 0.5 * pb.height;
            let min_dim = pb.width.min(pb.height);
            let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
            let max_r = (0.5 * min_dim - label_margin).max(8.0);
            let dx = sx - cx;
            let dy = cy - sy;
            let mut theta = dy.atan2(dx);
            if theta < 0.0 {
                theta += std::f64::consts::TAU;
            }
            let r = al.y_bounds.0 + (dx.hypot(dy) / max_r) * (al.y_bounds.1 - al.y_bounds.0);
            (theta, r)
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let rect = taylor_diagram_rect(al.plot_box, *quadrant);
            let (xb, yb) = taylor_bounds(ax, al);
            let tx = (sx - rect.x) / rect.width.max(1e-9);
            let ty = 1.0 - (sy - rect.y) / rect.height.max(1e-9);
            (xb.0 + tx * (xb.1 - xb.0), yb.0 + ty * (yb.1 - yb.0))
        }
        AxesProjection::Geo { .. } => {
            let pb = al.plot_box;
            let mut tx = (sx - pb.x) / pb.width.max(1e-9);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let mut ty = 1.0 - (sy - pb.y) / pb.height.max(1e-9);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            (
                al.x_bounds.0 + tx * (al.x_bounds.1 - al.x_bounds.0),
                al.y_bounds.0 + ty * (al.y_bounds.1 - al.y_bounds.0),
            )
        }
        _ => {
            let pb = al.plot_box;
            let mut tx = (sx - pb.x) / pb.width.max(1e-9);
            if ax.config.invert_x {
                tx = 1.0 - tx;
            }
            let fx0 = scale_forward(al.x_bounds.0, &ax.config.xscale);
            let fx1 = scale_forward(al.x_bounds.1, &ax.config.xscale);
            let dx = scale_inverse(fx0 + tx * (fx1 - fx0), &ax.config.xscale);

            let mut ty = 1.0 - (sy - pb.y) / pb.height.max(1e-9);
            if ax.config.invert_y {
                ty = 1.0 - ty;
            }
            let fy0 = scale_forward(al.y_bounds.0, &ax.config.yscale);
            let fy1 = scale_forward(al.y_bounds.1, &ax.config.yscale);
            let dy = scale_inverse(fy0 + ty * (fy1 - fy0), &ax.config.yscale);
            (dx, dy)
        }
    }
}

pub(super) fn compute_taylor_readout(
    x: f64,
    y: f64,
    ref_std: Option<f64>,
) -> Option<TaylorReadout> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let std = x.hypot(y);
    let corr = if std > 1e-12 {
        (x / std).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let theta_deg = corr.acos().to_degrees();
    let rmsd = ref_std
        .filter(|r| r.is_finite() && *r > 0.0)
        .map(|r| (std * std + r * r - 2.0 * std * r * corr).max(0.0).sqrt());
    Some(TaylorReadout {
        std,
        corr,
        theta_deg,
        rmsd,
    })
}

pub(super) fn geo_bounds_from_rect(
    proj: GeoProjection,
    center_lon: f64,
    p_bl: (f64, f64),
    p_tr: (f64, f64),
) -> Option<GeoBounds> {
    let corners = [
        (p_bl.0, p_bl.1),
        (p_tr.0, p_bl.1),
        (p_bl.0, p_tr.1),
        (p_tr.0, p_tr.1),
        (0.5 * (p_bl.0 + p_tr.0), 0.5 * (p_bl.1 + p_tr.1)),
    ];
    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;
    for (px, py) in corners {
        if let Some((lon, lat)) = inverse_project_lonlat_shifted(px, py, proj, center_lon) {
            lon_min = lon_min.min(lon);
            lon_max = lon_max.max(lon);
            lat_min = lat_min.min(lat);
            lat_max = lat_max.max(lat);
        }
    }
    if lon_min.is_finite() && lat_min.is_finite() {
        Some(GeoBounds {
            lon_min,
            lon_max,
            lat_min,
            lat_max,
        })
    } else {
        None
    }
}

pub(super) fn series_orig_len(series: &SeriesSpec) -> usize {
    match series {
        SeriesSpec::Scatter {
            x, y, source_len, ..
        } => source_len.unwrap_or_else(|| x.len().min(y.len())),
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::Stem { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Quiver { x, y, .. }
        | SeriesSpec::Barbs { x, y, .. }
        | SeriesSpec::TriColor { x, y, .. }
        | SeriesSpec::TriContour { x, y, .. } => x.len().min(y.len()),
        SeriesSpec::FillBetween { x, y1, y2, .. } => x.len().min(y1.len()).min(y2.len()),
        SeriesSpec::Bar {
            positions, heights, ..
        } => positions.len().min(heights.len()),
        _ => 0,
    }
}

pub(super) fn extract_series_points(series: &SeriesSpec) -> Vec<(usize, f64, f64)> {
    match series {
        SeriesSpec::Scatter {
            x,
            y,
            source_indices,
            ..
        } => {
            let n = x.len().min(y.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if x[i].is_finite() && y[i].is_finite() {
                    let idx = source_indices
                        .as_ref()
                        .and_then(|v| v.get(i).copied())
                        .unwrap_or(i);
                    out.push((idx, x[i], y[i]));
                }
            }
            out
        }
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::Stem { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Quiver { x, y, .. }
        | SeriesSpec::Barbs { x, y, .. }
        | SeriesSpec::TriColor { x, y, .. }
        | SeriesSpec::TriContour { x, y, .. } => {
            let n = x.len().min(y.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if x[i].is_finite() && y[i].is_finite() {
                    out.push((i, x[i], y[i]));
                }
            }
            out
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let ym = 0.5 * (y1[i] + y2[i]);
                if x[i].is_finite() && ym.is_finite() {
                    out.push((i, x[i], ym));
                }
            }
            out
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            horizontal,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + heights[i];
                let p = positions[i];
                if p.is_finite() && top.is_finite() {
                    if *horizontal {
                        out.push((i, top, p));
                    } else {
                        out.push((i, p, top));
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(super) fn update_tier_name(tier: UpdateTier) -> &'static str {
    match tier {
        UpdateTier::UniformViewOnly => "uniform_view_only",
        UpdateTier::VisibilityOnly => "visibility_only",
        UpdateTier::DataOnlyLayoutInvariant => "data_only_layout_invariant",
        UpdateTier::FullLayoutAndRebuild => "full_layout_and_rebuild",
    }
}
