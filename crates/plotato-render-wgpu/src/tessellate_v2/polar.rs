//! Polar axes mapper, framing, grids, ticks, and polar series tessellation.

use std::borrow::Cow;
use std::f64::consts::TAU;

use plotato_core::{
    AxesSpec, ColorNorm, ColorbarExtend, FigureSpec, ScaleKind, SeriesSpec, Tick, compute_contours,
    compute_ticks,
};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, TextAlign};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    MeshBuilder2D, SceneBuilder, clip_tri_to_band_stack, color_to_arr, resolve_cmap,
    resolve_vmin_vmax, series_zorder,
};
use crate::text::TextLabel;

use super::cartesian::{
    push_arrow_2d, push_circle_fill, push_circle_outline, push_polygon_ear_clip,
};

/// Polar axes mapper `(theta_rad, r) -> (px, py)`.
pub(crate) struct PolarMapper {
    pub cx: f64,
    pub cy: f64,
    pub outer_r: f64,
    pub inner_r: f64,
    pub r_origin: f64,
    pub r_min: f64,
    pub r_max: f64,
    pub r_span: f64,
    pub r_scale_log: bool,
    pub theta0_rad: f64,
    pub theta_dir: f64,
}

impl PolarMapper {
    pub(crate) fn from_axes(plot_box: Rect, y_bounds: (f64, f64), ax: &AxesSpec) -> Self {
        let polar = &ax.config.polar;
        let cx = plot_box.center_x();
        let cy = plot_box.center_y();
        let outer_r = 0.5 * plot_box.width.min(plot_box.height) * 0.80;
        let r_max = y_bounds.1;
        let mut r_min = y_bounds.0;
        let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
        if r_scale_log && r_min <= 0.0 {
            let mut min_pos = f64::INFINITY;
            for s in &ax.series {
                let scan = |vals: &[f64], acc: &mut f64| {
                    for &v in vals {
                        if v.is_finite() && v > 0.0 {
                            *acc = acc.min(v);
                        }
                    }
                };
                match s {
                    SeriesSpec::Line { y, .. }
                    | SeriesSpec::Scatter { y, .. }
                    | SeriesSpec::ErrorBar { y, .. }
                    | SeriesSpec::Stem { y, .. }
                    | SeriesSpec::Contour { y, .. }
                    | SeriesSpec::Quiver { y, .. } => {
                        scan(y, &mut min_pos);
                    }
                    SeriesSpec::FillBetween { y1, y2, .. } => {
                        scan(y1, &mut min_pos);
                        scan(y2, &mut min_pos);
                    }
                    SeriesSpec::Bar {
                        heights, bottoms, ..
                    } => {
                        for i in 0..heights.len() {
                            let b = bottoms
                                .as_deref()
                                .and_then(|bs| bs.get(i).copied())
                                .unwrap_or(0.0);
                            if b.is_finite() && b > 0.0 {
                                min_pos = min_pos.min(b);
                            }
                            let top = b + heights[i];
                            if top.is_finite() && top > 0.0 {
                                min_pos = min_pos.min(top);
                            }
                        }
                    }
                    _ => {}
                }
            }
            let fallback = if min_pos.is_finite() {
                min_pos
            } else {
                (r_max.abs() * 1e-2).max(1e-6)
            };
            r_min = fallback.min(r_max * 0.5).max(1e-12);
        }
        let r_origin = match polar.r0.filter(|v| v.is_finite()) {
            Some(r0_val) if r0_val < r_min && (!r_scale_log || r0_val > 0.0) => r0_val,
            _ => r_min,
        };
        let r_span = if r_scale_log {
            (r_max.max(r_origin * (1.0 + 1e-9)).ln() - r_origin.ln()).max(1e-12)
        } else {
            (r_max - r_origin).max(1e-12)
        };
        let inner_r = if r_origin < r_min {
            let frac = if r_scale_log {
                (r_min.ln() - r_origin.ln()) / r_span
            } else {
                (r_min - r_origin) / r_span
            };
            frac.clamp(0.0, 0.92) * outer_r
        } else {
            0.0
        };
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
        Self {
            cx,
            cy,
            outer_r,
            inner_r,
            r_origin,
            r_min,
            r_max,
            r_span,
            r_scale_log,
            theta0_rad,
            theta_dir,
        }
    }

    #[inline]
    pub(crate) fn display_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    #[inline]
    pub(crate) fn r_to_px(&self, r: f64) -> Option<f64> {
        if !r.is_finite() || self.outer_r <= 0.0 {
            return None;
        }
        let rad_pt = if self.r_scale_log {
            if r <= 0.0 {
                return None;
            }
            ((r.ln() - self.r_origin.ln()) / self.r_span) * self.outer_r
        } else {
            ((r - self.r_origin) / self.r_span) * self.outer_r
        };
        if rad_pt.is_finite() {
            Some(rad_pt)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn map_polar(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() {
            return None;
        }
        let rad_pt = self.r_to_px(r)?;
        if rad_pt < self.inner_r - 1e-6 {
            return None;
        }
        let rad_pt = rad_pt.max(0.0);
        let ang = self.display_angle(theta_rad);
        let (sin_t, cos_t) = ang.sin_cos();
        Some((self.cx + rad_pt * cos_t, self.cy - rad_pt * sin_t))
    }
}

fn push_polar_arc(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r_pt: f64,
    ang_start: f64,
    ang_end: f64,
    segs: usize,
    lw: f64,
    col: [f32; 4],
) {
    if !r_pt.is_finite() || r_pt <= 0.25 || lw <= 0.0 || col[3] <= 0.0 {
        return;
    }
    let segs = segs.max(8);
    let mut pts = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let a = ang_start + (ang_end - ang_start) * (i as f64 / segs as f64);
        let (sa, ca) = a.sin_cos();
        pts.push((cx + r_pt * ca, cy - r_pt * sa));
    }
    b2.push_solid_polyline(&pts, lw, col);
}

#[allow(clippy::too_many_arguments)]
fn push_polar_sector_fill(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    inner_r: f64,
    outer_r: f64,
    ang_start: f64,
    ang_end: f64,
    segs: usize,
    col: [f32; 4],
) {
    if outer_r <= inner_r || outer_r <= 0.5 || col[3] <= 0.0 {
        return;
    }
    let segs = segs.max(8);
    if inner_r <= 0.5 {
        let center_v = b2.push_vert(cx, cy, col);
        let first_v = b2.verts.len() as u32;
        for i in 0..=segs {
            let a = ang_start + (ang_end - ang_start) * (i as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            b2.push_vert(cx + outer_r * ca, cy - outer_r * sa, col);
        }
        let reverse_wind = ang_end < ang_start;
        for i in 0..segs as u32 {
            if reverse_wind {
                b2.push_tri(center_v, first_v + i + 1, first_v + i);
            } else {
                b2.push_tri(center_v, first_v + i, first_v + i + 1);
            }
        }
    } else {
        let mut prev_in = None;
        let mut prev_out = None;
        for i in 0..=segs {
            let a = ang_start + (ang_end - ang_start) * (i as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            let p_in = (cx + inner_r * ca, cy - inner_r * sa);
            let p_out = (cx + outer_r * ca, cy - outer_r * sa);
            if let (Some(pi), Some(po)) = (prev_in, prev_out) {
                b2.push_quad(pi, po, p_out, p_in, col);
            }
            prev_in = Some(p_in);
            prev_out = Some(p_out);
        }
    }
}

#[inline]
fn theta_in_sector(theta_rad: f64, th_lo_rad: f64, th_hi_rad: f64) -> bool {
    if !theta_rad.is_finite() {
        return false;
    }
    if th_hi_rad - th_lo_rad >= TAU - 1e-5 {
        return true;
    }
    let eps = 1e-6;
    if theta_rad >= th_lo_rad - eps && theta_rad <= th_hi_rad + eps {
        return true;
    }
    let shift = ((th_lo_rad - theta_rad) / TAU).ceil() * TAU;
    let wrapped = theta_rad + shift;
    wrapped >= th_lo_rad - eps && wrapped <= th_hi_rad + eps
}

fn resolve_radial_ticks<'a>(
    pm: &PolarMapper,
    ax: &AxesSpec,
    supplied_major: &'a [Tick],
) -> Cow<'a, [Tick]> {
    if pm.r_scale_log
        && ax.config.yticks.is_none()
        && !matches!(ax.config.yscale, ScaleKind::Log { .. })
    {
        Cow::Owned(compute_ticks(pm.r_min, pm.r_max, &ScaleKind::Log { base: 10.0 }, 5).major)
    } else {
        Cow::Borrowed(supplied_major)
    }
}

pub(crate) fn tessellate_axes_polar(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let polar = &ax.config.polar;
    let pm = PolarMapper::from_axes(pb, al.y_bounds, ax);

    let (th_lo_deg, th_hi_deg, is_full_circle) = match polar.thetalim {
        Some((a, b)) if a.is_finite() && b.is_finite() && (b - a).abs() > 1e-6 => {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let full = (hi - lo) >= 360.0 - 1e-5;
            (lo, hi, full)
        }
        _ => (0.0, 360.0, true),
    };
    let th_lo_rad = th_lo_deg.to_radians();
    let th_hi_rad = th_hi_deg.to_radians();
    let ang_lo = pm.display_angle(th_lo_rad);
    let ang_hi = pm.display_angle(th_hi_rad);

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if is_full_circle && pm.inner_r <= 0.5 {
        push_circle_fill(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.outer_r,
            72,
            color_to_arr(bg, 1.0),
        );
    } else {
        push_polar_sector_fill(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.inner_r,
            pm.outer_r,
            ang_lo,
            ang_hi,
            72,
            color_to_arr(bg, 1.0),
        );
    }

    let r_ticks = resolve_radial_ticks(&pm, ax, &al.y_ticks.major);

    // Circular/sector grid rings + radial spokes
    let show_grid = ax.config.grid_x.unwrap_or(true) || ax.config.grid_y.unwrap_or(true);
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.15));
    let grid_lw = theme.grid_linewidth.max(0.5);
    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(45.0);
    let spoke_k_min = (th_lo_deg / step_deg).ceil() as i32;
    let spoke_k_max = (th_hi_deg / step_deg).floor() as i32;

    if show_grid {
        let mut rings: Vec<f64> = r_ticks
            .iter()
            .filter_map(|t| {
                if t.value > pm.r_min + 1e-12 && t.value <= pm.r_max + 1e-9 {
                    Some(t.value)
                } else {
                    None
                }
            })
            .collect();
        if rings.is_empty() {
            let vis_span = if pm.r_scale_log {
                (pm.r_max.max(pm.r_min * (1.0 + 1e-9)).ln() - pm.r_min.ln()).max(1e-12)
            } else {
                (pm.r_max - pm.r_min).max(1e-12)
            };
            for k in 1..=4 {
                let frac = k as f64 / 4.0;
                let rv = if pm.r_scale_log {
                    (pm.r_min.ln() + vis_span * frac).exp()
                } else {
                    pm.r_min + vis_span * frac
                };
                rings.push(rv);
            }
        }
        for &rv in &rings {
            if rv < pm.r_min - 1e-9 || rv > pm.r_max + 1e-9 {
                continue;
            }
            if let Some(rr) = pm.r_to_px(rv)
                && rr > pm.inner_r + 0.5
                && rr < pm.outer_r - 0.5
            {
                if is_full_circle {
                    push_circle_outline(&mut sb.b2, pm.cx, pm.cy, rr, 64, grid_lw, grid_col);
                } else {
                    push_polar_arc(
                        &mut sb.b2, pm.cx, pm.cy, rr, ang_lo, ang_hi, 48, grid_lw, grid_col,
                    );
                }
            }
        }
        for k in spoke_k_min..=spoke_k_max {
            let deg = k as f64 * step_deg;
            if is_full_circle && (deg - th_hi_deg).abs() < 1e-6 {
                continue;
            }
            let ang = pm.display_angle(deg.to_radians());
            let (sa, ca) = ang.sin_cos();
            sb.b2.push_line_segment(
                pm.cx + pm.inner_r * ca,
                pm.cy - pm.inner_r * sa,
                pm.cx + pm.outer_r * ca,
                pm.cy - pm.outer_r * sa,
                grid_lw,
                grid_col,
            );
        }
    }

    // Polar-transformed series sorted by zorder
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let norm = &ax.config.color_norm;

    for idx in order {
        match &ax.series[idx] {
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 {
                    let mut run = Vec::with_capacity(n);
                    for i in 0..n {
                        if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                            if run.len() >= 2 {
                                sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                            }
                            run.clear();
                            continue;
                        }
                        if let Some(p) = pm.map_polar(x[i], y[i]) {
                            run.push(p);
                        } else if run.len() >= 2 {
                            sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                            run.clear();
                        } else {
                            run.clear();
                        }
                    }
                    if run.len() >= 2 {
                        sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                    }
                }
                if *marker != MarkerShape::None && *markersize > 0.0 {
                    let m_fill = markerfacecolor.unwrap_or(*color);
                    let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
                    let m_ew = match (m_edge, *markeredgewidth) {
                        (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
                        (Some(_), _) => sb.theme.patch_linewidth.max(0.8),
                        (None, _) => 0.0,
                    };
                    if sb.options.instanced_markers
                        && let Some(shape_id) = marker_shape_id(*marker)
                    {
                        let inst_start = sb.marker_instances.len() as u32;
                        let raw_fill = color_to_arr(m_fill, *alpha);
                        let edge = m_edge
                            .map(|ec| color_to_arr(ec, *alpha))
                            .unwrap_or([0.0; 4]);
                        let fill = if marker.is_stroke_only() && edge[3] > 0.0 {
                            edge
                        } else {
                            raw_fill
                        };
                        let rad = (0.5 * *markersize) as f32;
                        for i in 0..n {
                            if (is_full_circle || theta_in_sector(x[i], th_lo_rad, th_hi_rad))
                                && let Some((px, py)) = pm.map_polar(x[i], y[i])
                            {
                                sb.marker_instances.push(MarkerInstance {
                                    cx: px as f32,
                                    cy: py as f32,
                                    radius: rad,
                                    shape_id,
                                    fill_color: fill,
                                    edge_color: edge,
                                    edge_width: m_ew as f32,
                                });
                            }
                        }
                        let inst_end = sb.marker_instances.len() as u32;
                        sb.push_marker_instances(Some(pb), inst_start, inst_end);
                    } else {
                        for i in 0..n {
                            if (is_full_circle || theta_in_sector(x[i], th_lo_rad, th_hi_rad))
                                && let Some((px, py)) = pm.map_polar(x[i], y[i])
                            {
                                sb.b2.push_marker(
                                    *marker,
                                    px,
                                    py,
                                    *markersize,
                                    m_fill,
                                    m_edge,
                                    m_ew,
                                    *alpha,
                                );
                            }
                        }
                    }
                }
            }
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                if *marker == MarkerShape::None {
                    continue;
                }
                let n = x.len().min(y.len());
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let cmap = resolve_cmap(
                        sb.spec,
                        colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                    );
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                if sb.options.instanced_markers
                    && let Some(shape_id) = marker_shape_id(*marker)
                {
                    let inst_start = sb.marker_instances.len() as u32;
                    let explicit_ec = edgecolor
                        .map(|ec| color_to_arr(ec, *alpha))
                        .filter(|arr| arr[3] > 0.0);
                    let ec_arr = explicit_ec
                        .filter(|_| edgewidth.is_finite() && *edgewidth > 0.0)
                        .unwrap_or([0.0; 4]);
                    let ew = if ec_arr[3] > 0.0 {
                        *edgewidth as f32
                    } else {
                        0.0
                    };
                    for i in 0..n {
                        if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                            continue;
                        }
                        let Some((px, py)) = pm.map_polar(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        let raw_fill = color_to_arr(pt_col, *alpha);
                        let eff_fill = if marker.is_stroke_only()
                            && let Some(ec) = explicit_ec
                        {
                            ec
                        } else {
                            raw_fill
                        };
                        sb.marker_instances.push(MarkerInstance {
                            cx: px as f32,
                            cy: py as f32,
                            radius: (0.5 * area.sqrt()) as f32,
                            shape_id,
                            fill_color: eff_fill,
                            edge_color: ec_arr,
                            edge_width: ew,
                        });
                    }
                    let inst_end = sb.marker_instances.len() as u32;
                    sb.push_marker_instances(Some(pb), inst_start, inst_end);
                } else {
                    for i in 0..n {
                        if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                            continue;
                        }
                        let Some((px, py)) = pm.map_polar(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        sb.b2.push_marker(
                            *marker,
                            px,
                            py,
                            area.sqrt(),
                            pt_col,
                            *edgecolor,
                            *edgewidth,
                            *alpha,
                        );
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                color,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                let fill_col = color_to_arr(*color, *alpha);
                let edge_col = edgecolor.map(|ec| color_to_arr(ec, *alpha));
                for i in 0..n {
                    let th = positions[i];
                    let h = heights[i];
                    let b = bottoms
                        .as_deref()
                        .and_then(|bs| bs.get(i).copied())
                        .unwrap_or(0.0);
                    if !th.is_finite() || !h.is_finite() || !b.is_finite() {
                        continue;
                    }
                    if !is_full_circle && !theta_in_sector(th, th_lo_rad, th_hi_rad) {
                        continue;
                    }
                    let Some(r0) = pm.r_to_px(b) else { continue };
                    let Some(r1) = pm.r_to_px(b + h) else {
                        continue;
                    };
                    let r_in = r0.min(r1).max(pm.inner_r);
                    let r_out = r0.max(r1).max(pm.inner_r);
                    if r_out <= r_in {
                        continue;
                    }
                    let segs = ((2.0 * half_w / 0.08).ceil() as usize).clamp(4, 32);
                    let mut outer_pts = Vec::with_capacity(segs + 1);
                    let mut inner_pts = Vec::with_capacity(segs + 1);
                    for s in 0..=segs {
                        let a = pm.display_angle(
                            (th - half_w) + (2.0 * half_w) * (s as f64 / segs as f64),
                        );
                        let (sa, ca) = a.sin_cos();
                        inner_pts.push((pm.cx + r_in * ca, pm.cy - r_in * sa));
                        outer_pts.push((pm.cx + r_out * ca, pm.cy - r_out * sa));
                    }
                    for s in 0..segs {
                        sb.b2.push_quad(
                            inner_pts[s],
                            outer_pts[s],
                            outer_pts[s + 1],
                            inner_pts[s + 1],
                            fill_col,
                        );
                    }
                    if let Some(ec) = edge_col
                        && *edgewidth > 0.0
                    {
                        let mut outline = Vec::with_capacity(segs * 2 + 3);
                        outline.extend_from_slice(&outer_pts);
                        outline.extend(inner_pts.iter().rev().copied());
                        outline.push(outer_pts[0]);
                        sb.b2.push_solid_polyline(&outline, *edgewidth, ec);
                    }
                }
            }
            SeriesSpec::FillBetween {
                x,
                y1,
                y2,
                color,
                alpha,
                edgecolor,
                edgewidth,
                ..
            } => {
                let n = x.len().min(y1.len()).min(y2.len());
                let fill_col = color_to_arr(*color, *alpha);
                let edge_col = edgecolor.map(|ec| color_to_arr(ec, *alpha));
                let mut p1_run = Vec::with_capacity(n);
                let mut p2_run = Vec::with_capacity(n);
                for i in 0..n {
                    if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                        continue;
                    }
                    if let (Some(a), Some(b)) =
                        (pm.map_polar(x[i], y1[i]), pm.map_polar(x[i], y2[i]))
                    {
                        p1_run.push(a);
                        p2_run.push(b);
                    }
                }
                if p1_run.len() >= 2 {
                    if fill_col[3] > 0.0 {
                        for i in 0..(p1_run.len() - 1) {
                            sb.b2.push_quad(
                                p1_run[i],
                                p1_run[i + 1],
                                p2_run[i + 1],
                                p2_run[i],
                                fill_col,
                            );
                        }
                    }
                    if let Some(ec) = edge_col
                        && *edgewidth > 0.0
                        && ec[3] > 0.0
                    {
                        sb.b2.push_solid_polyline(&p1_run, *edgewidth, ec);
                        sb.b2.push_solid_polyline(&p2_run, *edgewidth, ec);
                    }
                }
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                xerr,
                yerr,
                color,
                linewidth,
                capsize,
                marker,
                markersize,
                alpha,
                ..
            } => {
                tessellate_polar_errorbar(
                    sb,
                    pb,
                    x,
                    y,
                    xerr.as_deref(),
                    yerr.as_deref(),
                    *color,
                    *linewidth,
                    *capsize,
                    *marker,
                    *markersize,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                );
            }
            SeriesSpec::Stem {
                x,
                y,
                baseline,
                line_color,
                marker_color,
                linewidth,
                markersize,
                alpha,
                ..
            } => {
                tessellate_polar_stem(
                    sb,
                    pb,
                    x,
                    y,
                    *baseline,
                    *line_color,
                    *marker_color,
                    *linewidth,
                    *markersize,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                    ang_lo,
                    ang_hi,
                );
            }
            SeriesSpec::Contour {
                x,
                y,
                z,
                nrows,
                ncols,
                levels,
                filled,
                extend,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_polar_contour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    levels,
                    *filled,
                    *extend,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                );
            }
            SeriesSpec::Quiver {
                x,
                y,
                u,
                v,
                color,
                scale,
                linewidth,
                head_length,
                head_width,
                alpha,
                ..
            } => {
                tessellate_polar_quiver(
                    &mut sb.b2,
                    x,
                    y,
                    u,
                    v,
                    *color,
                    *scale,
                    *linewidth,
                    *head_length,
                    *head_width,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                );
            }
            _ => {}
        }
    }
    sb.flush_2d();

    // Unclipped outer circular/sector spine, inner annular ring, radial borders & labels
    sb.begin_2d(None);
    let polar_accent = ax.config.x_color.or(ax.config.y_color);
    let edge_col = color_to_arr(polar_accent.unwrap_or(theme.axes_edgecolor), 1.0);
    let theta_tick_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let r_tick_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let theta_lbl_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.label_color);
    let r_lbl_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.label_color);
    if is_full_circle {
        push_circle_outline(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.outer_r,
            72,
            theme.axes_linewidth,
            edge_col,
        );
        if pm.inner_r > 0.5 {
            push_circle_outline(
                &mut sb.b2,
                pm.cx,
                pm.cy,
                pm.inner_r,
                64,
                theme.axes_linewidth,
                edge_col,
            );
        }
    } else {
        push_polar_arc(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.outer_r,
            ang_lo,
            ang_hi,
            72,
            theme.axes_linewidth,
            edge_col,
        );
        if pm.inner_r > 0.5 {
            push_polar_arc(
                &mut sb.b2,
                pm.cx,
                pm.cy,
                pm.inner_r,
                ang_lo,
                ang_hi,
                64,
                theme.axes_linewidth,
                edge_col,
            );
        }
        if polar.show_r_border {
            for &ang in &[ang_lo, ang_hi] {
                let (sa, ca) = ang.sin_cos();
                sb.b2.push_line_segment(
                    pm.cx + pm.inner_r * ca,
                    pm.cy - pm.inner_r * sa,
                    pm.cx + pm.outer_r * ca,
                    pm.cy - pm.outer_r * sa,
                    theme.axes_linewidth,
                    edge_col,
                );
            }
        }
    }

    let lbl_r = pm.outer_r + theme.tick_major_pad + 3.5;
    for k in spoke_k_min..=spoke_k_max {
        let deg = k as f64 * step_deg;
        if is_full_circle && (deg - th_hi_deg).abs() < 1e-6 {
            continue;
        }
        let ang = pm.display_angle(deg.to_radians());
        let (sa, ca) = ang.sin_cos();
        let align = if ca > 0.3 {
            TextAlign::Left
        } else if ca < -0.3 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        let text = if (deg - deg.round()).abs() < 1e-6 {
            format!("{}°", deg.round() as i64)
        } else {
            format!("{deg:.1}°")
        };
        sb.labels.push(TextLabel {
            text,
            x_pt: pm.cx + lbl_r * ca,
            y_pt: pm.cy - lbl_r * sa,
            font_size_pt: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theta_tick_col,
            align,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }

    // Radial tick labels: for partial sectors (< 360°), place cleanly outside the start
    // boundary spoke into the open cutout (matching UltraPlot); for full circles, use r_label_pos_deg.
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let r_label_pos = if !is_full_circle {
        th_lo_deg
    } else if polar.r_label_pos_deg.is_finite() {
        polar.r_label_pos_deg
    } else {
        22.5
    };
    let r_label_ang = pm.display_angle(r_label_pos.to_radians());
    let (rsa, rca) = r_label_ang.sin_cos();
    let (ext_nx, ext_ny, r_align) = if !is_full_circle {
        let nx = dir_sign * rsa;
        let ny = dir_sign * rca;
        let al = if nx < -0.3 {
            TextAlign::Right
        } else if nx > 0.3 {
            TextAlign::Left
        } else {
            TextAlign::Center
        };
        (nx, ny, al)
    } else {
        (0.0, 0.0, TextAlign::Center)
    };
    let ext_pad = if !is_full_circle { 5.5 } else { 0.0 };
    let r_fs = (theme.tick_label_size * 0.92).max(6.5);
    let min_dr_px = if pm.outer_r < 55.0 { r_fs * 1.4 } else { 0.0 };
    let near_spoke =
        is_full_circle && ((r_label_pos / step_deg).round() * step_deg - r_label_pos).abs() < 10.0;
    let min_rr = if pm.inner_r > 0.5 {
        pm.inner_r - 0.5
    } else {
        4.0
    };
    let max_rr = if near_spoke {
        pm.outer_r - 2.0
    } else {
        pm.outer_r + 0.5
    };
    let mut last_r_px: Option<f64> = None;
    for t in r_ticks.iter() {
        if t.label.is_empty() || t.value < pm.r_min - 1e-9 || t.value > pm.r_max + 1e-9 {
            continue;
        }
        let Some(rr) = pm.r_to_px(t.value) else {
            continue;
        };
        if rr < min_rr || rr > max_rr {
            continue;
        }
        if let Some(prev_rr) = last_r_px
            && min_dr_px > 0.0
            && (rr - prev_rr).abs() < min_dr_px
        {
            continue;
        }
        last_r_px = Some(rr);
        sb.labels.push(TextLabel {
            text: t.label.clone(),
            x_pt: pm.cx + rr * rca + ext_nx * ext_pad,
            y_pt: pm.cy - rr * rsa + ext_ny * ext_pad,
            font_size_pt: r_fs,
            weight: FontWeight::Normal,
            color: r_tick_col,
            align: r_align,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }

    // Optional theta_label at top/outer arc and r_label along radial axis
    if let Some(tl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sb.labels.push(TextLabel {
            text: tl.to_string(),
            x_pt: pm.cx,
            y_pt: (pm.cy - pm.outer_r - theme.tick_major_pad - theme.tick_label_size - 7.0)
                .max(pb.y + 4.0),
            font_size_pt: theme.label_size,
            weight: FontWeight::Normal,
            color: theta_lbl_col,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }
    if let Some(rl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let r_mid = 0.5 * (pm.inner_r + pm.outer_r);
        let perp_off = (theme.tick_label_size * 0.8 + 5.0).max(10.0);
        let rot = if rca >= 0.0 {
            -r_label_ang.to_degrees()
        } else {
            180.0 - r_label_ang.to_degrees()
        };
        sb.labels.push(TextLabel {
            text: rl.to_string(),
            x_pt: pm.cx + r_mid * rca - perp_off * rsa,
            y_pt: pm.cy - r_mid * rsa - perp_off * rca,
            font_size_pt: theme.label_size,
            weight: FontWeight::Normal,
            color: r_lbl_col,
            align: TextAlign::Center,
            rotation_deg: rot,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }
    sb.flush_2d();

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_errorbar(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    theta: &[f64],
    r: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    color: Color,
    linewidth: f64,
    capsize: f64,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
) {
    let n = theta.len().min(r.len());
    if n == 0 {
        return;
    }
    let lcol = color_to_arr(color, alpha);
    let lw = if linewidth.is_finite() {
        linewidth.max(0.8)
    } else {
        1.0
    };
    let cap = if capsize.is_finite() {
        capsize.max(0.0)
    } else {
        0.0
    };

    // Optional connecting data line
    if linewidth.is_finite() && linewidth > 0.0 && lcol[3] > 0.0 {
        let mut run = Vec::with_capacity(n);
        for i in 0..n {
            if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
                if run.len() >= 2 {
                    sb.b2.push_solid_polyline(&run, linewidth, lcol);
                }
                run.clear();
                continue;
            }
            if let Some(p) = pm.map_polar(theta[i], r[i]) {
                run.push(p);
            } else {
                if run.len() >= 2 {
                    sb.b2.push_solid_polyline(&run, linewidth, lcol);
                }
                run.clear();
            }
        }
        if run.len() >= 2 {
            sb.b2.push_solid_polyline(&run, linewidth, lcol);
        }
    }

    if lcol[3] > 0.0 {
        for i in 0..n {
            if !theta[i].is_finite() || !r[i].is_finite() {
                continue;
            }
            if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
                continue;
            }
            if pm.map_polar(theta[i], r[i]).is_none() {
                continue;
            }
            let ang = pm.display_angle(theta[i]);
            let (sa, ca) = ang.sin_cos();
            let et_x = pm.theta_dir * -sa;
            let et_y = pm.theta_dir * -ca;

            // Radial error whiskers (yerr) along constant theta with perpendicular caps
            if let Some(ye) = yerr
                && let Some(&err) = ye.get(i)
                && err.is_finite()
                && err >= 0.0
            {
                let p_lo = pm
                    .map_polar(theta[i], r[i] - err)
                    .or_else(|| pm.map_polar(theta[i], pm.r_min));
                let p_hi = pm.map_polar(theta[i], r[i] + err);
                if let (Some((x0, y0)), Some((x1, y1))) = (p_lo, p_hi) {
                    sb.b2.push_line_segment(x0, y0, x1, y1, lw, lcol);
                    if cap > 0.0 {
                        sb.b2.push_line_segment(
                            x0 - cap * et_x,
                            y0 - cap * et_y,
                            x0 + cap * et_x,
                            y0 + cap * et_y,
                            lw,
                            lcol,
                        );
                        sb.b2.push_line_segment(
                            x1 - cap * et_x,
                            y1 - cap * et_y,
                            x1 + cap * et_x,
                            y1 + cap * et_y,
                            lw,
                            lcol,
                        );
                    }
                }
            }

            // Angular error arcs (xerr) at constant r with radial caps
            if let Some(xe) = xerr
                && let Some(&err) = xe.get(i)
                && err.is_finite()
                && err > 0.0
                && let Some(pr) = pm.r_to_px(r[i])
                && pr > 0.25
                && pr >= pm.inner_r - 1e-6
            {
                let sa0 = pm.display_angle(theta[i] - err);
                let sa1 = pm.display_angle(theta[i] + err);
                let (ta, tb) = if sa0 <= sa1 { (sa0, sa1) } else { (sa1, sa0) };
                let sweep = (tb - ta).abs();
                if sweep >= TAU - 2e-4 {
                    push_circle_outline(&mut sb.b2, pm.cx, pm.cy, pr, 64, lw, lcol);
                } else {
                    let segs = ((sweep / 0.1).ceil() as usize).clamp(4, 64);
                    push_polar_arc(&mut sb.b2, pm.cx, pm.cy, pr, ta, tb, segs, lw, lcol);
                    if cap > 0.0 {
                        let (sta, cta) = ta.sin_cos();
                        let (stb, ctb) = tb.sin_cos();
                        let (x0, y0) = (pm.cx + pr * cta, pm.cy - pr * sta);
                        let (x1, y1) = (pm.cx + pr * ctb, pm.cy - pr * stb);
                        let (er0_x, er0_y) = (cta, -sta);
                        let (er1_x, er1_y) = (ctb, -stb);
                        sb.b2.push_line_segment(
                            x0 - cap * er0_x,
                            y0 - cap * er0_y,
                            x0 + cap * er0_x,
                            y0 + cap * er0_y,
                            lw,
                            lcol,
                        );
                        sb.b2.push_line_segment(
                            x1 - cap * er1_x,
                            y1 - cap * er1_y,
                            x1 + cap * er1_x,
                            y1 + cap * er1_y,
                            lw,
                            lcol,
                        );
                    }
                }
            }
        }
    }

    if marker != MarkerShape::None && markersize.is_finite() && markersize > 0.0 {
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let fill = color_to_arr(color, alpha);
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
                    sb.marker_instances.push(MarkerInstance {
                        cx: px as f32,
                        cy: py as f32,
                        radius: rad,
                        shape_id,
                        fill_color: fill,
                        edge_color: [0.0; 4],
                        edge_width: 0.0,
                    });
                }
            }
            let inst_end = sb.marker_instances.len() as u32;
            sb.push_marker_instances(Some(pb), inst_start, inst_end);
        } else {
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
                    sb.b2
                        .push_marker(marker, px, py, markersize, color, None, 0.0, alpha);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_stem(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    theta: &[f64],
    r: &[f64],
    baseline: f64,
    line_color: Color,
    marker_color: Color,
    linewidth: f64,
    markersize: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
    ang_lo: f64,
    ang_hi: f64,
) {
    let n = theta.len().min(r.len());
    if n == 0 {
        return;
    }
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        1.0
    };
    let lcol = color_to_arr(line_color, alpha);

    let base_r = if baseline.is_finite() && pm.map_polar(0.0, baseline).is_some() {
        baseline
    } else {
        pm.r_min
    };

    // Baseline circle or sector arc when baseline lies outside the pole
    if let Some(pr_base) = pm.r_to_px(base_r)
        && pr_base > 0.5
    {
        let base_col = color_to_arr(line_color, (alpha * 0.75).clamp(0.0, 1.0));
        let base_lw = (lw * 0.85).max(0.5);
        if base_col[3] > 0.0 {
            if is_full_circle {
                push_circle_outline(&mut sb.b2, pm.cx, pm.cy, pr_base, 64, base_lw, base_col);
            } else {
                push_polar_arc(
                    &mut sb.b2, pm.cx, pm.cy, pr_base, ang_lo, ang_hi, 48, base_lw, base_col,
                );
            }
        }
    }

    // Radial stems
    if lcol[3] > 0.0 {
        for i in 0..n {
            if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
                continue;
            }
            let Some((px, py)) = pm.map_polar(theta[i], r[i]) else {
                continue;
            };
            let Some((bx, by)) = pm.map_polar(theta[i], base_r) else {
                continue;
            };
            sb.b2.push_line_segment(bx, by, px, py, lw, lcol);
        }
    }

    // Tip markers
    if markersize.is_finite() && markersize > 0.0 {
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(MarkerShape::Circle)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let fill = color_to_arr(marker_color, alpha);
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
                    sb.marker_instances.push(MarkerInstance {
                        cx: px as f32,
                        cy: py as f32,
                        radius: rad,
                        shape_id,
                        fill_color: fill,
                        edge_color: [0.0; 4],
                        edge_width: 0.0,
                    });
                }
            }
            let inst_end = sb.marker_instances.len() as u32;
            sb.push_marker_instances(Some(pb), inst_start, inst_end);
        } else {
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
                    sb.b2.push_marker(
                        MarkerShape::Circle,
                        px,
                        py,
                        markersize,
                        marker_color,
                        None,
                        0.0,
                        alpha,
                    );
                }
            }
        }
    }
}

fn append_polar_subdivided_edge(
    pts_out: &mut Vec<(f64, f64)>,
    a: (f64, f64),
    b: (f64, f64),
    pm: &PolarMapper,
) -> bool {
    let dtheta = (b.0 - a.0).abs();
    let steps = ((dtheta / 0.15).ceil() as usize).clamp(1, 16);
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let th = a.0 + t * (b.0 - a.0);
        let rv = a.1 + t * (b.1 - a.1);
        if let Some(mp) = pm.map_polar(th, rv) {
            pts_out.push(mp);
        } else {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_contour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    theta: &[f64],
    r: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
) {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let is_1d = theta.len() == ncols && r.len() == nrows;
    let is_2d = theta.len() == z.len() && r.len() == z.len();
    if !is_1d && !is_2d {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_inner = resolved.len().saturating_sub(1);
        if n_inner == 0 {
            return;
        }
        let first = resolved[0];
        let last = resolved[n_inner];
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let span_pad = (zmax - zmin).abs().max((last - first).abs()).max(1.0) * 1e3 + 1e6;
        let lo_sentinel = zmin.min(first) - span_pad;
        let hi_sentinel = zmax.max(last) + span_pad;

        let mut bands: Vec<(f64, f64, [f32; 4])> =
            Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
        if extend_min {
            bands.push((
                lo_sentinel,
                first,
                color_to_arr(cmap.sample(0.0), eff_alpha),
            ));
        }
        for b in 0..n_inner {
            let blo = resolved[b];
            let bhi = resolved[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = color_to_arr(cmap.sample(norm.normalize(mid, lo, hi)), eff_alpha);
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, hi_sentinel, color_to_arr(cmap.sample(1.0), eff_alpha)));
        }
        let last_band_idx = bands.len() - 1;

        let get_pt = |row: usize, col: usize| -> ([f64; 2], f64) {
            let idx = row * ncols + col;
            let v = z[idx];
            if is_1d {
                ([theta[col], r[row]], v)
            } else {
                ([theta[idx], r[idx]], v)
            }
        };

        let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
        let mut mapped = Vec::with_capacity(32);

        for row in 0..(nrows - 1) {
            for col in 0..(ncols - 1) {
                let (p0, v0) = get_pt(row, col);
                let (p1, v1) = get_pt(row, col + 1);
                let (p2, v2) = get_pt(row + 1, col + 1);
                let (p3, v3) = get_pt(row + 1, col);
                if !v0.is_finite()
                    || !v1.is_finite()
                    || !v2.is_finite()
                    || !v3.is_finite()
                    || !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                    || !p2[0].is_finite()
                    || !p2[1].is_finite()
                    || !p3[0].is_finite()
                    || !p3[1].is_finite()
                {
                    continue;
                }
                if !is_full_circle
                    && !theta_in_sector(p0[0], th_lo_rad, th_hi_rad)
                    && !theta_in_sector(p1[0], th_lo_rad, th_hi_rad)
                    && !theta_in_sector(p2[0], th_lo_rad, th_hi_rad)
                    && !theta_in_sector(p3[0], th_lo_rad, th_hi_rad)
                {
                    continue;
                }

                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    for (b, &(blo, bhi, band_col)) in bands.iter().enumerate() {
                        if band_col[3] <= 0.0 {
                            continue;
                        }
                        if extend_min && b == 0 {
                            if tmin >= first {
                                continue;
                            }
                        } else if extend_max && b == last_band_idx {
                            if tmax <= last {
                                continue;
                            }
                        } else if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_buf);
                        if count < 3 {
                            continue;
                        }
                        mapped.clear();
                        let Some(first_pt) = pm.map_polar(poly_buf[0].0, poly_buf[0].1) else {
                            continue;
                        };
                        mapped.push(first_pt);
                        let mut all_ok = true;
                        for k in 0..count {
                            let a = poly_buf[k];
                            let b_pt = poly_buf[(k + 1) % count];
                            if !append_polar_subdivided_edge(&mut mapped, a, b_pt, pm) {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && mapped.len() >= 3 {
                            push_polygon_ear_clip(b2, &mapped, band_col);
                        }
                    }
                }
            }
        }
    } else {
        let contour_levels = compute_contours(theta, r, z, nrows, ncols, &resolved);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let mut run = Vec::new();
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), eff_alpha);
            if col[3] <= 0.0 {
                continue;
            }
            let ls = if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            for poly in &cl.polylines {
                if poly.len() < 2 {
                    continue;
                }
                run.clear();
                let mut prev_raw: Option<(f64, f64)> = None;
                for &[th, rv] in poly {
                    if !is_full_circle && !theta_in_sector(th, th_lo_rad, th_hi_rad) {
                        if run.len() >= 2 {
                            b2.push_polyline(&run, lw, ls, col);
                        }
                        run.clear();
                        prev_raw = None;
                        continue;
                    }
                    if let Some(mp) = pm.map_polar(th, rv) {
                        if let Some((pth, prv)) = prev_raw {
                            let steps = (((th - pth).abs() / 0.15).ceil() as usize).clamp(1, 16);
                            for s in 1..=steps {
                                let t = s as f64 / steps as f64;
                                if let Some(sp) =
                                    pm.map_polar(pth + t * (th - pth), prv + t * (rv - prv))
                                {
                                    run.push(sp);
                                }
                            }
                        } else {
                            run.push(mp);
                        }
                        prev_raw = Some((th, rv));
                    } else {
                        if run.len() >= 2 {
                            b2.push_polyline(&run, lw, ls, col);
                        }
                        run.clear();
                        prev_raw = None;
                    }
                }
                if run.len() >= 2 {
                    b2.push_polyline(&run, lw, ls, col);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_quiver(
    b2: &mut MeshBuilder2D,
    theta: &[f64],
    r: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
) {
    let n = theta.len().min(r.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt = ((2.0 * pm.outer_r) / ((n as f64).sqrt().max(2.0) * 1.4)).clamp(10.0, 26.0);
    let lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        1.0
    };
    let r_span = (pm.r_max - pm.r_origin).abs().max(1e-12);
    let r_px_per_unit = pm.outer_r / r_span;

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
            continue;
        }
        let Some((px, py)) = pm.map_polar(theta[i], r[i]) else {
            continue;
        };

        let ang = pm.display_angle(theta[i]);
        let (sa, ca) = ang.sin_cos();
        let er = (ca, -sa);
        let et = (pm.theta_dir * -sa, pm.theta_dir * -ca);

        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some((ex, ey)) = pm.map_polar(theta[i] + u[i] * s, r[i] + v[i] * s)
                && (ex - px).hypot(ey - py) > 1e-3
            {
                (ex, ey)
            } else {
                let factor = s * r_px_per_unit;
                (
                    px + (u[i] * et.0 + v[i] * er.0) * factor,
                    py + (u[i] * et.1 + v[i] * er.1) * factor,
                )
            }
        } else {
            let factor = target_max_pt / max_mag;
            (
                px + (u[i] * et.0 + v[i] * er.0) * factor,
                py + (u[i] * et.1 + v[i] * er.1) * factor,
            )
        };

        push_arrow_2d(b2, px, py, tx, ty, lw, head_length, head_width, col);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_radial_ticks_borrows_supplied_ticks_and_generates_log_fallback() {
        let supplied = vec![
            Tick {
                value: 1.0,
                label: "1".to_string(),
                is_major: true,
            },
            Tick {
                value: 2.0,
                label: "2".to_string(),
                is_major: true,
            },
            Tick {
                value: 5.0,
                label: "5".to_string(),
                is_major: true,
            },
        ];
        let pb = Rect::new(0.0, 0.0, 200.0, 200.0);

        // Linear polar axes borrow supplied major ticks without cloning.
        let mut ax_lin = FigureSpec::subplots(1, 1).axes.remove(0);
        let pm_lin = PolarMapper::from_axes(pb, (0.0, 5.0), &ax_lin);
        let ticks_lin = resolve_radial_ticks(&pm_lin, &ax_lin, &supplied);
        assert!(matches!(ticks_lin, Cow::Borrowed(_)));
        assert_eq!(ticks_lin.as_ref(), supplied.as_slice());

        // Polar log mode without explicit yticks or ScaleKind::Log generates owned log ticks.
        ax_lin.config.polar.r_scale_log = true;
        let pm_log = PolarMapper::from_axes(pb, (1.0, 100.0), &ax_lin);
        let ticks_log = resolve_radial_ticks(&pm_log, &ax_lin, &supplied);
        assert!(matches!(ticks_log, Cow::Owned(_)));
        assert!(!ticks_log.is_empty());

        // Explicit yticks keep borrowing supplied major ticks even under r_scale_log.
        ax_lin.config.yticks = Some(vec![1.0, 10.0, 100.0]);
        let ticks_explicit = resolve_radial_ticks(&pm_log, &ax_lin, &supplied);
        assert!(matches!(ticks_explicit, Cow::Borrowed(_)));
        assert_eq!(ticks_explicit.as_ref(), supplied.as_slice());

        // ScaleKind::Log on yscale also borrows supplied major ticks.
        ax_lin.config.yticks = None;
        ax_lin.config.yscale = ScaleKind::Log { base: 10.0 };
        let ticks_yscale_log = resolve_radial_ticks(&pm_log, &ax_lin, &supplied);
        assert!(matches!(ticks_yscale_log, Cow::Borrowed(_)));
        assert_eq!(ticks_yscale_log.as_ref(), supplied.as_slice());
    }
}
