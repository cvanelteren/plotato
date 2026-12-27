//! Taylor diagram geometry, coordinate mapping, clipping, and GPU tessellation.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use plotato_core::{AxesSpec, ScaleKind, SeriesSpec, compute_ticks};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, TextAlign, estimate_text_size};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax,
    series_zorder,
};
use crate::tessellate_v2::{
    tessellate_patches_2d, tessellate_reference_patches_2d, tessellate_shape_patches_2d,
};
use crate::text::TextLabel;

/// Compute Taylor diagram origin `(cx, cy)` and radius `outer_r` in canvas points inside `plot_box`.
pub fn taylor_circle_geometry(plot_box: Rect, quadrant: u8) -> (f64, f64, f64) {
    let pb = plot_box;
    if quadrant == 2 {
        let pad_x = (0.05 * pb.width).clamp(10.0, 18.0);
        let pad_top = (0.07 * pb.height).clamp(10.0, 18.0);
        let pad_bot = (0.07 * pb.height).clamp(10.0, 16.0);
        let avail_w = (pb.width - 2.0 * pad_x).max(10.0);
        let avail_h = (pb.height - pad_top - pad_bot).max(10.0);
        let outer_r = (0.5 * avail_w).min(avail_h);
        let cx = pb.center_x();
        let cy = pb.y + pad_top + outer_r + 0.5 * (avail_h - outer_r);
        (cx, cy, outer_r)
    } else if quadrant >= 3 {
        let pad_x = (0.07 * pb.width).clamp(12.0, 22.0);
        let pad_y = (0.07 * pb.height).clamp(12.0, 22.0);
        let avail_w = (pb.width - 2.0 * pad_x).max(10.0);
        let avail_h = (pb.height - 2.0 * pad_y).max(10.0);
        let outer_r = 0.5 * avail_w.min(avail_h);
        (pb.center_x(), pb.center_y(), outer_r)
    } else {
        let pad_left = (0.095 * pb.width).clamp(18.0, 26.0);
        let pad_right = (0.095 * pb.width).clamp(18.0, 28.0);
        let pad_top = (0.055 * pb.height).clamp(10.0, 15.0);
        let pad_bot = (0.065 * pb.height).clamp(12.0, 18.0);
        let avail_w = (pb.width - pad_left - pad_right).max(10.0);
        let avail_h = (pb.height - pad_top - pad_bot).max(10.0);
        let outer_r = avail_w.min(avail_h);
        let cx = pb.x + pad_left + 0.5 * (avail_w - outer_r);
        let cy = pb.bottom() - pad_bot - 0.5 * (avail_h - outer_r);
        (cx, cy, outer_r)
    }
}

/// Taylor coordinate mapper `(x, y)` in standard-deviation space -> canvas `(px, py)`.
pub(crate) struct TaylorMapper {
    pub cx: f64,
    pub cy: f64,
    pub outer_r: f64,
    pub smax: f64,
    pub quadrant: u8,
}

impl TaylorMapper {
    pub(crate) fn new(plot_box: Rect, y_bounds: (f64, f64), quadrant: u8) -> Self {
        let (cx, cy, outer_r) = taylor_circle_geometry(plot_box, quadrant);
        let smax = y_bounds.1.abs().max(1e-12);
        Self {
            cx,
            cy,
            outer_r,
            smax,
            quadrant,
        }
    }

    #[inline]
    pub(crate) fn map_xy(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() || self.outer_r <= 0.0 {
            return None;
        }
        Some((
            self.cx + (x / self.smax) * self.outer_r,
            self.cy - (y / self.smax) * self.outer_r,
        ))
    }

    #[inline]
    pub(crate) fn contains_data(&self, x: f64, y: f64) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let eps = self.smax * 1e-6;
        match self.quadrant {
            1 => {
                if x < -eps || y < -eps {
                    return false;
                }
            }
            2 => {
                if y < -eps {
                    return false;
                }
            }
            3 if x > eps && y < -eps => {
                return false;
            }
            _ => {}
        }
        x * x + y * y <= (self.smax + eps) * (self.smax + eps)
    }
}

fn clip_segment_to_convex_taylor(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    min_x: Option<f64>,
    max_x: Option<f64>,
    min_y: Option<f64>,
    max_y: Option<f64>,
) -> Option<((f64, f64), (f64, f64))> {
    if !p0.0.is_finite() || !p0.1.is_finite() || !p1.0.is_finite() || !p1.1.is_finite() {
        return None;
    }
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    let eps = smax * 1e-9;

    let clip_bound =
        |v0: f64, dv: f64, bound: f64, keep_ge: bool, t_lo: &mut f64, t_hi: &mut f64| -> bool {
            if dv.abs() < 1e-18 {
                return if keep_ge { v0 >= bound } else { v0 <= bound };
            }
            let t_hit = (bound - v0) / dv;
            if (dv > 0.0) == keep_ge {
                *t_lo = t_lo.max(t_hit);
            } else {
                *t_hi = t_hi.min(t_hit);
            }
            *t_lo <= *t_hi
        };

    if let Some(v) = min_x
        && !clip_bound(p0.0, dx, v, true, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = max_x
        && !clip_bound(p0.0, dx, v, false, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = min_y
        && !clip_bound(p0.1, dy, v, true, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = max_y
        && !clip_bound(p0.1, dy, v, false, &mut t_lo, &mut t_hi)
    {
        return None;
    }

    // Circle clip: |p0 + t * d|^2 <= (smax + eps)^2
    let r_lim = smax + eps;
    let a = dx * dx + dy * dy;
    let b = 2.0 * (p0.0 * dx + p0.1 * dy);
    let c = p0.0 * p0.0 + p0.1 * p0.1 - r_lim * r_lim;
    if a < 1e-18 {
        if c > 0.0 {
            return None;
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let inv2a = 0.5 / a;
        let r0 = (-b - sq) * inv2a;
        let r1 = (-b + sq) * inv2a;
        t_lo = t_lo.max(r0.min(r1));
        t_hi = t_hi.min(r0.max(r1));
        if t_lo > t_hi {
            return None;
        }
    }

    Some((
        (p0.0 + t_lo * dx, p0.1 + t_lo * dy),
        (p0.0 + t_hi * dx, p0.1 + t_hi * dy),
    ))
}

type TaylorSegment = ((f64, f64), (f64, f64));

/// Clip a data-space segment `(p0, p1)` strictly to the Taylor domain for `quadrant` 1..=4.
fn clip_segment_to_taylor_multi(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    quadrant: u8,
) -> ([Option<TaylorSegment>; 2], usize) {
    let eps = smax * 1e-9;
    match quadrant {
        1 => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, Some(-eps), None, Some(-eps), None),
                None,
            ],
            1,
        ),
        2 => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, None, None, Some(-eps), None),
                None,
            ],
            1,
        ),
        3 => {
            let top = clip_segment_to_convex_taylor(p0, p1, smax, None, None, Some(-eps), None);
            let q3 = clip_segment_to_convex_taylor(p0, p1, smax, None, Some(eps), None, Some(eps));
            match (top, q3) {
                (Some(a), Some(b)) => {
                    if (a.1.0 - b.0.0).hypot(a.1.1 - b.0.1) < smax * 1e-6 {
                        ([Some((a.0, b.1)), None], 1)
                    } else if (b.1.0 - a.0.0).hypot(b.1.1 - a.0.1) < smax * 1e-6 {
                        ([Some((b.0, a.1)), None], 1)
                    } else {
                        ([Some(a), Some(b)], 2)
                    }
                }
                (Some(a), None) => ([Some(a), None], 1),
                (None, Some(b)) => ([Some(b), None], 1),
                (None, None) => ([None, None], 0),
            }
        }
        _ => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, None, None, None, None),
                None,
            ],
            1,
        ),
    }
}

fn clip_segment_to_taylor(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    quadrant: u8,
) -> Option<((f64, f64), (f64, f64))> {
    clip_segment_to_taylor_multi(p0, p1, smax, quadrant).0[0]
}

#[allow(clippy::too_many_arguments)]
fn push_taylor_arc(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r_pt: f64,
    theta_start: f64,
    theta_end: f64,
    segs: usize,
    lw: f64,
    linestyle: LineStyle,
    col: [f32; 4],
) {
    if !r_pt.is_finite() || r_pt <= 0.5 || col[3] <= 0.0 || lw <= 0.0 {
        return;
    }
    let segs = segs.max(16);
    let mut pts = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let t = theta_start + (theta_end - theta_start) * (i as f64 / segs as f64);
        let (st, ct) = t.sin_cos();
        pts.push((cx + r_pt * ct, cy - r_pt * st));
    }
    b2.push_polyline(&pts, lw, linestyle, col);
}

#[allow(clippy::too_many_arguments)]
fn push_taylor_marker(
    sb: &mut SceneBuilder<'_>,
    plot_box: Rect,
    marker: MarkerShape,
    px: f64,
    py: f64,
    size: f64,
    fill: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    if marker == MarkerShape::None || size <= 0.0 {
        return;
    }
    if sb.options.instanced_markers
        && let Some(shape_id) = marker_shape_id(marker)
    {
        let inst_start = sb.marker_instances.len() as u32;
        let explicit_ec = edgecolor
            .map(|c| color_to_arr(c, alpha))
            .filter(|arr| arr[3] > 0.0);
        let ec = explicit_ec
            .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
            .unwrap_or([0.0; 4]);
        let ew = if ec[3] > 0.0 { edgewidth as f32 } else { 0.0 };
        let raw_fill = color_to_arr(fill, alpha);
        let eff_fill = if marker.is_stroke_only()
            && let Some(ec_col) = explicit_ec
        {
            ec_col
        } else {
            raw_fill
        };
        sb.marker_instances.push(MarkerInstance {
            cx: px as f32,
            cy: py as f32,
            radius: (0.5 * size) as f32,
            shape_id,
            fill_color: eff_fill,
            edge_color: ec,
            edge_width: ew,
        });
        let inst_end = sb.marker_instances.len() as u32;
        sb.push_marker_instances(Some(plot_box), inst_start, inst_end);
    } else {
        sb.b2
            .push_marker(marker, px, py, size, fill, edgecolor, edgewidth, alpha);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_axes_taylor(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&str>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let eff_smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| al.y_bounds.1.abs().max(1e-12));
    let mut tm = TaylorMapper::new(pb, al.y_bounds, quadrant);
    tm.smax = eff_smax;
    let theta_max = match quadrant {
        1 => FRAC_PI_2,
        2 => PI,
        3 => 1.5 * PI,
        _ => TAU,
    };
    let has_neg_x = quadrant >= 2;
    let arc_segs = if quadrant >= 3 { 128usize } else { 72usize };

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2.push_rect(
        pb.x,
        pb.y,
        pb.width,
        pb.height,
        color_to_arr(theme.figure_facecolor, 1.0),
    );

    // Fill Taylor sector / semicircle / circle background
    let center_v = sb.b2.push_vert(tm.cx, tm.cy, color_to_arr(bg, 1.0));
    let first_v = sb.b2.verts.len() as u32;
    for i in 0..=arc_segs {
        let ang = theta_max * (i as f64 / arc_segs as f64);
        let (sa, ca) = ang.sin_cos();
        sb.b2.push_vert(
            tm.cx + tm.outer_r * ca,
            tm.cy - tm.outer_r * sa,
            color_to_arr(bg, 1.0),
        );
    }
    for i in 0..arc_segs as u32 {
        sb.b2.push_tri(center_v, first_v + i, first_v + i + 1);
    }

    // 1. Concentric standard-deviation arcs (solid subtle grid)
    let raw_std_ticks = if !al.y_ticks.major.is_empty() {
        al.y_ticks.major.clone()
    } else {
        compute_ticks(
            0.0,
            tm.smax,
            &ScaleKind::Linear,
            if quadrant >= 2 { 3 } else { 5 },
        )
        .major
    };
    let std_ticks = if quadrant >= 2 && raw_std_ticks.len() > 4 {
        raw_std_ticks.into_iter().step_by(2).collect()
    } else {
        raw_std_ticks
    };
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.14));
    let grid_lw = theme.grid_linewidth.max(0.5);
    for t in &std_ticks {
        if t.value > 1e-12 && t.value < tm.smax * (1.0 - 1e-6) {
            let r_pt = (t.value / tm.smax) * tm.outer_r;
            push_taylor_arc(
                &mut sb.b2,
                tm.cx,
                tm.cy,
                r_pt,
                0.0,
                theta_max,
                arc_segs,
                grid_lw,
                LineStyle::Solid,
                grid_col,
            );
        }
    }

    // 2. Radial correlation spokes (`corr_ticks` if non-empty, else default POS_CORRS)
    const POS_CORRS: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    let spoke_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.16));
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_len = theme.tick_major_size;
    let tick_pad = theme.tick_major_pad;
    let unit_kind = theta_unit.map(|s| s.trim().to_ascii_lowercase());

    // Build `(theta_rad, corr_value, draw_label)` entries for the active quadrant(s).
    let mut spoke_entries: Vec<(f64, f64, bool)> = Vec::new();
    if !corr_ticks.is_empty() {
        for &raw_c in corr_ticks {
            if !raw_c.is_finite() || !(-1.0..=1.0).contains(&raw_c) {
                continue;
            }
            if quadrant == 1 && raw_c < -1e-9 {
                continue;
            }
            let theta = raw_c.clamp(-1.0, 1.0).acos();
            spoke_entries.push((theta, raw_c, true));
        }
    } else {
        for &c in POS_CORRS {
            spoke_entries.push((c.acos(), c, c > 0.0 || quadrant >= 2));
        }
        if quadrant >= 2 {
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push(((-c).acos(), -c, true));
            }
        }
        if quadrant == 3 {
            // Q3 lower-left quadrant: theta in (PI, 3*PI/2], negative correlations
            for &c in POS_CORRS.iter().skip(1) {
                let theta = TAU - (-c).acos();
                spoke_entries.push((theta, -c, true));
            }
        } else if quadrant == 4 {
            // Q4 lower half: theta in (PI, 2*PI)
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push((TAU - (-c).acos(), -c, true));
                spoke_entries.push((TAU - c.acos(), c, true));
            }
            spoke_entries.push((1.5 * PI, 0.0, true));
        }
    }

    let format_corr_tick = |theta: f64, c: f64| -> String {
        match unit_kind.as_deref() {
            Some("deg") => format!("{:.0}°", theta.to_degrees()),
            Some("rad") => format!("{theta:.2}"),
            _ => {
                if c.abs() < 1e-9 {
                    "0.0".to_string()
                } else if (c * 100.0 - (c * 100.0).round()).abs() < 1e-6
                    && (c * 10.0 - (c * 10.0).round()).abs() > 1e-6
                {
                    format!("{c:.2}")
                } else {
                    format!("{c:.1}")
                }
            }
        }
    };

    for &(theta, c, draw_label) in &spoke_entries {
        let (st, ct) = theta.sin_cos();
        let ex = tm.cx + tm.outer_r * ct;
        let ey = tm.cy - tm.outer_r * st;
        let on_spine = (theta).abs() < 1e-6
            || (quadrant == 1 && (theta - FRAC_PI_2).abs() < 1e-6)
            || (quadrant >= 2 && (theta - PI).abs() < 1e-6)
            || (quadrant == 3 && (theta - 1.5 * PI).abs() < 1e-6);
        if !on_spine {
            sb.b2.push_polyline(
                &[(tm.cx, tm.cy), (ex, ey)],
                grid_lw,
                LineStyle::Dotted,
                spoke_col,
            );
        }
        // Outer arc correlation tick mark
        let tx_out = tm.cx + (tm.outer_r + tick_len) * ct;
        let ty_out = tm.cy - (tm.outer_r + tick_len) * st;
        sb.b2
            .push_line_segment(ex, ey, tx_out, ty_out, theme.tick_major_width, tick_col);

        if draw_label {
            let lbl = format_corr_tick(theta, c);
            let (_, th) = estimate_text_size(&lbl, theme.tick_label_size, false);
            let r_lbl = tm.outer_r + tick_len + tick_pad + 2.0;
            let lx = tm.cx + r_lbl * ct;
            let mut ly = tm.cy - r_lbl * st;
            let align = if ct > 0.25 {
                TextAlign::Left
            } else if ct < -0.25 {
                TextAlign::Right
            } else {
                if st >= 0.0 {
                    ly -= 0.45 * th;
                } else {
                    ly += 0.45 * th;
                }
                TextAlign::Center
            };
            sb.labels.push(TextLabel {
                text: lbl,
                x_pt: lx,
                y_pt: ly,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    // Optional correlation arc title (`corr_label`) — placed at 45° shoulder so it never collides with centered title
    if let Some(lbl) = corr_label.map(str::trim).filter(|s| !s.is_empty()) {
        let ang = 0.25 * PI;
        let (sa, ca) = ang.sin_cos();
        let r_lbl = tm.outer_r + tick_len + tick_pad + theme.tick_label_size + 11.0;
        sb.labels.push(TextLabel {
            text: lbl.to_string(),
            x_pt: tm.cx + r_lbl * ca,
            y_pt: tm.cy - r_lbl * sa,
            font_size_pt: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 45.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }

    // 3. Green/teal dashed concentric RMSD arcs centered at (ref_std, 0.0)
    if show_rmsd
        && let Some(r_ref) = ref_std
        && r_ref.is_finite()
        && r_ref > 0.0
    {
        let rmsd_color = Color::from_hex("#2a7b76").unwrap_or(Color::from_rgba8(42, 123, 118, 255));
        let rmsd_col_arr = color_to_arr(rmsd_color, 0.85);
        let rmsd_ticks = compute_ticks(0.0, tm.smax * 1.25, &ScaleKind::Linear, 5);
        let mut run = Vec::with_capacity(96);
        let rmsd_angle_max = if quadrant >= 3 { TAU } else { PI };
        let segs = if quadrant >= 3 { 180usize } else { 120usize };
        for rt in &rmsd_ticks.major {
            let d = rt.value;
            if !d.is_finite() || d <= 1e-12 || d > tm.smax + r_ref {
                continue;
            }
            run.clear();
            let mut label_candidate: Option<(f64, f64)> = None;
            for i in 0..=segs {
                let a = rmsd_angle_max * (i as f64 / segs as f64);
                let x0 = r_ref + d * a.cos();
                let y0 = d * a.sin();
                let next_i = (i + 1).min(segs);
                let a1 = rmsd_angle_max * (next_i as f64 / segs as f64);
                let x1 = r_ref + d * a1.cos();
                let y1 = d * a1.sin();
                if i < segs {
                    let (clipped_segs, count) =
                        clip_segment_to_taylor_multi((x0, y0), (x1, y1), tm.smax, quadrant);
                    if let Some((c0, c1)) = clipped_segs.into_iter().take(count).flatten().next() {
                        if let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                        {
                            if run.is_empty() {
                                run.push(p0);
                            } else if let Some(&last) = run.last()
                                && (last.0 - p0.0).hypot(last.1 - p0.1) > 1e-2
                            {
                                if run.len() >= 2 {
                                    sb.b2.push_polyline(
                                        &run,
                                        0.85,
                                        LineStyle::Dashed,
                                        rmsd_col_arr,
                                    );
                                }
                                run.clear();
                                run.push(p0);
                            }
                            run.push(p1);
                            if label_candidate.is_none() && (a - 1.1).abs() < 0.35 {
                                label_candidate = Some(p0);
                            }
                        }
                    } else if run.len() >= 2 {
                        sb.b2
                            .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
            }
            if run.len() >= 2 {
                sb.b2
                    .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
            }
            if let Some((lx, ly)) = label_candidate {
                sb.labels.push(TextLabel {
                    text: rt.label.clone(),
                    x_pt: lx,
                    y_pt: ly - 3.0,
                    font_size_pt: theme.tick_label_size * 0.88,
                    weight: FontWeight::Normal,
                    color: rmsd_color,
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    // 4. Data series (Line / Scatter / ErrorBar) clipped strictly to the Taylor arc,
    // interleaved stably with explicit-zorder patches via a matching Cartesian DataMapper2D.
    let taylor_mapper = DataMapper2D {
        plot_box: Rect::new(
            tm.cx - tm.outer_r,
            tm.cy - tm.outer_r,
            2.0 * tm.outer_r,
            2.0 * tm.outer_r,
        ),
        x_bounds: (-tm.smax, tm.smax),
        y_bounds: (-tm.smax, tm.smax),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    if !ax.patches.is_empty() {
        tessellate_reference_patches_2d(sb, &ax.patches, &taylor_mapper, ax.config.hatch);
    }
    let mut items: Vec<(i32, u8, usize)> = Vec::with_capacity(ax.series.len() + ax.patches.len());
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, p) in ax.patches.iter().enumerate() {
        if let Some(z) = p.zorder() {
            let kind = if p.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        }
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));
    let norm = &ax.config.color_norm;

    for (_, kind, idx) in items {
        if kind != 1 {
            tessellate_patches_2d(
                sb,
                std::slice::from_ref(&ax.patches[idx]),
                &taylor_mapper,
                ax.config.hatch,
            );
            continue;
        }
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
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 && n >= 2 {
                    let mut run: Vec<(f64, f64)> = Vec::new();
                    for i in 0..(n - 1) {
                        let (clipped_segs, count) = clip_segment_to_taylor_multi(
                            (x[i], y[i]),
                            (x[i + 1], y[i + 1]),
                            tm.smax,
                            quadrant,
                        );
                        let mut any_hit = false;
                        for (c0, c1) in clipped_segs.into_iter().take(count).flatten() {
                            if let (Some(p0), Some(p1)) =
                                (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                            {
                                any_hit = true;
                                if run.is_empty() {
                                    run.push(p0);
                                } else if let Some(&last) = run.last()
                                    && (last.0 - p0.0).hypot(last.1 - p0.1) > 1e-3
                                {
                                    if run.len() >= 2 {
                                        sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                                    }
                                    run.clear();
                                    run.push(p0);
                                }
                                run.push(p1);
                            }
                        }
                        if !any_hit {
                            if run.len() >= 2 {
                                sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                            }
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
                    for i in 0..n {
                        if tm.contains_data(x[i], y[i])
                            && let Some((px, py)) = tm.map_xy(x[i], y[i])
                        {
                            push_taylor_marker(
                                sb,
                                pb,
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
                for i in 0..n {
                    if !tm.contains_data(x[i], y[i]) {
                        continue;
                    }
                    let Some((px, py)) = tm.map_xy(x[i], y[i]) else {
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
                    push_taylor_marker(
                        sb,
                        pb,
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
                let n = x.len().min(y.len());
                let col = color_to_arr(*color, *alpha);
                let lw = linewidth.max(0.8);
                if *linewidth > 0.0 && col[3] > 0.0 && n >= 2 {
                    let mut run: Vec<(f64, f64)> = Vec::new();
                    for i in 0..(n - 1) {
                        if let Some((c0, c1)) = clip_segment_to_taylor(
                            (x[i], y[i]),
                            (x[i + 1], y[i + 1]),
                            tm.smax,
                            quadrant,
                        ) && let (Some(p0), Some(p1)) =
                            (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                        {
                            if run.is_empty() {
                                run.push(p0);
                            }
                            run.push(p1);
                        } else if run.len() >= 2 {
                            sb.b2.push_solid_polyline(&run, *linewidth, col);
                            run.clear();
                        } else {
                            run.clear();
                        }
                    }
                    if run.len() >= 2 {
                        sb.b2.push_solid_polyline(&run, *linewidth, col);
                    }
                }
                for i in 0..n {
                    if let Some(xe) = xerr
                        && let Some(&err) = xe.get(i)
                        && err.is_finite()
                        && err >= 0.0
                        && let Some((c0, c1)) = clip_segment_to_taylor(
                            (x[i] - err, y[i]),
                            (x[i] + err, y[i]),
                            tm.smax,
                            quadrant,
                        )
                        && let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                    {
                        sb.b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, lw, col);
                        if *capsize > 0.0 {
                            sb.b2.push_line_segment(
                                p0.0,
                                p0.1 - capsize,
                                p0.0,
                                p0.1 + capsize,
                                lw,
                                col,
                            );
                            sb.b2.push_line_segment(
                                p1.0,
                                p1.1 - capsize,
                                p1.0,
                                p1.1 + capsize,
                                lw,
                                col,
                            );
                        }
                    }
                    if let Some(ye) = yerr
                        && let Some(&err) = ye.get(i)
                        && err.is_finite()
                        && err >= 0.0
                        && let Some((c0, c1)) = clip_segment_to_taylor(
                            (x[i], y[i] - err),
                            (x[i], y[i] + err),
                            tm.smax,
                            quadrant,
                        )
                        && let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                    {
                        sb.b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, lw, col);
                        if *capsize > 0.0 {
                            sb.b2.push_line_segment(
                                p0.0 - capsize,
                                p0.1,
                                p0.0 + capsize,
                                p0.1,
                                lw,
                                col,
                            );
                            sb.b2.push_line_segment(
                                p1.0 - capsize,
                                p1.1,
                                p1.0 + capsize,
                                p1.1,
                                lw,
                                col,
                            );
                        }
                    }
                    if *marker != MarkerShape::None
                        && *markersize > 0.0
                        && tm.contains_data(x[i], y[i])
                        && let Some((px, py)) = tm.map_xy(x[i], y[i])
                    {
                        push_taylor_marker(
                            sb,
                            pb,
                            *marker,
                            px,
                            py,
                            *markersize,
                            *color,
                            None,
                            0.0,
                            *alpha,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    if !ax.patches.is_empty() {
        tessellate_shape_patches_2d(sb, &ax.patches, &taylor_mapper, ax.config.hatch);
    }

    // Reference standard deviation star/marker at (ref_std, 0.0)
    if let Some(r_ref) = ref_std
        && r_ref.is_finite()
        && r_ref > 0.0
        && r_ref <= tm.smax * (1.0 + 1e-6)
        && let Some((rx, ry)) = tm.map_xy(r_ref, 0.0)
    {
        let ref_col = Color::from_hex("#2a7b76").unwrap_or(theme.axes_edgecolor);
        push_taylor_marker(
            sb,
            pb,
            MarkerShape::Star,
            rx,
            ry,
            theme.marker_size * 1.5,
            ref_col,
            Some(theme.axes_edgecolor),
            0.5,
            1.0,
        );
    }

    // 5. Outer arc border + straight spines + bottom/left standard-deviation tick marks & labels
    sb.begin_2d(None);
    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    push_taylor_arc(
        &mut sb.b2,
        tm.cx,
        tm.cy,
        tm.outer_r,
        0.0,
        theta_max,
        arc_segs.max(96),
        edge_lw,
        LineStyle::Solid,
        edge_col,
    );
    let left_x = if has_neg_x { tm.cx - tm.outer_r } else { tm.cx };
    sb.b2.push_line_segment(
        left_x - 0.5 * edge_lw,
        tm.cy,
        tm.cx + tm.outer_r + 0.5 * edge_lw,
        tm.cy,
        edge_lw,
        edge_col,
    );
    match quadrant {
        1 => {
            sb.b2.push_line_segment(
                tm.cx,
                tm.cy + 0.5 * edge_lw,
                tm.cx,
                tm.cy - tm.outer_r - 0.5 * edge_lw,
                edge_lw,
                edge_col,
            );
        }
        3 => {
            sb.b2.push_line_segment(
                tm.cx,
                tm.cy - tm.outer_r - 0.5 * edge_lw,
                tm.cx,
                tm.cy + tm.outer_r + 0.5 * edge_lw,
                edge_lw,
                edge_col,
            );
        }
        4 => {
            sb.b2.push_line_segment(
                tm.cx,
                tm.cy - tm.outer_r - 0.5 * edge_lw,
                tm.cx,
                tm.cy + tm.outer_r + 0.5 * edge_lw,
                edge_lw,
                edge_col,
            );
        }
        _ => {}
    }

    for t in &std_ticks {
        if !t.value.is_finite() || t.value < -1e-9 || t.value > tm.smax * (1.0 + 1e-6) {
            continue;
        }
        let r_pt = (t.value / tm.smax) * tm.outer_r;
        let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
        // Bottom positive tick
        let bx = tm.cx + r_pt;
        sb.b2.push_line_segment(
            bx,
            tm.cy,
            bx,
            tm.cy + tick_len,
            theme.tick_major_width,
            tick_col,
        );
        sb.labels.push(TextLabel {
            text: t.label.clone(),
            x_pt: bx,
            y_pt: tm.cy + tick_len + tick_pad + 0.5 * th,
            font_size_pt: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });

        if has_neg_x && t.value > 1e-12 {
            // Bottom negative mirror tick
            let nx = tm.cx - r_pt;
            sb.b2.push_line_segment(
                nx,
                tm.cy,
                nx,
                tm.cy + tick_len,
                theme.tick_major_width,
                tick_col,
            );
            sb.labels.push(TextLabel {
                text: format!("-{}", t.label),
                x_pt: nx,
                y_pt: tm.cy + tick_len + tick_pad + 0.5 * th,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        } else if quadrant == 1 && t.value > 1e-12 {
            // Left vertical spine tick for quadrant == 1
            let ly = tm.cy - r_pt;
            sb.b2.push_line_segment(
                tm.cx - tick_len,
                ly,
                tm.cx,
                ly,
                theme.tick_major_width,
                tick_col,
            );
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: tm.cx - tick_len - tick_pad,
                y_pt: ly,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    sb.flush_2d();
    Ok(())
}
