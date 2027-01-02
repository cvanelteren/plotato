//! Taylor diagram geometry, coordinate mapping, clipping, and GPU tessellation.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::ops::{Deref, DerefMut};

use plotato_core::polar_marks::{
    TaylorMapper as CoreTaylorMapper, TaylorMarker, TaylorSink, clip_segment_to_taylor_multi,
    format_taylor_tick_wgpu, taylor_circle_geometry as core_taylor_circle_geometry,
    taylor_spoke_entries_wgpu, try_lower_taylor_series,
};
use plotato_core::{AxesSpec, CoreError, FigureSpec, ScaleKind, Tick, compute_ticks};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{
    Color, Colormap, FontWeight, LineStyle, MarkerShape, TextAlign, estimate_text_size,
};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, resolve_cmap, series_zorder,
};
use crate::tessellate_v2::{
    tessellate_patches_2d, tessellate_reference_patches_2d, tessellate_shape_patches_2d,
};
use crate::text::TextLabel;

/// Compute Taylor diagram origin `(cx, cy)` and radius `outer_r` in canvas points inside `plot_box`.
pub fn taylor_circle_geometry(plot_box: Rect, quadrant: u8) -> (f64, f64, f64) {
    core_taylor_circle_geometry(
        [plot_box.x, plot_box.y, plot_box.width, plot_box.height],
        quadrant,
    )
}

/// Taylor coordinate mapper `(x, y)` in standard-deviation space -> canvas `(px, py)`.
pub(crate) struct TaylorMapper(CoreTaylorMapper);

impl TaylorMapper {
    pub(crate) fn new(plot_box: Rect, y_bounds: (f64, f64), quadrant: u8) -> Self {
        Self(CoreTaylorMapper::new(
            [plot_box.x, plot_box.y, plot_box.width, plot_box.height],
            y_bounds,
            quadrant,
        ))
    }
}

impl Deref for TaylorMapper {
    type Target = CoreTaylorMapper;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for TaylorMapper {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

fn push_taylor_arc(
    b2: &mut MeshBuilder2D,
    tm: &CoreTaylorMapper,
    r_pt: f64,
    theta_end: f64,
    segs: usize,
    lw: f64,
    col: [f32; 4],
) {
    if !r_pt.is_finite() || r_pt <= 0.5 || col[3] <= 0.0 || lw <= 0.0 {
        return;
    }
    let segs = segs.max(16);
    let mut pts = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let t = theta_end * (i as f64 / segs as f64);
        let (st, ct) = t.sin_cos();
        pts.push((tm.cx + r_pt * ct, tm.cy - r_pt * st));
    }
    b2.push_polyline(&pts, lw, LineStyle::Solid, col);
}

fn push_taylor_marker(sb: &mut SceneBuilder<'_>, plot_box: Rect, m: TaylorMarker) {
    if m.shape == MarkerShape::None || m.size <= 0.0 {
        return;
    }
    if sb.options.instanced_markers
        && let Some(shape_id) = marker_shape_id(m.shape)
    {
        let inst_start = sb.marker_instances.len() as u32;
        let explicit_ec = m
            .edgecolor
            .map(|c| color_to_arr(c, m.alpha))
            .filter(|arr| arr[3] > 0.0);
        let ec = explicit_ec
            .filter(|_| m.edgewidth.is_finite() && m.edgewidth > 0.0)
            .unwrap_or([0.0; 4]);
        let ew = if ec[3] > 0.0 { m.edgewidth as f32 } else { 0.0 };
        let raw_fill = color_to_arr(m.fill, m.alpha);
        let eff_fill = if m.shape.is_stroke_only()
            && let Some(ec_col) = explicit_ec
        {
            ec_col
        } else {
            raw_fill
        };
        sb.marker_instances.push(MarkerInstance {
            cx: m.px as f32,
            cy: m.py as f32,
            radius: (0.5 * m.size) as f32,
            shape_id,
            fill_color: eff_fill,
            edge_color: ec,
            edge_width: ew,
        });
        let inst_end = sb.marker_instances.len() as u32;
        sb.push_marker_instances(Some(plot_box), inst_start, inst_end);
    } else {
        sb.b2.push_marker(
            m.shape,
            (m.px, m.py),
            m.size,
            m.fill,
            (m.edgecolor, m.edgewidth),
            m.alpha,
        );
    }
}

fn push_simple_label(
    labels: &mut Vec<TextLabel>,
    text: String,
    pos: (f64, f64),
    font_size_pt: f64,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
) {
    labels.push(TextLabel {
        text,
        x_pt: pos.0,
        y_pt: pos.1,
        font_size_pt,
        weight: FontWeight::Normal,
        color,
        align,
        rotation_deg,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
        font_family: None,
    });
}

struct WgpuTaylorSink<'a, 'b> {
    sb: &'a mut SceneBuilder<'b>,
    pb: Rect,
}

impl TaylorSink for WgpuTaylorSink<'_, '_> {
    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_cmap(spec, name))
    }

    fn polyline(
        &mut self,
        pts: &[(f64, f64)],
        linewidth: f64,
        linestyle: LineStyle,
        color: Color,
        alpha: f32,
    ) {
        let col = color_to_arr(color, alpha);
        if linestyle == LineStyle::Solid {
            self.sb.b2.push_solid_polyline(pts, linewidth, col);
        } else {
            self.sb.b2.push_polyline(pts, linewidth, linestyle, col);
        }
    }

    fn segment(&mut self, a: (f64, f64), b: (f64, f64), linewidth: f64, color: Color, alpha: f32) {
        let col = color_to_arr(color, alpha);
        self.sb
            .b2
            .push_line_segment(a.0, a.1, b.0, b.1, linewidth, col);
    }

    fn marker(&mut self, m: TaylorMarker) {
        push_taylor_marker(self.sb, self.pb, m);
    }
}

fn tessellate_taylor_rmsd(sb: &mut SceneBuilder<'_>, tm: &CoreTaylorMapper, r_ref: f64) {
    let theme = sb.theme;
    let quadrant = tm.quadrant;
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
        for i in 0..segs {
            let a = rmsd_angle_max * (i as f64 / segs as f64);
            let a1 = rmsd_angle_max * ((i + 1) as f64 / segs as f64);
            let p_a = (r_ref + d * a.cos(), d * a.sin());
            let p_b = (r_ref + d * a1.cos(), d * a1.sin());
            let (clipped_segs, count) = clip_segment_to_taylor_multi(p_a, p_b, tm.smax, quadrant);
            if let Some((c0, c1)) = clipped_segs.into_iter().take(count).flatten().next() {
                if let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1)) {
                    if run.is_empty() {
                        run.push(p0);
                    } else if let Some(&last) = run.last()
                        && (last.0 - p0.0).hypot(last.1 - p0.1) > 1e-2
                    {
                        if run.len() >= 2 {
                            sb.b2
                                .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
                        }
                        run.clear();
                        run.push(p0);
                    }
                    run.push(p1);
                    if label_candidate.is_none() && (a - 1.1).abs() < 0.35 {
                        label_candidate = Some(p0);
                    }
                }
            } else {
                if run.len() >= 2 {
                    sb.b2
                        .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
                }
                run.clear();
            }
        }
        if run.len() >= 2 {
            sb.b2
                .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
        }
        if let Some((lx, ly)) = label_candidate {
            push_simple_label(
                &mut sb.labels,
                rt.label.clone(),
                (lx, ly - 3.0),
                theme.tick_label_size * 0.88,
                rmsd_color,
                TextAlign::Center,
                0.0,
            );
        }
    }
}

fn tessellate_taylor_border_and_ticks(
    sb: &mut SceneBuilder<'_>,
    tm: &CoreTaylorMapper,
    theta_max: f64,
    arc_segs: usize,
    std_ticks: &[Tick],
) {
    let theme = sb.theme;
    let quadrant = tm.quadrant;
    let has_neg_x = quadrant >= 2;
    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_len = theme.tick_major_size;
    let tick_pad = theme.tick_major_pad;

    push_taylor_arc(
        &mut sb.b2,
        tm,
        tm.outer_r,
        theta_max,
        arc_segs.max(96),
        edge_lw,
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
        1 => sb.b2.push_line_segment(
            tm.cx,
            tm.cy + 0.5 * edge_lw,
            tm.cx,
            tm.cy - tm.outer_r - 0.5 * edge_lw,
            edge_lw,
            edge_col,
        ),
        3 | 4 => sb.b2.push_line_segment(
            tm.cx,
            tm.cy - tm.outer_r - 0.5 * edge_lw,
            tm.cx,
            tm.cy + tm.outer_r + 0.5 * edge_lw,
            edge_lw,
            edge_col,
        ),
        _ => {}
    }

    for t in std_ticks {
        if !t.value.is_finite() || t.value < -1e-9 || t.value > tm.smax * (1.0 + 1e-6) {
            continue;
        }
        let r_pt = (t.value / tm.smax) * tm.outer_r;
        let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
        let bx = tm.cx + r_pt;
        sb.b2.push_line_segment(
            bx,
            tm.cy,
            bx,
            tm.cy + tick_len,
            theme.tick_major_width,
            tick_col,
        );
        push_simple_label(
            &mut sb.labels,
            t.label.clone(),
            (bx, tm.cy + tick_len + tick_pad + 0.5 * th),
            theme.tick_label_size,
            theme.tick_color,
            TextAlign::Center,
            0.0,
        );

        if has_neg_x && t.value > 1e-12 {
            let nx = tm.cx - r_pt;
            sb.b2.push_line_segment(
                nx,
                tm.cy,
                nx,
                tm.cy + tick_len,
                theme.tick_major_width,
                tick_col,
            );
            push_simple_label(
                &mut sb.labels,
                format!("-{}", t.label),
                (nx, tm.cy + tick_len + tick_pad + 0.5 * th),
                theme.tick_label_size,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        } else if quadrant == 1 && t.value > 1e-12 {
            let ly = tm.cy - r_pt;
            sb.b2.push_line_segment(
                tm.cx - tick_len,
                ly,
                tm.cx,
                ly,
                theme.tick_major_width,
                tick_col,
            );
            push_simple_label(
                &mut sb.labels,
                t.label.clone(),
                (tm.cx - tick_len - tick_pad, ly),
                theme.tick_label_size,
                theme.tick_color,
                TextAlign::Right,
                0.0,
            );
        }
    }
}

pub(crate) fn tessellate_axes_taylor(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let plotato_core::AxesProjection::Taylor {
        quadrant,
        std_max,
        ref_std,
        show_rmsd,
        corr_ticks,
        theta_unit,
        corr_label,
    } = &ax.projection
    else {
        return Ok(());
    };
    let (quadrant, std_max, ref_std, show_rmsd) = (*quadrant, *std_max, *ref_std, *show_rmsd);
    let corr_ticks = corr_ticks.as_slice();
    let theta_unit = theta_unit.as_deref();
    let corr_label = corr_label.as_deref();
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

    // 1. Concentric standard-deviation arcs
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
    let std_ticks: Vec<Tick> = if quadrant >= 2 && raw_std_ticks.len() > 4 {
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
                &mut sb.b2, &tm, r_pt, theta_max, arc_segs, grid_lw, grid_col,
            );
        }
    }

    // 2. Radial correlation spokes & outer tick labels
    let spoke_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.16));
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_len = theme.tick_major_size;
    let tick_pad = theme.tick_major_pad;
    let unit_kind = theta_unit.map(|s| s.trim().to_ascii_lowercase());
    for (theta, c, draw_label) in taylor_spoke_entries_wgpu(quadrant, corr_ticks) {
        let (st, ct) = theta.sin_cos();
        let (ex, ey) = (tm.cx + tm.outer_r * ct, tm.cy - tm.outer_r * st);
        let on_spine = theta.abs() < 1e-6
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
        sb.b2.push_line_segment(
            ex,
            ey,
            tm.cx + (tm.outer_r + tick_len) * ct,
            tm.cy - (tm.outer_r + tick_len) * st,
            theme.tick_major_width,
            tick_col,
        );
        if draw_label {
            let lbl = format_taylor_tick_wgpu(theta, c, unit_kind.as_deref());
            let (_, th) = estimate_text_size(&lbl, theme.tick_label_size, false);
            let r_lbl = tm.outer_r + tick_len + tick_pad + 2.0;
            let lx = tm.cx + r_lbl * ct;
            let mut ly = tm.cy - r_lbl * st;
            let align = if ct > 0.25 {
                TextAlign::Left
            } else if ct < -0.25 {
                TextAlign::Right
            } else {
                ly += if st >= 0.0 { -0.45 * th } else { 0.45 * th };
                TextAlign::Center
            };
            push_simple_label(
                &mut sb.labels,
                lbl,
                (lx, ly),
                theme.tick_label_size,
                theme.tick_color,
                align,
                0.0,
            );
        }
    }

    if let Some(lbl) = corr_label.map(str::trim).filter(|s| !s.is_empty()) {
        let (sa, ca) = (0.25 * PI).sin_cos();
        let r_lbl = tm.outer_r + tick_len + tick_pad + theme.tick_label_size + 11.0;
        push_simple_label(
            &mut sb.labels,
            lbl.to_string(),
            (tm.cx + r_lbl * ca, tm.cy - r_lbl * sa),
            theme.label_size,
            theme.label_color,
            TextAlign::Center,
            45.0,
        );
    }

    // 3. Dashed concentric RMSD arcs
    if show_rmsd && let Some(r_ref) = ref_std.filter(|v| v.is_finite() && *v > 0.0) {
        tessellate_taylor_rmsd(sb, &tm, r_ref);
    }

    // 4. Data series & patches clipped to Taylor arc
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
            items.push((z, if p.is_reference() { 0 } else { 3 }, j));
        }
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));

    let spec = sb.spec;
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
        let mut sink = WgpuTaylorSink { sb, pb };
        try_lower_taylor_series(spec, ax, &ax.series[idx], &tm, theme, &mut sink);
    }

    if !ax.patches.is_empty() {
        tessellate_shape_patches_2d(sb, &ax.patches, &taylor_mapper, ax.config.hatch);
    }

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
            TaylorMarker {
                shape: MarkerShape::Star,
                px: rx,
                py: ry,
                size: theme.marker_size * 1.5,
                fill: ref_col,
                edgecolor: Some(theme.axes_edgecolor),
                edgewidth: 0.5,
                alpha: 1.0,
            },
        );
    }

    // 5. Outer arc border, straight spines, and standard-deviation ticks
    sb.begin_2d(None);
    tessellate_taylor_border_and_ticks(sb, &tm, theta_max, arc_segs, &std_ticks);
    sb.flush_2d();
    Ok(())
}
