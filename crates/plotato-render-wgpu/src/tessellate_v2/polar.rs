//! Polar axes mapper, framing, grids, ticks, and polar series tessellation.

use plotato_core::polar_marks::{
    POLAR_PROFILE_WGPU, PolarAccentColors, PolarArcStyle, PolarFrame, PolarLineStyle, PolarProfile,
    PolarQuiverArrow, PolarSink, PolarTextItem, PolarWedge, PolarWedgeStyle,
    compute_polar_axis_titles, compute_polar_radial_labels, compute_polar_spokes,
    compute_polar_theta_labels, resolve_polar_radial_ticks, try_lower_polar_series,
};
use plotato_core::{AxesSpec, CoreError, FigureSpec};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{Color, Colormap, FontWeight, LineStyle, MarkerShape, Theme};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{MeshBuilder2D, SceneBuilder, color_to_arr, resolve_cmap, series_zorder};
use crate::text::TextLabel;

use super::cartesian::{
    push_arrow_2d, push_circle_fill, push_circle_outline, push_polygon_ear_clip,
};

/// Polar axes mapper `(theta_rad, r) -> (px, py)` wrapping [`PolarFrame`].
pub(crate) struct PolarMapper {
    #[cfg(test)]
    pub outer_r: f64,
    #[cfg(test)]
    pub inner_r: f64,
    frame: PolarFrame,
}

impl PolarMapper {
    pub(crate) fn from_axes(plot_box: Rect, y_bounds: (f64, f64), ax: &AxesSpec) -> Self {
        let frame = PolarFrame::from_axes_wgpu(
            [plot_box.x, plot_box.y, plot_box.width, plot_box.height],
            y_bounds,
            ax,
        );
        Self {
            #[cfg(test)]
            outer_r: frame.radius,
            #[cfg(test)]
            inner_r: frame.inner_r,
            frame,
        }
    }

    #[inline]
    pub(crate) fn map_polar(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        self.frame.map_point(theta_rad, r)
    }
}

fn push_polar_arc(
    b2: &mut MeshBuilder2D,
    center: (f64, f64),
    r_pt: f64,
    ang_range: (f64, f64),
    segs: usize,
    lw: f64,
    col: [f32; 4],
) {
    let (cx, cy) = center;
    let (ang_start, ang_end) = ang_range;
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

fn push_polar_sector_fill(b2: &mut MeshBuilder2D, frame: &PolarFrame, segs: usize, col: [f32; 4]) {
    let (cx, cy, inner_r, outer_r) = (frame.cx, frame.cy, frame.inner_r, frame.radius);
    let (ang_start, ang_end) = (frame.ang_lo, frame.ang_hi);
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

fn push_polar_label(labels: &mut Vec<TextLabel>, item: PolarTextItem) {
    labels.push(TextLabel {
        text: item.text,
        x_pt: item.x,
        y_pt: item.y,
        font_size_pt: item.font_size,
        weight: FontWeight::Normal,
        color: item.color,
        align: item.align,
        rotation_deg: item.rotation_deg,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
        font_family: None,
    });
}

pub(crate) fn tessellate_axes_polar(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let polar = &ax.config.polar;
    let pm = PolarFrame::from_axes_wgpu([pb.x, pb.y, pb.width, pb.height], al.y_bounds, ax);

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if pm.is_full_circle && pm.inner_r <= 0.5 {
        push_circle_fill(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.radius,
            72,
            color_to_arr(bg, 1.0),
        );
    } else {
        push_polar_sector_fill(&mut sb.b2, &pm, 72, color_to_arr(bg, 1.0));
    }

    let r_ticks = resolve_polar_radial_ticks(&pm, ax, &al.y_ticks.major);
    let (step_deg, spoke_degs) = compute_polar_spokes(&pm, ax);

    // Circular/sector grid rings + radial spokes
    let show_grid = ax.config.grid_x.unwrap_or(true) || ax.config.grid_y.unwrap_or(true);
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.15));
    let grid_lw = theme.grid_linewidth.max(0.5);
    if show_grid {
        let mut rings: Vec<f64> = r_ticks
            .iter()
            .filter_map(|t| {
                (t.value > pm.r_min + 1e-12 && t.value <= pm.r_max + 1e-9).then_some(t.value)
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
                rings.push(if pm.r_scale_log {
                    (pm.r_min.ln() + vis_span * frac).exp()
                } else {
                    pm.r_min + vis_span * frac
                });
            }
        }
        for &rv in &rings {
            if rv < pm.r_min - 1e-9 || rv > pm.r_max + 1e-9 {
                continue;
            }
            if let Some(rr) = pm.r_to_px(rv)
                && rr > pm.inner_r + 0.5
                && rr < pm.radius - 0.5
            {
                if pm.is_full_circle {
                    push_circle_outline(&mut sb.b2, pm.cx, pm.cy, rr, 64, grid_lw, grid_col);
                } else {
                    push_polar_arc(
                        &mut sb.b2,
                        (pm.cx, pm.cy),
                        rr,
                        (pm.ang_lo, pm.ang_hi),
                        48,
                        grid_lw,
                        grid_col,
                    );
                }
            }
        }
        for &deg in &spoke_degs {
            let ang = pm.screen_angle(deg.to_radians());
            let (sa, ca) = ang.sin_cos();
            sb.b2.push_line_segment(
                pm.cx + pm.inner_r * ca,
                pm.cy - pm.inner_r * sa,
                pm.cx + pm.radius * ca,
                pm.cy - pm.radius * sa,
                grid_lw,
                grid_col,
            );
        }
    }

    // Polar-transformed series sorted by zorder
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let spec = sb.spec;
    {
        let mut sink = WgpuPolarSink {
            sb,
            pb,
            frame: &pm,
            ax,
            theme,
            band_cols: Vec::new(),
        };
        for idx in order {
            let _ = try_lower_polar_series(spec, &ax.series[idx], &mut sink);
        }
    }
    if !ax.patches.is_empty() {
        super::polar_patches::tessellate_polar_patches(sb, &ax.patches, &pm, theme);
    }
    sb.flush_2d();

    // Unclipped outer circular/sector spine, inner annular ring, radial borders & labels
    sb.begin_2d(None);
    let colors = PolarAccentColors::resolve(ax, theme);
    let edge_col = color_to_arr(colors.edge, 1.0);
    if pm.is_full_circle {
        push_circle_outline(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.radius,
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
            (pm.cx, pm.cy),
            pm.radius,
            (pm.ang_lo, pm.ang_hi),
            72,
            theme.axes_linewidth,
            edge_col,
        );
        if pm.inner_r > 0.5 {
            push_polar_arc(
                &mut sb.b2,
                (pm.cx, pm.cy),
                pm.inner_r,
                (pm.ang_lo, pm.ang_hi),
                64,
                theme.axes_linewidth,
                edge_col,
            );
        }
        if polar.show_r_border {
            for &ang in &[pm.ang_lo, pm.ang_hi] {
                let (sa, ca) = ang.sin_cos();
                sb.b2.push_line_segment(
                    pm.cx + pm.inner_r * ca,
                    pm.cy - pm.inner_r * sa,
                    pm.cx + pm.radius * ca,
                    pm.cy - pm.radius * sa,
                    theme.axes_linewidth,
                    edge_col,
                );
            }
        }
    }

    for item in compute_polar_theta_labels(&pm, ax, theme, step_deg, &spoke_degs, colors.theta_tick)
    {
        push_polar_label(&mut sb.labels, item);
    }
    for item in compute_polar_radial_labels(&pm, ax, theme, &r_ticks, step_deg, colors.r_tick) {
        push_polar_label(&mut sb.labels, item);
    }

    let ob = al.outer_box;
    let (r_lbl, t_lbl) = compute_polar_axis_titles(
        &pm,
        ax,
        theme,
        [pb.x, pb.y, pb.width, pb.height],
        [ob.x, ob.y, ob.width, ob.height],
        &colors,
    );
    if let Some(item) = t_lbl {
        push_polar_label(&mut sb.labels, item);
    }
    if let Some(item) = r_lbl {
        push_polar_label(&mut sb.labels, item);
    }
    sb.flush_2d();

    Ok(())
}

struct WgpuPolarSink<'a, 'b> {
    sb: &'a mut SceneBuilder<'b>,
    pb: Rect,
    frame: &'a PolarFrame,
    ax: &'a AxesSpec,
    theme: &'a Theme,
    band_cols: Vec<[f32; 4]>,
}

impl PolarSink for WgpuPolarSink<'_, '_> {
    const PROFILE: PolarProfile = POLAR_PROFILE_WGPU;

    fn frame(&self) -> &PolarFrame {
        self.frame
    }

    fn axes(&self) -> &AxesSpec {
        self.ax
    }

    fn theme(&self) -> &Theme {
        self.theme
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_cmap(spec, name))
    }

    fn stroke_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], style: PolarLineStyle<'_>) {
        let lcol = color_to_arr(style.color, style.alpha);
        if lcol[3] <= 0.0 {
            return;
        }
        for run in runs {
            if run.len() >= 2 {
                if style.linestyle == LineStyle::Solid {
                    self.sb.b2.push_solid_polyline(run, style.linewidth, lcol);
                } else {
                    self.sb
                        .b2
                        .push_polyline(run, style.linewidth, style.linestyle, lcol);
                }
            }
        }
    }

    fn stroke_segment(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        color: Color,
        width: f64,
        alpha: f32,
    ) {
        let col = color_to_arr(color, alpha);
        if col[3] > 0.0 {
            self.sb.b2.push_line_segment(a.0, a.1, b.0, b.1, width, col);
        }
    }

    fn stroke_arc(&mut self, arc: PolarArcStyle) {
        let col = color_to_arr(arc.color, arc.alpha);
        if col[3] <= 0.0 {
            return;
        }
        let (cx, cy) = (self.frame.cx, self.frame.cy);
        if arc.is_full_circle {
            push_circle_outline(&mut self.sb.b2, cx, cy, arc.radius_px, 64, arc.width, col);
        } else {
            let (sa, sb, segs) = if arc.is_stem_baseline {
                (self.frame.ang_lo, self.frame.ang_hi, 48usize)
            } else {
                let sweep = (arc.sb - arc.sa).abs();
                (arc.sa, arc.sb, ((sweep / 0.1).ceil() as usize).clamp(4, 64))
            };
            push_polar_arc(
                &mut self.sb.b2,
                (cx, cy),
                arc.radius_px,
                (sa, sb),
                segs,
                arc.width,
                col,
            );
        }
    }

    fn markers(
        &mut self,
        marker: MarkerShape,
        pts: &[(f64, f64, f64, Color)],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        is_scatter: bool,
    ) {
        if self.sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = self.sb.marker_instances.len() as u32;
            let explicit_ec = edgecolor
                .map(|ec| color_to_arr(ec, alpha))
                .filter(|arr| arr[3] > 0.0);
            let (ec_arr, ew) = if is_scatter {
                let ec = explicit_ec
                    .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
                    .unwrap_or([0.0; 4]);
                let w = if ec[3] > 0.0 { edgewidth as f32 } else { 0.0 };
                (ec, w)
            } else {
                (
                    edgecolor
                        .map(|ec| color_to_arr(ec, alpha))
                        .unwrap_or([0.0; 4]),
                    edgewidth as f32,
                )
            };
            for &(px, py, diam, col) in pts {
                let raw_fill = color_to_arr(col, alpha);
                let fill = if marker.is_stroke_only() {
                    if is_scatter {
                        explicit_ec.unwrap_or(raw_fill)
                    } else if ec_arr[3] > 0.0 {
                        ec_arr
                    } else {
                        raw_fill
                    }
                } else {
                    raw_fill
                };
                self.sb.marker_instances.push(MarkerInstance {
                    cx: px as f32,
                    cy: py as f32,
                    radius: (0.5 * diam) as f32,
                    shape_id,
                    fill_color: fill,
                    edge_color: ec_arr,
                    edge_width: ew,
                });
            }
            let inst_end = self.sb.marker_instances.len() as u32;
            self.sb
                .push_marker_instances(Some(self.pb), inst_start, inst_end);
        } else {
            for &(px, py, diam, col) in pts {
                self.sb
                    .b2
                    .push_marker(marker, (px, py), diam, col, (edgecolor, edgewidth), alpha);
            }
        }
    }

    fn bar_wedge(&mut self, w: PolarWedge, style: PolarWedgeStyle) {
        let fill_col = color_to_arr(style.fill, style.alpha);
        let edge_col = style.edgecolor.map(|ec| color_to_arr(ec, style.alpha));
        let segs = ((2.0 * w.half_w / 0.08).ceil() as usize).clamp(4, 32);
        let mut outer_pts = Vec::with_capacity(segs + 1);
        let mut inner_pts = Vec::with_capacity(segs + 1);
        for s in 0..=segs {
            let a = self
                .frame
                .screen_angle((w.th - w.half_w) + (2.0 * w.half_w) * (s as f64 / segs as f64));
            let (sa, ca) = a.sin_cos();
            inner_pts.push((
                self.frame.cx + w.r_in_px * ca,
                self.frame.cy - w.r_in_px * sa,
            ));
            outer_pts.push((
                self.frame.cx + w.r_out_px * ca,
                self.frame.cy - w.r_out_px * sa,
            ));
        }
        for s in 0..segs {
            self.sb.b2.push_quad(
                inner_pts[s],
                outer_pts[s],
                outer_pts[s + 1],
                inner_pts[s + 1],
                fill_col,
            );
        }
        if let Some(ec) = edge_col
            && style.edgewidth > 0.0
        {
            let mut outline = Vec::with_capacity(segs * 2 + 3);
            outline.extend_from_slice(&outer_pts);
            outline.extend(inner_pts.iter().rev().copied());
            outline.push(outer_pts[0]);
            self.sb
                .b2
                .push_solid_polyline(&outline, style.edgewidth, ec);
        }
    }

    fn fill_between_band(
        &mut self,
        top: &[(f64, f64)],
        bot: &[(f64, f64)],
        style: PolarWedgeStyle,
    ) {
        let fill_col = color_to_arr(style.fill, style.alpha);
        if fill_col[3] > 0.0 {
            for i in 0..(top.len() - 1) {
                self.sb
                    .b2
                    .push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
            }
        }
        if let Some(ec) = style.edgecolor.map(|c| color_to_arr(c, style.alpha))
            && style.edgewidth > 0.0
            && ec[3] > 0.0
        {
            self.sb.b2.push_solid_polyline(top, style.edgewidth, ec);
            self.sb.b2.push_solid_polyline(bot, style.edgewidth, ec);
        }
    }

    fn begin_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32) {
        self.band_cols = bands
            .iter()
            .map(|&(_, _, c)| color_to_arr(c, alpha))
            .collect();
    }

    fn push_contour_band_poly(&mut self, band_idx: usize, pts: &[(f64, f64)]) {
        push_polygon_ear_clip(&mut self.sb.b2, pts, self.band_cols[band_idx]);
    }

    fn finish_contour_bands(&mut self, _bands: &[(f64, f64, Color)], _alpha: f32) {
        self.band_cols.clear();
    }

    fn contour_level_polylines(
        &mut self,
        runs: &[Vec<(f64, f64)>],
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        _neg_dashed: bool,
        alpha: f32,
    ) {
        let col = color_to_arr(color, alpha.clamp(0.0, 1.0));
        if col[3] <= 0.0 {
            return;
        }
        for run in runs {
            if run.len() >= 2 {
                self.sb.b2.push_polyline(run, linewidth, linestyle, col);
            }
        }
    }

    fn quiver_arrow(&mut self, arrow: PolarQuiverArrow) {
        let col = color_to_arr(arrow.color, arrow.alpha);
        push_arrow_2d(
            &mut self.sb.b2,
            [arrow.tail.0, arrow.tail.1],
            [arrow.tip.0, arrow.tip.1],
            arrow.linewidth,
            (arrow.head_length, arrow.head_width),
            col,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{ScaleKind, Tick};
    use std::borrow::Cow;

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

        let mut ax_lin = FigureSpec::subplots(1, 1).axes.remove(0);
        let pm_lin = PolarMapper::from_axes(pb, (0.0, 5.0), &ax_lin);
        let ticks_lin = resolve_polar_radial_ticks(&pm_lin.frame, &ax_lin, &supplied);
        assert!(matches!(ticks_lin, Cow::Borrowed(_)));
        assert_eq!(ticks_lin.as_ref(), supplied.as_slice());

        ax_lin.config.polar.r_scale_log = true;
        let pm_log = PolarMapper::from_axes(pb, (1.0, 100.0), &ax_lin);
        let ticks_log = resolve_polar_radial_ticks(&pm_log.frame, &ax_lin, &supplied);
        assert!(matches!(ticks_log, Cow::Owned(_)));
        assert!(!ticks_log.is_empty());

        ax_lin.config.yticks = Some(vec![1.0, 10.0, 100.0]);
        let ticks_explicit = resolve_polar_radial_ticks(&pm_log.frame, &ax_lin, &supplied);
        assert!(matches!(ticks_explicit, Cow::Borrowed(_)));
        assert_eq!(ticks_explicit.as_ref(), supplied.as_slice());

        ax_lin.config.yticks = None;
        ax_lin.config.yscale = ScaleKind::Log { base: 10.0 };
        let ticks_yscale_log = resolve_polar_radial_ticks(&pm_log.frame, &ax_lin, &supplied);
        assert!(matches!(ticks_yscale_log, Cow::Borrowed(_)));
        assert_eq!(ticks_yscale_log.as_ref(), supplied.as_slice());
    }
}
