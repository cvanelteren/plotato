//! Direct `tiny-skia` CPU rasterization of `AxesProjection::Polar` axes and series,
//! matching `plotato-export-svg/src/polar.rs`.

use std::f64::consts::TAU;

use plotato_core::polar_marks::{
    POLAR_PROFILE_CPU, PolarAccentColors, PolarArcStyle, PolarFrame, PolarLineStyle, PolarProfile,
    PolarQuiverArrow, PolarSink, PolarTextItem, PolarWedge, PolarWedgeStyle,
    compute_polar_radial_labels, compute_polar_spokes, compute_polar_theta_labels,
    cpu_polar_series_supported, resolve_polar_radial_ticks, try_lower_polar_series,
};
use plotato_core::{AxesSpec, FigureSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, Theme};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::RenderCtx;
use super::hatch::{fill_path_with_hatch, resolve_hatch_color};
use super::primitives::{
    DashSpec, MarkerStyle, draw_marker_px, make_stroke, make_stroke_custom, push_positioned_label,
    series_zorder, solid_paint, stroke_segment,
};

fn push_arc_polyline(
    pb: &mut PathBuilder,
    center: (f64, f64),
    r: f64,
    ang_range: (f64, f64),
    scale_xy: (f64, f64),
    move_first: bool,
) {
    let (cx, cy) = center;
    let (a0, a1) = ang_range;
    let (sx, sy) = scale_xy;
    let sweep = a1 - a0;
    let steps = ((sweep.abs() / (TAU / 128.0)).ceil() as usize).clamp(4, 192);
    for i in 0..=steps {
        let ang = a0 + (i as f64 / steps as f64) * sweep;
        let px = ((cx + r * ang.cos()) * sx) as f32;
        let py = ((cy - r * ang.sin()) * sy) as f32;
        if i == 0 && move_first {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
}

fn build_polar_region_path(
    cx: f64,
    cy: f64,
    r_in: f64,
    r_out: f64,
    sector_screen: Option<(f64, f64)>,
    sx: f64,
    sy: f64,
) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let (center, scale_xy) = ((cx, cy), (sx, sy));
    if let Some((sa, sb)) = sector_screen {
        if r_in <= 0.5 {
            pb.move_to((cx * sx) as f32, (cy * sy) as f32);
            push_arc_polyline(&mut pb, center, r_out, (sa, sb), scale_xy, false);
            pb.close();
        } else {
            push_arc_polyline(&mut pb, center, r_out, (sa, sb), scale_xy, true);
            push_arc_polyline(&mut pb, center, r_in, (sb, sa), scale_xy, false);
            pb.close();
        }
    } else if r_in <= 0.5 {
        push_arc_polyline(&mut pb, center, r_out, (0.0, TAU), scale_xy, true);
        pb.close();
    } else {
        push_arc_polyline(&mut pb, center, r_out, (0.0, TAU), scale_xy, true);
        pb.close();
        push_arc_polyline(&mut pb, center, r_in, (TAU, 0.0), scale_xy, true);
        pb.close();
    }
    pb.finish()
}

fn extend_polar_labels(labels: &mut Vec<TextLabel>, items: Vec<PolarTextItem>) {
    for it in items {
        labels.push(TextLabel {
            text: it.text,
            x_pt: it.x,
            y_pt: it.y,
            font_size_pt: it.font_size,
            weight: FontWeight::Normal,
            color: it.color,
            align: it.align,
            rotation_deg: it.rotation_deg,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        });
    }
}

pub(super) fn is_polar_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    cpu_polar_series_supported(spec, theme, series)
}

pub(super) fn render_axes_polar_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let (theme, sx, sy, scale) = (ctx.theme, ctx.sx, ctx.sy, ctx.scale);
    let pb = al.plot_box;
    let frame = PolarFrame::from_axes_svg([pb.x, pb.y, pb.width, pb.height], al.y_bounds, ax);
    let polar = &ax.config.polar;
    let (cx, cy, radius, r_inner) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    let is_annular = r_inner > 0.5 && frame.sector_screen.is_none();
    let fill_rule = if is_annular {
        FillRule::EvenOdd
    } else {
        FillRule::Winding
    };

    let Some(region_path) =
        build_polar_region_path(cx, cy, r_inner, radius, frame.sector_screen, sx, sy)
    else {
        return Ok(());
    };

    // Clip mask for polar plot interior
    clip_mask.data_mut().fill(0);
    clip_mask.fill_path(&region_path, fill_rule, true, Transform::identity());

    // 1. Background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        let paint = solid_paint(bg, 1.0, true);
        pixmap.fill_path(&region_path, &paint, fill_rule, Transform::identity(), None);
    }

    let r_ticks = resolve_polar_radial_ticks(&frame, ax, &al.y_ticks.major);
    let (step_deg, spoke_degs) = compute_polar_spokes(&frame, ax);

    // 2. Polar grid rings & radial spokes
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);
    if theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0
    {
        let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
        let grid_lw = theme.grid_linewidth;
        if grid_alpha > 0.0 {
            let mut gcol = theme.grid_color;
            gcol.a = grid_alpha;
            let paint = solid_paint(gcol, 1.0, true);
            let stroke = make_stroke(
                (grid_lw as f32) * scale,
                LineCap::Butt,
                LineJoin::Round,
                theme.grid_linestyle,
                grid_lw,
                scale,
            );
            if show_rings {
                let mut pb = PathBuilder::new();
                let mut has_ring = false;
                for t in r_ticks.iter() {
                    if let Some(pr) = frame.r_to_px(t.value)
                        && pr > r_inner + 0.5
                        && pr < radius - 0.5
                    {
                        if let Some((sa, sb)) = frame.sector_screen {
                            push_arc_polyline(&mut pb, (cx, cy), pr, (sa, sb), (sx, sy), true);
                        } else {
                            push_arc_polyline(&mut pb, (cx, cy), pr, (0.0, TAU), (sx, sy), true);
                            pb.close();
                        }
                        has_ring = true;
                    }
                }
                if has_ring && let Some(path) = pb.finish() {
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
            if show_spokes {
                let mut pb = PathBuilder::new();
                let mut has_spoke = false;
                for &deg in &spoke_degs {
                    let rad = frame.screen_angle(deg.to_radians());
                    let (ca, sa) = (rad.cos(), rad.sin());
                    pb.move_to(
                        ((cx + r_inner * ca) * sx) as f32,
                        ((cy - r_inner * sa) * sy) as f32,
                    );
                    pb.line_to(
                        ((cx + radius * ca) * sx) as f32,
                        ((cy - radius * sa) * sy) as f32,
                    );
                    has_spoke = true;
                }
                if has_spoke && let Some(path) = pb.finish() {
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        }
    }

    // 3. Polar series & patches inside clip_mask (sorted by zorder)
    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    {
        let mut sink = CpuPolarSink {
            pixmap,
            clip_mask,
            frame: &frame,
            ax,
            theme,
            sx,
            sy,
            scale,
            band_builders: Vec::new(),
        };
        for idx in series_order {
            try_lower_polar_series(spec, &ax.series[idx], &mut sink)
                .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        }
    }
    if !ax.patches.is_empty() {
        super::polar_patches::render_polar_patches_direct(
            pixmap,
            clip_mask,
            labels,
            &ax.patches,
            &frame,
            ax.config.hatch,
            ctx,
        );
    }

    // 4. Outer border spine
    let colors = PolarAccentColors::resolve(ax, theme);
    let edge_lw = theme.axes_linewidth;
    if polar.show_r_border && edge_lw > 0.0 && colors.edge.a > 0.0 {
        let paint = solid_paint(colors.edge, 1.0, true);
        let stroke = Stroke {
            width: (edge_lw as f32) * scale,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&region_path, &paint, &stroke, Transform::identity(), None);
    }

    // 5. Radial & angular tick labels
    extend_polar_labels(
        labels,
        compute_polar_radial_labels(&frame, ax, theme, &r_ticks, step_deg, colors.r_tick),
    );
    extend_polar_labels(
        labels,
        compute_polar_theta_labels(&frame, ax, theme, step_deg, &spoke_degs, colors.theta_tick),
    );

    // 6. Titles & ABC labels
    if let Some(title) = &al.title {
        push_positioned_label(labels, title);
    }
    for t in &al.extra_titles {
        push_positioned_label(labels, t);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned_label(labels, abc);
    }

    Ok(())
}

struct CpuPolarSink<'a> {
    pixmap: &'a mut Pixmap,
    clip_mask: &'a Mask,
    frame: &'a PolarFrame,
    ax: &'a AxesSpec,
    theme: &'a Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    band_builders: Vec<(PathBuilder, bool)>,
}

impl CpuPolarSink<'_> {
    #[inline]
    fn to_px(&self, pt: (f64, f64)) -> (f32, f32) {
        ((pt.0 * self.sx) as f32, (pt.1 * self.sy) as f32)
    }

    fn fill_hatch_stroke_path(&mut self, path: &Path, style: PolarWedgeStyle, round_join: bool) {
        let fill_alpha = (style.fill.a * style.alpha).clamp(0.0, 1.0);
        if fill_alpha > 0.0 {
            let paint = solid_paint(style.fill, style.alpha, true);
            self.pixmap.fill_path(
                path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                Some(self.clip_mask),
            );
        }
        if !style.hatch.is_none() {
            let hatch_col =
                resolve_hatch_color(style.fill, fill_alpha, style.edgecolor, self.theme);
            fill_path_with_hatch(
                self.pixmap,
                path,
                style.hatch,
                hatch_col,
                style.alpha,
                self.scale,
                Some(self.clip_mask),
            );
        }
        let ew_px = (style.edgewidth as f32) * self.scale;
        if let Some(ec) = style.edgecolor
            && ew_px > 0.0
            && ec.a * style.alpha > 0.0
        {
            let paint = solid_paint(ec, style.alpha, true);
            let stroke = Stroke {
                width: ew_px,
                line_join: if round_join {
                    LineJoin::Round
                } else {
                    LineJoin::Miter
                },
                ..Stroke::default()
            };
            self.pixmap.stroke_path(
                path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(self.clip_mask),
            );
        }
    }
}

impl PolarSink for CpuPolarSink<'_> {
    const PROFILE: PolarProfile = POLAR_PROFILE_CPU;

    fn frame(&self) -> &PolarFrame {
        self.frame
    }

    fn axes(&self) -> &AxesSpec {
        self.ax
    }

    fn theme(&self) -> &Theme {
        self.theme
    }

    fn screen_pixel_scale(&self) -> Option<(f64, f64)> {
        Some((self.sx, self.sy))
    }

    fn stroke_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], style: PolarLineStyle<'_>) {
        let mut pb = PathBuilder::new();
        let mut has_seg = false;
        for run in runs {
            if run.len() < 2 {
                continue;
            }
            let (x0, y0) = self.to_px(run[0]);
            pb.move_to(x0, y0);
            for &pt in &run[1..] {
                let (px, py) = self.to_px(pt);
                pb.line_to(px, py);
                has_seg = true;
            }
        }
        if has_seg && let Some(path) = pb.finish() {
            let paint = solid_paint(style.color, style.alpha, true);
            let has_custom_dash = style
                .dash_pattern
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            let is_dashed =
                has_custom_dash || !style.linestyle.dash_array(style.linewidth).is_empty();
            let skia_cap = match style.capstyle {
                Some(plotato_style::LineCap::Butt) => LineCap::Butt,
                Some(plotato_style::LineCap::Round) => LineCap::Round,
                Some(plotato_style::LineCap::Square) => LineCap::Square,
                None if is_dashed => LineCap::Butt,
                None => LineCap::Round,
            };
            let stroke = make_stroke_custom(
                (style.linewidth as f32) * self.scale,
                skia_cap,
                LineJoin::Round,
                DashSpec {
                    linestyle: style.linestyle,
                    linewidth_pt: style.linewidth,
                    pattern: style.dash_pattern,
                    offset: style.dash_offset,
                },
                self.scale,
            );
            self.pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(self.clip_mask),
            );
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
        let (x0, y0) = self.to_px(a);
        let (x1, y1) = self.to_px(b);
        let st = Stroke {
            width: (width as f32) * self.scale,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
        stroke_segment(
            self.pixmap,
            (x0, y0),
            (x1, y1),
            color,
            alpha,
            &st,
            Some(self.clip_mask),
        );
    }

    fn stroke_arc(&mut self, _arc: PolarArcStyle) {}

    fn markers(
        &mut self,
        marker: MarkerShape,
        pts: &[(f64, f64, f64, Color)],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        _is_scatter: bool,
    ) {
        let ew_px = (edgewidth as f32) * self.scale;
        for &(x, y, diam, col) in pts {
            let pos = self.to_px((x, y));
            let style = MarkerStyle {
                size_px: (diam as f32) * self.scale,
                fill: col,
                edgecolor,
                edgewidth_px: ew_px,
                alpha,
            };
            draw_marker_px(self.pixmap, marker, pos, style, Some(self.clip_mask));
        }
    }

    fn bar_wedge(&mut self, w: PolarWedge, style: PolarWedgeStyle) {
        if let Some(path) = build_polar_region_path(
            self.frame.cx,
            self.frame.cy,
            w.r_in_px,
            w.r_out_px,
            Some((w.sa, w.sb)),
            self.sx,
            self.sy,
        ) {
            self.fill_hatch_stroke_path(&path, style, !style.is_quadmesh);
        }
    }

    fn fill_between_band(
        &mut self,
        top: &[(f64, f64)],
        bot: &[(f64, f64)],
        style: PolarWedgeStyle,
    ) {
        let mut pb = PathBuilder::new();
        let (x0, y0) = self.to_px(top[0]);
        pb.move_to(x0, y0);
        for &pt in &top[1..] {
            let (px, py) = self.to_px(pt);
            pb.line_to(px, py);
        }
        for &pt in bot.iter().rev() {
            let (px, py) = self.to_px(pt);
            pb.line_to(px, py);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            self.fill_hatch_stroke_path(&path, style, false);
        }
    }

    fn begin_contour_bands(&mut self, bands: &[(f64, f64, Color)], _alpha: f32) {
        self.band_builders = (0..bands.len())
            .map(|_| (PathBuilder::new(), false))
            .collect();
    }

    fn push_contour_band_poly(&mut self, band_idx: usize, pts: &[(f64, f64)]) {
        let (ref mut pb, ref mut has_any) = self.band_builders[band_idx];
        pb.move_to(pts[0].0 as f32, pts[0].1 as f32);
        for &(px, py) in &pts[1..] {
            pb.line_to(px as f32, py as f32);
        }
        pb.close();
        *has_any = true;
    }

    fn finish_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32) {
        let builders = std::mem::take(&mut self.band_builders);
        for ((pb, has_any), &(_, _, col)) in builders.into_iter().zip(bands.iter()) {
            if has_any
                && col.a * alpha > 0.0
                && let Some(path) = pb.finish()
            {
                let paint = solid_paint(col, alpha, true);
                self.pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(self.clip_mask),
                );
            }
        }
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
        let eff_a = alpha.clamp(0.0, 1.0);
        let mut pb = PathBuilder::new();
        let mut has_any = false;
        for run in runs {
            if run.len() < 2 {
                continue;
            }
            let (x0, y0) = self.to_px(run[0]);
            pb.move_to(x0, y0);
            for &pt in &run[1..] {
                let (px, py) = self.to_px(pt);
                pb.line_to(px, py);
                has_any = true;
            }
        }
        if has_any && let Some(path) = pb.finish() {
            let paint = solid_paint(color, eff_a, true);
            let stroke = make_stroke(
                (linewidth as f32) * self.scale,
                LineCap::Round,
                LineJoin::Round,
                linestyle,
                linewidth,
                self.scale,
            );
            self.pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(self.clip_mask),
            );
        }
    }

    fn quiver_arrow(&mut self, _arrow: PolarQuiverArrow) {}
}
