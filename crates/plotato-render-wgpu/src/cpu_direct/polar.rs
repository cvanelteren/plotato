//! Direct `tiny-skia` CPU rasterization of `AxesProjection::Polar` axes and series,
//! matching `plotato-export-svg/src/polar.rs`.

use std::f64::consts::TAU;

use plotato_core::{
    AxesSpec, ColorbarExtend, FigureSpec, FormatterSpec, LocatorSpec, ScaleKind, SeriesSpec,
    StepMode, compute_contours, compute_histogram, compute_ticks, format_tick_with_spec,
};
use plotato_layout::AxesLayout;
use plotato_style::{
    Color, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, estimate_text_size,
};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::hatch::{fill_path_with_hatch, resolve_hatch, resolve_hatch_color};
use super::primitives::{
    clip_tri_to_band_stack, draw_marker_px, flush_labels_to_pixmap, make_stroke,
    make_stroke_custom, push_positioned_label, resolve_vmin_vmax, series_zorder, solid_paint,
    stroke_segment,
};

pub(super) struct PolarMapperDirect {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub r_min: f64,
    pub r_max: f64,
    pub r_origin: f64,
    pub r_scale_log: bool,
    pub theta0_rad: f64,
    pub theta_dir: f64,
    pub sx: f64,
    pub sy: f64,
}

impl PolarMapperDirect {
    pub(super) fn from_axes(ax: &AxesSpec, al: &AxesLayout, sx: f64, sy: f64) -> Self {
        let pb = al.plot_box;
        let min_dim = pb.width.min(pb.height);
        let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
        let radius = (0.5 * min_dim - label_margin).max(8.0);
        let (r_min, r_max) = al.y_bounds;
        let polar = &ax.config.polar;
        let r_origin = polar
            .r0
            .filter(|v| v.is_finite())
            .map(|r0| if r0 < r_min { r0 } else { r_min })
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
        Self {
            cx: pb.center_x(),
            cy: pb.center_y(),
            radius,
            r_min,
            r_max,
            r_origin,
            r_scale_log,
            theta0_rad,
            theta_dir,
            sx,
            sy,
        }
    }

    #[inline]
    pub(super) fn screen_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    #[inline]
    fn log_lo(&self) -> f64 {
        if self.r_origin > 0.0 {
            self.r_origin
        } else if self.r_min > 0.0 {
            self.r_min
        } else {
            (self.r_max * 1e-3).min(1.0).max(1e-12)
        }
    }

    #[inline]
    pub(super) fn r_to_pt(&self, r: f64) -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if self.r_scale_log {
            if r <= 0.0 || !self.r_max.is_finite() || self.r_max <= 0.0 {
                return None;
            }
            let lo = self.log_lo();
            if self.r_max <= lo {
                return None;
            }
            let log_span = self.r_max.log10() - lo.log10();
            if !log_span.is_finite() || log_span.abs() < 1e-30 {
                return None;
            }
            let frac = ((r.log10() - lo.log10()) / log_span).max(0.0);
            Some(frac * self.radius)
        } else {
            let span = self.r_max - self.r_origin;
            if !span.is_finite() || span.abs() < 1e-30 {
                return None;
            }
            let frac = ((r - self.r_origin) / span).max(0.0);
            Some(frac * self.radius)
        }
    }

    #[inline]
    pub(super) fn map_point_pt(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() {
            return None;
        }
        let pr = self.r_to_pt(r)?;
        let ang = self.screen_angle(theta_rad);
        let px = self.cx + pr * ang.cos();
        let py = self.cy - pr * ang.sin();
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn map_point_px(&self, theta_rad: f64, r: f64) -> Option<(f32, f32)> {
        let (x, y) = self.map_point_pt(theta_rad, r)?;
        Some(((x * self.sx) as f32, (y * self.sy) as f32))
    }
}

fn push_arc_polyline(
    pb: &mut PathBuilder,
    cx: f64,
    cy: f64,
    r: f64,
    a0: f64,
    a1: f64,
    sx: f64,
    sy: f64,
    move_first: bool,
) {
    let sweep = a1 - a0;
    let steps = ((sweep.abs() / (TAU / 128.0)).ceil() as usize).clamp(4, 192);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let ang = a0 + t * sweep;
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
    if let Some((sa, sb)) = sector_screen {
        if r_in <= 0.5 {
            pb.move_to((cx * sx) as f32, (cy * sy) as f32);
            push_arc_polyline(&mut pb, cx, cy, r_out, sa, sb, sx, sy, false);
            pb.close();
        } else {
            push_arc_polyline(&mut pb, cx, cy, r_out, sa, sb, sx, sy, true);
            push_arc_polyline(&mut pb, cx, cy, r_in, sb, sa, sx, sy, false);
            pb.close();
        }
    } else if r_in <= 0.5 {
        push_arc_polyline(&mut pb, cx, cy, r_out, 0.0, TAU, sx, sy, true);
        pb.close();
    } else {
        push_arc_polyline(&mut pb, cx, cy, r_out, 0.0, TAU, sx, sy, true);
        pb.close();
        push_arc_polyline(&mut pb, cx, cy, r_in, TAU, 0.0, sx, sy, true);
        pb.close();
    }
    pb.finish()
}

pub(super) fn is_polar_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    match series {
        SeriesSpec::Line { .. }
        | SeriesSpec::Bar { .. }
        | SeriesSpec::FillBetween { .. }
        | SeriesSpec::ErrorBar { .. }
        | SeriesSpec::Histogram { .. } => true,
        SeriesSpec::Scatter {
            c_values, colormap, ..
        } => {
            if c_values.is_some() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                spec.resolve_colormap(name).is_ok()
            } else {
                true
            }
        }
        SeriesSpec::Contour { colormap, .. } => spec.resolve_colormap(colormap).is_ok(),
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            nrows,
            ncols,
            colormap,
            ..
        } => {
            x_edges.len() == ncols + 1
                && y_edges.len() == nrows + 1
                && spec.resolve_colormap(colormap).is_ok()
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_polar_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    let mapper = PolarMapperDirect::from_axes(ax, al, sx, sy);
    let polar = &ax.config.polar;
    let cx = mapper.cx;
    let cy = mapper.cy;
    let radius = mapper.radius;

    let sector_deg = polar.thetalim.and_then(|(a, b)| {
        let span = (b - a).abs();
        if a.is_finite() && b.is_finite() && span > 1e-6 && span < 360.0 - 1e-6 {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });
    let sector_screen = sector_deg.map(|(t0, t1)| {
        let s0 = mapper.screen_angle(t0.to_radians());
        let s1 = mapper.screen_angle(t1.to_radians());
        if s0 <= s1 { (s0, s1) } else { (s1, s0) }
    });
    let r_inner = if mapper.r_origin < mapper.r_min {
        mapper
            .r_to_pt(mapper.r_min)
            .unwrap_or(0.0)
            .clamp(0.0, (radius - 1.0).max(0.0))
    } else {
        0.0
    };
    let is_annular = r_inner > 0.5 && sector_screen.is_none();
    let fill_rule = if is_annular {
        FillRule::EvenOdd
    } else {
        FillRule::Winding
    };

    let Some(region_path) = build_polar_region_path(cx, cy, r_inner, radius, sector_screen, sx, sy)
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

    let r_ticks_owned;
    let r_ticks = if mapper.r_scale_log
        && !matches!(ax.config.yscale, ScaleKind::Log { .. })
        && ax.config.y_locator.is_none()
        && ax.config.yticks.is_none()
    {
        r_ticks_owned = compute_ticks(
            mapper.log_lo(),
            mapper.r_max,
            &ScaleKind::Log { base: 10.0 },
            5,
        );
        &r_ticks_owned
    } else {
        &al.y_ticks
    };

    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| match ax.config.x_locator.as_ref() {
            Some(LocatorSpec::Multiple { base, .. }) if base.is_finite() && *base > 0.0 => {
                Some(*base)
            }
            _ => None,
        })
        .unwrap_or_else(|| {
            if let Some((t0, t1)) = sector_deg {
                let span = (t1 - t0).abs();
                if span <= 60.0 {
                    15.0
                } else if span <= 135.0 {
                    30.0
                } else {
                    45.0
                }
            } else {
                45.0
            }
        });

    let mut spoke_degs = Vec::new();
    if let Some((t0, t1)) = sector_deg {
        let k_min = (t0 / step_deg).ceil() as i32;
        let k_max = (t1 / step_deg).floor() as i32;
        for k in k_min..=k_max {
            spoke_degs.push((k as f64) * step_deg);
        }
    } else {
        let mut i = 0i32;
        loop {
            let deg = (i as f64) * step_deg;
            if deg >= 360.0 - 1e-6 || i > 360 {
                break;
            }
            spoke_degs.push(deg);
            i += 1;
        }
    }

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
                for t in &r_ticks.major {
                    if let Some(pr) = mapper.r_to_pt(t.value)
                        && pr > r_inner + 0.5
                        && pr < radius - 0.5
                    {
                        if let Some((sa, sb)) = sector_screen {
                            push_arc_polyline(&mut pb, cx, cy, pr, sa, sb, sx, sy, true);
                        } else {
                            push_arc_polyline(&mut pb, cx, cy, pr, 0.0, TAU, sx, sy, true);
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
                    let rad = mapper.screen_angle(deg.to_radians());
                    let (ca, sa) = (rad.cos(), rad.sin());
                    let x0 = ((cx + r_inner * ca) * sx) as f32;
                    let y0 = ((cy - r_inner * sa) * sy) as f32;
                    let x1 = ((cx + radius * ca) * sx) as f32;
                    let y1 = ((cy - radius * sa) * sy) as f32;
                    pb.move_to(x0, y0);
                    pb.line_to(x1, y1);
                    has_spoke = true;
                }
                if has_spoke && let Some(path) = pb.finish() {
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        }
    }

    // 3. Polar series inside clip_mask (sorted by zorder)
    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    for idx in series_order {
        render_polar_series_direct(
            pixmap,
            spec,
            &ax.series[idx],
            &mapper,
            ax,
            theme,
            scale,
            clip_mask,
        )?;
    }

    // 4. Outer border spine
    let polar_accent = ax.config.x_color.or(ax.config.y_color);
    let edge_col = polar_accent.unwrap_or(theme.axes_edgecolor);
    let theta_tick_col = polar_accent.unwrap_or(theme.tick_color);
    let r_tick_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let edge_lw = theme.axes_linewidth;
    if polar.show_r_border && edge_lw > 0.0 && edge_col.a > 0.0 {
        let paint = solid_paint(edge_col, 1.0, true);
        let stroke = Stroke {
            width: (edge_lw as f32) * scale,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&region_path, &paint, &stroke, Transform::identity(), None);
    }

    // 5. Radial tick labels
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let is_partial = sector_deg.is_some();
    let r_pos_deg = if let Some((t0, _)) = sector_deg {
        t0
    } else {
        polar.r_label_pos_deg
    };
    let label_angle = mapper.screen_angle(r_pos_deg.to_radians());
    let (ext_nx, ext_ny, r_align) = if is_partial {
        let nx = dir_sign * label_angle.sin();
        let ny = dir_sign * label_angle.cos();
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
    let ext_pad = if is_partial { 5.5 } else { 0.0 };
    let r_fs = (theme.tick_label_size * 0.92).max(6.0);
    let thin_radial = radius < 55.0;
    let min_r_sep = (r_fs * 1.45).max(11.5);
    let mut last_r_pt: Option<f64> = None;

    let mut placed_r_boxes: Vec<(f64, f64, f64, f64)> = Vec::new();
    let min_pr = if is_partial && r_inner > 0.5 {
        r_inner - 0.5
    } else {
        r_inner + 2.0
    };
    for t in &r_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if let Some(pr) = mapper.r_to_pt(t.value)
            && pr >= min_pr
            && pr <= radius + 0.5
        {
            let lx = cx + pr * label_angle.cos() + ext_nx * ext_pad;
            let ly = cy - pr * label_angle.sin() + ext_ny * ext_pad;
            if thin_radial {
                if let Some(prev) = last_r_pt
                    && (pr - prev).abs() < min_r_sep
                {
                    continue;
                }
                let (tw, th) = estimate_text_size(&t.label, r_fs, false);
                let (x0, y0, x1, y1) = (lx - 0.5 * tw, ly - 0.5 * th, lx + 0.5 * tw, ly + 0.5 * th);
                if placed_r_boxes.iter().any(|&(ox0, oy0, ox1, oy1)| {
                    x0 < ox1 + 2.0 && x1 + 2.0 > ox0 && y0 < oy1 + 1.5 && y1 + 1.5 > oy0
                }) {
                    continue;
                }
                placed_r_boxes.push((x0, y0, x1, y1));
                last_r_pt = Some(pr);
            }
            labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: lx,
                y_pt: ly,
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
    }

    // 6. Angular (theta) tick labels
    let theta_fs = theme.tick_label_size;
    let label_pad = 4.0;
    for (spoke_idx, &deg) in spoke_degs.iter().enumerate() {
        let lbl = match ax.config.x_formatter.as_ref() {
            Some(FormatterSpec::Null) => continue,
            Some(fmt) => format_tick_with_spec(deg, &ScaleKind::Linear, step_deg, fmt, spoke_idx),
            None => {
                if (deg - deg.round()).abs() < 1e-6 {
                    format!("{}°", deg.round() as i64)
                } else {
                    format!("{deg:.1}°")
                }
            }
        };
        if lbl.is_empty() {
            continue;
        }
        let rad = mapper.screen_angle(deg.to_radians());
        let (ca, sa) = (rad.cos(), rad.sin());
        let (_, th) = estimate_text_size(&lbl, theta_fs, false);
        let r_lbl = radius + label_pad;
        let lx = cx + r_lbl * ca;
        let mut ly = cy - r_lbl * sa;
        if sa.abs() > 0.7 {
            ly -= sa.signum() * 0.35 * th;
        }
        let align = if ca > 0.25 {
            TextAlign::Left
        } else if ca < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        labels.push(TextLabel {
            text: lbl,
            x_pt: lx,
            y_pt: ly,
            font_size_pt: theta_fs,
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

    // 7. Titles & ABC labels
    if let Some(title) = &al.title {
        push_positioned_label(labels, title);
    }
    for t in &al.extra_titles {
        push_positioned_label(labels, t);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned_label(labels, abc);
    }

    // Flush polar labels cleanly
    let _ = (dpi, font_stack, flush_labels_to_pixmap);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_polar_series_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &PolarMapperDirect,
    ax: &AxesSpec,
    theme: &Theme,
    scale: f32,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    let axes_hatch = ax.config.hatch;
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let eff_a = (color.a * alpha).clamp(0.0, 1.0);
            let has_custom_dash = dash_pattern
                .as_ref()
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            if (*linestyle != LineStyle::None || has_custom_dash) && *linewidth > 0.0 && eff_a > 0.0
            {
                let mut pb = PathBuilder::new();
                let mut started = false;
                let mut has_seg = false;
                let mut prev: Option<(f64, f64)> = None;
                for i in 0..n {
                    let th = x[i];
                    let rv = y[i];
                    if let Some((px, py)) = mapper.map_point_px(th, rv) {
                        if !started {
                            pb.move_to(px, py);
                            started = true;
                        } else {
                            if let (StepMode::Post, Some((pth, pr))) = (step, prev) {
                                if let Some((mx, my)) = mapper.map_point_px(th, pr) {
                                    pb.line_to(mx, my);
                                }
                                let _ = pth;
                            } else if let (StepMode::Pre, Some((pth, _))) = (step, prev)
                                && let Some((mx, my)) = mapper.map_point_px(pth, rv)
                            {
                                pb.line_to(mx, my);
                            }
                            pb.line_to(px, py);
                            has_seg = true;
                        }
                        prev = Some((th, rv));
                    } else {
                        started = false;
                        prev = None;
                    }
                }
                if has_seg && let Some(path) = pb.finish() {
                    let paint = solid_paint(*color, *alpha, true);
                    let is_dashed = has_custom_dash || !linestyle.dash_array(*linewidth).is_empty();
                    let skia_cap = match capstyle {
                        Some(plotato_style::LineCap::Butt) => LineCap::Butt,
                        Some(plotato_style::LineCap::Round) => LineCap::Round,
                        Some(plotato_style::LineCap::Square) => LineCap::Square,
                        None if is_dashed => LineCap::Butt,
                        None => LineCap::Round,
                    };
                    let stroke = make_stroke_custom(
                        (*linewidth as f32) * scale,
                        skia_cap,
                        LineJoin::Round,
                        *linestyle,
                        *linewidth,
                        dash_pattern.as_deref(),
                        *dash_offset,
                        scale,
                    );
                    pixmap.stroke_path(
                        &path,
                        &paint,
                        &stroke,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let mfc = markerfacecolor.unwrap_or(*color);
                let mec = *markeredgecolor;
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
                for i in 0..n {
                    if let Some((px, py)) = mapper.map_point_px(x[i], y[i]) {
                        draw_marker_px(
                            pixmap,
                            *marker,
                            px,
                            py,
                            (*markersize as f32) * scale,
                            mfc,
                            mec,
                            (mew as f32) * scale,
                            *alpha,
                            Some(clip_mask),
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
            let n = x.len().min(y.len());
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                let cm = spec
                    .resolve_colormap(name)
                    .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cm, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            let ew_px = (*edgewidth as f32) * scale;
            for i in 0..n {
                let Some((px, py)) = mapper.map_point_px(x[i], y[i]) else {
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
                let pt_col = if let Some((cv, ref cm, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cm.sample(ax.config.color_norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                draw_marker_px(
                    pixmap,
                    *marker,
                    px,
                    py,
                    (area.sqrt() as f32) * scale,
                    pt_col,
                    *edgecolor,
                    ew_px,
                    *alpha,
                    Some(clip_mask),
                );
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
            hatch,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
            let eff_hatch = resolve_hatch(*hatch, axes_hatch);
            let hatch_col = resolve_hatch_color(*color, fill_alpha, *edgecolor, theme);
            let ew_px = (*edgewidth as f32) * scale;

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
                let r0 = mapper.r_to_pt(b).unwrap_or(0.0);
                let Some(r1) = mapper.r_to_pt(b + h) else {
                    continue;
                };
                let (r_in, r_out) = (r0.min(r1), r0.max(r1));
                if r_out - r_in <= 0.0 {
                    continue;
                }
                let a0 = mapper.screen_angle(th - half_w);
                let a1 = mapper.screen_angle(th + half_w);
                let (sa, sb) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
                let Some(path) = build_polar_region_path(
                    mapper.cx,
                    mapper.cy,
                    r_in,
                    r_out,
                    Some((sa, sb)),
                    mapper.sx,
                    mapper.sy,
                ) else {
                    continue;
                };
                if fill_alpha > 0.0 {
                    let paint = solid_paint(*color, *alpha, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        Some(clip_mask),
                    );
                }
                if !eff_hatch.is_none() {
                    fill_path_with_hatch(
                        pixmap,
                        &path,
                        eff_hatch,
                        hatch_col,
                        *alpha,
                        scale,
                        Some(clip_mask),
                    );
                }
                if let Some(ec) = edgecolor
                    && ew_px > 0.0
                    && ec.a * alpha > 0.0
                {
                    let paint = solid_paint(*ec, *alpha, true);
                    let stroke = Stroke {
                        width: ew_px,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(
                        &path,
                        &paint,
                        &stroke,
                        Transform::identity(),
                        Some(clip_mask),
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
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
                return Ok(());
            }
            let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
            let eff_hatch = resolve_hatch(*hatch, axes_hatch);
            let hatch_col = resolve_hatch_color(*color, fill_alpha, *edgecolor, theme);
            let ew_px = (theme.patch_linewidth as f32) * scale;
            let r0 = mapper.r_to_pt(0.0).unwrap_or(0.0);
            for (i, &c) in hist.counts.iter().enumerate() {
                let Some(r1) = mapper.r_to_pt(c) else {
                    continue;
                };
                let (r_in, r_out) = (r0.min(r1), r0.max(r1));
                let a0 = mapper.screen_angle(hist.edges[i]);
                let a1 = mapper.screen_angle(hist.edges[i + 1]);
                let (sa, sb) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
                if let Some(path) = build_polar_region_path(
                    mapper.cx,
                    mapper.cy,
                    r_in,
                    r_out,
                    Some((sa, sb)),
                    mapper.sx,
                    mapper.sy,
                ) {
                    if fill_alpha > 0.0 {
                        let paint = solid_paint(*color, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if !eff_hatch.is_none() {
                        fill_path_with_hatch(
                            pixmap,
                            &path,
                            eff_hatch,
                            hatch_col,
                            *alpha,
                            scale,
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && ew_px > 0.0
                        && ec.a * alpha > 0.0
                    {
                        let paint = solid_paint(*ec, *alpha, true);
                        let stroke = Stroke {
                            width: ew_px,
                            line_join: LineJoin::Round,
                            ..Stroke::default()
                        };
                        pixmap.stroke_path(
                            &path,
                            &paint,
                            &stroke,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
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
            hatch,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            if n < 2 {
                return Ok(());
            }
            let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
            let eff_hatch = resolve_hatch(*hatch, axes_hatch);
            let hatch_col = resolve_hatch_color(*color, fill_alpha, *edgecolor, theme);
            let ew_px = (*edgewidth as f32) * scale;
            let mut pb = PathBuilder::new();
            let mut pts1 = Vec::with_capacity(n);
            let mut pts2 = Vec::with_capacity(n);
            for i in 0..n {
                if let (Some(p1), Some(p2)) = (
                    mapper.map_point_px(x[i], y1[i]),
                    mapper.map_point_px(x[i], y2[i]),
                ) {
                    pts1.push(p1);
                    pts2.push(p2);
                }
            }
            if pts1.len() >= 2 {
                pb.move_to(pts1[0].0, pts1[0].1);
                for &(px, py) in &pts1[1..] {
                    pb.line_to(px, py);
                }
                for &(px, py) in pts2.iter().rev() {
                    pb.line_to(px, py);
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    if fill_alpha > 0.0 {
                        let paint = solid_paint(*color, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if !eff_hatch.is_none() {
                        fill_path_with_hatch(
                            pixmap,
                            &path,
                            eff_hatch,
                            hatch_col,
                            *alpha,
                            scale,
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && ew_px > 0.0
                        && ec.a * alpha > 0.0
                    {
                        let paint = solid_paint(*ec, *alpha, true);
                        let stroke = Stroke {
                            width: ew_px,
                            ..Stroke::default()
                        };
                        pixmap.stroke_path(
                            &path,
                            &paint,
                            &stroke,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }
            }
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            yerr,
            yerr_low,
            color,
            ecolor,
            linewidth,
            elinewidth,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let err_col = ecolor.unwrap_or(*color);
            let stem_lw = elinewidth
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| linewidth.max(0.8));
            let st = Stroke {
                width: (stem_lw as f32) * scale,
                line_cap: LineCap::Round,
                ..Stroke::default()
            };
            for i in 0..n {
                let up = yerr
                    .as_deref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(0.0);
                let dn = yerr_low
                    .as_deref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(up);
                if let (Some((x0, y0)), Some((x1, y1))) = (
                    mapper.map_point_px(x[i], y[i] - dn),
                    mapper.map_point_px(x[i], y[i] + up),
                ) {
                    stroke_segment(
                        pixmap,
                        x0,
                        y0,
                        x1,
                        y1,
                        err_col,
                        *alpha,
                        &st,
                        Some(clip_mask),
                    );
                }
                if *marker != MarkerShape::None
                    && *markersize > 0.0
                    && let Some((px, py)) = mapper.map_point_px(x[i], y[i])
                {
                    draw_marker_px(
                        pixmap,
                        *marker,
                        px,
                        py,
                        (*markersize as f32) * scale,
                        *color,
                        None,
                        0.0,
                        *alpha,
                        Some(clip_mask),
                    );
                }
            }
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            if *nrows == 0
                || *ncols == 0
                || x_edges.len() != *ncols + 1
                || y_edges.len() != *nrows + 1
                || z.len() != *nrows * *ncols
            {
                return Ok(());
            }
            let cmap = spec
                .resolve_colormap(colormap)
                .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
            let (lo, hi) = resolve_vmin_vmax(z, *vmin, *vmax);
            let eff_a = alpha.clamp(0.0, 1.0);
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
            for r in 0..*nrows {
                for c in 0..*ncols {
                    let val = z[r * *ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let Some(r0) = mapper.r_to_pt(y_edges[r]) else {
                        continue;
                    };
                    let Some(r1) = mapper.r_to_pt(y_edges[r + 1]) else {
                        continue;
                    };
                    let (r_in, r_out) = (r0.min(r1), r0.max(r1));
                    let a0 = mapper.screen_angle(x_edges[c]);
                    let a1 = mapper.screen_angle(x_edges[c + 1]);
                    let (sa, sb) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
                    let Some(path) = build_polar_region_path(
                        mapper.cx,
                        mapper.cy,
                        r_in,
                        r_out,
                        Some((sa, sb)),
                        mapper.sx,
                        mapper.sy,
                    ) else {
                        continue;
                    };
                    let col = cmap.sample(ax.config.color_norm.normalize(val, lo, hi));
                    if col.a * eff_a > 0.0 {
                        let paint = solid_paint(col, eff_a, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && eff_lw > 0.0
                        && ec.a * eff_a > 0.0
                    {
                        let paint = solid_paint(*ec, eff_a, true);
                        let stroke = Stroke {
                            width: (eff_lw as f32) * scale,
                            ..Stroke::default()
                        };
                        pixmap.stroke_path(
                            &path,
                            &paint,
                            &stroke,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }
            }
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
            linestyles,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return Ok(());
            }
            let cmap = spec
                .resolve_colormap(colormap)
                .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
            let (zmin, zmax) = resolve_vmin_vmax(z, None, None);
            let mut resolved_levels: Vec<f64> =
                levels.iter().copied().filter(|v| v.is_finite()).collect();
            resolved_levels.sort_by(|a, b| a.total_cmp(b));
            resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            if resolved_levels.is_empty() || (*filled && resolved_levels.len() < 2) {
                let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    resolved_levels = nice;
                } else {
                    let span = if (zmax - zmin).abs() < 1e-15 {
                        1.0
                    } else {
                        zmax - zmin
                    };
                    resolved_levels = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
                }
            }
            let lo = vmin
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| resolved_levels.first().copied().unwrap_or(zmin));
            let hi = vmax
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| resolved_levels.last().copied().unwrap_or(zmax));
            let eff_a = alpha.clamp(0.0, 1.0);
            if *filled {
                let n_inner = resolved_levels.len().saturating_sub(1);
                if n_inner == 0 {
                    return Ok(());
                }
                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = resolved_levels[0];
                let last = resolved_levels[n_inner];
                let mut bands: Vec<(f64, f64, Color)> = Vec::new();
                if extend_min {
                    bands.push((zmin.min(first) - 1e6, first, cmap.sample(0.0)));
                }
                for b in 0..n_inner {
                    let blo = resolved_levels[b];
                    let bhi = resolved_levels[b + 1];
                    let col =
                        cmap.sample(ax.config.color_norm.normalize(0.5 * (blo + bhi), lo, hi));
                    bands.push((blo, bhi, col));
                }
                if extend_max {
                    bands.push((last, zmax.max(last) + 1e6, cmap.sample(1.0)));
                }
                let mut band_builders: Vec<(PathBuilder, bool)> = (0..bands.len())
                    .map(|_| (PathBuilder::new(), false))
                    .collect();
                let get_pt = |r: usize, c: usize| -> Option<([f64; 2], f64)> {
                    let v = z[r * *ncols + c];
                    let (th, rv) = if is_1d {
                        (x[c], y[r])
                    } else {
                        let idx = r * *ncols + c;
                        (x[idx], y[idx])
                    };
                    if !v.is_finite() {
                        return None;
                    }
                    let (px, py) = mapper.map_point_px(th, rv)?;
                    Some(([px as f64, py as f64], v))
                };
                for r in 0..(*nrows - 1) {
                    for c in 0..(*ncols - 1) {
                        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                            get_pt(r, c),
                            get_pt(r, c + 1),
                            get_pt(r + 1, c + 1),
                            get_pt(r + 1, c),
                        ) else {
                            continue;
                        };
                        for tri in [[p0, p1, p2], [p0, p2, p3]] {
                            let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                            let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                            for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                                if tmax < blo || tmin > bhi {
                                    continue;
                                }
                                let mut poly = [(0.0_f64, 0.0_f64); 8];
                                let n_pts = clip_tri_to_band_stack(&tri, blo, bhi, &mut poly);
                                if n_pts < 3 {
                                    continue;
                                }
                                let (ref mut pb, ref mut has_any) = band_builders[b];
                                pb.move_to(poly[0].0 as f32, poly[0].1 as f32);
                                for pt in &poly[1..n_pts] {
                                    pb.line_to(pt.0 as f32, pt.1 as f32);
                                }
                                pb.close();
                                *has_any = true;
                            }
                        }
                    }
                }
                for ((pb, has_any), (_, _, col)) in band_builders.into_iter().zip(bands.into_iter())
                {
                    if has_any
                        && col.a * eff_a > 0.0
                        && let Some(path) = pb.finish()
                    {
                        let paint = solid_paint(col, eff_a, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }
            } else if *linewidth > 0.0 {
                let contour_levels = compute_contours(x, y, z, *nrows, *ncols, &resolved_levels);
                let lw_px = (*linewidth as f32) * scale;
                for (lvl_idx, cl) in contour_levels.iter().enumerate() {
                    if cl.polylines.is_empty() {
                        continue;
                    }
                    let col = cmap.sample(ax.config.color_norm.normalize(cl.level, lo, hi));
                    let ls = linestyles
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .map(|s| s[lvl_idx % s.len()])
                        .unwrap_or(LineStyle::Solid);
                    if ls == LineStyle::None || col.a * eff_a <= 0.0 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    let mut has_any = false;
                    for pl in &cl.polylines {
                        let mut started = false;
                        for &p in pl {
                            if let Some((px, py)) = mapper.map_point_px(p[0], p[1]) {
                                if !started {
                                    pb.move_to(px, py);
                                    started = true;
                                } else {
                                    pb.line_to(px, py);
                                    has_any = true;
                                }
                            } else {
                                started = false;
                            }
                        }
                    }
                    if has_any && let Some(path) = pb.finish() {
                        let paint = solid_paint(col, eff_a, true);
                        let stroke = make_stroke(
                            lw_px,
                            LineCap::Round,
                            LineJoin::Round,
                            ls,
                            *linewidth,
                            scale,
                        );
                        pixmap.stroke_path(
                            &path,
                            &paint,
                            &stroke,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
