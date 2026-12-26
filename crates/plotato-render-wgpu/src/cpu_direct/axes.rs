//! Direct CPU rasterization of 2D Cartesian axes chrome, spines, ticks, grids, and twin axes.

use plotato_core::{AxesSpec, FigureSpec, Side, TickLoc, TwinKind};
use plotato_layout::{
    AxesLayout, PositionedText, TwinAxisLayout, resolve_spine_coord, resolve_x_tick_label_sides,
    resolve_x_tick_sides, resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, LineStyle, TextAlign, Theme, TickDirection,
    estimate_text_size, measure_text_size_for_mode_styled,
};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, PathBuilder, Pixmap, Rect as SkiaRect, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::is_inside_rect;
use super::patches::{
    render_axes_annotations_direct, render_axes_series_and_patches_direct,
    render_axes_series_and_patches_direct_with_grid,
};
use super::primitives::{
    DirectMapper, build_rounded_rect_path, flush_labels_to_pixmap, make_stroke,
    push_positioned_label, solid_paint, stroke_segment,
};

pub(super) fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

#[inline]
pub(super) fn tick_endpoints(
    pos: f64,
    size: f64,
    dir: TickDirection,
    positive_outward: bool,
) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_twin_chrome_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    host_ax: &AxesSpec,
    al: &AxesLayout,
    twin: &AxesSpec,
    tl: &TwinAxisLayout,
    kind: TwinKind,
    theme: &Theme,
    host_left_drawn: bool,
    host_right_drawn: bool,
    host_top_drawn: bool,
    host_bottom_drawn: bool,
    sx: f64,
    sy: f64,
    scale: f32,
) {
    let pb = al.plot_box;
    match kind {
        TwinKind::TwinX => {
            let twin_mapper = DirectMapper::new(
                pb,
                al.x_bounds,
                tl.bounds,
                &host_ax.config.xscale,
                &twin.config.yscale,
                host_ax.config.invert_x,
                twin.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            );
            let side = tl.side.unwrap_or(Side::Right);
            let is_left = side == Side::Left;
            let default_x = if is_left { pb.x } else { pb.right() };
            let spine_x = tl
                .spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord(pb, side, &twin.config.spine_offsets));
            let is_offset = (spine_x - default_x).abs() > 1e-6;
            let draw_spine = twin
                .config
                .spines
                .map(|s| if is_left { s.left } else { s.right })
                .unwrap_or(true);
            let host_drew_same = if is_left {
                host_left_drawn
            } else {
                host_right_drawn
            };
            let side_spine_ov = if is_left {
                twin.config.spine_color_left
            } else {
                twin.config.spine_color_right
            };
            let spine_col = side_spine_ov
                .or(twin.config.y_color)
                .unwrap_or(theme.axes_edgecolor);
            if draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || twin.config.y_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0
            {
                let st = Stroke {
                    width: (theme.axes_linewidth as f32) * scale,
                    line_cap: LineCap::Square,
                    ..Stroke::default()
                };
                stroke_segment(
                    pixmap,
                    (spine_x * sx) as f32,
                    (pb.y * sy) as f32,
                    (spine_x * sx) as f32,
                    (pb.bottom() * sy) as f32,
                    spine_col,
                    1.0,
                    &st,
                    None,
                );
            }

            let tick_col = twin
                .config
                .tick_color_y
                .or(twin.config.y_color)
                .unwrap_or(theme.tick_color);
            let minor_tick_col = twin.config.tick_minor_color_y.unwrap_or(tick_col);
            let tick_label_col = twin
                .config
                .tick_label_color_y
                .or(twin.config.y_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = twin.config.tick_dir_y.unwrap_or(theme.tick_direction);
            let major_len = twin
                .config
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = twin
                .config
                .ytick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len =
                if let Some(v) = twin.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
                    v.max(0.0)
                } else if twin.config.ytick_len_pt.is_some() {
                    major_len * 0.6
                } else {
                    theme.tick_minor_size
                };
            let minor_w = if twin.config.ytick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = twin
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let positive_outward = !is_left;

            if major_len > 0.0 && major_w > 0.0 && tick_col.a > 0.0 {
                let (x1, x2) = tick_endpoints(spine_x, major_len, tick_dir, positive_outward);
                let x1_px = (x1 * sx) as f32;
                let x2_px = (x2 * sx) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for t in &tl.ticks.major {
                    let py_pt = twin_mapper.map_y_pt(t.value);
                    if !py_pt.is_finite() || py_pt < pb.y - 0.5 || py_pt > pb.bottom() + 0.5 {
                        continue;
                    }
                    let py = (py_pt * sy) as f32;
                    tpb.move_to(x1_px, py);
                    tpb.line_to(x2_px, py);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (major_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            for t in &tl.ticks.major {
                let py_pt = twin_mapper.map_y_pt(t.value);
                if !py_pt.is_finite()
                    || py_pt < pb.y - 0.5
                    || py_pt > pb.bottom() + 0.5
                    || t.label.is_empty()
                {
                    continue;
                }
                let rot_y = if twin.config.tick_rotation_y.is_finite() {
                    -twin.config.tick_rotation_y
                } else {
                    0.0
                };
                let (_, th) = estimate_text_size(&t.label, tick_fs, false);
                let sin_t = rot_y.to_radians().sin().abs();
                let (label_x, align) = if is_left {
                    if (rot_y.abs() - 90.0).abs() < 1.0 {
                        (
                            spine_x - tick_out - theme.tick_major_pad - 0.5 * th,
                            TextAlign::Center,
                        )
                    } else {
                        (
                            spine_x - tick_out - theme.tick_major_pad - 0.5 * th * sin_t,
                            TextAlign::Right,
                        )
                    }
                } else if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        spine_x + tick_out + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        spine_x + tick_out + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: tick_fs,
                    weight: FontWeight::Normal,
                    color: tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }

            if twin
                .config
                .minor_ticks_y
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
                && minor_tick_col.a > 0.0
            {
                let (x1, x2) = tick_endpoints(spine_x, minor_len, tick_dir, positive_outward);
                let x1_px = (x1 * sx) as f32;
                let x2_px = (x2 * sx) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for &mv in &tl.ticks.minor {
                    let py_pt = twin_mapper.map_y_pt(mv);
                    if !py_pt.is_finite() || py_pt < pb.y - 0.5 || py_pt > pb.bottom() + 0.5 {
                        continue;
                    }
                    let py = (py_pt * sy) as f32;
                    tpb.move_to(x1_px, py);
                    tpb.line_to(x2_px, py);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(minor_tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (minor_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            if let Some(lbl) = &tl.label {
                push_positioned_label(labels, lbl);
            }
        }
        TwinKind::TwinY => {
            let twin_mapper = DirectMapper::new(
                pb,
                tl.bounds,
                al.y_bounds,
                &twin.config.xscale,
                &host_ax.config.yscale,
                twin.config.invert_x,
                host_ax.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            );
            let side = tl.side.unwrap_or(Side::Top);
            let is_bottom = side == Side::Bottom;
            let default_y = if is_bottom { pb.bottom() } else { pb.y };
            let spine_y = tl
                .spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord(pb, side, &twin.config.spine_offsets));
            let is_offset = (spine_y - default_y).abs() > 1e-6;
            let draw_spine = twin
                .config
                .spines
                .map(|s| if is_bottom { s.bottom } else { s.top })
                .unwrap_or(true);
            let host_drew_same = if is_bottom {
                host_bottom_drawn
            } else {
                host_top_drawn
            };
            let side_spine_ov = if is_bottom {
                twin.config.spine_color_bottom
            } else {
                twin.config.spine_color_top
            };
            let spine_col = side_spine_ov
                .or(twin.config.x_color)
                .unwrap_or(theme.axes_edgecolor);
            if draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || twin.config.x_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0
            {
                let st = Stroke {
                    width: (theme.axes_linewidth as f32) * scale,
                    line_cap: LineCap::Square,
                    ..Stroke::default()
                };
                stroke_segment(
                    pixmap,
                    (pb.x * sx) as f32,
                    (spine_y * sy) as f32,
                    (pb.right() * sx) as f32,
                    (spine_y * sy) as f32,
                    spine_col,
                    1.0,
                    &st,
                    None,
                );
            }

            let tick_col = twin
                .config
                .tick_color_x
                .or(twin.config.x_color)
                .unwrap_or(theme.tick_color);
            let minor_tick_col = twin.config.tick_minor_color_x.unwrap_or(tick_col);
            let tick_label_col = twin
                .config
                .tick_label_color_x
                .or(twin.config.x_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = twin.config.tick_dir_x.unwrap_or(theme.tick_direction);
            let major_len = twin
                .config
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = twin
                .config
                .xtick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len =
                if let Some(v) = twin.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
                    v.max(0.0)
                } else if twin.config.xtick_len_pt.is_some() {
                    major_len * 0.6
                } else {
                    theme.tick_minor_size
                };
            let minor_w = if twin.config.xtick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = twin
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let positive_outward = is_bottom;

            if major_len > 0.0 && major_w > 0.0 && tick_col.a > 0.0 {
                let (y1, y2) = tick_endpoints(spine_y, major_len, tick_dir, positive_outward);
                let y1_px = (y1 * sy) as f32;
                let y2_px = (y2 * sy) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for t in &tl.ticks.major {
                    let px_pt = twin_mapper.map_x_pt(t.value);
                    if !px_pt.is_finite() || px_pt < pb.x - 0.5 || px_pt > pb.right() + 0.5 {
                        continue;
                    }
                    let px = (px_pt * sx) as f32;
                    tpb.move_to(px, y1_px);
                    tpb.line_to(px, y2_px);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (major_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            for t in &tl.ticks.major {
                let px_pt = twin_mapper.map_x_pt(t.value);
                if !px_pt.is_finite()
                    || px_pt < pb.x - 0.5
                    || px_pt > pb.right() + 0.5
                    || t.label.is_empty()
                {
                    continue;
                }
                let rot_x = if twin.config.tick_rotation_x.is_finite() {
                    -twin.config.tick_rotation_x
                } else {
                    0.0
                };
                let (_, th) = estimate_text_size(&t.label, tick_fs, false);
                let cos_t = rot_x.to_radians().cos().abs();
                let (anchor_y, align) = if is_bottom {
                    let ay = spine_y + tick_out + theme.tick_major_pad + 0.5 * th * cos_t;
                    let aln = if rot_x > 1e-6 {
                        TextAlign::Left
                    } else if rot_x < -1e-6 {
                        TextAlign::Right
                    } else {
                        TextAlign::Center
                    };
                    (ay, aln)
                } else {
                    let ay = spine_y - tick_out - theme.tick_major_pad - 0.5 * th * cos_t;
                    let aln = if rot_x > 1e-6 {
                        TextAlign::Right
                    } else if rot_x < -1e-6 {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };
                    (ay, aln)
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: anchor_y,
                    font_size_pt: tick_fs,
                    weight: FontWeight::Normal,
                    color: tick_label_col,
                    align,
                    rotation_deg: rot_x,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }

            if twin
                .config
                .minor_ticks_x
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
                && minor_tick_col.a > 0.0
            {
                let (y1, y2) = tick_endpoints(spine_y, minor_len, tick_dir, positive_outward);
                let y1_px = (y1 * sy) as f32;
                let y2_px = (y2 * sy) as f32;
                let mut tpb = PathBuilder::new();
                let mut has_ticks = false;
                for &mv in &tl.ticks.minor {
                    let px_pt = twin_mapper.map_x_pt(mv);
                    if !px_pt.is_finite() || px_pt < pb.x - 0.5 || px_pt > pb.right() + 0.5 {
                        continue;
                    }
                    let px = (px_pt * sx) as f32;
                    tpb.move_to(px, y1_px);
                    tpb.line_to(px, y2_px);
                    has_ticks = true;
                }
                if has_ticks && let Some(path) = tpb.finish() {
                    let paint = solid_paint(minor_tick_col, 1.0, true);
                    let stroke = Stroke {
                        width: (minor_w as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }

            if let Some(lbl) = &tl.label {
                push_positioned_label(labels, lbl);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_styled_positioned_label_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    t: &PositionedText,
    bg: Color,
    theme: &Theme,
    border: bool,
    bbox: bool,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if t.text.is_empty() {
        return Ok(());
    }
    if bbox {
        flush_labels_to_pixmap(pixmap, labels, dpi, font_stack)?;
        let theme_font_stack = theme.font_family_stack();
        let (tw, th) = measure_text_size_for_mode_styled(
            &t.text,
            t.font_size,
            t.weight == FontWeight::Bold,
            false,
            DEFAULT_LINESPACING,
            theme_font_stack.as_ref(),
            crate::text::active_wgpu_text_mode().into(),
        );
        let pad_x = 3.0;
        let pad_y = 1.8;
        let bx = match t.align {
            TextAlign::Left => t.x - pad_x,
            TextAlign::Center => t.x - 0.5 * tw - pad_x,
            TextAlign::Right => t.x - tw - pad_x,
        };
        let by = t.y - 0.5 * th - pad_y;
        let bw = tw + 2.0 * pad_x;
        let bh = th + 2.0 * pad_y;
        if let Some(path) = build_rounded_rect_path(
            (bx * sx) as f32,
            (by * sy) as f32,
            (bw * sx) as f32,
            (bh * sy) as f32,
            1.5 * scale,
        ) {
            let paint = solid_paint(bg, 0.92, true);
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            if theme.axes_edgecolor.a > 0.0 {
                let stroke_paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                let stroke = Stroke {
                    width: 0.5 * scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);
            }
        }
    }
    labels.push(TextLabel {
        text: t.text.clone(),
        x_pt: t.x,
        y_pt: t.y,
        font_size_pt: t.font_size,
        weight: t.weight,
        color: t.color,
        align: t.align,
        rotation_deg: t.rotation_deg,
        border_color: if border { Some(bg) } else { None },
        border_width_pt: if border { 2.5 } else { 0.0 },
        bbox: None,
        linespacing: None,
        italic: false,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_direct(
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
    decimate_lines: bool,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let pb_x_px = (pb.x * sx) as f32;
    let pb_y_px = (pb.y * sy) as f32;
    let pb_w_px = (pb.width * sx) as f32;
    let pb_h_px = (pb.height * sy) as f32;
    let clip_box_px = (pb_x_px, pb_y_px, pb_x_px + pb_w_px, pb_y_px + pb_h_px);

    let mapper = DirectMapper::new(
        pb,
        al.x_bounds,
        al.y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        &ax.config.color_norm,
        sx,
        sy,
    );

    // 1. Axes background rect
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if ax.config.axis_on
        && ax.config.frame_on
        && bg.a > 0.0
        && let Some(rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px)
    {
        let paint = solid_paint(bg, 1.0, false);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }

    // Build single rectangular clip mask for this axes plot_box (reused across axes!)
    clip_mask.data_mut().fill(0);
    if let Some(clip_rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px) {
        let clip_path = PathBuilder::from_rect(clip_rect);
        clip_mask.fill_path(&clip_path, FillRule::Winding, true, Transform::identity());
    }

    // 2. Gridlines (minor + major) inside clip_mask (per-axis X/Y style support)
    let show_grid_x = ax.config.axis_on && ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.axis_on && ax.config.grid_y.unwrap_or(theme.axes_grid);
    let show_minor_grid_x = ax.config.axis_on && al.grid_minor_x;
    let show_minor_grid_y = ax.config.axis_on && al.grid_minor_y;
    let eff_grid_ls_base = al
        .grid_linestyle
        .or(ax.config.grid_linestyle)
        .unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = al
        .grid_linewidth
        .or(ax.config.grid_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = al
        .grid_alpha
        .or(ax.config.grid_alpha)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = al
        .grid_linestyle_x
        .or(ax.config.grid_linestyle_x)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_x = al
        .grid_linewidth_x
        .or(ax.config.grid_linewidth_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x_val = al
        .grid_alpha_x
        .or(ax.config.grid_alpha_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = al
        .grid_color_x
        .or(ax.config.grid_color_x)
        .unwrap_or(eff_grid_color_base);

    let grid_ls_y = al
        .grid_linestyle_y
        .or(ax.config.grid_linestyle_y)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_y = al
        .grid_linewidth_y
        .or(ax.config.grid_linewidth_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y_val = al
        .grid_alpha_y
        .or(ax.config.grid_alpha_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = al
        .grid_color_y
        .or(ax.config.grid_color_y)
        .unwrap_or(eff_grid_color_base);

    let draw_cpu_grid = |pixmap: &mut Pixmap| {
        if show_minor_grid_x
            && grid_ls_x != LineStyle::None
            && grid_alpha_x_val > 0.0
            && grid_lw_x > 0.0
        {
            let grid_alpha = (grid_color_x.a * grid_alpha_x_val).clamp(0.0, 1.0);
            let minor_alpha = (grid_alpha * 0.45).clamp(0.0, 1.0);
            let minor_lw = (grid_lw_x * 0.75).max(0.25);
            if minor_alpha > 0.0 {
                let mut mpb = PathBuilder::new();
                let mut has_minor = false;
                for &mv in &al.x_ticks.minor {
                    let x_pt = mapper.map_x_pt(mv);
                    if x_pt.is_finite() && x_pt >= pb.x - 0.5 && x_pt <= pb.right() + 0.5 {
                        let px = (x_pt * sx) as f32;
                        mpb.move_to(px, pb_y_px);
                        mpb.line_to(px, pb_y_px + pb_h_px);
                        has_minor = true;
                    }
                }
                if has_minor && let Some(path) = mpb.finish() {
                    let mut gc = grid_color_x;
                    gc.a = minor_alpha;
                    let paint = solid_paint(gc, 1.0, true);
                    let stroke = make_stroke(
                        (minor_lw as f32) * scale,
                        LineCap::Butt,
                        LineJoin::Miter,
                        grid_ls_x,
                        minor_lw,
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
        if show_minor_grid_y
            && grid_ls_y != LineStyle::None
            && grid_alpha_y_val > 0.0
            && grid_lw_y > 0.0
        {
            let grid_alpha = (grid_color_y.a * grid_alpha_y_val).clamp(0.0, 1.0);
            let minor_alpha = (grid_alpha * 0.45).clamp(0.0, 1.0);
            let minor_lw = (grid_lw_y * 0.75).max(0.25);
            if minor_alpha > 0.0 {
                let mut mpb = PathBuilder::new();
                let mut has_minor = false;
                for &mv in &al.y_ticks.minor {
                    let y_pt = mapper.map_y_pt(mv);
                    if y_pt.is_finite() && y_pt >= pb.y - 0.5 && y_pt <= pb.bottom() + 0.5 {
                        let py = (y_pt * sy) as f32;
                        mpb.move_to(pb_x_px, py);
                        mpb.line_to(pb_x_px + pb_w_px, py);
                        has_minor = true;
                    }
                }
                if has_minor && let Some(path) = mpb.finish() {
                    let mut gc = grid_color_y;
                    gc.a = minor_alpha;
                    let paint = solid_paint(gc, 1.0, true);
                    let stroke = make_stroke(
                        (minor_lw as f32) * scale,
                        LineCap::Butt,
                        LineJoin::Miter,
                        grid_ls_y,
                        minor_lw,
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
        if show_grid_x && grid_ls_x != LineStyle::None && grid_alpha_x_val > 0.0 && grid_lw_x > 0.0
        {
            let grid_alpha = (grid_color_x.a * grid_alpha_x_val).clamp(0.0, 1.0);
            if grid_alpha > 0.0 {
                let mut gpb = PathBuilder::new();
                let mut has_major = false;
                for t in &al.x_ticks.major {
                    let x_pt = mapper.map_x_pt(t.value);
                    if x_pt.is_finite() && x_pt >= pb.x - 0.5 && x_pt <= pb.right() + 0.5 {
                        let px = (x_pt * sx) as f32;
                        gpb.move_to(px, pb_y_px);
                        gpb.line_to(px, pb_y_px + pb_h_px);
                        has_major = true;
                    }
                }
                if has_major && let Some(path) = gpb.finish() {
                    let mut gc = grid_color_x;
                    gc.a = grid_alpha;
                    let paint = solid_paint(gc, 1.0, true);
                    let stroke = make_stroke(
                        (grid_lw_x as f32) * scale,
                        LineCap::Butt,
                        LineJoin::Miter,
                        grid_ls_x,
                        grid_lw_x,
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
        if show_grid_y && grid_ls_y != LineStyle::None && grid_alpha_y_val > 0.0 && grid_lw_y > 0.0
        {
            let grid_alpha = (grid_color_y.a * grid_alpha_y_val).clamp(0.0, 1.0);
            if grid_alpha > 0.0 {
                let mut gpb = PathBuilder::new();
                let mut has_major = false;
                for t in &al.y_ticks.major {
                    let y_pt = mapper.map_y_pt(t.value);
                    if y_pt.is_finite() && y_pt >= pb.y - 0.5 && y_pt <= pb.bottom() + 0.5 {
                        let py = (y_pt * sy) as f32;
                        gpb.move_to(pb_x_px, py);
                        gpb.line_to(pb_x_px + pb_w_px, py);
                        has_major = true;
                    }
                }
                if has_major && let Some(path) = gpb.finish() {
                    let mut gc = grid_color_y;
                    gc.a = grid_alpha;
                    let paint = solid_paint(gc, 1.0, true);
                    let stroke = make_stroke(
                        (grid_lw_y as f32) * scale,
                        LineCap::Butt,
                        LineJoin::Miter,
                        grid_ls_y,
                        grid_lw_y,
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
    };

    if ax.config.axisbelow == plotato_core::AxisBelow::Below {
        draw_cpu_grid(pixmap);
    }

    // 3. Host series + patches + twin_x/twin_y/extra_twins series & patches inside clip_mask
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
    let need_mid_grid = ax.config.axisbelow == plotato_core::AxisBelow::Line
        && (show_grid_x || show_grid_y || show_minor_grid_x || show_minor_grid_y);
    if need_mid_grid {
        render_axes_series_and_patches_direct_with_grid(
            pixmap,
            spec,
            ax,
            &mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
            Some(&draw_cpu_grid),
        )?;
    } else {
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            ax,
            &mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }

    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = DirectMapper::new(
            pb,
            al.x_bounds,
            tx_layout.bounds,
            &ax.config.xscale,
            &tx.config.yscale,
            ax.config.invert_x,
            tx.config.invert_y,
            &tx.config.color_norm,
            sx,
            sy,
        );
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            tx,
            &twin_mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = DirectMapper::new(
            pb,
            ty_layout.bounds,
            al.y_bounds,
            &ty.config.xscale,
            &ax.config.yscale,
            ty.config.invert_x,
            ax.config.invert_y,
            &ty.config.color_norm,
            sx,
            sy,
        );
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            ty,
            &twin_mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let twin_mapper = match kind {
            TwinKind::TwinX => DirectMapper::new(
                pb,
                al.x_bounds,
                tl.bounds,
                &ax.config.xscale,
                &twin.config.yscale,
                ax.config.invert_x,
                twin.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            ),
            TwinKind::TwinY => DirectMapper::new(
                pb,
                tl.bounds,
                al.y_bounds,
                &twin.config.xscale,
                &ax.config.yscale,
                twin.config.invert_x,
                ax.config.invert_y,
                &twin.config.color_norm,
                sx,
                sy,
            ),
        };
        render_axes_series_and_patches_direct(
            pixmap,
            spec,
            twin,
            &twin_mapper,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
            clip_box_px,
            clip_mask,
            decimate_lines,
        )?;
    }

    if ax.config.axisbelow == plotato_core::AxisBelow::Above {
        draw_cpu_grid(pixmap);
    }

    // 4. Spines (exact parity with plotato-export-svg, including twin_x/twin_y defaults)
    let spines = if ax.config.axis_on && ax.config.frame_on {
        ax.config.spines.unwrap_or(theme.axes_spines)
    } else {
        plotato_style::SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        }
    };
    let twin_x_on_default_right = has_twin_x
        && al.twin_x.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Right) == Side::Right
                && tl
                    .spine_pos_pt
                    .is_none_or(|p| (p - pb.right()).abs() <= 1e-6)
        });
    let twin_y_on_default_top = has_twin_y
        && al.twin_y.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Top) == Side::Top
                && tl.spine_pos_pt.is_none_or(|p| (p - pb.y).abs() <= 1e-6)
        });
    let draw_right = spines.right
        || (twin_x_on_default_right
            && ax
                .twin_x
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.right)
                .unwrap_or(true));
    let draw_top = spines.top
        || (twin_y_on_default_top
            && ax
                .twin_y
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.top)
                .unwrap_or(true));
    let x_sb = al.spine_x_bounds.or(ax.config.x_bounds);
    let y_sb = al.spine_y_bounds.or(ax.config.y_bounds);
    let (sx0, sx1) = if let Some((bx0, bx1)) = x_sb {
        let mx0 = mapper.map_x_pt(bx0);
        let mx1 = mapper.map_x_pt(bx1);
        if mx0.is_finite() && mx1.is_finite() {
            (
                mx0.min(mx1).clamp(pb.x, pb.right()),
                mx0.max(mx1).clamp(pb.x, pb.right()),
            )
        } else {
            (pb.x, pb.right())
        }
    } else {
        (pb.x, pb.right())
    };
    let (sy0, sy1) = if let Some((by0, by1)) = y_sb {
        let my0 = mapper.map_y_pt(by0);
        let my1 = mapper.map_y_pt(by1);
        if my0.is_finite() && my1.is_finite() {
            (
                my0.min(my1).clamp(pb.y, pb.bottom()),
                my0.max(my1).clamp(pb.y, pb.bottom()),
            )
        } else {
            (pb.y, pb.bottom())
        }
    } else {
        (pb.y, pb.bottom())
    };

    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = mapper.map_y_pt(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = mapper.map_x_pt(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let edge_col = theme.axes_edgecolor;
    let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
    let raw_spine_lw = al
        .spine_linewidth
        .or(ax.config.spine_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.axes_linewidth);
    let resolve_side_lw = |side_ov: Option<f64>| -> f64 {
        let raw = side_ov
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(raw_spine_lw);
        if raw.is_finite() && raw > 0.0 {
            raw.min(max_spine_lw)
        } else {
            0.0
        }
    };
    let lw_left = resolve_side_lw(al.spine_lw_left.or(ax.config.spine_lw_left));
    let lw_right = resolve_side_lw(al.spine_lw_right.or(ax.config.spine_lw_right));
    let lw_bottom = resolve_side_lw(al.spine_lw_bottom.or(ax.config.spine_lw_bottom));
    let lw_top = resolve_side_lw(al.spine_lw_top.or(ax.config.spine_lw_top));
    let all_spines_col = if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
        ax.config.x_color
    } else {
        None
    };
    let x_edge_col = ax.config.x_color.unwrap_or(edge_col);
    let y_edge_col = ax.config.y_color.unwrap_or(edge_col);
    let x_tick_col = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_col = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_minor_tick_col = ax.config.tick_minor_color_x.unwrap_or(x_tick_col);
    let y_minor_tick_col = ax.config.tick_minor_color_y.unwrap_or(y_tick_col);
    let x_tick_label_col = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_label_col = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let y_on_right = al.y_tick_loc == Some(Side::Right);

    let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let left_spine_x = if has_left_offset {
        resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
    } else if y_spine_centered {
        y_spine_x
    } else {
        pb.x
    };
    let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);
    let bottom_spine_y = if has_bottom_offset {
        resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
    } else if x_spine_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);

    {
        let make_spine_stroke = |w: f64| Stroke {
            width: (w as f32) * scale,
            line_cap: LineCap::Square,
            ..Stroke::default()
        };
        let left_c = ax.config.spine_color_left.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if y_on_right { edge_col } else { y_edge_col })
        });
        let right_c = ax.config.spine_color_right.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if y_on_right { y_edge_col } else { edge_col })
        });
        let bottom_c = ax.config.spine_color_bottom.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if x_on_top { edge_col } else { x_edge_col })
        });
        let top_c = ax.config.spine_color_top.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if x_on_top { x_edge_col } else { edge_col })
        });

        if sy1 > sy0 && lw_left > 0.0 {
            let st = make_spine_stroke(lw_left);
            if y_spine_centered && !has_left_offset {
                let c = ax.config.spine_color_left.unwrap_or(y_edge_col);
                if spines.left && c.a > 0.0 {
                    stroke_segment(
                        pixmap,
                        (y_spine_x * sx) as f32,
                        (sy0 * sy) as f32,
                        (y_spine_x * sx) as f32,
                        (sy1 * sy) as f32,
                        c,
                        1.0,
                        &st,
                        None,
                    );
                }
            } else if spines.left && left_c.a > 0.0 {
                stroke_segment(
                    pixmap,
                    (left_spine_x * sx) as f32,
                    (sy0 * sy) as f32,
                    (left_spine_x * sx) as f32,
                    (sy1 * sy) as f32,
                    left_c,
                    1.0,
                    &st,
                    None,
                );
            }
        }
        if sx1 > sx0 {
            if lw_bottom > 0.0 {
                let st = make_spine_stroke(lw_bottom);
                if x_spine_centered && !has_bottom_offset {
                    let c = ax.config.spine_color_bottom.unwrap_or(x_edge_col);
                    if spines.bottom && c.a > 0.0 {
                        stroke_segment(
                            pixmap,
                            (sx0 * sx) as f32,
                            (x_spine_y * sy) as f32,
                            (sx1 * sx) as f32,
                            (x_spine_y * sy) as f32,
                            c,
                            1.0,
                            &st,
                            None,
                        );
                    }
                } else if spines.bottom && bottom_c.a > 0.0 {
                    stroke_segment(
                        pixmap,
                        (sx0 * sx) as f32,
                        (bottom_spine_y * sy) as f32,
                        (sx1 * sx) as f32,
                        (bottom_spine_y * sy) as f32,
                        bottom_c,
                        1.0,
                        &st,
                        None,
                    );
                }
            }
            if draw_top && lw_top > 0.0 && top_c.a > 0.0 {
                let st = make_spine_stroke(lw_top);
                stroke_segment(
                    pixmap,
                    (sx0 * sx) as f32,
                    (top_spine_y * sy) as f32,
                    (sx1 * sx) as f32,
                    (top_spine_y * sy) as f32,
                    top_c,
                    1.0,
                    &st,
                    None,
                );
            }
        }
        if sy1 > sy0 && draw_right && lw_right > 0.0 && right_c.a > 0.0 {
            let st = make_spine_stroke(lw_right);
            stroke_segment(
                pixmap,
                (right_spine_x * sx) as f32,
                (sy0 * sy) as f32,
                (right_spine_x * sx) as f32,
                (sy1 * sy) as f32,
                right_c,
                1.0,
                &st,
                None,
            );
        }
    }

    // 5. Major & minor ticks + tick labels
    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = al.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = al.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        al.xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        al.ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = al
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = al
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);

    let x_major_pt: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x_pt(t.value))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_major_pt: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y_pt(t.value))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_pt, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_pt, pb.height);

    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = al.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = al.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if al.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if al.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };

    let x_minor_pt: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x_pt(v))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_minor_pt: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y_pt(v))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_pt, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_pt, pb.height);

    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_x_font = al.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = al.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        al.show_x_ticklabels,
        al.x_tick_loc,
        al.xtick_loc,
        al.xtick_label_loc,
    );
    let x_bot_y = if al.x_tick_loc.is_none() && x_spine_centered && !has_bottom_offset {
        x_spine_y
    } else {
        bottom_spine_y
    };
    let x_top_y = top_spine_y;

    // Batch X major tick strokes
    if major_len_x > 0.0 && major_w_x > 0.0 && x_tick_col.a > 0.0 && (x_ticks_bot || x_ticks_top) {
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for (draw_side, base_y, pos_outward) in
            [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)]
        {
            if !draw_side {
                continue;
            }
            let (y1, y2) = tick_endpoints(base_y, major_len_x, dir_x, pos_outward);
            let y1_px = (y1 * sy) as f32;
            let y2_px = (y2 * sy) as f32;
            for &px_pt in &x_major_pt {
                let px = (px_pt * sx) as f32;
                tpb.move_to(px, y1_px);
                tpb.line_to(px, y2_px);
                has_ticks = true;
            }
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(x_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w_x as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
    if x_lbls_bot || x_lbls_top {
        let rot = if al.tick_rotation_x.is_finite() {
            -al.tick_rotation_x
        } else {
            0.0
        };
        let cos_t = rot.to_radians().cos().abs();
        for t in &al.x_ticks.major {
            let px_pt = mapper.map_x_pt(t.value);
            if !px_pt.is_finite() || px_pt < sx0 - 0.5 || px_pt > sx1 + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, tick_bold_x);
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t,
                    font_size_pt: tick_fs_x,
                    weight: tick_w_x_font,
                    color: x_tick_label_col,
                    align: aln,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t,
                    font_size_pt: tick_fs_x,
                    weight: tick_w_x_font,
                    color: x_tick_label_col,
                    align: aln,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    // X minor ticks
    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && x_minor_tick_col.a > 0.0
        && !x_minor_pt.is_empty()
        && (x_ticks_bot || x_ticks_top)
    {
        let mut tpb = PathBuilder::new();
        for (draw_side, base_y, pos_outward) in
            [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)]
        {
            if !draw_side {
                continue;
            }
            let (y1, y2) = tick_endpoints(base_y, minor_len_x, dir_x, pos_outward);
            let y1_px = (y1 * sy) as f32;
            let y2_px = (y2 * sy) as f32;
            for &px_pt in &x_minor_pt {
                let px = (px_pt * sx) as f32;
                tpb.move_to(px, y1_px);
                tpb.line_to(px, y2_px);
            }
        }
        if let Some(path) = tpb.finish() {
            let paint = solid_paint(x_minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w_x as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(al.y_tick_loc, al.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        al.show_y_ticklabels,
        al.y_tick_loc,
        al.ytick_loc,
        al.ytick_label_loc,
    );
    let y_left_x = if al.y_tick_loc.is_none() && y_spine_centered && !has_left_offset {
        y_spine_x
    } else {
        left_spine_x
    };
    let y_right_x = right_spine_x;

    // Batch Y major tick strokes
    if major_len_y > 0.0 && major_w_y > 0.0 && y_tick_col.a > 0.0 && (y_ticks_left || y_ticks_right)
    {
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for (draw_side, base_x, pos_outward) in [
            (y_ticks_left, y_left_x, false),
            (y_ticks_right, y_right_x, true),
        ] {
            if !draw_side {
                continue;
            }
            let (x1, x2) = tick_endpoints(base_x, major_len_y, dir_y, pos_outward);
            let x1_px = (x1 * sx) as f32;
            let x2_px = (x2 * sx) as f32;
            for &py_pt in &y_major_pt {
                let py = (py_pt * sy) as f32;
                tpb.move_to(x1_px, py);
                tpb.line_to(x2_px, py);
                has_ticks = true;
            }
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(y_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w_y as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
    if y_lbls_left || y_lbls_right {
        let rot_y = if al.tick_rotation_y.is_finite() {
            -al.tick_rotation_y
        } else {
            0.0
        };
        let sin_t = rot_y.to_radians().sin().abs();
        let tick_bold_y = tick_w_y_font == FontWeight::Bold;
        for t in &al.y_ticks.major {
            let py_pt = mapper.map_y_pt(t.value);
            if !py_pt.is_finite() || py_pt < sy0 - 0.5 || py_pt > sy1 + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_y, tick_bold_y);
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: tick_fs_y,
                    weight: tick_w_y_font,
                    color: y_tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: tick_fs_y,
                    weight: tick_w_y_font,
                    color: y_tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    // Y minor ticks
    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && y_minor_tick_col.a > 0.0
        && !y_minor_pt.is_empty()
        && (y_ticks_left || y_ticks_right)
    {
        let mut tpb = PathBuilder::new();
        for (draw_side, base_x, pos_outward) in [
            (y_ticks_left, y_left_x, false),
            (y_ticks_right, y_right_x, true),
        ] {
            if !draw_side {
                continue;
            }
            let (x1, x2) = tick_endpoints(base_x, minor_len_y, dir_y, pos_outward);
            let x1_px = (x1 * sx) as f32;
            let x2_px = (x2 * sx) as f32;
            for &py_pt in &y_minor_pt {
                let py = (py_pt * sy) as f32;
                tpb.move_to(x1_px, py);
                tpb.line_to(x2_px, py);
            }
        }
        if let Some(path) = tpb.finish() {
            let paint = solid_paint(y_minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w_y as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    // 6. Twin-X, Twin-Y, and extra_twins spines, ticks, tick labels & axis labels
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_twin_chrome_direct(
            pixmap,
            labels,
            ax,
            al,
            tx,
            tx_layout,
            TwinKind::TwinX,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
            sx,
            sy,
            scale,
        );
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_twin_chrome_direct(
            pixmap,
            labels,
            ax,
            al,
            ty,
            ty_layout,
            TwinKind::TwinY,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
            sx,
            sy,
            scale,
        );
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        render_twin_chrome_direct(
            pixmap,
            labels,
            ax,
            al,
            twin,
            tl,
            kind,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
            sx,
            sy,
            scale,
        );
    }

    // 7. Annotations (host + twins, using combined host+twin shared-axis transforms)
    render_axes_annotations_direct(
        pixmap,
        labels,
        ax,
        al,
        al.x_bounds,
        al.y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack,
    )?;
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_axes_annotations_direct(
            pixmap,
            labels,
            tx,
            al,
            al.x_bounds,
            tl.bounds,
            &ax.config.xscale,
            &tx.config.yscale,
            ax.config.invert_x,
            tx.config.invert_y,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_axes_annotations_direct(
            pixmap,
            labels,
            ty,
            al,
            tl.bounds,
            al.y_bounds,
            &ty.config.xscale,
            &ax.config.yscale,
            ty.config.invert_x,
            ax.config.invert_y,
            theme,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => {
                render_axes_annotations_direct(
                    pixmap,
                    labels,
                    twin,
                    al,
                    al.x_bounds,
                    tl.bounds,
                    &ax.config.xscale,
                    &twin.config.yscale,
                    ax.config.invert_x,
                    twin.config.invert_y,
                    theme,
                    sx,
                    sy,
                    scale,
                    dpi,
                    font_stack,
                )?;
            }
            TwinKind::TwinY => {
                render_axes_annotations_direct(
                    pixmap,
                    labels,
                    twin,
                    al,
                    tl.bounds,
                    al.y_bounds,
                    &twin.config.xscale,
                    &ax.config.yscale,
                    twin.config.invert_x,
                    ax.config.invert_y,
                    theme,
                    sx,
                    sy,
                    scale,
                    dpi,
                    font_stack,
                )?;
            }
        }
    }

    // 8. Axes labels, outer titles/abc, and inner titles/abc (drawn last on top)
    if let Some(xlabel) = &al.xlabel {
        push_positioned_label(labels, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned_label(labels, ylabel);
    }
    if let Some(title) = &al.title
        && !is_inside_rect(title, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            title,
            bg,
            theme,
            al.title_border,
            al.title_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    for t in &al.extra_titles {
        if !is_inside_rect(t, pb) {
            push_styled_positioned_label_direct(
                pixmap,
                labels,
                t,
                bg,
                theme,
                al.title_border,
                al.title_bbox,
                sx,
                sy,
                scale,
                dpi,
                font_stack,
            )?;
        }
    }
    if let Some(abc) = &al.abc_label
        && !is_inside_rect(abc, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            abc,
            bg,
            theme,
            al.abc_border,
            al.abc_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    if let Some(title) = &al.title
        && is_inside_rect(title, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            title,
            bg,
            theme,
            al.title_border || !al.title_bbox,
            al.title_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }
    for t in &al.extra_titles {
        if is_inside_rect(t, pb) {
            push_styled_positioned_label_direct(
                pixmap,
                labels,
                t,
                bg,
                theme,
                al.title_border || !al.title_bbox,
                al.title_bbox,
                sx,
                sy,
                scale,
                dpi,
                font_stack,
            )?;
        }
    }
    if let Some(abc) = &al.abc_label
        && is_inside_rect(abc, pb)
    {
        push_styled_positioned_label_direct(
            pixmap,
            labels,
            abc,
            bg,
            theme,
            true,
            al.abc_bbox,
            sx,
            sy,
            scale,
            dpi,
            font_stack,
        )?;
    }

    Ok(())
}
