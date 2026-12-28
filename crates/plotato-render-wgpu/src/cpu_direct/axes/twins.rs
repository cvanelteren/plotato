//! Direct CPU rasterization of twin-X, twin-Y, and extra twin axes series, chrome, and annotations.

use plotato_core::{AxesSpec, FigureSpec, Side, TwinKind};
use plotato_layout::{AxesLayout, TwinAxisLayout, resolve_spine_coord};
use plotato_style::{FontWeight, TextAlign, TickDirection, estimate_text_size};
use resvg::tiny_skia::{LineCap, PathBuilder, Pixmap, Stroke, Transform};

use crate::WgpuError;
use crate::cpu_direct::patches::{
    render_axes_annotations_direct, render_axes_series_and_patches_direct,
};
use crate::cpu_direct::primitives::{
    DirectMapper, push_positioned_label, solid_paint, stroke_segment,
};
use crate::cpu_direct::{ClipCtx, RenderCtx};
use crate::text::TextLabel;

use super::tick_endpoints;

#[derive(Clone, Copy)]
pub(super) struct HostSpines {
    pub(super) left: bool,
    pub(super) right: bool,
    pub(super) top: bool,
    pub(super) bottom: bool,
}

struct TwinTarget<'a> {
    host_ax: &'a AxesSpec,
    al: &'a AxesLayout,
    twin: &'a AxesSpec,
    tl: &'a TwinAxisLayout,
    host_spines: HostSpines,
}

fn build_twin_mapper<'a>(
    host_ax: &'a AxesSpec,
    al: &AxesLayout,
    twin: &'a AxesSpec,
    tl: &TwinAxisLayout,
    kind: TwinKind,
    ctx: &RenderCtx<'_>,
) -> DirectMapper<'a> {
    match kind {
        TwinKind::TwinX => DirectMapper::new(
            al.plot_box,
            (al.x_bounds, tl.bounds),
            (&host_ax.config.xscale, &twin.config.yscale),
            (host_ax.config.invert_x, twin.config.invert_y),
            &twin.config.color_norm,
            (ctx.sx, ctx.sy),
        ),
        TwinKind::TwinY => DirectMapper::new(
            al.plot_box,
            (tl.bounds, al.y_bounds),
            (&twin.config.xscale, &host_ax.config.yscale),
            (twin.config.invert_x, host_ax.config.invert_y),
            &twin.config.color_norm,
            (ctx.sx, ctx.sy),
        ),
    }
}

pub(super) fn render_twin_series_and_patches(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    ctx: &RenderCtx<'_>,
    clip: ClipCtx<'_>,
) -> Result<(), WgpuError> {
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = build_twin_mapper(ax, al, tx, tx_layout, TwinKind::TwinX, ctx);
        render_axes_series_and_patches_direct(pixmap, spec, tx, &twin_mapper, ctx, clip)?;
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = build_twin_mapper(ax, al, ty, ty_layout, TwinKind::TwinY, ctx);
        render_axes_series_and_patches_direct(pixmap, spec, ty, &twin_mapper, ctx, clip)?;
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let twin_mapper = build_twin_mapper(ax, al, twin, tl, kind, ctx);
        render_axes_series_and_patches_direct(pixmap, spec, twin, &twin_mapper, ctx, clip)?;
    }
    Ok(())
}

fn render_twin_x_chrome(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    target: &TwinTarget<'_>,
    ctx: &RenderCtx<'_>,
) {
    let pb = target.al.plot_box;
    let theme = ctx.theme;
    let twin = target.twin;
    let tl = target.tl;
    let twin_mapper = build_twin_mapper(target.host_ax, target.al, twin, tl, TwinKind::TwinX, ctx);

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
        target.host_spines.left
    } else {
        target.host_spines.right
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
            width: (theme.axes_linewidth as f32) * ctx.scale,
            line_cap: LineCap::Square,
            ..Stroke::default()
        };
        stroke_segment(
            pixmap,
            ((spine_x * ctx.sx) as f32, (pb.y * ctx.sy) as f32),
            ((spine_x * ctx.sx) as f32, (pb.bottom() * ctx.sy) as f32),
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
    let minor_len = if let Some(v) = twin.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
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
        let x1_px = (x1 * ctx.sx) as f32;
        let x2_px = (x2 * ctx.sx) as f32;
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for t in &tl.ticks.major {
            let py_pt = twin_mapper.map_y_pt(t.value);
            if !py_pt.is_finite() || py_pt < pb.y - 0.5 || py_pt > pb.bottom() + 0.5 {
                continue;
            }
            let py = (py_pt * ctx.sy) as f32;
            tpb.move_to(x1_px, py);
            tpb.line_to(x2_px, py);
            has_ticks = true;
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w as f32) * ctx.scale,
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
        let x1_px = (x1 * ctx.sx) as f32;
        let x2_px = (x2 * ctx.sx) as f32;
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for &mv in &tl.ticks.minor {
            let py_pt = twin_mapper.map_y_pt(mv);
            if !py_pt.is_finite() || py_pt < pb.y - 0.5 || py_pt > pb.bottom() + 0.5 {
                continue;
            }
            let py = (py_pt * ctx.sy) as f32;
            tpb.move_to(x1_px, py);
            tpb.line_to(x2_px, py);
            has_ticks = true;
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(labels, lbl);
    }
}

fn render_twin_y_chrome(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    target: &TwinTarget<'_>,
    ctx: &RenderCtx<'_>,
) {
    let pb = target.al.plot_box;
    let theme = ctx.theme;
    let twin = target.twin;
    let tl = target.tl;
    let twin_mapper = build_twin_mapper(target.host_ax, target.al, twin, tl, TwinKind::TwinY, ctx);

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
        target.host_spines.bottom
    } else {
        target.host_spines.top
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
            width: (theme.axes_linewidth as f32) * ctx.scale,
            line_cap: LineCap::Square,
            ..Stroke::default()
        };
        stroke_segment(
            pixmap,
            ((pb.x * ctx.sx) as f32, (spine_y * ctx.sy) as f32),
            ((pb.right() * ctx.sx) as f32, (spine_y * ctx.sy) as f32),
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
    let minor_len = if let Some(v) = twin.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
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
        let y1_px = (y1 * ctx.sy) as f32;
        let y2_px = (y2 * ctx.sy) as f32;
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for t in &tl.ticks.major {
            let px_pt = twin_mapper.map_x_pt(t.value);
            if !px_pt.is_finite() || px_pt < pb.x - 0.5 || px_pt > pb.right() + 0.5 {
                continue;
            }
            let px = (px_pt * ctx.sx) as f32;
            tpb.move_to(px, y1_px);
            tpb.line_to(px, y2_px);
            has_ticks = true;
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w as f32) * ctx.scale,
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
        let y1_px = (y1 * ctx.sy) as f32;
        let y2_px = (y2 * ctx.sy) as f32;
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for &mv in &tl.ticks.minor {
            let px_pt = twin_mapper.map_x_pt(mv);
            if !px_pt.is_finite() || px_pt < pb.x - 0.5 || px_pt > pb.right() + 0.5 {
                continue;
            }
            let px = (px_pt * ctx.sx) as f32;
            tpb.move_to(px, y1_px);
            tpb.line_to(px, y2_px);
            has_ticks = true;
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(labels, lbl);
    }
}

pub(super) fn render_all_twin_chrome(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    host_spines: HostSpines,
    ctx: &RenderCtx<'_>,
) {
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let target = TwinTarget {
            host_ax: ax,
            al,
            twin: tx,
            tl: tx_layout,
            host_spines,
        };
        render_twin_x_chrome(pixmap, labels, &target, ctx);
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let target = TwinTarget {
            host_ax: ax,
            al,
            twin: ty,
            tl: ty_layout,
            host_spines,
        };
        render_twin_y_chrome(pixmap, labels, &target, ctx);
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let target = TwinTarget {
            host_ax: ax,
            al,
            twin,
            tl,
            host_spines,
        };
        match kind {
            TwinKind::TwinX => render_twin_x_chrome(pixmap, labels, &target, ctx),
            TwinKind::TwinY => render_twin_y_chrome(pixmap, labels, &target, ctx),
        }
    }
}

pub(super) fn render_all_twin_annotations(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let mapper = build_twin_mapper(ax, al, tx, tl, TwinKind::TwinX, ctx);
        render_axes_annotations_direct(pixmap, labels, tx, al, &mapper, ctx)?;
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let mapper = build_twin_mapper(ax, al, ty, tl, TwinKind::TwinY, ctx);
        render_axes_annotations_direct(pixmap, labels, ty, al, &mapper, ctx)?;
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let mapper = build_twin_mapper(ax, al, twin, tl, kind, ctx);
        render_axes_annotations_direct(pixmap, labels, twin, al, &mapper, ctx)?;
    }
    Ok(())
}
