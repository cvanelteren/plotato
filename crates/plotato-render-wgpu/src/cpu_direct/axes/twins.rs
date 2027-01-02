//! Direct CPU rasterization of twin-X, twin-Y, and extra twin axes series, chrome, and annotations.

use plotato_core::axes_chrome::twins::{HostSpinesDrawn, resolve_twin_chrome};
use plotato_core::axes_chrome::{TickLabelPlacement, place_x_tick_label, place_y_tick_label};
use plotato_core::display_list::DisplayRect;
use plotato_core::{AxesSpec, FigureSpec, Side, TwinKind};
use plotato_layout::{AxesLayout, TwinAxisLayout};
use plotato_style::{Color, FontWeight};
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

pub(super) type HostSpines = HostSpinesDrawn;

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

fn stroke_tick_batch(
    pixmap: &mut Pixmap,
    vertical: bool,
    span_px: (f32, f32),
    positions_px: impl Iterator<Item = f32>,
    col: Color,
    width_pt: f64,
    ctx: &RenderCtx<'_>,
) {
    let mut tpb = PathBuilder::new();
    let mut has_ticks = false;
    for pos in positions_px {
        if vertical {
            tpb.move_to(pos, span_px.0);
            tpb.line_to(pos, span_px.1);
        } else {
            tpb.move_to(span_px.0, pos);
            tpb.line_to(span_px.1, pos);
        }
        has_ticks = true;
    }
    if has_ticks && let Some(path) = tpb.finish() {
        let paint = solid_paint(col, 1.0, true);
        let stroke = Stroke {
            width: (width_pt as f32) * ctx.scale,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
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
    let r = resolve_twin_chrome(
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        twin,
        TwinKind::TwinX,
        tl.side,
        tl.spine_pos_pt,
        target.host_spines,
        theme,
    );
    let is_left = r.side == Side::Left;

    if r.draw_spine_respecting_host {
        let st = Stroke {
            width: (theme.axes_linewidth as f32) * ctx.scale,
            line_cap: LineCap::Square,
            ..Stroke::default()
        };
        stroke_segment(
            pixmap,
            ((r.spine_pos * ctx.sx) as f32, (pb.y * ctx.sy) as f32),
            ((r.spine_pos * ctx.sx) as f32, (pb.bottom() * ctx.sy) as f32),
            r.spine_col,
            1.0,
            &st,
            None,
        );
    }

    if r.major_len > 0.0 && r.major_w > 0.0 && r.tick_col.a > 0.0 {
        let (x1, x2) = tick_endpoints(r.spine_pos, r.major_len, r.tick_dir, r.positive_outward);
        let ys = tl.ticks.major.iter().filter_map(|t| {
            let py = twin_mapper.map_y_pt(t.value);
            (py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5)
                .then_some((py * ctx.sy) as f32)
        });
        stroke_tick_batch(
            pixmap,
            false,
            ((x1 * ctx.sx) as f32, (x2 * ctx.sx) as f32),
            ys,
            r.tick_col,
            r.major_w,
            ctx,
        );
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
        let (label_x, align, rot_y) = place_y_tick_label(
            &t.label,
            r.spine_pos,
            TickLabelPlacement {
                out_off: r.tick_out,
                tick_pad: theme.tick_major_pad,
                font_size: r.tick_fs,
                bold: false,
                rotation_deg: r.tick_rotation_deg,
            },
            is_left,
        );
        labels.push(TextLabel {
            text: t.label.clone(),
            x_pt: label_x,
            y_pt: py_pt,
            font_size_pt: r.tick_fs,
            weight: FontWeight::Normal,
            color: r.tick_label_col,
            align,
            rotation_deg: rot_y,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        });
    }

    if r.minor_ticks_enabled && r.minor_len > 0.0 && r.minor_w > 0.0 && r.minor_tick_col.a > 0.0 {
        let (x1, x2) = tick_endpoints(r.spine_pos, r.minor_len, r.tick_dir, r.positive_outward);
        let ys = tl.ticks.minor.iter().filter_map(|&mv| {
            let py = twin_mapper.map_y_pt(mv);
            (py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5)
                .then_some((py * ctx.sy) as f32)
        });
        stroke_tick_batch(
            pixmap,
            false,
            ((x1 * ctx.sx) as f32, (x2 * ctx.sx) as f32),
            ys,
            r.minor_tick_col,
            r.minor_w,
            ctx,
        );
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
    let r = resolve_twin_chrome(
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        twin,
        TwinKind::TwinY,
        tl.side,
        tl.spine_pos_pt,
        target.host_spines,
        theme,
    );
    let is_bottom = r.side == Side::Bottom;

    if r.draw_spine_respecting_host {
        let st = Stroke {
            width: (theme.axes_linewidth as f32) * ctx.scale,
            line_cap: LineCap::Square,
            ..Stroke::default()
        };
        stroke_segment(
            pixmap,
            ((pb.x * ctx.sx) as f32, (r.spine_pos * ctx.sy) as f32),
            ((pb.right() * ctx.sx) as f32, (r.spine_pos * ctx.sy) as f32),
            r.spine_col,
            1.0,
            &st,
            None,
        );
    }

    if r.major_len > 0.0 && r.major_w > 0.0 && r.tick_col.a > 0.0 {
        let (y1, y2) = tick_endpoints(r.spine_pos, r.major_len, r.tick_dir, r.positive_outward);
        let xs = tl.ticks.major.iter().filter_map(|t| {
            let px = twin_mapper.map_x_pt(t.value);
            (px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5)
                .then_some((px * ctx.sx) as f32)
        });
        stroke_tick_batch(
            pixmap,
            true,
            ((y1 * ctx.sy) as f32, (y2 * ctx.sy) as f32),
            xs,
            r.tick_col,
            r.major_w,
            ctx,
        );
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
        let (anchor_y, align, rot_x) = place_x_tick_label(
            &t.label,
            r.spine_pos,
            TickLabelPlacement {
                out_off: r.tick_out,
                tick_pad: theme.tick_major_pad,
                font_size: r.tick_fs,
                bold: false,
                rotation_deg: r.tick_rotation_deg,
            },
            is_bottom,
        );
        labels.push(TextLabel {
            text: t.label.clone(),
            x_pt: px_pt,
            y_pt: anchor_y,
            font_size_pt: r.tick_fs,
            weight: FontWeight::Normal,
            color: r.tick_label_col,
            align,
            rotation_deg: rot_x,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        });
    }

    if r.minor_ticks_enabled && r.minor_len > 0.0 && r.minor_w > 0.0 && r.minor_tick_col.a > 0.0 {
        let (y1, y2) = tick_endpoints(r.spine_pos, r.minor_len, r.tick_dir, r.positive_outward);
        let xs = tl.ticks.minor.iter().filter_map(|&mv| {
            let px = twin_mapper.map_x_pt(mv);
            (px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5)
                .then_some((px * ctx.sx) as f32)
        });
        stroke_tick_batch(
            pixmap,
            true,
            ((y1 * ctx.sy) as f32, (y2 * ctx.sy) as f32),
            xs,
            r.minor_tick_col,
            r.minor_w,
            ctx,
        );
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
