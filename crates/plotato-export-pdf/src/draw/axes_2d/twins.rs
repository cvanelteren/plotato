//! Twin axes coordinate mappers and spine/tick/label rendering.

use plotato_layout::TwinAxisLayout;

use super::super::prelude::*;
use super::super::primitives::stroke_line;
use super::ticks::{out_reserve_dir, tick_in_out};
use super::{Axes2dCtx, DataMapper2D};

pub(super) fn twin_x_mapper<'a>(
    host: &'a AxesSpec,
    host_layout: &AxesLayout,
    tx: &'a AxesSpec,
    tx_layout: &TwinAxisLayout,
) -> DataMapper2D<'a> {
    DataMapper2D {
        plot_box: host_layout.plot_box,
        figure_size_pt: host_layout.figure_size_pt,
        x_bounds: host_layout.x_bounds,
        y_bounds: tx_layout.bounds,
        xscale: &host.config.xscale,
        yscale: &tx.config.yscale,
        invert_x: host.config.invert_x,
        invert_y: tx.config.invert_y,
    }
}

pub(super) fn twin_y_mapper<'a>(
    host: &'a AxesSpec,
    host_layout: &AxesLayout,
    ty: &'a AxesSpec,
    ty_layout: &TwinAxisLayout,
) -> DataMapper2D<'a> {
    DataMapper2D {
        plot_box: host_layout.plot_box,
        figure_size_pt: host_layout.figure_size_pt,
        x_bounds: ty_layout.bounds,
        y_bounds: host_layout.y_bounds,
        xscale: &ty.config.xscale,
        yscale: &host.config.yscale,
        invert_x: ty.config.invert_x,
        invert_y: host.config.invert_y,
    }
}

pub(super) fn extra_twin_mapper<'a>(
    host: &'a AxesSpec,
    host_layout: &AxesLayout,
    twin: &'a AxesSpec,
    tl: &TwinAxisLayout,
) -> DataMapper2D<'a> {
    let kind = tl
        .kind
        .or(twin.twin_kind)
        .unwrap_or(plotato_core::TwinKind::TwinX);
    match kind {
        plotato_core::TwinKind::TwinX => twin_x_mapper(host, host_layout, twin, tl),
        plotato_core::TwinKind::TwinY => twin_y_mapper(host, host_layout, twin, tl),
    }
}

pub(super) fn render_twin_x_frame(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>) {
    let (Some(tx), Some(tx_layout)) = (ctx.ax.twin_x.as_deref(), ctx.ax_layout.twin_x.as_deref())
    else {
        return;
    };
    let pb = ctx.ax_layout.plot_box;
    let theme = ctx.theme;
    let twin_mapper = twin_x_mapper(ctx.ax, ctx.ax_layout, tx, tx_layout);
    let tx_accent = tx.config.y_color;
    if let Some(sc) = tx.config.spine_color_right.or(tx_accent)
        && theme.axes_linewidth > 0.0
        && sc.a > 0.0
    {
        stroke_line(
            surface,
            [pb.right(), pb.y],
            [pb.right(), pb.bottom()],
            sc,
            theme.axes_linewidth,
            &[],
            LineCap::Square,
        );
    }
    let tx_tick_col = tx
        .config
        .tick_color_y
        .or(tx_accent)
        .unwrap_or(theme.tick_color);
    let tx_minor_tick_col = tx.config.tick_minor_color_y.unwrap_or(tx_tick_col);
    let tx_tick_label_col = tx
        .config
        .tick_label_color_y
        .or(tx_accent)
        .unwrap_or(theme.tick_color);
    let tx_tick_fs = tx
        .config
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let (tw_tick_in, tw_tick_out) = tick_in_out(theme.tick_major_size, theme.tick_direction);
    let (tw_min_in, tw_min_out) = tick_in_out(theme.tick_minor_size, theme.tick_direction);
    let tw_out_reserve = out_reserve_dir(theme.tick_major_size, theme.tick_direction);
    let label_x = pb.right() + tw_out_reserve + theme.tick_major_pad;
    for tick in &tx_layout.ticks.major {
        if let Some(cy) = twin_mapper.map_y(tick.value)
            && cy >= pb.y - 0.5
            && cy <= pb.bottom() + 0.5
        {
            stroke_line(
                surface,
                [pb.right() - tw_tick_in, cy],
                [pb.right() + tw_tick_out, cy],
                tx_tick_col,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !tick.label.is_empty() {
                let tx_rot = if tx.config.tick_rotation_y.is_finite() {
                    -tx.config.tick_rotation_y
                } else {
                    0.0
                };
                draw_text_anchored(
                    surface,
                    ctx.fonts,
                    &tick.label,
                    [label_x, cy],
                    AnchoredTextStyle {
                        font_size: tx_tick_fs,
                        weight: FontWeight::Normal,
                        color: tx_tick_label_col,
                        align: TextAlign::Left,
                        rotation_deg: tx_rot,
                    },
                );
            }
        }
    }
    if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
        for &v in &tx_layout.ticks.minor {
            if let Some(cy) = twin_mapper.map_y(v)
                && cy >= pb.y - 0.5
                && cy <= pb.bottom() + 0.5
            {
                stroke_line(
                    surface,
                    [pb.right() - tw_min_in, cy],
                    [pb.right() + tw_min_out, cy],
                    tx_minor_tick_col,
                    theme.tick_minor_width,
                    &[],
                    LineCap::Butt,
                );
            }
        }
    }
    if let Some(ref lbl) = tx_layout.label {
        draw_positioned_text(surface, ctx.fonts, lbl);
    }
}

pub(super) fn render_twin_y_frame(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>) {
    let (Some(ty), Some(ty_layout)) = (ctx.ax.twin_y.as_deref(), ctx.ax_layout.twin_y.as_deref())
    else {
        return;
    };
    let pb = ctx.ax_layout.plot_box;
    let theme = ctx.theme;
    let twin_mapper = twin_y_mapper(ctx.ax, ctx.ax_layout, ty, ty_layout);
    let ty_accent = ty.config.x_color;
    if let Some(sc) = ty.config.spine_color_top.or(ty_accent)
        && theme.axes_linewidth > 0.0
        && sc.a > 0.0
    {
        stroke_line(
            surface,
            [pb.x, pb.y],
            [pb.right(), pb.y],
            sc,
            theme.axes_linewidth,
            &[],
            LineCap::Square,
        );
    }
    let ty_tick_col = ty
        .config
        .tick_color_x
        .or(ty_accent)
        .unwrap_or(theme.tick_color);
    let ty_minor_tick_col = ty.config.tick_minor_color_x.unwrap_or(ty_tick_col);
    let ty_tick_label_col = ty
        .config
        .tick_label_color_x
        .or(ty_accent)
        .unwrap_or(theme.tick_color);
    let ty_tick_fs = ty
        .config
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let (tw_tick_in, tw_tick_out) = tick_in_out(theme.tick_major_size, theme.tick_direction);
    let (tw_min_in, tw_min_out) = tick_in_out(theme.tick_minor_size, theme.tick_direction);
    let tw_out_reserve = out_reserve_dir(theme.tick_major_size, theme.tick_direction);
    let th = ty_tick_fs * 1.22;
    for tick in &ty_layout.ticks.major {
        if let Some(cx) = twin_mapper.map_x(tick.value)
            && cx >= pb.x - 0.5
            && cx <= pb.right() + 0.5
        {
            stroke_line(
                surface,
                [cx, pb.y - tw_tick_out],
                [cx, pb.y + tw_tick_in],
                ty_tick_col,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !tick.label.is_empty() {
                let ty_rot = if ty.config.tick_rotation_x.is_finite() {
                    -ty.config.tick_rotation_x
                } else {
                    0.0
                };
                let cos_t = ty_rot.to_radians().cos().abs();
                let aln = if ty_rot > 1e-6 {
                    TextAlign::Right
                } else if ty_rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                let ty_label_y = pb.y - tw_out_reserve - theme.tick_major_pad - 0.5 * th * cos_t;
                draw_text_anchored(
                    surface,
                    ctx.fonts,
                    &tick.label,
                    [cx, ty_label_y],
                    AnchoredTextStyle {
                        font_size: ty_tick_fs,
                        weight: FontWeight::Normal,
                        color: ty_tick_label_col,
                        align: aln,
                        rotation_deg: ty_rot,
                    },
                );
            }
        }
    }
    if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
        for &v in &ty_layout.ticks.minor {
            if let Some(cx) = twin_mapper.map_x(v)
                && cx >= pb.x - 0.5
                && cx <= pb.right() + 0.5
            {
                stroke_line(
                    surface,
                    [cx, pb.y - tw_min_out],
                    [cx, pb.y + tw_min_in],
                    ty_minor_tick_col,
                    theme.tick_minor_width,
                    &[],
                    LineCap::Butt,
                );
            }
        }
    }
    if let Some(ref lbl) = ty_layout.label {
        draw_positioned_text(surface, ctx.fonts, lbl);
    }
}
