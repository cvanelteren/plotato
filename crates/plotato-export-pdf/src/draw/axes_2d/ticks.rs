//! 2D axes host ticks and tick labels.

use super::super::prelude::*;
use super::super::primitives::{push_line_to_builder, stroke_builder};
use super::Axes2dCtx;
use super::spines::{SpineGeometry, draw_spines};
use super::twins::{render_twin_x_frame, render_twin_y_frame};

pub(super) fn tick_in_out(size: f64, dir: TickDirection) -> (f64, f64) {
    match dir {
        TickDirection::Out => (0.0, size),
        TickDirection::In => (size, 0.0),
        TickDirection::InOut => (0.5 * size, 0.5 * size),
    }
}

pub(super) fn out_reserve_dir(size: f64, dir: TickDirection) -> f64 {
    match dir {
        TickDirection::Out | TickDirection::InOut => size,
        TickDirection::In => 0.0,
    }
}

pub(super) fn render_frame_and_ticks(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>) {
    let geom = draw_spines(surface, ctx);
    render_host_x_ticks(surface, ctx, &geom);
    render_host_y_ticks(surface, ctx, &geom);
    render_twin_x_frame(surface, ctx);
    render_twin_y_frame(surface, ctx);
}

fn render_host_x_ticks(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>, g: &SpineGeometry) {
    let ax = ctx.ax;
    let ax_layout = ctx.ax_layout;
    let theme = ctx.theme;
    let pb = ax_layout.plot_box;

    let dir_x = ax_layout.tick_dir_x.unwrap_or(theme.tick_direction);
    let hide_x_ticks = ax_layout.xtick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        ax_layout
            .xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_w_x = ax_layout
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_major_width);
    let minor_len_x = if hide_x_ticks {
        0.0
    } else if let Some(v) = ax_layout.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax_layout.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_w_x = if ax_layout.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let (tick_in_x, tick_out_x) = tick_in_out(major_len_x, dir_x);
    let (minor_in_x, minor_out_x) = tick_in_out(minor_len_x, dir_x);
    let out_reserve_x = out_reserve_dir(major_len_x, dir_x);
    let tick_fs_x = ax_layout
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_x_font = ax_layout.tick_label_weight_x.unwrap_or(FontWeight::Normal);

    let (x_ticks_bot, x_ticks_top) =
        resolve_x_tick_sides(ax_layout.x_tick_loc, ax_layout.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        ax_layout.show_x_ticklabels,
        ax_layout.x_tick_loc,
        ax_layout.xtick_loc,
        ax_layout.xtick_label_loc,
    );
    let draw_x_ticks_bot = x_ticks_bot
        && (g.draw_x_bottom
            || ax_layout.x_tick_loc == Some(Side::Bottom)
            || matches!(ax_layout.xtick_loc, Some(TickLoc::Bottom | TickLoc::Both)));
    let draw_x_ticks_top = x_ticks_top
        && (g.draw_x_top
            || ax_layout.x_tick_loc == Some(Side::Top)
            || matches!(ax_layout.xtick_loc, Some(TickLoc::Top | TickLoc::Both)));

    for (draw_side, x_tick_y, is_top) in [
        (draw_x_ticks_bot, g.y_xspine, false),
        (draw_x_ticks_top, pb.y, true),
    ] {
        if !draw_side {
            continue;
        }
        let (ty0, ty1) = if is_top {
            (x_tick_y - tick_out_x, x_tick_y + tick_in_x)
        } else {
            (x_tick_y - tick_in_x, x_tick_y + tick_out_x)
        };
        let (my0, my1) = if is_top {
            (x_tick_y - minor_out_x, x_tick_y + minor_in_x)
        } else {
            (x_tick_y - minor_in_x, x_tick_y + minor_out_x)
        };
        if major_len_x > 0.0 {
            let mut pb_maj = PathBuilder::new();
            for (idx, tick) in ax_layout.x_ticks.major.iter().enumerate() {
                if !ax.config.xtick_line_visible(idx, is_top) {
                    continue;
                }
                if let Some(cx) = ctx.mapper.map_x(tick.value)
                    && cx >= g.sx0 - 0.5
                    && cx <= g.sx1 + 0.5
                {
                    push_line_to_builder(&mut pb_maj, [cx, ty0], [cx, ty1]);
                }
            }
            stroke_builder(
                surface,
                pb_maj,
                g.x_tick_col,
                major_w_x,
                &[],
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
        if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) && minor_len_x > 0.0 {
            let mut pb_min = PathBuilder::new();
            for &v in &ax_layout.x_ticks.minor {
                if let Some(cx) = ctx.mapper.map_x(v)
                    && cx >= g.sx0 - 0.5
                    && cx <= g.sx1 + 0.5
                {
                    push_line_to_builder(&mut pb_min, [cx, my0], [cx, my1]);
                }
            }
            stroke_builder(
                surface,
                pb_min,
                g.x_minor_tick_col,
                minor_w_x,
                &[],
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
    }

    if x_lbls_bot || x_lbls_top {
        let rot = if ax_layout.tick_rotation_x.is_finite() {
            -ax_layout.tick_rotation_x
        } else {
            0.0
        };
        let cos_t = rot.to_radians().cos().abs();
        for (idx, tick) in ax_layout.x_ticks.major.iter().enumerate() {
            if tick.label.is_empty() || !ax.config.xtick_label_is_visible(idx) {
                continue;
            }
            if let Some(cx) = ctx.mapper.map_x(tick.value)
                && cx >= g.sx0 - 1.0
                && cx <= g.sx1 + 1.0
            {
                let th = tick_fs_x * 1.22;
                if x_lbls_bot {
                    let out_off = if draw_x_ticks_bot { out_reserve_x } else { 0.0 };
                    let ty = g.y_xspine + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                    let aln = if rot > 1e-6 {
                        TextAlign::Left
                    } else if rot < -1e-6 {
                        TextAlign::Right
                    } else {
                        TextAlign::Center
                    };
                    draw_text_anchored(
                        surface,
                        ctx.fonts,
                        &tick.label,
                        [cx, ty],
                        AnchoredTextStyle {
                            font_size: tick_fs_x,
                            weight: tick_w_x_font,
                            color: g.x_tick_label_col,
                            align: aln,
                            rotation_deg: rot,
                        },
                    );
                }
                if x_lbls_top {
                    let out_off = if draw_x_ticks_top { out_reserve_x } else { 0.0 };
                    let ty = pb.y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                    let aln = if rot > 1e-6 {
                        TextAlign::Right
                    } else if rot < -1e-6 {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };
                    draw_text_anchored(
                        surface,
                        ctx.fonts,
                        &tick.label,
                        [cx, ty],
                        AnchoredTextStyle {
                            font_size: tick_fs_x,
                            weight: tick_w_x_font,
                            color: g.x_tick_label_col,
                            align: aln,
                            rotation_deg: rot,
                        },
                    );
                }
            }
        }
    }
}

fn render_host_y_ticks(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>, g: &SpineGeometry) {
    let ax = ctx.ax;
    let ax_layout = ctx.ax_layout;
    let theme = ctx.theme;
    let pb = ax_layout.plot_box;

    let dir_y = ax_layout.tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_y_ticks = ax_layout.ytick_loc == Some(TickLoc::Neither);
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        ax_layout
            .ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_w_y = ax_layout
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_major_width);
    let minor_len_y = if hide_y_ticks {
        0.0
    } else if let Some(v) = ax_layout.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax_layout.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_w_y = if ax_layout.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let (tick_in_y, tick_out_y) = tick_in_out(major_len_y, dir_y);
    let (minor_in_y, minor_out_y) = tick_in_out(minor_len_y, dir_y);
    let out_reserve_y = out_reserve_dir(major_len_y, dir_y);
    let tick_fs_y = ax_layout
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_y_font = ax_layout.tick_label_weight_y.unwrap_or(FontWeight::Normal);

    let (y_ticks_left, y_ticks_right) =
        resolve_y_tick_sides(ax_layout.y_tick_loc, ax_layout.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        ax_layout.show_y_ticklabels,
        ax_layout.y_tick_loc,
        ax_layout.ytick_loc,
        ax_layout.ytick_label_loc,
    );
    let draw_y_ticks_left = y_ticks_left
        && (g.draw_y_left
            || ax_layout.y_tick_loc == Some(Side::Left)
            || matches!(ax_layout.ytick_loc, Some(TickLoc::Left | TickLoc::Both)));
    let draw_y_ticks_right = y_ticks_right
        && (g.draw_y_right
            || ax_layout.y_tick_loc == Some(Side::Right)
            || matches!(ax_layout.ytick_loc, Some(TickLoc::Right | TickLoc::Both)));

    for (draw_side, y_tick_x, is_right) in [
        (draw_y_ticks_left, g.x_yspine, false),
        (draw_y_ticks_right, pb.right(), true),
    ] {
        if !draw_side {
            continue;
        }
        let (tx0, tx1) = if is_right {
            (y_tick_x - tick_in_y, y_tick_x + tick_out_y)
        } else {
            (y_tick_x - tick_out_y, y_tick_x + tick_in_y)
        };
        let (mx0, mx1) = if is_right {
            (y_tick_x - minor_in_y, y_tick_x + minor_out_y)
        } else {
            (y_tick_x - minor_out_y, y_tick_x + minor_in_y)
        };
        if major_len_y > 0.0 {
            let mut pb_maj = PathBuilder::new();
            for (idx, tick) in ax_layout.y_ticks.major.iter().enumerate() {
                if !ax.config.ytick_line_visible(idx, is_right) {
                    continue;
                }
                if let Some(cy) = ctx.mapper.map_y(tick.value)
                    && cy >= g.sy0 - 0.5
                    && cy <= g.sy1 + 0.5
                {
                    push_line_to_builder(&mut pb_maj, [tx0, cy], [tx1, cy]);
                }
            }
            stroke_builder(
                surface,
                pb_maj,
                g.y_tick_col,
                major_w_y,
                &[],
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
        if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) && minor_len_y > 0.0 {
            let mut pb_min = PathBuilder::new();
            for &v in &ax_layout.y_ticks.minor {
                if let Some(cy) = ctx.mapper.map_y(v)
                    && cy >= g.sy0 - 0.5
                    && cy <= g.sy1 + 0.5
                {
                    push_line_to_builder(&mut pb_min, [mx0, cy], [mx1, cy]);
                }
            }
            stroke_builder(
                surface,
                pb_min,
                g.y_minor_tick_col,
                minor_w_y,
                &[],
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
    }

    if y_lbls_left || y_lbls_right {
        let rot_y = ax_layout.tick_rotation_y;
        let rotated_y = rot_y.is_finite() && rot_y.abs() > 1e-4;
        let theta_y = rot_y.to_radians().abs();
        let cos_y = theta_y.cos();
        let sin_y = theta_y.sin();
        for (idx, tick) in ax_layout.y_ticks.major.iter().enumerate() {
            if tick.label.is_empty() || !ax.config.ytick_label_is_visible(idx) {
                continue;
            }
            if let Some(cy) = ctx.mapper.map_y(tick.value)
                && cy >= g.sy0 - 1.0
                && cy <= g.sy1 + 1.0
            {
                for (show_side, y_tick_x, is_right) in [
                    (y_lbls_left, g.x_yspine, false),
                    (y_lbls_right, pb.right(), true),
                ] {
                    if !show_side {
                        continue;
                    }
                    if rotated_y {
                        let tw =
                            ctx.fonts
                                .measure_line_width(&tick.label, tick_fs_y, tick_w_y_font);
                        let th = tick_fs_y * 1.22;
                        let proj_w = tw * cos_y + th * sin_y;
                        let cx_lbl = if is_right {
                            y_tick_x + out_reserve_y + theme.tick_major_pad + 0.5 * proj_w
                        } else {
                            y_tick_x - out_reserve_y - theme.tick_major_pad - 0.5 * proj_w
                        };
                        draw_text_anchored(
                            surface,
                            ctx.fonts,
                            &tick.label,
                            [cx_lbl, cy],
                            AnchoredTextStyle {
                                font_size: tick_fs_y,
                                weight: tick_w_y_font,
                                color: g.y_tick_label_col,
                                align: TextAlign::Center,
                                rotation_deg: -rot_y,
                            },
                        );
                    } else {
                        let (label_x, align) = if is_right {
                            (
                                y_tick_x + out_reserve_y + theme.tick_major_pad,
                                TextAlign::Left,
                            )
                        } else {
                            (
                                y_tick_x - out_reserve_y - theme.tick_major_pad,
                                TextAlign::Right,
                            )
                        };
                        draw_text_anchored(
                            surface,
                            ctx.fonts,
                            &tick.label,
                            [label_x, cy],
                            AnchoredTextStyle {
                                font_size: tick_fs_y,
                                weight: tick_w_y_font,
                                color: g.y_tick_label_col,
                                align,
                                rotation_deg: 0.0,
                            },
                        );
                    }
                }
            }
        }
    }
}
