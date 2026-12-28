//! Secondary axes rendering (outward ticks, tick labels, and positioned label).

use super::super::prelude::*;
use super::super::primitives::stroke_line;
use super::DataMapper2D;

pub(super) fn render_secondary_axes(
    surface: &mut Surface<'_>,
    ax_layout: &AxesLayout,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = ax_layout.plot_box;
    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_mark_x = match ax_layout.tick_dir_x.unwrap_or(theme.tick_direction) {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_mark_y = match ax_layout.tick_dir_y.unwrap_or(theme.tick_direction) {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_fs_x = ax_layout
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax_layout
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_ticks_on_top = ax_layout.x_tick_loc == Some(Side::Top);
    let y_ticks_on_right = ax_layout.y_tick_loc == Some(Side::Right);

    let host_x_tick_space = if ax_layout.show_x_ticklabels && !ax_layout.x_ticks.major.is_empty() {
        let theta = ax_layout.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = ax_layout
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, tick_fs_x, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark_x + theme.tick_major_pad + max_h
    } else if !ax_layout.x_ticks.major.is_empty() {
        tick_mark_x
    } else {
        0.0
    };
    let host_y_tick_space = if ax_layout.show_y_ticklabels && !ax_layout.y_ticks.major.is_empty() {
        let theta = ax_layout.tick_rotation_y.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_w = ax_layout
            .y_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, tick_fs_y, false);
                tw * cos_t + th * sin_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark_y + theme.tick_major_pad + max_w
    } else if !ax_layout.y_ticks.major.is_empty() {
        tick_mark_y
    } else {
        0.0
    };

    let mut top_off = if x_ticks_on_top {
        host_x_tick_space
    } else {
        0.0
    } + if let Some(ref ty) = ax_layout.twin_y {
        let ts = if ty.ticks.major.is_empty() {
            0.0
        } else {
            let max_h = ty
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        };
        let ls = ty
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut right_off = if y_ticks_on_right {
        host_y_tick_space
    } else {
        0.0
    } + if let Some(ref tx) = ax_layout.twin_x {
        let ts = if tx.ticks.major.is_empty() {
            0.0
        } else {
            let max_w = tx
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };
        let ls = tx
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut bottom_off = {
        let ts = if x_ticks_on_top {
            0.0
        } else {
            host_x_tick_space
        };
        let ls = ax_layout
            .xlabel
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, l.font_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    };

    let mut left_off = {
        let ts = if y_ticks_on_right {
            0.0
        } else {
            host_y_tick_space
        };
        let ls = ax_layout
            .ylabel
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, l.font_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    };

    let out_tick = theme.tick_major_size;
    let lw = theme.axes_linewidth;
    let ec = theme.axes_edgecolor;

    for sec in &ax_layout.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };
        let label_space = sec
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);

        match sec.side {
            Side::Top => {
                let y_spine = pb.y - top_off;
                stroke_line(
                    surface,
                    [pb.x, y_spine],
                    [pb.right(), y_spine],
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cx) = mapper.map_x(*host_val)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            [cx, y_spine - out_tick],
                            [cx, y_spine],
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                            let ty = y_spine - out_tick - theme.tick_major_pad - 0.5 * th;
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                [cx, ty],
                                AnchoredTextStyle {
                                    font_size: theme.tick_label_size,
                                    weight: FontWeight::Normal,
                                    color: theme.tick_color,
                                    align: TextAlign::Center,
                                    rotation_deg: 0.0,
                                },
                            );
                        }
                    }
                }
                top_off += tick_space + label_space;
            }
            Side::Bottom => {
                let y_spine = pb.bottom() + bottom_off;
                stroke_line(
                    surface,
                    [pb.x, y_spine],
                    [pb.right(), y_spine],
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cx) = mapper.map_x(*host_val)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            [cx, y_spine],
                            [cx, y_spine + out_tick],
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                            let ty = y_spine + out_tick + theme.tick_major_pad + 0.5 * th;
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                [cx, ty],
                                AnchoredTextStyle {
                                    font_size: theme.tick_label_size,
                                    weight: FontWeight::Normal,
                                    color: theme.tick_color,
                                    align: TextAlign::Center,
                                    rotation_deg: 0.0,
                                },
                            );
                        }
                    }
                }
                bottom_off += tick_space + label_space;
            }
            Side::Right => {
                let x_spine = pb.right() + right_off;
                stroke_line(
                    surface,
                    [x_spine, pb.y],
                    [x_spine, pb.bottom()],
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                let lx = x_spine + out_tick + theme.tick_major_pad;
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cy) = mapper.map_y(*host_val)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            [x_spine, cy],
                            [x_spine + out_tick, cy],
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                [lx, cy],
                                AnchoredTextStyle {
                                    font_size: theme.tick_label_size,
                                    weight: FontWeight::Normal,
                                    color: theme.tick_color,
                                    align: TextAlign::Left,
                                    rotation_deg: 0.0,
                                },
                            );
                        }
                    }
                }
                right_off += tick_space + label_space;
            }
            Side::Left => {
                let x_spine = pb.x - left_off;
                stroke_line(
                    surface,
                    [x_spine, pb.y],
                    [x_spine, pb.bottom()],
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                let lx = x_spine - out_tick - theme.tick_major_pad;
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cy) = mapper.map_y(*host_val)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            [x_spine - out_tick, cy],
                            [x_spine, cy],
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                [lx, cy],
                                AnchoredTextStyle {
                                    font_size: theme.tick_label_size,
                                    weight: FontWeight::Normal,
                                    color: theme.tick_color,
                                    align: TextAlign::Right,
                                    rotation_deg: 0.0,
                                },
                            );
                        }
                    }
                }
                left_off += tick_space + label_space;
            }
        }

        if let Some(ref lbl) = sec.label {
            draw_positioned_text(surface, fonts, lbl);
        }
    }
}
