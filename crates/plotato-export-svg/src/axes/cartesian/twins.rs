//! Twin-X, Twin-Y, and extra-twin axis chrome (spines, ticks, labels) for SVG.

use super::super::{push_spine_line, push_tick_line, tick_endpoints};
use super::spines::SpineGeometry;
use crate::util::{
    ChromeKind, DataMapper2D, SvgTextStyle, adaptive_chrome_ctx, chrome_mark, chrome_tag_since,
    push_positioned_text, push_text,
};
use plotato_core::{AxesSpec, Side, TwinKind};
use plotato_layout::{AxesLayout, TwinAxisLayout, resolve_spine_coord};
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};

pub(super) fn render_twin_chrome(
    out: &mut String,
    host_ax: &AxesSpec,
    al: &AxesLayout,
    twin_target: (&AxesSpec, &TwinAxisLayout, TwinKind),
    theme: &Theme,
    host_spines: &SpineGeometry,
) {
    let (twin, tl, kind) = twin_target;
    let host_left_drawn = host_spines.spines.left;
    let host_right_drawn = host_spines.draw_right;
    let host_top_drawn = host_spines.draw_top;
    let host_bottom_drawn = host_spines.spines.bottom;
    let pb = al.plot_box;
    // Adaptive embed chrome flags for this twin (explicit colors / inward ticks stay fixed).
    let tc = &twin.config;
    let (twin_axis_col, twin_tick_ov, twin_minor_ov, twin_lbl_ov, twin_axlabel_ov, twin_dir) =
        match kind {
            TwinKind::TwinX => (
                tc.y_color,
                tc.tick_color_y,
                tc.tick_minor_color_y,
                tc.tick_label_color_y,
                tc.ylabel_color,
                tc.tick_dir_y,
            ),
            TwinKind::TwinY => (
                tc.x_color,
                tc.tick_color_x,
                tc.tick_minor_color_x,
                tc.tick_label_color_x,
                tc.xlabel_color,
                tc.tick_dir_x,
            ),
        };
    let chrome_ctx = adaptive_chrome_ctx();
    let twin_edge_ok = twin_axis_col.is_none()
        && chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let twin_ticks_ok = chrome_ctx.is_some()
        && twin_axis_col.is_none()
        && twin_tick_ov.is_none()
        && twin_dir.unwrap_or(theme.tick_direction) == TickDirection::Out
        && crate::chrome::tick_ink_adaptive(theme);
    let twin_minor_ok = twin_ticks_ok && twin_minor_ov.is_none();
    let twin_labels_ok = chrome_ctx.is_some()
        && twin_axis_col.is_none()
        && twin_lbl_ov.is_none()
        && crate::chrome::tick_ink_adaptive(theme);
    let twin_axlabel_ok = chrome_ctx.is_some()
        && twin_axis_col.is_none()
        && twin_axlabel_ov.is_none()
        && chrome_ctx.is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));
    match kind {
        TwinKind::TwinX => {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: al.x_bounds,
                y_bounds: tl.bounds,
                xscale: &host_ax.config.xscale,
                yscale: &twin.config.yscale,
                invert_x: host_ax.config.invert_x,
                invert_y: twin.config.invert_y,
                color_norm: &twin.config.color_norm,
            };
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
                let cm = chrome_mark(out, twin_edge_ok && side_spine_ov.is_none());
                push_spine_line(
                    out,
                    spine_x,
                    pb.y,
                    spine_x,
                    pb.bottom(),
                    spine_col,
                    theme.axes_linewidth,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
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
            for t in &tl.ticks.major {
                let py = twin_mapper.map_y(t.value);
                if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                    continue;
                }
                if major_len > 0.0 && major_w > 0.0 {
                    let (x1, x2) = tick_endpoints(spine_x, major_len, tick_dir, positive_outward);
                    let cm = chrome_mark(out, twin_ticks_ok);
                    push_tick_line(out, x1, py, x2, py, tick_col, major_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                if !t.label.is_empty() {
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
                    let cm = chrome_mark(out, twin_labels_ok);
                    push_text(
                        out,
                        &t.label,
                        (label_x, py),
                        SvgTextStyle::plain(
                            tick_fs,
                            FontWeight::Normal,
                            tick_label_col,
                            align,
                            rot_y,
                        ),
                    );
                    chrome_tag_since(out, cm, ChromeKind::Text);
                }
            }
            if twin
                .config
                .minor_ticks_y
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
            {
                for &mv in &tl.ticks.minor {
                    let py = twin_mapper.map_y(mv);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) = tick_endpoints(spine_x, minor_len, tick_dir, positive_outward);
                    let cm = chrome_mark(out, twin_minor_ok);
                    push_tick_line(out, x1, py, x2, py, minor_tick_col, minor_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            }
            if let Some(lbl) = &tl.label {
                let cm = chrome_mark(out, twin_axlabel_ok);
                push_positioned_text(out, lbl);
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
        }
        TwinKind::TwinY => {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: tl.bounds,
                y_bounds: al.y_bounds,
                xscale: &twin.config.xscale,
                yscale: &host_ax.config.yscale,
                invert_x: twin.config.invert_x,
                invert_y: host_ax.config.invert_y,
                color_norm: &twin.config.color_norm,
            };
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
                let cm = chrome_mark(out, twin_edge_ok && side_spine_ov.is_none());
                push_spine_line(
                    out,
                    pb.x,
                    spine_y,
                    pb.right(),
                    spine_y,
                    spine_col,
                    theme.axes_linewidth,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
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
            for t in &tl.ticks.major {
                let px = twin_mapper.map_x(t.value);
                if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                    continue;
                }
                if major_len > 0.0 && major_w > 0.0 {
                    let (y1, y2) = tick_endpoints(spine_y, major_len, tick_dir, positive_outward);
                    let cm = chrome_mark(out, twin_ticks_ok);
                    push_tick_line(out, px, y1, px, y2, tick_col, major_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                if !t.label.is_empty() {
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
                    let cm = chrome_mark(out, twin_labels_ok);
                    push_text(
                        out,
                        &t.label,
                        (px, anchor_y),
                        SvgTextStyle::plain(
                            tick_fs,
                            FontWeight::Normal,
                            tick_label_col,
                            align,
                            rot_x,
                        ),
                    );
                    chrome_tag_since(out, cm, ChromeKind::Text);
                }
            }
            if twin
                .config
                .minor_ticks_x
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
            {
                for &mv in &tl.ticks.minor {
                    let px = twin_mapper.map_x(mv);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) = tick_endpoints(spine_y, minor_len, tick_dir, positive_outward);
                    let cm = chrome_mark(out, twin_minor_ok);
                    push_tick_line(out, px, y1, px, y2, minor_tick_col, minor_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            }
            if let Some(lbl) = &tl.label {
                let cm = chrome_mark(out, twin_axlabel_ok);
                push_positioned_text(out, lbl);
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
        }
    }
}
