//! Twin-X, Twin-Y, and extra-twin axis chrome (spines, ticks, labels) for SVG.

use super::super::{push_spine_line, push_tick_line, tick_endpoints};
use super::spines::SpineGeometry;
use crate::util::{
    ChromeKind, DataMapper2D, SvgTextStyle, adaptive_chrome_ctx, chrome_mark, chrome_tag_since,
    push_positioned_text, push_text,
};
use plotato_core::axes_chrome::twins::{HostSpinesDrawn, resolve_twin_chrome};
use plotato_core::axes_chrome::{TickLabelPlacement, place_x_tick_label, place_y_tick_label};
use plotato_core::display_list::DisplayRect;
use plotato_core::{AxesSpec, Side, TwinKind};
use plotato_layout::{AxesLayout, TwinAxisLayout};
use plotato_style::{FontWeight, Theme, TickDirection};

pub(super) fn render_twin_chrome(
    out: &mut String,
    host_ax: &AxesSpec,
    al: &AxesLayout,
    twin_target: (&AxesSpec, &TwinAxisLayout, TwinKind),
    theme: &Theme,
    host_spines: &SpineGeometry,
) {
    let (twin, tl, kind) = twin_target;
    let pb = al.plot_box;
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

    let r = resolve_twin_chrome(
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        twin,
        kind,
        tl.side,
        tl.spine_pos_pt,
        HostSpinesDrawn {
            left: host_spines.spines.left,
            right: host_spines.draw_right,
            top: host_spines.draw_top,
            bottom: host_spines.spines.bottom,
        },
        theme,
    );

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
            let is_left = r.side == Side::Left;
            if r.draw_spine_respecting_host {
                let cm = chrome_mark(out, twin_edge_ok && !r.has_side_spine_override);
                push_spine_line(
                    out,
                    r.spine_pos,
                    pb.y,
                    r.spine_pos,
                    pb.bottom(),
                    r.spine_col,
                    theme.axes_linewidth,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            for t in &tl.ticks.major {
                let py = twin_mapper.map_y(t.value);
                if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                    continue;
                }
                if r.major_len > 0.0 && r.major_w > 0.0 {
                    let (x1, x2) =
                        tick_endpoints(r.spine_pos, r.major_len, r.tick_dir, r.positive_outward);
                    let cm = chrome_mark(out, twin_ticks_ok);
                    push_tick_line(out, x1, py, x2, py, r.tick_col, r.major_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                if !t.label.is_empty() {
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
                    let cm = chrome_mark(out, twin_labels_ok);
                    push_text(
                        out,
                        &t.label,
                        (label_x, py),
                        SvgTextStyle::plain(
                            r.tick_fs,
                            FontWeight::Normal,
                            r.tick_label_col,
                            align,
                            rot_y,
                        ),
                    );
                    chrome_tag_since(out, cm, ChromeKind::Text);
                }
            }
            if r.minor_ticks_enabled && r.minor_len > 0.0 && r.minor_w > 0.0 {
                for &mv in &tl.ticks.minor {
                    let py = twin_mapper.map_y(mv);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(r.spine_pos, r.minor_len, r.tick_dir, r.positive_outward);
                    let cm = chrome_mark(out, twin_minor_ok);
                    push_tick_line(out, x1, py, x2, py, r.minor_tick_col, r.minor_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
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
            let is_bottom = r.side == Side::Bottom;
            if r.draw_spine_respecting_host {
                let cm = chrome_mark(out, twin_edge_ok && !r.has_side_spine_override);
                push_spine_line(
                    out,
                    pb.x,
                    r.spine_pos,
                    pb.right(),
                    r.spine_pos,
                    r.spine_col,
                    theme.axes_linewidth,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            for t in &tl.ticks.major {
                let px = twin_mapper.map_x(t.value);
                if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                    continue;
                }
                if r.major_len > 0.0 && r.major_w > 0.0 {
                    let (y1, y2) =
                        tick_endpoints(r.spine_pos, r.major_len, r.tick_dir, r.positive_outward);
                    let cm = chrome_mark(out, twin_ticks_ok);
                    push_tick_line(out, px, y1, px, y2, r.tick_col, r.major_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                if !t.label.is_empty() {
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
                    let cm = chrome_mark(out, twin_labels_ok);
                    push_text(
                        out,
                        &t.label,
                        (px, anchor_y),
                        SvgTextStyle::plain(
                            r.tick_fs,
                            FontWeight::Normal,
                            r.tick_label_col,
                            align,
                            rot_x,
                        ),
                    );
                    chrome_tag_since(out, cm, ChromeKind::Text);
                }
            }
            if r.minor_ticks_enabled && r.minor_len > 0.0 && r.minor_w > 0.0 {
                for &mv in &tl.ticks.minor {
                    let px = twin_mapper.map_x(mv);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(r.spine_pos, r.minor_len, r.tick_dir, r.positive_outward);
                    let cm = chrome_mark(out, twin_minor_ok);
                    push_tick_line(out, px, y1, px, y2, r.minor_tick_col, r.minor_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            }
        }
    }

    if let Some(lbl) = &tl.label {
        let cm = chrome_mark(out, twin_axlabel_ok);
        push_positioned_text(out, lbl);
        chrome_tag_since(out, cm, ChromeKind::Text);
    }
}
