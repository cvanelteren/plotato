//! Secondary axes chrome (spines, outward ticks, tick labels, axis labels) for SVG.

use super::super::{push_spine_line, push_tick_line, tick_endpoints};
use super::spines::SpineGeometry;
use crate::util::{
    ChromeKind, DataMapper2D, SvgTextStyle, adaptive_chrome_ctx, chrome_mark, chrome_tag_since,
    push_positioned_text, push_text,
};
use plotato_core::{AxesSpec, Side};
use plotato_layout::AxesLayout;
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};

pub(super) fn render_secondary_axes(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    host_spines: &SpineGeometry,
) {
    let host_left_drawn = host_spines.spines.left;
    let host_bottom_drawn = host_spines.spines.bottom;
    let host_top_drawn = host_spines.draw_top;
    let host_right_drawn = host_spines.draw_right;
    let pb = al.plot_box;
    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    // Secondary axes always use theme ink: adapt when the roles are default and outward.
    let chrome_ctx = adaptive_chrome_ctx();
    let sec_edge_ok = chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let sec_ticks_ok = chrome_ctx.is_some()
        && theme.tick_direction == TickDirection::Out
        && crate::chrome::tick_ink_adaptive(theme);
    let sec_labels_ok = chrome_ctx.is_some() && crate::chrome::tick_ink_adaptive(theme);
    let sec_axlabel_ok =
        chrome_ctx.is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));

    let mut top_off = if let Some(ty) = al.twin_y.as_deref() {
        let ts = if !ty.ticks.major.is_empty() {
            let max_h = ty
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_out + theme.tick_major_pad + max_h
        } else {
            0.0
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

    let mut right_off = if let Some(tx) = al.twin_x.as_deref() {
        let ts = if !tx.ticks.major.is_empty() {
            let max_w = tx
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_out + theme.tick_major_pad + max_w
        } else {
            0.0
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

    let mut bottom_off = if let Some(lbl) = &al.xlabel {
        let (_, lh) = estimate_text_size(&lbl.text, lbl.font_size, false);
        (lbl.y + 0.5 * lh - pb.bottom()).max(0.0)
    } else if al.show_x_ticklabels && !al.x_ticks.major.is_empty() {
        let rot_rad = ax.config.tick_rotation_x.to_radians();
        let sin_t = rot_rad.sin().abs();
        let cos_t = rot_rad.cos().abs();
        let max_h = al
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_out + theme.tick_major_pad + max_h
    } else if !al.x_ticks.major.is_empty() {
        tick_out
    } else {
        0.0
    };

    let mut left_off = if let Some(lbl) = &al.ylabel {
        let (lw, lh) = estimate_text_size(&lbl.text, lbl.font_size, false);
        let (sr, cr) = lbl.rotation_deg.to_radians().sin_cos();
        let ext_x = lw * cr.abs() + lh * sr.abs();
        (pb.x - (lbl.x - 0.5 * ext_x)).max(0.0)
    } else if al.show_y_ticklabels && !al.y_ticks.major.is_empty() {
        let max_w = al
            .y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_out + theme.tick_major_pad + max_w
    } else if !al.y_ticks.major.is_empty() {
        tick_out
    } else {
        0.0
    };

    for sec in &al.secondary_axes {
        let sec_tick_space = if !sec.ticks.is_empty() {
            match sec.side {
                Side::Top | Side::Bottom => {
                    let max_h = sec
                        .ticks
                        .iter()
                        .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                        .fold(0.0_f64, f64::max);
                    tick_out + theme.tick_major_pad + max_h
                }
                Side::Left | Side::Right => {
                    let max_w = sec
                        .ticks
                        .iter()
                        .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                        .fold(0.0_f64, f64::max);
                    tick_out + theme.tick_major_pad + max_w
                }
            }
        } else {
            0.0
        };
        let sec_label_space = sec
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);

        match sec.side {
            Side::Top => {
                let spine_y = pb.y - top_off;
                if (top_off > 1e-6 || !host_top_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, pb.x, spine_y, pb.right(), spine_y, edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(spine_y, theme.tick_major_size, theme.tick_direction, false);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        px,
                        y1,
                        px,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                        let anchor_y = spine_y - tick_out - theme.tick_major_pad - 0.5 * th;
                        let cm = chrome_mark(out, sec_labels_ok);
                        push_text(
                            out,
                            lbl,
                            (px, anchor_y),
                            SvgTextStyle::plain(
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Center,
                                0.0,
                            ),
                        );
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                top_off += sec_tick_space + sec_label_space;
            }
            Side::Bottom => {
                let spine_y = pb.bottom() + bottom_off;
                if (bottom_off > 1e-6 || !host_bottom_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, pb.x, spine_y, pb.right(), spine_y, edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(spine_y, theme.tick_major_size, theme.tick_direction, true);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        px,
                        y1,
                        px,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                        let anchor_y = spine_y + tick_out + theme.tick_major_pad + 0.5 * th;
                        let cm = chrome_mark(out, sec_labels_ok);
                        push_text(
                            out,
                            lbl,
                            (px, anchor_y),
                            SvgTextStyle::plain(
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Center,
                                0.0,
                            ),
                        );
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                bottom_off += sec_tick_space + sec_label_space;
            }
            Side::Right => {
                let spine_x = pb.right() + right_off;
                if (right_off > 1e-6 || !host_right_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, spine_x, pb.y, spine_x, pb.bottom(), edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(spine_x, theme.tick_major_size, theme.tick_direction, true);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        x1,
                        py,
                        x2,
                        py,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let label_x = spine_x + tick_out + theme.tick_major_pad;
                        let cm = chrome_mark(out, sec_labels_ok);
                        push_text(
                            out,
                            lbl,
                            (label_x, py),
                            SvgTextStyle::plain(
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Left,
                                0.0,
                            ),
                        );
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                right_off += sec_tick_space + sec_label_space;
            }
            Side::Left => {
                let spine_x = pb.x - left_off;
                if (left_off > 1e-6 || !host_left_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, spine_x, pb.y, spine_x, pb.bottom(), edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(spine_x, theme.tick_major_size, theme.tick_direction, false);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        x1,
                        py,
                        x2,
                        py,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let label_x = spine_x - tick_out - theme.tick_major_pad;
                        let cm = chrome_mark(out, sec_labels_ok);
                        push_text(
                            out,
                            lbl,
                            (label_x, py),
                            SvgTextStyle::plain(
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Right,
                                0.0,
                            ),
                        );
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                left_off += sec_tick_space + sec_label_space;
            }
        }

        if let Some(lbl) = &sec.label {
            let cm = chrome_mark(out, sec_axlabel_ok);
            push_positioned_text(out, lbl);
            chrome_tag_since(out, cm, ChromeKind::Text);
        }
    }
}
