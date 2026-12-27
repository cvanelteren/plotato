//! Secondary axes chrome tessellation for GPU scenes.

use plotato_core::{AxesProjection, AxesSpec, Side};
use plotato_layout::AxesLayout;
use plotato_style::{FontWeight, TextAlign, TickDirection, estimate_text_size};

use crate::tessellate::{DataMapper2D, SceneBuilder, color_to_arr, push_positioned_label};
use crate::text::TextLabel;

/// Render secondary axis spines, outward ticks, tick labels, and positioned axis labels.
pub(crate) fn tessellate_secondary_axes(sb: &mut SceneBuilder<'_>, ax: &AxesSpec, al: &AxesLayout) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let theme = sb.theme;
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let is_pie_only = !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, plotato_core::SeriesSpec::Pie { .. }));
    let hides_cartesian = matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || is_pie_only;

    let xtick_space = if al.show_x_ticklabels && !al.x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = al
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else if !hides_cartesian && !al.x_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let xlabel_space = al
        .xlabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let ytick_space = if al.show_y_ticklabels && !al.y_ticks.major.is_empty() {
        let max_w = al
            .y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else if !hides_cartesian && !al.y_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let ylabel_space = al
        .ylabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let twin_x_space = al
        .twin_x
        .as_deref()
        .map(|tx| {
            let ts = if !tx.ticks.major.is_empty() {
                let max_w = tx
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_w
            } else {
                0.0
            };
            let ls = tx
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let twin_y_space = al
        .twin_y
        .as_deref()
        .map(|ty| {
            let ts = if !ty.ticks.major.is_empty() {
                let max_h = ty
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_h
            } else {
                0.0
            };
            let ls = ty
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let mut top_off = twin_y_space;
    let mut right_off = twin_x_space;
    let mut bottom_off = xtick_space + xlabel_space;
    let mut left_off = ytick_space + ylabel_space;

    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_len = theme.tick_major_size;
    let tick_lw = theme.tick_major_width;

    for sec in &al.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let sec_tick_space = if sec.ticks.is_empty() {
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

        // Draw spine baseline for this secondary axis
        if edge_lw > 0.0 && edge_col[3] > 0.0 {
            match sec.side {
                Side::Top => {
                    let y = pb.y - top_off;
                    sb.b2
                        .push_line_segment(pb.x - hw, y, pb.right() + hw, y, edge_lw, edge_col);
                }
                Side::Bottom => {
                    let y = pb.bottom() + bottom_off;
                    sb.b2
                        .push_line_segment(pb.x - hw, y, pb.right() + hw, y, edge_lw, edge_col);
                }
                Side::Right => {
                    let x = pb.right() + right_off;
                    sb.b2
                        .push_line_segment(x, pb.y - hw, x, pb.bottom() + hw, edge_lw, edge_col);
                }
                Side::Left => {
                    let x = pb.x - left_off;
                    sb.b2
                        .push_line_segment(x, pb.y - hw, x, pb.bottom() + hw, edge_lw, edge_col);
                }
            }
        }

        // Draw outward ticks and tick labels
        for (val, tick_lbl) in &sec.ticks {
            if !val.is_finite() {
                continue;
            }
            let (_, th) = estimate_text_size(tick_lbl, theme.tick_label_size, false);
            match sec.side {
                Side::Top => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let base_y = pb.y - top_off;
                    sb.b2
                        .push_line_segment(px, base_y, px, base_y - tick_len, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: px,
                            y_pt: base_y - tick_mark - theme.tick_major_pad - 0.5 * th,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Center,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
                Side::Bottom => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let base_y = pb.bottom() + bottom_off;
                    sb.b2
                        .push_line_segment(px, base_y, px, base_y + tick_len, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: px,
                            y_pt: base_y + tick_mark + theme.tick_major_pad + 0.5 * th,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Center,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
                Side::Right => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let base_x = pb.right() + right_off;
                    sb.b2
                        .push_line_segment(base_x, py, base_x + tick_len, py, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: base_x + tick_mark + theme.tick_major_pad,
                            y_pt: py,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Left,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
                Side::Left => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let base_x = pb.x - left_off;
                    sb.b2
                        .push_line_segment(base_x, py, base_x - tick_len, py, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: base_x - tick_mark - theme.tick_major_pad,
                            y_pt: py,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Right,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
            }
        }

        let sec_label_space = sec
            .label
            .as_ref()
            .map(|lbl| {
                push_positioned_label(&mut sb.labels, lbl);
                let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                theme.label_pad + h
            })
            .unwrap_or(0.0);

        let total = sec_tick_space + sec_label_space;
        match sec.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }
    }
}
