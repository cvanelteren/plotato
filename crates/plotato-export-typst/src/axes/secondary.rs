use super::is_pie_only;
use crate::helpers::{Mapper2D, TypstLabel, push_positioned};
use plotato_core::{AxesProjection, AxesSpec, Side};
use plotato_layout::AxesLayout;
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};
use std::borrow::Cow;

pub(super) fn collect_secondary_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let mapper = Mapper2D {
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
    let hides_cartesian = matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || is_pie_only(ax);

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

        for (val, tick_lbl) in &sec.ticks {
            if tick_lbl.is_empty() || !val.is_finite() {
                continue;
            }
            let (_, th) = estimate_text_size(tick_lbl, theme.tick_label_size, false);
            match sec.side {
                Side::Top => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: px,
                        y: pb.y - top_off - tick_mark - theme.tick_major_pad - 0.5 * th,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Bottom => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: px,
                        y: pb.bottom() + bottom_off + tick_mark + theme.tick_major_pad + 0.5 * th,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Right => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: pb.right() + right_off + tick_mark + theme.tick_major_pad,
                        y: py,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Left => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: pb.x - left_off - tick_mark - theme.tick_major_pad,
                        y: py,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
            }
        }

        let sec_label_space = sec
            .label
            .as_ref()
            .map(|lbl| {
                push_positioned(out, lbl);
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
