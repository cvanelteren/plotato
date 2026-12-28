use super::is_pie_only;
use super::series::{collect_arrow_patch_labels, collect_pie_labels};
use crate::helpers::{
    Mapper2D, TypstLabel, has_user_x_ticklabels, has_user_y_ticklabels, push_positioned,
};
use plotato_core::{AxesSpec, SeriesSpec, Side};
use plotato_layout::AxesLayout;
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};
use std::borrow::Cow;

pub(super) fn collect_axes_2d_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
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

    if is_pie_only(ax) {
        collect_pie_labels(ax, pb, theme, out);
        return;
    }

    collect_pie_labels(ax, pb, theme, out);
    for series in &ax.series {
        if let SeriesSpec::DisplayList { display_list, .. } = series {
            crate::display_list::collect_display_list_labels(display_list, &mapper, out);
        }
    }
    collect_arrow_patch_labels(&ax.patches, &mapper, theme, out);

    collect_primary_xy_tick_labels(ax, al, &mapper, theme, out);
    collect_twin_axes_labels(ax, al, theme, out);
}

fn collect_primary_xy_tick_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    mapper: &Mapper2D<'_>,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let major_len_x = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_len_y = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_out_x = match dir_x {
        TickDirection::Out | TickDirection::InOut => major_len_x,
        TickDirection::In => 0.0,
    };
    let tick_out_y = match dir_y {
        TickDirection::Out | TickDirection::InOut => major_len_y,
        TickDirection::In => 0.0,
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);

    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = mapper.map_y(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = mapper.map_x(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let x_tick_y = if al.x_tick_loc.is_none() && x_spine_centered {
        x_spine_y
    } else if x_on_top {
        pb.y
    } else {
        pb.bottom()
    };

    // X major tick labels
    if al.show_x_ticklabels {
        for t in &al.x_ticks.major {
            let px = mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, false);
            let rot = if al.tick_rotation_x.is_finite() {
                -al.tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            let (anchor_y, align) = if x_on_top {
                let ay = x_tick_y - tick_out_x - theme.tick_major_pad - 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            } else {
                let ay = x_tick_y + tick_out_x + theme.tick_major_pad + 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            };
            let x_tick_label_col = ax
                .config
                .tick_label_color_x
                .or(ax.config.x_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: anchor_y,
                font_size: tick_fs_x,
                weight: FontWeight::Normal,
                color: x_tick_label_col,
                align,
                rotation_deg: rot,
                italic: false,
                is_auto_tick: !has_user_x_ticklabels(ax),
            });
        }
    }

    let y_on_right = al.y_tick_loc == Some(Side::Right);
    let y_tick_x = if al.y_tick_loc.is_none() && y_spine_centered {
        y_spine_x
    } else if y_on_right {
        pb.right()
    } else {
        pb.x
    };

    // Y major tick labels
    if al.show_y_ticklabels {
        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty() {
                continue;
            }
            let rot_y = if al.tick_rotation_y.is_finite() {
                -al.tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = estimate_text_size(&t.label, tick_fs_y, false);
            let sin_t = rot_y.to_radians().sin().abs();
            let (label_x, align) = if y_on_right {
                if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_tick_x + tick_out_y + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_tick_x + tick_out_y + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                }
            } else if (rot_y.abs() - 90.0).abs() < 1.0 {
                (
                    y_tick_x - tick_out_y - theme.tick_major_pad - 0.5 * th,
                    TextAlign::Center,
                )
            } else {
                (
                    y_tick_x - tick_out_y - theme.tick_major_pad - 0.5 * th * sin_t,
                    TextAlign::Right,
                )
            };
            let y_tick_label_col = ax
                .config
                .tick_label_color_y
                .or(ax.config.y_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: label_x,
                y: py,
                font_size: tick_fs_y,
                weight: FontWeight::Normal,
                color: y_tick_label_col,
                align,
                rotation_deg: rot_y,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(ax),
            });
        }
    }
}

fn collect_twin_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };

    // Twin-X right ticks & label
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = Mapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: tx_layout.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        collect_arrow_patch_labels(&tx.patches, &twin_mapper, theme, out);
        for t in &tx_layout.ticks.major {
            let py = twin_mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty() {
                continue;
            }
            let tx_tick_label_col = tx
                .config
                .tick_label_color_y
                .or(tx.config.y_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: pb.right() + tick_out + theme.tick_major_pad,
                y: py,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: tx_tick_label_col,
                align: TextAlign::Left,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(tx),
            });
        }
        if let Some(lbl) = &tx_layout.label {
            push_positioned(out, lbl);
        }
    }

    // Twin-Y top ticks & label
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = Mapper2D {
            plot_box: pb,
            x_bounds: ty_layout.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        collect_arrow_patch_labels(&ty.patches, &twin_mapper, theme, out);
        for t in &ty_layout.ticks.major {
            let px = twin_mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let ty_tick_label_col = ty
                .config
                .tick_label_color_x
                .or(ty.config.x_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: pb.y - tick_out - theme.tick_major_pad - 0.5 * th,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: ty_tick_label_col,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_x_ticklabels(ty),
            });
        }
        if let Some(lbl) = &ty_layout.label {
            push_positioned(out, lbl);
        }
    }
}
