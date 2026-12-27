//! Cartesian major/minor ticks and tick labels rendering for SVG axes.

use super::super::{clamp_tick_width_pt, push_tick_line, tick_endpoints};
use super::spines::SpineGeometry;
use crate::chrome::CartesianChromeFlags;
use crate::util::{ChromeKind, DataMapper2D, chrome_mark, chrome_tag_since, push_text};
use plotato_core::{AxesSpec, TickLoc};
use plotato_layout::{
    AxesLayout, resolve_x_tick_label_sides, resolve_x_tick_sides, resolve_y_tick_label_sides,
    resolve_y_tick_sides,
};
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};

pub(super) fn render_ticks(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    chrome: &CartesianChromeFlags,
    geom: &SpineGeometry,
) {
    let pb = al.plot_box;
    let SpineGeometry {
        sx0,
        sx1,
        sy0,
        sy1,
        x_spine_centered,
        y_spine_centered,
        x_spine_y,
        y_spine_x,
        has_left_offset,
        has_bottom_offset,
        left_spine_x,
        right_spine_x,
        bottom_spine_y,
        top_spine_y,
        x_tick_col,
        y_tick_col,
        x_minor_tick_col,
        y_minor_tick_col,
        x_tick_label_col,
        y_tick_label_col,
        ..
    } = *geom;
    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = al.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = al.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        al.xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        al.ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = al
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = al
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let x_major_px: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x(t.value))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_major_py: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y(t.value))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_px, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_py, pb.height);
    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = al.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = al.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if al.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if al.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let x_minor_px: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x(v))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_minor_py: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y(v))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_px, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_py, pb.height);
    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_x_font = al.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = al.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        al.show_x_ticklabels,
        al.x_tick_loc,
        al.xtick_loc,
        al.xtick_label_loc,
    );
    let x_bot_y = if al.x_tick_loc.is_none() && x_spine_centered && !has_bottom_offset {
        x_spine_y
    } else {
        bottom_spine_y
    };
    let x_top_y = top_spine_y;

    // X major ticks
    for t in &al.x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < sx0 - 0.5 || px > sx1 + 0.5 {
            continue;
        }
        if major_len_x > 0.0 && major_w_x > 0.0 {
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, major_len_x, dir_x, true);
                let cm = chrome_mark(out, chrome.x_ticks);
                push_tick_line(out, px, y1, px, y2, x_tick_col, major_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, major_len_x, dir_x, false);
                let cm = chrome_mark(out, chrome.x_ticks_top);
                push_tick_line(out, px, y1, px, y2, x_tick_col, major_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }

        if (x_lbls_bot || x_lbls_top) && !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, tick_bold_x);
            let rot = if al.tick_rotation_x.is_finite() {
                -al.tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let ay = x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                let cm = chrome_mark(out, chrome.x_labels);
                push_text(
                    out,
                    &t.label,
                    px,
                    ay,
                    tick_fs_x,
                    tick_w_x_font,
                    x_tick_label_col,
                    aln,
                    rot,
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let ay = x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                let cm = chrome_mark(out, chrome.x_labels_top);
                push_text(
                    out,
                    &t.label,
                    px,
                    ay,
                    tick_fs_x,
                    tick_w_x_font,
                    x_tick_label_col,
                    aln,
                    rot,
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
        }
    }

    // X minor ticks
    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && (x_ticks_bot || x_ticks_top)
    {
        for &mv in &al.x_ticks.minor {
            let px = mapper.map_x(mv);
            if !px.is_finite() || px < sx0 - 0.5 || px > sx1 + 0.5 {
                continue;
            }
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, minor_len_x, dir_x, true);
                let cm = chrome_mark(out, chrome.x_minor_ticks);
                push_tick_line(out, px, y1, px, y2, x_minor_tick_col, minor_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, minor_len_x, dir_x, false);
                let cm = chrome_mark(out, chrome.x_minor_ticks_top);
                push_tick_line(out, px, y1, px, y2, x_minor_tick_col, minor_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(al.y_tick_loc, al.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        al.show_y_ticklabels,
        al.y_tick_loc,
        al.ytick_loc,
        al.ytick_label_loc,
    );
    let y_left_x = if al.y_tick_loc.is_none() && y_spine_centered && !has_left_offset {
        y_spine_x
    } else {
        left_spine_x
    };
    let y_right_x = right_spine_x;

    // Y major ticks
    for t in &al.y_ticks.major {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < sy0 - 0.5 || py > sy1 + 0.5 {
            continue;
        }
        if major_len_y > 0.0 && major_w_y > 0.0 {
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, major_len_y, dir_y, false);
                let cm = chrome_mark(out, chrome.y_ticks);
                push_tick_line(out, x1, py, x2, py, y_tick_col, major_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, major_len_y, dir_y, true);
                let cm = chrome_mark(out, chrome.y_ticks_right);
                push_tick_line(out, x1, py, x2, py, y_tick_col, major_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }

        if (y_lbls_left || y_lbls_right) && !t.label.is_empty() {
            let rot_y = if al.tick_rotation_y.is_finite() {
                -al.tick_rotation_y
            } else {
                0.0
            };
            let (_, th) =
                estimate_text_size(&t.label, tick_fs_y, tick_w_y_font == FontWeight::Bold);
            let sin_t = rot_y.to_radians().sin().abs();
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                };
                let cm = chrome_mark(out, chrome.y_labels);
                push_text(
                    out,
                    &t.label,
                    label_x,
                    py,
                    tick_fs_y,
                    tick_w_y_font,
                    y_tick_label_col,
                    align,
                    rot_y,
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                let cm = chrome_mark(out, chrome.y_labels_right);
                push_text(
                    out,
                    &t.label,
                    label_x,
                    py,
                    tick_fs_y,
                    tick_w_y_font,
                    y_tick_label_col,
                    align,
                    rot_y,
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
        }
    }

    // Y minor ticks
    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && (y_ticks_left || y_ticks_right)
    {
        for &mv in &al.y_ticks.minor {
            let py = mapper.map_y(mv);
            if !py.is_finite() || py < sy0 - 0.5 || py > sy1 + 0.5 {
                continue;
            }
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, minor_len_y, dir_y, false);
                let cm = chrome_mark(out, chrome.y_minor_ticks);
                push_tick_line(out, x1, py, x2, py, y_minor_tick_col, minor_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, minor_len_y, dir_y, true);
                let cm = chrome_mark(out, chrome.y_minor_ticks_right);
                push_tick_line(out, x1, py, x2, py, y_minor_tick_col, minor_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
    }
}
