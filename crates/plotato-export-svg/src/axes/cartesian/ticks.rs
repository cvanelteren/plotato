//! Cartesian major/minor ticks and tick labels rendering for SVG axes.

use super::super::{push_tick_line, tick_endpoints};
use super::spines::SpineGeometry;
use crate::chrome::CartesianChromeFlags;
use crate::util::{
    ChromeKind, DataMapper2D, SvgTextStyle, chrome_mark, chrome_tag_since, push_text,
};
use plotato_core::AxesSpec;
use plotato_core::axes_chrome::ticks::{AxisTickMetricsInput, resolve_axis_tick_metrics};
use plotato_core::axes_chrome::{TickLabelPlacement, place_x_tick_label, place_y_tick_label};
use plotato_layout::{
    AxesLayout, resolve_x_tick_label_sides, resolve_x_tick_sides, resolve_y_tick_label_sides,
    resolve_y_tick_sides,
};
use plotato_style::Theme;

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
    let x_major_px: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x(t.value))
        .filter(|px| px.is_finite() && *px >= geom.sx0 - 0.5 && *px <= geom.sx1 + 0.5)
        .collect();
    let x_minor_px: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x(v))
        .filter(|px| px.is_finite() && *px >= geom.sx0 - 0.5 && *px <= geom.sx1 + 0.5)
        .collect();
    let xm = resolve_axis_tick_metrics(
        AxisTickMetricsInput {
            tick_dir: al.tick_dir_x,
            tick_loc: al.xtick_loc,
            major_len_pt: al.xtick_len_pt,
            major_width_pt: al.xtick_width_pt,
            minor_len_pt: al.xtick_minor_len_pt,
            label_size_pt: al.tick_label_size_x,
            label_weight: al.tick_label_weight_x,
            axis_span_pt: pb.width,
        },
        &x_major_px,
        &x_minor_px,
        theme,
    );

    let y_major_py: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y(t.value))
        .filter(|py| py.is_finite() && *py >= geom.sy0 - 0.5 && *py <= geom.sy1 + 0.5)
        .collect();
    let y_minor_py: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y(v))
        .filter(|py| py.is_finite() && *py >= geom.sy0 - 0.5 && *py <= geom.sy1 + 0.5)
        .collect();
    let ym = resolve_axis_tick_metrics(
        AxisTickMetricsInput {
            tick_dir: al.tick_dir_y,
            tick_loc: al.ytick_loc,
            major_len_pt: al.ytick_len_pt,
            major_width_pt: al.ytick_width_pt,
            minor_len_pt: al.ytick_minor_len_pt,
            label_size_pt: al.tick_label_size_y,
            label_weight: al.tick_label_weight_y,
            axis_span_pt: pb.height,
        },
        &y_major_py,
        &y_minor_py,
        theme,
    );

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        al.show_x_ticklabels,
        al.x_tick_loc,
        al.xtick_loc,
        al.xtick_label_loc,
    );
    let x_bot_y = if al.x_tick_loc.is_none() && geom.x_spine_centered && !geom.has_bottom_offset {
        geom.x_spine_y
    } else {
        geom.bottom_spine_y
    };
    let x_top_y = geom.top_spine_y;

    for (idx, t) in al.x_ticks.major.iter().enumerate() {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < geom.sx0 - 0.5 || px > geom.sx1 + 0.5 {
            continue;
        }
        if xm.major_len > 0.0 && xm.major_w > 0.0 {
            if x_ticks_bot && ax.config.xtick_line_visible(idx, false) {
                let (y1, y2) = tick_endpoints(x_bot_y, xm.major_len, xm.dir, true);
                let cm = chrome_mark(out, chrome.x_ticks);
                push_tick_line(out, px, y1, px, y2, geom.x_tick_col, xm.major_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if x_ticks_top && ax.config.xtick_line_visible(idx, true) {
                let (y1, y2) = tick_endpoints(x_top_y, xm.major_len, xm.dir, false);
                let cm = chrome_mark(out, chrome.x_ticks_top);
                push_tick_line(out, px, y1, px, y2, geom.x_tick_col, xm.major_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
        if (x_lbls_bot || x_lbls_top)
            && !t.label.is_empty()
            && ax.config.xtick_label_is_visible(idx)
        {
            if x_lbls_bot {
                let out_off = if x_ticks_bot { xm.tick_out } else { 0.0 };
                let (ay, aln, rot) = place_x_tick_label(
                    &t.label,
                    x_bot_y,
                    TickLabelPlacement {
                        out_off,
                        tick_pad: theme.tick_major_pad,
                        font_size: xm.tick_fs,
                        bold: xm.tick_bold,
                        rotation_deg: al.tick_rotation_x,
                    },
                    true,
                );
                let cm = chrome_mark(out, chrome.x_labels);
                push_text(
                    out,
                    &t.label,
                    (px, ay),
                    SvgTextStyle::plain(
                        xm.tick_fs,
                        xm.tick_weight,
                        geom.x_tick_label_col,
                        aln,
                        rot,
                    ),
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { xm.tick_out } else { 0.0 };
                let (ay, aln, rot) = place_x_tick_label(
                    &t.label,
                    x_top_y,
                    TickLabelPlacement {
                        out_off,
                        tick_pad: theme.tick_major_pad,
                        font_size: xm.tick_fs,
                        bold: xm.tick_bold,
                        rotation_deg: al.tick_rotation_x,
                    },
                    false,
                );
                let cm = chrome_mark(out, chrome.x_labels_top);
                push_text(
                    out,
                    &t.label,
                    (px, ay),
                    SvgTextStyle::plain(
                        xm.tick_fs,
                        xm.tick_weight,
                        geom.x_tick_label_col,
                        aln,
                        rot,
                    ),
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
        }
    }

    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && xm.minor_len > 0.0
        && xm.minor_w > 0.0
        && (x_ticks_bot || x_ticks_top)
    {
        for &px in &x_minor_px {
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, xm.minor_len, xm.dir, true);
                let cm = chrome_mark(out, chrome.x_minor_ticks);
                push_tick_line(out, px, y1, px, y2, geom.x_minor_tick_col, xm.minor_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, xm.minor_len, xm.dir, false);
                let cm = chrome_mark(out, chrome.x_minor_ticks_top);
                push_tick_line(out, px, y1, px, y2, geom.x_minor_tick_col, xm.minor_w);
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
    let y_left_x = if al.y_tick_loc.is_none() && geom.y_spine_centered && !geom.has_left_offset {
        geom.y_spine_x
    } else {
        geom.left_spine_x
    };
    let y_right_x = geom.right_spine_x;

    for (idx, t) in al.y_ticks.major.iter().enumerate() {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < geom.sy0 - 0.5 || py > geom.sy1 + 0.5 {
            continue;
        }
        if ym.major_len > 0.0 && ym.major_w > 0.0 {
            if y_ticks_left && ax.config.ytick_line_visible(idx, false) {
                let (x1, x2) = tick_endpoints(y_left_x, ym.major_len, ym.dir, false);
                let cm = chrome_mark(out, chrome.y_ticks);
                push_tick_line(out, x1, py, x2, py, geom.y_tick_col, ym.major_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if y_ticks_right && ax.config.ytick_line_visible(idx, true) {
                let (x1, x2) = tick_endpoints(y_right_x, ym.major_len, ym.dir, true);
                let cm = chrome_mark(out, chrome.y_ticks_right);
                push_tick_line(out, x1, py, x2, py, geom.y_tick_col, ym.major_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
        if (y_lbls_left || y_lbls_right)
            && !t.label.is_empty()
            && ax.config.ytick_label_is_visible(idx)
        {
            if y_lbls_left {
                let out_off = if y_ticks_left { ym.tick_out } else { 0.0 };
                let (label_x, align, rot_y) = place_y_tick_label(
                    &t.label,
                    y_left_x,
                    TickLabelPlacement {
                        out_off,
                        tick_pad: theme.tick_major_pad,
                        font_size: ym.tick_fs,
                        bold: ym.tick_bold,
                        rotation_deg: al.tick_rotation_y,
                    },
                    true,
                );
                let cm = chrome_mark(out, chrome.y_labels);
                push_text(
                    out,
                    &t.label,
                    (label_x, py),
                    SvgTextStyle::plain(
                        ym.tick_fs,
                        ym.tick_weight,
                        geom.y_tick_label_col,
                        align,
                        rot_y,
                    ),
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { ym.tick_out } else { 0.0 };
                let (label_x, align, rot_y) = place_y_tick_label(
                    &t.label,
                    y_right_x,
                    TickLabelPlacement {
                        out_off,
                        tick_pad: theme.tick_major_pad,
                        font_size: ym.tick_fs,
                        bold: ym.tick_bold,
                        rotation_deg: al.tick_rotation_y,
                    },
                    false,
                );
                let cm = chrome_mark(out, chrome.y_labels_right);
                push_text(
                    out,
                    &t.label,
                    (label_x, py),
                    SvgTextStyle::plain(
                        ym.tick_fs,
                        ym.tick_weight,
                        geom.y_tick_label_col,
                        align,
                        rot_y,
                    ),
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
        }
    }

    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && ym.minor_len > 0.0
        && ym.minor_w > 0.0
        && (y_ticks_left || y_ticks_right)
    {
        for &py in &y_minor_py {
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, ym.minor_len, ym.dir, false);
                let cm = chrome_mark(out, chrome.y_minor_ticks);
                push_tick_line(out, x1, py, x2, py, geom.y_minor_tick_col, ym.minor_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, ym.minor_len, ym.dir, true);
                let cm = chrome_mark(out, chrome.y_minor_ticks_right);
                push_tick_line(out, x1, py, x2, py, geom.y_minor_tick_col, ym.minor_w);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
    }
}
