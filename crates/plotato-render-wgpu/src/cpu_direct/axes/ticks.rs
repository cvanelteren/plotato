//! Direct CPU rasterization of Cartesian host major/minor ticks and tick labels.

use plotato_core::{AxesSpec, TickLoc};
use plotato_layout::{
    AxesLayout, resolve_x_tick_label_sides, resolve_x_tick_sides, resolve_y_tick_label_sides,
    resolve_y_tick_sides,
};
use plotato_style::{FontWeight, TextAlign, TickDirection, estimate_text_size};
use resvg::tiny_skia::{PathBuilder, Pixmap, Stroke, Transform};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::primitives::{DirectMapper, solid_paint};
use crate::text::TextLabel;

use super::spines::SpineGeometry;
use super::{clamp_tick_width_pt, tick_endpoints};

fn render_x_ticks_and_labels(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DirectMapper<'_>,
    geom: &SpineGeometry,
    ctx: &RenderCtx<'_>,
) {
    let pb = al.plot_box;
    let theme = ctx.theme;
    let x_tick_col = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let x_minor_tick_col = ax.config.tick_minor_color_x.unwrap_or(x_tick_col);
    let x_tick_label_col = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);

    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let hide_x_ticks = al.xtick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        al.xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = al
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let x_major_pt: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x_pt(t.value))
        .filter(|px| px.is_finite() && *px >= geom.sx0 - 0.5 && *px <= geom.sx1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_pt, pb.width);

    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = al.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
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
    let x_minor_pt: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x_pt(v))
        .filter(|px| px.is_finite() && *px >= geom.sx0 - 0.5 && *px <= geom.sx1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_pt, pb.width);

    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_x_font = al.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;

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

    if major_len_x > 0.0 && major_w_x > 0.0 && x_tick_col.a > 0.0 && (x_ticks_bot || x_ticks_top) {
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for (draw_side, base_y, pos_outward) in
            [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)]
        {
            if !draw_side {
                continue;
            }
            let (y1, y2) = tick_endpoints(base_y, major_len_x, dir_x, pos_outward);
            let y1_px = (y1 * ctx.sy) as f32;
            let y2_px = (y2 * ctx.sy) as f32;
            for &px_pt in &x_major_pt {
                let px = (px_pt * ctx.sx) as f32;
                tpb.move_to(px, y1_px);
                tpb.line_to(px, y2_px);
                has_ticks = true;
            }
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(x_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w_x as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    if x_lbls_bot || x_lbls_top {
        let rot = if al.tick_rotation_x.is_finite() {
            -al.tick_rotation_x
        } else {
            0.0
        };
        let cos_t = rot.to_radians().cos().abs();
        for t in &al.x_ticks.major {
            let px_pt = mapper.map_x_pt(t.value);
            if !px_pt.is_finite()
                || px_pt < geom.sx0 - 0.5
                || px_pt > geom.sx1 + 0.5
                || t.label.is_empty()
            {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, tick_bold_x);
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t,
                    font_size_pt: tick_fs_x,
                    weight: tick_w_x_font,
                    color: x_tick_label_col,
                    align: aln,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt: x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t,
                    font_size_pt: tick_fs_x,
                    weight: tick_w_x_font,
                    color: x_tick_label_col,
                    align: aln,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && x_minor_tick_col.a > 0.0
        && !x_minor_pt.is_empty()
        && (x_ticks_bot || x_ticks_top)
    {
        let mut tpb = PathBuilder::new();
        for (draw_side, base_y, pos_outward) in
            [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)]
        {
            if !draw_side {
                continue;
            }
            let (y1, y2) = tick_endpoints(base_y, minor_len_x, dir_x, pos_outward);
            let y1_px = (y1 * ctx.sy) as f32;
            let y2_px = (y2 * ctx.sy) as f32;
            for &px_pt in &x_minor_pt {
                let px = (px_pt * ctx.sx) as f32;
                tpb.move_to(px, y1_px);
                tpb.line_to(px, y2_px);
            }
        }
        if let Some(path) = tpb.finish() {
            let paint = solid_paint(x_minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w_x as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
}

fn render_y_ticks_and_labels(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DirectMapper<'_>,
    geom: &SpineGeometry,
    ctx: &RenderCtx<'_>,
) {
    let pb = al.plot_box;
    let theme = ctx.theme;
    let y_tick_col = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let y_minor_tick_col = ax.config.tick_minor_color_y.unwrap_or(y_tick_col);
    let y_tick_label_col = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);

    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_y_ticks = al.ytick_loc == Some(TickLoc::Neither);
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        al.ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_y = al
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let y_major_pt: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y_pt(t.value))
        .filter(|py| py.is_finite() && *py >= geom.sy0 - 0.5 && *py <= geom.sy1 + 0.5)
        .collect();
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_pt, pb.height);

    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = al.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if al.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let y_minor_pt: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y_pt(v))
        .filter(|py| py.is_finite() && *py >= geom.sy0 - 0.5 && *py <= geom.sy1 + 0.5)
        .collect();
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_pt, pb.height);

    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_y_font = al.tick_label_weight_y.unwrap_or(FontWeight::Normal);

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

    if major_len_y > 0.0 && major_w_y > 0.0 && y_tick_col.a > 0.0 && (y_ticks_left || y_ticks_right)
    {
        let mut tpb = PathBuilder::new();
        let mut has_ticks = false;
        for (draw_side, base_x, pos_outward) in [
            (y_ticks_left, y_left_x, false),
            (y_ticks_right, y_right_x, true),
        ] {
            if !draw_side {
                continue;
            }
            let (x1, x2) = tick_endpoints(base_x, major_len_y, dir_y, pos_outward);
            let x1_px = (x1 * ctx.sx) as f32;
            let x2_px = (x2 * ctx.sx) as f32;
            for &py_pt in &y_major_pt {
                let py = (py_pt * ctx.sy) as f32;
                tpb.move_to(x1_px, py);
                tpb.line_to(x2_px, py);
                has_ticks = true;
            }
        }
        if has_ticks && let Some(path) = tpb.finish() {
            let paint = solid_paint(y_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (major_w_y as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    if y_lbls_left || y_lbls_right {
        let rot_y = if al.tick_rotation_y.is_finite() {
            -al.tick_rotation_y
        } else {
            0.0
        };
        let sin_t = rot_y.to_radians().sin().abs();
        let tick_bold_y = tick_w_y_font == FontWeight::Bold;
        for t in &al.y_ticks.major {
            let py_pt = mapper.map_y_pt(t.value);
            if !py_pt.is_finite()
                || py_pt < geom.sy0 - 0.5
                || py_pt > geom.sy1 + 0.5
                || t.label.is_empty()
            {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_y, tick_bold_y);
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
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: tick_fs_y,
                    weight: tick_w_y_font,
                    color: y_tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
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
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: tick_fs_y,
                    weight: tick_w_y_font,
                    color: y_tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && y_minor_tick_col.a > 0.0
        && !y_minor_pt.is_empty()
        && (y_ticks_left || y_ticks_right)
    {
        let mut tpb = PathBuilder::new();
        for (draw_side, base_x, pos_outward) in [
            (y_ticks_left, y_left_x, false),
            (y_ticks_right, y_right_x, true),
        ] {
            if !draw_side {
                continue;
            }
            let (x1, x2) = tick_endpoints(base_x, minor_len_y, dir_y, pos_outward);
            let x1_px = (x1 * ctx.sx) as f32;
            let x2_px = (x2 * ctx.sx) as f32;
            for &py_pt in &y_minor_pt {
                let py = (py_pt * ctx.sy) as f32;
                tpb.move_to(x1_px, py);
                tpb.line_to(x2_px, py);
            }
        }
        if let Some(path) = tpb.finish() {
            let paint = solid_paint(y_minor_tick_col, 1.0, true);
            let stroke = Stroke {
                width: (minor_w_y as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
}

pub(super) fn render_host_ticks_and_labels(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DirectMapper<'_>,
    geom: &SpineGeometry,
    ctx: &RenderCtx<'_>,
) {
    render_x_ticks_and_labels(pixmap, labels, ax, al, mapper, geom, ctx);
    render_y_ticks_and_labels(pixmap, labels, ax, al, mapper, geom, ctx);
}
