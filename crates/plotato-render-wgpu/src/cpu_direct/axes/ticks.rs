//! Direct CPU rasterization of Cartesian host major/minor ticks and tick labels.

use plotato_core::AxesSpec;
use plotato_core::axes_chrome::ticks::{AxisTickMetricsInput, resolve_axis_tick_metrics};
use plotato_core::axes_chrome::{TickLabelPlacement, place_x_tick_label, place_y_tick_label};
use plotato_layout::{
    AxesLayout, resolve_x_tick_label_sides, resolve_x_tick_sides, resolve_y_tick_label_sides,
    resolve_y_tick_sides,
};
use plotato_style::{Color, TickDirection};
use resvg::tiny_skia::{PathBuilder, Pixmap, Stroke, Transform};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::primitives::{DirectMapper, solid_paint};
use crate::text::TextLabel;

use super::spines::SpineGeometry;
use super::tick_endpoints;

struct TickStrokeSpec {
    vertical_marks: bool,
    sides: [(bool, f64, bool); 2],
    tick_len: f64,
    tick_dir: TickDirection,
    col: Color,
    width_pt: f64,
}

fn stroke_axis_ticks(
    pixmap: &mut Pixmap,
    spec: TickStrokeSpec,
    positions_pt: &[f64],
    ctx: &RenderCtx<'_>,
) {
    if spec.tick_len <= 0.0 || spec.width_pt <= 0.0 || spec.col.a <= 0.0 || positions_pt.is_empty()
    {
        return;
    }
    let mut tpb = PathBuilder::new();
    let mut has_ticks = false;
    for (draw_side, base_coord, pos_outward) in spec.sides {
        if !draw_side {
            continue;
        }
        let (a, b) = tick_endpoints(base_coord, spec.tick_len, spec.tick_dir, pos_outward);
        if spec.vertical_marks {
            let y1 = (a * ctx.sy) as f32;
            let y2 = (b * ctx.sy) as f32;
            for &px_pt in positions_pt {
                let px = (px_pt * ctx.sx) as f32;
                tpb.move_to(px, y1);
                tpb.line_to(px, y2);
                has_ticks = true;
            }
        } else {
            let x1 = (a * ctx.sx) as f32;
            let x2 = (b * ctx.sx) as f32;
            for &py_pt in positions_pt {
                let py = (py_pt * ctx.sy) as f32;
                tpb.move_to(x1, py);
                tpb.line_to(x2, py);
                has_ticks = true;
            }
        }
    }
    if has_ticks && let Some(path) = tpb.finish() {
        let paint = solid_paint(spec.col, 1.0, true);
        let stroke = Stroke {
            width: (spec.width_pt as f32) * ctx.scale,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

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
    let x_major_pt: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x_pt(t.value))
        .filter(|px| px.is_finite() && *px >= geom.sx0 - 0.5 && *px <= geom.sx1 + 0.5)
        .collect();
    let x_minor_pt: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x_pt(v))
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
        &x_major_pt,
        &x_minor_pt,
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
    let sides = [(x_ticks_bot, x_bot_y, true), (x_ticks_top, x_top_y, false)];
    if ax.config.xtick_visible.is_some() {
        let mut bot_pts = Vec::new();
        let mut top_pts = Vec::new();
        for (idx, t) in al.x_ticks.major.iter().enumerate() {
            let px = mapper.map_x_pt(t.value);
            if !px.is_finite() || px < geom.sx0 - 0.5 || px > geom.sx1 + 0.5 {
                continue;
            }
            if x_ticks_bot && ax.config.xtick_line_visible(idx, false) {
                bot_pts.push(px);
            }
            if x_ticks_top && ax.config.xtick_line_visible(idx, true) {
                top_pts.push(px);
            }
        }
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: true,
                sides: [(x_ticks_bot, x_bot_y, true), (false, x_top_y, false)],
                tick_len: xm.major_len,
                tick_dir: xm.dir,
                col: geom.x_tick_col,
                width_pt: xm.major_w,
            },
            &bot_pts,
            ctx,
        );
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: true,
                sides: [(false, x_bot_y, true), (x_ticks_top, x_top_y, false)],
                tick_len: xm.major_len,
                tick_dir: xm.dir,
                col: geom.x_tick_col,
                width_pt: xm.major_w,
            },
            &top_pts,
            ctx,
        );
    } else {
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: true,
                sides,
                tick_len: xm.major_len,
                tick_dir: xm.dir,
                col: geom.x_tick_col,
                width_pt: xm.major_w,
            },
            &x_major_pt,
            ctx,
        );
    }

    if x_lbls_bot || x_lbls_top {
        for (idx, t) in al.x_ticks.major.iter().enumerate() {
            let px_pt = mapper.map_x_pt(t.value);
            if !px_pt.is_finite()
                || px_pt < geom.sx0 - 0.5
                || px_pt > geom.sx1 + 0.5
                || t.label.is_empty()
                || !ax.config.xtick_label_is_visible(idx)
            {
                continue;
            }
            if x_lbls_bot {
                let out_off = if x_ticks_bot { xm.tick_out } else { 0.0 };
                let (y_pt, align, rot) = place_x_tick_label(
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
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt,
                    font_size_pt: xm.tick_fs,
                    weight: xm.tick_weight,
                    color: geom.x_tick_label_col,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { xm.tick_out } else { 0.0 };
                let (y_pt, align, rot) = place_x_tick_label(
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
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px_pt,
                    y_pt,
                    font_size_pt: xm.tick_fs,
                    weight: xm.tick_weight,
                    color: geom.x_tick_label_col,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
        }
    }

    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: true,
                sides,
                tick_len: xm.minor_len,
                tick_dir: xm.dir,
                col: geom.x_minor_tick_col,
                width_pt: xm.minor_w,
            },
            &x_minor_pt,
            ctx,
        );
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
    let y_major_pt: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y_pt(t.value))
        .filter(|py| py.is_finite() && *py >= geom.sy0 - 0.5 && *py <= geom.sy1 + 0.5)
        .collect();
    let y_minor_pt: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y_pt(v))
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
        &y_major_pt,
        &y_minor_pt,
        theme,
    );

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
    let sides = [
        (y_ticks_left, y_left_x, false),
        (y_ticks_right, y_right_x, true),
    ];
    if ax.config.ytick_visible.is_some() {
        let mut left_pts = Vec::new();
        let mut right_pts = Vec::new();
        for (idx, t) in al.y_ticks.major.iter().enumerate() {
            let py = mapper.map_y_pt(t.value);
            if !py.is_finite() || py < geom.sy0 - 0.5 || py > geom.sy1 + 0.5 {
                continue;
            }
            if y_ticks_left && ax.config.ytick_line_visible(idx, false) {
                left_pts.push(py);
            }
            if y_ticks_right && ax.config.ytick_line_visible(idx, true) {
                right_pts.push(py);
            }
        }
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: false,
                sides: [(y_ticks_left, y_left_x, false), (false, y_right_x, true)],
                tick_len: ym.major_len,
                tick_dir: ym.dir,
                col: geom.y_tick_col,
                width_pt: ym.major_w,
            },
            &left_pts,
            ctx,
        );
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: false,
                sides: [(false, y_left_x, false), (y_ticks_right, y_right_x, true)],
                tick_len: ym.major_len,
                tick_dir: ym.dir,
                col: geom.y_tick_col,
                width_pt: ym.major_w,
            },
            &right_pts,
            ctx,
        );
    } else {
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: false,
                sides,
                tick_len: ym.major_len,
                tick_dir: ym.dir,
                col: geom.y_tick_col,
                width_pt: ym.major_w,
            },
            &y_major_pt,
            ctx,
        );
    }

    if y_lbls_left || y_lbls_right {
        for (idx, t) in al.y_ticks.major.iter().enumerate() {
            let py_pt = mapper.map_y_pt(t.value);
            if !py_pt.is_finite()
                || py_pt < geom.sy0 - 0.5
                || py_pt > geom.sy1 + 0.5
                || t.label.is_empty()
                || !ax.config.ytick_label_is_visible(idx)
            {
                continue;
            }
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
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: ym.tick_fs,
                    weight: ym.tick_weight,
                    color: geom.y_tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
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
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py_pt,
                    font_size_pt: ym.tick_fs,
                    weight: ym.tick_weight,
                    color: geom.y_tick_label_col,
                    align,
                    rotation_deg: rot_y,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
        }
    }

    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
        stroke_axis_ticks(
            pixmap,
            TickStrokeSpec {
                vertical_marks: false,
                sides,
                tick_len: ym.minor_len,
                tick_dir: ym.dir,
                col: geom.y_minor_tick_col,
                width_pt: ym.minor_w,
            },
            &y_minor_pt,
            ctx,
        );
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
