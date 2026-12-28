//! Cartesian twin-axis chrome and GPU helpers for `Stem` markers and `Pie` wedges.

use plotato_core::{AxesSpec, Side};
use plotato_layout::{Rect, TwinAxisLayout, resolve_spine_coord};
use plotato_style::{Color, FontWeight, MarkerShape, TextAlign, TickDirection};

use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, SceneBuilder, color_to_arr, push_positioned_label, tick_endpoints,
};
use crate::text::TextLabel;

pub(crate) fn tessellate_twin_x_chrome(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    tx: &AxesSpec,
    tl: &TwinAxisLayout,
    twin_mapper: &DataMapper2D<'_>,
) {
    let theme = sb.theme;
    let side = tl.side.unwrap_or(Side::Right);
    let is_left = side == Side::Left;
    let spine_x = tl
        .spine_pos_pt
        .unwrap_or_else(|| resolve_spine_coord(pb, side, &tx.config.spine_offsets));
    let spines = tx.config.spines;
    let draw_spine = spines
        .map(|s| if is_left { s.left } else { s.right })
        .unwrap_or(true);
    let y_accent = tx.config.y_color;
    let side_spine_ov = if is_left {
        tx.config.spine_color_left
    } else {
        tx.config.spine_color_right
    };
    let edge_c = side_spine_ov.or(y_accent).unwrap_or(theme.axes_edgecolor);
    let edge_col = color_to_arr(edge_c, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if draw_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            spine_x,
            pb.y - hw,
            spine_x,
            pb.bottom() + hw,
            edge_lw,
            edge_col,
        );
    }

    let tick_dir = tx.config.tick_dir_y.unwrap_or(theme.tick_direction);
    let major_len = tx
        .config
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_w = tx
        .config
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let minor_len = if let Some(v) = tx.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if tx.config.ytick_len_pt.is_some() {
        major_len * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_w = if tx.config.ytick_width_pt.is_some() {
        (major_w * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let tick_out = match tick_dir {
        TickDirection::Out | TickDirection::InOut => major_len,
        TickDirection::In => 0.0,
    };
    let tick_c = tx
        .config
        .tick_color_y
        .or(y_accent)
        .unwrap_or(theme.tick_color);
    let minor_tick_c = tx.config.tick_minor_color_y.unwrap_or(tick_c);
    let tick_lbl_c = tx
        .config
        .tick_label_color_y
        .or(y_accent)
        .unwrap_or(theme.tick_color);
    let tick_col = color_to_arr(tick_c, 1.0);
    let minor_tick_col = color_to_arr(minor_tick_c, 1.0);
    let tick_fs = tx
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
            sb.b2.push_line_segment(x1, py, x2, py, major_w, tick_col);
        }

        if !t.label.is_empty() {
            let rot_y = if tx.config.tick_rotation_y.is_finite() {
                -tx.config.tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = plotato_style::estimate_text_size(&t.label, tick_fs, false);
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
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: label_x,
                y_pt: py,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_lbl_c,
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

    if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len > 0.0
        && minor_w > 0.0
    {
        for &mv in &tl.ticks.minor {
            let py = twin_mapper.map_y(mv);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) = tick_endpoints(spine_x, minor_len, tick_dir, positive_outward);
            sb.b2
                .push_line_segment(x1, py, x2, py, minor_w, minor_tick_col);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(&mut sb.labels, lbl);
    }
}

pub(crate) fn tessellate_twin_y_chrome(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    ty: &AxesSpec,
    tl: &TwinAxisLayout,
    twin_mapper: &DataMapper2D<'_>,
) {
    let theme = sb.theme;
    let side = tl.side.unwrap_or(Side::Top);
    let is_bottom = side == Side::Bottom;
    let spine_y = tl
        .spine_pos_pt
        .unwrap_or_else(|| resolve_spine_coord(pb, side, &ty.config.spine_offsets));
    let spines = ty.config.spines;
    let draw_spine = spines
        .map(|s| if is_bottom { s.bottom } else { s.top })
        .unwrap_or(true);
    let x_accent = ty.config.x_color;
    let side_spine_ov = if is_bottom {
        ty.config.spine_color_bottom
    } else {
        ty.config.spine_color_top
    };
    let edge_c = side_spine_ov.or(x_accent).unwrap_or(theme.axes_edgecolor);
    let edge_col = color_to_arr(edge_c, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if draw_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            pb.x - hw,
            spine_y,
            pb.right() + hw,
            spine_y,
            edge_lw,
            edge_col,
        );
    }

    let tick_dir = ty.config.tick_dir_x.unwrap_or(theme.tick_direction);
    let major_len = ty
        .config
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_w = ty
        .config
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let minor_len = if let Some(v) = ty.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ty.config.xtick_len_pt.is_some() {
        major_len * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_w = if ty.config.xtick_width_pt.is_some() {
        (major_w * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let tick_out = match tick_dir {
        TickDirection::Out | TickDirection::InOut => major_len,
        TickDirection::In => 0.0,
    };
    let tick_c = ty
        .config
        .tick_color_x
        .or(x_accent)
        .unwrap_or(theme.tick_color);
    let minor_tick_c = ty.config.tick_minor_color_x.unwrap_or(tick_c);
    let tick_lbl_c = ty
        .config
        .tick_label_color_x
        .or(x_accent)
        .unwrap_or(theme.tick_color);
    let tick_col = color_to_arr(tick_c, 1.0);
    let minor_tick_col = color_to_arr(minor_tick_c, 1.0);
    let tick_fs = ty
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
            sb.b2.push_line_segment(px, y1, px, y2, major_w, tick_col);
        }

        if !t.label.is_empty() {
            let rot_x = if ty.config.tick_rotation_x.is_finite() {
                -ty.config.tick_rotation_x
            } else {
                0.0
            };
            let (_, th) = plotato_style::estimate_text_size(&t.label, tick_fs, false);
            let cos_t = rot_x.to_radians().cos().abs();
            let (y_pt, align) = if is_bottom {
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
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: px,
                y_pt,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_lbl_c,
                align,
                rotation_deg: rot_x,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len > 0.0
        && minor_w > 0.0
    {
        for &mv in &tl.ticks.minor {
            let px = twin_mapper.map_x(mv);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) = tick_endpoints(spine_y, minor_len, tick_dir, positive_outward);
            sb.b2
                .push_line_segment(px, y1, px, y2, minor_w, minor_tick_col);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(&mut sb.labels, lbl);
    }
}

/// GPU instanced circle marker fast path for `Stem` series.
pub(crate) fn tessellate_stem(
    sb: &mut SceneBuilder<'_>,
    x: &[f64],
    y: &[f64],
    markersize: f64,
    marker_color: Color,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> bool {
    if !sb.options.instanced_markers {
        return false;
    }
    let Some(shape_id) = marker_shape_id(MarkerShape::Circle) else {
        return false;
    };
    let n = x.len().min(y.len());
    let inst_start = sb.marker_instances.len() as u32;
    let fill = color_to_arr(marker_color, alpha);
    let rad = (0.5 * markersize) as f32;
    for i in 0..n {
        if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
            sb.marker_instances.push(MarkerInstance {
                cx: px as f32,
                cy: py as f32,
                radius: rad,
                shape_id,
                fill_color: fill,
                edge_color: [0.0; 4],
                edge_width: 0.0,
            });
        }
    }
    let inst_end = sb.marker_instances.len() as u32;
    sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
    true
}

/// GPU triangle-fan wedge emitter for `Pie` series.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_pie(
    sb: &mut SceneBuilder<'_>,
    center: (f64, f64),
    pie_r: f64,
    a0: f64,
    a1: f64,
    wedge_color: Color,
    alpha: f32,
    multi_slice: bool,
) {
    let (wcx, wcy) = center;
    let sweep = a1 - a0;
    let fill_col = color_to_arr(wedge_color, alpha);
    let border_col = color_to_arr(sb.theme.axes_facecolor, 1.0);
    let segs = ((sweep / 0.08).ceil() as usize).clamp(4, 64);
    let center_v = sb.b2.push_vert(wcx, wcy, fill_col);
    let first_v = sb.b2.verts.len() as u32;
    let mut border_pts = Vec::with_capacity(segs + 3);
    border_pts.push((wcx, wcy));
    for s in 0..=segs {
        let a = a0 + sweep * (s as f64 / segs as f64);
        let (sa, ca) = a.sin_cos();
        let px = wcx + pie_r * ca;
        let py = wcy - pie_r * sa;
        sb.b2.push_vert(px, py, fill_col);
        border_pts.push((px, py));
    }
    for s in 0..segs as u32 {
        sb.b2.push_tri(center_v, first_v + s, first_v + s + 1);
    }
    border_pts.push((wcx, wcy));
    if multi_slice {
        sb.b2
            .push_solid_polyline(&border_pts, sb.theme.patch_linewidth.max(0.7), border_col);
    }
}
