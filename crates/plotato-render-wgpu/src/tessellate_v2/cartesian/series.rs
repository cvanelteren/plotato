//! Cartesian twin-axis chrome and GPU helpers for `Stem` markers and `Pie` wedges.

use plotato_core::axes_chrome::twins::{HostSpinesDrawn, resolve_twin_chrome};
use plotato_core::axes_chrome::{TickLabelPlacement, place_x_tick_label, place_y_tick_label};
use plotato_core::display_list::DisplayRect;
use plotato_core::{AxesSpec, Side, TwinKind};
use plotato_layout::{Rect, TwinAxisLayout};
use plotato_style::{Color, FontWeight, MarkerShape};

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
    let r = resolve_twin_chrome(
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        tx,
        TwinKind::TwinX,
        tl.side,
        tl.spine_pos_pt,
        HostSpinesDrawn::default(),
        theme,
    );
    let is_left = r.side == Side::Left;
    let edge_col = color_to_arr(r.spine_col, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if r.draw_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            r.spine_pos,
            pb.y - hw,
            r.spine_pos,
            pb.bottom() + hw,
            edge_lw,
            edge_col,
        );
    }

    let tick_col = color_to_arr(r.tick_col, 1.0);
    let minor_tick_col = color_to_arr(r.minor_tick_col, 1.0);

    for t in &tl.ticks.major {
        let py = twin_mapper.map_y(t.value);
        if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
            continue;
        }
        if r.major_len > 0.0 && r.major_w > 0.0 {
            let (x1, x2) = tick_endpoints(r.spine_pos, r.major_len, r.tick_dir, r.positive_outward);
            sb.b2.push_line_segment(x1, py, x2, py, r.major_w, tick_col);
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
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: label_x,
                y_pt: py,
                font_size_pt: r.tick_fs,
                weight: FontWeight::Normal,
                color: r.tick_label_col,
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

    if r.minor_ticks_enabled && r.minor_len > 0.0 && r.minor_w > 0.0 {
        for &mv in &tl.ticks.minor {
            let py = twin_mapper.map_y(mv);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) = tick_endpoints(r.spine_pos, r.minor_len, r.tick_dir, r.positive_outward);
            sb.b2
                .push_line_segment(x1, py, x2, py, r.minor_w, minor_tick_col);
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
    let r = resolve_twin_chrome(
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ty,
        TwinKind::TwinY,
        tl.side,
        tl.spine_pos_pt,
        HostSpinesDrawn::default(),
        theme,
    );
    let is_bottom = r.side == Side::Bottom;
    let edge_col = color_to_arr(r.spine_col, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if r.draw_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            pb.x - hw,
            r.spine_pos,
            pb.right() + hw,
            r.spine_pos,
            edge_lw,
            edge_col,
        );
    }

    let tick_col = color_to_arr(r.tick_col, 1.0);
    let minor_tick_col = color_to_arr(r.minor_tick_col, 1.0);

    for t in &tl.ticks.major {
        let px = twin_mapper.map_x(t.value);
        if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
            continue;
        }
        if r.major_len > 0.0 && r.major_w > 0.0 {
            let (y1, y2) = tick_endpoints(r.spine_pos, r.major_len, r.tick_dir, r.positive_outward);
            sb.b2.push_line_segment(px, y1, px, y2, r.major_w, tick_col);
        }

        if !t.label.is_empty() {
            let (y_pt, align, rot_x) = place_x_tick_label(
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
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: px,
                y_pt,
                font_size_pt: r.tick_fs,
                weight: FontWeight::Normal,
                color: r.tick_label_col,
                align,
                rotation_deg: rot_x,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            });
        }
    }

    if r.minor_ticks_enabled && r.minor_len > 0.0 && r.minor_w > 0.0 {
        for &mv in &tl.ticks.minor {
            let px = twin_mapper.map_x(mv);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) = tick_endpoints(r.spine_pos, r.minor_len, r.tick_dir, r.positive_outward);
            sb.b2
                .push_line_segment(px, y1, px, y2, r.minor_w, minor_tick_col);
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
pub(crate) fn tessellate_pie(
    sb: &mut SceneBuilder<'_>,
    center: (f64, f64),
    pie_r: f64,
    angles: (f64, f64),
    wedge_color: Color,
    alpha: f32,
    multi_slice: bool,
) {
    let (a0, a1) = angles;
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
