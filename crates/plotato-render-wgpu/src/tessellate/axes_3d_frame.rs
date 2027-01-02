//! Dynamic per-frame 3D axes chrome: back panes, back grid lines, back/front cube edges,
//! projected 3D ticks/labels, and camera-sorted translucent triangle index ordering.
//!
//! Separated from static 3D content tessellation so interactive orbit frames rebuild only
//! lightweight chrome for the live camera without re-tessellating data geometry.

use std::ops::Range;

use glam::Vec3;
use plotato_core::scene3d::frame_draw::{
    CubeOctant, TickLabelInputs, back_grid_segments, compute_3d_ticks_and_labels,
};
use plotato_core::{AxesSpec, Camera3D, DisplayRect};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{FontWeight, Theme};

use crate::context::Vertex3D;
use crate::text::TextLabel;

use super::{Mapper3D as Frame3D, MeshBuilder2D, MeshBuilder3D, color_to_arr};

/// Build a [`Frame3D`] for `ax` / `al` at live camera `cam`.
fn make_frame(ax: &AxesSpec, al: &AxesLayout, cam: &Camera3D) -> Frame3D {
    let pb = al.plot_box;
    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    Frame3D::from_axes_spec(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax,
        al.x_bounds,
        al.y_bounds,
        z_bounds,
    )
}

/// Emit back panes, back grid lines, and 9 back bounding cube edges for `cam` into `b3`.
///
/// Returns `(back_solid_range, back_line_range)` index ranges inside `b3`.
pub(crate) fn tessellate_axes_3d_back_chrome(
    b3: &mut MeshBuilder3D,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
) -> (Range<u32>, Range<u32>) {
    let frame = make_frame(ax, al, cam);
    if !ax.config.axis_on {
        let pos = b3.idx_pos();
        return (pos..pos, pos..pos);
    }
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let oct = CubeOctant::from_camera(cam);

    // 1. Back panes
    let back_solid_start = b3.idx_pos();
    let pane_fill = color_to_arr(bg.lerp(theme.axes_edgecolor, 0.035), 1.0);
    for face in oct.back_pane_quads() {
        b3.push_quad(face[0], face[1], face[2], face[3], Vec3::ZERO, pane_fill);
    }
    let back_solid_end = b3.idx_pos();

    // 2. Back grid lines & 9 back cube edges
    let back_line_start = b3.idx_pos();
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.08));
    let x_vals: Vec<f64> = al.x_ticks.major.iter().map(|t| t.value).collect();
    let y_vals: Vec<f64> = al.y_ticks.major.iter().map(|t| t.value).collect();
    let z_vals: Option<Vec<f64>> = al
        .z_ticks
        .as_ref()
        .map(|zt| zt.major.iter().map(|t| t.value).collect());
    for (a, b) in back_grid_segments(&frame, &oct, &x_vals, &y_vals, z_vals.as_deref()) {
        b3.push_line(a, b, grid_col);
    }

    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    for (a, b) in oct.back_cube_edges() {
        b3.push_line(a, b, edge_col);
    }
    let back_line_end = b3.idx_pos();

    (
        back_solid_start..back_solid_end,
        back_line_start..back_line_end,
    )
}

/// Emit the 3 subtle front bounding cube edges for `cam` into `b3`.
pub(crate) fn tessellate_axes_3d_front_chrome(
    b3: &mut MeshBuilder3D,
    cam: &Camera3D,
    axis_on: bool,
    theme: &Theme,
) -> Range<u32> {
    let front_line_start = b3.idx_pos();
    if !axis_on {
        return front_line_start..front_line_start;
    }
    let oct = CubeOctant::from_camera(cam);
    let front_col = color_to_arr(theme.axes_edgecolor, 0.35);
    for (a, b) in oct.front_cube_edges() {
        b3.push_line(a, b, front_col);
    }
    let front_line_end = b3.idx_pos();
    front_line_start..front_line_end
}

/// Emit projected 3D X/Y/Z tick marks into `b2` and projected tick labels + X/Y/Z axis labels into `labels`.
pub(crate) fn tessellate_axes_3d_ticks_and_labels(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
) {
    if !ax.config.axis_on {
        return;
    }
    let frame = make_frame(ax, al, cam);
    let oct = CubeOctant::from_camera(cam);
    let tick_lw = theme.tick_major_width;
    let tick_col = color_to_arr(theme.tick_color, 1.0);

    let x_ticks: Vec<(f64, &str)> = al
        .x_ticks
        .major
        .iter()
        .map(|t| (t.value, t.label.as_str()))
        .collect();
    let y_ticks: Vec<(f64, &str)> = al
        .y_ticks
        .major
        .iter()
        .map(|t| (t.value, t.label.as_str()))
        .collect();
    let z_ticks: Option<Vec<(f64, &str)>> = al.z_ticks.as_ref().map(|zt| {
        zt.major
            .iter()
            .map(|t| (t.value, t.label.as_str()))
            .collect()
    });
    let ticks_layout = compute_3d_ticks_and_labels(
        &frame,
        &oct,
        &TickLabelInputs {
            x_ticks: &x_ticks,
            show_x: al.show_x_ticklabels,
            y_ticks: &y_ticks,
            show_y: al.show_y_ticklabels,
            z_ticks: z_ticks.as_deref(),
            xlabel: ax.config.xlabel.as_deref(),
            ylabel: ax.config.ylabel.as_deref(),
            zlabel: ax.config.zlabel.as_deref(),
        },
        theme,
    );
    for (mark, lbl) in ticks_layout.ticks {
        b2.push_line_segment(
            mark.a[0], mark.a[1], mark.b[0], mark.b[1], tick_lw, tick_col,
        );
        labels.push(TextLabel {
            text: lbl.text,
            x_pt: lbl.x_pt,
            y_pt: lbl.y_pt,
            font_size_pt: lbl.font_size_pt,
            weight: FontWeight::Normal,
            color: lbl.color,
            align: lbl.align,
            rotation_deg: lbl.rotation_deg,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        });
    }
    for lbl in [
        ticks_layout.x_axis_label,
        ticks_layout.y_axis_label,
        ticks_layout.z_axis_label,
    ]
    .into_iter()
    .flatten()
    {
        labels.push(TextLabel {
            text: lbl.text,
            x_pt: lbl.x_pt,
            y_pt: lbl.y_pt,
            font_size_pt: lbl.font_size_pt,
            weight: FontWeight::Normal,
            color: lbl.color,
            align: lbl.align,
            rotation_deg: lbl.rotation_deg,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        });
    }
}

/// Sort translucent 3D triangles back-to-front (largest NDC depth first) for `cam` and `plot_box`.
pub(crate) fn sort_translucent_triangles_3d(
    verts: &[Vertex3D],
    base_indices: &[u32],
    cam: &Camera3D,
    plot_box: Rect,
) -> Vec<u32> {
    let n_tris = base_indices.len() / 3;
    let mut tri_order: Vec<(f64, usize)> = Vec::with_capacity(n_tris);
    for t in 0..n_tris {
        let i0 = base_indices[t * 3] as usize;
        let i1 = base_indices[t * 3 + 1] as usize;
        let i2 = base_indices[t * 3 + 2] as usize;
        let v0 = Vec3::from_array(verts[i0].pos);
        let v1 = Vec3::from_array(verts[i1].pos);
        let v2 = Vec3::from_array(verts[i2].pos);
        let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        let depth = cam.project_normalized(
            centroid,
            plot_box.x,
            plot_box.y,
            plot_box.width,
            plot_box.height,
        )[2];
        tri_order.push((depth, t));
    }
    tri_order.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = Vec::with_capacity(n_tris * 3);
    for (_, t) in tri_order {
        out.push(base_indices[t * 3]);
        out.push(base_indices[t * 3 + 1]);
        out.push(base_indices[t * 3 + 2]);
    }
    out
}
