//! Dynamic per-frame 3D axes chrome: back panes, back grid lines, back/front cube edges,
//! projected 3D ticks/labels, and camera-sorted translucent triangle index ordering.
//!
//! Separated from static 3D content tessellation so interactive orbit frames rebuild only
//! lightweight chrome for the live camera without re-tessellating data geometry.

use std::ops::Range;

use glam::Vec3;
use plotato_core::{AxesSpec, Camera3D};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{FontWeight, TextAlign, Theme};

use crate::context::Vertex3D;
use crate::text::TextLabel;

use super::{Mapper3D, MeshBuilder2D, MeshBuilder3D, color_to_arr};

/// Build a [`Mapper3D`] for `ax` / `al` at live camera `cam`.
fn make_mapper<'a>(ax: &'a AxesSpec, al: &AxesLayout, cam: &'a Camera3D) -> Mapper3D<'a> {
    let pb = al.plot_box;
    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    Mapper3D {
        cam,
        pb_x: pb.x,
        pb_y: pb.y,
        pb_w: pb.width,
        pb_h: pb.height,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        z_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        zscale: &ax.config.zscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    }
}

/// Compute `(bx, by, bz, fx, fy, fz)` back/front unit-cube coordinates from `cam`'s eye octant.
#[inline]
fn cube_octant_coords(cam: &Camera3D) -> (f32, f32, f32, f32, f32, f32) {
    let eye = cam.eye_position();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    (bx, by, bz, -bx, -by, -bz)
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
    let mapper = make_mapper(ax, al, cam);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let (bx, by, bz, fx, fy, fz) = cube_octant_coords(cam);

    // 1. Back panes
    let back_solid_start = b3.idx_pos();
    let pane_fill = color_to_arr(bg.lerp(theme.axes_edgecolor, 0.035), 1.0);
    let back_faces = [
        [
            Vec3::new(bx, by, bz),
            Vec3::new(fx, by, bz),
            Vec3::new(fx, fy, bz),
            Vec3::new(bx, fy, bz),
        ],
        [
            Vec3::new(bx, by, bz),
            Vec3::new(fx, by, bz),
            Vec3::new(fx, by, fz),
            Vec3::new(bx, by, fz),
        ],
        [
            Vec3::new(bx, by, bz),
            Vec3::new(bx, fy, bz),
            Vec3::new(bx, fy, fz),
            Vec3::new(bx, by, fz),
        ],
    ];
    for face in back_faces {
        b3.push_quad(face[0], face[1], face[2], face[3], Vec3::ZERO, pane_fill);
    }
    let back_solid_end = b3.idx_pos();

    // 2. Back grid lines & 9 back cube edges
    let back_line_start = b3.idx_pos();
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.08));
    for t in &al.x_ticks.major {
        if let Some(nx) = mapper.norm_x(t.value)
            && (-0.501..=0.501).contains(&nx)
        {
            b3.push_line(Vec3::new(nx, by, bz), Vec3::new(nx, fy, bz), grid_col);
            b3.push_line(Vec3::new(nx, by, bz), Vec3::new(nx, by, fz), grid_col);
        }
    }
    for t in &al.y_ticks.major {
        if let Some(ny) = mapper.norm_y(t.value)
            && (-0.501..=0.501).contains(&ny)
        {
            b3.push_line(Vec3::new(bx, ny, bz), Vec3::new(fx, ny, bz), grid_col);
            b3.push_line(Vec3::new(bx, ny, bz), Vec3::new(bx, ny, fz), grid_col);
        }
    }
    if let Some(zt) = &al.z_ticks {
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                b3.push_line(Vec3::new(bx, by, nz), Vec3::new(fx, by, nz), grid_col);
                b3.push_line(Vec3::new(bx, by, nz), Vec3::new(bx, fy, nz), grid_col);
            }
        }
    }

    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let back_edges = [
        (Vec3::new(bx, by, bz), Vec3::new(fx, by, bz)),
        (Vec3::new(bx, by, bz), Vec3::new(bx, fy, bz)),
        (Vec3::new(bx, by, bz), Vec3::new(bx, by, fz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, fy, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(bx, fy, bz), Vec3::new(bx, fy, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(bx, fy, fz)),
    ];
    for (a, b) in back_edges {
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
    theme: &Theme,
) -> Range<u32> {
    let (bx, by, bz, fx, fy, fz) = cube_octant_coords(cam);
    let front_line_start = b3.idx_pos();
    let front_col = color_to_arr(theme.axes_edgecolor, 0.35);
    let front_edges = [
        (Vec3::new(fx, fy, fz), Vec3::new(bx, fy, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, fy, bz)),
    ];
    for (a, b) in front_edges {
        b3.push_line(a, b, front_col);
    }
    let front_line_end = b3.idx_pos();
    front_line_start..front_line_end
}

/// Emit projected 3D X/Y/Z tick marks into `b2` and projected tick labels + Z axis label into `labels`.
pub(crate) fn tessellate_axes_3d_ticks_and_labels(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
) {
    let mapper = make_mapper(ax, al, cam);
    let (bx, by, bz, fx, fy, _fz) = cube_octant_coords(cam);
    let tick_len = theme.tick_major_size;
    let tick_lw = theme.tick_major_width;
    let tick_col = color_to_arr(theme.tick_color, 1.0);

    if al.show_x_ticklabels {
        let p_in = mapper.project_norm(Vec3::new(0.0, by, bz));
        let p_out = mapper.project_norm(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.x_ticks.major {
            if let Some(nx) = mapper.norm_x(t.value)
                && (-0.501..=0.501).contains(&nx)
            {
                let p = mapper.project_norm(Vec3::new(nx, fy, bz));
                b2.push_line_segment(
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1] + oy * tick_len,
                    tick_lw,
                    tick_col,
                );
                let dist = tick_len + theme.tick_major_pad + 3.0;
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: p[0] + ox * dist,
                    y_pt: p[1] + oy * dist,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: align_from_dir(ox),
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

    if al.show_y_ticklabels {
        let p_in = mapper.project_norm(Vec3::new(bx, 0.0, bz));
        let p_out = mapper.project_norm(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.y_ticks.major {
            if let Some(ny) = mapper.norm_y(t.value)
                && (-0.501..=0.501).contains(&ny)
            {
                let p = mapper.project_norm(Vec3::new(fx, ny, bz));
                b2.push_line_segment(
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1] + oy * tick_len,
                    tick_lw,
                    tick_col,
                );
                let dist = tick_len + theme.tick_major_pad + 3.0;
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: p[0] + ox * dist,
                    y_pt: p[1] + oy * dist,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: align_from_dir(ox),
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

    if let Some(zt) = &al.z_ticks {
        let cand_a = mapper.project_norm(Vec3::new(fx, by, 0.0));
        let cand_b = mapper.project_norm(Vec3::new(bx, fy, 0.0));
        let center = mapper.project_norm(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = mapper.project_norm(Vec3::new(zx, zy, 0.0));
        let ox = if edge_pt[0] >= center[0] { 1.0 } else { -1.0 };
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                let p = mapper.project_norm(Vec3::new(zx, zy, nz));
                b2.push_line_segment(p[0], p[1], p[0] + ox * tick_len, p[1], tick_lw, tick_col);
                let dist = tick_len + theme.tick_major_pad + 1.0;
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: p[0] + ox * dist,
                    y_pt: p[1],
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align,
                    rotation_deg: 0.0,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
        if let Some(zlabel) = ax
            .config
            .zlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let p_mid = mapper.project_norm(Vec3::new(zx, zy, 0.0));
            let label_offset = tick_len + theme.tick_major_pad + 26.0;
            labels.push(TextLabel {
                text: zlabel.to_string(),
                x_pt: p_mid[0] + ox * label_offset,
                y_pt: p_mid[1],
                font_size_pt: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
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

fn unit_dir_2d(from: [f64; 3], to: [f64; 3]) -> (f64, f64) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let len = dx.hypot(dy);
    if len < 1e-6 {
        (0.0, 1.0)
    } else {
        (dx / len, dy / len)
    }
}

fn align_from_dir(ox: f64) -> TextAlign {
    if ox > 0.25 {
        TextAlign::Left
    } else if ox < -0.25 {
        TextAlign::Right
    } else {
        TextAlign::Center
    }
}
