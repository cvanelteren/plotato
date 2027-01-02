//! Legacy PDF 3D frame projection helper retained for backwards API compatibility.

use glam::Vec3;
use plotato_style::{Color, TextAlign, Theme};

use super::frame::Frame3D;
use super::frame_draw::{AxisLabel3D, TickLabelInputs};

/// Projected 3D frame geometry for the PDF backend (preserving its back-face, cube-edge,
/// and axis-label conventions).
#[derive(Debug, Default)]
pub struct PdfFrame3D {
    pub back_panes: Vec<[[f64; 2]; 4]>,
    pub grid_segments: Vec<([f64; 2], [f64; 2])>,
    pub cube_edges: Vec<([f64; 2], [f64; 2])>,
    pub labels: Vec<AxisLabel3D>,
}

/// Compute PDF 3D back panes, grid lines, bounding cube edges, and axis labels.
pub fn compute_pdf_frame_3d(
    frame: &Frame3D,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    z_bounds: (f64, f64),
    inputs: &TickLabelInputs<'_>,
    theme: &Theme,
) -> PdfFrame3D {
    let proj = |nx: f32, ny: f32, nz: f32| frame.project_pt(Vec3::new(nx, ny, nz));
    let eye = frame.camera.eye_position();
    let faces: [([f32; 3], Vec3, [[f32; 3]; 4]); 6] = [
        (
            [-0.5, 0.0, 0.0],
            Vec3::NEG_X,
            [
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.5, 0.0, 0.0],
            Vec3::X,
            [
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.0, -0.5, 0.0],
            Vec3::NEG_Y,
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.5, 0.0],
            Vec3::Y,
            [
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -0.5],
            Vec3::NEG_Z,
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 0.0, 0.5],
            Vec3::Z,
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
    ];

    let mut out = PdfFrame3D::default();
    let mut is_back = [false; 6];
    for (fi, (center, normal, corners)) in faces.iter().enumerate() {
        let to_eye = eye - Vec3::from_array(*center);
        if normal.dot(to_eye) < 0.0 {
            is_back[fi] = true;
            let p0 = proj(corners[0][0], corners[0][1], corners[0][2]);
            let p1 = proj(corners[1][0], corners[1][1], corners[1][2]);
            let p2 = proj(corners[2][0], corners[2][1], corners[2][2]);
            let p3 = proj(corners[3][0], corners[3][1], corners[3][2]);
            out.back_panes.push([
                [p0[0], p0[1]],
                [p1[0], p1[1]],
                [p2[0], p2[1]],
                [p3[0], p3[1]],
            ]);
        }
    }

    let mut push_g = |a: [f32; 3], b: [f32; 3]| {
        let pa = proj(a[0], a[1], a[2]);
        let pb = proj(b[0], b[1], b[2]);
        out.grid_segments.push(([pa[0], pa[1]], [pb[0], pb[1]]));
    };
    if is_back[4] || is_back[5] {
        let zp = if is_back[4] { -0.5 } else { 0.5 };
        for &(val, _) in inputs.x_ticks {
            if let Some(n) = frame.to_unit([val, y_bounds.0, z_bounds.0]) {
                push_g([n.x, -0.5, zp], [n.x, 0.5, zp]);
            }
        }
        for &(val, _) in inputs.y_ticks {
            if let Some(n) = frame.to_unit([x_bounds.0, val, z_bounds.0]) {
                push_g([-0.5, n.y, zp], [0.5, n.y, zp]);
            }
        }
    }
    if is_back[0] || is_back[1] {
        let xp = if is_back[0] { -0.5 } else { 0.5 };
        for &(val, _) in inputs.y_ticks {
            if let Some(n) = frame.to_unit([x_bounds.0, val, z_bounds.0]) {
                push_g([xp, n.y, -0.5], [xp, n.y, 0.5]);
            }
        }
        for &(val, _) in inputs.z_ticks.unwrap_or(&[]) {
            if let Some(n) = frame.to_unit([x_bounds.0, y_bounds.0, val]) {
                push_g([xp, -0.5, n.z], [xp, 0.5, n.z]);
            }
        }
    }
    if is_back[2] || is_back[3] {
        let yp = if is_back[2] { -0.5 } else { 0.5 };
        for &(val, _) in inputs.x_ticks {
            if let Some(n) = frame.to_unit([val, y_bounds.0, z_bounds.0]) {
                push_g([n.x, yp, -0.5], [n.x, yp, 0.5]);
            }
        }
        for &(val, _) in inputs.z_ticks.unwrap_or(&[]) {
            if let Some(n) = frame.to_unit([x_bounds.0, y_bounds.0, val]) {
                push_g([-0.5, yp, n.z], [0.5, yp, n.z]);
            }
        }
    }

    let proj_verts: [[f64; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ]
    .map(|v| proj(v[0], v[1], v[2]));
    for (i, j) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        out.cube_edges.push((
            [proj_verts[i][0], proj_verts[i][1]],
            [proj_verts[j][0], proj_verts[j][1]],
        ));
    }

    let center = frame.project_pt(Vec3::ZERO);
    let tick_sz = theme.tick_label_size * 0.9;
    let lbl_sz = theme.label_size * 0.95;
    let mut push_l =
        |text: &str, pos: [f64; 2], sz: f64, col: Color, align: TextAlign, rot: f64| {
            out.labels.push(AxisLabel3D {
                text: text.to_string(),
                x_pt: pos[0],
                y_pt: pos[1],
                font_size_pt: sz,
                color: col,
                align,
                rotation_deg: rot,
            });
        };
    let dir_from = |m: [f64; 3]| {
        let (dx, dy) = (m[0] - center[0], m[1] - center[1]);
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        [dx / len, dy / len]
    };

    let x_y = if frame.project_pt(Vec3::new(0.0, -0.5, -0.5))[1]
        >= frame.project_pt(Vec3::new(0.0, 0.5, -0.5))[1]
    {
        -0.5_f32
    } else {
        0.5_f32
    };
    let xm = frame.project_pt(Vec3::new(0.0, x_y, -0.5));
    let xd = dir_from(xm);
    for &(val, label) in inputs.x_ticks {
        if let Some(nx) = frame.norm_x(val) {
            let p = frame.project_pt(Vec3::new(nx, x_y, -0.5));
            push_l(
                label,
                [p[0] + xd[0] * 8.0, p[1] + xd[1] * 8.0],
                tick_sz,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        }
    }
    if let Some(lbl) = inputs.xlabel {
        push_l(
            lbl,
            [xm[0] + xd[0] * 20.0, xm[1] + xd[1] * 20.0],
            lbl_sz,
            theme.label_color,
            TextAlign::Center,
            0.0,
        );
    }

    let y_x = if frame.project_pt(Vec3::new(-0.5, 0.0, -0.5))[1]
        >= frame.project_pt(Vec3::new(0.5, 0.0, -0.5))[1]
    {
        -0.5_f32
    } else {
        0.5_f32
    };
    let ym = frame.project_pt(Vec3::new(y_x, 0.0, -0.5));
    let yd = dir_from(ym);
    for &(val, label) in inputs.y_ticks {
        if let Some(ny) = frame.norm_y(val) {
            let p = frame.project_pt(Vec3::new(y_x, ny, -0.5));
            push_l(
                label,
                [p[0] + yd[0] * 8.0, p[1] + yd[1] * 8.0],
                tick_sz,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        }
    }
    if let Some(lbl) = inputs.ylabel {
        push_l(
            lbl,
            [ym[0] + yd[0] * 20.0, ym[1] + yd[1] * 20.0],
            lbl_sz,
            theme.label_color,
            TextAlign::Center,
            0.0,
        );
    }

    let z_corner = [[-0.5_f32, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
        .into_iter()
        .max_by(|a, b| {
            frame.project_pt(Vec3::new(a[0], a[1], 0.0))[0]
                .total_cmp(&frame.project_pt(Vec3::new(b[0], b[1], 0.0))[0])
        })
        .unwrap_or([0.5, -0.5]);
    for &(val, label) in inputs.z_ticks.unwrap_or(&[]) {
        if let Some(nz) = frame.norm_z(val) {
            let p = frame.project_pt(Vec3::new(z_corner[0], z_corner[1], nz));
            push_l(
                label,
                [p[0] + 6.0, p[1]],
                tick_sz,
                theme.tick_color,
                TextAlign::Left,
                0.0,
            );
        }
    }
    if let Some(lbl) = inputs.zlabel {
        let m = frame.project_pt(Vec3::new(z_corner[0], z_corner[1], 0.0));
        push_l(
            lbl,
            [m[0] + 24.0, m[1]],
            lbl_sz,
            theme.label_color,
            TextAlign::Center,
            -90.0,
        );
    }

    out
}
