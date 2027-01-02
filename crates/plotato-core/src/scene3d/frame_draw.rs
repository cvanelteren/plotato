//! Shared 3D axes frame geometry: octant selection, back panes, gridlines,
//! bounding-cube edges, and projected 3D tick/label layout.

use crate::camera::Camera3D;
use crate::scene3d::Frame3D;
use glam::Vec3;
use plotato_style::{Color, TextAlign, Theme};

/// Back/front unit-cube coordinates `(-0.5` or `+0.5)` selected from the camera's eye octant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeOctant {
    pub bx: f32,
    pub by: f32,
    pub bz: f32,
    pub fx: f32,
    pub fy: f32,
    pub fz: f32,
}

impl CubeOctant {
    /// Compute back (`bx, by, bz`) and front (`fx, fy, fz`) cube coordinates from `cam`.
    #[inline]
    pub fn from_camera(cam: &Camera3D) -> Self {
        let eye = cam.eye_position();
        let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
        let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
        let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
        Self {
            bx,
            by,
            bz,
            fx: -bx,
            fy: -by,
            fz: -bz,
        }
    }

    /// The three unit-cube back pane quads (XY at `bz`, XZ at `by`, YZ at `bx`).
    #[inline]
    pub fn back_pane_quads(&self) -> [[Vec3; 4]; 3] {
        let (bx, by, bz, fx, fy, fz) = (self.bx, self.by, self.bz, self.fx, self.fy, self.fz);
        [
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
        ]
    }

    /// The 9 back bounding-cube edges.
    #[inline]
    pub fn back_cube_edges(&self) -> [(Vec3, Vec3); 9] {
        let (bx, by, bz, fx, fy, fz) = (self.bx, self.by, self.bz, self.fx, self.fy, self.fz);
        [
            (Vec3::new(bx, by, bz), Vec3::new(fx, by, bz)),
            (Vec3::new(bx, by, bz), Vec3::new(bx, fy, bz)),
            (Vec3::new(bx, by, bz), Vec3::new(bx, by, fz)),
            (Vec3::new(fx, by, bz), Vec3::new(fx, fy, bz)),
            (Vec3::new(fx, by, bz), Vec3::new(fx, by, fz)),
            (Vec3::new(bx, fy, bz), Vec3::new(fx, fy, bz)),
            (Vec3::new(bx, fy, bz), Vec3::new(bx, fy, fz)),
            (Vec3::new(bx, by, fz), Vec3::new(fx, by, fz)),
            (Vec3::new(bx, by, fz), Vec3::new(bx, fy, fz)),
        ]
    }

    /// The 3 subtle front bounding-cube edges.
    #[inline]
    pub fn front_cube_edges(&self) -> [(Vec3, Vec3); 3] {
        let (bx, by, bz, fx, fy, fz) = (self.bx, self.by, self.bz, self.fx, self.fy, self.fz);
        [
            (Vec3::new(fx, fy, fz), Vec3::new(bx, fy, fz)),
            (Vec3::new(fx, fy, fz), Vec3::new(fx, by, fz)),
            (Vec3::new(fx, fy, fz), Vec3::new(fx, fy, bz)),
        ]
    }
}

/// Generate all back-pane grid line segments in unit-cube space for X, Y, and optional Z ticks.
pub fn back_grid_segments(
    frame: &Frame3D,
    oct: &CubeOctant,
    x_ticks: &[f64],
    y_ticks: &[f64],
    z_ticks: Option<&[f64]>,
) -> Vec<(Vec3, Vec3)> {
    let (bx, by, bz, fx, fy, fz) = (oct.bx, oct.by, oct.bz, oct.fx, oct.fy, oct.fz);
    let mut segs =
        Vec::with_capacity((x_ticks.len() + y_ticks.len() + z_ticks.map_or(0, <[f64]>::len)) * 2);
    for &val in x_ticks {
        if let Some(nx) = frame.norm_x(val)
            && (-0.501..=0.501).contains(&nx)
        {
            segs.push((Vec3::new(nx, by, bz), Vec3::new(nx, fy, bz)));
            segs.push((Vec3::new(nx, by, bz), Vec3::new(nx, by, fz)));
        }
    }
    for &val in y_ticks {
        if let Some(ny) = frame.norm_y(val)
            && (-0.501..=0.501).contains(&ny)
        {
            segs.push((Vec3::new(bx, ny, bz), Vec3::new(fx, ny, bz)));
            segs.push((Vec3::new(bx, ny, bz), Vec3::new(bx, ny, fz)));
        }
    }
    if let Some(zt) = z_ticks {
        for &val in zt {
            if let Some(nz) = frame.norm_z(val)
                && (-0.501..=0.501).contains(&nz)
            {
                segs.push((Vec3::new(bx, by, nz), Vec3::new(fx, by, nz)));
                segs.push((Vec3::new(bx, by, nz), Vec3::new(bx, fy, nz)));
            }
        }
    }
    segs
}

/// Outward 2D unit direction vector from projected point `from` to `to`.
#[inline]
pub fn unit_dir_2d(from: [f64; 3], to: [f64; 3]) -> (f64, f64) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let len = dx.hypot(dy);
    if len < 1e-6 {
        (0.0, 1.0)
    } else {
        (dx / len, dy / len)
    }
}

/// Horizontal text alignment derived from outward X direction component `ox`.
#[inline]
pub fn align_from_dir(ox: f64) -> TextAlign {
    if ox > 0.25 {
        TextAlign::Left
    } else if ox < -0.25 {
        TextAlign::Right
    } else {
        TextAlign::Center
    }
}

/// A projected 2D tick segment in point space.
#[derive(Debug, Clone, Copy)]
pub struct TickMark3D {
    pub a: [f64; 2],
    pub b: [f64; 2],
}

/// A projected 3D tick or axis label in point space.
#[derive(Debug, Clone)]
pub struct AxisLabel3D {
    pub text: String,
    pub x_pt: f64,
    pub y_pt: f64,
    pub font_size_pt: f64,
    pub color: Color,
    pub align: TextAlign,
    pub rotation_deg: f64,
}

/// Output of [`compute_3d_ticks_and_labels`].
#[derive(Debug, Default)]
pub struct FrameTicks3D {
    pub ticks: Vec<(TickMark3D, AxisLabel3D)>,
    pub x_axis_label: Option<AxisLabel3D>,
    pub y_axis_label: Option<AxisLabel3D>,
    pub z_axis_label: Option<AxisLabel3D>,
}

/// Inputs for [`compute_3d_ticks_and_labels`] and [`compute_pdf_frame_3d`].
#[derive(Debug, Clone, Copy)]
pub struct TickLabelInputs<'a> {
    pub x_ticks: &'a [(f64, &'a str)],
    pub show_x: bool,
    pub y_ticks: &'a [(f64, &'a str)],
    pub show_y: bool,
    pub z_ticks: Option<&'a [(f64, &'a str)]>,
    pub xlabel: Option<&'a str>,
    pub ylabel: Option<&'a str>,
    pub zlabel: Option<&'a str>,
}

/// Compute projected X/Y/Z tick marks, tick labels, and X/Y/Z axis labels shared by SVG,
/// CPU, WGPU, and PDF so 3D framing and typography match across every backend.
pub fn compute_3d_ticks_and_labels(
    frame: &Frame3D,
    oct: &CubeOctant,
    inputs: &TickLabelInputs<'_>,
    theme: &Theme,
) -> FrameTicks3D {
    let (bx, by, bz, fx, fy) = (oct.bx, oct.by, oct.bz, oct.fx, oct.fy);
    let tick_len = theme.tick_major_size;
    let mut out = FrameTicks3D::default();

    // Helper: outward distance from an X/Y edge needed to clear tick labels along `(ox, oy)`.
    let compute_edge_label_pos = |p_mid: [f64; 3],
                                  edge_max_y: f64,
                                  ox: f64,
                                  oy: f64,
                                  dist: f64,
                                  align: TextAlign,
                                  ticks: &[(f64, &str)],
                                  show_ticks: bool,
                                  axis_label: &str|
     -> (f64, f64, TextAlign) {
        let mut max_tick_ext = 0.0_f64;
        if show_ticks {
            for &(_, lbl) in ticks {
                if lbl.is_empty() {
                    continue;
                }
                let (tw, th) = plotato_style::estimate_text_size(lbl, theme.tick_label_size, false);
                let ext_x = if matches!(align, TextAlign::Center) {
                    0.5 * tw
                } else {
                    tw
                };
                let ext_y = 0.5 * th;
                max_tick_ext = max_tick_ext.max(ext_x * ox.abs() + ext_y * oy.abs());
            }
        }
        let (lbl_w, lbl_h) = plotato_style::estimate_text_size(axis_label, theme.label_size, false);
        let base_offset = if show_ticks && !ticks.is_empty() {
            dist + max_tick_ext + 0.65 * lbl_h + 7.0
        } else {
            tick_len + 0.7 * lbl_h + 6.0
        };
        let mut lx = p_mid[0] + ox * base_offset;
        let mut ly = p_mid[1] + oy * base_offset;
        let lalign = align_from_dir(ox);
        // Keep long axis labels inside the plot viewport width when possible; if clamping
        // shifts the label back toward the slanted edge, push it below the edge's tick band
        // so it never collides with tick labels.
        let left_lim = frame.plot_rect_pt.x - 16.0;
        let right_lim = frame.plot_rect_pt.x + frame.plot_rect_pt.width + 16.0;
        let (span_l, span_r) = match lalign {
            TextAlign::Left => (0.0, lbl_w),
            TextAlign::Right => (lbl_w, 0.0),
            TextAlign::Center => (0.5 * lbl_w, 0.5 * lbl_w),
        };
        let orig_lx = lx;
        if lx - span_l < left_lim {
            lx = left_lim + span_l;
        } else if lx + span_r > right_lim {
            lx = right_lim - span_r;
        }
        let inward_shift = ((orig_lx - lx) * ox.signum()).max(0.0);
        if inward_shift > 8.0 && oy > 0.05 {
            let below_edge =
                edge_max_y + oy * dist + 0.5 * theme.tick_label_size + 0.5 * lbl_h + 6.0;
            ly = ly.max(below_edge);
        } else if show_ticks && oy > 0.15 {
            let min_y = p_mid[1] + oy * dist + 0.5 * theme.tick_label_size + 0.5 * lbl_h + 5.0;
            if ly < min_y {
                ly = min_y;
            }
        }
        (lx, ly, lalign)
    };

    {
        let p_in = frame.project_pt(Vec3::new(0.0, by, bz));
        let p_out = frame.project_pt(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        let align = align_from_dir(ox);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        if inputs.show_x {
            for &(val, label) in inputs.x_ticks {
                if let Some(nx) = frame.norm_x(val)
                    && (-0.501..=0.501).contains(&nx)
                {
                    let p = frame.project_pt(Vec3::new(nx, fy, bz));
                    out.ticks.push((
                        TickMark3D {
                            a: [p[0], p[1]],
                            b: [p[0] + ox * tick_len, p[1] + oy * tick_len],
                        },
                        AxisLabel3D {
                            text: label.to_string(),
                            x_pt: p[0] + ox * dist,
                            y_pt: p[1] + oy * dist,
                            font_size_pt: theme.tick_label_size,
                            color: theme.tick_color,
                            align,
                            rotation_deg: 0.0,
                        },
                    ));
                }
            }
        }
        if let Some(xlabel) = inputs.xlabel.map(str::trim).filter(|s| !s.is_empty()) {
            let p_e0 = frame.project_pt(Vec3::new(-0.5, fy, bz));
            let p_e1 = frame.project_pt(Vec3::new(0.5, fy, bz));
            let (lx, ly, lalign) = compute_edge_label_pos(
                p_out,
                p_e0[1].max(p_e1[1]),
                ox,
                oy,
                dist,
                align,
                inputs.x_ticks,
                inputs.show_x,
                xlabel,
            );
            out.x_axis_label = Some(AxisLabel3D {
                text: xlabel.to_string(),
                x_pt: lx,
                y_pt: ly,
                font_size_pt: theme.label_size,
                color: theme.label_color,
                align: lalign,
                rotation_deg: 0.0,
            });
        }
    }

    {
        let p_in = frame.project_pt(Vec3::new(bx, 0.0, bz));
        let p_out = frame.project_pt(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        let align = align_from_dir(ox);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        if inputs.show_y {
            for &(val, label) in inputs.y_ticks {
                if let Some(ny) = frame.norm_y(val)
                    && (-0.501..=0.501).contains(&ny)
                {
                    let p = frame.project_pt(Vec3::new(fx, ny, bz));
                    out.ticks.push((
                        TickMark3D {
                            a: [p[0], p[1]],
                            b: [p[0] + ox * tick_len, p[1] + oy * tick_len],
                        },
                        AxisLabel3D {
                            text: label.to_string(),
                            x_pt: p[0] + ox * dist,
                            y_pt: p[1] + oy * dist,
                            font_size_pt: theme.tick_label_size,
                            color: theme.tick_color,
                            align,
                            rotation_deg: 0.0,
                        },
                    ));
                }
            }
        }
        if let Some(ylabel) = inputs.ylabel.map(str::trim).filter(|s| !s.is_empty()) {
            let p_e0 = frame.project_pt(Vec3::new(fx, -0.5, bz));
            let p_e1 = frame.project_pt(Vec3::new(fx, 0.5, bz));
            let (lx, ly, lalign) = compute_edge_label_pos(
                p_out,
                p_e0[1].max(p_e1[1]),
                ox,
                oy,
                dist,
                align,
                inputs.y_ticks,
                inputs.show_y,
                ylabel,
            );
            out.y_axis_label = Some(AxisLabel3D {
                text: ylabel.to_string(),
                x_pt: lx,
                y_pt: ly,
                font_size_pt: theme.label_size,
                color: theme.label_color,
                align: lalign,
                rotation_deg: 0.0,
            });
        }
    }

    if let Some(zt) = inputs.z_ticks {
        let cand_a = frame.project_pt(Vec3::new(fx, by, 0.0));
        let cand_b = frame.project_pt(Vec3::new(bx, fy, 0.0));
        let center = frame.project_pt(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = frame.project_pt(Vec3::new(zx, zy, 0.0));
        let ox = if edge_pt[0] >= center[0] { 1.0 } else { -1.0 };
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
        let dist = tick_len + theme.tick_major_pad + 2.0;
        let mut max_z_tick_w = 0.0_f64;
        for &(val, label) in zt {
            if let Some(nz) = frame.norm_z(val)
                && (-0.501..=0.501).contains(&nz)
            {
                let (tw, _) =
                    plotato_style::estimate_text_size(label, theme.tick_label_size, false);
                max_z_tick_w = max_z_tick_w.max(tw);
                let p = frame.project_pt(Vec3::new(zx, zy, nz));
                out.ticks.push((
                    TickMark3D {
                        a: [p[0], p[1]],
                        b: [p[0] + ox * tick_len, p[1]],
                    },
                    AxisLabel3D {
                        text: label.to_string(),
                        x_pt: p[0] + ox * dist,
                        y_pt: p[1],
                        font_size_pt: theme.tick_label_size,
                        color: theme.tick_color,
                        align,
                        rotation_deg: 0.0,
                    },
                ));
            }
        }
        if let Some(zlabel) = inputs.zlabel.map(str::trim).filter(|s| !s.is_empty()) {
            let p_mid = frame.project_pt(Vec3::new(zx, zy, 0.0));
            let label_offset = dist + max_z_tick_w + 0.65 * theme.label_size + 6.0;
            out.z_axis_label = Some(AxisLabel3D {
                text: zlabel.to_string(),
                x_pt: p_mid[0] + ox * label_offset,
                y_pt: p_mid[1],
                font_size_pt: theme.label_size,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }

    out
}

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
