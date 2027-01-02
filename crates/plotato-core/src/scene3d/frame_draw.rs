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

    let mut tick_meta: Vec<(u8, f64, f64)> = Vec::new();
    let x_out_dir;
    let y_out_dir;
    let mut z_out_x = 1.0_f64;

    {
        let p_in = frame.project_pt(Vec3::new(0.0, by, bz));
        let p_out = frame.project_pt(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        x_out_dir = (ox, oy);
        let align = align_from_dir(ox);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        if inputs.show_x {
            let mut x_cand: Vec<(TickMark3D, AxisLabel3D)> = Vec::new();
            for &(val, label) in inputs.x_ticks {
                if let Some(nx) = frame.norm_x(val)
                    && (-0.501..=0.501).contains(&nx)
                {
                    let p = frame.project_pt(Vec3::new(nx, fy, bz));
                    x_cand.push((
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
            for item in thin_axis_ticks_3d(x_cand) {
                tick_meta.push((0, ox, oy));
                out.ticks.push(item);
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
        y_out_dir = (ox, oy);
        let align = align_from_dir(ox);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        if inputs.show_y {
            let mut y_cand: Vec<(TickMark3D, AxisLabel3D)> = Vec::new();
            for &(val, label) in inputs.y_ticks {
                if let Some(ny) = frame.norm_y(val)
                    && (-0.501..=0.501).contains(&ny)
                {
                    let p = frame.project_pt(Vec3::new(fx, ny, bz));
                    y_cand.push((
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
            for item in thin_axis_ticks_3d(y_cand) {
                tick_meta.push((1, ox, oy));
                out.ticks.push(item);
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
        z_out_x = ox;
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
        let dist = tick_len + theme.tick_major_pad + 2.0;
        let mut max_z_tick_w = 0.0_f64;
        let mut z_cand: Vec<(TickMark3D, AxisLabel3D)> = Vec::new();
        for &(val, label) in zt {
            if let Some(nz) = frame.norm_z(val)
                && (-0.501..=0.501).contains(&nz)
            {
                let (tw, _) =
                    plotato_style::estimate_text_size(label, theme.tick_label_size, false);
                max_z_tick_w = max_z_tick_w.max(tw);
                let p = frame.project_pt(Vec3::new(zx, zy, nz));
                z_cand.push((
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
        for item in thin_axis_ticks_3d(z_cand) {
            tick_meta.push((2, ox, 0.0));
            out.ticks.push(item);
        }
        if let Some(zlabel) = inputs.zlabel.map(str::trim).filter(|s| !s.is_empty()) {
            let p_mid = frame.project_pt(Vec3::new(zx, zy, 0.0));
            let label_offset = dist + max_z_tick_w * 1.12 + 0.65 * theme.label_size + 7.0;
            let raw_x = p_mid[0] + ox * label_offset;
            let gutter_reach = (label_offset + 4.0).max(34.0);
            let left_gutter_lim =
                (0.5 * theme.label_size + 3.0).max(frame.plot_rect_pt.x - gutter_reach);
            let right_gutter_lim = frame.plot_rect_pt.x + frame.plot_rect_pt.width + gutter_reach;
            let clamped_x = raw_x.clamp(left_gutter_lim, right_gutter_lim);
            out.z_axis_label = Some(AxisLabel3D {
                text: zlabel.to_string(),
                x_pt: clamped_x,
                y_pt: p_mid[1],
                font_size_pt: theme.label_size,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }

    resolve_3d_tick_label_overlaps(&mut out.ticks, &mut tick_meta);
    resolve_3d_axis_label_overlaps(
        &out.ticks,
        &mut out.x_axis_label,
        &mut out.y_axis_label,
        &mut out.z_axis_label,
        x_out_dir,
        y_out_dir,
        z_out_x,
    );

    out
}

/// Conservative screen-space bounding box `(x0, y0, x1, y1)` of a 3D label (supports `-90 deg`).
fn label_bbox_3d(lbl: &AxisLabel3D) -> (f64, f64, f64, f64) {
    let (raw_w, h) = plotato_style::estimate_text_size(&lbl.text, lbl.font_size_pt, false);
    // 1.15x width / 1.15x height safety accounts for real font glyph metrics across PDF/SVG/PNG.
    let w = raw_w * 1.15;
    let hh = h * 0.58;
    if (lbl.rotation_deg.abs() - 90.0).abs() < 15.0 {
        (
            lbl.x_pt - hh,
            lbl.y_pt - 0.5 * w,
            lbl.x_pt + hh,
            lbl.y_pt + 0.5 * w,
        )
    } else {
        let (x0, x1) = match lbl.align {
            TextAlign::Left => (lbl.x_pt, lbl.x_pt + w),
            TextAlign::Right => (lbl.x_pt - w, lbl.x_pt),
            TextAlign::Center => (lbl.x_pt - 0.5 * w, lbl.x_pt + 0.5 * w),
        };
        (x0, lbl.y_pt - hh, x1, lbl.y_pt + hh)
    }
}

/// Thin ticks along a single 3D axis if adjacent tick label boxes would collide, allowing
/// reduction down to 1 tick when a severely foreshortened edge cannot fit two labels cleanly.
fn thin_axis_ticks_3d(ticks: Vec<(TickMark3D, AxisLabel3D)>) -> Vec<(TickMark3D, AxisLabel3D)> {
    let n = ticks.len();
    if n <= 1 {
        return ticks;
    }
    let pad = 2.0_f64;
    let boxes: Vec<(f64, f64, f64, f64)> = ticks.iter().map(|(_, l)| label_bbox_3d(l)).collect();
    let has_overlap = |indices: &[usize]| -> bool {
        for a in 0..indices.len() {
            let (ax0, ay0, ax1, ay1) = boxes[indices[a]];
            for &ib in &indices[(a + 1)..] {
                let (bx0, by0, bx1, by1) = boxes[ib];
                if (ax1 + pad).min(bx1 + pad) > (ax0 - pad).max(bx0 - pad)
                    && (ay1 + pad).min(by1 + pad) > (ay0 - pad).max(by0 - pad)
                {
                    return true;
                }
            }
        }
        false
    };
    let all_idx: Vec<usize> = (0..n).collect();
    if !has_overlap(&all_idx) {
        return ticks;
    }
    for step in 2..n {
        let kept: Vec<usize> = (0..n).step_by(step).collect();
        if !has_overlap(&kept) {
            return kept.into_iter().map(|i| ticks[i].clone()).collect();
        }
    }
    if n >= 2 && !has_overlap(&[0, n - 1]) {
        return vec![ticks[0].clone(), ticks[n - 1].clone()];
    }
    vec![ticks[n / 2].clone()]
}

/// Push X/Y/Z axis labels outward if their bounding boxes collide with any tick label or each other.
fn resolve_3d_axis_label_overlaps(
    ticks: &[(TickMark3D, AxisLabel3D)],
    x_label: &mut Option<AxisLabel3D>,
    y_label: &mut Option<AxisLabel3D>,
    z_label: &mut Option<AxisLabel3D>,
    x_dir: (f64, f64),
    y_dir: (f64, f64),
    z_ox: f64,
) {
    let tick_boxes: Vec<(f64, f64, f64, f64)> =
        ticks.iter().map(|(_, l)| label_bbox_3d(l)).collect();
    let pad = 2.5_f64;
    let overlaps = |a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)| -> bool {
        (a.2 + pad).min(b.2 + pad) > (a.0 - pad).max(b.0 - pad)
            && (a.3 + pad).min(b.3 + pad) > (a.1 - pad).max(b.1 - pad)
    };

    let push_xy = |lbl: &mut AxisLabel3D, dir: (f64, f64)| {
        // Favor downward-outward displacement when the edge normal is nearly horizontal so
        // labels clear foreshortened edges cleanly without flying off left/right margins.
        let (dx, dy) = if dir.1.abs() < 0.25 {
            (dir.0 * 0.4, 0.92)
        } else {
            dir
        };
        let norm = dx.hypot(dy).max(1e-6);
        let (ux, uy) = (dx / norm, dy / norm);
        for _ in 0..32 {
            let lb = label_bbox_3d(lbl);
            if !tick_boxes.iter().any(|&tb| overlaps(lb, tb)) {
                break;
            }
            lbl.x_pt += ux * 3.0;
            lbl.y_pt += uy * 3.0;
        }
    };

    for _round in 0..3 {
        if let Some(xl) = x_label.as_mut() {
            push_xy(xl, x_dir);
        }
        if let Some(yl) = y_label.as_mut() {
            push_xy(yl, y_dir);
        }
        if let (Some(xl), Some(yl)) = (x_label.as_mut(), y_label.as_mut()) {
            for _ in 0..20 {
                let xb = label_bbox_3d(xl);
                let yb = label_bbox_3d(yl);
                if !overlaps(xb, yb) {
                    break;
                }
                let xcx = 0.5 * (xb.0 + xb.2);
                let ycx = 0.5 * (yb.0 + yb.2);
                if (xcx - ycx).abs() > 12.0 {
                    let s = if xcx <= ycx { -1.0 } else { 1.0 };
                    xl.x_pt += s * 2.5;
                    yl.x_pt -= s * 2.5;
                } else if xl.y_pt <= yl.y_pt {
                    yl.y_pt += 3.0;
                } else {
                    xl.y_pt += 3.0;
                }
            }
        }
        if let Some(zl) = z_label.as_mut() {
            for _ in 0..32 {
                let zb = label_bbox_3d(zl);
                let hit_tick = tick_boxes.iter().any(|&tb| overlaps(zb, tb));
                let hit_x = x_label
                    .as_ref()
                    .is_some_and(|xl| overlaps(zb, label_bbox_3d(xl)));
                let hit_y = y_label
                    .as_ref()
                    .is_some_and(|yl| overlaps(zb, label_bbox_3d(yl)));
                if !hit_tick && !hit_x && !hit_y {
                    break;
                }
                if hit_x || hit_y {
                    zl.y_pt -= 3.0;
                } else {
                    zl.x_pt += z_ox * 2.5;
                }
            }
        }
    }
}

/// Separate colliding 3D tick labels across both cross-axis and same-axis pairs, then prune
/// any residual overlapping tick labels that cannot be separated cleanly on foreshortened views.
fn resolve_3d_tick_label_overlaps(
    ticks: &mut Vec<(TickMark3D, AxisLabel3D)>,
    meta: &mut Vec<(u8, f64, f64)>,
) {
    let n = ticks.len().min(meta.len());
    if n < 2 {
        return;
    }
    let pad = 2.0_f64;
    for _pass in 0..16 {
        let mut any_moved = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let (ax0, ay0, ax1, ay1) = label_bbox_3d(&ticks[i].1);
                let (bx0, by0, bx1, by1) = label_bbox_3d(&ticks[j].1);
                let ov_x = (ax1 + pad).min(bx1 + pad) - (ax0 - pad).max(bx0 - pad);
                let ov_y = (ay1 + pad).min(by1 + pad) - (ay0 - pad).max(by0 - pad);
                if ov_x <= 0.0 || ov_y <= 0.0 {
                    continue;
                }
                any_moved = true;
                if meta[i].0 != meta[j].0 && (meta[i].0 == 2 || meta[j].0 == 2) {
                    let (z_idx, xy_idx) = if meta[i].0 == 2 { (i, j) } else { (j, i) };
                    ticks[z_idx].1.y_pt -= 0.55 * ov_y;
                    ticks[xy_idx].1.y_pt += 0.55 * ov_y;
                } else if ov_x <= ov_y {
                    let acx = 0.5 * (ax0 + ax1);
                    let bcx = 0.5 * (bx0 + bx1);
                    let sign = if acx <= bcx { -1.0 } else { 1.0 };
                    ticks[i].1.x_pt += sign * 0.55 * ov_x;
                    ticks[j].1.x_pt -= sign * 0.55 * ov_x;
                } else {
                    let acy = 0.5 * (ay0 + ay1);
                    let bcy = 0.5 * (by0 + by1);
                    let sign = if acy <= bcy { -1.0 } else { 1.0 };
                    ticks[i].1.y_pt += sign * 0.55 * ov_y;
                    ticks[j].1.y_pt -= sign * 0.55 * ov_y;
                }
            }
        }
        if !any_moved {
            break;
        }
    }

    // Strict post-displacement validation: drop any secondary tick label that still intersects
    // an already-accepted tick label (e.g. crowded foreshortened orthographic or grazing views).
    let mut kept_ticks: Vec<(TickMark3D, AxisLabel3D)> = Vec::with_capacity(n);
    let mut kept_meta: Vec<(u8, f64, f64)> = Vec::with_capacity(n);
    let mut kept_boxes: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n);
    let final_pad = 1.6_f64;
    for idx in 0..n {
        let cand = &ticks[idx];
        let cb = label_bbox_3d(&cand.1);
        let collides = kept_boxes.iter().any(|&(bx0, by0, bx1, by1)| {
            (cb.2 + final_pad).min(bx1 + final_pad) > (cb.0 - final_pad).max(bx0 - final_pad)
                && (cb.3 + final_pad).min(by1 + final_pad) > (cb.1 - final_pad).max(by0 - final_pad)
        });
        if !collides {
            kept_ticks.push(cand.clone());
            kept_meta.push(meta[idx]);
            kept_boxes.push(cb);
        }
    }
    *ticks = kept_ticks;
    *meta = kept_meta;
}

pub use super::pdf_frame::{PdfFrame3D, compute_pdf_frame_3d};
