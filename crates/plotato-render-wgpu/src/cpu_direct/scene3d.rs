//! Direct CPU software Z-buffer (`f32` depth buffer) 3D axes renderer for `cpu_direct`.
//!
//! Matches WGPU's hardware `Depth32Float` depth buffer so intersecting 3D surfaces,
//! meshes, lines, wireframes, and occluded 3D scatter points render with exact per-pixel
//! occlusion and zero z-fighting on pure-Rust CPU (`backend="cpu"`).

use glam::Vec3;
use plotato_core::scene3d::Frame3D;
use plotato_core::scene3d::clip::{ClipVert3d, clip_polygon_to_unit_cube, is_in_unit_cube};
use plotato_core::scene3d::frame_draw::{
    CubeOctant, TickLabelInputs, back_grid_segments, compute_3d_ticks_and_labels,
};
use plotato_core::scene3d::series_lower::{
    Scene3dSink, SurfaceGrid3d, is_standard_3d_series_supported, try_lower_3d_line_series,
    try_lower_3d_solid_series,
};
use plotato_core::{AxesSpec, Camera3D, DisplayRect, FigureSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, Theme};
use resvg::tiny_skia::{
    FillRule, LineCap, PathBuilder, Pixmap, Rect as SkiaRect, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::RenderCtx;
use super::primitives::{push_positioned_label, solid_paint, stroke_segment};

/// Premultiplied RGBA8 pixel blend (`src_straight` over `dst_premul`).
#[inline]
fn blend_premul_pixel(dst: &mut [u8], r: f32, g: f32, b: f32, a: f32) {
    let sa = a.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    if sa >= 0.999 {
        dst[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        dst[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        dst[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
        dst[3] = 255;
        return;
    }
    let inv_sa = 1.0 - sa;
    let sr = r.clamp(0.0, 1.0) * sa;
    let sg = g.clamp(0.0, 1.0) * sa;
    let sb = b.clamp(0.0, 1.0) * sa;
    let dr = dst[0] as f32 / 255.0;
    let dg = dst[1] as f32 / 255.0;
    let db = dst[2] as f32 / 255.0;
    let da = dst[3] as f32 / 255.0;
    dst[0] = ((sr + dr * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
    dst[1] = ((sg + dg * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
    dst[2] = ((sb + db * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
    dst[3] = ((sa + da * inv_sa).clamp(0.0, 1.0) * 255.0).round() as u8;
}

struct ZBufTarget<'a> {
    pixels: &'a mut [u8],
    img_w: usize,
    zbuf: &'a mut [f32],
    clip: [i32; 4],
}

/// Rasterize a single 3D triangle against an `f32` Z-buffer (`zbuf`, cleared to `1.0`).
fn rasterize_tri_zbuf(
    t: &mut ZBufTarget<'_>,
    pts: [[f32; 3]; 3],
    cols: [[f32; 4]; 3],
    depth_write: bool,
) {
    let [p0, p1, p2] = pts;
    let [c0, c1, c2] = cols;
    let [clip_x0, clip_y0, clip_x1, clip_y1] = t.clip;
    let min_x = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).max(clip_x0);
    let max_x = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).min(clip_x1 - 1);
    let min_y = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).max(clip_y0);
    let max_y = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).min(clip_y1 - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
    if !area.is_finite() || area.abs() < 1e-6 {
        return;
    }
    let inv_area = 1.0 / area;
    let z_bias = 2e-5_f32;

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row_off = (y as usize) * t.img_w;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * inv_area;
            let w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                continue;
            }
            let z = (w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + z_bias).clamp(0.0, 1.0);
            let idx = row_off + (x as usize);
            if z <= t.zbuf[idx] {
                if depth_write {
                    t.zbuf[idx] = z;
                }
                let r = w0 * c0[0] + w1 * c1[0] + w2 * c2[0];
                let g = w0 * c0[1] + w1 * c1[1] + w2 * c2[1];
                let b = w0 * c0[2] + w1 * c1[2] + w2 * c2[2];
                let a = w0 * c0[3] + w1 * c1[3] + w2 * c2[3];
                blend_premul_pixel(&mut t.pixels[idx * 4..idx * 4 + 4], r, g, b, a);
            }
        }
    }
}

/// Rasterize a depth-tested 3D line segment with subtle negative depth bias (zero z-fighting).
fn rasterize_line_zbuf(
    t: &mut ZBufTarget<'_>,
    p0: [f32; 3],
    p1: [f32; 3],
    col: [f32; 4],
    width_px: f32,
) {
    if col[3] <= 0.0 || !p0[0].is_finite() || !p1[0].is_finite() {
        return;
    }
    let [clip_x0, clip_y0, clip_x1, clip_y1] = t.clip;
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    let steps = (len.ceil() as i32).max(1);
    let rad = (0.5 * width_px).max(0.5);
    let r_ceil = rad.ceil() as i32;
    let line_bias = -1.5e-4_f32;

    for s in 0..=steps {
        let u = s as f32 / steps as f32;
        let cx = p0[0] + u * dx;
        let cy = p0[1] + u * dy;
        let cz = (p0[2] + u * (p1[2] - p0[2]) + line_bias).clamp(0.0, 1.0);
        let ix = cx.floor() as i32;
        let iy = cy.floor() as i32;
        for oy in -r_ceil..=r_ceil {
            let y = iy + oy;
            if y < clip_y0 || y >= clip_y1 {
                continue;
            }
            let row_off = (y as usize) * t.img_w;
            for ox in -r_ceil..=r_ceil {
                let x = ix + ox;
                if x < clip_x0 || x >= clip_x1 {
                    continue;
                }
                let d = ((x as f32 + 0.5) - cx).hypot((y as f32 + 0.5) - cy);
                if d <= rad + 0.5 {
                    let cov = (rad + 0.5 - d).clamp(0.0, 1.0);
                    let idx = row_off + (x as usize);
                    if cz <= t.zbuf[idx] {
                        if cov > 0.5 && col[3] >= 0.99 {
                            t.zbuf[idx] = cz;
                        }
                        blend_premul_pixel(
                            &mut t.pixels[idx * 4..idx * 4 + 4],
                            col[0],
                            col[1],
                            col[2],
                            col[3] * cov,
                        );
                    }
                }
            }
        }
    }
}

/// Rasterize a depth-tested 3D scatter sphere/disc with subtle spherical front-cap depth profile.
fn rasterize_point_zbuf(
    t: &mut ZBufTarget<'_>,
    center: [f32; 3],
    radius_px: f32,
    fill: [f32; 4],
    edge: [f32; 4],
) {
    if fill[3] <= 0.0 || !center[0].is_finite() || radius_px <= 0.0 {
        return;
    }
    let [clip_x0, clip_y0, clip_x1, clip_y1] = t.clip;
    let r_outer = radius_px + 0.6;
    let x0 = ((center[0] - r_outer).floor() as i32).max(clip_x0);
    let x1 = ((center[0] + r_outer).ceil() as i32).min(clip_x1 - 1);
    let y0 = ((center[1] - r_outer).floor() as i32).max(clip_y0);
    let y1 = ((center[1] + r_outer).ceil() as i32).min(clip_y1 - 1);
    let z_center = center[2].clamp(0.0, 1.0);

    for y in y0..=y1 {
        let dy = (y as f32 + 0.5) - center[1];
        let row_off = (y as usize) * t.img_w;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5) - center[0];
            let d = dx.hypot(dy);
            if d > r_outer {
                continue;
            }
            let idx = row_off + (x as usize);
            if z_center <= t.zbuf[idx] {
                let cov = (r_outer - d).clamp(0.0, 1.0);
                let nx = (dx / radius_px.max(1.0)).clamp(-1.0, 1.0);
                let ny = (dy / radius_px.max(1.0)).clamp(-1.0, 1.0);
                let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                let ndotl = (0.38 * nx - 0.52 * ny + 0.76 * nz).abs();
                let shade = (0.55 + 0.45 * ndotl).clamp(0.0, 1.0);
                let is_rim = d > radius_px - 0.6 && edge[3] > 0.0;
                let (r, g, b, a) = if is_rim {
                    (edge[0], edge[1], edge[2], edge[3] * cov)
                } else {
                    (
                        (fill[0] * shade).clamp(0.0, 1.0),
                        (fill[1] * shade).clamp(0.0, 1.0),
                        (fill[2] * shade).clamp(0.0, 1.0),
                        fill[3] * cov,
                    )
                };
                if fill[3] >= 0.99 && cov > 0.5 {
                    t.zbuf[idx] = z_center;
                }
                blend_premul_pixel(&mut t.pixels[idx * 4..idx * 4 + 4], r, g, b, a);
            }
        }
    }
}

#[inline]
fn shade_vert_color(col: Color, normal: Vec3, light_dir: Vec3, alpha: f32) -> [f32; 4] {
    let n_len = normal.length();
    let factor = if n_len > 1e-5 {
        let n = normal / n_len;
        0.45 + 0.55 * n.dot(light_dir).abs()
    } else {
        1.0
    };
    [
        (col.r * factor).clamp(0.0, 1.0),
        (col.g * factor).clamp(0.0, 1.0),
        (col.b * factor).clamp(0.0, 1.0),
        (col.a * alpha).clamp(0.0, 1.0),
    ]
}

struct TranslucentTri {
    depth: f32,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
}

struct CpuScene3dSink<'a> {
    target: ZBufTarget<'a>,
    frame: &'a Frame3D,
    theme: &'a Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    light_dir: Vec3,
    translucent_tris: Vec<TranslucentTri>,
}

impl CpuScene3dSink<'_> {
    #[inline]
    fn project_px(&self, p: Vec3) -> [f32; 3] {
        let pt = self.frame.project_pt(p);
        [
            (pt[0] * self.sx) as f32,
            (pt[1] * self.sy) as f32,
            pt[2] as f32,
        ]
    }
}

impl Scene3dSink for CpuScene3dSink<'_> {
    fn strict_colormap(&self) -> bool {
        true
    }

    fn surface_grid(&mut self, grid: SurfaceGrid3d) {
        let is_opaque = grid.alpha >= 0.999;
        let all_inside = grid.positions.iter().all(|p| p.is_none_or(is_in_unit_cube));
        if all_inside {
            let n = grid.sr * grid.sc;
            let mut proj_pts = Vec::with_capacity(n);
            let mut shaded_cols = Vec::with_capacity(n);
            for idx in 0..n {
                if let Some(p) = grid.positions[idx] {
                    proj_pts.push(self.project_px(p));
                    let col = grid.colors[idx];
                    if grid.pre_shaded {
                        shaded_cols.push([
                            col.r,
                            col.g,
                            col.b,
                            (col.a * grid.alpha).clamp(0.0, 1.0),
                        ]);
                    } else {
                        shaded_cols.push(shade_vert_color(
                            col,
                            grid.normals[idx],
                            self.light_dir,
                            grid.alpha,
                        ));
                    }
                } else {
                    proj_pts.push([f32::NAN; 3]);
                    shaded_cols.push([0.0; 4]);
                }
            }
            for r in 0..(grid.sr - 1) {
                for c in 0..(grid.sc - 1) {
                    let i00 = r * grid.sc + c;
                    let i01 = r * grid.sc + (c + 1);
                    let i11 = (r + 1) * grid.sc + (c + 1);
                    let i10 = (r + 1) * grid.sc + c;
                    if grid.positions[i00].is_none()
                        || grid.positions[i01].is_none()
                        || grid.positions[i11].is_none()
                        || grid.positions[i10].is_none()
                    {
                        continue;
                    }
                    for (a, b, d) in [(i00, i01, i11), (i00, i11, i10)] {
                        if is_opaque {
                            rasterize_tri_zbuf(
                                &mut self.target,
                                [proj_pts[a], proj_pts[b], proj_pts[d]],
                                [shaded_cols[a], shaded_cols[b], shaded_cols[d]],
                                true,
                            );
                        } else {
                            self.translucent_tris.push(TranslucentTri {
                                depth: (proj_pts[a][2] + proj_pts[b][2] + proj_pts[d][2]) / 3.0,
                                p0: proj_pts[a],
                                p1: proj_pts[b],
                                p2: proj_pts[d],
                                c0: shaded_cols[a],
                                c1: shaded_cols[b],
                                c2: shaded_cols[d],
                            });
                        }
                    }
                }
            }
            return;
        }

        let make_vert = |idx: usize| -> Option<ClipVert3d> {
            let pos = grid.positions[idx]?;
            let normal = if grid.pre_shaded {
                Vec3::ZERO
            } else {
                grid.normals[idx]
            };
            Some(ClipVert3d {
                pos,
                normal,
                color: grid.colors[idx],
            })
        };
        let shade_cv = |v: &ClipVert3d| -> [f32; 4] {
            if grid.pre_shaded {
                [
                    v.color.r,
                    v.color.g,
                    v.color.b,
                    (v.color.a * grid.alpha).clamp(0.0, 1.0),
                ]
            } else {
                shade_vert_color(v.color, v.normal, self.light_dir, grid.alpha)
            }
        };
        for r in 0..(grid.sr - 1) {
            for c in 0..(grid.sc - 1) {
                let (Some(v00), Some(v01), Some(v11), Some(v10)) = (
                    make_vert(r * grid.sc + c),
                    make_vert(r * grid.sc + (c + 1)),
                    make_vert((r + 1) * grid.sc + (c + 1)),
                    make_vert((r + 1) * grid.sc + c),
                ) else {
                    continue;
                };
                for tri in [[v00, v01, v11], [v00, v11, v10]] {
                    let poly = clip_polygon_to_unit_cube(&tri);
                    if poly.len() < 3 {
                        continue;
                    }
                    let p0 = self.project_px(poly[0].pos);
                    let c0 = shade_cv(&poly[0]);
                    for k in 1..(poly.len() - 1) {
                        let p1 = self.project_px(poly[k].pos);
                        let p2 = self.project_px(poly[k + 1].pos);
                        let c1 = shade_cv(&poly[k]);
                        let c2 = shade_cv(&poly[k + 1]);
                        if is_opaque {
                            rasterize_tri_zbuf(&mut self.target, [p0, p1, p2], [c0, c1, c2], true);
                        } else {
                            self.translucent_tris.push(TranslucentTri {
                                depth: (p0[2] + p1[2] + p2[2]) / 3.0,
                                p0,
                                p1,
                                p2,
                                c0,
                                c1,
                                c2,
                            });
                        }
                    }
                }
            }
        }
    }

    fn mesh_triangle(&mut self, verts: [Vec3; 3], normal: Vec3, colors: [Color; 3], alpha: f32) {
        let c0 = shade_vert_color(colors[0], normal, self.light_dir, alpha);
        let c1 = shade_vert_color(colors[1], normal, self.light_dir, alpha);
        let c2 = shade_vert_color(colors[2], normal, self.light_dir, alpha);
        let p0 = self.project_px(verts[0]);
        let p1 = self.project_px(verts[1]);
        let p2 = self.project_px(verts[2]);
        let is_opaque = c0[3] >= 0.999 && c1[3] >= 0.999 && c2[3] >= 0.999;
        if is_opaque {
            rasterize_tri_zbuf(&mut self.target, [p0, p1, p2], [c0, c1, c2], true);
        } else {
            self.translucent_tris.push(TranslucentTri {
                depth: (p0[2] + p1[2] + p2[2]) / 3.0,
                p0,
                p1,
                p2,
                c0,
                c1,
                c2,
            });
        }
    }

    fn scatter_points(&mut self, points: Vec<(Vec3, f64, Color)>, _raw_count: usize, alpha: f32) {
        let edge_col = [
            self.theme.axes_edgecolor.r,
            self.theme.axes_edgecolor.g,
            self.theme.axes_edgecolor.b,
            0.45 * alpha,
        ];
        let mut pts: Vec<([f32; 3], f32, [f32; 4])> = points
            .into_iter()
            .map(|(np, area, col)| {
                let p = self.project_px(np);
                let r_px = (0.5 * area.sqrt() as f32) * self.scale;
                (p, r_px, [col.r, col.g, col.b, col.a * alpha])
            })
            .collect();
        pts.sort_by(|a, b| b.0[2].total_cmp(&a.0[2]));
        for (p, r_px, col) in pts {
            rasterize_point_zbuf(&mut self.target, p, r_px, col, edge_col);
        }
    }

    fn line_cap_radius_pt(&self, linewidth: f64) -> f64 {
        0.5 * linewidth.max(0.0)
    }

    fn line_segment(&mut self, a: Vec3, b: Vec3, color: Color, linewidth: f64, alpha: f32) {
        let col = [color.r, color.g, color.b, (color.a * alpha).clamp(0.0, 1.0)];
        let lw_px = (linewidth as f32) * self.scale;
        let p0 = self.project_px(a);
        let p1 = self.project_px(b);
        rasterize_line_zbuf(&mut self.target, p0, p1, col, lw_px);
    }

    fn wireframe_segment(&mut self, a: Vec3, b: Vec3, alpha: f32) {
        let wire_col = [
            30.0 / 255.0,
            34.0 / 255.0,
            42.0 / 255.0,
            (165.0 / 255.0) * alpha,
        ];
        let wire_lw = (0.45 * self.scale).max(0.5);
        let p0 = self.project_px(a);
        let p1 = self.project_px(b);
        rasterize_line_zbuf(&mut self.target, p0, p1, wire_col, wire_lw);
    }
}

pub(super) fn is_3d_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    is_standard_3d_series_supported(spec, theme, series, |l| {
        super::scene3d_layers::is_layer_3d_supported(spec, l)
    })
}

pub(super) fn render_axes_3d_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let (theme, sx, sy, scale) = (ctx.theme, ctx.sx, ctx.sy, ctx.scale);
    let pb = al.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let pb_x_px = (pb.x * sx) as f32;
    let pb_y_px = (pb.y * sy) as f32;
    let pb_w_px = (pb.width * sx) as f32;
    let pb_h_px = (pb.height * sy) as f32;
    if (ax.config.axis_on || ax.config.facecolor.is_some())
        && bg.a > 0.0
        && let Some(rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px)
    {
        let paint = solid_paint(bg, 1.0, false);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let frame = Frame3D::from_axes_spec(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax,
        al.x_bounds,
        al.y_bounds,
        z_bounds,
    );
    let project_px = |p: Vec3| -> [f32; 3] {
        let pt = frame.project_pt(p);
        [(pt[0] * sx) as f32, (pt[1] * sy) as f32, pt[2] as f32]
    };
    let oct = CubeOctant::from_camera(cam);
    let draw_bg_line =
        |pixmap: &mut Pixmap, a: Vec3, b: Vec3, col: Color, alpha: f32, st: &Stroke| {
            let pa = project_px(a);
            let pb_p = project_px(b);
            stroke_segment(
                pixmap,
                (pa[0], pa[1]),
                (pb_p[0], pb_p[1]),
                col,
                alpha,
                st,
                None,
            );
        };

    if ax.config.axis_on {
        // 1. Back panes
        let pane_fill = bg.lerp(theme.axes_edgecolor, 0.035);
        for face in oct.back_pane_quads() {
            let mut path_b = PathBuilder::new();
            let p0 = project_px(face[0]);
            let p1 = project_px(face[1]);
            let p2 = project_px(face[2]);
            let p3 = project_px(face[3]);
            path_b.move_to(p0[0], p0[1]);
            path_b.line_to(p1[0], p1[1]);
            path_b.line_to(p2[0], p2[1]);
            path_b.line_to(p3[0], p3[1]);
            path_b.close();
            if let Some(path) = path_b.finish() {
                let paint = solid_paint(pane_fill, 1.0, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        }

        // 2. Back grid lines & 9 back cube edges
        let grid_alpha = theme.grid_alpha.max(0.08);
        let grid_stroke = Stroke {
            width: ((theme.grid_linewidth * 0.85).max(0.45) as f32) * scale,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
        let x_vals: Vec<f64> = al.x_ticks.major.iter().map(|t| t.value).collect();
        let y_vals: Vec<f64> = al.y_ticks.major.iter().map(|t| t.value).collect();
        let z_vals: Option<Vec<f64>> = al
            .z_ticks
            .as_ref()
            .map(|zt| zt.major.iter().map(|t| t.value).collect());
        for (a, b) in back_grid_segments(&frame, &oct, &x_vals, &y_vals, z_vals.as_deref()) {
            draw_bg_line(pixmap, a, b, theme.grid_color, grid_alpha, &grid_stroke);
        }

        let edge_stroke = Stroke {
            width: (theme.axes_linewidth as f32) * scale,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
        for (a, b) in oct.back_cube_edges() {
            draw_bg_line(pixmap, a, b, theme.axes_edgecolor, 1.0, &edge_stroke);
        }
    }

    // 3. Software Depth32Float Z-buffer rasterization inside plot_box pixel rect
    if super::scene3d_layers::has_layer_series(ax) {
        super::scene3d_layers::render_axes_3d_layers(pixmap, spec, ax, al, cam, ctx)?;
    } else {
        let img_w = pixmap.width() as usize;
        let img_h = pixmap.height() as usize;
        let clip_x0 = (pb_x_px.floor() as i32).clamp(0, img_w as i32);
        let clip_y0 = (pb_y_px.floor() as i32).clamp(0, img_h as i32);
        let clip_x1 = ((pb_x_px + pb_w_px).ceil() as i32).clamp(clip_x0, img_w as i32);
        let clip_y1 = ((pb_y_px + pb_h_px).ceil() as i32).clamp(clip_y0, img_h as i32);

        let mut zbuf = vec![1.0_f32; img_w * img_h];
        let mut sink = CpuScene3dSink {
            target: ZBufTarget {
                pixels: pixmap.data_mut(),
                img_w,
                zbuf: &mut zbuf,
                clip: [clip_x0, clip_y0, clip_x1, clip_y1],
            },
            frame: &frame,
            theme,
            sx,
            sy,
            scale,
            light_dir: Vec3::new(0.38, -0.52, 0.76).normalize(),
            translucent_tris: Vec::new(),
        };

        for series in &ax.series {
            try_lower_3d_solid_series(
                spec,
                series,
                &frame,
                &ax.config.color_norm,
                theme,
                &mut sink,
            )
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        }
        for series in &ax.series {
            try_lower_3d_line_series(series, &frame, &mut sink);
        }

        if !sink.translucent_tris.is_empty() {
            sink.translucent_tris
                .sort_by(|a, b| b.depth.total_cmp(&a.depth));
            let tris = std::mem::take(&mut sink.translucent_tris);
            for tri in tris {
                rasterize_tri_zbuf(
                    &mut sink.target,
                    [tri.p0, tri.p1, tri.p2],
                    [tri.c0, tri.c1, tri.c2],
                    false,
                );
            }
        }
    }

    if ax.config.axis_on {
        // 4. Subtle front cube edges
        let front_stroke = Stroke {
            width: ((theme.axes_linewidth * 0.7) as f32) * scale,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
        for (a, b) in oct.front_cube_edges() {
            draw_bg_line(pixmap, a, b, theme.axes_edgecolor, 0.35, &front_stroke);
        }

        // 5. Projected 3D tick marks & labels + X/Y/Z axis labels
        let tick_stroke = Stroke {
            width: (theme.tick_major_width as f32) * scale,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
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
            stroke_segment(
                pixmap,
                ((mark.a[0] * sx) as f32, (mark.a[1] * sy) as f32),
                ((mark.b[0] * sx) as f32, (mark.b[1] * sy) as f32),
                theme.tick_color,
                1.0,
                &tick_stroke,
                None,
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

    for ann in &ax.annotations {
        if ann.in_axes_fraction && !ann.text.is_empty() {
            super::patches::render_single_annotation_direct(
                pixmap,
                labels,
                ann,
                (pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height),
                ctx,
            )?;
        }
    }

    if let Some(title) = &al.title {
        push_positioned_label(labels, title);
    }
    for t in &al.extra_titles {
        push_positioned_label(labels, t);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned_label(labels, abc);
    }

    Ok(())
}
