//! Direct CPU software Z-buffer (`f32` depth buffer) 3D axes renderer for `cpu_direct`.
//!
//! Matches WGPU's hardware `Depth32Float` depth buffer so intersecting 3D surfaces,
//! meshes, lines, wireframes, and occluded 3D scatter points render with exact per-pixel
//! occlusion and zero z-fighting on pure-Rust CPU (`backend="cpu"`).

use glam::Vec3;
use plotato_core::{AxesSpec, Camera3D, FigureSpec, SeriesSpec, scale_normalize};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, TextAlign, Theme};
use resvg::tiny_skia::{
    FillRule, LineCap, PathBuilder, Pixmap, Rect as SkiaRect, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::primitives::{push_positioned_label, resolve_vmin_vmax, solid_paint, stroke_segment};

struct Mapper3DDirect<'a> {
    cam: &'a Camera3D,
    pb_x: f64,
    pb_y: f64,
    pb_w: f64,
    pb_h: f64,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    z_bounds: (f64, f64),
    ax: &'a AxesSpec,
    sx: f64,
    sy: f64,
}

impl<'a> Mapper3DDirect<'a> {
    #[inline]
    fn norm_x(&self, x: f64) -> Option<f32> {
        let mut t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, &self.ax.config.xscale);
        if !t.is_finite() {
            return None;
        }
        if self.ax.config.invert_x {
            t = 1.0 - t;
        }
        Some((t - 0.5) as f32)
    }

    #[inline]
    fn norm_y(&self, y: f64) -> Option<f32> {
        let mut t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, &self.ax.config.yscale);
        if !t.is_finite() {
            return None;
        }
        if self.ax.config.invert_y {
            t = 1.0 - t;
        }
        Some((t - 0.5) as f32)
    }

    #[inline]
    fn norm_z(&self, z: f64) -> Option<f32> {
        let t = scale_normalize(z, self.z_bounds.0, self.z_bounds.1, &self.ax.config.zscale);
        if !t.is_finite() {
            return None;
        }
        Some((t - 0.5) as f32)
    }

    #[inline]
    fn to_norm(&self, x: f64, y: f64, z: f64) -> Option<Vec3> {
        Some(Vec3::new(self.norm_x(x)?, self.norm_y(y)?, self.norm_z(z)?))
    }

    #[inline]
    fn project_pt(&self, p: Vec3) -> [f64; 3] {
        self.cam
            .project_normalized(p, self.pb_x, self.pb_y, self.pb_w, self.pb_h)
    }

    #[inline]
    fn project_px(&self, p: Vec3) -> [f32; 3] {
        let pt = self.project_pt(p);
        [
            (pt[0] * self.sx) as f32,
            (pt[1] * self.sy) as f32,
            pt[2] as f32,
        ]
    }
}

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

/// Rasterize a single 3D triangle against an `f32` Z-buffer (`zbuf`, cleared to `1.0`).
#[allow(clippy::too_many_arguments)]
fn rasterize_tri_zbuf(
    pixels: &mut [u8],
    img_w: usize,
    zbuf: &mut [f32],
    clip_x0: i32,
    clip_y0: i32,
    clip_x1: i32,
    clip_y1: i32,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    depth_write: bool,
) {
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

    // Slight depth bias (+2e-5) for triangles so wireframes/lines sit cleanly on top
    let z_bias = 2e-5_f32;

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row_off = (y as usize) * img_w;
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
            if z <= zbuf[idx] {
                if depth_write {
                    zbuf[idx] = z;
                }
                let r = w0 * c0[0] + w1 * c1[0] + w2 * c2[0];
                let g = w0 * c0[1] + w1 * c1[1] + w2 * c2[1];
                let b = w0 * c0[2] + w1 * c1[2] + w2 * c2[2];
                let a = w0 * c0[3] + w1 * c1[3] + w2 * c2[3];
                blend_premul_pixel(&mut pixels[idx * 4..idx * 4 + 4], r, g, b, a);
            }
        }
    }
}

/// Rasterize a depth-tested 3D line segment with subtle negative depth bias (zero z-fighting).
#[allow(clippy::too_many_arguments)]
fn rasterize_line_zbuf(
    pixels: &mut [u8],
    img_w: usize,
    zbuf: &mut [f32],
    clip_x0: i32,
    clip_y0: i32,
    clip_x1: i32,
    clip_y1: i32,
    p0: [f32; 3],
    p1: [f32; 3],
    col: [f32; 4],
    width_px: f32,
) {
    if col[3] <= 0.0 || !p0[0].is_finite() || !p1[0].is_finite() {
        return;
    }
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    let steps = (len.ceil() as i32).max(1);
    let rad = (0.5 * width_px).max(0.5);
    let r_ceil = rad.ceil() as i32;
    let line_bias = -1.5e-4_f32;

    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = p0[0] + t * dx;
        let cy = p0[1] + t * dy;
        let cz = (p0[2] + t * (p1[2] - p0[2]) + line_bias).clamp(0.0, 1.0);
        let ix = cx.floor() as i32;
        let iy = cy.floor() as i32;
        for oy in -r_ceil..=r_ceil {
            let y = iy + oy;
            if y < clip_y0 || y >= clip_y1 {
                continue;
            }
            let row_off = (y as usize) * img_w;
            for ox in -r_ceil..=r_ceil {
                let x = ix + ox;
                if x < clip_x0 || x >= clip_x1 {
                    continue;
                }
                let d = ((x as f32 + 0.5) - cx).hypot((y as f32 + 0.5) - cy);
                if d <= rad + 0.5 {
                    let cov = (rad + 0.5 - d).clamp(0.0, 1.0);
                    let idx = row_off + (x as usize);
                    if cz <= zbuf[idx] {
                        if cov > 0.5 && col[3] >= 0.99 {
                            zbuf[idx] = cz;
                        }
                        blend_premul_pixel(
                            &mut pixels[idx * 4..idx * 4 + 4],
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
#[allow(clippy::too_many_arguments)]
fn rasterize_point_zbuf(
    pixels: &mut [u8],
    img_w: usize,
    zbuf: &mut [f32],
    clip_x0: i32,
    clip_y0: i32,
    clip_x1: i32,
    clip_y1: i32,
    center: [f32; 3],
    radius_px: f32,
    fill: [f32; 4],
    edge: [f32; 4],
) {
    if fill[3] <= 0.0 || !center[0].is_finite() || radius_px <= 0.0 {
        return;
    }
    let r_outer = radius_px + 0.6;
    let x0 = ((center[0] - r_outer).floor() as i32).max(clip_x0);
    let x1 = ((center[0] + r_outer).ceil() as i32).min(clip_x1 - 1);
    let y0 = ((center[1] - r_outer).floor() as i32).max(clip_y0);
    let y1 = ((center[1] + r_outer).ceil() as i32).min(clip_y1 - 1);
    let z_center = center[2].clamp(0.0, 1.0);

    for y in y0..=y1 {
        let dy = (y as f32 + 0.5) - center[1];
        let row_off = (y as usize) * img_w;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5) - center[0];
            let d = dx.hypot(dy);
            if d > r_outer {
                continue;
            }
            let idx = row_off + (x as usize);
            if z_center <= zbuf[idx] {
                let cov = (r_outer - d).clamp(0.0, 1.0);
                // Simple 3D sphere shading from upper-left highlight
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
                    zbuf[idx] = z_center;
                }
                blend_premul_pixel(&mut pixels[idx * 4..idx * 4 + 4], r, g, b, a);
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

pub(super) fn is_3d_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    match series {
        SeriesSpec::Surface3D { colormap, .. } => spec.resolve_colormap(colormap).is_ok(),
        SeriesSpec::Mesh3D { .. } | SeriesSpec::Line3D { .. } => true,
        SeriesSpec::Scatter3D {
            c_values, colormap, ..
        } => {
            if c_values.is_some() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                spec.resolve_colormap(name).is_ok()
            } else {
                true
            }
        }
        SeriesSpec::Layer(l) => super::scene3d_layers::is_layer_3d_supported(spec, l),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_3d_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let pb_x_px = (pb.x * sx) as f32;
    let pb_y_px = (pb.y * sy) as f32;
    let pb_w_px = (pb.width * sx) as f32;
    let pb_h_px = (pb.height * sy) as f32;
    if bg.a > 0.0
        && let Some(rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px)
    {
        let paint = solid_paint(bg, 1.0, false);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let mapper = Mapper3DDirect {
        cam,
        pb_x: pb.x,
        pb_y: pb.y,
        pb_w: pb.width,
        pb_h: pb.height,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        z_bounds,
        ax,
        sx,
        sy,
    };

    let eye = cam.eye_position();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    let fx: f32 = -bx;
    let fy: f32 = -by;
    let fz: f32 = -bz;

    // 1. Back panes
    let pane_fill = bg.lerp(theme.axes_edgecolor, 0.035);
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
        let mut path_b = PathBuilder::new();
        let p0 = mapper.project_px(face[0]);
        let p1 = mapper.project_px(face[1]);
        let p2 = mapper.project_px(face[2]);
        let p3 = mapper.project_px(face[3]);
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
    let draw_bg_line =
        |pixmap: &mut Pixmap, a: Vec3, b: Vec3, col: Color, alpha: f32, st: &Stroke| {
            let pa = mapper.project_px(a);
            let pb_p = mapper.project_px(b);
            stroke_segment(pixmap, pa[0], pa[1], pb_p[0], pb_p[1], col, alpha, st, None);
        };
    for t in &al.x_ticks.major {
        if let Some(nx) = mapper.norm_x(t.value)
            && (-0.501..=0.501).contains(&nx)
        {
            draw_bg_line(
                pixmap,
                Vec3::new(nx, by, bz),
                Vec3::new(nx, fy, bz),
                theme.grid_color,
                grid_alpha,
                &grid_stroke,
            );
            draw_bg_line(
                pixmap,
                Vec3::new(nx, by, bz),
                Vec3::new(nx, by, fz),
                theme.grid_color,
                grid_alpha,
                &grid_stroke,
            );
        }
    }
    for t in &al.y_ticks.major {
        if let Some(ny) = mapper.norm_y(t.value)
            && (-0.501..=0.501).contains(&ny)
        {
            draw_bg_line(
                pixmap,
                Vec3::new(bx, ny, bz),
                Vec3::new(fx, ny, bz),
                theme.grid_color,
                grid_alpha,
                &grid_stroke,
            );
            draw_bg_line(
                pixmap,
                Vec3::new(bx, ny, bz),
                Vec3::new(bx, ny, fz),
                theme.grid_color,
                grid_alpha,
                &grid_stroke,
            );
        }
    }
    if let Some(zt) = &al.z_ticks {
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                draw_bg_line(
                    pixmap,
                    Vec3::new(bx, by, nz),
                    Vec3::new(fx, by, nz),
                    theme.grid_color,
                    grid_alpha,
                    &grid_stroke,
                );
                draw_bg_line(
                    pixmap,
                    Vec3::new(bx, by, nz),
                    Vec3::new(bx, fy, nz),
                    theme.grid_color,
                    grid_alpha,
                    &grid_stroke,
                );
            }
        }
    }

    let edge_stroke = Stroke {
        width: (theme.axes_linewidth as f32) * scale,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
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
        draw_bg_line(pixmap, a, b, theme.axes_edgecolor, 1.0, &edge_stroke);
    }

    // 3. Software Depth32Float Z-buffer rasterization inside plot_box pixel rect
    if super::scene3d_layers::has_layer_series(ax) {
        super::scene3d_layers::render_axes_3d_layers(pixmap, spec, ax, al, cam, theme, sx, sy)?;
    } else {
        let img_w = pixmap.width() as usize;
        let img_h = pixmap.height() as usize;
        let clip_x0 = (pb_x_px.floor() as i32).clamp(0, img_w as i32);
        let clip_y0 = (pb_y_px.floor() as i32).clamp(0, img_h as i32);
        let clip_x1 = ((pb_x_px + pb_w_px).ceil() as i32).clamp(clip_x0, img_w as i32);
        let clip_y1 = ((pb_y_px + pb_h_px).ceil() as i32).clamp(clip_y0, img_h as i32);

        let mut zbuf = vec![1.0_f32; img_w * img_h];
        let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize();

        struct TranslucentTri {
            depth: f32,
            p0: [f32; 3],
            p1: [f32; 3],
            p2: [f32; 3],
            c0: [f32; 4],
            c1: [f32; 4],
            c2: [f32; 4],
        }
        let mut translucent_tris: Vec<TranslucentTri> = Vec::new();
        let pixels = pixmap.data_mut();

        // 3a. Opaque solids (`Surface3D`, `Mesh3D`, `Scatter3D`)
        for series in &ax.series {
            match series {
                SeriesSpec::Surface3D {
                    x,
                    y,
                    z,
                    nrows,
                    ncols,
                    colormap,
                    vmin,
                    vmax,
                    alpha,
                    vertex_colors,
                    ..
                } => {
                    if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                        continue;
                    }
                    let is_1d = x.len() == *ncols && y.len() == *nrows;
                    let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
                    if !is_1d && !is_2d {
                        continue;
                    }
                    let valid_vc = vertex_colors
                        .as_deref()
                        .filter(|vc| vc.len() == *nrows * *ncols);
                    let cmap = if valid_vc.is_some() {
                        None
                    } else {
                        Some(
                            spec.resolve_colormap(colormap)
                                .map_err(|e| WgpuError::CpuRaster(e.to_string()))?,
                        )
                    };
                    let (lo, hi) = resolve_vmin_vmax(z, *vmin, *vmax);
                    let is_opaque = *alpha >= 0.999;

                    let mut norm_pts: Vec<Option<Vec3>> = Vec::with_capacity(*nrows * *ncols);
                    let mut proj_pts: Vec<[f32; 3]> = Vec::with_capacity(*nrows * *ncols);
                    let mut base_cols: Vec<Color> = Vec::with_capacity(*nrows * *ncols);
                    for r in 0..*nrows {
                        for c in 0..*ncols {
                            let idx = r * *ncols + c;
                            let (xv, yv) = if is_1d {
                                (x[c], y[r])
                            } else {
                                (x[idx], y[idx])
                            };
                            let zv = z[idx];
                            let np = mapper.to_norm(xv, yv, zv);
                            if let Some(p) = np {
                                proj_pts.push(mapper.project_px(p));
                            } else {
                                proj_pts.push([f32::NAN; 3]);
                            }
                            norm_pts.push(np);
                            if zv.is_finite() {
                                if let Some(vc) = valid_vc {
                                    base_cols.push(vc[idx]);
                                } else {
                                    base_cols.push(
                                        cmap.as_ref()
                                            .unwrap()
                                            .sample(ax.config.color_norm.normalize(zv, lo, hi)),
                                    );
                                }
                            } else {
                                base_cols.push(Color::TRANSPARENT);
                            }
                        }
                    }
                    let mut shaded_cols: Vec<[f32; 4]> = vec![[0.0; 4]; *nrows * *ncols];
                    for r in 0..*nrows {
                        for c in 0..*ncols {
                            let idx = r * *ncols + c;
                            let Some(p) = norm_pts[idx] else {
                                continue;
                            };
                            if valid_vc.is_some() {
                                let col = base_cols[idx];
                                shaded_cols[idx] =
                                    [col.r, col.g, col.b, (col.a * *alpha).clamp(0.0, 1.0)];
                                continue;
                            }
                            let pl = if c > 0 {
                                norm_pts[r * *ncols + (c - 1)]
                            } else {
                                None
                            }
                            .unwrap_or(p);
                            let pr = if c + 1 < *ncols {
                                norm_pts[r * *ncols + (c + 1)]
                            } else {
                                None
                            }
                            .unwrap_or(p);
                            let pd = if r > 0 {
                                norm_pts[(r - 1) * *ncols + c]
                            } else {
                                None
                            }
                            .unwrap_or(p);
                            let pu = if r + 1 < *nrows {
                                norm_pts[(r + 1) * *ncols + c]
                            } else {
                                None
                            }
                            .unwrap_or(p);
                            let normal = (pr - pl).cross(pu - pd).normalize_or_zero();
                            shaded_cols[idx] =
                                shade_vert_color(base_cols[idx], normal, light_dir, *alpha);
                        }
                    }

                    for r in 0..(*nrows - 1) {
                        for c in 0..(*ncols - 1) {
                            let i00 = r * *ncols + c;
                            let i01 = r * *ncols + (c + 1);
                            let i11 = (r + 1) * *ncols + (c + 1);
                            let i10 = (r + 1) * *ncols + c;
                            if norm_pts[i00].is_none()
                                || norm_pts[i01].is_none()
                                || norm_pts[i11].is_none()
                                || norm_pts[i10].is_none()
                            {
                                continue;
                            }
                            for (a, b, d) in [(i00, i01, i11), (i00, i11, i10)] {
                                if is_opaque {
                                    rasterize_tri_zbuf(
                                        pixels,
                                        img_w,
                                        &mut zbuf,
                                        clip_x0,
                                        clip_y0,
                                        clip_x1,
                                        clip_y1,
                                        proj_pts[a],
                                        proj_pts[b],
                                        proj_pts[d],
                                        shaded_cols[a],
                                        shaded_cols[b],
                                        shaded_cols[d],
                                        true,
                                    );
                                } else {
                                    translucent_tris.push(TranslucentTri {
                                        depth: (proj_pts[a][2] + proj_pts[b][2] + proj_pts[d][2])
                                            / 3.0,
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
                }
                SeriesSpec::Mesh3D {
                    vertices,
                    indices,
                    vertex_colors,
                    face_color,
                    alpha,
                    ..
                } => {
                    for &[i0, i1, i2] in indices {
                        let (Some(&v0), Some(&v1), Some(&v2)) = (
                            vertices.get(i0 as usize),
                            vertices.get(i1 as usize),
                            vertices.get(i2 as usize),
                        ) else {
                            continue;
                        };
                        let (Some(n0), Some(n1), Some(n2)) = (
                            mapper.to_norm(v0[0], v0[1], v0[2]),
                            mapper.to_norm(v1[0], v1[1], v1[2]),
                            mapper.to_norm(v2[0], v2[1], v2[2]),
                        ) else {
                            continue;
                        };
                        let normal = (n1 - n0).cross(n2 - n0).normalize_or_zero();
                        let (bc0, bc1, bc2) = if let Some(vc) = vertex_colors.as_deref()
                            && let (Some(&ca), Some(&cb), Some(&cc)) = (
                                vc.get(i0 as usize),
                                vc.get(i1 as usize),
                                vc.get(i2 as usize),
                            ) {
                            (ca, cb, cc)
                        } else {
                            (*face_color, *face_color, *face_color)
                        };
                        let c0 = shade_vert_color(bc0, normal, light_dir, *alpha);
                        let c1 = shade_vert_color(bc1, normal, light_dir, *alpha);
                        let c2 = shade_vert_color(bc2, normal, light_dir, *alpha);
                        let p0 = mapper.project_px(n0);
                        let p1 = mapper.project_px(n1);
                        let p2 = mapper.project_px(n2);
                        let is_opaque = c0[3] >= 0.999 && c1[3] >= 0.999 && c2[3] >= 0.999;
                        if is_opaque {
                            rasterize_tri_zbuf(
                                pixels, img_w, &mut zbuf, clip_x0, clip_y0, clip_x1, clip_y1, p0,
                                p1, p2, c0, c1, c2, true,
                            );
                        } else {
                            translucent_tris.push(TranslucentTri {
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
                SeriesSpec::Scatter3D {
                    x,
                    y,
                    z,
                    sizes,
                    color,
                    c_values,
                    colormap,
                    vmin,
                    vmax,
                    alpha,
                    ..
                } => {
                    let n = x.len().min(y.len()).min(z.len());
                    let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                        let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                        let cm = spec
                            .resolve_colormap(name)
                            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
                        let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                        Some((cv, cm, lo, hi))
                    } else {
                        None
                    };
                    let default_area = theme.marker_size * theme.marker_size;
                    let edge_col = [
                        theme.axes_edgecolor.r,
                        theme.axes_edgecolor.g,
                        theme.axes_edgecolor.b,
                        0.45 * alpha,
                    ];
                    let mut pts: Vec<([f32; 3], f32, [f32; 4])> = Vec::with_capacity(n);
                    for i in 0..n {
                        let Some(np) = mapper.to_norm(x[i], y[i], z[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cm, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cm.sample(ax.config.color_norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        let p = mapper.project_px(np);
                        let r_px = (0.5 * area.sqrt() as f32) * scale;
                        pts.push((p, r_px, [pt_col.r, pt_col.g, pt_col.b, pt_col.a * alpha]));
                    }
                    // Draw farthest scatter points first so overlapping translucent points blend cleanly
                    pts.sort_by(|a, b| b.0[2].total_cmp(&a.0[2]));
                    for (p, r_px, col) in pts {
                        rasterize_point_zbuf(
                            pixels, img_w, &mut zbuf, clip_x0, clip_y0, clip_x1, clip_y1, p, r_px,
                            col, edge_col,
                        );
                    }
                }
                _ => {}
            }
        }

        // 3b. Depth-tested 3D lines & surface wireframes
        for series in &ax.series {
            match series {
                SeriesSpec::Line3D {
                    x,
                    y,
                    z,
                    color,
                    linewidth,
                    alpha,
                    ..
                } => {
                    let col = [color.r, color.g, color.b, (color.a * alpha).clamp(0.0, 1.0)];
                    let lw_px = (*linewidth as f32) * scale;
                    let n = x.len().min(y.len()).min(z.len());
                    let mut prev: Option<[f32; 3]> = None;
                    for i in 0..n {
                        if let Some(np) = mapper.to_norm(x[i], y[i], z[i]) {
                            let cur = mapper.project_px(np);
                            if let Some(p0) = prev {
                                rasterize_line_zbuf(
                                    pixels, img_w, &mut zbuf, clip_x0, clip_y0, clip_x1, clip_y1,
                                    p0, cur, col, lw_px,
                                );
                            }
                            prev = Some(cur);
                        } else {
                            prev = None;
                        }
                    }
                }
                SeriesSpec::Surface3D {
                    x,
                    y,
                    z,
                    nrows,
                    ncols,
                    wireframe: true,
                    alpha,
                    ..
                } => {
                    if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                        continue;
                    }
                    let is_1d = x.len() == *ncols && y.len() == *nrows;
                    let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
                    if !is_1d && !is_2d {
                        continue;
                    }
                    let wire_col = [
                        30.0 / 255.0,
                        34.0 / 255.0,
                        42.0 / 255.0,
                        (165.0 / 255.0) * alpha,
                    ];
                    let wire_lw = (0.45 * scale).max(0.5);
                    let get_p = |r: usize, c: usize| -> Option<[f32; 3]> {
                        let idx = r * *ncols + c;
                        let (xv, yv) = if is_1d {
                            (x[c], y[r])
                        } else {
                            (x[idx], y[idx])
                        };
                        Some(mapper.project_px(mapper.to_norm(xv, yv, z[idx])?))
                    };
                    for r in 0..*nrows {
                        for c in 0..*ncols {
                            let Some(p) = get_p(r, c) else {
                                continue;
                            };
                            if c + 1 < *ncols
                                && let Some(pr) = get_p(r, c + 1)
                            {
                                rasterize_line_zbuf(
                                    pixels, img_w, &mut zbuf, clip_x0, clip_y0, clip_x1, clip_y1,
                                    p, pr, wire_col, wire_lw,
                                );
                            }
                            if r + 1 < *nrows
                                && let Some(pd) = get_p(r + 1, c)
                            {
                                rasterize_line_zbuf(
                                    pixels, img_w, &mut zbuf, clip_x0, clip_y0, clip_x1, clip_y1,
                                    p, pd, wire_col, wire_lw,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 3c. Depth-tested back-to-front translucent solids
        if !translucent_tris.is_empty() {
            translucent_tris.sort_by(|a, b| b.depth.total_cmp(&a.depth));
            for tri in translucent_tris {
                rasterize_tri_zbuf(
                    pixels, img_w, &mut zbuf, clip_x0, clip_y0, clip_x1, clip_y1, tri.p0, tri.p1,
                    tri.p2, tri.c0, tri.c1, tri.c2, false,
                );
            }
        }
    }

    // 4. Subtle front cube edges
    let front_stroke = Stroke {
        width: ((theme.axes_linewidth * 0.7) as f32) * scale,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let front_edges = [
        (Vec3::new(fx, fy, fz), Vec3::new(bx, fy, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, fy, bz)),
    ];
    for (a, b) in front_edges {
        draw_bg_line(pixmap, a, b, theme.axes_edgecolor, 0.35, &front_stroke);
    }

    // 5. Projected 3D tick marks & labels
    let tick_len = theme.tick_major_size;
    let tick_stroke = Stroke {
        width: (theme.tick_major_width as f32) * scale,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };

    if al.show_x_ticklabels {
        let p_in = mapper.project_pt(Vec3::new(0.0, by, bz));
        let p_out = mapper.project_pt(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.x_ticks.major {
            if let Some(nx) = mapper.norm_x(t.value)
                && (-0.501..=0.501).contains(&nx)
            {
                let p = mapper.project_pt(Vec3::new(nx, fy, bz));
                stroke_segment(
                    pixmap,
                    (p[0] * sx) as f32,
                    (p[1] * sy) as f32,
                    ((p[0] + ox * tick_len) * sx) as f32,
                    ((p[1] + oy * tick_len) * sy) as f32,
                    theme.tick_color,
                    1.0,
                    &tick_stroke,
                    None,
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
        let p_in = mapper.project_pt(Vec3::new(bx, 0.0, bz));
        let p_out = mapper.project_pt(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.y_ticks.major {
            if let Some(ny) = mapper.norm_y(t.value)
                && (-0.501..=0.501).contains(&ny)
            {
                let p = mapper.project_pt(Vec3::new(fx, ny, bz));
                stroke_segment(
                    pixmap,
                    (p[0] * sx) as f32,
                    (p[1] * sy) as f32,
                    ((p[0] + ox * tick_len) * sx) as f32,
                    ((p[1] + oy * tick_len) * sy) as f32,
                    theme.tick_color,
                    1.0,
                    &tick_stroke,
                    None,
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
        let cand_a = mapper.project_pt(Vec3::new(fx, by, 0.0));
        let cand_b = mapper.project_pt(Vec3::new(bx, fy, 0.0));
        let center = mapper.project_pt(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = mapper.project_pt(Vec3::new(zx, zy, 0.0));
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
                let p = mapper.project_pt(Vec3::new(zx, zy, nz));
                stroke_segment(
                    pixmap,
                    (p[0] * sx) as f32,
                    (p[1] * sy) as f32,
                    ((p[0] + ox * tick_len) * sx) as f32,
                    (p[1] * sy) as f32,
                    theme.tick_color,
                    1.0,
                    &tick_stroke,
                    None,
                );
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
            let p_mid = mapper.project_pt(Vec3::new(zx, zy, 0.0));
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
