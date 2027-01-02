//! 3D axes content tessellation: surfaces, wireframes, meshes, 3D scatter, and `Scene3D` layers.

use std::sync::Arc;

use glam::Vec3;
use plotato_core::scene3d::clip::{ClipVert3d, clip_polygon_to_unit_cube, is_in_unit_cube};
use plotato_core::scene3d::series_lower::{
    Scene3dSink, SurfaceGrid3d, try_lower_3d_line_series, try_lower_3d_solid_series,
};
use plotato_core::scene3d::{Frame3D, SceneContent, lower_layer};
use plotato_core::{AxesSpec, Camera3D, CoreError, DisplayRect, FigureSpec, LayerSpec};
use plotato_layout::AxesLayout;
use plotato_style::Color;

use crate::WgpuError;
use crate::scene::{Batch2DKind, DrawBatch3D, SceneItem};
use crate::scene3d_gpu::Scene3DBatchContent;
use crate::scene3d_gpu::retained::MAX_LIVE_SORT_TRIS;

use super::axes_3d_frame::{
    sort_translucent_triangles_3d, tessellate_axes_3d_back_chrome, tessellate_axes_3d_front_chrome,
    tessellate_axes_3d_ticks_and_labels,
};
use super::{MeshBuilder3D, SceneBuilder, color_to_arr};

struct WgpuScene3dSink<'a> {
    opaque_b3: &'a mut MeshBuilder3D,
    translucent_b3: Option<&'a mut MeshBuilder3D>,
    use_translucent: bool,
    spec: &'a FigureSpec,
    frame: &'a Frame3D,
    fast_lod: bool,
    eye_dir: Vec3,
    layer_content: Option<&'a mut SceneContent>,
    layer_backend: &'static str,
}

impl WgpuScene3dSink<'_> {
    #[inline]
    fn target(&mut self) -> &mut MeshBuilder3D {
        if self.use_translucent
            && let Some(ref mut tb) = self.translucent_b3
        {
            tb
        } else {
            self.opaque_b3
        }
    }
}

impl Scene3dSink for WgpuScene3dSink<'_> {
    fn max_surface_dim(&self) -> Option<usize> {
        Some(if self.fast_lod { 120 } else { 256 })
    }

    fn max_wireframe_dim(&self) -> Option<usize> {
        Some(128)
    }

    fn wireframe_eye_nudge(&self) -> Vec3 {
        self.eye_dir * 0.0012
    }

    fn begin_solid(&mut self, translucent: bool) {
        self.use_translucent = translucent;
    }

    fn on_layer(&mut self, layer: &LayerSpec) -> Result<(), CoreError> {
        if let Some(ref mut content) = self.layer_content {
            let lowered = lower_layer(self.spec, layer, self.frame)?;
            content.extend(lowered);
            Ok(())
        } else {
            Err(plotato_core::scene3d::unsupported_layer_error(
                layer,
                self.layer_backend,
            ))
        }
    }

    fn surface_grid(&mut self, grid: SurfaceGrid3d) {
        tessellate_surface_3d(self.target(), &grid);
    }

    fn mesh_triangle(&mut self, verts: [Vec3; 3], normal: Vec3, colors: [Color; 3], alpha: f32) {
        tessellate_mesh_3d(self.target(), verts, normal, colors, alpha);
    }

    fn scatter_points(&mut self, points: Vec<(Vec3, f64, Color)>, raw_count: usize, alpha: f32) {
        let pb_scale = self
            .frame
            .plot_rect_pt
            .width
            .min(self.frame.plot_rect_pt.height)
            .max(40.0);
        tessellate_scatter_3d(self.target(), &points, raw_count, pb_scale, alpha);
    }

    fn line_segment(&mut self, a: Vec3, b: Vec3, color: Color, _linewidth: f64, alpha: f32) {
        self.opaque_b3.push_line(a, b, color_to_arr(color, alpha));
    }

    fn wireframe_segment(&mut self, a: Vec3, b: Vec3, alpha: f32) {
        let wire_col = color_to_arr(Color::from_rgba8(30, 34, 42, 165), alpha);
        self.opaque_b3.push_line(a, b, wire_col);
    }
}

pub(super) fn tessellate_axes_3d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let fast_lod = !sb.options.msaa;
    if ax.config.axis_on || ax.config.facecolor.is_some() {
        let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
        sb.begin_2d(Some(pb));
        sb.b2
            .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
        sb.flush_2d();
    }

    let spec = sb.spec;
    let b3 = &mut sb.b3;

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let frame3d = Frame3D::from_axes_spec(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax,
        al.x_bounds,
        al.y_bounds,
        z_bounds,
    );

    let eye_dir = cam.eye_position().normalize_or_zero();

    // 1 & 2. Dynamic back panes, back grid lines, and 9 back cube edges.
    let (back_solid_range, back_line_range) =
        tessellate_axes_3d_back_chrome(b3, ax, al, cam, theme);

    // 3. Hardware Z-buffered 3D solids (`Surface3D`, `Mesh3D`, `Scatter3D`) and `Layer` lowering.
    let mut translucent_b3 = MeshBuilder3D::new();
    let mut layer_scene_content = SceneContent::default();
    let solid_start = b3.idx_pos();
    {
        let mut sink = WgpuScene3dSink {
            opaque_b3: b3,
            translucent_b3: Some(&mut translucent_b3),
            use_translucent: false,
            spec,
            frame: &frame3d,
            fast_lod,
            eye_dir,
            layer_content: Some(&mut layer_scene_content),
            layer_backend: "wgpu",
        };
        for series in &ax.series {
            try_lower_3d_solid_series(
                spec,
                series,
                &frame3d,
                &ax.config.color_norm,
                theme,
                &mut sink,
            )
            .map_err(|e| WgpuError::Device(e.to_string()))?;
        }
    }
    let solid_end = b3.idx_pos();

    // 4. Hardware Z-buffered 3D lines (`Line3D` + `Surface3D` wireframes)
    let line_start = b3.idx_pos();
    {
        let mut sink = WgpuScene3dSink {
            opaque_b3: b3,
            translucent_b3: None,
            use_translucent: false,
            spec,
            frame: &frame3d,
            fast_lod,
            eye_dir,
            layer_content: None,
            layer_backend: "wgpu",
        };
        for series in &ax.series {
            try_lower_3d_line_series(series, &frame3d, &mut sink);
        }
    }
    let line_end = b3.idx_pos();

    // 4b. Depth-sorted translucent 3D solids
    let translucent_solid_start = b3.idx_pos();
    let mut translucent_base_indices = Vec::new();
    if !translucent_b3.indices.is_empty() {
        let base_vert = b3.verts.len() as u32;
        b3.verts.extend_from_slice(&translucent_b3.verts);
        let base_idx: Vec<u32> = translucent_b3
            .indices
            .iter()
            .map(|&i| base_vert + i)
            .collect();
        let sorted = sort_translucent_triangles_3d(&b3.verts, &base_idx, cam, pb);
        b3.indices.extend_from_slice(&sorted);
        if base_idx.len() / 3 <= MAX_LIVE_SORT_TRIS {
            translucent_base_indices = base_idx;
        }
    }
    let translucent_solid_end = b3.idx_pos();

    // 5. Subtle front bounding cube edges
    let front_line_range = tessellate_axes_3d_front_chrome(b3, cam, ax.config.axis_on, theme);

    let layer_content = if layer_scene_content.is_empty() {
        None
    } else {
        let lighting = ax
            .config
            .scene3d
            .as_ref()
            .map(|o| o.lighting)
            .unwrap_or_default();
        Some(Arc::new(Scene3DBatchContent {
            content: layer_scene_content,
            lighting,
        }))
    };

    sb.items.push(SceneItem::Batch3D(DrawBatch3D {
        axes_id: ax.id,
        plot_box: pb,
        camera: cam.clone(),
        back_solid_range,
        back_line_range,
        solid_range: solid_start..solid_end,
        line_range: line_start..line_end,
        translucent_solid_range: translucent_solid_start..translucent_solid_end,
        front_line_range,
        translucent_base_indices,
        layer_content,
    }));

    // 6. Projected 3D tick marks & labels (drawn in 2D after the 3D scene)
    sb.begin_2d_kind(None, Batch2DKind::Ticks(ax.id));
    let lbl_start = sb.labels.len();
    tessellate_axes_3d_ticks_and_labels(&mut sb.b2, &mut sb.labels, ax, al, cam, theme);
    let lbl_end = sb.labels.len();
    if lbl_end > lbl_start {
        sb.tick_label_ranges.push((ax.id, lbl_start..lbl_end));
    }
    sb.flush_2d();

    Ok(())
}

pub(crate) fn tessellate_surface_3d(b3: &mut MeshBuilder3D, grid: &SurfaceGrid3d) {
    let all_inside = grid.positions.iter().all(|p| p.is_none_or(is_in_unit_cube));
    if all_inside {
        let mut vert_indices: Vec<Option<u32>> = vec![None; grid.sr * grid.sc];
        for idx in 0..(grid.sr * grid.sc) {
            let Some(p) = grid.positions[idx] else {
                continue;
            };
            let col = color_to_arr(grid.colors[idx], grid.alpha);
            let normal = if grid.pre_shaded {
                Vec3::ZERO
            } else {
                grid.normals[idx]
            };
            vert_indices[idx] = Some(b3.push_vert(p, normal, col));
        }
        for r in 0..(grid.sr - 1) {
            for c in 0..(grid.sc - 1) {
                let i00 = vert_indices[r * grid.sc + c];
                let i01 = vert_indices[r * grid.sc + (c + 1)];
                let i11 = vert_indices[(r + 1) * grid.sc + (c + 1)];
                let i10 = vert_indices[(r + 1) * grid.sc + c];
                if let (Some(a), Some(b), Some(d), Some(e)) = (i00, i01, i11, i10) {
                    b3.push_tri_idx(a, b, d);
                    b3.push_tri_idx(a, d, e);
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
                let base_idx = b3.push_vert(
                    poly[0].pos,
                    poly[0].normal,
                    color_to_arr(poly[0].color, grid.alpha),
                );
                let mut prev_idx = b3.push_vert(
                    poly[1].pos,
                    poly[1].normal,
                    color_to_arr(poly[1].color, grid.alpha),
                );
                for v in &poly[2..] {
                    let cur_idx = b3.push_vert(v.pos, v.normal, color_to_arr(v.color, grid.alpha));
                    b3.push_tri_idx(base_idx, prev_idx, cur_idx);
                    prev_idx = cur_idx;
                }
            }
        }
    }
}

pub(crate) fn tessellate_mesh_3d(
    b3: &mut MeshBuilder3D,
    verts: [Vec3; 3],
    normal: Vec3,
    colors: [Color; 3],
    alpha: f32,
) {
    let va = b3.push_vert(verts[0], normal, color_to_arr(colors[0], alpha));
    let vb = b3.push_vert(verts[1], normal, color_to_arr(colors[1], alpha));
    let vc = b3.push_vert(verts[2], normal, color_to_arr(colors[2], alpha));
    b3.push_tri_idx(va, vb, vc);
}

pub(crate) fn tessellate_scatter_3d(
    b3: &mut MeshBuilder3D,
    points: &[(Vec3, f64, Color)],
    raw_count: usize,
    pb_scale: f64,
    alpha: f32,
) {
    let subdivide = raw_count <= 4000;
    for &(center, area, col) in points {
        let pt_radius_norm = ((0.5 * area.sqrt()) / pb_scale * 1.4).clamp(0.004, 0.08) as f32;
        b3.push_icosphere(center, pt_radius_norm, color_to_arr(col, alpha), subdivide);
    }
}
