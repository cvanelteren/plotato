//! 3D axes content tessellation: surfaces, wireframes, meshes, 3D scatter, and `Scene3D` layers.

use std::sync::Arc;

use glam::Vec3;
use plotato_core::scene3d::{Frame3D, SceneContent, lower_layer};
use plotato_core::{AxesSpec, Camera3D, ColorNorm, DisplayRect, FigureSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{Color, Theme};

use crate::WgpuError;
use crate::scene::{Batch2DKind, DrawBatch3D, SceneItem};
use crate::scene3d_gpu::Scene3DBatchContent;
use crate::scene3d_gpu::retained::MAX_LIVE_SORT_TRIS;

use super::axes_3d_frame::{
    sort_translucent_triangles_3d, tessellate_axes_3d_back_chrome, tessellate_axes_3d_front_chrome,
    tessellate_axes_3d_ticks_and_labels,
};
use super::{Mapper3D, MeshBuilder3D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax};

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_axes_3d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let fast_lod = !sb.options.msaa;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.begin_2d(Some(pb));
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    sb.flush_2d();

    let spec = sb.spec;
    let b3 = &mut sb.b3;

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let mapper = Mapper3D {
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
    };

    let eye_dir = cam.eye_position().normalize_or_zero();

    // 1 & 2. Dynamic back panes, back grid lines, and 9 back cube edges.
    let (back_solid_range, back_line_range) =
        tessellate_axes_3d_back_chrome(b3, ax, al, cam, theme);

    // 3. Hardware Z-buffered 3D solids (`Surface3D`, `Mesh3D`, `Scatter3D`) and `Layer` lowering.
    // Opaque geometry is depth-written directly in `solid_range`; translucent geometry
    // (`alpha < 0.999`) is collected, depth-sorted back-to-front, and emitted into
    // `translucent_solid_range` so alpha blending never corrupts the hardware depth buffer.
    let mut translucent_b3 = MeshBuilder3D::new();
    let mut layer_scene_content = SceneContent::default();
    let frame3d = Frame3D::from_axes_bounds(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        al.x_bounds,
        al.y_bounds,
        z_bounds,
        [
            ax.config.xscale.clone(),
            ax.config.yscale.clone(),
            ax.config.zscale.clone(),
        ],
        ax.config.invert_x,
        ax.config.invert_y,
    );
    let solid_start = b3.idx_pos();
    for series in &ax.series {
        match series {
            SeriesSpec::Layer(l) => {
                let lowered =
                    lower_layer(spec, l, &frame3d).map_err(|e| WgpuError::Device(e.to_string()))?;
                layer_scene_content.extend(lowered);
            }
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
                let target = if *alpha < 0.999 {
                    &mut translucent_b3
                } else {
                    &mut *b3
                };
                tessellate_surface_3d(
                    target,
                    spec,
                    &mapper,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    colormap,
                    *vmin,
                    *vmax,
                    *alpha,
                    vertex_colors.as_deref(),
                    &ax.config.color_norm,
                    fast_lod,
                )?;
            }
            SeriesSpec::Mesh3D {
                vertices,
                indices,
                vertex_colors,
                face_color,
                alpha,
                ..
            } => {
                let has_translucent_color = if let Some(vc) = vertex_colors.as_deref() {
                    vc.iter().any(|c| c.a * *alpha < 0.999)
                } else {
                    face_color.a * *alpha < 0.999
                };
                let target = if has_translucent_color {
                    &mut translucent_b3
                } else {
                    &mut *b3
                };
                tessellate_mesh_3d(
                    target,
                    &mapper,
                    vertices,
                    indices,
                    vertex_colors.as_deref(),
                    *face_color,
                    *alpha,
                );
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
                let is_translucent = *alpha < 0.999 || (c_values.is_none() && color.a < 0.999);
                let target = if is_translucent {
                    &mut translucent_b3
                } else {
                    &mut *b3
                };
                tessellate_scatter_3d(
                    target,
                    spec,
                    &mapper,
                    x,
                    y,
                    z,
                    sizes,
                    *color,
                    c_values.as_deref(),
                    colormap.as_deref(),
                    *vmin,
                    *vmax,
                    *alpha,
                    &ax.config.color_norm,
                    theme,
                )?;
            }
            _ => {}
        }
    }
    let solid_end = b3.idx_pos();

    // 4. Hardware Z-buffered 3D lines (`Line3D` + `Surface3D` wireframes)
    let line_start = b3.idx_pos();
    for series in &ax.series {
        match series {
            SeriesSpec::Line3D {
                x,
                y,
                z,
                color,
                alpha,
                ..
            } => {
                let col = color_to_arr(*color, *alpha);
                let n = x.len().min(y.len()).min(z.len());
                let mut prev: Option<Vec3> = None;
                for i in 0..n {
                    if let Some(cur) = mapper.to_norm(x[i], y[i], z[i]) {
                        if let Some(p0) = prev {
                            b3.push_line(p0, cur, col);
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
                tessellate_surface_wireframe_3d(
                    b3, &mapper, x, y, z, *nrows, *ncols, *alpha, eye_dir,
                );
            }
            _ => {}
        }
    }
    let line_end = b3.idx_pos();

    // 4b. Depth-sorted translucent 3D solids (hardware depth-tested against opaque pass,
    // depth writes disabled).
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
    let front_line_range = tessellate_axes_3d_front_chrome(b3, cam, theme);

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

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_surface_3d(
    b3: &mut MeshBuilder3D,
    spec: &FigureSpec,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    vertex_colors: Option<&[Color]>,
    color_norm: &ColorNorm,
    fast_lod: bool,
) -> Result<(), WgpuError> {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }
    let valid_vc = vertex_colors.filter(|vc| vc.len() == z.len());
    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    // Cap surface tessellation resolution (120 per axis in interactive fast mode,
    // 256 in quality mode) so 1000x1000 grids orbit smoothly at 120+ FPS.
    let max_surf_dim = if fast_lod { 120usize } else { 256usize };
    let step_r = (nrows / max_surf_dim).max(1);
    let step_c = (ncols / max_surf_dim).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }
    let sr = row_idx.len();
    let sc = col_idx.len();

    let mut positions: Vec<Option<Vec3>> = Vec::with_capacity(sr * sc);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(sr * sc);
    for &r in &row_idx {
        for &c in &col_idx {
            let idx = r * ncols + c;
            let (xv, yv) = if is_1d {
                (x[c], y[r])
            } else {
                (x[idx], y[idx])
            };
            let zv = z[idx];
            positions.push(mapper.to_norm(xv, yv, zv));
            let col = if zv.is_finite() {
                if let Some(vc) = valid_vc {
                    color_to_arr(vc[idx], alpha)
                } else {
                    color_to_arr(cmap.sample(color_norm.normalize(zv, lo, hi)), alpha)
                }
            } else {
                [0.0; 4]
            };
            colors.push(col);
        }
    }

    // Smooth per-vertex normals via central differences across the surface grid.
    // When pre-shaded `vertex_colors` are supplied, pass `Vec3::ZERO` so `fs_lit` outputs
    // the exact draped relief color without double-darkening.
    let mut vert_indices: Vec<Option<u32>> = vec![None; sr * sc];
    for r in 0..sr {
        for c in 0..sc {
            let idx = r * sc + c;
            let Some(p) = positions[idx] else {
                continue;
            };
            let normal = if valid_vc.is_some() {
                Vec3::ZERO
            } else {
                let pl = if c > 0 {
                    positions[r * sc + (c - 1)]
                } else {
                    None
                }
                .unwrap_or(p);
                let pr = if c + 1 < sc {
                    positions[r * sc + (c + 1)]
                } else {
                    None
                }
                .unwrap_or(p);
                let pd = if r > 0 {
                    positions[(r - 1) * sc + c]
                } else {
                    None
                }
                .unwrap_or(p);
                let pu = if r + 1 < sr {
                    positions[(r + 1) * sc + c]
                } else {
                    None
                }
                .unwrap_or(p);
                let du = pr - pl;
                let dv = pu - pd;
                du.cross(dv).normalize_or_zero()
            };
            vert_indices[idx] = Some(b3.push_vert(p, normal, colors[idx]));
        }
    }

    for r in 0..(sr - 1) {
        for c in 0..(sc - 1) {
            let i00 = vert_indices[r * sc + c];
            let i01 = vert_indices[r * sc + (c + 1)];
            let i11 = vert_indices[(r + 1) * sc + (c + 1)];
            let i10 = vert_indices[(r + 1) * sc + c];
            if let (Some(a), Some(b), Some(d), Some(e)) = (i00, i01, i11, i10) {
                b3.push_tri_idx(a, b, d);
                b3.push_tri_idx(a, d, e);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_surface_wireframe_3d(
    b3: &mut MeshBuilder3D,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    alpha: f32,
    eye_dir: Vec3,
) {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return;
    }
    let wire_col = color_to_arr(Color::from_rgba8(30, 34, 42, 165), alpha);
    let nudge = eye_dir * 0.0012;

    let max_wire_dim = 128usize;
    let step_r = (nrows / max_wire_dim).max(1);
    let step_c = (ncols / max_wire_dim).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }

    let get_p = |r: usize, c: usize| -> Option<Vec3> {
        let idx = r * ncols + c;
        let (xv, yv) = if is_1d {
            (x[c], y[r])
        } else {
            (x[idx], y[idx])
        };
        mapper.to_norm(xv, yv, z[idx]).map(|p| p + nudge)
    };

    for ri in 0..row_idx.len() {
        let r = row_idx[ri];
        for ci in 0..col_idx.len() {
            let c = col_idx[ci];
            let Some(p) = get_p(r, c) else {
                continue;
            };
            if ci + 1 < col_idx.len()
                && let Some(pr) = get_p(r, col_idx[ci + 1])
            {
                b3.push_line(p, pr, wire_col);
            }
            if ri + 1 < row_idx.len()
                && let Some(pd) = get_p(row_idx[ri + 1], c)
            {
                b3.push_line(p, pd, wire_col);
            }
        }
    }
}

pub(crate) fn tessellate_mesh_3d(
    b3: &mut MeshBuilder3D,
    mapper: &Mapper3D<'_>,
    vertices: &[[f64; 3]],
    indices: &[[u32; 3]],
    vertex_colors: Option<&[Color]>,
    face_color: Color,
    alpha: f32,
) {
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
        let (c0, c1, c2) = if let Some(vc) = vertex_colors
            && let (Some(&a), Some(&b), Some(&c)) = (
                vc.get(i0 as usize),
                vc.get(i1 as usize),
                vc.get(i2 as usize),
            ) {
            (
                color_to_arr(a, alpha),
                color_to_arr(b, alpha),
                color_to_arr(c, alpha),
            )
        } else {
            let fc = color_to_arr(face_color, alpha);
            (fc, fc, fc)
        };
        let va = b3.push_vert(n0, normal, c0);
        let vb = b3.push_vert(n1, normal, c1);
        let vc = b3.push_vert(n2, normal, c2);
        b3.push_tri_idx(va, vb, vc);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_scatter_3d(
    b3: &mut MeshBuilder3D,
    spec: &FigureSpec,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    color_norm: &ColorNorm,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let n = x.len().min(y.len()).min(z.len());
    if n == 0 {
        return Ok(());
    }
    let cmap_ctx = if let Some(cv) = c_values {
        let cmap = resolve_cmap(spec, colormap.unwrap_or(&theme.cmap_sequential));
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;
    let pb_scale = mapper.pb_w.min(mapper.pb_h).max(40.0);
    let subdivide = n <= 4000;

    for i in 0..n {
        let Some(center) = mapper.to_norm(x[i], y[i], z[i]) else {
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
        let pt_radius_norm = ((0.5 * area.sqrt()) / pb_scale * 1.4).clamp(0.004, 0.08) as f32;
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        b3.push_icosphere(
            center,
            pt_radius_norm,
            color_to_arr(pt_col, alpha),
            subdivide,
        );
    }
    Ok(())
}
