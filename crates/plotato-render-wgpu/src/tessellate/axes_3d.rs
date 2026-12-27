//! 3D axes framing, grids, ticks, surfaces, wireframes, meshes, and 3D scatter.

use glam::Vec3;
use plotato_core::{AxesSpec, Camera3D, ColorNorm, FigureSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, TextAlign, Theme};

use crate::WgpuError;
use crate::scene::{DrawBatch3D, SceneItem};
use crate::text::TextLabel;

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

    let eye = cam.eye_position();
    let eye_dir = eye.normalize_or_zero();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    let fx: f32 = -bx;
    let fy: f32 = -by;
    let fz: f32 = -bz;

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

    // 3. Hardware Z-buffered 3D solids (`Surface3D`, `Mesh3D`, `Scatter3D`).
    // Opaque geometry is depth-written directly in `solid_range`; translucent geometry
    // (`alpha < 0.999`) is collected, depth-sorted back-to-front, and emitted into
    // `translucent_solid_range` so alpha blending never corrupts the hardware depth buffer.
    let mut translucent_b3 = MeshBuilder3D::new();
    let solid_start = b3.idx_pos();
    for series in &ax.series {
        match series {
            SeriesSpec::Layer(l) => {
                return Err(WgpuError::Device(
                    plotato_core::scene3d::unsupported_layer_error(l, "wgpu").to_string(),
                ));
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
    if !translucent_b3.indices.is_empty() {
        let n_tris = translucent_b3.indices.len() / 3;
        let mut tri_order: Vec<(f64, usize)> = Vec::with_capacity(n_tris);
        for t in 0..n_tris {
            let i0 = translucent_b3.indices[t * 3] as usize;
            let i1 = translucent_b3.indices[t * 3 + 1] as usize;
            let i2 = translucent_b3.indices[t * 3 + 2] as usize;
            let v0 = Vec3::from_array(translucent_b3.verts[i0].pos);
            let v1 = Vec3::from_array(translucent_b3.verts[i1].pos);
            let v2 = Vec3::from_array(translucent_b3.verts[i2].pos);
            let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
            let depth = mapper.project_norm(centroid)[2];
            tri_order.push((depth, t));
        }
        // Painter's order: farthest (largest NDC z) drawn first, nearest last.
        tri_order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let base_vert = b3.verts.len() as u32;
        b3.verts.extend_from_slice(&translucent_b3.verts);
        for (_, t) in tri_order {
            b3.indices.push(base_vert + translucent_b3.indices[t * 3]);
            b3.indices
                .push(base_vert + translucent_b3.indices[t * 3 + 1]);
            b3.indices
                .push(base_vert + translucent_b3.indices[t * 3 + 2]);
        }
    }
    let translucent_solid_end = b3.idx_pos();

    // 5. Subtle front bounding cube edges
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

    sb.items.push(SceneItem::Batch3D(DrawBatch3D {
        axes_id: ax.id,
        plot_box: pb,
        camera: cam.clone(),
        back_solid_range: back_solid_start..back_solid_end,
        back_line_range: back_line_start..back_line_end,
        solid_range: solid_start..solid_end,
        line_range: line_start..line_end,
        translucent_solid_range: translucent_solid_start..translucent_solid_end,
        front_line_range: front_line_start..front_line_end,
    }));

    // 6. Projected 3D tick marks & labels (drawn in 2D after the 3D scene)
    sb.begin_2d(None);
    let b2 = &mut sb.b2;
    let labels = &mut sb.labels;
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
    sb.flush_2d();

    Ok(())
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
