//! 3D series extraction for interactive HTML/WASM output.

use crate::WasmError;
use crate::html::payload::{
    HexColor, MAX_LINE_3D_POINTS, MAX_MESH_3D_TRIS, MAX_SCATTER_3D_POINTS, MAX_SURFACE_CELLS,
    Quad3DMeta, Series3DKind, Series3DMeta, Tri3DMeta,
};
use plotato_core::scene3d::lower_layer;
use plotato_core::{AxesSpec, FigureSpec, LayerSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{Color, Theme};

use super::{
    decimate_mesh_vertex_cluster, detect_regular_tri_grid, make_frame_3d, normalize_scalar,
    resolve_vmin_vmax, sampled_indices,
};

pub(in crate::html) fn extract_3d_series(
    spec: &FigureSpec,
    series_idx: usize,
    series: &SeriesSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Result<Option<Series3DMeta>, WasmError> {
    let frame = make_frame_3d(ax, al, z_bounds);
    let to_norm = |x: f64, y: f64, z: f64| -> Option<[f32; 3]> {
        frame.to_unit([x, y, z]).map(|v| v.to_array())
    };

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
            wireframe,
            alpha,
            vertex_colors,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || nrows.checked_mul(*ncols) != Some(z.len()) {
                return Ok(None);
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == z.len() && y.len() == z.len();
            if !is_1d && !is_2d {
                return Ok(None);
            }
            let valid_vc = vertex_colors.as_deref().filter(|vc| vc.len() == z.len());
            let cmap = spec.resolve_colormap(colormap)?;
            let (lo, hi) = resolve_vmin_vmax(z, *vmin, *vmax);

            let total_cells = (nrows - 1) * (ncols - 1);
            let max_dim = if total_cells > MAX_SURFACE_CELLS {
                ((MAX_SURFACE_CELLS as f64).sqrt().floor() as usize).max(2)
            } else {
                usize::MAX
            };
            let row_ids = sampled_indices(*nrows, max_dim);
            let col_ids = sampled_indices(*ncols, max_dim);
            let sr = row_ids.len();
            let sc = col_ids.len();

            let mut vertices = Vec::with_capacity(sr * sc);
            let mut v_idx_grid = vec![u32::MAX; sr * sc];
            let mut raw_z_grid = vec![f64::NAN; sr * sc];
            let mut raw_c_grid = vec![Color::BLACK; sr * sc];

            for (ri, &r) in row_ids.iter().enumerate() {
                for (ci, &c) in col_ids.iter().enumerate() {
                    let src_idx = r * ncols + c;
                    let (vx, vy, vz) = if is_1d {
                        (x[c], y[r], z[src_idx])
                    } else {
                        (x[src_idx], y[src_idx], z[src_idx])
                    };
                    if let Some(p) = to_norm(vx, vy, vz) {
                        let vi = vertices.len() as u32;
                        vertices.push(p);
                        v_idx_grid[ri * sc + ci] = vi;
                        raw_z_grid[ri * sc + ci] = vz;
                        if let Some(vc) = valid_vc {
                            raw_c_grid[ri * sc + ci] = vc[src_idx];
                        }
                    }
                }
            }

            let mut quads = Vec::with_capacity((sr - 1) * (sc - 1));
            for ri in 0..(sr - 1) {
                for ci in 0..(sc - 1) {
                    let i0 = v_idx_grid[ri * sc + ci];
                    let i1 = v_idx_grid[ri * sc + (ci + 1)];
                    let i2 = v_idx_grid[(ri + 1) * sc + (ci + 1)];
                    let i3 = v_idx_grid[(ri + 1) * sc + ci];
                    if i0 == u32::MAX || i1 == u32::MAX || i2 == u32::MAX || i3 == u32::MAX {
                        continue;
                    }
                    let col = if valid_vc.is_some() {
                        let c0 = raw_c_grid[ri * sc + ci];
                        let c1 = raw_c_grid[ri * sc + (ci + 1)];
                        let c2 = raw_c_grid[(ri + 1) * sc + (ci + 1)];
                        let c3 = raw_c_grid[(ri + 1) * sc + ci];
                        Color::rgba(
                            0.25 * (c0.r + c1.r + c2.r + c3.r),
                            0.25 * (c0.g + c1.g + c2.g + c3.g),
                            0.25 * (c0.b + c1.b + c2.b + c3.b),
                            0.25 * (c0.a + c1.a + c2.a + c3.a),
                        )
                    } else {
                        let mean_z = 0.25
                            * (raw_z_grid[ri * sc + ci]
                                + raw_z_grid[ri * sc + (ci + 1)]
                                + raw_z_grid[(ri + 1) * sc + (ci + 1)]
                                + raw_z_grid[(ri + 1) * sc + ci]);
                        cmap.sample(normalize_scalar(mean_z, lo, hi))
                    };
                    quads.push(Quad3DMeta {
                        i: [i0, i1, i2, i3],
                        c: HexColor::from_color(col),
                    });
                }
            }

            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Surface {
                    vertices,
                    quads,
                    wireframe: *wireframe,
                },
            }))
        }
        SeriesSpec::Mesh3D {
            vertices: src_verts,
            indices,
            vertex_colors,
            face_color,
            alpha,
            ..
        } => {
            if indices.len() > MAX_MESH_3D_TRIS
                && let Some((nr, nc)) = detect_regular_tri_grid(src_verts.len(), indices)
            {
                let max_cells = (MAX_MESH_3D_TRIS / 2).max(1) as f64;
                let aspect = ((nc - 1) as f64) / ((nr - 1) as f64);
                let target_r = ((max_cells / aspect).sqrt().floor() as usize + 1).clamp(2, nr);
                let target_c =
                    ((max_cells / ((target_r - 1) as f64)).floor() as usize + 1).clamp(2, nc);
                let row_ids = sampled_indices(nr, target_r);
                let col_ids = sampled_indices(nc, target_c);
                let sr = row_ids.len();
                let sc = col_ids.len();

                let mut vertices = Vec::with_capacity(sr * sc);
                let mut v_idx_grid = vec![u32::MAX; sr * sc];
                let mut col_grid = vec![*face_color; sr * sc];

                for (ri, &r) in row_ids.iter().enumerate() {
                    for (ci, &c) in col_ids.iter().enumerate() {
                        let src_i = r * nc + c;
                        let v = src_verts[src_i];
                        if let Some(p) = to_norm(v[0], v[1], v[2]) {
                            let vi = vertices.len() as u32;
                            vertices.push(p);
                            v_idx_grid[ri * sc + ci] = vi;
                            if let Some(vc) = vertex_colors
                                && let Some(&cc) = vc.get(src_i)
                            {
                                col_grid[ri * sc + ci] = cc;
                            }
                        }
                    }
                }

                let mut tris = Vec::with_capacity(2 * (sr - 1) * (sc - 1));
                for ri in 0..(sr - 1) {
                    for ci in 0..(sc - 1) {
                        let g00 = ri * sc + ci;
                        let g01 = ri * sc + (ci + 1);
                        let g10 = (ri + 1) * sc + ci;
                        let g11 = (ri + 1) * sc + (ci + 1);
                        let (i00, i01, i10, i11) = (
                            v_idx_grid[g00],
                            v_idx_grid[g01],
                            v_idx_grid[g10],
                            v_idx_grid[g11],
                        );
                        if i00 == u32::MAX || i01 == u32::MAX || i10 == u32::MAX || i11 == u32::MAX
                        {
                            continue;
                        }
                        let avg3 = |a: Color, b: Color, c: Color| {
                            HexColor::from_color(Color::rgba(
                                (a.r + b.r + c.r) / 3.0,
                                (a.g + b.g + c.g) / 3.0,
                                (a.b + b.b + c.b) / 3.0,
                                (a.a + b.a + c.a) / 3.0,
                            ))
                        };
                        tris.push(Tri3DMeta {
                            i: [i00, i01, i11],
                            c: avg3(col_grid[g00], col_grid[g01], col_grid[g11]),
                        });
                        tris.push(Tri3DMeta {
                            i: [i00, i11, i10],
                            c: avg3(col_grid[g00], col_grid[g11], col_grid[g10]),
                        });
                    }
                }
                return Ok(Some(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh { vertices, tris },
                }));
            }

            let mut vertices = Vec::with_capacity(src_verts.len());
            let mut idx_map = vec![u32::MAX; src_verts.len()];
            for (k, v) in src_verts.iter().enumerate() {
                if let Some(p) = to_norm(v[0], v[1], v[2]) {
                    idx_map[k] = vertices.len() as u32;
                    vertices.push(p);
                }
            }
            if indices.len() > MAX_MESH_3D_TRIS {
                let (dec_verts, dec_tris) = decimate_mesh_vertex_cluster(
                    &vertices,
                    &idx_map,
                    indices,
                    vertex_colors.as_deref(),
                    *face_color,
                    MAX_MESH_3D_TRIS,
                );
                return Ok(Some(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh {
                        vertices: dec_verts,
                        tris: dec_tris,
                    },
                }));
            }

            let mut tris = Vec::with_capacity(indices.len());
            for &[a, b, c] in indices {
                let Some(&ia) = idx_map.get(a as usize) else {
                    continue;
                };
                let Some(&ib) = idx_map.get(b as usize) else {
                    continue;
                };
                let Some(&ic) = idx_map.get(c as usize) else {
                    continue;
                };
                if ia == u32::MAX || ib == u32::MAX || ic == u32::MAX {
                    continue;
                }
                let base_col = if let Some(vc) = vertex_colors
                    && let (Some(c0), Some(c1), Some(c2)) =
                        (vc.get(a as usize), vc.get(b as usize), vc.get(c as usize))
                {
                    Color::rgba(
                        (c0.r + c1.r + c2.r) / 3.0,
                        (c0.g + c1.g + c2.g) / 3.0,
                        (c0.b + c1.b + c2.b) / 3.0,
                        (c0.a + c1.a + c2.a) / 3.0,
                    )
                } else {
                    *face_color
                };
                tris.push(Tri3DMeta {
                    i: [ia, ib, ic],
                    c: HexColor::from_color(base_col),
                });
            }
            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Mesh { vertices, tris },
            }))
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
            if n == 0 {
                return Ok(None);
            }
            let cmap_ctx = if let Some(cv) = c_values {
                let cmap =
                    spec.resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cmap, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            let ids = sampled_indices(n, MAX_SCATTER_3D_POINTS);
            let mut points = Vec::with_capacity(ids.len());
            let mut radii = Vec::with_capacity(ids.len());
            let mut colors = Vec::with_capacity(ids.len());

            for i in ids {
                let Some(p) = to_norm(x[i], y[i], z[i]) else {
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
                let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cmap.sample(normalize_scalar(v, lo, hi))
                } else {
                    *color
                };
                points.push(p);
                radii.push((0.5 * area.sqrt()) as f32);
                colors.push(HexColor::from_color(pt_col));
            }
            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Scatter {
                    points,
                    radii,
                    colors,
                },
            }))
        }
        SeriesSpec::Line3D {
            x,
            y,
            z,
            color,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 2 || *linewidth <= 0.0 {
                return Ok(None);
            }
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut run_start: Option<usize> = None;
            for i in 0..n {
                if to_norm(x[i], y[i], z[i]).is_some() {
                    if run_start.is_none() {
                        run_start = Some(i);
                    }
                } else if let Some(s) = run_start.take() {
                    runs.push((s, i));
                }
            }
            if let Some(s) = run_start {
                runs.push((s, n));
            }
            let total_finite: usize = runs.iter().map(|&(a, b)| b - a).sum();
            let mut points = Vec::with_capacity(total_finite.min(MAX_LINE_3D_POINTS));
            let mut segments = Vec::new();

            for &(start, end) in &runs {
                let run_len = end - start;
                let budget = if total_finite <= MAX_LINE_3D_POINTS {
                    run_len
                } else {
                    let min_pts = run_len.min(2);
                    let prop = (((run_len as f64) / (total_finite as f64))
                        * (MAX_LINE_3D_POINTS as f64))
                        .floor() as usize;
                    prop.max(min_pts).min(run_len)
                };
                let mut prev_idx: Option<u32> = None;
                for rel in sampled_indices(run_len, budget) {
                    let i = start + rel;
                    if let Some(p) = to_norm(x[i], y[i], z[i]) {
                        let cur_idx = points.len() as u32;
                        points.push(p);
                        if let Some(p_idx) = prev_idx {
                            segments.push([p_idx, cur_idx]);
                        }
                        prev_idx = Some(cur_idx);
                    }
                }
            }
            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Line {
                    points,
                    segments,
                    color: HexColor::from_color(*color),
                    linewidth: *linewidth,
                },
            }))
        }
        SeriesSpec::Layer(layer) => {
            if matches!(layer.as_ref(), LayerSpec::Cube(_)) {
                return Err(WasmError::Svg(plotato_export_svg::SvgError::Core(
                    plotato_core::scene3d::unsupported_layer_error(layer, "wasm"),
                )));
            }
            if matches!(layer.as_ref(), LayerSpec::Volume(_)) {
                return Ok(None);
            }
            let content = lower_layer(spec, layer, &frame)
                .map_err(|e| WasmError::Svg(plotato_export_svg::SvgError::Core(e)))?;
            if let Some(mesh) = content.meshes.first() {
                let mut vertices = Vec::with_capacity(mesh.positions.len());
                vertices.extend_from_slice(&mesh.positions);
                let step = (mesh.indices.len() / MAX_MESH_3D_TRIS).max(1);
                let mut tris = Vec::with_capacity(mesh.indices.len().min(MAX_MESH_3D_TRIS));
                for &[ia, ib, ic] in mesh.indices.iter().step_by(step) {
                    let c0 = mesh.colors[ia as usize];
                    let c1 = mesh.colors[ib as usize];
                    let c2 = mesh.colors[ic as usize];
                    let r = ((u16::from(c0[0]) + u16::from(c1[0]) + u16::from(c2[0])) / 3) as u8;
                    let g = ((u16::from(c0[1]) + u16::from(c1[1]) + u16::from(c2[1])) / 3) as u8;
                    let b = ((u16::from(c0[2]) + u16::from(c1[2]) + u16::from(c2[2])) / 3) as u8;
                    tris.push(Tri3DMeta {
                        i: [ia, ib, ic],
                        c: HexColor::from_color(Color::from_rgba8(r, g, b, 255)),
                    });
                }
                return Ok(Some(Series3DMeta {
                    series_idx,
                    alpha: layer.alpha(),
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh { vertices, tris },
                }));
            }
            if let Some(pts) = content.points.first() {
                let ids = sampled_indices(pts.positions.len(), MAX_SCATTER_3D_POINTS);
                let mut points = Vec::with_capacity(ids.len());
                let mut radii = Vec::with_capacity(ids.len());
                let mut colors = Vec::with_capacity(ids.len());
                for i in ids {
                    let c = pts.colors[i];
                    points.push(pts.positions[i]);
                    radii.push(pts.radii_pt[i]);
                    colors.push(HexColor::from_color(Color::from_rgba8(
                        c[0], c[1], c[2], c[3],
                    )));
                }
                return Ok(Some(Series3DMeta {
                    series_idx,
                    alpha: layer.alpha(),
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: false,
                    data: Series3DKind::Scatter {
                        points,
                        radii,
                        colors,
                    },
                }));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}
