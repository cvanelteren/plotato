use super::payload::{
    MAX_LINE_3D_POINTS, MAX_MESH_3D_TRIS, MAX_SCATTER_3D_POINTS, MAX_SURFACE_CELLS, Quad3DMeta,
    Series3DKind, Series3DMeta, TickEntryMeta, Ticks3DMeta, Tri3DMeta,
};
use crate::WasmError;
use plotato_core::display_list::DisplayRect;
use plotato_core::scene3d::{Frame3D, lower_layer};
use plotato_core::{
    AxesSpec, Camera3D, FigureSpec, LayerSpec, ScaleKind, SeriesSpec, compute_streamlines,
    delaunay_triangulate, scale_normalize,
};
use plotato_geo::{
    build_globe_mesh, lonlat_to_sphere3d, point_in_land, world_borders, world_coastlines,
    world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, Theme};

fn norm_coord(v: f64, bounds: (f64, f64), scale: &ScaleKind, invert: bool) -> Option<f32> {
    let mut t = scale_normalize(v, bounds.0, bounds.1, scale);
    if !t.is_finite() {
        return None;
    }
    if invert {
        t = 1.0 - t;
    }
    Some((t - 0.5) as f32)
}

pub(super) fn extract_ticks_3d(
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Ticks3DMeta {
    let x = al
        .x_ticks
        .major
        .iter()
        .filter_map(|t| {
            let nx = norm_coord(t.value, al.x_bounds, &ax.config.xscale, ax.config.invert_x)?;
            if (-0.501..=0.501).contains(&nx) {
                Some(TickEntryMeta {
                    norm: nx,
                    label: t.label.clone(),
                })
            } else {
                None
            }
        })
        .collect();
    let y = al
        .y_ticks
        .major
        .iter()
        .filter_map(|t| {
            let ny = norm_coord(t.value, al.y_bounds, &ax.config.yscale, ax.config.invert_y)?;
            if (-0.501..=0.501).contains(&ny) {
                Some(TickEntryMeta {
                    norm: ny,
                    label: t.label.clone(),
                })
            } else {
                None
            }
        })
        .collect();
    let z = al
        .z_ticks
        .as_ref()
        .map(|zt| {
            zt.major
                .iter()
                .filter_map(|t| {
                    let nz = norm_coord(t.value, z_bounds, &ax.config.zscale, false)?;
                    if (-0.501..=0.501).contains(&nz) {
                        Some(TickEntryMeta {
                            norm: nz,
                            label: t.label.clone(),
                        })
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    Ticks3DMeta {
        x,
        y,
        z,
        xlabel: ax.config.xlabel.clone(),
        ylabel: ax.config.ylabel.clone(),
        zlabel: ax.config.zlabel.clone(),
        facecolor: bg.to_svg_rgb(),
        edgecolor: theme.axes_edgecolor.to_svg_rgb(),
        grid_color: theme.grid_color.to_svg_rgb(),
        grid_alpha: theme.grid_alpha.max(0.08),
    }
}

fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

fn normalize_scalar(v: f64, vmin: f64, vmax: f64) -> f64 {
    let span = vmax - vmin;
    if !v.is_finite() || !span.is_finite() || span.abs() < 1e-30 {
        0.5
    } else {
        ((v - vmin) / span).clamp(0.0, 1.0)
    }
}

pub(super) fn sampled_indices(len: usize, max_count: usize) -> Vec<usize> {
    if len <= max_count {
        return (0..len).collect();
    }
    let mut out = Vec::with_capacity(max_count);
    let step = (len - 1) as f64 / (max_count - 1).max(1) as f64;
    let mut prev = usize::MAX;
    for k in 0..max_count {
        let idx = ((k as f64) * step).round() as usize;
        let idx = idx.min(len - 1);
        if idx != prev {
            out.push(idx);
            prev = idx;
        }
    }
    if out.last().copied() != Some(len - 1) {
        out.push(len - 1);
    }
    out
}

fn detect_regular_tri_grid(n_verts: usize, indices: &[[u32; 3]]) -> Option<(usize, usize)> {
    if n_verts < 4 || indices.is_empty() || !indices.len().is_multiple_of(2) {
        return None;
    }
    let cells = indices.len() / 2;
    let sum = (n_verts + 1).checked_sub(cells)?;
    let disc = (sum as u128)
        .checked_mul(sum as u128)?
        .checked_sub(4u128 * (n_verts as u128))?;
    let root = (disc as f64).sqrt().round() as u128;
    if root * root != disc {
        return None;
    }
    let root_u = usize::try_from(root).ok()?;
    if sum < root_u || !(sum - root_u).is_multiple_of(2) {
        return None;
    }
    let a = (sum - root_u) / 2;
    let b = (sum + root_u) / 2;
    if a < 2 || b < 2 || a.checked_mul(b) != Some(n_verts) {
        return None;
    }
    for (nr, nc) in [(a, b), (b, a)] {
        let cell_cols = nc - 1;
        let mut ok = true;
        for r in 0..(nr - 1) {
            for c in 0..cell_cols {
                let v00 = (r * nc + c) as u32;
                let v01 = (r * nc + c + 1) as u32;
                let v10 = ((r + 1) * nc + c) as u32;
                let v11 = ((r + 1) * nc + c + 1) as u32;
                let base = 2 * (r * cell_cols + c);
                for tri in [indices[base], indices[base + 1]] {
                    if !tri
                        .iter()
                        .all(|&v| v == v00 || v == v01 || v == v10 || v == v11)
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return Some((nr, nc));
        }
    }
    None
}

fn decimate_mesh_vertex_cluster(
    src_verts: &[[f32; 3]],
    idx_map: &[u32],
    indices: &[[u32; 3]],
    vertex_colors: Option<&[Color]>,
    face_color: Color,
    max_tris: usize,
) -> (Vec<[f32; 3]>, Vec<Tri3DMeta>) {
    use std::collections::HashMap;
    let mut k: u32 = ((max_tris as f64 / 2.0).sqrt().floor() as u32).clamp(4, 96);

    loop {
        let kf = (k - 1) as f32;
        let mut cell_to_new: HashMap<(u32, u32, u32), usize> = HashMap::new();
        let mut sum_pos: Vec<[f64; 3]> = Vec::new();
        let mut sum_col: Vec<[f64; 4]> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        let mut old_to_new = vec![u32::MAX; src_verts.len()];

        for (old_vi, &mapped) in idx_map.iter().enumerate() {
            if mapped == u32::MAX {
                continue;
            }
            let p = src_verts[mapped as usize];
            let ix = ((p[0] + 0.5).clamp(0.0, 1.0) * kf).round() as u32;
            let iy = ((p[1] + 0.5).clamp(0.0, 1.0) * kf).round() as u32;
            let iz = ((p[2] + 0.5).clamp(0.0, 1.0) * kf).round() as u32;
            let cid = *cell_to_new.entry((ix, iy, iz)).or_insert_with(|| {
                let id = sum_pos.len();
                sum_pos.push([0.0; 3]);
                sum_col.push([0.0; 4]);
                counts.push(0);
                id
            });
            sum_pos[cid][0] += f64::from(p[0]);
            sum_pos[cid][1] += f64::from(p[1]);
            sum_pos[cid][2] += f64::from(p[2]);
            let c = vertex_colors
                .and_then(|vc| vc.get(old_vi).copied())
                .unwrap_or(face_color);
            sum_col[cid][0] += f64::from(c.r);
            sum_col[cid][1] += f64::from(c.g);
            sum_col[cid][2] += f64::from(c.b);
            sum_col[cid][3] += f64::from(c.a);
            counts[cid] += 1;
            old_to_new[mapped as usize] = cid as u32;
        }

        let new_verts: Vec<[f32; 3]> = sum_pos
            .iter()
            .zip(counts.iter())
            .map(|(s, &n)| {
                let inv = 1.0 / f64::from(n.max(1));
                [
                    (s[0] * inv) as f32,
                    (s[1] * inv) as f32,
                    (s[2] * inv) as f32,
                ]
            })
            .collect();
        let new_cols: Vec<Color> = sum_col
            .iter()
            .zip(counts.iter())
            .map(|(s, &n)| {
                let inv = 1.0 / f64::from(n.max(1));
                Color::rgba(
                    (s[0] * inv) as f32,
                    (s[1] * inv) as f32,
                    (s[2] * inv) as f32,
                    (s[3] * inv) as f32,
                )
            })
            .collect();

        let mut tris = Vec::with_capacity(indices.len().min(max_tris));
        for &[a, b, c] in indices {
            let (Some(&ma), Some(&mb), Some(&mc)) = (
                idx_map.get(a as usize),
                idx_map.get(b as usize),
                idx_map.get(c as usize),
            ) else {
                continue;
            };
            if ma == u32::MAX || mb == u32::MAX || mc == u32::MAX {
                continue;
            }
            let na = old_to_new[ma as usize];
            let nb = old_to_new[mb as usize];
            let nc = old_to_new[mc as usize];
            if na == u32::MAX
                || nb == u32::MAX
                || nc == u32::MAX
                || na == nb
                || nb == nc
                || nc == na
            {
                continue;
            }
            let c0 = new_cols[na as usize];
            let c1 = new_cols[nb as usize];
            let c2 = new_cols[nc as usize];
            let avg = Color::rgba(
                (c0.r + c1.r + c2.r) / 3.0,
                (c0.g + c1.g + c2.g) / 3.0,
                (c0.b + c1.b + c2.b) / 3.0,
                (c0.a + c1.a + c2.a) / 3.0,
            );
            tris.push(Tri3DMeta {
                i: [na, nb, nc],
                c: avg.to_svg_rgb(),
            });
        }

        if tris.len() <= max_tris || k <= 4 {
            return (new_verts, tris);
        }
        k = ((k as f64) * 0.75).floor().max(4.0) as u32;
    }
}

pub(super) fn extract_3d_series(
    spec: &FigureSpec,
    series_idx: usize,
    series: &SeriesSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Result<Option<Series3DMeta>, WasmError> {
    let to_norm = |x: f64, y: f64, z: f64| -> Option<[f32; 3]> {
        Some([
            norm_coord(x, al.x_bounds, &ax.config.xscale, ax.config.invert_x)?,
            norm_coord(y, al.y_bounds, &ax.config.yscale, ax.config.invert_y)?,
            norm_coord(z, z_bounds, &ax.config.zscale, false)?,
        ])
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
                        c: col.to_svg_rgb(),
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
                // Preserve full connected regular-grid topology & exact boundaries while keeping <= MAX_MESH_3D_TRIS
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
                            Color::rgba(
                                (a.r + b.r + c.r) / 3.0,
                                (a.g + b.g + c.g) / 3.0,
                                (a.b + b.b + c.b) / 3.0,
                                (a.a + b.a + c.a) / 3.0,
                            )
                            .to_svg_rgb()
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
                    c: base_col.to_svg_rgb(),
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
                colors.push(pt_col.to_svg_rgb());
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
            // Split into contiguous finite runs BEFORE downsampling so NaN breaks are never bridged.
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
                    color: color.to_svg_rgb(),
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
                // Volumes embed their static raster inset inside the SVG; interactive browser
                // volume raymarching is out of scope for v0.9.
                return Ok(None);
            }
            let pb = al.plot_box;
            let cam = match &ax.projection {
                plotato_core::AxesProjection::ThreeD(c)
                | plotato_core::AxesProjection::Globe3D { camera: c, .. } => c.clone(),
                _ => Camera3D::default(),
            };
            let frame = Frame3D::from_axes_bounds(
                cam,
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
                        c: Color::from_rgba8(r, g, b, 255).to_svg_rgb(),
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
                    colors.push(Color::from_rgba8(c[0], c[1], c[2], c[3]).to_svg_rgb());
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

fn build_globe_polyline_layer(
    polylines: &[&[(f64, f64)]],
    radius: f64,
    color: String,
    linewidth: f64,
    alpha: f32,
) -> Series3DMeta {
    let mut pts = Vec::new();
    let mut segs = Vec::new();
    for poly in polylines {
        for edge in poly.windows(2) {
            let (lon1, lat1) = edge[0];
            let (lon2, lat2) = edge[1];
            if (lon2 - lon1).abs() > 180.0 && lat1.abs() < 89.0 && lat2.abs() < 89.0 {
                continue;
            }
            let max_delta = (lon2 - lon1).abs().max((lat2 - lat1).abs());
            let steps = (max_delta / 6.0).ceil().max(1.0) as usize;
            let mut prev: Option<u32> = None;
            for s in 0..=steps {
                let t = (s as f64) / (steps as f64);
                let lon = lon1 + t * (lon2 - lon1);
                let lat = lat1 + t * (lat2 - lat1);
                let p = lonlat_to_sphere3d(lon, lat, radius);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
    }
    Series3DMeta {
        series_idx: 0,
        alpha,
        basemap: true,
        cull_backface: false,
        hemisphere_cull: true,
        data: Series3DKind::Line {
            points: pts,
            segments: segs,
            color,
            linewidth,
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_globe_3d_scene(
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    show_coastlines: bool,
    show_graticules: bool,
    show_borders: bool,
    show_rivers: bool,
    ocean_color: Color,
    land_color: Color,
    theme: &Theme,
) -> Result<Vec<Series3DMeta>, WasmError> {
    let mut out = Vec::new();

    // 1. Lightweight 3D Earth UV-sphere mesh (radius 0.45 inside [-0.5, 0.5]^3)
    let mesh = build_globe_mesh(20, 40, 0.45);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices
        .iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect();
    let ocean_rgb = ocean_color.to_svg_rgb();
    let land_rgb = land_color.to_svg_rgb();
    let mut tris = Vec::with_capacity(mesh.indices.len());
    for &[ia, ib, ic] in &mesh.indices {
        let va = mesh.vertices[ia as usize];
        let vb = mesh.vertices[ib as usize];
        let vc = mesh.vertices[ic as usize];
        let cx = (va[0] + vb[0] + vc[0]) / 3.0;
        let cy = (va[1] + vb[1] + vc[1]) / 3.0;
        let cz = (va[2] + vb[2] + vc[2]) / 3.0;
        let r = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-12);
        let lat_deg = (cz / r).clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = cy.atan2(cx).to_degrees();
        let col = if point_in_land(lon_deg, lat_deg) {
            land_rgb.clone()
        } else {
            ocean_rgb.clone()
        };
        tris.push(Tri3DMeta {
            i: [ia, ib, ic],
            c: col,
        });
    }
    out.push(Series3DMeta {
        series_idx: 0,
        alpha: ocean_color.a.max(land_color.a),
        basemap: true,
        cull_backface: true,
        hemisphere_cull: false,
        data: Series3DKind::Mesh { vertices, tris },
    });

    // 2. Optional 3D spherical graticules (every 30 deg)
    if show_graticules {
        let mut pts = Vec::new();
        let mut segs = Vec::new();
        let r_grat = 0.4515;
        for lat in [-60, -30, 0, 30, 60] {
            let mut prev: Option<u32> = None;
            for lon in (-180..=180).step_by(6) {
                let p = lonlat_to_sphere3d(f64::from(lon), f64::from(lat), r_grat);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
        for lon in (-180..180).step_by(30) {
            let mut prev: Option<u32> = None;
            for lat in (-90..=90).step_by(6) {
                let p = lonlat_to_sphere3d(f64::from(lon), f64::from(lat), r_grat);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
        out.push(Series3DMeta {
            series_idx: 0,
            alpha: 0.32,
            basemap: true,
            cull_backface: false,
            hemisphere_cull: true,
            data: Series3DKind::Line {
                points: pts,
                segments: segs,
                color: theme.grid_color.to_svg_rgb(),
                linewidth: 0.65,
            },
        });
    }

    // 3. Optional 3D coastline, border, and river line segments (subdivided <= 6 deg)
    if show_coastlines {
        out.push(build_globe_polyline_layer(
            world_coastlines(),
            0.453,
            theme.axes_edgecolor.to_svg_rgb(),
            0.9,
            0.92,
        ));
    }
    if show_borders {
        out.push(build_globe_polyline_layer(
            world_borders(),
            0.4525,
            theme.axes_edgecolor.to_svg_rgb(),
            0.55,
            0.55,
        ));
    }
    if show_rivers {
        out.push(build_globe_polyline_layer(
            world_rivers(),
            0.4525,
            Color::from_rgba8(65, 130, 195, 255).to_svg_rgb(),
            0.65,
            0.85,
        ));
    }

    // 4. User series on Globe3D (3D Cartesian or lon/lat spherical overlays)
    for (series_idx, s) in ax.series.iter().enumerate() {
        match s {
            SeriesSpec::Surface3D { .. }
            | SeriesSpec::Scatter3D { .. }
            | SeriesSpec::Line3D { .. }
            | SeriesSpec::Mesh3D { .. } => {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    out.push(meta);
                }
            }
            SeriesSpec::Layer(l) => {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    out.push(meta);
                } else if matches!(l.as_ref(), LayerSpec::Cube(_)) {
                    return Err(WasmError::Svg(plotato_export_svg::SvgError::Core(
                        plotato_core::scene3d::unsupported_layer_error(l, "wasm"),
                    )));
                }
            }
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                if n < 2 || *linewidth <= 0.0 {
                    continue;
                }
                let mut pts = Vec::with_capacity(n);
                let mut segs = Vec::new();
                let mut prev: Option<u32> = None;
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        let p = lonlat_to_sphere3d(x[i], y[i], 0.454);
                        let idx = pts.len() as u32;
                        pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                        if let Some(p_idx) = prev {
                            segs.push([p_idx, idx]);
                        }
                        prev = Some(idx);
                    } else {
                        prev = None;
                    }
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: color.to_svg_rgb(),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                if n == 0 {
                    continue;
                }
                let cmap_ctx = if let Some(cv) = c_values {
                    let cmap = spec
                        .resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                let ids = sampled_indices(n, MAX_SCATTER_3D_POINTS);
                let mut pts = Vec::with_capacity(ids.len());
                let mut radii = Vec::with_capacity(ids.len());
                let mut colors = Vec::with_capacity(ids.len());
                for i in ids {
                    if !x[i].is_finite() || !y[i].is_finite() {
                        continue;
                    }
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
                    let p = lonlat_to_sphere3d(x[i], y[i], 0.455);
                    pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    radii.push((0.5 * area.sqrt()) as f32);
                    colors.push(pt_col.to_svg_rgb());
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Scatter {
                        points: pts,
                        radii,
                        colors,
                    },
                });
            }
            SeriesSpec::StreamPlot {
                x,
                y,
                u,
                v,
                nrows,
                ncols,
                density,
                color,
                colormap,
                linewidth,
                alpha,
                ..
            } => {
                let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
                if streamlines.is_empty() {
                    continue;
                }
                let resolved_color = if let Some(c) = color {
                    *c
                } else if let Some(name) = colormap.as_deref() {
                    spec.resolve_colormap(name)?.sample(0.5)
                } else {
                    theme.cycle.color_at(0)
                };
                let mut pts = Vec::new();
                let mut segs = Vec::new();
                for sl in &streamlines {
                    let mut prev: Option<u32> = None;
                    for &[lon, lat] in &sl.points {
                        if lon.is_finite() && lat.is_finite() {
                            let p = lonlat_to_sphere3d(lon, lat, 0.454);
                            let idx = pts.len() as u32;
                            pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                            if let Some(p_idx) = prev {
                                segs.push([p_idx, idx]);
                            }
                            prev = Some(idx);
                        } else {
                            prev = None;
                        }
                    }
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: resolved_color.to_svg_rgb(),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::Barbs {
                x,
                y,
                u,
                v,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(u.len()).min(v.len());
                if n == 0 || *linewidth <= 0.0 {
                    continue;
                }
                let mut pts = Vec::with_capacity(n * 2);
                let mut segs = Vec::with_capacity(n);
                for i in 0..n {
                    let (lon, lat, uu, vv) = (x[i], y[i], u[i], v[i]);
                    if !lon.is_finite() || !lat.is_finite() || !uu.is_finite() || !vv.is_finite() {
                        continue;
                    }
                    let p0 = lonlat_to_sphere3d(lon, lat, 0.455);
                    let mag = uu.hypot(vv);
                    let lon_r = lon.to_radians();
                    let lat_r = lat.to_radians();
                    let east = [-lon_r.sin(), lon_r.cos(), 0.0];
                    let north = [
                        -lat_r.sin() * lon_r.cos(),
                        -lat_r.sin() * lon_r.sin(),
                        lat_r.cos(),
                    ];
                    let p1 = if mag > 1e-9 {
                        let eu = uu / mag;
                        let nv = vv / mag;
                        let scale = 0.035;
                        [
                            p0[0] + scale * (eu * east[0] + nv * north[0]),
                            p0[1] + scale * (eu * east[1] + nv * north[1]),
                            p0[2] + scale * (eu * east[2] + nv * north[2]),
                        ]
                    } else {
                        p0
                    };
                    let idx0 = pts.len() as u32;
                    pts.push([p0[0] as f32, p0[1] as f32, p0[2] as f32]);
                    pts.push([p1[0] as f32, p1[1] as f32, p1[2] as f32]);
                    segs.push([idx0, idx0 + 1]);
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: color.to_svg_rgb(),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::TriColor {
                x,
                y,
                z,
                triangles,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(z.len());
                if n < 3 {
                    continue;
                }
                let cmap = spec.resolve_colormap(colormap)?;
                let (lo, hi) = resolve_vmin_vmax(&z[..n], *vmin, *vmax);
                let tris_idx = match triangles {
                    Some(t) => t.clone(),
                    None => delaunay_triangulate(&x[..n], &y[..n]),
                };
                let mut vertices = Vec::with_capacity(n);
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        let p = lonlat_to_sphere3d(x[i], y[i], 0.454);
                        vertices.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    } else {
                        vertices.push([0.0, 0.0, 0.0]);
                    }
                }
                let mut tris = Vec::with_capacity(tris_idx.len());
                for &[a, b, c] in &tris_idx {
                    let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                    if ia >= n || ib >= n || ic >= n {
                        continue;
                    }
                    let mean_z = (z[ia] + z[ib] + z[ic]) / 3.0;
                    let col = cmap.sample(normalize_scalar(mean_z, lo, hi));
                    tris.push(Tri3DMeta {
                        i: [a, b, c],
                        c: col.to_svg_rgb(),
                    });
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: true,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh { vertices, tris },
                });
            }
            _ => {}
        }
    }

    Ok(out)
}
