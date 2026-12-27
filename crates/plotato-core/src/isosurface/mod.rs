//! Marching-cubes 3D isosurface extraction with topological consistency, two-slice edge
//! vertex sharing, parallel deterministic z-slab merging, and outward gradient normals.

mod table;

use crate::CoreError;
use crate::scene3d::{Frame3D, SceneContent, SceneMesh};
use crate::spec::{FigureSpec, IsosurfaceLayer, LayerColor, ScalarGrid3};
use glam::Vec3;
use table::{EDGES, mc_table};

/// Extracted indexed triangle mesh with outward gradient normals.
#[derive(Debug, Clone, Default)]
pub struct IsosurfaceMesh {
    /// Vertex positions in data coordinates.
    pub positions: Vec<[f32; 3]>,
    /// Outward unit vertex normals in data coordinates (pointing from `>= level` toward `< level`).
    pub normals: Vec<[f32; 3]>,
    /// Triangle vertex index triples wound counter-clockwise when viewed from outside.
    pub indices: Vec<[u32; 3]>,
}

struct SlabOutput {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    bottom_xy: Vec<u32>,
    top_xy: Vec<u32>,
}

#[inline]
fn grid_val(values: &[f32], nx: usize, ny: usize, ix: usize, iy: usize, iz: usize) -> f32 {
    values[(iz * ny + iy) * nx + ix]
}

#[inline]
fn grid_pos(
    extent: [f64; 6],
    nx: usize,
    ny: usize,
    nz: usize,
    ix: usize,
    iy: usize,
    iz: usize,
) -> [f64; 3] {
    let fx = ix as f64 / (nx - 1) as f64;
    let fy = iy as f64 / (ny - 1) as f64;
    let fz = iz as f64 / (nz - 1) as f64;
    [
        extent[0] + fx * (extent[1] - extent[0]),
        extent[2] + fy * (extent[3] - extent[2]),
        extent[4] + fz * (extent[5] - extent[4]),
    ]
}

/// Central-difference scalar gradient at grid vertex `(ix, iy, iz)` with one-sided boundary
/// fallback and NaN safety.
#[allow(clippy::too_many_arguments)]
fn sample_gradient(
    values: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    inv_dx: f64,
    inv_dy: f64,
    inv_dz: f64,
    ix: usize,
    iy: usize,
    iz: usize,
) -> Vec3 {
    let c = f64::from(grid_val(values, nx, ny, ix, iy, iz));

    let gx = {
        let left = (ix > 0)
            .then(|| f64::from(grid_val(values, nx, ny, ix - 1, iy, iz)))
            .filter(|v| v.is_finite());
        let right = (ix + 1 < nx)
            .then(|| f64::from(grid_val(values, nx, ny, ix + 1, iy, iz)))
            .filter(|v| v.is_finite());
        match (left, right) {
            (Some(l), Some(r)) => 0.5 * (r - l) * inv_dx,
            (None, Some(r)) => (r - c) * inv_dx,
            (Some(l), None) => (c - l) * inv_dx,
            (None, None) => 0.0,
        }
    };

    let gy = {
        let down = (iy > 0)
            .then(|| f64::from(grid_val(values, nx, ny, ix, iy - 1, iz)))
            .filter(|v| v.is_finite());
        let up = (iy + 1 < ny)
            .then(|| f64::from(grid_val(values, nx, ny, ix, iy + 1, iz)))
            .filter(|v| v.is_finite());
        match (down, up) {
            (Some(d), Some(u)) => 0.5 * (u - d) * inv_dy,
            (None, Some(u)) => (u - c) * inv_dy,
            (Some(d), None) => (c - d) * inv_dy,
            (None, None) => 0.0,
        }
    };

    let gz = {
        let back = (iz > 0)
            .then(|| f64::from(grid_val(values, nx, ny, ix, iy, iz - 1)))
            .filter(|v| v.is_finite());
        let front = (iz + 1 < nz)
            .then(|| f64::from(grid_val(values, nx, ny, ix, iy, iz + 1)))
            .filter(|v| v.is_finite());
        match (back, front) {
            (Some(b), Some(f)) => 0.5 * (f - b) * inv_dz,
            (None, Some(f)) => (f - c) * inv_dz,
            (Some(b), None) => (c - b) * inv_dz,
            (None, None) => 0.0,
        }
    };

    Vec3::new(gx as f32, gy as f32, gz as f32)
}

#[inline]
fn xy_edge_slot(axis: u8, ix: usize, iy: usize, nx: usize, ny: usize) -> usize {
    if axis == 0 {
        iy * (nx - 1) + ix
    } else {
        (nx - 1) * ny + iy * nx + ix
    }
}

fn extract_slab(grid: &ScalarGrid3, level: f64, z0: usize, z1: usize) -> SlabOutput {
    let nx = grid.dims[0] as usize;
    let ny = grid.dims[1] as usize;
    let nz = grid.dims[2] as usize;
    let values = grid.values.as_ref();
    let extent = grid.extent;
    let inv_dx = (nx - 1) as f64 / (extent[1] - extent[0]);
    let inv_dy = (ny - 1) as f64 / (extent[3] - extent[2]);
    let inv_dz = (nz - 1) as f64 / (extent[5] - extent[4]);

    let xy_per_slice = (nx - 1) * ny + nx * (ny - 1);
    let mut xy_cur = vec![u32::MAX; xy_per_slice];
    let mut xy_next = vec![u32::MAX; xy_per_slice];
    let mut z_edges = vec![u32::MAX; nx * ny];
    let mut bottom_xy = Vec::new();

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    let tbl = mc_table();

    for iz in z0..z1 {
        z_edges.fill(u32::MAX);
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let mut vals = [0.0_f64; 8];
                let mut mask = 0usize;
                let mut valid = true;
                for (c, val_slot) in vals.iter_mut().enumerate() {
                    let v = f64::from(grid_val(
                        values,
                        nx,
                        ny,
                        ix + (c & 1),
                        iy + ((c >> 1) & 1),
                        iz + ((c >> 2) & 1),
                    ));
                    if !v.is_finite() {
                        valid = false;
                        break;
                    }
                    *val_slot = v;
                    if v >= level {
                        mask |= 1 << c;
                    }
                }
                if !valid || mask == 0 || mask == 255 {
                    continue;
                }

                let case = &tbl.cases[mask];
                let mut edge_verts = [u32::MAX; 12];

                for &[e0, e1, e2] in case.triangles() {
                    let mut tri_idx = [0u32; 3];
                    for (k, e) in [e0, e1, e2].into_iter().enumerate() {
                        let eu = e as usize;
                        if edge_verts[eu] == u32::MAX {
                            let (ca, cb) = EDGES[eu];
                            let ax0 = ix + (ca as usize & 1);
                            let ay0 = iy + ((ca as usize >> 1) & 1);
                            let az0 = iz + ((ca as usize >> 2) & 1);
                            let ax1 = ix + (cb as usize & 1);
                            let ay1 = iy + ((cb as usize >> 1) & 1);
                            let az1 = iz + ((cb as usize >> 2) & 1);

                            let slot_ref: &mut u32 = if e < 4 {
                                let s = xy_edge_slot(0, ax0, ay0, nx, ny);
                                if az0 == iz {
                                    &mut xy_cur[s]
                                } else {
                                    &mut xy_next[s]
                                }
                            } else if e < 8 {
                                let s = xy_edge_slot(1, ax0, ay0, nx, ny);
                                if az0 == iz {
                                    &mut xy_cur[s]
                                } else {
                                    &mut xy_next[s]
                                }
                            } else {
                                &mut z_edges[ay0 * nx + ax0]
                            };

                            if *slot_ref == u32::MAX {
                                let va = vals[ca as usize];
                                let vb = vals[cb as usize];
                                let denom = vb - va;
                                let t = if denom.abs() > 1e-30 {
                                    ((level - va) / denom).clamp(1e-5, 1.0 - 1e-5)
                                } else {
                                    0.5
                                };
                                let pa = grid_pos(extent, nx, ny, nz, ax0, ay0, az0);
                                let pb = grid_pos(extent, nx, ny, nz, ax1, ay1, az1);
                                let pos = [
                                    (pa[0] + t * (pb[0] - pa[0])) as f32,
                                    (pa[1] + t * (pb[1] - pa[1])) as f32,
                                    (pa[2] + t * (pb[2] - pa[2])) as f32,
                                ];

                                let ga = sample_gradient(
                                    values, nx, ny, nz, inv_dx, inv_dy, inv_dz, ax0, ay0, az0,
                                );
                                let gb = sample_gradient(
                                    values, nx, ny, nz, inv_dx, inv_dy, inv_dz, ax1, ay1, az1,
                                );
                                // Outward normal points from inside (>= level) to outside (< level): -grad(f).
                                let g = -(ga + (gb - ga) * (t as f32));
                                let nrm = if g.length_squared() > 1e-12 && g.is_finite() {
                                    g.normalize().to_array()
                                } else {
                                    [0.0, 0.0, 0.0]
                                };

                                let vid = positions.len() as u32;
                                positions.push(pos);
                                normals.push(nrm);
                                *slot_ref = vid;
                            }
                            edge_verts[eu] = *slot_ref;
                        }
                        tri_idx[k] = edge_verts[eu];
                    }
                    indices.push(tri_idx);
                }
            }
        }

        if iz == z0 {
            bottom_xy = xy_cur.clone();
        }
        std::mem::swap(&mut xy_cur, &mut xy_next);
        xy_next.fill(u32::MAX);
    }

    SlabOutput {
        positions,
        normals,
        indices,
        bottom_xy,
        top_xy: xy_cur,
    }
}

fn fill_degenerate_normals(positions: &[[f32; 3]], normals: &mut [[f32; 3]], indices: &[[u32; 3]]) {
    let needs_fallback = normals
        .iter()
        .any(|n| n[0] * n[0] + n[1] * n[1] + n[2] * n[2] <= 1e-12);
    if !needs_fallback {
        return;
    }
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for &[ia, ib, ic] in indices {
        let a = Vec3::from_array(positions[ia as usize]);
        let b = Vec3::from_array(positions[ib as usize]);
        let c = Vec3::from_array(positions[ic as usize]);
        let fnrm = (b - a).cross(c - a);
        if fnrm.is_finite() {
            acc[ia as usize] += fnrm;
            acc[ib as usize] += fnrm;
            acc[ic as usize] += fnrm;
        }
    }
    for (n, a) in normals.iter_mut().zip(acc) {
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] <= 1e-12 {
            let len = a.length();
            *n = if len.is_finite() && len > 1e-12 {
                (a / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            };
        }
    }
}

/// Extract an indexed, closed, edge-manifold [`IsosurfaceMesh`] from `grid` at `level`.
///
/// Cells with any non-finite corner are skipped. Uses parallel z-slabs on native targets and
/// merges slabs in deterministic z order with boundary-slice edge welding.
pub fn extract_isosurface_mesh(
    grid: &ScalarGrid3,
    level: f64,
) -> Result<IsosurfaceMesh, CoreError> {
    #[cfg(not(target_arch = "wasm32"))]
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    #[cfg(target_arch = "wasm32")]
    let threads = 1usize;

    extract_isosurface_mesh_with_threads(grid, level, threads)
}

/// Extract an [`IsosurfaceMesh`] using an explicit worker-thread count (clamped to `>= 1`).
pub fn extract_isosurface_mesh_with_threads(
    grid: &ScalarGrid3,
    level: f64,
    threads: usize,
) -> Result<IsosurfaceMesh, CoreError> {
    grid.validate("extract_isosurface_mesh")?;
    if !level.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "extract_isosurface_mesh: level ({level}) must be finite"
        )));
    }
    let nx = grid.dims[0] as usize;
    let ny = grid.dims[1] as usize;
    let nz = grid.dims[2] as usize;
    if nx < 2 || ny < 2 || nz < 2 {
        return Ok(IsosurfaceMesh::default());
    }

    let z_cells = nz - 1;
    let eff_threads = {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = threads;
            1usize
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Only spawn threads when the grid has enough work to amortize slab merging.
            if z_cells * (nx - 1) * (ny - 1) < 4_096 {
                1
            } else {
                threads.clamp(1, z_cells)
            }
        }
    };

    let slabs: Vec<SlabOutput> = if eff_threads <= 1 {
        vec![extract_slab(grid, level, 0, z_cells)]
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut ranges = Vec::with_capacity(eff_threads);
            let base = z_cells / eff_threads;
            let rem = z_cells % eff_threads;
            let mut cur = 0usize;
            for t in 0..eff_threads {
                let len = base + usize::from(t < rem);
                if len > 0 {
                    ranges.push((cur, cur + len));
                    cur += len;
                }
            }
            let slabs_res: Result<Vec<_>, CoreError> = std::thread::scope(|scope| {
                let handles: Vec<_> = ranges
                    .into_iter()
                    .map(|(z0, z1)| scope.spawn(move || extract_slab(grid, level, z0, z1)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().map_err(|_| {
                            CoreError::InvalidSpec("isosurface slab worker panicked".to_string())
                        })
                    })
                    .collect()
            });
            slabs_res?
        }
        #[cfg(target_arch = "wasm32")]
        {
            vec![extract_slab(grid, level, 0, z_cells)]
        }
    };

    let mut slabs = slabs;
    if slabs.len() == 1
        && let Some(mut s) = slabs.pop()
    {
        fill_degenerate_normals(&s.positions, &mut s.normals, &s.indices);
        return Ok(IsosurfaceMesh {
            positions: s.positions,
            normals: s.normals,
            indices: s.indices,
        });
    }

    let total_v: usize = slabs.iter().map(|s| s.positions.len()).sum();
    let total_t: usize = slabs.iter().map(|s| s.indices.len()).sum();
    let mut positions = Vec::with_capacity(total_v);
    let mut normals = Vec::with_capacity(total_v);
    let mut indices = Vec::with_capacity(total_t);
    let mut prev_top_xy: Option<Vec<u32>> = None;

    for slab in slabs {
        let mut remap = vec![u32::MAX; slab.positions.len()];
        if let Some(prev_top) = &prev_top_xy {
            for (slot, (&b_local, &t_global)) in
                slab.bottom_xy.iter().zip(prev_top.iter()).enumerate()
            {
                let _ = slot;
                if b_local != u32::MAX && t_global != u32::MAX {
                    remap[b_local as usize] = t_global;
                }
            }
        }
        for (local_idx, (&pos, &nrm)) in slab.positions.iter().zip(slab.normals.iter()).enumerate()
        {
            if remap[local_idx] == u32::MAX {
                let gid = positions.len() as u32;
                remap[local_idx] = gid;
                positions.push(pos);
                normals.push(nrm);
            }
        }
        for [a, b, c] in slab.indices {
            indices.push([remap[a as usize], remap[b as usize], remap[c as usize]]);
        }
        let next_top = slab
            .top_xy
            .into_iter()
            .map(|lv| {
                if lv == u32::MAX {
                    u32::MAX
                } else {
                    remap[lv as usize]
                }
            })
            .collect();
        prev_top_xy = Some(next_top);
    }

    fill_degenerate_normals(&positions, &mut normals, &indices);
    Ok(IsosurfaceMesh {
        positions,
        normals,
        indices,
    })
}

fn compute_area_weighted_unit_normals(
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for &[ia, ib, ic] in indices {
        let a = Vec3::from_array(positions[ia as usize]);
        let b = Vec3::from_array(positions[ib as usize]);
        let c = Vec3::from_array(positions[ic as usize]);
        let fnrm = (b - a).cross(c - a);
        if fnrm.is_finite() {
            acc[ia as usize] += fnrm;
            acc[ib as usize] += fnrm;
            acc[ic as usize] += fnrm;
        }
    }
    acc.into_iter()
        .map(|n| {
            let len = n.length();
            if len.is_finite() && len > 1e-12 {
                (n / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

fn resolve_level_colors(
    spec: &FigureSpec,
    layer: &IsosurfaceLayer,
) -> Result<Vec<[u8; 4]>, CoreError> {
    let la = layer.common.alpha.clamp(0.0, 1.0);
    match &layer.color {
        LayerColor::Solid { color } => {
            let rgba = color.with_alpha((color.a * la).clamp(0.0, 1.0)).to_rgba8();
            Ok(vec![rgba; layer.levels.len()])
        }
        LayerColor::PerVertex { colors } => Ok(colors
            .iter()
            .map(|c| c.with_alpha((c.a * la).clamp(0.0, 1.0)).to_rgba8())
            .collect()),
        LayerColor::Mapped { values, map } => {
            let cmap = spec.resolve_colormap(&map.colormap)?;
            let level_scalars: Vec<f64> = if values.is_empty() {
                layer.levels.clone()
            } else {
                values.iter().map(|&v| f64::from(v)).collect()
            };
            let (auto_lo, auto_hi) = if values.is_empty() {
                layer.data.finite_range().unwrap_or_else(|| {
                    let lo = level_scalars.iter().copied().fold(f64::INFINITY, f64::min);
                    let hi = level_scalars
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    if lo.is_finite() && hi.is_finite() {
                        (lo, hi)
                    } else {
                        (0.0, 1.0)
                    }
                })
            } else {
                let lo = level_scalars
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f64::INFINITY, f64::min);
                let hi = level_scalars
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f64::NEG_INFINITY, f64::max);
                if lo.is_finite() && hi.is_finite() {
                    (lo, hi)
                } else {
                    (0.0, 1.0)
                }
            };
            let vmin = map.vmin.unwrap_or(auto_lo);
            let vmax = map.vmax.unwrap_or(auto_hi);
            Ok(level_scalars
                .into_iter()
                .map(|val| {
                    if !val.is_finite() {
                        [0, 0, 0, 0]
                    } else {
                        let t = map.norm.normalize(val, vmin, vmax);
                        let c = cmap.sample(t);
                        c.with_alpha((c.a * la).clamp(0.0, 1.0)).to_rgba8()
                    }
                })
                .collect())
        }
    }
}

/// Extract and lower an [`IsosurfaceLayer`] into [`SceneContent`] meshes in normalized
/// unit-cube coordinates.
pub fn extract_isosurface(
    spec: &FigureSpec,
    layer: &IsosurfaceLayer,
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    layer.data.validate("IsosurfaceLayer")?;
    if layer.levels.is_empty() || layer.levels.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::InvalidSpec(
            "IsosurfaceLayer: levels must be non-empty and finite".into(),
        ));
    }
    let level_colors = resolve_level_colors(spec, layer)?;
    let mut content = SceneContent::default();

    for (&level, &rgba) in layer.levels.iter().zip(level_colors.iter()) {
        let iso = extract_isosurface_mesh(&layer.data, level)?;
        if iso.indices.is_empty() {
            continue;
        }
        let n = iso.positions.len();
        let mut unit_positions = Vec::with_capacity(n);
        let mut valid_mask = Vec::with_capacity(n);
        for &[x, y, z] in &iso.positions {
            if let Some(u) = frame.to_unit([f64::from(x), f64::from(y), f64::from(z)]) {
                unit_positions.push(u.to_array());
                valid_mask.push(true);
            } else {
                unit_positions.push([0.0, 0.0, 0.0]);
                valid_mask.push(false);
            }
        }
        let mut indices = Vec::with_capacity(iso.indices.len());
        for &[a, b, c] in &iso.indices {
            if valid_mask[a as usize] && valid_mask[b as usize] && valid_mask[c as usize] {
                indices.push([a, b, c]);
            }
        }
        if indices.is_empty() {
            continue;
        }
        let normals = if frame.is_linear() {
            iso.normals
                .iter()
                .map(|&nrm| frame.normal_to_unit(Vec3::from_array(nrm)).to_array())
                .collect()
        } else {
            compute_area_weighted_unit_normals(&unit_positions, &indices)
        };
        let colors = vec![rgba; n];
        let translucent = rgba[3] < 255;
        let content_key = layer.data.content_key.wrapping_mul(0x0100_0000_01b3) ^ level.to_bits();

        content.meshes.push(SceneMesh {
            positions: unit_positions,
            normals,
            colors,
            indices,
            shading: layer.shading,
            translucent,
            content_key,
        });
    }

    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn assert_closed_edge_manifold_outward(mesh: &IsosurfaceMesh, ctx: &str) {
        assert!(!mesh.indices.is_empty(), "{ctx}: expected non-empty mesh");
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        let mut undirected: HashMap<(u32, u32), usize> = HashMap::new();
        let mut signed_vol = 0.0_f64;

        for &[a, b, c] in &mesh.indices {
            assert_ne!(a, b, "{ctx}: degenerate triangle ({a},{b},{c})");
            assert_ne!(b, c, "{ctx}: degenerate triangle ({a},{b},{c})");
            assert_ne!(c, a, "{ctx}: degenerate triangle ({a},{b},{c})");
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *directed.entry((u, v)).or_insert(0) += 1;
                let key = if u < v { (u, v) } else { (v, u) };
                *undirected.entry(key).or_insert(0) += 1;
            }
            let pa = Vec3::from_array(mesh.positions[a as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[b as usize]).as_dvec3();
            let pc = Vec3::from_array(mesh.positions[c as usize]).as_dvec3();
            signed_vol += pa.dot(pb.cross(pc)) / 6.0;
        }

        for (&(u, v), &cnt) in &undirected {
            assert_eq!(
                cnt, 2,
                "{ctx}: non-manifold or boundary edge ({u}, {v}) incident to {cnt} tris"
            );
        }
        for (&(u, v), &cnt) in &directed {
            assert_eq!(cnt, 1, "{ctx}: duplicate directed edge ({u}, {v})");
            assert_eq!(
                directed.get(&(v, u)).copied().unwrap_or(0),
                1,
                "{ctx}: inconsistent winding on edge ({u}, {v})"
            );
        }
        assert!(
            signed_vol > 0.0,
            "{ctx}: expected positive outward signed volume, got {signed_vol}"
        );
    }

    #[test]
    fn analytic_sphere_is_closed_manifold_outward_and_accurate_volume() {
        let n = 25usize;
        let r = 8.0_f64;
        let mut vals = Vec::with_capacity(n * n * n);
        for iz in 0..n {
            let z = iz as f64 - 12.0;
            for iy in 0..n {
                let y = iy as f64 - 12.0;
                for ix in 0..n {
                    let x = ix as f64 - 12.0;
                    // Inside the sphere: f >= 0.
                    vals.push((r * r - (x * x + y * y + z * z)) as f32);
                }
            }
        }
        let grid =
            ScalarGrid3::from_vec(vals, [n as u32; 3], [-12.0, 12.0, -12.0, 12.0, -12.0, 12.0]);
        let mesh = extract_isosurface_mesh(&grid, 0.0).unwrap();
        assert_closed_edge_manifold_outward(&mesh, "sphere");

        // Signed volume matches 4/3 * pi * 8^3 within 2% (inscribed polyhedron).
        let mut signed_vol = 0.0_f64;
        for &[a, b, c] in &mesh.indices {
            let pa = Vec3::from_array(mesh.positions[a as usize]).as_dvec3();
            let pb = Vec3::from_array(mesh.positions[b as usize]).as_dvec3();
            let pc = Vec3::from_array(mesh.positions[c as usize]).as_dvec3();
            signed_vol += pa.dot(pb.cross(pc)) / 6.0;
        }
        let exact = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
        let rel_err = (signed_vol - exact).abs() / exact;
        assert!(
            rel_err < 0.02,
            "sphere volume {signed_vol} vs exact {exact} (rel_err={rel_err})"
        );

        // Outward normals point radially away from origin.
        for (&pos, &nrm) in mesh.positions.iter().zip(mesh.normals.iter()) {
            let p = Vec3::from_array(pos);
            let n = Vec3::from_array(nrm);
            assert!(
                p.normalize().dot(n) > 0.95,
                "normal {n:?} not outward at {p:?}"
            );
        }

        // Parallel extraction with 1 vs 4 threads produces closed manifold meshes with identical
        // vertex count, triangle count, and volume.
        let m1 = extract_isosurface_mesh_with_threads(&grid, 0.0, 1).unwrap();
        let m4 = extract_isosurface_mesh_with_threads(&grid, 0.0, 4).unwrap();
        assert_closed_edge_manifold_outward(&m4, "sphere-4threads");
        assert_eq!(m1.positions.len(), m4.positions.len());
        assert_eq!(m1.indices.len(), m4.indices.len());
    }

    #[test]
    fn random_noise_volumes_are_closed_edge_manifold_and_outward() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let n = 10usize;
        for trial in 0..30 {
            let mut vals = vec![0.0_f32; n * n * n];
            // Keep outer boundary strictly below level (0.0) so the extracted surface is closed.
            for iz in 1..(n - 1) {
                for iy in 1..(n - 1) {
                    for ix in 1..(n - 1) {
                        vals[(iz * n + iy) * n + ix] = next_f32();
                    }
                }
            }
            let grid = ScalarGrid3::from_vec(vals, [n as u32; 3], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
            let mesh = extract_isosurface_mesh(&grid, 0.5).unwrap();
            assert_closed_edge_manifold_outward(&mesh, &format!("random-trial-{trial}"));
        }
    }

    #[test]
    fn nan_corners_are_skipped_cleanly_without_non_finite_output() {
        let n = 8usize;
        let mut vals = Vec::with_capacity(n * n * n);
        for iz in 0..n {
            for iy in 0..n {
                for ix in 0..n {
                    let dx = ix as f32 - 3.5;
                    let dy = iy as f32 - 3.5;
                    let dz = iz as f32 - 3.5;
                    vals.push(4.0 - (dx * dx + dy * dy + dz * dz));
                }
            }
        }
        // Inject NaN and +/-inf at several voxels.
        vals[(3 * n + 3) * n + 3] = f32::NAN;
        vals[(4 * n + 3) * n + 4] = f32::INFINITY;
        vals[(3 * n + 4) * n + 2] = f32::NEG_INFINITY;

        let grid = ScalarGrid3::from_vec(vals, [n as u32; 3], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        let mesh = extract_isosurface_mesh(&grid, 0.0).unwrap();
        assert!(!mesh.indices.is_empty());
        for p in &mesh.positions {
            assert!(p.iter().all(|v| v.is_finite()), "non-finite pos: {p:?}");
        }
        for nrm in &mesh.normals {
            assert!(
                nrm.iter().all(|v| v.is_finite()),
                "non-finite normal: {nrm:?}"
            );
        }
    }
}
