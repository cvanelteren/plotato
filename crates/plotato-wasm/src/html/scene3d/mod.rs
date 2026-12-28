//! 3D scene extraction for interactive HTML/WASM output (ticks, mesh decimation, series, globe).

mod globe;
mod series;

use super::payload::{HexColor, TickEntryMeta, Ticks3DMeta, Tri3DMeta};
use plotato_core::display_list::DisplayRect;
use plotato_core::scene3d::Frame3D;
use plotato_core::{AxesSpec, Camera3D};
use plotato_layout::AxesLayout;
use plotato_style::{Color, Theme};

pub(super) use globe::extract_globe_3d_scene;
pub(super) use series::extract_3d_series;

pub(super) fn make_frame_3d(ax: &AxesSpec, al: &AxesLayout, z_bounds: (f64, f64)) -> Frame3D {
    let pb = al.plot_box;
    let cam = match &ax.projection {
        plotato_core::AxesProjection::ThreeD(c)
        | plotato_core::AxesProjection::Globe3D { camera: c, .. } => c.clone(),
        _ => Camera3D::default(),
    };
    Frame3D::from_axes_spec(
        cam,
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax,
        al.x_bounds,
        al.y_bounds,
        z_bounds,
    )
}

pub(super) fn extract_ticks_3d(
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Ticks3DMeta {
    let frame = make_frame_3d(ax, al, z_bounds);
    let x = al
        .x_ticks
        .major
        .iter()
        .filter_map(|t| {
            let nx = frame.norm_x(t.value)?;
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
            let ny = frame.norm_y(t.value)?;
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
                    let nz = frame.norm_z(t.value)?;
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
        facecolor: HexColor::from_color(bg),
        edgecolor: HexColor::from_color(theme.axes_edgecolor),
        grid_color: HexColor::from_color(theme.grid_color),
        grid_alpha: theme.grid_alpha.max(0.08),
    }
}

pub(super) fn resolve_vmin_vmax(
    values: &[f64],
    vmin: Option<f64>,
    vmax: Option<f64>,
) -> (f64, f64) {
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

pub(super) fn normalize_scalar(v: f64, vmin: f64, vmax: f64) -> f64 {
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

pub(super) fn detect_regular_tri_grid(
    n_verts: usize,
    indices: &[[u32; 3]],
) -> Option<(usize, usize)> {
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

pub(super) fn decimate_mesh_vertex_cluster(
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
                c: HexColor::from_color(avg),
            });
        }

        if tris.len() <= max_tris || k <= 4 {
            return (new_verts, tris);
        }
        k = ((k as f64) * 0.75).floor().max(4.0) as u32;
    }
}
