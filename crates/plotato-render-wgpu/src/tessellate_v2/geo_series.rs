//! Geographic series tessellation: quadmesh, contour, barbs, streamplot, fill, tri*, hexbin.

use std::collections::HashSet;

use plotato_core::{
    ColorNorm, ColorbarExtend, FigureSpec, GeoProjection, compute_contours, compute_hexbin,
    compute_streamlines, compute_tricontours, delaunay_triangulate,
};
use plotato_geo::{
    lonlat_to_sphere3d, project_curvilinear_quad, project_lonlat_shifted,
    project_polyline_lonlat_shifted, project_spherical_cell, projection_bounds,
};
use plotato_style::{Color, HatchPattern, LineStyle, Theme};

use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, clip_tri_to_band_stack, color_to_arr, resolve_cmap,
    resolve_vmin_vmax,
};
use crate::tessellate_v3::{orthographic_clip_polyline, push_hatch_polygon, resolve_hatch_color};

use super::cartesian::{push_circle_outline, push_polygon_ear_clip};

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_quadmesh(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    flip_y: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if nrows == 0 || ncols == 0 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let nc1 = ncols + 1;
    let nr1 = nrows + 1;
    let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
    let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
    if !is_1d && !is_2d {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.45);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    let (bxmin, bxmax, bymin, bymax) = projection_bounds(projection);
    let jump_x = 0.45 * (bxmax - bxmin).abs().max(1e-9);
    let jump_y = 0.45 * (bymax - bymin).abs().max(1e-9);

    let max_dim = 360usize;
    let step_r = (nrows / max_dim).max(1);
    let mut r_edges_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    r_edges_idx.push(nrows);

    let sr = r_edges_idx.len();
    let mut emit_quad = |val: f64, [p0, p1, p2, p3]: [[f64; 2]; 4]| {
        let (Some(s00), Some(s10), Some(s11), Some(s01)) = (
            mapper.map_point(p0[0], p0[1]),
            mapper.map_point(p1[0], p1[1]),
            mapper.map_point(p2[0], p2[1]),
            mapper.map_point(p3[0], p3[1]),
        ) else {
            return;
        };
        let col = color_to_arr(cmap.sample(norm.normalize(val, lo, hi)), eff_alpha);
        b2.push_quad(s00, s10, s11, s01, col);
        if let Some(ec) = active_ec {
            let ecol = color_to_arr(ec, eff_alpha);
            b2.push_solid_polyline(&[s00, s10, s11, s01, s00], eff_lw, ecol);
        }
    };

    if is_1d {
        let no_jump = |a: [f64; 2], b: [f64; 2]| {
            (a[0] - b[0]).abs() <= jump_x && (a[1] - b[1]).abs() <= jump_y
        };
        let all_strips =
            plotato_geo::prepare_geo_quadmesh_strips(x_edges, ncols, projection, center_lon);
        let step_s = (all_strips.len() / max_dim).max(1);
        let strips: Vec<plotato_geo::QuadLonStrip> = if step_s == 1 {
            all_strips
        } else {
            let mut downsampled = Vec::with_capacity(max_dim + 4);
            let mut i = 0usize;
            while i < all_strips.len() {
                let mut end = (i + step_s - 1).min(all_strips.len() - 1);
                // Never merge across a cut-meridian jump (where strip lon jumps backwards).
                for k in (i + 1)..=end {
                    if (all_strips[k].lon0 - all_strips[k - 1].lon1).abs() > 1e-3 {
                        end = k - 1;
                        break;
                    }
                }
                let mid = i + (end - i) / 2;
                downsampled.push(plotato_geo::QuadLonStrip {
                    lon0: all_strips[i].lon0,
                    lon1: all_strips[end].lon1,
                    src_col: all_strips[mid].src_col,
                });
                i = end + 1;
            }
            downsampled
        };

        for ri in 0..(sr - 1) {
            let r0 = r_edges_idx[ri];
            let r1 = r_edges_idx[ri + 1];
            let lat0 = y_edges[r0];
            let lat1 = y_edges[r1];
            if !lat0.is_finite() || !lat1.is_finite() {
                continue;
            }
            let r_mid_raw = r0 + (r1 - r0) / 2;
            let r_mid = if flip_y {
                nrows - 1 - r_mid_raw.min(nrows - 1)
            } else {
                r_mid_raw.min(nrows - 1)
            };
            for strip in &strips {
                let val = z[r_mid * ncols + strip.src_col];
                if !val.is_finite() {
                    continue;
                }
                let (Some(m00), Some(m10), Some(m11), Some(m01)) = (
                    project_lonlat_shifted(strip.lon0, lat0, projection, center_lon),
                    project_lonlat_shifted(strip.lon1, lat0, projection, center_lon),
                    project_lonlat_shifted(strip.lon1, lat1, projection, center_lon),
                    project_lonlat_shifted(strip.lon0, lat1, projection, center_lon),
                ) else {
                    continue;
                };
                if !no_jump(m00, m10)
                    || !no_jump(m10, m11)
                    || !no_jump(m11, m01)
                    || !no_jump(m01, m00)
                {
                    continue;
                }
                emit_quad(val, [m00, m10, m11, m01]);
            }
        }
    } else {
        let step_c = (ncols / max_dim).max(1);
        let mut c_edges_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
        c_edges_idx.push(ncols);
        let sc = c_edges_idx.len();
        let corner_ll = |r_edge: usize, c_edge: usize| -> (f64, f64) {
            let idx = r_edge * nc1 + c_edge;
            (x_edges[idx], y_edges[idx])
        };
        for ri in 0..(sr - 1) {
            let r0 = r_edges_idx[ri];
            let r1 = r_edges_idx[ri + 1];
            let r_mid_raw = r0 + (r1 - r0) / 2;
            let r_mid = if flip_y {
                nrows - 1 - r_mid_raw.min(nrows - 1)
            } else {
                r_mid_raw.min(nrows - 1)
            };
            for ci in 0..(sc - 1) {
                let c0 = c_edges_idx[ci];
                let c1 = c_edges_idx[ci + 1];
                let c_mid = (c0 + (c1 - c0) / 2).min(ncols - 1);
                let val = z[r_mid * ncols + c_mid];
                if !val.is_finite() {
                    continue;
                }
                let corners = [
                    corner_ll(r0, c0),
                    corner_ll(r0, c1),
                    corner_ll(r1, c1),
                    corner_ll(r1, c0),
                ];
                let Some(quad) =
                    project_curvilinear_quad(corners, projection, center_lon, jump_x, jump_y)
                else {
                    continue;
                };
                emit_quad(val, quad);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_mesh(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lons: &[f64],
    lats: &[f64],
    cell_offsets: &[usize],
    values: &[f64],
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if values.is_empty() || cell_offsets.len() != values.len() + 1 || lons.len() != lats.len() {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(values, vmin, vmax);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    let (bxmin, bxmax, bymin, bymax) = projection_bounds(projection);
    let jump_x = 0.45 * (bxmax - bxmin).abs().max(1e-9);
    let jump_y = 0.45 * (bymax - bymin).abs().max(1e-9);

    for (ci, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let start = cell_offsets[ci];
        let end = cell_offsets[ci + 1];
        if end < start + 3 || end > lons.len() {
            continue;
        }
        let rings = project_spherical_cell(
            &lons[start..end],
            &lats[start..end],
            projection,
            center_lon,
            jump_x,
            jump_y,
        );
        if rings.is_empty() {
            continue;
        }
        let col = color_to_arr(cmap.sample(norm.normalize(val, lo, hi)), eff_alpha);
        for ring in rings {
            let pts: Vec<(f64, f64)> = ring
                .iter()
                .filter_map(|&[px, py]| mapper.map_point(px, py))
                .collect();
            if pts.len() < 3 {
                continue;
            }
            push_polygon_ear_clip(b2, &pts, col);
            if let Some(ec) = active_ec {
                let ecol = color_to_arr(ec, eff_alpha);
                let mut closed = Vec::with_capacity(pts.len() + 1);
                closed.extend_from_slice(&pts);
                closed.push(pts[0]);
                b2.push_solid_polyline(&closed, eff_lw, ecol);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_contour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    fast_lod: bool,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return;
    }
    let rectilinear_bands = if is_1d {
        Some(plotato_geo::prepare_geo_grid_1d(
            x, y, z, nrows, ncols, projection, center_lon,
        ))
    } else if let Some((x1, y1)) = plotato_geo::try_extract_rectilinear_1d(x, y, nrows, ncols) {
        Some(plotato_geo::prepare_geo_grid_1d(
            &x1, &y1, z, nrows, ncols, projection, center_lon,
        ))
    } else {
        None
    };
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);
    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let span = if (zmax - zmin).abs() < 1e-15 {
            1.0
        } else {
            zmax - zmin
        };
        resolved = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
    }
    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_bands = resolved.len().saturating_sub(1);
        if n_bands == 0 {
            return;
        }
        let first_level = resolved[0];
        let last_level = resolved[n_bands];
        let span_pad = (zmax - zmin)
            .abs()
            .max((last_level - first_level).abs())
            .max(1.0)
            * 1e3
            + 1e6;
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let lo_sentinel = zmin.min(first_level) - span_pad;
        let hi_sentinel = zmax.max(last_level) + span_pad;
        let under_col = color_to_arr(cmap.sample(0.0), eff_alpha);
        let over_col = color_to_arr(cmap.sample(1.0), eff_alpha);
        let has_under = extend_min && zmin < first_level && under_col[3] > 0.0;
        let has_over = extend_max && zmax > last_level && over_col[3] > 0.0;

        let band_colors: Vec<[f32; 4]> = (0..n_bands)
            .map(|b| {
                let mid = 0.5 * (resolved[b] + resolved[b + 1]);
                color_to_arr(cmap.sample(norm.normalize(mid, lo, hi)), eff_alpha)
            })
            .collect();

        let max_dim = if fast_lod { 120usize } else { 220usize };
        let (bxmin, bxmax, bymin, bymax) = projection_bounds(projection);
        let jump_x = 0.45 * (bxmax - bxmin).abs().max(1e-9);
        let jump_y = 0.45 * (bymax - bymin).abs().max(1e-9);
        let no_jump = |a: [f64; 2], b: [f64; 2]| -> bool {
            (a[0] - b[0]).abs() <= jump_x && (a[1] - b[1]).abs() <= jump_y
        };

        let mut emit_filled = |gx: &[f64],
                               gy: &[f64],
                               gz: &[f64],
                               g_rows: usize,
                               g_cols: usize,
                               g_is_1d: bool| {
            let step_r = (g_rows / max_dim).max(1);
            let step_c = (g_cols / max_dim).max(1);
            let mut row_idx: Vec<usize> = (0..g_rows).step_by(step_r).collect();
            if *row_idx.last().unwrap_or(&0) != g_rows - 1 {
                row_idx.push(g_rows - 1);
            }
            let mut col_idx: Vec<usize> = (0..g_cols).step_by(step_c).collect();
            if *col_idx.last().unwrap_or(&0) != g_cols - 1 {
                col_idx.push(g_cols - 1);
            }
            let sr = row_idx.len();
            let sc = col_idx.len();

            let mut grid: Vec<Option<([f64; 2], [f64; 2], f64)>> = Vec::with_capacity(sr * sc);
            for &r in &row_idx {
                for &c in &col_idx {
                    let idx = r * g_cols + c;
                    let v = gz[idx];
                    let (lon, lat) = if g_is_1d {
                        (gx[c], gy[r])
                    } else {
                        (gx[idx], gy[idx])
                    };
                    if v.is_finite()
                        && lon.is_finite()
                        && lat.is_finite()
                        && let Some([mx, my]) =
                            project_lonlat_shifted(lon, lat, projection, center_lon)
                        && let Some((sx, sy)) = mapper.map_point(mx, my)
                    {
                        grid.push(Some(([mx, my], [sx, sy], v)));
                    } else {
                        grid.push(None);
                    }
                }
            }

            let mut poly_pts = [(0.0_f64, 0.0_f64); 8];
            for r in 0..(sr - 1) {
                for c in 0..(sc - 1) {
                    let (
                        Some((m0, p0, v0)),
                        Some((m1, p1, v1)),
                        Some((m2, p2, v2)),
                        Some((m3, p3, v3)),
                    ) = (
                        grid[r * sc + c],
                        grid[r * sc + (c + 1)],
                        grid[(r + 1) * sc + (c + 1)],
                        grid[(r + 1) * sc + c],
                    )
                    else {
                        continue;
                    };
                    if !no_jump(m0, m1) || !no_jump(m1, m2) || !no_jump(m2, m3) || !no_jump(m3, m0)
                    {
                        continue;
                    }
                    let tris = [
                        [(p0, v0), (p1, v1), (p2, v2)],
                        [(p0, v0), (p2, v2), (p3, v3)],
                    ];
                    for tri in &tris {
                        let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                        let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                        if has_under && tmin < first_level {
                            let count = clip_tri_to_band_stack(
                                tri,
                                lo_sentinel,
                                first_level,
                                &mut poly_pts,
                            );
                            if count >= 3 {
                                b2.push_convex_poly(&poly_pts[..count], under_col);
                            }
                        }
                        for (b, &col) in band_colors.iter().enumerate() {
                            if col[3] <= 0.0 {
                                continue;
                            }
                            let blo = resolved[b];
                            let bhi = resolved[b + 1];
                            if tmax < blo || tmin > bhi {
                                continue;
                            }
                            let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_pts);
                            if count >= 3 {
                                b2.push_convex_poly(&poly_pts[..count], col);
                            }
                        }
                        if has_over && tmax > last_level {
                            let count =
                                clip_tri_to_band_stack(tri, last_level, hi_sentinel, &mut poly_pts);
                            if count >= 3 {
                                b2.push_convex_poly(&poly_pts[..count], over_col);
                            }
                        }
                    }
                }
            }
        };

        if let Some(ref grid_bands) = rectilinear_bands {
            for gb in grid_bands {
                emit_filled(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols, true);
            }
        } else {
            emit_filled(x, y, z, nrows, ncols, is_1d);
        }
    } else {
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let mut emit_lines = |gx: &[f64], gy: &[f64], gz: &[f64], gr: usize, gc: usize| {
            let contours = compute_contours(gx, gy, gz, gr, gc, &resolved);
            for cl in contours {
                let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), eff_alpha);
                if col[3] <= 0.0 {
                    continue;
                }
                for poly in &cl.polylines {
                    let ll: Vec<(f64, f64)> = poly.iter().map(|&[a, b]| (a, b)).collect();
                    let segs = match projection {
                        GeoProjection::Orthographic {
                            center_lon: ortho_clon,
                            center_lat: ortho_clat,
                        } => crate::tessellate_v3::orthographic_clip_polyline(
                            &ll, ortho_clon, ortho_clat,
                        ),
                        _ => project_polyline_lonlat_shifted(&ll, projection, center_lon),
                    };
                    for seg in segs {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            b2.push_solid_polyline(&pts, lw, col);
                        }
                    }
                }
            }
        };
        if let Some(ref grid_bands) = rectilinear_bands {
            for gb in grid_bands {
                emit_lines(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols);
            }
        } else {
            emit_lines(x, y, z, nrows, ncols);
        }
    }
}

#[inline]
fn geo_local_tangent(
    lon: f64,
    lat: f64,
    sx: f64,
    sy: f64,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> ((f64, f64), (f64, f64)) {
    let eps = 0.05;
    let dl = if lon + eps > 180.0 { -eps } else { eps };
    let da = if lat + eps > 89.5 { -eps } else { eps };
    let ex_dir = project_lonlat_shifted(lon + dl, lat, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = dl.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((1.0, 0.0));
    let ny_dir = project_lonlat_shifted(lon, lat + da, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = da.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((0.0, -1.0));
    (ex_dir, ny_dir)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_barbs(
    b2: &mut MeshBuilder2D,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }
    let len_pt = if length_pt.is_finite() {
        length_pt.max(6.0)
    } else {
        15.0
    };
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        0.8
    };

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((px, py)) = mapper.map_point(p0x, p0y) else {
            continue;
        };

        let speed = u[i].hypot(v[i]);
        if !speed.is_finite() {
            continue;
        }
        let units = (speed / 5.0).round().clamp(0.0, 200.0) as usize;

        if units == 0 {
            let r = (len_pt * 0.16).clamp(1.8, 3.5);
            push_circle_outline(b2, px, py, r, 24, lw, col);
            continue;
        }

        let (ex_dir, ny_dir) =
            geo_local_tangent(lon[i], lat[i], px, py, projection, center_lon, mapper);
        let wx = u[i] * ex_dir.0 + v[i] * ny_dir.0;
        let wy = u[i] * ex_dir.1 + v[i] * ny_dir.1;
        let wlen = wx.hypot(wy);
        if wlen < 1e-12 || !wlen.is_finite() {
            continue;
        }
        let dx = wx / wlen;
        let dy = wy / wlen;
        // Shaft extends from station into the wind (-dx, -dy); barbs sit on the left of wind.
        let sx = -dx;
        let sy = -dy;
        let bx_dir = dy;
        let by_dir = -dx;

        let tip_x = px + sx * len_pt;
        let tip_y = py + sy * len_pt;
        b2.push_line_segment(px, py, tip_x, tip_y, lw, col);

        let n50 = units / 10;
        let rem = units % 10;
        let n10 = rem / 2;
        let n5 = rem % 2;

        let barb_len = len_pt * 0.40;
        let slant = len_pt * 0.14;
        let total_weight = n50 as f64 * 1.6 + (n10 + n5) as f64;
        let unit_step = if total_weight > 0.0 {
            (len_pt * 0.14).min((len_pt * 0.76) / total_weight)
        } else {
            len_pt * 0.14
        };

        let mut cursor = len_pt;
        for _ in 0..n50 {
            let pos2 = (cursor - 1.3 * unit_step).max(0.0);
            let b1x = px + sx * cursor;
            let b1y = py + sy * cursor;
            let b2x = px + sx * pos2;
            let b2y = py + sy * pos2;
            let apx = b1x + sx * slant + bx_dir * barb_len;
            let apy = b1y + sy * slant + by_dir * barb_len;
            b2.push_convex_poly(&[(b1x, b1y), (b2x, b2y), (apx, apy)], col);
            cursor = (pos2 - 0.3 * unit_step).max(0.0);
        }

        for _ in 0..n10 {
            let bx = px + sx * cursor;
            let by = py + sy * cursor;
            let fx = bx + sx * slant + bx_dir * barb_len;
            let fy = by + sy * slant + by_dir * barb_len;
            b2.push_line_segment(bx, by, fx, fy, lw, col);
            cursor = (cursor - unit_step).max(0.0);
        }

        if n5 == 1 {
            let pos = if n50 == 0 && n10 == 0 {
                0.82 * len_pt
            } else {
                cursor
            };
            let bx = px + sx * pos;
            let by = py + sy * pos;
            let fx = bx + sx * (0.5 * slant) + bx_dir * (0.5 * barb_len);
            let fy = by + sy * (0.5 * slant) + by_dir * (0.5 * barb_len);
            b2.push_line_segment(bx, by, fx, fy, lw, col);
        }
    }
}

fn project_geo_polyline_with_speeds(
    pts: &[[f64; 2]],
    speeds: &[f64],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<([f64; 2], f64)>> {
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        if !ortho_lon.is_finite() || !ortho_lat.is_finite() {
            return Vec::new();
        }
        let lon0 = ortho_lon.to_radians();
        let lat0 = ortho_lat.clamp(-90.0, 90.0).to_radians();
        let view_dir = [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()];
        let east = [-lon0.sin(), lon0.cos(), 0.0];
        let north = [
            -lat0.sin() * lon0.cos(),
            -lat0.sin() * lon0.sin(),
            lat0.cos(),
        ];
        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let proj = |p: [f64; 3]| [dot3(p, east), dot3(p, north)];
        let horizon = |a: [f64; 3], da: f64, b: [f64; 3], db: f64| -> [f64; 2] {
            let denom = da - db;
            let t = if denom.abs() < 1e-15 {
                0.5
            } else {
                (da / denom).clamp(0.0, 1.0)
            };
            let p = [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ];
            let q = proj(p);
            let r = q[0].hypot(q[1]);
            if r > 1e-12 {
                [q[0] / r, q[1] / r]
            } else {
                [1.0, 0.0]
            }
        };

        let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
        let mut cur: Vec<([f64; 2], f64)> = Vec::new();
        for idx in 0..pts.len().saturating_sub(1) {
            let [lon0_p, lat0_p] = pts[idx];
            let [lon1_p, lat1_p] = pts[idx + 1];
            let s0 = speeds.get(idx).copied().unwrap_or(0.0);
            let s1 = speeds.get(idx + 1).copied().unwrap_or(s0);
            if !lon0_p.is_finite()
                || !lat0_p.is_finite()
                || !lon1_p.is_finite()
                || !lat1_p.is_finite()
            {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                continue;
            }
            let pa = lonlat_to_sphere3d(lon0_p, lat0_p, 1.0);
            let pb = lonlat_to_sphere3d(lon1_p, lat1_p, 1.0);
            let da = dot3(pa, view_dir);
            let db = dot3(pb, view_dir);
            if da >= 0.0 && db >= 0.0 {
                if cur.is_empty() {
                    cur.push((proj(pa), s0));
                }
                cur.push((proj(pb), s1));
            } else if da >= 0.0 && db < 0.0 {
                if cur.is_empty() {
                    cur.push((proj(pa), s0));
                }
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((horizon(pa, da, pb, db), s0 + t * (s1 - s0)));
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            } else if da < 0.0 && db >= 0.0 {
                cur.clear();
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((horizon(pa, da, pb, db), s0 + t * (s1 - s0)));
                cur.push((proj(pb), s1));
            } else if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            segs.push(cur);
        }
        return segs;
    }

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);
    let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
    let mut cur: Vec<([f64; 2], f64)> = Vec::new();
    for (idx, &[lon, lat]) in pts.iter().enumerate() {
        let sp = speeds.get(idx).copied().unwrap_or(0.0);
        if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon) {
            if let Some(&(prev, _)) = cur.last()
                && ((p[0] - prev[0]).abs() > jump_x || (p[1] - prev[1]).abs() > jump_y)
            {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            cur.push((p, sp));
        } else if cur.len() >= 2 {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

fn push_geo_stream_arrow(
    b2: &mut MeshBuilder2D,
    mapped: &[(f64, f64)],
    head_len: f64,
    head_hw: f64,
    col: [f32; 4],
) {
    if mapped.len() < 2 || col[3] <= 0.0 {
        return;
    }
    let mid = mapped.len() / 2;
    let (ax, ay) = mapped[mid];
    let prev = mapped[mid.saturating_sub(1)];
    let next = mapped[(mid + 1).min(mapped.len() - 1)];
    let dx = next.0 - prev.0;
    let dy = next.1 - prev.1;
    let len = dx.hypot(dy);
    if len <= 1e-3 || !len.is_finite() {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let perp_x = -uy;
    let perp_y = ux;
    let tip_x = ax + 0.5 * head_len * ux;
    let tip_y = ay + 0.5 * head_len * uy;
    let base_x = ax - 0.5 * head_len * ux;
    let base_y = ay - 0.5 * head_len * uy;
    let bx1 = base_x + perp_x * head_hw;
    let by1 = base_y + perp_y * head_hw;
    let bx2 = base_x - perp_x * head_hw;
    let by2 = base_y - perp_y * head_hw;
    b2.push_convex_poly(&[(tip_x, tip_y), (bx1, by1), (bx2, by2)], col);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_streamplot(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
    color: Option<Color>,
    colormap: Option<&str>,
    linewidth: f64,
    arrow_size: f64,
    alpha: f32,
    norm: &ColorNorm,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let streams = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streams.is_empty() {
        return;
    }
    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (smin, smax) = if cmap.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for st in &streams {
            for &sp in &st.speeds {
                if sp.is_finite() {
                    lo = lo.min(sp);
                    hi = hi.max(sp);
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else {
            (lo, hi)
        }
    } else {
        (0.0, 1.0)
    };

    let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        1.0
    };
    let draw_arrows = arrow_size.is_finite() && arrow_size > 0.0;
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;

    for st in &streams {
        if st.points.len() < 2 {
            continue;
        }
        if let Some(ref cm) = cmap {
            let proj_segs =
                project_geo_polyline_with_speeds(&st.points, &st.speeds, projection, center_lon);
            for seg in proj_segs {
                let mut mapped: Vec<(f64, f64, f64)> = Vec::with_capacity(seg.len());
                for (p, sp) in seg {
                    if let Some((mx, my)) = mapper.map_point(p[0], p[1]) {
                        mapped.push((mx, my, sp));
                    }
                }
                if mapped.len() < 2 {
                    continue;
                }
                for w in mapped.windows(2) {
                    let sp = 0.5 * (w[0].2 + w[1].2);
                    let col = color_to_arr(cm.sample(norm.normalize(sp, smin, smax)), alpha);
                    if col[3] > 0.0 {
                        b2.push_line_segment(w[0].0, w[0].1, w[1].0, w[1].1, lw, col);
                    }
                }
                if draw_arrows {
                    let mid = mapped.len() / 2;
                    let acol =
                        color_to_arr(cm.sample(norm.normalize(mapped[mid].2, smin, smax)), alpha);
                    let pts_xy: Vec<(f64, f64)> =
                        mapped.iter().map(|&(mx, my, _)| (mx, my)).collect();
                    push_geo_stream_arrow(b2, &pts_xy, head_len, head_hw, acol);
                }
            }
        } else {
            let pts: Vec<(f64, f64)> = st.points.iter().map(|&[px, py]| (px, py)).collect();
            let proj_segs = if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
            } else {
                project_polyline_lonlat_shifted(&pts, projection, center_lon)
            };
            let col = color_to_arr(base_col, alpha);
            for seg in proj_segs {
                let mapped: Vec<(f64, f64)> = seg
                    .iter()
                    .filter_map(|&[px, py]| mapper.map_point(px, py))
                    .collect();
                if mapped.len() < 2 {
                    continue;
                }
                if col[3] > 0.0 {
                    b2.push_solid_polyline(&mapped, lw, col);
                    if draw_arrows {
                        push_geo_stream_arrow(b2, &mapped, head_len, head_hw, col);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_fill_between(
    b2: &mut MeshBuilder2D,
    lon: &[f64],
    lat1: &[f64],
    lat2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let n = lon.len().min(lat1.len()).min(lat2.len());
    if n < 2 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = resolve_hatch_color(color, edgecolor, theme, alpha);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();
    let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

    let flush_run =
        |b2: &mut MeshBuilder2D, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
            if top.len() >= 2 {
                if fill_col[3] > 0.0 {
                    for i in 0..(top.len() - 1) {
                        b2.push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
                    }
                }
                if !hatch.is_none() {
                    let mut poly = Vec::with_capacity(top.len() + bot.len());
                    poly.extend_from_slice(top);
                    poly.extend(bot.iter().rev().copied());
                    push_hatch_polygon(b2, &poly, hatch, hatch_col);
                }
                if let Some(ec) = edge_col
                    && edgewidth.is_finite()
                    && edgewidth > 0.0
                    && ec[3] > 0.0
                {
                    let mut outline = Vec::with_capacity(top.len() + bot.len() + 1);
                    outline.extend_from_slice(top);
                    outline.extend(bot.iter().rev().copied());
                    outline.push(top[0]);
                    b2.push_solid_polyline(&outline, edgewidth, ec);
                }
            }
            top.clear();
            bot.clear();
        };

    for i in 0..n {
        let Some(p1) = project_lonlat_shifted(lon[i], lat1[i], projection, center_lon) else {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        let Some(p2) = project_lonlat_shifted(lon[i], lat2[i], projection, center_lon) else {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if (p1[0] - p2[0]).abs() > jump_x || (p1[1] - p2[1]).abs() > jump_y {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        }
        let (Some(s1), Some(s2)) = (
            mapper.map_point(p1[0], p1[1]),
            mapper.map_point(p2[0], p2[1]),
        ) else {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if let Some((prev1, prev2)) = prev_proj
            && ((p1[0] - prev1[0]).abs() > jump_x
                || (p1[1] - prev1[1]).abs() > jump_y
                || (p2[0] - prev2[0]).abs() > jump_x
                || (p2[1] - prev2[1]).abs() > jump_y)
        {
            flush_run(b2, &mut run_top, &mut run_bot);
        }
        run_top.push(s1);
        run_bot.push(s2);
        prev_proj = Some((p1, p2));
    }
    flush_run(b2, &mut run_top, &mut run_bot);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_tricontour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);
    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let n_auto = 8usize;
        let span = if (zmax - zmin).abs() < 1e-15 {
            1.0
        } else {
            zmax - zmin
        };
        resolved = (0..=n_auto)
            .map(|i| zmin + span * (i as f64 / n_auto as f64))
            .collect();
    }

    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    if filled {
        let n_inner = resolved.len().saturating_sub(1);
        if n_inner == 0 {
            return;
        }
        let first = resolved[0];
        let last = resolved[n_inner];
        let lo_sentinel = zmin.min(first) - 1e6;
        let hi_sentinel = zmax.max(last) + 1e6;
        let mut bands: Vec<(f64, f64, [f32; 4])> = Vec::with_capacity(n_inner + 2);
        bands.push((
            lo_sentinel,
            first,
            color_to_arr(cmap.sample(0.0), eff_alpha),
        ));
        for b in 0..n_inner {
            let blo = resolved[b];
            let bhi = resolved[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = color_to_arr(cmap.sample(norm.normalize(mid, lo, hi)), eff_alpha);
            bands.push((blo, bhi, col));
        }
        bands.push((last, hi_sentinel, color_to_arr(cmap.sample(1.0), eff_alpha)));
        let last_band_idx = bands.len() - 1;

        let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
        let mut proj_pts: Vec<(f64, f64)> = Vec::with_capacity(8);
        let mut mapped: Vec<(f64, f64)> = Vec::with_capacity(8);

        for &[i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let (v0, v1, v2) = (z[u0], z[u1], z[u2]);
            let (p0, p1, p2) = ([lon[u0], lat[u0]], [lon[u1], lat[u1]], [lon[u2], lat[u2]]);
            if !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
                || !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
            {
                continue;
            }
            let (Some(q0), Some(q1), Some(q2)) = (
                project_lonlat_shifted(p0[0], p0[1], projection, center_lon),
                project_lonlat_shifted(p1[0], p1[1], projection, center_lon),
                project_lonlat_shifted(p2[0], p2[1], projection, center_lon),
            ) else {
                continue;
            };
            let t_min_px = q0[0].min(q1[0]).min(q2[0]);
            let t_max_px = q0[0].max(q1[0]).max(q2[0]);
            let t_min_py = q0[1].min(q1[1]).min(q2[1]);
            let t_max_py = q0[1].max(q1[1]).max(q2[1]);
            if t_max_px - t_min_px > jump_x || t_max_py - t_min_py > jump_y {
                continue;
            }

            let tri = [(p0, v0), (p1, v1), (p2, v2)];
            let tmin = v0.min(v1).min(v2);
            let tmax = v0.max(v1).max(v2);
            for (b, &(blo, bhi, band_col)) in bands.iter().enumerate() {
                if band_col[3] <= 0.0 {
                    continue;
                }
                if b == 0 {
                    if tmin >= first {
                        continue;
                    }
                } else if b == last_band_idx {
                    if tmax <= last {
                        continue;
                    }
                } else if tmax < blo || tmin > bhi {
                    continue;
                }
                let count = clip_tri_to_band_stack(&tri, blo, bhi, &mut poly_buf);
                if count < 3 {
                    continue;
                }
                proj_pts.clear();
                let mut min_px = f64::INFINITY;
                let mut max_px = f64::NEG_INFINITY;
                let mut min_py = f64::INFINITY;
                let mut max_py = f64::NEG_INFINITY;
                let mut all_ok = true;
                for &(plon, plat) in &poly_buf[..count] {
                    if let Some([px, py]) =
                        project_lonlat_shifted(plon, plat, projection, center_lon)
                    {
                        min_px = min_px.min(px);
                        max_px = max_px.max(px);
                        min_py = min_py.min(py);
                        max_py = max_py.max(py);
                        proj_pts.push((px, py));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok || max_px - min_px > jump_x || max_py - min_py > jump_y {
                    continue;
                }
                mapped.clear();
                for &(px, py) in &proj_pts {
                    if let Some(mp) = mapper.map_point(px, py) {
                        mapped.push(mp);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok && mapped.len() >= 3 {
                    b2.push_convex_poly(&mapped, band_col);
                }
            }
        }
    } else {
        let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
        for &[i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            if !z[u0].is_finite() || !z[u1].is_finite() || !z[u2].is_finite() {
                continue;
            }
            if let (Some(q0), Some(q1), Some(q2)) = (
                project_lonlat_shifted(lon[u0], lat[u0], projection, center_lon),
                project_lonlat_shifted(lon[u1], lat[u1], projection, center_lon),
                project_lonlat_shifted(lon[u2], lat[u2], projection, center_lon),
            ) {
                let min_px = q0[0].min(q1[0]).min(q2[0]);
                let max_px = q0[0].max(q1[0]).max(q2[0]);
                let min_py = q0[1].min(q1[1]).min(q2[1]);
                let max_py = q0[1].max(q1[1]).max(q2[1]);
                if max_px - min_px > jump_x || max_py - min_py > jump_y {
                    continue;
                }
            }
            valid_tris.push([i0, i1, i2]);
        }

        let contour_levels =
            compute_tricontours(&lon[..n], &lat[..n], &z[..n], &valid_tris, &resolved);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), eff_alpha);
            if col[3] <= 0.0 {
                continue;
            }
            let ls = if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            for poly in &cl.polylines {
                let pts: Vec<(f64, f64)> = poly.iter().map(|&[px, py]| (px, py)).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pts, projection, center_lon)
                };
                for seg in segs {
                    let mapped: Vec<(f64, f64)> = seg
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if mapped.len() >= 2 {
                        b2.push_polyline(&mapped, lw, ls, col);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_tricolor(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);
    let has_edges = edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0)
        && edgewidth.is_finite()
        && edgewidth > 0.0;
    let ecol = edgecolor
        .map(|ec| color_to_arr(ec, eff_alpha))
        .unwrap_or([0.0; 4]);
    let mut seen_edges: HashSet<(u32, u32)> = if has_edges {
        HashSet::with_capacity(tris.len() * 2)
    } else {
        HashSet::new()
    };

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }
        let (Some(q0), Some(q1), Some(q2)) = (
            project_lonlat_shifted(lon[u0], lat[u0], projection, center_lon),
            project_lonlat_shifted(lon[u1], lat[u1], projection, center_lon),
            project_lonlat_shifted(lon[u2], lat[u2], projection, center_lon),
        ) else {
            continue;
        };
        let min_px = q0[0].min(q1[0]).min(q2[0]);
        let max_px = q0[0].max(q1[0]).max(q2[0]);
        let min_py = q0[1].min(q1[1]).min(q2[1]);
        let max_py = q0[1].max(q1[1]).max(q2[1]);
        if max_px - min_px > jump_x || max_py - min_py > jump_y {
            continue;
        }
        let (Some(s0), Some(s1), Some(s2)) = (
            mapper.map_point(q0[0], q0[1]),
            mapper.map_point(q1[0], q1[1]),
            mapper.map_point(q2[0], q2[1]),
        ) else {
            continue;
        };

        let z_mean = (z0 + z1 + z2) / 3.0;
        let col = color_to_arr(cmap.sample(norm.normalize(z_mean, lo, hi)), eff_alpha);
        if col[3] > 0.0 {
            b2.push_convex_poly(&[s0, s1, s2], col);
        }
        if has_edges && ecol[3] > 0.0 {
            for (a, b, pa, pb) in [(i0, i1, s0, s1), (i1, i2, s1, s2), (i2, i0, s2, s0)] {
                let key = if a < b { (a, b) } else { (b, a) };
                if seen_edges.insert(key) {
                    b2.push_line_segment(pa.0, pa.1, pb.0, pb.1, edgewidth, ecol);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_hexbin(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    gridsize: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len());
    if n == 0 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let mut proj_x = Vec::with_capacity(n);
    let mut proj_y = Vec::with_capacity(n);
    for i in 0..n {
        if let Some([px, py]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon) {
            proj_x.push(px);
            proj_y.push(py);
        }
    }
    let cells = compute_hexbin(&proj_x, &proj_y, gridsize);
    if cells.is_empty() {
        return;
    }
    let cmap = resolve_cmap(spec, colormap);
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, vmin, vmax);

    for cell in &cells {
        let t = norm.normalize(cell.count as f64, lo, hi);
        let col = color_to_arr(cmap.sample(t), eff_alpha);
        if col[3] <= 0.0 {
            continue;
        }
        let mut pts = [(0.0, 0.0); 6];
        let mut ok = true;
        for (idx, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = mapper.map_point(vx, vy) {
                pts[idx] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            b2.push_convex_poly(&pts, col);
        }
    }
}
