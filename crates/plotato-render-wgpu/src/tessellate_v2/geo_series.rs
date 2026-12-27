//! Geographic series tessellation: quadmesh, contour, barbs, streamplot, fill, tri*, hexbin.

use std::collections::HashSet;

use plotato_core::{
    BarbFlip, BarbIncrements, ColorNorm, ColorbarExtend, FigureSpec, GeoProjection,
    build_barb_geometry, compute_contours, compute_geo_streamlines, compute_hexbin,
    compute_tricontours, delaunay_triangulate, resolve_barb_flip, resolve_barb_scalar_bounds,
    resolve_stream_segment_linewidth, stream_arrow_anchors,
};
use plotato_geo::{
    project_curvilinear_quad, project_lonlat_shifted, project_polyline_lonlat_shifted,
    project_spherical_cell, projection_bounds, transform_vector,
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

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_geo_barbs(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    increments: Option<BarbIncrements>,
    flip_barb: Option<&BarbFlip>,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (cmin, cmax) = if cmap.is_some() {
        resolve_barb_scalar_bounds(&u[..n], &v[..n], c_values, vmin, vmax)
    } else {
        (0.0, 1.0)
    };
    let inc = increments.unwrap_or_default();
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        0.8
    };
    let sx_scale = mapper.plot_box.width / (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
    let sy_scale =
        mapper.plot_box.height / (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
    let sx_sign = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_sign = if mapper.invert_y { 1.0 } else { -1.0 };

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
        let pt_col = if let Some(ref cm) = cmap {
            let scalar = c_values.and_then(|cv| cv.get(i).copied()).unwrap_or(speed);
            if !scalar.is_finite() {
                continue;
            }
            cm.sample(norm.normalize(scalar, cmin, cmax))
        } else {
            color
        };
        let col = color_to_arr(pt_col, alpha);
        if col[3] <= 0.0 {
            continue;
        }
        let (wx, wy) = if speed > 1e-12 {
            let Some([ut, vt]) =
                transform_vector(lon[i], lat[i], u[i], v[i], projection, center_lon)
            else {
                continue;
            };
            (ut * sx_scale * sx_sign, vt * sy_scale * sy_sign)
        } else {
            (0.0, 0.0)
        };
        let flip = resolve_barb_flip(flip_barb, i, true, lat[i]);
        let geom = build_barb_geometry(px, py, wx, wy, speed, length_pt, flip, inc);

        if let Some(r) = geom.calm_radius {
            push_circle_outline(b2, px, py, r, 24, lw, col);
            continue;
        }
        if let Some((a, b)) = geom.shaft {
            b2.push_line_segment(a[0], a[1], b[0], b[1], lw, col);
        }
        for tri in &geom.flags {
            b2.push_convex_poly(
                &[
                    (tri[0][0], tri[0][1]),
                    (tri[1][0], tri[1][1]),
                    (tri[2][0], tri[2][1]),
                ],
                col,
            );
        }
        for &(a, b) in &geom.barbs {
            b2.push_line_segment(a[0], a[1], b[0], b[1], lw, col);
        }
    }
}

fn push_geo_stream_arrow(
    b2: &mut MeshBuilder2D,
    pos: [f64; 2],
    dir: [f64; 2],
    head_len: f64,
    head_hw: f64,
    col: [f32; 4],
) {
    if col[3] <= 0.0 {
        return;
    }
    let ux = dir[0];
    let uy = dir[1];
    let perp_x = -uy;
    let perp_y = ux;
    let tip_x = pos[0] + 0.5 * head_len * ux;
    let tip_y = pos[1] + 0.5 * head_len * uy;
    let base_x = pos[0] - 0.5 * head_len * ux;
    let base_y = pos[1] - 0.5 * head_len * uy;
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
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth_range: Option<(f64, f64)>,
    linewidth_field: Option<&[f64]>,
    norm: &ColorNorm,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let streams = compute_geo_streamlines(
        x,
        y,
        u,
        v,
        linewidth_field,
        nrows,
        ncols,
        density,
        projection,
        center_lon,
        lonlim,
        latlim,
        boundinglat,
    );
    if streams.is_empty() {
        return;
    }
    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (smin, smax) = if cmap.is_some() || linewidth_range.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for st in &streams {
            for seg_sp in &st.speed_segments {
                for &sp in seg_sp {
                    if sp.is_finite() {
                        lo = lo.min(sp);
                        hi = hi.max(sp);
                    }
                }
            }
        }
        let dlo = if lo.is_finite() { lo } else { 0.0 };
        let dhi = if hi.is_finite() { hi } else { 1.0 };
        (
            vmin.filter(|v| v.is_finite()).unwrap_or(dlo),
            vmax.filter(|v| v.is_finite()).unwrap_or(dhi),
        )
    } else {
        (0.0, 1.0)
    };

    let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let base_lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        1.0
    };
    let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
    let draw_arrows = arrow_size.is_finite() && arrow_size > 0.0;
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;

    for st in &streams {
        for (seg_idx, seg) in st.segments.iter().enumerate() {
            let spds = &st.speed_segments[seg_idx];
            let wds = st.width_segments.get(seg_idx);
            let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(seg.len());
            let mut mapped_sp: Vec<f64> = Vec::with_capacity(seg.len());
            let mut mapped_wd: Vec<Option<f64>> = Vec::with_capacity(seg.len());
            for (k, &[px, py]) in seg.iter().enumerate() {
                if let Some((mx, my)) = mapper.map_point(px, py) {
                    mapped.push([mx, my]);
                    mapped_sp.push(spds.get(k).copied().unwrap_or(0.0));
                    mapped_wd.push(wds.and_then(|v| v.get(k).copied()));
                }
            }
            if mapped.len() < 2 {
                continue;
            }

            if cmap.is_some() || vary_lw {
                for k in 0..(mapped.len() - 1) {
                    let sp = 0.5 * (mapped_sp[k] + mapped_sp[k + 1]);
                    let flw = match (mapped_wd[k], mapped_wd[k + 1]) {
                        (Some(a), Some(b)) => Some(0.5 * (a + b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    let seg_lw = resolve_stream_segment_linewidth(
                        sp,
                        flw,
                        base_lw,
                        linewidth_range,
                        smin,
                        smax,
                        norm,
                    );
                    let col = if let Some(ref cm) = cmap {
                        color_to_arr(cm.sample(norm.normalize(sp, smin, smax)), alpha)
                    } else {
                        color_to_arr(base_col, alpha)
                    };
                    if col[3] > 0.0 {
                        b2.push_line_segment(
                            mapped[k][0],
                            mapped[k][1],
                            mapped[k + 1][0],
                            mapped[k + 1][1],
                            seg_lw,
                            col,
                        );
                    }
                }
            } else {
                let col = color_to_arr(base_col, alpha);
                if col[3] > 0.0 {
                    let pts_t: Vec<(f64, f64)> = mapped.iter().map(|p| (p[0], p[1])).collect();
                    b2.push_solid_polyline(&pts_t, base_lw, col);
                }
            }

            if draw_arrows {
                for anchor in stream_arrow_anchors(&mapped, head_len) {
                    let sp = mapped_sp.get(anchor.vertex_idx).copied().unwrap_or(0.0);
                    let flw = mapped_wd.get(anchor.vertex_idx).copied().flatten();
                    let seg_lw = resolve_stream_segment_linewidth(
                        sp,
                        flw,
                        base_lw,
                        linewidth_range,
                        smin,
                        smax,
                        norm,
                    );
                    let scale_h = if vary_lw {
                        (seg_lw / base_lw.max(0.5)).sqrt().clamp(0.75, 1.45)
                    } else {
                        1.0
                    };
                    let acol = if let Some(ref cm) = cmap {
                        color_to_arr(cm.sample(norm.normalize(sp, smin, smax)), alpha)
                    } else {
                        color_to_arr(base_col, alpha)
                    };
                    push_geo_stream_arrow(
                        b2,
                        anchor.pos,
                        anchor.dir,
                        head_len * scale_h,
                        head_hw * scale_h,
                        acol,
                    );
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
