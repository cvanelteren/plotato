//! Geographic `QuadMesh`, `GeoMesh`, `Image`, and `TriColor` lowering.

use std::borrow::Cow;

use crate::norm::ColorNorm;
use crate::spec::{FigureSpec, SeriesSpec};
use crate::{CoreError, delaunay_triangulate};
use plotato_geo::geo_marks::{geo_image_edges, geo_jump_thresholds, orient_geo_grid};
use plotato_geo::{
    PreparedProjection, QuadLonStrip, prepare_geo_quadmesh_strips, project_curvilinear_quad,
    project_lonlat_shifted, project_spherical_cell,
};
use plotato_style::{Color, Theme};

use super::{GeoCtx, GeoSink, resolve_geo_bounds, resolve_geo_cmap};

struct QuadMeshArgs<'a> {
    x_edges: &'a [f64],
    y_edges: &'a [f64],
    z: &'a [f64],
    nrows: usize,
    ncols: usize,
    flip_y: bool,
    colormap: &'a str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    is_image: bool,
}

fn lower_quadmesh_impl<S: GeoSink>(
    spec: &FigureSpec,
    args: QuadMeshArgs<'_>,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let QuadMeshArgs {
        x_edges,
        y_edges,
        z,
        nrows,
        ncols,
        flip_y,
        colormap,
        vmin,
        vmax,
        alpha,
        edgecolor,
        linewidth,
        is_image,
    } = args;
    let Some(n_cells) = nrows.checked_mul(ncols) else {
        return Ok(());
    };
    if nrows == 0 || ncols == 0 || z.len() != n_cells {
        return Ok(());
    }
    let (Some(nc1), Some(nr1)) = (ncols.checked_add(1), nrows.checked_add(1)) else {
        return Ok(());
    };
    let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
    let is_2d = !S::PROFILE.quadmesh_1d_only
        && nr1
            .checked_mul(nc1)
            .is_some_and(|n_corners| x_edges.len() == n_corners && y_edges.len() == n_corners);
    if !is_1d && !is_2d {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 && !S::PROFILE.strict_colormap {
        return Ok(());
    }
    let cmap = resolve_geo_cmap(spec, colormap, &theme.cmap_sequential, S::PROFILE)?;
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let (lo, hi) = resolve_geo_bounds(z, vmin, vmax, S::PROFILE.expand_constant_bounds);
    let eff_lw = linewidth
        .filter(|v| v.is_finite())
        .unwrap_or(S::PROFILE.quadmesh_default_lw);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);
    let (jump_x, jump_y) = geo_jump_thresholds(geo.projection, S::PROFILE.jump_min_span);
    let px_jump = sink.max_jump_px();

    sink.quadmesh_begin(active_ec, eff_lw, eff_alpha, is_image);

    let emit_quad = |sink: &mut S, val: f64, [p0, p1, p2, p3]: [[f64; 2]; 4]| {
        let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
            sink.map_proj(p0[0], p0[1]),
            sink.map_proj(p1[0], p1[1]),
            sink.map_proj(p2[0], p2[1]),
            sink.map_proj(p3[0], p3[1]),
        ) else {
            return;
        };
        if let Some(max_j) = px_jump {
            let edge_over = |a: [f64; 2], b: [f64; 2]| {
                ((b[0] as f32) - (a[0] as f32)).hypot((b[1] as f32) - (a[1] as f32)) > max_j
            };
            if edge_over(s0, s1) || edge_over(s1, s2) || edge_over(s2, s3) || edge_over(s3, s0) {
                return;
            }
        }
        let col = cmap.sample(color_norm.normalize(val, lo, hi));
        sink.quadmesh_quad(&[s0, s1, s2, s3], col, eff_alpha);
    };

    let no_edge_jump =
        |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() <= jump_x && (a[1] - b[1]).abs() <= jump_y;

    if is_1d {
        let all_strips =
            prepare_geo_quadmesh_strips(x_edges, ncols, geo.projection, geo.center_lon);
        let (r_edges_idx, strips): (Vec<usize>, Vec<QuadLonStrip>) =
            if let Some(max_dim) = S::PROFILE.quadmesh_max_dim {
                let step_r = (nrows / max_dim).max(1);
                let mut re: Vec<usize> = (0..nrows).step_by(step_r).collect();
                re.push(nrows);
                let step_s = (all_strips.len() / max_dim).max(1);
                let ds = if step_s == 1 {
                    all_strips
                } else {
                    let mut downsampled = Vec::with_capacity(max_dim + 4);
                    let mut i = 0usize;
                    while i < all_strips.len() {
                        let mut end = (i + step_s - 1).min(all_strips.len() - 1);
                        for k in (i + 1)..=end {
                            if (all_strips[k].lon0 - all_strips[k - 1].lon1).abs() > 1e-3 {
                                end = k - 1;
                                break;
                            }
                        }
                        let mid = i + (end - i) / 2;
                        downsampled.push(QuadLonStrip {
                            lon0: all_strips[i].lon0,
                            lon1: all_strips[end].lon1,
                            src_col: all_strips[mid].src_col,
                        });
                        i = end + 1;
                    }
                    downsampled
                };
                (re, ds)
            } else {
                ((0..=nrows).collect(), all_strips)
            };

        let prep = PreparedProjection::new(geo.projection, geo.center_lon);
        let mut prev_lat_row = r_edges_idx
            .first()
            .and_then(|&r0| prep.prepare_lat(y_edges[r0]));
        for ri in 0..(r_edges_idx.len() - 1) {
            let r0 = r_edges_idx[ri];
            let r1 = r_edges_idx[ri + 1];
            let lat0 = y_edges[r0];
            let lat1 = y_edges[r1];
            let row0_lat = prev_lat_row;
            let row1_lat = prep.prepare_lat(lat1);
            prev_lat_row = row1_lat;
            if S::PROFILE.quadmesh_max_dim.is_some() && (!lat0.is_finite() || !lat1.is_finite()) {
                continue;
            }
            let (Some(rl0), Some(rl1)) = (row0_lat, row1_lat) else {
                continue;
            };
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
                let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                    prep.project_at_lat(strip.lon0, &rl0),
                    prep.project_at_lat(strip.lon1, &rl0),
                    prep.project_at_lat(strip.lon1, &rl1),
                    prep.project_at_lat(strip.lon0, &rl1),
                ) else {
                    continue;
                };
                if px_jump.is_none() {
                    if S::PROFILE.quadmesh_edge_jump_check
                        || (is_image && S::PROFILE.expand_constant_bounds)
                    {
                        if !no_edge_jump(p0, p1)
                            || !no_edge_jump(p1, p2)
                            || !no_edge_jump(p2, p3)
                            || !no_edge_jump(p3, p0)
                        {
                            continue;
                        }
                    } else {
                        let min_px = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
                        let max_px = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
                        let min_py = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
                        let max_py = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
                        if max_px - min_px > jump_x || max_py - min_py > jump_y {
                            continue;
                        }
                    }
                }
                emit_quad(sink, val, [p0, p1, p2, p3]);
            }
        }
    } else {
        let (r_edges_idx, c_edges_idx): (Vec<usize>, Vec<usize>) =
            if let Some(max_dim) = S::PROFILE.quadmesh_max_dim {
                let step_r = (nrows / max_dim).max(1);
                let mut re: Vec<usize> = (0..nrows).step_by(step_r).collect();
                re.push(nrows);
                let step_c = (ncols / max_dim).max(1);
                let mut ce: Vec<usize> = (0..ncols).step_by(step_c).collect();
                ce.push(ncols);
                (re, ce)
            } else {
                ((0..=nrows).collect(), (0..=ncols).collect())
            };
        let corner_ll = |r_edge: usize, c_edge: usize| -> (f64, f64) {
            let idx = r_edge * nc1 + c_edge;
            (x_edges[idx], y_edges[idx])
        };
        for ri in 0..(r_edges_idx.len() - 1) {
            let r0 = r_edges_idx[ri];
            let r1 = r_edges_idx[ri + 1];
            let r_mid_raw = r0 + (r1 - r0) / 2;
            let r_mid = if flip_y {
                nrows - 1 - r_mid_raw.min(nrows - 1)
            } else {
                r_mid_raw.min(nrows - 1)
            };
            for ci in 0..(c_edges_idx.len() - 1) {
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
                let Some(quad) = project_curvilinear_quad(
                    corners,
                    geo.projection,
                    geo.center_lon,
                    jump_x,
                    jump_y,
                ) else {
                    continue;
                };
                emit_quad(sink, val, quad);
            }
        }
    }

    sink.quadmesh_end();
    Ok(())
}

/// Lower `SeriesSpec::QuadMesh` on geographic axes.
pub fn lower_geo_quadmesh<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::QuadMesh {
        x_edges,
        y_edges,
        z,
        nrows,
        ncols,
        colormap,
        vmin,
        vmax,
        alpha,
        edgecolor,
        linewidth,
        ..
    } = series
    else {
        return Ok(());
    };
    lower_quadmesh_impl(
        spec,
        QuadMeshArgs {
            x_edges,
            y_edges,
            z,
            nrows: *nrows,
            ncols: *ncols,
            flip_y: false,
            colormap,
            vmin: *vmin,
            vmax: *vmax,
            alpha: *alpha,
            edgecolor: *edgecolor,
            linewidth: *linewidth,
            is_image: false,
        },
        geo,
        color_norm,
        theme,
        sink,
    )
}

/// Lower `SeriesSpec::Image` on geographic axes by converting to a projected quadmesh.
pub fn lower_geo_image<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::Image {
        data,
        nrows,
        ncols,
        extent,
        colormap,
        vmin,
        vmax,
        origin_lower,
        alpha,
        ..
    } = series
    else {
        return Ok(());
    };
    let Some(n_cells) = nrows.checked_mul(*ncols) else {
        return Ok(());
    };
    if *nrows == 0 || *ncols == 0 || data.len() != n_cells {
        return Ok(());
    }
    let [xmin, xmax, _ymin, _ymax] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
    if matches!(geo.projection, plotato_geo::GeoProjection::PlateCarree)
        && geo.center_lon.abs() < 1e-9
        && xmin >= -180.0
        && xmax <= 180.0
        && xmax > xmin
        && sink.try_fast_plate_carree_image(series)?
    {
        return Ok(());
    }
    let (x_edges, y_edges) = geo_image_edges(*extent, *nrows, *ncols, [-180.0, 180.0, -90.0, 90.0]);
    if S::PROFILE.quadmesh_max_dim.is_some() {
        lower_quadmesh_impl(
            spec,
            QuadMeshArgs {
                x_edges: &x_edges,
                y_edges: &y_edges,
                z: data,
                nrows: *nrows,
                ncols: *ncols,
                flip_y: !*origin_lower,
                colormap,
                vmin: *vmin,
                vmax: *vmax,
                alpha: *alpha,
                edgecolor: None,
                linewidth: None,
                is_image: true,
            },
            geo,
            color_norm,
            theme,
            sink,
        )
    } else {
        let z_oriented = orient_geo_grid(data, *nrows, *ncols, *origin_lower);
        lower_quadmesh_impl(
            spec,
            QuadMeshArgs {
                x_edges: &x_edges,
                y_edges: &y_edges,
                z: &z_oriented,
                nrows: *nrows,
                ncols: *ncols,
                flip_y: false,
                colormap,
                vmin: *vmin,
                vmax: *vmax,
                alpha: *alpha,
                edgecolor: None,
                linewidth: None,
                is_image: true,
            },
            geo,
            color_norm,
            theme,
            sink,
        )
    }
}

/// Lower `SeriesSpec::GeoMesh` (unstructured spherical polygon mesh) on geographic axes.
pub fn lower_geo_mesh<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::GeoMesh {
        lons,
        lats,
        cell_offsets,
        values,
        colormap,
        vmin,
        vmax,
        alpha,
        edgecolor,
        linewidth,
        ..
    } = series
    else {
        return Ok(());
    };
    if values.is_empty() || cell_offsets.len() != values.len() + 1 || lons.len() != lats.len() {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 && !S::PROFILE.strict_colormap {
        return Ok(());
    }
    let cmap = resolve_geo_cmap(spec, colormap, &theme.cmap_sequential, S::PROFILE)?;
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let (lo, hi) = resolve_geo_bounds(values, *vmin, *vmax, S::PROFILE.expand_constant_bounds);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);
    let (jump_x, jump_y) = geo_jump_thresholds(geo.projection, S::PROFILE.jump_min_span);

    sink.geomesh_begin(active_ec, eff_lw, eff_alpha);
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
            geo.projection,
            geo.center_lon,
            jump_x,
            jump_y,
        );
        if rings.is_empty() {
            continue;
        }
        let col = cmap.sample(color_norm.normalize(val, lo, hi));
        for ring in rings {
            let mapped: Vec<[f64; 2]> = ring
                .iter()
                .filter_map(|&[px, py]| sink.map_proj(px, py))
                .collect();
            if mapped.len() >= 3 {
                sink.geomesh_ring(&mapped, col, eff_alpha);
            }
        }
    }
    sink.geomesh_end();
    Ok(())
}

/// Lower `SeriesSpec::TriColor` on geographic axes.
pub fn lower_geo_tricolor<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::TriColor {
        x,
        y,
        z,
        triangles,
        colormap,
        vmin,
        vmax,
        edgecolor,
        edgewidth,
        alpha,
        ..
    } = series
    else {
        return Ok(());
    };
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 && !S::PROFILE.strict_colormap {
        return Ok(());
    }
    let cmap = resolve_geo_cmap(spec, colormap, &theme.cmap_sequential, S::PROFILE)?;
    let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
        Some(t) => Cow::Borrowed(t),
        None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
    };
    if tris.is_empty() || eff_alpha <= 0.0 {
        return Ok(());
    }
    let (lo, hi) = resolve_geo_bounds(&z[..n], *vmin, *vmax, S::PROFILE.expand_constant_bounds);
    let (jump_x, jump_y) = geo_jump_thresholds(geo.projection, S::PROFILE.jump_min_span);

    sink.tricolor_begin(*edgecolor, *edgewidth, eff_alpha);
    for &[i0, i1, i2] in tris.iter() {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }
        let (Some(q0), Some(q1), Some(q2)) = (
            project_lonlat_shifted(x[u0], y[u0], geo.projection, geo.center_lon),
            project_lonlat_shifted(x[u1], y[u1], geo.projection, geo.center_lon),
            project_lonlat_shifted(x[u2], y[u2], geo.projection, geo.center_lon),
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
            sink.map_proj(q0[0], q0[1]),
            sink.map_proj(q1[0], q1[1]),
            sink.map_proj(q2[0], q2[1]),
        ) else {
            continue;
        };
        let col = cmap.sample(color_norm.normalize((z0 + z1 + z2) / 3.0, lo, hi));
        sink.tricolor_tri([i0, i1, i2], &[s0, s1, s2], col, eff_alpha);
    }
    sink.tricolor_end();
    Ok(())
}
