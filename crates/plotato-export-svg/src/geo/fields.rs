use super::orthographic::orthographic_clip_polyline;
use super::paths::append_mapped_polyline;
use crate::SvgError;
use crate::series2d::clip_tri_to_band;
use crate::util::{DataMapper2D, push_opacity_attr, resolve_vmin_vmax};
use plotato_core::{
    ColorbarExtend, FigureSpec, compute_contours, compute_tricontours, delaunay_triangulate,
};
use plotato_geo::{
    GeoProjection, prepare_geo_grid_1d, prepare_geo_quadmesh_strips, project_curvilinear_quad,
    project_lonlat_shifted, project_polyline_lonlat_shifted, project_spherical_cell,
    projection_bounds, try_extract_rectilinear_1d,
};
use plotato_style::Color;
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_quadmesh(
    out: &mut String,
    spec: &FigureSpec,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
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
    let is_2d = nr1
        .checked_mul(nc1)
        .is_some_and(|n_corners| x_edges.len() == n_corners && y_edges.len() == n_corners);
    if !is_1d && !is_2d {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.45);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);
    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    if active_ec.is_none() {
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }
    let mut emit_quad = |val: f64, [p0, p1, p2, p3]: [[f64; 2]; 4]| {
        let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
            mapper.map_point(p0[0], p0[1]),
            mapper.map_point(p1[0], p1[1]),
            mapper.map_point(p2[0], p2[1]),
            mapper.map_point(p3[0], p3[1]),
        ) else {
            return;
        };
        let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            return;
        }
        let rgb = col.to_svg_rgb();
        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
            s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1
        );
        push_opacity_attr(out, "fill-opacity", fill_alpha);
        if let Some(ec) = active_ec {
            let sa = (ec.a * eff_alpha).clamp(0.0, 1.0);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{eff_lw:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", sa);
        } else {
            let _ = write!(out, " stroke=\"{rgb}\" stroke-width=\"0.25\"");
            push_opacity_attr(out, "stroke-opacity", fill_alpha);
        }
        out.push_str("/>\n");
    };

    if is_1d {
        let strips = prepare_geo_quadmesh_strips(x_edges, ncols, projection, center_lon);
        for r in 0..nrows {
            let lat0 = y_edges[r];
            let lat1 = y_edges[r + 1];
            for strip in &strips {
                let val = z[r * ncols + strip.src_col];
                if !val.is_finite() {
                    continue;
                }
                let Some(p0) = project_lonlat_shifted(strip.lon0, lat0, projection, center_lon)
                else {
                    continue;
                };
                let Some(p1) = project_lonlat_shifted(strip.lon1, lat0, projection, center_lon)
                else {
                    continue;
                };
                let Some(p2) = project_lonlat_shifted(strip.lon1, lat1, projection, center_lon)
                else {
                    continue;
                };
                let Some(p3) = project_lonlat_shifted(strip.lon0, lat1, projection, center_lon)
                else {
                    continue;
                };
                let min_px = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
                let max_px = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
                if max_px - min_px > jump_x {
                    continue;
                }
                let min_py = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
                let max_py = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
                if max_py - min_py > jump_y {
                    continue;
                }
                emit_quad(val, [p0, p1, p2, p3]);
            }
        }
    } else {
        let corner_ll = |r: usize, c: usize| -> (f64, f64) {
            let idx = r * nc1 + c;
            (x_edges[idx], y_edges[idx])
        };
        for r in 0..nrows {
            for c in 0..ncols {
                let val = z[r * ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let corners = [
                    corner_ll(r, c),
                    corner_ll(r, c + 1),
                    corner_ll(r + 1, c + 1),
                    corner_ll(r + 1, c),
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
    if active_ec.is_none() {
        out.push_str("</g>\n");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_mesh(
    out: &mut String,
    spec: &FigureSpec,
    lons: &[f64],
    lats: &[f64],
    cell_offsets: &[usize],
    values: &[f64],
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if values.is_empty() || cell_offsets.len() != values.len() + 1 || lons.len() != lats.len() {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(values, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);
    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    if active_ec.is_none() {
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }
    for (cell_idx, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let start = cell_offsets[cell_idx];
        let end = cell_offsets[cell_idx + 1];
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
        let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            continue;
        }
        let rgb = col.to_svg_rgb();

        for ring in rings {
            let mut pts_str = String::new();
            let mut count = 0usize;
            for &[px, py] in &ring {
                if let Some((sx, sy)) = mapper.map_point(px, py) {
                    if count > 0 {
                        pts_str.push(' ');
                    }
                    let _ = write!(pts_str, "{sx:.2},{sy:.2}");
                    count += 1;
                }
            }
            if count < 3 {
                continue;
            }
            let _ = write!(out, "<polygon points=\"{pts_str}\" fill=\"{rgb}\"");
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            if let Some(ec) = active_ec {
                let sa = (ec.a * eff_alpha).clamp(0.0, 1.0);
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{eff_lw:.2}\" stroke-linejoin=\"round\"",
                    ec.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
            } else {
                let _ = write!(out, " stroke=\"{rgb}\" stroke-width=\"0.25\"");
                push_opacity_attr(out, "stroke-opacity", fill_alpha);
            }
            out.push_str("/>\n");
        }
    }
    if active_ec.is_none() {
        out.push_str("</g>\n");
    }
    Ok(())
}

fn orient_geo_grid<'a>(
    data: &'a [f64],
    nrows: usize,
    ncols: usize,
    origin_lower: bool,
) -> std::borrow::Cow<'a, [f64]> {
    if origin_lower {
        std::borrow::Cow::Borrowed(data)
    } else {
        let mut flipped = Vec::with_capacity(data.len());
        for r in 0..nrows {
            let src_r = nrows - 1 - r;
            flipped.extend_from_slice(&data[src_r * ncols..(src_r + 1) * ncols]);
        }
        std::borrow::Cow::Owned(flipped)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_image(
    out: &mut String,
    spec: &FigureSpec,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    origin_lower: bool,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let Some(n_cells) = nrows.checked_mul(ncols) else {
        return Ok(());
    };
    if nrows == 0 || ncols == 0 || data.len() != n_cells {
        return Ok(());
    }
    let [xmin, xmax, ymin, ymax] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
    let x_edges: Vec<f64> = (0..=ncols)
        .map(|c| xmin + (xmax - xmin) * (c as f64 / ncols as f64))
        .collect();
    let y_edges: Vec<f64> = (0..=nrows)
        .map(|r| ymin + (ymax - ymin) * (r as f64 / nrows as f64))
        .collect();
    let z_oriented = orient_geo_grid(data, nrows, ncols, origin_lower);
    render_geo_quadmesh(
        out,
        spec,
        &x_edges,
        &y_edges,
        &z_oriented,
        nrows,
        ncols,
        colormap,
        vmin,
        vmax,
        alpha,
        None,
        None,
        projection,
        center_lon,
        mapper,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_contour(
    out: &mut String,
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
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let Some(n_cells) = nrows.checked_mul(ncols) else {
        return Ok(());
    };
    if nrows < 2 || ncols < 2 || z.len() != n_cells {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == n_cells && y.len() == n_cells;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let rectilinear_bands = if is_1d {
        Some(prepare_geo_grid_1d(
            x, y, z, nrows, ncols, projection, center_lon,
        ))
    } else if let Some((x1, y1)) = try_extract_rectilinear_1d(x, y, nrows, ncols) {
        Some(prepare_geo_grid_1d(
            &x1, &y1, z, nrows, ncols, projection, center_lon,
        ))
    } else {
        None
    };
    let cmap = spec.resolve_colormap(colormap)?;
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let n_auto = 8usize;
        let span = if (zmax - zmin).abs() < 1e-15 {
            1.0
        } else {
            zmax - zmin
        };
        resolved_levels = (0..=n_auto)
            .map(|i| zmin + span * (i as f64 / n_auto as f64))
            .collect();
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_inner = resolved_levels.len().saturating_sub(1);
        if n_inner == 0 {
            return Ok(());
        }
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let first = resolved_levels[0];
        let last = resolved_levels[n_inner];
        let lo_sentinel = zmin.min(first) - 1e6;
        let hi_sentinel = zmax.max(last) + 1e6;
        let mut bands: Vec<(f64, f64, Color)> =
            Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
        if extend_min {
            bands.push((lo_sentinel, first, cmap.sample(0.0)));
        }
        for b in 0..n_inner {
            let blo = resolved_levels[b];
            let bhi = resolved_levels[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, hi_sentinel, cmap.sample(1.0)));
        }

        let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
        let jump_x = 0.45 * (xmax_p - xmin_p);
        let jump_y = 0.45 * (ymax_p - ymin_p);
        let mut band_paths = vec![String::new(); bands.len()];
        let last_band_idx = bands.len() - 1;

        let mut emit_filled_grid =
            |gx: &[f64], gy: &[f64], gz: &[f64], g_rows: usize, g_cols: usize, g_is_1d: bool| {
                let get_pt = |r: usize, c: usize| -> ([f64; 2], f64) {
                    let v = gz[r * g_cols + c];
                    if g_is_1d {
                        ([gx[c], gy[r]], v)
                    } else {
                        let idx = r * g_cols + c;
                        ([gx[idx], gy[idx]], v)
                    }
                };

                for r in 0..(g_rows - 1) {
                    for c in 0..(g_cols - 1) {
                        let (p0, v0) = get_pt(r, c);
                        let (p1, v1) = get_pt(r, c + 1);
                        let (p2, v2) = get_pt(r + 1, c + 1);
                        let (p3, v3) = get_pt(r + 1, c);
                        if !v0.is_finite()
                            || !v1.is_finite()
                            || !v2.is_finite()
                            || !v3.is_finite()
                            || !p0[0].is_finite()
                            || !p0[1].is_finite()
                            || !p1[0].is_finite()
                            || !p1[1].is_finite()
                            || !p2[0].is_finite()
                            || !p2[1].is_finite()
                            || !p3[0].is_finite()
                            || !p3[1].is_finite()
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
                            for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                                if extend_min && b == 0 {
                                    if tmin >= first {
                                        continue;
                                    }
                                } else if extend_max && b == last_band_idx {
                                    if tmax <= last {
                                        continue;
                                    }
                                } else if tmax < blo || tmin > bhi {
                                    continue;
                                }
                                let poly = clip_tri_to_band(tri, blo, bhi);
                                if poly.len() < 3 {
                                    continue;
                                }
                                let mut proj_pts = Vec::with_capacity(poly.len());
                                let mut min_px = f64::INFINITY;
                                let mut max_px = f64::NEG_INFINITY;
                                let mut min_py = f64::INFINITY;
                                let mut max_py = f64::NEG_INFINITY;
                                let mut all_ok = true;
                                for &(lon, lat) in &poly {
                                    if let Some([px, py]) =
                                        project_lonlat_shifted(lon, lat, projection, center_lon)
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
                                let mut mapped = Vec::with_capacity(proj_pts.len());
                                for &(px, py) in &proj_pts {
                                    if let Some(mp) = mapper.map_point(px, py) {
                                        mapped.push(mp);
                                    } else {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if !all_ok || mapped.len() < 3 {
                                    continue;
                                }
                                let path = &mut band_paths[b];
                                if !path.is_empty() {
                                    path.push(' ');
                                }
                                let _ = write!(path, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                                for &(mx, my) in &mapped[1..] {
                                    let _ = write!(path, " L {mx:.2} {my:.2}");
                                }
                                path.push_str(" Z");
                            }
                        }
                    }
                }
            };

        if let Some(ref grid_bands) = rectilinear_bands {
            for gb in grid_bands {
                emit_filled_grid(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols, true);
            }
        } else {
            emit_filled_grid(x, y, z, nrows, ncols, is_1d);
        }

        for ((_, _, col), path_d) in bands.into_iter().zip(band_paths) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str("/>\n");
        }
    } else {
        let lw = linewidth.max(0.5);
        let mut emit_line_contours = |gx: &[f64], gy: &[f64], gz: &[f64], gr: usize, gc: usize| {
            let contour_levels = compute_contours(gx, gy, gz, gr, gc, &resolved_levels);
            for cl in contour_levels {
                let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
                let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
                if stroke_alpha <= 0.0 {
                    continue;
                }
                let mut path_d = String::new();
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
                    for seg in &segs {
                        append_mapped_polyline(&mut path_d, seg, mapper);
                    }
                }
                if !path_d.is_empty() {
                    let _ = write!(
                        out,
                        "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                        col.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                    out.push_str("/>\n");
                }
            }
        };
        if let Some(ref grid_bands) = rectilinear_bands {
            for gb in grid_bands {
                emit_line_contours(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols);
            }
        } else {
            emit_line_contours(x, y, z, nrows, ncols);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_tricontour(
    out: &mut String,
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
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);
    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let n_auto = 8usize;
        let span = if (zmax - zmin).abs() < 1e-15 {
            1.0
        } else {
            zmax - zmin
        };
        resolved_levels = (0..=n_auto)
            .map(|i| zmin + span * (i as f64 / n_auto as f64))
            .collect();
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    if filled {
        let n_inner = resolved_levels.len().saturating_sub(1);
        if n_inner == 0 {
            return Ok(());
        }
        let first = resolved_levels[0];
        let last = resolved_levels[n_inner];
        let lo_sentinel = zmin.min(first) - 1e6;
        let hi_sentinel = zmax.max(last) + 1e6;
        let mut bands: Vec<(f64, f64, Color)> = Vec::with_capacity(n_inner + 2);
        bands.push((lo_sentinel, first, cmap.sample(0.0)));
        for b in 0..n_inner {
            let blo = resolved_levels[b];
            let bhi = resolved_levels[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            bands.push((blo, bhi, col));
        }
        bands.push((last, hi_sentinel, cmap.sample(1.0)));

        let mut band_paths = vec![String::new(); bands.len()];
        let last_band_idx = bands.len() - 1;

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
            for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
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
                let poly = clip_tri_to_band(&tri, blo, bhi);
                if poly.len() < 3 {
                    continue;
                }
                let mut proj_pts = Vec::with_capacity(poly.len());
                let mut min_px = f64::INFINITY;
                let mut max_px = f64::NEG_INFINITY;
                let mut min_py = f64::INFINITY;
                let mut max_py = f64::NEG_INFINITY;
                let mut all_ok = true;
                for &(plon, plat) in &poly {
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
                let mut mapped = Vec::with_capacity(proj_pts.len());
                for &(px, py) in &proj_pts {
                    if let Some(mp) = mapper.map_point(px, py) {
                        mapped.push(mp);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok || mapped.len() < 3 {
                    continue;
                }
                let path = &mut band_paths[b];
                if !path.is_empty() {
                    path.push(' ');
                }
                let _ = write!(path, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                for &(mx, my) in &mapped[1..] {
                    let _ = write!(path, " L {mx:.2} {my:.2}");
                }
                path.push_str(" Z");
            }
        }

        for ((_, _, col), path_d) in bands.into_iter().zip(band_paths) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str("/>\n");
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
            compute_tricontours(&lon[..n], &lat[..n], &z[..n], &valid_tris, &resolved_levels);
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        for cl in contour_levels {
            let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
            let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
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
                for seg in &segs {
                    append_mapped_polyline(&mut path_d, seg, mapper);
                }
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    col.to_svg_rgb()
                );
                if neg_dashed && cl.level < 0.0 {
                    out.push_str(" stroke-dasharray=\"4.5,3\"");
                }
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                out.push_str("/>\n");
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_tricolor(
    out: &mut String,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let has_edges = edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0) && edgewidth > 0.0;
    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    if !has_edges {
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }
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
        let col = cmap.sample(mapper.color_norm.normalize(z_mean, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);

        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"",
            s0.0, s0.1, s1.0, s1.1, s2.0, s2.1
        );
        if fill_alpha > 0.0 {
            let _ = write!(out, " fill=\"{}\"", col.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fill_alpha);
        } else {
            out.push_str(" fill=\"none\"");
        }
        if has_edges && let Some(ec) = edgecolor {
            let sa = (ec.a * eff_alpha).clamp(0.0, 1.0);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", sa);
        }
        out.push_str("/>\n");
    }
    if !has_edges {
        out.push_str("</g>\n");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_layout::Rect;
    use std::borrow::Cow;

    #[test]
    fn orient_geo_grid_borrows_lower_origin_and_flips_upper_origin() {
        let grid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let lower = orient_geo_grid(&grid, 2, 3, true);
        assert!(matches!(lower, Cow::Borrowed(_)));
        assert_eq!(lower.as_ref(), &grid);

        let upper = orient_geo_grid(&grid, 2, 3, false);
        assert!(matches!(upper, Cow::Owned(_)));
        assert_eq!(upper.as_ref(), &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn render_geo_image_lower_and_upper_origin_match_flipped_rows_and_guard_overflow() {
        let spec = FigureSpec::subplots(1, 1);
        let scale = ScaleKind::Linear;
        let norm = ColorNorm::Linear;
        let mapper = DataMapper2D {
            plot_box: Rect::new(0.0, 0.0, 200.0, 100.0),
            x_bounds: (-180.0, 180.0),
            y_bounds: (-90.0, 90.0),
            xscale: &scale,
            yscale: &scale,
            invert_x: false,
            invert_y: false,
            color_norm: &norm,
        };
        let lower_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let upper_data = [4.0, 5.0, 6.0, 1.0, 2.0, 3.0];

        let mut svg_lower = String::new();
        render_geo_image(
            &mut svg_lower,
            &spec,
            &lower_data,
            2,
            3,
            Some([-90.0, 90.0, -45.0, 45.0]),
            "viridis",
            None,
            None,
            true,
            1.0,
            GeoProjection::PlateCarree,
            0.0,
            &mapper,
        )
        .unwrap();

        let mut svg_upper = String::new();
        render_geo_image(
            &mut svg_upper,
            &spec,
            &upper_data,
            2,
            3,
            Some([-90.0, 90.0, -45.0, 45.0]),
            "viridis",
            None,
            None,
            false,
            1.0,
            GeoProjection::PlateCarree,
            0.0,
            &mapper,
        )
        .unwrap();

        assert!(!svg_lower.is_empty());
        assert_eq!(svg_lower, svg_upper);

        // Overflowing dimensions return Ok(()) with empty output without panicking or allocating.
        let half = 1usize << (usize::BITS / 2);
        let mut svg_overflow = String::new();
        render_geo_image(
            &mut svg_overflow,
            &spec,
            &[],
            half,
            half,
            None,
            "viridis",
            None,
            None,
            true,
            1.0,
            GeoProjection::PlateCarree,
            0.0,
            &mapper,
        )
        .unwrap();
        assert!(svg_overflow.is_empty());
    }
}
