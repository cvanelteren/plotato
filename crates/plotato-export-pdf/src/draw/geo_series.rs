//! Geographic series, rasters, and cartographic patch rendering.

use super::axes_2d::*;
use super::geo::*;
use super::prelude::*;
use super::primitives::*;
use super::series_2d::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_series(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let (px_min, px_max, py_min, py_max) = projection_bounds(projection);
    let jump_thresh = 0.45 * (px_max - px_min).abs().max(1e-6);
    let jump_thresh_y = 0.45 * (py_max - py_min).abs().max(1e-6);
    let is_wrap_jump = |a: [f64; 2], b: [f64; 2]| -> bool {
        (b[0] - a[0]).abs() > jump_thresh || (b[1] - a[1]).abs() > jump_thresh_y
    };

    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let c = color.with_alpha(color.a * *alpha);
            let pairs: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();
            if *linestyle != LineStyle::None && *linewidth > 0.0 {
                let dash = linestyle.dash_array(*linewidth);
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                };
                for seg in segs {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, c, *linewidth, &dash, false);
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r = 0.5 * *markersize;
                let mfc_base = markerfacecolor.unwrap_or(*color);
                let mfc = mfc_base.with_alpha(mfc_base.a * *alpha);
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if markeredgecolor.is_some() { 0.8 } else { 0.0 });
                let medge = markeredgecolor
                    .filter(|ec| ec.a > 0.0 && (mew > 0.0 || marker.is_stroke_only()))
                    .map(|ec| (ec.with_alpha(ec.a * *alpha), mew));
                for &(lon, lat) in &pairs {
                    if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon)
                        && let Some(mp) = mapper.map_point(p[0], p[1])
                    {
                        draw_marker(surface, mp[0], mp[1], r, *marker, mfc, medge);
                    }
                }
            }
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
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let cmap = c_values.as_ref().map(|_| {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                resolve_colormap(spec, name, &theme.cmap_sequential)
            });
            let (cmin, cmax) = if let Some(cv) = c_values {
                let (dmin, dmax) = finite_minmax(cv);
                (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
            } else {
                (0.0, 1.0)
            };
            let default_area = theme.marker_size * theme.marker_size;
            let edge = edgecolor
                .filter(|ec| ec.a > 0.0 && (*edgewidth > 0.0 || marker.is_stroke_only()))
                .map(|ec| (ec.with_alpha(ec.a * *alpha), (*edgewidth).max(0.0)));

            if *marker != MarkerShape::None {
                if marker.is_stroke_only() {
                    let is_hv_line = matches!(marker, MarkerShape::HLine | MarkerShape::VLine);
                    let mut batcher =
                        StrokePathBatcher::with_capacity(if c_values.is_some() { 256 } else { 4 });
                    let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
                    for i in 0..n {
                        let Some(proj_pt) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some([cx, cy]) = mapper.map_point(proj_pt[0], proj_pt[1]) else {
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
                        let r = 0.5 * area.sqrt();
                        let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                            let val = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !val.is_finite() {
                                continue;
                            }
                            let base = cm.sample(color_norm.normalize(val, cmin, cmax));
                            base.with_alpha(base.a * *alpha)
                        } else {
                            color.with_alpha(color.a * *alpha)
                        };
                        let bucket_col =
                            edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
                        let sw = if is_hv_line {
                            (r * 0.45).max(edge_w).max(0.8)
                        } else {
                            edge.filter(|(_, w)| *w > 0.0)
                                .map(|(_, w)| w)
                                .unwrap_or(1.1)
                                .max(0.8)
                        };
                        push_marker_to_builder(
                            batcher.bucket_mut(bucket_col, sw),
                            cx as f32,
                            cy as f32,
                            r as f32,
                            *marker,
                        );
                    }
                    let cap = if is_hv_line {
                        LineCap::Butt
                    } else {
                        LineCap::Round
                    };
                    batcher.flush_stroke_cap(surface, cap);
                } else {
                    let mut batcher =
                        ColorPathBatcher::with_capacity(if c_values.is_some() { 256 } else { 1 });
                    for i in 0..n {
                        let Some(proj_pt) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some([cx, cy]) = mapper.map_point(proj_pt[0], proj_pt[1]) else {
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
                        let r = 0.5 * area.sqrt();
                        let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                            let val = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !val.is_finite() {
                                continue;
                            }
                            let base = cm.sample(color_norm.normalize(val, cmin, cmax));
                            base.with_alpha(base.a * *alpha)
                        } else {
                            color.with_alpha(color.a * *alpha)
                        };
                        push_marker_to_builder(
                            batcher.bucket_mut(fill),
                            cx as f32,
                            cy as f32,
                            r as f32,
                            *marker,
                        );
                    }
                    batcher.flush_fill_stroke(surface, edge, None);
                }
            }
        }

        SeriesSpec::QuadMesh {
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
        } => {
            if *nrows == 0 || *ncols == 0 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let nc1 = *ncols + 1;
            let nr1 = *nrows + 1;
            let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
            let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
            if !is_1d && !is_2d {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.45);
            let edge_opt = edgecolor
                .filter(|c| c.a > 0.0 && eff_lw > 0.0)
                .map(|c| (c.with_alpha(c.a * a_mul), eff_lw));

            let mut batcher = ColorPathBatcher::with_capacity(256);
            let mut push_cell = |val: f64, [p0, p1, p2, p3]: [[f64; 2]; 4]| {
                let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
                    mapper.map_point(p0[0], p0[1]),
                    mapper.map_point(p1[0], p1[1]),
                    mapper.map_point(p2[0], p2[1]),
                    mapper.map_point(p3[0], p3[1]),
                ) else {
                    return;
                };
                let col = cmap.sample(color_norm.normalize(val, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                if fill.a <= 0.0 {
                    return;
                }
                push_polygon_to_builder(batcher.bucket_mut(fill), &[m0, m1, m2, m3]);
            };

            if is_1d {
                let strips = plotato_geo::prepare_geo_quadmesh_strips(
                    x_edges, *ncols, projection, center_lon,
                );
                for r in 0..*nrows {
                    let lat0 = y_edges[r];
                    let lat1 = y_edges[r + 1];
                    for strip in &strips {
                        let val = z[r * *ncols + strip.src_col];
                        if !val.is_finite() {
                            continue;
                        }
                        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                            project_lonlat_shifted(strip.lon0, lat0, projection, center_lon),
                            project_lonlat_shifted(strip.lon1, lat0, projection, center_lon),
                            project_lonlat_shifted(strip.lon1, lat1, projection, center_lon),
                            project_lonlat_shifted(strip.lon0, lat1, projection, center_lon),
                        ) else {
                            continue;
                        };
                        let min_px = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
                        let max_px = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
                        let min_py = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
                        let max_py = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
                        if max_px - min_px > jump_thresh || max_py - min_py > jump_thresh_y {
                            continue;
                        }
                        push_cell(val, [p0, p1, p2, p3]);
                    }
                }
            } else {
                let corner_ll = |r: usize, c: usize| -> (f64, f64) {
                    let idx = r * nc1 + c;
                    (x_edges[idx], y_edges[idx])
                };
                for r in 0..*nrows {
                    for c in 0..*ncols {
                        let val = z[r * *ncols + c];
                        if !val.is_finite() {
                            continue;
                        }
                        let corners = [
                            corner_ll(r, c),
                            corner_ll(r, c + 1),
                            corner_ll(r + 1, c + 1),
                            corner_ll(r + 1, c),
                        ];
                        let Some(quad) = plotato_geo::project_curvilinear_quad(
                            corners,
                            projection,
                            center_lon,
                            jump_thresh,
                            jump_thresh_y,
                        ) else {
                            continue;
                        };
                        push_cell(val, quad);
                    }
                }
            }
            let seam_sw = (edge_opt.is_none() && a_mul >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(surface, edge_opt, seam_sw);
        }

        SeriesSpec::GeoMesh {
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
        } => {
            if values.is_empty()
                || cell_offsets.len() != values.len() + 1
                || lons.len() != lats.len()
            {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(values);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
            let edge_opt = edgecolor
                .filter(|c| c.a > 0.0 && eff_lw > 0.0)
                .map(|c| (c.with_alpha(c.a * a_mul), eff_lw));

            let mut batcher = ColorPathBatcher::with_capacity(256);
            for (ci, &val) in values.iter().enumerate() {
                if !val.is_finite() {
                    continue;
                }
                let start = cell_offsets[ci];
                let end = cell_offsets[ci + 1];
                if end < start + 3 || end > lons.len() {
                    continue;
                }
                let rings = plotato_geo::project_spherical_cell(
                    &lons[start..end],
                    &lats[start..end],
                    projection,
                    center_lon,
                    jump_thresh,
                    jump_thresh_y,
                );
                if rings.is_empty() {
                    continue;
                }
                let col = cmap.sample(color_norm.normalize(val, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                if fill.a <= 0.0 {
                    continue;
                }
                for ring in rings {
                    let mapped: Vec<[f64; 2]> = ring
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    if mapped.len() >= 3 {
                        push_polygon_to_builder(batcher.bucket_mut(fill), &mapped);
                    }
                }
            }
            let seam_sw = (edge_opt.is_none() && a_mul >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(surface, edge_opt, seam_sw);
        }

        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let resolved_levels: Vec<f64> = if levels.is_empty() {
                let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    nice
                } else {
                    let nb = 8usize;
                    if *filled {
                        (0..=nb)
                            .map(|i| lo + (i as f64 / nb as f64) * (hi - lo))
                            .collect()
                    } else {
                        (0..nb)
                            .map(|i| lo + (i as f64 + 0.5) / nb as f64 * (hi - lo))
                            .collect()
                    }
                }
            } else {
                levels.iter().copied().filter(|v| v.is_finite()).collect()
            };
            if resolved_levels.is_empty() {
                return Ok(());
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return Ok(());
            }
            let rectilinear_bands = if is_1d {
                Some(plotato_geo::prepare_geo_grid_1d(
                    x, y, z, *nrows, *ncols, projection, center_lon,
                ))
            } else if let Some((x1, y1)) =
                plotato_geo::try_extract_rectilinear_1d(x, y, *nrows, *ncols)
            {
                Some(plotato_geo::prepare_geo_grid_1d(
                    &x1, &y1, z, *nrows, *ncols, projection, center_lon,
                ))
            } else {
                None
            };

            if *filled {
                let mut sorted_levels = resolved_levels.clone();
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }
                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = sorted_levels[0];
                let last = *sorted_levels.last().unwrap();
                let lo_sentinel = dmin.min(first) - 1e6;
                let hi_sentinel = dmax.max(last) + 1e6;
                let n_inner = sorted_levels.len() - 1;
                let mut bands: Vec<(f64, f64, Color)> =
                    Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
                if extend_min {
                    bands.push((lo_sentinel, first, cmap.sample(0.0)));
                }
                for band in 0..n_inner {
                    let b_lo = sorted_levels[band];
                    let b_hi = sorted_levels[band + 1];
                    let mid = 0.5 * (b_lo + b_hi);
                    bands.push((b_lo, b_hi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                if extend_max {
                    bands.push((last, hi_sentinel, cmap.sample(1.0)));
                }

                let mut projected_grids: Vec<(
                    usize,
                    usize,
                    Vec<Option<([f64; 2], [f64; 2], f64)>>,
                )> = Vec::new();
                if let Some(ref grid_bands) = rectilinear_bands {
                    for gb in grid_bands {
                        let mut pg = Vec::with_capacity(gb.nrows * gb.ncols);
                        for r in 0..gb.nrows {
                            for c in 0..gb.ncols {
                                let v = gb.z[r * gb.ncols + c];
                                if !v.is_finite() {
                                    pg.push(None);
                                    continue;
                                }
                                let entry = project_lonlat_shifted(
                                    gb.lons[c], gb.lats[r], projection, center_lon,
                                )
                                .and_then(|proj_p| {
                                    mapper
                                        .map_point(proj_p[0], proj_p[1])
                                        .map(|canvas_p| (proj_p, canvas_p, v))
                                });
                                pg.push(entry);
                            }
                        }
                        projected_grids.push((gb.nrows, gb.ncols, pg));
                    }
                } else {
                    let mut pg = Vec::with_capacity(*nrows * *ncols);
                    for r in 0..*nrows {
                        for c in 0..*ncols {
                            let idx = r * *ncols + c;
                            let v = z[idx];
                            if !v.is_finite() {
                                pg.push(None);
                                continue;
                            }
                            let (lon, lat) = if is_1d {
                                (x[c], y[r])
                            } else {
                                (x[idx], y[idx])
                            };
                            let entry = project_lonlat_shifted(lon, lat, projection, center_lon)
                                .and_then(|proj_p| {
                                    mapper
                                        .map_point(proj_p[0], proj_p[1])
                                        .map(|canvas_p| (proj_p, canvas_p, v))
                                });
                            pg.push(entry);
                        }
                    }
                    projected_grids.push((*nrows, *ncols, pg));
                }

                let last_band_idx = bands.len() - 1;
                for (band_idx, &(b_lo, b_hi, col)) in bands.iter().enumerate() {
                    let fill_col = col.with_alpha(col.a * *alpha);
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    for (gr, gc, projected_grid) in &projected_grids {
                        for r in 0..(*gr - 1) {
                            let row0 = r * *gc;
                            let row1 = (r + 1) * *gc;
                            for c in 0..(*gc - 1) {
                                let (
                                    Some((pr0, m0, v0)),
                                    Some((pr1, m1, v1)),
                                    Some((pr2, m2, v2)),
                                    Some((pr3, m3, v3)),
                                ) = (
                                    projected_grid[row0 + c],
                                    projected_grid[row0 + c + 1],
                                    projected_grid[row1 + c + 1],
                                    projected_grid[row1 + c],
                                )
                                else {
                                    continue;
                                };
                                if is_wrap_jump(pr0, pr1)
                                    || is_wrap_jump(pr1, pr2)
                                    || is_wrap_jump(pr2, pr3)
                                    || is_wrap_jump(pr3, pr0)
                                {
                                    continue;
                                }
                                for tri in [
                                    [(m0, v0), (m1, v1), (m2, v2)],
                                    [(m0, v0), (m2, v2), (m3, v3)],
                                ] {
                                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                                    if extend_min && band_idx == 0 {
                                        if tmin >= first {
                                            continue;
                                        }
                                    } else if extend_max && band_idx == last_band_idx {
                                        if tmax <= last {
                                            continue;
                                        }
                                    } else if tmax < b_lo || tmin > b_hi {
                                        continue;
                                    }
                                    let clipped = clip_tri_scalar_band(&tri, b_lo, b_hi);
                                    if clipped.len() >= 3 {
                                        push_polygon_to_builder(&mut pb, &clipped);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let lw = linewidth.max(0.4);
                let custom_ls = linestyles.as_deref().filter(|v| !v.is_empty());
                let mut draw_line_contours =
                    |gx: &[f64], gy: &[f64], gz: &[f64], gr: usize, gc: usize| {
                        let contours = compute_contours(gx, gy, gz, gr, gc, &resolved_levels);
                        for (level_idx, cl) in contours.into_iter().enumerate() {
                            let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
                            if level_ls == Some(LineStyle::None) {
                                continue;
                            }
                            let dash = level_ls.map(|ls| ls.dash_array(lw)).unwrap_or_default();
                            let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                            let stroke_col = col.with_alpha(col.a * *alpha);
                            for poly in cl.polylines {
                                let pairs: Vec<(f64, f64)> =
                                    poly.into_iter().map(|p| (p[0], p[1])).collect();
                                let segs = if let GeoProjection::Orthographic {
                                    center_lon: ortho_lon,
                                    center_lat: ortho_lat,
                                } = projection
                                {
                                    orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                                } else {
                                    project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                                };
                                for seg in segs {
                                    let mapped: Vec<[f64; 2]> = seg
                                        .iter()
                                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                                        .collect();
                                    stroke_polyline(surface, &mapped, stroke_col, lw, &dash, false);
                                }
                            }
                        }
                    };
                if let Some(ref grid_bands) = rectilinear_bands {
                    for gb in grid_bands {
                        draw_line_contours(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols);
                    }
                } else {
                    draw_line_contours(x, y, z, *nrows, *ncols);
                }
            }
        }

        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let c = color.with_alpha(color.a * *alpha);
            if c.a <= 0.0 {
                return Ok(());
            }
            let mut max_mag = 0.0_f64;
            for i in 0..n {
                if u[i].is_finite() && v[i].is_finite() {
                    max_mag = max_mag.max(u[i].hypot(v[i]));
                }
            }
            if max_mag <= 0.0 {
                return Ok(());
            }
            let lw = linewidth.max(0.6);
            let target_max_pt = (mapper.plot_box.width.min(mapper.plot_box.height)
                / ((n as f64).sqrt().max(2.0) * 1.4))
                .clamp(10.0, 26.0);
            let sx_scale =
                mapper.plot_box.width / (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
            let sy_scale =
                mapper.plot_box.height / (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
            let sx_sign = if mapper.invert_x { -1.0 } else { 1.0 };
            let sy_sign = if mapper.invert_y { 1.0 } else { -1.0 };

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let mag = u[i].hypot(v[i]);
                if !mag.is_finite() || mag <= 1e-12 {
                    continue;
                }
                let Some(p0) = project_lonlat_shifted(x[i], y[i], projection, center_lon) else {
                    continue;
                };
                let Some(m0) = mapper.map_point(p0[0], p0[1]) else {
                    continue;
                };
                let Some([ut, vt]) =
                    transform_vector(x[i], y[i], u[i], v[i], projection, center_lon)
                else {
                    continue;
                };
                let vx_s = ut * sx_scale * sx_sign;
                let vy_s = vt * sy_scale * sy_sign;
                let vlen = vx_s.hypot(vy_s);
                if !vlen.is_finite() || vlen <= 1e-12 {
                    continue;
                }
                let m1 = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
                    [m0[0] + vx_s * s, m0[1] + vy_s * s]
                } else {
                    let desired = (mag / max_mag) * target_max_pt;
                    [
                        m0[0] + (vx_s / vlen) * desired,
                        m0[1] + (vy_s / vlen) * desired,
                    ]
                };
                let hl = head_length.max(1.5);
                let hw = head_width.max(1.0);
                if let Some(base) = draw_arrowhead(surface, m0, m1, c, hl, hw, 0.65) {
                    stroke_line(
                        surface,
                        m0[0],
                        m0[1],
                        base[0],
                        base[1],
                        c,
                        lw,
                        &[],
                        LineCap::Round,
                    );
                }
            }
        }

        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let mut proj_x = Vec::with_capacity(n);
            let mut proj_y = Vec::with_capacity(n);
            for i in 0..n {
                if let Some([px, py]) = project_lonlat_shifted(x[i], y[i], projection, center_lon) {
                    proj_x.push(px);
                    proj_y.push(py);
                }
            }
            let cells = compute_hexbin(&proj_x, &proj_y, *gridsize);
            if cells.is_empty() {
                return Ok(());
            }
            let mut dmin = f64::INFINITY;
            let mut dmax = f64::NEG_INFINITY;
            for cell in &cells {
                let c = cell.count as f64;
                dmin = dmin.min(c);
                dmax = dmax.max(c);
            }
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(dmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(dmax);
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            for cell in &cells {
                let t = norm.normalize(cell.count as f64, lo, hi);
                let col = cmap.sample(t);
                let fill = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0));
                if fill.a <= 0.0 {
                    continue;
                }
                let mut pts = [[0.0_f64; 2]; 6];
                let mut valid = true;
                for (k, &[vx, vy]) in cell.vertices.iter().enumerate() {
                    if let Some(mp) = mapper.map_point(vx, vy) {
                        pts[k] = mp;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    fill_stroke_polygon(surface, &pts, Some(fill), Some((fill, 0.35)));
                }
            }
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
            arrow_size,
            alpha,
            vmin,
            vmax,
            linewidth_range,
            linewidth_field,
            ..
        } => {
            let streamlines = compute_geo_streamlines(
                x,
                y,
                u,
                v,
                linewidth_field.as_deref(),
                *nrows,
                *ncols,
                *density,
                projection,
                center_lon,
                lonlim,
                latlim,
                boundinglat,
            );
            if streamlines.is_empty() {
                return Ok(());
            }
            let cmap = colormap
                .as_deref()
                .map(|name| resolve_colormap(spec, name, &theme.cmap_sequential));
            let (smin, smax) = if cmap.is_some() || linewidth_range.is_some() {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for st in &streamlines {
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
            let base_lw = linewidth.max(0.5);
            let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
            let a_mul = alpha.clamp(0.0, 1.0);
            let head_len = arrow_size.max(3.5);
            let head_hw = 0.42 * head_len;

            for st in &streamlines {
                for (seg_idx, seg) in st.segments.iter().enumerate() {
                    let spds = &st.speed_segments[seg_idx];
                    let wds = st.width_segments.get(seg_idx);
                    let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(seg.len());
                    let mut mapped_sp: Vec<f64> = Vec::with_capacity(seg.len());
                    let mut mapped_wd: Vec<Option<f64>> = Vec::with_capacity(seg.len());
                    for (k, &[px, py]) in seg.iter().enumerate() {
                        if let Some(mp) = mapper.map_point(px, py) {
                            mapped.push(mp);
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
                                *linewidth_range,
                                smin,
                                smax,
                                color_norm,
                            );
                            let col = if let Some(ref cm) = cmap {
                                cm.sample(color_norm.normalize(sp, smin, smax))
                            } else {
                                base_col
                            };
                            let sc = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0));
                            stroke_line(
                                surface,
                                mapped[k][0],
                                mapped[k][1],
                                mapped[k + 1][0],
                                mapped[k + 1][1],
                                sc,
                                seg_lw,
                                &[],
                                LineCap::Round,
                            );
                        }
                    } else {
                        let line_c = base_col.with_alpha((base_col.a * a_mul).clamp(0.0, 1.0));
                        stroke_polyline(surface, &mapped, line_c, base_lw, &[], false);
                    }
                    if *arrow_size > 0.0 {
                        for anchor in stream_arrow_anchors(&mapped, head_len) {
                            let sp = mapped_sp.get(anchor.vertex_idx).copied().unwrap_or(0.0);
                            let flw = mapped_wd.get(anchor.vertex_idx).copied().flatten();
                            let seg_lw = resolve_stream_segment_linewidth(
                                sp,
                                flw,
                                base_lw,
                                *linewidth_range,
                                smin,
                                smax,
                                color_norm,
                            );
                            let scale_h = if vary_lw {
                                (seg_lw / base_lw.max(0.5)).sqrt().clamp(0.75, 1.45)
                            } else {
                                1.0
                            };
                            let acol = if let Some(ref cm) = cmap {
                                cm.sample(color_norm.normalize(sp, smin, smax))
                            } else {
                                base_col
                            };
                            let fa = (acol.a * a_mul).clamp(0.0, 1.0);
                            if fa > 0.0 {
                                let hl = head_len * scale_h;
                                let hw = head_hw * scale_h;
                                let ux = anchor.dir[0];
                                let uy = anchor.dir[1];
                                let px = -uy;
                                let py = ux;
                                let tip =
                                    [anchor.pos[0] + 0.5 * hl * ux, anchor.pos[1] + 0.5 * hl * uy];
                                let base =
                                    [anchor.pos[0] - 0.5 * hl * ux, anchor.pos[1] - 0.5 * hl * uy];
                                let b1 = [base[0] + px * hw, base[1] + py * hw];
                                let b2 = [base[0] - px * hw, base[1] - py * hw];
                                fill_stroke_polygon(
                                    surface,
                                    &[tip, b1, b2],
                                    Some(acol.with_alpha(fa)),
                                    None,
                                );
                            }
                        }
                    }
                }
            }
        }

        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            if n < 2 {
                return Ok(());
            }
            let a_mul = alpha.clamp(0.0, 1.0);
            let fill = color.with_alpha((color.a * a_mul).clamp(0.0, 1.0));
            let stroke = edgecolor
                .filter(|ec| (ec.a * a_mul) > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha((ec.a * a_mul).clamp(0.0, 1.0)), *edgewidth));
            let eff_hatch = effective_hatch(*hatch, axes_hatch);
            let hcol = hatch_stroke_color(*edgecolor, a_mul, theme);

            let mut run_top: Vec<[f64; 2]> = Vec::new();
            let mut run_bot: Vec<[f64; 2]> = Vec::new();
            let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

            let flush_run = |surface: &mut Surface<'_>,
                             top: &mut Vec<[f64; 2]>,
                             bot: &mut Vec<[f64; 2]>|
             -> Result<(), PdfError> {
                if top.len() >= 2 {
                    let mut poly = std::mem::take(top);
                    poly.extend(bot.drain(..).rev());
                    if fill.a > 0.0 {
                        fill_stroke_polygon(surface, &poly, Some(fill), None);
                    }
                    if !eff_hatch.is_none()
                        && let Some(bounds) = polygon_bounds(&poly)
                    {
                        let poly_path = build_polygon_path(&poly);
                        draw_hatch_in_path(
                            surface,
                            poly_path.as_ref(),
                            bounds,
                            mapper.plot_box,
                            eff_hatch,
                            hcol,
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_polygon(surface, &poly, None, stroke);
                    }
                } else {
                    top.clear();
                    bot.clear();
                }
                Ok(())
            };

            for i in 0..n {
                let Some(p1) = project_lonlat_shifted(x[i], y1[i], projection, center_lon) else {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                };
                let Some(p2) = project_lonlat_shifted(x[i], y2[i], projection, center_lon) else {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                };
                if is_wrap_jump(p1, p2) {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                }
                let (Some(s1), Some(s2)) = (
                    mapper.map_point(p1[0], p1[1]),
                    mapper.map_point(p2[0], p2[1]),
                ) else {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                    prev_proj = None;
                    continue;
                };
                if let Some((prev1, prev2)) = prev_proj
                    && (is_wrap_jump(prev1, p1) || is_wrap_jump(prev2, p2))
                {
                    flush_run(surface, &mut run_top, &mut run_bot)?;
                }
                run_top.push(s1);
                run_bot.push(s2);
                prev_proj = Some((p1, p2));
            }
            flush_run(surface, &mut run_top, &mut run_bot)?;
        }

        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            increments,
            flip_barb,
            c_values,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return Ok(());
            }
            let cmap = colormap
                .as_deref()
                .map(|name| resolve_colormap(spec, name, &theme.cmap_sequential));
            let (cmin, cmax) = if cmap.is_some() {
                resolve_barb_scalar_bounds(&u[..n], &v[..n], c_values.as_deref(), *vmin, *vmax)
            } else {
                (0.0, 1.0)
            };
            let inc = increments.unwrap_or_default();
            let lw = linewidth.max(0.5);
            let sx_scale =
                mapper.plot_box.width / (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
            let sy_scale =
                mapper.plot_box.height / (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
            let sx_sign = if mapper.invert_x { -1.0 } else { 1.0 };
            let sy_sign = if mapper.invert_y { 1.0 } else { -1.0 };

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let Some(pr0) = project_lonlat_shifted(x[i], y[i], projection, center_lon) else {
                    continue;
                };
                let Some([px, py]) = mapper.map_point(pr0[0], pr0[1]) else {
                    continue;
                };
                let speed = u[i].hypot(v[i]);
                if !speed.is_finite() {
                    continue;
                }

                let pt_col = if let Some(ref cm) = cmap {
                    let scalar = c_values
                        .as_deref()
                        .and_then(|cv| cv.get(i).copied())
                        .unwrap_or(speed);
                    if !scalar.is_finite() {
                        continue;
                    }
                    cm.sample(color_norm.normalize(scalar, cmin, cmax))
                } else {
                    *color
                };
                let eff_alpha = (pt_col.a * *alpha).clamp(0.0, 1.0);
                if eff_alpha <= 0.0 {
                    continue;
                }
                let c = pt_col.with_alpha(eff_alpha);

                let (wx, wy) = if speed > 1e-12 {
                    let Some([ut, vt]) =
                        transform_vector(x[i], y[i], u[i], v[i], projection, center_lon)
                    else {
                        continue;
                    };
                    (ut * sx_scale * sx_sign, vt * sy_scale * sy_sign)
                } else {
                    (0.0, 0.0)
                };
                let flip = resolve_barb_flip(flip_barb.as_ref(), i, true, y[i]);
                let geom = build_barb_geometry(px, py, wx, wy, speed, *length_pt, flip, inc);

                if let Some(r) = geom.calm_radius {
                    fill_stroke_ellipse(surface, px, py, r, r, None, Some((c, lw)));
                    continue;
                }
                if let Some((a, b)) = geom.shaft {
                    stroke_line(surface, a[0], a[1], b[0], b[1], c, lw, &[], LineCap::Round);
                }
                for tri in &geom.flags {
                    fill_stroke_polygon(surface, tri, Some(c), None);
                }
                for &(a, b) in &geom.barbs {
                    stroke_line(surface, a[0], a[1], b[0], b[1], c, lw, &[], LineCap::Round);
                }
            }
        }

        SeriesSpec::TriColor {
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
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(&z[..n]);
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(dmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            let stroke = edgecolor
                .filter(|ec| (ec.a * a_mul) > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha((ec.a * a_mul).clamp(0.0, 1.0)), *edgewidth));
            let mut batcher = ColorPathBatcher::with_capacity(256);
            for &[i0, i1, i2] in tris.iter() {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= n || u1 >= n || u2 >= n {
                    continue;
                }
                let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
                if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    continue;
                }
                let (Some(pr0), Some(pr1), Some(pr2)) = (
                    project_lonlat_shifted(x[u0], y[u0], projection, center_lon),
                    project_lonlat_shifted(x[u1], y[u1], projection, center_lon),
                    project_lonlat_shifted(x[u2], y[u2], projection, center_lon),
                ) else {
                    continue;
                };
                let min_px = pr0[0].min(pr1[0]).min(pr2[0]);
                let max_px = pr0[0].max(pr1[0]).max(pr2[0]);
                let min_py = pr0[1].min(pr1[1]).min(pr2[1]);
                let max_py = pr0[1].max(pr1[1]).max(pr2[1]);
                if max_px - min_px > jump_thresh || max_py - min_py > jump_thresh_y {
                    continue;
                }
                let (Some(p0), Some(p1), Some(p2)) = (
                    mapper.map_point(pr0[0], pr0[1]),
                    mapper.map_point(pr1[0], pr1[1]),
                    mapper.map_point(pr2[0], pr2[1]),
                ) else {
                    continue;
                };
                let col = cmap.sample(color_norm.normalize((z0 + z1 + z2) / 3.0, lo, hi));
                let fill = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0));
                if stroke.is_some() {
                    fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill), stroke);
                } else if fill.a > 0.0 {
                    push_polygon_to_builder(batcher.bucket_mut(fill), &[p0, p1, p2]);
                }
            }
            if stroke.is_none() {
                let seam_sw = (a_mul >= 0.99).then_some(0.2);
                batcher.flush_fill_stroke(surface, None, seam_sw);
            }
        }

        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 3 {
                return Ok(());
            }
            let tris: Cow<'_, [[u32; 3]]> = match triangles.as_deref() {
                Some(t) => Cow::Borrowed(t),
                None => Cow::Owned(delaunay_triangulate(&x[..n], &y[..n])),
            };
            if tris.is_empty() {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (zmin, zmax) = finite_minmax(&z[..n]);
            let mut resolved_levels: Vec<f64> =
                levels.iter().copied().filter(|v| v.is_finite()).collect();
            resolved_levels.sort_by(|a, b| a.total_cmp(b));
            resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            if resolved_levels.is_empty() || (*filled && resolved_levels.len() < 2) {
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
            if resolved_levels.is_empty() {
                return Ok(());
            }
            let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
            let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

            if *filled {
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
                    bands.push((blo, bhi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                bands.push((last, hi_sentinel, cmap.sample(1.0)));

                let mut band_builders: Vec<PathBuilder> =
                    (0..bands.len()).map(|_| PathBuilder::new()).collect();
                let last_band_idx = bands.len() - 1;

                for &[i0, i1, i2] in tris.iter() {
                    let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                    if u0 >= n || u1 >= n || u2 >= n {
                        continue;
                    }
                    let (v0, v1, v2) = (z[u0], z[u1], z[u2]);
                    let (p0, p1, p2) = ([x[u0], y[u0]], [x[u1], y[u1]], [x[u2], y[u2]]);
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
                    if t_max_px - t_min_px > jump_thresh || t_max_py - t_min_py > jump_thresh_y {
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
                        let poly = clip_tri_scalar_band(&tri, blo, bhi);
                        if poly.len() < 3 {
                            continue;
                        }
                        let mut proj_pts = Vec::with_capacity(poly.len());
                        let mut min_px = f64::INFINITY;
                        let mut max_px = f64::NEG_INFINITY;
                        let mut min_py = f64::INFINITY;
                        let mut max_py = f64::NEG_INFINITY;
                        let mut all_ok = true;
                        for &[plon, plat] in &poly {
                            if let Some([px, py]) =
                                project_lonlat_shifted(plon, plat, projection, center_lon)
                            {
                                min_px = min_px.min(px);
                                max_px = max_px.max(px);
                                min_py = min_py.min(py);
                                max_py = max_py.max(py);
                                proj_pts.push([px, py]);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if !all_ok
                            || max_px - min_px > jump_thresh
                            || max_py - min_py > jump_thresh_y
                        {
                            continue;
                        }
                        let mut mapped = Vec::with_capacity(proj_pts.len());
                        for &[px, py] in &proj_pts {
                            if let Some(mp) = mapper.map_point(px, py) {
                                mapped.push(mp);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && mapped.len() >= 3 {
                            push_polygon_to_builder(&mut band_builders[b], &mapped);
                        }
                    }
                }

                for ((_, _, col), pb) in bands.into_iter().zip(band_builders) {
                    let fill_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
                for &[i0, i1, i2] in tris.iter() {
                    let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                    if u0 >= n || u1 >= n || u2 >= n {
                        continue;
                    }
                    if !z[u0].is_finite() || !z[u1].is_finite() || !z[u2].is_finite() {
                        continue;
                    }
                    if let (Some(q0), Some(q1), Some(q2)) = (
                        project_lonlat_shifted(x[u0], y[u0], projection, center_lon),
                        project_lonlat_shifted(x[u1], y[u1], projection, center_lon),
                        project_lonlat_shifted(x[u2], y[u2], projection, center_lon),
                    ) {
                        let min_px = q0[0].min(q1[0]).min(q2[0]);
                        let max_px = q0[0].max(q1[0]).max(q2[0]);
                        let min_py = q0[1].min(q1[1]).min(q2[1]);
                        let max_py = q0[1].max(q1[1]).max(q2[1]);
                        if max_px - min_px > jump_thresh || max_py - min_py > jump_thresh_y {
                            continue;
                        }
                    }
                    valid_tris.push([i0, i1, i2]);
                }

                let contours =
                    compute_tricontours(&x[..n], &y[..n], &z[..n], &valid_tris, &resolved_levels);
                let lw = linewidth.max(0.5);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contours {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if stroke_col.a <= 0.0 {
                        continue;
                    }
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in cl.polylines {
                        let pairs: Vec<(f64, f64)> = poly.iter().map(|p| (p[0], p[1])).collect();
                        let segs = if let GeoProjection::Orthographic {
                            center_lon: ortho_lon,
                            center_lat: ortho_lat,
                        } = projection
                        {
                            orthographic_clip_polyline(&pairs, ortho_lon, ortho_lat)
                        } else {
                            project_polyline_lonlat_shifted(&pairs, projection, center_lon)
                        };
                        for seg in segs {
                            let mapped: Vec<[f64; 2]> = seg
                                .iter()
                                .filter_map(|p| mapper.map_point(p[0], p[1]))
                                .collect();
                            stroke_polyline(surface, &mapped, stroke_col, lw, dash, false);
                        }
                    }
                }
            }
        }

        SeriesSpec::Image {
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
        } => {
            if *nrows == 0 || *ncols == 0 || data.len() != *nrows * *ncols {
                return Ok(());
            }
            let [xmin, xmax, ymin, ymax] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
            if matches!(projection, GeoProjection::PlateCarree)
                && center_lon.abs() < 1e-9
                && xmin >= -180.0
                && xmax <= 180.0
                && xmax > xmin
            {
                render_series_2d(
                    surface,
                    spec,
                    series,
                    mapper,
                    color_norm,
                    HatchPattern::None,
                    theme,
                    fonts,
                )?;
            } else {
                let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
                let (dmin, dmax) = finite_minmax(data);
                let lo = vmin.unwrap_or(dmin);
                let hi = vmax.unwrap_or(dmax);
                let a_mul = alpha.clamp(0.0, 1.0);
                let x_edges: Vec<f64> = (0..=*ncols)
                    .map(|c| xmin + (c as f64 / *ncols as f64) * (xmax - xmin))
                    .collect();
                let strips = plotato_geo::prepare_geo_quadmesh_strips(
                    &x_edges, *ncols, projection, center_lon,
                );
                let dlat = (ymax - ymin) / *nrows as f64;

                for r in 0..*nrows {
                    let (lat0, lat1) = if *origin_lower {
                        (ymin + r as f64 * dlat, ymin + (r + 1) as f64 * dlat)
                    } else {
                        (ymax - (r + 1) as f64 * dlat, ymax - r as f64 * dlat)
                    };
                    for strip in &strips {
                        let val = data[r * *ncols + strip.src_col];
                        if !val.is_finite() {
                            continue;
                        }
                        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                            project_lonlat_shifted(strip.lon0, lat0, projection, center_lon),
                            project_lonlat_shifted(strip.lon1, lat0, projection, center_lon),
                            project_lonlat_shifted(strip.lon1, lat1, projection, center_lon),
                            project_lonlat_shifted(strip.lon0, lat1, projection, center_lon),
                        ) else {
                            continue;
                        };
                        if is_wrap_jump(p0, p1)
                            || is_wrap_jump(p1, p2)
                            || is_wrap_jump(p2, p3)
                            || is_wrap_jump(p3, p0)
                        {
                            continue;
                        }
                        let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
                            mapper.map_point(p0[0], p0[1]),
                            mapper.map_point(p1[0], p1[1]),
                            mapper.map_point(p2[0], p2[1]),
                            mapper.map_point(p3[0], p3[1]),
                        ) else {
                            continue;
                        };
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        let fill = col.with_alpha(col.a * a_mul);
                        let seam_stroke = (a_mul >= 0.99).then_some((fill, 0.2));
                        fill_stroke_polygon(surface, &[m0, m1, m2, m3], Some(fill), seam_stroke);
                    }
                }
            }
        }

        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster_pdf(
                surface,
                spec,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                *interpolation,
                *alpha,
                mapper,
                color_norm,
                theme,
            )?;
        }

        _ => {}
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_raster_pdf(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    values: &[f64],
    src_rgba: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    theme: &Theme,
) -> Result<(), PdfError> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
        mapper.map_x(x_bounds.0),
        mapper.map_x(x_bounds.1),
        mapper.map_y(y_bounds.0),
        mapper.map_y(y_bounds.1),
    ) else {
        return Ok(());
    };
    let dest_x = x0.min(x1);
    let dest_y = y0.min(y1);
    let dest_w = (x1 - x0).abs();
    let dest_h = (y1 - y0).abs();
    let Some(dest_size) = Size::from_wh(dest_w as f32, dest_h as f32) else {
        return Ok(());
    };

    let x_flipped = x1 < x0;
    let y_flipped = y0 < y1;
    let a_mul = alpha.clamp(0.0, 1.0);
    if a_mul <= 0.0 {
        return Ok(());
    }

    let mut rgba = vec![0_u8; nrows * ncols * 4];
    if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        for py in 0..nrows {
            let src_r = if y_flipped { nrows - 1 - py } else { py };
            for px in 0..ncols {
                let src_c = if x_flipped { ncols - 1 - px } else { px };
                let in_idx = (src_r * ncols + src_c) * 4;
                let out_idx = (py * ncols + px) * 4;
                rgba[out_idx] = buf[in_idx];
                rgba[out_idx + 1] = buf[in_idx + 1];
                rgba[out_idx + 2] = buf[in_idx + 2];
                rgba[out_idx + 3] = ((buf[in_idx + 3] as f32) * a_mul).round() as u8;
            }
        }
    } else {
        if values.len() != nrows * ncols {
            return Ok(());
        }
        let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
        let (dmin, dmax) = finite_minmax(values);
        let lo = vmin.unwrap_or(dmin);
        let hi = vmax.unwrap_or(dmax);
        for py in 0..nrows {
            let src_r = if y_flipped { nrows - 1 - py } else { py };
            for px in 0..ncols {
                let src_c = if x_flipped { ncols - 1 - px } else { px };
                let val = values[src_r * ncols + src_c];
                let out_idx = (py * ncols + px) * 4;
                if !val.is_finite() {
                    rgba[out_idx..out_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let c = cmap.sample(color_norm.normalize(val, lo, hi));
                    let [r8, g8, b8, a8] = c.with_alpha(c.a * a_mul).to_rgba8();
                    rgba[out_idx] = r8;
                    rgba[out_idx + 1] = g8;
                    rgba[out_idx + 2] = b8;
                    rgba[out_idx + 3] = a8;
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, ncols as u32, nrows as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
    }

    let krilla_img = Image::from_png(
        png_bytes.into(),
        matches!(interpolation, Interpolation::Bilinear),
    )
    .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

    surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
    surface.draw_image(krilla_img, dest_size);
    surface.pop();
    Ok(())
}

pub(super) fn render_geo_patch(
    surface: &mut Surface<'_>,
    patch: &PatchSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let map_lonlat = |lon: f64, lat: f64| -> Option<[f64; 2]> {
        project_lonlat_shifted(lon, lat, projection, center_lon)
            .and_then(|p| mapper.map_point(p[0], p[1]))
    };

    match patch {
        PatchSpec::HLine {
            y,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let pts: Vec<(f64, f64)> = (-180..=180)
                .step_by(4)
                .map(|lon| (lon as f64, *y))
                .collect();
            let dash = linestyle.dash_array(*linewidth);
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = seg
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(
                    surface,
                    &mapped,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    false,
                );
            }
        }
        PatchSpec::VLine {
            x,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let pts: Vec<(f64, f64)> = (-85..=85).step_by(3).map(|lat| (*x, lat as f64)).collect();
            let dash = linestyle.dash_array(*linewidth);
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                let mapped: Vec<[f64; 2]> = seg
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(
                    surface,
                    &mapped,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    false,
                );
            }
        }
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            if points.len() < 3 {
                return;
            }
            let fill_col = facecolor.with_alpha(facecolor.a * *alpha);
            let fill = (fill_col.a > 0.0).then_some(fill_col);
            let stroke = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
            let lonlat: Vec<(f64, f64)> = points.iter().map(|p| (p[0], p[1])).collect();
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } => {
                    let clipped = orthographic_clip_polygon(&lonlat, ortho_lon, ortho_lat);
                    for ring in &clipped.fills {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        if mapped.len() >= 3 {
                            fill_stroke_polygon(surface, &mapped, fill, stroke);
                        }
                    }
                }
                _ if has_non_meridian_seam(projection) => {
                    for ring in project_seam_safe_polygon_rings(&lonlat, projection, center_lon) {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        if mapped.len() >= 3 {
                            fill_stroke_polygon(surface, &mapped, fill, stroke);
                        }
                    }
                }
                _ => {
                    for piece in
                        plotato_geo::prepare_polygon_for_projection(&lonlat, projection, center_lon)
                    {
                        let mapped: Vec<[f64; 2]> = piece
                            .iter()
                            .filter_map(|&(lon, lat)| map_lonlat(lon, lat))
                            .collect();
                        if mapped.len() >= 3 {
                            fill_stroke_polygon(surface, &mapped, fill, stroke);
                        }
                    }
                }
            }
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n_seg = 48usize;
            let lonlat: Vec<(f64, f64)> = (0..n_seg)
                .map(|k| {
                    let a = TAU * k as f64 / n_seg as f64;
                    (
                        cx + radius * a.cos(),
                        (cy + radius * a.sin()).clamp(-89.9, 89.9),
                    )
                })
                .collect();
            let fill_col = facecolor.with_alpha(facecolor.a * *alpha);
            let fill = (fill_col.a > 0.0).then_some(fill_col);
            let stroke = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
            if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                let clipped = orthographic_clip_polygon(&lonlat, ortho_lon, ortho_lat);
                for ring in &clipped.fills {
                    let mapped: Vec<[f64; 2]> = ring
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    if mapped.len() >= 3 {
                        fill_stroke_polygon(surface, &mapped, fill, stroke);
                    }
                }
            } else {
                for piece in
                    plotato_geo::prepare_polygon_for_projection(&lonlat, projection, center_lon)
                {
                    let mapped: Vec<[f64; 2]> = piece
                        .iter()
                        .filter_map(|&(lon, lat)| map_lonlat(lon, lat))
                        .collect();
                    if mapped.len() >= 3 {
                        fill_stroke_polygon(surface, &mapped, fill, stroke);
                    }
                }
            }
        }
        PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            linewidth,
            head_length,
            head_width,
            font_size,
            ..
        } => {
            if let (Some(p_tail), Some(p_tip)) =
                (map_lonlat(xytext[0], xytext[1]), map_lonlat(*x, *y))
            {
                if *linewidth > 0.0 {
                    if let Some(base) = draw_arrowhead(
                        surface,
                        p_tail,
                        p_tip,
                        *color,
                        head_length.max(1.5),
                        head_width.max(1.5),
                        0.65,
                    ) {
                        stroke_line(
                            surface,
                            p_tail[0],
                            p_tail[1],
                            base[0],
                            base[1],
                            *color,
                            linewidth.max(0.5),
                            &[],
                            LineCap::Butt,
                        );
                    }
                } else {
                    draw_arrowhead(
                        surface,
                        p_tail,
                        p_tip,
                        *color,
                        head_length.max(1.5),
                        head_width.max(1.5),
                        f64::INFINITY,
                    );
                }
                if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                    draw_text_anchored(
                        surface,
                        fonts,
                        txt,
                        p_tail[0],
                        p_tail[1],
                        font_size.unwrap_or(theme.font_size),
                        FontWeight::Normal,
                        *color,
                        TextAlign::Center,
                        0.0,
                    );
                }
            }
        }
        PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let lonlat = vec![
                (*x, *y),
                (*x + *width, *y),
                (*x + *width, *y + *height),
                (*x, *y + *height),
            ];
            let fill_col = facecolor.with_alpha(facecolor.a * *alpha);
            let fill = (fill_col.a > 0.0).then_some(fill_col);
            let stroke = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
            if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                let clipped = orthographic_clip_polygon(&lonlat, ortho_lon, ortho_lat);
                for ring in &clipped.fills {
                    let mapped: Vec<[f64; 2]> = ring
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    if mapped.len() >= 3 {
                        fill_stroke_polygon(surface, &mapped, fill, stroke);
                    }
                }
            } else {
                for piece in
                    plotato_geo::prepare_polygon_for_projection(&lonlat, projection, center_lon)
                {
                    let mapped: Vec<[f64; 2]> = piece
                        .iter()
                        .filter_map(|&(lon, lat)| map_lonlat(lon, lat))
                        .collect();
                    if mapped.len() >= 3 {
                        fill_stroke_polygon(surface, &mapped, fill, stroke);
                    }
                }
            }
        }
        PatchSpec::HSpan { .. } | PatchSpec::VSpan { .. } => {}
    }
}
