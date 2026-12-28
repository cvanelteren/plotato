//! Geographic `Contour` lowering (filled bands and iso-lines).

use crate::norm::ColorNorm;
use crate::scale::ScaleKind;
use crate::spec::{ColorbarExtend, FigureSpec, SeriesSpec};
use crate::{CoreError, compute_contours, compute_ticks};
use plotato_geo::geo_marks::{geo_jump_thresholds, project_geo_polyline};
use plotato_geo::{prepare_geo_grid_1d, project_lonlat_shifted, try_extract_rectilinear_1d};
use plotato_style::{Color, LineStyle, Theme};

use super::{GeoCtx, GeoLineStyle, GeoSink, resolve_geo_bounds, resolve_geo_cmap};

/// Sutherland-Hodgman clip of a scalar-valued triangle to `[lo, hi]` into a stack buffer.
pub(super) fn clip_tri_to_band(
    tri: &[([f64; 2], f64); 3],
    lo: f64,
    hi: f64,
    out: &mut [[f64; 2]; 8],
) -> usize {
    let mut a = [([0.0_f64; 2], 0.0_f64); 8];
    let mut b = [([0.0_f64; 2], 0.0_f64); 8];
    a[0] = tri[0];
    a[1] = tri[1];
    a[2] = tri[2];
    let mut n = 3usize;

    // Pass 1: keep v >= lo
    let mut m = 0usize;
    for i in 0..n {
        let cur = a[i];
        let nxt = a[(i + 1) % n];
        let c_in = cur.1 >= lo;
        let n_in = nxt.1 >= lo;
        if c_in {
            b[m] = cur;
            m += 1;
        }
        if c_in != n_in {
            let denom = nxt.1 - cur.1;
            let t = if denom.abs() > 1e-30 {
                ((lo - cur.1) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            b[m] = (
                [
                    cur.0[0] + t * (nxt.0[0] - cur.0[0]),
                    cur.0[1] + t * (nxt.0[1] - cur.0[1]),
                ],
                lo,
            );
            m += 1;
        }
    }
    if m < 3 {
        return 0;
    }

    // Pass 2: keep v <= hi
    n = 0;
    for i in 0..m {
        let cur = b[i];
        let nxt = b[(i + 1) % m];
        let c_in = cur.1 <= hi;
        let n_in = nxt.1 <= hi;
        if c_in {
            out[n] = cur.0;
            n += 1;
        }
        if c_in != n_in {
            let denom = nxt.1 - cur.1;
            let t = if denom.abs() > 1e-30 {
                ((hi - cur.1) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out[n] = [
                cur.0[0] + t * (nxt.0[0] - cur.0[0]),
                cur.0[1] + t * (nxt.0[1] - cur.0[1]),
            ];
            n += 1;
        }
    }
    n
}

type ProjectedGridCell = Option<([f64; 2], [f64; 2], f64)>;

pub(super) fn resolve_contour_levels(
    levels: &[f64],
    data_bounds: (f64, f64),
    explicit_bounds: (Option<f64>, Option<f64>),
    filled: bool,
    nice_ticks: bool,
    pdf_bounds_first: bool,
) -> (Vec<f64>, f64, f64) {
    let (zmin, zmax) = data_bounds;
    let (vmin, vmax) = explicit_bounds;
    if pdf_bounds_first {
        let lo = vmin.unwrap_or(zmin);
        let hi = vmax.unwrap_or(zmax);
        let mut resolved: Vec<f64> = if levels.is_empty() {
            let nice: Vec<f64> = compute_ticks(lo, hi, &ScaleKind::Linear, 9)
                .major
                .into_iter()
                .map(|t| t.value)
                .filter(|v| v.is_finite())
                .collect();
            if nice.len() >= 2 {
                nice
            } else {
                let nb = 8usize;
                if filled {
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
        if filled {
            resolved.sort_by(|a, b| a.total_cmp(b));
            resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        }
        return (resolved, lo, hi);
    }

    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        if nice_ticks {
            let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
                .major
                .into_iter()
                .map(|t| t.value)
                .filter(|v| v.is_finite())
                .collect();
            if nice.len() >= 2 {
                resolved = nice;
            }
        }
        if resolved.is_empty() || (filled && resolved.len() < 2) {
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
        }
    }
    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);
    (resolved, lo, hi)
}

/// Lower `SeriesSpec::Contour` (filled bands and iso-lines) on geographic axes.
pub fn lower_geo_contour<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::Contour {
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
    } = series
    else {
        return Ok(());
    };
    let (nrows, ncols, filled) = (*nrows, *ncols, *filled);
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
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 && S::PROFILE.contour_wgpu_lod {
        return Ok(());
    }
    let cmap = resolve_geo_cmap(spec, colormap, &theme.cmap_sequential, S::PROFILE)?;
    let (zmin, zmax) = resolve_geo_bounds(z, None, None, S::PROFILE.expand_constant_bounds);
    let (resolved_levels, lo, hi) = resolve_contour_levels(
        levels,
        (zmin, zmax),
        (*vmin, *vmax),
        filled,
        S::PROFILE.contour_auto_nice_ticks,
        S::PROFILE.contour_pdf_bounds_first,
    );
    if resolved_levels.is_empty() {
        return Ok(());
    }
    let rectilinear_bands = if is_1d {
        Some(prepare_geo_grid_1d(
            x,
            y,
            z,
            nrows,
            ncols,
            geo.projection,
            geo.center_lon,
        ))
    } else if let Some((x1, y1)) = try_extract_rectilinear_1d(x, y, nrows, ncols) {
        Some(prepare_geo_grid_1d(
            &x1,
            &y1,
            z,
            nrows,
            ncols,
            geo.projection,
            geo.center_lon,
        ))
    } else {
        None
    };

    if filled {
        let n_inner = resolved_levels.len().saturating_sub(1);
        if n_inner == 0 {
            return Ok(());
        }
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let first = resolved_levels[0];
        let last = resolved_levels[n_inner];
        let span_pad = if S::PROFILE.contour_wgpu_lod {
            (zmax - zmin).abs().max((last - first).abs()).max(1.0) * 1e3 + 1e6
        } else {
            1e6
        };
        let lo_sentinel = zmin.min(first) - span_pad;
        let hi_sentinel = zmax.max(last) + span_pad;
        let mut bands: Vec<(f64, f64, Color)> =
            Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
        if extend_min {
            bands.push((lo_sentinel, first, cmap.sample(0.0)));
        }
        for b in 0..n_inner {
            let blo = resolved_levels[b];
            let bhi = resolved_levels[b + 1];
            let col = cmap.sample(color_norm.normalize(0.5 * (blo + bhi), lo, hi));
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, hi_sentinel, cmap.sample(1.0)));
        }

        let (jump_x, jump_y) = geo_jump_thresholds(geo.projection, S::PROFILE.jump_min_span);
        let px_jump = sink.max_jump_px();
        let last_band_idx = bands.len() - 1;
        let band_colors: Vec<Color> = bands.iter().map(|&(_, _, c)| c).collect();
        let max_dim = if S::PROFILE.contour_wgpu_lod {
            Some(if sink.fast_lod() { 120usize } else { 220usize })
        } else {
            None
        };

        sink.filled_contour_begin(bands.len());

        let emit_grid = |gx: &[f64],
                         gy: &[f64],
                         gz: &[f64],
                         g_rows: usize,
                         g_cols: usize,
                         g_is_1d: bool,
                         sink: &mut S| {
            if g_rows < 2 || g_cols < 2 {
                return;
            }
            let mut poly_buf = [[0.0_f64; 2]; 8];
            if S::PROFILE.contour_clip_in_lonlat {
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
                        for tri in [
                            [(p0, v0), (p1, v1), (p2, v2)],
                            [(p0, v0), (p2, v2), (p3, v3)],
                        ] {
                            let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                            let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                            for (b, &(blo, bhi, col)) in bands.iter().enumerate() {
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
                                let count = clip_tri_to_band(&tri, blo, bhi, &mut poly_buf);
                                if count < 3 {
                                    continue;
                                }
                                let mut proj_pts = [[0.0_f64; 2]; 8];
                                let mut min_px = f64::INFINITY;
                                let mut max_px = f64::NEG_INFINITY;
                                let mut min_py = f64::INFINITY;
                                let mut max_py = f64::NEG_INFINITY;
                                let mut all_ok = true;
                                for (k, &[lon, lat]) in poly_buf[..count].iter().enumerate() {
                                    if let Some([px, py]) = project_lonlat_shifted(
                                        lon,
                                        lat,
                                        geo.projection,
                                        geo.center_lon,
                                    ) {
                                        min_px = min_px.min(px);
                                        max_px = max_px.max(px);
                                        min_py = min_py.min(py);
                                        max_py = max_py.max(py);
                                        proj_pts[k] = [px, py];
                                    } else {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if !all_ok || max_px - min_px > jump_x || max_py - min_py > jump_y {
                                    continue;
                                }
                                let mut mapped = [[0.0_f64; 2]; 8];
                                for (k, &[px, py]) in proj_pts[..count].iter().enumerate() {
                                    if let Some(mp) = sink.map_proj(px, py) {
                                        mapped[k] = mp;
                                    } else {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if all_ok {
                                    sink.filled_contour_poly(b, &mapped[..count], col, eff_alpha);
                                }
                            }
                        }
                    }
                }
            } else {
                let (row_idx, col_idx): (Vec<usize>, Vec<usize>) = if let Some(md) = max_dim {
                    let sr = (g_rows / md).max(1);
                    let sc = (g_cols / md).max(1);
                    let mut ri: Vec<usize> = (0..g_rows).step_by(sr).collect();
                    if *ri.last().unwrap_or(&0) != g_rows - 1 {
                        ri.push(g_rows - 1);
                    }
                    let mut ci: Vec<usize> = (0..g_cols).step_by(sc).collect();
                    if *ci.last().unwrap_or(&0) != g_cols - 1 {
                        ci.push(g_cols - 1);
                    }
                    (ri, ci)
                } else {
                    ((0..g_rows).collect(), (0..g_cols).collect())
                };
                let sr = row_idx.len();
                let sc = col_idx.len();
                let mut grid: Vec<ProjectedGridCell> = Vec::with_capacity(sr * sc);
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
                            && let Some(pr) =
                                project_lonlat_shifted(lon, lat, geo.projection, geo.center_lon)
                            && let Some(mp) = sink.map_proj(pr[0], pr[1])
                        {
                            grid.push(Some((pr, mp, v)));
                        } else {
                            grid.push(None);
                        }
                    }
                }
                let edge_jump = |a: [f64; 2], b: [f64; 2], ma: [f64; 2], mb: [f64; 2]| -> bool {
                    if let Some(mj) = px_jump {
                        (mb[0] - ma[0]).hypot(mb[1] - ma[1]) > mj as f64
                    } else {
                        (b[0] - a[0]).abs() > jump_x || (b[1] - a[1]).abs() > jump_y
                    }
                };
                for r in 0..(sr - 1) {
                    for c in 0..(sc - 1) {
                        let (
                            Some((pr0, m0, v0)),
                            Some((pr1, m1, v1)),
                            Some((pr2, m2, v2)),
                            Some((pr3, m3, v3)),
                        ) = (
                            grid[r * sc + c],
                            grid[r * sc + (c + 1)],
                            grid[(r + 1) * sc + (c + 1)],
                            grid[(r + 1) * sc + c],
                        )
                        else {
                            continue;
                        };
                        if edge_jump(pr0, pr1, m0, m1)
                            || edge_jump(pr1, pr2, m1, m2)
                            || edge_jump(pr2, pr3, m2, m3)
                            || edge_jump(pr3, pr0, m3, m0)
                        {
                            continue;
                        }
                        for tri in [
                            [(m0, v0), (m1, v1), (m2, v2)],
                            [(m0, v0), (m2, v2), (m3, v3)],
                        ] {
                            let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                            let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                            for (b, &(blo, bhi, col)) in bands.iter().enumerate() {
                                if px_jump.is_none() {
                                    if extend_min && b == 0 {
                                        if tmin >= first
                                            || (S::PROFILE.contour_wgpu_lod && zmin >= first)
                                        {
                                            continue;
                                        }
                                    } else if extend_max && b == last_band_idx {
                                        if tmax <= last
                                            || (S::PROFILE.contour_wgpu_lod && zmax <= last)
                                        {
                                            continue;
                                        }
                                    } else if tmax < blo || tmin > bhi {
                                        continue;
                                    }
                                } else if tmax < blo || tmin > bhi {
                                    continue;
                                }
                                let count = clip_tri_to_band(&tri, blo, bhi, &mut poly_buf);
                                if count >= 3 {
                                    sink.filled_contour_poly(b, &poly_buf[..count], col, eff_alpha);
                                }
                            }
                        }
                    }
                }
            }
        };

        if let Some(ref grid_bands) = rectilinear_bands {
            for gb in grid_bands {
                emit_grid(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols, true, sink);
            }
        } else {
            emit_grid(x, y, z, nrows, ncols, is_1d, sink);
        }
        sink.filled_contour_end(&band_colors, eff_alpha);
    } else {
        if !linewidth.is_finite() && S::PROFILE.contour_wgpu_lod {
            // WGPU falls back to 0.8
        } else if *linewidth <= 0.0 && S::PROFILE.contour_line_lw_floor == 0.0 {
            return Ok(());
        }
        let lw = if linewidth.is_finite() {
            linewidth.max(S::PROFILE.contour_line_lw_floor)
        } else {
            0.8
        };
        let custom_ls = if S::PROFILE.contour_use_linestyles {
            linestyles.as_deref().filter(|v| !v.is_empty())
        } else {
            None
        };
        sink.line_contour_begin(resolved_levels.len());

        let emit_lines =
            |gx: &[f64], gy: &[f64], gz: &[f64], gr: usize, gc: usize, sink: &mut S| {
                if gr < 2 || gc < 2 {
                    return;
                }
                let contours = compute_contours(gx, gy, gz, gr, gc, &resolved_levels);
                for (level_idx, cl) in contours.into_iter().enumerate() {
                    let ls = custom_ls
                        .map(|v| v[level_idx % v.len()])
                        .unwrap_or(LineStyle::Solid);
                    if ls == LineStyle::None {
                        continue;
                    }
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let mut segs = Vec::new();
                    for poly in &cl.polylines {
                        let pairs: Vec<(f64, f64)> = poly.iter().map(|&[a, b]| (a, b)).collect();
                        segs.extend(project_geo_polyline(&pairs, geo.projection, geo.center_lon));
                    }
                    if !segs.is_empty() {
                        let style = GeoLineStyle {
                            color: col,
                            linewidth: lw,
                            linestyle: ls,
                            dash_pattern: None,
                            dash_offset: None,
                            capstyle: None,
                            alpha: eff_alpha,
                            round_caps: true,
                        };
                        sink.line_contour_level(level_idx, &segs, &style);
                    }
                }
            };

        if let Some(ref grid_bands) = rectilinear_bands {
            for gb in grid_bands {
                emit_lines(&gb.lons, &gb.lats, &gb.z, gb.nrows, gb.ncols, sink);
            }
        } else {
            emit_lines(x, y, z, nrows, ncols, sink);
        }

        let level_styles: Vec<(Color, LineStyle)> = resolved_levels
            .iter()
            .enumerate()
            .map(|(i, &lvl)| {
                let col = cmap.sample(color_norm.normalize(lvl, lo, hi));
                let ls = custom_ls
                    .map(|v| v[i % v.len()])
                    .unwrap_or(LineStyle::Solid);
                (col, ls)
            })
            .collect();
        sink.line_contour_end(&level_styles, lw, eff_alpha);
    }

    Ok(())
}
