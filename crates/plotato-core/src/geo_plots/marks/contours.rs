//! Geographic `Contour` lowering (filled bands and iso-lines).

use crate::norm::ColorNorm;
use crate::scale::ScaleKind;
use crate::spec::{ColorbarExtend, FigureSpec, SeriesSpec};
use crate::{CoreError, compute_contours, compute_ticks};
use plotato_geo::geo_marks::{geo_jump_thresholds, project_geo_polyline};
use plotato_geo::{PreparedProjection, prepare_geo_grid_1d, try_extract_rectilinear_1d};
use plotato_style::{Color, LineStyle, Theme};

use super::{GeoCtx, GeoLineStyle, GeoSink, resolve_geo_bounds, resolve_geo_cmap};

/// Sutherland-Hodgman clip of a scalar-valued triangle to `[lo, hi]` into a stack buffer.
#[inline]
pub(super) fn clip_tri_to_band(
    tri: &[([f64; 2], f64); 3],
    lo: f64,
    hi: f64,
    out: &mut [[f64; 2]; 8],
) -> usize {
    let (v0, v1, v2) = (tri[0].1, tri[1].1, tri[2].1);
    let all_ge = v0 >= lo && v1 >= lo && v2 >= lo;
    let all_le = v0 <= hi && v1 <= hi && v2 <= hi;
    if all_ge && all_le {
        out[0] = tri[0].0;
        out[1] = tri[1].0;
        out[2] = tri[2].0;
        return 3;
    }

    let mut b = [([0.0_f64; 2], 0.0_f64); 8];
    let m = if all_ge {
        b[0] = tri[0];
        b[1] = tri[1];
        b[2] = tri[2];
        3usize
    } else {
        // Pass 1: keep v >= lo
        let mut count = 0usize;
        for i in 0..3 {
            let cur = tri[i];
            let nxt = tri[(i + 1) % 3];
            let c_in = cur.1 >= lo;
            let n_in = nxt.1 >= lo;
            if c_in {
                b[count] = cur;
                count += 1;
            }
            if c_in != n_in {
                let denom = nxt.1 - cur.1;
                let t = if denom.abs() > 1e-30 {
                    ((lo - cur.1) / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                b[count] = (
                    [
                        cur.0[0] + t * (nxt.0[0] - cur.0[0]),
                        cur.0[1] + t * (nxt.0[1] - cur.0[1]),
                    ],
                    lo,
                );
                count += 1;
            }
        }
        if count < 3 {
            return 0;
        }
        if all_le {
            for i in 0..count {
                out[i] = b[i].0;
            }
            return count;
        }
        count
    };

    // Pass 2: keep v <= hi
    let mut n = 0usize;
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

#[inline]
fn geo_band_overlap_range(
    bands: &[(f64, f64, Color)],
    tmin: f64,
    tmax: f64,
) -> std::ops::Range<usize> {
    let start = bands.partition_point(|&(_, bhi, _)| bhi < tmin);
    let mut end = start;
    while end < bands.len() && bands[end].0 <= tmax {
        end += 1;
    }
    start..end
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
            crate::norm::dedup_sorted_edges_in_place(&mut resolved);
        }
        return (resolved, lo, hi);
    }

    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    crate::norm::dedup_sorted_edges_in_place(&mut resolved);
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
            let span = if (zmax - zmin).abs() <= f64::MIN_POSITIVE {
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
        linewidths,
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

        let prep = PreparedProjection::new(geo.projection, geo.center_lon);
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
                // Pre-project & pre-map grid vertices once so unclipped interior triangles (~85%)
                // avoid redundant trig projection and screen mapping while keeping bit-identical output.
                let mut pre_proj: Vec<Option<([f64; 2], [f64; 2])>> =
                    Vec::with_capacity(g_rows * g_cols);
                if g_is_1d {
                    for &lat in gy.iter().take(g_rows) {
                        let row_lat = prep.prepare_lat(lat);
                        for &lon in gx.iter().take(g_cols) {
                            let entry = row_lat.and_then(|rl| {
                                let pr = prep.project_at_lat(lon, &rl)?;
                                let mp = sink.map_proj(pr[0], pr[1])?;
                                Some((pr, mp))
                            });
                            pre_proj.push(entry);
                        }
                    }
                } else {
                    for idx in 0..(g_rows * g_cols) {
                        let entry = prep.project(gx[idx], gy[idx]).and_then(|pr| {
                            let mp = sink.map_proj(pr[0], pr[1])?;
                            Some((pr, mp))
                        });
                        pre_proj.push(entry);
                    }
                }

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
                    let row0 = r * g_cols;
                    let row1 = (r + 1) * g_cols;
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
                        let i0 = row0 + c;
                        let i1 = row0 + c + 1;
                        let i2 = row1 + c + 1;
                        let i3 = row1 + c;
                        let tris = [
                            ([(p0, v0), (p1, v1), (p2, v2)], [i0, i1, i2]),
                            ([(p0, v0), (p2, v2), (p3, v3)], [i0, i2, i3]),
                        ];
                        for (tri, idxs) in tris {
                            let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                            let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                            let brange = geo_band_overlap_range(&bands, tmin, tmax);
                            for b in brange {
                                let (blo, bhi, col) = bands[b];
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
                                // Fast path: unclipped triangle strictly inside [blo, bhi].
                                if tmin >= blo && tmax <= bhi {
                                    if let (Some((pr0, m0)), Some((pr1, m1)), Some((pr2, m2))) =
                                        (pre_proj[idxs[0]], pre_proj[idxs[1]], pre_proj[idxs[2]])
                                    {
                                        let min_px = pr0[0].min(pr1[0]).min(pr2[0]);
                                        let max_px = pr0[0].max(pr1[0]).max(pr2[0]);
                                        let min_py = pr0[1].min(pr1[1]).min(pr2[1]);
                                        let max_py = pr0[1].max(pr1[1]).max(pr2[1]);
                                        if max_px - min_px <= jump_x && max_py - min_py <= jump_y {
                                            sink.filled_contour_poly(
                                                b,
                                                &[m0, m1, m2],
                                                col,
                                                eff_alpha,
                                            );
                                        }
                                    }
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
                                    if let Some([px, py]) = prep.project(lon, lat) {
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
                if g_is_1d {
                    for &r in &row_idx {
                        let row_lat = prep.prepare_lat(gy[r]);
                        let row_off = r * g_cols;
                        for &c in &col_idx {
                            let v = gz[row_off + c];
                            if v.is_finite()
                                && let Some(rl) = row_lat
                                && let Some(pr) = prep.project_at_lat(gx[c], &rl)
                                && let Some(mp) = sink.map_proj(pr[0], pr[1])
                            {
                                grid.push(Some((pr, mp, v)));
                            } else {
                                grid.push(None);
                            }
                        }
                    }
                } else {
                    for &r in &row_idx {
                        let row_off = r * g_cols;
                        for &c in &col_idx {
                            let idx = row_off + c;
                            let v = gz[idx];
                            if v.is_finite()
                                && let Some(pr) = prep.project(gx[idx], gy[idx])
                                && let Some(mp) = sink.map_proj(pr[0], pr[1])
                            {
                                grid.push(Some((pr, mp, v)));
                            } else {
                                grid.push(None);
                            }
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
                            let brange = geo_band_overlap_range(&bands, tmin, tmax);
                            for b in brange {
                                let (blo, bhi, col) = bands[b];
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
        let custom_lw = linewidths.as_deref().filter(|v| !v.is_empty());
        if custom_lw.is_none() {
            if !linewidth.is_finite() && S::PROFILE.contour_wgpu_lod {
                // WGPU falls back to 0.8
            } else if *linewidth <= 0.0 && S::PROFILE.contour_line_lw_floor == 0.0 {
                return Ok(());
            }
        }
        let default_lw = if linewidth.is_finite() {
            linewidth.max(S::PROFILE.contour_line_lw_floor)
        } else {
            0.8
        };
        let level_lw = |idx: usize| -> f64 {
            match custom_lw {
                Some(lws) => {
                    let w = lws[idx % lws.len()];
                    if w.is_finite() {
                        w.max(S::PROFILE.contour_line_lw_floor)
                    } else {
                        default_lw
                    }
                }
                None => default_lw,
            }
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
                    let lw_i = level_lw(level_idx);
                    if ls == LineStyle::None
                        || (lw_i <= 0.0 && S::PROFILE.contour_line_lw_floor == 0.0)
                    {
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
                            linewidth: lw_i,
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

        let level_styles: Vec<(Color, LineStyle, f64)> = resolved_levels
            .iter()
            .enumerate()
            .map(|(i, &lvl)| {
                let col = cmap.sample(color_norm.normalize(lvl, lo, hi));
                let ls = custom_ls
                    .map(|v| v[i % v.len()])
                    .unwrap_or(LineStyle::Solid);
                (col, ls, level_lw(i))
            })
            .collect();
        sink.line_contour_end_with_widths(&level_styles, default_lw, eff_alpha);
    }

    Ok(())
}
