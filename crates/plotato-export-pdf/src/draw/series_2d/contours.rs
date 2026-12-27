//! Filled and stroked contour rendering for PDF.

use super::super::axes_2d::DataMapper2D;
use super::super::prelude::*;
use super::super::primitives::*;
use super::Series2DContext;
use super::triangles::clip_tri_scalar_band;

pub(super) fn render(
    surface: &mut Surface<'_>,
    ctx: &Series2DContext<'_, '_>,
    series: &SeriesSpec,
) -> Result<(), PdfError> {
    let Series2DContext {
        spec,
        mapper,
        color_norm,
        theme,
        ..
    } = *ctx;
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
        unreachable!("non-contour series routed to contours::render");
    };
    if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
        return Ok(());
    }
    let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
    let (dmin, dmax) = finite_minmax(z);
    let lo = vmin.unwrap_or(dmin);
    let hi = vmax.unwrap_or(dmax);
    let resolved_levels = resolve_contour_levels(levels, lo, hi);
    if resolved_levels.is_empty() {
        return Ok(());
    }

    let is_1d = x.len() == *ncols && y.len() == *nrows;
    let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }

    if *filled {
        render_filled_contour(
            surface,
            mapper,
            color_norm,
            &cmap,
            x,
            y,
            z,
            *nrows,
            *ncols,
            is_1d,
            resolved_levels,
            *extend,
            dmin,
            dmax,
            lo,
            hi,
            *alpha,
        );
    } else {
        render_contour_lines(
            surface,
            mapper,
            color_norm,
            &cmap,
            x,
            y,
            z,
            *nrows,
            *ncols,
            &resolved_levels,
            colormap,
            lo,
            hi,
            *linewidth,
            linestyles.as_deref(),
            *alpha,
        );
    }
    Ok(())
}

fn resolve_contour_levels(levels: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    if levels.is_empty() {
        let nice: Vec<f64> = plotato_core::compute_ticks(lo, hi, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            nice
        } else {
            let n = 8usize;
            (0..n)
                .map(|i| lo + (i as f64 + 0.5) / n as f64 * (hi - lo))
                .collect()
        }
    } else {
        levels.iter().copied().filter(|v| v.is_finite()).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn render_filled_contour(
    surface: &mut Surface<'_>,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    cmap: &Colormap,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    is_1d: bool,
    mut sorted_levels: Vec<f64>,
    extend: ColorbarExtend,
    dmin: f64,
    dmax: f64,
    lo: f64,
    hi: f64,
    alpha: f32,
) {
    sorted_levels.sort_by(|a, b| a.total_cmp(b));
    sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if sorted_levels.len() < 2 {
        return;
    }

    let mut mapped_grid: Vec<Option<([f64; 2], f64)>> = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            let idx = r * ncols + c;
            let v = z[idx];
            if !v.is_finite() {
                mapped_grid.push(None);
                continue;
            }
            let (dx, dy) = if is_1d {
                (x[c], y[r])
            } else {
                (x[idx], y[idx])
            };
            mapped_grid.push(mapper.map_point(dx, dy).map(|pt| (pt, v)));
        }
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

    let last_band_idx = bands.len() - 1;
    for (band_idx, &(b_lo, b_hi, col)) in bands.iter().enumerate() {
        let fill_col = col.with_alpha(col.a * alpha);
        if fill_col.a <= 0.0 {
            continue;
        }
        let mut pb = PathBuilder::new();
        for r in 0..(nrows - 1) {
            let row0 = r * ncols;
            let row1 = (r + 1) * ncols;
            let mut run_x_min = 0.0_f64;
            let mut run_x_max = 0.0_f64;
            let mut run_y_min = 0.0_f64;
            let mut run_y_max = 0.0_f64;
            let mut in_run = false;

            let flush_run =
                |pb: &mut PathBuilder, in_run: &mut bool, x0: f64, x1: f64, y0: f64, y1: f64| {
                    if *in_run {
                        if let Some(kr) =
                            krect(Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)))
                        {
                            pb.push_rect(kr);
                        }
                        *in_run = false;
                    }
                };

            for c in 0..(ncols - 1) {
                let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                    mapped_grid[row0 + c],
                    mapped_grid[row0 + c + 1],
                    mapped_grid[row1 + c + 1],
                    mapped_grid[row1 + c],
                ) else {
                    flush_run(
                        &mut pb,
                        &mut in_run,
                        run_x_min,
                        run_x_max,
                        run_y_min,
                        run_y_max,
                    );
                    continue;
                };
                let cmin = p0.1.min(p1.1).min(p2.1).min(p3.1);
                let cmax = p0.1.max(p1.1).max(p2.1).max(p3.1);
                let cell_completely_outside = if extend_min && band_idx == 0 {
                    cmin >= first
                } else if extend_max && band_idx == last_band_idx {
                    cmax <= last
                } else {
                    cmax < b_lo || cmin > b_hi
                };
                if cell_completely_outside {
                    flush_run(
                        &mut pb,
                        &mut in_run,
                        run_x_min,
                        run_x_max,
                        run_y_min,
                        run_y_max,
                    );
                    continue;
                }
                let cell_completely_inside = if extend_min && band_idx == 0 {
                    cmax <= first
                } else if extend_max && band_idx == last_band_idx {
                    cmin >= last
                } else {
                    cmin >= b_lo && cmax <= b_hi
                };
                if cell_completely_inside {
                    if is_1d {
                        let cx0 = p0.0[0].min(p1.0[0]);
                        let cx1 = p0.0[0].max(p1.0[0]);
                        let cy0 = p0.0[1].min(p3.0[1]);
                        let cy1 = p0.0[1].max(p3.0[1]);
                        if !in_run {
                            run_x_min = cx0;
                            run_x_max = cx1;
                            run_y_min = cy0;
                            run_y_max = cy1;
                            in_run = true;
                        } else {
                            run_x_min = run_x_min.min(cx0);
                            run_x_max = run_x_max.max(cx1);
                            run_y_min = run_y_min.min(cy0);
                            run_y_max = run_y_max.max(cy1);
                        }
                    } else {
                        push_polygon_to_builder(&mut pb, &[p0.0, p1.0, p2.0, p3.0]);
                    }
                    continue;
                }
                flush_run(
                    &mut pb,
                    &mut in_run,
                    run_x_min,
                    run_x_max,
                    run_y_min,
                    run_y_max,
                );
                for tri in [[p0, p1, p2], [p0, p2, p3]] {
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
            flush_run(
                &mut pb,
                &mut in_run,
                run_x_min,
                run_x_max,
                run_y_min,
                run_y_max,
            );
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(Some(make_fill(fill_col)));
            surface.set_stroke(None);
            surface.draw_path(&path);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_contour_lines(
    surface: &mut Surface<'_>,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    cmap: &Colormap,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    resolved_levels: &[f64],
    colormap: &str,
    lo: f64,
    hi: f64,
    linewidth: f64,
    linestyles: Option<&[LineStyle]>,
    alpha: f32,
) {
    let contours = compute_contours(x, y, z, nrows, ncols, resolved_levels);
    let lw = linewidth.max(0.4);
    let neg_dashed = colormap.starts_with("__mono_dash_");
    let custom_ls = linestyles.filter(|v| !v.is_empty());
    for (level_idx, cl) in contours.into_iter().enumerate() {
        let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
        if level_ls == Some(LineStyle::None) {
            continue;
        }
        let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
        let stroke_col = col.with_alpha(col.a * alpha);
        let dash: Vec<f64> = if let Some(ls) = level_ls {
            ls.dash_array(lw)
        } else if neg_dashed && cl.level < 0.0 {
            vec![4.5, 3.0]
        } else {
            Vec::new()
        };
        for poly in cl.polylines {
            let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
            for [dx, dy] in poly {
                if let Some(p) = mapper.map_point(dx, dy) {
                    mapped.push(p);
                }
            }
            stroke_polyline(surface, &mapped, stroke_col, lw, &dash, false);
        }
    }
}
