//! QuadMesh (`pcolormesh`) tessellation with GPU textured-quad fast path.

use plotato_core::{ColorNorm, ScaleKind};

use crate::WgpuError;
use crate::tessellate::{
    DataMapper2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax,
};

use super::{GpuImageQuad, emit_gpu_image_quad};

fn is_uniform_monotonic_edges(edges: &[f64]) -> bool {
    if edges.len() < 2 {
        return false;
    }
    let first = edges[0];
    let last = edges[edges.len() - 1];
    if !first.is_finite() || !last.is_finite() {
        return false;
    }
    let total = last - first;
    if total.abs() <= 1e-12 {
        return false;
    }
    let step = total / (edges.len() - 1) as f64;
    let tol = step.abs() * 1e-3 + 1e-9;
    for (i, &v) in edges.iter().enumerate() {
        let expected = first + (i as f64) * step;
        if !v.is_finite() || (v - expected).abs() > tol {
            return false;
        }
    }
    true
}

pub(in crate::tessellate) fn tessellate_quadmesh(
    sb: &mut SceneBuilder<'_>,
    mark: &plotato_core::marks::QuadMeshMark<'_>,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let plotato_core::marks::QuadMeshMark {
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
    } = *mark;
    if nrows == 0 || ncols == 0 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let nc1 = ncols + 1;
    let nr1 = nrows + 1;
    let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
    let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    if is_2d {
        let cmap = resolve_cmap(sb.spec, colormap);
        let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
        for r in 0..nrows {
            let r0 = r * nc1;
            let r1 = (r + 1) * nc1;
            for c in 0..ncols {
                let val = z[r * ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                    mapper.map_point(x_edges[r0 + c], y_edges[r0 + c]),
                    mapper.map_point(x_edges[r0 + c + 1], y_edges[r0 + c + 1]),
                    mapper.map_point(x_edges[r1 + c + 1], y_edges[r1 + c + 1]),
                    mapper.map_point(x_edges[r1 + c], y_edges[r1 + c]),
                ) else {
                    continue;
                };
                let col = color_to_arr(cmap.sample(color_norm.normalize(val, lo, hi)), eff_alpha);
                sb.b2.push_quad(s0, s1, s2, s3, col);
                if let Some(ec) = active_ec {
                    let ecol = color_to_arr(ec, eff_alpha);
                    sb.b2
                        .push_solid_polyline(&[s0, s1, s2, s3, s0], eff_lw, ecol);
                }
            }
        }
        return Ok(());
    }

    if matches!(mapper.xscale, ScaleKind::Linear)
        && matches!(mapper.yscale, ScaleKind::Linear)
        && is_uniform_monotonic_edges(x_edges)
        && is_uniform_monotonic_edges(y_edges)
        && let (Some((cx0, cy0)), Some((cx1, cy1))) = (
            mapper.map_point(x_edges[0], y_edges[0]),
            mapper.map_point(x_edges[ncols], y_edges[nrows]),
        )
    {
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        let pb = mapper.plot_box;
        if rw > 0.0
            && rh > 0.0
            && rx + rw >= pb.x
            && rx <= pb.right()
            && ry + rh >= pb.y
            && ry <= pb.bottom()
        {
            let flip_x = cx0 > cx1;
            let flip_y = cy0 > cy1;
            emit_gpu_image_quad(
                sb,
                &GpuImageQuad {
                    data: z,
                    nrows,
                    ncols,
                    rect: plotato_layout::Rect::new(rx, ry, rw, rh),
                    flip_x,
                    flip_y,
                    nearest: true,
                    colormap,
                    vmin,
                    vmax,
                    color_norm,
                    eff_alpha,
                    extra_salt: 0,
                    plot_box: pb,
                },
            )?;
            if let Some(ec) = active_ec {
                let edge_col = color_to_arr(ec, eff_alpha);
                let xs: Vec<f64> = x_edges.iter().map(|&x| mapper.map_x(x)).collect();
                let ys: Vec<f64> = y_edges.iter().map(|&y| mapper.map_y(y)).collect();
                let b2 = &mut sb.b2;
                if z.iter().all(|v| v.is_finite()) {
                    for &y in &ys {
                        if y.is_finite() && y >= pb.y - eff_lw && y <= pb.bottom() + eff_lw {
                            b2.push_line_segment(rx, y, rx + rw, y, eff_lw, edge_col);
                        }
                    }
                    for &x in &xs {
                        if x.is_finite() && x >= pb.x - eff_lw && x <= pb.right() + eff_lw {
                            b2.push_line_segment(x, ry, x, ry + rh, eff_lw, edge_col);
                        }
                    }
                } else {
                    for r in 0..nrows {
                        let (cy0, cy1) = (ys[r], ys[r + 1]);
                        if !cy0.is_finite() || !cy1.is_finite() {
                            continue;
                        }
                        let cell_y = cy0.min(cy1);
                        let cell_h = (cy1 - cy0).abs();
                        if cell_h <= 0.0 || cell_y + cell_h < pb.y || cell_y > pb.bottom() {
                            continue;
                        }
                        for c in 0..ncols {
                            if !z[r * ncols + c].is_finite() {
                                continue;
                            }
                            let (cx0, cx1) = (xs[c], xs[c + 1]);
                            if !cx0.is_finite() || !cx1.is_finite() {
                                continue;
                            }
                            let cell_x = cx0.min(cx1);
                            let cell_w = (cx1 - cx0).abs();
                            if cell_w <= 0.0 || cell_x + cell_w < pb.x || cell_x > pb.right() {
                                continue;
                            }
                            b2.push_line_segment(
                                cell_x,
                                cell_y,
                                cell_x + cell_w,
                                cell_y,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x + cell_w,
                                cell_y,
                                cell_x + cell_w,
                                cell_y + cell_h,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x + cell_w,
                                cell_y + cell_h,
                                cell_x,
                                cell_y + cell_h,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x,
                                cell_y + cell_h,
                                cell_x,
                                cell_y,
                                eff_lw,
                                edge_col,
                            );
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    let cmap = resolve_cmap(sb.spec, colormap);
    let b2 = &mut sb.b2;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    let xs: Vec<f64> = x_edges.iter().map(|&x| mapper.map_x(x)).collect();
    let ys: Vec<f64> = y_edges.iter().map(|&y| mapper.map_y(y)).collect();
    let pb = mapper.plot_box;

    let mut vis_rows: Vec<usize> = Vec::new();
    for r in 0..nrows {
        let (cy0, cy1) = (ys[r], ys[r + 1]);
        if cy0.is_finite() && cy1.is_finite() {
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            if ry + rh >= pb.y && ry <= pb.bottom() {
                vis_rows.push(r);
            }
        }
    }
    let mut vis_cols: Vec<usize> = Vec::new();
    for c in 0..ncols {
        let (cx0, cx1) = (xs[c], xs[c + 1]);
        if cx0.is_finite() && cx1.is_finite() {
            let rx = cx0.min(cx1);
            let rw = (cx1 - cx0).abs();
            if rx + rw >= pb.x && rx <= pb.right() {
                vis_cols.push(c);
            }
        }
    }
    if vis_rows.is_empty() || vis_cols.is_empty() {
        return Ok(());
    }

    let max_cols = ((pb.width * 2.0).ceil() as usize).clamp(64, 384);
    let max_rows = ((pb.height * 2.0).ceil() as usize).clamp(64, 384);
    let step_r = (vis_rows.len() / max_rows).max(1);
    let step_c = (vis_cols.len() / max_cols).max(1);

    let mut ri = 0usize;
    while ri < vis_rows.len() {
        let ri_next = (ri + step_r).min(vis_rows.len());
        let r0 = vis_rows[ri];
        let r1 = vis_rows[ri_next - 1] + 1;
        let r_mid = vis_rows[ri + (ri_next - ri) / 2];
        let (cy0, cy1) = (ys[r0], ys[r1]);
        if cy0.is_finite() && cy1.is_finite() {
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            let mut ci = 0usize;
            while ci < vis_cols.len() {
                let ci_next = (ci + step_c).min(vis_cols.len());
                let c0 = vis_cols[ci];
                let c1 = vis_cols[ci_next - 1] + 1;
                let c_mid = vis_cols[ci + (ci_next - ci) / 2];
                let (cx0, cx1) = (xs[c0], xs[c1]);
                if cx0.is_finite() && cx1.is_finite() {
                    let rx = cx0.min(cx1);
                    let rw = (cx1 - cx0).abs();
                    let val = z[r_mid * ncols + c_mid];
                    if val.is_finite() {
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        b2.push_rect(rx, ry, rw, rh, color_to_arr(col, eff_alpha));
                    }
                }
                ci = ci_next;
            }
        }
        ri = ri_next;
    }

    if let Some(ec) = active_ec {
        let edge_col = color_to_arr(ec, eff_alpha);
        let mut ri = 0usize;
        while ri < vis_rows.len() {
            let ri_next = (ri + step_r).min(vis_rows.len());
            let r0 = vis_rows[ri];
            let r1 = vis_rows[ri_next - 1] + 1;
            let r_mid = vis_rows[ri + (ri_next - ri) / 2];
            let (cy0, cy1) = (ys[r0], ys[r1]);
            if cy0.is_finite() && cy1.is_finite() {
                let ry = cy0.min(cy1);
                let rh = (cy1 - cy0).abs();
                let mut ci = 0usize;
                while ci < vis_cols.len() {
                    let ci_next = (ci + step_c).min(vis_cols.len());
                    let c0 = vis_cols[ci];
                    let c1 = vis_cols[ci_next - 1] + 1;
                    let c_mid = vis_cols[ci + (ci_next - ci) / 2];
                    let (cx0, cx1) = (xs[c0], xs[c1]);
                    if cx0.is_finite() && cx1.is_finite() {
                        let rx = cx0.min(cx1);
                        let rw = (cx1 - cx0).abs();
                        let val = z[r_mid * ncols + c_mid];
                        if val.is_finite() && rw > 0.0 && rh > 0.0 {
                            b2.push_line_segment(rx, ry, rx + rw, ry, eff_lw, edge_col);
                            b2.push_line_segment(rx + rw, ry, rx + rw, ry + rh, eff_lw, edge_col);
                            b2.push_line_segment(rx + rw, ry + rh, rx, ry + rh, eff_lw, edge_col);
                            b2.push_line_segment(rx, ry + rh, rx, ry, eff_lw, edge_col);
                        }
                    }
                    ci = ci_next;
                }
            }
            ri = ri_next;
        }
    }
    Ok(())
}
