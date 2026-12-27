//! Wind barbs, TriColor, and TriContour GPU tessellation.

use std::collections::HashSet;

use plotato_core::{
    ColorNorm, FigureSpec, ScaleKind, compute_tricontour_filled_bands, compute_tricontours,
    delaunay_triangulate,
};
use plotato_style::{Color, LineStyle};

use crate::WgpuError;
use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, color_to_arr, resolve_cmap, resolve_vmin_vmax,
};

/// Tessellate meteorological wind barbs (`SeriesSpec::Barbs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_barbs(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    increments: Option<plotato_core::BarbIncrements>,
    flip_barb: Option<&plotato_core::BarbFlip>,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (cmin, cmax) = if cmap.is_some() {
        plotato_core::resolve_barb_scalar_bounds(&u[..n], &v[..n], c_values, vmin, vmax)
    } else {
        (0.0, 1.0)
    };
    let inc = increments.unwrap_or_default();
    let lw = if linewidth.is_finite() && linewidth > 0.0 {
        linewidth
    } else {
        0.8
    };
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };

    for i in 0..n {
        let (ui, vi) = (u[i], v[i]);
        if !ui.is_finite() || !vi.is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let speed = ui.hypot(vi);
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
        let flip = plotato_core::resolve_barb_flip(flip_barb, i, false, y[i]);
        let geom = plotato_core::build_barb_geometry(
            px,
            py,
            ui * sx_dir,
            vi * sy_dir,
            speed,
            length_pt,
            flip,
            inc,
        );
        if let Some(r) = geom.calm_radius {
            crate::tessellate_v2::push_circle_outline(b2, px, py, r, 24, lw, col);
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

/// Tessellate unstructured vertex-colored triangle mesh (`SeriesSpec::TriColor`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_tricolor(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&x[..n], &y[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);

    let mut mapped: Vec<Option<(f64, f64, u32)>> = vec![None; n];
    for i in 0..n {
        if !z[i].is_finite() {
            continue;
        }
        if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
            let t = color_norm.normalize(z[i], lo, hi);
            let col = color_to_arr(cmap.sample(t), alpha);
            let vid = b2.push_vert(px, py, col);
            mapped[i] = Some((px, py, vid));
        }
    }

    let draw_fill = alpha > 0.0;
    let draw_edges = edgecolor.is_some() && edgewidth.is_finite() && edgewidth > 0.0;
    let mut seen_edges: HashSet<(u32, u32)> = if draw_edges {
        HashSet::with_capacity(tris.len() * 2)
    } else {
        HashSet::new()
    };
    let ecol = edgecolor
        .map(|ec| color_to_arr(ec, alpha))
        .unwrap_or([0.0; 4]);

    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        if let (Some(p0), Some(p1), Some(p2)) = (mapped[u0], mapped[u1], mapped[u2]) {
            if draw_fill {
                b2.push_tri(p0.2, p1.2, p2.2);
            }
            if draw_edges && ecol[3] > 0.0 {
                for (a, b, pa, pb) in [
                    (i0, i1, (p0.0, p0.1), (p1.0, p1.1)),
                    (i1, i2, (p1.0, p1.1), (p2.0, p2.1)),
                    (i2, i0, (p2.0, p2.1), (p0.0, p0.1)),
                ] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if seen_edges.insert(key) {
                        b2.push_line_segment(pa.0, pa.1, pb.0, pb.1, edgewidth, ecol);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Tessellate unstructured triangular contours (`SeriesSpec::TriContour`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_tricontour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth: f64,
    alpha: f32,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&x[..n], &y[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> = plotato_core::compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved_levels = nice;
        } else {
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
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let bands =
            compute_tricontour_filled_bands(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
        for (band_idx, band_tris) in bands {
            if band_idx + 1 >= resolved_levels.len() {
                continue;
            }
            let mid = 0.5 * (resolved_levels[band_idx] + resolved_levels[band_idx + 1]);
            let col = color_to_arr(cmap.sample(color_norm.normalize(mid, lo, hi)), alpha);
            if col[3] <= 0.0 {
                continue;
            }
            for [p0, p1, p2] in band_tris {
                if let (Some(q0), Some(q1), Some(q2)) = (
                    mapper.map_point(p0[0], p0[1]),
                    mapper.map_point(p1[0], p1[1]),
                    mapper.map_point(p2[0], p2[1]),
                ) {
                    let v0 = b2.push_vert(q0.0, q0.1, col);
                    let v1 = b2.push_vert(q1.0, q1.1, col);
                    let v2 = b2.push_vert(q2.0, q2.1, col);
                    b2.push_tri(v0, v1, v2);
                }
            }
        }
    } else {
        let contour_levels = compute_tricontours(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let mut run = Vec::new();
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(color_norm.normalize(cl.level, lo, hi)), alpha);
            if col[3] <= 0.0 {
                continue;
            }
            let ls = if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            for poly in &cl.polylines {
                run.clear();
                for &[px, py] in poly {
                    if let Some(mp) = mapper.map_point(px, py) {
                        run.push(mp);
                    } else if run.len() >= 2 {
                        b2.push_polyline(&run, lw, ls, col);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    b2.push_polyline(&run, lw, ls, col);
                }
            }
        }
    }
    Ok(())
}
