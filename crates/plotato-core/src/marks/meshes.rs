//! Shared 2D Cartesian lowering for `GeoMesh`, `TriColor`, and `TriContour`, plus shared
//! contour level/vmin-vmax resolution helpers.

use std::borrow::Cow;

use super::{ColoredVert, ContourLineStyle, Ink, MarkSink, ShapeStyle, StrokeJoin};
use crate::{
    ColorNorm, CoreError, FigureSpec, ScaleKind, compute_ticks, compute_tricontour_filled_bands,
    compute_tricontours, delaunay_triangulate,
};
use plotato_style::{Color, HatchPattern};

/// Resolve `(vmin, vmax)` from finite values with optional explicit bounds.
pub fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

/// Resolve contour levels and `(lo, hi, zmin, zmax)` according to the sink's `Profile`.
pub fn resolve_contour_levels_and_bounds(
    z: &[f64],
    levels: &[f64],
    filled: bool,
    vmin: Option<f64>,
    vmax: Option<f64>,
    use_vmin_vmax: bool,
    pdf_tri_mode: bool,
) -> (Vec<f64>, f64, f64, f64, f64) {
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);
    if use_vmin_vmax {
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
                if pdf_tri_mode && filled {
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
        return (resolved, lo, hi, zmin, zmax);
    }

    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    crate::norm::dedup_sorted_edges_in_place(&mut resolved);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() <= f64::MIN_POSITIVE {
                1.0
            } else {
                zmax - zmin
            };
            resolved = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }
    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);
    (resolved, lo, hi, zmin, zmax)
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::GeoMesh`.
pub struct GeoMeshMark<'a> {
    pub lons: &'a [f64],
    pub lats: &'a [f64],
    pub cell_offsets: &'a [usize],
    pub values: &'a [f64],
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub alpha: f32,
    pub edgecolor: Option<Color>,
    pub linewidth: Option<f64>,
}

/// Lower a Cartesian `GeoMesh` series into `k`.
pub fn lower_geomesh<K: MarkSink>(
    m: &GeoMeshMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    k: &mut K,
) -> Result<(), CoreError> {
    if m.values.is_empty()
        || m.cell_offsets.len() != m.values.len() + 1
        || m.lons.len() != m.lats.len()
    {
        return Ok(());
    }
    let cmap = k.resolve_colormap(spec, m.colormap)?;
    let (lo, hi) = resolve_vmin_vmax(m.values, m.vmin, m.vmax);
    let eff_alpha = m.alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let eff_lw = m.linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
    let active_ec = m
        .edgecolor
        .filter(|c| c.a > 0.0 && eff_lw > 0.0)
        .map(|c| (c, eff_lw));

    k.geomesh_begin(active_ec, eff_alpha);
    let mut pts = Vec::new();
    for (ci, &val) in m.values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let s = m.cell_offsets[ci];
        let e = m.cell_offsets[ci + 1];
        if e < s + 3 || e > m.lons.len() {
            continue;
        }
        pts.clear();
        for i in s..e {
            if let Some(p) = k.map(m.lons[i], m.lats[i]) {
                pts.push(p);
            }
        }
        if pts.len() < 3 {
            continue;
        }
        let col = cmap.sample(color_norm.normalize(val, lo, hi));
        if K::PROFILE.geomesh_check_fill_alpha && (col.a * eff_alpha).clamp(0.0, 1.0) <= 0.0 {
            continue;
        }
        k.geomesh_cell(&pts, col, active_ec, eff_alpha);
    }
    k.geomesh_end(active_ec, eff_alpha);
    Ok(())
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::TriColor`.
pub struct TriColorMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub z: &'a [f64],
    pub triangles: Option<&'a [[u32; 3]]>,
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
}

/// Lower a Cartesian `TriColor` series into `k`.
pub fn lower_tricolor<K: MarkSink>(
    m: &TriColorMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    k: &mut K,
) -> Result<(), CoreError> {
    let n = m.x.len().min(m.y.len()).min(m.z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = k.resolve_colormap(spec, m.colormap)?;
    let tris: Cow<'_, [[u32; 3]]> = match m.triangles {
        Some(t) => Cow::Borrowed(t),
        None => Cow::Owned(delaunay_triangulate(&m.x[..n], &m.y[..n])),
    };
    if tris.is_empty() {
        return Ok(());
    }
    let (lo, hi) = resolve_vmin_vmax(&m.z[..n], m.vmin, m.vmax);

    if K::PROFILE.tricolor_vertex_shaded {
        let mut verts: Vec<Option<ColoredVert<K::S>>> = vec![None; n];
        for i in 0..n {
            if !m.z[i].is_finite() {
                continue;
            }
            if let Some((px, py)) = k.map(m.x[i], m.y[i]) {
                let col = cmap.sample(color_norm.normalize(m.z[i], lo, hi));
                verts[i] = Some((px, py, col));
            }
        }
        k.vertex_colored_tris(&verts, &tris, m.edgecolor, m.edgewidth, m.alpha);
        return Ok(());
    }

    let eff_alpha = m.alpha.clamp(0.0, 1.0);
    let has_edges = m.edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0) && m.edgewidth > 0.0;
    let edge = if has_edges {
        m.edgecolor.map(|ec| (ec, m.edgewidth))
    } else {
        None
    };

    if !has_edges {
        k.crisp_group(true);
    }
    for &[i0, i1, i2] in tris.iter() {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let (z0, z1, z2) = (m.z[u0], m.z[u1], m.z[u2]);
        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }
        let (Some(p0), Some(p1), Some(p2)) = (
            k.map(m.x[u0], m.y[u0]),
            k.map(m.x[u1], m.y[u1]),
            k.map(m.x[u2], m.y[u2]),
        ) else {
            continue;
        };
        let z_mean = (z0 + z1 + z2) / 3.0;
        let col = cmap.sample(color_norm.normalize(z_mean, lo, hi));
        let style = ShapeStyle::new(col, edge, eff_alpha, HatchPattern::None);
        if K::PROFILE.tricolor_use_convex_poly {
            k.convex_polygon(&[p0, p1, p2], style);
        } else {
            k.polygon(&[p0, p1, p2], style, StrokeJoin::Round);
        }
    }
    if !has_edges {
        k.crisp_group(false);
    }
    Ok(())
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::TriContour`.
pub struct TriContourMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub z: &'a [f64],
    pub triangles: Option<&'a [[u32; 3]]>,
    pub levels: &'a [f64],
    pub filled: bool,
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub linewidth: f64,
    pub alpha: f32,
}

/// Lower a Cartesian `TriContour` series into `k`.
pub fn lower_tricontour<K: MarkSink>(
    m: &TriContourMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    k: &mut K,
) -> Result<(), CoreError> {
    let n = m.x.len().min(m.y.len()).min(m.z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = k.resolve_colormap(spec, m.colormap)?;
    let tris: Cow<'_, [[u32; 3]]> = match m.triangles {
        Some(t) => Cow::Borrowed(t),
        None => Cow::Owned(delaunay_triangulate(&m.x[..n], &m.y[..n])),
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (resolved_levels, lo, hi, _, _) = resolve_contour_levels_and_bounds(
        &m.z[..n],
        m.levels,
        m.filled,
        m.vmin,
        m.vmax,
        K::PROFILE.contour_levels_use_vmin_vmax,
        true,
    );
    if resolved_levels.is_empty() {
        return Ok(());
    }

    if m.filled {
        if resolved_levels.len() < 2 {
            return Ok(());
        }
        let bands = compute_tricontour_filled_bands(
            &m.x[..n],
            &m.y[..n],
            &m.z[..n],
            &tris,
            &resolved_levels,
        );
        for (band_idx, band_tris) in bands {
            if band_idx + 1 >= resolved_levels.len() {
                continue;
            }
            let mid = 0.5 * (resolved_levels[band_idx] + resolved_levels[band_idx + 1]);
            let col = cmap.sample(color_norm.normalize(mid, lo, hi));
            if (col.a * m.alpha).clamp(0.0, 1.0) <= 0.0 {
                continue;
            }
            if K::PROFILE.tricontour_per_tri {
                let style = ShapeStyle::new(col, None, m.alpha, HatchPattern::None);
                for tri in band_tris {
                    if let (Some(p0), Some(p1), Some(p2)) = (
                        k.map(tri[0][0], tri[0][1]),
                        k.map(tri[1][0], tri[1][1]),
                        k.map(tri[2][0], tri[2][1]),
                    ) {
                        k.convex_polygon(&[p0, p1, p2], style);
                    }
                }
            } else {
                k.contour_band_begin(col, m.alpha);
                for tri in band_tris {
                    if let (Some(p0), Some(p1), Some(p2)) = (
                        k.map(tri[0][0], tri[0][1]),
                        k.map(tri[1][0], tri[1][1]),
                        k.map(tri[2][0], tri[2][1]),
                    ) {
                        k.contour_band_poly(&[p0, p1, p2]);
                    }
                }
                k.contour_band_end(col, m.alpha);
            }
        }
    } else {
        let contour_levels =
            compute_tricontours(&m.x[..n], &m.y[..n], &m.z[..n], &tris, &resolved_levels);
        let lw = if K::PROFILE.tricontour_lw_fallback > 0.0 && !m.linewidth.is_finite() {
            K::PROFILE.tricontour_lw_fallback
        } else {
            m.linewidth.max(K::PROFILE.contour_lw_floor)
        };
        let neg_dashed = m.colormap.starts_with("__mono_dash_");
        for cl in contour_levels {
            let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
            if (col.a * m.alpha).clamp(0.0, 1.0) <= 0.0 {
                continue;
            }
            let style = if neg_dashed && cl.level < 0.0 {
                ContourLineStyle::MonoNegDash
            } else {
                ContourLineStyle::DefaultSolid
            };
            let mut runs: Vec<Vec<(K::S, K::S)>> = Vec::new();
            for poly in &cl.polylines {
                let mut run = Vec::new();
                for &[px, py] in poly {
                    if let Some(mp) = k.map(px, py) {
                        run.push(mp);
                    } else if !run.is_empty() {
                        runs.push(std::mem::take(&mut run));
                    }
                }
                if !run.is_empty() {
                    runs.push(run);
                }
            }
            if !runs.is_empty() {
                k.contour_polylines(
                    &runs,
                    Ink {
                        color: col,
                        alpha: m.alpha,
                        width_pt: lw,
                    },
                    style,
                );
            }
        }
    }
    Ok(())
}
