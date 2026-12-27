//! Triangulated surface (`TriColor`, `TriContour`) rendering and band clipping for PDF.

use super::super::prelude::*;
use super::super::primitives::*;
use super::Series2DContext;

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
    match series {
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
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * a_mul), *edgewidth));

            for &[i0, i1, i2] in tris.iter() {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= n || u1 >= n || u2 >= n {
                    continue;
                }
                let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
                if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    continue;
                }
                let (Some(p0), Some(p1), Some(p2)) = (
                    mapper.map_point(x[u0], y[u0]),
                    mapper.map_point(x[u1], y[u1]),
                    mapper.map_point(x[u2], y[u2]),
                ) else {
                    continue;
                };
                let z_face = (z0 + z1 + z2) / 3.0;
                let col = cmap.sample(color_norm.normalize(z_face, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill), stroke);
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
            let (dmin, dmax) = finite_minmax(&z[..n]);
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

            if *filled {
                let mut sorted_levels = resolved_levels;
                sorted_levels.sort_by(|a, b| a.total_cmp(b));
                sorted_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                if sorted_levels.len() < 2 {
                    return Ok(());
                }
                let bands = compute_tricontour_filled_bands(
                    &x[..n],
                    &y[..n],
                    &z[..n],
                    &tris,
                    &sorted_levels,
                );
                for (band_idx, band_tris) in bands {
                    let mid = 0.5 * (sorted_levels[band_idx] + sorted_levels[band_idx + 1]);
                    let col = cmap.sample(color_norm.normalize(mid, lo, hi));
                    let fill_col = col.with_alpha(col.a * *alpha);
                    for tri in band_tris {
                        if let (Some(p0), Some(p1), Some(p2)) = (
                            mapper.map_point(tri[0][0], tri[0][1]),
                            mapper.map_point(tri[1][0], tri[1][1]),
                            mapper.map_point(tri[2][0], tri[2][1]),
                        ) {
                            fill_stroke_polygon(surface, &[p0, p1, p2], Some(fill_col), None);
                        }
                    }
                }
            } else {
                let contours =
                    compute_tricontours(&x[..n], &y[..n], &z[..n], &tris, &resolved_levels);
                let lw = linewidth.max(0.4);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contours {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha(col.a * *alpha);
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in cl.polylines {
                        let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
                        for [dx, dy] in poly {
                            if let Some(p) = mapper.map_point(dx, dy) {
                                mapped.push(p);
                            }
                        }
                        stroke_polyline(surface, &mapped, stroke_col, lw, dash, false);
                    }
                }
            }
        }

        _ => unreachable!("non-triangle series routed to triangles::render"),
    }
    Ok(())
}

/// Clip a triangle `[(pt, scalar); 3]` against `lo <= scalar <= hi` via Sutherland-Hodgman.
pub(in crate::draw) fn clip_tri_scalar_band(
    tri: &[([f64; 2], f64); 3],
    lo: f64,
    hi: f64,
) -> Vec<[f64; 2]> {
    fn clip_halfplane(
        poly: &[([f64; 2], f64)],
        threshold: f64,
        keep_ge: bool,
    ) -> Vec<([f64; 2], f64)> {
        if poly.is_empty() {
            return Vec::new();
        }
        let inside = |v: f64| {
            if keep_ge {
                v >= threshold
            } else {
                v <= threshold
            }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        let n = poly.len();
        for i in 0..n {
            let (pa, va) = poly[i];
            let (pb, vb) = poly[(i + 1) % n];
            let ina = inside(va);
            let inb = inside(vb);
            let interp = || -> ([f64; 2], f64) {
                let denom = vb - va;
                let t = if denom.abs() < 1e-15 {
                    0.5
                } else {
                    ((threshold - va) / denom).clamp(0.0, 1.0)
                };
                (
                    [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    threshold,
                )
            };
            match (ina, inb) {
                (true, true) => out.push((pb, vb)),
                (true, false) => out.push(interp()),
                (false, true) => {
                    out.push(interp());
                    out.push((pb, vb));
                }
                (false, false) => {}
            }
        }
        out
    }

    let step1 = clip_halfplane(tri, lo, true);
    let step2 = clip_halfplane(&step1, hi, false);
    step2.into_iter().map(|(p, _)| p).collect()
}
