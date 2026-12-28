//! Geographic `TriContour` lowering (filled bands and iso-lines).

use std::borrow::Cow;

use crate::norm::ColorNorm;
use crate::spec::{FigureSpec, SeriesSpec};
use crate::{CoreError, compute_tricontours, delaunay_triangulate};
use plotato_geo::geo_marks::{geo_jump_thresholds, project_geo_polyline};
use plotato_geo::project_lonlat_shifted;
use plotato_style::{Color, LineStyle, Theme};

use super::contours::{clip_tri_to_band, resolve_contour_levels};
use super::{GeoCtx, GeoLineStyle, GeoSink, resolve_geo_bounds, resolve_geo_cmap};

/// Lower `SeriesSpec::TriContour` (filled bands and iso-lines) on geographic axes.
pub fn lower_geo_tricontour<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::TriContour {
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
    if tris.is_empty() {
        return Ok(());
    }
    let (zmin, zmax) = resolve_geo_bounds(&z[..n], None, None, S::PROFILE.expand_constant_bounds);
    let (resolved_levels, lo, hi) =
        resolve_contour_levels(levels, (zmin, zmax), (*vmin, *vmax), *filled, false, false);
    if resolved_levels.is_empty() {
        return Ok(());
    }
    let (jump_x, jump_y) = geo_jump_thresholds(geo.projection, S::PROFILE.jump_min_span);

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
            bands.push((
                blo,
                bhi,
                cmap.sample(color_norm.normalize(0.5 * (blo + bhi), lo, hi)),
            ));
        }
        bands.push((last, hi_sentinel, cmap.sample(1.0)));
        let last_band_idx = bands.len() - 1;
        let band_colors: Vec<Color> = bands.iter().map(|&(_, _, c)| c).collect();

        sink.filled_contour_begin(bands.len());
        let mut poly_buf = [[0.0_f64; 2]; 8];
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
                project_lonlat_shifted(p0[0], p0[1], geo.projection, geo.center_lon),
                project_lonlat_shifted(p1[0], p1[1], geo.projection, geo.center_lon),
                project_lonlat_shifted(p2[0], p2[1], geo.projection, geo.center_lon),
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
            for (b, &(blo, bhi, col)) in bands.iter().enumerate() {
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
                for (k, &[plon, plat]) in poly_buf[..count].iter().enumerate() {
                    if let Some([px, py]) =
                        project_lonlat_shifted(plon, plat, geo.projection, geo.center_lon)
                    {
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
        sink.filled_contour_end(&band_colors, eff_alpha);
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
                project_lonlat_shifted(x[u0], y[u0], geo.projection, geo.center_lon),
                project_lonlat_shifted(x[u1], y[u1], geo.projection, geo.center_lon),
                project_lonlat_shifted(x[u2], y[u2], geo.projection, geo.center_lon),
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

        let contours =
            compute_tricontours(&x[..n], &y[..n], &z[..n], &valid_tris, &resolved_levels);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let neg_dash: [f64; 2] = [4.5, 3.0];

        for (lvl_idx, cl) in contours.into_iter().enumerate() {
            let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
            let is_neg_dash = neg_dashed && cl.level < 0.0;
            let mut segs = Vec::new();
            for poly in &cl.polylines {
                let pairs: Vec<(f64, f64)> = poly.iter().map(|&[a, b]| (a, b)).collect();
                segs.extend(project_geo_polyline(&pairs, geo.projection, geo.center_lon));
            }
            if !segs.is_empty() {
                let style = GeoLineStyle {
                    color: col,
                    linewidth: lw,
                    linestyle: if is_neg_dash {
                        LineStyle::Dashed
                    } else {
                        LineStyle::Solid
                    },
                    dash_pattern: is_neg_dash.then_some(&neg_dash[..]),
                    dash_offset: None,
                    capstyle: None,
                    alpha: eff_alpha,
                    round_caps: true,
                };
                sink.line_contour_level(lvl_idx, &segs, &style);
            }
        }
    }

    Ok(())
}
