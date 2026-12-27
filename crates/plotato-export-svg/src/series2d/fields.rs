use super::distributions::emit_rect;
use crate::SvgError;
use crate::util::{DataMapper2D, push_dash_attr, push_opacity_attr, resolve_vmin_vmax};
use base64::Engine as _;
use plotato_core::{
    ColorbarExtend, FigureSpec, Interpolation, compute_contours, compute_tricontour_filled_bands,
    compute_tricontours, delaunay_triangulate,
};
use plotato_style::{Color, LineStyle};
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_image(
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
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0 || ncols == 0 || data.len() != nrows * ncols {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let [xmin, xmax, ymin, ymax] =
        extent.unwrap_or([-0.5, ncols as f64 - 0.5, -0.5, nrows as f64 - 0.5]);

    let Some((cx0, cy0)) = mapper.map_point(xmin, ymin) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(xmax, ymax) else {
        return Ok(());
    };

    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);

    let mut rgba = Vec::with_capacity(nrows * ncols * 4);
    for py_r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        for px_c in 0..ncols {
            let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
            let val = data[src_r * ncols + src_c];
            if !val.is_finite() {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let t = mapper.color_norm.normalize(val, lo, hi);
                let mut px = cmap.sample(t).to_rgba8();
                px[3] = ((px[3] as f32) * eff_alpha).round() as u8;
                rgba.extend_from_slice(&px);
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
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);

    let _ = write!(
        out,
        "<image href=\"data:image/png;base64,{b64}\" x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" preserveAspectRatio=\"none\""
    );
    if interpolation == Interpolation::Nearest {
        out.push_str(" image-rendering=\"pixelated\"");
    }
    out.push_str("/>\n");
    Ok(())
}

/// Render a pre-reprojected [`plotato_core::SeriesSpec::GeoRaster`] in projected coordinates
/// as an embedded RGBA PNG `<image>` where `NaN` / out-of-domain pixels are 100% transparent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_geo_raster(
    out: &mut String,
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
) -> Result<(), SvgError> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let Some((cx0, cy0)) = mapper.map_point(x_bounds.0, y_bounds.0) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(x_bounds.1, y_bounds.1) else {
        return Ok(());
    };

    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    // GeoRaster row 0 is at y_bounds.1 (top / origin_lower = false).
    let flip_y = cy0 < cy1;
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let mut rgba = Vec::with_capacity(nrows * ncols * 4);
    if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        for py_r in 0..nrows {
            let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
            for px_c in 0..ncols {
                let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
                let base = (src_r * ncols + src_c) * 4;
                let a = ((buf[base + 3] as f32) * eff_alpha).round() as u8;
                rgba.extend_from_slice(&[buf[base], buf[base + 1], buf[base + 2], a]);
            }
        }
    } else {
        if values.len() != nrows * ncols {
            return Ok(());
        }
        let cmap = spec.resolve_colormap(colormap)?;
        let (lo, hi) = resolve_vmin_vmax(values, vmin, vmax);
        for py_r in 0..nrows {
            let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
            for px_c in 0..ncols {
                let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
                let val = values[src_r * ncols + src_c];
                if !val.is_finite() {
                    rgba.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    let t = mapper.color_norm.normalize(val, lo, hi);
                    let mut px = cmap.sample(t).to_rgba8();
                    px[3] = ((px[3] as f32) * eff_alpha).round() as u8;
                    rgba.extend_from_slice(&px);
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
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);

    let _ = write!(
        out,
        "<image href=\"data:image/png;base64,{b64}\" x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" preserveAspectRatio=\"none\""
    );
    if interpolation == Interpolation::Nearest {
        out.push_str(" image-rendering=\"pixelated\"");
    }
    out.push_str("/>\n");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_quadmesh(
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
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0 || ncols == 0 || z.len() != nrows * ncols {
        return Ok(());
    }
    let nc1 = ncols + 1;
    let nr1 = nrows + 1;
    let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
    let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    if is_2d {
        if active_ec.is_none() {
            out.push_str("<g shape-rendering=\"crispEdges\">\n");
        }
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
                let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
                let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
                if fill_alpha <= 0.0 {
                    continue;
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
            }
        }
        if active_ec.is_none() {
            out.push_str("</g>\n");
        }
        return Ok(());
    }

    out.push_str("<g shape-rendering=\"crispEdges\">\n");
    for r in 0..nrows {
        for c in 0..ncols {
            let val = z[r * ncols + c];
            if !val.is_finite() {
                continue;
            }
            let Some((cx0, cy0)) = mapper.map_point(x_edges[c], y_edges[r]) else {
                continue;
            };
            let Some((cx1, cy1)) = mapper.map_point(x_edges[c + 1], y_edges[r + 1]) else {
                continue;
            };
            let rx = cx0.min(cx1);
            let ry = cy0.min(cy1);
            let rw = (cx1 - cx0).abs();
            let rh = (cy1 - cy0).abs();
            let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
            let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
            if fill_alpha > 0.0 {
                emit_rect(out, rx, ry, rw, rh, col, fill_alpha, None, 0.0, eff_alpha);
            }
        }
    }
    out.push_str("</g>\n");

    if let Some(ec) = active_ec {
        let stroke_alpha = (ec.a * eff_alpha).clamp(0.0, 1.0);
        if stroke_alpha > 0.0 {
            let _ = write!(
                out,
                "<g fill=\"none\" stroke=\"{}\" stroke-width=\"{eff_lw:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str(">\n");
            for r in 0..nrows {
                for c in 0..ncols {
                    let val = z[r * ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let Some((cx0, cy0)) = mapper.map_point(x_edges[c], y_edges[r]) else {
                        continue;
                    };
                    let Some((cx1, cy1)) = mapper.map_point(x_edges[c + 1], y_edges[r + 1]) else {
                        continue;
                    };
                    let rx = cx0.min(cx1);
                    let ry = cy0.min(cy1);
                    let rw = (cx1 - cx0).abs();
                    let rh = (cy1 - cy0).abs();
                    if rw > 0.0 && rh > 0.0 {
                        let _ = writeln!(
                            out,
                            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\"/>"
                        );
                    }
                }
            }
            out.push_str("</g>\n");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_mesh_cartesian(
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
    if active_ec.is_none() {
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }
    for (ci, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let s = cell_offsets[ci];
        let e = cell_offsets[ci + 1];
        if e < s + 3 || e > lons.len() {
            continue;
        }
        let mut pts = String::new();
        let mut count = 0usize;
        for i in s..e {
            if let Some((sx, sy)) = mapper.map_point(lons[i], lats[i]) {
                if count > 0 {
                    pts.push(' ');
                }
                let _ = write!(pts, "{sx:.2},{sy:.2}");
                count += 1;
            }
        }
        if count < 3 {
            continue;
        }
        let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            continue;
        }
        let rgb = col.to_svg_rgb();
        let _ = write!(out, "<polygon points=\"{pts}\" fill=\"{rgb}\"");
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
    if active_ec.is_none() {
        out.push_str("</g>\n");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_contour(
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
    linestyles: Option<&[LineStyle]>,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }

    let cmap = spec.resolve_colormap(colormap)?;
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> =
            plotato_core::compute_ticks(zmin, zmax, &plotato_core::ScaleKind::Linear, 9)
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

        let mut band_paths = vec![String::new(); bands.len()];
        let last_band_idx = bands.len() - 1;

        let get_pt = |r: usize, c: usize| -> ([f64; 2], f64) {
            let v = z[r * ncols + c];
            if is_1d {
                ([x[c], y[r]], v)
            } else {
                let idx = r * ncols + c;
                ([x[idx], y[idx]], v)
            }
        };

        for r in 0..(nrows - 1) {
            for c in 0..(ncols - 1) {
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
                        let mut mapped = Vec::with_capacity(poly.len());
                        let mut all_ok = true;
                        for &(px, py) in &poly {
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

        for ((_, _, col), path_d) in bands.into_iter().zip(band_paths.into_iter()) {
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
        let contour_levels = compute_contours(x, y, z, nrows, ncols, &resolved_levels);
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let custom_ls = linestyles.filter(|v| !v.is_empty());
        for (level_idx, cl) in contour_levels.into_iter().enumerate() {
            let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
            if level_ls == Some(LineStyle::None) {
                continue;
            }
            let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
            let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for poly in &cl.polylines {
                let mut started = false;
                for &[px, py] in poly {
                    if let Some((mx, my)) = mapper.map_point(px, py) {
                        if !started {
                            if !path_d.is_empty() {
                                path_d.push(' ');
                            }
                            let _ = write!(path_d, "M {mx:.2} {my:.2}");
                            started = true;
                        } else {
                            let _ = write!(path_d, " L {mx:.2} {my:.2}");
                        }
                    } else {
                        started = false;
                    }
                }
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    col.to_svg_rgb()
                );
                if let Some(ls) = level_ls {
                    push_dash_attr(out, ls, lw);
                } else if neg_dashed && cl.level < 0.0 {
                    out.push_str(" stroke-dasharray=\"4.5,3\"");
                }
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                out.push_str("/>\n");
            }
        }
    }

    Ok(())
}

/// Clip a triangle of `(point, value)` pairs to the scalar interval `[blo, bhi]`.
pub(crate) fn clip_tri_to_band(tri: &[([f64; 2], f64); 3], blo: f64, bhi: f64) -> Vec<(f64, f64)> {
    let mut poly: Vec<([f64; 2], f64)> = tri.to_vec();
    poly = clip_poly_halfplane(&poly, blo, true);
    if poly.len() < 3 {
        return Vec::new();
    }
    poly = clip_poly_halfplane(&poly, bhi, false);
    if poly.len() < 3 {
        return Vec::new();
    }
    poly.into_iter().map(|(p, _)| (p[0], p[1])).collect()
}

fn clip_poly_halfplane(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
) -> Vec<([f64; 2], f64)> {
    let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
    let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
        let dv = b.1 - a.1;
        let t = if dv.abs() < 1e-18 {
            0.5
        } else {
            ((thresh - a.1) / dv).clamp(0.0, 1.0)
        };
        (
            [
                a.0[0] + t * (b.0[0] - a.0[0]),
                a.0[1] + t * (b.0[1] - a.0[1]),
            ],
            thresh,
        )
    };

    let mut out = Vec::with_capacity(poly.len() + 2);
    if poly.is_empty() {
        return out;
    }
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(super) fn render_tricolor(
    out: &mut String,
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
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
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

    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    let has_edges = edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0) && edgewidth > 0.0;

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
        let Some((p0x, p0y)) = mapper.map_point(x[u0], y[u0]) else {
            continue;
        };
        let Some((p1x, p1y)) = mapper.map_point(x[u1], y[u1]) else {
            continue;
        };
        let Some((p2x, p2y)) = mapper.map_point(x[u2], y[u2]) else {
            continue;
        };
        let z_mean = (z0 + z1 + z2) / 3.0;
        let col = cmap.sample(mapper.color_norm.normalize(z_mean, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);

        let _ = write!(
            out,
            "<polygon points=\"{p0x:.2},{p0y:.2} {p1x:.2},{p1y:.2} {p2x:.2},{p2y:.2}\""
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

#[allow(clippy::too_many_arguments)]
pub(super) fn render_tricontour(
    out: &mut String,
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
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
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

    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);
    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> =
            plotato_core::compute_ticks(zmin, zmax, &plotato_core::ScaleKind::Linear, 9)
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
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for tri in band_tris {
                let (Some((p0x, p0y)), Some((p1x, p1y)), Some((p2x, p2y))) = (
                    mapper.map_point(tri[0][0], tri[0][1]),
                    mapper.map_point(tri[1][0], tri[1][1]),
                    mapper.map_point(tri[2][0], tri[2][1]),
                ) else {
                    continue;
                };
                if !path_d.is_empty() {
                    path_d.push(' ');
                }
                let _ = write!(
                    path_d,
                    "M {p0x:.2} {p0y:.2} L {p1x:.2} {p1y:.2} L {p2x:.2} {p2y:.2} Z"
                );
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                    col.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", fill_alpha);
                out.push_str("/>\n");
            }
        }
    } else {
        let contour_levels = compute_tricontours(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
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
                let mut started = false;
                for &[px, py] in poly {
                    if let Some((mx, my)) = mapper.map_point(px, py) {
                        if !started {
                            if !path_d.is_empty() {
                                path_d.push(' ');
                            }
                            let _ = write!(path_d, "M {mx:.2} {my:.2}");
                            started = true;
                        } else {
                            let _ = write!(path_d, " L {mx:.2} {my:.2}");
                        }
                    } else {
                        started = false;
                    }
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
