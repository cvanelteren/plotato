use super::fields::{
    render_geo_contour, render_geo_image, render_geo_mesh, render_geo_quadmesh,
    render_geo_tricolor, render_geo_tricontour,
};
use super::orthographic::orthographic_clip_polyline;
use super::paths::append_mapped_polyline;
use super::vectors::{render_geo_barbs, render_geo_quiver, render_geo_streamplot};
use crate::SvgError;
use crate::hatch::{resolve_hatch, resolve_hatch_color};
use crate::markers::push_marker;
use crate::util::{DataMapper2D, push_opacity_attr, resolve_vmin_vmax};
use plotato_core::{ColorNorm, FigureSpec, SeriesSpec, compute_hexbin};
use plotato_geo::{
    GeoProjection, project_lonlat_shifted, project_polyline_lonlat_shifted, projection_bounds,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};
use std::collections::HashSet;
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_series(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    clip_id: &str,
    geo_hatch_seen: &mut HashSet<String>,
) -> Result<(), SvgError> {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
            let has_custom_dash = dash_pattern
                .as_ref()
                .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
            if (*linestyle != LineStyle::None || has_custom_dash)
                && *linewidth > 0.0
                && eff_alpha > 0.0
            {
                let pts: Vec<(f64, f64)> =
                    x[..n].iter().copied().zip(y[..n].iter().copied()).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pts, projection, center_lon)
                };
                let mut path_d = String::new();
                for seg in &segs {
                    append_mapped_polyline(&mut path_d, seg, mapper);
                }
                if !path_d.is_empty() {
                    let is_dashed = has_custom_dash || !linestyle.dash_array(*linewidth).is_empty();
                    let linecap = capstyle.map_or(
                        if is_dashed { "butt" } else { "round" },
                        plotato_style::LineCap::as_svg_str,
                    );
                    let _ = write!(
                        out,
                        "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"{linecap}\" stroke-linejoin=\"round\"",
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", eff_alpha);
                    crate::util::push_custom_dash_attr(
                        out,
                        *linestyle,
                        *linewidth,
                        dash_pattern.as_deref(),
                        *dash_offset,
                    );
                    out.push_str("/>\n");
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let mfc = markerfacecolor.unwrap_or(*color);
                let mec = *markeredgecolor;
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
                for i in 0..n {
                    if let Some([px, py]) =
                        project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        && let Some((sx, sy)) = mapper.map_point(px, py)
                    {
                        push_marker(out, *marker, sx, sy, *markersize, mfc, mec, mew, *alpha);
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
            if *marker == MarkerShape::None {
                return Ok(());
            }
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                let cmap =
                    spec.resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cmap, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            for i in 0..n {
                let Some([px, py]) = project_lonlat_shifted(x[i], y[i], projection, center_lon)
                else {
                    continue;
                };
                let Some((sx, sy)) = mapper.map_point(px, py) else {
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
                let diam = area.sqrt();
                let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cmap.sample(mapper.color_norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                push_marker(
                    out, *marker, sx, sy, diam, pt_col, *edgecolor, *edgewidth, *alpha,
                );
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
            render_geo_quiver(
                out,
                x,
                y,
                u,
                v,
                *color,
                *scale,
                *linewidth,
                *head_length,
                *head_width,
                *alpha,
                projection,
                center_lon,
                mapper,
            );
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
            render_geo_quadmesh(
                out, spec, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, *alpha,
                *edgecolor, *linewidth, projection, center_lon, mapper,
            )?;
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
            render_geo_mesh(
                out,
                spec,
                lons,
                lats,
                cell_offsets,
                values,
                colormap,
                *vmin,
                *vmax,
                *alpha,
                *edgecolor,
                *linewidth,
                projection,
                center_lon,
                mapper,
            )?;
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
            render_geo_image(
                out,
                spec,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                *origin_lower,
                *alpha,
                projection,
                center_lon,
                mapper,
            )?;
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
            crate::series2d::render_geo_raster(
                out,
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
            )?;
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
            alpha,
            ..
        } => {
            render_geo_contour(
                out, spec, x, y, z, *nrows, *ncols, levels, *filled, *extend, colormap, *vmin,
                *vmax, *linewidth, *alpha, projection, center_lon, mapper,
            )?;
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
            render_geo_barbs(
                out,
                spec,
                x,
                y,
                u,
                v,
                *color,
                *length_pt,
                *linewidth,
                *alpha,
                *increments,
                flip_barb.as_ref(),
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                projection,
                center_lon,
                mapper,
            )?;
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
            render_geo_streamplot(
                out,
                spec,
                x,
                y,
                u,
                v,
                *nrows,
                *ncols,
                *density,
                *color,
                colormap.as_deref(),
                *linewidth,
                *arrow_size,
                *alpha,
                *vmin,
                *vmax,
                *linewidth_range,
                linewidth_field.as_deref(),
                projection,
                center_lon,
                lonlim,
                latlim,
                boundinglat,
                mapper,
                theme,
            )?;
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
            render_geo_fill_between(
                out,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                resolve_hatch(*hatch, ax_hatch),
                projection,
                center_lon,
                mapper,
                theme,
                clip_id,
                geo_hatch_seen,
            );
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
            render_geo_tricontour(
                out,
                spec,
                x,
                y,
                z,
                triangles.as_deref(),
                levels,
                *filled,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                *alpha,
                projection,
                center_lon,
                mapper,
            )?;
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
            render_geo_tricolor(
                out,
                spec,
                x,
                y,
                z,
                triangles.as_deref(),
                colormap,
                *vmin,
                *vmax,
                *edgecolor,
                *edgewidth,
                *alpha,
                projection,
                center_lon,
                mapper,
            )?;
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
            render_geo_hexbin(
                out, spec, x, y, *gridsize, colormap, *vmin, *vmax, norm, *alpha, projection,
                center_lon, mapper,
            )?;
        }
        _ => {}
    }
    Ok(())
}

fn ensure_geo_hatch_pattern(
    out: &mut String,
    clip_id: &str,
    seen: &mut HashSet<String>,
    hatch: HatchPattern,
    color: Color,
    alpha: f32,
) -> Option<String> {
    if hatch.is_none() {
        return None;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return None;
    }
    let slug = match hatch {
        HatchPattern::None => return None,
        HatchPattern::Slash => "slash",
        HatchPattern::BackSlash => "backslash",
        HatchPattern::Cross => "cross",
        HatchPattern::Plus => "plus",
        HatchPattern::Horizontal => "horiz",
        HatchPattern::Vertical => "vert",
        HatchPattern::Dots => "dots",
    };
    let [r8, g8, b8, _] = color.to_rgba8();
    let a8 = (eff_alpha * 255.0).round() as u8;
    let id = format!("{clip_id}-gh-{slug}-{r8:02x}{g8:02x}{b8:02x}-{a8:02x}");

    if seen.insert(id.clone()) {
        let rgb = color.to_svg_rgb();
        let opacity_attr = if eff_alpha < 0.999 {
            format!(" stroke-opacity=\"{eff_alpha:.3}\"")
        } else {
            String::new()
        };
        let fill_opacity_attr = if eff_alpha < 0.999 {
            format!(" fill-opacity=\"{eff_alpha:.3}\"")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "<defs><pattern id=\"{id}\" width=\"6.00\" height=\"6.00\" patternUnits=\"userSpaceOnUse\">"
        );
        match hatch {
            HatchPattern::None => {}
            HatchPattern::Slash => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::BackSlash => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Cross => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50 M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Horizontal => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 0.00,3.00 L 6.00,3.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Vertical => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Plus => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 0.00,3.00 L 6.00,3.00 M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Dots => {
                let _ = writeln!(
                    out,
                    "  <circle cx=\"1.50\" cy=\"1.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/><circle cx=\"4.50\" cy=\"4.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/>"
                );
            }
        }
        out.push_str("</pattern></defs>\n");
    }

    Some(id)
}

#[allow(clippy::too_many_arguments)]
fn render_geo_fill_between(
    out: &mut String,
    lon: &[f64],
    lat1: &[f64],
    lat2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    clip_id: &str,
    geo_hatch_seen: &mut HashSet<String>,
) {
    let n = lon.len().min(lat1.len()).min(lat2.len());
    if n < 2 {
        return;
    }

    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = ensure_geo_hatch_pattern(out, clip_id, geo_hatch_seen, hatch, hatch_col, alpha);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();
    let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

    let flush_run = |out: &mut String, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            let mut path_d = String::new();
            let _ = write!(path_d, "M {:.2} {:.2}", top[0].0, top[0].1);
            for &(px, py) in &top[1..] {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            for &(px, py) in bot.iter().rev() {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            path_d.push_str(" Z");

            if let Some(pat_id) = hatch_id.as_deref() {
                if fill_alpha > 0.0 {
                    let _ = write!(out, "<path d=\"{path_d}\" fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    out.push_str(" stroke=\"none\"/>\n");
                }
                let _ = write!(out, "<path d=\"{path_d}\" fill=\"url(#{pat_id})\"");
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let sa = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            } else {
                let _ = write!(out, "<path d=\"{path_d}\"");
                if fill_alpha > 0.0 {
                    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                } else {
                    out.push_str(" fill=\"none\"");
                }
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let sa = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        let Some(p1) = project_lonlat_shifted(lon[i], lat1[i], projection, center_lon) else {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        let Some(p2) = project_lonlat_shifted(lon[i], lat2[i], projection, center_lon) else {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if (p1[0] - p2[0]).abs() > jump_x || (p1[1] - p2[1]).abs() > jump_y {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        }
        let (Some(s1), Some(s2)) = (
            mapper.map_point(p1[0], p1[1]),
            mapper.map_point(p2[0], p2[1]),
        ) else {
            flush_run(out, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if let Some((prev1, prev2)) = prev_proj
            && ((p1[0] - prev1[0]).abs() > jump_x
                || (p1[1] - prev1[1]).abs() > jump_y
                || (p2[0] - prev2[0]).abs() > jump_x
                || (p2[1] - prev2[1]).abs() > jump_y)
        {
            flush_run(out, &mut run_top, &mut run_bot);
        }
        run_top.push(s1);
        run_bot.push(s2);
        prev_proj = Some((p1, p2));
    }
    flush_run(out, &mut run_top, &mut run_bot);
}

#[allow(clippy::too_many_arguments)]
fn render_geo_hexbin(
    out: &mut String,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    gridsize: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len());
    if n == 0 {
        return Ok(());
    }
    let mut proj_x = Vec::with_capacity(n);
    let mut proj_y = Vec::with_capacity(n);
    for i in 0..n {
        if let Some([px, py]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon) {
            proj_x.push(px);
            proj_y.push(py);
        }
    }
    let cells = compute_hexbin(&proj_x, &proj_y, gridsize);
    if cells.is_empty() {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    out.push_str("<g shape-rendering=\"crispEdges\">\n");
    for cell in &cells {
        let t = norm.normalize(cell.count as f64, lo, hi);
        let col = cmap.sample(t);
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            continue;
        }
        let mut pts = [(0.0, 0.0); 6];
        let mut ok = true;
        for (idx, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = mapper.map_point(vx, vy) {
                pts[idx] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let rgb = col.to_svg_rgb();
        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
            pts[0].0,
            pts[0].1,
            pts[1].0,
            pts[1].1,
            pts[2].0,
            pts[2].1,
            pts[3].0,
            pts[3].1,
            pts[4].0,
            pts[4].1,
            pts[5].0,
            pts[5].1,
        );
        push_opacity_attr(out, "fill-opacity", fill_alpha);
        let _ = write!(out, " stroke=\"{rgb}\" stroke-width=\"0.35\"");
        push_opacity_attr(out, "stroke-opacity", fill_alpha);
        out.push_str("/>\n");
    }
    out.push_str("</g>\n");
    Ok(())
}
