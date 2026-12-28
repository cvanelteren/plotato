use super::distributions::{RectStyle, emit_rect};
use crate::SvgError;
use crate::util::{DataMapper2D, push_opacity_attr, push_svg_point_pair, resolve_vmin_vmax};
use base64::Engine as _;
use plotato_core::marks::{
    ImageMark, QuadMeshMark, rasterize_rgba_grid, rasterize_scalar_grid_rgba,
};
use plotato_core::{FigureSpec, Interpolation};
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use std::fmt::Write as _;

pub(super) fn render_image(
    out: &mut String,
    spec: &FigureSpec,
    m: &ImageMark<'_>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let ImageMark {
        data,
        nrows,
        ncols,
        extent,
        colormap,
        vmin,
        vmax,
        origin_lower,
        interpolation,
        alpha,
    } = *m;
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

    let rgba = rasterize_scalar_grid_rgba(
        data,
        nrows,
        ncols,
        flip_x,
        flip_y,
        &cmap,
        mapper.color_norm,
        lo,
        hi,
        eff_alpha,
        false,
    );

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

pub(crate) struct GeoRasterParams<'a> {
    pub values: &'a [f64],
    pub src_rgba: Option<&'a [u8]>,
    pub nrows: usize,
    pub ncols: usize,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub interpolation: Interpolation,
    pub alpha: f32,
}

/// Render a pre-reprojected [`plotato_core::SeriesSpec::GeoRaster`] in projected coordinates
/// as an embedded RGBA PNG `<image>` where `NaN` / out-of-domain pixels are 100% transparent.
pub(crate) fn render_geo_raster(
    out: &mut String,
    spec: &FigureSpec,
    r: &GeoRasterParams<'_>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let GeoRasterParams {
        values,
        src_rgba,
        nrows,
        ncols,
        x_bounds,
        y_bounds,
        colormap,
        vmin,
        vmax,
        interpolation,
        alpha,
    } = *r;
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

    let rgba = if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        rasterize_rgba_grid(buf, nrows, ncols, flip_x, flip_y, eff_alpha)
    } else {
        if values.len() != nrows * ncols {
            return Ok(());
        }
        let cmap = spec.resolve_colormap(colormap)?;
        let (lo, hi) = resolve_vmin_vmax(values, vmin, vmax);
        rasterize_scalar_grid_rgba(
            values,
            nrows,
            ncols,
            flip_x,
            flip_y,
            &cmap,
            mapper.color_norm,
            lo,
            hi,
            eff_alpha,
            false,
        )
    };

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

pub(super) fn render_quadmesh(
    out: &mut String,
    spec: &FigureSpec,
    m: &QuadMeshMark<'_>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let QuadMeshMark {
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
    } = *m;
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
                out.push_str("<polygon points=\"");
                push_svg_point_pair(out, s0.0, s0.1);
                out.push(' ');
                push_svg_point_pair(out, s1.0, s1.1);
                out.push(' ');
                push_svg_point_pair(out, s2.0, s2.1);
                out.push(' ');
                push_svg_point_pair(out, s3.0, s3.1);
                out.push_str("\" fill=\"");
                push_svg_rgb(out, col);
                out.push('"');
                push_opacity_attr(out, "fill-opacity", fill_alpha);
                if let Some(ec) = active_ec {
                    let sa = (ec.a * eff_alpha).clamp(0.0, 1.0);
                    out.push_str(" stroke=\"");
                    push_svg_rgb(out, ec);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, eff_lw);
                    out.push_str("\" stroke-linejoin=\"round\"");
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"");
                    push_svg_rgb(out, col);
                    out.push_str("\" stroke-width=\"0.25\"");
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
                emit_rect(
                    out,
                    [rx, ry, rw, rh],
                    RectStyle {
                        color: col,
                        fill_alpha,
                        edgecolor: None,
                        edgewidth: 0.0,
                        alpha: eff_alpha,
                    },
                );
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
