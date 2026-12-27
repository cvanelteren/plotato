//! Image, geo-raster, quadmesh, and geomesh rendering for PDF.

use super::super::geo_series::render_geo_raster_pdf;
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
        SeriesSpec::Image {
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
            ..
        } => {
            if *nrows == 0 || *ncols == 0 || data.len() != nrows * ncols {
                return Ok(());
            }
            let [xmin, xmax, ymin, ymax] =
                extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
            let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
                mapper.map_x(xmin),
                mapper.map_x(xmax),
                mapper.map_y(ymin),
                mapper.map_y(ymax),
            ) else {
                return Ok(());
            };
            let dest_x = x0.min(x1);
            let dest_y = y0.min(y1);
            let dest_w = (x1 - x0).abs();
            let dest_h = (y1 - y0).abs();
            let Some(dest_size) = Size::from_wh(dest_w as f32, dest_h as f32) else {
                return Ok(());
            };

            let x_flipped = x1 < x0;
            let y_flipped = y0 < y1;
            let read_from_bottom = *origin_lower ^ y_flipped;

            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(data);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);

            let mut rgba = vec![0_u8; nrows * ncols * 4];
            for py in 0..*nrows {
                let src_r = if read_from_bottom {
                    *nrows - 1 - py
                } else {
                    py
                };
                for px in 0..*ncols {
                    let src_c = if x_flipped { *ncols - 1 - px } else { px };
                    let val = data[src_r * *ncols + src_c];
                    let out_idx = (py * *ncols + px) * 4;
                    if !val.is_finite() {
                        rgba[out_idx..out_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let c = cmap.sample(color_norm.normalize(val, lo, hi));
                        let [r8, g8, b8, a8] = c.with_alpha(c.a * a_mul).to_rgba8();
                        rgba[out_idx] = r8;
                        rgba[out_idx + 1] = g8;
                        rgba[out_idx + 2] = b8;
                        rgba[out_idx + 3] = a8;
                    }
                }
            }

            let mut png_bytes = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut png_bytes, *ncols as u32, *nrows as u32);
                encoder.set_color(png::ColorType::Rgba);
                encoder.set_depth(png::BitDepth::Eight);
                let mut writer = encoder
                    .write_header()
                    .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
                writer
                    .write_image_data(&rgba)
                    .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
            }

            let krilla_img = Image::from_png(
                png_bytes.into(),
                matches!(interpolation, Interpolation::Bilinear),
            )
            .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

            surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
            surface.draw_image(krilla_img, dest_size);
            surface.pop();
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
            render_geo_raster_pdf(
                surface,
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
                color_norm,
                theme,
            )?;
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
            if *nrows == 0 || *ncols == 0 || z.len() != *nrows * *ncols {
                return Ok(());
            }
            let nc1 = *ncols + 1;
            let nr1 = *nrows + 1;
            let is_1d = x_edges.len() == nc1 && y_edges.len() == nr1;
            let is_2d = x_edges.len() == nr1 * nc1 && y_edges.len() == nr1 * nc1;
            if !is_1d && !is_2d {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(z);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
            let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

            if is_2d {
                let mut batcher = ColorPathBatcher::with_capacity(256);
                let edge_opt = active_ec.map(|ec| (ec.with_alpha(ec.a * a_mul), eff_lw));
                for r in 0..*nrows {
                    let r0 = r * nc1;
                    let r1 = (r + 1) * nc1;
                    for c in 0..*ncols {
                        let val = z[r * *ncols + c];
                        if !val.is_finite() {
                            continue;
                        }
                        let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
                            mapper.map_point(x_edges[r0 + c], y_edges[r0 + c]),
                            mapper.map_point(x_edges[r0 + c + 1], y_edges[r0 + c + 1]),
                            mapper.map_point(x_edges[r1 + c + 1], y_edges[r1 + c + 1]),
                            mapper.map_point(x_edges[r1 + c], y_edges[r1 + c]),
                        ) else {
                            continue;
                        };
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        let fill = col.with_alpha(col.a * a_mul);
                        if fill.a <= 0.0 {
                            continue;
                        }
                        push_polygon_to_builder(batcher.bucket_mut(fill), &[m0, m1, m2, m3]);
                    }
                }
                let seam_sw = (edge_opt.is_none() && a_mul >= 0.99).then_some(0.2);
                batcher.flush_fill_stroke(surface, edge_opt, seam_sw);
            } else {
                let mut batcher = ColorPathBatcher::with_capacity(256);
                let mut edge_pb = active_ec.map(|_| PathBuilder::new());
                let mapped_x: Vec<Option<f64>> = x_edges.iter().map(|&v| mapper.map_x(v)).collect();
                let mapped_y: Vec<Option<f64>> = y_edges.iter().map(|&v| mapper.map_y(v)).collect();

                for r in 0..*nrows {
                    let (Some(cy0), Some(cy1)) = (mapped_y[r], mapped_y[r + 1]) else {
                        continue;
                    };
                    let ry = cy0.min(cy1);
                    let rh = (cy1 - cy0).abs();
                    if rh <= 0.0 {
                        continue;
                    }
                    for c in 0..*ncols {
                        let val = z[r * *ncols + c];
                        if !val.is_finite() {
                            continue;
                        }
                        let (Some(cx0), Some(cx1)) = (mapped_x[c], mapped_x[c + 1]) else {
                            continue;
                        };
                        let rx = cx0.min(cx1);
                        let rw = (cx1 - cx0).abs();
                        if rw <= 0.0 {
                            continue;
                        }
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        let fill = col.with_alpha(col.a * a_mul);
                        if fill.a <= 0.0 {
                            continue;
                        }
                        if let Some(kr) = krect(Rect::new(rx, ry, rw + 0.12, rh + 0.12)) {
                            batcher.bucket_mut(fill).push_rect(kr);
                        }
                        if let Some(pb) = edge_pb.as_mut()
                            && let Some(kr) = krect(Rect::new(rx, ry, rw, rh))
                        {
                            pb.push_rect(kr);
                        }
                    }
                }
                batcher.flush_fill_stroke(surface, None, None);
                if let (Some(ec), Some(pb)) = (active_ec, edge_pb)
                    && let Some(path) = pb.finish()
                    && let Some(stroke) = make_stroke(
                        ec.with_alpha(ec.a * a_mul),
                        eff_lw,
                        &[],
                        LineCap::Butt,
                        LineJoin::Miter,
                    )
                {
                    surface.set_fill(None);
                    surface.set_stroke(Some(stroke));
                    surface.draw_path(&path);
                }
            }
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
            if values.is_empty()
                || cell_offsets.len() != values.len() + 1
                || lons.len() != lats.len()
            {
                return Ok(());
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (dmin, dmax) = finite_minmax(values);
            let lo = vmin.unwrap_or(dmin);
            let hi = vmax.unwrap_or(dmax);
            let a_mul = alpha.clamp(0.0, 1.0);
            if a_mul <= 0.0 {
                return Ok(());
            }
            let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
            let edge_opt = edgecolor
                .filter(|c| c.a > 0.0 && eff_lw > 0.0)
                .map(|c| (c.with_alpha(c.a * a_mul), eff_lw));
            let mut batcher = ColorPathBatcher::with_capacity(256);
            for (ci, &val) in values.iter().enumerate() {
                if !val.is_finite() {
                    continue;
                }
                let start = cell_offsets[ci];
                let end = cell_offsets[ci + 1];
                if end < start + 3 || end > lons.len() {
                    continue;
                }
                let mapped: Vec<[f64; 2]> = (start..end)
                    .filter_map(|i| mapper.map_point(lons[i], lats[i]))
                    .collect();
                if mapped.len() < 3 {
                    continue;
                }
                let col = cmap.sample(color_norm.normalize(val, lo, hi));
                let fill = col.with_alpha(col.a * a_mul);
                if fill.a <= 0.0 {
                    continue;
                }
                push_polygon_to_builder(batcher.bucket_mut(fill), &mapped);
            }
            let seam_sw = (edge_opt.is_none() && a_mul >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(surface, edge_opt, seam_sw);
        }

        _ => unreachable!("non-raster series routed to raster::render"),
    }
    Ok(())
}
