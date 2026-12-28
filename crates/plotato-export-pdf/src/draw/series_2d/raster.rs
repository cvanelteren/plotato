//! Image and quadmesh rendering for PDF.

use super::super::axes_2d::DataMapper2D;
use super::super::prelude::*;
use super::super::primitives::*;
use plotato_core::marks::{ImageMark, QuadMeshMark, rasterize_scalar_grid_rgba};

pub(super) fn render_image_pdf(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    theme: &Theme,
    m: &ImageMark<'_>,
) -> Result<(), PdfError> {
    if m.nrows == 0 || m.ncols == 0 || m.data.len() != m.nrows * m.ncols {
        return Ok(());
    }
    let [xmin, xmax, ymin, ymax] =
        m.extent
            .unwrap_or([-0.5, m.ncols as f64 - 0.5, -0.5, m.nrows as f64 - 0.5]);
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
    let read_from_bottom = m.origin_lower ^ y_flipped;

    let cmap = resolve_colormap(spec, m.colormap, &theme.cmap_sequential);
    let (dmin, dmax) = finite_minmax(m.data);
    let lo = m.vmin.unwrap_or(dmin);
    let hi = m.vmax.unwrap_or(dmax);
    let a_mul = m.alpha.clamp(0.0, 1.0);

    let rgba = rasterize_scalar_grid_rgba(
        m.data,
        m.nrows,
        m.ncols,
        x_flipped,
        read_from_bottom,
        &cmap,
        color_norm,
        lo,
        hi,
        a_mul,
        true,
    );

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, m.ncols as u32, m.nrows as u32);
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
        matches!(m.interpolation, Interpolation::Bilinear),
    )
    .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

    surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
    surface.draw_image(krilla_img, dest_size);
    surface.pop();
    Ok(())
}

pub(super) fn render_quadmesh_pdf(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    theme: &Theme,
    m: &QuadMeshMark<'_>,
) -> Result<(), PdfError> {
    if m.nrows == 0 || m.ncols == 0 || m.z.len() != m.nrows * m.ncols {
        return Ok(());
    }
    let nc1 = m.ncols + 1;
    let nr1 = m.nrows + 1;
    let is_1d = m.x_edges.len() == nc1 && m.y_edges.len() == nr1;
    let is_2d = m.x_edges.len() == nr1 * nc1 && m.y_edges.len() == nr1 * nc1;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let cmap = resolve_colormap(spec, m.colormap, &theme.cmap_sequential);
    let (dmin, dmax) = finite_minmax(m.z);
    let lo = m.vmin.unwrap_or(dmin);
    let hi = m.vmax.unwrap_or(dmax);
    let a_mul = m.alpha.clamp(0.0, 1.0);
    let eff_lw = m.linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = m.edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    if is_2d {
        let mut batcher = ColorPathBatcher::with_capacity(256);
        let edge_opt = active_ec.map(|ec| (ec.with_alpha(ec.a * a_mul), eff_lw));
        for r in 0..m.nrows {
            let r0 = r * nc1;
            let r1 = (r + 1) * nc1;
            for c in 0..m.ncols {
                let val = m.z[r * m.ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
                    mapper.map_point(m.x_edges[r0 + c], m.y_edges[r0 + c]),
                    mapper.map_point(m.x_edges[r0 + c + 1], m.y_edges[r0 + c + 1]),
                    mapper.map_point(m.x_edges[r1 + c + 1], m.y_edges[r1 + c + 1]),
                    mapper.map_point(m.x_edges[r1 + c], m.y_edges[r1 + c]),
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
        let mapped_x: Vec<Option<f64>> = m.x_edges.iter().map(|&v| mapper.map_x(v)).collect();
        let mapped_y: Vec<Option<f64>> = m.y_edges.iter().map(|&v| mapper.map_y(v)).collect();

        for r in 0..m.nrows {
            let (Some(cy0), Some(cy1)) = (mapped_y[r], mapped_y[r + 1]) else {
                continue;
            };
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            if rh <= 0.0 {
                continue;
            }
            for c in 0..m.ncols {
                let val = m.z[r * m.ncols + c];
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
    Ok(())
}
