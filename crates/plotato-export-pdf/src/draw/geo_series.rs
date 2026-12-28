//! PDF `GeoSink` adapter, geographic raster encoder, and cartographic patch rendering.

use super::axes_2d::*;
use super::prelude::*;
use super::primitives::*;
use super::series_2d::*;
use plotato_core::CoreError;
use plotato_core::geo_plots::marks::{
    GeoArrowStyle, GeoCtx, GeoFillStyle, GeoLineStyle, GeoPatchArrowStyle, GeoProfile,
    GeoRasterRef, GeoSink, geo_screen_scale, try_lower_geo_patch, try_lower_geo_series,
};

struct PdfGeoSink<'a, 'b> {
    surface: &'a mut Surface<'b>,
    spec: &'a FigureSpec,
    mapper: &'a DataMapper2D<'a>,
    color_norm: &'a ColorNorm,
    theme: &'a Theme,
    fonts: &'a FontPack,
    mesh_batcher: Option<ColorPathBatcher>,
    mesh_edge: Option<(Color, f64)>,
    mesh_alpha: f32,
    mesh_is_image: bool,
    tricolor_batcher: Option<ColorPathBatcher>,
    tricolor_edge: Option<(Color, f64)>,
    tricolor_alpha: f32,
    band_builders: Vec<PathBuilder>,
}

impl<'a, 'b> PdfGeoSink<'a, 'b> {
    fn new(
        surface: &'a mut Surface<'b>,
        spec: &'a FigureSpec,
        mapper: &'a DataMapper2D<'a>,
        color_norm: &'a ColorNorm,
        theme: &'a Theme,
        fonts: &'a FontPack,
    ) -> Self {
        Self {
            surface,
            spec,
            mapper,
            color_norm,
            theme,
            fonts,
            mesh_batcher: None,
            mesh_edge: None,
            mesh_alpha: 1.0,
            mesh_is_image: false,
            tricolor_batcher: None,
            tricolor_edge: None,
            tricolor_alpha: 1.0,
            band_builders: Vec::new(),
        }
    }
}

impl GeoSink for PdfGeoSink<'_, '_> {
    const PROFILE: GeoProfile = GeoProfile::PDF;

    fn map_proj(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        self.mapper.map_point(px, py)
    }

    fn screen_scale(&self) -> (f64, f64, f64, f64) {
        geo_screen_scale(
            self.mapper.plot_box.width,
            self.mapper.plot_box.height,
            self.mapper.x_bounds,
            self.mapper.y_bounds,
            self.mapper.invert_x,
            self.mapper.invert_y,
        )
    }

    fn plot_size_pt(&self) -> (f64, f64) {
        (self.mapper.plot_box.width, self.mapper.plot_box.height)
    }

    fn resolve_hatch(&self, series_hatch: HatchPattern, axes_hatch: HatchPattern) -> HatchPattern {
        effective_hatch(series_hatch, axes_hatch)
    }

    fn stroke_geo_polylines(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>) {
        let c = style
            .color
            .with_alpha((style.color.a * style.alpha).clamp(0.0, 1.0));
        let dash = style
            .dash_pattern
            .map(|d| d.to_vec())
            .unwrap_or_else(|| style.linestyle.dash_array(style.linewidth));
        for seg in segs {
            let mapped: Vec<[f64; 2]> = seg
                .iter()
                .filter_map(|p| self.mapper.map_point(p[0], p[1]))
                .collect();
            stroke_polyline(self.surface, &mapped, c, style.linewidth, &dash, false);
        }
    }

    fn emit_marker(
        &mut self,
        pos: [f64; 2],
        shape: MarkerShape,
        diam_pt: f64,
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        let mfc = fill.with_alpha(fill.a * alpha);
        let medge = edge
            .filter(|(ec, w)| ec.a > 0.0 && (*w > 0.0 || shape.is_stroke_only()))
            .map(|(ec, w)| (ec.with_alpha(ec.a * alpha), w));
        draw_marker(
            self.surface,
            pos[0],
            pos[1],
            0.5 * diam_pt,
            shape,
            mfc,
            medge,
        );
    }

    fn emit_scatter(
        &mut self,
        points: &[([f64; 2], f64, Color)],
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        has_c_values: bool,
    ) {
        let edge = edgecolor
            .filter(|ec| ec.a > 0.0 && (edgewidth > 0.0 || marker.is_stroke_only()))
            .map(|ec| (ec.with_alpha(ec.a * alpha), edgewidth.max(0.0)));
        if marker.is_stroke_only() {
            let is_hv_line = matches!(marker, MarkerShape::HLine | MarkerShape::VLine);
            let mut batcher = StrokePathBatcher::with_capacity(if has_c_values { 256 } else { 4 });
            let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
            for &(pos, diam, col) in points {
                let r = 0.5 * diam;
                let fill = col.with_alpha(col.a * alpha);
                let bucket_col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
                let sw = if is_hv_line {
                    (r * 0.45).max(edge_w).max(0.8)
                } else {
                    edge.filter(|(_, w)| *w > 0.0)
                        .map(|(_, w)| w)
                        .unwrap_or(1.1)
                        .max(0.8)
                };
                push_marker_to_builder(
                    batcher.bucket_mut(bucket_col, sw),
                    pos[0] as f32,
                    pos[1] as f32,
                    r as f32,
                    marker,
                );
            }
            let cap = if is_hv_line {
                LineCap::Butt
            } else {
                LineCap::Round
            };
            batcher.flush_stroke_cap(self.surface, cap);
        } else {
            let mut batcher = ColorPathBatcher::with_capacity(if has_c_values { 256 } else { 1 });
            for &(pos, diam, col) in points {
                let fill = col.with_alpha(col.a * alpha);
                push_marker_to_builder(
                    batcher.bucket_mut(fill),
                    pos[0] as f32,
                    pos[1] as f32,
                    (0.5 * diam) as f32,
                    marker,
                );
            }
            batcher.flush_fill_stroke(self.surface, edge, None);
        }
    }

    fn fill_between_run(
        &mut self,
        top: &[[f64; 2]],
        bot: &[[f64; 2]],
        style: &GeoFillStyle,
    ) -> Result<(), CoreError> {
        let a_mul = style.alpha.clamp(0.0, 1.0);
        let fill = style
            .color
            .with_alpha((style.color.a * a_mul).clamp(0.0, 1.0));
        let stroke = style
            .edgecolor
            .filter(|ec| (ec.a * a_mul) > 0.0 && style.edgewidth > 0.0)
            .map(|ec| {
                (
                    ec.with_alpha((ec.a * a_mul).clamp(0.0, 1.0)),
                    style.edgewidth,
                )
            });
        let hcol = hatch_stroke_color(style.edgecolor, a_mul, self.theme);
        let mut poly = Vec::with_capacity(top.len() + bot.len());
        poly.extend_from_slice(top);
        poly.extend(bot.iter().rev().copied());
        if fill.a > 0.0 {
            fill_stroke_polygon(self.surface, &poly, Some(fill), None);
        }
        if !style.hatch.is_none()
            && let Some(bounds) = polygon_bounds(&poly)
        {
            let poly_path = build_polygon_path(&poly);
            draw_hatch_in_path(
                self.surface,
                poly_path.as_ref(),
                bounds,
                self.mapper.plot_box,
                style.hatch,
                hcol,
            )
            .map_err(|e| CoreError::InvalidSpec(e.to_string()))?;
        }
        if stroke.is_some() {
            fill_stroke_polygon(self.surface, &poly, None, stroke);
        }
        Ok(())
    }

    fn hexbin_cell(&mut self, pts: &[[f64; 2]; 6], color: Color, alpha: f32) {
        let fill = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        if fill.a > 0.0 {
            fill_stroke_polygon(self.surface, pts, Some(fill), Some((fill, 0.35)));
        }
    }

    fn quadmesh_begin(
        &mut self,
        edgecolor: Option<Color>,
        linewidth: f64,
        alpha: f32,
        is_image: bool,
    ) {
        self.mesh_is_image = is_image;
        self.mesh_alpha = alpha;
        self.mesh_edge = edgecolor.map(|c| (c.with_alpha(c.a * alpha), linewidth));
        self.mesh_batcher = if is_image {
            None
        } else {
            Some(ColorPathBatcher::with_capacity(256))
        };
    }

    fn quadmesh_quad(&mut self, pts: &[[f64; 2]; 4], color: Color, alpha: f32) {
        let fill = color.with_alpha(color.a * alpha);
        if self.mesh_is_image {
            let seam_stroke = (alpha >= 0.99).then_some((fill, 0.2));
            fill_stroke_polygon(self.surface, pts, Some(fill), seam_stroke);
        } else if fill.a > 0.0
            && let Some(ref mut batcher) = self.mesh_batcher
        {
            push_polygon_to_builder(batcher.bucket_mut(fill), pts);
        }
    }

    fn quadmesh_end(&mut self) {
        if let Some(batcher) = self.mesh_batcher.take() {
            let seam_sw = (self.mesh_edge.is_none() && self.mesh_alpha >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(self.surface, self.mesh_edge, seam_sw);
        }
        self.mesh_edge = None;
        self.mesh_is_image = false;
    }

    fn geomesh_begin(&mut self, edgecolor: Option<Color>, linewidth: f64, alpha: f32) {
        self.quadmesh_begin(edgecolor, linewidth, alpha, false);
    }

    fn geomesh_ring(&mut self, pts: &[[f64; 2]], color: Color, alpha: f32) {
        let fill = color.with_alpha(color.a * alpha);
        if fill.a > 0.0
            && let Some(ref mut batcher) = self.mesh_batcher
        {
            push_polygon_to_builder(batcher.bucket_mut(fill), pts);
        }
    }

    fn geomesh_end(&mut self) {
        self.quadmesh_end();
    }

    fn try_fast_plate_carree_image(&mut self, series: &SeriesSpec) -> Result<bool, CoreError> {
        render_series_2d(
            self.surface,
            self.spec,
            series,
            self.mapper,
            &SeriesRenderCtx {
                color_norm: self.color_norm,
                axes_hatch: HatchPattern::None,
                theme: self.theme,
                fonts: self.fonts,
            },
        )
        .map_err(|e| CoreError::InvalidSpec(e.to_string()))?;
        Ok(true)
    }

    fn geo_raster(&mut self, r: GeoRasterRef<'_>) -> Result<(), CoreError> {
        render_geo_raster_pdf(
            self.surface,
            self.spec,
            &GeoRasterSpec {
                values: r.values,
                src_rgba: r.rgba,
                nrows: r.nrows,
                ncols: r.ncols,
                x_bounds: r.x_bounds,
                y_bounds: r.y_bounds,
                colormap: r.colormap,
                vmin: r.vmin,
                vmax: r.vmax,
                interpolation: r.interpolation,
                alpha: r.alpha,
            },
            self.mapper,
            self.color_norm,
            self.theme,
        )
        .map_err(|e| CoreError::InvalidSpec(e.to_string()))
    }

    fn filled_contour_begin(&mut self, n_bands: usize) {
        self.band_builders = (0..n_bands).map(|_| PathBuilder::new()).collect();
    }

    fn filled_contour_poly(
        &mut self,
        band_idx: usize,
        pts: &[[f64; 2]],
        _color: Color,
        _alpha: f32,
    ) {
        push_polygon_to_builder(&mut self.band_builders[band_idx], pts);
    }

    fn filled_contour_end(&mut self, band_colors: &[Color], alpha: f32) {
        for (&col, pb) in band_colors.iter().zip(self.band_builders.drain(..)) {
            let fill_col = col.with_alpha((col.a * alpha).clamp(0.0, 1.0));
            if fill_col.a <= 0.0 {
                continue;
            }
            if let Some(path) = pb.finish() {
                self.surface.set_fill(Some(make_fill(fill_col)));
                self.surface.set_stroke(None);
                self.surface.draw_path(&path);
            }
        }
    }

    fn line_contour_level(
        &mut self,
        _level_idx: usize,
        segs: &[Vec<[f64; 2]>],
        style: &GeoLineStyle<'_>,
    ) {
        let stroke_col = style
            .color
            .with_alpha((style.color.a * style.alpha).clamp(0.0, 1.0));
        if stroke_col.a <= 0.0 {
            return;
        }
        let dash = style
            .dash_pattern
            .map(|d| d.to_vec())
            .unwrap_or_else(|| style.linestyle.dash_array(style.linewidth));
        for seg in segs {
            let mapped: Vec<[f64; 2]> = seg
                .iter()
                .filter_map(|p| self.mapper.map_point(p[0], p[1]))
                .collect();
            stroke_polyline(
                self.surface,
                &mapped,
                stroke_col,
                style.linewidth,
                &dash,
                false,
            );
        }
    }

    fn tricolor_begin(&mut self, edgecolor: Option<Color>, edgewidth: f64, alpha: f32) {
        self.tricolor_alpha = alpha;
        self.tricolor_edge = edgecolor
            .filter(|ec| (ec.a * alpha) > 0.0 && edgewidth > 0.0)
            .map(|ec| (ec.with_alpha((ec.a * alpha).clamp(0.0, 1.0)), edgewidth));
        self.tricolor_batcher = if self.tricolor_edge.is_none() {
            Some(ColorPathBatcher::with_capacity(256))
        } else {
            None
        };
    }

    fn tricolor_tri(&mut self, _indices: [u32; 3], pts: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let fill = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        if self.tricolor_edge.is_some() {
            fill_stroke_polygon(self.surface, pts, Some(fill), self.tricolor_edge);
        } else if fill.a > 0.0
            && let Some(ref mut batcher) = self.tricolor_batcher
        {
            push_polygon_to_builder(batcher.bucket_mut(fill), pts);
        }
    }

    fn tricolor_end(&mut self) {
        if let Some(batcher) = self.tricolor_batcher.take() {
            let seam_sw = (self.tricolor_alpha >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(self.surface, None, seam_sw);
        }
        self.tricolor_edge = None;
    }

    fn quiver_arrow(&mut self, tail: [f64; 2], tip: [f64; 2], style: &GeoArrowStyle) {
        let c = style.color.with_alpha(style.color.a * style.alpha);
        let lw = style.linewidth.max(0.6);
        let hl = style.head_length.max(1.5);
        let hw = style.head_width.max(1.0);
        if let Some(base) = draw_arrowhead(self.surface, tail, tip, c, hl, hw, 0.65) {
            stroke_line(self.surface, tail, base, c, lw, &[], LineCap::Round);
        }
    }

    fn barb_calm(
        &mut self,
        center: [f64; 2],
        radius: f64,
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let c = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        fill_stroke_ellipse(
            self.surface,
            center[0],
            center[1],
            radius,
            radius,
            None,
            Some((c, linewidth)),
        );
    }

    fn barb_segment(&mut self, a: [f64; 2], b: [f64; 2], color: Color, linewidth: f64, alpha: f32) {
        let c = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        stroke_line(self.surface, a, b, c, linewidth, &[], LineCap::Round);
    }

    fn barb_flag(&mut self, tri: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let c = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        fill_stroke_polygon(self.surface, tri, Some(c), None);
    }

    fn stream_segment(
        &mut self,
        a: [f64; 2],
        b: [f64; 2],
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let sc = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        stroke_line(self.surface, a, b, sc, linewidth, &[], LineCap::Round);
    }

    fn stream_polyline(&mut self, pts: &[[f64; 2]], color: Color, linewidth: f64, alpha: f32) {
        let line_c = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        stroke_polyline(self.surface, pts, line_c, linewidth, &[], false);
    }

    fn stream_arrow(&mut self, tri: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let fa = (color.a * alpha).clamp(0.0, 1.0);
        if fa > 0.0 {
            fill_stroke_polygon(self.surface, tri, Some(color.with_alpha(fa)), None);
        }
    }

    fn patch_polygon(
        &mut self,
        rings: &[Vec<[f64; 2]>],
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        _hatch: HatchPattern,
    ) {
        let fill_col = facecolor.with_alpha(facecolor.a * alpha);
        let fill = (fill_col.a > 0.0).then_some(fill_col);
        let stroke = edgecolor
            .filter(|c| c.a > 0.0 && edgewidth > 0.0)
            .map(|c| (c.with_alpha(c.a * alpha), edgewidth));
        for ring in rings {
            let mapped: Vec<[f64; 2]> = ring
                .iter()
                .filter_map(|p| self.mapper.map_point(p[0], p[1]))
                .collect();
            if mapped.len() >= 3 {
                fill_stroke_polygon(self.surface, &mapped, fill, stroke);
            }
        }
    }

    fn patch_arrow(&mut self, tail: [f64; 2], tip: [f64; 2], style: &GeoPatchArrowStyle<'_>) {
        if style.linewidth > 0.0 {
            if let Some(base) = draw_arrowhead(
                self.surface,
                tail,
                tip,
                style.color,
                style.head_length.max(1.5),
                style.head_width.max(1.5),
                0.65,
            ) {
                stroke_line(
                    self.surface,
                    tail,
                    base,
                    style.color,
                    style.linewidth.max(0.5),
                    &[],
                    LineCap::Butt,
                );
            }
        } else {
            draw_arrowhead(
                self.surface,
                tail,
                tip,
                style.color,
                style.head_length.max(1.5),
                style.head_width.max(1.5),
                f64::INFINITY,
            );
        }
        if let Some(txt) = style.text.filter(|s| !s.is_empty()) {
            draw_text_anchored(
                self.surface,
                self.fonts,
                txt,
                tail,
                AnchoredTextStyle {
                    font_size: style.font_size,
                    weight: FontWeight::Normal,
                    color: style.color,
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                },
            );
        }
    }
}

pub(super) fn render_geo_series(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
    style: (&ColorNorm, HatchPattern, &Theme, &FontPack),
) -> Result<(), PdfError> {
    let (color_norm, axes_hatch, theme, fonts) = style;
    let mut sink = PdfGeoSink::new(surface, spec, mapper, color_norm, theme, fonts);
    try_lower_geo_series(spec, series, geo, color_norm, axes_hatch, theme, &mut sink)
        .map_err(|e| PdfError::Generation(e.to_string()))?;
    Ok(())
}

pub(super) struct GeoRasterSpec<'a> {
    pub(super) values: &'a [f64],
    pub(super) src_rgba: Option<&'a [u8]>,
    pub(super) nrows: usize,
    pub(super) ncols: usize,
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
    pub(super) colormap: &'a str,
    pub(super) vmin: Option<f64>,
    pub(super) vmax: Option<f64>,
    pub(super) interpolation: Interpolation,
    pub(super) alpha: f32,
}

pub(super) fn render_geo_raster_pdf(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    raster: &GeoRasterSpec<'_>,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    theme: &Theme,
) -> Result<(), PdfError> {
    let nrows = raster.nrows;
    let ncols = raster.ncols;
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
        mapper.map_x(raster.x_bounds.0),
        mapper.map_x(raster.x_bounds.1),
        mapper.map_y(raster.y_bounds.0),
        mapper.map_y(raster.y_bounds.1),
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
    let a_mul = raster.alpha.clamp(0.0, 1.0);
    if a_mul <= 0.0 {
        return Ok(());
    }

    let mut rgba = vec![0_u8; nrows * ncols * 4];
    if let Some(buf) = raster.src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        for py in 0..nrows {
            let src_r = if y_flipped { nrows - 1 - py } else { py };
            for px in 0..ncols {
                let src_c = if x_flipped { ncols - 1 - px } else { px };
                let in_idx = (src_r * ncols + src_c) * 4;
                let out_idx = (py * ncols + px) * 4;
                rgba[out_idx] = buf[in_idx];
                rgba[out_idx + 1] = buf[in_idx + 1];
                rgba[out_idx + 2] = buf[in_idx + 2];
                rgba[out_idx + 3] = ((buf[in_idx + 3] as f32) * a_mul).round() as u8;
            }
        }
    } else {
        if raster.values.len() != nrows * ncols {
            return Ok(());
        }
        let cmap = resolve_colormap(spec, raster.colormap, &theme.cmap_sequential);
        let (dmin, dmax) = finite_minmax(raster.values);
        let lo = raster.vmin.unwrap_or(dmin);
        let hi = raster.vmax.unwrap_or(dmax);
        for py in 0..nrows {
            let src_r = if y_flipped { nrows - 1 - py } else { py };
            for px in 0..ncols {
                let src_c = if x_flipped { ncols - 1 - px } else { px };
                let val = raster.values[src_r * ncols + src_c];
                let out_idx = (py * ncols + px) * 4;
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
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, ncols as u32, nrows as u32);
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
        matches!(raster.interpolation, Interpolation::Bilinear),
    )
    .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;

    surface.push_transform(&Transform::from_translate(dest_x as f32, dest_y as f32));
    surface.draw_image(krilla_img, dest_size);
    surface.pop();
    Ok(())
}

pub(super) fn render_geo_patch(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    patch: &PatchSpec,
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
    style: (&ColorNorm, &Theme, &FontPack),
) {
    let (color_norm, theme, fonts) = style;
    let mut sink = PdfGeoSink::new(surface, spec, mapper, color_norm, theme, fonts);
    let _ = try_lower_geo_patch(patch, geo, theme, &mut sink);
}
