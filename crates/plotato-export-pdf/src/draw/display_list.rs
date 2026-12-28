//! Thin PDF (`krilla`) painter for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Callable from both 2D Cartesian axes (via [`paint_display_list`]) and 3D / plot-rect-only
//! axes (via [`paint_display_list_in_rect`]).

use super::axes_2d::DataMapper2D;
use super::prelude::*;
use super::primitives::{
    draw_hatch_in_path, draw_hatch_in_rect, effective_hatch, hatch_stroke_color, krect, make_fill,
    make_stroke, polygon_bounds, push_ellipse_path, to_krilla_cap,
};
use plotato_core::display_list::{
    DisplayList, DisplayListViewport, DisplayListVisitor, FillStyle, LineJoin as DlLineJoin,
    MappedRect, PolygonRings, ResolvedRaster, ResolvedText, StrokeStyle, walk_display_list,
};

#[inline]
fn to_krilla_join(join: DlLineJoin) -> LineJoin {
    match join {
        DlLineJoin::Miter => LineJoin::Miter,
        DlLineJoin::Round => LineJoin::Round,
        DlLineJoin::Bevel => LineJoin::Bevel,
    }
}

fn build_stroke(stroke: &StrokeStyle) -> Option<Stroke> {
    if !stroke.is_visible() {
        return None;
    }
    let dashes = stroke.normalized_dashes();
    make_stroke(
        stroke.effective_color(),
        stroke.width_pt,
        &dashes,
        to_krilla_cap(stroke.cap),
        to_krilla_join(stroke.join),
    )
}

fn build_fill(fill: &FillStyle, rule: FillRule) -> Option<Fill> {
    let eff = fill.effective_color();
    if eff.a <= 0.0 {
        return None;
    }
    let mut f = make_fill(eff);
    f.rule = rule;
    Some(f)
}

fn push_ring_path(pb: &mut PathBuilder, ring: &[[f64; 2]]) {
    pb.move_to(ring[0][0] as f32, ring[0][1] as f32);
    for p in &ring[1..] {
        pb.line_to(p[0] as f32, p[1] as f32);
    }
    pb.close();
}

/// Paint a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(crate) fn paint_display_list(
    surface: &mut Surface<'_>,
    dl: &DisplayList,
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = mapper.plot_box;
    let vp = DisplayListViewport::new(pb.x, pb.y, pb.width, pb.height, |x, y| {
        mapper.map_point(x, y)
    });
    let mut painter = PdfPainter {
        surface,
        plot_box: pb,
        axes_hatch,
        theme,
        fonts,
    };
    walk_display_list(dl, &vp, &mut painter)
}

/// Paint a [`DisplayList`] using only a plot rect (for 3D axes or `AxesFraction` overlays).
pub(crate) fn paint_display_list_in_rect(
    surface: &mut Surface<'_>,
    dl: &DisplayList,
    plot_box: Rect,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let vp = DisplayListViewport::plot_rect_only(
        plot_box.x,
        plot_box.y,
        plot_box.width,
        plot_box.height,
    );
    let mut painter = PdfPainter {
        surface,
        plot_box,
        axes_hatch,
        theme,
        fonts,
    };
    walk_display_list(dl, &vp, &mut painter)
}

struct PdfPainter<'a, 's> {
    surface: &'a mut Surface<'s>,
    plot_box: Rect,
    axes_hatch: HatchPattern,
    theme: &'a Theme,
    fonts: &'a FontPack,
}

impl PdfPainter<'_, '_> {
    fn draw_filled_hatched_stroked(
        &mut self,
        path: &Path,
        rule: FillRule,
        fill: Option<&FillStyle>,
        stroke: Option<&StrokeStyle>,
        hatch_bounds: Option<Rect>,
        hatch_as_rect: bool,
    ) -> Result<(), PdfError> {
        let kfill = fill.and_then(|f| build_fill(f, rule));
        let kstroke = stroke.and_then(build_stroke);
        if kfill.is_some() {
            self.surface.set_fill(kfill);
            self.surface.set_stroke(None);
            self.surface.draw_path(path);
        }
        if let Some(f) = fill {
            let eff_h = effective_hatch(f.effective_hatch(), self.axes_hatch);
            if !eff_h.is_none()
                && let Some(bounds) = hatch_bounds
            {
                let hcol = hatch_stroke_color(stroke.map(|s| s.color), f.alpha, self.theme);
                if hatch_as_rect {
                    draw_hatch_in_rect(self.surface, bounds, self.plot_box, eff_h, hcol)?;
                } else {
                    draw_hatch_in_path(
                        self.surface,
                        Some(path),
                        bounds,
                        self.plot_box,
                        eff_h,
                        hcol,
                    )?;
                }
            }
        }
        if let Some(st) = kstroke {
            self.surface.set_fill(None);
            self.surface.set_stroke(Some(st));
            self.surface.draw_path(path);
        }
        Ok(())
    }
}

impl<'a> DisplayListVisitor<'a> for PdfPainter<'_, '_> {
    type Error = PdfError;

    fn polyline(
        &mut self,
        points: &[[f64; 2]],
        stroke: &'a StrokeStyle,
        closed: bool,
    ) -> Result<(), Self::Error> {
        let Some(kstroke) = build_stroke(stroke) else {
            return Ok(());
        };
        let mut pb = PathBuilder::new();
        pb.move_to(points[0][0] as f32, points[0][1] as f32);
        for p in &points[1..] {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        if closed {
            pb.close();
        }
        if let Some(path) = pb.finish() {
            self.surface.set_fill(None);
            self.surface.set_stroke(Some(kstroke));
            self.surface.draw_path(&path);
        }
        Ok(())
    }

    fn polygon(
        &mut self,
        rings: PolygonRings<'_>,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let mut pb = PathBuilder::new();
        push_ring_path(&mut pb, rings.exterior);
        for hole in rings.holes() {
            push_ring_path(&mut pb, hole);
        }
        let Some(path) = pb.finish() else {
            return Ok(());
        };
        let rule = if rings.has_holes() {
            FillRule::EvenOdd
        } else {
            FillRule::NonZero
        };
        self.draw_filled_hatched_stroked(
            &path,
            rule,
            fill,
            stroke,
            polygon_bounds(rings.exterior),
            false,
        )
    }

    fn circle(
        &mut self,
        [pcx, pcy]: [f64; 2],
        [rx, ry]: [f64; 2],
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let mut pb = PathBuilder::new();
        push_ellipse_path(&mut pb, pcx as f32, pcy as f32, rx as f32, ry as f32);
        let Some(path) = pb.finish() else {
            return Ok(());
        };
        let bounds = Rect {
            x: pcx - rx,
            y: pcy - ry,
            width: 2.0 * rx,
            height: 2.0 * ry,
        };
        self.draw_filled_hatched_stroked(
            &path,
            FillRule::NonZero,
            fill,
            stroke,
            Some(bounds),
            false,
        )
    }

    fn rect(
        &mut self,
        mapped: MappedRect,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let r = Rect {
            x: mapped.x,
            y: mapped.y,
            width: mapped.width,
            height: mapped.height,
        };
        let Some(kr) = krect(r) else {
            return Ok(());
        };
        let mut pb = PathBuilder::new();
        pb.push_rect(kr);
        let Some(path) = pb.finish() else {
            return Ok(());
        };
        self.draw_filled_hatched_stroked(&path, FillRule::NonZero, fill, stroke, Some(r), true)
    }

    fn text(&mut self, t: ResolvedText<'a>) -> Result<(), Self::Error> {
        draw_annotation_styled(
            self.surface,
            self.fonts,
            &StyledAnnotation {
                text: t.text,
                pos: [t.x, t.y],
                font_size: t.style.font_size_pt,
                weight: t.style.font_weight(),
                italic: t.style.italic,
                color: t.style.effective_color(),
                align: t.style.ha,
                valign: t.style.va,
                linespacing: None,
                rotation_deg: t.rotation_deg,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                axes_linewidth: self.theme.axes_linewidth,
            },
        );
        Ok(())
    }

    fn raster(&mut self, raster: ResolvedRaster<'a>) -> Result<(), Self::Error> {
        let r = raster.rect;
        let Some(dest_size) = Size::from_wh(r.width as f32, r.height as f32) else {
            return Ok(());
        };
        let oriented = raster.to_oriented_rgba();
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, raster.width, raster.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
            writer
                .write_image_data(&oriented)
                .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
        }
        let krilla_img = Image::from_png(
            png_bytes.into(),
            matches!(raster.interpolation, Interpolation::Bilinear),
        )
        .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;
        self.surface
            .push_transform(&Transform::from_translate(r.x as f32, r.y as f32));
        self.surface.draw_image(krilla_img, dest_size);
        self.surface.pop();
        Ok(())
    }

    fn push_clip(&mut self, rect: Option<MappedRect>) -> Result<bool, Self::Error> {
        let Some(m) = rect else {
            return Ok(false);
        };
        let r = Rect {
            x: m.x,
            y: m.y,
            width: m.width,
            height: m.height,
        };
        if let Some(kr) = krect(r) {
            let mut pb = PathBuilder::new();
            pb.push_rect(kr);
            if let Some(path) = pb.finish() {
                self.surface.push_clip_path(&path, &FillRule::NonZero);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn pop_clip(&mut self) {
        self.surface.pop();
    }
}
