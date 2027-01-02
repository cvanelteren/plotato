//! Thin PDF (`krilla`) painter for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Callable from both 2D Cartesian axes (via [`paint_display_list`]) and 3D / plot-rect-only
//! axes (via [`paint_display_list_in_rect`]).

use super::axes_2d::DataMapper2D;
use super::display_list_raster::{has_varying_alpha, premul_bilinear_resample_for_pdf};
use super::prelude::*;
use super::primitives::{
    draw_hatch_in_path, draw_hatch_in_rect, effective_hatch, hatch_stroke_color, krect, make_fill,
    make_stroke, polygon_bounds, push_ellipse_path, to_krilla_cap,
};
use plotato_core::display_list::{
    AxisScaleTransform, DisplayList, DisplayListViewport, DisplayListVisitor, FillStyle,
    LineJoin as DlLineJoin, MappedRect, PathFillRule, PathSeg, PolygonRings, ResolvedRaster,
    ResolvedText, StrokeStyle, rotate_screen_pt, walk_display_list,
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
    let (fw, fh) = mapper.figure_size_pt;
    let vp = DisplayListViewport::new(pb.x, pb.y, pb.width, pb.height, |x, y| {
        mapper.map_point(x, y)
    })
    .with_scales(AxisScaleTransform {
        xscale: mapper.xscale,
        yscale: mapper.yscale,
        x_bounds: mapper.x_bounds,
        y_bounds: mapper.y_bounds,
        invert_x: mapper.invert_x,
        invert_y: mapper.invert_y,
    })
    .with_canvas_bounds(0.0, 0.0, fw, fh);
    let mut painter = PdfPainter {
        surface,
        plot_box: pb,
        page_rect: Rect::new(0.0, 0.0, fw, fh),
        base_clip: dl.clip_on.then_some(pb),
        clip_stack: Vec::new(),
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
        page_rect: Rect::new(0.0, 0.0, 0.0, 0.0),
        base_clip: dl.clip_on.then_some(plot_box),
        clip_stack: Vec::new(),
        axes_hatch,
        theme,
        fonts,
    };
    walk_display_list(dl, &vp, &mut painter)
}

struct PdfPainter<'a, 's> {
    surface: &'a mut Surface<'s>,
    plot_box: Rect,
    page_rect: Rect,
    base_clip: Option<Rect>,
    clip_stack: Vec<Rect>,
    axes_hatch: HatchPattern,
    theme: &'a Theme,
    fonts: &'a FontPack,
}

impl PdfPainter<'_, '_> {
    #[inline]
    fn active_clip(&self) -> Option<Rect> {
        self.clip_stack.last().copied().or(self.base_clip)
    }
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

    fn path(
        &mut self,
        segments: &[PathSeg],
        fill: Option<&'a FillStyle>,
        fill_rule: PathFillRule,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let mut pb = PathBuilder::new();
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut track = |x: f64, y: f64| {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        };
        for &seg in segments {
            match seg {
                PathSeg::MoveTo([x, y]) => {
                    track(x, y);
                    pb.move_to(x as f32, y as f32);
                }
                PathSeg::LineTo([x, y]) => {
                    track(x, y);
                    pb.line_to(x as f32, y as f32);
                }
                PathSeg::QuadTo([cx, cy], [x, y]) => {
                    track(cx, cy);
                    track(x, y);
                    pb.quad_to(cx as f32, cy as f32, x as f32, y as f32);
                }
                PathSeg::CubicTo([c1x, c1y], [c2x, c2y], [x, y]) => {
                    track(c1x, c1y);
                    track(c2x, c2y);
                    track(x, y);
                    pb.cubic_to(
                        c1x as f32, c1y as f32, c2x as f32, c2y as f32, x as f32, y as f32,
                    );
                }
                PathSeg::Close => pb.close(),
            }
        }
        let Some(path) = pb.finish() else {
            return Ok(());
        };
        let rule = match fill_rule {
            PathFillRule::NonZero => FillRule::NonZero,
            PathFillRule::EvenOdd => FillRule::EvenOdd,
        };
        let bounds = (min_x.is_finite() && max_x > min_x && max_y > min_y).then_some(Rect {
            x: min_x,
            y: min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        });
        self.draw_filled_hatched_stroked(&path, rule, fill, stroke, bounds, false)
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

    fn raster(&mut self, raster: ResolvedRaster<'_>) -> Result<(), Self::Error> {
        let r = raster.rect;
        if r.width <= 0.0 || r.height <= 0.0 || !r.width.is_finite() || !r.height.is_finite() {
            return Ok(());
        }
        let oriented = raster.to_oriented_rgba();
        let want_bilinear = matches!(raster.interpolation, Interpolation::Bilinear);
        let rotated = raster.rotation_deg.abs() > 1e-6;
        let cx = r.x + 0.5 * r.width;
        let cy = r.y + 0.5 * r.height;

        let (emit_x, emit_y, emit_w_pt, emit_h_pt, emit_w, emit_h, emit_rgba, emit_interpolate) =
            if want_bilinear && has_varying_alpha(&oriented) {
                let page_opt = (self.page_rect.width > 0.0 && self.page_rect.height > 0.0)
                    .then_some(self.page_rect);
                let clip_opt = match (self.active_clip(), page_opt) {
                    (Some(c), Some(p)) => Some(c.intersect(p)),
                    (Some(c), None) => Some(c),
                    (None, Some(p)) => Some(p),
                    (None, None) => None,
                };
                let (sx0, sy0, sx1, sy1) = if let Some(c) = clip_opt {
                    let (bx0, by0, bx1, by1) = if rotated {
                        let pivot = [cx, cy];
                        let corners = [
                            rotate_screen_pt([c.x, c.y], pivot, -raster.rotation_deg),
                            rotate_screen_pt([c.right(), c.y], pivot, -raster.rotation_deg),
                            rotate_screen_pt([c.right(), c.bottom()], pivot, -raster.rotation_deg),
                            rotate_screen_pt([c.x, c.bottom()], pivot, -raster.rotation_deg),
                        ];
                        let mut min_x = f64::INFINITY;
                        let mut min_y = f64::INFINITY;
                        let mut max_x = f64::NEG_INFINITY;
                        let mut max_y = f64::NEG_INFINITY;
                        for [px, py] in corners {
                            min_x = min_x.min(px);
                            min_y = min_y.min(py);
                            max_x = max_x.max(px);
                            max_y = max_y.max(py);
                        }
                        (min_x - 0.5, min_y - 0.5, max_x + 0.5, max_y + 0.5)
                    } else {
                        (c.x - 0.5, c.y - 0.5, c.right() + 0.5, c.bottom() + 0.5)
                    };
                    let ix0 = r.x.max(bx0).min(r.x + r.width);
                    let iy0 = r.y.max(by0).min(r.y + r.height);
                    let ix1 = (r.x + r.width).min(bx1).max(ix0);
                    let iy1 = (r.y + r.height).min(by1).max(iy0);
                    if ix1 - ix0 <= 1e-6 || iy1 - iy0 <= 1e-6 {
                        return Ok(());
                    }
                    (ix0, iy0, ix1, iy1)
                } else {
                    (r.x, r.y, r.x + r.width, r.y + r.height)
                };
                let u0 = ((sx0 - r.x) / r.width).clamp(0.0, 1.0);
                let u1 = ((sx1 - r.x) / r.width).clamp(u0, 1.0);
                let v0 = ((sy0 - r.y) / r.height).clamp(0.0, 1.0);
                let v1 = ((sy1 - r.y) / r.height).clamp(v0, 1.0);
                let sub_w = sx1 - sx0;
                let sub_h = sy1 - sy0;
                let (rw, rh, resampled) = premul_bilinear_resample_for_pdf(
                    &oriented,
                    raster.width,
                    raster.height,
                    (u0, u1, v0, v1),
                    sub_w,
                    sub_h,
                );
                (sx0, sy0, sub_w, sub_h, rw, rh, resampled, false)
            } else {
                (
                    r.x,
                    r.y,
                    r.width,
                    r.height,
                    raster.width,
                    raster.height,
                    oriented,
                    want_bilinear,
                )
            };

        let Some(dest_size) = Size::from_wh(emit_w_pt as f32, emit_h_pt as f32) else {
            return Ok(());
        };
        if rotated {
            self.surface
                .push_transform(&krilla::geom::Transform::from_rotate_at(
                    (-raster.rotation_deg) as f32,
                    cx as f32,
                    cy as f32,
                ));
        }
        let res = crate::fast_pack::draw_rgba_image_fast(
            self.surface,
            &emit_rgba,
            crate::fast_pack::PdfImagePlacement {
                width: emit_w,
                height: emit_h,
                interpolate: emit_interpolate,
                dest_xy: [emit_x as f32, emit_y as f32],
                dest_size,
            },
        );
        if rotated {
            self.surface.pop();
        }
        res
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
                let next_clip = match self.active_clip() {
                    Some(prev) => prev.intersect(r),
                    None => r,
                };
                self.clip_stack.push(next_clip);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn pop_clip(&mut self) {
        self.clip_stack.pop();
        self.surface.pop();
    }

    fn enter_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        opacity: f32,
    ) -> Result<(), Self::Error> {
        if opacity < 0.9999 {
            let norm = krilla::num::NormalizedF32::new(opacity.clamp(0.0, 1.0))
                .unwrap_or(krilla::num::NormalizedF32::ONE);
            self.surface.push_opacity(norm);
        }
        Ok(())
    }

    fn leave_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        opacity: f32,
    ) -> Result<(), Self::Error> {
        if opacity < 0.9999 {
            self.surface.pop();
        }
        Ok(())
    }
}
