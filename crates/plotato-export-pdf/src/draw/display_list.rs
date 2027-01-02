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
    AxisScaleTransform, DisplayList, DisplayListViewport, DisplayListVisitor, FillStyle,
    LineJoin as DlLineJoin, MappedRect, PathFillRule, PathSeg, PolygonRings, ResolvedRaster,
    ResolvedText, StrokeStyle, walk_display_list,
};

/// Inpaint RGB channels of fully-transparent (`alpha == 0`) pixels from their nearest
/// visible (`alpha > 0`) 8-connected neighbors without altering alpha or any visible pixel.
///
/// PDF viewers interpolate image RGB and soft-mask (`/SMask`) streams independently when
/// `/Interpolate true` is set; bleeding visible edge colors into adjacent zero-alpha texels
/// eliminates dark/colored fringes along transparent edges while keeping alpha values exact.
fn bleed_transparent_rgb(rgba: &mut [u8], width: u32, height: u32) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return;
    }
    let n = w * h;
    let mut known = vec![false; n];
    let mut has_transparent = false;
    let mut has_visible = false;
    for i in 0..n {
        if rgba[i * 4 + 3] > 0 {
            known[i] = true;
            has_visible = true;
        } else {
            has_transparent = true;
        }
    }
    if !has_transparent || !has_visible {
        return;
    }
    let max_passes = w.max(h).min(16);
    let mut next_known = known.clone();
    let mut updates: Vec<(usize, u8, u8, u8)> = Vec::new();
    for _ in 0..max_passes {
        updates.clear();
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if known[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                let mut sw = 0u32;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nidx = ny * w + nx;
                        if nidx != idx && known[nidx] {
                            let base = nidx * 4;
                            let weight = (rgba[base + 3] as u32).max(1);
                            sr += (rgba[base] as u32) * weight;
                            sg += (rgba[base + 1] as u32) * weight;
                            sb += (rgba[base + 2] as u32) * weight;
                            sw += weight;
                        }
                    }
                }
                if sw > 0 {
                    let half = sw / 2;
                    updates.push((
                        idx,
                        ((sr + half) / sw).min(255) as u8,
                        ((sg + half) / sw).min(255) as u8,
                        ((sb + half) / sw).min(255) as u8,
                    ));
                    next_known[idx] = true;
                }
            }
        }
        if updates.is_empty() {
            break;
        }
        for &(idx, r, g, b) in &updates {
            let base = idx * 4;
            rgba[base] = r;
            rgba[base + 1] = g;
            rgba[base + 2] = b;
        }
        known.copy_from_slice(&next_known);
    }
}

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
    })
    .with_scales(AxisScaleTransform {
        xscale: mapper.xscale,
        yscale: mapper.yscale,
        x_bounds: mapper.x_bounds,
        y_bounds: mapper.y_bounds,
        invert_x: mapper.invert_x,
        invert_y: mapper.invert_y,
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
        let Some(dest_size) = Size::from_wh(r.width as f32, r.height as f32) else {
            return Ok(());
        };
        let mut oriented = raster.to_oriented_rgba();
        let interpolate = matches!(raster.interpolation, Interpolation::Bilinear);
        if interpolate {
            bleed_transparent_rgb(&mut oriented, raster.width, raster.height);
        }
        let rotated = raster.rotation_deg.abs() > 1e-6;
        if rotated {
            let cx = (r.x + 0.5 * r.width) as f32;
            let cy = (r.y + 0.5 * r.height) as f32;
            self.surface
                .push_transform(&krilla::geom::Transform::from_rotate_at(
                    (-raster.rotation_deg) as f32,
                    cx,
                    cy,
                ));
        }
        let res = crate::fast_pack::draw_rgba_image_fast(
            self.surface,
            &oriented,
            crate::fast_pack::PdfImagePlacement {
                width: raster.width,
                height: raster.height,
                interpolate,
                dest_xy: [r.x as f32, r.y as f32],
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
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn pop_clip(&mut self) {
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
