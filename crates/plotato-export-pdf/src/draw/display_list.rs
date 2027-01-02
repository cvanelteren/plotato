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

/// Returns `true` when the RGBA8 buffer contains at least two distinct alpha values.
fn has_varying_alpha(rgba: &[u8]) -> bool {
    let mut iter = rgba.as_chunks::<4>().0.iter();
    let Some(first) = iter.next() else {
        return false;
    };
    let a0 = first[3];
    iter.any(|px| px[3] != a0)
}

/// Premultiplied-alpha bilinear resample for PDF images with spatially varying alpha.
///
/// PDF viewers interpolate image RGB and `/SMask` streams independently when `/Interpolate true`
/// is enabled, producing dark or colored fringes across alpha transitions (including non-zero
/// low-alpha neighbors and transparent pixels between differently colored neighbors).
/// Pre-filtering in premultiplied RGBA space onto a display-resolution grid and emitting with
/// `/Interpolate false` matches CPU, WGPU, and `resvg` compositing exactly.
fn premul_bilinear_resample_for_pdf(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dest_w_pt: f64,
    dest_h_pt: f64,
) -> (u32, u32, Vec<u8>) {
    const SCALE_PER_PT: f64 = 3.0;
    const MAX_DIM: u32 = 1024;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let out_w = if src_w <= 1 {
        1
    } else {
        ((dest_w_pt * SCALE_PER_PT).ceil().clamp(2.0, MAX_DIM as f64) as u32)
            .max(src_w.min(MAX_DIM))
            .clamp(2, MAX_DIM)
    };
    let out_h = if src_h <= 1 {
        1
    } else {
        ((dest_h_pt * SCALE_PER_PT).ceil().clamp(2.0, MAX_DIM as f64) as u32)
            .max(src_h.min(MAX_DIM))
            .clamp(2, MAX_DIM)
    };

    // Precompute premultiplied f32 source buffer once.
    let mut src_pm = Vec::with_capacity(sw * sh * 4);
    for px in src_rgba.as_chunks::<4>().0 {
        let a = f32::from(px[3]) / 255.0;
        src_pm.push((f32::from(px[0]) / 255.0) * a);
        src_pm.push((f32::from(px[1]) / 255.0) * a);
        src_pm.push((f32::from(px[2]) / 255.0) * a);
        src_pm.push(a);
    }

    // Precompute horizontal interpolation taps.
    let mut x_taps = Vec::with_capacity(out_w as usize);
    for ox in 0..(out_w as usize) {
        let u = (ox as f64 + 0.5) / (out_w as f64);
        let fx = (u * (sw as f64) - 0.5).clamp(0.0, (sw - 1) as f64);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let tx = (fx - x0 as f64) as f32;
        x_taps.push((x0, x1, tx));
    }

    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    for oy in 0..(out_h as usize) {
        let v = (oy as f64 + 0.5) / (out_h as f64);
        let fy = (v * (sh as f64) - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = (fy - y0 as f64) as f32;
        let wy0 = 1.0 - ty;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let dst_row = oy * (out_w as usize);

        for (ox, &(x0, x1, tx)) in x_taps.iter().enumerate() {
            let wx0 = 1.0 - tx;
            let w00 = wx0 * wy0;
            let w10 = tx * wy0;
            let w01 = wx0 * ty;
            let w11 = tx * ty;
            let i00 = (row0 + x0) * 4;
            let i10 = (row0 + x1) * 4;
            let i01 = (row1 + x0) * 4;
            let i11 = (row1 + x1) * 4;

            let pr = src_pm[i00] * w00 + src_pm[i10] * w10 + src_pm[i01] * w01 + src_pm[i11] * w11;
            let pg = src_pm[i00 + 1] * w00
                + src_pm[i10 + 1] * w10
                + src_pm[i01 + 1] * w01
                + src_pm[i11 + 1] * w11;
            let pb = src_pm[i00 + 2] * w00
                + src_pm[i10 + 2] * w10
                + src_pm[i01 + 2] * w01
                + src_pm[i11 + 2] * w11;
            let pa = src_pm[i00 + 3] * w00
                + src_pm[i10 + 3] * w10
                + src_pm[i01 + 3] * w01
                + src_pm[i11 + 3] * w11;

            let dst_idx = (dst_row + ox) * 4;
            if pa > 1e-6 {
                let inv_a = 255.0 / pa;
                out[dst_idx] = (pr * inv_a).round().clamp(0.0, 255.0) as u8;
                out[dst_idx + 1] = (pg * inv_a).round().clamp(0.0, 255.0) as u8;
                out[dst_idx + 2] = (pb * inv_a).round().clamp(0.0, 255.0) as u8;
                out[dst_idx + 3] = (pa * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (out_w, out_h, out)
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
        let oriented = raster.to_oriented_rgba();
        let want_bilinear = matches!(raster.interpolation, Interpolation::Bilinear);
        let (emit_w, emit_h, emit_rgba, emit_interpolate) =
            if want_bilinear && has_varying_alpha(&oriented) {
                let (rw, rh, resampled) = premul_bilinear_resample_for_pdf(
                    &oriented,
                    raster.width,
                    raster.height,
                    r.width,
                    r.height,
                );
                (rw, rh, resampled, false)
            } else {
                (raster.width, raster.height, oriented, want_bilinear)
            };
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
            &emit_rgba,
            crate::fast_pack::PdfImagePlacement {
                width: emit_w,
                height: emit_h,
                interpolate: emit_interpolate,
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
