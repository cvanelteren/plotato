//! Direct `tiny-skia` + `fontdue` CPU painter for backend-agnostic
//! [`plotato_core::DisplayList`] commands within a 2D Cartesian axes viewport.

use plotato_core::Interpolation;
use plotato_core::display_list::{
    AxisScaleTransform, DisplayList, DisplayListViewport, DisplayListVisitor, FillStyle,
    LineJoin as DlLineJoin, MappedRect, PathFillRule, PathSeg, PolygonRings, ResolvedRaster,
    ResolvedText, StrokeStyle, walk_display_list,
};
use plotato_style::{HatchPattern, LineCap as StyleLineCap, Theme};
use resvg::tiny_skia::{
    BlendMode, ColorU8, FillRule, FilterQuality, LineCap, LineJoin, Mask, PathBuilder, Pixmap,
    PixmapPaint, Rect as SkiaRect, Stroke, StrokeDash, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::hatch::{fill_path_with_hatch, resolve_hatch, resolve_hatch_color};
use super::primitives::{DirectMapper, build_ellipse_path, solid_paint};
use super::{ClipCtx, RenderCtx};

#[inline]
fn to_skia_cap(cap: StyleLineCap) -> LineCap {
    match cap {
        StyleLineCap::Butt => LineCap::Butt,
        StyleLineCap::Round => LineCap::Round,
        StyleLineCap::Square => LineCap::Square,
    }
}

#[inline]
fn to_skia_join(join: DlLineJoin) -> LineJoin {
    match join {
        DlLineJoin::Miter => LineJoin::Miter,
        DlLineJoin::Round => LineJoin::Round,
        DlLineJoin::Bevel => LineJoin::Bevel,
    }
}

fn build_stroke(stroke: &StrokeStyle, scale: f32) -> Option<Stroke> {
    if !stroke.is_visible() {
        return None;
    }
    let dashes: Vec<f32> = stroke
        .normalized_dashes()
        .into_iter()
        .map(|d| (d as f32) * scale)
        .filter(|d| d.is_finite() && *d > 0.0)
        .collect();
    let dash = if dashes.len() >= 2 {
        StrokeDash::new(dashes, 0.0)
    } else {
        None
    };
    Some(Stroke {
        width: ((stroke.width_pt as f32) * scale).max(0.25),
        line_cap: to_skia_cap(stroke.cap),
        line_join: to_skia_join(stroke.join),
        miter_limit: 10.0,
        dash,
    })
}

fn build_rect_clip_mask(width: u32, height: u32, clip_box: (f32, f32, f32, f32)) -> Option<Mask> {
    let mut mask = Mask::new(width, height)?;
    let (x0, y0, x1, y1) = clip_box;
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    if w > 0.0
        && h > 0.0
        && let Some(sr) = SkiaRect::from_xywh(x0, y0, w, h)
    {
        let mut pb = PathBuilder::new();
        pb.push_rect(sr);
        if let Some(path) = pb.finish() {
            mask.fill_path(&path, FillRule::Winding, false, Transform::identity());
        }
    }
    Some(mask)
}

fn push_points_px(
    pb: &mut PathBuilder,
    pts: &[[f64; 2]],
    sx: f64,
    sy: f64,
    min_pts: usize,
    closed: bool,
) -> bool {
    let valid_count = pts
        .iter()
        .filter(|&&[x, y]| ((x * sx) as f32).is_finite() && ((y * sy) as f32).is_finite())
        .count();
    if valid_count < min_pts {
        return false;
    }
    let mut started = false;
    for &[x, y] in pts {
        let px = (x * sx) as f32;
        let py = (y * sy) as f32;
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        if !started {
            pb.move_to(px, py);
            started = true;
        } else {
            pb.line_to(px, py);
        }
    }
    if closed {
        pb.close();
    }
    true
}

/// Paint a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(super) fn paint_display_list(
    pixmap: &mut Pixmap,
    dl: &DisplayList,
    axes_hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip: ClipCtx<'_>,
) -> Result<(), WgpuError> {
    paint_display_list_opt_clip(
        pixmap,
        dl,
        axes_hatch,
        mapper,
        ctx,
        clip.box_px,
        Some(clip.mask),
    )
}

/// Paint an unclipped [`DisplayList`] (`clip_on == false`) within a 2D Cartesian axes viewport.
pub(super) fn paint_display_list_unclipped(
    pixmap: &mut Pixmap,
    dl: &DisplayList,
    axes_hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let full = (0.0, 0.0, pixmap.width() as f32, pixmap.height() as f32);
    paint_display_list_opt_clip(pixmap, dl, axes_hatch, mapper, ctx, full, None)
}

fn paint_display_list_opt_clip(
    pixmap: &mut Pixmap,
    dl: &DisplayList,
    axes_hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    base_clip_box: (f32, f32, f32, f32),
    base_clip_mask: Option<&Mask>,
) -> Result<(), WgpuError> {
    let pb = mapper.plot_box;
    let canvas_w_pt = pixmap.width() as f64 / mapper.sx;
    let canvas_h_pt = pixmap.height() as f64 / mapper.sy;
    let vp = DisplayListViewport::new(pb.x, pb.y, pb.width, pb.height, |x, y| {
        mapper.map_point_pt(x, y).map(|(px, py)| [px, py])
    })
    .with_scales(AxisScaleTransform {
        xscale: mapper.xscale,
        yscale: mapper.yscale,
        x_bounds: mapper.x_bounds,
        y_bounds: mapper.y_bounds,
        invert_x: mapper.invert_x,
        invert_y: mapper.invert_y,
    })
    .with_canvas_bounds(0.0, 0.0, canvas_w_pt, canvas_h_pt);
    let mut painter = CpuDisplayPainter {
        pixmap,
        sx: mapper.sx,
        sy: mapper.sy,
        axes_hatch,
        theme: ctx.theme,
        scale: ctx.scale,
        dpi: ctx.dpi,
        font_stack: ctx.font_stack,
        base_clip_box,
        base_clip_mask,
        clip_stack: Vec::new(),
        group_stack: Vec::new(),
    };
    walk_display_list(dl, &vp, &mut painter)
}

struct ClipLayer {
    box_px: (f32, f32, f32, f32),
    mask: Mask,
}

struct OpacityGroupLayer {
    pixmap: Pixmap,
    clip_depth: usize,
}

struct CpuDisplayPainter<'a> {
    pixmap: &'a mut Pixmap,
    sx: f64,
    sy: f64,
    axes_hatch: HatchPattern,
    theme: &'a Theme,
    scale: f32,
    dpi: f64,
    font_stack: &'a str,
    base_clip_box: (f32, f32, f32, f32),
    base_clip_mask: Option<&'a Mask>,
    clip_stack: Vec<ClipLayer>,
    group_stack: Vec<OpacityGroupLayer>,
}

#[inline]
fn active_mask<'a>(
    stack: &'a [ClipLayer],
    base: Option<&'a Mask>,
    groups: &[OpacityGroupLayer],
) -> Option<&'a Mask> {
    if let Some(g) = groups.last() {
        if stack.len() > g.clip_depth {
            stack.last().map(|layer| &layer.mask)
        } else {
            None
        }
    } else {
        stack.last().map(|layer| &layer.mask).or(base)
    }
}

impl CpuDisplayPainter<'_> {
    #[inline]
    fn active_box(&self) -> (f32, f32, f32, f32) {
        self.clip_stack
            .last()
            .map(|layer| layer.box_px)
            .unwrap_or(self.base_clip_box)
    }

    fn fill_and_hatch_path(
        &mut self,
        path: &resvg::tiny_skia::Path,
        rule: FillRule,
        fill: Option<&FillStyle>,
        stroke: Option<&StrokeStyle>,
    ) {
        let mask = active_mask(&self.clip_stack, self.base_clip_mask, &self.group_stack);
        let dst = self
            .group_stack
            .last_mut()
            .map(|g| &mut g.pixmap)
            .unwrap_or(self.pixmap);
        if let Some(f) = fill {
            let eff_alpha = f.effective_alpha();
            if eff_alpha > 0.0 {
                let paint = solid_paint(f.color, f.alpha, true);
                dst.fill_path(path, &paint, rule, Transform::identity(), mask);
                let eff_h = resolve_hatch(f.effective_hatch(), self.axes_hatch);
                if !eff_h.is_none() {
                    let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
                    let hcol = resolve_hatch_color(f.color, eff_alpha, edge_col, self.theme);
                    fill_path_with_hatch(dst, path, eff_h, hcol, f.alpha, self.scale, mask);
                }
            }
        }
        if let Some(st) = stroke
            && let Some(sk_stroke) = build_stroke(st, self.scale)
        {
            let paint = solid_paint(st.color, st.alpha, true);
            dst.stroke_path(path, &paint, &sk_stroke, Transform::identity(), mask);
        }
    }
}

impl<'a> DisplayListVisitor<'a> for CpuDisplayPainter<'_> {
    type Error = WgpuError;

    fn polyline(
        &mut self,
        points: &[[f64; 2]],
        stroke: &'a StrokeStyle,
        closed: bool,
    ) -> Result<(), Self::Error> {
        let Some(sk_stroke) = build_stroke(stroke, self.scale) else {
            return Ok(());
        };
        let mut pb = PathBuilder::new();
        if !push_points_px(&mut pb, points, self.sx, self.sy, 2, closed) {
            return Ok(());
        }
        if let Some(path) = pb.finish() {
            let paint = solid_paint(stroke.color, stroke.alpha, true);
            let mask = active_mask(&self.clip_stack, self.base_clip_mask, &self.group_stack);
            let dst = self
                .group_stack
                .last_mut()
                .map(|g| &mut g.pixmap)
                .unwrap_or(self.pixmap);
            dst.stroke_path(&path, &paint, &sk_stroke, Transform::identity(), mask);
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
        if !push_points_px(&mut pb, rings.exterior, self.sx, self.sy, 3, true) {
            return Ok(());
        }
        let mut has_holes = false;
        for hole in rings.holes() {
            if push_points_px(&mut pb, hole, self.sx, self.sy, 3, true) {
                has_holes = true;
            }
        }
        if let Some(path) = pb.finish() {
            let rule = if has_holes {
                FillRule::EvenOdd
            } else {
                FillRule::Winding
            };
            self.fill_and_hatch_path(&path, rule, fill, stroke);
        }
        Ok(())
    }

    fn circle(
        &mut self,
        [cx_pt, cy_pt]: [f64; 2],
        [rx_pt, ry_pt]: [f64; 2],
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let pcx = (cx_pt * self.sx) as f32;
        let pcy = (cy_pt * self.sy) as f32;
        if !pcx.is_finite() || !pcy.is_finite() {
            return Ok(());
        }
        let rx_px = (rx_pt * self.sx) as f32;
        let ry_px = (ry_pt * self.sy) as f32;
        if let Some(path) = build_ellipse_path(pcx, pcy, rx_px, ry_px) {
            self.fill_and_hatch_path(&path, FillRule::Winding, fill, stroke);
        }
        Ok(())
    }

    fn rect(
        &mut self,
        mapped: MappedRect,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let Some((rx, ry, rw, rh, _, _)) = mapped.to_px(self.sx, self.sy) else {
            return Ok(());
        };
        let Some(sr) = SkiaRect::from_xywh(rx, ry, rw, rh) else {
            return Ok(());
        };
        let mut pb = PathBuilder::new();
        pb.push_rect(sr);
        if let Some(path) = pb.finish() {
            self.fill_and_hatch_path(&path, FillRule::Winding, fill, stroke);
        }
        Ok(())
    }

    fn path(
        &mut self,
        segments: &[PathSeg],
        fill: Option<&'a FillStyle>,
        fill_rule: PathFillRule,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let mut pb = PathBuilder::new();
        for &seg in segments {
            match seg {
                PathSeg::MoveTo([x, y]) => {
                    pb.move_to((x * self.sx) as f32, (y * self.sy) as f32);
                }
                PathSeg::LineTo([x, y]) => {
                    pb.line_to((x * self.sx) as f32, (y * self.sy) as f32);
                }
                PathSeg::QuadTo([cx, cy], [x, y]) => {
                    pb.quad_to(
                        (cx * self.sx) as f32,
                        (cy * self.sy) as f32,
                        (x * self.sx) as f32,
                        (y * self.sy) as f32,
                    );
                }
                PathSeg::CubicTo([c1x, c1y], [c2x, c2y], [x, y]) => {
                    pb.cubic_to(
                        (c1x * self.sx) as f32,
                        (c1y * self.sy) as f32,
                        (c2x * self.sx) as f32,
                        (c2y * self.sy) as f32,
                        (x * self.sx) as f32,
                        (y * self.sy) as f32,
                    );
                }
                PathSeg::Close => pb.close(),
            }
        }
        if let Some(path) = pb.finish() {
            let rule = match fill_rule {
                PathFillRule::NonZero => FillRule::Winding,
                PathFillRule::EvenOdd => FillRule::EvenOdd,
            };
            self.fill_and_hatch_path(&path, rule, fill, stroke);
        }
        Ok(())
    }

    fn text(&mut self, t: ResolvedText<'a>) -> Result<(), Self::Error> {
        let label = TextLabel {
            text: t.text.to_string(),
            x_pt: t.x,
            y_pt: t.center_y(),
            font_size_pt: t.style.font_size_pt,
            weight: t.style.font_weight(),
            color: t.style.effective_color(),
            align: t.style.ha,
            rotation_deg: t.rotation_deg,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: t.style.italic,
            font_family: None,
        };
        let mask_data =
            active_mask(&self.clip_stack, self.base_clip_mask, &self.group_stack).map(|m| m.data());
        let dst = self
            .group_stack
            .last_mut()
            .map(|g| &mut g.pixmap)
            .unwrap_or(self.pixmap);
        let w = dst.width();
        let h = dst.height();
        crate::text::composite_labels_premul_with_family(
            dst.data_mut(),
            w,
            h,
            &[label],
            self.dpi,
            self.font_stack,
            mask_data,
        )?;
        Ok(())
    }

    fn raster(&mut self, raster: ResolvedRaster<'_>) -> Result<(), Self::Error> {
        let Some((rx, ry, rw, rh, flip_x, flip_y)) = raster.rect.to_px(self.sx, self.sy) else {
            return Ok(());
        };
        let Some(mut img_pm) = Pixmap::new(raster.width, raster.height) else {
            return Ok(());
        };
        let w = raster.width as usize;
        let h = raster.height as usize;
        let dst = img_pm.data_mut();
        for py_r in 0..h {
            let src_r = if flip_y { h - 1 - py_r } else { py_r };
            let dst_row = &mut dst[py_r * w * 4..(py_r + 1) * w * 4];
            for px_c in 0..w {
                let src_c = if flip_x { w - 1 - px_c } else { px_c };
                let s_idx = (src_r * w + src_c) * 4;
                let a = ((raster.rgba[s_idx + 3] as f32) * raster.effective_alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let d_px = &mut dst_row[px_c * 4..(px_c + 1) * 4];
                if a == 0 {
                    d_px.copy_from_slice(&[0, 0, 0, 0]);
                } else if a == 255 {
                    d_px.copy_from_slice(&[
                        raster.rgba[s_idx],
                        raster.rgba[s_idx + 1],
                        raster.rgba[s_idx + 2],
                        255,
                    ]);
                } else {
                    let pm = ColorU8::from_rgba(
                        raster.rgba[s_idx],
                        raster.rgba[s_idx + 1],
                        raster.rgba[s_idx + 2],
                        a,
                    )
                    .premultiply();
                    d_px.copy_from_slice(&[pm.red(), pm.green(), pm.blue(), pm.alpha()]);
                }
            }
        }
        let paint = PixmapPaint {
            opacity: 1.0,
            blend_mode: BlendMode::SourceOver,
            quality: match raster.interpolation {
                Interpolation::Nearest => FilterQuality::Nearest,
                Interpolation::Bilinear => FilterQuality::Bilinear,
            },
        };
        let mut ts = Transform::from_scale(rw / (raster.width as f32), rh / (raster.height as f32))
            .post_translate(rx, ry);
        if raster.rotation_deg.abs() > 1e-6 {
            let cx = rx + 0.5 * rw;
            let cy = ry + 0.5 * rh;
            ts = ts.post_rotate_at((-raster.rotation_deg) as f32, cx, cy);
        }
        let mask = active_mask(&self.clip_stack, self.base_clip_mask, &self.group_stack);
        let target = self
            .group_stack
            .last_mut()
            .map(|g| &mut g.pixmap)
            .unwrap_or(self.pixmap);
        target.draw_pixmap(0, 0, img_pm.as_ref(), &paint, ts, mask);
        Ok(())
    }

    fn push_clip(&mut self, rect: Option<MappedRect>) -> Result<bool, Self::Error> {
        let active_box = self.active_box();
        let next_box =
            if let Some((rx, ry, rw, rh, _, _)) = rect.and_then(|r| r.to_px(self.sx, self.sy)) {
                (
                    active_box.0.max(rx),
                    active_box.1.max(ry),
                    active_box.2.min(rx + rw),
                    active_box.3.min(ry + rh),
                )
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
        if let Some(m) = build_rect_clip_mask(self.pixmap.width(), self.pixmap.height(), next_box) {
            self.clip_stack.push(ClipLayer {
                box_px: next_box,
                mask: m,
            });
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    fn enter_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        opacity: f32,
    ) -> Result<(), Self::Error> {
        if opacity < 0.9999 {
            let w = self.pixmap.width();
            let h = self.pixmap.height();
            if let Some(pm) = Pixmap::new(w, h) {
                self.group_stack.push(OpacityGroupLayer {
                    pixmap: pm,
                    clip_depth: self.clip_stack.len(),
                });
            }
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
        if opacity < 0.9999
            && let Some(layer) = self.group_stack.pop()
        {
            let paint = PixmapPaint {
                opacity: opacity.clamp(0.0, 1.0),
                blend_mode: BlendMode::SourceOver,
                quality: FilterQuality::Nearest,
            };
            let mask = active_mask(&self.clip_stack, self.base_clip_mask, &self.group_stack);
            let target = self
                .group_stack
                .last_mut()
                .map(|g| &mut g.pixmap)
                .unwrap_or(self.pixmap);
            target.draw_pixmap(
                0,
                0,
                layer.pixmap.as_ref(),
                &paint,
                Transform::identity(),
                mask,
            );
        }
        Ok(())
    }
}
