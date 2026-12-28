//! CPU-direct `MarkSink`: rasterizes shared 2D marks in `f32` pixel space.

use super::hatch::{fill_path_with_hatch, fill_rect_with_hatch, resolve_hatch_color};
use super::primitives::{
    DirectMapper, build_ellipse_path, draw_marker_px, fill_and_stroke_rect_px, make_stroke,
    solid_paint, stroke_segment,
};
use super::series_1d::render_line_direct;
use plotato_core::StepMode;
use plotato_core::marks::{Ink, MarkSink, Role, ShapeStyle, StrokeJoin};
use plotato_style::{Color, LineStyle, MarkerShape, Theme};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

pub(super) struct CpuSink<'a, 'm> {
    pixmap: &'a mut Pixmap,
    mapper: &'a DirectMapper<'m>,
    theme: &'a Theme,
    scale: f32,
    clip_box: (f32, f32, f32, f32),
    mask: &'a Mask,
    decimate: bool,
    batch: [Option<(PathBuilder, Ink)>; 2],
}

impl<'a, 'm> CpuSink<'a, 'm> {
    pub(super) fn new(
        pixmap: &'a mut Pixmap,
        mapper: &'a DirectMapper<'m>,
        theme: &'a Theme,
        scale: f32,
        clip_box: (f32, f32, f32, f32),
        mask: &'a Mask,
        decimate: bool,
    ) -> Self {
        Self {
            pixmap,
            mapper,
            theme,
            scale,
            clip_box,
            mask,
            decimate,
            batch: [None, None],
        }
    }

    #[inline]
    fn round_stroke(&self, width_pt: f64) -> Stroke {
        Stroke {
            width: self.len(width_pt),
            line_cap: LineCap::Round,
            ..Stroke::default()
        }
    }

    fn paint_path(&mut self, path: &Path, style: ShapeStyle, join: StrokeJoin) {
        let fa = (style.fill.a * style.alpha).clamp(0.0, 1.0);
        if fa > 0.0 {
            let paint = solid_paint(style.fill, style.alpha, true);
            self.pixmap.fill_path(
                path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                Some(self.mask),
            );
        }
        if !style.hatch.is_none() {
            let hc = resolve_hatch_color(style.fill, fa, style.edge_color(), self.theme);
            fill_path_with_hatch(
                self.pixmap,
                path,
                style.hatch,
                hc,
                style.alpha,
                self.scale,
                Some(self.mask),
            );
        }
        if let Some((ec, ew)) = style.edge {
            let ew_px = self.len(ew);
            let sa = (ec.a * style.alpha).clamp(0.0, 1.0);
            if ew_px > 0.0 && sa > 0.0 {
                let paint = solid_paint(ec, style.alpha, true);
                let stroke = Stroke {
                    width: ew_px,
                    line_join: match join {
                        StrokeJoin::Default => LineJoin::Miter,
                        StrokeJoin::Round => LineJoin::Round,
                    },
                    ..Stroke::default()
                };
                self.pixmap.stroke_path(
                    path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(self.mask),
                );
            }
        }
    }
}

impl MarkSink for CpuSink<'_, '_> {
    type S = f32;

    fn map(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        self.mapper.map_point_px(x, y)
    }

    fn map_x(&self, x: f64) -> Option<f32> {
        let v = self.mapper.map_x_px(x);
        v.is_finite().then_some(v)
    }

    fn map_y(&self, y: f64) -> Option<f32> {
        let v = self.mapper.map_y_px(y);
        v.is_finite().then_some(v)
    }

    fn axis_x(&self, frac: f64) -> f32 {
        let pb = self.mapper.plot_box;
        ((pb.x + frac * pb.width) * self.mapper.sx) as f32
    }

    fn axis_y(&self, frac: f64) -> f32 {
        let pb = self.mapper.plot_box;
        ((pb.y + (1.0 - frac) * pb.height) * self.mapper.sy) as f32
    }

    fn map_baseline_x(&self, v: f64) -> Option<f32> {
        self.map_x(v).or_else(|| {
            (v == 0.0).then_some({
                let edge_pt = if self.mapper.invert_x {
                    self.mapper.plot_box.right()
                } else {
                    self.mapper.plot_box.x
                };
                (edge_pt * self.mapper.sx) as f32
            })
        })
    }

    fn map_baseline_y(&self, v: f64) -> Option<f32> {
        self.map_y(v).or_else(|| {
            (v == 0.0).then_some({
                let edge_pt = if self.mapper.invert_y {
                    self.mapper.plot_box.y
                } else {
                    self.mapper.plot_box.bottom()
                };
                (edge_pt * self.mapper.sy) as f32
            })
        })
    }

    fn len(&self, pt: f64) -> f32 {
        (pt as f32) * self.scale
    }

    fn data_line(&mut self, x: &[f64], y: &[f64], ink: Ink) {
        render_line_direct(
            self.pixmap,
            x,
            y,
            ink.color,
            ink.width_pt,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            ink.alpha,
            StepMode::None,
            self.mapper,
            self.scale,
            self.clip_box,
            self.mask,
            self.decimate,
        );
    }

    fn segment(&mut self, role: Role, a: (f32, f32), b: (f32, f32), ink: Ink) {
        if role == Role::Plain {
            let stroke = self.round_stroke(ink.width_pt);
            stroke_segment(
                self.pixmap,
                a.0,
                a.1,
                b.0,
                b.1,
                ink.color,
                ink.alpha,
                &stroke,
                Some(self.mask),
            );
            return;
        }
        let slot = &mut self.batch[usize::from(role == Role::Cap)];
        let (pb, _) = slot.get_or_insert_with(|| (PathBuilder::new(), ink));
        pb.move_to(a.0, a.1);
        pb.line_to(b.0, b.1);
    }

    fn flush(&mut self) {
        for (pb, ink) in std::mem::take(&mut self.batch).into_iter().flatten() {
            if let Some(path) = pb.finish() {
                let (paint, stroke) = (
                    solid_paint(ink.color, ink.alpha, true),
                    self.round_stroke(ink.width_pt),
                );
                self.pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(self.mask),
                );
            }
        }
    }

    fn marker(
        &mut self,
        s: MarkerShape,
        c: (f32, f32),
        size: f64,
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        let (ec, ew) = edge.unzip();
        let (size, ew) = (self.len(size), self.len(ew.unwrap_or(0.0)));
        draw_marker_px(
            self.pixmap,
            s,
            c.0,
            c.1,
            size,
            fill,
            ec,
            ew,
            alpha,
            Some(self.mask),
        );
    }

    fn hatched_rect(&mut self, r: [f32; 4], style: ShapeStyle) {
        let ([x, y, rw, rh], m) = (r, Some(self.mask));
        let fa = (style.fill.a * style.alpha).clamp(0.0, 1.0);
        let (ec, ew) = style.edge.unzip();
        let w = self.len(ew.unwrap_or(0.0));
        fill_and_stroke_rect_px(
            self.pixmap,
            x,
            y,
            rw,
            rh,
            style.fill,
            fa,
            None,
            0.0,
            style.alpha,
            true,
            m,
        );
        if !style.hatch.is_none() {
            let col = resolve_hatch_color(style.fill, fa, ec, self.theme);
            fill_rect_with_hatch(
                self.pixmap,
                x,
                y,
                rw,
                rh,
                style.hatch,
                col,
                style.alpha,
                self.scale,
                m,
            );
        }
        if ec.is_some() && w > 0.0 {
            fill_and_stroke_rect_px(
                self.pixmap,
                x,
                y,
                rw,
                rh,
                Color::TRANSPARENT,
                0.0,
                ec,
                w,
                style.alpha,
                true,
                m,
            );
        }
    }

    fn band(&mut self, top: &[(f32, f32)], bot: &[(f32, f32)], style: ShapeStyle) {
        if top.len() < 2 || bot.is_empty() {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(top[0].0, top[0].1);
        for &(x, y) in &top[1..] {
            pb.line_to(x, y);
        }
        for &(x, y) in bot.iter().rev() {
            pb.line_to(x, y);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            self.paint_path(&path, style, StrokeJoin::Default);
        }
    }

    fn polygon(&mut self, pts: &[(f32, f32)], style: ShapeStyle, join: StrokeJoin) {
        if pts.len() < 3 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].0, pts[0].1);
        for &(x, y) in &pts[1..] {
            pb.line_to(x, y);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            self.paint_path(&path, style, join);
        }
    }

    fn ellipse(&mut self, center: (f32, f32), rx: f32, ry: f32, style: ShapeStyle) {
        if let Some(path) = build_ellipse_path(center.0, center.1, rx, ry) {
            self.paint_path(&path, style, StrokeJoin::Default);
        }
    }

    fn ref_line(&mut self, a: (f32, f32), b: (f32, f32), ink: Ink, style: LineStyle) {
        let sa = (ink.color.a * ink.alpha).clamp(0.0, 1.0);
        if style == LineStyle::None || ink.width_pt <= 0.0 || sa <= 0.0 {
            return;
        }
        let stroke = make_stroke(
            self.len(ink.width_pt),
            LineCap::Butt,
            LineJoin::Miter,
            style,
            ink.width_pt,
            self.scale,
        );
        stroke_segment(
            self.pixmap,
            a.0,
            a.1,
            b.0,
            b.1,
            ink.color,
            ink.alpha,
            &stroke,
            Some(self.mask),
        );
    }
}
