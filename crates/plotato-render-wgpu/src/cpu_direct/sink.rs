//! CPU-direct `MarkSink`: rasterizes shared 2D marks in `f32` pixel space.

use super::hatch::{fill_path_with_hatch, fill_rect_with_hatch, resolve_hatch_color};
use super::primitives::{
    DirectMapper, MarkerStamp, blit_stamped_markers, build_ellipse_path, draw_marker_px,
    fill_and_stroke_rect_px, make_stroke, solid_paint, stroke_segment,
};
use super::series_1d::{render_line_direct, render_line_stroke_direct};
use super::series_2d::{
    render_geo_raster_rgba_direct, render_image_direct, render_quadmesh_direct,
};
use crate::WgpuError;
use crate::text::TextLabel;
use plotato_core::marks::{
    ArrowDialect, ContourFillMode, ContourLineStyle, GeoRasterMark, ImageMark, Ink, LineMark,
    MarkSink, PROFILE_DEFAULT, Profile, QuadMeshMark, Role, ScatterMark, ScatterResolved,
    ShapeStyle, StrokeJoin,
};
use plotato_core::{ColorNorm, CoreError, DisplayList, FigureSpec, StepMode};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextMetricsMode, Theme,
};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

pub(super) struct CpuSink<'a, 'm> {
    pixmap: &'a mut Pixmap,
    mapper: &'a DirectMapper<'m>,
    theme: &'a Theme,
    scale: f32,
    dpi: f64,
    font_stack: &'a str,
    clip_box: (f32, f32, f32, f32),
    mask: &'a Mask,
    decimate: bool,
    batch: [Option<(PathBuilder, Ink)>; 2],
    contour_pb: Option<(PathBuilder, bool)>,
    last_error: Option<WgpuError>,
}

impl<'a, 'm> CpuSink<'a, 'm> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        pixmap: &'a mut Pixmap,
        mapper: &'a DirectMapper<'m>,
        theme: &'a Theme,
        scale: f32,
        dpi: f64,
        font_stack: &'a str,
        clip_box: (f32, f32, f32, f32),
        mask: &'a Mask,
        decimate: bool,
    ) -> Self {
        Self {
            pixmap,
            mapper,
            theme,
            scale,
            dpi,
            font_stack,
            clip_box,
            mask,
            decimate,
            batch: [None, None],
            contour_pb: None,
            last_error: None,
        }
    }

    pub(super) fn take_error(&mut self) -> Result<(), WgpuError> {
        match self.last_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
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

    const BACKEND_NAME: &'static str = "cpu";
    const FULL_CARTESIAN: bool = false;

    const PROFILE: Profile = Profile {
        violin_join: StrokeJoin::Round,
        violin_apply_axes_hatch: true,
        arrow_dialect: ArrowDialect::SvgCpu,
        contour_fill_mode: ContourFillMode::MappedSpaceBands,
        contour_lw_floor: 0.0,
        contour_auto_dash_neg: true,
        contour_skip_nonpositive_lw: true,
        contour_skip_zero_alpha: true,
        ..PROFILE_DEFAULT
    };

    fn map(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        self.mapper.map_point_px(x, y)
    }

    fn map_pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.mapper.map_point_pt(x, y)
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

    fn plot_box_pt(&self) -> [f64; 4] {
        let pb = self.mapper.plot_box;
        [pb.x, pb.y, pb.width, pb.height]
    }

    fn axis_invert(&self) -> (bool, bool) {
        (self.mapper.invert_x, self.mapper.invert_y)
    }

    fn text_metrics_mode(&self) -> TextMetricsMode {
        crate::text::active_wgpu_text_mode().into()
    }

    fn map_baseline_x(&self, v: f64) -> Option<f32> {
        let mapped = self.mapper.map_val_with_log_base_fallback_px(v, true);
        mapped.is_finite().then_some(mapped)
    }

    fn map_baseline_y(&self, v: f64) -> Option<f32> {
        let mapped = self.mapper.map_val_with_log_base_fallback_px(v, false);
        mapped.is_finite().then_some(mapped)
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
        if matches!(role, Role::Plain | Role::Round) {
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

    fn label(
        &mut self,
        text: &str,
        x_pt: f64,
        y_pt: f64,
        font_size: f64,
        weight: FontWeight,
        color: Color,
        align: TextAlign,
    ) {
        let arrow_label = TextLabel {
            text: text.to_string(),
            x_pt,
            y_pt,
            font_size_pt: font_size,
            weight,
            color,
            align,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        };
        let w = self.pixmap.width();
        let h = self.pixmap.height();
        if let Err(err) = crate::text::composite_labels_premul_with_family(
            self.pixmap.data_mut(),
            w,
            h,
            &[arrow_label],
            self.dpi,
            self.font_stack,
            Some(self.mask.data()),
        ) {
            self.last_error = Some(err);
        }
    }

    fn arrow_shaft(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, _round_cap: bool) {
        let stroke = self.round_stroke(ink.width_pt);
        stroke_segment(
            self.pixmap,
            (a.0 * self.mapper.sx) as f32,
            (a.1 * self.mapper.sy) as f32,
            (b.0 * self.mapper.sx) as f32,
            (b.1 * self.mapper.sy) as f32,
            ink.color,
            1.0,
            &stroke,
            Some(self.mask),
        );
    }

    fn arrow_head(&mut self, tip: (f64, f64), b1: (f64, f64), b2: (f64, f64), color: Color) {
        let (sx, sy) = (self.mapper.sx, self.mapper.sy);
        let mut pb = PathBuilder::new();
        pb.move_to((tip.0 * sx) as f32, (tip.1 * sy) as f32);
        pb.line_to((b1.0 * sx) as f32, (b1.1 * sy) as f32);
        pb.line_to((b2.0 * sx) as f32, (b2.1 * sy) as f32);
        pb.close();
        if let Some(path) = pb.finish() {
            let paint = solid_paint(color, 1.0, true);
            self.pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                Some(self.mask),
            );
        }
    }

    fn try_line_stroke_fast(&mut self, m: &LineMark<'_>) -> bool {
        render_line_stroke_direct(
            self.pixmap,
            m,
            self.mapper,
            self.scale,
            self.clip_box,
            self.mask,
            self.decimate,
        );
        true
    }

    fn try_line_markers_fast(
        &mut self,
        m: &LineMark<'_>,
        mfc: Color,
        mec: Option<Color>,
        mew: f64,
    ) -> bool {
        let n = m.x.len().min(m.y.len());
        if n < 8 {
            return false;
        }
        let size_px = self.len(m.markersize);
        let mew_px = self.len(mew);
        if let Some(stamp) = MarkerStamp::build(m.marker, size_px, mfc, mec, mew_px, m.alpha) {
            let (xs_px, ys_px) = self.mapper.project_soa_px(m.x, m.y, n);
            blit_stamped_markers(
                self.pixmap,
                &stamp,
                &xs_px,
                &ys_px,
                self.clip_box,
                self.mask,
            );
            return true;
        }
        false
    }

    fn try_scatter_fast(
        &mut self,
        m: &ScatterMark<'_>,
        resolved: &ScatterResolved,
        _color_norm: &ColorNorm,
    ) -> bool {
        if m.c_values.is_some() || m.sizes.len() > 1 {
            return false;
        }
        let area = m.sizes.first().copied().unwrap_or(resolved.default_area);
        if !area.is_finite() || area <= 0.0 {
            return true;
        }
        let diam_px = (area.sqrt() as f32) * self.scale;
        let edgewidth_px = self.len(m.edgewidth);
        if let Some(stamp) = MarkerStamp::build(
            m.marker,
            diam_px,
            m.color,
            m.edgecolor,
            edgewidth_px,
            m.alpha,
        ) {
            let n = m.x.len().min(m.y.len());
            let (xs_px, ys_px) = self.mapper.project_soa_px(m.x, m.y, n);
            blit_stamped_markers(
                self.pixmap,
                &stamp,
                &xs_px,
                &ys_px,
                self.clip_box,
                self.mask,
            );
            return true;
        }
        false
    }

    fn contour_band_begin(&mut self, _col: Color, _alpha: f32) {
        self.contour_pb = Some((PathBuilder::new(), false));
    }

    fn contour_band_poly(&mut self, pts: &[(f32, f32)]) {
        if let Some((pb, has_any)) = &mut self.contour_pb
            && pts.len() >= 3
        {
            pb.move_to(pts[0].0, pts[0].1);
            for &(x, y) in &pts[1..] {
                pb.line_to(x, y);
            }
            pb.close();
            *has_any = true;
        }
    }

    fn contour_band_end(&mut self, col: Color, alpha: f32) {
        let Some((pb, has_any)) = self.contour_pb.take() else {
            return;
        };
        if !has_any {
            return;
        }
        let Some(path) = pb.finish() else {
            return;
        };
        let paint = solid_paint(col, alpha, true);
        self.pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            Some(self.mask),
        );
        if alpha >= 0.99 {
            let st = Stroke {
                width: (0.35 * self.scale).max(0.35),
                line_join: LineJoin::Round,
                ..Stroke::default()
            };
            self.pixmap
                .stroke_path(&path, &paint, &st, Transform::identity(), Some(self.mask));
        }
    }

    fn contour_polylines(&mut self, runs: &[Vec<(f32, f32)>], ink: Ink, style: ContourLineStyle) {
        let ls = match style {
            ContourLineStyle::DefaultSolid => LineStyle::Solid,
            ContourLineStyle::Explicit(ls) => ls,
            ContourLineStyle::MonoNegDash => LineStyle::Dashed,
        };
        let mut pb = PathBuilder::new();
        let mut has_any = false;
        for run in runs {
            if run.len() < 2 {
                continue;
            }
            pb.move_to(run[0].0, run[0].1);
            for &(px, py) in &run[1..] {
                pb.line_to(px, py);
                has_any = true;
            }
        }
        if has_any && let Some(path) = pb.finish() {
            let paint = solid_paint(ink.color, ink.alpha, true);
            let stroke = make_stroke(
                self.len(ink.width_pt),
                LineCap::Round,
                LineJoin::Round,
                ls,
                ink.width_pt,
                self.scale,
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

    fn draw_display_list(
        &mut self,
        dl: &DisplayList,
        axes_hatch: HatchPattern,
    ) -> Result<bool, CoreError> {
        if let Err(err) = super::display_list::paint_display_list(
            self.pixmap,
            dl,
            axes_hatch,
            self.mapper,
            self.theme,
            self.scale,
            self.dpi,
            self.font_stack,
            self.clip_box,
            self.mask,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_image(
        &mut self,
        m: &ImageMark<'_>,
        spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = render_image_direct(
            self.pixmap,
            spec,
            m.data,
            m.nrows,
            m.ncols,
            m.extent,
            m.colormap,
            m.vmin,
            m.vmax,
            m.origin_lower,
            m.interpolation,
            m.alpha,
            self.mapper,
            self.mask,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_geo_raster(
        &mut self,
        m: &GeoRasterMark<'_>,
        _spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        let Some(buf) = m.rgba else {
            return Ok(false);
        };
        if let Err(err) = render_geo_raster_rgba_direct(
            self.pixmap,
            buf,
            m.nrows,
            m.ncols,
            m.x_bounds,
            m.y_bounds,
            m.interpolation,
            m.alpha,
            self.mapper,
            self.mask,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_quadmesh(
        &mut self,
        m: &QuadMeshMark<'_>,
        spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = render_quadmesh_direct(
            self.pixmap,
            spec,
            m.x_edges,
            m.y_edges,
            m.z,
            m.nrows,
            m.ncols,
            m.colormap,
            m.vmin,
            m.vmax,
            m.alpha,
            m.edgecolor,
            m.linewidth,
            self.scale,
            self.mapper,
            self.mask,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }
}
