//! PDF `MarkSink`: paints shared 2D marks onto a krilla surface.

use super::super::geo_series::{GeoRasterSpec, render_geo_raster_pdf};
use super::super::prelude::*;
use super::super::primitives::*;
use super::DataMapper2D;
use super::lines::{render_line_markers_pdf, render_line_stroke_pdf, render_scatter_pdf};
use super::raster::{render_image_pdf, render_quadmesh_pdf};
use plotato_core::marks::{
    ArrowDialect, ContourFillMode, ContourLineStyle, GeoRasterMark, ImageMark, Ink, LineMark,
    MarkSink, PROFILE_DEFAULT, PieDialect, Profile, QuadMeshMark, QuiverDialect, Role, ScatterMark,
    ScatterResolved, ShapeStyle, StemDialect, StreamDialect, StrokeJoin, ViolinPair,
    resolve_baseline_coord,
};
use plotato_core::{ColorNorm, CoreError, DisplayList, FigureSpec};
use plotato_style::{Colormap, TextMetricsMode};

pub(in super::super) struct PdfSink<'a, 's, 'm> {
    pub surface: &'a mut Surface<'s>,
    pub mapper: &'a DataMapper2D<'m>,
    pub theme: &'a Theme,
    pub fonts: &'a FontPack,
    geomesh_batcher: Option<ColorPathBatcher>,
    contour_pb: Option<PathBuilder>,
    last_error: Option<PdfError>,
}

impl<'a, 's, 'm> PdfSink<'a, 's, 'm> {
    pub(in super::super) fn new(
        surface: &'a mut Surface<'s>,
        mapper: &'a DataMapper2D<'m>,
        theme: &'a Theme,
        fonts: &'a FontPack,
    ) -> Self {
        Self {
            surface,
            mapper,
            theme,
            fonts,
            geomesh_batcher: None,
            contour_pb: None,
            last_error: None,
        }
    }

    pub(in super::super) fn take_error(&mut self) -> Result<(), PdfError> {
        match self.last_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

#[inline]
fn eff(c: Color, alpha: f32) -> Color {
    c.with_alpha(c.a * alpha)
}

impl MarkSink for PdfSink<'_, '_, '_> {
    type S = f64;

    const BACKEND_NAME: &'static str = "pdf";

    const PROFILE: Profile = Profile {
        box_lw_floor: 0.7,
        box_min_size_pt: 0.5,
        median: (1.6, 1.2),
        mean_size: (0.9, 0.0),
        flier_size: (0.76, 0.0),
        interleave_markers: true,
        skip_nonfinite_pos: false,
        skip_zero_hist_bins: true,
        violin_low_first: true,
        violin_inner_hw_ratio: 0.16,
        violin_iqr_min_pt: 1.2,
        violin_iqr_center_narrow: false,
        violin_median_size: (0.84, 0.0),
        hexbin_edge_width: 0.2,
        arrow_dialect: ArrowDialect::Pdf,
        quiver_dialect: QuiverDialect::Pdf,
        stream_dialect: StreamDialect::Pdf,
        pie_dialect: PieDialect::Pdf,
        stem_dialect: StemDialect::Pdf,
        line_marker_edge_filter_alpha: true,
        contour_fill_mode: ContourFillMode::MappedSpaceMergedRects,
        contour_levels_use_vmin_vmax: true,
        contour_lw_floor: 0.4,
        tricontour_per_tri: true,
        tricolor_use_convex_poly: true,
        ..PROFILE_DEFAULT
    };

    fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.mapper.map_point(x, y).map(|p| (p[0], p[1]))
    }

    fn map_x(&self, x: f64) -> Option<f64> {
        self.mapper.map_x(x)
    }

    fn map_y(&self, y: f64) -> Option<f64> {
        self.mapper.map_y(y)
    }

    fn axis_x(&self, frac: f64) -> f64 {
        self.mapper.plot_box.x + frac * self.mapper.plot_box.width
    }

    fn axis_y(&self, frac: f64) -> f64 {
        self.mapper.plot_box.bottom() - frac * self.mapper.plot_box.height
    }

    fn plot_box_pt(&self) -> [f64; 4] {
        let pb = self.mapper.plot_box;
        [pb.x, pb.y, pb.width, pb.height]
    }

    fn axis_invert(&self) -> (bool, bool) {
        (self.mapper.invert_x, self.mapper.invert_y)
    }

    fn data_bounds(&self) -> ((f64, f64), (f64, f64)) {
        (self.mapper.x_bounds, self.mapper.y_bounds)
    }

    fn text_metrics_mode(&self) -> TextMetricsMode {
        crate::font::active_pdf_text_mode().into()
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_colormap(spec, name, &self.theme.cmap_sequential))
    }

    fn map_baseline_x(&self, v: f64) -> Option<f64> {
        let pb = self.mapper.plot_box;
        resolve_baseline_coord(
            self.mapper.map_x(v),
            v,
            pb.x,
            pb.right(),
            self.mapper.invert_x,
        )
    }

    fn map_baseline_y(&self, v: f64) -> Option<f64> {
        let pb = self.mapper.plot_box;
        resolve_baseline_coord(
            self.mapper.map_y(v),
            v,
            pb.bottom(),
            pb.y,
            self.mapper.invert_y,
        )
    }

    fn len(&self, pt: f64) -> f64 {
        pt
    }

    fn data_line(&mut self, x: &[f64], y: &[f64], ink: Ink) {
        let pts: Vec<_> = x
            .iter()
            .zip(y)
            .map(|(&x, &y)| self.mapper.map_point(x, y))
            .collect();
        for run in pts.split(Option::is_none).filter(|r| r.len() >= 2) {
            let seg: Vec<[f64; 2]> = run.iter().flatten().copied().collect();
            stroke_polyline(
                self.surface,
                &seg,
                eff(ink.color, ink.alpha),
                ink.width_pt,
                &[],
                false,
            );
        }
    }

    fn segment(&mut self, role: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
        let cap = if role == Role::Round {
            LineCap::Round
        } else {
            LineCap::Butt
        };
        stroke_line(
            self.surface,
            [a.0, a.1],
            [b.0, b.1],
            eff(ink.color, ink.alpha),
            ink.width_pt,
            &[],
            cap,
        );
    }

    fn marker(
        &mut self,
        s: MarkerShape,
        c: (f64, f64),
        size: f64,
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        let fill = if edge.is_some() {
            fill
        } else {
            eff(fill, alpha)
        };
        draw_marker(
            self.surface,
            c.0,
            c.1,
            0.5 * size,
            s,
            fill,
            edge.map(|(e, w)| (eff(e, alpha), w)),
        );
    }

    fn hatched_rect(&mut self, r: [f64; 4], style: ShapeStyle) {
        let rect = Rect::new(r[0], r[1], r[2], r[3]);
        fill_stroke_rect(self.surface, rect, Some(eff(style.fill, style.alpha)), None);
        if !style.hatch.is_none() {
            let col = hatch_stroke_color(style.edge_color(), style.alpha, self.theme);
            let _ = draw_hatch_in_rect(self.surface, rect, self.mapper.plot_box, style.hatch, col);
        }
        if let Some((ec, ew)) = style.edge
            && ec.a > 0.0
            && ew > 0.0
        {
            fill_stroke_rect(self.surface, rect, None, Some((eff(ec, style.alpha), ew)));
        }
    }

    fn band(&mut self, top: &[(f64, f64)], bot: &[(f64, f64)], style: ShapeStyle) {
        if top.len() < 2 || bot.is_empty() {
            return;
        }
        let mut poly = Vec::with_capacity(top.len() + bot.len());
        poly.extend_from_slice(top);
        poly.extend(bot.iter().rev().copied());
        self.polygon(&poly, style, StrokeJoin::Default);
    }

    fn polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle, _join: StrokeJoin) {
        if pts.len() < 3 {
            return;
        }
        let mapped: Vec<[f64; 2]> = pts.iter().map(|&(x, y)| [x, y]).collect();
        fill_stroke_polygon(
            self.surface,
            &mapped,
            Some(eff(style.fill, style.alpha)),
            None,
        );
        if !style.hatch.is_none()
            && let Some(bounds) = polygon_bounds(&mapped)
        {
            let poly_path = build_polygon_path(&mapped);
            let col = hatch_stroke_color(style.edge_color(), style.alpha, self.theme);
            let _ = draw_hatch_in_path(
                self.surface,
                poly_path.as_ref(),
                bounds,
                self.mapper.plot_box,
                style.hatch,
                col,
            );
        }
        if let Some((ec, ew)) = style.edge
            && ec.a > 0.0
            && ew > 0.0
        {
            fill_stroke_polygon(
                self.surface,
                &mapped,
                None,
                Some((eff(ec, style.alpha), ew)),
            );
        }
    }

    fn convex_polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle) {
        if pts.len() < 3 {
            return;
        }
        let mapped: Vec<[f64; 2]> = pts.iter().map(|&(x, y)| [x, y]).collect();
        let stroke = style
            .edge
            .filter(|&(ec, ew)| ec.a > 0.0 && ew > 0.0)
            .map(|(ec, ew)| (eff(ec, style.alpha), ew));
        fill_stroke_polygon(
            self.surface,
            &mapped,
            Some(eff(style.fill, style.alpha)),
            stroke,
        );
    }

    fn violin_body(&mut self, pairs: &[ViolinPair<f64>], style: ShapeStyle) {
        let mut mapped = Vec::with_capacity(pairs.len() * 2);
        for &(lo, _) in pairs {
            if let Some((x, y)) = lo {
                mapped.push([x, y]);
            }
        }
        for &(_, hi) in pairs.iter().rev() {
            if let Some((x, y)) = hi {
                mapped.push([x, y]);
            }
        }
        let stroke = style
            .edge
            .filter(|&(ec, ew)| ec.a > 0.0 && ew > 0.0)
            .map(|(ec, ew)| (eff(ec, style.alpha), ew));
        fill_stroke_polygon(
            self.surface,
            &mapped,
            Some(eff(style.fill, style.alpha)),
            stroke,
        );
    }

    fn ellipse(&mut self, center: (f64, f64), rx: f64, ry: f64, style: ShapeStyle) {
        let (cx, cy) = center;
        fill_stroke_ellipse(
            self.surface,
            cx,
            cy,
            rx,
            ry,
            Some(eff(style.fill, style.alpha)),
            None,
        );
        if !style.hatch.is_none() && rx > 0.0 && ry > 0.0 {
            let mut pb = PathBuilder::new();
            push_ellipse_path(&mut pb, cx as f32, cy as f32, rx as f32, ry as f32);
            let path = pb.finish();
            let bounds = Rect::new(cx - rx, cy - ry, 2.0 * rx, 2.0 * ry);
            let col = hatch_stroke_color(style.edge_color(), style.alpha, self.theme);
            let _ = draw_hatch_in_path(
                self.surface,
                path.as_ref(),
                bounds,
                self.mapper.plot_box,
                style.hatch,
                col,
            );
        }
        if let Some((ec, ew)) = style.edge
            && ec.a > 0.0
            && ew > 0.0
        {
            fill_stroke_ellipse(
                self.surface,
                cx,
                cy,
                rx,
                ry,
                None,
                Some((eff(ec, style.alpha), ew)),
            );
        }
    }

    fn ref_line(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, style: LineStyle) {
        self.ref_line_custom(a, b, ink, style, None, None);
    }

    fn ref_line_custom(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        ink: Ink,
        style: LineStyle,
        dash_pattern: Option<&[f64]>,
        dash_offset: Option<f64>,
    ) {
        if (style == LineStyle::None && dash_pattern.is_none()) || ink.width_pt <= 0.0 {
            return;
        }
        let (dash, _) =
            plotato_core::render_math::resolve_dashes_pt(style, ink.width_pt, dash_pattern);
        let off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
        stroke_line_with_offset(
            self.surface,
            [a.0, a.1],
            [b.0, b.1],
            eff(ink.color, ink.alpha),
            ink.width_pt,
            (&dash, off),
            LineCap::Butt,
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
        draw_text_anchored(
            self.surface,
            self.fonts,
            text,
            [x_pt, y_pt],
            AnchoredTextStyle {
                font_size,
                weight,
                color,
                align,
                rotation_deg: 0.0,
            },
        );
    }

    fn arrow_shaft(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, _round_cap: bool) {
        stroke_line(
            self.surface,
            [a.0, a.1],
            [b.0, b.1],
            ink.color,
            ink.width_pt,
            &[],
            LineCap::Butt,
        );
    }

    fn arrow_head(&mut self, tip: (f64, f64), b1: (f64, f64), b2: (f64, f64), color: Color) {
        fill_stroke_polygon(
            self.surface,
            &[[tip.0, tip.1], [b1.0, b1.1], [b2.0, b2.1]],
            Some(color),
            None,
        );
    }

    fn pie_wedge(
        &mut self,
        center: (f64, f64),
        radius: f64,
        a0: f64,
        a1: f64,
        full: bool,
        fill: Color,
        alpha: f32,
        _multi_slice: bool,
    ) {
        let (wcx, wcy) = center;
        let a_mul = alpha.clamp(0.0, 1.0);
        let edge_col = Color::WHITE.with_alpha(a_mul);
        let edge_w = self.theme.patch_linewidth.max(0.8);
        let fill_col = fill.with_alpha(fill.a * a_mul);
        if full {
            fill_stroke_ellipse(
                self.surface,
                wcx,
                wcy,
                radius,
                radius,
                Some(fill_col),
                Some((edge_col, edge_w)),
            );
        } else {
            let sweep = a1 - a0;
            let n_arc = ((sweep.to_degrees() / 3.0).ceil() as usize).clamp(4, 120);
            let mut wedge = Vec::with_capacity(n_arc + 2);
            wedge.push([wcx, wcy]);
            for k in 0..=n_arc {
                let th = a0 + sweep * (k as f64) / (n_arc as f64);
                wedge.push([wcx + radius * th.cos(), wcy - radius * th.sin()]);
            }
            fill_stroke_polygon(
                self.surface,
                &wedge,
                Some(fill_col),
                Some((edge_col, edge_w)),
            );
        }
    }

    fn try_line_stroke_fast(&mut self, m: &LineMark<'_>) -> bool {
        render_line_stroke_pdf(self.surface, self.mapper, m);
        true
    }

    fn styled_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], m: &LineMark<'_>) {
        let (dash, cap) =
            resolve_line_dash_and_cap(m.linestyle, m.linewidth, m.dash_pattern, m.capstyle);
        let off = m.dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
        let c = eff(m.color, m.alpha);
        for run in runs {
            stroke_polyline_tuples_styled(
                self.surface,
                run,
                PolylineStyle {
                    color: c,
                    width: m.linewidth,
                    dash: &dash,
                    dash_offset: off,
                    cap,
                    closed: false,
                },
            );
        }
    }

    fn try_line_markers_fast(
        &mut self,
        m: &LineMark<'_>,
        mfc: Color,
        _mec: Option<Color>,
        mew: f64,
    ) -> bool {
        render_line_markers_pdf(self.surface, self.mapper, m, mfc, mew);
        true
    }

    fn try_scatter_fast(
        &mut self,
        m: &ScatterMark<'_>,
        resolved: &ScatterResolved,
        color_norm: &ColorNorm,
    ) -> bool {
        render_scatter_pdf(self.surface, self.mapper, m, resolved, color_norm);
        true
    }

    fn geomesh_begin(&mut self, _edge: Option<(Color, f64)>, _alpha: f32) {
        self.geomesh_batcher = Some(ColorPathBatcher::with_capacity(256));
    }

    fn geomesh_cell(
        &mut self,
        pts: &[(f64, f64)],
        fill: Color,
        _edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        if let Some(batcher) = &mut self.geomesh_batcher {
            push_polygon_tuples_to_builder(batcher.bucket_mut(eff(fill, alpha)), pts);
        }
    }

    fn geomesh_end(&mut self, edge: Option<(Color, f64)>, alpha: f32) {
        if let Some(batcher) = self.geomesh_batcher.take() {
            let edge_opt = edge.map(|(c, w)| (eff(c, alpha), w));
            let seam_sw = (edge_opt.is_none() && alpha >= 0.99).then_some(0.2);
            batcher.flush_fill_stroke(self.surface, edge_opt, seam_sw);
        }
    }

    fn contour_band_begin(&mut self, _col: Color, _alpha: f32) {
        self.contour_pb = Some(PathBuilder::new());
    }

    fn contour_band_poly(&mut self, pts: &[(f64, f64)]) {
        if let Some(pb) = &mut self.contour_pb {
            push_polygon_tuples_to_builder(pb, pts);
        }
    }

    fn contour_band_rect(&mut self, r: [f64; 4]) {
        if let Some(pb) = &mut self.contour_pb
            && let Some(kr) = krect(Rect::new(r[0], r[1], r[2], r[3]))
        {
            pb.push_rect(kr);
        }
    }

    fn contour_band_end(&mut self, col: Color, alpha: f32) {
        if let Some(pb) = self.contour_pb.take()
            && let Some(path) = pb.finish()
        {
            self.surface.set_fill(Some(make_fill(eff(col, alpha))));
            self.surface.set_stroke(None);
            self.surface.draw_path(&path);
        }
    }

    fn contour_polylines(&mut self, runs: &[Vec<(f64, f64)>], ink: Ink, style: ContourLineStyle) {
        let stroke_col = eff(ink.color, ink.alpha);
        let dash: Vec<f64> = match style {
            ContourLineStyle::DefaultSolid => Vec::new(),
            ContourLineStyle::Explicit(ls) => ls.dash_array(ink.width_pt),
            ContourLineStyle::MonoNegDash => vec![4.5, 3.0],
        };
        let cap = if dash.is_empty() {
            LineCap::Round
        } else {
            LineCap::Butt
        };
        for run in runs {
            stroke_polyline_tuples_styled(
                self.surface,
                run,
                PolylineStyle {
                    color: stroke_col,
                    width: ink.width_pt,
                    dash: &dash,
                    dash_offset: 0.0,
                    cap,
                    closed: false,
                },
            );
        }
    }

    fn solid_polyline(&mut self, pts: &[(f64, f64)], ink: Ink) {
        stroke_polyline_tuples_styled(
            self.surface,
            pts,
            PolylineStyle {
                color: eff(ink.color, ink.alpha),
                width: ink.width_pt,
                dash: &[],
                dash_offset: 0.0,
                cap: LineCap::Round,
                closed: false,
            },
        );
    }

    fn draw_display_list(
        &mut self,
        dl: &DisplayList,
        axes_hatch: HatchPattern,
    ) -> Result<bool, CoreError> {
        if let Err(err) = super::super::display_list::paint_display_list(
            self.surface,
            dl,
            self.mapper,
            axes_hatch,
            self.theme,
            self.fonts,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_image(
        &mut self,
        m: &ImageMark<'_>,
        spec: &FigureSpec,
        color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) =
            render_image_pdf(self.surface, spec, self.mapper, color_norm, self.theme, m)
        {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_geo_raster(
        &mut self,
        m: &GeoRasterMark<'_>,
        spec: &FigureSpec,
        color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = render_geo_raster_pdf(
            self.surface,
            spec,
            &GeoRasterSpec {
                values: m.values,
                src_rgba: m.rgba,
                nrows: m.nrows,
                ncols: m.ncols,
                x_bounds: m.x_bounds,
                y_bounds: m.y_bounds,
                colormap: m.colormap,
                vmin: m.vmin,
                vmax: m.vmax,
                interpolation: m.interpolation,
                alpha: m.alpha,
            },
            self.mapper,
            color_norm,
            self.theme,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_quadmesh(
        &mut self,
        m: &QuadMeshMark<'_>,
        spec: &FigureSpec,
        color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) =
            render_quadmesh_pdf(self.surface, spec, self.mapper, color_norm, self.theme, m)
        {
            self.last_error = Some(err);
        }
        Ok(true)
    }
}
