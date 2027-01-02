//! SVG `MarkSink`: serializes shared 2D marks with the established SVG element dialect.

use super::distributions::{RectStyle, emit_hatched_rect};
use super::fields::{GeoRasterParams, render_geo_raster, render_image, render_quadmesh};
use super::lines::{SvgLineStyle, render_line, render_line_stroke_svg};
use super::push_simple_line;
use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch_color};
use crate::markers::{MarkerStyle, push_marker};
use crate::util::{
    DataMapper2D, SvgTextStyle, push_custom_dash_attr, push_dash_attr, push_opacity_attr,
    push_svg_cmd_xy, push_svg_point_pair, push_text,
};
use plotato_core::marks::{
    ContourLineStyle, GeoRasterMark, ImageMark, Ink, LineMark, MarkSink, QuadMeshMark, Role,
    ShapeStyle, StrokeJoin, resolve_baseline_coord,
};
use plotato_core::{ColorNorm, CoreError, DisplayList, FigureSpec};
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextMetricsMode, Theme,
};
use std::fmt::Write as _;

pub(crate) struct SvgSink<'a, 'm> {
    pub out: &'a mut String,
    pub mapper: &'a DataMapper2D<'m>,
    pub theme: &'a Theme,
    pub hatches: &'a mut HatchRegistry,
    pub hatch_id: Option<String>,
    pub band_path: String,
    last_error: Option<SvgError>,
}

#[inline]
fn eff(c: Color, alpha: f32) -> f32 {
    (c.a * alpha).clamp(0.0, 1.0)
}

impl<'a, 'm> SvgSink<'a, 'm> {
    pub(crate) fn new(
        out: &'a mut String,
        mapper: &'a DataMapper2D<'m>,
        theme: &'a Theme,
        hatches: &'a mut HatchRegistry,
    ) -> Self {
        Self {
            out,
            mapper,
            theme,
            hatches,
            hatch_id: None,
            band_path: String::new(),
            last_error: None,
        }
    }

    pub(crate) fn take_error(&mut self) -> Result<(), SvgError> {
        match self.last_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn resolve_hatch_id(&mut self, style: ShapeStyle) -> Option<String> {
        if self.hatch_id.is_some() {
            return self.hatch_id.clone();
        }
        if style.hatch.is_none() {
            return None;
        }
        let col = resolve_hatch_color(
            style.fill,
            eff(style.fill, style.alpha),
            style.edge_color(),
            self.theme,
        );
        self.hatches.register(style.hatch, col, style.alpha)
    }

    fn write_stroke_attrs(&mut self, style: ShapeStyle, join: StrokeJoin, explicit_none: bool) {
        if let Some((ec, ew)) = style.edge
            && ew > 0.0
        {
            let sa = eff(ec, style.alpha);
            if sa > 0.0 || explicit_none {
                self.out.push_str(" stroke=\"");
                push_svg_rgb(self.out, ec);
                self.out.push_str("\" stroke-width=\"");
                push_fixed2(self.out, ew);
                self.out.push('"');
                if join == StrokeJoin::Round {
                    self.out.push_str(" stroke-linejoin=\"round\"");
                }
                push_opacity_attr(self.out, "stroke-opacity", sa);
                return;
            }
        }
        if explicit_none {
            self.out.push_str(" stroke=\"none\"");
        }
    }
}

impl MarkSink for SvgSink<'_, '_> {
    type S = f64;

    const BACKEND_NAME: &'static str = "svg";

    fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.mapper.map_point(x, y)
    }

    fn map_x(&self, x: f64) -> Option<f64> {
        let v = self.mapper.map_x(x);
        v.is_finite().then_some(v)
    }

    fn map_y(&self, y: f64) -> Option<f64> {
        let v = self.mapper.map_y(y);
        v.is_finite().then_some(v)
    }

    fn axis_x(&self, frac: f64) -> f64 {
        self.mapper.plot_box.x + frac * self.mapper.plot_box.width
    }

    fn axis_y(&self, frac: f64) -> f64 {
        self.mapper.plot_box.y + (1.0 - frac) * self.mapper.plot_box.height
    }

    fn plot_box_pt(&self) -> [f64; 4] {
        let pb = self.mapper.plot_box;
        [pb.x, pb.y, pb.width, pb.height]
    }

    fn axis_invert(&self) -> (bool, bool) {
        (self.mapper.invert_x, self.mapper.invert_y)
    }

    fn text_metrics_mode(&self) -> TextMetricsMode {
        crate::util::active_svg_text_mode().into()
    }

    fn map_baseline_x(&self, v: f64) -> Option<f64> {
        let pb = self.mapper.plot_box;
        resolve_baseline_coord(self.map_x(v), v, pb.x, pb.right(), self.mapper.invert_x)
    }

    fn map_baseline_y(&self, v: f64) -> Option<f64> {
        let pb = self.mapper.plot_box;
        resolve_baseline_coord(self.map_y(v), v, pb.bottom(), pb.y, self.mapper.invert_y)
    }

    fn len(&self, pt: f64) -> f64 {
        pt
    }

    fn data_line(&mut self, x: &[f64], y: &[f64], ink: Ink) {
        render_line(
            self.out,
            x,
            y,
            SvgLineStyle::solid(ink.color, ink.width_pt, ink.alpha),
            self.mapper,
        );
    }

    fn segment(&mut self, _: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
        let alpha = eff(ink.color, ink.alpha);
        push_simple_line(self.out, a, b, ink.color, ink.width_pt, alpha);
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
        let (ec, ew) = edge.unzip();
        push_marker(
            self.out,
            s,
            c,
            MarkerStyle {
                size_pt: size,
                fill,
                edgecolor: ec,
                edgewidth: ew.unwrap_or(0.0),
                alpha,
            },
        );
    }

    fn begin_hatch(&mut self, fill: Color, edge: Option<Color>, alpha: f32, hatch: HatchPattern) {
        let col = resolve_hatch_color(fill, eff(fill, alpha), edge, self.theme);
        self.hatch_id = self.hatches.register(hatch, col, alpha);
    }

    fn hatched_rect(&mut self, r: [f64; 4], style: ShapeStyle) {
        let pat_id = self.resolve_hatch_id(style);
        let (ec, ew) = style.edge.unzip();
        emit_hatched_rect(
            self.out,
            r,
            RectStyle {
                color: style.fill,
                fill_alpha: eff(style.fill, style.alpha),
                edgecolor: ec,
                edgewidth: ew.unwrap_or(0.0),
                alpha: style.alpha,
            },
            pat_id.as_deref(),
        );
    }

    fn band(&mut self, top: &[(f64, f64)], bot: &[(f64, f64)], style: ShapeStyle) {
        if top.len() < 2 || bot.is_empty() {
            return;
        }
        let mut path_d = String::with_capacity((top.len() + bot.len()) * 16);
        push_svg_cmd_xy(&mut path_d, "M ", top[0].0, top[0].1);
        for &(px, py) in &top[1..] {
            push_svg_cmd_xy(&mut path_d, " L ", px, py);
        }
        for &(px, py) in bot.iter().rev() {
            push_svg_cmd_xy(&mut path_d, " L ", px, py);
        }
        path_d.push_str(" Z");

        let fill_alpha = eff(style.fill, style.alpha);
        let pat_id = self.resolve_hatch_id(style);
        if let Some(id) = pat_id.as_deref() {
            if fill_alpha > 0.0 {
                let _ = write!(
                    self.out,
                    "<path d=\"{path_d}\" fill=\"{}\"",
                    style.fill.to_svg_rgb()
                );
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
                self.out.push_str(" stroke=\"none\"/>\n");
            }
            let _ = write!(self.out, "<path d=\"{path_d}\" fill=\"url(#{id})\"");
            self.write_stroke_attrs(style, StrokeJoin::Default, true);
            self.out.push_str("/>\n");
        } else {
            let _ = write!(self.out, "<path d=\"{path_d}\"");
            if fill_alpha > 0.0 {
                let _ = write!(self.out, " fill=\"{}\"", style.fill.to_svg_rgb());
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            } else {
                self.out.push_str(" fill=\"none\"");
            }
            self.write_stroke_attrs(style, StrokeJoin::Default, true);
            self.out.push_str("/>\n");
        }
    }

    fn polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle, join: StrokeJoin) {
        if pts.len() < 3 {
            return;
        }
        let mut pts_attr = String::with_capacity(pts.len() * 14);
        for (idx, &(mx, my)) in pts.iter().enumerate() {
            if idx > 0 {
                pts_attr.push(' ');
            }
            push_svg_point_pair(&mut pts_attr, mx, my);
        }
        let fill_alpha = eff(style.fill, style.alpha);
        let pat_id = self.resolve_hatch_id(style);
        if let Some(id) = pat_id.as_deref() {
            if fill_alpha > 0.0 {
                let _ = write!(
                    self.out,
                    "<polygon points=\"{pts_attr}\" fill=\"{}\"",
                    style.fill.to_svg_rgb()
                );
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
                self.out.push_str(" stroke=\"none\"/>\n");
            }
            let _ = write!(
                self.out,
                "<polygon points=\"{pts_attr}\" fill=\"url(#{id})\""
            );
            self.write_stroke_attrs(style, join, false);
            self.out.push_str("/>\n");
        } else {
            let _ = write!(self.out, "<polygon points=\"{pts_attr}\"");
            if fill_alpha > 0.0 {
                let _ = write!(self.out, " fill=\"{}\"", style.fill.to_svg_rgb());
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            } else {
                self.out.push_str(" fill=\"none\"");
            }
            self.write_stroke_attrs(style, join, false);
            self.out.push_str("/>\n");
        }
    }

    fn ellipse(&mut self, center: (f64, f64), rx: f64, ry: f64, style: ShapeStyle) {
        if rx <= 0.0 || ry <= 0.0 {
            return;
        }
        let (px, py) = center;
        let fill_alpha = eff(style.fill, style.alpha);
        let pat_id = self.resolve_hatch_id(style);
        let is_circle = (rx - ry).abs() < 0.05;
        let write_tag = |buf: &mut String| {
            if is_circle {
                let _ = write!(buf, "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{rx:.2}\"");
            } else {
                let _ = write!(
                    buf,
                    "<ellipse cx=\"{px:.2}\" cy=\"{py:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\""
                );
            }
        };
        if let Some(id) = pat_id.as_deref() {
            if fill_alpha > 0.0 {
                write_tag(self.out);
                let _ = write!(self.out, " fill=\"{}\"", style.fill.to_svg_rgb());
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
                self.out.push_str(" stroke=\"none\"/>\n");
            }
            write_tag(self.out);
            let _ = write!(self.out, " fill=\"url(#{id})\"");
            self.write_stroke_attrs(style, StrokeJoin::Default, false);
            self.out.push_str("/>\n");
        } else {
            write_tag(self.out);
            if fill_alpha > 0.0 {
                let _ = write!(self.out, " fill=\"{}\"", style.fill.to_svg_rgb());
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            } else {
                self.out.push_str(" fill=\"none\"");
            }
            self.write_stroke_attrs(style, StrokeJoin::Default, false);
            self.out.push_str("/>\n");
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
        let sa = eff(ink.color, ink.alpha);
        if (style == LineStyle::None && dash_pattern.is_none()) || ink.width_pt <= 0.0 || sa <= 0.0
        {
            return;
        }
        let _ = write!(
            self.out,
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{:.2}\"",
            a.0,
            a.1,
            b.0,
            b.1,
            ink.color.to_svg_rgb(),
            ink.width_pt
        );
        push_opacity_attr(self.out, "stroke-opacity", sa);
        if dash_pattern.is_some() || dash_offset.is_some() {
            push_custom_dash_attr(self.out, style, ink.width_pt, dash_pattern, dash_offset);
        } else {
            push_dash_attr(self.out, style, ink.width_pt);
        }
        self.out.push_str("/>\n");
    }

    fn crisp_group(&mut self, open: bool) {
        if open {
            self.out.push_str("<g shape-rendering=\"crispEdges\">\n");
        } else {
            self.out.push_str("</g>\n");
        }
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
        push_text(
            self.out,
            text,
            (x_pt, y_pt),
            SvgTextStyle::plain(font_size, weight, color, align, 0.0),
        );
    }

    fn arrow_shaft(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, _round_cap: bool) {
        let _ = write!(
            self.out,
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\"",
            a.0,
            a.1,
            b.0,
            b.1,
            ink.color.to_svg_rgb(),
            ink.width_pt
        );
        push_opacity_attr(self.out, "stroke-opacity", ink.color.a);
        self.out.push_str("/>\n");
    }

    fn arrow_head(&mut self, tip: (f64, f64), b1: (f64, f64), b2: (f64, f64), color: Color) {
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
            tip.0,
            tip.1,
            b1.0,
            b1.1,
            b2.0,
            b2.1,
            color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "fill-opacity", color.a);
        self.out.push_str("/>\n");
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
        let fill_alpha = eff(fill, alpha);
        let sep_col = self.theme.axes_facecolor;
        if full {
            let _ = write!(
                self.out,
                "<circle cx=\"{wcx:.2}\" cy=\"{wcy:.2}\" r=\"{radius:.2}\" fill=\"{}\"",
                fill.to_svg_rgb()
            );
            push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            let _ = writeln!(
                self.out,
                " stroke=\"{}\" stroke-width=\"0.80\"/>",
                sep_col.to_svg_rgb()
            );
        } else {
            let x0 = wcx + radius * a0.cos();
            let y0 = wcy - radius * a0.sin();
            let x1 = wcx + radius * a1.cos();
            let y1 = wcy - radius * a1.sin();
            let large_arc = if (a1 - a0).to_degrees() > 180.0 { 1 } else { 0 };
            let _ = write!(
                self.out,
                "<path d=\"M {wcx:.2} {wcy:.2} L {x0:.2} {y0:.2} A {radius:.2} {radius:.2} 0 {large_arc} 0 {x1:.2} {y1:.2} Z\" fill=\"{}\"",
                fill.to_svg_rgb()
            );
            push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            let _ = writeln!(
                self.out,
                " stroke=\"{}\" stroke-width=\"0.80\" stroke-linejoin=\"round\"/>",
                sep_col.to_svg_rgb()
            );
        }
    }

    fn try_line_stroke_fast(&mut self, m: &LineMark<'_>) -> bool {
        render_line_stroke_svg(self.out, m, self.mapper);
        true
    }

    fn geomesh_begin(&mut self, edge: Option<(Color, f64)>, _alpha: f32) {
        if edge.is_none() {
            self.crisp_group(true);
        }
    }

    fn geomesh_cell(
        &mut self,
        pts: &[(f64, f64)],
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        let fill_alpha = eff(fill, alpha);
        self.out.push_str("<polygon points=\"");
        for (idx, &(sx, sy)) in pts.iter().enumerate() {
            if idx > 0 {
                self.out.push(' ');
            }
            push_svg_point_pair(self.out, sx, sy);
        }
        self.out.push_str("\" fill=\"");
        push_svg_rgb(self.out, fill);
        self.out.push('"');
        push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        if let Some((ec, ew)) = edge {
            let sa = eff(ec, alpha);
            self.out.push_str(" stroke=\"");
            push_svg_rgb(self.out, ec);
            self.out.push_str("\" stroke-width=\"");
            push_fixed2(self.out, ew);
            self.out.push_str("\" stroke-linejoin=\"round\"");
            push_opacity_attr(self.out, "stroke-opacity", sa);
        } else {
            self.out.push_str(" stroke=\"");
            push_svg_rgb(self.out, fill);
            self.out.push_str("\" stroke-width=\"0.25\"");
            push_opacity_attr(self.out, "stroke-opacity", fill_alpha);
        }
        self.out.push_str("/>\n");
    }

    fn geomesh_end(&mut self, edge: Option<(Color, f64)>, _alpha: f32) {
        if edge.is_none() {
            self.crisp_group(false);
        }
    }

    fn contour_band_begin(&mut self, _col: Color, _alpha: f32) {
        self.band_path.clear();
        if self.band_path.capacity() < 4096 {
            self.band_path.reserve(4096);
        }
    }

    fn contour_band_poly(&mut self, pts: &[(f64, f64)]) {
        if pts.len() < 3 {
            return;
        }
        if !self.band_path.is_empty() {
            self.band_path.push(' ');
        }
        push_svg_cmd_xy(&mut self.band_path, "M ", pts[0].0, pts[0].1);
        for &(mx, my) in &pts[1..] {
            push_svg_cmd_xy(&mut self.band_path, " L ", mx, my);
        }
        self.band_path.push_str(" Z");
    }

    fn contour_band_end(&mut self, col: Color, alpha: f32) {
        if self.band_path.is_empty() {
            return;
        }
        let fill_alpha = eff(col, alpha);
        if fill_alpha <= 0.0 {
            self.band_path.clear();
            return;
        }
        self.out.push_str("<path d=\"");
        self.out.push_str(&self.band_path);
        self.out.push_str("\" fill=\"");
        push_svg_rgb(self.out, col);
        self.out
            .push_str("\" stroke=\"none\" shape-rendering=\"crispEdges\"");
        push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        self.out.push_str("/>\n");
        self.band_path.clear();
    }

    fn contour_polylines(&mut self, runs: &[Vec<(f64, f64)>], ink: Ink, style: ContourLineStyle) {
        let stroke_alpha = eff(ink.color, ink.alpha);
        if stroke_alpha <= 0.0 {
            return;
        }
        let est: usize = runs.iter().map(Vec::len).sum::<usize>().saturating_mul(16);
        let mut path_d = String::with_capacity(est);
        for run in runs {
            if run.is_empty() {
                continue;
            }
            if !path_d.is_empty() {
                path_d.push(' ');
            }
            push_svg_cmd_xy(&mut path_d, "M ", run[0].0, run[0].1);
            for &(mx, my) in &run[1..] {
                push_svg_cmd_xy(&mut path_d, " L ", mx, my);
            }
        }
        if path_d.is_empty() {
            return;
        }
        self.out.push_str("<path d=\"");
        self.out.push_str(&path_d);
        self.out.push_str("\" fill=\"none\" stroke=\"");
        push_svg_rgb(self.out, ink.color);
        self.out.push_str("\" stroke-width=\"");
        push_fixed2(self.out, ink.width_pt);
        self.out
            .push_str("\" stroke-linecap=\"round\" stroke-linejoin=\"round\"");
        match style {
            ContourLineStyle::DefaultSolid => {}
            ContourLineStyle::Explicit(ls) => push_dash_attr(self.out, ls, ink.width_pt),
            ContourLineStyle::MonoNegDash => self.out.push_str(" stroke-dasharray=\"4.5,3\""),
        }
        push_opacity_attr(self.out, "stroke-opacity", stroke_alpha);
        self.out.push_str("/>\n");
    }

    fn solid_polyline(&mut self, pts: &[(f64, f64)], ink: Ink) {
        let sa = eff(ink.color, ink.alpha);
        if sa <= 0.0 || pts.len() < 2 {
            return;
        }
        let mut path_d = String::with_capacity(pts.len() * 16);
        push_svg_cmd_xy(&mut path_d, "M ", pts[0].0, pts[0].1);
        for &(mx, my) in &pts[1..] {
            push_svg_cmd_xy(&mut path_d, " L ", mx, my);
        }
        self.out.push_str("<path d=\"");
        self.out.push_str(&path_d);
        self.out.push_str("\" fill=\"none\" stroke=\"");
        push_svg_rgb(self.out, ink.color);
        self.out.push_str("\" stroke-width=\"");
        push_fixed2(self.out, ink.width_pt);
        self.out
            .push_str("\" stroke-linecap=\"round\" stroke-linejoin=\"round\"");
        push_opacity_attr(self.out, "stroke-opacity", sa);
        self.out.push_str("/>\n");
    }

    fn draw_display_list(
        &mut self,
        dl: &DisplayList,
        axes_hatch: HatchPattern,
    ) -> Result<bool, CoreError> {
        if let Err(err) = crate::display_list::paint_display_list(
            self.out,
            dl,
            self.mapper,
            self.theme,
            axes_hatch,
            self.hatches,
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
        if let Err(err) = render_image(self.out, spec, m, self.mapper) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_geo_raster(
        &mut self,
        m: &GeoRasterMark<'_>,
        spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = render_geo_raster(
            self.out,
            spec,
            &GeoRasterParams {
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
        if let Err(err) = render_quadmesh(self.out, spec, m, self.mapper) {
            self.last_error = Some(err);
        }
        Ok(true)
    }
}
