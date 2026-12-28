//! SVG `GeoSink` adapter for shared geographic series and patch lowering.

use super::paths::{append_closed_ring, append_mapped_polyline, ensure_geo_hatch_pattern};
use crate::SvgError;
use crate::hatch::{resolve_hatch, resolve_hatch_color};
use crate::markers::{MarkerStyle, push_marker};
use crate::polar::push_polar_simple_line as push_geo_simple_line;
use crate::util::{DataMapper2D, push_dash_attr, push_opacity_attr};
use plotato_core::geo_plots::marks::{
    GeoArrowStyle, GeoCtx, GeoFillStyle, GeoLineStyle, GeoProfile, GeoRasterRef, GeoSink,
    geo_screen_scale, try_lower_geo_patch, try_lower_geo_series,
};
use plotato_core::{CoreError, FigureSpec, PatchSpec, SeriesSpec};
use plotato_style::{Color, HatchPattern, MarkerShape, Theme};
use std::collections::HashSet;
use std::fmt::Write as _;

pub(super) struct SvgGeoSink<'a> {
    out: &'a mut String,
    spec: &'a FigureSpec,
    mapper: &'a DataMapper2D<'a>,
    theme: &'a Theme,
    clip_id: &'a str,
    geo_hatch_seen: &'a mut HashSet<String>,
    hatch_id: Option<String>,
    mesh_edge: Option<(Color, f64)>,
    tricolor_edge: Option<(Color, f64)>,
    band_paths: Vec<String>,
}

impl<'a> SvgGeoSink<'a> {
    pub(super) fn new(
        out: &'a mut String,
        spec: &'a FigureSpec,
        mapper: &'a DataMapper2D<'a>,
        theme: &'a Theme,
        clip_id: &'a str,
        geo_hatch_seen: &'a mut HashSet<String>,
    ) -> Self {
        Self {
            out,
            spec,
            mapper,
            theme,
            clip_id,
            geo_hatch_seen,
            hatch_id: None,
            mesh_edge: None,
            tricolor_edge: None,
            band_paths: Vec::new(),
        }
    }
}

impl GeoSink for SvgGeoSink<'_> {
    const PROFILE: GeoProfile = GeoProfile::SVG;

    fn map_proj(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        self.mapper.map_point(px, py).map(|(x, y)| [x, y])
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
        resolve_hatch(series_hatch, axes_hatch)
    }

    fn stroke_geo_polylines(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>) {
        let eff_alpha = (style.color.a * style.alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            return;
        }
        let mut path_d = String::new();
        for seg in segs {
            append_mapped_polyline(&mut path_d, seg, self.mapper);
        }
        if path_d.is_empty() {
            return;
        }
        let has_custom_dash = style
            .dash_pattern
            .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
        let is_dashed = has_custom_dash || !style.linestyle.dash_array(style.linewidth).is_empty();
        let linecap = style.capstyle.map_or(
            if is_dashed { "butt" } else { "round" },
            plotato_style::LineCap::as_svg_str,
        );
        let _ = write!(
            self.out,
            "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"{linecap}\" stroke-linejoin=\"round\"",
            style.color.to_svg_rgb(),
            style.linewidth,
        );
        push_opacity_attr(self.out, "stroke-opacity", eff_alpha);
        crate::util::push_custom_dash_attr(
            self.out,
            style.linestyle,
            style.linewidth,
            style.dash_pattern,
            style.dash_offset,
        );
        self.out.push_str("/>\n");
    }

    fn patch_line(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>) {
        let sa = (style.color.a * style.alpha).clamp(0.0, 1.0);
        if sa <= 0.0 {
            return;
        }
        let mut d = String::new();
        for seg in segs {
            append_mapped_polyline(&mut d, seg, self.mapper);
        }
        if !d.is_empty() {
            let _ = write!(
                self.out,
                "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\"",
                style.color.to_svg_rgb(),
                style.linewidth,
            );
            push_opacity_attr(self.out, "stroke-opacity", sa);
            push_dash_attr(self.out, style.linestyle, style.linewidth);
            self.out.push_str("/>\n");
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
        let (mec, mew) = match edge {
            Some((c, w)) => (Some(c), w),
            None => (None, 0.0),
        };
        push_marker(
            self.out,
            shape,
            (pos[0], pos[1]),
            MarkerStyle {
                size_pt: diam_pt,
                fill,
                edgecolor: mec,
                edgewidth: mew,
                alpha,
            },
        );
    }

    fn emit_scatter(
        &mut self,
        points: &[([f64; 2], f64, Color)],
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        _has_c_values: bool,
    ) {
        for &(pos, diam, col) in points {
            push_marker(
                self.out,
                marker,
                (pos[0], pos[1]),
                MarkerStyle {
                    size_pt: diam,
                    fill: col,
                    edgecolor,
                    edgewidth,
                    alpha,
                },
            );
        }
    }

    fn fill_between_begin(&mut self, style: &GeoFillStyle) {
        let fill_alpha = (style.color.a * style.alpha).clamp(0.0, 1.0);
        let hatch_col = resolve_hatch_color(style.color, fill_alpha, style.edgecolor, self.theme);
        self.hatch_id = ensure_geo_hatch_pattern(
            self.out,
            self.clip_id,
            self.geo_hatch_seen,
            style.hatch,
            hatch_col,
            style.alpha,
        );
    }

    fn fill_between_run(
        &mut self,
        top: &[[f64; 2]],
        bot: &[[f64; 2]],
        style: &GeoFillStyle,
    ) -> Result<(), CoreError> {
        let fill_alpha = (style.color.a * style.alpha).clamp(0.0, 1.0);
        let mut path_d = String::new();
        let _ = write!(path_d, "M {:.2} {:.2}", top[0][0], top[0][1]);
        for &[px, py] in &top[1..] {
            let _ = write!(path_d, " L {px:.2} {py:.2}");
        }
        for &[px, py] in bot.iter().rev() {
            let _ = write!(path_d, " L {px:.2} {py:.2}");
        }
        path_d.push_str(" Z");

        if let Some(pat_id) = self.hatch_id.as_deref() {
            if fill_alpha > 0.0 {
                let _ = write!(
                    self.out,
                    "<path d=\"{path_d}\" fill=\"{}\"",
                    style.color.to_svg_rgb()
                );
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
                self.out.push_str(" stroke=\"none\"/>\n");
            }
            let _ = write!(self.out, "<path d=\"{path_d}\" fill=\"url(#{pat_id})\"");
            if let Some(ec) = style.edgecolor
                && style.edgewidth > 0.0
            {
                let sa = (ec.a * style.alpha).clamp(0.0, 1.0);
                let _ = write!(
                    self.out,
                    " stroke=\"{}\" stroke-width=\"{:.2}\"",
                    ec.to_svg_rgb(),
                    style.edgewidth
                );
                push_opacity_attr(self.out, "stroke-opacity", sa);
            } else {
                self.out.push_str(" stroke=\"none\"");
            }
            self.out.push_str("/>\n");
        } else {
            let _ = write!(self.out, "<path d=\"{path_d}\"");
            if fill_alpha > 0.0 {
                let _ = write!(self.out, " fill=\"{}\"", style.color.to_svg_rgb());
                push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            } else {
                self.out.push_str(" fill=\"none\"");
            }
            if let Some(ec) = style.edgecolor
                && style.edgewidth > 0.0
            {
                let sa = (ec.a * style.alpha).clamp(0.0, 1.0);
                let _ = write!(
                    self.out,
                    " stroke=\"{}\" stroke-width=\"{:.2}\"",
                    ec.to_svg_rgb(),
                    style.edgewidth
                );
                push_opacity_attr(self.out, "stroke-opacity", sa);
            } else {
                self.out.push_str(" stroke=\"none\"");
            }
            self.out.push_str("/>\n");
        }
        Ok(())
    }

    fn hexbin_begin(&mut self) {
        self.out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }

    fn hexbin_cell(&mut self, pts: &[[f64; 2]; 6], color: Color, alpha: f32) {
        let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            return;
        }
        let rgb = color.to_svg_rgb();
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
            pts[0][0],
            pts[0][1],
            pts[1][0],
            pts[1][1],
            pts[2][0],
            pts[2][1],
            pts[3][0],
            pts[3][1],
            pts[4][0],
            pts[4][1],
            pts[5][0],
            pts[5][1],
        );
        push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        let _ = write!(self.out, " stroke=\"{rgb}\" stroke-width=\"0.35\"");
        push_opacity_attr(self.out, "stroke-opacity", fill_alpha);
        self.out.push_str("/>\n");
    }

    fn hexbin_end(&mut self) {
        self.out.push_str("</g>\n");
    }

    fn quadmesh_begin(
        &mut self,
        edgecolor: Option<Color>,
        linewidth: f64,
        _alpha: f32,
        _is_image: bool,
    ) {
        self.mesh_edge = edgecolor.map(|c| (c, linewidth));
        if self.mesh_edge.is_none() {
            self.out.push_str("<g shape-rendering=\"crispEdges\">\n");
        }
    }

    fn quadmesh_quad(&mut self, pts: &[[f64; 2]; 4], color: Color, alpha: f32) {
        let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            return;
        }
        let rgb = color.to_svg_rgb();
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
            pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1], pts[3][0], pts[3][1],
        );
        push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        if let Some((ec, lw)) = self.mesh_edge {
            let sa = (ec.a * alpha).clamp(0.0, 1.0);
            let _ = write!(
                self.out,
                " stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(self.out, "stroke-opacity", sa);
        } else {
            let _ = write!(self.out, " stroke=\"{rgb}\" stroke-width=\"0.25\"");
            push_opacity_attr(self.out, "stroke-opacity", fill_alpha);
        }
        self.out.push_str("/>\n");
    }

    fn quadmesh_end(&mut self) {
        if self.mesh_edge.is_none() {
            self.out.push_str("</g>\n");
        }
        self.mesh_edge = None;
    }

    fn geomesh_begin(&mut self, edgecolor: Option<Color>, linewidth: f64, alpha: f32) {
        self.quadmesh_begin(edgecolor, linewidth, alpha, false);
    }

    fn geomesh_ring(&mut self, pts: &[[f64; 2]], color: Color, alpha: f32) {
        let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            return;
        }
        let rgb = color.to_svg_rgb();
        let mut pts_str = String::new();
        for (i, &[sx, sy]) in pts.iter().enumerate() {
            if i > 0 {
                pts_str.push(' ');
            }
            let _ = write!(pts_str, "{sx:.2},{sy:.2}");
        }
        let _ = write!(self.out, "<polygon points=\"{pts_str}\" fill=\"{rgb}\"");
        push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        if let Some((ec, lw)) = self.mesh_edge {
            let sa = (ec.a * alpha).clamp(0.0, 1.0);
            let _ = write!(
                self.out,
                " stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(self.out, "stroke-opacity", sa);
        } else {
            let _ = write!(self.out, " stroke=\"{rgb}\" stroke-width=\"0.25\"");
            push_opacity_attr(self.out, "stroke-opacity", fill_alpha);
        }
        self.out.push_str("/>\n");
    }

    fn geomesh_end(&mut self) {
        self.quadmesh_end();
    }

    fn geo_raster(&mut self, r: GeoRasterRef<'_>) -> Result<(), CoreError> {
        crate::series2d::render_geo_raster(
            self.out,
            self.spec,
            &crate::series2d::GeoRasterParams {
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
        )
        .map_err(|e| CoreError::InvalidSpec(e.to_string()))
    }

    fn filled_contour_begin(&mut self, n_bands: usize) {
        self.band_paths = vec![String::new(); n_bands];
    }

    fn filled_contour_poly(
        &mut self,
        band_idx: usize,
        pts: &[[f64; 2]],
        _color: Color,
        _alpha: f32,
    ) {
        let path = &mut self.band_paths[band_idx];
        if !path.is_empty() {
            path.push(' ');
        }
        let _ = write!(path, "M {:.2} {:.2}", pts[0][0], pts[0][1]);
        for &[mx, my] in &pts[1..] {
            let _ = write!(path, " L {mx:.2} {my:.2}");
        }
        path.push_str(" Z");
    }

    fn filled_contour_end(&mut self, band_colors: &[Color], alpha: f32) {
        for (&col, path_d) in band_colors.iter().zip(self.band_paths.drain(..)) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                self.out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            self.out.push_str("/>\n");
        }
    }

    fn line_contour_level(
        &mut self,
        _level_idx: usize,
        segs: &[Vec<[f64; 2]>],
        style: &GeoLineStyle<'_>,
    ) {
        let stroke_alpha = (style.color.a * style.alpha).clamp(0.0, 1.0);
        if stroke_alpha <= 0.0 {
            return;
        }
        let mut path_d = String::new();
        for seg in segs {
            append_mapped_polyline(&mut path_d, seg, self.mapper);
        }
        if !path_d.is_empty() {
            let _ = write!(
                self.out,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                style.color.to_svg_rgb(),
                style.linewidth,
            );
            if style.dash_pattern.is_some() {
                self.out.push_str(" stroke-dasharray=\"4.5,3\"");
            }
            push_opacity_attr(self.out, "stroke-opacity", stroke_alpha);
            self.out.push_str("/>\n");
        }
    }

    fn tricolor_begin(&mut self, edgecolor: Option<Color>, edgewidth: f64, alpha: f32) {
        let has_edges = edgecolor.is_some_and(|ec| (ec.a * alpha) > 0.0) && edgewidth > 0.0;
        self.tricolor_edge = if has_edges {
            edgecolor.map(|c| (c, edgewidth))
        } else {
            None
        };
        if self.tricolor_edge.is_none() {
            self.out.push_str("<g shape-rendering=\"crispEdges\">\n");
        }
    }

    fn tricolor_tri(&mut self, _indices: [u32; 3], pts: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"",
            pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1],
        );
        if fill_alpha > 0.0 {
            let _ = write!(self.out, " fill=\"{}\"", color.to_svg_rgb());
            push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        } else {
            self.out.push_str(" fill=\"none\"");
        }
        if let Some((ec, ew)) = self.tricolor_edge {
            let sa = (ec.a * alpha).clamp(0.0, 1.0);
            let _ = write!(
                self.out,
                " stroke=\"{}\" stroke-width=\"{ew:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(self.out, "stroke-opacity", sa);
        }
        self.out.push_str("/>\n");
    }

    fn tricolor_end(&mut self) {
        if self.tricolor_edge.is_none() {
            self.out.push_str("</g>\n");
        }
        self.tricolor_edge = None;
    }

    fn quiver_arrow(&mut self, tail: [f64; 2], tip: [f64; 2], style: &GeoArrowStyle) {
        let eff_alpha = (style.color.a * style.alpha).clamp(0.0, 1.0);
        let dx = tip[0] - tail[0];
        let dy = tip[1] - tail[1];
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;
        let perp_x = -uy;
        let perp_y = ux;
        let hl = style.head_length.max(1.5).min(len * 0.65);
        let hw = 0.5 * style.head_width.max(1.0);
        let shaft_x = tip[0] - ux * hl;
        let shaft_y = tip[1] - uy * hl;
        let lw = style.linewidth.max(0.6);

        let _ = write!(
            self.out,
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
            tail[0],
            tail[1],
            style.color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "stroke-opacity", eff_alpha);
        self.out.push_str("/>\n");

        let bx1 = shaft_x + perp_x * hw;
        let by1 = shaft_y + perp_y * hw;
        let bx2 = shaft_x - perp_x * hw;
        let by2 = shaft_y - perp_y * hw;
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
            tip[0],
            tip[1],
            style.color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "fill-opacity", eff_alpha);
        self.out.push_str("/>\n");
    }

    fn barb_calm(
        &mut self,
        center: [f64; 2],
        radius: f64,
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        let _ = write!(
            self.out,
            "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{radius:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
            center[0],
            center[1],
            color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "stroke-opacity", eff_alpha);
        self.out.push_str("/>\n");
    }

    fn barb_segment(&mut self, a: [f64; 2], b: [f64; 2], color: Color, linewidth: f64, alpha: f32) {
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        push_geo_simple_line(
            self.out,
            (a[0], a[1]),
            (b[0], b[1]),
            color,
            linewidth,
            eff_alpha,
        );
    }

    fn barb_flag(&mut self, tri: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
            tri[0][0],
            tri[0][1],
            tri[1][0],
            tri[1][1],
            tri[2][0],
            tri[2][1],
            color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "fill-opacity", eff_alpha);
        self.out.push_str("/>\n");
    }

    fn stream_segment(
        &mut self,
        a: [f64; 2],
        b: [f64; 2],
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let sa = (color.a * alpha).clamp(0.0, 1.0);
        push_geo_simple_line(self.out, (a[0], a[1]), (b[0], b[1]), color, linewidth, sa);
    }

    fn stream_polyline(&mut self, pts: &[[f64; 2]], color: Color, linewidth: f64, alpha: f32) {
        let sa = (color.a * alpha).clamp(0.0, 1.0);
        if sa <= 0.0 || pts.len() < 2 {
            return;
        }
        let mut path_d = String::new();
        let _ = write!(path_d, "M {:.2} {:.2}", pts[0][0], pts[0][1]);
        for p in &pts[1..] {
            let _ = write!(path_d, " L {:.2} {:.2}", p[0], p[1]);
        }
        let _ = write!(
            self.out,
            "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "stroke-opacity", sa);
        self.out.push_str("/>\n");
    }

    fn stream_arrow(&mut self, tri: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let fa = (color.a * alpha).clamp(0.0, 1.0);
        if fa <= 0.0 {
            return;
        }
        let _ = write!(
            self.out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
            tri[0][0],
            tri[0][1],
            tri[1][0],
            tri[1][1],
            tri[2][0],
            tri[2][1],
            color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "fill-opacity", fa);
        self.out.push_str("/>\n");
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
        let mut d = String::new();
        for ring in rings {
            append_closed_ring(&mut d, ring, self.mapper);
        }
        if d.is_empty() {
            return;
        }
        let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
        let _ = write!(self.out, "<path d=\"{d}\"");
        if fill_alpha > 0.0 {
            let _ = write!(self.out, " fill=\"{}\"", facecolor.to_svg_rgb());
            push_opacity_attr(self.out, "fill-opacity", fill_alpha);
        } else {
            self.out.push_str(" fill=\"none\"");
        }
        if let Some(ec) = edgecolor
            && edgewidth > 0.0
        {
            let sa = (ec.a * alpha).clamp(0.0, 1.0);
            if sa > 0.0 {
                let _ = write!(
                    self.out,
                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                    ec.to_svg_rgb()
                );
                push_opacity_attr(self.out, "stroke-opacity", sa);
            }
        }
        self.out.push_str("/>\n");
    }
}

pub(super) fn render_geo_series(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
    style: (&Theme, HatchPattern, &str),
    geo_hatch_seen: &mut HashSet<String>,
) -> Result<(), SvgError> {
    let (theme, ax_hatch, clip_id) = style;
    let mut sink = SvgGeoSink::new(out, spec, mapper, theme, clip_id, geo_hatch_seen);
    try_lower_geo_series(
        spec,
        series,
        geo,
        mapper.color_norm,
        ax_hatch,
        theme,
        &mut sink,
    )?;
    Ok(())
}

pub(super) fn render_geo_patch(
    out: &mut String,
    spec: &FigureSpec,
    patch: &PatchSpec,
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
    style: (&Theme, &str),
    geo_hatch_seen: &mut HashSet<String>,
) {
    let (theme, clip_id) = style;
    let mut sink = SvgGeoSink::new(out, spec, mapper, theme, clip_id, geo_hatch_seen);
    let _ = try_lower_geo_patch(patch, geo, theme, &mut sink);
}
