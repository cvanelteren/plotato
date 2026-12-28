//! WGPU `MarkSink`: tessellates shared 2D marks into the mesh builder.

use std::f64::consts::TAU;

use super::series_1d::{
    try_tessellate_line_decimated, try_tessellate_line_markers_instanced,
    try_tessellate_scatter_instanced,
};
use super::series_2d::{tessellate_geo_raster, tessellate_image, tessellate_quadmesh};
use super::{DataMapper2D, SceneBuilder, color_to_arr, resolve_cmap};
use crate::WgpuError;
use crate::tessellate_v2::{
    push_circle_outline, push_polygon_ear_clip, tessellate_pie, tessellate_stem,
    tessellate_streamplot,
};
use crate::tessellate_v3::{self, tessellate_tricolor, tessellate_tricontour};
use crate::text::TextLabel;
use plotato_core::marks::{
    ArrowDialect, ColoredVert, ContourFillMode, ContourLineStyle, GeoRasterMark, ImageMark, Ink,
    LineMark, MarkSink, PROFILE_DEFAULT, PieDialect, Profile, QuadMeshMark, QuiverDialect, Role,
    ScatterMark, ScatterResolved, ShapeStyle, StemDialect, StreamDialect, StreamPlotMark,
    StrokeJoin, ViolinPair, resolve_baseline_coord,
};
use plotato_core::{ColorNorm, CoreError, DisplayList, FigureSpec};
use plotato_style::{
    Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextMetricsMode,
    Theme,
};

pub(crate) struct MeshSink<'a, 'b, 'm> {
    pub sb: &'a mut SceneBuilder<'b>,
    pub mapper: &'a DataMapper2D<'m>,
    pub last_error: Option<WgpuError>,
}

impl<'a, 'b, 'm> MeshSink<'a, 'b, 'm> {
    pub(crate) fn new(sb: &'a mut SceneBuilder<'b>, mapper: &'a DataMapper2D<'m>) -> Self {
        Self {
            sb,
            mapper,
            last_error: None,
        }
    }

    pub(crate) fn take_error(&mut self) -> Result<(), WgpuError> {
        match self.last_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl MarkSink for MeshSink<'_, '_, '_> {
    type S = f64;

    const BACKEND_NAME: &'static str = "wgpu";

    const PROFILE: Profile = Profile {
        hexbin_edge_width: 0.0,
        barb_lw_floor: 0.0,
        barb_lw_fallback: 0.8,
        circle_map_perimeter: true,
        arrow_dialect: ArrowDialect::Wgpu,
        quiver_dialect: QuiverDialect::Wgpu,
        stream_dialect: StreamDialect::Wgpu,
        pie_dialect: PieDialect::Wgpu,
        stem_dialect: StemDialect::Wgpu,
        line_marker_ew_uses_patch_lw: true,
        line_marker_edge_filter_alpha: true,
        contour_fill_mode: ContourFillMode::MappedSpacePerCell,
        contour_lw_floor: 0.5,
        tricontour_lw_fallback: 0.8,
        tricontour_per_tri: true,
        tricolor_vertex_shaded: true,
        geomesh_check_fill_alpha: false,
        ..PROFILE_DEFAULT
    };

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
        crate::text::active_wgpu_text_mode().into()
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_cmap(spec, name))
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
        let pts: Vec<_> = x
            .iter()
            .zip(y)
            .map(|(&x, &y)| self.mapper.map_point(x, y))
            .collect();
        for run in pts.split(Option::is_none).filter(|r| r.len() >= 2) {
            let run: Vec<(f64, f64)> = run.iter().flatten().copied().collect();
            self.sb
                .b2
                .push_solid_polyline(&run, ink.width_pt, color_to_arr(ink.color, ink.alpha));
        }
    }

    fn segment(&mut self, _: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
        let col = color_to_arr(ink.color, ink.alpha);
        self.sb
            .b2
            .push_line_segment(a.0, a.1, b.0, b.1, ink.width_pt, col);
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
        self.sb
            .b2
            .push_marker(s, c.0, c.1, size, fill, ec, ew.unwrap_or(0.0), alpha);
    }

    fn hatched_rect(&mut self, r: [f64; 4], style: ShapeStyle) {
        let [x, y, rw, rh] = r;
        let theme = self.sb.theme;
        self.sb
            .b2
            .push_rect(x, y, rw, rh, color_to_arr(style.fill, style.alpha));
        if !style.hatch.is_none() {
            let col = tessellate_v3::resolve_hatch_color(
                style.fill,
                style.edge_color(),
                theme,
                style.alpha,
            );
            tessellate_v3::push_hatch_rect(&mut self.sb.b2, x, y, rw, rh, style.hatch, col);
        }
        if let Some((ec, ew)) = style.edge
            && ec.a > 0.0
            && ew > 0.0
        {
            self.sb
                .b2
                .push_rect_outline(x, y, rw, rh, ew, color_to_arr(ec, style.alpha));
        }
    }

    fn band(&mut self, top: &[(f64, f64)], bot: &[(f64, f64)], style: ShapeStyle) {
        if top.len() < 2 || bot.len() < 2 {
            return;
        }
        let n = top.len().min(bot.len());
        let theme = self.sb.theme;
        let fill_col = color_to_arr(style.fill, style.alpha);
        if fill_col[3] > 0.0 {
            for i in 0..(n - 1) {
                self.sb
                    .b2
                    .push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
            }
        }
        if !style.hatch.is_none() {
            let mut poly = Vec::with_capacity(2 * n);
            poly.extend_from_slice(&top[..n]);
            poly.extend(bot[..n].iter().rev().copied());
            let hcol = tessellate_v3::resolve_hatch_color(
                style.fill,
                style.edge_color(),
                theme,
                style.alpha,
            );
            tessellate_v3::push_hatch_polygon(&mut self.sb.b2, &poly, style.hatch, hcol);
        }
        if let Some((ec, ew)) = style.edge {
            let edge_col = color_to_arr(ec, style.alpha);
            if ew > 0.0 && edge_col[3] > 0.0 {
                self.sb.b2.push_solid_polyline(&top[..n], ew, edge_col);
                self.sb.b2.push_solid_polyline(&bot[..n], ew, edge_col);
            }
        }
    }

    fn polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle, _join: StrokeJoin) {
        if pts.len() < 3 {
            return;
        }
        let theme = self.sb.theme;
        push_polygon_ear_clip(&mut self.sb.b2, pts, color_to_arr(style.fill, style.alpha));
        if !style.hatch.is_none() {
            let hcol = tessellate_v3::resolve_hatch_color(
                style.fill,
                style.edge_color(),
                theme,
                style.alpha,
            );
            tessellate_v3::push_hatch_polygon(&mut self.sb.b2, pts, style.hatch, hcol);
        }
        if let Some((ec, ew)) = style.edge
            && ew > 0.0
        {
            let mut closed = Vec::with_capacity(pts.len() + 1);
            closed.extend_from_slice(pts);
            closed.push(pts[0]);
            self.sb
                .b2
                .push_solid_polyline(&closed, ew, color_to_arr(ec, style.alpha));
        }
    }

    fn convex_polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle) {
        if pts.len() < 3 {
            return;
        }
        self.sb
            .b2
            .push_convex_poly(pts, color_to_arr(style.fill, style.alpha));
    }

    fn violin_body(&mut self, pairs: &[ViolinPair<f64>], style: ShapeStyle) {
        let mut left_pts = Vec::with_capacity(pairs.len());
        let mut right_pts = Vec::with_capacity(pairs.len());
        for &(lo, hi) in pairs {
            if let (Some(lp), Some(rp)) = (lo, hi) {
                left_pts.push(lp);
                right_pts.push(rp);
            }
        }
        if left_pts.len() >= 2 {
            let fill_col = color_to_arr(style.fill, style.alpha);
            for k in 0..(left_pts.len() - 1) {
                self.sb.b2.push_quad(
                    left_pts[k],
                    right_pts[k],
                    right_pts[k + 1],
                    left_pts[k + 1],
                    fill_col,
                );
            }
            if let Some((ec, ew)) = style.edge {
                let edge_col = color_to_arr(ec, style.alpha);
                if edge_col[3] > 0.0 && ew > 0.0 {
                    let mut outline = Vec::with_capacity(left_pts.len() * 2 + 1);
                    outline.extend_from_slice(&right_pts);
                    outline.extend(left_pts.iter().rev().copied());
                    outline.push(right_pts[0]);
                    self.sb.b2.push_solid_polyline(&outline, ew, edge_col);
                }
            }
        }
    }

    fn ellipse(&mut self, center: (f64, f64), rx: f64, ry: f64, style: ShapeStyle) {
        if rx <= 0.0 || ry <= 0.0 {
            return;
        }
        const SEGS: usize = 48;
        let mut pts = Vec::with_capacity(SEGS);
        for s in 0..SEGS {
            let ang = (s as f64 / SEGS as f64) * TAU;
            let (sin_a, cos_a) = ang.sin_cos();
            pts.push((center.0 + rx * cos_a, center.1 + ry * sin_a));
        }
        self.polygon(&pts, style, StrokeJoin::Default);
    }

    fn calm_circle(&mut self, center: (f64, f64), radius: f64, ink: Ink) {
        push_circle_outline(
            &mut self.sb.b2,
            center.0,
            center.1,
            radius,
            24,
            ink.width_pt,
            color_to_arr(ink.color, ink.alpha),
        );
    }

    fn ref_line(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, style: LineStyle) {
        self.sb.b2.push_polyline(
            &[a, b],
            ink.width_pt,
            style,
            color_to_arr(ink.color, ink.alpha),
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
        self.sb.labels.push(TextLabel {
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
        });
    }

    fn arrow_shaft(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, _round_cap: bool) {
        self.sb.b2.push_line_segment(
            a.0,
            a.1,
            b.0,
            b.1,
            ink.width_pt,
            color_to_arr(ink.color, 1.0),
        );
    }

    fn arrow_head(&mut self, tip: (f64, f64), b1: (f64, f64), b2: (f64, f64), color: Color) {
        self.sb
            .b2
            .push_convex_poly(&[tip, b1, b2], color_to_arr(color, 1.0));
    }

    fn pie_wedge(
        &mut self,
        center: (f64, f64),
        radius: f64,
        a0: f64,
        a1: f64,
        _full: bool,
        fill: Color,
        alpha: f32,
        multi_slice: bool,
    ) {
        tessellate_pie(self.sb, center, radius, a0, a1, fill, alpha, multi_slice);
    }

    fn try_line_stroke_fast(&mut self, m: &LineMark<'_>) -> bool {
        try_tessellate_line_decimated(self.sb, m, self.mapper)
    }

    fn styled_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], m: &LineMark<'_>) {
        let line_col = color_to_arr(m.color, m.alpha);
        for run in runs {
            self.sb.b2.push_polyline_styled(
                run,
                m.linewidth,
                m.linestyle,
                m.dash_pattern,
                m.dash_offset,
                m.capstyle,
                line_col,
            );
        }
    }

    fn try_line_markers_fast(
        &mut self,
        m: &LineMark<'_>,
        mfc: Color,
        mec: Option<Color>,
        mew: f64,
    ) -> bool {
        try_tessellate_line_markers_instanced(self.sb, m, mfc, mec, mew, self.mapper)
    }

    fn try_scatter_fast(
        &mut self,
        m: &ScatterMark<'_>,
        resolved: &ScatterResolved,
        color_norm: &ColorNorm,
    ) -> bool {
        try_tessellate_scatter_instanced(self.sb, m, resolved, color_norm, self.mapper)
    }

    fn try_stem_markers_fast(
        &mut self,
        x: &[f64],
        y: &[f64],
        size_pt: f64,
        color: Color,
        alpha: f32,
    ) -> bool {
        tessellate_stem(self.sb, x, y, size_pt, color, alpha, self.mapper)
    }

    fn geomesh_cell(
        &mut self,
        pts: &[(f64, f64)],
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        let col = color_to_arr(fill, alpha);
        push_polygon_ear_clip(&mut self.sb.b2, pts, col);
        if let Some((ec, ew)) = edge {
            let ecol = color_to_arr(ec, alpha);
            let mut closed = Vec::with_capacity(pts.len() + 1);
            closed.extend_from_slice(pts);
            closed.push(pts[0]);
            self.sb.b2.push_solid_polyline(&closed, ew, ecol);
        }
    }

    fn vertex_colored_tris(
        &mut self,
        verts: &[Option<ColoredVert<f64>>],
        tris: &[[u32; 3]],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
    ) {
        tessellate_tricolor(&mut self.sb.b2, verts, tris, edgecolor, edgewidth, alpha);
    }

    fn contour_max_grid_dim(&self) -> Option<usize> {
        Some(if !self.sb.options.msaa { 120 } else { 220 })
    }

    fn contour_polylines(&mut self, runs: &[Vec<(f64, f64)>], ink: Ink, style: ContourLineStyle) {
        tessellate_tricontour(&mut self.sb.b2, runs, ink, style);
    }

    fn solid_polyline(&mut self, pts: &[(f64, f64)], ink: Ink) {
        self.sb
            .b2
            .push_solid_polyline(pts, ink.width_pt, color_to_arr(ink.color, ink.alpha));
    }

    fn try_streamplot_fast(
        &mut self,
        m: &StreamPlotMark<'_>,
        spec: &FigureSpec,
        color_norm: &ColorNorm,
        theme: &Theme,
    ) -> Result<bool, CoreError> {
        if let Err(err) = tessellate_streamplot(
            &mut self.sb.b2,
            spec,
            m.x,
            m.y,
            m.u,
            m.v,
            m.nrows,
            m.ncols,
            m.density,
            m.color,
            m.colormap,
            m.linewidth,
            m.arrow_size,
            m.alpha,
            m.vmin,
            m.vmax,
            m.linewidth_range,
            m.linewidth_field,
            color_norm,
            self.mapper,
            theme,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_display_list(
        &mut self,
        dl: &DisplayList,
        axes_hatch: HatchPattern,
    ) -> Result<bool, CoreError> {
        if let Err(err) =
            super::display_list::paint_display_list(self.sb, dl, self.mapper, axes_hatch)
        {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_image(
        &mut self,
        m: &ImageMark<'_>,
        _spec: &FigureSpec,
        color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = tessellate_image(
            self.sb,
            m.data,
            m.nrows,
            m.ncols,
            m.extent,
            m.colormap,
            m.vmin,
            m.vmax,
            color_norm,
            m.origin_lower,
            m.interpolation,
            m.alpha,
            self.mapper,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_geo_raster(
        &mut self,
        m: &GeoRasterMark<'_>,
        _spec: &FigureSpec,
        color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = tessellate_geo_raster(
            self.sb,
            m.values,
            m.rgba,
            m.nrows,
            m.ncols,
            m.x_bounds,
            m.y_bounds,
            m.colormap,
            m.vmin,
            m.vmax,
            color_norm,
            m.interpolation,
            m.alpha,
            m.source_crs,
            m.affine,
            self.mapper,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }

    fn draw_quadmesh(
        &mut self,
        m: &QuadMeshMark<'_>,
        _spec: &FigureSpec,
        color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        if let Err(err) = tessellate_quadmesh(
            self.sb,
            m.x_edges,
            m.y_edges,
            m.z,
            m.nrows,
            m.ncols,
            m.colormap,
            m.vmin,
            m.vmax,
            color_norm,
            m.alpha,
            m.edgecolor,
            m.linewidth,
            self.mapper,
        ) {
            self.last_error = Some(err);
        }
        Ok(true)
    }
}
