//! WGPU `GeoSink` adapter for shared geographic series and patch lowering.

use std::collections::HashSet;

use plotato_core::geo_plots::marks::{
    GeoArrowStyle, GeoCtx, GeoFillStyle, GeoLineStyle, GeoProfile, GeoRasterRef, GeoSink,
    try_lower_geo_patch, try_lower_geo_series,
};
use plotato_core::{AxesSpec, ColorNorm, CoreError, PatchSpec, SeriesSpec};
use plotato_style::{Color, HatchPattern, MarkerShape};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, GeoRasterInput, SceneBuilder, color_to_arr, tessellate_geo_raster,
};
use crate::tessellate_v3::{effective_hatch, push_hatch_polygon, resolve_hatch_color};

use super::cartesian::{push_arrow_2d, push_circle_outline, push_polygon_ear_clip};

struct WgpuGeoSink<'a, 'b> {
    sb: &'a mut SceneBuilder<'b>,
    mapper: &'a DataMapper2D<'a>,
    color_norm: &'a ColorNorm,
    mesh_edge: Option<(Color, f64)>,
    tricolor_edge: Option<([f32; 4], f64)>,
    seen_tri_edges: HashSet<(u32, u32)>,
}

impl<'a, 'b> WgpuGeoSink<'a, 'b> {
    fn new(
        sb: &'a mut SceneBuilder<'b>,
        mapper: &'a DataMapper2D<'a>,
        color_norm: &'a ColorNorm,
    ) -> Self {
        Self {
            sb,
            mapper,
            color_norm,
            mesh_edge: None,
            tricolor_edge: None,
            seen_tri_edges: HashSet::new(),
        }
    }
}

impl GeoSink for WgpuGeoSink<'_, '_> {
    const PROFILE: GeoProfile = GeoProfile::WGPU;

    fn map_proj(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        self.mapper.map_point(px, py).map(|(x, y)| [x, y])
    }

    fn geo_axis_bounds(&self) -> Option<plotato_core::geo_plots::marks::GeoAxisBounds> {
        let m = self.mapper;
        Some(plotato_core::geo_plots::marks::GeoAxisBounds::new(
            m.x_bounds, m.y_bounds, m.invert_x, m.invert_y,
        ))
    }

    fn plot_size_pt(&self) -> (f64, f64) {
        (self.mapper.plot_box.width, self.mapper.plot_box.height)
    }

    fn fast_lod(&self) -> bool {
        !self.sb.options.msaa
    }

    fn resolve_hatch(&self, series_hatch: HatchPattern, axes_hatch: HatchPattern) -> HatchPattern {
        effective_hatch(series_hatch, axes_hatch)
    }

    fn stroke_geo_polylines(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>) {
        let col = color_to_arr(style.color, style.alpha);
        if col[3] <= 0.0 {
            return;
        }
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for seg in segs {
            pts.clear();
            pts.extend(
                seg.iter()
                    .filter_map(|&[mx, my]| self.mapper.map_point(mx, my)),
            );
            if pts.len() >= 2 {
                self.sb
                    .b2
                    .push_polyline(&pts, style.linewidth, style.linestyle, col);
            }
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
        let (m_edge, m_ew) = match edge {
            Some((ec, w)) if ec.a > 0.0 => (Some(ec), w),
            _ => (None, 0.0),
        };
        self.sb.b2.push_marker(
            shape,
            (pos[0], pos[1]),
            diam_pt,
            fill,
            (m_edge, m_ew),
            alpha,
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
        if self.sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = self.sb.marker_instances.len() as u32;
            let explicit_ec = edgecolor
                .map(|ec| color_to_arr(ec, alpha))
                .filter(|arr| arr[3] > 0.0);
            let ec_arr = explicit_ec
                .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
                .unwrap_or([0.0; 4]);
            let ew = if ec_arr[3] > 0.0 {
                edgewidth as f32
            } else {
                0.0
            };
            for &(pos, diam, pt_col) in points {
                let raw_fill = color_to_arr(pt_col, alpha);
                let eff_fill = if marker.is_stroke_only()
                    && let Some(ec) = explicit_ec
                {
                    ec
                } else {
                    raw_fill
                };
                self.sb.marker_instances.push(MarkerInstance {
                    cx: pos[0] as f32,
                    cy: pos[1] as f32,
                    radius: (0.5 * diam) as f32,
                    shape_id,
                    fill_color: eff_fill,
                    edge_color: ec_arr,
                    edge_width: ew,
                });
            }
            let inst_end = self.sb.marker_instances.len() as u32;
            self.sb
                .push_marker_instances(Some(self.mapper.plot_box), inst_start, inst_end);
        } else {
            for &(pos, diam, pt_col) in points {
                self.sb.b2.push_marker(
                    marker,
                    (pos[0], pos[1]),
                    diam,
                    pt_col,
                    (edgecolor, edgewidth),
                    alpha,
                );
            }
        }
    }

    fn fill_between_run(
        &mut self,
        top: &[[f64; 2]],
        bot: &[[f64; 2]],
        style: &GeoFillStyle,
    ) -> Result<(), CoreError> {
        let fill_col = color_to_arr(style.color, style.alpha);
        if fill_col[3] > 0.0 {
            for i in 0..(top.len() - 1) {
                self.sb.b2.push_quad(
                    (top[i][0], top[i][1]),
                    (top[i + 1][0], top[i + 1][1]),
                    (bot[i + 1][0], bot[i + 1][1]),
                    (bot[i][0], bot[i][1]),
                    fill_col,
                );
            }
        }
        if !style.hatch.is_none() {
            let hatch_col =
                resolve_hatch_color(style.color, style.edgecolor, self.sb.theme, style.alpha);
            let mut poly = Vec::with_capacity(top.len() + bot.len());
            poly.extend(top.iter().map(|&[x, y]| (x, y)));
            poly.extend(bot.iter().rev().map(|&[x, y]| (x, y)));
            push_hatch_polygon(&mut self.sb.b2, &poly, style.hatch, hatch_col);
        }
        if let Some(ec) = style.edgecolor {
            let ec_arr = color_to_arr(ec, style.alpha);
            if style.edgewidth.is_finite() && style.edgewidth > 0.0 && ec_arr[3] > 0.0 {
                let mut outline = Vec::with_capacity(top.len() + bot.len() + 1);
                outline.extend(top.iter().map(|&[x, y]| (x, y)));
                outline.extend(bot.iter().rev().map(|&[x, y]| (x, y)));
                outline.push((top[0][0], top[0][1]));
                self.sb
                    .b2
                    .push_solid_polyline(&outline, style.edgewidth, ec_arr);
            }
        }
        Ok(())
    }

    fn hexbin_cell(&mut self, pts: &[[f64; 2]; 6], color: Color, alpha: f32) {
        let col = color_to_arr(color, alpha);
        if col[3] <= 0.0 {
            return;
        }
        let poly = [
            (pts[0][0], pts[0][1]),
            (pts[1][0], pts[1][1]),
            (pts[2][0], pts[2][1]),
            (pts[3][0], pts[3][1]),
            (pts[4][0], pts[4][1]),
            (pts[5][0], pts[5][1]),
        ];
        self.sb.b2.push_convex_poly(&poly, col);
    }

    fn quadmesh_begin(
        &mut self,
        edgecolor: Option<Color>,
        linewidth: f64,
        _alpha: f32,
        _is_image: bool,
    ) {
        self.mesh_edge = edgecolor.map(|c| (c, linewidth));
    }

    fn quadmesh_quad(&mut self, pts: &[[f64; 2]; 4], color: Color, alpha: f32) {
        let s00 = (pts[0][0], pts[0][1]);
        let s10 = (pts[1][0], pts[1][1]);
        let s11 = (pts[2][0], pts[2][1]);
        let s01 = (pts[3][0], pts[3][1]);
        let col = color_to_arr(color, alpha);
        self.sb.b2.push_quad(s00, s10, s11, s01, col);
        if let Some((ec, eff_lw)) = self.mesh_edge {
            let ecol = color_to_arr(ec, alpha);
            self.sb
                .b2
                .push_solid_polyline(&[s00, s10, s11, s01, s00], eff_lw, ecol);
        }
    }

    fn quadmesh_end(&mut self) {
        self.mesh_edge = None;
    }

    fn geomesh_begin(&mut self, edgecolor: Option<Color>, linewidth: f64, alpha: f32) {
        self.quadmesh_begin(edgecolor, linewidth, alpha, false);
    }

    fn geomesh_ring(&mut self, pts: &[[f64; 2]], color: Color, alpha: f32) {
        let col = color_to_arr(color, alpha);
        let mapped: Vec<(f64, f64)> = pts.iter().map(|&[x, y]| (x, y)).collect();
        push_polygon_ear_clip(&mut self.sb.b2, &mapped, col);
        if let Some((ec, eff_lw)) = self.mesh_edge {
            let ecol = color_to_arr(ec, alpha);
            let mut closed = Vec::with_capacity(mapped.len() + 1);
            closed.extend_from_slice(&mapped);
            closed.push(mapped[0]);
            self.sb.b2.push_solid_polyline(&closed, eff_lw, ecol);
        }
    }

    fn geomesh_end(&mut self) {
        self.quadmesh_end();
    }

    fn geo_raster(&mut self, r: GeoRasterRef<'_>) -> Result<(), CoreError> {
        tessellate_geo_raster(
            self.sb,
            &GeoRasterInput {
                values: r.values,
                src_rgba: r.rgba,
                nrows: r.nrows,
                ncols: r.ncols,
                x_bounds: r.x_bounds,
                y_bounds: r.y_bounds,
                colormap: r.colormap,
                vmin: r.vmin,
                vmax: r.vmax,
                color_norm: self.color_norm,
                interpolation: r.interpolation,
                alpha: r.alpha,
                source_crs: r.source_crs,
                affine: r.affine,
            },
            self.mapper,
        )
        .map_err(|e| CoreError::InvalidSpec(e.to_string()))
    }

    fn filled_contour_poly(
        &mut self,
        _band_idx: usize,
        pts: &[[f64; 2]],
        color: Color,
        alpha: f32,
    ) {
        let col = color_to_arr(color, alpha);
        if col[3] <= 0.0 {
            return;
        }
        let mut poly = [(0.0_f64, 0.0_f64); 8];
        let n = pts.len().min(8);
        for i in 0..n {
            poly[i] = (pts[i][0], pts[i][1]);
        }
        self.sb.b2.push_convex_poly(&poly[..n], col);
    }

    fn tricolor_begin(&mut self, edgecolor: Option<Color>, edgewidth: f64, alpha: f32) {
        let has_edges = edgecolor.is_some_and(|ec| (ec.a * alpha) > 0.0)
            && edgewidth.is_finite()
            && edgewidth > 0.0;
        self.tricolor_edge = if has_edges {
            edgecolor.map(|ec| (color_to_arr(ec, alpha), edgewidth))
        } else {
            None
        };
        self.seen_tri_edges.clear();
    }

    fn tricolor_tri(&mut self, indices: [u32; 3], pts: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let s0 = (pts[0][0], pts[0][1]);
        let s1 = (pts[1][0], pts[1][1]);
        let s2 = (pts[2][0], pts[2][1]);
        let col = color_to_arr(color, alpha);
        if col[3] > 0.0 {
            self.sb.b2.push_convex_poly(&[s0, s1, s2], col);
        }
        if let Some((ecol, ew)) = self.tricolor_edge
            && ecol[3] > 0.0
        {
            let [i0, i1, i2] = indices;
            for (a, b, pa, pb) in [(i0, i1, s0, s1), (i1, i2, s1, s2), (i2, i0, s2, s0)] {
                let key = if a < b { (a, b) } else { (b, a) };
                if self.seen_tri_edges.insert(key) {
                    self.sb
                        .b2
                        .push_line_segment(pa.0, pa.1, pb.0, pb.1, ew, ecol);
                }
            }
        }
    }

    fn tricolor_end(&mut self) {
        self.tricolor_edge = None;
        self.seen_tri_edges.clear();
    }

    fn quiver_arrow(&mut self, tail: [f64; 2], tip: [f64; 2], style: &GeoArrowStyle) {
        let col = color_to_arr(style.color, style.alpha);
        push_arrow_2d(
            &mut self.sb.b2,
            tail,
            tip,
            style.linewidth,
            (style.head_length, style.head_width),
            col,
        );
    }

    fn barb_calm(
        &mut self,
        center: [f64; 2],
        radius: f64,
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let col = color_to_arr(color, alpha);
        push_circle_outline(
            &mut self.sb.b2,
            center[0],
            center[1],
            radius,
            24,
            linewidth,
            col,
        );
    }

    fn barb_segment(&mut self, a: [f64; 2], b: [f64; 2], color: Color, linewidth: f64, alpha: f32) {
        let col = color_to_arr(color, alpha);
        self.sb
            .b2
            .push_line_segment(a[0], a[1], b[0], b[1], linewidth, col);
    }

    fn barb_flag(&mut self, tri: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let col = color_to_arr(color, alpha);
        self.sb.b2.push_convex_poly(
            &[
                (tri[0][0], tri[0][1]),
                (tri[1][0], tri[1][1]),
                (tri[2][0], tri[2][1]),
            ],
            col,
        );
    }

    fn stream_segment(
        &mut self,
        a: [f64; 2],
        b: [f64; 2],
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let col = color_to_arr(color, alpha);
        if col[3] > 0.0 {
            self.sb
                .b2
                .push_line_segment(a[0], a[1], b[0], b[1], linewidth, col);
        }
    }

    fn stream_polyline(&mut self, pts: &[[f64; 2]], color: Color, linewidth: f64, alpha: f32) {
        let col = color_to_arr(color, alpha);
        if col[3] > 0.0 {
            let pts_t: Vec<(f64, f64)> = pts.iter().map(|&[x, y]| (x, y)).collect();
            self.sb.b2.push_solid_polyline(&pts_t, linewidth, col);
        }
    }

    fn stream_arrow(&mut self, tri: &[[f64; 2]; 3], color: Color, alpha: f32) {
        let col = color_to_arr(color, alpha);
        if col[3] > 0.0 {
            self.sb.b2.push_convex_poly(
                &[
                    (tri[0][0], tri[0][1]),
                    (tri[1][0], tri[1][1]),
                    (tri[2][0], tri[2][1]),
                ],
                col,
            );
        }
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
        let fill_col = color_to_arr(facecolor, alpha);
        let edge_col = edgecolor
            .filter(|c| c.a > 0.0 && edgewidth > 0.0)
            .map(|c| (color_to_arr(c, alpha), edgewidth));
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for ring in rings {
            pts.clear();
            pts.extend(
                ring.iter()
                    .filter_map(|&[mx, my]| self.mapper.map_point(mx, my)),
            );
            if pts.len() >= 3 {
                if fill_col[3] > 0.0 {
                    push_polygon_ear_clip(&mut self.sb.b2, &pts, fill_col);
                }
                if let Some((ec, ew)) = edge_col {
                    pts.push(pts[0]);
                    self.sb.b2.push_solid_polyline(&pts, ew, ec);
                }
            }
        }
    }
}

pub(super) fn tessellate_geo_series(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let spec = sb.spec;
    let theme = sb.theme;
    let mut sink = WgpuGeoSink::new(sb, mapper, &ax.config.color_norm);
    try_lower_geo_series(
        spec,
        series,
        geo,
        &ax.config.color_norm,
        ax.config.hatch,
        theme,
        &mut sink,
    )
    .map_err(|e| WgpuError::Device(e.to_string()))?;
    Ok(())
}

pub(super) fn tessellate_geo_patch(
    sb: &mut SceneBuilder<'_>,
    patch: &PatchSpec,
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
) {
    let theme = sb.theme;
    let color_norm = ColorNorm::Linear;
    let mut sink = WgpuGeoSink::new(sb, mapper, &color_norm);
    let _ = try_lower_geo_patch(patch, geo, theme, &mut sink);
}
