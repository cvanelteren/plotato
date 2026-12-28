//! WGPU `MarkSink`: tessellates shared 2D marks into the mesh builder.

use std::f64::consts::TAU;

use super::{DataMapper2D, MeshBuilder2D, color_to_arr, resolve_cmap};
use crate::tessellate_v2::{push_circle_outline, push_polygon_ear_clip};
use crate::tessellate_v3;
use plotato_core::marks::{
    Ink, MarkSink, PROFILE_DEFAULT, Profile, Role, ShapeStyle, StrokeJoin, ViolinPair,
};
use plotato_core::{CoreError, FigureSpec};
use plotato_style::{Color, Colormap, LineStyle, MarkerShape, Theme};

pub(crate) struct MeshSink<'a, 'm> {
    pub b2: &'a mut MeshBuilder2D,
    pub mapper: &'a DataMapper2D<'m>,
    pub theme: &'a Theme,
}

impl MarkSink for MeshSink<'_, '_> {
    type S = f64;

    const PROFILE: Profile = Profile {
        hexbin_edge_width: 0.0,
        barb_lw_floor: 0.0,
        barb_lw_fallback: 0.8,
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

    fn axis_invert(&self) -> (bool, bool) {
        (self.mapper.invert_x, self.mapper.invert_y)
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_cmap(spec, name))
    }

    fn map_baseline_x(&self, v: f64) -> Option<f64> {
        self.map_x(v).or_else(|| {
            (v == 0.0).then_some(if self.mapper.invert_x {
                self.mapper.plot_box.right()
            } else {
                self.mapper.plot_box.x
            })
        })
    }

    fn map_baseline_y(&self, v: f64) -> Option<f64> {
        self.map_y(v).or_else(|| {
            (v == 0.0).then_some(if self.mapper.invert_y {
                self.mapper.plot_box.y
            } else {
                self.mapper.plot_box.bottom()
            })
        })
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
            self.b2
                .push_solid_polyline(&run, ink.width_pt, color_to_arr(ink.color, ink.alpha));
        }
    }

    fn segment(&mut self, _: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
        let col = color_to_arr(ink.color, ink.alpha);
        self.b2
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
        self.b2
            .push_marker(s, c.0, c.1, size, fill, ec, ew.unwrap_or(0.0), alpha);
    }

    fn hatched_rect(&mut self, r: [f64; 4], style: ShapeStyle) {
        let [x, y, rw, rh] = r;
        self.b2
            .push_rect(x, y, rw, rh, color_to_arr(style.fill, style.alpha));
        if !style.hatch.is_none() {
            let col = tessellate_v3::resolve_hatch_color(
                style.fill,
                style.edge_color(),
                self.theme,
                style.alpha,
            );
            tessellate_v3::push_hatch_rect(self.b2, x, y, rw, rh, style.hatch, col);
        }
        if let Some((ec, ew)) = style.edge
            && ec.a > 0.0
            && ew > 0.0
        {
            self.b2
                .push_rect_outline(x, y, rw, rh, ew, color_to_arr(ec, style.alpha));
        }
    }

    fn band(&mut self, top: &[(f64, f64)], bot: &[(f64, f64)], style: ShapeStyle) {
        if top.len() < 2 || bot.len() < 2 {
            return;
        }
        let n = top.len().min(bot.len());
        let fill_col = color_to_arr(style.fill, style.alpha);
        if fill_col[3] > 0.0 {
            for i in 0..(n - 1) {
                self.b2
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
                self.theme,
                style.alpha,
            );
            tessellate_v3::push_hatch_polygon(self.b2, &poly, style.hatch, hcol);
        }
        if let Some((ec, ew)) = style.edge {
            let edge_col = color_to_arr(ec, style.alpha);
            if ew > 0.0 && edge_col[3] > 0.0 {
                self.b2.push_solid_polyline(&top[..n], ew, edge_col);
                self.b2.push_solid_polyline(&bot[..n], ew, edge_col);
            }
        }
    }

    fn polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle, _join: StrokeJoin) {
        if pts.len() < 3 {
            return;
        }
        push_polygon_ear_clip(self.b2, pts, color_to_arr(style.fill, style.alpha));
        if !style.hatch.is_none() {
            let hcol = tessellate_v3::resolve_hatch_color(
                style.fill,
                style.edge_color(),
                self.theme,
                style.alpha,
            );
            tessellate_v3::push_hatch_polygon(self.b2, pts, style.hatch, hcol);
        }
        if let Some((ec, ew)) = style.edge
            && ew > 0.0
        {
            let mut closed = Vec::with_capacity(pts.len() + 1);
            closed.extend_from_slice(pts);
            closed.push(pts[0]);
            self.b2
                .push_solid_polyline(&closed, ew, color_to_arr(ec, style.alpha));
        }
    }

    fn convex_polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle) {
        if pts.len() < 3 {
            return;
        }
        self.b2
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
                self.b2.push_quad(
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
                    self.b2.push_solid_polyline(&outline, ew, edge_col);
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
            self.b2,
            center.0,
            center.1,
            radius,
            24,
            ink.width_pt,
            color_to_arr(ink.color, ink.alpha),
        );
    }

    fn ref_line(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, style: LineStyle) {
        self.b2.push_polyline(
            &[a, b],
            ink.width_pt,
            style,
            color_to_arr(ink.color, ink.alpha),
        );
    }
}
