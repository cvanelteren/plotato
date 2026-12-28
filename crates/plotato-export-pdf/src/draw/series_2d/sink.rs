//! PDF `MarkSink`: paints shared 2D marks onto a krilla surface.

use super::super::prelude::*;
use super::super::primitives::*;
use super::DataMapper2D;
use plotato_core::marks::{
    Ink, MarkSink, PROFILE_DEFAULT, Profile, Role, ShapeStyle, StrokeJoin, ViolinPair,
};
use plotato_core::{CoreError, FigureSpec};
use plotato_style::Colormap;

pub(in super::super) struct PdfSink<'a, 's, 'm> {
    pub surface: &'a mut Surface<'s>,
    pub mapper: &'a DataMapper2D<'m>,
    pub theme: &'a Theme,
}

#[inline]
fn eff(c: Color, alpha: f32) -> Color {
    c.with_alpha(c.a * alpha)
}

impl MarkSink for PdfSink<'_, '_, '_> {
    type S = f64;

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

    fn axis_invert(&self) -> (bool, bool) {
        (self.mapper.invert_x, self.mapper.invert_y)
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_colormap(spec, name, &self.theme.cmap_sequential))
    }

    fn map_baseline_x(&self, v: f64) -> Option<f64> {
        self.mapper.map_x(v).or_else(|| {
            (v == 0.0).then_some(if self.mapper.invert_x {
                self.mapper.plot_box.right()
            } else {
                self.mapper.plot_box.x
            })
        })
    }

    fn map_baseline_y(&self, v: f64) -> Option<f64> {
        self.mapper.map_y(v).or_else(|| {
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
            a.0,
            a.1,
            b.0,
            b.1,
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
        if style == LineStyle::None || ink.width_pt <= 0.0 {
            return;
        }
        let dash = style.dash_array(ink.width_pt);
        stroke_line(
            self.surface,
            a.0,
            a.1,
            b.0,
            b.1,
            eff(ink.color, ink.alpha),
            ink.width_pt,
            &dash,
            LineCap::Butt,
        );
    }
}
