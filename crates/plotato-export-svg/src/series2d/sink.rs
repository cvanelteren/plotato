//! SVG `MarkSink`: serializes shared 2D marks with the established SVG element dialect.

use std::fmt::Write as _;

use super::distributions::emit_hatched_rect;
use super::lines::render_line;
use super::push_simple_line;
use crate::hatch::{HatchRegistry, resolve_hatch_color};
use crate::markers::push_marker;
use crate::util::{DataMapper2D, push_dash_attr, push_opacity_attr};
use plotato_core::StepMode;
use plotato_core::marks::{Ink, MarkSink, Role, ShapeStyle, StrokeJoin};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};

pub(crate) struct SvgSink<'a, 'm> {
    pub out: &'a mut String,
    pub mapper: &'a DataMapper2D<'m>,
    pub theme: &'a Theme,
    pub hatches: &'a mut HatchRegistry,
    pub hatch_id: Option<String>,
}

#[inline]
fn eff(c: Color, alpha: f32) -> f32 {
    (c.a * alpha).clamp(0.0, 1.0)
}

impl SvgSink<'_, '_> {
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
                let _ = write!(
                    self.out,
                    " stroke=\"{}\" stroke-width=\"{ew:.2}\"",
                    ec.to_svg_rgb()
                );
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
        render_line(
            self.out,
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
        );
    }

    fn segment(&mut self, _: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
        let alpha = eff(ink.color, ink.alpha);
        push_simple_line(self.out, a.0, a.1, b.0, b.1, ink.color, ink.width_pt, alpha);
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
            c.0,
            c.1,
            size,
            fill,
            ec,
            ew.unwrap_or(0.0),
            alpha,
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
            r[0],
            r[1],
            r[2],
            r[3],
            style.fill,
            eff(style.fill, style.alpha),
            ec,
            ew.unwrap_or(0.0),
            style.alpha,
            pat_id.as_deref(),
        );
    }

    fn band(&mut self, top: &[(f64, f64)], bot: &[(f64, f64)], style: ShapeStyle) {
        if top.len() < 2 || bot.is_empty() {
            return;
        }
        let mut path_d = String::new();
        let _ = write!(path_d, "M {:.2} {:.2}", top[0].0, top[0].1);
        for &(px, py) in &top[1..] {
            let _ = write!(path_d, " L {px:.2} {py:.2}");
        }
        for &(px, py) in bot.iter().rev() {
            let _ = write!(path_d, " L {px:.2} {py:.2}");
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
        let mut pts_attr = String::new();
        for (idx, &(mx, my)) in pts.iter().enumerate() {
            if idx > 0 {
                pts_attr.push(' ');
            }
            let _ = write!(pts_attr, "{mx:.2},{my:.2}");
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
        let sa = eff(ink.color, ink.alpha);
        if style == LineStyle::None || ink.width_pt <= 0.0 || sa <= 0.0 {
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
        push_dash_attr(self.out, style, ink.width_pt);
        self.out.push_str("/>\n");
    }

    fn crisp_group(&mut self, open: bool) {
        if open {
            self.out.push_str("<g shape-rendering=\"crispEdges\">\n");
        } else {
            self.out.push_str("</g>\n");
        }
    }
}
