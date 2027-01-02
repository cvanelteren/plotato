//! Thin SVG painter for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Designed to be callable from both 2D Cartesian axes (via [`paint_display_list`])
//! and 3D / plot-rect-only axes (via [`paint_display_list_in_rect`]).

use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch, resolve_hatch_color};
use crate::util::{
    DataMapper2D, SvgTextStyle, active_svg_canvas_size, push_opacity_attr, push_text,
    write_escaped_xml,
};
use base64::Engine as _;
use plotato_core::Interpolation;
use plotato_core::display_list::{
    AxisScaleTransform, DisplayList, DisplayListViewport, DisplayListVisitor, FillStyle,
    MappedRect, PathFillRule, PathSeg, PolygonRings, ResolvedRaster, ResolvedText, StrokeStyle,
    walk_display_list,
};
use plotato_layout::Rect;
use plotato_style::{HatchPattern, Theme};
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

fn deterministic_clip_id(plot_box: Rect, rx: f64, ry: f64, rw: f64, rh: f64, seq: u64) -> String {
    let mut h = DefaultHasher::new();
    plot_box.x.to_bits().hash(&mut h);
    plot_box.y.to_bits().hash(&mut h);
    rx.to_bits().hash(&mut h);
    ry.to_bits().hash(&mut h);
    rw.to_bits().hash(&mut h);
    rh.to_bits().hash(&mut h);
    seq.hash(&mut h);
    format!("dl-clip-{:012x}", h.finish() & 0xFFFF_FFFF_FFFF)
}

/// Paint a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(crate) fn paint_display_list(
    out: &mut String,
    dl: &DisplayList,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let pb = mapper.plot_box;
    let (cw, ch) = active_svg_canvas_size();
    let vp = DisplayListViewport::new(pb.x, pb.y, pb.width, pb.height, |x, y| {
        mapper.map_point(x, y).map(|(px, py)| [px, py])
    })
    .with_scales(AxisScaleTransform {
        xscale: mapper.xscale,
        yscale: mapper.yscale,
        x_bounds: mapper.x_bounds,
        y_bounds: mapper.y_bounds,
        invert_x: mapper.invert_x,
        invert_y: mapper.invert_y,
    })
    .with_canvas_bounds(0.0, 0.0, cw, ch);
    let mut painter = SvgPainter {
        out,
        plot_box: pb,
        theme,
        ax_hatch,
        hatches,
        clip_seq: 0,
    };
    walk_display_list(dl, &vp, &mut painter)
}

/// Paint a [`DisplayList`] using only a plot rect (for 3D axes or `AxesFraction` overlays).
pub(crate) fn paint_display_list_in_rect(
    out: &mut String,
    dl: &DisplayList,
    plot_box: Rect,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let vp = DisplayListViewport::plot_rect_only(
        plot_box.x,
        plot_box.y,
        plot_box.width,
        plot_box.height,
    );
    let mut painter = SvgPainter {
        out,
        plot_box,
        theme,
        ax_hatch,
        hatches,
        clip_seq: 0,
    };
    walk_display_list(dl, &vp, &mut painter)
}

fn write_stroke_attrs(out: &mut String, stroke: &StrokeStyle) {
    let eff_alpha = stroke.effective_alpha();
    let _ = write!(
        out,
        " stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"{}\" stroke-linejoin=\"{}\"",
        stroke.color.to_svg_rgb(),
        stroke.width_pt,
        stroke.cap.as_svg_str(),
        stroke.join.as_svg_str(),
    );
    push_opacity_attr(out, "stroke-opacity", eff_alpha);
    let dashes = stroke.normalized_dashes();
    if !dashes.is_empty() {
        out.push_str(" stroke-dasharray=\"");
        for (i, d) in dashes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d:.2}");
        }
        out.push('"');
    }
}

fn resolve_fill_and_hatch(
    fill: Option<&FillStyle>,
    stroke: Option<&StrokeStyle>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> (Option<(String, f32)>, Option<String>) {
    let Some(f) = fill else {
        return (None, None);
    };
    let eff_alpha = f.effective_alpha();
    if eff_alpha <= 0.0 {
        return (None, None);
    }
    let eff_hatch = resolve_hatch(f.effective_hatch(), ax_hatch);
    let hatch_id = if !eff_hatch.is_none() {
        let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
        let hcol = resolve_hatch_color(f.color, eff_alpha, edge_col, theme);
        hatches.register(eff_hatch, hcol, f.alpha)
    } else {
        None
    };
    (Some((f.color.to_svg_rgb(), eff_alpha)), hatch_id)
}

fn write_path_d_ring(d: &mut String, ring: &[[f64; 2]]) {
    if ring.len() < 3 {
        return;
    }
    let _ = write!(d, "M{:.2},{:.2}", ring[0][0], ring[0][1]);
    for &[px, py] in &ring[1..] {
        let _ = write!(d, " L{px:.2},{py:.2}");
    }
    d.push('Z');
}

struct SvgPainter<'a> {
    out: &'a mut String,
    plot_box: Rect,
    theme: &'a Theme,
    ax_hatch: HatchPattern,
    hatches: &'a mut HatchRegistry,
    clip_seq: u64,
}

impl SvgPainter<'_> {
    fn emit_filled_stroked(
        &mut self,
        fill: Option<&FillStyle>,
        stroke: Option<&StrokeStyle>,
        write_open: impl Fn(&mut String, bool),
    ) {
        let (fill_info, hatch_id) =
            resolve_fill_and_hatch(fill, stroke, self.theme, self.ax_hatch, self.hatches);
        let visible_stroke = stroke.filter(|s| s.is_visible());
        if fill_info.is_none() && visible_stroke.is_none() {
            return;
        }
        if let Some((fcol, falpha)) = fill_info {
            write_open(self.out, true);
            let _ = write!(self.out, " fill=\"{fcol}\"");
            push_opacity_attr(self.out, "fill-opacity", falpha);
            if hatch_id.is_none()
                && let Some(st) = visible_stroke
            {
                write_stroke_attrs(self.out, st);
            }
            self.out.push_str("/>\n");
            if let Some(hid) = hatch_id {
                write_open(self.out, true);
                let _ = write!(self.out, " fill=\"url(#{hid})\"");
                if let Some(st) = visible_stroke {
                    write_stroke_attrs(self.out, st);
                }
                self.out.push_str("/>\n");
            }
        } else if let Some(st) = visible_stroke {
            write_open(self.out, false);
            self.out.push_str(" fill=\"none\"");
            write_stroke_attrs(self.out, st);
            self.out.push_str("/>\n");
        }
    }
}

impl<'a> DisplayListVisitor<'a> for SvgPainter<'_> {
    type Error = SvgError;

    fn polyline(
        &mut self,
        points: &[[f64; 2]],
        stroke: &'a StrokeStyle,
        closed: bool,
    ) -> Result<(), Self::Error> {
        let mut d = String::with_capacity(points.len() * 14);
        let _ = write!(d, "M{:.2},{:.2}", points[0][0], points[0][1]);
        for &[px, py] in &points[1..] {
            let _ = write!(d, " L{px:.2},{py:.2}");
        }
        if closed {
            d.push('Z');
        }
        let _ = write!(self.out, "<path d=\"{d}\" fill=\"none\"");
        write_stroke_attrs(self.out, stroke);
        self.out.push_str("/>\n");
        Ok(())
    }

    fn polygon(
        &mut self,
        rings: PolygonRings<'_>,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let mut d = String::with_capacity(rings.exterior.len() * 14);
        write_path_d_ring(&mut d, rings.exterior);
        let has_holes = rings.has_holes();
        for hole in rings.holes() {
            d.push(' ');
            write_path_d_ring(&mut d, hole);
        }
        self.emit_filled_stroked(fill, stroke, |buf, is_fill| {
            let _ = write!(buf, "<path d=\"{d}\"");
            if is_fill && has_holes {
                buf.push_str(" fill-rule=\"evenodd\"");
            }
        });
        Ok(())
    }

    fn circle(
        &mut self,
        [pcx, pcy]: [f64; 2],
        [rx, ry]: [f64; 2],
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let is_circle = (rx - ry).abs() < 0.05;
        self.emit_filled_stroked(fill, stroke, |buf, _| {
            if is_circle {
                let _ = write!(buf, "<circle cx=\"{pcx:.2}\" cy=\"{pcy:.2}\" r=\"{rx:.2}\"");
            } else {
                let _ = write!(
                    buf,
                    "<ellipse cx=\"{pcx:.2}\" cy=\"{pcy:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\""
                );
            }
        });
        Ok(())
    }

    fn rect(
        &mut self,
        r: MappedRect,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        self.emit_filled_stroked(fill, stroke, |buf, _| {
            let _ = write!(
                buf,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                r.x, r.y, r.width, r.height
            );
        });
        Ok(())
    }

    fn path(
        &mut self,
        segments: &[PathSeg],
        fill: Option<&'a FillStyle>,
        fill_rule: PathFillRule,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        let mut d = String::with_capacity(segments.len() * 18);
        for &seg in segments {
            match seg {
                PathSeg::MoveTo([x, y]) => {
                    if !d.is_empty() {
                        d.push(' ');
                    }
                    let _ = write!(d, "M{x:.2},{y:.2}");
                }
                PathSeg::LineTo([x, y]) => {
                    let _ = write!(d, " L{x:.2},{y:.2}");
                }
                PathSeg::QuadTo([cx, cy], [x, y]) => {
                    let _ = write!(d, " Q{cx:.2},{cy:.2} {x:.2},{y:.2}");
                }
                PathSeg::CubicTo([c1x, c1y], [c2x, c2y], [x, y]) => {
                    let _ = write!(d, " C{c1x:.2},{c1y:.2} {c2x:.2},{c2y:.2} {x:.2},{y:.2}");
                }
                PathSeg::Close => d.push('Z'),
            }
        }
        if d.is_empty() {
            return Ok(());
        }
        self.emit_filled_stroked(fill, stroke, |buf, is_fill| {
            let _ = write!(buf, "<path d=\"{d}\"");
            if is_fill && fill_rule == PathFillRule::EvenOdd {
                buf.push_str(" fill-rule=\"evenodd\"");
            }
        });
        Ok(())
    }

    fn text(&mut self, t: ResolvedText<'a>) -> Result<(), Self::Error> {
        push_text(
            self.out,
            t.text,
            (t.x, t.center_y()),
            SvgTextStyle::plain(
                t.style.font_size_pt,
                t.style.font_weight(),
                t.style.effective_color(),
                t.style.ha,
                t.rotation_deg,
            )
            .with_italic(t.style.italic),
        );
        Ok(())
    }

    fn raster(&mut self, raster: ResolvedRaster<'_>) -> Result<(), Self::Error> {
        let oriented = raster.to_oriented_rgba();
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, raster.width, raster.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|e| SvgError::Encoding(e.to_string()))?;
            writer
                .write_image_data(&oriented)
                .map_err(|e| SvgError::Encoding(e.to_string()))?;
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
        let r = raster.rect;
        let _ = write!(
            self.out,
            "<image href=\"data:image/png;base64,{b64}\" x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" preserveAspectRatio=\"none\"",
            r.x, r.y, r.width, r.height
        );
        if raster.rotation_deg.abs() > 1e-6 {
            let cx = r.x + 0.5 * r.width;
            let cy = r.y + 0.5 * r.height;
            let _ = write!(
                self.out,
                " transform=\"rotate({:.2} {cx:.2} {cy:.2})\"",
                -raster.rotation_deg
            );
        }
        match raster.interpolation {
            Interpolation::Nearest => {
                self.out
                    .push_str(" image-rendering=\"pixelated\" style=\"image-rendering:pixelated\"");
            }
            Interpolation::Bilinear => {
                self.out.push_str(" style=\"image-rendering:smooth\"");
            }
        }
        self.out.push_str("/>\n");
        Ok(())
    }

    fn push_clip(&mut self, rect: Option<MappedRect>) -> Result<bool, Self::Error> {
        if let Some(r) = rect {
            self.clip_seq += 1;
            let cid =
                deterministic_clip_id(self.plot_box, r.x, r.y, r.width, r.height, self.clip_seq);
            let _ = writeln!(
                self.out,
                "<defs><clipPath id=\"{cid}\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath></defs>",
                r.x, r.y, r.width, r.height
            );
            let _ = writeln!(self.out, "<g clip-path=\"url(#{cid})\">");
        } else {
            self.out.push_str("<g>\n");
        }
        Ok(true)
    }

    fn pop_clip(&mut self) {
        self.out.push_str("</g>\n");
    }

    fn enter_group(
        &mut self,
        id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        opacity: f32,
    ) -> Result<(), Self::Error> {
        let has_opacity = opacity < 0.9999;
        if id.is_some() || has_opacity {
            self.out.push_str("<g");
            if let Some(gid) = id {
                self.out.push_str(" data-dl-group=\"");
                write_escaped_xml(self.out, gid);
                self.out.push('"');
            }
            if has_opacity {
                push_opacity_attr(self.out, "opacity", opacity);
            }
            self.out.push_str(">\n");
        }
        Ok(())
    }

    fn leave_group(
        &mut self,
        id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        opacity: f32,
    ) -> Result<(), Self::Error> {
        if id.is_some() || opacity < 0.9999 {
            self.out.push_str("</g>\n");
        }
        Ok(())
    }
}
