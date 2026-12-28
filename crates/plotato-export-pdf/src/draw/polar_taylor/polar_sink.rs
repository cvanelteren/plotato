//! `PolarSink` implementation for PDF vector output.

use plotato_core::CoreError;
use plotato_core::polar_marks::{
    POLAR_PROFILE_PDF, PolarArcStyle, PolarFrame, PolarLineStyle, PolarProfile, PolarQuiverArrow,
    PolarSink, PolarWedge, PolarWedgeStyle,
};
use plotato_style::Colormap;

use super::super::prelude::*;
use super::super::primitives::{
    ColorPathBatcher, StrokePathBatcher, draw_arrowhead, draw_marker, fill_stroke_ellipse,
    fill_stroke_polygon, make_fill, push_marker_to_builder, push_polygon_to_builder,
    resolve_colormap, stroke_line, stroke_polyline,
};
use super::polar::{patch_fill_stroke, sample_polar_arc_deg};

pub(super) struct PdfPolarSink<'a, 'b> {
    surface: &'a mut Surface<'b>,
    frame: &'a PolarFrame,
    ax: &'a AxesSpec,
    theme: &'a Theme,
    band_builders: Vec<PathBuilder>,
}

impl<'a, 'b> PdfPolarSink<'a, 'b> {
    pub(super) fn new(
        surface: &'a mut Surface<'b>,
        frame: &'a PolarFrame,
        ax: &'a AxesSpec,
        theme: &'a Theme,
    ) -> Self {
        Self {
            surface,
            frame,
            ax,
            theme,
            band_builders: Vec::new(),
        }
    }
}

impl PolarSink for PdfPolarSink<'_, '_> {
    const PROFILE: PolarProfile = POLAR_PROFILE_PDF;

    fn frame(&self) -> &PolarFrame {
        self.frame
    }

    fn axes(&self) -> &AxesSpec {
        self.ax
    }

    fn theme(&self) -> &Theme {
        self.theme
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_colormap(spec, name, &self.theme.cmap_sequential))
    }

    fn stroke_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], style: PolarLineStyle<'_>) {
        let c = style.color.with_alpha(style.color.a * style.alpha);
        let dash = style.linestyle.dash_array(style.linewidth);
        for run in runs {
            if run.len() >= 2 {
                let pts: Vec<[f64; 2]> = run.iter().map(|&(x, y)| [x, y]).collect();
                stroke_polyline(self.surface, &pts, c, style.linewidth, &dash, false);
            }
        }
    }

    fn stroke_segment(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        color: Color,
        width: f64,
        alpha: f32,
    ) {
        let c = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        stroke_line(
            self.surface,
            [a.0, a.1],
            [b.0, b.1],
            c,
            width,
            &[],
            LineCap::Round,
        );
    }

    fn stroke_arc(&mut self, arc: PolarArcStyle) {
        let c = arc
            .color
            .with_alpha((arc.color.a * arc.alpha).clamp(0.0, 1.0));
        if c.a <= 0.0 {
            return;
        }
        let (cx, cy, pr) = (self.frame.cx, self.frame.cy, arc.radius_px);
        if arc.is_full_circle {
            fill_stroke_ellipse(self.surface, cx, cy, pr, pr, None, Some((c, arc.width)));
        } else if arc.is_stem_baseline {
            let (a0, a1) = (self.frame.th_lo_deg, self.frame.th_hi_deg);
            let n_seg = (((a1 - a0).abs() / 2.5).ceil() as usize).clamp(16, 180);
            let arc_pts = sample_polar_arc_deg(self.frame, a0, a1, pr, n_seg);
            stroke_polyline(self.surface, &arc_pts, c, arc.width, &[], false);
        } else {
            let steps = (((arc.sb - arc.sa).abs() / 0.08).ceil() as usize).clamp(4, 96);
            let arc_pts: Vec<[f64; 2]> = (0..=steps)
                .map(|s| {
                    let a = arc.sa + (arc.sb - arc.sa) * (s as f64 / steps as f64);
                    [cx + pr * a.cos(), cy - pr * a.sin()]
                })
                .collect();
            stroke_polyline(self.surface, &arc_pts, c, arc.width, &[], false);
        }
    }

    fn markers(
        &mut self,
        marker: MarkerShape,
        pts: &[(f64, f64, f64, Color)],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        is_scatter: bool,
    ) {
        let edge = edgecolor
            .filter(|ec| ec.a > 0.0 && (edgewidth > 0.0 || marker.is_stroke_only()))
            .map(|ec| (ec.with_alpha(ec.a * alpha), edgewidth.max(0.0)));
        if !is_scatter {
            for &(px, py, diam, col) in pts {
                draw_marker(
                    self.surface,
                    px,
                    py,
                    0.5 * diam,
                    marker,
                    col.with_alpha(col.a * alpha),
                    edge,
                );
            }
            return;
        }
        if marker.is_stroke_only() {
            let is_hv_line = matches!(marker, MarkerShape::HLine | MarkerShape::VLine);
            let mut batcher =
                StrokePathBatcher::with_capacity(if pts.len() > 16 { 256 } else { 4 });
            let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
            for &(px, py, diam, col) in pts {
                let r = 0.5 * diam;
                let fill = col.with_alpha(col.a * alpha);
                let bucket_col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
                let sw = if is_hv_line {
                    (r * 0.45).max(edge_w).max(0.8)
                } else {
                    edge.filter(|(_, w)| *w > 0.0)
                        .map(|(_, w)| w)
                        .unwrap_or(1.1)
                        .max(0.8)
                };
                push_marker_to_builder(
                    batcher.bucket_mut(bucket_col, sw),
                    px as f32,
                    py as f32,
                    r as f32,
                    marker,
                );
            }
            batcher.flush_stroke_cap(
                self.surface,
                if is_hv_line {
                    LineCap::Butt
                } else {
                    LineCap::Round
                },
            );
        } else {
            let mut batcher = ColorPathBatcher::with_capacity(if pts.len() > 16 { 256 } else { 1 });
            for &(px, py, diam, col) in pts {
                let fill = col.with_alpha(col.a * alpha);
                push_marker_to_builder(
                    batcher.bucket_mut(fill),
                    px as f32,
                    py as f32,
                    (0.5 * diam) as f32,
                    marker,
                );
            }
            batcher.flush_fill_stroke(self.surface, edge, None);
        }
    }

    fn bar_wedge(&mut self, w: PolarWedge, style: PolarWedgeStyle) {
        let (fill, stroke) =
            patch_fill_stroke(style.fill, style.edgecolor, style.edgewidth, style.alpha);
        let (th0, th1) = (w.th - w.half_w, w.th + w.half_w);
        let n_arc = (((2.0 * w.half_w).to_degrees() / 4.0).ceil() as usize).clamp(3, 32);
        let mut poly = Vec::with_capacity((n_arc + 1) * 2);
        for k in 0..=n_arc {
            let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
            if let Some((px, py)) = self.frame.map_point(a, w.r1_data) {
                poly.push([px, py]);
            }
        }
        if w.r0_data.abs() > 1e-12 {
            for k in (0..=n_arc).rev() {
                let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
                if let Some((px, py)) = self.frame.map_point(a, w.r0_data) {
                    poly.push([px, py]);
                }
            }
        } else if let Some((px, py)) = self
            .frame
            .map_point(w.th, 0.0)
            .or_else(|| self.frame.map_point(w.th, self.frame.r_origin))
        {
            poly.push([px, py]);
        }
        fill_stroke_polygon(self.surface, &poly, fill, stroke);
    }

    fn fill_between_band(
        &mut self,
        top: &[(f64, f64)],
        bot: &[(f64, f64)],
        style: PolarWedgeStyle,
    ) {
        let (fill, stroke) =
            patch_fill_stroke(style.fill, style.edgecolor, style.edgewidth, style.alpha);
        let mut poly = Vec::with_capacity(top.len() + bot.len());
        poly.extend(top.iter().map(|&(x, y)| [x, y]));
        poly.extend(bot.iter().rev().map(|&(x, y)| [x, y]));
        fill_stroke_polygon(self.surface, &poly, fill, stroke);
    }

    fn begin_contour_bands(&mut self, bands: &[(f64, f64, Color)], _alpha: f32) {
        self.band_builders = (0..bands.len()).map(|_| PathBuilder::new()).collect();
    }

    fn push_contour_band_poly(&mut self, band_idx: usize, pts: &[(f64, f64)]) {
        let arr: Vec<[f64; 2]> = pts.iter().map(|&(x, y)| [x, y]).collect();
        push_polygon_to_builder(&mut self.band_builders[band_idx], &arr);
    }

    fn finish_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32) {
        let builders = std::mem::take(&mut self.band_builders);
        for (&(_, _, col), pb) in bands.iter().zip(builders) {
            let fill_col = col.with_alpha((col.a * alpha).clamp(0.0, 1.0));
            if fill_col.a > 0.0
                && let Some(path) = pb.finish()
            {
                self.surface.set_fill(Some(make_fill(fill_col)));
                self.surface.set_stroke(None);
                self.surface.draw_path(&path);
            }
        }
    }

    fn contour_level_polylines(
        &mut self,
        runs: &[Vec<(f64, f64)>],
        color: Color,
        linewidth: f64,
        _linestyle: LineStyle,
        neg_dashed: bool,
        alpha: f32,
    ) {
        let stroke_col = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        if stroke_col.a <= 0.0 {
            return;
        }
        let dash: &[f64] = if neg_dashed { &[4.5, 3.0] } else { &[] };
        for run in runs {
            if run.len() >= 2 {
                let pts: Vec<[f64; 2]> = run.iter().map(|&(x, y)| [x, y]).collect();
                stroke_polyline(self.surface, &pts, stroke_col, linewidth, dash, false);
            }
        }
    }

    fn quiver_arrow(&mut self, arrow: PolarQuiverArrow) {
        let c = arrow
            .color
            .with_alpha((arrow.color.a * arrow.alpha).clamp(0.0, 1.0));
        let (hl, hw) = (arrow.head_length.max(1.5), arrow.head_width.max(1.0));
        if let Some(base) = draw_arrowhead(
            self.surface,
            [arrow.tail.0, arrow.tail.1],
            [arrow.tip.0, arrow.tip.1],
            c,
            hl,
            hw,
            0.65,
        ) {
            stroke_line(
                self.surface,
                [arrow.tail.0, arrow.tail.1],
                base,
                c,
                arrow.linewidth,
                &[],
                LineCap::Round,
            );
        }
    }
}
