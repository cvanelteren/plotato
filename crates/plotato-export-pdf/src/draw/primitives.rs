//! Shared PDF paint, path, clipping, marker, hatch, and dense scatter rasterization primitives.

use super::prelude::*;

// ---------------------------------------------------------------------------
// Paint, Path & Balanced Clip Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn to_rgb_opacity(c: Color) -> (rgb::Color, NormalizedF32) {
    let [r, g, b, _] = c.to_rgba8();
    let clamped = if c.a.is_finite() {
        plotato_core::render_math::effective_alpha(f64::from(c.a), 1.0) as f32
    } else {
        c.a.clamp(0.0, 1.0)
    };
    let op = NormalizedF32::new(clamped).unwrap_or(NormalizedF32::ONE);
    (rgb::Color::new(r, g, b), op)
}

#[inline]
pub(super) fn make_fill(c: Color) -> Fill {
    let (rgb_c, opacity) = to_rgb_opacity(c);
    Fill {
        paint: rgb_c.into(),
        opacity,
        rule: FillRule::NonZero,
    }
}

pub(super) fn make_stroke(
    c: Color,
    width: f64,
    dash: &[f64],
    cap: LineCap,
    join: LineJoin,
) -> Option<Stroke> {
    make_stroke_with_offset(c, width, dash, 0.0, cap, join)
}

pub(super) fn make_stroke_with_offset(
    c: Color,
    width: f64,
    dash: &[f64],
    dash_offset: f64,
    cap: LineCap,
    join: LineJoin,
) -> Option<Stroke> {
    if c.a <= 0.0 || !width.is_finite() || width <= 0.0 {
        return None;
    }
    let (rgb_c, opacity) = to_rgb_opacity(c);
    let dash_arr: Vec<f32> = dash
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v as f32)
        .collect();
    let offset = if dash_offset.is_finite() {
        dash_offset as f32
    } else {
        0.0
    };
    let stroke_dash = if dash_arr.is_empty() {
        None
    } else {
        Some(StrokeDash {
            array: dash_arr,
            offset,
        })
    };
    Some(Stroke {
        paint: rgb_c.into(),
        width: width as f32,
        miter_limit: 10.0,
        line_cap: cap,
        line_join: join,
        opacity,
        dash: stroke_dash,
    })
}

#[inline]
pub(super) fn to_krilla_cap(cap: plotato_style::LineCap) -> LineCap {
    match cap {
        plotato_style::LineCap::Butt => LineCap::Butt,
        plotato_style::LineCap::Round => LineCap::Round,
        plotato_style::LineCap::Square => LineCap::Square,
    }
}

pub(super) fn resolve_line_dash_and_cap(
    linestyle: LineStyle,
    linewidth: f64,
    dash_pattern: Option<&[f64]>,
    capstyle: Option<plotato_style::LineCap>,
) -> (Vec<f64>, LineCap) {
    let (dash, _) =
        plotato_core::render_math::resolve_dashes_pt(linestyle, linewidth, dash_pattern);
    let cap = capstyle.map(to_krilla_cap).unwrap_or_else(|| {
        if dash.is_empty() {
            LineCap::Round
        } else {
            LineCap::Butt
        }
    });
    (dash, cap)
}

pub(super) fn krect(r: Rect) -> Option<KRect> {
    if !r.x.is_finite()
        || !r.y.is_finite()
        || !r.width.is_finite()
        || !r.height.is_finite()
        || r.width <= 0.0
        || r.height <= 0.0
    {
        return None;
    }
    KRect::from_xywh(r.x as f32, r.y as f32, r.width as f32, r.height as f32)
}

pub(super) fn fill_rect(surface: &mut Surface<'_>, r: Rect, color: Color) {
    if color.a <= 0.0 {
        return;
    }
    let Some(kr) = krect(r) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.push_rect(kr);
    if let Some(path) = pb.finish() {
        surface.set_fill(Some(make_fill(color)));
        surface.set_stroke(None);
        surface.draw_path(&path);
    }
}

pub(super) fn fill_stroke_rect(
    surface: &mut Surface<'_>,
    r: Rect,
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    let Some(kr) = krect(r) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.push_rect(kr);
    let Some(path) = pb.finish() else {
        return;
    };
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Butt, LineJoin::Miter));
    if f.is_none() && s.is_none() {
        return;
    }
    surface.set_fill(f);
    surface.set_stroke(s);
    surface.draw_path(&path);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stroke_line(
    surface: &mut Surface<'_>,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    color: Color,
    width: f64,
    dash: &[f64],
    cap: LineCap,
) {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let Some(stroke) = make_stroke(color, width, dash, cap, LineJoin::Miter) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.move_to(x0 as f32, y0 as f32);
    pb.line_to(x1 as f32, y1 as f32);
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) fn stroke_polyline(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    color: Color,
    width: f64,
    dash: &[f64],
    closed: bool,
) {
    let cap = if dash.is_empty() {
        LineCap::Round
    } else {
        LineCap::Butt
    };
    stroke_polyline_styled(surface, pts, color, width, dash, 0.0, cap, closed);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stroke_polyline_styled(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    color: Color,
    width: f64,
    dash: &[f64],
    dash_offset: f64,
    cap: LineCap,
    closed: bool,
) {
    if pts.len() < 2 {
        return;
    }
    let Some(stroke) =
        make_stroke_with_offset(color, width, dash, dash_offset, cap, LineJoin::Round)
    else {
        return;
    };
    let mut pb = PathBuilder::new();
    let mut started = false;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if !started {
            pb.move_to(p[0] as f32, p[1] as f32);
            started = true;
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
    }
    if !started {
        return;
    }
    if closed {
        pb.close();
    }
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) fn build_polygon_path(pts: &[[f64; 2]]) -> Option<Path> {
    if pts.len() < 3 {
        return None;
    }
    let mut pb = PathBuilder::new();
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(p[0] as f32, p[1] as f32);
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if count < 3 {
        return None;
    }
    pb.close();
    pb.finish()
}

#[inline]
pub(super) fn push_polygon_to_builder(pb: &mut PathBuilder, pts: &[[f64; 2]]) {
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(p[0] as f32, p[1] as f32);
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if count >= 3 {
        pb.close();
    }
}

/// Color-bucketed vector path batcher for high-density PDF primitives (scatter, quadmesh, contours).
/// Groups identically colored shapes into a single `krilla::Path` to collapse tens of thousands of
/// PDF draw calls and graphics-state transitions into at most ~256 calls without losing vector fidelity.
pub(super) struct ColorPathBatcher {
    index: std::collections::HashMap<[u8; 4], usize>,
    buckets: Vec<(Color, PathBuilder)>,
}

impl ColorPathBatcher {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            index: std::collections::HashMap::with_capacity(cap),
            buckets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(super) fn bucket_mut(&mut self, color: Color) -> &mut PathBuilder {
        let key = color.to_rgba8();
        let idx = *self.index.entry(key).or_insert_with(|| {
            let idx = self.buckets.len();
            self.buckets.push((color, PathBuilder::new()));
            idx
        });
        &mut self.buckets[idx].1
    }

    pub(super) fn flush_fill_stroke(
        self,
        surface: &mut Surface<'_>,
        edge: Option<(Color, f64)>,
        seam_stroke_width: Option<f64>,
    ) {
        let fixed_stroke =
            edge.and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
        for (color, pb) in self.buckets {
            if let Some(path) = pb.finish() {
                let f = (color.a > 0.0).then(|| make_fill(color));
                let s = if let Some(sw) = seam_stroke_width {
                    make_stroke(color, sw, &[], LineCap::Round, LineJoin::Round)
                } else {
                    fixed_stroke.clone()
                };
                if f.is_none() && s.is_none() {
                    continue;
                }
                surface.set_fill(f);
                surface.set_stroke(s);
                surface.draw_path(&path);
            }
        }
    }
}

/// Groups stroke-only paths by `(color, quantized_width)` so mixed-size scatter markers
/// (e.g. `s=[36, 1600]` with `HLine`/`VLine`) each stroke with their own width while
/// uniform-size series still collapse into a single PDF draw call per color.
pub(super) struct StrokePathBatcher {
    index: std::collections::HashMap<([u8; 4], u32), usize>,
    buckets: Vec<(Color, f64, PathBuilder)>,
}

impl StrokePathBatcher {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            index: std::collections::HashMap::with_capacity(cap),
            buckets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(super) fn bucket_mut(&mut self, color: Color, width: f64) -> &mut PathBuilder {
        let w_q = (width.max(0.0) * 100.0).round() as u32;
        let key = (color.to_rgba8(), w_q);
        let idx = *self.index.entry(key).or_insert_with(|| {
            let idx = self.buckets.len();
            self.buckets
                .push((color, (w_q as f64) * 0.01, PathBuilder::new()));
            idx
        });
        &mut self.buckets[idx].2
    }

    pub(super) fn flush_stroke_cap(self, surface: &mut Surface<'_>, cap: LineCap) {
        for (color, width, pb) in self.buckets {
            if let Some(path) = pb.finish()
                && let Some(s) = make_stroke(color, width, &[], cap, LineJoin::Round)
            {
                surface.set_fill(None);
                surface.set_stroke(Some(s));
                surface.draw_path(&path);
            }
        }
    }
}

/// Above this point count, scatter layers are rasterized at high DPI inside the PDF while all
/// axes, spines, ticks, labels, legends, and colorbars stay 100% lossless vector — eliminating
/// multi-megabyte PDF path streams and keeping 50k+ scatter export in line with SVG/WGPU (~20 ms).
pub(super) const PDF_SCATTER_RASTER_THRESHOLD: usize = 3_000;

#[inline]
pub(super) fn blend_premul_pixel(
    buf: &mut [u8],
    idx: usize,
    sr: u32,
    sg: u32,
    sb: u32,
    sa: u32,
    cov: u32,
) {
    let a = (sa * cov + 127) / 255;
    if a == 0 {
        return;
    }
    if a >= 255 {
        buf[idx] = sr as u8;
        buf[idx + 1] = sg as u8;
        buf[idx + 2] = sb as u8;
        buf[idx + 3] = 255;
        return;
    }
    let inv = 255 - a;
    buf[idx] = ((sr * a + buf[idx] as u32 * inv + 127) / 255) as u8;
    buf[idx + 1] = ((sg * a + buf[idx + 1] as u32 * inv + 127) / 255) as u8;
    buf[idx + 2] = ((sb * a + buf[idx + 2] as u32 * inv + 127) / 255) as u8;
    buf[idx + 3] = (a + (buf[idx + 3] as u32 * inv + 127) / 255).min(255) as u8;
}

/// Rasterize dense scatter markers into a crisp 240 DPI RGBA layer and embed inside `plot_box`.
pub(super) fn rasterize_dense_scatter_to_pdf<I>(
    surface: &mut Surface<'_>,
    plot_box: Rect,
    shape: MarkerShape,
    edge: Option<(Color, f64)>,
    points: I,
) where
    I: IntoIterator<Item = (f64, f64, f64, Color)>,
{
    if shape == MarkerShape::None || plot_box.width <= 0.0 || plot_box.height <= 0.0 {
        return;
    }
    let scale = (240.0 / 72.0_f64).min(1536.0 / plot_box.width.max(plot_box.height).max(1.0));
    let w = (plot_box.width * scale).ceil().clamp(1.0, 2048.0) as usize;
    let h = (plot_box.height * scale).ceil().clamp(1.0, 2048.0) as usize;
    let sx = w as f64 / plot_box.width;
    let sy = h as f64 / plot_box.height;
    let s_avg = 0.5 * (sx + sy);

    let mut buf = vec![0_u8; w * h * 4];
    let edge_rgba = edge.map(|(ec, ew)| {
        let [er, eg, eb, ea] = ec.to_rgba8();
        let ew_px = if ew > 0.0 {
            (ew * s_avg).max(0.75) as f32
        } else {
            0.0
        };
        (er as u32, eg as u32, eb as u32, ea as u32, ew_px)
    });

    let mut any_drawn = false;
    for (cx, cy, r_pt, fill) in points {
        let [fr, fg, fb, fa] = fill.to_rgba8();
        if fa == 0 && edge_rgba.is_none() {
            continue;
        }
        let px = ((cx - plot_box.x) * sx) as f32;
        let py = ((cy - plot_box.y) * sy) as f32;
        let rp = (r_pt * s_avg).max(0.5) as f32;
        let min_stroke_half = 0.5 * (rp * 0.45).max((0.8 * s_avg) as f32);
        let pad = rp.max(min_stroke_half) + edge_rgba.map(|e| e.4).unwrap_or(0.0) + 1.5;

        let x0 = ((px - pad).floor() as isize).max(0) as usize;
        let x1 = ((px + pad).ceil() as isize).min((w - 1) as isize);
        let y0 = ((py - pad).floor() as isize).max(0) as usize;
        let y1 = ((py + pad).ceil() as isize).min((h - 1) as isize);
        if x1 < x0 as isize || y1 < y0 as isize {
            continue;
        }
        let x1 = x1 as usize;
        let y1 = y1 as usize;
        any_drawn = true;

        let fr = fr as u32;
        let fg = fg as u32;
        let fb = fb as u32;
        let fa = fa as u32;

        match shape {
            MarkerShape::Circle
            | MarkerShape::Hexagon
            | MarkerShape::Star
            | MarkerShape::Pentagon
            | MarkerShape::Octagon => {
                let r_in = (rp - 0.5).max(0.0);
                let r_out = rp + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                let edge_in = edge_rgba.map(|e| (rp - e.4).max(0.0));
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let idx = (row + ix) * 4;
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        if let (Some((er, eg, eb, ea, _)), Some(ein)) = (edge_rgba, edge_in)
                            && d2 >= ein * ein
                        {
                            blend_premul_pixel(&mut buf, idx, er, eg, eb, ea, cov);
                        } else {
                            blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                        }
                    }
                }
            }
            MarkerShape::Square => {
                let r_out = rp + 0.5;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    if dy > r_out {
                        continue;
                    }
                    let cov_y = (r_out - dy).clamp(0.0, 1.0);
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        if dx > r_out {
                            continue;
                        }
                        let cov = (cov_y.min((r_out - dx).clamp(0.0, 1.0)) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Diamond => {
                let r_out = rp + 0.7;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        let d = dx + dy;
                        if d > r_out {
                            continue;
                        }
                        let cov = ((r_out - d).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::TriangleUp | MarkerShape::TriangleDown => {
                let flip = if shape == MarkerShape::TriangleDown {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py) * flip;
                    if dy < -rp || dy > 0.5 * rp {
                        continue;
                    }
                    let half_w = (dy + rp) * 0.577_350_3;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        if dx > half_w + 0.5 {
                            continue;
                        }
                        let cov = ((half_w + 0.5 - dx).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Plus | MarkerShape::Cross => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let hit = if shape == MarkerShape::Plus {
                            (dx.abs() <= rp && dy.abs() <= half_t)
                                || (dy.abs() <= rp && dx.abs() <= half_t)
                        } else {
                            let u = (dx + dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let v = (dx - dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let d = rp * 0.95;
                            (u.abs() <= d && v.abs() <= half_t)
                                || (v.abs() <= d && u.abs() <= half_t)
                        };
                        if hit {
                            let idx = (row + ix) * 4;
                            blend_premul_pixel(&mut buf, idx, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::HLine | MarkerShape::VLine => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let edge_w_px = edge_rgba.map(|e| e.4).unwrap_or(0.0);
                let stroke_w_px = (rp * 0.45).max(edge_w_px).max((0.8 * s_avg) as f32);
                let half_t = 0.5 * stroke_w_px;
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let hit = if shape == MarkerShape::HLine {
                            dx.abs() <= rp && dy.abs() <= half_t
                        } else {
                            dy.abs() <= rp && dx.abs() <= half_t
                        };
                        if hit {
                            let idx = (row + ix) * 4;
                            blend_premul_pixel(&mut buf, idx, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::HalfCircleLeft => {
                let r_in = (rp - 0.5).max(0.0);
                let r_out = rp + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                let edge_in = edge_rgba.map(|e| (rp - e.4).max(0.0));
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let idx = (row + ix) * 4;
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        if let (Some((er, eg, eb, ea, _)), Some(ein)) = (edge_rgba, edge_in)
                            && d2 >= ein * ein
                        {
                            blend_premul_pixel(&mut buf, idx, er, eg, eb, ea, cov);
                        } else if dx <= 0.0 {
                            blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                        }
                    }
                }
            }
            MarkerShape::TriangleLeft | MarkerShape::TriangleRight => {
                let flip = if shape == MarkerShape::TriangleLeft {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px) * flip;
                        if dx < -0.5 * rp || dx > rp {
                            continue;
                        }
                        let half_h = (rp - dx) * 0.577_350_3;
                        if dy > half_h + 0.5 {
                            continue;
                        }
                        let cov = ((half_h + 0.5 - dy).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::XFilled | MarkerShape::PlusFilled => {
                let half_t = if shape == MarkerShape::PlusFilled {
                    rp / 3.0
                } else {
                    rp * 0.353_553_4
                };
                let ew = edge_rgba.map(|e| e.4).unwrap_or(0.0);
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let (ax, ay) = if shape == MarkerShape::PlusFilled {
                            (dx.abs(), dy.abs())
                        } else {
                            let u = (dx + dy) * std::f32::consts::FRAC_1_SQRT_2;
                            let v = (dx - dy) * std::f32::consts::FRAC_1_SQRT_2;
                            (u.abs(), v.abs())
                        };
                        let in_shape = (ax <= rp && ay <= half_t) || (ay <= rp && ax <= half_t);
                        if !in_shape {
                            continue;
                        }
                        let idx = (row + ix) * 4;
                        let on_edge = ew > 0.0
                            && !((ax <= (rp - ew).max(0.0) && ay <= (half_t - ew).max(0.0))
                                || (ay <= (rp - ew).max(0.0) && ax <= (half_t - ew).max(0.0)));
                        if let Some((er, eg, eb, ea, _)) = edge_rgba
                            && on_edge
                        {
                            blend_premul_pixel(&mut buf, idx, er, eg, eb, ea, 255);
                        } else {
                            blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, 255);
                        }
                    }
                }
            }
            MarkerShape::Point => {
                let rp_sm = (rp * 0.45).max(0.5);
                let r_in = (rp_sm - 0.5).max(0.0);
                let r_out = rp_sm + 0.5;
                let r_in_sq = r_in * r_in;
                let r_out_sq = r_out * r_out;
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let dy2 = dy * dy;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let d2 = dx * dx + dy2;
                        if d2 > r_out_sq {
                            continue;
                        }
                        let cov = if d2 <= r_in_sq {
                            255
                        } else {
                            ((r_out - d2.sqrt()).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
                        };
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::Pixel => {
                let r_out = (rp * 0.35).max(0.5) + 0.5;
                for iy in y0..=y1 {
                    let dy = ((iy as f32 + 0.5) - py).abs();
                    if dy > r_out {
                        continue;
                    }
                    let cov_y = (r_out - dy).clamp(0.0, 1.0);
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = ((ix as f32 + 0.5) - px).abs();
                        if dx > r_out {
                            continue;
                        }
                        let cov = (cov_y.min((r_out - dx).clamp(0.0, 1.0)) * 255.0 + 0.5) as u32;
                        let idx = (row + ix) * 4;
                        blend_premul_pixel(&mut buf, idx, fr, fg, fb, fa, cov);
                    }
                }
            }
            MarkerShape::TriDown
            | MarkerShape::TriUp
            | MarkerShape::TriLeft
            | MarkerShape::TriRight => {
                let (sr, sg, sb, sa) = edge_rgba
                    .filter(|e| e.3 > 0)
                    .map(|(er, eg, eb, ea, _)| (er, eg, eb, ea))
                    .unwrap_or((fr, fg, fb, fa));
                let half_t = edge_rgba
                    .map(|e| 0.5 * e.4)
                    .unwrap_or((0.55 * s_avg) as f32)
                    .max(0.6);
                let s = rp * 0.866_025_4;
                let h = rp * 0.5;
                let prongs: [(f32, f32); 3] = match shape {
                    MarkerShape::TriDown => [(0.0, rp), (s, -h), (-s, -h)],
                    MarkerShape::TriUp => [(0.0, -rp), (s, h), (-s, h)],
                    MarkerShape::TriLeft => [(-rp, 0.0), (h, -s), (h, s)],
                    MarkerShape::TriRight => [(rp, 0.0), (-h, -s), (-h, s)],
                    _ => unreachable!(),
                };
                for iy in y0..=y1 {
                    let dy = (iy as f32 + 0.5) - py;
                    let row = iy * w;
                    for ix in x0..=x1 {
                        let dx = (ix as f32 + 0.5) - px;
                        let hit = prongs.iter().any(|&(vx, vy)| {
                            let len2 = (vx * vx + vy * vy).max(1e-6);
                            let t = ((dx * vx + dy * vy) / len2).clamp(0.0, 1.0);
                            let ex = dx - t * vx;
                            let ey = dy - t * vy;
                            ex * ex + ey * ey <= half_t * half_t
                        });
                        if hit {
                            let idx = (row + ix) * 4;
                            blend_premul_pixel(&mut buf, idx, sr, sg, sb, sa, 255);
                        }
                    }
                }
            }
            MarkerShape::None => {}
        }
    }

    if !any_drawn {
        return;
    }

    // Un-premultiply to straight RGBA8 for krilla::image::Image::from_rgba8
    for px in buf.as_chunks_mut::<4>().0 {
        let a = px[3] as u32;
        if a > 0 && a < 255 {
            let half = a / 2;
            px[0] = ((px[0] as u32 * 255 + half) / a).min(255) as u8;
            px[1] = ((px[1] as u32 * 255 + half) / a).min(255) as u8;
            px[2] = ((px[2] as u32 * 255 + half) / a).min(255) as u8;
        }
    }

    if let Some(dest_size) = Size::from_wh(plot_box.width as f32, plot_box.height as f32) {
        let img = Image::from_rgba8(buf, w as u32, h as u32);
        surface.push_transform(&Transform::from_translate(
            plot_box.x as f32,
            plot_box.y as f32,
        ));
        surface.draw_image(img, dest_size);
        surface.pop();
    }
}

#[inline]
pub(super) fn push_marker_to_builder(
    pb: &mut PathBuilder,
    x: f32,
    y: f32,
    r: f32,
    shape: MarkerShape,
) {
    match shape {
        MarkerShape::None => {}
        MarkerShape::Plus => {
            pb.move_to(x - r, y);
            pb.line_to(x + r, y);
            pb.move_to(x, y - r);
            pb.line_to(x, y + r);
        }
        MarkerShape::Cross => {
            let d = r * 0.72;
            pb.move_to(x - d, y - d);
            pb.line_to(x + d, y + d);
            pb.move_to(x - d, y + d);
            pb.line_to(x + d, y - d);
        }
        MarkerShape::Circle => push_circle_path(pb, x, y, r),
        MarkerShape::Square => {
            if let Some(kr) = KRect::from_xywh(x - r, y - r, 2.0 * r, 2.0 * r) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::TriangleUp => {
            let dx = r * 0.866_025_4;
            let dy = r * 0.5;
            pb.move_to(x, y - r);
            pb.line_to(x + dx, y + dy);
            pb.line_to(x - dx, y + dy);
            pb.close();
        }
        MarkerShape::TriangleDown => {
            let dx = r * 0.866_025_4;
            let dy = r * 0.5;
            pb.move_to(x, y + r);
            pb.line_to(x + dx, y - dy);
            pb.line_to(x - dx, y - dy);
            pb.close();
        }
        MarkerShape::Diamond => {
            let verts = plotato_core::render_math::diamond_vertices(
                f64::from(x),
                f64::from(y),
                f64::from(r),
            );
            pb.move_to(verts[0][0] as f32, verts[0][1] as f32);
            pb.line_to(verts[1][0] as f32, verts[1][1] as f32);
            pb.line_to(verts[2][0] as f32, verts[2][1] as f32);
            pb.line_to(verts[3][0] as f32, verts[3][1] as f32);
            pb.close();
        }
        MarkerShape::Star => {
            let outer = r * 1.15;
            let inner = outer * 0.42;
            for k in 0..10 {
                let rad = if k % 2 == 0 { outer } else { inner };
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::PI / 5.0;
                let px = x + rad * ang.cos();
                let py = y + rad * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Hexagon => {
            for k in 0..6 {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_3;
                let px = x + r * ang.cos();
                let py = y + r * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::HalfCircleLeft => push_half_circle_left_path(pb, x, y, r),
        MarkerShape::HLine => {
            pb.move_to(x - r, y);
            pb.line_to(x + r, y);
        }
        MarkerShape::VLine => {
            pb.move_to(x, y - r);
            pb.line_to(x, y + r);
        }
        MarkerShape::XFilled => {
            let h = r * 0.5;
            let pts = [
                (x - h, y - r),
                (x, y - h),
                (x + h, y - r),
                (x + r, y - h),
                (x + h, y),
                (x + r, y + h),
                (x + h, y + r),
                (x, y + h),
                (x - h, y + r),
                (x - r, y + h),
                (x - h, y),
                (x - r, y - h),
            ];
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
        }
        MarkerShape::PlusFilled => {
            let t = r / 3.0;
            let pts = [
                (x - t, y - r),
                (x + t, y - r),
                (x + t, y - t),
                (x + r, y - t),
                (x + r, y + t),
                (x + t, y + t),
                (x + t, y + r),
                (x - t, y + r),
                (x - t, y + t),
                (x - r, y + t),
                (x - r, y - t),
                (x - t, y - t),
            ];
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
        }
        MarkerShape::TriangleRight => {
            let rt = r * 1.15;
            let dy = rt * 0.866_025_4;
            let dx = rt * 0.55;
            pb.move_to(x + rt, y);
            pb.line_to(x - dx, y + dy);
            pb.line_to(x - dx, y - dy);
            pb.close();
        }
        MarkerShape::TriangleLeft => {
            let rt = r * 1.15;
            let dy = rt * 0.866_025_4;
            let dx = rt * 0.55;
            pb.move_to(x - rt, y);
            pb.line_to(x + dx, y - dy);
            pb.line_to(x + dx, y + dy);
            pb.close();
        }
        MarkerShape::Pentagon => {
            let rp = r * 1.1;
            for k in 0..5 {
                let ang =
                    -std::f32::consts::FRAC_PI_2 + (k as f32) * (2.0 * std::f32::consts::PI / 5.0);
                let px = x + rp * ang.cos();
                let py = y + rp * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Octagon => {
            let ro = r * 1.05;
            for k in 0..8 {
                let ang = std::f32::consts::FRAC_PI_8 + (k as f32) * std::f32::consts::FRAC_PI_4;
                let px = x + ro * ang.cos();
                let py = y + ro * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Point => push_circle_path(pb, x, y, r * 0.45),
        MarkerShape::Pixel => {
            let h = r * 0.35;
            if let Some(kr) = KRect::from_xywh(x - h, y - h, 2.0 * h, 2.0 * h) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::TriDown => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x, y + r);
            pb.move_to(x, y);
            pb.line_to(x + s, y - h);
            pb.move_to(x, y);
            pb.line_to(x - s, y - h);
        }
        MarkerShape::TriUp => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x, y - r);
            pb.move_to(x, y);
            pb.line_to(x + s, y + h);
            pb.move_to(x, y);
            pb.line_to(x - s, y + h);
        }
        MarkerShape::TriLeft => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x - r, y);
            pb.move_to(x, y);
            pb.line_to(x + h, y - s);
            pb.move_to(x, y);
            pb.line_to(x + h, y + s);
        }
        MarkerShape::TriRight => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x + r, y);
            pb.move_to(x, y);
            pb.line_to(x - h, y - s);
            pb.move_to(x, y);
            pb.line_to(x - h, y + s);
        }
    }
}

pub(super) fn push_half_circle_left_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    const K: f32 = 0.552_284_8;
    let kr = K * r;
    pb.move_to(cx, cy - r);
    pb.cubic_to(cx - kr, cy - r, cx - r, cy - kr, cx - r, cy);
    pb.cubic_to(cx - r, cy + kr, cx - kr, cy + r, cx, cy + r);
    pb.close();
}

pub(super) fn fill_stroke_polygon(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round));
    if f.is_none() && s.is_none() {
        return;
    }
    let Some(path) = build_polygon_path(pts) else {
        return;
    };
    surface.set_fill(f);
    surface.set_stroke(s);
    surface.draw_path(&path);
}

pub(super) fn push_ellipse_path(pb: &mut PathBuilder, cx: f32, cy: f32, rx: f32, ry: f32) {
    const K: f32 = 0.552_284_8;
    let krx = K * rx;
    let kry = K * ry;
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + kry, cx + krx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - krx, cy + ry, cx - rx, cy + kry, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - kry, cx - krx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + krx, cy - ry, cx + rx, cy - kry, cx + rx, cy);
    pb.close();
}

#[inline]
pub(super) fn push_circle_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    push_ellipse_path(pb, cx, cy, r, r);
}

pub(super) fn build_circle_path(cx: f64, cy: f64, r: f64) -> Option<Path> {
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r <= 0.0 {
        return None;
    }
    let mut pb = PathBuilder::new();
    push_circle_path(&mut pb, cx as f32, cy as f32, r as f32);
    pb.finish()
}

pub(super) fn fill_stroke_ellipse(
    surface: &mut Surface<'_>,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return;
    }
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round));
    if f.is_none() && s.is_none() {
        return;
    }
    let mut pb = PathBuilder::new();
    push_ellipse_path(&mut pb, cx as f32, cy as f32, rx as f32, ry as f32);
    if let Some(path) = pb.finish() {
        surface.set_fill(f);
        surface.set_stroke(s);
        surface.draw_path(&path);
    }
}

pub(super) fn draw_marker(
    surface: &mut Surface<'_>,
    cx: f64,
    cy: f64,
    radius: f64,
    shape: MarkerShape,
    fill: Color,
    edge: Option<(Color, f64)>,
) {
    if shape == MarkerShape::None
        || !cx.is_finite()
        || !cy.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
    {
        return;
    }
    let x = cx as f32;
    let y = cy as f32;
    let r = radius as f32;

    match shape {
        MarkerShape::None => {}
        MarkerShape::Plus => {
            let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx - radius,
                cy,
                cx + radius,
                cy,
                col,
                sw,
                &[],
                LineCap::Round,
            );
            stroke_line(
                surface,
                cx,
                cy - radius,
                cx,
                cy + radius,
                col,
                sw,
                &[],
                LineCap::Round,
            );
        }
        MarkerShape::Cross => {
            let d = radius * 0.72;
            let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx - d,
                cy - d,
                cx + d,
                cy + d,
                col,
                sw,
                &[],
                LineCap::Round,
            );
            stroke_line(
                surface,
                cx - d,
                cy + d,
                cx + d,
                cy - d,
                col,
                sw,
                &[],
                LineCap::Round,
            );
        }
        MarkerShape::HLine => {
            let sw = (radius * 0.45)
                .max(edge.map(|(_, w)| w).unwrap_or(0.0))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx - radius,
                cy,
                cx + radius,
                cy,
                col,
                sw,
                &[],
                LineCap::Butt,
            );
        }
        MarkerShape::VLine => {
            let sw = (radius * 0.45)
                .max(edge.map(|(_, w)| w).unwrap_or(0.0))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                cx,
                cy - radius,
                cx,
                cy + radius,
                col,
                sw,
                &[],
                LineCap::Butt,
            );
        }
        MarkerShape::HalfCircleLeft => {
            if fill.a > 0.0 {
                let mut pb = PathBuilder::new();
                push_half_circle_left_path(&mut pb, x, y, r);
                if let Some(path) = pb.finish() {
                    surface.set_fill(Some(make_fill(fill)));
                    surface.set_stroke(None);
                    surface.draw_path(&path);
                }
            }
            if let Some((ec, ew)) = edge
                && let Some(s) = make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
            {
                let mut pb = PathBuilder::new();
                push_circle_path(&mut pb, x, y, r);
                if let Some(path) = pb.finish() {
                    surface.set_fill(None);
                    surface.set_stroke(Some(s));
                    surface.draw_path(&path);
                }
            }
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let sw = edge
                .map(|(_, w)| w)
                .unwrap_or((radius * 0.45).max(1.1))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            let s = radius * 0.866_025_4;
            let h = radius * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + radius), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - radius), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - radius, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + radius, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            for &(px, py) in &prongs {
                stroke_line(surface, cx, cy, px, py, col, sw, &[], LineCap::Butt);
            }
        }
        _ => {
            let mut pb = PathBuilder::new();
            push_marker_to_builder(&mut pb, x, y, r, shape);
            if let Some(path) = pb.finish() {
                let f = (fill.a > 0.0).then(|| make_fill(fill));
                let s = edge
                    .and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
                if f.is_some() || s.is_some() {
                    surface.set_fill(f);
                    surface.set_stroke(s);
                    surface.draw_path(&path);
                }
            }
        }
    }
}

pub(super) fn with_path_clip<F>(
    surface: &mut Surface<'_>,
    path: Option<&Path>,
    f: F,
) -> Result<(), PdfError>
where
    F: FnOnce(&mut Surface<'_>) -> Result<(), PdfError>,
{
    if let Some(p) = path {
        surface.push_clip_path(p, &FillRule::NonZero);
        let res = f(surface);
        surface.pop();
        res
    } else {
        f(surface)
    }
}

pub(super) fn with_rect_clip<F>(surface: &mut Surface<'_>, rect: Rect, f: F) -> Result<(), PdfError>
where
    F: FnOnce(&mut Surface<'_>) -> Result<(), PdfError>,
{
    let path = krect(rect).and_then(|kr| {
        let mut pb = PathBuilder::new();
        pb.push_rect(kr);
        pb.finish()
    });
    with_path_clip(surface, path.as_ref(), f)
}

#[inline]
pub(super) fn effective_hatch(item: HatchPattern, axes_hatch: HatchPattern) -> HatchPattern {
    if !item.is_none() { item } else { axes_hatch }
}

#[inline]
pub(super) fn hatch_stroke_color(edgecolor: Option<Color>, alpha: f32, theme: &Theme) -> Color {
    let base = edgecolor
        .filter(|c| c.a > 0.0)
        .unwrap_or(theme.patch_edgecolor);
    base.with_alpha(base.a * alpha * 0.85)
}

pub(super) fn polygon_bounds(pts: &[[f64; 2]]) -> Option<Rect> {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &[x, y] in pts {
        if x.is_finite() && y.is_finite() {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite() {
        Some(Rect::new(
            xmin,
            ymin,
            (xmax - xmin).max(0.0),
            (ymax - ymin).max(0.0),
        ))
    } else {
        None
    }
}

pub(super) const MAX_HATCH_LINES: usize = 4_096;
pub(super) const MAX_HATCH_DOTS: usize = 25_000;

pub(super) fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || x1 <= x0
        || y1 <= y0
    {
        return None;
    }
    Some(Rect::new(x0, y0, x1 - x0, y1 - y0))
}

pub(super) fn draw_hatch_primitives(
    surface: &mut Surface<'_>,
    bounds: Rect,
    clip_bounds: Option<Rect>,
    hatch: HatchPattern,
    color: Color,
) {
    if hatch.is_none() || color.a <= 0.0 || bounds.width <= 0.0 || bounds.height <= 0.0 {
        return;
    }
    let bounds = match clip_bounds {
        Some(clip) => match intersect_rect(bounds, clip) {
            Some(clamped) => clamped,
            None => return,
        },
        None => bounds,
    };
    if !bounds.x.is_finite()
        || !bounds.y.is_finite()
        || !bounds.width.is_finite()
        || !bounds.height.is_finite()
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return;
    }

    let step = 5.0_f64;
    let x0 = bounds.x;
    let y0 = bounds.y;
    let x1 = bounds.right();
    let y1 = bounds.bottom();
    let w = bounds.width;
    let h = bounds.height;

    if matches!(hatch, HatchPattern::Dots) {
        let est_dots = ((w / step) + 2.0) * ((h / step) + 2.0);
        let eff_step = if est_dots > MAX_HATCH_DOTS as f64 {
            step * (est_dots / MAX_HATCH_DOTS as f64).sqrt()
        } else {
            step
        };
        let mut pb = PathBuilder::new();
        let r = 0.65_f32;
        let mut row = 0usize;
        let mut count = 0usize;
        let mut cy = y0 + 0.5 * eff_step;
        while cy < y1 + eff_step && count < MAX_HATCH_DOTS {
            let x_off = if row.is_multiple_of(2) {
                0.0
            } else {
                0.5 * eff_step
            };
            let mut cx = x0 + 0.5 * eff_step + x_off;
            while cx < x1 + eff_step && count < MAX_HATCH_DOTS {
                push_circle_path(&mut pb, cx as f32, cy as f32, r);
                cx += eff_step;
                count += 1;
            }
            cy += eff_step;
            row += 1;
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(Some(make_fill(color)));
            surface.set_stroke(None);
            surface.draw_path(&path);
        }
        return;
    }

    let mut pb = PathBuilder::new();
    let mut has_segments = false;

    if matches!(hatch, HatchPattern::Slash | HatchPattern::Cross) {
        let diag_span = w + 2.0 * h;
        let eff_step = step.max(diag_span / MAX_HATCH_LINES as f64);
        let mut d = -h;
        let mut count = 0usize;
        while d <= w + h && count < MAX_HATCH_LINES {
            pb.move_to((x0 + d) as f32, y1 as f32);
            pb.line_to((x0 + d + h) as f32, y0 as f32);
            has_segments = true;
            d += eff_step;
            count += 1;
        }
    }
    if matches!(hatch, HatchPattern::BackSlash | HatchPattern::Cross) {
        let diag_span = w + 2.0 * h;
        let eff_step = step.max(diag_span / MAX_HATCH_LINES as f64);
        let mut d = -h;
        let mut count = 0usize;
        while d <= w + h && count < MAX_HATCH_LINES {
            pb.move_to((x0 + d) as f32, y0 as f32);
            pb.line_to((x0 + d + h) as f32, y1 as f32);
            has_segments = true;
            d += eff_step;
            count += 1;
        }
    }
    if matches!(hatch, HatchPattern::Horizontal | HatchPattern::Plus) {
        let eff_step = step.max(h / MAX_HATCH_LINES as f64);
        let mut y = y0 + 0.5 * eff_step;
        let mut count = 0usize;
        while y < y1 && count < MAX_HATCH_LINES {
            pb.move_to(x0 as f32, y as f32);
            pb.line_to(x1 as f32, y as f32);
            has_segments = true;
            y += eff_step;
            count += 1;
        }
    }
    if matches!(hatch, HatchPattern::Vertical | HatchPattern::Plus) {
        let eff_step = step.max(w / MAX_HATCH_LINES as f64);
        let mut x = x0 + 0.5 * eff_step;
        let mut count = 0usize;
        while x < x1 && count < MAX_HATCH_LINES {
            pb.move_to(x as f32, y0 as f32);
            pb.line_to(x as f32, y1 as f32);
            has_segments = true;
            x += eff_step;
            count += 1;
        }
    }

    if has_segments
        && let Some(path) = pb.finish()
        && let Some(stroke) = make_stroke(color, 0.55, &[], LineCap::Butt, LineJoin::Miter)
    {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) fn draw_hatch_in_rect(
    surface: &mut Surface<'_>,
    rect: Rect,
    clip_bounds: Rect,
    hatch: HatchPattern,
    color: Color,
) -> Result<(), PdfError> {
    if hatch.is_none() || color.a <= 0.0 || rect.width <= 0.0 || rect.height <= 0.0 {
        return Ok(());
    }
    let Some(clamped) = intersect_rect(rect, clip_bounds) else {
        return Ok(());
    };
    with_rect_clip(surface, clamped, |surface| {
        draw_hatch_primitives(surface, clamped, None, hatch, color);
        Ok(())
    })
}

pub(super) fn draw_hatch_in_path(
    surface: &mut Surface<'_>,
    path: Option<&Path>,
    bounds: Rect,
    clip_bounds: Rect,
    hatch: HatchPattern,
    color: Color,
) -> Result<(), PdfError> {
    if hatch.is_none()
        || path.is_none()
        || color.a <= 0.0
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return Ok(());
    }
    let Some(clamped) = intersect_rect(bounds, clip_bounds) else {
        return Ok(());
    };
    with_path_clip(surface, path, |surface| {
        draw_hatch_primitives(surface, clamped, None, hatch, color);
        Ok(())
    })
}

pub(super) fn resolve_colormap(spec: &FigureSpec, name: &str, fallback: &str) -> Colormap {
    spec.resolve_colormap(name)
        .or_else(|_| spec.resolve_colormap(fallback))
        .unwrap_or_else(|_| Colormap::by_name("Fire").expect("built-in Fire colormap"))
}

pub(super) fn draw_annotation(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    ann: &AnnotationSpec,
    x: f64,
    y: f64,
    theme: &Theme,
) {
    draw_annotation_styled(
        surface,
        fonts,
        &ann.text,
        x,
        y,
        ann.font_size.unwrap_or(theme.font_size),
        ann.font_weight,
        ann.italic,
        ann.color.unwrap_or(theme.label_color),
        ann.align,
        ann.valign,
        ann.linespacing,
        ann.rotation_deg,
        ann.border_color,
        ann.border_width,
        ann.bbox_facecolor,
        ann.bbox_edgecolor,
        ann.bbox_pad,
        ann.bbox_radius_pt,
        ann.bbox_linewidth,
        theme.axes_linewidth,
    );
}

pub(super) fn finite_minmax(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        (0.0, 1.0)
    } else if (hi - lo).abs() < 1e-15 {
        (lo - 0.5, hi + 0.5)
    } else {
        (lo, hi)
    }
}

pub(super) fn draw_arrowhead(
    surface: &mut Surface<'_>,
    p_tail: [f64; 2],
    p_tip: [f64; 2],
    color: Color,
    head_length: f64,
    head_width: f64,
    max_len_frac: f64,
) -> Option<[f64; 2]> {
    let dx = p_tip[0] - p_tail[0];
    let dy = p_tip[1] - p_tail[1];
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-3 {
        return None;
    }
    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;
    let hl = head_length.min(len * max_len_frac);
    let base = [p_tip[0] - ux * hl, p_tip[1] - uy * hl];
    let head_poly = [
        p_tip,
        [
            base[0] + nx * 0.5 * head_width,
            base[1] + ny * 0.5 * head_width,
        ],
        [
            base[0] - nx * 0.5 * head_width,
            base[1] - ny * 0.5 * head_width,
        ],
    ];
    fill_stroke_polygon(surface, &head_poly, Some(color), None);
    Some(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_and_stroke_path_batchers_preserve_first_seen_order_and_quantization() {
        let c1 = Color::rgba(0.1, 0.2, 0.3, 1.0);
        let c2 = Color::rgba(0.8, 0.2, 0.1, 1.0);
        let c3 = Color::rgba(0.2, 0.7, 0.4, 0.5);

        let mut cbatch = ColorPathBatcher::with_capacity(4);
        cbatch.bucket_mut(c1).move_to(0.0, 0.0);
        cbatch.bucket_mut(c2).move_to(1.0, 1.0);
        cbatch.bucket_mut(c1).line_to(2.0, 2.0);
        cbatch.bucket_mut(c3).move_to(3.0, 3.0);
        assert_eq!(cbatch.buckets.len(), 3);
        assert_eq!(cbatch.buckets[0].0.to_rgba8(), c1.to_rgba8());
        assert_eq!(cbatch.buckets[1].0.to_rgba8(), c2.to_rgba8());
        assert_eq!(cbatch.buckets[2].0.to_rgba8(), c3.to_rgba8());

        let mut sbatch = StrokePathBatcher::with_capacity(4);
        sbatch.bucket_mut(c1, 1.254).move_to(0.0, 0.0);
        sbatch.bucket_mut(c2, 2.5).move_to(1.0, 1.0);
        // Same quantized width (1.25) reuses first bucket without changing order.
        sbatch.bucket_mut(c1, 1.249).line_to(2.0, 2.0);
        // Different quantized width creates a new bucket at the end.
        sbatch.bucket_mut(c1, 1.26).move_to(3.0, 3.0);
        assert_eq!(sbatch.buckets.len(), 3);
        assert_eq!(sbatch.buckets[0].0.to_rgba8(), c1.to_rgba8());
        assert!((sbatch.buckets[0].1 - 1.25).abs() < 1e-12);
        assert_eq!(sbatch.buckets[1].0.to_rgba8(), c2.to_rgba8());
        assert!((sbatch.buckets[1].1 - 2.50).abs() < 1e-12);
        assert_eq!(sbatch.buckets[2].0.to_rgba8(), c1.to_rgba8());
        assert!((sbatch.buckets[2].1 - 1.26).abs() < 1e-12);
    }
}
