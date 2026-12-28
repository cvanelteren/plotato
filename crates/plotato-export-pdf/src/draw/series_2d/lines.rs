//! Fast-path 2D line stroking (with lossless sub-pixel envelope decimation for huge series),
//! batched line markers, and LUT-accelerated dense scatter for PDF.

use super::super::axes_2d::DataMapper2D;
use super::super::prelude::*;
use super::super::primitives::*;
use plotato_core::StepMode;
use plotato_core::marks::{LineMark, ScatterMark, ScatterResolved};

/// Minimum vertex count for lossless sub-pixel min-max envelope decimation on solid unstepped lines.
const DENSE_LINE_DECIMATE_THRESHOLD: usize = 4_000;
/// Sub-pixel horizontal bin width in PDF points (0.025 pt = 2880 DPI).
const DENSE_LINE_BIN_PT: f64 = 0.025;
/// Minimum screen-space movement for non-monotonic dense lines (0.025 pt = 2880 DPI).
const DENSE_LINE_NONMONO_EPS_PT: f64 = 0.025;

#[inline]
fn is_monotonic_x(xs: &[f64]) -> bool {
    let mut dir: i8 = 0;
    let mut prev: Option<f64> = None;
    for &x in xs {
        if !x.is_finite() {
            prev = None;
            continue;
        }
        if let Some(p) = prev {
            if x > p {
                if dir < 0 {
                    return false;
                }
                dir = 1;
            } else if x < p {
                if dir > 0 {
                    return false;
                }
                dir = -1;
            }
        }
        prev = Some(x);
    }
    true
}

struct XColumnBucket {
    bin: i64,
    first: [f64; 2],
    min_pt: [f64; 2],
    min_idx: usize,
    max_pt: [f64; 2],
    max_idx: usize,
    last: [f64; 2],
    count: usize,
}

impl XColumnBucket {
    #[inline]
    fn new(bin: i64, pt: [f64; 2]) -> Self {
        Self {
            bin,
            first: pt,
            min_pt: pt,
            min_idx: 0,
            max_pt: pt,
            max_idx: 0,
            last: pt,
            count: 1,
        }
    }

    #[inline]
    fn push(&mut self, pt: [f64; 2]) {
        let idx = self.count;
        if pt[1] < self.min_pt[1] {
            self.min_pt = pt;
            self.min_idx = idx;
        }
        if pt[1] > self.max_pt[1] {
            self.max_pt = pt;
            self.max_idx = idx;
        }
        self.last = pt;
        self.count = idx + 1;
    }

    #[inline]
    fn flush(&self, pb: &mut PathBuilder, started: &mut bool) {
        let mut emit = |pt: [f64; 2]| {
            if !*started {
                pb.move_to(pt[0] as f32, pt[1] as f32);
                *started = true;
            } else {
                pb.line_to(pt[0] as f32, pt[1] as f32);
            }
        };
        if self.count == 1 {
            emit(self.first);
            return;
        }
        emit(self.first);
        let (mid_a, mid_b) = if self.min_idx <= self.max_idx {
            ((self.min_idx, self.min_pt), (self.max_idx, self.max_pt))
        } else {
            ((self.max_idx, self.max_pt), (self.min_idx, self.min_pt))
        };
        let last_idx = self.count - 1;
        if mid_a.0 > 0 && mid_a.0 < last_idx {
            emit(mid_a.1);
        }
        if mid_b.0 > 0 && mid_b.0 < last_idx && mid_b.0 != mid_a.0 {
            emit(mid_b.1);
        }
        emit(self.last);
    }
}

/// Fast single-pass line stroking directly into `PathBuilder` (zero intermediate `Vec`s).
pub(super) fn render_line_stroke_pdf(
    surface: &mut Surface<'_>,
    mapper: &DataMapper2D<'_>,
    m: &LineMark<'_>,
) {
    let n = m.x.len().min(m.y.len());
    if n < 2 {
        return;
    }
    let has_custom_dash = m
        .dash_pattern
        .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    let eff_col = m.color.with_alpha(m.color.a * m.alpha);
    if (m.linestyle == LineStyle::None && !has_custom_dash)
        || !m.linewidth.is_finite()
        || m.linewidth <= 0.0
        || eff_col.a <= 0.0
    {
        return;
    }

    let (dash, cap) =
        resolve_line_dash_and_cap(m.linestyle, m.linewidth, m.dash_pattern, m.capstyle);
    let off = m.dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
    let Some(stroke) =
        make_stroke_with_offset(eff_col, m.linewidth, &dash, off, cap, LineJoin::Round)
    else {
        return;
    };

    let lin = mapper.try_linear();
    let map_pt = |i: usize| -> Option<[f64; 2]> {
        if let Some(lm) = lin {
            lm.map_point(m.x[i], m.y[i])
        } else {
            mapper.map_point(m.x[i], m.y[i])
        }
    };

    let mut pb = PathBuilder::new();
    let mut any_segment = false;

    if n >= DENSE_LINE_DECIMATE_THRESHOLD && m.step == StepMode::None && dash.is_empty() {
        if is_monotonic_x(&m.x[..n]) {
            let inv_bin = 1.0 / DENSE_LINE_BIN_PT;
            let mut run_started = false;
            let mut run_len = 0usize;
            let mut first_pt = [0.0_f64; 2];
            let mut bucket: Option<XColumnBucket> = None;

            for i in 0..n {
                if let Some(pt) = map_pt(i) {
                    let b = (pt[0] * inv_bin).floor() as i64;
                    if run_len == 0 {
                        first_pt = pt;
                        run_len = 1;
                    } else if run_len == 1 {
                        let b0 = (first_pt[0] * inv_bin).floor() as i64;
                        let mut cur = XColumnBucket::new(b0, first_pt);
                        if b == b0 {
                            cur.push(pt);
                            bucket = Some(cur);
                        } else {
                            cur.flush(&mut pb, &mut run_started);
                            bucket = Some(XColumnBucket::new(b, pt));
                        }
                        run_len = 2;
                        any_segment = true;
                    } else if let Some(ref mut cur) = bucket {
                        if b == cur.bin {
                            cur.push(pt);
                        } else {
                            cur.flush(&mut pb, &mut run_started);
                            *cur = XColumnBucket::new(b, pt);
                        }
                        run_len += 1;
                    }
                } else {
                    if let Some(cur) = bucket.take() {
                        cur.flush(&mut pb, &mut run_started);
                    }
                    run_started = false;
                    run_len = 0;
                }
            }
            if let Some(cur) = bucket.take() {
                cur.flush(&mut pb, &mut run_started);
            }
        } else {
            let mut prev_emitted: Option<[f64; 2]> = None;
            let mut pending_last: Option<[f64; 2]> = None;
            let mut seg_len = 0usize;
            for i in 0..n {
                if let Some(pt) = map_pt(i) {
                    if let Some(last) = prev_emitted {
                        if seg_len == 1 {
                            pb.move_to(last[0] as f32, last[1] as f32);
                            pb.line_to(pt[0] as f32, pt[1] as f32);
                            prev_emitted = Some(pt);
                            pending_last = None;
                            seg_len = 2;
                            any_segment = true;
                        } else if (pt[0] - last[0]).abs() >= DENSE_LINE_NONMONO_EPS_PT
                            || (pt[1] - last[1]).abs() >= DENSE_LINE_NONMONO_EPS_PT
                        {
                            pb.line_to(pt[0] as f32, pt[1] as f32);
                            prev_emitted = Some(pt);
                            pending_last = None;
                            seg_len += 1;
                        } else {
                            pending_last = Some(pt);
                        }
                    } else {
                        prev_emitted = Some(pt);
                        pending_last = None;
                        seg_len = 1;
                    }
                } else {
                    if seg_len >= 2
                        && let Some(p) = pending_last.take()
                    {
                        pb.line_to(p[0] as f32, p[1] as f32);
                    }
                    prev_emitted = None;
                    pending_last = None;
                    seg_len = 0;
                }
            }
            if seg_len >= 2
                && let Some(p) = pending_last.take()
            {
                pb.line_to(p[0] as f32, p[1] as f32);
            }
        }
    } else {
        let mut prev_pt: Option<[f64; 2]> = None;
        let mut seg_len = 0usize;
        for i in 0..n {
            if let Some(pt) = map_pt(i) {
                if let Some(prev) = prev_pt {
                    if seg_len == 1 {
                        pb.move_to(prev[0] as f32, prev[1] as f32);
                    }
                    match m.step {
                        StepMode::None => {
                            pb.line_to(pt[0] as f32, pt[1] as f32);
                        }
                        StepMode::Pre => {
                            pb.line_to(prev[0] as f32, pt[1] as f32);
                            pb.line_to(pt[0] as f32, pt[1] as f32);
                        }
                        StepMode::Post => {
                            pb.line_to(pt[0] as f32, prev[1] as f32);
                            pb.line_to(pt[0] as f32, pt[1] as f32);
                        }
                        StepMode::Mid => {
                            let mx = (0.5 * (prev[0] + pt[0])) as f32;
                            pb.line_to(mx, prev[1] as f32);
                            pb.line_to(mx, pt[1] as f32);
                            pb.line_to(pt[0] as f32, pt[1] as f32);
                        }
                    }
                    seg_len += 1;
                    any_segment = true;
                } else {
                    seg_len = 1;
                }
                prev_pt = Some(pt);
            } else {
                prev_pt = None;
                seg_len = 0;
            }
        }
    }

    if any_segment && let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

/// Batched single-draw-call rendering for uniform-style line markers.
pub(super) fn render_line_markers_pdf(
    surface: &mut Surface<'_>,
    mapper: &DataMapper2D<'_>,
    m: &LineMark<'_>,
    mfc: Color,
    mew: f64,
) {
    let r = 0.5 * m.markersize;
    if m.marker == MarkerShape::None || !r.is_finite() || r <= 0.0 {
        return;
    }
    let n = m.x.len().min(m.y.len());
    if n == 0 {
        return;
    }
    let mfc_eff = mfc.with_alpha(mfc.a * m.alpha);
    let medge = m
        .markeredgecolor
        .filter(|ec| ec.a > 0.0 && (mew > 0.0 || m.marker.is_stroke_only()))
        .map(|ec| (ec.with_alpha(ec.a * m.alpha), mew));
    let lin = mapper.try_linear();
    let r32 = r as f32;

    if m.marker.is_stroke_only() {
        let is_hv_line = matches!(m.marker, MarkerShape::HLine | MarkerShape::VLine);
        let is_tri = matches!(
            m.marker,
            MarkerShape::TriDown
                | MarkerShape::TriUp
                | MarkerShape::TriLeft
                | MarkerShape::TriRight
        );
        let col = medge
            .map(|(ec, _)| ec)
            .filter(|c| c.a > 0.0)
            .unwrap_or(mfc_eff);
        let sw = if is_hv_line {
            (r * 0.45)
                .max(medge.map(|(_, w)| w).unwrap_or(0.0))
                .max(0.8)
        } else if is_tri {
            medge
                .map(|(_, w)| w)
                .unwrap_or((r * 0.45).max(1.1))
                .max(0.8)
        } else {
            medge.map(|(_, w)| w).unwrap_or(1.1).max(0.8)
        };
        let cap = if is_hv_line || is_tri {
            LineCap::Butt
        } else {
            LineCap::Round
        };
        let Some(stroke) = make_stroke(col, sw, &[], cap, LineJoin::Round) else {
            return;
        };
        let mut pb = PathBuilder::new();
        for i in 0..n {
            let pt = if let Some(lm) = lin {
                lm.map_point(m.x[i], m.y[i])
            } else {
                mapper.map_point(m.x[i], m.y[i])
            };
            if let Some([cx, cy]) = pt {
                push_marker_to_builder(&mut pb, cx as f32, cy as f32, r32, m.marker);
            }
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(None);
            surface.set_stroke(Some(stroke));
            surface.draw_path(&path);
        }
    } else if m.marker == MarkerShape::HalfCircleLeft {
        let mut fill_pb = (mfc_eff.a > 0.0).then(PathBuilder::new);
        let mut ring_pb = medge.map(|_| PathBuilder::new());
        for i in 0..n {
            let pt = if let Some(lm) = lin {
                lm.map_point(m.x[i], m.y[i])
            } else {
                mapper.map_point(m.x[i], m.y[i])
            };
            if let Some([cx, cy]) = pt {
                if let Some(ref mut pb) = fill_pb {
                    push_marker_to_builder(pb, cx as f32, cy as f32, r32, m.marker);
                }
                if let Some(ref mut rpb) = ring_pb {
                    push_circle_path(rpb, cx as f32, cy as f32, r32);
                }
            }
        }
        if let Some(pb) = fill_pb
            && let Some(path) = pb.finish()
        {
            surface.set_fill(Some(make_fill(mfc_eff)));
            surface.set_stroke(None);
            surface.draw_path(&path);
        }
        if let (Some(rpb), Some((ec, ew))) = (ring_pb, medge)
            && let Some(path) = rpb.finish()
            && let Some(s) = make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
        {
            surface.set_fill(None);
            surface.set_stroke(Some(s));
            surface.draw_path(&path);
        }
    } else {
        let f = (mfc_eff.a > 0.0).then(|| make_fill(mfc_eff));
        let s =
            medge.and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
        if f.is_none() && s.is_none() {
            return;
        }
        let mut pb = PathBuilder::new();
        for i in 0..n {
            let pt = if let Some(lm) = lin {
                lm.map_point(m.x[i], m.y[i])
            } else {
                mapper.map_point(m.x[i], m.y[i])
            };
            if let Some([cx, cy]) = pt {
                push_marker_to_builder(&mut pb, cx as f32, cy as f32, r32, m.marker);
            }
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(f);
            surface.set_stroke(s);
            surface.draw_path(&path);
        }
    }
}

pub(super) fn render_scatter_pdf(
    surface: &mut Surface<'_>,
    mapper: &DataMapper2D<'_>,
    m: &ScatterMark<'_>,
    resolved: &ScatterResolved,
    color_norm: &ColorNorm,
) {
    let n = m.x.len().min(m.y.len());
    if n == 0 {
        return;
    }
    let default_area = resolved.default_area;
    let edge = m
        .edgecolor
        .filter(|ec| ec.a > 0.0 && (m.edgewidth > 0.0 || m.marker.is_stroke_only()))
        .map(|ec| (ec.with_alpha(ec.a * m.alpha), m.edgewidth.max(0.0)));

    struct ScatterCmapLut {
        cols: [Color; 256],
        rgba: [[u8; 4]; 256],
        cmin: f64,
        cmax: f64,
        lin_inv_span: Option<f64>,
    }
    // Precompute 256-entry colormap LUT once instead of sampling the colormap per point.
    let cmap_lut: Option<ScatterCmapLut> = if let (Some(_), Some((cm, cmin, cmax))) =
        (m.c_values, resolved.cmap.as_ref())
    {
        let mut cols = [Color::TRANSPARENT; 256];
        let mut rgba = [[0_u8; 4]; 256];
        for q in 0..256 {
            let base = cm.sample(q as f64 / 255.0);
            let c = base.with_alpha(base.a * m.alpha);
            cols[q] = c;
            rgba[q] = c.to_rgba8();
        }
        let span = *cmax - *cmin;
        let lin_inv_span =
            (matches!(color_norm, ColorNorm::Linear) && span.is_finite() && span.abs() >= 1e-30)
                .then_some(1.0 / span);
        Some(ScatterCmapLut {
            cols,
            rgba,
            cmin: *cmin,
            cmax: *cmax,
            lin_inv_span,
        })
    } else {
        None
    };
    let const_col = m.color.with_alpha(m.color.a * m.alpha);
    let const_rgba = const_col.to_rgba8();

    let const_radius: Option<f64> = if m.sizes.is_empty() {
        (default_area.is_finite() && default_area > 0.0).then(|| 0.5 * default_area.sqrt())
    } else if m.sizes.len() == 1 {
        let a = m.sizes[0];
        (a.is_finite() && a > 0.0).then(|| 0.5 * a.sqrt())
    } else {
        None
    };

    let lin = mapper.try_linear();

    if n > PDF_SCATTER_RASTER_THRESHOLD {
        if m.sizes.len() <= 1 && const_radius.is_none() {
            return;
        }
        let c_values = m.c_values;
        let sizes = m.sizes;
        // Fast L2-cached strip + 16x16 subpixel stamp path for constant-radius edgeless circles.
        if m.marker == MarkerShape::Circle
            && edge.is_none()
            && let Some(cr) = const_radius
        {
            let pb = mapper.plot_box;
            let scale = (240.0 / 72.0_f64).min(1536.0 / pb.width.max(pb.height).max(1.0));
            if (cr * scale) as f32 <= MAX_STAMP_RADIUS_PX && pb.width > 0.0 && pb.height > 0.0 {
                let pts = (0..n).filter_map(|i| {
                    let [cx, cy] = if let Some(lm) = lin {
                        lm.map_point(m.x[i], m.y[i])?
                    } else {
                        mapper.map_point(m.x[i], m.y[i])?
                    };
                    let fill_rgba = if let (Some(cv), Some(lut)) = (c_values, cmap_lut.as_ref()) {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            return None;
                        }
                        let t = if let Some(inv) = lut.lin_inv_span {
                            (val - lut.cmin) * inv
                        } else {
                            color_norm.normalize(val, lut.cmin, lut.cmax)
                        };
                        let idx = (t.clamp(0.0, 1.0) * 255.0).round() as usize;
                        lut.rgba[idx.min(255)]
                    } else {
                        const_rgba
                    };
                    Some((cx, cy, fill_rgba))
                });
                rasterize_const_circle_scatter_fast(surface, pb, cr, pts);
                return;
            }
        }
        let pts = (0..n).filter_map(|i| {
            let [cx, cy] = if let Some(lm) = lin {
                lm.map_point(m.x[i], m.y[i])?
            } else {
                mapper.map_point(m.x[i], m.y[i])?
            };
            let r = if let Some(cr) = const_radius {
                cr
            } else {
                let area = sizes.get(i).copied().unwrap_or(default_area);
                if !area.is_finite() || area <= 0.0 {
                    return None;
                }
                0.5 * area.sqrt()
            };
            let fill_rgba = if let (Some(cv), Some(lut)) = (c_values, cmap_lut.as_ref()) {
                let val = cv.get(i).copied().unwrap_or(f64::NAN);
                if !val.is_finite() {
                    return None;
                }
                let t = if let Some(inv) = lut.lin_inv_span {
                    (val - lut.cmin) * inv
                } else {
                    color_norm.normalize(val, lut.cmin, lut.cmax)
                };
                let idx = (t.clamp(0.0, 1.0) * 255.0).round() as usize;
                lut.rgba[idx.min(255)]
            } else {
                const_rgba
            };
            Some((cx, cy, r, fill_rgba))
        });
        rasterize_dense_scatter_to_pdf(surface, mapper.plot_box, m.marker, edge, pts);
        return;
    }

    let sample_fill = |i: usize| -> Option<Color> {
        if let (Some(cv), Some(lut)) = (m.c_values, cmap_lut.as_ref()) {
            let val = cv.get(i).copied().unwrap_or(f64::NAN);
            if !val.is_finite() {
                return None;
            }
            let t = if let Some(inv) = lut.lin_inv_span {
                (val - lut.cmin) * inv
            } else {
                color_norm.normalize(val, lut.cmin, lut.cmax)
            };
            let idx = (t.clamp(0.0, 1.0) * 255.0).round() as usize;
            Some(lut.cols[idx.min(255)])
        } else {
            Some(const_col)
        }
    };

    let radius_at = |i: usize| -> Option<f64> {
        if let Some(cr) = const_radius {
            Some(cr)
        } else {
            let area = m.sizes.get(i).copied().unwrap_or(default_area);
            (area.is_finite() && area > 0.0).then(|| 0.5 * area.sqrt())
        }
    };

    if m.marker.is_stroke_only() {
        let is_hv_line = matches!(m.marker, MarkerShape::HLine | MarkerShape::VLine);
        let mut batcher =
            StrokePathBatcher::with_capacity(if m.c_values.is_some() { 256 } else { 4 });
        let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
        for i in 0..n {
            let Some([cx, cy]) = (if let Some(lm) = lin {
                lm.map_point(m.x[i], m.y[i])
            } else {
                mapper.map_point(m.x[i], m.y[i])
            }) else {
                continue;
            };
            let Some(r) = radius_at(i) else {
                continue;
            };
            let Some(fill) = sample_fill(i) else {
                continue;
            };
            let bucket_col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            let sw = if is_hv_line {
                (r * 0.45).max(edge_w).max(0.8)
            } else {
                edge.filter(|(_, w)| *w > 0.0)
                    .map(|(_, w)| w)
                    .unwrap_or(1.1)
                    .max(0.8)
            };
            let pb = batcher.bucket_mut(bucket_col, sw);
            push_marker_to_builder(pb, cx as f32, cy as f32, r as f32, m.marker);
        }
        let cap = if is_hv_line {
            LineCap::Butt
        } else {
            LineCap::Round
        };
        batcher.flush_stroke_cap(surface, cap);
    } else {
        let is_half_circle = m.marker == MarkerShape::HalfCircleLeft;
        let mut batcher =
            ColorPathBatcher::with_capacity(if m.c_values.is_some() { 256 } else { 1 });
        let mut ring_pb = (is_half_circle && edge.is_some()).then(PathBuilder::new);
        for i in 0..n {
            let Some([cx, cy]) = (if let Some(lm) = lin {
                lm.map_point(m.x[i], m.y[i])
            } else {
                mapper.map_point(m.x[i], m.y[i])
            }) else {
                continue;
            };
            let Some(r) = radius_at(i) else {
                continue;
            };
            let Some(fill) = sample_fill(i) else {
                continue;
            };
            let pb = batcher.bucket_mut(fill);
            push_marker_to_builder(pb, cx as f32, cy as f32, r as f32, m.marker);
            if let Some(ref mut rpb) = ring_pb {
                push_circle_path(rpb, cx as f32, cy as f32, r as f32);
            }
        }
        if is_half_circle {
            batcher.flush_fill_stroke(surface, None, None);
            if let (Some(rpb), Some((ec, ew))) = (ring_pb, edge)
                && let Some(path) = rpb.finish()
                && let Some(s) = make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
            {
                surface.set_fill(None);
                surface.set_stroke(Some(s));
                surface.draw_path(&path);
            }
        } else {
            batcher.flush_fill_stroke(surface, edge, None);
        }
    }
}
