//! Batched & dense-raster scatter fast path for PDF.

use super::super::axes_2d::DataMapper2D;
use super::super::prelude::*;
use super::super::primitives::*;
use plotato_core::marks::{ScatterMark, ScatterResolved};

pub(super) fn render_scatter_pdf(
    surface: &mut Surface<'_>,
    mapper: &DataMapper2D<'_>,
    m: &ScatterMark<'_>,
    resolved: &ScatterResolved,
    color_norm: &ColorNorm,
) {
    let n = m.x.len().min(m.y.len());
    let default_area = resolved.default_area;
    let edge = m
        .edgecolor
        .filter(|ec| ec.a > 0.0 && (m.edgewidth > 0.0 || m.marker.is_stroke_only()))
        .map(|ec| (ec.with_alpha(ec.a * m.alpha), m.edgewidth.max(0.0)));

    let sample_fill = |i: usize| -> Option<Color> {
        if let (Some(cv), Some((cm, cmin, cmax))) = (m.c_values, resolved.cmap.as_ref()) {
            let val = cv.get(i).copied().unwrap_or(f64::NAN);
            if !val.is_finite() {
                return None;
            }
            let t = color_norm.normalize(val, *cmin, *cmax);
            let q = (t.clamp(0.0, 1.0) * 255.0).round() / 255.0;
            let base = cm.sample(q);
            Some(base.with_alpha(base.a * m.alpha))
        } else {
            Some(m.color.with_alpha(m.color.a * m.alpha))
        }
    };

    let area_at = |i: usize| -> f64 {
        if m.sizes.is_empty() {
            default_area
        } else if m.sizes.len() == 1 {
            m.sizes[0]
        } else {
            m.sizes.get(i).copied().unwrap_or(default_area)
        }
    };

    if n > PDF_SCATTER_RASTER_THRESHOLD {
        let pts = (0..n).filter_map(|i| {
            let [cx, cy] = mapper.map_point(m.x[i], m.y[i])?;
            let area = area_at(i);
            if !area.is_finite() || area <= 0.0 {
                return None;
            }
            let fill = sample_fill(i)?;
            Some((cx, cy, 0.5 * area.sqrt(), fill))
        });
        rasterize_dense_scatter_to_pdf(surface, mapper.plot_box, m.marker, edge, pts);
    } else if m.marker.is_stroke_only() {
        let is_hv_line = matches!(m.marker, MarkerShape::HLine | MarkerShape::VLine);
        let mut batcher =
            StrokePathBatcher::with_capacity(if m.c_values.is_some() { 256 } else { 4 });
        let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
        for i in 0..n {
            let Some([cx, cy]) = mapper.map_point(m.x[i], m.y[i]) else {
                continue;
            };
            let area = area_at(i);
            if !area.is_finite() || area <= 0.0 {
                continue;
            }
            let Some(fill) = sample_fill(i) else {
                continue;
            };
            let r = 0.5 * area.sqrt();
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
            let Some([cx, cy]) = mapper.map_point(m.x[i], m.y[i]) else {
                continue;
            };
            let area = area_at(i);
            if !area.is_finite() || area <= 0.0 {
                continue;
            }
            let Some(fill) = sample_fill(i) else {
                continue;
            };
            let r = 0.5 * area.sqrt();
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
