//! Thin WGPU geometry & texture tessellator for backend-agnostic
//! [`plotato_core::DisplayList`] commands.
//!
//! Callable from both 2D Cartesian axes (via [`paint_display_list`]) and 3D / plot-rect-only
//! axes (via [`paint_display_list_in_rect`]).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use plotato_core::Interpolation;
use plotato_core::display_list::{
    AxisScaleTransform, DisplayList, DisplayListViewport, DisplayListVisitor, FillStyle,
    MappedRect, PathFillRule, PathSeg, PolygonRings, ResolvedRaster, ResolvedText, StrokeStyle,
    flatten_path_subpaths, sample_ellipse_points, walk_display_list,
};
use plotato_layout::Rect;
use plotato_style::{HatchPattern, LineStyle};

use crate::WgpuError;
use crate::scene::DrawBatchImage;
use crate::tessellate_v2::{push_circle_fill, push_circle_outline, push_polygon_ear_clip};
use crate::tessellate_v3::{
    effective_hatch, push_hatch_polygon, push_hatch_rect, resolve_hatch_color,
};
use crate::text::TextLabel;

use super::display_list_raster::{
    RecordedCmd, RecordedGroup, rasterize_group_to_image, rasterize_path_to_image,
};
use super::{DataMapper2D, SceneBuilder, color_to_arr};

fn intersect_rects(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    Rect {
        x: x0,
        y: y0,
        width: (x1 - x0).max(0.0),
        height: (y1 - y0).max(0.0),
    }
}

/// Tessellate a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(crate) fn paint_display_list(
    sb: &mut SceneBuilder<'_>,
    dl: &DisplayList,
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let pb = mapper.plot_box;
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
    });
    paint_with_viewport(sb, dl, Some(pb), &vp, default_hatch)
}

/// Tessellate an unclipped [`DisplayList`] (`clip_on == false`) within a 2D Cartesian axes viewport.
pub(crate) fn paint_display_list_unclipped(
    sb: &mut SceneBuilder<'_>,
    dl: &DisplayList,
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let pb = mapper.plot_box;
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
    });
    paint_with_viewport(sb, dl, None, &vp, default_hatch)
}

fn paint_with_viewport<F>(
    sb: &mut SceneBuilder<'_>,
    dl: &DisplayList,
    base_clip: Option<Rect>,
    vp: &DisplayListViewport<'_, F>,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
{
    if dl.commands.is_empty() {
        return Ok(());
    }
    let mut painter = WgpuDisplayPainter {
        sb,
        base_clip,
        default_hatch,
        clip_stack: vec![base_clip],
        recording_stack: Vec::new(),
        group_recorded: Vec::new(),
    };
    walk_display_list(dl, vp, &mut painter)?;
    painter.sb.begin_2d(base_clip);
    Ok(())
}

fn stroke_ring(sb: &mut SceneBuilder<'_>, ring: &[(f64, f64)], stroke: &StrokeStyle) {
    if !stroke.is_visible() || ring.len() < 2 {
        return;
    }
    let mut closed = Vec::with_capacity(ring.len() + 1);
    closed.extend_from_slice(ring);
    closed.push(ring[0]);
    let dashes = stroke.normalized_dashes();
    let dash_opt = (!dashes.is_empty()).then_some(dashes.as_slice());
    let col = color_to_arr(stroke.color, stroke.alpha);
    sb.b2.push_polyline_styled(
        &closed,
        stroke.width_pt,
        LineStyle::Solid,
        (dash_opt, None),
        Some(stroke.cap),
        col,
    );
}

fn signed_area(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum
}

fn point_in_tri(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let cross = |o: (f64, f64), u: (f64, f64), v: (f64, f64)| {
        (u.0 - o.0) * (v.1 - o.1) - (u.1 - o.1) * (v.0 - o.0)
    };
    let d1 = cross(p, a, b);
    let d2 = cross(p, b, c);
    let d3 = cross(p, c, a);
    let has_neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
    let has_pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
    !(has_neg && has_pos)
}

fn point_in_polygon(p: (f64, f64), ring: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        if ((yi > p.1) != (yj > p.1)) && (p.0 < (xj - xi) * (p.1 - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Merge interior holes into a simple outer polygon via horizontal visibility bridges
/// so `push_polygon_ear_clip` can triangulate polygons with holes cleanly.
fn merge_polygon_holes(exterior: &[(f64, f64)], holes: &[Vec<(f64, f64)>]) -> Vec<(f64, f64)> {
    let mut poly = exterior.to_vec();
    if holes.is_empty() || poly.len() < 3 {
        return poly;
    }
    if signed_area(&poly) < 0.0 {
        poly.reverse();
    }
    struct HoleRing {
        max_x: f64,
        max_idx: usize,
        ring: Vec<(f64, f64)>,
    }

    let mut ordered_holes: Vec<HoleRing> = holes
        .iter()
        .filter(|h| h.len() >= 3)
        .map(|h| {
            let mut ring = h.clone();
            if signed_area(&ring) > 0.0 {
                ring.reverse();
            }
            let (max_i, max_x) =
                ring.iter()
                    .enumerate()
                    .fold((0, f64::NEG_INFINITY), |(bi, bx), (i, &(x, _))| {
                        if x > bx { (i, x) } else { (bi, bx) }
                    });
            HoleRing {
                max_x,
                max_idx: max_i,
                ring,
            }
        })
        .collect();
    ordered_holes.sort_by(|a, b| b.max_x.total_cmp(&a.max_x));

    for HoleRing {
        max_idx: m_idx,
        ring: hole,
        ..
    } in ordered_holes
    {
        let m = hole[m_idx];
        let mut best_ix = f64::INFINITY;
        let mut best_edge = 0usize;
        let mut found_edge = false;
        let n = poly.len();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            if (a.1 <= m.1 && b.1 > m.1) || (b.1 <= m.1 && a.1 > m.1) {
                let t = (m.1 - a.1) / (b.1 - a.1);
                let ix = a.0 + t * (b.0 - a.0);
                if ix >= m.0 - 1e-9 && ix < best_ix {
                    best_ix = ix;
                    best_edge = i;
                    found_edge = true;
                }
            }
        }
        let target_idx = if found_edge {
            let a = poly[best_edge];
            let b = poly[(best_edge + 1) % n];
            let mut candidate = if a.0 >= b.0 {
                best_edge
            } else {
                (best_edge + 1) % n
            };
            let p_ray = (best_ix, m.1);
            let p_cand = poly[candidate];
            let mut best_angle = f64::INFINITY;
            for (k, &vk) in poly.iter().enumerate() {
                if k == candidate || (vk.0 - m.0).abs() < 1e-12 && (vk.1 - m.1).abs() < 1e-12 {
                    continue;
                }
                if point_in_tri(vk, m, p_ray, p_cand) {
                    let ang = (vk.1 - m.1).abs().atan2((vk.0 - m.0).max(1e-12));
                    if ang < best_angle {
                        best_angle = ang;
                        candidate = k;
                    }
                }
            }
            candidate
        } else {
            poly.iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.0 - m.0).hypot(a.1 - m.1);
                    let db = (b.0 - m.0).hypot(b.1 - m.1);
                    da.total_cmp(&db)
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let mut merged = Vec::with_capacity(poly.len() + hole.len() + 2);
        merged.extend_from_slice(&poly[..=target_idx]);
        for k in 0..hole.len() {
            merged.push(hole[(m_idx + k) % hole.len()]);
        }
        merged.push(hole[m_idx]);
        merged.push(poly[target_idx]);
        merged.extend_from_slice(&poly[target_idx + 1..]);
        poly = merged;
    }

    poly
}

fn fill_polygon_with_hatch(
    sb: &mut SceneBuilder<'_>,
    pts: &[(f64, f64)],
    holes: &[Vec<(f64, f64)>],
    fill: Option<&FillStyle>,
    stroke: Option<&StrokeStyle>,
    default_hatch: HatchPattern,
) {
    if let Some(f) = fill {
        let col = color_to_arr(f.color, f.alpha);
        if col[3] > 0.0 {
            if holes.is_empty() {
                push_polygon_ear_clip(&mut sb.b2, pts, col);
            } else {
                let merged = merge_polygon_holes(pts, holes);
                push_polygon_ear_clip(&mut sb.b2, &merged, col);
            }
            let eff_h = effective_hatch(f.effective_hatch(), default_hatch);
            if !eff_h.is_none() {
                let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
                let hcol = resolve_hatch_color(f.color, edge_col, sb.theme, f.alpha);
                push_hatch_polygon(&mut sb.b2, pts, eff_h, hcol);
            }
        }
    }
}

fn raster_fingerprint(width: u32, height: u32, rgba: &[u8], alpha: f32) -> u64 {
    let mut h = DefaultHasher::new();
    0x444c_5241_5354_u64.hash(&mut h);
    width.hash(&mut h);
    height.hash(&mut h);
    alpha.to_bits().hash(&mut h);
    rgba.hash(&mut h);
    h.finish()
}

struct WgpuDisplayPainter<'a, 's> {
    sb: &'a mut SceneBuilder<'s>,
    base_clip: Option<Rect>,
    default_hatch: HatchPattern,
    clip_stack: Vec<Option<Rect>>,
    recording_stack: Vec<RecordedGroup>,
    group_recorded: Vec<bool>,
}

impl WgpuDisplayPainter<'_, '_> {
    #[inline]
    fn active_clip(&self) -> Option<Rect> {
        self.clip_stack.last().copied().unwrap_or(self.base_clip)
    }
}

impl<'a> DisplayListVisitor<'a> for WgpuDisplayPainter<'_, '_> {
    type Error = WgpuError;

    fn polyline(
        &mut self,
        points: &[[f64; 2]],
        stroke: &'a StrokeStyle,
        closed: bool,
    ) -> Result<(), Self::Error> {
        if let Some(rec) = self.recording_stack.last_mut() {
            rec.cmds.push(RecordedCmd::Polyline {
                points: points.to_vec(),
                stroke: stroke.clone(),
                closed,
            });
            return Ok(());
        }
        let dashes = stroke.normalized_dashes();
        let dash_opt = (!dashes.is_empty()).then_some(dashes.as_slice());
        let col = color_to_arr(stroke.color, stroke.alpha);
        let mut mapped: Vec<(f64, f64)> = Vec::with_capacity(points.len() + usize::from(closed));
        mapped.extend(points.iter().map(|&[x, y]| (x, y)));
        if closed {
            mapped.push(mapped[0]);
        }
        self.sb.b2.push_polyline_styled(
            &mapped,
            stroke.width_pt,
            LineStyle::Solid,
            (dash_opt, None),
            Some(stroke.cap),
            col,
        );
        Ok(())
    }

    fn polygon(
        &mut self,
        rings: PolygonRings<'_>,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        if let Some(rec) = self.recording_stack.last_mut() {
            rec.cmds.push(RecordedCmd::Polygon {
                exterior: rings.exterior.to_vec(),
                holes: rings.holes().map(|h| h.to_vec()).collect(),
                fill: fill.cloned(),
                stroke: stroke.cloned(),
            });
            return Ok(());
        }
        let ext: Vec<(f64, f64)> = rings.exterior.iter().map(|&[x, y]| (x, y)).collect();
        let mapped_holes: Vec<Vec<(f64, f64)>> = rings
            .holes()
            .map(|h| h.iter().map(|&[x, y]| (x, y)).collect())
            .collect();
        fill_polygon_with_hatch(
            self.sb,
            &ext,
            &mapped_holes,
            fill,
            stroke,
            self.default_hatch,
        );
        if let Some(st) = stroke {
            stroke_ring(self.sb, &ext, st);
            for h in &mapped_holes {
                stroke_ring(self.sb, h, st);
            }
        }
        Ok(())
    }

    fn circle(
        &mut self,
        [pcx, pcy]: [f64; 2],
        [rx, ry]: [f64; 2],
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        if let Some(rec) = self.recording_stack.last_mut() {
            rec.cmds.push(RecordedCmd::Circle {
                center: [pcx, pcy],
                radii: [rx, ry],
                fill: fill.cloned(),
                stroke: stroke.cloned(),
            });
            return Ok(());
        }
        let is_circle = (rx - ry).abs() < 0.05;
        if is_circle {
            if let Some(f) = fill {
                let col = color_to_arr(f.color, f.alpha);
                if col[3] > 0.0 {
                    push_circle_fill(&mut self.sb.b2, pcx, pcy, rx, 64, col);
                    let eff_h = effective_hatch(f.effective_hatch(), self.default_hatch);
                    if !eff_h.is_none() {
                        let pts: Vec<(f64, f64)> = sample_ellipse_points(pcx, pcy, rx, ry, 64)
                            .into_iter()
                            .map(|[x, y]| (x, y))
                            .collect();
                        let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
                        let hcol = resolve_hatch_color(f.color, edge_col, self.sb.theme, f.alpha);
                        push_hatch_polygon(&mut self.sb.b2, &pts, eff_h, hcol);
                    }
                }
            }
            if let Some(st) = stroke.filter(|s| s.is_visible()) {
                let dashes = st.normalized_dashes();
                if dashes.is_empty() {
                    push_circle_outline(
                        &mut self.sb.b2,
                        pcx,
                        pcy,
                        rx,
                        64,
                        st.width_pt,
                        color_to_arr(st.color, st.alpha),
                    );
                } else {
                    let ring: Vec<(f64, f64)> = sample_ellipse_points(pcx, pcy, rx, ry, 64)
                        .into_iter()
                        .map(|[x, y]| (x, y))
                        .collect();
                    stroke_ring(self.sb, &ring, st);
                }
            }
        } else {
            let ring: Vec<(f64, f64)> = sample_ellipse_points(pcx, pcy, rx, ry, 64)
                .into_iter()
                .map(|[x, y]| (x, y))
                .collect();
            fill_polygon_with_hatch(self.sb, &ring, &[], fill, stroke, self.default_hatch);
            if let Some(st) = stroke {
                stroke_ring(self.sb, &ring, st);
            }
        }
        Ok(())
    }

    fn rect(
        &mut self,
        r: MappedRect,
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        if let Some(rec) = self.recording_stack.last_mut() {
            rec.cmds.push(RecordedCmd::Rect {
                rect: r,
                fill: fill.cloned(),
                stroke: stroke.cloned(),
            });
            return Ok(());
        }
        if let Some(f) = fill {
            let col = color_to_arr(f.color, f.alpha);
            if col[3] > 0.0 {
                self.sb.b2.push_rect(r.x, r.y, r.width, r.height, col);
                let eff_h = effective_hatch(f.effective_hatch(), self.default_hatch);
                if !eff_h.is_none() {
                    let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
                    let hcol = resolve_hatch_color(f.color, edge_col, self.sb.theme, f.alpha);
                    push_hatch_rect(&mut self.sb.b2, r.x, r.y, r.width, r.height, eff_h, hcol);
                }
            }
        }
        if let Some(st) = stroke.filter(|s| s.is_visible()) {
            let dashes = st.normalized_dashes();
            if dashes.is_empty() {
                self.sb.b2.push_rect_outline(
                    r.x,
                    r.y,
                    r.width,
                    r.height,
                    st.width_pt,
                    color_to_arr(st.color, st.alpha),
                );
            } else {
                let ring = [
                    (r.x, r.y),
                    (r.x + r.width, r.y),
                    (r.x + r.width, r.y + r.height),
                    (r.x, r.y + r.height),
                ];
                stroke_ring(self.sb, &ring, st);
            }
        }
        Ok(())
    }

    fn path(
        &mut self,
        segments: &[PathSeg],
        fill: Option<&'a FillStyle>,
        fill_rule: PathFillRule,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        if let Some(rec) = self.recording_stack.last_mut() {
            rec.cmds.push(RecordedCmd::Path {
                segments: segments.to_vec(),
                fill: fill.cloned(),
                fill_rule,
                stroke: stroke.cloned(),
            });
            return Ok(());
        }
        let has_fill = fill.is_some_and(|f| f.effective_alpha() > 0.0);
        let multi_subpath = segments
            .iter()
            .filter(|s| matches!(s, PathSeg::MoveTo(_)))
            .count()
            > 1;
        if has_fill && (fill_rule == PathFillRule::EvenOdd || multi_subpath) {
            let active_clip = self.active_clip();
            if let Some(img) =
                rasterize_path_to_image(segments, fill, fill_rule, stroke, active_clip)
            {
                self.sb.push_image(img);
                self.sb.begin_2d(active_clip);
                return Ok(());
            }
        }
        let subpaths = flatten_path_subpaths(segments, 0.25);
        if subpaths.is_empty() {
            return Ok(());
        }
        if let Some(f) = fill
            && f.effective_alpha() > 0.0
        {
            let rings: Vec<Vec<(f64, f64)>> = subpaths
                .iter()
                .filter(|(pts, _)| pts.len() >= 3)
                .map(|(pts, _)| pts.iter().map(|&[x, y]| (x, y)).collect())
                .collect();
            if !rings.is_empty() {
                if rings.len() == 1 {
                    fill_polygon_with_hatch(
                        self.sb,
                        &rings[0],
                        &[],
                        fill,
                        stroke,
                        self.default_hatch,
                    );
                } else {
                    let mut areas: Vec<(usize, f64)> = rings
                        .iter()
                        .enumerate()
                        .map(|(i, r)| (i, signed_area(r).abs()))
                        .collect();
                    areas.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let mut used = vec![false; rings.len()];
                    for &(idx, _) in &areas {
                        if used[idx] {
                            continue;
                        }
                        used[idx] = true;
                        let ext = &rings[idx];
                        let mut holes = Vec::new();
                        for &(j, _) in &areas {
                            if !used[j] && point_in_polygon(rings[j][0], ext) {
                                used[j] = true;
                                holes.push(rings[j].clone());
                            }
                        }
                        fill_polygon_with_hatch(
                            self.sb,
                            ext,
                            &holes,
                            fill,
                            stroke,
                            self.default_hatch,
                        );
                    }
                }
            }
        }
        if let Some(st) = stroke.filter(|s| s.is_visible()) {
            let dashes = st.normalized_dashes();
            let dash_opt = (!dashes.is_empty()).then_some(dashes.as_slice());
            let col = color_to_arr(st.color, st.alpha);
            for (pts, closed) in &subpaths {
                if pts.len() < 2 {
                    continue;
                }
                let mut mapped: Vec<(f64, f64)> =
                    Vec::with_capacity(pts.len() + usize::from(*closed));
                mapped.extend(pts.iter().map(|&[x, y]| (x, y)));
                if *closed {
                    mapped.push(mapped[0]);
                }
                self.sb.b2.push_polyline_styled(
                    &mapped,
                    st.width_pt,
                    LineStyle::Solid,
                    (dash_opt, None),
                    Some(st.cap),
                    col,
                );
            }
        }
        Ok(())
    }

    fn text(&mut self, t: ResolvedText<'a>) -> Result<(), Self::Error> {
        self.sb.labels.push(TextLabel {
            text: t.text.to_string(),
            x_pt: t.x,
            y_pt: t.center_y(),
            font_size_pt: t.style.font_size_pt,
            weight: t.style.font_weight(),
            color: t.style.effective_color(),
            align: t.style.ha,
            rotation_deg: t.rotation_deg,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: t.style.italic,
        });
        Ok(())
    }

    fn raster(&mut self, raster: ResolvedRaster<'_>) -> Result<(), Self::Error> {
        let oriented = raster.to_oriented_rgba();
        let key = raster_fingerprint(
            raster.width,
            raster.height,
            &oriented,
            raster.effective_alpha,
        );
        let active_clip = self.active_clip();
        let m = raster.rect;
        self.sb.push_image(DrawBatchImage {
            scissor: active_clip,
            data_axes_id: None,
            rect_pt: Rect {
                x: m.x,
                y: m.y,
                width: m.width,
                height: m.height,
            },
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            nearest: raster.interpolation == Interpolation::Nearest,
            preserve_coverage: false,
            texture_key: key,
            width: raster.width,
            height: raster.height,
            rgba_pixels: Some(Arc::new(oriented)),
            rotation_deg: raster.rotation_deg as f32,
        });
        self.sb.begin_2d(active_clip);
        Ok(())
    }

    fn push_clip(&mut self, rect: Option<MappedRect>) -> Result<bool, Self::Error> {
        let active_clip = self.active_clip();
        let next_clip = if let Some(m) = rect {
            let r = Rect {
                x: m.x,
                y: m.y,
                width: m.width,
                height: m.height,
            };
            Some(match active_clip {
                Some(a) => intersect_rects(a, r),
                None => r,
            })
        } else {
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
            })
        };
        self.clip_stack.push(next_clip);
        self.sb.begin_2d(next_clip);
        Ok(true)
    }

    fn pop_clip(&mut self) {
        self.clip_stack.pop();
        let restored = self.active_clip();
        self.sb.begin_2d(restored);
    }

    fn enter_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        opacity: f32,
    ) -> Result<(), Self::Error> {
        let record = !self.recording_stack.is_empty() || opacity < 0.9999;
        self.group_recorded.push(record);
        if record {
            self.recording_stack.push(RecordedGroup {
                opacity,
                cmds: Vec::new(),
            });
        }
        Ok(())
    }

    fn leave_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        _opacity: f32,
    ) -> Result<(), Self::Error> {
        if self.group_recorded.pop() == Some(true)
            && let Some(group) = self.recording_stack.pop()
        {
            if let Some(parent) = self.recording_stack.last_mut() {
                parent.cmds.push(RecordedCmd::Group(group));
            } else {
                let active_clip = self.active_clip();
                if let Some(img) = rasterize_group_to_image(&group, active_clip) {
                    self.sb.push_image(img);
                    self.sb.begin_2d(active_clip);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_polygon_holes_produces_valid_bridged_ring() {
        let outer = vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        let hole = vec![(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)];
        let merged = merge_polygon_holes(&outer, &[hole]);
        // Outer (4) + Hole (4) + 2 bridge vertices = 10 vertices
        assert_eq!(merged.len(), 10);
        // Area of merged ring equals outer area (100) minus hole area (16) = 84
        let area = signed_area(&merged).abs();
        assert!((area - 84.0).abs() < 1e-6, "unexpected area: {area}");
    }
}
