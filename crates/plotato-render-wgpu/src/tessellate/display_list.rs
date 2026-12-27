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
    CoordSpace, DisplayList, DisplayRect, FillStyle, PaintCmd, StrokeStyle,
    ordered_command_indices, sample_arc_points, sample_ellipse_points, sample_wedge_polygon,
    split_finite_subpaths,
};
use plotato_layout::Rect;
use plotato_style::{HatchPattern, LineStyle, valign_center_y};

use crate::WgpuError;
use crate::scene::DrawBatchImage;
use crate::tessellate_v2::{push_circle_fill, push_circle_outline, push_polygon_ear_clip};
use crate::tessellate_v3::{
    effective_hatch, push_hatch_polygon, push_hatch_rect, resolve_hatch_color,
};
use crate::text::TextLabel;

use super::{DataMapper2D, SceneBuilder, color_to_arr};

/// Coordinate viewport for tessellating a [`DisplayList`] into a [`SceneBuilder`].
pub(crate) struct WgpuDisplayViewport<'a> {
    pub(crate) plot_box: Rect,
    pub(crate) data_mapper: Option<&'a DataMapper2D<'a>>,
}

impl<'a> WgpuDisplayViewport<'a> {
    #[inline]
    pub(crate) fn cartesian(mapper: &'a DataMapper2D<'a>) -> Self {
        Self {
            plot_box: mapper.plot_box,
            data_mapper: Some(mapper),
        }
    }

    /// Plot-rect-only viewport (suitable for 3D axes or `AxesFraction` overlays).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn plot_rect_only(plot_box: Rect) -> Self {
        Self {
            plot_box,
            data_mapper: None,
        }
    }

    fn map_point(&self, x: f64, y: f64, space: CoordSpace) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match space {
            CoordSpace::Data => self.data_mapper?.map_point(x, y),
            CoordSpace::AxesFraction => {
                let px = self.plot_box.x + x * self.plot_box.width;
                let py = self.plot_box.y + (1.0 - y) * self.plot_box.height;
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
            CoordSpace::PointsOffsetFromData { x: ax, y: ay } => {
                let (ox, oy) = self.data_mapper?.map_point(ax, ay)?;
                let px = ox + x;
                let py = oy - y;
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
        }
    }

    fn map_radii(&self, cx: f64, cy: f64, radius: f64, space: CoordSpace) -> Option<(f64, f64)> {
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let r = radius.abs();
        match space {
            CoordSpace::Data => {
                let mapper = self.data_mapper?;
                let (pcx, pcy) = mapper.map_point(cx, cy)?;
                let rx = mapper
                    .map_point(cx + r, cy)
                    .or_else(|| mapper.map_point(cx - r, cy))
                    .map(|(px, _)| (px - pcx).abs())?;
                let ry = mapper
                    .map_point(cx, cy + r)
                    .or_else(|| mapper.map_point(cx, cy - r))
                    .map(|(_, py)| (py - pcy).abs())?;
                (rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0).then_some((rx, ry))
            }
            CoordSpace::AxesFraction => {
                let rx = r * self.plot_box.width;
                let ry = r * self.plot_box.height;
                (rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0).then_some((rx, ry))
            }
            CoordSpace::PointsOffsetFromData { .. } => Some((r, r)),
        }
    }

    fn map_rect(&self, rect: DisplayRect, space: CoordSpace) -> Option<(Rect, bool, bool)> {
        if !rect.is_finite() {
            return None;
        }
        let ([x0, y0], [x1, y1]) = rect.corners();
        let (px0, py0) = self.map_point(x0, y0, space)?;
        let (px1, py1) = self.map_point(x1, y1, space)?;
        let rx = px0.min(px1);
        let ry = py0.min(py1);
        let rw = (px1 - px0).abs();
        let rh = (py1 - py0).abs();
        if !rw.is_finite() || !rh.is_finite() || rw <= 0.0 || rh <= 0.0 {
            return None;
        }
        let flip_x = px1 < px0;
        let flip_y = py1 > py0;
        Some((
            Rect {
                x: rx,
                y: ry,
                width: rw,
                height: rh,
            },
            flip_x,
            flip_y,
        ))
    }
}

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
    let vp = WgpuDisplayViewport::cartesian(mapper);
    paint_display_list_viewport(sb, dl, &vp, default_hatch)
}

/// Tessellate a [`DisplayList`] using only a plot rect (for 3D axes or `AxesFraction` overlays).
#[allow(dead_code)]
pub(crate) fn paint_display_list_in_rect(
    sb: &mut SceneBuilder<'_>,
    dl: &DisplayList,
    plot_box: Rect,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let vp = WgpuDisplayViewport::plot_rect_only(plot_box);
    paint_display_list_viewport(sb, dl, &vp, default_hatch)
}

fn paint_display_list_viewport(
    sb: &mut SceneBuilder<'_>,
    dl: &DisplayList,
    vp: &WgpuDisplayViewport<'_>,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    if dl.commands.is_empty() {
        return Ok(());
    }
    let mut clip_stack = vec![vp.plot_box];
    paint_commands(sb, &dl.commands, vp, default_hatch, &mut clip_stack)?;
    sb.begin_2d(Some(vp.plot_box));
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
        dash_opt,
        None,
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

/// Merge interior holes into a simple outer polygon via horizontal visibility bridges
/// so `push_polygon_ear_clip` can triangulate polygons with holes cleanly.
fn merge_polygon_holes(exterior: &[(f64, f64)], holes: &[Vec<(f64, f64)>]) -> Vec<(f64, f64)> {
    let mut poly = exterior.to_vec();
    if holes.is_empty() || poly.len() < 3 {
        return poly;
    }
    // Normalize outer ring to positive signed area (CCW in math coords / CW in y-down).
    if signed_area(&poly) < 0.0 {
        poly.reverse();
    }
    struct HoleRing {
        max_x: f64,
        max_idx: usize,
        ring: Vec<(f64, f64)>,
    }

    // Sort holes by rightmost vertex descending so inner bridges never cross unmerged holes.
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
        // Cast horizontal ray (+x) from m to find closest intersection with poly.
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
            // Check if any reflex/other vertex lies inside triangle (m, p_ray, p_cand).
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
            // Fallback: nearest outer vertex to m.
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

fn paint_commands(
    sb: &mut SceneBuilder<'_>,
    commands: &[PaintCmd],
    vp: &WgpuDisplayViewport<'_>,
    default_hatch: HatchPattern,
    clip_stack: &mut Vec<Rect>,
) -> Result<(), WgpuError> {
    let order = ordered_command_indices(commands);
    let initial_depth = clip_stack.len();

    for idx in order {
        let active_clip = *clip_stack.last().unwrap_or(&vp.plot_box);
        match &commands[idx] {
            PaintCmd::Polyline {
                points,
                stroke,
                closed,
                space,
            } => {
                if !stroke.is_visible() || points.len() < 2 {
                    continue;
                }
                let dashes = stroke.normalized_dashes();
                let dash_opt = (!dashes.is_empty()).then_some(dashes.as_slice());
                let col = color_to_arr(stroke.color, stroke.alpha);
                for sub in split_finite_subpaths(points) {
                    let mut mapped: Vec<(f64, f64)> = sub
                        .iter()
                        .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                        .collect();
                    if mapped.len() < 2 {
                        continue;
                    }
                    if *closed {
                        mapped.push(mapped[0]);
                    }
                    sb.b2.push_polyline_styled(
                        &mapped,
                        stroke.width_pt,
                        LineStyle::Solid,
                        dash_opt,
                        None,
                        Some(stroke.cap),
                        col,
                    );
                }
            }
            PaintCmd::Polygon {
                exterior,
                holes,
                fill,
                stroke,
                space,
            } => {
                let ext: Vec<(f64, f64)> = exterior
                    .iter()
                    .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                    .collect();
                if ext.len() < 3 {
                    continue;
                }
                let mapped_holes: Vec<Vec<(f64, f64)>> = holes
                    .iter()
                    .filter_map(|h| {
                        let pts: Vec<(f64, f64)> = h
                            .iter()
                            .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                            .collect();
                        (pts.len() >= 3).then_some(pts)
                    })
                    .collect();
                fill_polygon_with_hatch(
                    sb,
                    &ext,
                    &mapped_holes,
                    fill.as_ref(),
                    stroke.as_ref(),
                    default_hatch,
                );
                if let Some(st) = stroke.as_ref() {
                    stroke_ring(sb, &ext, st);
                    for h in &mapped_holes {
                        stroke_ring(sb, h, st);
                    }
                }
            }
            PaintCmd::Circle {
                cx,
                cy,
                radius,
                fill,
                stroke,
                space,
            } => {
                let Some((pcx, pcy)) = vp.map_point(*cx, *cy, *space) else {
                    continue;
                };
                let Some((rx, ry)) = vp.map_radii(*cx, *cy, *radius, *space) else {
                    continue;
                };
                let is_circle = (rx - ry).abs() < 0.05;
                if is_circle {
                    if let Some(f) = fill.as_ref() {
                        let col = color_to_arr(f.color, f.alpha);
                        if col[3] > 0.0 {
                            push_circle_fill(&mut sb.b2, pcx, pcy, rx, 64, col);
                            let eff_h = effective_hatch(f.effective_hatch(), default_hatch);
                            if !eff_h.is_none() {
                                let pts: Vec<(f64, f64)> =
                                    sample_ellipse_points(pcx, pcy, rx, ry, 64)
                                        .into_iter()
                                        .map(|[x, y]| (x, y))
                                        .collect();
                                let edge_col =
                                    stroke.as_ref().filter(|s| s.is_visible()).map(|s| s.color);
                                let hcol =
                                    resolve_hatch_color(f.color, edge_col, sb.theme, f.alpha);
                                push_hatch_polygon(&mut sb.b2, &pts, eff_h, hcol);
                            }
                        }
                    }
                    if let Some(st) = stroke.as_ref().filter(|s| s.is_visible()) {
                        let dashes = st.normalized_dashes();
                        if dashes.is_empty() {
                            push_circle_outline(
                                &mut sb.b2,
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
                            stroke_ring(sb, &ring, st);
                        }
                    }
                } else {
                    let ring: Vec<(f64, f64)> = sample_ellipse_points(pcx, pcy, rx, ry, 64)
                        .into_iter()
                        .map(|[x, y]| (x, y))
                        .collect();
                    fill_polygon_with_hatch(
                        sb,
                        &ring,
                        &[],
                        fill.as_ref(),
                        stroke.as_ref(),
                        default_hatch,
                    );
                    if let Some(st) = stroke.as_ref() {
                        stroke_ring(sb, &ring, st);
                    }
                }
            }
            PaintCmd::Arc {
                cx,
                cy,
                radius,
                start_deg,
                end_deg,
                stroke,
                space,
            } => {
                if !stroke.is_visible() {
                    continue;
                }
                let Some((pcx, pcy)) = vp.map_point(*cx, *cy, *space) else {
                    continue;
                };
                let Some((rx, ry)) = vp.map_radii(*cx, *cy, *radius, *space) else {
                    continue;
                };
                let pts: Vec<(f64, f64)> =
                    sample_arc_points(pcx, pcy, rx, ry, *start_deg, *end_deg)
                        .into_iter()
                        .map(|[x, y]| (x, y))
                        .collect();
                if pts.len() < 2 {
                    continue;
                }
                let dashes = stroke.normalized_dashes();
                let dash_opt = (!dashes.is_empty()).then_some(dashes.as_slice());
                sb.b2.push_polyline_styled(
                    &pts,
                    stroke.width_pt,
                    LineStyle::Solid,
                    dash_opt,
                    None,
                    Some(stroke.cap),
                    color_to_arr(stroke.color, stroke.alpha),
                );
            }
            PaintCmd::Wedge {
                cx,
                cy,
                radius,
                inner_radius,
                start_deg,
                end_deg,
                fill,
                stroke,
                space,
            } => {
                let Some((pcx, pcy)) = vp.map_point(*cx, *cy, *space) else {
                    continue;
                };
                let Some((rx, ry)) = vp.map_radii(*cx, *cy, *radius, *space) else {
                    continue;
                };
                let (irx, iry) = if *inner_radius > 0.0 {
                    vp.map_radii(*cx, *cy, *inner_radius, *space)
                        .unwrap_or((0.0, 0.0))
                } else {
                    (0.0, 0.0)
                };
                let ring: Vec<(f64, f64)> =
                    sample_wedge_polygon(pcx, pcy, rx, ry, irx, iry, *start_deg, *end_deg)
                        .into_iter()
                        .map(|[x, y]| (x, y))
                        .collect();
                if ring.len() < 3 {
                    continue;
                }
                fill_polygon_with_hatch(
                    sb,
                    &ring,
                    &[],
                    fill.as_ref(),
                    stroke.as_ref(),
                    default_hatch,
                );
                if let Some(st) = stroke.as_ref() {
                    stroke_ring(sb, &ring, st);
                }
            }
            PaintCmd::Rect {
                rect,
                fill,
                stroke,
                space,
            } => {
                let Some((r, _, _)) = vp.map_rect(*rect, *space) else {
                    continue;
                };
                if let Some(f) = fill.as_ref() {
                    let col = color_to_arr(f.color, f.alpha);
                    if col[3] > 0.0 {
                        sb.b2.push_rect(r.x, r.y, r.width, r.height, col);
                        let eff_h = effective_hatch(f.effective_hatch(), default_hatch);
                        if !eff_h.is_none() {
                            let edge_col =
                                stroke.as_ref().filter(|s| s.is_visible()).map(|s| s.color);
                            let hcol = resolve_hatch_color(f.color, edge_col, sb.theme, f.alpha);
                            push_hatch_rect(&mut sb.b2, r.x, r.y, r.width, r.height, eff_h, hcol);
                        }
                    }
                }
                if let Some(st) = stroke.as_ref().filter(|s| s.is_visible()) {
                    let dashes = st.normalized_dashes();
                    if dashes.is_empty() {
                        sb.b2.push_rect_outline(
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
                        stroke_ring(sb, &ring, st);
                    }
                }
            }
            PaintCmd::Text {
                x,
                y,
                text,
                style,
                space,
            } => {
                if text.is_empty() || style.effective_alpha() <= 0.0 {
                    continue;
                }
                let Some((px, py)) = vp.map_point(*x, *y, *space) else {
                    continue;
                };
                let n_lines = text.split('\n').count().max(1);
                let cy = valign_center_y(py, style.va, style.font_size_pt, n_lines);
                sb.labels.push(TextLabel {
                    text: text.clone(),
                    x_pt: px,
                    y_pt: cy,
                    font_size_pt: style.font_size_pt,
                    weight: style.font_weight(),
                    color: style.effective_color(),
                    align: style.ha,
                    rotation_deg: if style.rotation_deg.is_finite() {
                        style.rotation_deg
                    } else {
                        0.0
                    },
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: style.italic,
                });
            }
            PaintCmd::Raster {
                rect,
                width,
                height,
                rgba,
                alpha,
                interpolation,
                space,
            } => {
                let w = *width as usize;
                let h = *height as usize;
                if w == 0 || h == 0 || rgba.len() != w * h * 4 {
                    continue;
                }
                let eff_alpha = alpha.clamp(0.0, 1.0);
                if eff_alpha <= 0.0 {
                    continue;
                }
                let Some((r, flip_x, flip_y)) = vp.map_rect(*rect, *space) else {
                    continue;
                };
                let mut oriented = Vec::with_capacity(w * h * 4);
                for py_r in 0..h {
                    let src_r = if flip_y { h - 1 - py_r } else { py_r };
                    for px_c in 0..w {
                        let src_c = if flip_x { w - 1 - px_c } else { px_c };
                        let base = (src_r * w + src_c) * 4;
                        let a = ((rgba[base + 3] as f32) * eff_alpha)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        oriented.extend_from_slice(&[
                            rgba[base],
                            rgba[base + 1],
                            rgba[base + 2],
                            a,
                        ]);
                    }
                }
                let key = raster_fingerprint(*width, *height, &oriented, eff_alpha);
                sb.push_image(DrawBatchImage {
                    scissor: Some(active_clip),
                    data_axes_id: None,
                    rect_pt: r,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    nearest: *interpolation == Interpolation::Nearest,
                    preserve_coverage: false,
                    texture_key: key,
                    width: *width,
                    height: *height,
                    rgba_pixels: Some(Arc::new(oriented)),
                });
                sb.begin_2d(Some(active_clip));
            }
            PaintCmd::PushClip { rect, space } => {
                let next_clip = if let Some((r, _, _)) = vp.map_rect(*rect, *space) {
                    intersect_rects(active_clip, r)
                } else {
                    Rect {
                        x: active_clip.x,
                        y: active_clip.y,
                        width: 0.0,
                        height: 0.0,
                    }
                };
                clip_stack.push(next_clip);
                sb.begin_2d(Some(next_clip));
            }
            PaintCmd::PopClip => {
                if clip_stack.len() > initial_depth {
                    clip_stack.pop();
                    let restored = *clip_stack.last().unwrap_or(&vp.plot_box);
                    sb.begin_2d(Some(restored));
                }
            }
            PaintCmd::Group { commands, .. } => {
                paint_commands(sb, commands, vp, default_hatch, clip_stack)?;
            }
        }
    }

    if clip_stack.len() > initial_depth {
        clip_stack.truncate(initial_depth);
        let restored = *clip_stack.last().unwrap_or(&vp.plot_box);
        sb.begin_2d(Some(restored));
    }
    Ok(())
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
