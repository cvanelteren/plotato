//! Shared pure geometry, viewport mapping, bounds, and draw-order helpers for [`super::DisplayList`].

use super::command::{CoordSpace, DisplayRect, PaintCmd, PathSeg};
use super::resample::AxisScaleTransform;
use std::f64::consts::PI;

/// Axis-aligned rectangle resolved into y-down screen points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MappedRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    /// `true` when the resolved x-axis is inverted (`x + width` mapped left of `x`).
    pub flip_x: bool,
    /// `true` when the resolved y-axis is inverted (`y + height` mapped below `y`).
    pub flip_y: bool,
    /// Resolved first corner `(x, y)` in screen points.
    pub p0: [f64; 2],
    /// Resolved opposite corner `(x + width, y + height)` in screen points.
    pub p1: [f64; 2],
}

impl MappedRect {
    /// Project opposite corners to `f32` pixel coordinates using `(sx, sy)` scale factors.
    #[inline]
    pub fn to_px(self, sx: f64, sy: f64) -> Option<(f32, f32, f32, f32, bool, bool)> {
        let px0 = (self.p0[0] * sx) as f32;
        let py0 = (self.p0[1] * sy) as f32;
        let px1 = (self.p1[0] * sx) as f32;
        let py1 = (self.p1[1] * sy) as f32;
        if !px0.is_finite() || !py0.is_finite() || !px1.is_finite() || !py1.is_finite() {
            return None;
        }
        let rx = px0.min(px1);
        let ry = py0.min(py1);
        let rw = (px1 - px0).abs();
        let rh = (py1 - py0).abs();
        if !rw.is_finite() || !rh.is_finite() || rw <= 0.0 || rh <= 0.0 {
            return None;
        }
        Some((rx, ry, rw, rh, px1 < px0, py1 > py0))
    }
}

/// Coordinate viewport resolving [`CoordSpace`] geometry into y-down typographic points.
pub struct DisplayListViewport<'a, F = fn(f64, f64) -> Option<[f64; 2]>> {
    pub plot_x: f64,
    pub plot_y: f64,
    pub plot_width: f64,
    pub plot_height: f64,
    map_data: Option<F>,
    scales: Option<AxisScaleTransform<'a>>,
    canvas_bounds: Option<(f64, f64, f64, f64)>,
}

impl<'a, F> DisplayListViewport<'a, F>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
{
    /// Create a viewport backed by a 2D data-to-point mapper closure.
    #[inline]
    pub fn new(plot_x: f64, plot_y: f64, plot_width: f64, plot_height: f64, map_data: F) -> Self {
        Self {
            plot_x,
            plot_y,
            plot_width,
            plot_height,
            map_data: Some(map_data),
            scales: None,
            canvas_bounds: None,
        }
    }

    /// Attach exact axis scale metadata so non-affine rasters resample accurately.
    #[inline]
    pub fn with_scales(mut self, scales: AxisScaleTransform<'a>) -> Self {
        self.scales = Some(scales);
        self
    }

    /// Borrow attached axis scale metadata, if any.
    #[inline]
    pub fn scales(&self) -> Option<AxisScaleTransform<'a>> {
        self.scales
    }

    /// Attach full figure/page canvas bounds `(x, y, width, height)` in points so
    /// unclipped (`clip_on == false`) non-affine rasters resample across the full
    /// visible page rather than truncating at an artificial margin.
    #[inline]
    pub fn with_canvas_bounds(mut self, x: f64, y: f64, width: f64, height: f64) -> Self {
        if x.is_finite()
            && y.is_finite()
            && width.is_finite()
            && height.is_finite()
            && width > 0.0
            && height > 0.0
        {
            self.canvas_bounds = Some((x, y, width, height));
        }
        self
    }

    /// Borrow attached figure/page canvas bounds `(x, y, width, height)`, if any.
    #[inline]
    pub fn canvas_bounds(&self) -> Option<(f64, f64, f64, f64)> {
        self.canvas_bounds
    }

    /// Map a point from `space` into y-down typographic points.
    #[inline]
    pub fn map_point(&self, x: f64, y: f64, space: CoordSpace) -> Option<[f64; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match space {
            CoordSpace::Data => (self.map_data.as_ref()?)(x, y),
            CoordSpace::AxesFraction => {
                let px = self.plot_x + x * self.plot_width;
                let py = self.plot_y + (1.0 - y) * self.plot_height;
                (px.is_finite() && py.is_finite()).then_some([px, py])
            }
            CoordSpace::PointsOffsetFromData { x: ax, y: ay } => {
                let [ox, oy] = (self.map_data.as_ref()?)(ax, ay)?;
                let px = ox + x;
                let py = oy - y;
                (px.is_finite() && py.is_finite()).then_some([px, py])
            }
            CoordSpace::PointsOffsetFromAxesFraction { x: ax, y: ay } => {
                let ox = self.plot_x + ax * self.plot_width;
                let oy = self.plot_y + (1.0 - ay) * self.plot_height;
                let px = ox + x;
                let py = oy - y;
                (px.is_finite() && py.is_finite()).then_some([px, py])
            }
        }
    }

    /// Map a scalar `radius` around `(cx, cy)` in `space` into positive `(rx, ry)` radii in points.
    #[inline]
    pub fn map_radii(&self, cx: f64, cy: f64, radius: f64, space: CoordSpace) -> Option<[f64; 2]> {
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let r = radius.abs();
        match space {
            CoordSpace::Data => {
                let map_data = self.map_data.as_ref()?;
                let [pcx, pcy] = map_data(cx, cy)?;
                let rx = map_data(cx + r, cy)
                    .or_else(|| map_data(cx - r, cy))
                    .map(|p| (p[0] - pcx).abs())?;
                let ry = map_data(cx, cy + r)
                    .or_else(|| map_data(cx, cy - r))
                    .map(|p| (p[1] - pcy).abs())?;
                (rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0).then_some([rx, ry])
            }
            CoordSpace::AxesFraction => {
                let rx = r * self.plot_width;
                let ry = r * self.plot_height;
                (rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0).then_some([rx, ry])
            }
            CoordSpace::PointsOffsetFromData { .. }
            | CoordSpace::PointsOffsetFromAxesFraction { .. } => Some([r, r]),
        }
    }

    /// Map a [`DisplayRect`] in `space` into screen points and orientation flags.
    #[inline]
    pub fn map_rect(&self, rect: DisplayRect, space: CoordSpace) -> Option<MappedRect> {
        if !rect.is_finite() {
            return None;
        }
        let ([x0, y0], [x1, y1]) = rect.corners();
        let p0 = self.map_point(x0, y0, space)?;
        let p1 = self.map_point(x1, y1, space)?;
        let x = p0[0].min(p1[0]);
        let y = p0[1].min(p1[1]);
        let width = (p1[0] - p0[0]).abs();
        let height = (p1[1] - p0[1]).abs();
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return None;
        }
        Some(MappedRect {
            x,
            y,
            width,
            height,
            flip_x: p1[0] < p0[0],
            flip_y: p1[1] > p0[1],
            p0,
            p1,
        })
    }
}

impl DisplayListViewport<'static, fn(f64, f64) -> Option<[f64; 2]>> {
    /// Plot-rect-only viewport (suitable for 3D axes or `AxesFraction` overlays).
    #[inline]
    pub fn plot_rect_only(plot_x: f64, plot_y: f64, plot_width: f64, plot_height: f64) -> Self {
        Self {
            plot_x,
            plot_y,
            plot_width,
            plot_height,
            map_data: None,
            scales: None,
            canvas_bounds: None,
        }
    }
}

/// Rotate a y-down screen point counter-clockwise by `ccw_deg` around `pivot`.
#[inline]
pub fn rotate_screen_pt(p: [f64; 2], pivot: [f64; 2], ccw_deg: f64) -> [f64; 2] {
    let rad = ccw_deg.to_radians();
    let (sn, cs) = rad.sin_cos();
    let lx = p[0] - pivot[0];
    let ly = p[1] - pivot[1];
    [pivot[0] + lx * cs + ly * sn, pivot[1] - lx * sn + ly * cs]
}

/// Re-orient straight-alpha RGBA8 pixels according to axis inversion flags and modulate alpha.
pub fn orient_raster_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    effective_alpha: f32,
    flip_x: bool,
    flip_y: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut oriented = Vec::with_capacity(w * h * 4);
    for py_r in 0..h {
        let src_r = if flip_y { h - 1 - py_r } else { py_r };
        for px_c in 0..w {
            let src_c = if flip_x { w - 1 - px_c } else { px_c };
            let base = (src_r * w + src_c) * 4;
            let a = ((rgba[base + 3] as f32) * effective_alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
            oriented.extend_from_slice(&[rgba[base], rgba[base + 1], rgba[base + 2], a]);
        }
    }
    oriented
}

#[derive(Default)]
struct BoundsAcc {
    xmin: Option<f64>,
    xmax: Option<f64>,
    ymin: Option<f64>,
    ymax: Option<f64>,
}

impl BoundsAcc {
    fn push(&mut self, x: f64, y: f64) {
        if x.is_finite() {
            self.xmin = Some(self.xmin.map_or(x, |v| v.min(x)));
            self.xmax = Some(self.xmax.map_or(x, |v| v.max(x)));
        }
        if y.is_finite() {
            self.ymin = Some(self.ymin.map_or(y, |v| v.min(y)));
            self.ymax = Some(self.ymax.map_or(y, |v| v.max(y)));
        }
    }

    fn finish(self) -> Option<([f64; 2], [f64; 2])> {
        Some(([self.xmin?, self.xmax?], [self.ymin?, self.ymax?]))
    }
}

pub(crate) fn collect_display_list_bounds(commands: &[PaintCmd]) -> Option<([f64; 2], [f64; 2])> {
    let mut acc = BoundsAcc::default();
    collect_cmd_bounds(commands, &mut acc);
    acc.finish()
}

fn collect_cmd_bounds(commands: &[PaintCmd], acc: &mut BoundsAcc) {
    for cmd in commands {
        match cmd {
            PaintCmd::Polyline { points, space, .. } => match *space {
                CoordSpace::Data => {
                    for &[x, y] in points {
                        acc.push(x, y);
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction | CoordSpace::PointsOffsetFromAxesFraction { .. } => {}
            },
            PaintCmd::Polygon {
                exterior,
                holes,
                space,
                ..
            } => match *space {
                CoordSpace::Data => {
                    for &[x, y] in exterior {
                        acc.push(x, y);
                    }
                    for hole in holes {
                        for &[x, y] in hole {
                            acc.push(x, y);
                        }
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction | CoordSpace::PointsOffsetFromAxesFraction { .. } => {}
            },
            PaintCmd::Circle {
                cx,
                cy,
                radius,
                space,
                ..
            }
            | PaintCmd::Arc {
                cx,
                cy,
                radius,
                space,
                ..
            }
            | PaintCmd::Wedge {
                cx,
                cy,
                radius,
                space,
                ..
            } => match *space {
                CoordSpace::Data => {
                    if cx.is_finite() && cy.is_finite() && radius.is_finite() {
                        let r = radius.abs();
                        acc.push(*cx - r, *cy - r);
                        acc.push(*cx + r, *cy + r);
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction | CoordSpace::PointsOffsetFromAxesFraction { .. } => {}
            },
            PaintCmd::Rect { rect, space, .. } | PaintCmd::Raster { rect, space, .. } => {
                match *space {
                    CoordSpace::Data => {
                        if rect.is_finite() {
                            let ([x0, y0], [x1, y1]) = rect.corners();
                            acc.push(x0, y0);
                            acc.push(x1, y1);
                        }
                    }
                    CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                    CoordSpace::AxesFraction | CoordSpace::PointsOffsetFromAxesFraction { .. } => {}
                }
            }
            PaintCmd::Path {
                segments, space, ..
            } => match *space {
                CoordSpace::Data => {
                    for seg in segments {
                        match *seg {
                            PathSeg::MoveTo([x, y]) | PathSeg::LineTo([x, y]) => acc.push(x, y),
                            PathSeg::QuadTo([cx, cy], [x, y]) => {
                                acc.push(cx, cy);
                                acc.push(x, y);
                            }
                            PathSeg::CubicTo([c1x, c1y], [c2x, c2y], [x, y]) => {
                                acc.push(c1x, c1y);
                                acc.push(c2x, c2y);
                                acc.push(x, y);
                            }
                            PathSeg::Close => {}
                        }
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction | CoordSpace::PointsOffsetFromAxesFraction { .. } => {}
            },
            PaintCmd::Text { x, y, space, .. } => match *space {
                CoordSpace::Data => acc.push(*x, *y),
                CoordSpace::PointsOffsetFromData { x: ax, y: ay } => acc.push(ax, ay),
                CoordSpace::AxesFraction | CoordSpace::PointsOffsetFromAxesFraction { .. } => {}
            },
            PaintCmd::PushClip { .. } | PaintCmd::PopClip => {}
            PaintCmd::Group { commands, .. } => collect_cmd_bounds(commands, acc),
        }
    }
}

/// Returns `true` when sibling commands at this level require stable z-order sorting.
#[inline]
pub(crate) fn needs_zorder_sort(commands: &[PaintCmd]) -> bool {
    let has_clips = commands
        .iter()
        .any(|c| matches!(c, PaintCmd::PushClip { .. } | PaintCmd::PopClip));
    if has_clips {
        return false;
    }
    commands.iter().any(|c| {
        matches!(
            c,
            PaintCmd::Group {
                zorder: Some(_),
                ..
            }
        )
    })
}

/// Append sibling command indices in stable draw order into `out` without reallocating.
pub(crate) fn push_ordered_indices(out: &mut Vec<usize>, commands: &[PaintCmd]) {
    let start = out.len();
    out.extend(0..commands.len());
    out[start..].sort_by_key(|&i| match &commands[i] {
        PaintCmd::Group { zorder, .. } => zorder.unwrap_or(0),
        _ => 0,
    });
}

/// Return sibling command indices in stable draw order.
///
/// Only when no `PushClip`/`PopClip` commands are present at the current level and at least
/// one `Group` specifies an explicit `zorder` are siblings stably sorted by `zorder`
/// (with non-group / `zorder: None` commands treated as `0`). When clip commands are present
/// at this level, exact command order is preserved so clip push/pop scopes remain intact.
pub fn ordered_command_indices(commands: &[PaintCmd]) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::with_capacity(commands.len());
    if needs_zorder_sort(commands) {
        push_ordered_indices(&mut order, commands);
    } else {
        order.extend(0..commands.len());
    }
    order
}

/// Append open arc samples in y-down screen coordinates (`0 deg` = `+x` right, `90 deg` = `-y` up).
pub(crate) fn sample_arc_points_into(
    out: &mut Vec<[f64; 2]>,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    start_deg: f64,
    end_deg: f64,
) {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || !start_deg.is_finite()
        || !end_deg.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return;
    }
    let sweep = end_deg - start_deg;
    let abs_sweep = sweep.abs().min(360.0);
    if abs_sweep <= 1e-9 {
        let a = start_deg.to_radians();
        out.push([cx + rx * a.cos(), cy - ry * a.sin()]);
        return;
    }
    let steps = ((abs_sweep / 4.0).ceil() as usize).clamp(8, 180);
    let signed_sweep = sweep.signum() * abs_sweep;
    out.reserve(steps + 1);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let a = (start_deg + signed_sweep * t).to_radians();
        out.push([cx + rx * a.cos(), cy - ry * a.sin()]);
    }
}

/// Sample an open arc in y-down screen coordinates (`0 deg` = `+x` right, `90 deg` = `-y` up).
pub fn sample_arc_points(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    start_deg: f64,
    end_deg: f64,
) -> Vec<[f64; 2]> {
    let mut pts = Vec::new();
    sample_arc_points_into(&mut pts, cx, cy, rx, ry, start_deg, end_deg);
    pts
}

/// Append closed ellipse polygon vertices in y-down screen coordinates into `out`.
pub(crate) fn sample_ellipse_points_into(
    out: &mut Vec<[f64; 2]>,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    segments: usize,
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
    let n = segments.clamp(12, 256);
    out.reserve(n);
    for i in 0..n {
        let a = 2.0 * PI * (i as f64) / (n as f64);
        out.push([cx + rx * a.cos(), cy - ry * a.sin()]);
    }
}

/// Sample a closed ellipse polygon in y-down screen coordinates.
pub fn sample_ellipse_points(cx: f64, cy: f64, rx: f64, ry: f64, segments: usize) -> Vec<[f64; 2]> {
    let mut pts = Vec::new();
    sample_ellipse_points_into(&mut pts, cx, cy, rx, ry, segments);
    pts
}

/// Populate `out` with a closed solid or annular wedge polygon in y-down screen coordinates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_wedge_polygon_into(
    out: &mut Vec<[f64; 2]>,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    irx: f64,
    iry: f64,
    start_deg: f64,
    end_deg: f64,
) {
    out.clear();
    let abs_sweep = (end_deg - start_deg).abs();
    let has_inner = irx.is_finite() && iry.is_finite() && irx > 1e-6 && iry > 1e-6;
    if abs_sweep >= 360.0 - 1e-6 && !has_inner {
        if start_deg.is_finite() && end_deg.is_finite() {
            sample_ellipse_points_into(out, cx, cy, rx, ry, 72);
        }
        return;
    }
    if has_inner {
        sample_arc_points_into(out, cx, cy, rx, ry, start_deg, end_deg);
        if out.len() < 2 {
            out.clear();
            return;
        }
        sample_arc_points_into(out, cx, cy, irx, iry, end_deg, start_deg);
    } else {
        out.push([cx, cy]);
        sample_arc_points_into(out, cx, cy, rx, ry, start_deg, end_deg);
        if out.len() < 3 {
            out.clear();
        }
    }
}

/// Sample a closed solid or annular wedge polygon in y-down screen coordinates.
#[allow(clippy::too_many_arguments)]
pub fn sample_wedge_polygon(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    irx: f64,
    iry: f64,
    start_deg: f64,
    end_deg: f64,
) -> Vec<[f64; 2]> {
    let mut pts = Vec::new();
    sample_wedge_polygon_into(&mut pts, cx, cy, rx, ry, irx, iry, start_deg, end_deg);
    pts
}

/// Split a polyline containing non-finite pen-up markers into contiguous finite subpaths.
pub fn split_finite_subpaths(points: &[[f64; 2]]) -> Vec<Vec<[f64; 2]>> {
    let mut subpaths = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    for &[x, y] in points {
        if x.is_finite() && y.is_finite() {
            cur.push([x, y]);
        } else if !cur.is_empty() {
            subpaths.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        subpaths.push(cur);
    }
    subpaths
}

fn flatten_quad_rec(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    tol_sq: f64,
    depth: u8,
    out: &mut Vec<[f64; 2]>,
) {
    let dx = p2[0] - p0[0];
    let dy = p2[1] - p0[1];
    let len_sq = dx * dx + dy * dy;
    let d_sq = if len_sq > 1e-18 {
        let cross = (p1[0] - p0[0]) * dy - (p1[1] - p0[1]) * dx;
        (cross * cross) / len_sq
    } else {
        (p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)
    };
    if depth >= 8 || d_sq <= tol_sq {
        out.push(p2);
        return;
    }
    let m01 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let m12 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let mid = [0.5 * (m01[0] + m12[0]), 0.5 * (m01[1] + m12[1])];
    flatten_quad_rec(p0, m01, mid, tol_sq, depth + 1, out);
    flatten_quad_rec(mid, m12, p2, tol_sq, depth + 1, out);
}

fn flatten_cubic_rec(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    tol_sq: f64,
    depth: u8,
    out: &mut Vec<[f64; 2]>,
) {
    let dx = p3[0] - p0[0];
    let dy = p3[1] - p0[1];
    let len_sq = dx * dx + dy * dy;
    let (d1_sq, d2_sq) = if len_sq > 1e-18 {
        let c1 = (p1[0] - p0[0]) * dy - (p1[1] - p0[1]) * dx;
        let c2 = (p2[0] - p0[0]) * dy - (p2[1] - p0[1]) * dx;
        ((c1 * c1) / len_sq, (c2 * c2) / len_sq)
    } else {
        (
            (p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2),
            (p2[0] - p0[0]).powi(2) + (p2[1] - p0[1]).powi(2),
        )
    };
    if depth >= 8 || d1_sq.max(d2_sq) <= tol_sq {
        out.push(p3);
        return;
    }
    let m01 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let m12 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let m23 = [0.5 * (p2[0] + p3[0]), 0.5 * (p2[1] + p3[1])];
    let m012 = [0.5 * (m01[0] + m12[0]), 0.5 * (m01[1] + m12[1])];
    let m123 = [0.5 * (m12[0] + m23[0]), 0.5 * (m12[1] + m23[1])];
    let mid = [0.5 * (m012[0] + m123[0]), 0.5 * (m012[1] + m123[1])];
    flatten_cubic_rec(p0, m01, m012, mid, tol_sq, depth + 1, out);
    flatten_cubic_rec(mid, m123, m23, p3, tol_sq, depth + 1, out);
}

/// Flatten Bezier [`PathSeg`] commands into `(points, closed)` polygonal subpaths.
pub fn flatten_path_subpaths(segments: &[PathSeg], tolerance: f64) -> Vec<(Vec<[f64; 2]>, bool)> {
    let tol = tolerance.max(1e-3);
    let tol_sq = tol * tol;
    let mut subpaths: Vec<(Vec<[f64; 2]>, bool)> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let mut last = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    for &seg in segments {
        match seg {
            PathSeg::MoveTo(p) => {
                if !cur.is_empty() {
                    subpaths.push((std::mem::take(&mut cur), false));
                }
                cur.push(p);
                last = p;
                start = p;
            }
            PathSeg::LineTo(p) => {
                if cur.is_empty() {
                    cur.push(last);
                    start = last;
                }
                cur.push(p);
                last = p;
            }
            PathSeg::QuadTo(c, p) => {
                if cur.is_empty() {
                    cur.push(last);
                    start = last;
                }
                flatten_quad_rec(last, c, p, tol_sq, 0, &mut cur);
                last = p;
            }
            PathSeg::CubicTo(c1, c2, p) => {
                if cur.is_empty() {
                    cur.push(last);
                    start = last;
                }
                flatten_cubic_rec(last, c1, c2, p, tol_sq, 0, &mut cur);
                last = p;
            }
            PathSeg::Close => {
                if !cur.is_empty() {
                    subpaths.push((std::mem::take(&mut cur), true));
                }
                last = start;
            }
        }
    }
    if !cur.is_empty() {
        subpaths.push((cur, false));
    }
    subpaths
}
