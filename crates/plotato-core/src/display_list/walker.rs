//! Shared zero-allocation command walker for [`super::DisplayList`].
//!
//! Centralizes draw-order sorting, nested `Group` traversal, [`CoordSpace`] resolution,
//! arc/wedge/polyline preprocessing, and `PushClip`/`PopClip` stack discipline once in
//! `plotato-core` so every rendering backend implements only thin primitive emission.

use super::builder::DisplayList;
use super::command::{FillStyle, PaintCmd, PathFillRule, PathSeg, StrokeStyle, TextStyle};
pub use super::ordering::{DisplayListViewport, MappedRect, orient_raster_rgba};
use super::ordering::{
    needs_zorder_sort, push_ordered_indices, sample_arc_points_into, sample_wedge_polygon_into,
};
use crate::spec::Interpolation;

/// Borrowed exterior ring and zero or more interior hole rings resolved to screen points.
#[derive(Debug, Clone, Copy)]
pub struct PolygonRings<'a> {
    pub exterior: &'a [[f64; 2]],
    hole_points: &'a [[f64; 2]],
    hole_spans: &'a [(usize, usize)],
}

impl<'a> PolygonRings<'a> {
    /// Construct a hole-free polygon view from an exterior ring.
    #[inline]
    pub fn simple(exterior: &'a [[f64; 2]]) -> Self {
        Self {
            exterior,
            hole_points: &[],
            hole_spans: &[],
        }
    }

    #[inline]
    pub fn has_holes(&self) -> bool {
        !self.hole_spans.is_empty()
    }

    #[inline]
    pub fn hole_count(&self) -> usize {
        self.hole_spans.len()
    }

    #[inline]
    pub fn holes(&self) -> impl ExactSizeIterator<Item = &'a [[f64; 2]]> + '_ {
        self.hole_spans
            .iter()
            .map(|&(start, end)| &self.hole_points[start..end])
    }
}

/// Resolved text draw call in y-down screen points.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedText<'a> {
    pub x: f64,
    pub y: f64,
    pub text: &'a str,
    pub style: &'a TextStyle,
    pub rotation_deg: f64,
}

impl<'a> ResolvedText<'a> {
    /// Vertically centered anchor `y` computed via [`plotato_style::valign_center_y`].
    #[inline]
    pub fn center_y(&self) -> f64 {
        let n_lines = self.text.split('\n').count().max(1);
        plotato_style::valign_center_y(self.y, self.style.va, self.style.font_size_pt, n_lines)
    }
}

/// Resolved raster draw call with validated buffer dimensions and effective opacity.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedRaster<'a> {
    pub rect: MappedRect,
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
    pub effective_alpha: f32,
    pub interpolation: Interpolation,
    /// Counter-clockwise rotation angle in degrees around the mapped rect center.
    pub rotation_deg: f64,
}

impl<'a> ResolvedRaster<'a> {
    /// Produce straight-alpha RGBA8 pixels oriented according to `rect.flip_x`/`flip_y`
    /// with `effective_alpha` applied to every alpha byte.
    pub fn to_oriented_rgba(&self) -> Vec<u8> {
        orient_raster_rgba(
            self.width,
            self.height,
            self.rgba,
            self.effective_alpha,
            self.rect.flip_x,
            self.rect.flip_y,
        )
    }
}

/// Reusable scratch buffers allowing repeated [`DisplayList`] walks without per-command allocations.
#[derive(Debug, Default)]
pub struct WalkScratch {
    order_indices: Vec<usize>,
    points: Vec<[f64; 2]>,
    hole_points: Vec<[f64; 2]>,
    hole_spans: Vec<(usize, usize)>,
    path_segs: Vec<PathSeg>,
}

/// Backend visitor driven by [`walk_display_list`].
pub trait DisplayListVisitor<'a> {
    type Error;

    /// Set to `true` for text-only collectors (e.g. Typst) to skip mapping vector/raster geometry.
    const TEXT_ONLY: bool = false;

    /// Emit a finite mapped polyline subpath (`points.len() >= 2`, visible stroke).
    fn polyline(
        &mut self,
        _points: &[[f64; 2]],
        _stroke: &'a StrokeStyle,
        _closed: bool,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Emit a mapped polygon (`rings.exterior.len() >= 3`, filtered holes `>= 3` vertices each).
    fn polygon(
        &mut self,
        _rings: PolygonRings<'_>,
        _fill: Option<&'a FillStyle>,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Emit a mapped circle/ellipse with finite positive `(rx, ry)` radii in points.
    fn circle(
        &mut self,
        _center: [f64; 2],
        _radii: [f64; 2],
        _fill: Option<&'a FillStyle>,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Emit a sampled open arc (`points.len() >= 2`, visible stroke).
    /// Defaults to forwarding to [`Self::polyline`] with `closed = false`.
    fn arc(&mut self, points: &[[f64; 2]], stroke: &'a StrokeStyle) -> Result<(), Self::Error> {
        self.polyline(points, stroke, false)
    }

    /// Emit a sampled solid or annular wedge (`points.len() >= 3`).
    /// Defaults to forwarding to [`Self::polygon`] with no holes.
    fn wedge(
        &mut self,
        points: &[[f64; 2]],
        fill: Option<&'a FillStyle>,
        stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        self.polygon(PolygonRings::simple(points), fill, stroke)
    }

    /// Emit a mapped axis-aligned rectangle.
    fn rect(
        &mut self,
        _rect: MappedRect,
        _fill: Option<&'a FillStyle>,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Emit a mapped general vector Bezier path.
    fn path(
        &mut self,
        _segments: &[PathSeg],
        _fill: Option<&'a FillStyle>,
        _fill_rule: PathFillRule,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Emit a visible non-empty text label.
    fn text(&mut self, _text: ResolvedText<'a>) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Emit a valid visible raster image.
    fn raster(&mut self, _raster: ResolvedRaster<'a>) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Push a rectangular clip region (`None` when the command's rect could not be mapped).
    ///
    /// Return `Ok(true)` if a clip frame was pushed and must be balanced by [`Self::pop_clip`].
    fn push_clip(&mut self, _rect: Option<MappedRect>) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Pop the most recent clip pushed by [`Self::push_clip`].
    fn pop_clip(&mut self) {}

    /// Called before descending into a [`PaintCmd::Group`]. `id` is `None` when absent or empty.
    fn enter_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Called after finishing a [`PaintCmd::Group`] without error.
    fn leave_group(
        &mut self,
        _id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Walk a [`DisplayList`] in resolved draw order, invoking `visitor` for each visible primitive.
pub fn walk_display_list<'a, F, V>(
    dl: &'a DisplayList,
    viewport: &DisplayListViewport<F>,
    visitor: &mut V,
) -> Result<(), V::Error>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
    V: DisplayListVisitor<'a>,
{
    if dl.commands.is_empty() {
        return Ok(());
    }
    let mut scratch = WalkScratch::default();
    walk_slice(&dl.commands, viewport, visitor, &mut scratch)
}

/// Walk a [`DisplayList`] reusing caller-supplied [`WalkScratch`] buffers.
pub fn walk_display_list_with_scratch<'a, F, V>(
    dl: &'a DisplayList,
    viewport: &DisplayListViewport<F>,
    visitor: &mut V,
    scratch: &mut WalkScratch,
) -> Result<(), V::Error>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
    V: DisplayListVisitor<'a>,
{
    if dl.commands.is_empty() {
        return Ok(());
    }
    walk_slice(&dl.commands, viewport, visitor, scratch)
}

fn walk_slice<'a, F, V>(
    commands: &'a [PaintCmd],
    vp: &DisplayListViewport<F>,
    visitor: &mut V,
    scratch: &mut WalkScratch,
) -> Result<(), V::Error>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
    V: DisplayListVisitor<'a>,
{
    let mut frame_clips: usize = 0;

    let result = if needs_zorder_sort(commands) {
        let start = scratch.order_indices.len();
        push_ordered_indices(&mut scratch.order_indices, commands);
        let end = scratch.order_indices.len();
        let mut res = Ok(());
        for pos in start..end {
            let idx = scratch.order_indices[pos];
            if let Err(err) = dispatch_cmd(&commands[idx], vp, visitor, scratch, &mut frame_clips) {
                res = Err(err);
                break;
            }
        }
        scratch.order_indices.truncate(start);
        res
    } else {
        let mut res = Ok(());
        for cmd in commands {
            if let Err(err) = dispatch_cmd(cmd, vp, visitor, scratch, &mut frame_clips) {
                res = Err(err);
                break;
            }
        }
        res
    };

    while frame_clips > 0 {
        visitor.pop_clip();
        frame_clips -= 1;
    }

    result
}

fn dispatch_cmd<'a, F, V>(
    cmd: &'a PaintCmd,
    vp: &DisplayListViewport<F>,
    visitor: &mut V,
    scratch: &mut WalkScratch,
    frame_clips: &mut usize,
) -> Result<(), V::Error>
where
    F: Fn(f64, f64) -> Option<[f64; 2]>,
    V: DisplayListVisitor<'a>,
{
    match cmd {
        PaintCmd::Text {
            x,
            y,
            text,
            style,
            space,
        } => {
            if text.is_empty() || style.effective_alpha() <= 0.0 {
                return Ok(());
            }
            let Some([px, py]) = vp.map_point(*x, *y, *space) else {
                return Ok(());
            };
            let rotation_deg = if style.rotation_deg.is_finite() {
                style.rotation_deg
            } else {
                0.0
            };
            visitor.text(ResolvedText {
                x: px,
                y: py,
                text,
                style,
                rotation_deg,
            })
        }
        PaintCmd::Group {
            id,
            zorder,
            clip_on,
            commands,
        } => {
            let gid = id.as_deref().filter(|s| !s.is_empty());
            visitor.enter_group(gid, *zorder, *clip_on)?;
            walk_slice(commands, vp, visitor, scratch)?;
            visitor.leave_group(gid, *zorder, *clip_on)
        }
        _ if V::TEXT_ONLY => Ok(()),
        PaintCmd::Polyline {
            points,
            stroke,
            closed,
            space,
        } => {
            if !stroke.is_visible() || points.len() < 2 {
                return Ok(());
            }
            scratch.points.clear();
            for &[x, y] in points {
                if x.is_finite() && y.is_finite() {
                    if let Some(p) = vp.map_point(x, y, *space) {
                        scratch.points.push(p);
                    }
                } else {
                    if scratch.points.len() >= 2 {
                        visitor.polyline(&scratch.points, stroke, *closed)?;
                    }
                    scratch.points.clear();
                }
            }
            if scratch.points.len() >= 2 {
                visitor.polyline(&scratch.points, stroke, *closed)?;
            }
            scratch.points.clear();
            Ok(())
        }
        PaintCmd::Polygon {
            exterior,
            holes,
            fill,
            stroke,
            space,
        } => {
            scratch.points.clear();
            for &[x, y] in exterior {
                if let Some(p) = vp.map_point(x, y, *space) {
                    scratch.points.push(p);
                }
            }
            if scratch.points.len() < 3 {
                return Ok(());
            }
            scratch.hole_points.clear();
            scratch.hole_spans.clear();
            for hole in holes {
                let start = scratch.hole_points.len();
                for &[x, y] in hole {
                    if let Some(p) = vp.map_point(x, y, *space) {
                        scratch.hole_points.push(p);
                    }
                }
                let end = scratch.hole_points.len();
                if end - start >= 3 {
                    scratch.hole_spans.push((start, end));
                } else {
                    scratch.hole_points.truncate(start);
                }
            }
            let rings = PolygonRings {
                exterior: &scratch.points,
                hole_points: &scratch.hole_points,
                hole_spans: &scratch.hole_spans,
            };
            visitor.polygon(rings, fill.as_ref(), stroke.as_ref())
        }
        PaintCmd::Circle {
            cx,
            cy,
            radius,
            fill,
            stroke,
            space,
        } => {
            let Some(center) = vp.map_point(*cx, *cy, *space) else {
                return Ok(());
            };
            let Some(radii) = vp.map_radii(*cx, *cy, *radius, *space) else {
                return Ok(());
            };
            visitor.circle(center, radii, fill.as_ref(), stroke.as_ref())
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
                return Ok(());
            }
            let Some([pcx, pcy]) = vp.map_point(*cx, *cy, *space) else {
                return Ok(());
            };
            let Some([rx, ry]) = vp.map_radii(*cx, *cy, *radius, *space) else {
                return Ok(());
            };
            scratch.points.clear();
            sample_arc_points_into(&mut scratch.points, pcx, pcy, rx, ry, *start_deg, *end_deg);
            if scratch.points.len() < 2 {
                return Ok(());
            }
            visitor.arc(&scratch.points, stroke)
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
            let Some([pcx, pcy]) = vp.map_point(*cx, *cy, *space) else {
                return Ok(());
            };
            let Some([rx, ry]) = vp.map_radii(*cx, *cy, *radius, *space) else {
                return Ok(());
            };
            let [irx, iry] = if *inner_radius > 0.0 {
                vp.map_radii(*cx, *cy, *inner_radius, *space)
                    .unwrap_or([0.0, 0.0])
            } else {
                [0.0, 0.0]
            };
            sample_wedge_polygon_into(
                &mut scratch.points,
                pcx,
                pcy,
                rx,
                ry,
                irx,
                iry,
                *start_deg,
                *end_deg,
            );
            if scratch.points.len() < 3 {
                return Ok(());
            }
            visitor.wedge(&scratch.points, fill.as_ref(), stroke.as_ref())
        }
        PaintCmd::Rect {
            rect,
            fill,
            stroke,
            space,
        } => {
            let Some(mapped) = vp.map_rect(*rect, *space) else {
                return Ok(());
            };
            visitor.rect(mapped, fill.as_ref(), stroke.as_ref())
        }
        PaintCmd::Path {
            segments,
            fill,
            fill_rule,
            stroke,
            space,
        } => {
            if segments.is_empty() {
                return Ok(());
            }
            scratch.path_segs.clear();
            scratch.path_segs.reserve(segments.len());
            for &seg in segments {
                match seg {
                    PathSeg::MoveTo([x, y]) => {
                        if let Some(p) = vp.map_point(x, y, *space) {
                            scratch.path_segs.push(PathSeg::MoveTo(p));
                        }
                    }
                    PathSeg::LineTo([x, y]) => {
                        if let Some(p) = vp.map_point(x, y, *space) {
                            scratch.path_segs.push(PathSeg::LineTo(p));
                        }
                    }
                    PathSeg::QuadTo([cx, cy], [x, y]) => {
                        if let (Some(c), Some(p)) =
                            (vp.map_point(cx, cy, *space), vp.map_point(x, y, *space))
                        {
                            scratch.path_segs.push(PathSeg::QuadTo(c, p));
                        }
                    }
                    PathSeg::CubicTo([c1x, c1y], [c2x, c2y], [x, y]) => {
                        if let (Some(c1), Some(c2), Some(p)) = (
                            vp.map_point(c1x, c1y, *space),
                            vp.map_point(c2x, c2y, *space),
                            vp.map_point(x, y, *space),
                        ) {
                            scratch.path_segs.push(PathSeg::CubicTo(c1, c2, p));
                        }
                    }
                    PathSeg::Close => scratch.path_segs.push(PathSeg::Close),
                }
            }
            if scratch.path_segs.is_empty() {
                return Ok(());
            }
            visitor.path(
                &scratch.path_segs,
                fill.as_ref(),
                *fill_rule,
                stroke.as_ref(),
            )
        }
        PaintCmd::Raster {
            rect,
            width,
            height,
            rgba,
            alpha,
            interpolation,
            rotation_deg,
            space,
        } => {
            let w = *width as usize;
            let h = *height as usize;
            if w == 0 || h == 0 || rgba.len() != w * h * 4 {
                return Ok(());
            }
            let effective_alpha = alpha.clamp(0.0, 1.0);
            if effective_alpha <= 0.0 {
                return Ok(());
            }
            let Some(mapped) = vp.map_rect(*rect, *space) else {
                return Ok(());
            };
            let rot = if rotation_deg.is_finite() {
                *rotation_deg
            } else {
                0.0
            };
            visitor.raster(ResolvedRaster {
                rect: mapped,
                width: *width,
                height: *height,
                rgba,
                effective_alpha,
                interpolation: *interpolation,
                rotation_deg: rot,
            })
        }
        PaintCmd::PushClip { rect, space } => {
            if visitor.push_clip(vp.map_rect(*rect, *space))? {
                *frame_clips += 1;
            }
            Ok(())
        }
        PaintCmd::PopClip => {
            if *frame_clips > 0 {
                visitor.pop_clip();
                *frame_clips -= 1;
            }
            Ok(())
        }
    }
}
