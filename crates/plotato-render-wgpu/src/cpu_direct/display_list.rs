//! Direct `tiny-skia` + `fontdue` CPU painter for backend-agnostic
//! [`plotato_core::DisplayList`] commands.
//!
//! Callable from both 2D Cartesian axes (via [`paint_display_list`]) and 3D / plot-rect-only
//! axes (via [`paint_display_list_in_rect`]).

use plotato_core::Interpolation;
use plotato_core::display_list::{
    CoordSpace, DisplayList, DisplayRect, FillStyle, LineJoin as DlLineJoin, PaintCmd, StrokeStyle,
    ordered_command_indices, sample_arc_points, sample_wedge_polygon, split_finite_subpaths,
};
use plotato_layout::Rect;
use plotato_style::{HatchPattern, LineCap as StyleLineCap, Theme, valign_center_y};
use resvg::tiny_skia::{
    BlendMode, ColorU8, FillRule, FilterQuality, LineCap, LineJoin, Mask, PathBuilder, Pixmap,
    PixmapPaint, Rect as SkiaRect, Stroke, StrokeDash, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::hatch::{fill_path_with_hatch, resolve_hatch, resolve_hatch_color};
use super::primitives::{DirectMapper, build_ellipse_path, solid_paint};

/// Coordinate viewport for painting a [`DisplayList`] onto a `tiny_skia::Pixmap`.
pub(super) struct DirectDisplayViewport<'a> {
    pub(super) plot_box: Rect,
    pub(super) sx: f64,
    pub(super) sy: f64,
    pub(super) data_mapper: Option<&'a DirectMapper<'a>>,
}

impl<'a> DirectDisplayViewport<'a> {
    #[inline]
    pub(super) fn cartesian(mapper: &'a DirectMapper<'a>) -> Self {
        Self {
            plot_box: mapper.plot_box,
            sx: mapper.sx,
            sy: mapper.sy,
            data_mapper: Some(mapper),
        }
    }

    /// Plot-rect-only viewport (suitable for 3D axes or `AxesFraction` overlays).
    #[inline]
    #[allow(dead_code)]
    pub(super) fn plot_rect_only(plot_box: Rect, sx: f64, sy: f64) -> Self {
        Self {
            plot_box,
            sx,
            sy,
            data_mapper: None,
        }
    }

    fn map_point_pt(&self, x: f64, y: f64, space: CoordSpace) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match space {
            CoordSpace::Data => self.data_mapper?.map_point_pt(x, y),
            CoordSpace::AxesFraction => {
                let px = self.plot_box.x + x * self.plot_box.width;
                let py = self.plot_box.y + (1.0 - y) * self.plot_box.height;
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
            CoordSpace::PointsOffsetFromData { x: ax, y: ay } => {
                let (ox, oy) = self.data_mapper?.map_point_pt(ax, ay)?;
                let px = ox + x;
                let py = oy - y;
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
        }
    }

    #[inline]
    fn map_point_px(&self, x: f64, y: f64, space: CoordSpace) -> Option<(f32, f32)> {
        let (px_pt, py_pt) = self.map_point_pt(x, y, space)?;
        let px = (px_pt * self.sx) as f32;
        let py = (py_pt * self.sy) as f32;
        (px.is_finite() && py.is_finite()).then_some((px, py))
    }

    fn map_radii_pt(&self, cx: f64, cy: f64, radius: f64, space: CoordSpace) -> Option<(f64, f64)> {
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let r = radius.abs();
        match space {
            CoordSpace::Data => {
                let mapper = self.data_mapper?;
                let (pcx, pcy) = mapper.map_point_pt(cx, cy)?;
                let rx = mapper
                    .map_point_pt(cx + r, cy)
                    .or_else(|| mapper.map_point_pt(cx - r, cy))
                    .map(|(px, _)| (px - pcx).abs())?;
                let ry = mapper
                    .map_point_pt(cx, cy + r)
                    .or_else(|| mapper.map_point_pt(cx, cy - r))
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

    fn map_rect_px(
        &self,
        rect: DisplayRect,
        space: CoordSpace,
    ) -> Option<(f32, f32, f32, f32, bool, bool)> {
        if !rect.is_finite() {
            return None;
        }
        let ([x0, y0], [x1, y1]) = rect.corners();
        let (px0, py0) = self.map_point_px(x0, y0, space)?;
        let (px1, py1) = self.map_point_px(x1, y1, space)?;
        let rx = px0.min(px1);
        let ry = py0.min(py1);
        let rw = (px1 - px0).abs();
        let rh = (py1 - py0).abs();
        if !rw.is_finite() || !rh.is_finite() || rw <= 0.0 || rh <= 0.0 {
            return None;
        }
        let flip_x = px1 < px0;
        let flip_y = py1 > py0;
        Some((rx, ry, rw, rh, flip_x, flip_y))
    }
}

#[inline]
fn to_skia_cap(cap: StyleLineCap) -> LineCap {
    match cap {
        StyleLineCap::Butt => LineCap::Butt,
        StyleLineCap::Round => LineCap::Round,
        StyleLineCap::Square => LineCap::Square,
    }
}

#[inline]
fn to_skia_join(join: DlLineJoin) -> LineJoin {
    match join {
        DlLineJoin::Miter => LineJoin::Miter,
        DlLineJoin::Round => LineJoin::Round,
        DlLineJoin::Bevel => LineJoin::Bevel,
    }
}

fn build_stroke(stroke: &StrokeStyle, scale: f32) -> Option<Stroke> {
    if !stroke.is_visible() {
        return None;
    }
    let dashes: Vec<f32> = stroke
        .normalized_dashes()
        .into_iter()
        .map(|d| (d as f32) * scale)
        .filter(|d| d.is_finite() && *d > 0.0)
        .collect();
    let dash = if dashes.len() >= 2 {
        StrokeDash::new(dashes, 0.0)
    } else {
        None
    };
    Some(Stroke {
        width: ((stroke.width_pt as f32) * scale).max(0.25),
        line_cap: to_skia_cap(stroke.cap),
        line_join: to_skia_join(stroke.join),
        miter_limit: 10.0,
        dash,
    })
}

fn build_rect_clip_mask(width: u32, height: u32, clip_box: (f32, f32, f32, f32)) -> Option<Mask> {
    let mut mask = Mask::new(width, height)?;
    let (x0, y0, x1, y1) = clip_box;
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    if w > 0.0
        && h > 0.0
        && let Some(sr) = SkiaRect::from_xywh(x0, y0, w, h)
    {
        let mut pb = PathBuilder::new();
        pb.push_rect(sr);
        if let Some(path) = pb.finish() {
            mask.fill_path(&path, FillRule::Winding, false, Transform::identity());
        }
    }
    Some(mask)
}

/// Paint a [`DisplayList`] within a 2D Cartesian axes viewport.
#[allow(clippy::too_many_arguments)]
pub(super) fn paint_display_list(
    pixmap: &mut Pixmap,
    dl: &DisplayList,
    axes_hatch: HatchPattern,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    let vp = DirectDisplayViewport::cartesian(mapper);
    paint_display_list_viewport(
        pixmap,
        dl,
        axes_hatch,
        &vp,
        theme,
        scale,
        dpi,
        font_stack,
        clip_box_px,
        clip_mask,
    )
}

/// Paint a [`DisplayList`] using only a plot rect (for 3D axes or `AxesFraction` overlays).
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn paint_display_list_in_rect(
    pixmap: &mut Pixmap,
    dl: &DisplayList,
    plot_box: Rect,
    sx: f64,
    sy: f64,
    axes_hatch: HatchPattern,
    theme: &Theme,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    let vp = DirectDisplayViewport::plot_rect_only(plot_box, sx, sy);
    paint_display_list_viewport(
        pixmap,
        dl,
        axes_hatch,
        &vp,
        theme,
        scale,
        dpi,
        font_stack,
        clip_box_px,
        clip_mask,
    )
}

struct ClipLayer {
    box_px: (f32, f32, f32, f32),
    mask: Mask,
}

#[allow(clippy::too_many_arguments)]
fn paint_display_list_viewport(
    pixmap: &mut Pixmap,
    dl: &DisplayList,
    axes_hatch: HatchPattern,
    vp: &DirectDisplayViewport<'_>,
    theme: &Theme,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    if dl.commands.is_empty() {
        return Ok(());
    }
    let mut clip_stack: Vec<ClipLayer> = Vec::new();
    paint_commands(
        pixmap,
        &dl.commands,
        axes_hatch,
        vp,
        theme,
        scale,
        dpi,
        font_stack,
        clip_box_px,
        clip_mask,
        &mut clip_stack,
    )
}

#[allow(clippy::too_many_arguments)]
fn fill_and_hatch_path(
    pixmap: &mut Pixmap,
    path: &resvg::tiny_skia::Path,
    rule: FillRule,
    fill: Option<&FillStyle>,
    stroke: Option<&StrokeStyle>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    scale: f32,
    active_mask: &Mask,
) {
    if let Some(f) = fill {
        let eff_alpha = f.effective_alpha();
        if eff_alpha > 0.0 {
            let paint = solid_paint(f.color, f.alpha, true);
            pixmap.fill_path(path, &paint, rule, Transform::identity(), Some(active_mask));
            let eff_h = resolve_hatch(f.effective_hatch(), axes_hatch);
            if !eff_h.is_none() {
                let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
                let hcol = resolve_hatch_color(f.color, eff_alpha, edge_col, theme);
                fill_path_with_hatch(pixmap, path, eff_h, hcol, f.alpha, scale, Some(active_mask));
            }
        }
    }
    if let Some(st) = stroke
        && let Some(sk_stroke) = build_stroke(st, scale)
    {
        let paint = solid_paint(st.color, st.alpha, true);
        pixmap.stroke_path(
            path,
            &paint,
            &sk_stroke,
            Transform::identity(),
            Some(active_mask),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_commands(
    pixmap: &mut Pixmap,
    commands: &[PaintCmd],
    axes_hatch: HatchPattern,
    vp: &DirectDisplayViewport<'_>,
    theme: &Theme,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    base_clip_box: (f32, f32, f32, f32),
    base_clip_mask: &Mask,
    clip_stack: &mut Vec<ClipLayer>,
) -> Result<(), WgpuError> {
    let order = ordered_command_indices(commands);
    let initial_depth = clip_stack.len();

    for idx in order {
        let active_mask = clip_stack
            .last()
            .map(|layer| &layer.mask)
            .unwrap_or(base_clip_mask);
        let active_box = clip_stack
            .last()
            .map(|layer| layer.box_px)
            .unwrap_or(base_clip_box);

        match &commands[idx] {
            PaintCmd::Polyline {
                points,
                stroke,
                closed,
                space,
            } => {
                let Some(sk_stroke) = build_stroke(stroke, scale) else {
                    continue;
                };
                let paint = solid_paint(stroke.color, stroke.alpha, true);
                for sub in split_finite_subpaths(points) {
                    let mapped: Vec<(f32, f32)> = sub
                        .iter()
                        .filter_map(|&[x, y]| vp.map_point_px(x, y, *space))
                        .collect();
                    if mapped.len() < 2 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    pb.move_to(mapped[0].0, mapped[0].1);
                    for &(px, py) in &mapped[1..] {
                        pb.line_to(px, py);
                    }
                    if *closed {
                        pb.close();
                    }
                    if let Some(path) = pb.finish() {
                        pixmap.stroke_path(
                            &path,
                            &paint,
                            &sk_stroke,
                            Transform::identity(),
                            Some(active_mask),
                        );
                    }
                }
            }
            PaintCmd::Polygon {
                exterior,
                holes,
                fill,
                stroke,
                space,
            } => {
                let ext: Vec<(f32, f32)> = exterior
                    .iter()
                    .filter_map(|&[x, y]| vp.map_point_px(x, y, *space))
                    .collect();
                if ext.len() < 3 {
                    continue;
                }
                let mut pb = PathBuilder::new();
                pb.move_to(ext[0].0, ext[0].1);
                for &(px, py) in &ext[1..] {
                    pb.line_to(px, py);
                }
                pb.close();
                let mut has_holes = false;
                for hole in holes {
                    let hpts: Vec<(f32, f32)> = hole
                        .iter()
                        .filter_map(|&[x, y]| vp.map_point_px(x, y, *space))
                        .collect();
                    if hpts.len() >= 3 {
                        pb.move_to(hpts[0].0, hpts[0].1);
                        for &(px, py) in &hpts[1..] {
                            pb.line_to(px, py);
                        }
                        pb.close();
                        has_holes = true;
                    }
                }
                if let Some(path) = pb.finish() {
                    let rule = if has_holes {
                        FillRule::EvenOdd
                    } else {
                        FillRule::Winding
                    };
                    fill_and_hatch_path(
                        pixmap,
                        &path,
                        rule,
                        fill.as_ref(),
                        stroke.as_ref(),
                        axes_hatch,
                        theme,
                        scale,
                        active_mask,
                    );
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
                let Some((pcx, pcy)) = vp.map_point_px(*cx, *cy, *space) else {
                    continue;
                };
                let Some((rx_pt, ry_pt)) = vp.map_radii_pt(*cx, *cy, *radius, *space) else {
                    continue;
                };
                let rx_px = (rx_pt * vp.sx) as f32;
                let ry_px = (ry_pt * vp.sy) as f32;
                if let Some(path) = build_ellipse_path(pcx, pcy, rx_px, ry_px) {
                    fill_and_hatch_path(
                        pixmap,
                        &path,
                        FillRule::Winding,
                        fill.as_ref(),
                        stroke.as_ref(),
                        axes_hatch,
                        theme,
                        scale,
                        active_mask,
                    );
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
                let Some(sk_stroke) = build_stroke(stroke, scale) else {
                    continue;
                };
                let Some((pcx, pcy)) = vp.map_point_pt(*cx, *cy, *space) else {
                    continue;
                };
                let Some((rx, ry)) = vp.map_radii_pt(*cx, *cy, *radius, *space) else {
                    continue;
                };
                let pts = sample_arc_points(pcx, pcy, rx, ry, *start_deg, *end_deg);
                if pts.len() < 2 {
                    continue;
                }
                let mut pb = PathBuilder::new();
                pb.move_to((pts[0][0] * vp.sx) as f32, (pts[0][1] * vp.sy) as f32);
                for p in &pts[1..] {
                    pb.line_to((p[0] * vp.sx) as f32, (p[1] * vp.sy) as f32);
                }
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(stroke.color, stroke.alpha, true);
                    pixmap.stroke_path(
                        &path,
                        &paint,
                        &sk_stroke,
                        Transform::identity(),
                        Some(active_mask),
                    );
                }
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
                let Some((pcx, pcy)) = vp.map_point_pt(*cx, *cy, *space) else {
                    continue;
                };
                let Some((rx, ry)) = vp.map_radii_pt(*cx, *cy, *radius, *space) else {
                    continue;
                };
                let (irx, iry) = if *inner_radius > 0.0 {
                    vp.map_radii_pt(*cx, *cy, *inner_radius, *space)
                        .unwrap_or((0.0, 0.0))
                } else {
                    (0.0, 0.0)
                };
                let pts = sample_wedge_polygon(pcx, pcy, rx, ry, irx, iry, *start_deg, *end_deg);
                if pts.len() < 3 {
                    continue;
                }
                let mut pb = PathBuilder::new();
                pb.move_to((pts[0][0] * vp.sx) as f32, (pts[0][1] * vp.sy) as f32);
                for p in &pts[1..] {
                    pb.line_to((p[0] * vp.sx) as f32, (p[1] * vp.sy) as f32);
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    fill_and_hatch_path(
                        pixmap,
                        &path,
                        FillRule::Winding,
                        fill.as_ref(),
                        stroke.as_ref(),
                        axes_hatch,
                        theme,
                        scale,
                        active_mask,
                    );
                }
            }
            PaintCmd::Rect {
                rect,
                fill,
                stroke,
                space,
            } => {
                let Some((rx, ry, rw, rh, _, _)) = vp.map_rect_px(*rect, *space) else {
                    continue;
                };
                let Some(sr) = SkiaRect::from_xywh(rx, ry, rw, rh) else {
                    continue;
                };
                let mut pb = PathBuilder::new();
                pb.push_rect(sr);
                if let Some(path) = pb.finish() {
                    fill_and_hatch_path(
                        pixmap,
                        &path,
                        FillRule::Winding,
                        fill.as_ref(),
                        stroke.as_ref(),
                        axes_hatch,
                        theme,
                        scale,
                        active_mask,
                    );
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
                let Some((px_pt, py_pt)) = vp.map_point_pt(*x, *y, *space) else {
                    continue;
                };
                let n_lines = text.split('\n').count().max(1);
                let cy_pt = valign_center_y(py_pt, style.va, style.font_size_pt, n_lines);
                let label = TextLabel {
                    text: text.clone(),
                    x_pt: px_pt,
                    y_pt: cy_pt,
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
                };
                let w = pixmap.width();
                let h = pixmap.height();
                crate::text::composite_labels_premul_with_family(
                    pixmap.data_mut(),
                    w,
                    h,
                    &[label],
                    dpi,
                    font_stack,
                    Some(active_mask.data()),
                )?;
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
                let Some((rx, ry, rw, rh, flip_x, flip_y)) = vp.map_rect_px(*rect, *space) else {
                    continue;
                };
                let Some(mut img_pm) = Pixmap::new(*width, *height) else {
                    continue;
                };
                let dst = img_pm.data_mut();
                for py_r in 0..h {
                    let src_r = if flip_y { h - 1 - py_r } else { py_r };
                    let dst_row = &mut dst[py_r * w * 4..(py_r + 1) * w * 4];
                    for px_c in 0..w {
                        let src_c = if flip_x { w - 1 - px_c } else { px_c };
                        let s_idx = (src_r * w + src_c) * 4;
                        let a = ((rgba[s_idx + 3] as f32) * eff_alpha)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        let d_px = &mut dst_row[px_c * 4..(px_c + 1) * 4];
                        if a == 0 {
                            d_px.copy_from_slice(&[0, 0, 0, 0]);
                        } else if a == 255 {
                            d_px.copy_from_slice(&[
                                rgba[s_idx],
                                rgba[s_idx + 1],
                                rgba[s_idx + 2],
                                255,
                            ]);
                        } else {
                            let pm = ColorU8::from_rgba(
                                rgba[s_idx],
                                rgba[s_idx + 1],
                                rgba[s_idx + 2],
                                a,
                            )
                            .premultiply();
                            d_px.copy_from_slice(&[pm.red(), pm.green(), pm.blue(), pm.alpha()]);
                        }
                    }
                }
                let paint = PixmapPaint {
                    opacity: 1.0,
                    blend_mode: BlendMode::SourceOver,
                    quality: match interpolation {
                        Interpolation::Nearest => FilterQuality::Nearest,
                        Interpolation::Bilinear => FilterQuality::Bilinear,
                    },
                };
                let ts = Transform::from_scale(rw / (*width as f32), rh / (*height as f32))
                    .post_translate(rx, ry);
                pixmap.draw_pixmap(0, 0, img_pm.as_ref(), &paint, ts, Some(active_mask));
            }
            PaintCmd::PushClip { rect, space } => {
                let next_box = if let Some((rx, ry, rw, rh, _, _)) = vp.map_rect_px(*rect, *space) {
                    (
                        active_box.0.max(rx),
                        active_box.1.max(ry),
                        active_box.2.min(rx + rw),
                        active_box.3.min(ry + rh),
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                if let Some(m) = build_rect_clip_mask(pixmap.width(), pixmap.height(), next_box) {
                    clip_stack.push(ClipLayer {
                        box_px: next_box,
                        mask: m,
                    });
                }
            }
            PaintCmd::PopClip => {
                if clip_stack.len() > initial_depth {
                    clip_stack.pop();
                }
            }
            PaintCmd::Group { commands, .. } => {
                paint_commands(
                    pixmap,
                    commands,
                    axes_hatch,
                    vp,
                    theme,
                    scale,
                    dpi,
                    font_stack,
                    base_clip_box,
                    base_clip_mask,
                    clip_stack,
                )?;
            }
        }
    }

    clip_stack.truncate(initial_depth);
    Ok(())
}
