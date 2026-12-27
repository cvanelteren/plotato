//! Thin PDF (`krilla`) painter for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Callable from both 2D Cartesian axes (via [`paint_display_list`]) and 3D / plot-rect-only
//! axes (via [`paint_display_list_in_rect`]).

use super::axes_2d::DataMapper2D;
use super::prelude::*;
use super::primitives::{
    draw_hatch_in_path, draw_hatch_in_rect, effective_hatch, hatch_stroke_color, krect, make_fill,
    make_stroke, polygon_bounds, push_ellipse_path, to_krilla_cap,
};
use plotato_core::display_list::{
    CoordSpace, DisplayList, DisplayRect, FillStyle, LineJoin as DlLineJoin, PaintCmd, StrokeStyle,
    ordered_command_indices, sample_arc_points, sample_wedge_polygon, split_finite_subpaths,
};

/// Coordinate viewport for painting a [`DisplayList`] onto a PDF [`Surface`].
pub(crate) struct PdfDisplayViewport<'a> {
    pub(crate) plot_box: Rect,
    pub(crate) data_mapper: Option<&'a DataMapper2D<'a>>,
}

impl<'a> PdfDisplayViewport<'a> {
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

    fn map_point(&self, x: f64, y: f64, space: CoordSpace) -> Option<[f64; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match space {
            CoordSpace::Data => self.data_mapper?.map_point(x, y),
            CoordSpace::AxesFraction => {
                let px = self.plot_box.x + x * self.plot_box.width;
                let py = self.plot_box.y + (1.0 - y) * self.plot_box.height;
                (px.is_finite() && py.is_finite()).then_some([px, py])
            }
            CoordSpace::PointsOffsetFromData { x: ax, y: ay } => {
                let [ox, oy] = self.data_mapper?.map_point(ax, ay)?;
                let px = ox + x;
                let py = oy - y;
                (px.is_finite() && py.is_finite()).then_some([px, py])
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
                let [pcx, pcy] = mapper.map_point(cx, cy)?;
                let rx = mapper
                    .map_point(cx + r, cy)
                    .or_else(|| mapper.map_point(cx - r, cy))
                    .map(|p| (p[0] - pcx).abs())?;
                let ry = mapper
                    .map_point(cx, cy + r)
                    .or_else(|| mapper.map_point(cx, cy - r))
                    .map(|p| (p[1] - pcy).abs())?;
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
        let [px0, py0] = self.map_point(x0, y0, space)?;
        let [px1, py1] = self.map_point(x1, y1, space)?;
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

#[inline]
fn to_krilla_join(join: DlLineJoin) -> LineJoin {
    match join {
        DlLineJoin::Miter => LineJoin::Miter,
        DlLineJoin::Round => LineJoin::Round,
        DlLineJoin::Bevel => LineJoin::Bevel,
    }
}

fn build_stroke(stroke: &StrokeStyle) -> Option<Stroke> {
    if !stroke.is_visible() {
        return None;
    }
    let dashes = stroke.normalized_dashes();
    make_stroke(
        stroke.effective_color(),
        stroke.width_pt,
        &dashes,
        to_krilla_cap(stroke.cap),
        to_krilla_join(stroke.join),
    )
}

fn build_fill(fill: &FillStyle, rule: FillRule) -> Option<Fill> {
    let eff = fill.effective_color();
    if eff.a <= 0.0 {
        return None;
    }
    let mut f = make_fill(eff);
    f.rule = rule;
    Some(f)
}

/// Paint a [`DisplayList`] within a 2D Cartesian axes viewport.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_display_list(
    surface: &mut Surface<'_>,
    dl: &DisplayList,
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let vp = PdfDisplayViewport::cartesian(mapper);
    paint_display_list_viewport(surface, dl, &vp, axes_hatch, theme, fonts)
}

/// Paint a [`DisplayList`] using only a plot rect (for 3D axes or `AxesFraction` overlays).
#[allow(dead_code)]
pub(crate) fn paint_display_list_in_rect(
    surface: &mut Surface<'_>,
    dl: &DisplayList,
    plot_box: Rect,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let vp = PdfDisplayViewport::plot_rect_only(plot_box);
    paint_display_list_viewport(surface, dl, &vp, axes_hatch, theme, fonts)
}

fn paint_display_list_viewport(
    surface: &mut Surface<'_>,
    dl: &DisplayList,
    vp: &PdfDisplayViewport<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    if dl.commands.is_empty() {
        return Ok(());
    }
    paint_commands(surface, &dl.commands, vp, axes_hatch, theme, fonts)
}

fn paint_commands(
    surface: &mut Surface<'_>,
    commands: &[PaintCmd],
    vp: &PdfDisplayViewport<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let order = ordered_command_indices(commands);
    let mut pushed_clips: usize = 0;

    let result: Result<(), PdfError> = (|| {
        for idx in order {
            match &commands[idx] {
                PaintCmd::Polyline {
                    points,
                    stroke,
                    closed,
                    space,
                } => {
                    let Some(kstroke) = build_stroke(stroke) else {
                        continue;
                    };
                    for sub in split_finite_subpaths(points) {
                        let mapped: Vec<[f64; 2]> = sub
                            .iter()
                            .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                            .collect();
                        if mapped.len() < 2 {
                            continue;
                        }
                        let mut pb = PathBuilder::new();
                        pb.move_to(mapped[0][0] as f32, mapped[0][1] as f32);
                        for p in &mapped[1..] {
                            pb.line_to(p[0] as f32, p[1] as f32);
                        }
                        if *closed {
                            pb.close();
                        }
                        if let Some(path) = pb.finish() {
                            surface.set_fill(None);
                            surface.set_stroke(Some(kstroke.clone()));
                            surface.draw_path(&path);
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
                    let ext: Vec<[f64; 2]> = exterior
                        .iter()
                        .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                        .collect();
                    if ext.len() < 3 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    pb.move_to(ext[0][0] as f32, ext[0][1] as f32);
                    for p in &ext[1..] {
                        pb.line_to(p[0] as f32, p[1] as f32);
                    }
                    pb.close();
                    let mut has_holes = false;
                    for hole in holes {
                        let hpts: Vec<[f64; 2]> = hole
                            .iter()
                            .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                            .collect();
                        if hpts.len() >= 3 {
                            pb.move_to(hpts[0][0] as f32, hpts[0][1] as f32);
                            for p in &hpts[1..] {
                                pb.line_to(p[0] as f32, p[1] as f32);
                            }
                            pb.close();
                            has_holes = true;
                        }
                    }
                    let Some(path) = pb.finish() else {
                        continue;
                    };
                    let rule = if has_holes {
                        FillRule::EvenOdd
                    } else {
                        FillRule::NonZero
                    };
                    let kfill = fill.as_ref().and_then(|f| build_fill(f, rule));
                    let kstroke = stroke.as_ref().and_then(build_stroke);
                    if kfill.is_some() {
                        surface.set_fill(kfill);
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                    if let Some(f) = fill.as_ref() {
                        let eff_h = effective_hatch(f.effective_hatch(), axes_hatch);
                        if !eff_h.is_none()
                            && let Some(bounds) = polygon_bounds(&ext)
                        {
                            let hcol = hatch_stroke_color(
                                stroke.as_ref().map(|s| s.color),
                                f.alpha,
                                theme,
                            );
                            draw_hatch_in_path(
                                surface,
                                Some(&path),
                                bounds,
                                vp.plot_box,
                                eff_h,
                                hcol,
                            )?;
                        }
                    }
                    if let Some(st) = kstroke {
                        surface.set_fill(None);
                        surface.set_stroke(Some(st));
                        surface.draw_path(&path);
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
                    let Some([pcx, pcy]) = vp.map_point(*cx, *cy, *space) else {
                        continue;
                    };
                    let Some((rx, ry)) = vp.map_radii(*cx, *cy, *radius, *space) else {
                        continue;
                    };
                    let mut pb = PathBuilder::new();
                    push_ellipse_path(&mut pb, pcx as f32, pcy as f32, rx as f32, ry as f32);
                    let Some(path) = pb.finish() else {
                        continue;
                    };
                    let kfill = fill.as_ref().and_then(|f| build_fill(f, FillRule::NonZero));
                    let kstroke = stroke.as_ref().and_then(build_stroke);
                    if kfill.is_some() {
                        surface.set_fill(kfill);
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                    if let Some(f) = fill.as_ref() {
                        let eff_h = effective_hatch(f.effective_hatch(), axes_hatch);
                        if !eff_h.is_none() {
                            let bounds = Rect {
                                x: pcx - rx,
                                y: pcy - ry,
                                width: 2.0 * rx,
                                height: 2.0 * ry,
                            };
                            let hcol = hatch_stroke_color(
                                stroke.as_ref().map(|s| s.color),
                                f.alpha,
                                theme,
                            );
                            draw_hatch_in_path(
                                surface,
                                Some(&path),
                                bounds,
                                vp.plot_box,
                                eff_h,
                                hcol,
                            )?;
                        }
                    }
                    if let Some(st) = kstroke {
                        surface.set_fill(None);
                        surface.set_stroke(Some(st));
                        surface.draw_path(&path);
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
                    let Some(kstroke) = build_stroke(stroke) else {
                        continue;
                    };
                    let Some([pcx, pcy]) = vp.map_point(*cx, *cy, *space) else {
                        continue;
                    };
                    let Some((rx, ry)) = vp.map_radii(*cx, *cy, *radius, *space) else {
                        continue;
                    };
                    let pts = sample_arc_points(pcx, pcy, rx, ry, *start_deg, *end_deg);
                    if pts.len() < 2 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    pb.move_to(pts[0][0] as f32, pts[0][1] as f32);
                    for p in &pts[1..] {
                        pb.line_to(p[0] as f32, p[1] as f32);
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(None);
                        surface.set_stroke(Some(kstroke));
                        surface.draw_path(&path);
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
                    let Some([pcx, pcy]) = vp.map_point(*cx, *cy, *space) else {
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
                    let pts =
                        sample_wedge_polygon(pcx, pcy, rx, ry, irx, iry, *start_deg, *end_deg);
                    if pts.len() < 3 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    pb.move_to(pts[0][0] as f32, pts[0][1] as f32);
                    for p in &pts[1..] {
                        pb.line_to(p[0] as f32, p[1] as f32);
                    }
                    pb.close();
                    let Some(path) = pb.finish() else {
                        continue;
                    };
                    let kfill = fill.as_ref().and_then(|f| build_fill(f, FillRule::NonZero));
                    let kstroke = stroke.as_ref().and_then(build_stroke);
                    if kfill.is_some() {
                        surface.set_fill(kfill);
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                    if let Some(f) = fill.as_ref() {
                        let eff_h = effective_hatch(f.effective_hatch(), axes_hatch);
                        if !eff_h.is_none()
                            && let Some(bounds) = polygon_bounds(&pts)
                        {
                            let hcol = hatch_stroke_color(
                                stroke.as_ref().map(|s| s.color),
                                f.alpha,
                                theme,
                            );
                            draw_hatch_in_path(
                                surface,
                                Some(&path),
                                bounds,
                                vp.plot_box,
                                eff_h,
                                hcol,
                            )?;
                        }
                    }
                    if let Some(st) = kstroke {
                        surface.set_fill(None);
                        surface.set_stroke(Some(st));
                        surface.draw_path(&path);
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
                    let Some(kr) = krect(r) else {
                        continue;
                    };
                    let mut pb = PathBuilder::new();
                    pb.push_rect(kr);
                    let Some(path) = pb.finish() else {
                        continue;
                    };
                    let kfill = fill.as_ref().and_then(|f| build_fill(f, FillRule::NonZero));
                    let kstroke = stroke.as_ref().and_then(build_stroke);
                    if kfill.is_some() {
                        surface.set_fill(kfill);
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                    if let Some(f) = fill.as_ref() {
                        let eff_h = effective_hatch(f.effective_hatch(), axes_hatch);
                        if !eff_h.is_none() {
                            let hcol = hatch_stroke_color(
                                stroke.as_ref().map(|s| s.color),
                                f.alpha,
                                theme,
                            );
                            draw_hatch_in_rect(surface, r, vp.plot_box, eff_h, hcol)?;
                        }
                    }
                    if let Some(st) = kstroke {
                        surface.set_fill(None);
                        surface.set_stroke(Some(st));
                        surface.draw_path(&path);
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
                    let Some([px, py]) = vp.map_point(*x, *y, *space) else {
                        continue;
                    };
                    draw_annotation_styled(
                        surface,
                        fonts,
                        text,
                        px,
                        py,
                        style.font_size_pt,
                        style.font_weight(),
                        style.italic,
                        style.effective_color(),
                        style.ha,
                        style.va,
                        None,
                        if style.rotation_deg.is_finite() {
                            style.rotation_deg
                        } else {
                            0.0
                        },
                        None,
                        0.0,
                        None,
                        None,
                        0.0,
                        None,
                        None,
                        theme.axes_linewidth,
                    );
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
                    let Some(dest_size) = Size::from_wh(r.width as f32, r.height as f32) else {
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
                    let mut png_bytes = Vec::new();
                    {
                        let mut encoder = png::Encoder::new(&mut png_bytes, *width, *height);
                        encoder.set_color(png::ColorType::Rgba);
                        encoder.set_depth(png::BitDepth::Eight);
                        let mut writer = encoder
                            .write_header()
                            .map_err(|e| PdfError::Generation(format!("png header error: {e}")))?;
                        writer
                            .write_image_data(&oriented)
                            .map_err(|e| PdfError::Generation(format!("png encode error: {e}")))?;
                    }
                    let krilla_img = Image::from_png(
                        png_bytes.into(),
                        matches!(interpolation, Interpolation::Bilinear),
                    )
                    .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;
                    surface.push_transform(&Transform::from_translate(r.x as f32, r.y as f32));
                    surface.draw_image(krilla_img, dest_size);
                    surface.pop();
                }
                PaintCmd::PushClip { rect, space } => {
                    if let Some((r, _, _)) = vp.map_rect(*rect, *space)
                        && let Some(kr) = krect(r)
                    {
                        let mut pb = PathBuilder::new();
                        pb.push_rect(kr);
                        if let Some(path) = pb.finish() {
                            surface.push_clip_path(&path, &FillRule::NonZero);
                            pushed_clips += 1;
                        }
                    }
                }
                PaintCmd::PopClip => {
                    if pushed_clips > 0 {
                        surface.pop();
                        pushed_clips -= 1;
                    }
                }
                PaintCmd::Group { commands, .. } => {
                    paint_commands(surface, commands, vp, axes_hatch, theme, fonts)?;
                }
            }
        }
        Ok(())
    })();

    while pushed_clips > 0 {
        surface.pop();
        pushed_clips -= 1;
    }

    result
}
