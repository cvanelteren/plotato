//! Thin SVG painter for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Designed to be callable from both 2D Cartesian axes (via [`paint_display_list`])
//! and 3D / plot-rect-only axes (via [`paint_display_list_in_rect`]).

use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch, resolve_hatch_color};
use crate::util::{DataMapper2D, push_opacity_attr, push_text_styled, write_escaped_xml};
use base64::Engine as _;
use plotato_core::Interpolation;
use plotato_core::display_list::{
    CoordSpace, DisplayList, DisplayRect, FillStyle, PaintCmd, StrokeStyle,
    ordered_command_indices, sample_arc_points, sample_wedge_polygon, split_finite_subpaths,
};
use plotato_layout::Rect;
use plotato_style::{HatchPattern, Theme, valign_center_y};
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

fn deterministic_clip_id(plot_box: Rect, rx: f64, ry: f64, rw: f64, rh: f64, seq: u64) -> String {
    let mut h = DefaultHasher::new();
    plot_box.x.to_bits().hash(&mut h);
    plot_box.y.to_bits().hash(&mut h);
    rx.to_bits().hash(&mut h);
    ry.to_bits().hash(&mut h);
    rw.to_bits().hash(&mut h);
    rh.to_bits().hash(&mut h);
    seq.hash(&mut h);
    format!("dl-clip-{:012x}", h.finish() & 0xFFFF_FFFF_FFFF)
}

/// Coordinate viewport for painting a [`DisplayList`] in SVG point coordinates.
pub(crate) struct SvgDisplayViewport<'a> {
    pub(crate) plot_box: Rect,
    pub(crate) data_mapper: Option<&'a DataMapper2D<'a>>,
}

impl<'a> SvgDisplayViewport<'a> {
    #[inline]
    pub(crate) fn cartesian(mapper: &'a DataMapper2D<'a>) -> Self {
        Self {
            plot_box: mapper.plot_box,
            data_mapper: Some(mapper),
        }
    }

    /// Plot-rect-only viewport (suitable for 3D axes or overlays using [`CoordSpace::AxesFraction`]).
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

    /// Map a [`DisplayRect`] to `(rx, ry, rw, rh, flip_x, flip_y)` in screen points.
    fn map_rect(
        &self,
        rect: DisplayRect,
        space: CoordSpace,
    ) -> Option<(f64, f64, f64, f64, bool, bool)> {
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
        // Row 0 is the top edge (y + height -> py1). In non-inverted y-up space py1 < py0.
        let flip_x = px1 < px0;
        let flip_y = py1 > py0;
        Some((rx, ry, rw, rh, flip_x, flip_y))
    }
}

/// Paint a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(crate) fn paint_display_list(
    out: &mut String,
    dl: &DisplayList,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let vp = SvgDisplayViewport::cartesian(mapper);
    paint_display_list_viewport(out, dl, &vp, theme, ax_hatch, hatches)
}

/// Paint a [`DisplayList`] using only a plot rect (for 3D axes or `AxesFraction` overlays).
#[allow(dead_code)]
pub(crate) fn paint_display_list_in_rect(
    out: &mut String,
    dl: &DisplayList,
    plot_box: Rect,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let vp = SvgDisplayViewport::plot_rect_only(plot_box);
    paint_display_list_viewport(out, dl, &vp, theme, ax_hatch, hatches)
}

fn paint_display_list_viewport(
    out: &mut String,
    dl: &DisplayList,
    vp: &SvgDisplayViewport<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    if dl.commands.is_empty() {
        return Ok(());
    }
    let mut clip_seq = 0u64;
    paint_commands(
        out,
        &dl.commands,
        vp,
        theme,
        ax_hatch,
        hatches,
        &mut clip_seq,
    )
}

fn write_stroke_attrs(out: &mut String, stroke: &StrokeStyle) {
    let eff_alpha = stroke.effective_alpha();
    let _ = write!(
        out,
        " stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"{}\" stroke-linejoin=\"{}\"",
        stroke.color.to_svg_rgb(),
        stroke.width_pt,
        stroke.cap.as_svg_str(),
        stroke.join.as_svg_str(),
    );
    push_opacity_attr(out, "stroke-opacity", eff_alpha);
    let dashes = stroke.normalized_dashes();
    if !dashes.is_empty() {
        out.push_str(" stroke-dasharray=\"");
        for (i, d) in dashes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d:.2}");
        }
        out.push('"');
    }
}

fn resolve_fill_and_hatch(
    fill: Option<&FillStyle>,
    stroke: Option<&StrokeStyle>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> (Option<(String, f32)>, Option<String>) {
    let Some(f) = fill else {
        return (None, None);
    };
    let eff_alpha = f.effective_alpha();
    if eff_alpha <= 0.0 {
        return (None, None);
    }
    let eff_hatch = resolve_hatch(f.effective_hatch(), ax_hatch);
    let hatch_id = if !eff_hatch.is_none() {
        let edge_col = stroke.filter(|s| s.is_visible()).map(|s| s.color);
        let hcol = resolve_hatch_color(f.color, eff_alpha, edge_col, theme);
        hatches.register(eff_hatch, hcol, f.alpha)
    } else {
        None
    };
    (Some((f.color.to_svg_rgb(), eff_alpha)), hatch_id)
}

fn write_path_d_ring(d: &mut String, ring: &[(f64, f64)]) {
    if ring.len() < 3 {
        return;
    }
    let _ = write!(d, "M{:.2},{:.2}", ring[0].0, ring[0].1);
    for &(px, py) in &ring[1..] {
        let _ = write!(d, " L{px:.2},{py:.2}");
    }
    d.push('Z');
}

fn paint_commands(
    out: &mut String,
    commands: &[PaintCmd],
    vp: &SvgDisplayViewport<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
    clip_seq: &mut u64,
) -> Result<(), SvgError> {
    let order = ordered_command_indices(commands);
    let mut open_clips: usize = 0;

    for idx in order {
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
                for sub in split_finite_subpaths(points) {
                    let mapped: Vec<(f64, f64)> = sub
                        .iter()
                        .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                        .collect();
                    if mapped.len() < 2 {
                        continue;
                    }
                    let mut d = String::with_capacity(mapped.len() * 14);
                    let _ = write!(d, "M{:.2},{:.2}", mapped[0].0, mapped[0].1);
                    for &(px, py) in &mapped[1..] {
                        let _ = write!(d, " L{px:.2},{py:.2}");
                    }
                    if *closed {
                        d.push('Z');
                    }
                    let _ = write!(out, "<path d=\"{d}\" fill=\"none\"");
                    write_stroke_attrs(out, stroke);
                    out.push_str("/>\n");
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
                let mut d = String::with_capacity(ext.len() * 14);
                write_path_d_ring(&mut d, &ext);
                let mut has_holes = false;
                for hole in holes {
                    let hpts: Vec<(f64, f64)> = hole
                        .iter()
                        .filter_map(|&[x, y]| vp.map_point(x, y, *space))
                        .collect();
                    if hpts.len() >= 3 {
                        d.push(' ');
                        write_path_d_ring(&mut d, &hpts);
                        has_holes = true;
                    }
                }
                let (fill_info, hatch_id) = resolve_fill_and_hatch(
                    fill.as_ref(),
                    stroke.as_ref(),
                    theme,
                    ax_hatch,
                    hatches,
                );
                let visible_stroke = stroke.as_ref().filter(|s| s.is_visible());
                if fill_info.is_none() && visible_stroke.is_none() {
                    continue;
                }
                let fill_rule = if has_holes {
                    " fill-rule=\"evenodd\""
                } else {
                    ""
                };
                if let Some((fcol, falpha)) = fill_info {
                    let _ = write!(out, "<path d=\"{d}\"{fill_rule} fill=\"{fcol}\"");
                    push_opacity_attr(out, "fill-opacity", falpha);
                    if hatch_id.is_none() {
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                    }
                    out.push_str("/>\n");
                    if let Some(hid) = hatch_id {
                        let _ = write!(out, "<path d=\"{d}\"{fill_rule} fill=\"url(#{hid})\"");
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                        out.push_str("/>\n");
                    }
                } else if let Some(st) = visible_stroke {
                    let _ = write!(out, "<path d=\"{d}\" fill=\"none\"");
                    write_stroke_attrs(out, st);
                    out.push_str("/>\n");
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
                let (fill_info, hatch_id) = resolve_fill_and_hatch(
                    fill.as_ref(),
                    stroke.as_ref(),
                    theme,
                    ax_hatch,
                    hatches,
                );
                let visible_stroke = stroke.as_ref().filter(|s| s.is_visible());
                if fill_info.is_none() && visible_stroke.is_none() {
                    continue;
                }
                let is_circle = (rx - ry).abs() < 0.05;
                let write_geom = |buf: &mut String| {
                    if is_circle {
                        let _ =
                            write!(buf, "<circle cx=\"{pcx:.2}\" cy=\"{pcy:.2}\" r=\"{rx:.2}\"");
                    } else {
                        let _ = write!(
                            buf,
                            "<ellipse cx=\"{pcx:.2}\" cy=\"{pcy:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\""
                        );
                    }
                };
                if let Some((fcol, falpha)) = fill_info {
                    write_geom(out);
                    let _ = write!(out, " fill=\"{fcol}\"");
                    push_opacity_attr(out, "fill-opacity", falpha);
                    if hatch_id.is_none() {
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                    }
                    out.push_str("/>\n");
                    if let Some(hid) = hatch_id {
                        write_geom(out);
                        let _ = write!(out, " fill=\"url(#{hid})\"");
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                        out.push_str("/>\n");
                    }
                } else if let Some(st) = visible_stroke {
                    write_geom(out);
                    out.push_str(" fill=\"none\"");
                    write_stroke_attrs(out, st);
                    out.push_str("/>\n");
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
                let pts = sample_arc_points(pcx, pcy, rx, ry, *start_deg, *end_deg);
                if pts.len() < 2 {
                    continue;
                }
                let mut d = String::with_capacity(pts.len() * 14);
                let _ = write!(d, "M{:.2},{:.2}", pts[0][0], pts[0][1]);
                for &[px, py] in &pts[1..] {
                    let _ = write!(d, " L{px:.2},{py:.2}");
                }
                let _ = write!(out, "<path d=\"{d}\" fill=\"none\"");
                write_stroke_attrs(out, stroke);
                out.push_str("/>\n");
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
                let pts = sample_wedge_polygon(pcx, pcy, rx, ry, irx, iry, *start_deg, *end_deg);
                if pts.len() < 3 {
                    continue;
                }
                let ring: Vec<(f64, f64)> = pts.iter().map(|&[x, y]| (x, y)).collect();
                let mut d = String::with_capacity(ring.len() * 14);
                write_path_d_ring(&mut d, &ring);
                let (fill_info, hatch_id) = resolve_fill_and_hatch(
                    fill.as_ref(),
                    stroke.as_ref(),
                    theme,
                    ax_hatch,
                    hatches,
                );
                let visible_stroke = stroke.as_ref().filter(|s| s.is_visible());
                if fill_info.is_none() && visible_stroke.is_none() {
                    continue;
                }
                if let Some((fcol, falpha)) = fill_info {
                    let _ = write!(out, "<path d=\"{d}\" fill=\"{fcol}\"");
                    push_opacity_attr(out, "fill-opacity", falpha);
                    if hatch_id.is_none() {
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                    }
                    out.push_str("/>\n");
                    if let Some(hid) = hatch_id {
                        let _ = write!(out, "<path d=\"{d}\" fill=\"url(#{hid})\"");
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                        out.push_str("/>\n");
                    }
                } else if let Some(st) = visible_stroke {
                    let _ = write!(out, "<path d=\"{d}\" fill=\"none\"");
                    write_stroke_attrs(out, st);
                    out.push_str("/>\n");
                }
            }
            PaintCmd::Rect {
                rect,
                fill,
                stroke,
                space,
            } => {
                let Some((rx, ry, rw, rh, _, _)) = vp.map_rect(*rect, *space) else {
                    continue;
                };
                let (fill_info, hatch_id) = resolve_fill_and_hatch(
                    fill.as_ref(),
                    stroke.as_ref(),
                    theme,
                    ax_hatch,
                    hatches,
                );
                let visible_stroke = stroke.as_ref().filter(|s| s.is_visible());
                if fill_info.is_none() && visible_stroke.is_none() {
                    continue;
                }
                if let Some((fcol, falpha)) = fill_info {
                    let _ = write!(
                        out,
                        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{fcol}\""
                    );
                    push_opacity_attr(out, "fill-opacity", falpha);
                    if hatch_id.is_none() {
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                    }
                    out.push_str("/>\n");
                    if let Some(hid) = hatch_id {
                        let _ = write!(
                            out,
                            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"url(#{hid})\""
                        );
                        if let Some(st) = visible_stroke {
                            write_stroke_attrs(out, st);
                        }
                        out.push_str("/>\n");
                    }
                } else if let Some(st) = visible_stroke {
                    let _ = write!(
                        out,
                        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"none\""
                    );
                    write_stroke_attrs(out, st);
                    out.push_str("/>\n");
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
                let rot = if style.rotation_deg.is_finite() {
                    style.rotation_deg
                } else {
                    0.0
                };
                push_text_styled(
                    out,
                    text,
                    px,
                    cy,
                    style.font_size_pt,
                    style.font_weight(),
                    style.italic,
                    style.effective_color(),
                    style.ha,
                    rot,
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
                let Some((rx, ry, rw, rh, flip_x, flip_y)) = vp.map_rect(*rect, *space) else {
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
                        .map_err(|e| SvgError::Encoding(e.to_string()))?;
                    writer
                        .write_image_data(&oriented)
                        .map_err(|e| SvgError::Encoding(e.to_string()))?;
                }
                let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
                let _ = write!(
                    out,
                    "<image href=\"data:image/png;base64,{b64}\" x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" preserveAspectRatio=\"none\""
                );
                if *interpolation == Interpolation::Nearest {
                    out.push_str(" image-rendering=\"pixelated\"");
                }
                out.push_str("/>\n");
            }
            PaintCmd::PushClip { rect, space } => {
                if let Some((rx, ry, rw, rh, _, _)) = vp.map_rect(*rect, *space) {
                    *clip_seq += 1;
                    let cid = deterministic_clip_id(vp.plot_box, rx, ry, rw, rh, *clip_seq);
                    let _ = writeln!(
                        out,
                        "<defs><clipPath id=\"{cid}\"><rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\"/></clipPath></defs>"
                    );
                    let _ = writeln!(out, "<g clip-path=\"url(#{cid})\">");
                } else {
                    out.push_str("<g>\n");
                }
                open_clips += 1;
            }
            PaintCmd::PopClip => {
                if open_clips > 0 {
                    out.push_str("</g>\n");
                    open_clips -= 1;
                }
            }
            PaintCmd::Group { id, commands, .. } => {
                if let Some(gid) = id.as_deref().filter(|s| !s.is_empty()) {
                    out.push_str("<g data-dl-group=\"");
                    write_escaped_xml(out, gid);
                    out.push_str("\">\n");
                    paint_commands(out, commands, vp, theme, ax_hatch, hatches, clip_seq)?;
                    out.push_str("</g>\n");
                } else {
                    paint_commands(out, commands, vp, theme, ax_hatch, hatches, clip_seq)?;
                }
            }
        }
    }

    while open_clips > 0 {
        out.push_str("</g>\n");
        open_clips -= 1;
    }

    Ok(())
}
