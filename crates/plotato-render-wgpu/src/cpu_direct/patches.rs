//! Direct CPU rasterization of reference lines/spans, shape patches, and annotations.

use plotato_core::{AnnotationSpec, AxesSpec, FigureSpec, PatchSpec, ScaleKind};
use plotato_layout::AxesLayout;
use plotato_style::{
    DEFAULT_LINESPACING, FontWeight, LineStyle, TextAlign, TextVAlign, Theme,
    clip_arrow_tail_to_text_bbox_styled_for_mode, measure_text_size_for_mode_styled,
    valign_center_y_with_linespacing,
};
use resvg::tiny_skia::{FillRule, LineCap, LineJoin, Mask, PathBuilder, Pixmap, Stroke, Transform};

use crate::WgpuError;
use crate::text::TextLabel;

use super::hatch::{
    fill_path_with_hatch, fill_rect_with_hatch, resolve_hatch, resolve_hatch_color,
};
use super::primitives::{
    DirectMapper, build_ellipse_path, build_rounded_rect_path, fill_and_stroke_rect_px,
    flush_labels_to_pixmap, make_stroke, series_zorder, solid_paint, stroke_segment,
};
use super::series_1d::{is_bg_raster_series, render_single_series_direct};

#[allow(clippy::too_many_arguments)]
fn render_single_ref_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    clip_mask: &Mask,
) {
    let pb = mapper.plot_box;
    match patch {
        PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color,
            alpha,
            edgecolor,
            linewidth,
            hatch,
            ..
        } => {
            let y0 = mapper.map_y_px(*ymin);
            let y1 = mapper.map_y_px(*ymax);
            let x0 = ((pb.x + xmin_frac * pb.width) * sx) as f32;
            let x1 = ((pb.x + xmax_frac * pb.width) * sx) as f32;
            if y0.is_finite() && y1.is_finite() && x0.is_finite() && x1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
                let (rx, ry, rw, rh) = (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                let eff_hatch = resolve_hatch(*hatch, plotato_style::HatchPattern::None);
                fill_and_stroke_rect_px(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    *color,
                    fill_alpha,
                    if eff_hatch.is_none() { eff_ec } else { None },
                    (lw as f32) * scale,
                    *alpha,
                    true,
                    Some(clip_mask),
                );
                if !eff_hatch.is_none() {
                    let hc = resolve_hatch_color(*color, fill_alpha, eff_ec, theme);
                    fill_rect_with_hatch(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        eff_hatch,
                        hc,
                        *alpha,
                        scale,
                        Some(clip_mask),
                    );
                    fill_and_stroke_rect_px(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        plotato_style::Color::TRANSPARENT,
                        0.0,
                        eff_ec,
                        (lw as f32) * scale,
                        *alpha,
                        true,
                        Some(clip_mask),
                    );
                }
            }
        }
        PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color,
            alpha,
            edgecolor,
            linewidth,
            hatch,
            ..
        } => {
            let x0 = mapper.map_x_px(*xmin);
            let x1 = mapper.map_x_px(*xmax);
            let y0 = ((pb.y + (1.0 - ymin_frac) * pb.height) * sy) as f32;
            let y1 = ((pb.y + (1.0 - ymax_frac) * pb.height) * sy) as f32;
            if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
                let (rx, ry, rw, rh) = (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                let eff_hatch = resolve_hatch(*hatch, plotato_style::HatchPattern::None);
                fill_and_stroke_rect_px(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    *color,
                    fill_alpha,
                    if eff_hatch.is_none() { eff_ec } else { None },
                    (lw as f32) * scale,
                    *alpha,
                    true,
                    Some(clip_mask),
                );
                if !eff_hatch.is_none() {
                    let hc = resolve_hatch_color(*color, fill_alpha, eff_ec, theme);
                    fill_rect_with_hatch(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        eff_hatch,
                        hc,
                        *alpha,
                        scale,
                        Some(clip_mask),
                    );
                    fill_and_stroke_rect_px(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        plotato_style::Color::TRANSPARENT,
                        0.0,
                        eff_ec,
                        (lw as f32) * scale,
                        *alpha,
                        true,
                        Some(clip_mask),
                    );
                }
            }
        }
        PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let py = mapper.map_y_px(*y);
            let x0 = ((pb.x + xmin_frac * pb.width) * sx) as f32;
            let x1 = ((pb.x + xmax_frac * pb.width) * sx) as f32;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if py.is_finite()
                && x0.is_finite()
                && x1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let stroke = make_stroke(
                    (*linewidth as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    *linestyle,
                    *linewidth,
                    scale,
                );
                stroke_segment(
                    pixmap,
                    x0,
                    py,
                    x1,
                    py,
                    *color,
                    *alpha,
                    &stroke,
                    Some(clip_mask),
                );
            }
        }
        PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let px = mapper.map_x_px(*x);
            let y0 = ((pb.y + (1.0 - ymin_frac) * pb.height) * sy) as f32;
            let y1 = ((pb.y + (1.0 - ymax_frac) * pb.height) * sy) as f32;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if px.is_finite()
                && y0.is_finite()
                && y1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let stroke = make_stroke(
                    (*linewidth as f32) * scale,
                    LineCap::Butt,
                    LineJoin::Miter,
                    *linestyle,
                    *linewidth,
                    scale,
                );
                stroke_segment(
                    pixmap,
                    px,
                    y0,
                    px,
                    y1,
                    *color,
                    *alpha,
                    &stroke,
                    Some(clip_mask),
                );
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_shape_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    match patch {
        PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            if let (Some((x0, y0)), Some((x1, y1))) = (
                mapper.map_point_px(*x, *y),
                mapper.map_point_px(*x + *width, *y + *height),
            ) {
                let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                let (rx, ry, rw, rh) = (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                fill_and_stroke_rect_px(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    *facecolor,
                    fill_alpha,
                    if hatch.is_none() { *edgecolor } else { None },
                    (*edgewidth as f32) * scale,
                    *alpha,
                    true,
                    Some(clip_mask),
                );
                if !hatch.is_none() {
                    let hc = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                    fill_rect_with_hatch(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        *hatch,
                        hc,
                        *alpha,
                        scale,
                        Some(clip_mask),
                    );
                    fill_and_stroke_rect_px(
                        pixmap,
                        rx,
                        ry,
                        rw,
                        rh,
                        plotato_style::Color::TRANSPARENT,
                        0.0,
                        *edgecolor,
                        (*edgewidth as f32) * scale,
                        *alpha,
                        true,
                        Some(clip_mask),
                    );
                }
            }
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            if let (Some((px, py)), Some((rx_px_pt, _)), Some((_, ry_px_pt))) = (
                mapper.map_point_px(*cx, *cy),
                mapper.map_point_px(*cx + *radius, *cy),
                mapper.map_point_px(*cx, *cy + *radius),
            ) {
                let rx = (rx_px_pt - px).abs();
                let ry = (ry_px_pt - py).abs();
                if let Some(path) = build_ellipse_path(px, py, rx, ry) {
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                    if fill_alpha > 0.0 {
                        let paint = solid_paint(*facecolor, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if !hatch.is_none() {
                        let hc = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                        fill_path_with_hatch(
                            pixmap,
                            &path,
                            *hatch,
                            hc,
                            *alpha,
                            scale,
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let paint = solid_paint(*ec, *alpha, true);
                            let stroke = Stroke {
                                width: (*edgewidth as f32) * scale,
                                ..Stroke::default()
                            };
                            pixmap.stroke_path(
                                &path,
                                &paint,
                                &stroke,
                                Transform::identity(),
                                Some(clip_mask),
                            );
                        }
                    }
                }
            }
        }
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            let mapped: Vec<(f32, f32)> = points
                .iter()
                .filter_map(|&[px, py]| mapper.map_point_px(px, py))
                .collect();
            if mapped.len() >= 3 {
                let mut pb = PathBuilder::new();
                pb.move_to(mapped[0].0, mapped[0].1);
                for &(mx, my) in &mapped[1..] {
                    pb.line_to(mx, my);
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                    if fill_alpha > 0.0 {
                        let paint = solid_paint(*facecolor, *alpha, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                    if !hatch.is_none() {
                        let hc = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                        fill_path_with_hatch(
                            pixmap,
                            &path,
                            *hatch,
                            hc,
                            *alpha,
                            scale,
                            Some(clip_mask),
                        );
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let paint = solid_paint(*ec, *alpha, true);
                            let stroke = Stroke {
                                width: (*edgewidth as f32) * scale,
                                line_join: LineJoin::Round,
                                ..Stroke::default()
                            };
                            pixmap.stroke_path(
                                &path,
                                &paint,
                                &stroke,
                                Transform::identity(),
                                Some(clip_mask),
                            );
                        }
                    }
                }
            }
        }
        PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            linewidth,
            head_length,
            head_width,
            font_size,
            clip_text,
            clip_ha,
            clip_va,
            clip_pad_pt,
            clip_rotation_deg,
            clip_bold,
            clip_italic,
            clip_linespacing,
            ..
        } => {
            if let (Some((tx, ty)), Some((sx_pt, sy_pt))) = (
                mapper.map_point_pt(*x, *y),
                mapper.map_point_pt(xytext[0], xytext[1]),
            ) {
                let dx = tx - sx_pt;
                let dy = ty - sy_pt;
                let len = dx.hypot(dy);
                let has_shaft = *linewidth > 0.0;
                let lw = linewidth.max(0.6);
                if len > 1e-3 && len.is_finite() && color.a > 0.0 {
                    let ux = dx / len;
                    let uy = dy / len;
                    let perp_x = -uy;
                    let perp_y = ux;
                    let hl = if has_shaft {
                        head_length.max(2.0).min(len * 0.7)
                    } else {
                        head_length.max(2.0)
                    };
                    let hw = 0.5 * head_width.max(1.5);
                    let shaft_x = tx - ux * hl;
                    let shaft_y = ty - uy * hl;

                    let (mut csx, mut csy) = (sx_pt, sy_pt);
                    if has_shaft
                        && let Some(ctext) = clip_text
                            .as_deref()
                            .or(text.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        let eff_ha = clip_ha.unwrap_or_else(|| {
                            if clip_text.is_none() {
                                if dx > 2.0 {
                                    TextAlign::Right
                                } else if dx < -2.0 {
                                    TextAlign::Left
                                } else {
                                    TextAlign::Center
                                }
                            } else {
                                TextAlign::Left
                            }
                        });
                        let eff_va = clip_va.unwrap_or(TextVAlign::Center);
                        let eff_pad = clip_pad_pt.map(|p| p + 1.5).unwrap_or(2.5);
                        let font_stack = theme.font_family_stack();
                        let (nx, ny) = clip_arrow_tail_to_text_bbox_styled_for_mode(
                            sx_pt,
                            sy_pt,
                            tx,
                            ty,
                            ctext,
                            font_size.unwrap_or(theme.font_size),
                            *clip_bold,
                            *clip_italic,
                            *clip_linespacing,
                            clip_rotation_deg.unwrap_or(0.0),
                            eff_ha,
                            eff_va,
                            eff_pad,
                            font_stack.as_ref(),
                            crate::text::active_wgpu_text_mode().into(),
                        );
                        let max_move = (len - hl).max(0.0);
                        if (nx - sx_pt).hypot(ny - sy_pt) < max_move {
                            csx = nx;
                            csy = ny;
                        } else {
                            csx = shaft_x;
                            csy = shaft_y;
                        }
                    }

                    if has_shaft && (shaft_x - csx).hypot(shaft_y - csy) > 0.25 {
                        let stroke = Stroke {
                            width: (lw as f32) * scale,
                            line_cap: LineCap::Round,
                            ..Stroke::default()
                        };
                        stroke_segment(
                            pixmap,
                            (csx * sx) as f32,
                            (csy * sy) as f32,
                            (shaft_x * sx) as f32,
                            (shaft_y * sy) as f32,
                            *color,
                            1.0,
                            &stroke,
                            Some(clip_mask),
                        );
                    }

                    let bx1 = shaft_x + perp_x * hw;
                    let by1 = shaft_y + perp_y * hw;
                    let bx2 = shaft_x - perp_x * hw;
                    let by2 = shaft_y - perp_y * hw;
                    let mut pb = PathBuilder::new();
                    pb.move_to((tx * sx) as f32, (ty * sy) as f32);
                    pb.line_to((bx1 * sx) as f32, (by1 * sy) as f32);
                    pb.line_to((bx2 * sx) as f32, (by2 * sy) as f32);
                    pb.close();
                    if let Some(path) = pb.finish() {
                        let paint = solid_paint(*color, 1.0, true);
                        pixmap.fill_path(
                            &path,
                            &paint,
                            FillRule::Winding,
                            Transform::identity(),
                            Some(clip_mask),
                        );
                    }
                }

                if let Some(lbl) = text.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    let align = if dx > 2.0 {
                        TextAlign::Right
                    } else if dx < -2.0 {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };
                    let (ox, oy) = if len > 1e-3 {
                        (-2.5 * dx / len, -2.5 * dy / len)
                    } else {
                        (0.0, 0.0)
                    };
                    let arrow_label = TextLabel {
                        text: lbl.to_string(),
                        x_pt: sx_pt + ox,
                        y_pt: sy_pt + oy,
                        font_size_pt: font_size.unwrap_or(theme.font_size),
                        weight: FontWeight::Normal,
                        color: *color,
                        align,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    };
                    let w = pixmap.width();
                    let h = pixmap.height();
                    crate::text::composite_labels_premul_with_family(
                        pixmap.data_mut(),
                        w,
                        h,
                        &[arrow_label],
                        dpi,
                        font_stack,
                        Some(clip_mask.data()),
                    )?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_shape_patches_direct(
    pixmap: &mut Pixmap,
    patches: &[PatchSpec],
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    for patch in patches {
        if patch.zorder().is_some() || patch.is_reference() {
            continue;
        }
        render_single_shape_patch_direct(
            pixmap, patch, mapper, theme, sx, sy, scale, dpi, font_stack, clip_mask,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_series_and_patches_direct_with_grid<F>(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
    mut mid_grid: Option<F>,
) -> Result<(), WgpuError>
where
    F: FnMut(&mut Pixmap),
{
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();

    // 1. Default-zorder reference patches drawn behind series (unless bg raster promotes HLine/VLine)
    for patch in &ax.patches {
        if patch.zorder().is_some() {
            continue;
        }
        let draw_underlay = if max_bg_raster_z.is_some() {
            matches!(patch, PatchSpec::HSpan { .. } | PatchSpec::VSpan { .. })
        } else {
            patch.is_reference()
        };
        if draw_underlay {
            render_single_ref_patch_direct(pixmap, patch, mapper, theme, sx, sy, scale, clip_mask);
        }
    }

    // 2. Interleaved series + explicit-zorder ref/shape patches (+ bg-raster default HLine/VLine)
    let mut items: Vec<(i32, u8, usize)> =
        Vec::with_capacity(ax.series.len() + ax.patches.len() + 1);
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, patch) in ax.patches.iter().enumerate() {
        if let Some(z) = patch.zorder() {
            let kind = if patch.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        } else if let Some(bg_z) = max_bg_raster_z
            && matches!(patch, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
        {
            items.push((bg_z, 2, j));
        }
    }
    if mid_grid.is_some() {
        items.push((1, 4, 0));
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));

    for (_, kind, idx) in items {
        match kind {
            1 => {
                render_single_series_direct(
                    pixmap,
                    spec,
                    &ax.series[idx],
                    ax.config.hatch,
                    mapper,
                    theme,
                    scale,
                    dpi,
                    font_stack,
                    clip_box_px,
                    clip_mask,
                    decimate_lines,
                )?;
            }
            4 => {
                if let Some(ref mut f) = mid_grid {
                    f(pixmap);
                }
            }
            3 => {
                render_single_shape_patch_direct(
                    pixmap,
                    &ax.patches[idx],
                    mapper,
                    theme,
                    sx,
                    sy,
                    scale,
                    dpi,
                    font_stack,
                    clip_mask,
                )?;
            }
            _ => {
                render_single_ref_patch_direct(
                    pixmap,
                    &ax.patches[idx],
                    mapper,
                    theme,
                    sx,
                    sy,
                    scale,
                    clip_mask,
                );
            }
        }
    }

    // 3. Default-zorder shape patches drawn on top of series
    render_shape_patches_direct(
        pixmap,
        &ax.patches,
        mapper,
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack,
        clip_mask,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_series_and_patches_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
    clip_box_px: (f32, f32, f32, f32),
    clip_mask: &Mask,
    decimate_lines: bool,
) -> Result<(), WgpuError> {
    render_axes_series_and_patches_direct_with_grid(
        pixmap,
        spec,
        ax,
        mapper,
        theme,
        sx,
        sy,
        scale,
        dpi,
        font_stack,
        clip_box_px,
        clip_mask,
        decimate_lines,
        None::<fn(&mut Pixmap)>,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_single_annotation_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ann: &AnnotationSpec,
    px: f64,
    py: f64,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return Ok(());
    }
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let col = ann.color.unwrap_or(theme.label_color);
    let rot = if ann.rotation_deg.abs() > 1e-6 && ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_LINESPACING);
    let cy = valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
    let theme_font_stack = theme.font_family_stack();

    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        // Flush earlier labels onto pixmap so opaque/semi-transparent annotation boxes
        // strictly occlude previously painted text in painter's order.
        flush_labels_to_pixmap(pixmap, labels, dpi, font_stack)?;

        let (tw, th) = measure_text_size_for_mode_styled(
            &ann.text,
            fs,
            matches!(ann.font_weight, FontWeight::Bold),
            ann.italic,
            ls,
            theme_font_stack.as_ref(),
            crate::text::active_wgpu_text_mode().into(),
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad >= 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let rx = match ann.align {
            TextAlign::Left => px - pad,
            TextAlign::Center => px - 0.5 * tw - pad,
            TextAlign::Right => px - tw - pad,
        };
        let ry = cy - 0.5 * th - pad;
        let rw = tw + 2.0 * pad;
        let rh = th + 2.0 * pad;
        let corner_r_pt = match ann.bbox_radius_pt.filter(|v| v.is_finite() && *v >= 0.0) {
            None => 1.5_f64.min(0.5 * rw.min(rh)),
            Some(r) => r.min(0.5 * rw.min(rh)),
        };
        if let Some(path) = build_rounded_rect_path(
            (rx * sx) as f32,
            (ry * sy) as f32,
            (rw * sx) as f32,
            (rh * sy) as f32,
            (corner_r_pt as f32) * scale,
        ) {
            let ts = if rot != 0.0 {
                Transform::from_rotate_at(rot as f32, (px * sx) as f32, (py * sy) as f32)
            } else {
                Transform::identity()
            };
            if let Some(fc) = ann.bbox_facecolor
                && fc.a > 0.0
            {
                let paint = solid_paint(fc, 1.0, true);
                pixmap.fill_path(&path, &paint, FillRule::Winding, ts, None);
            }
            let bbox_lw = ann
                .bbox_linewidth
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| theme.axes_linewidth.max(0.6));
            if let Some(ec) = ann.bbox_edgecolor
                && ec.a > 0.0
                && bbox_lw > 0.0
            {
                let paint = solid_paint(ec, 1.0, true);
                let stroke = Stroke {
                    width: (bbox_lw as f32) * scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, ts, None);
            }
        }
    }

    // Rotate both plain text and rich mathtext around the exact same anchor pivot (px, py)
    // as the bbox so rotated non-center-valign labels stay strictly inside their box.
    let (label_x, label_y) = if rot != 0.0 && (cy - py).abs() > 1e-6 {
        let (sin_t, cos_t) = rot.to_radians().sin_cos();
        let dy = cy - py;
        (px - dy * sin_t, py + dy * cos_t)
    } else {
        (px, cy)
    };

    labels.push(TextLabel {
        text: ann.text.clone(),
        x_pt: label_x,
        y_pt: label_y,
        font_size_pt: fs,
        weight: ann.font_weight,
        color: col,
        align: ann.align,
        rotation_deg: rot,
        border_color: ann.border_color,
        border_width_pt: if ann.border_width.is_finite() && ann.border_width > 0.0 {
            ann.border_width
        } else {
            0.0
        },
        bbox: None,
        linespacing: ann.linespacing,
        italic: ann.italic,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_annotations_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    invert_x: bool,
    invert_y: bool,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
    dpi: f64,
    font_stack: &str,
) -> Result<(), WgpuError> {
    if ax.annotations.is_empty() {
        return Ok(());
    }
    let mapper = DirectMapper::new(
        al.plot_box,
        x_bounds,
        y_bounds,
        xscale,
        yscale,
        invert_x,
        invert_y,
        &ax.config.color_norm,
        sx,
        sy,
    );
    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            mapper.map_point_pt(ann.x, ann.y)
        };
        if let Some((px, py)) = pos {
            render_single_annotation_direct(
                pixmap, labels, ann, px, py, theme, sx, sy, scale, dpi, font_stack,
            )?;
        }
    }
    Ok(())
}
