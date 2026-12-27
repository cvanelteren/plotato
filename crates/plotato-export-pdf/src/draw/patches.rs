//! 2D PatchSpec rendering, series/patch z-order interleaving, and WCS overlays.

use super::axes_2d::*;
use super::prelude::*;
use super::primitives::*;
use super::series_2d::*;

// ---------------------------------------------------------------------------
// PatchSpec Rendering (all 8 variants)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
pub(super) fn render_single_ref_line_2d(
    surface: &mut Surface<'_>,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
) {
    let pb = mapper.plot_box;
    match patch {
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
            if let Some(cy) = mapper.map_y(*y)
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
            {
                let x0 = pb.x + xmin_frac * pb.width;
                let x1 = pb.x + xmax_frac * pb.width;
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    x0,
                    cy,
                    x1,
                    cy,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    LineCap::Butt,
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
            if let Some(cx) = mapper.map_x(*x)
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
            {
                let y0 = pb.bottom() - ymin_frac * pb.height;
                let y1 = pb.bottom() - ymax_frac * pb.height;
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    cx,
                    y0,
                    cx,
                    y1,
                    color.with_alpha(color.a * *alpha),
                    *linewidth,
                    &dash,
                    LineCap::Butt,
                );
            }
        }
        _ => {}
    }
}

pub(super) fn render_interleaved_series_and_patches_2d_with_grid<F>(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
    mut mid_grid: Option<F>,
) -> Result<(), PdfError>
where
    F: FnMut(&mut Surface<'_>),
{
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Image { .. }
                    | SeriesSpec::QuadMesh { .. }
                    | SeriesSpec::GeoMesh { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::Contour { filled: true, .. }
            ) && series_zorder(s) <= 1
        })
        .map(series_zorder)
        .max();

    if max_bg_raster_z.is_some() {
        let span_refs: Vec<PatchSpec> = ax
            .patches
            .iter()
            .filter(|p| {
                matches!(
                    p,
                    PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
                )
            })
            .cloned()
            .collect();
        if !span_refs.is_empty() {
            render_patches_2d(surface, &span_refs, mapper, ax.config.hatch, theme, fonts)?;
        }
    } else {
        render_reference_patches_2d(surface, &ax.patches, mapper, ax.config.hatch, theme, fonts)?;
    }

    let mut items: Vec<(i32, u8, usize)> =
        Vec::with_capacity(ax.series.len() + ax.patches.len() + 1);
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, p) in ax.patches.iter().enumerate() {
        if let Some(z) = p.zorder() {
            let kind = if p.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        } else if let Some(bg_z) = max_bg_raster_z
            && matches!(p, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
        {
            items.push((bg_z, 2, j));
        }
    }
    if mid_grid.is_some() {
        items.push((1, 4, 0));
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));
    for (_, kind, idx) in items {
        if kind == 1 {
            render_series_2d(
                surface,
                spec,
                &ax.series[idx],
                mapper,
                &ax.config.color_norm,
                ax.config.hatch,
                theme,
                fonts,
            )?;
        } else if kind == 4 {
            if let Some(ref mut f) = mid_grid {
                f(surface);
            }
        } else {
            render_patches_2d(
                surface,
                std::slice::from_ref(&ax.patches[idx]),
                mapper,
                ax.config.hatch,
                theme,
                fonts,
            )?;
        }
    }

    render_shape_patches_2d(surface, &ax.patches, mapper, ax.config.hatch, theme, fonts)?;
    Ok(())
}

pub(super) fn render_interleaved_series_and_patches_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    render_interleaved_series_and_patches_2d_with_grid(
        surface,
        spec,
        ax,
        mapper,
        theme,
        fonts,
        None::<fn(&mut Surface<'_>)>,
    )
}

pub(super) fn render_reference_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| {
            matches!(
                p,
                PatchSpec::HSpan { zorder: None, .. }
                    | PatchSpec::VSpan { zorder: None, .. }
                    | PatchSpec::HLine { zorder: None, .. }
                    | PatchSpec::VLine { zorder: None, .. }
            )
        })
        .cloned()
        .collect();
    if refs.is_empty() {
        return Ok(());
    }
    render_patches_2d(surface, &refs, mapper, axes_hatch, theme, fonts)
}

pub(super) fn render_shape_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let shape_only: Vec<&PatchSpec> = patches
        .iter()
        .filter(|p| p.zorder().is_none() && !p.is_reference())
        .collect();
    if shape_only.is_empty() {
        return Ok(());
    }
    let cloned: Vec<PatchSpec> = shape_only.into_iter().cloned().collect();
    render_patches_2d(surface, &cloned, mapper, axes_hatch, theme, fonts)
}

pub(super) fn render_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = mapper.plot_box;
    for patch in patches {
        match patch {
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
                if let Some(cy) = mapper.map_y(*y)
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let x0 = pb.x + xmin_frac * pb.width;
                    let x1 = pb.x + xmax_frac * pb.width;
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_line(
                        surface,
                        x0,
                        cy,
                        x1,
                        cy,
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        LineCap::Butt,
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
                if let Some(cx) = mapper.map_x(*x)
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let y0 = pb.bottom() - ymin_frac * pb.height;
                    let y1 = pb.bottom() - ymax_frac * pb.height;
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_line(
                        surface,
                        cx,
                        y0,
                        cx,
                        y1,
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        LineCap::Butt,
                    );
                }
            }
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
                if let (Some(y0), Some(y1)) = (mapper.map_y(*ymin), mapper.map_y(*ymax)) {
                    let x0 = pb.x + xmin_frac * pb.width;
                    let x1 = pb.x + xmax_frac * pb.width;
                    let rect = Rect::new(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && lw > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), lw));
                    fill_stroke_rect(surface, rect, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(
                            surface,
                            rect,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_rect(surface, rect, None, stroke);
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
                if let (Some(x0), Some(x1)) = (mapper.map_x(*xmin), mapper.map_x(*xmax)) {
                    let y0 = pb.bottom() - ymin_frac * pb.height;
                    let y1 = pb.bottom() - ymax_frac * pb.height;
                    let rect = Rect::new(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && lw > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), lw));
                    fill_stroke_rect(surface, rect, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(
                            surface,
                            rect,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_rect(surface, rect, None, stroke);
                    }
                }
            }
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
                if let (Some(p0), Some(p1)) = (
                    mapper.map_point(*x, *y),
                    mapper.map_point(*x + *width, *y + *height),
                ) {
                    let rect = Rect::new(
                        p0[0].min(p1[0]),
                        p0[1].min(p1[1]),
                        (p1[0] - p0[0]).abs(),
                        (p1[1] - p0[1]).abs(),
                    );
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_rect(surface, rect, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() {
                        draw_hatch_in_rect(
                            surface,
                            rect,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_rect(surface, rect, None, stroke);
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
                if let (Some(pc), Some(px), Some(py)) = (
                    mapper.map_point(*cx, *cy),
                    mapper.map_point(*cx + *radius, *cy),
                    mapper.map_point(*cx, *cy + *radius),
                ) {
                    let rx = (px[0] - pc[0]).abs();
                    let ry = (py[1] - pc[1]).abs();
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_ellipse(surface, pc[0], pc[1], rx, ry, fill, None);
                    let eff_hatch = effective_hatch(*hatch, axes_hatch);
                    if !eff_hatch.is_none() && rx > 0.0 && ry > 0.0 {
                        let mut pb_ell = PathBuilder::new();
                        push_ellipse_path(
                            &mut pb_ell,
                            pc[0] as f32,
                            pc[1] as f32,
                            rx as f32,
                            ry as f32,
                        );
                        let ell_path = pb_ell.finish();
                        let bounds = Rect::new(pc[0] - rx, pc[1] - ry, 2.0 * rx, 2.0 * ry);
                        draw_hatch_in_path(
                            surface,
                            ell_path.as_ref(),
                            bounds,
                            pb,
                            eff_hatch,
                            hatch_stroke_color(*edgecolor, *alpha, theme),
                        )?;
                    }
                    if stroke.is_some() {
                        fill_stroke_ellipse(surface, pc[0], pc[1], rx, ry, None, stroke);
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
                let mut mapped = Vec::with_capacity(points.len());
                for p in points {
                    if let Some(mp) = mapper.map_point(p[0], p[1]) {
                        mapped.push(mp);
                    }
                }
                let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                let stroke = edgecolor
                    .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                    .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                fill_stroke_polygon(surface, &mapped, fill, None);
                let eff_hatch = effective_hatch(*hatch, axes_hatch);
                if !eff_hatch.is_none()
                    && let Some(bounds) = polygon_bounds(&mapped)
                {
                    let poly_path = build_polygon_path(&mapped);
                    draw_hatch_in_path(
                        surface,
                        poly_path.as_ref(),
                        bounds,
                        pb,
                        eff_hatch,
                        hatch_stroke_color(*edgecolor, *alpha, theme),
                    )?;
                }
                if stroke.is_some() {
                    fill_stroke_polygon(surface, &mapped, None, stroke);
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
                if let (Some(p_tail), Some(p_tip)) = (
                    mapper.map_point(xytext[0], xytext[1]),
                    mapper.map_point(*x, *y),
                ) {
                    if *linewidth > 0.0 {
                        let lw = linewidth.max(0.5);
                        if let Some(base) = draw_arrowhead(
                            surface,
                            p_tail,
                            p_tip,
                            *color,
                            head_length.max(1.5),
                            head_width.max(1.5),
                            0.65,
                        ) {
                            let mut tail = p_tail;
                            if let Some(ctext) = clip_text
                                .as_deref()
                                .or(text.as_deref())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                let dx = p_tip[0] - p_tail[0];
                                let dy = p_tip[1] - p_tail[1];
                                let len = dx.hypot(dy).max(1.0);
                                let ux = dx / len;
                                let eff_ha = clip_ha.unwrap_or_else(|| {
                                    if clip_text.is_none() {
                                        if ux > 0.25 {
                                            TextAlign::Right
                                        } else if ux < -0.25 {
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
                                    p_tail[0],
                                    p_tail[1],
                                    p_tip[0],
                                    p_tip[1],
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
                                    crate::font::active_pdf_text_mode().into(),
                                );
                                let max_move = (base[0] - p_tail[0]).hypot(base[1] - p_tail[1]);
                                if (nx - p_tail[0]).hypot(ny - p_tail[1]) < max_move {
                                    tail = [nx, ny];
                                } else {
                                    tail = base;
                                }
                            }
                            if (base[0] - tail[0]).hypot(base[1] - tail[1]) > 0.25 {
                                stroke_line(
                                    surface,
                                    tail[0],
                                    tail[1],
                                    base[0],
                                    base[1],
                                    *color,
                                    lw,
                                    &[],
                                    LineCap::Butt,
                                );
                            }
                        }
                    } else {
                        draw_arrowhead(
                            surface,
                            p_tail,
                            p_tip,
                            *color,
                            head_length.max(1.5),
                            head_width.max(1.5),
                            f64::INFINITY,
                        );
                    }
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        let dx = p_tip[0] - p_tail[0];
                        let dy = p_tip[1] - p_tail[1];
                        let len = dx.hypot(dy).max(1.0);
                        let ux = dx / len;
                        let uy = dy / len;
                        let align = if ux > 0.25 {
                            TextAlign::Right
                        } else if ux < -0.25 {
                            TextAlign::Left
                        } else {
                            TextAlign::Center
                        };
                        draw_text_anchored(
                            surface,
                            fonts,
                            txt,
                            p_tail[0] - ux * 3.0,
                            p_tail[1] - uy * 3.0,
                            font_size.unwrap_or(theme.font_size),
                            FontWeight::Normal,
                            *color,
                            align,
                            0.0,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WCS Overlays, Beam & Scalebar Rendering
// ---------------------------------------------------------------------------

pub(super) fn render_wcs_overlays(
    surface: &mut Surface<'_>,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    wcs: &WcsSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = mapper.plot_box;
    let has_img = ax.series.iter().any(|s| {
        matches!(
            s,
            SeriesSpec::Image { .. }
                | SeriesSpec::GeoRaster { .. }
                | SeriesSpec::QuadMesh { .. }
                | SeriesSpec::GeoMesh { .. }
        )
    });

    // 1. Primary celestial coordinate grid
    if wcs.show_grid && wcs.grid_alpha > 0.0 {
        let ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
        if ls != LineStyle::None {
            let base_col = wcs
                .grid_color_hex
                .as_deref()
                .and_then(|h| Color::from_hex(h).ok())
                .unwrap_or_else(|| {
                    if has_img {
                        Color::WHITE
                    } else {
                        theme.grid_color
                    }
                });
            let gcol = base_col.with_alpha((base_col.a * wcs.grid_alpha).clamp(0.0, 1.0));
            let glw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
                wcs.grid_linewidth
            } else {
                theme.grid_linewidth.max(0.55)
            };
            let gdash = ls.dash_array(glw);
            let wcs_grid = plotato_geo::compute_wcs_grid(
                wcs,
                ax_layout.x_bounds,
                ax_layout.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            for line in &wcs_grid.grid_polylines {
                let mut pts = Vec::with_capacity(line.len());
                for &(px, py) in line {
                    if let Some(mp) = mapper.map_point(px, py) {
                        pts.push(mp);
                    }
                }
                if pts.len() >= 2 {
                    stroke_polyline(surface, &pts, gcol, glw, &gdash, false);
                }
            }
        }
    }

    // 2. Secondary celestial coordinate frame overlays
    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dotted);
        if ls == LineStyle::None {
            continue;
        }
        let base_col = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img {
                    Color::from_rgba8(0xFF, 0xD1, 0x66, 255)
                } else {
                    Color::from_rgba8(0xC8, 0x5A, 0x32, 255)
                }
            });
        let ocol = base_col.with_alpha((base_col.a * overlay.grid_alpha).clamp(0.0, 1.0));
        let olw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            0.6
        };
        let odash = ls.dash_array(olw);
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs,
            overlay,
            ax_layout.x_bounds,
            ax_layout.y_bounds,
            ax.config.invert_x,
            ax.config.invert_y,
            4,
        );
        for line in &og.grid_polylines {
            let mut pts = Vec::with_capacity(line.len());
            for &(px, py) in line {
                if let Some(mp) = mapper.map_point(px, py) {
                    pts.push(mp);
                }
            }
            if pts.len() >= 2 {
                stroke_polyline(surface, &pts, ocol, olw, &odash, false);
            }
        }
    }

    let cx_px = 0.5 * (ax_layout.x_bounds.0 + ax_layout.x_bounds.1);
    let cy_px = 0.5 * (ax_layout.y_bounds.0 + ax_layout.y_bounds.1);
    let x_span_px = (ax_layout.x_bounds.1 - ax_layout.x_bounds.0)
        .abs()
        .max(1e-12);
    let y_span_px = (ax_layout.y_bounds.1 - ax_layout.y_bounds.0)
        .abs()
        .max(1e-12);
    let pt_per_px_x = pb.width / x_span_px;
    let pt_per_px_y = pb.height / y_span_px;
    let pt_per_px = 0.5 * (pt_per_px_x + pt_per_px_y);

    // 3. Telescope synthesized beam ellipse
    if let Some(ref beam) = wcs.beam
        && beam.major_deg.is_finite()
        && beam.minor_deg.is_finite()
        && beam.major_deg > 0.0
        && beam.minor_deg > 0.0
    {
        let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(cx_px, cy_px);
        let det = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
        let (ex_px, ey_px) = if det < 0.0 {
            (-ny_px, nx_px)
        } else {
            (ny_px, -nx_px)
        };

        let (ncx, ncy) = if let (Some(p0), Some(pn)) = (
            mapper.map_point(cx_px, cy_px),
            mapper.map_point(cx_px + nx_px, cy_px + ny_px),
        ) {
            let dx = pn[0] - p0[0];
            let dy = pn[1] - p0[1];
            let len = dx.hypot(dy).max(1e-12);
            (dx / len, dy / len)
        } else {
            (0.0, -1.0)
        };

        let (ecx, ecy) = if let (Some(p0), Some(pe)) = (
            mapper.map_point(cx_px, cy_px),
            mapper.map_point(cx_px + ex_px, cy_px + ey_px),
        ) {
            let dx = pe[0] - p0[0];
            let dy = pe[1] - p0[1];
            let len = dx.hypot(dy).max(1e-12);
            (dx / len, dy / len)
        } else {
            (-1.0, 0.0)
        };

        let pa = beam.pa_deg.to_radians();
        let (spa, cpa) = pa.sin_cos();
        let ux = cpa * ncx + spa * ecx;
        let uy = cpa * ncy + spa * ecy;
        let ulen = ux.hypot(uy).max(1e-12);
        let u_maj = (ux / ulen, uy / ulen);
        let u_min = (-u_maj.1, u_maj.0);

        let a_pt = (0.5 * (beam.major_deg / deg_per_px) * pt_per_px).max(1.5);
        let b_pt = (0.5 * (beam.minor_deg / deg_per_px) * pt_per_px).max(1.2);
        let half_w = (a_pt * u_maj.0).hypot(b_pt * u_min.0);
        let half_h = (a_pt * u_maj.1).hypot(b_pt * u_min.1);

        let pad_pt = (beam.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height)).max(4.0);
        let box_pad = if beam.frame { 3.5 } else { 0.0 };
        let c_low = beam.corner.to_ascii_lowercase();
        let bcx = if c_low.contains("right") {
            pb.right() - pad_pt - box_pad - half_w
        } else {
            pb.x + pad_pt + box_pad + half_w
        };
        let bcy = if c_low.contains("top") {
            pb.y + pad_pt + box_pad + half_h
        } else {
            pb.bottom() - pad_pt - box_pad - half_h
        };

        if beam.frame {
            let frame_rect = Rect::new(
                bcx - half_w - box_pad,
                bcy - half_h - box_pad,
                2.0 * (half_w + box_pad),
                2.0 * (half_h + box_pad),
            );
            fill_stroke_rect(
                surface,
                frame_rect,
                Some(theme.legend_facecolor.with_alpha(0.85)),
                Some((theme.axes_edgecolor, 0.6)),
            );
        }

        let fc = beam
            .facecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !beam.frame {
                    Color::WHITE.with_alpha(0.82)
                } else {
                    theme.axes_edgecolor.with_alpha(0.38)
                }
            });
        let ec = beam
            .edgecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !beam.frame {
                    Color::WHITE
                } else {
                    theme.axes_edgecolor
                }
            });

        const STEPS: usize = 48;
        let mut pts = Vec::with_capacity(STEPS);
        for k in 0..STEPS {
            let t = (k as f64 / STEPS as f64) * TAU;
            let (st, ct) = t.sin_cos();
            pts.push([
                bcx + a_pt * ct * u_maj.0 + b_pt * st * u_min.0,
                bcy + a_pt * ct * u_maj.1 + b_pt * st * u_min.1,
            ]);
        }
        fill_stroke_polygon(surface, &pts, Some(fc), Some((ec, 0.75)));
    }

    // 4. Angular sky scalebar
    if let Some(ref sb) = wcs.scalebar
        && sb.length_deg.is_finite()
        && sb.length_deg > 0.0
    {
        let (deg_per_px, _) = wcs.local_scale_and_north(cx_px, cy_px);
        let bar_len_pt = ((sb.length_deg / deg_per_px) * pt_per_px_x).clamp(4.0, 0.8 * pb.width);
        let lbl_text = sb
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| plotato_geo::format_angular_length(sb.length_deg));
        let font_sz = theme.tick_label_size;
        let (tw, th) = estimate_text_size(&lbl_text, font_sz, false);
        let lw = if sb.linewidth.is_finite() && sb.linewidth > 0.0 {
            sb.linewidth
        } else {
            1.8
        };
        let fg = sb
            .color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !sb.frame {
                    Color::WHITE
                } else {
                    theme.axes_edgecolor
                }
            });

        let pad_pt = (sb.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height)).max(4.0);
        let box_pad = if sb.frame { 4.0 } else { 0.0 };
        let gap = 2.5;
        let content_w = bar_len_pt.max(tw);
        let content_h = th + gap + lw.max(2.0);
        let box_w = content_w + 2.0 * box_pad;
        let box_h = content_h + 2.0 * box_pad;

        let c_low = sb.corner.to_ascii_lowercase();
        let bx = if c_low.contains("left") {
            pb.x + pad_pt
        } else {
            pb.right() - pad_pt - box_w
        };
        let by = if c_low.contains("top") {
            pb.y + pad_pt
        } else {
            pb.bottom() - pad_pt - box_h
        };

        if sb.frame {
            fill_stroke_rect(
                surface,
                Rect::new(bx, by, box_w, box_h),
                Some(theme.legend_facecolor.with_alpha(0.85)),
                Some((theme.axes_edgecolor, 0.6)),
            );
        }

        let mid_x = bx + 0.5 * box_w;
        draw_text_anchored(
            surface,
            fonts,
            &lbl_text,
            mid_x,
            by + box_pad + 0.5 * th,
            font_sz,
            FontWeight::Normal,
            fg,
            TextAlign::Center,
            0.0,
        );
        let bar_y = by + box_pad + th + gap + 0.5 * lw;
        stroke_line(
            surface,
            mid_x - 0.5 * bar_len_pt,
            bar_y,
            mid_x + 0.5 * bar_len_pt,
            bar_y,
            fg,
            lw,
            &[],
            LineCap::Butt,
        );
    }
}
