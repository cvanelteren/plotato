use super::series_zorder;
use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch, resolve_hatch_color};
use crate::series2d::render_series_2d;
use crate::util::{DataMapper2D, push_dash_attr, push_opacity_attr, push_text};
use plotato_core::{AxesSpec, FigureSpec, PatchSpec, SeriesSpec};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign, Theme,
    clip_arrow_tail_to_text_bbox_styled_for_mode,
};
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_interleaved_series_and_patches_with_grid<F>(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    series_order: &[usize],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
    mut mid_grid: Option<F>,
) -> Result<(), SvgError>
where
    F: FnMut(&mut String),
{
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();
    if max_bg_raster_z.is_some() {
        render_span_reference_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    } else {
        render_reference_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    }

    let has_explicit_z_patch = ax.patches.iter().any(|p| p.zorder().is_some());
    let has_mid_grid = mid_grid.is_some();
    if max_bg_raster_z.is_some() || has_explicit_z_patch || has_mid_grid {
        let mut items: Vec<(i32, u8, usize)> =
            Vec::with_capacity(series_order.len() + ax.patches.len() + 1);
        for &idx in series_order {
            items.push((series_zorder(&ax.series[idx]), 1, idx));
        }
        for (pidx, patch) in ax.patches.iter().enumerate() {
            if let Some(z) = patch.zorder() {
                let kind = if patch.is_reference() { 0 } else { 3 };
                items.push((z, kind, pidx));
            } else if let Some(bg_z) = max_bg_raster_z
                && matches!(patch, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
            {
                items.push((bg_z, 2, pidx));
            }
        }
        if has_mid_grid {
            // `axisbelow == "line"` inserts gridlines after zorder <= 1 (patches) and before
            // zorder >= 2 (lines) without altering the relative draw order of any artists.
            items.push((1, 4, 0));
        }
        items.sort_by_key(|&(z, kind, _)| (z, kind));
        for (_, kind, idx) in items {
            match kind {
                1 => {
                    render_series_2d(
                        out,
                        spec,
                        &ax.series[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    )?;
                }
                4 => {
                    if let Some(ref mut f) = mid_grid {
                        f(out);
                    }
                }
                0 | 2 => {
                    render_single_ref_patch(
                        out,
                        &ax.patches[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    );
                }
                _ => {
                    render_single_shape_patch(
                        out,
                        &ax.patches[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    );
                }
            }
        }
    } else {
        for &idx in series_order {
            render_series_2d(
                out,
                spec,
                &ax.series[idx],
                mapper,
                theme,
                ax.config.hatch,
                hatches,
            )?;
        }
    }

    render_shape_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    Ok(())
}

pub(super) fn render_interleaved_series_and_patches(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    series_order: &[usize],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    render_interleaved_series_and_patches_with_grid(
        out,
        spec,
        ax,
        series_order,
        mapper,
        theme,
        hatches,
        None::<fn(&mut String)>,
    )
}

pub(super) fn render_axes_series_and_patches(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    render_interleaved_series_and_patches(out, spec, ax, &order, mapper, theme, hatches)
}

#[inline]
fn is_bg_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoMesh { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

fn render_span_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if matches!(
            patch,
            PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
        ) {
            render_single_ref_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        match patch {
            PatchSpec::HSpan { zorder: None, .. }
            | PatchSpec::VSpan { zorder: None, .. }
            | PatchSpec::HLine { zorder: None, .. }
            | PatchSpec::VLine { zorder: None, .. } => {
                render_single_ref_patch(out, patch, mapper, theme, ax_hatch, hatches);
            }
            _ => {}
        }
    }
}

fn render_single_ref_patch(
    out: &mut String,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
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
            let y0 = mapper.map_y(*ymin);
            let y1 = mapper.map_y(*ymax);
            let x0 = pb.x + xmin_frac * pb.width;
            let x1 = pb.x + xmax_frac * pb.width;
            if y0.is_finite() && y1.is_finite() && x0.is_finite() && x1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                emit_patch_rect(
                    out,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *color,
                    eff_ec,
                    lw,
                    *alpha,
                    resolve_hatch(*hatch, ax_hatch),
                    theme,
                    hatches,
                );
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
            let x0 = mapper.map_x(*xmin);
            let x1 = mapper.map_x(*xmax);
            let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
            let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
            if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                emit_patch_rect(
                    out,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *color,
                    eff_ec,
                    lw,
                    *alpha,
                    resolve_hatch(*hatch, ax_hatch),
                    theme,
                    hatches,
                );
            }
        }
        PatchSpec::HLine { .. } | PatchSpec::VLine { .. } => {
            render_single_ref_line(out, patch, mapper);
        }
        _ => {}
    }
}

fn render_single_ref_line(out: &mut String, patch: &PatchSpec, mapper: &DataMapper2D<'_>) {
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
            let py = mapper.map_y(*y);
            let x0 = pb.x + xmin_frac * pb.width;
            let x1 = pb.x + xmax_frac * pb.width;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if py.is_finite()
                && x0.is_finite()
                && x1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let _ = write!(
                    out,
                    "<line x1=\"{x0:.2}\" y1=\"{py:.2}\" x2=\"{x1:.2}\" y2=\"{py:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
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
            let px = mapper.map_x(*x);
            let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
            let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if px.is_finite()
                && y0.is_finite()
                && y1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let _ = write!(
                    out,
                    "<line x1=\"{px:.2}\" y1=\"{y0:.2}\" x2=\"{px:.2}\" y2=\"{y1:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
        }
        _ => {}
    }
}

fn render_shape_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if patch.zorder().is_none() && !patch.is_reference() {
            render_single_shape_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_single_shape_patch(
    out: &mut String,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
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
                mapper.map_point(*x, *y),
                mapper.map_point(*x + *width, *y + *height),
            ) {
                emit_patch_rect(
                    out,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *facecolor,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    resolve_hatch(*hatch, ax_hatch),
                    theme,
                    hatches,
                );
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
            if let (Some((px, py)), Some((rx_pt, _)), Some((_, ry_pt))) = (
                mapper.map_point(*cx, *cy),
                mapper.map_point(*cx + *radius, *cy),
                mapper.map_point(*cx, *cy + *radius),
            ) {
                let rx = (rx_pt - px).abs();
                let ry = (ry_pt - py).abs();
                if rx > 0.0 && ry > 0.0 {
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                    let eff_hatch = resolve_hatch(*hatch, ax_hatch);
                    let hatch_col = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                    let hatch_id = hatches.register(eff_hatch, hatch_col, *alpha);
                    let is_circle = (rx - ry).abs() < 0.05;

                    let write_shape_tag = |buf: &mut String| {
                        if is_circle {
                            let _ =
                                write!(buf, "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{rx:.2}\"");
                        } else {
                            let _ = write!(
                                buf,
                                "<ellipse cx=\"{px:.2}\" cy=\"{py:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\""
                            );
                        }
                    };

                    if let Some(pat_id) = hatch_id.as_deref() {
                        if fill_alpha > 0.0 {
                            write_shape_tag(out);
                            let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                            push_opacity_attr(out, "fill-opacity", fill_alpha);
                            out.push_str(" stroke=\"none\"/>\n");
                        }
                        write_shape_tag(out);
                        let _ = write!(out, " fill=\"url(#{pat_id})\"");
                        if let Some(ec) = edgecolor
                            && *edgewidth > 0.0
                        {
                            let sa = (ec.a * alpha).clamp(0.0, 1.0);
                            if sa > 0.0 {
                                let _ = write!(
                                    out,
                                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                                    ec.to_svg_rgb()
                                );
                                push_opacity_attr(out, "stroke-opacity", sa);
                            }
                        }
                        out.push_str("/>\n");
                    } else {
                        write_shape_tag(out);
                        if fill_alpha > 0.0 {
                            let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                            push_opacity_attr(out, "fill-opacity", fill_alpha);
                        } else {
                            out.push_str(" fill=\"none\"");
                        }
                        if let Some(ec) = edgecolor
                            && *edgewidth > 0.0
                        {
                            let sa = (ec.a * alpha).clamp(0.0, 1.0);
                            if sa > 0.0 {
                                let _ = write!(
                                    out,
                                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                                    ec.to_svg_rgb()
                                );
                                push_opacity_attr(out, "stroke-opacity", sa);
                            }
                        }
                        out.push_str("/>\n");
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
            let mapped: Vec<(f64, f64)> = points
                .iter()
                .filter_map(|&[px, py]| mapper.map_point(px, py))
                .collect();
            if mapped.len() >= 3 {
                let mut pts_attr = String::new();
                for (idx, &(mx, my)) in mapped.iter().enumerate() {
                    if idx > 0 {
                        pts_attr.push(' ');
                    }
                    let _ = write!(pts_attr, "{mx:.2},{my:.2}");
                }
                let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                let eff_hatch = resolve_hatch(*hatch, ax_hatch);
                let hatch_col = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                let hatch_id = hatches.register(eff_hatch, hatch_col, *alpha);

                if let Some(pat_id) = hatch_id.as_deref() {
                    if fill_alpha > 0.0 {
                        let _ = write!(
                            out,
                            "<polygon points=\"{pts_attr}\" fill=\"{}\"",
                            facecolor.to_svg_rgb()
                        );
                        push_opacity_attr(out, "fill-opacity", fill_alpha);
                        out.push_str(" stroke=\"none\"/>\n");
                    }
                    let _ = write!(
                        out,
                        "<polygon points=\"{pts_attr}\" fill=\"url(#{pat_id})\""
                    );
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let _ = write!(
                                out,
                                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                                ec.to_svg_rgb()
                            );
                            push_opacity_attr(out, "stroke-opacity", sa);
                        }
                    }
                    out.push_str("/>\n");
                } else {
                    let _ = write!(out, "<polygon points=\"{pts_attr}\"");
                    if fill_alpha > 0.0 {
                        let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                        push_opacity_attr(out, "fill-opacity", fill_alpha);
                    } else {
                        out.push_str(" fill=\"none\"");
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let _ = write!(
                                out,
                                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                                ec.to_svg_rgb()
                            );
                            push_opacity_attr(out, "stroke-opacity", sa);
                        }
                    }
                    out.push_str("/>\n");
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
            if let (Some((tx, ty)), Some((sx, sy))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(xytext[0], xytext[1]),
            ) {
                let dx = tx - sx;
                let dy = ty - sy;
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

                    let (mut csx, mut csy) = (sx, sy);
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
                            sx,
                            sy,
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
                            crate::util::active_svg_text_mode().into(),
                        );
                        let max_move = (len - hl).max(0.0);
                        if (nx - sx).hypot(ny - sy) < max_move {
                            csx = nx;
                            csy = ny;
                        } else {
                            csx = shaft_x;
                            csy = shaft_y;
                        }
                    }

                    if has_shaft && (shaft_x - csx).hypot(shaft_y - csy) > 0.25 {
                        let _ = write!(
                            out,
                            "<line x1=\"{csx:.2}\" y1=\"{csy:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
                            color.to_svg_rgb()
                        );
                        push_opacity_attr(out, "stroke-opacity", color.a);
                        out.push_str("/>\n");
                    }

                    let bx1 = shaft_x + perp_x * hw;
                    let by1 = shaft_y + perp_y * hw;
                    let bx2 = shaft_x - perp_x * hw;
                    let by2 = shaft_y - perp_y * hw;
                    let _ = write!(
                        out,
                        "<polygon points=\"{tx:.2},{ty:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "fill-opacity", color.a);
                    out.push_str("/>\n");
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
                    push_text(
                        out,
                        lbl,
                        sx + ox,
                        sy + oy,
                        font_size.unwrap_or(theme.font_size),
                        FontWeight::Normal,
                        *color,
                        align,
                        0.0,
                    );
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_patch_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(facecolor, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    if let Some(pat_id) = hatch_id.as_deref() {
        if fill_alpha > 0.0 {
            let _ = write!(
                out,
                "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{}\"",
                facecolor.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(
            out,
            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"url(#{pat_id})\""
        );
        if let Some(ec) = edgecolor
            && edgewidth > 0.0
        {
            let sa = (ec.a * alpha).clamp(0.0, 1.0);
            if sa > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                    ec.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
            }
        }
        out.push_str("/>\n");
        return;
    }

    let _ = write!(
        out,
        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\""
    );
    if fill_alpha > 0.0 {
        let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", fill_alpha);
    } else {
        out.push_str(" fill=\"none\"");
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let sa = (ec.a * alpha).clamp(0.0, 1.0);
        if sa > 0.0 {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", sa);
        }
    }
    out.push_str("/>\n");
}
