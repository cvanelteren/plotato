use super::series_zorder;
use crate::SvgError;
use crate::hatch::HatchRegistry;
use crate::series2d::{SvgSink, render_series_2d};
use crate::util::{DataMapper2D, push_opacity_attr, push_text};
use plotato_core::marks::lower_patch;
use plotato_core::{AxesSpec, FigureSpec, PatchSpec, SeriesSpec};
use plotato_style::{
    FontWeight, HatchPattern, TextAlign, TextVAlign, Theme,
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
    let mut sink = SvgSink {
        out,
        mapper,
        theme,
        hatches,
        hatch_id: None,
    };
    lower_patch(patch, ax_hatch, theme, &mut sink);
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
    {
        let mut sink = SvgSink {
            out,
            mapper,
            theme,
            hatches,
            hatch_id: None,
        };
        if lower_patch(patch, ax_hatch, theme, &mut sink) {
            return;
        }
    }
    if let PatchSpec::Arrow {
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
    } = patch
        && let (Some((tx, ty)), Some((sx, sy))) = (
            mapper.map_point(*x, *y),
            mapper.map_point(xytext[0], xytext[1]),
        )
    {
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
