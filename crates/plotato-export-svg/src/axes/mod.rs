//! Axes dispatch, nested panels and shared spine and tick drawing.

mod cartesian;
mod overlays;
mod patches;
mod taylor;

use crate::SvgError;
use crate::geo::{GeoRenderOptions, render_axes_geo, render_axes_globe_3d};
use crate::hatch::HatchRegistry;
use crate::polar::render_axes_polar;
use crate::scene3d::render_axes_3d;
use crate::util::{
    AdaptiveChromeGuard, ChromeKind, adaptive_chrome_ctx, emit_chrome, push_opacity_attr,
    push_positioned_text, push_positioned_text_halo,
};
use cartesian::render_axes_2d;
use overlays::render_annotations;
pub(crate) use overlays::render_single_annotation;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, TextAlign, Theme, TickDirection};
use std::fmt::Write as _;
use taylor::render_axes_taylor;
pub use taylor::{taylor_diagram_geometry, taylor_diagram_rect};

pub fn render_axes(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let clip_id = format!("clip-ax-{}", al.axes_id);
    render_axes_with_clip(out, spec, ax, al, theme, &clip_id, false, hatches)
}

#[allow(clippy::too_many_arguments)]
pub fn render_axes_with_clip(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    is_inset: bool,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    // Inset axes sit on top of their host's plot area: their chrome is inner content,
    // so suspend adaptive chrome tagging (no-op unless an adaptive embed render is active).
    let _inset_chrome_guard =
        (is_inset && crate::util::adaptive_chrome_active()).then(|| AdaptiveChromeGuard::set(None));
    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            render_axes_2d(
                out,
                spec,
                ax,
                al,
                theme,
                clip_id,
                is_inset,
                &series_order,
                hatches,
            )?;
        }
        AxesProjection::ThreeD(cam) => {
            render_axes_3d(out, spec, ax, al, cam, theme, clip_id)?;
        }
        AxesProjection::Polar => {
            render_axes_polar(out, spec, ax, al, theme, clip_id, &series_order, hatches)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            show_borders,
            show_rivers,
            ocean_color,
            land_color,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
        } => {
            let geo_opts = GeoRenderOptions {
                projection: *projection,
                show_coastlines: *show_coastlines,
                show_graticules: *show_graticules,
                show_borders: *show_borders,
                show_rivers: *show_rivers,
                ocean_color: *ocean_color,
                land_color: *land_color,
                center_lon: *center_lon,
                lonlim: *lonlim,
                latlim: *latlim,
                boundinglat: *boundinglat,
                lon_step: *lon_step,
                lat_step: *lat_step,
                show_labels: *show_labels,
                show_lon_labels: *show_lon_labels,
                show_lat_labels: *show_lat_labels,
                dms: *dms,
                show_lakes: *show_lakes,
                round_boundary: *round_boundary,
                show_minor_graticules: *show_minor_graticules,
                coast_color: *coast_color,
                border_color: *border_color,
                river_color: *river_color,
                lake_color: *lake_color,
                show_innerborders: *show_innerborders,
                innerborders_color: *innerborders_color,
            };
            render_axes_geo(out, spec, ax, al, &geo_opts, theme, clip_id, &series_order)?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            show_borders,
            show_rivers,
            ocean_color,
            land_color,
        } => {
            render_axes_globe_3d(
                out,
                spec,
                ax,
                al,
                camera,
                *show_coastlines,
                *show_graticules,
                *show_borders,
                *show_rivers,
                *ocean_color,
                *land_color,
                theme,
                clip_id,
                &series_order,
            )?;
        }
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            render_axes_taylor(
                out,
                spec,
                ax,
                al,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
                theme,
                clip_id,
                &series_order,
                hatches,
            )?;
        }
    }

    // Annotations
    render_annotations(out, ax, al, theme, clip_id);

    // Positioned text elements from LayoutResult (outer labels first, inner titles/abc last on top)
    let pb = al.plot_box;
    let is_inside_plot = |t: &plotato_layout::PositionedText| -> bool {
        t.x >= pb.x && t.x <= pb.right() && t.y >= pb.y && t.y <= pb.bottom()
    };
    let push_styled_text = |out: &mut String,
                            t: &plotato_layout::PositionedText,
                            border: bool,
                            bbox: bool| {
        if t.text.is_empty() {
            return;
        }
        if bbox {
            let font_stack = theme.font_family_stack();
            let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
                &t.text,
                t.font_size,
                t.weight == FontWeight::Bold,
                false,
                plotato_style::DEFAULT_LINESPACING,
                font_stack.as_ref(),
                crate::util::active_svg_text_mode().into(),
            );
            let pad_x = 3.0;
            let pad_y = 1.8;
            let bx = match t.align {
                TextAlign::Left => t.x - pad_x,
                TextAlign::Center => t.x - 0.5 * tw - pad_x,
                TextAlign::Right => t.x - tw - pad_x,
            };
            let by = t.y - 0.5 * th - pad_y;
            let bg = ax
                .config
                .facecolor
                .filter(|c| c.a > 0.0)
                .unwrap_or(theme.axes_facecolor);
            let _ = writeln!(
                out,
                "<rect x=\"{bx:.2}\" y=\"{by:.2}\" width=\"{:.2}\" height=\"{:.2}\" rx=\"1.5\" fill=\"{}\" fill-opacity=\"0.92\" stroke=\"{}\" stroke-width=\"0.5\"/>",
                tw + 2.0 * pad_x,
                th + 2.0 * pad_y,
                bg.to_svg_rgb(),
                theme.axes_edgecolor.to_svg_rgb(),
            );
        }
        if border {
            let bg = ax
                .config
                .facecolor
                .filter(|c| c.a > 0.0)
                .unwrap_or(theme.axes_facecolor);
            push_positioned_text_halo(out, t, bg, 2.5);
        } else {
            push_positioned_text(out, t);
        }
    };
    // Adaptive embed chrome: outer axis labels / titles / abc in default ink only.
    let chrome = adaptive_chrome_ctx()
        .map(|ctx| crate::chrome::cartesian_chrome_flags(&ctx, theme, ax, al, false))
        .unwrap_or_default();
    if let Some(xlabel) = &al.xlabel {
        emit_chrome(out, ChromeKind::Text, chrome.xlabel, |out| {
            push_positioned_text(out, xlabel);
        });
    }
    if let Some(ylabel) = &al.ylabel {
        emit_chrome(out, ChromeKind::Text, chrome.ylabel, |out| {
            push_positioned_text(out, ylabel);
        });
    }
    // Outer titles and outer abc first (bordered / boxed titles keep fixed ink: their halo
    // or box is painted in the axes face color)
    let title_ok = chrome.title && !al.title_border && !al.title_bbox;
    if let Some(title) = &al.title
        && !is_inside_plot(title)
    {
        emit_chrome(out, ChromeKind::Text, title_ok, |out| {
            push_styled_text(out, title, al.title_border, al.title_bbox);
        });
    }
    for t in &al.extra_titles {
        if !is_inside_plot(t) {
            emit_chrome(out, ChromeKind::Text, title_ok, |out| {
                push_styled_text(out, t, al.title_border, al.title_bbox);
            });
        }
    }
    if let Some(abc) = &al.abc_label
        && !is_inside_plot(abc)
    {
        let abc_ok = chrome.abc && !al.abc_border && !al.abc_bbox;
        emit_chrome(out, ChromeKind::Text, abc_ok, |out| {
            push_styled_text(out, abc, al.abc_border, al.abc_bbox);
        });
    }
    // Inner titles and inner abc drawn LAST so they sit cleanly above all series & annotations
    if let Some(title) = &al.title
        && is_inside_plot(title)
    {
        push_styled_text(out, title, al.title_border || !al.title_bbox, al.title_bbox);
    }
    for t in &al.extra_titles {
        if is_inside_plot(t) {
            push_styled_text(out, t, al.title_border || !al.title_bbox, al.title_bbox);
        }
    }
    if let Some(abc) = &al.abc_label
        && is_inside_plot(abc)
    {
        push_styled_text(out, abc, true, al.abc_bbox);
    }

    // Attached panels rendered recursively alongside their host axes
    for (p_idx, (panel_spec, panel_layout)) in ax.panels.iter().zip(al.panels.iter()).enumerate() {
        let panel_clip = format!("{clip_id}-p{p_idx}");
        render_axes_with_clip(
            out,
            spec,
            &panel_spec.axes,
            &panel_layout.axes,
            theme,
            &panel_clip,
            false,
            hatches,
        )?;
    }

    // Non-figure inset zoom indicators, connectors, and recursive inset axes.
    // `bounds_in_figure` insets are deferred to `render_figure_insets` after all grid hosts.
    for (i_idx, (inset_spec, inset_layout)) in ax.insets.iter().zip(al.insets.iter()).enumerate() {
        if inset_spec.bounds_in_figure {
            continue;
        }
        render_single_inset_svg(
            out,
            spec,
            inset_spec,
            inset_layout,
            theme,
            &format!("{clip_id}-i{i_idx}"),
            hatches,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_single_inset_svg(
    out: &mut String,
    spec: &FigureSpec,
    inset_spec: &plotato_core::InsetSpec,
    inset_layout: &plotato_layout::InsetLayout,
    theme: &Theme,
    inset_clip: &str,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let ind_col = inset_spec.indicator_color;
    let ind_lw = inset_spec
        .indicator_linewidth
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.9);
    let ind_fc = inset_spec.indicator_facecolor.filter(|fc| fc.a > 0.0);
    if let Some(ind) = inset_layout.indicator_rect {
        if ind_fc.is_some() || ind_col.a > 0.0 {
            let _ = write!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                ind.x, ind.y, ind.width, ind.height
            );
            if let Some(fc) = ind_fc {
                let _ = write!(out, " fill=\"{}\"", fc.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fc.a);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if ind_col.a > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{ind_lw:.2}\"",
                    ind_col.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", ind_col.a);
            } else {
                out.push_str(" stroke=\"none\"");
            }
            out.push_str("/>\n");
        }
    }
    if ind_col.a > 0.0 {
        for &(p0, p1) in &inset_layout.connectors {
            let _ = write!(
                out,
                "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{ind_lw:.2}\"",
                p0[0],
                p0[1],
                p1[0],
                p1[1],
                ind_col.to_svg_rgb()
            );
            if inset_spec.indicator_dashed {
                out.push_str(" stroke-dasharray=\"2.50,2.00\"");
            }
            push_opacity_attr(out, "stroke-opacity", ind_col.a);
            out.push_str("/>\n");
        }
    }
    render_axes_with_clip(
        out,
        spec,
        &inset_spec.axes,
        &inset_layout.axes,
        theme,
        inset_clip,
        true,
        hatches,
    )
}

pub(crate) fn render_all_figure_insets(
    out: &mut String,
    spec: &FigureSpec,
    layout: &plotato_layout::LayoutResult,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    fn collect<'a>(
        ax: &'a AxesSpec,
        al: &'a AxesLayout,
        clip_id: &str,
        out_list: &mut Vec<(
            usize,
            &'a plotato_core::InsetSpec,
            &'a plotato_layout::InsetLayout,
            String,
        )>,
    ) {
        for (p_idx, (panel_spec, panel_layout)) in
            ax.panels.iter().zip(al.panels.iter()).enumerate()
        {
            let panel_clip = format!("{clip_id}-p{p_idx}");
            collect(&panel_spec.axes, &panel_layout.axes, &panel_clip, out_list);
        }
        for (i_idx, (inset_spec, inset_layout)) in
            ax.insets.iter().zip(al.insets.iter()).enumerate()
        {
            let inset_clip = format!("{clip_id}-i{i_idx}");
            if inset_spec.bounds_in_figure {
                out_list.push((
                    inset_spec.axes.id,
                    inset_spec,
                    inset_layout,
                    inset_clip.clone(),
                ));
            }
            collect(&inset_spec.axes, &inset_layout.axes, &inset_clip, out_list);
        }
    }

    let mut fig_insets = Vec::new();
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            let clip_id = format!("ax-{}", al.axes_id);
            collect(ax, al, &clip_id, &mut fig_insets);
        }
    }
    fig_insets.sort_by_key(|(id, _, _, _)| *id);
    for (_, inset_spec, inset_layout, inset_clip) in fig_insets {
        render_single_inset_svg(
            out,
            spec,
            inset_spec,
            inset_layout,
            theme,
            &inset_clip,
            hatches,
        )?;
    }
    Ok(())
}

fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

fn tick_endpoints(pos: f64, size: f64, dir: TickDirection, positive_outward: bool) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

fn push_spine_line(out: &mut String, x1: f64, y1: f64, x2: f64, y2: f64, color: Color, width: f64) {
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"square\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", color.a);
    out.push_str("/>\n");
}

fn push_tick_line(out: &mut String, x1: f64, y1: f64, x2: f64, y2: f64, color: Color, width: f64) {
    if width <= 0.0 || color.a <= 0.0 {
        return;
    }
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", color.a);
    out.push_str("/>\n");
}

fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}
