//! 2D Cartesian axes SVG renderer orchestrating grid, clipped series, spines, ticks, twins, and secondary axes.

mod grid;
mod secondary;
mod spines;
mod ticks;
mod twins;

use super::overlays::render_wcs_overlays;
use super::patches::{
    render_axes_series_and_patches, render_interleaved_series_and_patches_with_grid,
};
use crate::SvgError;
use crate::hatch::HatchRegistry;
use crate::series2d::render_series_2d;
use crate::util::{DataMapper2D, adaptive_chrome_ctx, push_opacity_attr};
use plotato_core::{AxesProjection, AxesSpec, AxisBelow, FigureSpec, SeriesSpec, TwinKind};
use plotato_layout::AxesLayout;
use plotato_style::Theme;
use std::fmt::Write as _;

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_2d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    is_inset: bool,
    series_order: &[usize],
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    let pie_only = is_pie_only(ax);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };

    // 1. Axes background rect
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if ax.config.axis_on && ax.config.frame_on && bg.a > 0.0 {
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
            pb.x,
            pb.y,
            pb.width,
            pb.height,
            bg.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", bg.a);
        out.push_str("/>\n");
    }

    if pie_only {
        for &idx in series_order {
            render_series_2d(
                out,
                spec,
                &ax.series[idx],
                &mapper,
                theme,
                ax.config.hatch,
                hatches,
            )?;
        }
        return Ok(());
    }

    // 2. Subtle major & minor grid lines (ordered by `axisbelow`, skipped when `!axis_on` or WCS)
    let grid = grid::CartesianGrid::new(ax, al, theme);
    if ax.config.axisbelow == AxisBelow::Below {
        grid.emit(out, al, &mapper, clip_id, true);
    }

    // 3. Host series + patches + twin_x/twin_y/extra_twins series inside host plot_box clipPath
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
    let has_extra_twins = !ax.extra_twins.is_empty() && !al.extra_twins.is_empty();
    let need_mid_grid = ax.config.axisbelow == AxisBelow::Line && grid.has_any();
    if !ax.series.is_empty()
        || !ax.patches.is_empty()
        || has_twin_x
        || has_twin_y
        || has_extra_twins
        || need_mid_grid
    {
        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        if need_mid_grid {
            render_interleaved_series_and_patches_with_grid(
                out,
                spec,
                ax,
                series_order,
                &mapper,
                theme,
                hatches,
                Some(|o: &mut String| grid.emit(o, al, &mapper, clip_id, false)),
            )?;
        } else {
            render_interleaved_series_and_patches_with_grid(
                out,
                spec,
                ax,
                series_order,
                &mapper,
                theme,
                hatches,
                None::<fn(&mut String)>,
            )?;
        }

        if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: al.x_bounds,
                y_bounds: tx_layout.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
                color_norm: &tx.config.color_norm,
            };
            render_axes_series_and_patches(out, spec, tx, &twin_mapper, theme, hatches)?;
        }
        if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ty_layout.bounds,
                y_bounds: al.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
                color_norm: &ty.config.color_norm,
            };
            render_axes_series_and_patches(out, spec, ty, &twin_mapper, theme, hatches)?;
        }
        for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
            let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
            let twin_mapper = match kind {
                TwinKind::TwinX => DataMapper2D {
                    plot_box: pb,
                    x_bounds: al.x_bounds,
                    y_bounds: tl.bounds,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                    color_norm: &twin.config.color_norm,
                },
                TwinKind::TwinY => DataMapper2D {
                    plot_box: pb,
                    x_bounds: tl.bounds,
                    y_bounds: al.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                    color_norm: &twin.config.color_norm,
                },
            };
            render_axes_series_and_patches(out, spec, twin, &twin_mapper, theme, hatches)?;
        }
        out.push_str("</g>\n");
    }

    // 3b. Curved vector celestial graticule, frame overlays, beam, and scalebar for native FITS WCS axes
    if let AxesProjection::Wcs(wcs) = &ax.projection {
        render_wcs_overlays(out, ax, al, wcs, &mapper, theme, clip_id);
    }

    if ax.config.axisbelow == AxisBelow::Above {
        grid.emit(out, al, &mapper, clip_id, true);
    }

    // 4. Adaptive embed chrome decisions + Clean UltraPlot spines
    let chrome = adaptive_chrome_ctx()
        .map(|ctx| crate::chrome::cartesian_chrome_flags(&ctx, theme, ax, al, is_inset))
        .unwrap_or_default();
    let spine_geom = spines::render_spines(
        out, ax, al, &mapper, theme, is_inset, has_twin_x, has_twin_y, &chrome,
    );

    // 5. Major & minor ticks + tick labels
    ticks::render_ticks(out, ax, al, &mapper, theme, &chrome, &spine_geom);

    // 6. Twin-X, Twin-Y, and extra_twins spines, ticks, tick labels & axis labels
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        twins::render_twin_chrome(
            out,
            ax,
            al,
            tx,
            tx_layout,
            TwinKind::TwinX,
            theme,
            spine_geom.spines.left,
            spine_geom.draw_right,
            spine_geom.draw_top,
            spine_geom.spines.bottom,
        );
    }

    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        twins::render_twin_chrome(
            out,
            ax,
            al,
            ty,
            ty_layout,
            TwinKind::TwinY,
            theme,
            spine_geom.spines.left,
            spine_geom.draw_right,
            spine_geom.draw_top,
            spine_geom.spines.bottom,
        );
    }

    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        twins::render_twin_chrome(
            out,
            ax,
            al,
            twin,
            tl,
            kind,
            theme,
            spine_geom.spines.left,
            spine_geom.draw_right,
            spine_geom.draw_top,
            spine_geom.spines.bottom,
        );
    }

    // 8. Secondary axes (spines if hidden, outward ticks, tick labels, and positioned label)
    if !al.secondary_axes.is_empty() {
        secondary::render_secondary_axes(
            out,
            ax,
            al,
            &mapper,
            theme,
            spine_geom.spines.left,
            spine_geom.spines.bottom,
            spine_geom.draw_top,
            spine_geom.draw_right,
        );
    }

    Ok(())
}
