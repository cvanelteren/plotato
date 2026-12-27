//! Cartesian series dispatch and shared line drawing.

mod distributions;
mod fields;
mod lines;
mod points_and_vectors;

use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch};
use crate::util::{DataMapper2D, push_opacity_attr};
use distributions::{render_bar, render_boxplot, render_histogram, render_pie, render_violinplot};
pub(crate) use fields::{clip_tri_to_band, render_geo_raster};
use fields::{
    render_contour, render_geo_mesh_cartesian, render_image, render_quadmesh, render_tricolor,
    render_tricontour,
};
use lines::{render_errorbar, render_fill_between, render_line, render_stem};
use plotato_core::{FigureSpec, SeriesSpec};
use plotato_style::{Color, HatchPattern, Theme};
use points_and_vectors::{
    render_barbs, render_hexbin, render_quiver, render_scatter, render_streamplot,
};
use std::fmt::Write as _;

pub fn render_series_2d(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            ..
        } => {
            render_line(
                out,
                x,
                y,
                *color,
                *linewidth,
                *linestyle,
                dash_pattern.as_deref(),
                *dash_offset,
                *capstyle,
                *marker,
                *markersize,
                *markerfacecolor,
                *markeredgecolor,
                *markeredgewidth,
                *alpha,
                *step,
                mapper,
            );
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            render_scatter(
                out,
                spec,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
                theme,
            )?;
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            render_bar(
                out,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *horizontal,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
            );
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            render_histogram(
                out,
                values,
                *bins,
                *range,
                *density,
                *cumulative,
                *horizontal,
                *color,
                *edgecolor,
                *alpha,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
            );
        }
        SeriesSpec::BoxPlot {
            groups,
            positions,
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            render_boxplot(
                out,
                groups,
                positions,
                *width,
                *horizontal,
                *show_fliers,
                *show_means,
                *color,
                *edgecolor,
                *alpha,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
            );
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            width,
            horizontal,
            side,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            render_violinplot(
                out,
                groups,
                positions,
                *width,
                *horizontal,
                *side,
                *show_box,
                *show_median,
                *color,
                *edgecolor,
                *alpha,
                mapper,
                theme,
            );
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            render_fill_between(
                out,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
            );
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
            marker,
            markersize,
            alpha,
            ..
        } => {
            render_errorbar(
                out,
                x,
                y,
                xerr.as_deref(),
                yerr.as_deref(),
                xerr_low.as_deref(),
                yerr_low.as_deref(),
                *color,
                *ecolor,
                *linewidth,
                *elinewidth,
                *capsize,
                *capthick,
                *marker,
                *markersize,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            ..
        } => {
            render_image(
                out,
                spec,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                *origin_lower,
                *interpolation,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            ..
        } => {
            render_geo_raster(
                out,
                spec,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                *interpolation,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            render_quadmesh(
                out, spec, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, *alpha,
                *edgecolor, *linewidth, mapper,
            )?;
        }
        SeriesSpec::GeoMesh {
            lons,
            lats,
            cell_offsets,
            values,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            render_geo_mesh_cartesian(
                out,
                spec,
                lons,
                lats,
                cell_offsets,
                values,
                colormap,
                *vmin,
                *vmax,
                *alpha,
                *edgecolor,
                *linewidth,
                mapper,
            )?;
        }
        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            ..
        } => {
            render_contour(
                out,
                spec,
                x,
                y,
                z,
                *nrows,
                *ncols,
                levels,
                *filled,
                *extend,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                linestyles.as_deref(),
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            render_quiver(
                out,
                x,
                y,
                u,
                v,
                *color,
                *scale,
                *linewidth,
                *head_length,
                *head_width,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            render_hexbin(
                out, spec, x, y, *gridsize, colormap, *vmin, *vmax, norm, *alpha, mapper,
            )?;
        }
        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            render_stem(
                out,
                x,
                y,
                *baseline,
                *line_color,
                *marker_color,
                *linewidth,
                *markersize,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            alpha,
            ..
        } => {
            render_pie(
                out,
                values,
                labels,
                colors,
                explode,
                *start_angle_deg,
                *show_pct,
                *alpha,
                mapper,
                theme,
            );
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            vmin,
            vmax,
            linewidth_range,
            linewidth_field,
            ..
        } => {
            render_streamplot(
                out,
                spec,
                x,
                y,
                u,
                v,
                *nrows,
                *ncols,
                *density,
                *color,
                colormap.as_deref(),
                *linewidth,
                *arrow_size,
                *alpha,
                *vmin,
                *vmax,
                *linewidth_range,
                linewidth_field.as_deref(),
                mapper,
                theme,
            )?;
        }
        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            increments,
            flip_barb,
            c_values,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            render_barbs(
                out,
                spec,
                x,
                y,
                u,
                v,
                *color,
                *length_pt,
                *linewidth,
                *alpha,
                *increments,
                flip_barb.as_ref(),
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                mapper,
            )?;
        }
        SeriesSpec::TriColor {
            x,
            y,
            z,
            triangles,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            render_tricolor(
                out,
                spec,
                x,
                y,
                z,
                triangles.as_deref(),
                colormap,
                *vmin,
                *vmax,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            render_tricontour(
                out,
                spec,
                x,
                y,
                z,
                triangles.as_deref(),
                levels,
                *filled,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::DisplayList { display_list, .. } => {
            crate::display_list::paint_display_list(
                out,
                display_list,
                mapper,
                theme,
                ax_hatch,
                hatches,
            )?;
        }
        SeriesSpec::Layer(l) => {
            return Err(SvgError::Core(
                plotato_core::scene3d::unsupported_layer_error(l, "svg"),
            ));
        }
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {
            // 3D series are handled by the 3D scene renderer when projection is ThreeD.
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_simple_line(
    out: &mut String,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    color: Color,
    width: f64,
    alpha: f32,
) {
    if alpha <= 0.0 || !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
        return;
    }
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", alpha);
    out.push_str("/>\n");
}
