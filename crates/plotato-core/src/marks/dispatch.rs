//! Single Cartesian dispatch entrypoint (`try_lower_cartesian_series`) for all shared
//! 2D Cartesian series families.

use super::MarkSink;
use super::contours::{ContourMark, lower_contour};
use super::lines_scatter::{LineMark, ScatterMark, lower_line, lower_scatter};
use super::meshes::{
    GeoMeshMark, TriColorMark, TriContourMark, lower_geomesh, lower_tricolor, lower_tricontour,
};
use super::pie_stem::{PieMark, StemMark, lower_pie, lower_stem};
use super::quiver_stream::{QuiverMark, StreamPlotMark, lower_quiver, lower_streamplot};
use super::raster::{GeoRasterMark, ImageMark, QuadMeshMark};
use super::series::{lower_series, lower_series_with_context};
use crate::{ColorNorm, CoreError, FigureSpec, SeriesSpec};
use plotato_style::{HatchPattern, Theme};

/// Single Cartesian dispatch entrypoint for all shared Cartesian series families.
///
/// Respects `K::FULL_CARTESIAN`: when `false` (`cpu_direct`), only the subset of series that
/// render natively on the CPU fast path (`ErrorBar`, `BoxPlot`, `ViolinPlot`, `Bar`, `Histogram`,
/// `FillBetween`, `Line`, `Scatter`, `Contour`, `Image`, RGBA `GeoRaster`, `QuadMesh`,
/// `DisplayList`) is handled so fallback-only families stay untouched.
/// When `true` (SVG, PDF, WGPU), also lowers `Barbs`, `HexBin`, `GeoMesh`, `Quiver`, `StreamPlot`,
/// `Stem`, `Pie`, `TriColor`, `TriContour`, scalar `GeoRaster`, and rejects 3D `Layer` specs.
pub fn try_lower_cartesian_series<K: MarkSink>(
    series: &SeriesSpec,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    k: &mut K,
) -> Result<bool, CoreError> {
    if lower_series(series, axes_hatch, theme, k) {
        return Ok(true);
    }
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
            lower_line(
                &LineMark {
                    x,
                    y,
                    color: *color,
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    dash_pattern: dash_pattern.as_deref(),
                    dash_offset: *dash_offset,
                    capstyle: *capstyle,
                    marker: *marker,
                    markersize: *markersize,
                    markerfacecolor: *markerfacecolor,
                    markeredgecolor: *markeredgecolor,
                    markeredgewidth: *markeredgewidth,
                    alpha: *alpha,
                    step: *step,
                },
                theme,
                k,
            );
            return Ok(true);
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
            lower_scatter(
                &ScatterMark {
                    x,
                    y,
                    sizes,
                    color: *color,
                    c_values: c_values.as_deref(),
                    colormap: colormap.as_deref(),
                    vmin: *vmin,
                    vmax: *vmax,
                    marker: *marker,
                    edgecolor: *edgecolor,
                    edgewidth: *edgewidth,
                    alpha: *alpha,
                },
                spec,
                color_norm,
                theme,
                k,
            )?;
            return Ok(true);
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
            linewidths,
            linestyles,
            alpha,
            ..
        } => {
            lower_contour(
                &ContourMark {
                    x,
                    y,
                    z,
                    nrows: *nrows,
                    ncols: *ncols,
                    levels,
                    filled: *filled,
                    extend: *extend,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    linewidth: *linewidth,
                    linewidths: linewidths.as_deref(),
                    linestyles: linestyles.as_deref(),
                    alpha: *alpha,
                },
                spec,
                color_norm,
                k,
            )?;
            return Ok(true);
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
            return k.draw_image(
                &ImageMark {
                    data,
                    nrows: *nrows,
                    ncols: *ncols,
                    extent: *extent,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    origin_lower: *origin_lower,
                    interpolation: *interpolation,
                    alpha: *alpha,
                },
                spec,
                color_norm,
            );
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
            source_crs,
            affine,
            ..
        } => {
            if !K::FULL_CARTESIAN && rgba.is_none() {
                return Ok(false);
            }
            return k.draw_geo_raster(
                &GeoRasterMark {
                    values,
                    rgba: rgba.as_deref(),
                    nrows: *nrows,
                    ncols: *ncols,
                    x_bounds: *x_bounds,
                    y_bounds: *y_bounds,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    interpolation: *interpolation,
                    alpha: *alpha,
                    source_crs: *source_crs,
                    affine: *affine,
                },
                spec,
                color_norm,
            );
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
            return k.draw_quadmesh(
                &QuadMeshMark {
                    x_edges,
                    y_edges,
                    z,
                    nrows: *nrows,
                    ncols: *ncols,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    alpha: *alpha,
                    edgecolor: *edgecolor,
                    linewidth: *linewidth,
                },
                spec,
                color_norm,
            );
        }
        SeriesSpec::DisplayList { display_list, .. } => {
            return k.draw_display_list(display_list, axes_hatch);
        }
        _ => {}
    }

    if !K::FULL_CARTESIAN {
        return Ok(false);
    }

    if lower_series_with_context(series, spec, color_norm, axes_hatch, theme, k)? {
        return Ok(true);
    }

    match series {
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
            lower_quiver(
                &QuiverMark {
                    x,
                    y,
                    u,
                    v,
                    color: *color,
                    scale: *scale,
                    linewidth: *linewidth,
                    head_length: *head_length,
                    head_width: *head_width,
                    alpha: *alpha,
                },
                k,
            );
            Ok(true)
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            density_y,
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
            lower_streamplot(
                &StreamPlotMark {
                    x,
                    y,
                    u,
                    v,
                    nrows: *nrows,
                    ncols: *ncols,
                    density: *density,
                    density_y: *density_y,
                    color: *color,
                    colormap: colormap.as_deref(),
                    linewidth: *linewidth,
                    arrow_size: *arrow_size,
                    alpha: *alpha,
                    vmin: *vmin,
                    vmax: *vmax,
                    linewidth_range: *linewidth_range,
                    linewidth_field: linewidth_field.as_deref(),
                },
                spec,
                color_norm,
                theme,
                k,
            )?;
            Ok(true)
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
            lower_geomesh(
                &GeoMeshMark {
                    lons,
                    lats,
                    cell_offsets,
                    values,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    alpha: *alpha,
                    edgecolor: *edgecolor,
                    linewidth: *linewidth,
                },
                spec,
                color_norm,
                k,
            )?;
            Ok(true)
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
            lower_stem(
                &StemMark {
                    x,
                    y,
                    baseline: *baseline,
                    line_color: *line_color,
                    marker_color: *marker_color,
                    linewidth: *linewidth,
                    markersize: *markersize,
                    alpha: *alpha,
                },
                theme,
                k,
            );
            Ok(true)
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
            lower_pie(
                &PieMark {
                    values,
                    labels,
                    colors,
                    explode,
                    start_angle_deg: *start_angle_deg,
                    show_pct: *show_pct,
                    alpha: *alpha,
                },
                theme,
                k,
            );
            Ok(true)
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
            lower_tricolor(
                &TriColorMark {
                    x,
                    y,
                    z,
                    triangles: triangles.as_deref(),
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    edgecolor: *edgecolor,
                    edgewidth: *edgewidth,
                    alpha: *alpha,
                },
                spec,
                color_norm,
                k,
            )?;
            Ok(true)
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
            lower_tricontour(
                &TriContourMark {
                    x,
                    y,
                    z,
                    triangles: triangles.as_deref(),
                    levels,
                    filled: *filled,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    linewidth: *linewidth,
                    alpha: *alpha,
                },
                spec,
                color_norm,
                k,
            )?;
            Ok(true)
        }
        SeriesSpec::Layer(l) => Err(crate::scene3d::unsupported_layer_error(l, K::BACKEND_NAME)),
        _ => Ok(false),
    }
}
