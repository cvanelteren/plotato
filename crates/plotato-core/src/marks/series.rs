//! Shared 2D Cartesian Tier-1 series dispatch (`lower_series`, `lower_series_with_context`).

use super::bars::{
    BarMark, FillBetweenMark, HistogramMark, lower_bar, lower_fill_between, lower_histogram,
};
use super::distributions::{BoxPlotMark, ViolinPlotMark, lower_boxplot, lower_violinplot};
use super::errorbar::{ErrorBarMark, lower_errorbar};
use super::vectors_hex::{BarbsMark, HexBinMark, lower_barbs, lower_hexbin};
use super::{MarkSink, effective_hatch};
use crate::{ColorNorm, CoreError, FigureSpec, SeriesSpec};
use plotato_style::{HatchPattern, Theme};

/// Lower a Cartesian series that does not require figure colormap context
/// (`ErrorBar`, `BoxPlot`, `ViolinPlot`, `Bar`, `Histogram`, `FillBetween`).
pub fn lower_series<K: MarkSink>(
    series: &SeriesSpec,
    axes_hatch: HatchPattern,
    theme: &Theme,
    k: &mut K,
) -> bool {
    match series {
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
            lower_errorbar(
                &ErrorBarMark {
                    x,
                    y,
                    xerr: xerr.as_deref(),
                    yerr: yerr.as_deref(),
                    xerr_low: xerr_low.as_deref(),
                    yerr_low: yerr_low.as_deref(),
                    color: *color,
                    ecolor: *ecolor,
                    linewidth: *linewidth,
                    elinewidth: *elinewidth,
                    capsize: *capsize,
                    capthick: *capthick,
                    marker: *marker,
                    markersize: *markersize,
                    alpha: *alpha,
                },
                k,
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
            lower_boxplot(
                &BoxPlotMark {
                    groups,
                    positions,
                    width: *width,
                    horizontal: *horizontal,
                    show_fliers: *show_fliers,
                    show_means: *show_means,
                    color: *color,
                    edgecolor: *edgecolor,
                    alpha: *alpha,
                    hatch: effective_hatch(*hatch, axes_hatch),
                },
                theme,
                k,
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
            lower_violinplot(
                &ViolinPlotMark {
                    groups,
                    positions,
                    width: *width,
                    horizontal: *horizontal,
                    side: *side,
                    show_box: *show_box,
                    show_median: *show_median,
                    color: *color,
                    edgecolor: *edgecolor,
                    alpha: *alpha,
                    axes_hatch,
                },
                theme,
                k,
            );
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
            lower_bar(
                &BarMark {
                    positions,
                    heights,
                    bottoms: bottoms.as_deref(),
                    width: *width,
                    horizontal: *horizontal,
                    color: *color,
                    edgecolor: *edgecolor,
                    edgewidth: *edgewidth,
                    alpha: *alpha,
                    hatch: effective_hatch(*hatch, axes_hatch),
                },
                k,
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
            lower_histogram(
                &HistogramMark {
                    values,
                    bins: *bins,
                    range: *range,
                    density: *density,
                    cumulative: *cumulative,
                    horizontal: *horizontal,
                    color: *color,
                    edgecolor: *edgecolor,
                    alpha: *alpha,
                    hatch: effective_hatch(*hatch, axes_hatch),
                },
                theme,
                k,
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
            lower_fill_between(
                &FillBetweenMark {
                    x,
                    y1,
                    y2,
                    color: *color,
                    alpha: *alpha,
                    edgecolor: *edgecolor,
                    edgewidth: *edgewidth,
                    hatch: effective_hatch(*hatch, axes_hatch),
                },
                k,
            );
        }
        _ => return false,
    }
    true
}

/// Lower any Tier-1 Cartesian series, including colormap-dependent families (`Barbs`, `HexBin`).
pub fn lower_series_with_context<K: MarkSink>(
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
            lower_hexbin(
                &HexBinMark {
                    x,
                    y,
                    gridsize: *gridsize,
                    colormap,
                    vmin: *vmin,
                    vmax: *vmax,
                    norm,
                    alpha: *alpha,
                },
                spec,
                k,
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
            lower_barbs(
                &BarbsMark {
                    x,
                    y,
                    u,
                    v,
                    color: *color,
                    length_pt: *length_pt,
                    linewidth: *linewidth,
                    alpha: *alpha,
                    increments: *increments,
                    flip_barb: flip_barb.as_ref(),
                    c_values: c_values.as_deref(),
                    colormap: colormap.as_deref(),
                    vmin: *vmin,
                    vmax: *vmax,
                },
                spec,
                color_norm,
                k,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}
