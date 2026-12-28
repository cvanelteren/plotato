//! Shared 2D Cartesian series dispatch and `ErrorBar` lowering.

use super::bars::{
    BarMark, FillBetweenMark, HistogramMark, lower_bar, lower_fill_between, lower_histogram,
};
use super::distributions::{BoxPlotMark, ViolinPlotMark, lower_boxplot, lower_violinplot};
use super::vectors_hex::{BarbsMark, HexBinMark, lower_barbs, lower_hexbin};
use super::{Ink, MarkSink, Role, effective_hatch};
use crate::{ColorNorm, CoreError, FigureSpec, SeriesSpec};
use plotato_style::{Color, HatchPattern, MarkerShape, Theme};

#[inline]
fn err_at(v: Option<&[f64]>, i: usize) -> Option<f64> {
    v.and_then(|v| v.get(i).copied())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::ErrorBar`.
pub struct ErrorBarMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub xerr: Option<&'a [f64]>,
    pub yerr: Option<&'a [f64]>,
    pub xerr_low: Option<&'a [f64]>,
    pub yerr_low: Option<&'a [f64]>,
    pub color: Color,
    pub ecolor: Option<Color>,
    pub linewidth: f64,
    pub elinewidth: Option<f64>,
    pub capsize: f64,
    pub capthick: Option<f64>,
    pub marker: MarkerShape,
    pub markersize: f64,
    pub alpha: f32,
}

/// Lower a Cartesian error-bar series into `k`.
pub fn lower_errorbar<K: MarkSink>(m: &ErrorBarMark<'_>, k: &mut K) {
    let n = m.x.len().min(m.y.len());
    let ok = |v: &f64| v.is_finite() && *v >= 0.0;
    let stem_w = m
        .elinewidth
        .filter(ok)
        .unwrap_or_else(|| m.linewidth.max(0.8));
    let cap_w = m.capthick.filter(ok).unwrap_or(stem_w);
    let color = m.ecolor.unwrap_or(m.color);
    let ink = |width_pt| Ink {
        color,
        alpha: m.alpha,
        width_pt,
    };
    if n > 0 && m.linewidth > 0.0 && m.color.a * m.alpha > 0.0 {
        k.data_line(
            m.x,
            m.y,
            Ink {
                color: m.color,
                alpha: m.alpha,
                width_pt: m.linewidth,
            },
        );
    }
    let cap = k.len(m.capsize);
    let mark = |k: &mut K, i: usize| {
        if m.marker != MarkerShape::None
            && m.markersize > 0.0
            && let Some(c) = k.map(m.x[i], m.y[i])
        {
            k.marker(m.marker, c, m.markersize, m.color, None, m.alpha);
        }
    };
    for i in 0..n {
        let (x, y) = (m.x[i], m.y[i]);
        let Some((px, py)) = k.map(x, y) else {
            continue;
        };
        for horizontal in [true, false] {
            let (hi, low) = if horizontal {
                (m.xerr, m.xerr_low)
            } else {
                (m.yerr, m.yerr_low)
            };
            let up = err_at(hi, i);
            let dn = if low.is_some() { err_at(low, i) } else { up };
            if up.is_none() && dn.is_none() {
                continue;
            }
            let (d, u) = (dn.unwrap_or(0.0), up.unwrap_or(0.0));
            let ends = if horizontal {
                (k.map(x - d, y), k.map(x + u, y))
            } else {
                (k.map(x, y - d), k.map(x, y + u))
            };
            let (Some(lo), Some(hi)) = ends else { continue };
            let at = |p: (K::S, K::S)| if horizontal { (p.0, py) } else { (px, p.1) };
            let (lo, hi) = (at(lo), at(hi));
            if stem_w > 0.0 {
                k.segment(Role::Stem, lo, hi, ink(stem_w));
            }
            if m.capsize > 0.0 && cap_w > 0.0 {
                for (p, on) in [(lo, dn.is_some()), (hi, up.is_some())] {
                    if on && horizontal {
                        k.segment(Role::Cap, (p.0, p.1 - cap), (p.0, p.1 + cap), ink(cap_w));
                    } else if on {
                        k.segment(Role::Cap, (p.0 - cap, p.1), (p.0 + cap, p.1), ink(cap_w));
                    }
                }
            }
        }
        if K::PROFILE.interleave_markers {
            mark(k, i);
        }
    }
    k.flush();
    if !K::PROFILE.interleave_markers {
        (0..n).for_each(|i| mark(k, i));
    }
}

/// Lower a Cartesian series that does not require figure colormap context
/// (`ErrorBar`, `BoxPlot`, `ViolinPlot`, `Bar`, `Histogram`, `FillBetween`).
///
/// Returns `false` when `series` is not handled by this entry point (such as
/// colormap-dependent series or non-Tier-1 families).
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
///
/// Returns `Ok(true)` if the series was lowered, `Ok(false)` if it is not a shared Tier-1 series,
/// or `Err` if colormap resolution fails on a strict sink.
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
