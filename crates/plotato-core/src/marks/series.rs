//! Shared 2D Cartesian series lowering (`ErrorBar`, `BoxPlot`, and future Tier-1 series).

use super::{Ink, MarkSink, Role, Scalar, ShapeStyle, effective_hatch, rect_from_corners};
use crate::{BoxGroupData, SeriesSpec, compute_box_stats};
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

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::BoxPlot`.
pub struct BoxPlotMark<'a> {
    pub groups: &'a [BoxGroupData],
    pub positions: &'a [f64],
    pub width: f64,
    pub horizontal: bool,
    pub show_fliers: bool,
    pub show_means: bool,
    pub color: Color,
    pub edgecolor: Color,
    pub alpha: f32,
    pub hatch: HatchPattern,
}

/// Lower a Cartesian box-plot series into `k`.
pub fn lower_boxplot<K: MarkSink>(m: &BoxPlotMark<'_>, theme: &Theme, k: &mut K) {
    let p = K::PROFILE;
    let (hw, cw) = (0.5 * m.width.abs(), 0.25 * m.width.abs());
    let lw = theme.patch_linewidth.max(p.box_lw_floor);
    let sized = |(mul, floor): (f64, f64)| (theme.marker_size * mul).max(floor);
    let ink = |width_pt| Ink {
        color: m.edgecolor,
        alpha: m.alpha,
        width_pt,
    };
    k.begin_hatch(m.color, Some(m.edgecolor), m.alpha, m.hatch);
    for (i, group) in m.groups.iter().enumerate() {
        let pos = m.positions.get(i).copied().unwrap_or(i as f64);
        if !group.values.iter().any(|v| v.is_finite()) || (p.skip_nonfinite_pos && !pos.is_finite())
        {
            continue;
        }
        let s = compute_box_stats(&group.values);
        let map = |k: &K, c: f64, v: f64| {
            if m.horizontal {
                k.map(v, c)
            } else {
                k.map(c, v)
            }
        };
        let line = |k: &mut K, c: (f64, f64), v: (f64, f64), w: f64| {
            if let (Some(a), Some(b)) = (map(k, c.0, v.0), map(k, c.1, v.1)) {
                k.segment(Role::Plain, a, b, ink(w));
            }
        };
        line(k, (pos, pos), (s.min_whisker, s.q1), lw);
        line(k, (pos, pos), (s.q3, s.max_whisker), lw);
        for v in [s.min_whisker, s.max_whisker] {
            line(k, (pos - cw, pos + cw), (v, v), lw);
        }
        if let (Some(a), Some(b)) = (map(k, pos - hw, s.q1), map(k, pos + hw, s.q3)) {
            let mut r = rect_from_corners(a, b);
            if p.box_min_size_pt > 0.0 {
                let min_s = k.len(p.box_min_size_pt);
                r[2] = r[2].max_of(min_s);
                r[3] = r[3].max_of(min_s);
            }
            k.hatched_rect(
                r,
                ShapeStyle::new(m.color, Some((m.edgecolor, lw)), m.alpha, m.hatch),
            );
        }
        line(
            k,
            (pos - hw, pos + hw),
            (s.median, s.median),
            (lw * p.median.0).max(p.median.1),
        );
        let edge = Some((m.edgecolor, lw));
        if m.show_means
            && let Some(c) = map(k, pos, s.mean)
        {
            k.marker(
                MarkerShape::Diamond,
                c,
                sized(p.mean_size),
                Color::WHITE,
                edge,
                m.alpha,
            );
        }
        for &v in s.fliers.iter().filter(|_| m.show_fliers) {
            if let Some(c) = map(k, pos, v) {
                k.marker(
                    MarkerShape::Circle,
                    c,
                    sized(p.flier_size),
                    Color::TRANSPARENT,
                    edge,
                    m.alpha,
                );
            }
        }
    }
}

/// Lower a series that has a shared mark implementation; returns `false` when it has none yet.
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
        _ => return false,
    }
    true
}
