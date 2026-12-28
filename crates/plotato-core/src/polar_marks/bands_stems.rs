//! Shared polar FillBetween, ErrorBar, and Stem lowering.

use std::f64::consts::TAU;

use crate::SeriesSpec;
use crate::marks::effective_hatch;
use plotato_style::{LineStyle, MarkerShape};

use super::{PolarArcStyle, PolarLineStyle, PolarSink, PolarWedgeStyle};

/// Lower `SeriesSpec::FillBetween` in polar coordinates onto `sink`.
pub fn lower_polar_fill_between<S: PolarSink>(series: &SeriesSpec, sink: &mut S) {
    let SeriesSpec::FillBetween {
        x,
        y1,
        y2,
        color,
        alpha,
        edgecolor,
        edgewidth,
        hatch,
        ..
    } = series
    else {
        return;
    };

    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }
    let frame = *sink.frame();
    let eff_hatch = effective_hatch(*hatch, sink.axes().config.hatch);
    sink.begin_hatch(*color, *edgecolor, *alpha, eff_hatch);
    let style = PolarWedgeStyle {
        fill: *color,
        edgecolor: *edgecolor,
        edgewidth: *edgewidth,
        alpha: *alpha,
        hatch: eff_hatch,
        is_quadmesh: false,
    };

    let mut top = Vec::with_capacity(n);
    let mut bot = Vec::with_capacity(n);
    for i in 0..n {
        if !frame.theta_in_sector(x[i]) {
            continue;
        }
        if let (Some(p1), Some(p2)) = (frame.map_point(x[i], y1[i]), frame.map_point(x[i], y2[i])) {
            top.push(p1);
            bot.push(p2);
        } else if S::PROFILE.fill_between_split_gaps {
            if top.len() >= 2 {
                sink.fill_between_band(&top, &bot, style);
            }
            top.clear();
            bot.clear();
        }
    }
    if top.len() >= 2 {
        sink.fill_between_band(&top, &bot, style);
    }
}

/// Lower `SeriesSpec::ErrorBar` in polar coordinates onto `sink`.
pub fn lower_polar_errorbar<S: PolarSink>(series: &SeriesSpec, sink: &mut S) {
    let SeriesSpec::ErrorBar {
        x,
        y,
        xerr,
        yerr,
        yerr_low,
        color,
        ecolor,
        linewidth,
        elinewidth,
        capsize,
        marker,
        markersize,
        alpha,
        ..
    } = series
    else {
        return;
    };

    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let frame = *sink.frame();

    if S::PROFILE.errorbar_cpu_simple {
        let err_col = ecolor.unwrap_or(*color);
        let stem_lw = elinewidth
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or_else(|| linewidth.max(0.8));
        for i in 0..n {
            let up = yerr
                .as_deref()
                .and_then(|v| v.get(i).copied())
                .unwrap_or(0.0);
            let dn = yerr_low
                .as_deref()
                .and_then(|v| v.get(i).copied())
                .unwrap_or(up);
            if let (Some(p0), Some(p1)) = (
                frame.map_point(x[i], y[i] - dn),
                frame.map_point(x[i], y[i] + up),
            ) {
                sink.stroke_segment(p0, p1, err_col, stem_lw, *alpha);
            }
            if *marker != MarkerShape::None
                && *markersize > 0.0
                && let Some((px, py)) = frame.map_point(x[i], y[i])
            {
                sink.markers(
                    *marker,
                    &[(px, py, *markersize, *color)],
                    None,
                    0.0,
                    *alpha,
                    false,
                );
            }
        }
        return;
    }

    let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
    let lw = if linewidth.is_finite() {
        linewidth.max(0.8)
    } else {
        1.0
    };
    let cap = if capsize.is_finite() {
        capsize.max(0.0)
    } else {
        0.0
    };

    if linewidth.is_finite() && *linewidth > 0.0 && eff_alpha > 0.0 {
        let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
        let mut cur: Vec<(f64, f64)> = Vec::new();
        for i in 0..n {
            if !frame.theta_in_sector(x[i]) {
                if cur.len() >= 2 {
                    runs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                continue;
            }
            if let Some(p) = frame.map_point(x[i], y[i]) {
                cur.push(p);
            } else if cur.len() >= 2 {
                runs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            runs.push(cur);
        }
        if !runs.is_empty() {
            sink.stroke_polyline_runs(
                &runs,
                PolarLineStyle {
                    color: *color,
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    dash_pattern: None,
                    dash_offset: None,
                    capstyle: None,
                    alpha: *alpha,
                },
            );
        }
    }

    if eff_alpha > 0.0 {
        let r_fb = frame.r_fallback();
        let emit_cap = |sink: &mut S, p: (f64, f64), dir: (f64, f64)| {
            sink.stroke_segment(
                (p.0 - cap * dir.0, p.1 - cap * dir.1),
                (p.0 + cap * dir.0, p.1 + cap * dir.1),
                *color,
                lw,
                *alpha,
            );
        };
        for i in 0..n {
            if !x[i].is_finite()
                || !y[i].is_finite()
                || !frame.theta_in_sector(x[i])
                || frame.map_point(x[i], y[i]).is_none()
            {
                continue;
            }
            let ang = frame.screen_angle(x[i]);
            let et = (frame.theta_dir * -ang.sin(), frame.theta_dir * -ang.cos());

            if let Some(ye) = yerr.as_deref()
                && let Some(&err) = ye.get(i)
                && err.is_finite()
                && err >= 0.0
            {
                let p_lo = frame
                    .map_point(x[i], y[i] - err)
                    .or_else(|| frame.map_point(x[i], r_fb));
                let p_hi = frame.map_point(x[i], y[i] + err);
                if let (Some(p0), Some(p1)) = (p_lo, p_hi) {
                    sink.stroke_segment(p0, p1, *color, lw, *alpha);
                    if cap > 0.0 {
                        emit_cap(sink, p0, et);
                        emit_cap(sink, p1, et);
                    }
                }
            }

            if let Some(xe) = xerr.as_deref()
                && let Some(&err) = xe.get(i)
                && err.is_finite()
                && err > 0.0
                && let Some(pr) = frame.r_to_px(y[i])
                && pr > 0.25
                && (!S::PROFILE.errorbar_check_inner_r || pr >= frame.inner_r - 1e-6)
            {
                let sa0 = frame.screen_angle(x[i] - err);
                let sa1 = frame.screen_angle(x[i] + err);
                let (ta, tb) = (sa0.min(sa1), sa0.max(sa1));
                let is_full = (tb - ta).abs() >= TAU - 2e-4;
                sink.stroke_arc(PolarArcStyle {
                    radius_px: pr,
                    sa: ta,
                    sb: tb,
                    is_full_circle: is_full,
                    color: *color,
                    width: lw,
                    alpha: *alpha,
                    is_stem_baseline: false,
                });
                if !is_full && cap > 0.0 {
                    let (er0, er1) = ((ta.cos(), -ta.sin()), (tb.cos(), -tb.sin()));
                    emit_cap(sink, (frame.cx + pr * er0.0, frame.cy + pr * er0.1), er0);
                    emit_cap(sink, (frame.cx + pr * er1.0, frame.cy + pr * er1.1), er1);
                }
            }
        }
    }

    if *marker != MarkerShape::None && markersize.is_finite() && *markersize > 0.0 {
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            if frame.theta_in_sector(x[i])
                && let Some((px, py)) = frame.map_point(x[i], y[i])
            {
                pts.push((px, py, *markersize, *color));
            }
        }
        if !pts.is_empty() {
            sink.markers(*marker, &pts, None, 0.0, *alpha, false);
        }
    }
}

/// Lower `SeriesSpec::Stem` in polar coordinates onto `sink`.
pub fn lower_polar_stem<S: PolarSink>(series: &SeriesSpec, sink: &mut S) -> bool {
    if !S::PROFILE.supports_stem {
        return false;
    }
    let SeriesSpec::Stem {
        x,
        y,
        baseline,
        line_color,
        marker_color,
        linewidth,
        markersize,
        alpha,
        ..
    } = series
    else {
        return false;
    };

    let n = x.len().min(y.len());
    if n == 0 {
        return true;
    }
    let frame = *sink.frame();
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        1.0
    };
    let base_r = if baseline.is_finite() && frame.map_point(0.0, *baseline).is_some() {
        *baseline
    } else {
        frame.r_fallback()
    };

    if let Some(pr_base) = frame.r_to_px(base_r)
        && pr_base > 0.5
    {
        let base_alpha = (*alpha * 0.75).clamp(0.0, 1.0);
        let base_lw = (lw * 0.85).max(0.5);
        if (line_color.a * base_alpha).clamp(0.0, 1.0) > 0.0 {
            let (sa, sb) = frame.sector_screen.unwrap_or((frame.ang_lo, frame.ang_hi));
            sink.stroke_arc(PolarArcStyle {
                radius_px: pr_base,
                sa,
                sb,
                is_full_circle: frame.is_full_circle,
                color: *line_color,
                width: base_lw,
                alpha: base_alpha,
                is_stem_baseline: true,
            });
        }
    }

    let draw_marker = markersize.is_finite() && *markersize > 0.0;
    let draw_line = (line_color.a * *alpha).clamp(0.0, 1.0) > 0.0;
    let mut marker_pts = Vec::with_capacity(if S::PROFILE.stem_interleave_markers {
        0
    } else {
        n
    });
    for i in 0..n {
        if !frame.theta_in_sector(x[i]) {
            continue;
        }
        let Some((px, py)) = frame.map_point(x[i], y[i]) else {
            continue;
        };
        if let Some((bx, by)) = frame.map_point(x[i], base_r) {
            if S::PROFILE.stem_interleave_markers || draw_line {
                sink.stroke_segment((bx, by), (px, py), *line_color, lw, *alpha);
            }
            if S::PROFILE.stem_interleave_markers && draw_marker {
                sink.markers(
                    MarkerShape::Circle,
                    &[(px, py, *markersize, *marker_color)],
                    None,
                    0.0,
                    *alpha,
                    false,
                );
            }
        }
        if !S::PROFILE.stem_interleave_markers && draw_marker {
            marker_pts.push((px, py, *markersize, *marker_color));
        }
    }
    if !marker_pts.is_empty() {
        sink.markers(MarkerShape::Circle, &marker_pts, None, 0.0, *alpha, false);
    }
    true
}
