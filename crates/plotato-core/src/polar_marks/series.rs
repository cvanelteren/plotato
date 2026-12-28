//! Shared polar series lowering: Line, Scatter, Bar, Histogram, and QuadMesh.

use crate::marks::effective_hatch;
use crate::{CoreError, FigureSpec, SeriesSpec, StepMode, compute_histogram};
use plotato_style::{HatchPattern, LineStyle, MarkerShape};

use super::contour_quiver::{finite_minmax, polar_resolve_vmin_vmax};
use super::{PolarBarMode, PolarLineStyle, PolarSink, PolarWedge, PolarWedgeStyle};

/// Lower `SeriesSpec::Line` in polar coordinates onto `sink`.
pub fn lower_polar_line<S: PolarSink>(series: &SeriesSpec, sink: &mut S) {
    let SeriesSpec::Line {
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
    } = series
    else {
        return;
    };

    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let frame = *sink.frame();
    let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
    let has_custom_dash = S::PROFILE.line_use_custom_dash
        && dash_pattern
            .as_ref()
            .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));

    if (*linestyle != LineStyle::None || has_custom_dash) && *linewidth > 0.0 && eff_alpha > 0.0 {
        let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
        let mut cur: Vec<(f64, f64)> = Vec::new();
        let mut prev_raw: Option<(f64, f64)> = None;

        for i in 0..n {
            if !frame.theta_in_sector(x[i]) {
                if cur.len() >= 2 {
                    runs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                prev_raw = None;
                continue;
            }
            if let Some(p) = frame.map_point(x[i], y[i]) {
                if let Some((prev_t, prev_r)) = prev_raw
                    && S::PROFILE.line_step_pre_post
                {
                    match step {
                        StepMode::Pre => {
                            if let Some(m) = frame.map_point(prev_t, y[i]) {
                                cur.push(m);
                            }
                        }
                        StepMode::Post => {
                            if let Some(m) = frame.map_point(x[i], prev_r) {
                                cur.push(m);
                            }
                        }
                        StepMode::Mid if S::PROFILE.line_step_mid => {
                            let mt = 0.5 * (prev_t + x[i]);
                            if let Some(m1) = frame.map_point(mt, prev_r) {
                                cur.push(m1);
                            }
                            if let Some(m2) = frame.map_point(mt, y[i]) {
                                cur.push(m2);
                            }
                        }
                        _ => {}
                    }
                }
                cur.push(p);
                prev_raw = Some((x[i], y[i]));
            } else {
                if cur.len() >= 2 {
                    runs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                prev_raw = None;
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
                    linestyle: *linestyle,
                    dash_pattern: dash_pattern.as_deref(),
                    dash_offset: *dash_offset,
                    capstyle: *capstyle,
                    alpha: *alpha,
                },
            );
        }
    }

    if *marker != MarkerShape::None && *markersize > 0.0 {
        let mfc = markerfacecolor.unwrap_or(*color);
        let mec = if S::PROFILE.line_edgewidth_use_theme {
            markeredgecolor.filter(|ec| ec.a > 0.0)
        } else {
            *markeredgecolor
        };
        let mew = if S::PROFILE.line_edgewidth_use_theme {
            match (mec, *markeredgewidth) {
                (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
                (Some(_), _) => sink.theme().patch_linewidth.max(0.8),
                (None, _) => 0.0,
            }
        } else {
            markeredgewidth
                .filter(|w| w.is_finite() && *w >= 0.0)
                .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 })
        };
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            if frame.theta_in_sector(x[i])
                && let Some((px, py)) = frame.map_point(x[i], y[i])
            {
                pts.push((px, py, *markersize, mfc));
            }
        }
        if !pts.is_empty() {
            sink.markers(*marker, &pts, mec, mew, *alpha, false);
        }
    }
}

/// Lower `SeriesSpec::Scatter` in polar coordinates onto `sink`.
pub fn lower_polar_scatter<S: PolarSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::Scatter {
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
    } = series
    else {
        return Ok(());
    };

    if *marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let frame = *sink.frame();
    let default_area = sink.theme().marker_size * sink.theme().marker_size;
    let cmap_ctx = if let Some(cv) = c_values.as_deref() {
        let cmap_name = colormap.as_deref().unwrap_or(&sink.theme().cmap_sequential);
        let cmap = sink.resolve_colormap(spec, cmap_name)?;
        let (lo, hi) = if S::PROFILE.scatter_use_finite_minmax {
            let (dmin, dmax) = finite_minmax(cv);
            (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
        } else {
            polar_resolve_vmin_vmax(cv, *vmin, *vmax)
        };
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        if !frame.theta_in_sector(x[i]) {
            continue;
        }
        let Some((px, py)) = frame.map_point(x[i], y[i]) else {
            continue;
        };
        let area = if sizes.is_empty() {
            default_area
        } else if sizes.len() == 1 {
            sizes[0]
        } else {
            sizes.get(i).copied().unwrap_or(default_area)
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(sink.axes().config.color_norm.normalize(v, lo, hi))
        } else {
            *color
        };
        pts.push((px, py, area.sqrt(), pt_col));
    }
    if !pts.is_empty() {
        sink.markers(*marker, &pts, *edgecolor, *edgewidth, *alpha, true);
    }
    Ok(())
}

/// Lower `SeriesSpec::Bar` in polar coordinates onto `sink`.
pub fn lower_polar_bar<S: PolarSink>(series: &SeriesSpec, sink: &mut S) {
    let SeriesSpec::Bar {
        positions,
        heights,
        bottoms,
        width,
        color,
        edgecolor,
        edgewidth,
        alpha,
        hatch,
        ..
    } = series
    else {
        return;
    };

    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let eff_hatch = effective_hatch(*hatch, sink.axes().config.hatch);
    let frame = *sink.frame();
    sink.begin_hatch(*color, *edgecolor, *alpha, eff_hatch);

    let style = PolarWedgeStyle {
        fill: *color,
        edgecolor: *edgecolor,
        edgewidth: *edgewidth,
        alpha: *alpha,
        hatch: eff_hatch,
        is_quadmesh: false,
    };

    for i in 0..n {
        let th = positions[i];
        let h = heights[i];
        let b = bottoms
            .as_deref()
            .and_then(|bs| bs.get(i).copied())
            .unwrap_or(0.0);
        if !th.is_finite() || !h.is_finite() || !b.is_finite() || !frame.theta_in_sector(th) {
            continue;
        }
        let s0 = frame.screen_angle(th - half_w);
        let s1 = frame.screen_angle(th + half_w);
        let (sa, sb) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };

        let (r_in_px, r_out_px) = match S::PROFILE.bar_mode {
            PolarBarMode::Svg => {
                let (Some(pr0), Some(pr1)) = (frame.r_to_px(b), frame.r_to_px(b + h)) else {
                    continue;
                };
                let (r_in, r_out) = (pr0.min(pr1), pr0.max(pr1));
                if r_out <= 0.05 || (sb - sa).abs() < 1e-6 {
                    continue;
                }
                (r_in, r_out)
            }
            PolarBarMode::Cpu => {
                let r0 = frame.r_to_px(b).unwrap_or(0.0);
                let Some(r1) = frame.r_to_px(b + h) else {
                    continue;
                };
                let (r_in, r_out) = (r0.min(r1), r0.max(r1));
                if r_out - r_in <= 0.0 {
                    continue;
                }
                (r_in, r_out)
            }
            PolarBarMode::Wgpu => {
                let (Some(r0), Some(r1)) = (frame.r_to_px(b), frame.r_to_px(b + h)) else {
                    continue;
                };
                let r_in = r0.min(r1).max(frame.inner_r);
                let r_out = r0.max(r1).max(frame.inner_r);
                if r_out <= r_in {
                    continue;
                }
                (r_in, r_out)
            }
            PolarBarMode::Pdf => (0.0, 0.0),
        };

        sink.bar_wedge(
            PolarWedge {
                r_in_px,
                r_out_px,
                sa,
                sb,
                th,
                half_w,
                r0_data: b.min(b + h),
                r1_data: b.max(b + h),
            },
            style,
        );
    }
}

/// Lower `SeriesSpec::Histogram` in polar coordinates (CPU-direct only).
pub fn lower_polar_histogram<S: PolarSink>(series: &SeriesSpec, sink: &mut S) -> bool {
    if !S::PROFILE.supports_histogram {
        return false;
    }
    let SeriesSpec::Histogram {
        values,
        bins,
        range,
        density,
        cumulative,
        color,
        edgecolor,
        alpha,
        hatch,
        ..
    } = series
    else {
        return false;
    };

    let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return true;
    }
    let frame = *sink.frame();
    let eff_hatch = effective_hatch(*hatch, sink.axes().config.hatch);
    let style = PolarWedgeStyle {
        fill: *color,
        edgecolor: *edgecolor,
        edgewidth: sink.theme().patch_linewidth,
        alpha: *alpha,
        hatch: eff_hatch,
        is_quadmesh: false,
    };
    sink.begin_hatch(*color, *edgecolor, *alpha, eff_hatch);
    let r0 = frame.r_to_px(0.0).unwrap_or(0.0);
    for (i, &c) in hist.counts.iter().enumerate() {
        let Some(r1) = frame.r_to_px(c) else {
            continue;
        };
        let (r_in, r_out) = (r0.min(r1), r0.max(r1));
        let a0 = frame.screen_angle(hist.edges[i]);
        let a1 = frame.screen_angle(hist.edges[i + 1]);
        let (sa, sb) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
        sink.bar_wedge(
            PolarWedge {
                r_in_px: r_in,
                r_out_px: r_out,
                sa,
                sb,
                th: 0.5 * (hist.edges[i] + hist.edges[i + 1]),
                half_w: 0.5 * (hist.edges[i + 1] - hist.edges[i]).abs(),
                r0_data: 0.0,
                r1_data: c,
            },
            style,
        );
    }
    true
}

/// Lower `SeriesSpec::QuadMesh` in polar coordinates (CPU-direct only).
pub fn lower_polar_quadmesh<S: PolarSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    sink: &mut S,
) -> Result<bool, CoreError> {
    if !S::PROFILE.supports_quadmesh {
        return Ok(false);
    }
    let SeriesSpec::QuadMesh {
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
    } = series
    else {
        return Ok(false);
    };

    if *nrows == 0
        || *ncols == 0
        || x_edges.len() != *ncols + 1
        || y_edges.len() != *nrows + 1
        || z.len() != *nrows * *ncols
    {
        return Ok(true);
    }
    let cmap = sink.resolve_colormap(spec, colormap)?;
    let (lo, hi) = polar_resolve_vmin_vmax(z, *vmin, *vmax);
    let eff_a = alpha.clamp(0.0, 1.0);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.4);
    let frame = *sink.frame();

    for r in 0..*nrows {
        for c in 0..*ncols {
            let val = z[r * *ncols + c];
            if !val.is_finite() {
                continue;
            }
            let (Some(r0), Some(r1)) = (frame.r_to_px(y_edges[r]), frame.r_to_px(y_edges[r + 1]))
            else {
                continue;
            };
            let (r_in, r_out) = (r0.min(r1), r0.max(r1));
            let a0 = frame.screen_angle(x_edges[c]);
            let a1 = frame.screen_angle(x_edges[c + 1]);
            let (sa, sb) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
            let col = cmap.sample(sink.axes().config.color_norm.normalize(val, lo, hi));
            sink.bar_wedge(
                PolarWedge {
                    r_in_px: r_in,
                    r_out_px: r_out,
                    sa,
                    sb,
                    th: 0.5 * (x_edges[c] + x_edges[c + 1]),
                    half_w: 0.5 * (x_edges[c + 1] - x_edges[c]).abs(),
                    r0_data: y_edges[r].min(y_edges[r + 1]),
                    r1_data: y_edges[r].max(y_edges[r + 1]),
                },
                PolarWedgeStyle {
                    fill: col,
                    edgecolor: *edgecolor,
                    edgewidth: eff_lw,
                    alpha: eff_a,
                    hatch: HatchPattern::None,
                    is_quadmesh: true,
                },
            );
        }
    }
    Ok(true)
}
