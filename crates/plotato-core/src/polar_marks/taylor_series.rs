//! Shared Taylor diagram series lowering (`Line`, `Scatter`, `ErrorBar`) with analytic arc clipping.

use crate::{AxesSpec, CoreError, FigureSpec, SeriesSpec};
use plotato_style::{Color, Colormap, LineStyle, MarkerShape, Theme};

use super::contour_quiver::polar_resolve_vmin_vmax;
use super::taylor::{TaylorMapper, clip_segment_to_taylor, clip_segment_to_taylor_multi};

/// Parameters for emitting a single marker on a Taylor diagram.
#[derive(Clone, Copy, Debug)]
pub struct TaylorMarker {
    pub shape: MarkerShape,
    pub px: f64,
    pub py: f64,
    pub size: f64,
    pub fill: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
}

/// Backend sink for analytically-clipped Taylor diagram series lowering.
pub trait TaylorSink {
    /// Resolve a colormap by name.
    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError>;

    /// Stroke a polyline with `linestyle`, `linewidth`, `color`, and `alpha`.
    fn polyline(
        &mut self,
        pts: &[(f64, f64)],
        linewidth: f64,
        linestyle: LineStyle,
        color: Color,
        alpha: f32,
    );

    /// Stroke a single straight segment.
    fn segment(&mut self, a: (f64, f64), b: (f64, f64), linewidth: f64, color: Color, alpha: f32);

    /// Emit a single marker.
    fn marker(&mut self, m: TaylorMarker);
}

/// Lower a Taylor diagram `SeriesSpec` (`Line`, `Scatter`, `ErrorBar`) onto `sink`.
///
/// Returns `true` when the variant was handled.
pub fn try_lower_taylor_series(
    spec: &FigureSpec,
    ax: &AxesSpec,
    series: &SeriesSpec,
    tm: &TaylorMapper,
    theme: &Theme,
    sink: &mut impl TaylorSink,
) -> bool {
    let norm = &ax.config.color_norm;
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let eff_a = (color.a * *alpha).clamp(0.0, 1.0);
            if *linestyle != LineStyle::None && *linewidth > 0.0 && eff_a > 0.0 && n >= 2 {
                let mut run: Vec<(f64, f64)> = Vec::new();
                for i in 0..(n - 1) {
                    let (clipped_segs, count) = clip_segment_to_taylor_multi(
                        (x[i], y[i]),
                        (x[i + 1], y[i + 1]),
                        tm.smax,
                        tm.quadrant,
                    );
                    let mut any_hit = false;
                    for (c0, c1) in clipped_segs.into_iter().take(count).flatten() {
                        if let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                        {
                            any_hit = true;
                            if run.is_empty() {
                                run.push(p0);
                            } else if let Some(&last) = run.last()
                                && (last.0 - p0.0).hypot(last.1 - p0.1) > 1e-3
                            {
                                if run.len() >= 2 {
                                    sink.polyline(&run, *linewidth, *linestyle, *color, *alpha);
                                }
                                run.clear();
                                run.push(p0);
                            }
                            run.push(p1);
                        }
                    }
                    if !any_hit {
                        if run.len() >= 2 {
                            sink.polyline(&run, *linewidth, *linestyle, *color, *alpha);
                        }
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    sink.polyline(&run, *linewidth, *linestyle, *color, *alpha);
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let m_fill = markerfacecolor.unwrap_or(*color);
                let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
                let m_ew = match (m_edge, *markeredgewidth) {
                    (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
                    (Some(_), _) => theme.patch_linewidth.max(0.8),
                    (None, _) => 0.0,
                };
                for i in 0..n {
                    if tm.contains_data(x[i], y[i])
                        && let Some((px, py)) = tm.map_xy(x[i], y[i])
                    {
                        sink.marker(TaylorMarker {
                            shape: *marker,
                            px,
                            py,
                            size: *markersize,
                            fill: m_fill,
                            edgecolor: m_edge,
                            edgewidth: m_ew,
                            alpha: *alpha,
                        });
                    }
                }
            }
            true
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
            if *marker == MarkerShape::None {
                return true;
            }
            let n = x.len().min(y.len());
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                if let Ok(cmap) = sink
                    .resolve_colormap(spec, colormap.as_deref().unwrap_or(&theme.cmap_sequential))
                {
                    let (lo, hi) = polar_resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                }
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            for i in 0..n {
                if !tm.contains_data(x[i], y[i]) {
                    continue;
                }
                let Some((px, py)) = tm.map_xy(x[i], y[i]) else {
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
                    cmap.sample(norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                sink.marker(TaylorMarker {
                    shape: *marker,
                    px,
                    py,
                    size: area.sqrt(),
                    fill: pt_col,
                    edgecolor: *edgecolor,
                    edgewidth: *edgewidth,
                    alpha: *alpha,
                });
            }
            true
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            color,
            linewidth,
            capsize,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let eff_a = (color.a * *alpha).clamp(0.0, 1.0);
            let lw = linewidth.max(0.8);
            if *linewidth > 0.0 && eff_a > 0.0 && n >= 2 {
                let mut run: Vec<(f64, f64)> = Vec::new();
                for i in 0..(n - 1) {
                    if let Some((c0, c1)) = clip_segment_to_taylor(
                        (x[i], y[i]),
                        (x[i + 1], y[i + 1]),
                        tm.smax,
                        tm.quadrant,
                    ) && let (Some(p0), Some(p1)) =
                        (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                    {
                        if run.is_empty() {
                            run.push(p0);
                        }
                        run.push(p1);
                    } else if run.len() >= 2 {
                        sink.polyline(&run, *linewidth, LineStyle::Solid, *color, *alpha);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    sink.polyline(&run, *linewidth, LineStyle::Solid, *color, *alpha);
                }
            }
            for i in 0..n {
                if let Some(xe) = xerr
                    && let Some(&err) = xe.get(i)
                    && err.is_finite()
                    && err >= 0.0
                    && let Some((c0, c1)) = clip_segment_to_taylor(
                        (x[i] - err, y[i]),
                        (x[i] + err, y[i]),
                        tm.smax,
                        tm.quadrant,
                    )
                    && let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                {
                    sink.segment(p0, p1, lw, *color, *alpha);
                    if *capsize > 0.0 {
                        sink.segment(
                            (p0.0, p0.1 - capsize),
                            (p0.0, p0.1 + capsize),
                            lw,
                            *color,
                            *alpha,
                        );
                        sink.segment(
                            (p1.0, p1.1 - capsize),
                            (p1.0, p1.1 + capsize),
                            lw,
                            *color,
                            *alpha,
                        );
                    }
                }
                if let Some(ye) = yerr
                    && let Some(&err) = ye.get(i)
                    && err.is_finite()
                    && err >= 0.0
                    && let Some((c0, c1)) = clip_segment_to_taylor(
                        (x[i], y[i] - err),
                        (x[i], y[i] + err),
                        tm.smax,
                        tm.quadrant,
                    )
                    && let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                {
                    sink.segment(p0, p1, lw, *color, *alpha);
                    if *capsize > 0.0 {
                        sink.segment(
                            (p0.0 - capsize, p0.1),
                            (p0.0 + capsize, p0.1),
                            lw,
                            *color,
                            *alpha,
                        );
                        sink.segment(
                            (p1.0 - capsize, p1.1),
                            (p1.0 + capsize, p1.1),
                            lw,
                            *color,
                            *alpha,
                        );
                    }
                }
                if *marker != MarkerShape::None
                    && *markersize > 0.0
                    && tm.contains_data(x[i], y[i])
                    && let Some((px, py)) = tm.map_xy(x[i], y[i])
                {
                    sink.marker(TaylorMarker {
                        shape: *marker,
                        px,
                        py,
                        size: *markersize,
                        fill: *color,
                        edgecolor: None,
                        edgewidth: 0.0,
                        alpha: *alpha,
                    });
                }
            }
            true
        }
        _ => false,
    }
}
