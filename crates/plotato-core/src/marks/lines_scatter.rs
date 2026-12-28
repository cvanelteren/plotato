//! Shared 2D Cartesian lowering for `Line` and `Scatter`.

use std::borrow::Cow;

use super::meshes::resolve_vmin_vmax;
use super::{MarkSink, Scalar};
use crate::{ColorNorm, CoreError, FigureSpec, StepMode};
use plotato_style::{Color, Colormap, LineCap, LineStyle, MarkerShape, Theme};

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Line`.
pub struct LineMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub color: Color,
    pub linewidth: f64,
    pub linestyle: LineStyle,
    pub dash_pattern: Option<&'a [f64]>,
    pub dash_offset: Option<f64>,
    pub capstyle: Option<LineCap>,
    pub marker: MarkerShape,
    pub markersize: f64,
    pub markerfacecolor: Option<Color>,
    pub markeredgecolor: Option<Color>,
    pub markeredgewidth: Option<f64>,
    pub alpha: f32,
    pub step: StepMode,
}

/// Expand a finite point sequence according to `mode`, borrowing without allocation when
/// `mode == StepMode::None` or `pts.len() < 2`.
pub fn expand_step<'a>(pts: &'a [[f64; 2]], mode: StepMode) -> Cow<'a, [[f64; 2]]> {
    if pts.len() < 2 || mode == StepMode::None {
        return Cow::Borrowed(pts);
    }
    let cap = match mode {
        StepMode::Mid => pts.len() * 3 - 2,
        _ => pts.len() * 2 - 1,
    };
    let mut out = Vec::with_capacity(cap);
    out.push(pts[0]);
    for w in pts.windows(2) {
        let a = w[0];
        let b = w[1];
        match mode {
            StepMode::None => {}
            StepMode::Pre => out.push([a[0], b[1]]),
            StepMode::Post => out.push([b[0], a[1]]),
            StepMode::Mid => {
                let mx = 0.5 * (a[0] + b[0]);
                out.push([mx, a[1]]);
                out.push([mx, b[1]]);
            }
        }
        out.push(b);
    }
    Cow::Owned(out)
}

/// Lower a Cartesian `Line` series into `k`.
pub fn lower_line<K: MarkSink>(m: &LineMark<'_>, theme: &Theme, k: &mut K) {
    let n = m.x.len().min(m.y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (m.color.a * m.alpha).clamp(0.0, 1.0);
    let has_custom_dash = m
        .dash_pattern
        .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    let draw_line =
        (m.linestyle != LineStyle::None || has_custom_dash) && m.linewidth > 0.0 && eff_alpha > 0.0;
    let draw_markers = m.marker != MarkerShape::None && m.markersize > 0.0;
    if !draw_line && !draw_markers {
        return;
    }

    if draw_line && !k.try_line_stroke_fast(m) {
        let mut runs: Vec<Vec<(K::S, K::S)>> = Vec::with_capacity(1);
        let init_cap = match m.step {
            StepMode::None => n,
            StepMode::Pre | StepMode::Post => n.saturating_mul(2),
            StepMode::Mid => n.saturating_mul(3),
        };
        let mut run: Vec<(K::S, K::S)> = Vec::with_capacity(init_cap);
        match m.step {
            StepMode::None => {
                for (&xv, &yv) in m.x[..n].iter().zip(m.y[..n].iter()) {
                    if let Some(pt) = k.map(xv, yv) {
                        run.push(pt);
                    } else if !run.is_empty() {
                        runs.push(std::mem::take(&mut run));
                    }
                }
            }
            step => {
                for (&xv, &yv) in m.x[..n].iter().zip(m.y[..n].iter()) {
                    if let Some((px, py)) = k.map(xv, yv) {
                        if let Some(&(ax, ay)) = run.last() {
                            match step {
                                StepMode::None => run.push((px, py)),
                                StepMode::Pre => {
                                    run.push((ax, py));
                                    run.push((px, py));
                                }
                                StepMode::Post => {
                                    run.push((px, ay));
                                    run.push((px, py));
                                }
                                StepMode::Mid => {
                                    let mx = (ax + px).half();
                                    run.push((mx, ay));
                                    run.push((mx, py));
                                    run.push((px, py));
                                }
                            }
                        } else {
                            run.push((px, py));
                        }
                    } else if !run.is_empty() {
                        runs.push(std::mem::take(&mut run));
                    }
                }
            }
        }
        if !run.is_empty() {
            runs.push(run);
        }
        if !runs.is_empty() {
            k.styled_polyline_runs(&runs, m);
        }
    }

    if draw_markers {
        let mfc = m.markerfacecolor.unwrap_or(m.color);
        let mec = if K::PROFILE.line_marker_edge_filter_alpha {
            m.markeredgecolor.filter(|ec| ec.a > 0.0)
        } else {
            m.markeredgecolor
        };
        let default_ew = if K::PROFILE.line_marker_ew_uses_patch_lw {
            theme.patch_linewidth.max(0.8)
        } else {
            0.8
        };
        let mew = match (mec, m.markeredgewidth) {
            (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
            (Some(_), _) => default_ew,
            (None, Some(w))
                if !K::PROFILE.line_marker_ew_uses_patch_lw && w.is_finite() && w >= 0.0 =>
            {
                w
            }
            (None, _) => 0.0,
        };
        if !k.try_line_markers_fast(m, mfc, mec, mew) {
            let edge = mec.map(|ec| (ec, mew));
            for i in 0..n {
                if let Some(c) = k.map(m.x[i], m.y[i]) {
                    k.marker(m.marker, c, m.markersize, mfc, edge, m.alpha);
                }
            }
        }
    }
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Scatter`.
pub struct ScatterMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub sizes: &'a [f64],
    pub color: Color,
    pub c_values: Option<&'a [f64]>,
    pub colormap: Option<&'a str>,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub marker: MarkerShape,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
}

/// Pre-resolved colormap and default marker area for scatter fast paths.
pub struct ScatterResolved {
    pub cmap: Option<(Colormap, f64, f64)>,
    pub default_area: f64,
}

/// Lower a Cartesian `Scatter` series into `k`.
pub fn lower_scatter<K: MarkSink>(
    m: &ScatterMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    theme: &Theme,
    k: &mut K,
) -> Result<(), CoreError> {
    if m.marker == MarkerShape::None {
        return Ok(());
    }
    let n = m.x.len().min(m.y.len());
    if n == 0 {
        return Ok(());
    }

    let cmap = if let Some(cv) = m.c_values {
        let cmap_name = m.colormap.unwrap_or(&theme.cmap_sequential);
        let cm = k.resolve_colormap(spec, cmap_name)?;
        let (lo, hi) = resolve_vmin_vmax(cv, m.vmin, m.vmax);
        Some((cm, lo, hi))
    } else {
        None
    };
    let default_area = theme.marker_size * theme.marker_size;
    let resolved = ScatterResolved { cmap, default_area };

    if k.try_scatter_fast(m, &resolved, color_norm) {
        return Ok(());
    }

    let edge = m.edgecolor.map(|ec| (ec, m.edgewidth));
    let uniform_diam = if m.sizes.is_empty() {
        Some(default_area)
    } else if m.sizes.len() == 1 {
        Some(m.sizes[0])
    } else {
        None
    }
    .map(|area| (area.is_finite() && area > 0.0).then(|| area.sqrt()));

    if let Some(diam_opt) = uniform_diam {
        let Some(diam) = diam_opt else {
            return Ok(());
        };
        if let (Some(cv), Some((cm, lo, hi))) = (m.c_values, resolved.cmap.as_ref()) {
            for (i, (&xv, &yv)) in m.x[..n].iter().zip(m.y[..n].iter()).enumerate() {
                let Some(c) = k.map(xv, yv) else {
                    continue;
                };
                let v = cv.get(i).copied().unwrap_or(f64::NAN);
                if !v.is_finite() {
                    continue;
                }
                let pt_color = cm.sample(color_norm.normalize(v, *lo, *hi));
                k.marker(m.marker, c, diam, pt_color, edge, m.alpha);
            }
        } else {
            for (&xv, &yv) in m.x[..n].iter().zip(m.y[..n].iter()) {
                if let Some(c) = k.map(xv, yv) {
                    k.marker(m.marker, c, diam, m.color, edge, m.alpha);
                }
            }
        }
        return Ok(());
    }

    for i in 0..n {
        let Some(c) = k.map(m.x[i], m.y[i]) else {
            continue;
        };
        let area = m.sizes.get(i).copied().unwrap_or(default_area);
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let diam = area.sqrt();
        let pt_color = if let (Some(cv), Some((cm, lo, hi))) = (m.c_values, resolved.cmap.as_ref())
        {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cm.sample(color_norm.normalize(v, *lo, *hi))
        } else {
            m.color
        };
        k.marker(m.marker, c, diam, pt_color, edge, m.alpha);
    }
    Ok(())
}
