//! Shared 2D Cartesian `ErrorBar` lowering.

use super::{Ink, MarkSink, Role};
use plotato_style::{Color, MarkerShape};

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
