//! Shared 2D Cartesian bar, histogram, and fill-between lowering.

use super::{MarkSink, ShapeStyle, rect_from_corners};
use crate::compute_histogram;
use plotato_style::{Color, HatchPattern, Theme};

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Bar`.
pub struct BarMark<'a> {
    pub positions: &'a [f64],
    pub heights: &'a [f64],
    pub bottoms: Option<&'a [f64]>,
    pub width: f64,
    pub horizontal: bool,
    pub color: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
    pub hatch: HatchPattern,
}

/// Lower a Cartesian bar series into `k`.
pub fn lower_bar<K: MarkSink>(m: &BarMark<'_>, k: &mut K) {
    let n = m.positions.len().min(m.heights.len());
    if n == 0 {
        return;
    }
    let half_w = 0.5 * m.width.abs();
    let style = ShapeStyle::new(
        m.color,
        m.edgecolor.map(|ec| (ec, m.edgewidth)),
        m.alpha,
        m.hatch,
    );
    k.begin_hatch(m.color, m.edgecolor, m.alpha, m.hatch);

    for i in 0..n {
        let pos = m.positions[i];
        let h = m.heights[i];
        let b = m.bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }
        let corners = if !m.horizontal {
            (
                k.map_x(pos - half_w),
                k.map_baseline_y(b),
                k.map_x(pos + half_w),
                k.map_y(b + h),
            )
        } else {
            (
                k.map_baseline_x(b),
                k.map_y(pos - half_w),
                k.map_x(b + h),
                k.map_y(pos + half_w),
            )
        };
        if let (Some(cx0), Some(cy0), Some(cx1), Some(cy1)) = corners {
            k.hatched_rect(rect_from_corners((cx0, cy0), (cx1, cy1)), style);
        }
    }
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Histogram`.
pub struct HistogramMark<'a> {
    pub values: &'a [f64],
    pub bins: usize,
    pub range: Option<(f64, f64)>,
    pub density: bool,
    pub cumulative: bool,
    pub horizontal: bool,
    pub color: Color,
    pub edgecolor: Option<Color>,
    pub alpha: f32,
    pub hatch: HatchPattern,
}

/// Lower a Cartesian histogram series into `k`.
pub fn lower_histogram<K: MarkSink>(m: &HistogramMark<'_>, theme: &Theme, k: &mut K) {
    let hist = compute_histogram(m.values, m.bins, m.range, m.density, m.cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let edgewidth = theme.patch_linewidth;
    let style = ShapeStyle::new(
        m.color,
        m.edgecolor.map(|ec| (ec, edgewidth)),
        m.alpha,
        m.hatch,
    );
    k.begin_hatch(m.color, m.edgecolor, m.alpha, m.hatch);

    for (i, &c) in hist.counts.iter().enumerate() {
        if !c.is_finite() || (K::PROFILE.skip_zero_hist_bins && c == 0.0) {
            continue;
        }
        let e0 = hist.edges[i];
        let e1 = hist.edges[i + 1];
        if !e0.is_finite() || !e1.is_finite() {
            continue;
        }
        let corners = if !m.horizontal {
            (k.map_x(e0), k.map_baseline_y(0.0), k.map_x(e1), k.map_y(c))
        } else {
            (k.map_baseline_x(0.0), k.map_y(e0), k.map_x(c), k.map_y(e1))
        };
        if let (Some(cx0), Some(cy0), Some(cx1), Some(cy1)) = corners {
            k.hatched_rect(rect_from_corners((cx0, cy0), (cx1, cy1)), style);
        }
    }
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::FillBetween`.
pub struct FillBetweenMark<'a> {
    pub x: &'a [f64],
    pub y1: &'a [f64],
    pub y2: &'a [f64],
    pub color: Color,
    pub alpha: f32,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub hatch: HatchPattern,
}

/// Lower a Cartesian fill-between band series into `k`.
pub fn lower_fill_between<K: MarkSink>(m: &FillBetweenMark<'_>, k: &mut K) {
    let n = m.x.len().min(m.y1.len()).min(m.y2.len());
    if n < 2 {
        return;
    }
    let style = ShapeStyle::new(
        m.color,
        m.edgecolor.map(|ec| (ec, m.edgewidth)),
        m.alpha,
        m.hatch,
    );
    k.begin_hatch(m.color, m.edgecolor, m.alpha, m.hatch);

    let mut top: Vec<(K::S, K::S)> = Vec::new();
    let mut bot: Vec<(K::S, K::S)> = Vec::new();

    for i in 0..n {
        if let (Some(p1), Some(p2)) = (k.map(m.x[i], m.y1[i]), k.map(m.x[i], m.y2[i])) {
            top.push(p1);
            bot.push(p2);
        } else {
            if top.len() >= 2 {
                k.band(&top, &bot, style);
            }
            top.clear();
            bot.clear();
        }
    }
    if top.len() >= 2 {
        k.band(&top, &bot, style);
    }
}
