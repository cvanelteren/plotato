//! Shared 2D Cartesian distribution series lowering (`BoxPlot` and `ViolinPlot`).

use super::{Ink, MarkSink, Role, Scalar, ShapeStyle, rect_from_corners};
use crate::{BoxGroupData, ViolinGroupData, ViolinSide, compute_box_stats, compute_violin_stats};
use plotato_style::{Color, HatchPattern, MarkerShape, Theme};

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

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::ViolinPlot`.
pub struct ViolinPlotMark<'a> {
    pub groups: &'a [ViolinGroupData],
    pub positions: &'a [f64],
    pub width: f64,
    pub horizontal: bool,
    pub side: ViolinSide,
    pub show_box: bool,
    pub show_median: bool,
    pub color: Color,
    pub edgecolor: Color,
    pub alpha: f32,
    pub axes_hatch: HatchPattern,
}

/// Lower a Cartesian violin-plot series into `k`.
pub fn lower_violinplot<K: MarkSink>(m: &ViolinPlotMark<'_>, theme: &Theme, k: &mut K) {
    let p = K::PROFILE;
    if m.groups.is_empty() {
        return;
    }
    let hw = 0.5 * m.width.abs();
    let stroke_w = theme.patch_linewidth.max(p.box_lw_floor);
    let hatch = if p.violin_apply_axes_hatch {
        m.axes_hatch
    } else {
        HatchPattern::None
    };
    let median_size = (theme.marker_size * p.violin_median_size.0).max(p.violin_median_size.1);
    let body_style = ShapeStyle::new(m.color, Some((m.edgecolor, stroke_w)), m.alpha, hatch);
    let iqr_style = ShapeStyle::new(m.edgecolor, None, m.alpha, HatchPattern::None);
    let whisker_ink = Ink {
        color: m.edgecolor,
        alpha: m.alpha,
        width_pt: stroke_w,
    };

    for (i, group) in m.groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = m.positions.get(i).copied().unwrap_or(i as f64);
        if p.skip_nonfinite_pos && !pos.is_finite() {
            continue;
        }
        let stats = compute_violin_stats(&group.values, 64);
        if stats.grid.is_empty() || stats.grid.len() != stats.density.len() {
            continue;
        }
        let max_d = stats.density.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 0.0 || !max_d.is_finite() {
            continue;
        }

        let map_pv = |k: &K, c: f64, v: f64| {
            if m.horizontal {
                k.map(v, c)
            } else {
                k.map(c, v)
            }
        };

        let mut pairs = Vec::with_capacity(stats.grid.len());
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()) {
            let off_lo = match m.side {
                ViolinSide::High => 0.0,
                ViolinSide::Both | ViolinSide::Low => (d / max_d) * hw,
            };
            let off_hi = match m.side {
                ViolinSide::Low => 0.0,
                ViolinSide::Both | ViolinSide::High => (d / max_d) * hw,
            };
            pairs.push((map_pv(k, pos - off_lo, g), map_pv(k, pos + off_hi, g)));
        }
        k.violin_body(&pairs, body_style);

        let bs = &stats.box_stats;
        let inner_hw = hw * p.violin_inner_hw_ratio;
        let (box_lo, box_hi, center_pos) = match m.side {
            ViolinSide::Both => (pos - inner_hw, pos + inner_hw, pos),
            ViolinSide::Low => (pos - inner_hw, pos, pos - 0.5 * inner_hw),
            ViolinSide::High => (pos, pos + inner_hw, pos + 0.5 * inner_hw),
        };
        if m.show_box {
            if let (Some(a), Some(b)) = (
                map_pv(k, center_pos, bs.min_whisker),
                map_pv(k, center_pos, bs.max_whisker),
            ) {
                k.segment(Role::Round, a, b, whisker_ink);
            }
            if let (Some(a), Some(b)) = (map_pv(k, box_lo, bs.q1), map_pv(k, box_hi, bs.q3)) {
                let mut r = rect_from_corners(a, b);
                let min_bar = k.len(p.violin_iqr_min_pt);
                if p.violin_iqr_center_narrow {
                    if !m.horizontal && r[2] < min_bar {
                        let cx = r[0] + r[2].half();
                        r[2] = min_bar;
                        r[0] = cx - r[2].half();
                    } else if m.horizontal && r[3] < min_bar {
                        let cy = r[1] + r[3].half();
                        r[3] = min_bar;
                        r[1] = cy - r[3].half();
                    }
                } else {
                    r[2] = r[2].max_of(min_bar);
                    r[3] = r[3].max_of(min_bar);
                }
                k.hatched_rect(r, iqr_style);
            }
        }
        if m.show_median
            && let Some(c) = map_pv(k, center_pos, bs.median)
        {
            k.marker(
                MarkerShape::Circle,
                c,
                median_size,
                Color::WHITE,
                Some((m.edgecolor, stroke_w)),
                m.alpha,
            );
        }
    }
}
