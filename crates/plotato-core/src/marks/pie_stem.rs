//! Shared 2D Cartesian lowering for `Stem` and `Pie`.

use std::f64::consts::TAU;

use super::{Ink, MarkSink, PieDialect, Role, Scalar, StemDialect};
use plotato_style::{Color, FontWeight, MarkerShape, TextAlign, Theme};

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Stem`.
pub struct StemMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub baseline: f64,
    pub line_color: Color,
    pub marker_color: Color,
    pub linewidth: f64,
    pub markersize: f64,
    pub alpha: f32,
}

/// Lower a Cartesian `Stem` series into `k`.
pub fn lower_stem<K: MarkSink>(m: &StemMark<'_>, theme: &Theme, k: &mut K) {
    let n = m.x.len().min(m.y.len());
    if n == 0 {
        return;
    }
    match K::PROFILE.stem_dialect {
        StemDialect::Svg => {
            let lw = m.linewidth.max(0.5);
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for i in 0..n {
                if m.x[i].is_finite() && m.y[i].is_finite() {
                    min_x = min_x.min(m.x[i]);
                    max_x = max_x.max(m.x[i]);
                }
            }
            if min_x.is_finite()
                && max_x.is_finite()
                && m.baseline.is_finite()
                && let (Some((bx0, by0)), Some((bx1, _))) =
                    (k.map(min_x, m.baseline), k.map(max_x, m.baseline))
            {
                let (x_start, x_end) = if (bx1 - bx0).abs_of().to_f64() < 1.0 {
                    (k.axis_x(0.0), k.axis_x(1.0))
                } else {
                    (bx0, bx1)
                };
                let line_alpha = (m.line_color.a * m.alpha).clamp(0.0, 1.0);
                k.segment(
                    Role::Round,
                    (x_start, by0),
                    (x_end, by0),
                    Ink {
                        color: m.line_color.with_alpha(1.0),
                        alpha: (line_alpha * 0.75).clamp(0.0, 1.0),
                        width_pt: (lw * 0.85).max(0.5),
                    },
                );
            }
            for i in 0..n {
                let Some(pt) = k.map(m.x[i], m.y[i]) else {
                    continue;
                };
                let Some(bp) = k.map(m.x[i], m.baseline) else {
                    continue;
                };
                k.segment(
                    Role::Round,
                    bp,
                    pt,
                    Ink {
                        color: m.line_color,
                        alpha: m.alpha,
                        width_pt: lw,
                    },
                );
                if m.markersize > 0.0 {
                    k.marker(
                        MarkerShape::Circle,
                        pt,
                        m.markersize,
                        m.marker_color,
                        None,
                        m.alpha,
                    );
                }
            }
        }
        StemDialect::Pdf => {
            let lw = m.linewidth.max(0.4);
            if m.baseline.is_finite() {
                let mut xmin = f64::INFINITY;
                let mut xmax = f64::NEG_INFINITY;
                for &xi in &m.x[..n] {
                    if xi.is_finite() {
                        xmin = xmin.min(xi);
                        xmax = xmax.max(xi);
                    }
                }
                if xmin.is_finite() && xmax.is_finite() {
                    let base_ink = Ink {
                        color: theme.axes_edgecolor.with_alpha(0.65),
                        alpha: m.alpha,
                        width_pt: (lw * 0.85).max(0.5),
                    };
                    if (xmax - xmin).abs() < 1e-12 {
                        if let Some(by) = k.map_y(m.baseline) {
                            k.segment(
                                Role::Plain,
                                (k.axis_x(0.0), by),
                                (k.axis_x(1.0), by),
                                base_ink,
                            );
                        }
                    } else if let (Some(b0), Some(b1)) =
                        (k.map(xmin, m.baseline), k.map(xmax, m.baseline))
                    {
                        k.segment(Role::Plain, b0, b1, base_ink);
                    }
                }
            }
            let base_val = if m.baseline.is_finite() {
                m.baseline
            } else {
                0.0
            };
            for i in 0..n {
                let (Some(p0), Some(p1)) = (k.map(m.x[i], base_val), k.map(m.x[i], m.y[i])) else {
                    continue;
                };
                k.segment(
                    Role::Round,
                    p0,
                    p1,
                    Ink {
                        color: m.line_color,
                        alpha: m.alpha,
                        width_pt: lw,
                    },
                );
                if m.markersize > 0.0 {
                    k.marker(
                        MarkerShape::Circle,
                        p1,
                        m.markersize,
                        m.marker_color,
                        None,
                        m.alpha,
                    );
                }
            }
        }
        StemDialect::Wgpu => {
            let lw = if m.linewidth.is_finite() && m.linewidth > 0.0 {
                m.linewidth
            } else {
                1.0
            };
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for i in 0..n {
                if m.x[i].is_finite() && m.y[i].is_finite() {
                    min_x = min_x.min(m.x[i]);
                    max_x = max_x.max(m.x[i]);
                    if let (Some(bp), Some(pt)) = (k.map(m.x[i], m.baseline), k.map(m.x[i], m.y[i]))
                    {
                        k.segment(
                            Role::Plain,
                            bp,
                            pt,
                            Ink {
                                color: m.line_color,
                                alpha: m.alpha,
                                width_pt: lw,
                            },
                        );
                    }
                }
            }
            if min_x.is_finite()
                && max_x.is_finite()
                && let (Some(b0), Some(b1)) = (k.map(min_x, m.baseline), k.map(max_x, m.baseline))
            {
                k.segment(
                    Role::Plain,
                    b0,
                    b1,
                    Ink {
                        color: m.line_color,
                        alpha: m.alpha * 0.75,
                        width_pt: (lw * 0.85).max(0.6),
                    },
                );
            }
            if m.markersize > 0.0
                && !k.try_stem_markers_fast(
                    &m.x[..n],
                    &m.y[..n],
                    m.markersize,
                    m.marker_color,
                    m.alpha,
                )
            {
                for i in 0..n {
                    if let Some(pt) = k.map(m.x[i], m.y[i]) {
                        k.marker(
                            MarkerShape::Circle,
                            pt,
                            m.markersize,
                            m.marker_color,
                            None,
                            m.alpha,
                        );
                    }
                }
            }
        }
    }
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Pie`.
pub struct PieMark<'a> {
    pub values: &'a [f64],
    pub labels: &'a [String],
    pub colors: &'a [Color],
    pub explode: &'a [f64],
    pub start_angle_deg: f64,
    pub show_pct: bool,
    pub alpha: f32,
}

/// Lower a Cartesian `Pie` series into `k`.
pub fn lower_pie<K: MarkSink>(m: &PieMark<'_>, theme: &Theme, k: &mut K) {
    let total: f64 = m
        .values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return;
    }

    let dialect = K::PROFILE.pie_dialect;
    let pb = k.plot_box_pt();
    let (cx, cy, radius) = match dialect {
        PieDialect::Svg => {
            let min_dim = pb[2].min(pb[3]);
            if min_dim <= 2.0 {
                return;
            }
            let has_labels = m.labels.iter().any(|l| !l.trim().is_empty());
            let max_explode = m
                .explode
                .iter()
                .copied()
                .filter(|e| e.is_finite() && *e > 0.0)
                .fold(0.0_f64, f64::max);
            let r = (if has_labels {
                min_dim * 0.34
            } else {
                min_dim * 0.42
            }) / (1.0 + max_explode * 0.5).max(1.0);
            (pb[0] + 0.5 * pb[2], pb[1] + 0.5 * pb[3], r)
        }
        PieDialect::Pdf => {
            let max_explode = m
                .explode
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(0.0_f64, f64::max);
            let has_labels = m.labels.iter().any(|l| !l.trim().is_empty());
            let base_scale = if has_labels { 0.31 } else { 0.42 };
            let r = pb[2].min(pb[3]) * base_scale / (1.0 + max_explode).max(1.0);
            if r <= 1.0 {
                return;
            }
            (pb[0] + 0.5 * pb[2], pb[1] + 0.5 * pb[3], r)
        }
        PieDialect::Wgpu => {
            let Some((cx, cy)) = k.map_pt(0.0, 0.0) else {
                return;
            };
            let (Some(x0), Some(x1), Some(y0), Some(y1)) =
                (k.map_x(0.0), k.map_x(1.0), k.map_y(0.0), k.map_y(1.0))
            else {
                return;
            };
            let r = (x1.to_f64() - x0.to_f64())
                .abs()
                .min((y1.to_f64() - y0.to_f64()).abs());
            if !r.is_finite() || r <= 1.0 {
                return;
            }
            (cx, cy, r)
        }
    };

    let multi_slice = m.values.len() > 1;
    let a_mul = m.alpha.clamp(0.0, 1.0);
    let mut cur_deg = if m.start_angle_deg.is_finite() {
        m.start_angle_deg
    } else {
        0.0
    };
    let mut cur_rad = match dialect {
        PieDialect::Pdf => m.start_angle_deg.to_radians(),
        _ => cur_deg.to_radians(),
    };

    for (i, &val) in m.values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let (a0, a1, amid, full) = match dialect {
            PieDialect::Svg => {
                let sweep_deg = frac * 360.0;
                let a0 = cur_deg.to_radians();
                let a1 = (cur_deg + sweep_deg).to_radians();
                let amid = (cur_deg + 0.5 * sweep_deg).to_radians();
                cur_deg += sweep_deg;
                (a0, a1, amid, sweep_deg >= 359.999)
            }
            PieDialect::Pdf => {
                let sweep = frac * TAU;
                let a0 = cur_rad;
                let a1 = cur_rad + sweep;
                cur_rad = a1;
                (a0, a1, 0.5 * (a0 + a1), frac >= 0.999_999)
            }
            PieDialect::Wgpu => {
                let sweep = frac * TAU;
                let a0 = cur_rad;
                let a1 = cur_rad + sweep;
                let amid = a0 + 0.5 * sweep;
                cur_rad = a1;
                (a0, a1, amid, false)
            }
        };

        let exp = match dialect {
            PieDialect::Wgpu => m
                .explode
                .get(i)
                .copied()
                .filter(|e| e.is_finite())
                .unwrap_or(0.0),
            _ => m
                .explode
                .get(i)
                .copied()
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(0.0),
        };
        let (mid_sin, mid_cos) = amid.sin_cos();
        let wcx = cx + exp * radius * mid_cos;
        let wcy = cy - exp * radius * mid_sin;

        let col = m
            .colors
            .get(i)
            .copied()
            .unwrap_or_else(|| theme.cycle.color_at(i));

        k.pie_wedge((wcx, wcy), radius, a0, a1, full, col, m.alpha, multi_slice);

        if m.show_pct && frac >= 0.02 {
            let pct_str = format!("{:.1}%", frac * 100.0);
            let (r_pct, fs, weight, txt_col) = match dialect {
                PieDialect::Svg => (
                    0.62 * radius,
                    theme.tick_label_size,
                    FontWeight::Medium,
                    col.contrasting_text_color(),
                ),
                PieDialect::Pdf => {
                    let rp = if full { 0.0 } else { 0.62 * radius };
                    let lum = 0.299 * col.r + 0.587 * col.g + 0.114 * col.b;
                    let tc = if lum < 0.55 {
                        Color::WHITE.with_alpha(a_mul)
                    } else {
                        theme.label_color.with_alpha(a_mul)
                    };
                    (
                        rp,
                        (theme.font_size * 0.88).max(6.0),
                        FontWeight::Medium,
                        tc,
                    )
                }
                PieDialect::Wgpu => {
                    let lum = 0.2126 * col.r + 0.7152 * col.g + 0.0722 * col.b;
                    let tc = if lum < 0.45 {
                        Color::WHITE
                    } else {
                        theme.label_color
                    };
                    (0.62 * radius, theme.tick_label_size, FontWeight::Normal, tc)
                }
            };
            k.label(
                &pct_str,
                wcx + r_pct * mid_cos,
                wcy - r_pct * mid_sin,
                fs,
                weight,
                txt_col,
                TextAlign::Center,
            );
        }

        let lbl = match dialect {
            PieDialect::Wgpu => m
                .labels
                .get(i)
                .map(String::as_str)
                .filter(|s| !s.is_empty()),
            _ => m.labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()),
        };
        if let Some(lbl) = lbl {
            let (r_lbl, cos_thresh, fs) = match dialect {
                PieDialect::Svg => (1.14 * radius, 0.2, theme.tick_label_size),
                PieDialect::Pdf => (1.14 * radius, 0.15, theme.font_size),
                PieDialect::Wgpu => (1.12 * radius, 0.2, theme.tick_label_size),
            };
            let align = if mid_cos > cos_thresh {
                TextAlign::Left
            } else if mid_cos < -cos_thresh {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            k.label(
                lbl,
                wcx + r_lbl * mid_cos,
                wcy - r_lbl * mid_sin,
                fs,
                FontWeight::Normal,
                theme.label_color,
                align,
            );
        }
    }
}
