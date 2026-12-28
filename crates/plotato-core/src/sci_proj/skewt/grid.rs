use crate::scale::ScaleKind;
use crate::sci_proj::{
    StrokeSpec, fmt_compact_num, make_annotation, positive_or, push_line, theme_color,
};
use crate::spec::AxesSpec;
use crate::ternary::is_dark_theme;
use plotato_style::{Color, FontWeight, LineStyle, SpineVisibility, TextAlign, TextVAlign, Theme};

use super::config::{
    logspace_pressures, sanitize_pressure_bounds, sanitize_skew_params, sanitize_tlim,
};
use super::{
    KELVIN_OFFSET, P0_HPA, SkewTConfig, dry_adiabat_temp_c, mixing_ratio_temp_c,
    moist_adiabat_profile, skew_x,
};

/// Clip a polyline of `(x, p_hpa)` samples against `x in [x_min, x_max]` using linear
/// interpolation in `(x, ln p)` space, returning contiguous visible sub-polylines.
pub(super) fn clip_curve_to_x_bounds(
    pts: &[(f64, f64)],
    x_min: f64,
    x_max: f64,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut segments: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut cur_x: Vec<f64> = Vec::new();
    let mut cur_y: Vec<f64> = Vec::new();

    let flush = |segs: &mut Vec<(Vec<f64>, Vec<f64>)>, xs: &mut Vec<f64>, ys: &mut Vec<f64>| {
        if xs.len() >= 2 {
            segs.push((std::mem::take(xs), std::mem::take(ys)));
        } else {
            xs.clear();
            ys.clear();
        }
    };

    for win in pts.windows(2) {
        let (x0, p0) = win[0];
        let (x1, p1) = win[1];
        if !x0.is_finite()
            || !x1.is_finite()
            || !p0.is_finite()
            || !p1.is_finite()
            || p0 <= 0.0
            || p1 <= 0.0
        {
            flush(&mut segments, &mut cur_x, &mut cur_y);
            continue;
        }

        // Liang-Barsky 1D clipping along x in [x_min, x_max].
        let dx = x1 - x0;
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        if dx.abs() < 1e-12 {
            if x0 < x_min || x0 > x_max {
                flush(&mut segments, &mut cur_x, &mut cur_y);
                continue;
            }
        } else {
            let ta = (x_min - x0) / dx;
            let tb = (x_max - x0) / dx;
            let (t_enter, t_exit) = if ta <= tb { (ta, tb) } else { (tb, ta) };
            t0 = t0.max(t_enter);
            t1 = t1.min(t_exit);
            if t0 > t1 {
                flush(&mut segments, &mut cur_x, &mut cur_y);
                continue;
            }
        }

        let u0 = p0.ln();
        let u1 = p1.ln();
        let sx = x0 + t0 * dx;
        let sp = (u0 + t0 * (u1 - u0)).exp();
        let ex = x0 + t1 * dx;
        let ep = (u0 + t1 * (u1 - u0)).exp();

        let contiguous = cur_x
            .last()
            .zip(cur_y.last())
            .is_some_and(|(&lx, &ly)| (lx - sx).abs() < 1e-7 && (ly - sp).abs() < 1e-5);
        if !contiguous {
            flush(&mut segments, &mut cur_x, &mut cur_y);
            cur_x.push(sx);
            cur_y.push(sp);
        }
        if (ex - sx).abs() > 1e-10 || (ep - sp).abs() > 1e-10 {
            cur_x.push(ex);
            cur_y.push(ep);
        }
    }
    flush(&mut segments, &mut cur_x, &mut cur_y);
    segments
}

pub(super) fn emit_clipped_curve(
    ax: &mut AxesSpec,
    raw: &[(f64, f64)],
    x_min: f64,
    x_max: f64,
    stroke: StrokeSpec,
) -> bool {
    let segs = clip_curve_to_x_bounds(raw, x_min, x_max);
    let emitted = !segs.is_empty();
    for (xs, ys) in segs {
        push_line(ax, xs, ys, None, stroke);
    }
    emitted
}

struct SpacedLabels {
    placed_x: Vec<f64>,
    x_lo: f64,
    x_hi: f64,
    min_gap: f64,
    bg: Color,
}

impl SpacedLabels {
    fn new(x_lo: f64, x_hi: f64, min_gap: f64, bg: Color) -> Self {
        Self {
            placed_x: Vec::new(),
            x_lo,
            x_hi,
            min_gap,
            bg,
        }
    }

    fn try_push(
        &mut self,
        ax: &mut AxesSpec,
        text: String,
        pos: [f64; 2],
        color: Color,
        font_size: f64,
        style: (TextAlign, TextVAlign, FontWeight),
    ) {
        let lx = pos[0];
        if lx >= self.x_lo
            && lx <= self.x_hi
            && self
                .placed_x
                .iter()
                .all(|&px| (px - lx).abs() >= self.min_gap)
        {
            push_inline_label(ax, text, pos, color, self.bg, font_size, style);
            self.placed_x.push(lx);
        }
    }
}

pub(super) fn emit_skew_profile(
    ax: &mut AxesSpec,
    pts: impl Iterator<Item = (f64, f64)>,
    p_ref: f64,
    skew_deg: f64,
    label: Option<String>,
    stroke: StrokeSpec,
) {
    let (xs, ys): (Vec<f64>, Vec<f64>) =
        pts.map(|(p, t)| (skew_x(t, p, p_ref, skew_deg), p)).unzip();
    push_line(ax, xs, ys, label, stroke);
}

/// Push a crisp data-coordinate inline label with a subtle background halo.
pub(super) fn push_inline_label(
    ax: &mut AxesSpec,
    text: String,
    pos: [f64; 2],
    color: Color,
    halo_color: Color,
    font_size: f64,
    (align, valign, font_weight): (TextAlign, TextVAlign, FontWeight),
) {
    if !pos[0].is_finite() || !pos[1].is_finite() || pos[1] <= 0.0 {
        return;
    }
    let mut ann = make_annotation(text, pos, color, font_size, align, valign);
    ann.font_weight = font_weight;
    ann.border_color = Some(halo_color);
    ann.border_width = 1.4;
    ax.annotations.push(ann);
}

/// Interpolate `x` at a target pressure `p_target` from a monotonic `(p, t)` profile.
fn sample_curve_x_at_p(
    pts: &[(f64, f64)],
    p_target: f64,
    p_ref: f64,
    skew_deg: f64,
) -> Option<f64> {
    if pts.len() < 2 || !p_target.is_finite() || p_target <= 0.0 {
        return None;
    }
    let u_target = p_target.ln();
    for win in pts.windows(2) {
        let (p0, t0) = win[0];
        let (p1, t1) = win[1];
        if !p0.is_finite() || !p1.is_finite() || p0 <= 0.0 || p1 <= 0.0 {
            continue;
        }
        let lo = p0.min(p1);
        let hi = p0.max(p1);
        if p_target >= lo && p_target <= hi {
            let u0 = p0.ln();
            let u1 = p1.ln();
            let frac = if (u1 - u0).abs() > 1e-12 {
                ((u_target - u0) / (u1 - u0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t = t0 + frac * (t1 - t0);
            let x = skew_x(t, p_target, p_ref, skew_deg);
            return x.is_finite().then_some(x);
        }
    }
    None
}

/// Configure `ax` as an atmospheric Skew-T log-P thermodynamic diagram and emit all
/// standard reference curves (isobars, skewed isotherms with 0 °C highlight, dry
/// adiabats, RK4 moist pseudoadiabats, saturation mixing-ratio dashed lines, and
/// crisp inline labels) natively into [`AxesSpec`].
pub fn apply_skewt_grid(ax: &mut AxesSpec, cfg: &SkewTConfig, theme: &Theme) {
    let (p_top, p_bottom) = sanitize_pressure_bounds(cfg.p_top, cfg.p_bottom);
    let (x_min, x_max) = sanitize_tlim(cfg.tlim);
    let (p_ref, skew_deg) = sanitize_skew_params(cfg.p_ref, cfg.skew_deg);
    let steps = cfg.curve_steps.clamp(12, 400);
    let font_size = positive_or(cfg.label_fontsize, 7.0);

    let dark = is_dark_theme(theme);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);

    let isobar_col = theme_color(
        cfg.isobar_color,
        dark,
        (0x47, 0x55, 0x69),
        Color::from_srgb_u8(0xcb, 0xd5, 0xe1),
    );
    let isotherm_col = theme_color(
        cfg.isotherm_color,
        dark,
        (0x64, 0x74, 0x8b),
        Color::from_srgb_u8(0x94, 0xa3, 0xb8),
    );
    let zero_iso_col = theme_color(
        cfg.zero_isotherm_color,
        dark,
        (0x38, 0xbd, 0xf8),
        Color::from_srgb_u8(0x02, 0x84, 0xc7),
    );
    let dry_col = theme_color(
        cfg.dry_adiabat_color,
        dark,
        (0xfb, 0x92, 0x3c),
        Color::from_srgb_u8(0xc2, 0x41, 0x0c),
    );
    let moist_col = theme_color(
        cfg.moist_adiabat_color,
        dark,
        (0x4a, 0xde, 0x80),
        Color::from_srgb_u8(0x15, 0x80, 0x3d),
    );
    let mr_col = theme_color(
        cfg.mixing_ratio_color,
        dark,
        (0x2d, 0xd4, 0xbf),
        Color::from_srgb_u8(0x0d, 0x94, 0x88),
    );

    // 1. Configure inverted log-P y-axis and linear skewed-T x-axis.
    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    ax.config.xlim = Some((x_min, x_max));
    ax.config.ylim = Some((p_top, p_bottom));
    ax.config.invert_y = true;
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.minor_ticks_y = Some(false);
    ax.config.margin_x = Some(0.0);
    ax.config.margin_y = Some(0.0);
    ax.config.spines.get_or_insert(SpineVisibility {
        left: true,
        right: true,
        top: true,
        bottom: true,
    });
    ax.config
        .xlabel
        .get_or_insert_with(|| "Temperature ($T$, °C)".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Pressure ($p$, hPa)".to_string());

    // Standard pressure ticks and clean numeric labels.
    let mut p_ticks: Vec<f64> = cfg
        .pressure_levels
        .iter()
        .copied()
        .filter(|&p| p.is_finite() && p >= p_top * (1.0 - 1e-6) && p <= p_bottom * (1.0 + 1e-6))
        .collect();
    p_ticks.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    p_ticks.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    if !p_ticks.is_empty() {
        ax.config.yticklabels = Some(p_ticks.iter().map(|&p| fmt_compact_num(p, 2)).collect());
        ax.config.yticks = Some(p_ticks.clone());
    }

    // Clean 10 °C bottom temperature ticks.
    let x_span = x_max - x_min;
    let tick_step = if x_span > 120.0 {
        20.0
    } else if x_span >= 40.0 {
        10.0
    } else {
        5.0
    };
    let mut x_ticks = Vec::new();
    let mut tv = (x_min / tick_step).ceil() * tick_step;
    while tv <= x_max + 1e-9 && x_ticks.len() < 40 {
        x_ticks.push(if tv.abs() < 1e-9 { 0.0 } else { tv });
        tv += tick_step;
    }
    if !x_ticks.is_empty() {
        ax.config.xticklabels = Some(x_ticks.iter().map(|&t| fmt_compact_num(t, 2)).collect());
        ax.config.xticks = Some(x_ticks);
    }

    let u_bottom = p_bottom.ln();
    let u_top = p_top.ln();
    let log_pressures = logspace_pressures(p_bottom, p_top, steps);

    // 2. Horizontal isobars.
    if cfg.show_isobars {
        let iso_stroke = StrokeSpec::solid(isobar_col, 0.55, 0.65, -20);
        for &p in &p_ticks {
            push_line(ax, vec![x_min, x_max], vec![p, p], None, iso_stroke);
        }
    }

    let x_pad = 0.04 * x_span;
    let (label_x_lo, label_x_hi) = (x_min + x_pad, x_max - x_pad);
    let centered = (TextAlign::Center, TextVAlign::Center, FontWeight::Normal);

    // 3. Skewed isotherms (straight lines in (x, ln p) space).
    if cfg.show_isotherms {
        let p_iso_label = (u_top + 0.055 * (u_bottom - u_top)).exp();
        let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.085 * x_span, bg);

        for &temp_c in &cfg.isotherms {
            if !temp_c.is_finite() {
                continue;
            }
            let is_zero = cfg.highlight_zero_isotherm && temp_c.abs() < 1e-6;
            let raw = [
                (skew_x(temp_c, p_bottom, p_ref, skew_deg), p_bottom),
                (skew_x(temp_c, p_top, p_ref, skew_deg), p_top),
            ];
            let stroke = if is_zero {
                StrokeSpec::solid(zero_iso_col, 1.15, 0.85, -17)
            } else {
                StrokeSpec::solid(isotherm_col, 0.6, 0.55, -18)
            };
            if !emit_clipped_curve(ax, &raw, x_min, x_max, stroke) {
                continue;
            }
            if cfg.show_labels {
                let (col, weight) = if is_zero {
                    (zero_iso_col, FontWeight::Bold)
                } else {
                    (isotherm_col, FontWeight::Normal)
                };
                labels.try_push(
                    ax,
                    format!("{}°", fmt_compact_num(temp_c, 2)),
                    [skew_x(temp_c, p_iso_label, p_ref, skew_deg), p_iso_label],
                    col,
                    font_size,
                    (TextAlign::Center, TextVAlign::Center, weight),
                );
            }
        }
    }

    // 4. Dry adiabats (Poisson equation with Rd/cp = 0.2854).
    if cfg.show_dry_adiabats {
        let p_dry_label = (u_top + 0.34 * (u_bottom - u_top)).exp();
        let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.11 * x_span, bg);
        let dry_stroke = StrokeSpec::solid(dry_col, 0.7, 0.42, -16);

        for &theta_c in &cfg.dry_adiabats {
            if !theta_c.is_finite() || theta_c + KELVIN_OFFSET <= 0.0 {
                continue;
            }
            let raw: Vec<(f64, f64)> = log_pressures
                .iter()
                .map(|&p| {
                    (
                        skew_x(dry_adiabat_temp_c(theta_c, p), p, p_ref, skew_deg),
                        p,
                    )
                })
                .collect();
            if !emit_clipped_curve(ax, &raw, x_min, x_max, dry_stroke) {
                continue;
            }
            if cfg.show_labels && ((theta_c.round() as i64).rem_euclid(20) == 0) {
                let lx = skew_x(
                    dry_adiabat_temp_c(theta_c, p_dry_label),
                    p_dry_label,
                    p_ref,
                    skew_deg,
                );
                labels.try_push(
                    ax,
                    format!("{}°", fmt_compact_num(theta_c, 2)),
                    [lx, p_dry_label],
                    dry_col,
                    font_size * 0.95,
                    centered,
                );
            }
        }
    }

    // 5. Moist pseudoadiabats (RK4 integration anchored at 1000 hPa).
    if cfg.show_moist_adiabats {
        let p_moist_label = (u_top + 0.19 * (u_bottom - u_top)).exp();
        let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.095 * x_span, bg);
        let moist_stroke = StrokeSpec::new(moist_col, 0.75, LineStyle::Dashed, 0.48, -15);
        let integrate_to = |t0: f64, p_to: f64| -> Option<f64> {
            let n = (((p_to / P0_HPA).ln().abs() / 0.025).ceil() as usize).max(8);
            let prof = moist_adiabat_profile(t0, P0_HPA, p_to, n);
            let &(p_end, t_end) = prof.last()?;
            ((p_end - p_to).abs() <= 1e-3 * p_to && t_end.is_finite()).then_some(t_end)
        };

        for &t_anchor in &cfg.moist_adiabats {
            if !t_anchor.is_finite() || t_anchor <= -KELVIN_OFFSET {
                continue;
            }
            // Always anchor at P0_HPA = 1000 hPa: if 1000 hPa lies outside [p_top, p_bottom],
            // integrate from P0_HPA to the nearest domain boundary first.
            let full_pt = if p_bottom < P0_HPA - 1e-6 {
                let Some(t_at_bottom) = integrate_to(t_anchor, p_bottom) else {
                    continue;
                };
                moist_adiabat_profile(t_at_bottom, p_bottom, p_top, steps)
            } else if p_top > P0_HPA + 1e-6 {
                let Some(t_at_top) = integrate_to(t_anchor, p_top) else {
                    continue;
                };
                let mut pt = moist_adiabat_profile(t_at_top, p_top, p_bottom, steps);
                pt.reverse();
                pt
            } else {
                let mut pt = Vec::with_capacity(steps + 12);
                if p_bottom > P0_HPA + 1e-6 {
                    let down_steps =
                        (((p_bottom / P0_HPA).ln().abs() / 0.025).ceil() as usize).max(8);
                    let mut down = moist_adiabat_profile(t_anchor, P0_HPA, p_bottom, down_steps);
                    down.reverse();
                    down.pop();
                    pt.extend(down);
                }
                pt.extend(moist_adiabat_profile(t_anchor, P0_HPA, p_top, steps));
                pt
            };

            let raw: Vec<(f64, f64)> = full_pt
                .iter()
                .map(|&(p, t)| (skew_x(t, p, p_ref, skew_deg), p))
                .collect();
            if !emit_clipped_curve(ax, &raw, x_min, x_max, moist_stroke) {
                continue;
            }
            if cfg.show_labels
                && ((t_anchor.round() as i64).rem_euclid(10) == 0)
                && let Some(lx) = sample_curve_x_at_p(&full_pt, p_moist_label, p_ref, skew_deg)
            {
                labels.try_push(
                    ax,
                    format!("{}°", fmt_compact_num(t_anchor, 2)),
                    [lx, p_moist_label],
                    moist_col,
                    font_size * 0.95,
                    centered,
                );
            }
        }
    }

    // 6. Saturation mixing-ratio dashed lines.
    if cfg.show_mixing_ratios {
        let p_mr_top = positive_or(cfg.mixing_ratio_p_top, 400.0).clamp(p_top, p_bottom);
        if p_mr_top < p_bottom - 1e-6 {
            let mr_pressures = logspace_pressures(p_bottom, p_mr_top, (steps / 2).max(16));
            let mut labels = SpacedLabels::new(label_x_lo, label_x_hi, 0.065 * x_span, bg);
            let mr_stroke = StrokeSpec::new(mr_col, 0.75, LineStyle::Dashed, 0.55, -14);

            for &w_g_kg in &cfg.mixing_ratios {
                if !w_g_kg.is_finite() || w_g_kg <= 0.0 {
                    continue;
                }
                let raw: Vec<(f64, f64)> = mr_pressures
                    .iter()
                    .map(|&p| {
                        (
                            skew_x(mixing_ratio_temp_c(w_g_kg, p), p, p_ref, skew_deg),
                            p,
                        )
                    })
                    .collect();
                if !emit_clipped_curve(ax, &raw, x_min, x_max, mr_stroke) {
                    continue;
                }
                if cfg.show_labels {
                    let lx = skew_x(
                        mixing_ratio_temp_c(w_g_kg, p_mr_top),
                        p_mr_top,
                        p_ref,
                        skew_deg,
                    );
                    labels.try_push(
                        ax,
                        fmt_compact_num(w_g_kg, 2),
                        [lx, p_mr_top],
                        mr_col,
                        font_size * 0.92,
                        (TextAlign::Center, TextVAlign::Bottom, FontWeight::Normal),
                    );
                }
            }
        }
    }
}
