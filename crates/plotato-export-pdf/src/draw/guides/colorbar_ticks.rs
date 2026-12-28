//! Colorbar major and minor tick marks and tick labels.

use super::super::prelude::*;
use super::super::primitives::stroke_line;
use super::colorbar::ColorbarScale;

pub(super) fn render_colorbar_ticks(
    surface: &mut Surface<'_>,
    scale: &ColorbarScale<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let cb = scale.cb;
    let rect = scale.rect;
    let span = cb.vmax - cb.vmin;
    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    };
    let cb_tick_endpoints = |pos: f64, len: f64, positive_outward: bool| -> (f64, f64) {
        let sign = if positive_outward { 1.0 } else { -1.0 };
        match tick_dir {
            TickDirection::Out => (pos, pos + sign * len),
            TickDirection::In => (pos - sign * len, pos),
            TickDirection::InOut => (pos - 0.5 * sign * len, pos + 0.5 * sign * len),
        }
    };
    let pad = theme.tick_major_pad;
    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };

    for tick in &cb.ticks.major {
        if !tick.value.is_finite() || !span.is_finite() {
            continue;
        }
        let raw_frac = if span.abs() < 1e-30 {
            if (tick.value - cb.vmin).abs() <= 1e-12 * cb.vmin.abs().max(1.0) {
                0.5
            } else {
                continue;
            }
        } else {
            let Some(f) = scale.pos_of_value(tick.value) else {
                continue;
            };
            f
        };
        if !(-1e-6..=1.0 + 1e-6).contains(&raw_frac) {
            continue;
        }
        let frac = raw_frac.clamp(0.0, 1.0);

        match tick_side {
            Side::Right => {
                let ty = rect.bottom() - frac * rect.height;
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(rect.right(), tick_len, true);
                    stroke_line(
                        surface,
                        [x1, ty],
                        [x2, ty],
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    [rect.right() + outward_len + pad, ty],
                    AnchoredTextStyle {
                        font_size: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                    },
                );
            }
            Side::Left => {
                let ty = rect.bottom() - frac * rect.height;
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(rect.x, tick_len, false);
                    stroke_line(
                        surface,
                        [x1, ty],
                        [x2, ty],
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    [rect.x - outward_len - pad, ty],
                    AnchoredTextStyle {
                        font_size: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                    },
                );
            }
            Side::Bottom => {
                let tx = rect.x + frac * rect.width;
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(rect.bottom(), tick_len, true);
                    stroke_line(
                        surface,
                        [tx, y1],
                        [tx, y2],
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                let th = tick_fs * 1.22;
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    [tx, rect.bottom() + outward_len + pad + 0.5 * th],
                    AnchoredTextStyle {
                        font_size: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                    },
                );
            }
            Side::Top => {
                let tx = rect.x + frac * rect.width;
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(rect.y, tick_len, false);
                    stroke_line(
                        surface,
                        [tx, y1],
                        [tx, y2],
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                let th = tick_fs * 1.22;
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    [tx, rect.y - outward_len - pad - 0.5 * th],
                    AnchoredTextStyle {
                        font_size: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                    },
                );
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 && span.is_finite() && span.abs() >= 1e-30 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        for &mv in &cb.ticks.minor {
            if !mv.is_finite() {
                continue;
            }
            let Some(raw_frac) = scale.pos_of_value(mv) else {
                continue;
            };
            if !(-1e-6..=1.0 + 1e-6).contains(&raw_frac) {
                continue;
            }
            let frac = raw_frac.clamp(0.0, 1.0);
            match tick_side {
                Side::Right => {
                    let ty = rect.bottom() - frac * rect.height;
                    let (x1, x2) = cb_tick_endpoints(rect.right(), minor_len, true);
                    stroke_line(
                        surface,
                        [x1, ty],
                        [x2, ty],
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Left => {
                    let ty = rect.bottom() - frac * rect.height;
                    let (x1, x2) = cb_tick_endpoints(rect.x, minor_len, false);
                    stroke_line(
                        surface,
                        [x1, ty],
                        [x2, ty],
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Bottom => {
                    let tx = rect.x + frac * rect.width;
                    let (y1, y2) = cb_tick_endpoints(rect.bottom(), minor_len, true);
                    stroke_line(
                        surface,
                        [tx, y1],
                        [tx, y2],
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Top => {
                    let tx = rect.x + frac * rect.width;
                    let (y1, y2) = cb_tick_endpoints(rect.y, minor_len, false);
                    stroke_line(
                        surface,
                        [tx, y1],
                        [tx, y2],
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }
}
