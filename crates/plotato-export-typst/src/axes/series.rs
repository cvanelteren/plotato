use crate::helpers::{Mapper2D, TypstLabel};
use plotato_core::render_math::series_zorder;
use plotato_core::{AxesSpec, PatchSpec, SeriesSpec};
use plotato_layout::Rect;
use plotato_style::{FontWeight, TextAlign, Theme};
use std::borrow::Cow;

pub(super) fn collect_pie_labels<'a>(
    ax: &'a AxesSpec,
    pb: Rect,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let cx = pb.center_x();
    let cy = pb.center_y();
    let min_dim = pb.width.min(pb.height);
    if min_dim <= 2.0 {
        return;
    }

    for idx in order {
        let SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            ..
        } = &ax.series[idx]
        else {
            continue;
        };

        let total: f64 = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if total <= 0.0 || !total.is_finite() {
            continue;
        }

        let has_labels = labels.iter().any(|l| !l.trim().is_empty());
        let max_explode = explode
            .iter()
            .copied()
            .filter(|e| e.is_finite() && *e > 0.0)
            .fold(0.0_f64, f64::max);
        let base_r = (if has_labels {
            min_dim * 0.34
        } else {
            min_dim * 0.42
        }) / (1.0 + max_explode * 0.5).max(1.0);

        let mut cur_deg = if start_angle_deg.is_finite() {
            *start_angle_deg
        } else {
            0.0
        };

        for (i, &val) in values.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                continue;
            }
            let frac = val / total;
            let sweep_deg = frac * 360.0;
            let amid = (cur_deg + 0.5 * sweep_deg).to_radians();
            let exp_dist = explode
                .get(i)
                .copied()
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(0.0)
                * base_r;
            let wcx = cx + exp_dist * amid.cos();
            let wcy = cy - exp_dist * amid.sin();

            let col = colors
                .get(i)
                .copied()
                .unwrap_or_else(|| theme.cycle.color_at(i));

            if *show_pct && frac >= 0.02 {
                let pct_str = format!("{:.1}%", frac * 100.0);
                let px = wcx + 0.62 * base_r * amid.cos();
                let py = wcy - 0.62 * base_r * amid.sin();
                out.push(TypstLabel {
                    text: Cow::Owned(pct_str),
                    x: px,
                    y: py,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Medium,
                    color: col.contrasting_text_color(),
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: true,
                });
            }

            if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                let lx = wcx + 1.14 * base_r * amid.cos();
                let ly = wcy - 1.14 * base_r * amid.sin();
                let cos_m = amid.cos();
                let align = if cos_m > 0.2 {
                    TextAlign::Left
                } else if cos_m < -0.2 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                out.push(TypstLabel {
                    text: Cow::Borrowed(lbl),
                    x: lx,
                    y: ly,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.label_color,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: false,
                });
            }

            cur_deg += sweep_deg;
        }
    }
}

pub(super) fn collect_arrow_patch_labels<'a>(
    patches: &'a [PatchSpec],
    mapper: &Mapper2D<'_>,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    for patch in patches {
        if let PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            font_size,
            ..
        } = patch
            && let (Some((tx, ty)), Some((sx, sy))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(xytext[0], xytext[1]),
            )
            && let Some(lbl) = text.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            let dx = tx - sx;
            let dy = ty - sy;
            let len = dx.hypot(dy);
            let align = if dx > 2.0 {
                TextAlign::Right
            } else if dx < -2.0 {
                TextAlign::Left
            } else {
                TextAlign::Center
            };
            let (ox, oy) = if len > 1e-3 {
                (-2.5 * dx / len, -2.5 * dy / len)
            } else {
                (0.0, 0.0)
            };
            out.push(TypstLabel {
                text: Cow::Borrowed(lbl),
                x: sx + ox,
                y: sy + oy,
                font_size: font_size.unwrap_or(theme.font_size),
                weight: FontWeight::Normal,
                color: *color,
                align,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}
