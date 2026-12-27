use super::MeasuredColorbar;
use crate::types::{ColorbarLayout, PositionedText, Rect};
use plotato_core::{ColorbarInsetLoc, GuideAlign, Side};
use plotato_style::{FontWeight, TextAlign, Theme};

/// Lay out a colorbar immediately outside `anchor_rect` on `measured.side`.
pub fn layout_colorbar(
    measured: &MeasuredColorbar,
    anchor_rect: Rect,
    theme: &Theme,
) -> ColorbarLayout {
    if let Some(inset) = &measured.inset {
        let inset_margin = measured.pad_pt.max(4.0);
        let frame_pad_x = 8.0;
        let frame_pad_top = 5.0;
        let frame_pad_bot = 4.0;
        let max_bar_w = (anchor_rect.width - 2.0 * inset_margin - 2.0 * frame_pad_x).max(36.0);
        let frac = inset
            .length_frac
            .filter(|f| f.is_finite() && *f > 0.05)
            .unwrap_or(0.38)
            .clamp(0.12, 0.92);
        let bar_w = (anchor_rect.width * frac).clamp(44.0_f64.min(max_bar_w), max_bar_w);
        let bar_h = measured.bar_thickness_pt.clamp(4.0, 24.0);
        let content_w = bar_w.max(measured.label_w);
        let frame_w =
            (content_w + 2.0 * frame_pad_x).min((anchor_rect.width - 2.0 * inset_margin).max(36.0));
        let label_gap = theme.label_pad * 0.7;
        let label_extra = if measured.label.is_some() {
            label_gap + measured.label_h
        } else {
            0.0
        };
        let frame_h = frame_pad_top
            + bar_h
            + measured.tick_gap_pt
            + measured.tick_max_h
            + label_extra
            + frame_pad_bot;

        let (fx, fy) = match inset.loc {
            ColorbarInsetLoc::UpperLeft => {
                (anchor_rect.x + inset_margin, anchor_rect.y + inset_margin)
            }
            ColorbarInsetLoc::UpperRight => (
                anchor_rect.right() - inset_margin - frame_w,
                anchor_rect.y + inset_margin,
            ),
            ColorbarInsetLoc::LowerLeft => (
                anchor_rect.x + inset_margin,
                anchor_rect.bottom() - inset_margin - frame_h,
            ),
            ColorbarInsetLoc::LowerRight => (
                anchor_rect.right() - inset_margin - frame_w,
                anchor_rect.bottom() - inset_margin - frame_h,
            ),
        };
        let fr = Rect::new(fx, fy, frame_w, frame_h);
        let label_on_top = measured.label_loc == Some(Side::Top);
        let bar_y = if label_on_top {
            fr.y + frame_pad_top + label_extra
        } else {
            fr.y + frame_pad_top
        };
        let bar_rect = Rect::new(fr.center_x() - 0.5 * bar_w, bar_y, bar_w, bar_h);
        let label = measured.label.as_ref().map(|text| PositionedText {
            text: text.clone(),
            x: bar_rect.center_x(),
            y: if label_on_top {
                fr.y + frame_pad_top + 0.5 * measured.label_h
            } else {
                bar_rect.bottom()
                    + measured.tick_gap_pt
                    + measured.tick_max_h
                    + label_gap
                    + 0.5 * measured.label_h
            },
            font_size: measured.label_size.unwrap_or(theme.label_size),
            weight: measured.label_weight.unwrap_or(FontWeight::Normal),
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: measured.label_rotation.unwrap_or(0.0),
        });
        return ColorbarLayout {
            bar_rect,
            side: Side::Bottom,
            horizontal: true,
            colormap: measured.colormap.clone(),
            vmin: measured.vmin,
            vmax: measured.vmax,
            norm: measured.norm.clone(),
            extend: measured.extend,
            frame_rect: if inset.frameon { Some(fr) } else { None },
            frame_alpha: inset.framealpha.clamp(0.0, 1.0),
            draw_edges: measured.draw_edges,
            reverse: measured.reverse,
            tick_loc: measured.tick_loc,
            tick_len_pt: measured.tick_len_pt,
            tick_dir: measured.tick_dir,
            minor_ticks: measured.minor_ticks,
            extend_size_pt: measured.extend_size_pt,
            extend_rect: measured.extend_rect,
            label_size: measured.label_size,
            tick_label_size: measured.tick_label_size,
            explicit_ticks: measured.explicit_ticks,
            ticks: measured.ticks.clone(),
            label,
        };
    }

    let frac = measured
        .length_frac
        .filter(|f| f.is_finite() && *f > 0.0)
        .map(|f| f.clamp(0.05, 1.0))
        .unwrap_or(1.0);

    let label_extra = if measured.label.is_some() {
        theme.label_pad + measured.label_h
    } else {
        0.0
    };
    let eff_tick_side = measured.tick_loc.unwrap_or(measured.side);
    let eff_label_side = measured.label_loc.unwrap_or(eff_tick_side);

    let left_tick = if eff_tick_side == Side::Left {
        measured.tick_gap_pt + measured.tick_max_w
    } else {
        0.0
    };
    let right_tick = if eff_tick_side == Side::Right {
        measured.tick_gap_pt + measured.tick_max_w
    } else {
        0.0
    };
    let top_tick = if eff_tick_side == Side::Top {
        measured.tick_gap_pt + measured.tick_max_h
    } else {
        0.0
    };
    let bot_tick = if eff_tick_side == Side::Bottom {
        measured.tick_gap_pt + measured.tick_max_h
    } else {
        0.0
    };
    let left_lbl = if eff_label_side == Side::Left {
        label_extra
    } else {
        0.0
    };
    let right_lbl = if eff_label_side == Side::Right {
        label_extra
    } else {
        0.0
    };
    let top_lbl = if eff_label_side == Side::Top {
        label_extra
    } else {
        0.0
    };
    let bot_lbl = if eff_label_side == Side::Bottom {
        label_extra
    } else {
        0.0
    };

    let bar_rect = match measured.side {
        Side::Right => {
            let h = (anchor_rect.height * frac).max(1.0);
            let y = match measured.align {
                GuideAlign::Start => anchor_rect.y,
                GuideAlign::Center => anchor_rect.center_y() - 0.5 * h,
                GuideAlign::End => anchor_rect.bottom() - h,
            };
            let bx = anchor_rect.right() + measured.pad_pt + left_tick + left_lbl;
            Rect::new(bx, y, measured.bar_thickness_pt, h)
        }
        Side::Left => {
            let h = (anchor_rect.height * frac).max(1.0);
            let y = match measured.align {
                GuideAlign::Start => anchor_rect.y,
                GuideAlign::Center => anchor_rect.center_y() - 0.5 * h,
                GuideAlign::End => anchor_rect.bottom() - h,
            };
            let bx = anchor_rect.x
                - measured.pad_pt
                - right_tick
                - right_lbl
                - measured.bar_thickness_pt;
            Rect::new(bx, y, measured.bar_thickness_pt, h)
        }
        Side::Bottom => {
            let w = (anchor_rect.width * frac).max(1.0);
            let x = match measured.align {
                GuideAlign::Start => anchor_rect.x,
                GuideAlign::Center => anchor_rect.center_x() - 0.5 * w,
                GuideAlign::End => anchor_rect.right() - w,
            };
            let by = anchor_rect.bottom() + measured.pad_pt + top_tick + top_lbl;
            Rect::new(x, by, w, measured.bar_thickness_pt)
        }
        Side::Top => {
            let w = (anchor_rect.width * frac).max(1.0);
            let x = match measured.align {
                GuideAlign::Start => anchor_rect.x,
                GuideAlign::Center => anchor_rect.center_x() - 0.5 * w,
                GuideAlign::End => anchor_rect.right() - w,
            };
            let by =
                anchor_rect.y - measured.pad_pt - bot_tick - bot_lbl - measured.bar_thickness_pt;
            Rect::new(x, by, w, measured.bar_thickness_pt)
        }
    };

    let label = measured.label.as_ref().map(|text| {
        let (x, y, default_rot) = match eff_label_side {
            Side::Right => (
                bar_rect.right() + right_tick + theme.label_pad + 0.5 * measured.label_h,
                bar_rect.center_y(),
                -90.0,
            ),
            Side::Left => (
                bar_rect.x - left_tick - theme.label_pad - 0.5 * measured.label_h,
                bar_rect.center_y(),
                -90.0,
            ),
            Side::Bottom => (
                bar_rect.center_x(),
                bar_rect.bottom() + bot_tick + theme.label_pad + 0.5 * measured.label_h,
                0.0,
            ),
            Side::Top => (
                bar_rect.center_x(),
                bar_rect.y - top_tick - theme.label_pad - 0.5 * measured.label_h,
                0.0,
            ),
        };
        PositionedText {
            text: text.clone(),
            x,
            y,
            font_size: measured.label_size.unwrap_or(theme.label_size),
            weight: measured.label_weight.unwrap_or(FontWeight::Normal),
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: measured.label_rotation.unwrap_or(default_rot),
        }
    });

    ColorbarLayout {
        bar_rect,
        side: measured.side,
        horizontal: measured.horizontal,
        colormap: measured.colormap.clone(),
        vmin: measured.vmin,
        vmax: measured.vmax,
        norm: measured.norm.clone(),
        extend: measured.extend,
        frame_rect: None,
        frame_alpha: 0.0,
        draw_edges: measured.draw_edges,
        reverse: measured.reverse,
        tick_loc: measured.tick_loc,
        tick_len_pt: measured.tick_len_pt,
        tick_dir: measured.tick_dir,
        minor_ticks: measured.minor_ticks,
        extend_size_pt: measured.extend_size_pt,
        extend_rect: measured.extend_rect,
        label_size: measured.label_size,
        tick_label_size: measured.tick_label_size,
        explicit_ticks: measured.explicit_ticks,
        ticks: measured.ticks.clone(),
        label,
    }
}
