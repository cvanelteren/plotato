use crate::types::{ColorbarLayout, LegendItemLayout, LegendLayout, PositionedText, Rect};
use plotato_core::{
    ColorNorm, ColorbarExtend, ColorbarInset, ColorbarInsetLoc, FormatterSpec, GuideAlign,
    LegendEntry, LegendLocation, LocatorSpec, ScaleKind, Side, Tick, TickResult,
    compute_ticks_with_spec, format_tick, format_tick_with_spec,
};
use plotato_style::{Color, FontWeight, TextAlign, Theme, TickDirection, em_to_pt, inches_to_pt};

pub const LEGEND_SWATCH_WIDTH_PT: f64 = 14.0;
const LEGEND_SWATCH_GAP_PT: f64 = 5.0;
const LEGEND_COL_GAP_PT: f64 = 10.0;
const LEGEND_ROW_GAP_PT: f64 = 2.5;
const LEGEND_PAD_X_PT: f64 = 6.0;
const LEGEND_PAD_Y_PT: f64 = 5.0;
const LEGEND_TITLE_GAP_PT: f64 = 3.0;
const LEGEND_INNER_INSET_PT: f64 = 5.0;

#[derive(Debug, Clone)]
pub struct MeasuredColorbar {
    pub side: Side,
    pub horizontal: bool,
    pub colormap: String,
    pub vmin: f64,
    pub vmax: f64,
    pub norm: ColorNorm,
    pub extend: ColorbarExtend,
    pub inset: Option<ColorbarInset>,
    pub length_frac: Option<f64>,
    pub draw_edges: bool,
    pub reverse: bool,
    pub tick_loc: Option<Side>,
    pub align: GuideAlign,
    pub tick_len_pt: Option<f64>,
    pub tick_dir: Option<TickDirection>,
    pub minor_ticks: bool,
    pub label_loc: Option<Side>,
    pub label_weight: Option<FontWeight>,
    pub label_rotation: Option<f64>,
    pub extend_size_pt: Option<f64>,
    pub extend_rect: bool,
    pub label_size: Option<f64>,
    pub tick_label_size: Option<f64>,
    pub explicit_ticks: bool,
    pub ticks: TickResult,
    pub label: Option<String>,
    pub bar_thickness_pt: f64,
    pub pad_pt: f64,
    pub tick_gap_pt: f64,
    pub tick_max_w: f64,
    pub tick_max_h: f64,
    pub label_w: f64,
    pub label_h: f64,
    pub total_extent_pt: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn measure_colorbar(
    side: Side,
    colormap: &str,
    vmin: f64,
    vmax: f64,
    norm: ColorNorm,
    extend: ColorbarExtend,
    inset: Option<&ColorbarInset>,
    length_frac: Option<f64>,
    draw_edges: bool,
    reverse: bool,
    tick_loc: Option<Side>,
    align: GuideAlign,
    tick_len_pt: Option<f64>,
    tick_dir: Option<TickDirection>,
    minor_ticks: bool,
    label_loc: Option<Side>,
    label_weight: Option<FontWeight>,
    label_rotation: Option<f64>,
    extend_size_pt: Option<f64>,
    extend_rect: bool,
    label_size: Option<f64>,
    tick_label_size: Option<f64>,
    label: Option<&str>,
    custom_ticks: Option<&[f64]>,
    locator: Option<&LocatorSpec>,
    formatter: Option<&FormatterSpec>,
    width_pt: Option<f64>,
    pad_pt: Option<f64>,
    theme: &Theme,
) -> MeasuredColorbar {
    let horizontal = inset.is_some() || matches!(side, Side::Top | Side::Bottom);
    let (v0, v1) = if vmin.is_finite() && vmax.is_finite() {
        (vmin, vmax)
    } else {
        (0.0, 1.0)
    };
    let bar_thickness_pt = width_pt
        .filter(|w| w.is_finite() && *w > 0.0)
        .map(|w| w.max(2.0))
        .unwrap_or_else(|| {
            if inset.is_some() {
                7.2
            } else {
                inches_to_pt(theme.colorbar_width_in)
            }
        });
    let pad = pad_pt
        .filter(|p| p.is_finite() && *p >= 0.0)
        .unwrap_or_else(|| {
            if inset.is_some() {
                6.0
            } else {
                em_to_pt(theme.colorbar_pad_em, theme.font_size)
            }
        });

    let tick_scale = match &norm {
        ColorNorm::Log if v0 > 0.0 && v1 > 0.0 => ScaleKind::Log { base: 10.0 },
        ColorNorm::SymLog {
            linthresh,
            linscale,
            base,
        } => ScaleKind::Symlog {
            linthresh: *linthresh,
            linscale: *linscale,
            base: *base,
        },
        _ => ScaleKind::Linear,
    };
    let target_ticks = if inset.is_some() { 3 } else { 6 };

    let explicit_ticks = custom_ticks.is_some_and(|t| !t.is_empty())
        || matches!(locator, Some(LocatorSpec::Fixed(_)));
    let mut ticks = if let Some(vals) = custom_ticks.filter(|t| !t.is_empty()) {
        let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            compute_ticks_with_spec(v0, v1, &tick_scale, target_ticks, locator, formatter)
        } else {
            let step = if sorted.len() >= 2 {
                (sorted[sorted.len() - 1] - sorted[0]).abs() / (sorted.len() - 1) as f64
            } else {
                1.0
            };
            let major = sorted
                .drain(..)
                .enumerate()
                .map(|(idx, v)| Tick {
                    value: v,
                    label: match formatter {
                        Some(fmt) => format_tick_with_spec(v, &tick_scale, step, fmt, idx),
                        None => format_tick(v, &tick_scale, step),
                    },
                    is_major: true,
                })
                .collect();
            TickResult {
                major,
                minor: Vec::new(),
                step,
            }
        }
    } else if locator.is_some() {
        compute_ticks_with_spec(v0, v1, &tick_scale, target_ticks, locator, formatter)
    } else if let ColorNorm::Boundary(edges)
    | ColorNorm::Discrete {
        boundaries: edges, ..
    } = &norm
    {
        let max_ticks = if inset.is_some() { 3 } else { 7 };
        let mut res = plotato_core::compute_discrete_ticks(edges, max_ticks, &tick_scale);
        if res.major.len() >= 2 {
            if let Some(fmt) = formatter {
                let step = res.step;
                for (idx, t) in res.major.iter_mut().enumerate() {
                    t.label = format_tick_with_spec(t.value, &tick_scale, step, fmt, idx);
                }
            }
            res
        } else {
            compute_ticks_with_spec(v0, v1, &tick_scale, target_ticks, None, formatter)
        }
    } else if (v1 - v0).abs() < 1e-30 && v0.is_finite() {
        let label = match formatter {
            Some(fmt) => format_tick_with_spec(v0, &tick_scale, 1.0, fmt, 0),
            None => format_tick(v0, &tick_scale, 1.0),
        };
        TickResult {
            major: vec![Tick {
                value: v0,
                label,
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        }
    } else {
        compute_ticks_with_spec(v0, v1, &tick_scale, target_ticks, None, formatter)
    };

    if minor_ticks && ticks.minor.is_empty() && ticks.major.len() >= 2 {
        let mut minor_vals = Vec::new();
        for w in ticks.major.windows(2) {
            let a = w[0].value;
            let b = w[1].value;
            if a.is_finite() && b.is_finite() {
                for k in 1..5 {
                    let frac = (k as f64) / 5.0;
                    minor_vals.push(a + frac * (b - a));
                }
            }
        }
        ticks.minor = minor_vals;
    }

    let eff_tick_label_size = tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let eff_label_size = label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.label_size);

    let font_stack = theme.font_family_stack();
    let text_mode = crate::active_layout_text_mode();
    let mut tick_max_w = 0.0_f64;
    let mut tick_max_h = 0.0_f64;
    for t in &ticks.major {
        let (tw, th) = crate::measure_text_for_mode(
            &t.label,
            eff_tick_label_size,
            false,
            font_stack.as_ref(),
            text_mode,
        );
        tick_max_w = tick_max_w.max(tw);
        tick_max_h = tick_max_h.max(th);
    }

    let clean_label = label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let label_is_bold = label_weight == Some(FontWeight::Bold);
    let (label_w, label_h) = clean_label
        .as_deref()
        .map(|s| {
            crate::measure_text_for_mode(
                s,
                eff_label_size,
                label_is_bold,
                font_stack.as_ref(),
                text_mode,
            )
        })
        .unwrap_or((0.0, 0.0));

    let eff_tick_len = tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let outward_tick_mark = match tick_dir.unwrap_or(TickDirection::Out) {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => eff_tick_len,
    };
    let tick_gap_pt = outward_tick_mark + theme.tick_major_pad;
    let label_extra = if clean_label.is_some() {
        theme.label_pad + label_h
    } else {
        0.0
    };
    let eff_tick_side = tick_loc.unwrap_or(side);
    let eff_label_side = label_loc.unwrap_or(eff_tick_side);
    let total_extent_pt = if horizontal {
        let top_tick = if eff_tick_side == Side::Top {
            tick_gap_pt + tick_max_h
        } else {
            0.0
        };
        let bot_tick = if eff_tick_side == Side::Bottom {
            tick_gap_pt + tick_max_h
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
        bar_thickness_pt + top_tick + top_lbl + bot_tick + bot_lbl
    } else {
        let left_tick = if eff_tick_side == Side::Left {
            tick_gap_pt + tick_max_w
        } else {
            0.0
        };
        let right_tick = if eff_tick_side == Side::Right {
            tick_gap_pt + tick_max_w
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
        bar_thickness_pt + left_tick + left_lbl + right_tick + right_lbl
    };

    MeasuredColorbar {
        side,
        horizontal,
        colormap: colormap.to_string(),
        vmin: v0,
        vmax: v1,
        norm,
        extend,
        inset: inset.cloned(),
        length_frac,
        draw_edges,
        reverse,
        tick_loc,
        align,
        tick_len_pt,
        tick_dir,
        minor_ticks,
        label_loc,
        label_weight,
        label_rotation,
        extend_size_pt,
        extend_rect,
        label_size: label_size.filter(|v| v.is_finite() && *v > 0.0),
        tick_label_size: tick_label_size.filter(|v| v.is_finite() && *v > 0.0),
        explicit_ticks,
        ticks,
        label: clean_label,
        bar_thickness_pt,
        pad_pt: pad,
        tick_gap_pt,
        tick_max_w,
        tick_max_h,
        label_w,
        label_h,
        total_extent_pt,
    }
}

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

#[inline]
pub fn is_outer_legend(loc: LegendLocation) -> bool {
    matches!(
        loc,
        LegendLocation::OuterTop
            | LegendLocation::OuterBottom
            | LegendLocation::OuterLeft
            | LegendLocation::OuterRight
    )
}

#[derive(Debug, Clone)]
pub struct MeasuredLegend {
    pub loc: LegendLocation,
    pub align: GuideAlign,
    pub entries: Vec<LegendEntry>,
    pub title: Option<String>,
    pub ncols: usize,
    pub nrows: usize,
    pub col_major: bool,
    pub center: bool,
    pub frameon: bool,
    pub facecolor: Color,
    pub edgecolor: Color,
    /// `true` when the legend spec set `facecolor` explicitly (not the theme default).
    pub explicit_facecolor: bool,
    /// `true` when the legend spec set `edgecolor` explicitly (not the theme default).
    pub explicit_edgecolor: bool,
    pub framealpha: f32,
    pub fontsize: f64,
    pub fancybox: bool,
    pub shadow: bool,
    pub col_widths: Vec<f64>,
    pub item_widths: Vec<f64>,
    pub row_height: f64,
    pub swatch_height: f64,
    pub title_h: f64,
    pub title_total_h: f64,
    pub box_width: f64,
    pub box_height: f64,
    pub pad_pt: f64,
    pub col_gap_pt: f64,
    pub box_pad_x_pt: f64,
    pub box_pad_y_pt: f64,
    pub columnspacing_pt: Option<f64>,
    pub custom_pad_pt: Option<f64>,
    pub bbox_to_anchor: Option<[f64; 2]>,
    pub bbox_to_anchor_size: Option<[f64; 2]>,
    /// Legend-wide label text color override (`None` = theme `label_color`).
    pub label_color: Option<Color>,
    /// Legend title color override (`None` = `label_color`, then theme).
    pub title_color: Option<Color>,
}

#[allow(clippy::too_many_arguments)]
pub fn measure_legend(
    loc: LegendLocation,
    align: GuideAlign,
    entries: &[LegendEntry],
    title: Option<&str>,
    ncols: Option<usize>,
    frameon: Option<bool>,
    fontsize: Option<f64>,
    order: Option<&str>,
    center: bool,
    alphabetize: bool,
    reverse: bool,
    facecolor: Option<Color>,
    edgecolor: Option<Color>,
    frame_alpha: Option<f32>,
    fancybox: Option<bool>,
    shadow: bool,
    columnspacing_pt: Option<f64>,
    custom_pad_pt: Option<f64>,
    bbox_to_anchor: Option<[f64; 2]>,
    bbox_to_anchor_size: Option<[f64; 2]>,
    label_color: Option<Color>,
    title_color: Option<Color>,
    theme: &Theme,
) -> MeasuredLegend {
    let fs = fontsize
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.legend_fontsize);
    let frameon_val = frameon.unwrap_or(theme.legend_frameon);
    let valid_col_gap = columnspacing_pt.filter(|v| v.is_finite() && *v >= 0.0);
    let valid_pad = custom_pad_pt.filter(|v| v.is_finite() && *v >= 0.0);
    let col_gap_pt = valid_col_gap.unwrap_or(LEGEND_COL_GAP_PT);
    let box_pad_x_pt = valid_pad.unwrap_or(LEGEND_PAD_X_PT);
    let box_pad_y_pt = valid_pad.unwrap_or(LEGEND_PAD_Y_PT);
    let pad_pt = valid_pad.unwrap_or_else(|| em_to_pt(theme.panel_pad_em, theme.font_size));
    let valid_anchor = bbox_to_anchor.filter(|[ax, ay]| ax.is_finite() && ay.is_finite());
    let valid_anchor_size = bbox_to_anchor_size.filter(|[aw, ah]| aw.is_finite() && ah.is_finite());

    let ordered_entries: Vec<LegendEntry> =
        plotato_core::legend_display_order(entries, alphabetize, reverse)
            .into_iter()
            .map(|i| entries[i].clone())
            .collect();

    let n = ordered_entries.len();
    let cols = match ncols {
        Some(c) if n > 0 => c.max(1).min(n),
        Some(c) => c.max(1),
        None => match loc {
            LegendLocation::OuterTop | LegendLocation::OuterBottom => n.clamp(1, 6),
            _ => 1,
        },
    };
    let nrows = if n == 0 { 0 } else { n.div_ceil(cols) };
    let col_major = order.is_some_and(|o| o.trim().eq_ignore_ascii_case("F"));

    let swatch_height = (fs * 0.85).max(6.0);
    let mut col_label_widths = vec![0.0_f64; cols];
    let mut item_widths = Vec::with_capacity(n);
    let mut max_label_h = fs * 1.22;

    let font_stack = theme.font_family_stack();
    let text_mode = crate::active_layout_text_mode();
    for (i, entry) in ordered_entries.iter().enumerate() {
        let c = if col_major && nrows > 0 {
            (i / nrows).min(cols.saturating_sub(1))
        } else {
            i % cols.max(1)
        };
        let (lw, lh) =
            crate::measure_text_for_mode(&entry.label, fs, false, font_stack.as_ref(), text_mode);
        col_label_widths[c] = col_label_widths[c].max(lw);
        item_widths.push(LEGEND_SWATCH_WIDTH_PT + LEGEND_SWATCH_GAP_PT + lw);
        max_label_h = max_label_h.max(lh);
    }

    let col_widths: Vec<f64> = if n == 0 {
        Vec::new()
    } else {
        col_label_widths
            .into_iter()
            .map(|lw| LEGEND_SWATCH_WIDTH_PT + LEGEND_SWATCH_GAP_PT + lw)
            .collect()
    };

    let row_height = max_label_h.max(swatch_height);
    let entries_w = if col_widths.is_empty() {
        0.0
    } else {
        col_widths.iter().sum::<f64>() + (col_widths.len().saturating_sub(1) as f64) * col_gap_pt
    };
    let entries_h = if nrows == 0 {
        0.0
    } else {
        nrows as f64 * row_height + (nrows.saturating_sub(1) as f64) * LEGEND_ROW_GAP_PT
    };

    let clean_title = title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (title_w, title_h) = clean_title
        .as_deref()
        .map(|t| crate::measure_text_for_mode(t, fs, true, font_stack.as_ref(), text_mode))
        .unwrap_or((0.0, 0.0));
    let title_total_h = if clean_title.is_some() {
        title_h + if nrows > 0 { LEGEND_TITLE_GAP_PT } else { 0.0 }
    } else {
        0.0
    };

    let content_w = entries_w.max(title_w);
    let content_h = title_total_h + entries_h;
    let (box_width, box_height) = if n == 0 && clean_title.is_none() {
        (0.0, 0.0)
    } else {
        (
            2.0 * box_pad_x_pt + content_w,
            2.0 * box_pad_y_pt + content_h,
        )
    };

    MeasuredLegend {
        loc,
        align,
        entries: ordered_entries,
        title: clean_title,
        ncols: cols,
        nrows,
        col_major,
        center,
        frameon: frameon_val,
        facecolor: facecolor.unwrap_or(theme.legend_facecolor),
        edgecolor: edgecolor.unwrap_or(theme.legend_edgecolor),
        explicit_facecolor: facecolor.is_some(),
        explicit_edgecolor: edgecolor.is_some(),
        framealpha: frame_alpha
            .map(|a| a.clamp(0.0, 1.0))
            .unwrap_or(theme.legend_framealpha),
        fontsize: fs,
        fancybox: fancybox.unwrap_or(false),
        shadow,
        col_widths,
        item_widths,
        row_height,
        swatch_height,
        title_h,
        title_total_h,
        box_width,
        box_height,
        pad_pt,
        col_gap_pt,
        box_pad_x_pt,
        box_pad_y_pt,
        columnspacing_pt: valid_col_gap,
        custom_pad_pt: valid_pad,
        bbox_to_anchor: valid_anchor,
        bbox_to_anchor_size: valid_anchor_size,
        label_color,
        title_color,
    }
}

pub fn layout_legend(measured: &MeasuredLegend, anchor_rect: Rect, theme: &Theme) -> LegendLayout {
    let w = measured.box_width;
    let h = measured.box_height;
    let inset = LEGEND_INNER_INSET_PT;

    let (x, y) = if let Some([ax_x, ax_y]) = measured.bbox_to_anchor {
        let [aw, ah] = measured.bbox_to_anchor_size.unwrap_or([0.0, 0.0]);
        let tx = anchor_rect.x + ax_x * anchor_rect.width;
        let tw = aw * anchor_rect.width;
        let th = ah * anchor_rect.height;
        let ty = anchor_rect.bottom() - (ax_y + ah) * anchor_rect.height;
        match measured.loc {
            LegendLocation::UpperLeft => (tx, ty),
            LegendLocation::UpperCenter | LegendLocation::OuterBottom => (tx + 0.5 * (tw - w), ty),
            LegendLocation::UpperRight => (tx + tw - w, ty),
            LegendLocation::CenterLeft | LegendLocation::OuterRight => (tx, ty + 0.5 * (th - h)),
            LegendLocation::Center => (tx + 0.5 * (tw - w), ty + 0.5 * (th - h)),
            LegendLocation::CenterRight | LegendLocation::OuterLeft => {
                (tx + tw - w, ty + 0.5 * (th - h))
            }
            LegendLocation::LowerLeft => (tx, ty + th - h),
            LegendLocation::LowerCenter | LegendLocation::OuterTop => {
                (tx + 0.5 * (tw - w), ty + th - h)
            }
            LegendLocation::LowerRight => (tx + tw - w, ty + th - h),
        }
    } else {
        match measured.loc {
            LegendLocation::UpperRight => (anchor_rect.right() - inset - w, anchor_rect.y + inset),
            LegendLocation::UpperLeft => (anchor_rect.x + inset, anchor_rect.y + inset),
            LegendLocation::LowerLeft => (anchor_rect.x + inset, anchor_rect.bottom() - inset - h),
            LegendLocation::LowerRight => (
                anchor_rect.right() - inset - w,
                anchor_rect.bottom() - inset - h,
            ),
            LegendLocation::UpperCenter => {
                (anchor_rect.center_x() - 0.5 * w, anchor_rect.y + inset)
            }
            LegendLocation::LowerCenter => (
                anchor_rect.center_x() - 0.5 * w,
                anchor_rect.bottom() - inset - h,
            ),
            LegendLocation::CenterLeft => (anchor_rect.x + inset, anchor_rect.center_y() - 0.5 * h),
            LegendLocation::CenterRight => (
                anchor_rect.right() - inset - w,
                anchor_rect.center_y() - 0.5 * h,
            ),
            LegendLocation::Center => (
                anchor_rect.center_x() - 0.5 * w,
                anchor_rect.center_y() - 0.5 * h,
            ),
            LegendLocation::OuterTop => {
                let x = match measured.align {
                    GuideAlign::Start => anchor_rect.x,
                    GuideAlign::Center => anchor_rect.center_x() - 0.5 * w,
                    GuideAlign::End => anchor_rect.right() - w,
                };
                (x, anchor_rect.y - measured.pad_pt - h)
            }
            LegendLocation::OuterBottom => {
                let x = match measured.align {
                    GuideAlign::Start => anchor_rect.x,
                    GuideAlign::Center => anchor_rect.center_x() - 0.5 * w,
                    GuideAlign::End => anchor_rect.right() - w,
                };
                (x, anchor_rect.bottom() + measured.pad_pt)
            }
            LegendLocation::OuterLeft => {
                let y = match measured.align {
                    GuideAlign::Start => anchor_rect.y,
                    GuideAlign::Center => anchor_rect.center_y() - 0.5 * h,
                    GuideAlign::End => anchor_rect.bottom() - h,
                };
                (anchor_rect.x - measured.pad_pt - w, y)
            }
            LegendLocation::OuterRight => {
                let y = match measured.align {
                    GuideAlign::Start => anchor_rect.y,
                    GuideAlign::Center => anchor_rect.center_y() - 0.5 * h,
                    GuideAlign::End => anchor_rect.bottom() - h,
                };
                (anchor_rect.right() + measured.pad_pt, y)
            }
        }
    };

    let box_rect = Rect::new(x, y, w, h);
    layout_legend_in_box(measured, box_rect, theme)
}

pub fn layout_legend_in_box(
    measured: &MeasuredLegend,
    box_rect: Rect,
    theme: &Theme,
) -> LegendLayout {
    let pad_x = measured.box_pad_x_pt;
    let pad_y = measured.box_pad_y_pt;
    let col_gap = measured.col_gap_pt;

    let title = measured.title.as_ref().map(|t| PositionedText {
        text: t.clone(),
        x: box_rect.center_x(),
        y: box_rect.y + pad_y + 0.5 * measured.title_h,
        font_size: measured.fontsize,
        weight: FontWeight::Bold,
        color: measured
            .title_color
            .or(measured.label_color)
            .unwrap_or(theme.label_color),
        align: TextAlign::Center,
        rotation_deg: 0.0,
    });

    let cols = measured.ncols.max(1);
    let nrows = measured.nrows.max(1);
    let mut col_offsets = Vec::with_capacity(measured.col_widths.len());
    let mut cur_x = box_rect.x + pad_x;
    for &cw in &measured.col_widths {
        col_offsets.push(cur_x);
        cur_x += cw + col_gap;
    }

    // Group entry indices by row to support centered ragged rows
    let mut rows_entries: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nrows];
    for i in 0..measured.entries.len() {
        let (r, c) = if measured.col_major {
            (i % nrows, (i / nrows).min(cols.saturating_sub(1)))
        } else {
            (i / cols, i % cols)
        };
        if r < rows_entries.len() {
            rows_entries[r].push((i, c));
        }
    }

    let content_w = (box_rect.width - 2.0 * pad_x).max(0.0);
    let mut items = Vec::with_capacity(measured.entries.len());
    for (r, row_list) in rows_entries.iter().enumerate() {
        let is_ragged = row_list.len() < cols;
        let item_y = box_rect.y
            + pad_y
            + measured.title_total_h
            + r as f64 * (measured.row_height + LEGEND_ROW_GAP_PT);

        if measured.center && is_ragged && !row_list.is_empty() {
            let row_w: f64 = row_list
                .iter()
                .map(|&(idx, _)| measured.item_widths.get(idx).copied().unwrap_or(0.0))
                .sum::<f64>()
                + (row_list.len().saturating_sub(1) as f64) * col_gap;
            let mut rx = box_rect.x + pad_x + 0.5 * (content_w - row_w).max(0.0);
            for &(idx, _) in row_list {
                let entry = &measured.entries[idx];
                let swatch_rect = Rect::new(
                    rx,
                    item_y + 0.5 * (measured.row_height - measured.swatch_height),
                    LEGEND_SWATCH_WIDTH_PT,
                    measured.swatch_height,
                );
                let label_x = rx + LEGEND_SWATCH_WIDTH_PT + LEGEND_SWATCH_GAP_PT;
                let label_y = item_y + 0.5 * measured.row_height;
                items.push(LegendItemLayout {
                    entry: entry.clone(),
                    swatch_rect,
                    label_x,
                    label_y,
                    markersize: entry.markersize,
                    edgecolor: entry.edgecolor,
                    hatch: entry.hatch,
                    text_color: entry.text_color.or(measured.label_color),
                });
                rx += measured.item_widths.get(idx).copied().unwrap_or(0.0) + col_gap;
            }
        } else {
            for &(idx, c) in row_list {
                let entry = &measured.entries[idx];
                let item_x = col_offsets.get(c).copied().unwrap_or(box_rect.x + pad_x);
                let swatch_rect = Rect::new(
                    item_x,
                    item_y + 0.5 * (measured.row_height - measured.swatch_height),
                    LEGEND_SWATCH_WIDTH_PT,
                    measured.swatch_height,
                );
                let label_x = item_x + LEGEND_SWATCH_WIDTH_PT + LEGEND_SWATCH_GAP_PT;
                let label_y = item_y + 0.5 * measured.row_height;
                items.push(LegendItemLayout {
                    entry: entry.clone(),
                    swatch_rect,
                    label_x,
                    label_y,
                    markersize: entry.markersize,
                    edgecolor: entry.edgecolor,
                    hatch: entry.hatch,
                    text_color: entry.text_color.or(measured.label_color),
                });
            }
        }
    }

    LegendLayout {
        box_rect,
        title,
        items,
        frameon: measured.frameon,
        facecolor: measured.facecolor,
        edgecolor: measured.edgecolor,
        explicit_facecolor: measured.explicit_facecolor,
        explicit_edgecolor: measured.explicit_edgecolor,
        framealpha: measured.framealpha,
        fontsize: measured.fontsize,
        fancybox: measured.fancybox,
        shadow: measured.shadow,
        columnspacing_pt: measured.columnspacing_pt,
        pad_pt: measured.custom_pad_pt,
        bbox_to_anchor: measured.bbox_to_anchor,
        bbox_to_anchor_size: measured.bbox_to_anchor_size,
        label_color: measured.label_color,
        title_color: measured.title_color,
    }
}
