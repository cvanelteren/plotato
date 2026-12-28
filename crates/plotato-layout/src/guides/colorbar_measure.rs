use plotato_core::{
    ColorNorm, ColorbarExtend, ColorbarInset, FormatterSpec, GuideAlign, LocatorSpec, ScaleKind,
    Side, Tick, TickResult, compute_ticks_with_spec, format_tick, format_tick_with_spec,
};
use plotato_style::{FontWeight, Theme, TickDirection, em_to_pt, inches_to_pt};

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
