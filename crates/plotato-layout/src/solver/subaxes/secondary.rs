use super::super::*;

pub(in crate::solver) fn measure_secondary_axis(
    sec: &SecondaryAxisSpec,
    host_ax: &AxesSpec,
    tick_mark: f64,
    theme: &Theme,
    m: &mut AxesMetrics,
) -> SecondaryAxisMetric {
    let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
    let host_scale = if horizontal {
        &host_ax.config.xscale
    } else {
        &host_ax.config.yscale
    };

    let finite_vals: Vec<(usize, f64)> = sec
        .tick_values
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    let step = if finite_vals.len() >= 2 {
        (finite_vals[finite_vals.len() - 1].1 - finite_vals[0].1).abs()
            / (finite_vals.len() - 1) as f64
    } else {
        1.0
    };

    let ticks: Vec<(f64, String)> = finite_vals
        .into_iter()
        .map(|(idx, v)| {
            let lbl = sec
                .tick_labels
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format_tick(v, host_scale, step));
            (v, lbl)
        })
        .collect();

    let tick_space = if !ticks.is_empty() {
        if horizontal {
            let mut max_h = 0.0_f64;
            for (i, (_, lbl)) in ticks.iter().enumerate() {
                let (tw, th) = measure_text(lbl, theme.tick_label_size, false, theme);
                max_h = max_h.max(th);
                if i == 0 {
                    m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw);
                }
                if i + 1 == ticks.len() {
                    m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw);
                }
            }
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let mut max_w = 0.0_f64;
            for (i, (_, lbl)) in ticks.iter().enumerate() {
                let (tw, th) = measure_text(lbl, theme.tick_label_size, false, theme);
                max_w = max_w.max(tw);
                if i == 0 {
                    m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th);
                }
                if i + 1 == ticks.len() {
                    m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th);
                }
            }
            tick_mark + theme.tick_major_pad + max_w
        }
    } else {
        0.0
    };

    let label = sec
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (label_h, label_space) = if let Some(lbl) = label.as_deref() {
        let (_, h) = measure_text(lbl, theme.label_size, false, theme);
        (h, theme.label_pad + h)
    } else {
        (0.0, 0.0)
    };

    SecondaryAxisMetric {
        side: sec.side,
        ticks,
        tick_space,
        label,
        label_h,
        label_space,
    }
}

pub(in crate::solver) fn build_secondary_axes_layouts(
    plot_box: Rect,
    m: &AxesMetrics,
    theme: &Theme,
) -> Vec<SecondaryAxisLayout> {
    let mut top_off = m.twin_y_space;
    let mut right_off = m.twin_x_space;
    let mut bottom_off = m.xtick_space + m.xlabel_space;
    let mut left_off = m.ytick_space + m.ylabel_space;

    let mut out = Vec::with_capacity(m.sec_axis_metrics.len());
    for sm in &m.sec_axis_metrics {
        let label = sm.label.as_ref().map(|text| match sm.side {
            Side::Top => PositionedText {
                text: text.clone(),
                x: plot_box.center_x(),
                y: plot_box.y - top_off - sm.tick_space - theme.label_pad - 0.5 * sm.label_h,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
            Side::Bottom => PositionedText {
                text: text.clone(),
                x: plot_box.center_x(),
                y: plot_box.bottom()
                    + bottom_off
                    + sm.tick_space
                    + theme.label_pad
                    + 0.5 * sm.label_h,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
            Side::Right => PositionedText {
                text: text.clone(),
                x: plot_box.right()
                    + right_off
                    + sm.tick_space
                    + theme.label_pad
                    + 0.5 * sm.label_h,
                y: plot_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            },
            Side::Left => PositionedText {
                text: text.clone(),
                x: plot_box.x - left_off - sm.tick_space - theme.label_pad - 0.5 * sm.label_h,
                y: plot_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            },
        });

        let total = sm.tick_space + sm.label_space;
        match sm.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }

        out.push(SecondaryAxisLayout {
            side: sm.side,
            ticks: sm.ticks.clone(),
            label,
        });
    }
    out
}
