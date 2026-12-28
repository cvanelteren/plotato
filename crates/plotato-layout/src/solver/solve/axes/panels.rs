use super::super::super::*;

pub(super) struct PanelBuildParams<'a> {
    pub(super) ax: &'a AxesSpec,
    pub(super) rb: &'a ResolvedAxesBounds,
    pub(super) m: &'a AxesMetrics,
    pub(super) plot_box: Rect,
    pub(super) x_ticks: &'a TickResult,
    pub(super) y_ticks: &'a TickResult,
    pub(super) xtick_top: f64,
    pub(super) x_ticks_on_top: bool,
    pub(super) y_ticks_on_right: bool,
    pub(super) title_deflected_below: bool,
    pub(super) theme: &'a Theme,
}

pub(super) type BuiltAxesPanels = (
    Vec<PanelLayout>,
    Option<f64>,
    Option<f64>,
    bool,
    bool,
    bool,
    bool,
);

pub(super) fn build_axes_panels(params: &PanelBuildParams<'_>) -> BuiltAxesPanels {
    let PanelBuildParams {
        ax,
        rb,
        m,
        plot_box,
        x_ticks,
        y_ticks,
        xtick_top,
        x_ticks_on_top,
        y_ticks_on_right,
        title_deflected_below,
        theme,
    } = *params;
    let mut panel_layouts = Vec::with_capacity(ax.panels.len());
    let last_left_panel = ax
        .panels
        .iter()
        .enumerate()
        .filter(|(_, p)| p.side == Side::Left && p.share)
        .map(|(idx, _)| idx)
        .next_back();
    let last_right_panel = ax
        .panels
        .iter()
        .enumerate()
        .filter(|(_, p)| p.side == Side::Right && p.share)
        .map(|(idx, _)| idx)
        .next_back();
    let last_top_panel = ax
        .panels
        .iter()
        .enumerate()
        .filter(|(_, p)| p.side == Side::Top && p.share)
        .map(|(idx, _)| idx)
        .next_back();
    let last_bottom_panel = ax
        .panels
        .iter()
        .enumerate()
        .filter(|(_, p)| p.side == Side::Bottom && p.share)
        .map(|(idx, _)| idx)
        .next_back();
    let has_shared_left_panels = last_left_panel.is_some();
    let has_shared_right_panels = last_right_panel.is_some();
    let has_shared_top_panels = last_top_panel.is_some();
    let has_shared_bottom_panels = last_bottom_panel.is_some();

    let mut p_right = plot_box.right() + m.twin_x_space + m.sec_axes.right;
    let mut p_left = plot_box.x - m.sec_axes.left;
    let mut p_top = plot_box.y
        - m.twin_y_space
        - m.sec_axes.top
        - if title_deflected_below {
            xtick_top + m.extra_pad.top + m.top_text_space
        } else {
            0.0
        };
    let mut p_bottom = plot_box.bottom() + m.sec_axes.bottom;
    let mut outermost_left_x: Option<f64> = None;
    let mut outermost_bottom_y: Option<f64> = None;

    for (p_idx, panel) in ax.panels.iter().enumerate() {
        let pw = if panel.width_pt.is_finite() {
            panel.width_pt.max(1.0)
        } else {
            1.0
        };
        let gap = compute_panel_gap_pt(panel, ax, m, theme);
        let outer_extra = panel_outer_extra_pt(panel, theme);
        let panel_box = match panel.side {
            Side::Right => {
                let r = Rect::new(p_right + gap, plot_box.y, pw, plot_box.height);
                p_right += gap + pw + outer_extra;
                r
            }
            Side::Left => {
                let r = Rect::new(p_left - gap - pw, plot_box.y, pw, plot_box.height);
                p_left -= gap + pw + outer_extra;
                if panel.share {
                    outermost_left_x = Some(r.x);
                }
                r
            }
            Side::Top => {
                let r = Rect::new(plot_box.x, p_top - gap - pw, plot_box.width, pw);
                p_top -= gap + pw + outer_extra;
                r
            }
            Side::Bottom => {
                let r = Rect::new(plot_box.x, p_bottom + gap, plot_box.width, pw);
                p_bottom += gap + pw + outer_extra;
                if panel.share {
                    outermost_bottom_y = Some(r.bottom());
                }
                r
            }
        };
        let mut p_axes = build_panel_axes_layout(panel, &rb.panel_bounds[p_idx], panel_box, theme);
        let same_y_bounds = (rb.panel_bounds[p_idx].y_bounds.0 - rb.y_bounds.0).abs() < 1e-9
            && (rb.panel_bounds[p_idx].y_bounds.1 - rb.y_bounds.1).abs() < 1e-9;
        let same_x_bounds = (rb.panel_bounds[p_idx].x_bounds.0 - rb.x_bounds.0).abs() < 1e-9
            && (rb.panel_bounds[p_idx].x_bounds.1 - rb.x_bounds.1).abs() < 1e-9;

        if matches!(panel.side, Side::Left | Side::Right)
            && panel.share
            && panel.axes.config.yticks.is_none()
            && panel.axes.config.y_locator.is_none()
            && same_y_bounds
        {
            p_axes.y_ticks = y_ticks.clone();
        }
        if matches!(panel.side, Side::Top | Side::Bottom)
            && panel.share
            && panel.axes.config.xticks.is_none()
            && panel.axes.config.x_locator.is_none()
            && same_x_bounds
        {
            p_axes.x_ticks = x_ticks.clone();
        }

        if panel.side == Side::Left && panel.share {
            if !y_ticks_on_right && Some(p_idx) == last_left_panel {
                p_axes.show_y_ticklabels = rb.show_y_ticklabels;
            } else {
                p_axes.show_y_ticklabels = false;
            }
        } else if panel.side == Side::Right && panel.share {
            if y_ticks_on_right && Some(p_idx) == last_right_panel {
                p_axes.show_y_ticklabels = rb.show_y_ticklabels;
                p_axes.y_tick_loc = Some(Side::Right);
            } else {
                p_axes.show_y_ticklabels = false;
            }
        } else if panel.side == Side::Bottom && panel.share {
            if !x_ticks_on_top && Some(p_idx) == last_bottom_panel {
                p_axes.show_x_ticklabels = rb.show_x_ticklabels;
            } else {
                p_axes.show_x_ticklabels = false;
            }
        } else if panel.side == Side::Top && panel.share {
            if x_ticks_on_top && Some(p_idx) == last_top_panel {
                p_axes.show_x_ticklabels = rb.show_x_ticklabels;
                p_axes.x_tick_loc = Some(Side::Top);
            } else {
                p_axes.show_x_ticklabels = false;
            }
        }
        panel_layouts.push(PanelLayout {
            side: panel.side,
            axes: Box::new(p_axes),
        });
    }

    (
        panel_layouts,
        outermost_left_x,
        outermost_bottom_y,
        has_shared_left_panels,
        has_shared_right_panels,
        has_shared_top_panels,
        has_shared_bottom_panels,
    )
}

pub(super) fn build_extra_titles(
    ax: &AxesSpec,
    plot_box: Rect,
    outer_ty: f64,
    abc: (bool, Option<AbcLocation>, f64),
    title_style: (FontWeight, plotato_style::Color),
    theme: &Theme,
) -> Vec<PositionedText> {
    let (has_abc_label, ax_abc_loc, abc_w) = abc;
    let (eff_title_weight, eff_title_color) = title_style;
    let mut extra_titles = Vec::new();
    let outer_abc_offset =
        if has_abc_label && matches!(ax_abc_loc, Some(AbcLocation::UpperLeftOuter)) {
            abc_w + 4.0
        } else {
            0.0
        };
    if let Some(t) = ax
        .config
        .ltitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: plot_box.x + outer_abc_offset,
            y: outer_ty,
            font_size: theme.title_size,
            weight: eff_title_weight,
            color: eff_title_color,
            align: TextAlign::Left,
            rotation_deg: 0.0,
        });
    }
    if let Some(t) = ax
        .config
        .rtitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: plot_box.right(),
            y: outer_ty,
            font_size: theme.title_size,
            weight: eff_title_weight,
            color: eff_title_color,
            align: TextAlign::Right,
            rotation_deg: 0.0,
        });
    }
    let in_pad = 5.0;
    let is_bold_t = eff_title_weight == FontWeight::Bold;
    let inner_specs: [(&Option<String>, f64, bool, TextAlign); 6] = [
        (
            &ax.config.ultitle,
            plot_box.x + in_pad,
            true,
            TextAlign::Left,
        ),
        (
            &ax.config.uctitle,
            plot_box.center_x(),
            true,
            TextAlign::Center,
        ),
        (
            &ax.config.urtitle,
            plot_box.right() - in_pad,
            true,
            TextAlign::Right,
        ),
        (
            &ax.config.lltitle,
            plot_box.x + in_pad,
            false,
            TextAlign::Left,
        ),
        (
            &ax.config.lctitle,
            plot_box.center_x(),
            false,
            TextAlign::Center,
        ),
        (
            &ax.config.lrtitle,
            plot_box.right() - in_pad,
            false,
            TextAlign::Right,
        ),
    ];
    for (opt_s, tx, is_top, align) in inner_specs {
        if let Some(t) = opt_s.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let (_, th) = measure_text(t, theme.title_size, is_bold_t, theme);
            let ty = if is_top {
                plot_box.y + in_pad + 0.5 * th
            } else {
                plot_box.bottom() - in_pad - 0.5 * th
            };
            extra_titles.push(PositionedText {
                text: t.to_string(),
                x: tx,
                y: ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align,
                rotation_deg: 0.0,
            });
        }
    }
    extra_titles
}
