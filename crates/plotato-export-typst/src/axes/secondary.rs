use crate::helpers::{TypstLabel, push_positioned};
use plotato_core::AxesSpec;
use plotato_core::axes_chrome::secondary::{
    SecondaryAxisView, SecondaryHostMetrics, plan_secondary_axes,
};
use plotato_core::display_list::DisplayRect;
use plotato_layout::AxesLayout;
use plotato_style::{FontWeight, Theme};
use std::borrow::Cow;

pub(super) fn collect_secondary_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let views: Vec<SecondaryAxisView<'a>> = al
        .secondary_axes
        .iter()
        .map(|sec| SecondaryAxisView {
            side: sec.side,
            ticks: &sec.ticks,
            label_text: sec.label.as_ref().map(|l| l.text.as_str()),
        })
        .collect();
    let host = SecondaryHostMetrics {
        ax,
        plot_box: DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        show_x_ticklabels: al.show_x_ticklabels,
        show_y_ticklabels: al.show_y_ticklabels,
        x_major: &al.x_ticks.major,
        y_major: &al.y_ticks.major,
        xlabel_text: al.xlabel.as_ref().map(|l| l.text.as_str()),
        ylabel_text: al.ylabel.as_ref().map(|l| l.text.as_str()),
        twin_x: al.twin_x.as_deref().map(|tx| {
            (
                tx.ticks.major.as_slice(),
                tx.label.as_ref().map(|l| l.text.as_str()),
            )
        }),
        twin_y: al.twin_y.as_deref().map(|ty| {
            (
                ty.ticks.major.as_slice(),
                ty.label.as_ref().map(|l| l.text.as_str()),
            )
        }),
    };

    let planned = plan_secondary_axes(&host, &views, theme);
    for (sec, plan) in al.secondary_axes.iter().zip(planned) {
        for lbl in plan.labels {
            out.push(TypstLabel {
                text: Cow::Borrowed(lbl.text),
                x: lbl.x_pt,
                y: lbl.y_pt,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: lbl.align,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: true,
            });
        }
        if let Some(lbl) = &sec.label {
            push_positioned(out, lbl);
        }
    }
}
