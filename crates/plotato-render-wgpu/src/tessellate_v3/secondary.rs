//! Secondary axes (outward ticks, spines, tick labels, and axis labels) tessellation.

use plotato_core::AxesSpec;
use plotato_core::axes_chrome::secondary::{
    SecondaryAxisView, SecondaryHostMetrics, plan_secondary_axes,
};
use plotato_core::display_list::DisplayRect;
use plotato_layout::AxesLayout;
use plotato_style::FontWeight;

use crate::tessellate::{SceneBuilder, color_to_arr, push_positioned_label};
use crate::text::TextLabel;

pub(crate) fn tessellate_secondary_axes(sb: &mut SceneBuilder<'_>, ax: &AxesSpec, al: &AxesLayout) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let theme = sb.theme;
    let views: Vec<SecondaryAxisView<'_>> = al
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

    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_lw = theme.tick_major_width;

    let planned = plan_secondary_axes(&host, &views, theme);
    for (sec, plan) in al.secondary_axes.iter().zip(planned) {
        if edge_lw > 0.0 && edge_col[3] > 0.0 {
            let (x0, y0, x1, y1) = plan.spine;
            if plan.horizontal {
                sb.b2
                    .push_line_segment(x0 - hw, y0, x1 + hw, y1, edge_lw, edge_col);
            } else {
                sb.b2
                    .push_line_segment(x0, y0 - hw, x1, y1 + hw, edge_lw, edge_col);
            }
        }
        for (x0, y0, x1, y1) in plan.ticks {
            sb.b2.push_line_segment(x0, y0, x1, y1, tick_lw, tick_col);
        }
        for lbl in plan.labels {
            sb.labels.push(TextLabel {
                text: lbl.text.to_owned(),
                x_pt: lbl.x_pt,
                y_pt: lbl.y_pt,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: lbl.align,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            });
        }
        if let Some(lbl) = &sec.label {
            push_positioned_label(&mut sb.labels, lbl);
        }
    }
}
