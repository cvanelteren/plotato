//! Cartesian spine geometry resolution and SVG spine emission.

use super::super::push_spine_line;
use crate::chrome::CartesianChromeFlags;
use crate::util::{ChromeKind, DataMapper2D, chrome_mark, chrome_tag_since};
use plotato_core::axes_chrome::spines::{
    CartesianSpineInput, ResolvedCartesianSpines, resolve_cartesian_spines,
};
use plotato_core::display_list::DisplayRect;
use plotato_core::{AxesSpec, Side};
use plotato_layout::AxesLayout;
use plotato_style::Theme;

pub(super) type SpineGeometry = ResolvedCartesianSpines;

#[derive(Clone, Copy)]
pub(super) struct SpineFlags {
    pub(super) is_inset: bool,
    pub(super) has_twin_x: bool,
    pub(super) has_twin_y: bool,
}

pub(super) fn render_spines(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    _mapper: &DataMapper2D<'_>,
    theme: &Theme,
    flags: SpineFlags,
    chrome: &CartesianChromeFlags,
) -> SpineGeometry {
    let pb = al.plot_box;
    let twin_x_on_default_right = flags.has_twin_x
        && al.twin_x.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Right) == Side::Right
                && tl
                    .spine_pos_pt
                    .is_none_or(|p| (p - pb.right()).abs() <= 1e-6)
        });
    let twin_y_on_default_top = flags.has_twin_y
        && al.twin_y.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Top) == Side::Top
                && tl.spine_pos_pt.is_none_or(|p| (p - pb.y).abs() <= 1e-6)
        });

    let g = resolve_cartesian_spines(&CartesianSpineInput {
        ax,
        plot_box: DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        theme,
        is_inset: flags.is_inset,
        twin_x_on_default_right,
        twin_y_on_default_top,
        spine_x_bounds: al.spine_x_bounds,
        spine_y_bounds: al.spine_y_bounds,
        x_spine_loc: al.x_spine_loc.as_deref(),
        y_spine_loc: al.y_spine_loc.as_deref(),
        spine_offsets: &al.spine_offsets,
        spine_linewidth: al.spine_linewidth,
        spine_lw_left: al.spine_lw_left,
        spine_lw_right: al.spine_lw_right,
        spine_lw_bottom: al.spine_lw_bottom,
        spine_lw_top: al.spine_lw_top,
        x_tick_loc: al.x_tick_loc,
        y_tick_loc: al.y_tick_loc,
    });

    if g.sy1 > g.sy0 && g.lw_left > 0.0 {
        if g.y_spine_centered && !g.has_left_offset {
            let c = ax.config.spine_color_left.unwrap_or(g.y_edge_col);
            if g.spines.left && c.a > 0.0 {
                let cm = chrome_mark(out, chrome.spine_left);
                push_spine_line(out, g.y_spine_x, g.sy0, g.y_spine_x, g.sy1, c, g.lw_left);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        } else if g.spines.left && g.left_c.a > 0.0 {
            let cm = chrome_mark(out, chrome.spine_left);
            push_spine_line(
                out,
                g.left_spine_x,
                g.sy0,
                g.left_spine_x,
                g.sy1,
                g.left_c,
                g.lw_left,
            );
            chrome_tag_since(out, cm, ChromeKind::Stroke);
        }
    }
    if g.sx1 > g.sx0 {
        if g.lw_bottom > 0.0 {
            if g.x_spine_centered && !g.has_bottom_offset {
                let c = ax.config.spine_color_bottom.unwrap_or(g.x_edge_col);
                if g.spines.bottom && c.a > 0.0 {
                    let cm = chrome_mark(out, chrome.spine_bottom);
                    push_spine_line(out, g.sx0, g.x_spine_y, g.sx1, g.x_spine_y, c, g.lw_bottom);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            } else if g.spines.bottom && g.bottom_c.a > 0.0 {
                let cm = chrome_mark(out, chrome.spine_bottom);
                push_spine_line(
                    out,
                    g.sx0,
                    g.bottom_spine_y,
                    g.sx1,
                    g.bottom_spine_y,
                    g.bottom_c,
                    g.lw_bottom,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
        if g.draw_top && g.lw_top > 0.0 && g.top_c.a > 0.0 {
            let cm = chrome_mark(out, chrome.spine_top);
            push_spine_line(
                out,
                g.sx0,
                g.top_spine_y,
                g.sx1,
                g.top_spine_y,
                g.top_c,
                g.lw_top,
            );
            chrome_tag_since(out, cm, ChromeKind::Stroke);
        }
    }
    if g.sy1 > g.sy0 && g.draw_right && g.lw_right > 0.0 && g.right_c.a > 0.0 {
        let cm = chrome_mark(out, chrome.spine_right);
        push_spine_line(
            out,
            g.right_spine_x,
            g.sy0,
            g.right_spine_x,
            g.sy1,
            g.right_c,
            g.lw_right,
        );
        chrome_tag_since(out, cm, ChromeKind::Stroke);
    }

    g
}
