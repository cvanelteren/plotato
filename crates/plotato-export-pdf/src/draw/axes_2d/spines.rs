//! 2D axes spine geometry resolution and drawing.

use super::super::prelude::*;
use super::super::primitives::{push_line_to_builder, stroke_builder, stroke_line};
use super::Axes2dCtx;

pub(super) struct SpineGeometry {
    pub(super) sx0: f64,
    pub(super) sx1: f64,
    pub(super) sy0: f64,
    pub(super) sy1: f64,
    pub(super) draw_x_bottom: bool,
    pub(super) draw_x_top: bool,
    pub(super) y_xspine: f64,
    pub(super) draw_y_left: bool,
    pub(super) draw_y_right: bool,
    pub(super) x_yspine: f64,
    pub(super) x_tick_col: Color,
    pub(super) y_tick_col: Color,
    pub(super) x_minor_tick_col: Color,
    pub(super) y_minor_tick_col: Color,
    pub(super) x_tick_label_col: Color,
    pub(super) y_tick_label_col: Color,
}

pub(super) fn draw_spines(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>) -> SpineGeometry {
    let ax = ctx.ax;
    let ax_layout = ctx.ax_layout;
    let theme = ctx.theme;
    let pb = ax_layout.plot_box;

    let mut spines = if ax.config.axis_on && ax.config.frame_on {
        ax.config.spines.unwrap_or(theme.axes_spines)
    } else {
        plotato_style::SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        }
    };
    if ax.config.axis_on && ax.config.frame_on && ax.twin_x.is_some() && ax.config.spines.is_none()
    {
        spines.right = true;
    }
    if ax.config.axis_on && ax.config.frame_on && ax.twin_y.is_some() && ax.config.spines.is_none()
    {
        spines.top = true;
    }
    let lw = ax_layout
        .spine_linewidth
        .or(ax.config.spine_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.axes_linewidth);
    let lw_left = ax_layout
        .spine_lw_left
        .or(ax.config.spine_lw_left)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(lw);
    let lw_right = ax_layout
        .spine_lw_right
        .or(ax.config.spine_lw_right)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(lw);
    let lw_bottom = ax_layout
        .spine_lw_bottom
        .or(ax.config.spine_lw_bottom)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(lw);
    let lw_top = ax_layout
        .spine_lw_top
        .or(ax.config.spine_lw_top)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(lw);
    let ec = theme.axes_edgecolor;

    // Spine clipping bounds in canvas points
    let x_sb = ax_layout.spine_x_bounds.or(ax.config.x_bounds);
    let y_sb = ax_layout.spine_y_bounds.or(ax.config.y_bounds);
    let (sx0, sx1, x_clipped) = if let Some((lo, hi)) = x_sb
        && let (Some(p0), Some(p1)) = (ctx.mapper.map_x(lo), ctx.mapper.map_x(hi))
    {
        (
            p0.min(p1).clamp(pb.x, pb.right()),
            p0.max(p1).clamp(pb.x, pb.right()),
            true,
        )
    } else {
        (pb.x, pb.right(), false)
    };
    let (sy0, sy1, y_clipped) = if let Some((lo, hi)) = y_sb
        && let (Some(p0), Some(p1)) = (ctx.mapper.map_y(lo), ctx.mapper.map_y(hi))
    {
        (
            p0.min(p1).clamp(pb.y, pb.bottom()),
            p0.max(p1).clamp(pb.y, pb.bottom()),
            true,
        )
    } else {
        (pb.y, pb.bottom(), false)
    };

    let x_loc = ax_layout
        .x_spine_loc
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());
    let y_loc = ax_layout
        .y_spine_loc
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());

    let (draw_x_bottom, draw_x_top, y_xspine) = match x_loc.as_deref() {
        Some("zero") => {
            let yz = ctx
                .mapper
                .map_y(0.0)
                .map(|y| y.clamp(pb.y, pb.bottom()))
                .unwrap_or(pb.bottom());
            (true, ax.twin_y.is_some(), yz)
        }
        Some("center") => (true, ax.twin_y.is_some(), pb.center_y()),
        Some("top") => (false, true, pb.y),
        Some("neither" | "none") => (false, ax.twin_y.is_some(), pb.bottom()),
        _ => (spines.bottom, spines.top, pb.bottom()),
    };

    let (draw_y_left, draw_y_right, x_yspine) = match y_loc.as_deref() {
        Some("zero") => {
            let xz = ctx
                .mapper
                .map_x(0.0)
                .map(|x| x.clamp(pb.x, pb.right()))
                .unwrap_or(pb.x);
            (true, ax.twin_x.is_some(), xz)
        }
        Some("center") => (true, ax.twin_x.is_some(), pb.center_x()),
        Some("right") => (false, true, pb.right()),
        Some("neither" | "none") => (false, ax.twin_x.is_some(), pb.x),
        _ => (spines.left, spines.right, pb.x),
    };

    let all_spines_col = if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
        ax.config.x_color
    } else {
        None
    };
    let x_ec = ax.config.x_color.unwrap_or(ec);
    let y_ec = ax.config.y_color.unwrap_or(ec);
    let x_tick_col = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_col = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_minor_tick_col = ax.config.tick_minor_color_x.unwrap_or(x_tick_col);
    let y_minor_tick_col = ax.config.tick_minor_color_y.unwrap_or(y_tick_col);
    let x_tick_label_col = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_label_col = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_tick_on_top = match ax_layout.x_tick_loc {
        Some(Side::Top) => true,
        Some(Side::Bottom) => false,
        _ => matches!(x_loc.as_deref(), Some("top")),
    };
    let y_tick_on_right = match ax_layout.y_tick_loc {
        Some(Side::Right) => true,
        Some(Side::Left) => false,
        _ => matches!(y_loc.as_deref(), Some("right")),
    };

    let x_cap = if x_clipped {
        LineCap::Butt
    } else {
        LineCap::Square
    };
    let y_cap = if y_clipped {
        LineCap::Butt
    } else {
        LineCap::Square
    };

    type SpineSeg = ([f64; 2], [f64; 2], Color, f64, LineCap);
    let mut segs: Vec<SpineSeg> = Vec::with_capacity(4);
    if draw_y_left && sy1 > sy0 && lw_left > 0.0 {
        let lc = ax
            .config
            .spine_color_left
            .unwrap_or_else(|| all_spines_col.unwrap_or(if y_tick_on_right { ec } else { y_ec }));
        segs.push(([x_yspine, sy0], [x_yspine, sy1], lc, lw_left, y_cap));
    }
    if draw_y_right && sy1 > sy0 && lw_right > 0.0 {
        let rc = ax
            .config
            .spine_color_right
            .unwrap_or_else(|| all_spines_col.unwrap_or(if y_tick_on_right { y_ec } else { ec }));
        segs.push(([pb.right(), sy0], [pb.right(), sy1], rc, lw_right, y_cap));
    }
    if draw_x_bottom && sx1 > sx0 && lw_bottom > 0.0 {
        let bc = ax
            .config
            .spine_color_bottom
            .unwrap_or_else(|| all_spines_col.unwrap_or(if x_tick_on_top { ec } else { x_ec }));
        segs.push(([sx0, y_xspine], [sx1, y_xspine], bc, lw_bottom, x_cap));
    }
    if draw_x_top && sx1 > sx0 && lw_top > 0.0 {
        let tc = ax
            .config
            .spine_color_top
            .unwrap_or_else(|| all_spines_col.unwrap_or(if x_tick_on_top { x_ec } else { ec }));
        segs.push(([sx0, pb.y], [sx1, pb.y], tc, lw_top, x_cap));
    }
    if let Some(&(_, _, c0, w0, cap0)) = segs.first() {
        let uniform = c0.a >= 1.0
            && segs
                .iter()
                .all(|&(_, _, c, w, cap)| c.to_rgba8() == c0.to_rgba8() && w == w0 && cap == cap0);
        if uniform && segs.len() > 1 {
            let mut spb = PathBuilder::new();
            for &(a, b, _, _, _) in &segs {
                push_line_to_builder(&mut spb, a, b);
            }
            stroke_builder(surface, spb, c0, w0, &[], cap0, LineJoin::Miter);
        } else {
            for (a, b, c, w, cap) in segs {
                stroke_line(surface, a, b, c, w, &[], cap);
            }
        }
    }

    SpineGeometry {
        sx0,
        sx1,
        sy0,
        sy1,
        draw_x_bottom,
        draw_x_top,
        y_xspine,
        draw_y_left,
        draw_y_right,
        x_yspine,
        x_tick_col,
        y_tick_col,
        x_minor_tick_col,
        y_minor_tick_col,
        x_tick_label_col,
        y_tick_label_col,
    }
}
