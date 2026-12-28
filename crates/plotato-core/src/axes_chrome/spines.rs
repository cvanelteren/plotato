//! Shared Cartesian host spine geometry, linewidth, and color resolution.

use crate::display_list::DisplayRect;
use crate::render_math::{map_axis_x, map_axis_y};
use crate::{AxesSpec, Side, SpineOffset};
use plotato_style::{Color, SpineVisibility, Theme};

use super::resolve_spine_coord_rect;

/// Input parameters required to resolve Cartesian host axes spines and tick colors.
pub struct CartesianSpineInput<'a> {
    /// Host axes specification.
    pub ax: &'a AxesSpec,
    /// Plot box in points.
    pub plot_box: DisplayRect,
    /// Data x-bounds `(xmin, xmax)`.
    pub x_bounds: (f64, f64),
    /// Data y-bounds `(ymin, ymax)`.
    pub y_bounds: (f64, f64),
    /// Active theme.
    pub theme: &'a Theme,
    /// Whether this axes is an inset (defaults to all four spines visible).
    pub is_inset: bool,
    /// Whether a twin-X axis sits on the default right spine.
    pub twin_x_on_default_right: bool,
    /// Whether a twin-Y axis sits on the default top spine.
    pub twin_y_on_default_top: bool,
    /// Optional layout-level X spine bounds override.
    pub spine_x_bounds: Option<(f64, f64)>,
    /// Optional layout-level Y spine bounds override.
    pub spine_y_bounds: Option<(f64, f64)>,
    /// Optional layout-level X spine location (`"zero"`, `"center"`, `"top"`, ...).
    pub x_spine_loc: Option<&'a str>,
    /// Optional layout-level Y spine location (`"zero"`, `"center"`, `"right"`, ...).
    pub y_spine_loc: Option<&'a str>,
    /// Layout-level spine offsets.
    pub spine_offsets: &'a [SpineOffset],
    /// Optional layout-level spine linewidth overrides.
    pub spine_linewidth: Option<f64>,
    /// Optional layout-level left spine linewidth override.
    pub spine_lw_left: Option<f64>,
    /// Optional layout-level right spine linewidth override.
    pub spine_lw_right: Option<f64>,
    /// Optional layout-level bottom spine linewidth override.
    pub spine_lw_bottom: Option<f64>,
    /// Optional layout-level top spine linewidth override.
    pub spine_lw_top: Option<f64>,
    /// Optional X tick placement override (`Top` or `Bottom`).
    pub x_tick_loc: Option<Side>,
    /// Optional Y tick placement override (`Left` or `Right`).
    pub y_tick_loc: Option<Side>,
}

/// Resolved Cartesian host spine geometry, linewidths, spine colors, and tick colors.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedCartesianSpines {
    /// Base spine visibility flags.
    pub spines: SpineVisibility,
    /// Whether the right spine is drawn (including default-right twin-X).
    pub draw_right: bool,
    /// Whether the top spine is drawn (including default-top twin-Y).
    pub draw_top: bool,
    /// Clipped horizontal spine range start in points.
    pub sx0: f64,
    /// Clipped horizontal spine range end in points.
    pub sx1: f64,
    /// Clipped vertical spine range start in points.
    pub sy0: f64,
    /// Clipped vertical spine range end in points.
    pub sy1: f64,
    /// Whether the X spine uses `"zero"` or `"center"`/`"centre"`.
    pub x_spine_centered: bool,
    /// Whether the Y spine uses `"zero"` or `"center"`/`"centre"`.
    pub y_spine_centered: bool,
    /// Resolved Y-coordinate of the primary X spine.
    pub x_spine_y: f64,
    /// Resolved X-coordinate of the primary Y spine.
    pub y_spine_x: f64,
    /// Whether an explicit left spine offset is active.
    pub has_left_offset: bool,
    /// Whether an explicit bottom spine offset is active.
    pub has_bottom_offset: bool,
    /// Final X-coordinate of the left spine.
    pub left_spine_x: f64,
    /// Final X-coordinate of the right spine.
    pub right_spine_x: f64,
    /// Final Y-coordinate of the bottom spine.
    pub bottom_spine_y: f64,
    /// Final Y-coordinate of the top spine.
    pub top_spine_y: f64,
    /// Resolved left spine linewidth in points.
    pub lw_left: f64,
    /// Resolved right spine linewidth in points.
    pub lw_right: f64,
    /// Resolved bottom spine linewidth in points.
    pub lw_bottom: f64,
    /// Resolved top spine linewidth in points.
    pub lw_top: f64,
    /// Resolved X-axis edge color (for centered bottom spine fallback).
    pub x_edge_col: Color,
    /// Resolved Y-axis edge color (for centered left spine fallback).
    pub y_edge_col: Color,
    /// Resolved left spine color.
    pub left_c: Color,
    /// Resolved right spine color.
    pub right_c: Color,
    /// Resolved bottom spine color.
    pub bottom_c: Color,
    /// Resolved top spine color.
    pub top_c: Color,
    /// Resolved X major tick color.
    pub x_tick_col: Color,
    /// Resolved Y major tick color.
    pub y_tick_col: Color,
    /// Resolved X minor tick color.
    pub x_minor_tick_col: Color,
    /// Resolved Y minor tick color.
    pub y_minor_tick_col: Color,
    /// Resolved X tick label color.
    pub x_tick_label_col: Color,
    /// Resolved Y tick label color.
    pub y_tick_label_col: Color,
}

/// Resolve all Cartesian host spine geometry, linewidths, and colors.
pub fn resolve_cartesian_spines(inp: &CartesianSpineInput<'_>) -> ResolvedCartesianSpines {
    let ax = inp.ax;
    let pb = inp.plot_box;
    let theme = inp.theme;

    let default_spines = if inp.is_inset {
        SpineVisibility {
            left: true,
            right: true,
            top: true,
            bottom: true,
        }
    } else {
        theme.axes_spines
    };
    let spines = if ax.config.axis_on && ax.config.frame_on {
        ax.config.spines.unwrap_or(default_spines)
    } else {
        SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        }
    };
    let draw_right = spines.right
        || (inp.twin_x_on_default_right
            && ax
                .twin_x
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.right)
                .unwrap_or(true));
    let draw_top = spines.top
        || (inp.twin_y_on_default_top
            && ax
                .twin_y
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.top)
                .unwrap_or(true));

    let map_x = |x: f64| {
        map_axis_x(
            x,
            pb.x,
            pb.width,
            inp.x_bounds,
            &ax.config.xscale,
            ax.config.invert_x,
        )
    };
    let map_y = |y: f64| {
        map_axis_y(
            y,
            pb.y,
            pb.height,
            inp.y_bounds,
            &ax.config.yscale,
            ax.config.invert_y,
        )
    };

    let x_sb = inp.spine_x_bounds.or(ax.config.x_bounds);
    let y_sb = inp.spine_y_bounds.or(ax.config.y_bounds);
    let (sx0, sx1) = if let Some((bx0, bx1)) = x_sb {
        let mx0 = map_x(bx0);
        let mx1 = map_x(bx1);
        if mx0.is_finite() && mx1.is_finite() {
            (
                mx0.min(mx1).clamp(pb.x, pb.right()),
                mx0.max(mx1).clamp(pb.x, pb.right()),
            )
        } else {
            (pb.x, pb.right())
        }
    } else {
        (pb.x, pb.right())
    };
    let (sy0, sy1) = if let Some((by0, by1)) = y_sb {
        let my0 = map_y(by0);
        let my1 = map_y(by1);
        if my0.is_finite() && my1.is_finite() {
            (
                my0.min(my1).clamp(pb.y, pb.bottom()),
                my0.max(my1).clamp(pb.y, pb.bottom()),
            )
        } else {
            (pb.y, pb.bottom())
        }
    } else {
        (pb.y, pb.bottom())
    };

    let x_spine_centered = inp.x_spine_loc.is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = inp.y_spine_loc.is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match inp.x_spine_loc.map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = map_y(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.y + 0.5 * pb.height
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match inp.y_spine_loc.map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = map_x(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.x + 0.5 * pb.width
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let edge_col = theme.axes_edgecolor;
    let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
    let raw_spine_lw = inp
        .spine_linewidth
        .or(ax.config.spine_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.axes_linewidth);
    let resolve_side_lw = |side_ov: Option<f64>| -> f64 {
        let raw = side_ov
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(raw_spine_lw);
        if raw.is_finite() && raw > 0.0 {
            raw.min(max_spine_lw)
        } else {
            0.0
        }
    };
    let lw_left = resolve_side_lw(inp.spine_lw_left.or(ax.config.spine_lw_left));
    let lw_right = resolve_side_lw(inp.spine_lw_right.or(ax.config.spine_lw_right));
    let lw_bottom = resolve_side_lw(inp.spine_lw_bottom.or(ax.config.spine_lw_bottom));
    let lw_top = resolve_side_lw(inp.spine_lw_top.or(ax.config.spine_lw_top));

    let all_spines_col = if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
        ax.config.x_color
    } else {
        None
    };
    let x_edge_col = ax.config.x_color.unwrap_or(edge_col);
    let y_edge_col = ax.config.y_color.unwrap_or(edge_col);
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
    let x_on_top = inp.x_tick_loc == Some(Side::Top);
    let y_on_right = inp.y_tick_loc == Some(Side::Right);

    let has_left_offset = inp.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = inp.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let left_spine_x = if has_left_offset {
        resolve_spine_coord_rect(pb, Side::Left, inp.spine_offsets)
    } else if y_spine_centered {
        y_spine_x
    } else {
        pb.x
    };
    let right_spine_x = resolve_spine_coord_rect(pb, Side::Right, inp.spine_offsets);
    let bottom_spine_y = if has_bottom_offset {
        resolve_spine_coord_rect(pb, Side::Bottom, inp.spine_offsets)
    } else if x_spine_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let top_spine_y = resolve_spine_coord_rect(pb, Side::Top, inp.spine_offsets);

    let left_c = ax.config.spine_color_left.unwrap_or_else(|| {
        all_spines_col.unwrap_or(if y_on_right { edge_col } else { y_edge_col })
    });
    let right_c = ax.config.spine_color_right.unwrap_or_else(|| {
        all_spines_col.unwrap_or(if y_on_right { y_edge_col } else { edge_col })
    });
    let bottom_c = ax
        .config
        .spine_color_bottom
        .unwrap_or_else(|| all_spines_col.unwrap_or(if x_on_top { edge_col } else { x_edge_col }));
    let top_c = ax
        .config
        .spine_color_top
        .unwrap_or_else(|| all_spines_col.unwrap_or(if x_on_top { x_edge_col } else { edge_col }));

    ResolvedCartesianSpines {
        spines,
        draw_right,
        draw_top,
        sx0,
        sx1,
        sy0,
        sy1,
        x_spine_centered,
        y_spine_centered,
        x_spine_y,
        y_spine_x,
        has_left_offset,
        has_bottom_offset,
        left_spine_x,
        right_spine_x,
        bottom_spine_y,
        top_spine_y,
        lw_left,
        lw_right,
        lw_bottom,
        lw_top,
        x_edge_col,
        y_edge_col,
        left_c,
        right_c,
        bottom_c,
        top_c,
        x_tick_col,
        y_tick_col,
        x_minor_tick_col,
        y_minor_tick_col,
        x_tick_label_col,
        y_tick_label_col,
    }
}
