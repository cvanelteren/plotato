//! Adaptive embed chrome policy shared by the SVG exporter and the HTML runtime metadata.
//!
//! Decides, per chrome element, whether it is *outer default ink* that may follow the
//! host page's light/dark mode. An element adapts only when **all** of these hold:
//! - it sits on the host background (outside the plot face: outward ticks, edge spines,
//!   tick labels of edge spines, axis labels, outer titles), never on the axes face;
//! - it uses default theme ink (no per-axes/per-element explicit color, even explicit
//!   black, and no `FigureSpec::theme_override` for that role, e.g. from `rc.context`);
//! - the theme ink itself is neutral dark (deliberately colored theme inks stay fixed).
//!
//! Inset axes are never adaptive (they sit on their host's plot face).

use crate::util::{AdaptiveChromeCtx, DataMapper2D, is_neutral_dark_ink};
use plotato_core::{AxesSpec, Side};
use plotato_layout::{
    AxesLayout, resolve_spine_coord, resolve_x_tick_label_sides, resolve_x_tick_sides,
    resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{Theme, TickDirection};

/// Per-axes adaptive chrome decisions for Cartesian axes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CartesianChromeFlags {
    /// Bottom-side x ticks / minor ticks / labels.
    pub x_ticks: bool,
    pub x_minor_ticks: bool,
    pub x_labels: bool,
    /// Top-side x ticks / minor ticks / labels (decided independently of the bottom side).
    pub x_ticks_top: bool,
    pub x_minor_ticks_top: bool,
    pub x_labels_top: bool,
    /// Left-side y ticks / minor ticks / labels.
    pub y_ticks: bool,
    pub y_minor_ticks: bool,
    pub y_labels: bool,
    /// Right-side y ticks / minor ticks / labels (decided independently of the left side).
    pub y_ticks_right: bool,
    pub y_minor_ticks_right: bool,
    pub y_labels_right: bool,
    pub spine_left: bool,
    pub spine_right: bool,
    pub spine_top: bool,
    pub spine_bottom: bool,
    pub xlabel: bool,
    pub ylabel: bool,
    pub title: bool,
    pub abc: bool,
}

/// Tolerance (pt) for "on the plot-box edge" comparisons.
const EDGE_EPS: f64 = 0.5;

/// Resolved Cartesian spine/tick anchor coordinates, mirroring the SVG renderer exactly
/// (`zero` is clamped to the plot box, `center` is the box middle, per-side offsets apply).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CartesianTickAnchors {
    /// y of the bottom-side x ticks/labels (and the bottom/zero/center x spine).
    pub x_bottom_y: f64,
    /// y of the top-side x ticks/labels (and the top spine).
    pub x_top_y: f64,
    /// x of the left-side y ticks/labels (and the left/zero/center y spine).
    pub y_left_x: f64,
    /// x of the right-side y ticks/labels (and the right spine).
    pub y_right_x: f64,
}

fn loc_is(loc: Option<&str>, names: &[&str]) -> bool {
    loc.map(str::trim)
        .is_some_and(|l| names.iter().any(|n| l.eq_ignore_ascii_case(n)))
}

/// Resolve the coordinates at which the renderer anchors each tick/label side.
pub fn cartesian_tick_anchors(ax: &AxesSpec, al: &AxesLayout) -> CartesianTickAnchors {
    let pb = al.plot_box;
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };
    let x_loc = al.x_spine_loc.as_deref();
    let y_loc = al.y_spine_loc.as_deref();
    let x_centered = loc_is(x_loc, &["zero", "center", "centre"]);
    let y_centered = loc_is(y_loc, &["zero", "center", "centre"]);
    let x_spine_y = if loc_is(x_loc, &["zero"]) {
        let py = mapper.map_y(0.0);
        if py.is_finite() {
            py.clamp(pb.y, pb.bottom())
        } else {
            pb.bottom()
        }
    } else if loc_is(x_loc, &["center", "centre"]) {
        pb.center_y()
    } else if loc_is(x_loc, &["top"]) {
        pb.y
    } else {
        pb.bottom()
    };
    let y_spine_x = if loc_is(y_loc, &["zero"]) {
        let px = mapper.map_x(0.0);
        if px.is_finite() {
            px.clamp(pb.x, pb.right())
        } else {
            pb.x
        }
    } else if loc_is(y_loc, &["center", "centre"]) {
        pb.center_x()
    } else if loc_is(y_loc, &["right"]) {
        pb.right()
    } else {
        pb.x
    };
    let has_left = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let bottom_spine_y = if has_bottom {
        resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
    } else if x_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let left_spine_x = if has_left {
        resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
    } else if y_centered {
        y_spine_x
    } else {
        pb.x
    };
    CartesianTickAnchors {
        x_bottom_y: if al.x_tick_loc.is_none() && x_centered && !has_bottom {
            x_spine_y
        } else {
            bottom_spine_y
        },
        x_top_y: resolve_spine_coord(pb, Side::Top, &al.spine_offsets),
        y_left_x: if al.y_tick_loc.is_none() && y_centered && !has_left {
            y_spine_x
        } else {
            left_spine_x
        },
        y_right_x: resolve_spine_coord(pb, Side::Right, &al.spine_offsets),
    }
}

/// `true` when chrome anchored at `coord` on `side` (drawn away from the face) lies on the
/// plot-box edge or beyond it, i.e. on the host background rather than the axes face.
pub fn side_anchor_is_exterior(al: &AxesLayout, side: Side, coord: f64) -> bool {
    let pb = al.plot_box;
    if !coord.is_finite() {
        return false;
    }
    match side {
        Side::Bottom => coord >= pb.bottom() - EDGE_EPS,
        Side::Top => coord <= pb.y + EDGE_EPS,
        Side::Left => coord <= pb.x + EDGE_EPS,
        Side::Right => coord >= pb.right() - EDGE_EPS,
    }
}

/// Exterior decision for each tick/label side, from its resolved anchor coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CartesianSideExterior {
    pub bottom: bool,
    pub top: bool,
    pub left: bool,
    pub right: bool,
}

/// Decide interior vs exterior independently per side from the resolved anchor coordinates.
/// Moving one side's spine never affects the opposite side; `zero` clamped to the boundary is
/// exterior. Any interior active side makes adaptive embeds fall back to opaque (see
/// [`has_interior_active_side`]).
pub fn cartesian_side_exterior(ax: &AxesSpec, al: &AxesLayout) -> CartesianSideExterior {
    let a = cartesian_tick_anchors(ax, al);
    CartesianSideExterior {
        bottom: side_anchor_is_exterior(al, Side::Bottom, a.x_bottom_y),
        top: side_anchor_is_exterior(al, Side::Top, a.x_top_y),
        left: side_anchor_is_exterior(al, Side::Left, a.y_left_x),
        right: side_anchor_is_exterior(al, Side::Right, a.y_right_x),
    }
}

/// Default title ink role (axes titles) is adaptive.
pub fn title_ink_adaptive(ctx: &AdaptiveChromeCtx, theme: &Theme) -> bool {
    !ctx.title_overridden && is_neutral_dark_ink(theme.title_color)
}

/// Default suptitle ink role is adaptive unless `suptitle_color` or `title_color` was overridden.
pub fn suptitle_ink_adaptive(ctx: &AdaptiveChromeCtx, theme: &Theme) -> bool {
    !ctx.suptitle_color_overridden && title_ink_adaptive(ctx, theme)
}

/// Default label ink role (span labels, legend text, colorbar labels) is adaptive.
pub fn label_ink_adaptive(ctx: &AdaptiveChromeCtx, theme: &Theme) -> bool {
    !ctx.label_overridden && is_neutral_dark_ink(theme.label_color)
}

/// Default tick ink role is adaptive.
pub fn tick_ink_adaptive(theme: &Theme) -> bool {
    is_neutral_dark_ink(theme.tick_color)
}

/// Default edge ink role (spines, colorbar outlines, polar border) is adaptive.
pub fn edge_ink_adaptive(ctx: &AdaptiveChromeCtx, theme: &Theme) -> bool {
    !ctx.edge_overridden && is_neutral_dark_ink(theme.axes_edgecolor)
}

/// Compute adaptive chrome flags for a Cartesian axes (`is_inset` forces all `false`).
pub fn cartesian_chrome_flags(
    ctx: &AdaptiveChromeCtx,
    theme: &Theme,
    ax: &AxesSpec,
    al: &AxesLayout,
    is_inset: bool,
) -> CartesianChromeFlags {
    if is_inset {
        return CartesianChromeFlags::default();
    }
    let c = &ax.config;
    let ext = cartesian_side_exterior(ax, al);
    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let tick_ink = tick_ink_adaptive(theme);
    let edge_ink = edge_ink_adaptive(ctx, theme);
    let label_ink = label_ink_adaptive(ctx, theme);
    let no_axis_color = c.x_color.is_none() && c.y_color.is_none();

    let x_tick_ink =
        tick_ink && dir_x == TickDirection::Out && c.tick_color_x.is_none() && c.x_color.is_none();
    let y_tick_ink =
        tick_ink && dir_y == TickDirection::Out && c.tick_color_y.is_none() && c.y_color.is_none();
    let x_label_ink = tick_ink && c.tick_label_color_x.is_none() && c.x_color.is_none();
    let y_label_ink = tick_ink && c.tick_label_color_y.is_none() && c.y_color.is_none();
    let spine_ok = edge_ink && no_axis_color;
    let abc = c.abc_color.is_none()
        && !ctx.abc_overridden
        && match theme.abc_color {
            Some(col) => is_neutral_dark_ink(col),
            None => title_ink_adaptive(ctx, theme),
        };
    CartesianChromeFlags {
        x_ticks: x_tick_ink && ext.bottom,
        x_minor_ticks: x_tick_ink && ext.bottom && c.tick_minor_color_x.is_none(),
        x_labels: x_label_ink && ext.bottom,
        x_ticks_top: x_tick_ink && ext.top,
        x_minor_ticks_top: x_tick_ink && ext.top && c.tick_minor_color_x.is_none(),
        x_labels_top: x_label_ink && ext.top,
        y_ticks: y_tick_ink && ext.left,
        y_minor_ticks: y_tick_ink && ext.left && c.tick_minor_color_y.is_none(),
        y_labels: y_label_ink && ext.left,
        y_ticks_right: y_tick_ink && ext.right,
        y_minor_ticks_right: y_tick_ink && ext.right && c.tick_minor_color_y.is_none(),
        y_labels_right: y_label_ink && ext.right,
        spine_left: spine_ok && ext.left && c.spine_color_left.is_none(),
        spine_right: spine_ok && ext.right && c.spine_color_right.is_none(),
        spine_top: spine_ok && ext.top && c.spine_color_top.is_none(),
        spine_bottom: spine_ok && ext.bottom && c.spine_color_bottom.is_none(),
        xlabel: label_ink && c.xlabel_color.is_none() && c.x_color.is_none(),
        ylabel: label_ink && c.ylabel_color.is_none() && c.y_color.is_none(),
        title: c.title_color.is_none() && title_ink_adaptive(ctx, theme),
        abc,
    }
}

/// Width safety factor for measured text (browser fallback fonts can render wider).
const TEXT_WIDTH_SLACK: f64 = 1.2;
/// Extra padding (pt) around measured chrome extents.
const EXTENT_PAD: f64 = 1.0;

fn text_box(text: &str, size: f64, bold: bool) -> (f64, f64) {
    let (w, h) = plotato_style::estimate_text_size(text, size, bold);
    (w * TEXT_WIDTH_SLACK + EXTENT_PAD, h + EXTENT_PAD)
}

fn union(a: plotato_layout::Rect, x0: f64, y0: f64, x1: f64, y1: f64) -> plotato_layout::Rect {
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return a;
    }
    let nx0 = a.x.min(x0.min(x1));
    let ny0 = a.y.min(y0.min(y1));
    let nx1 = a.right().max(x0.max(x1));
    let ny1 = a.bottom().max(y0.max(y1));
    plotato_layout::Rect::new(nx0, ny0, nx1 - nx0, ny1 - ny0)
}

/// Conservative bounding box of a positioned text item (rotation-aware).
pub fn positioned_text_extent(t: &plotato_layout::PositionedText) -> Option<plotato_layout::Rect> {
    if t.text.trim().is_empty() || !t.x.is_finite() || !t.y.is_finite() {
        return None;
    }
    let (w, h) = text_box(
        &t.text,
        t.font_size,
        t.weight == plotato_style::FontWeight::Bold,
    );
    let rot = t.rotation_deg.rem_euclid(180.0);
    let (bw, bh) = if rot.abs() < 1e-6 {
        (w, h)
    } else if (rot - 90.0).abs() < 1e-6 {
        (h, w)
    } else {
        let r = w.max(h);
        (2.0 * r, 2.0 * r)
    };
    let x0 = match t.align {
        plotato_style::TextAlign::Left if bw == w => t.x,
        plotato_style::TextAlign::Right if bw == w => t.x - bw,
        _ if bw == w => t.x - 0.5 * bw,
        // Rotated: anchor may sit at either end, so take the symmetric conservative box.
        _ => t.x - bw,
    };
    let (x1, y0, y1) = if bw == w {
        (x0 + bw, t.y - 0.5 * bh, t.y + 0.5 * bh)
    } else {
        (t.x + bw, t.y - bh, t.y + bh)
    };
    Some(plotato_layout::Rect::new(x0, y0, x1 - x0, y1 - y0))
}

/// Conservative extent of a Cartesian axes' rendered chrome (plot box, ticks, tick labels,
/// axis labels, titles, abc label), using the renderer's resolved anchors and measured text.
/// Returns `None` when the axes has chrome this estimate does not model (twins, secondary
/// axes, panels), so callers can fall back conservatively.
pub fn cartesian_chrome_extent(
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
) -> Option<plotato_layout::Rect> {
    if ax.twin_x.is_some()
        || ax.twin_y.is_some()
        || !ax.extra_twins.is_empty()
        || !ax.config.secondary_axes.is_empty()
        || !al.secondary_axes.is_empty()
        || !ax.panels.is_empty()
        || !al.panels.is_empty()
    {
        return None;
    }
    let pb = al.plot_box;
    let mut ext = pb;
    for (_, _, r) in side_chrome_boxes(ax, al, theme) {
        ext = union(ext, r.x, r.y, r.right(), r.bottom());
    }
    for t in [&al.title, &al.abc_label, &al.xlabel, &al.ylabel]
        .into_iter()
        .flatten()
        .chain(al.extra_titles.iter())
    {
        if let Some(r) = positioned_text_extent(t) {
            ext = union(ext, r.x, r.y, r.right(), r.bottom());
        }
    }
    Some(ext)
}

/// Conservative boxes of the tick marks and tick labels on every *active* side, as
/// `(side, anchor_is_exterior, box)`. Uses the renderer's resolved anchors, the outward tick
/// length, tick pad, and measured tick-label strings.
pub fn side_chrome_boxes(
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
) -> Vec<(Side, bool, plotato_layout::Rect)> {
    let pb = al.plot_box;
    let a = cartesian_tick_anchors(ax, al);
    let ext = cartesian_side_exterior(ax, al);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };
    let len_x = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let len_y = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let pad = theme.tick_major_pad.max(0.0);
    let size_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let size_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let bold_x = al.tick_label_weight_x == Some(plotato_style::FontWeight::Bold);
    let bold_y = al.tick_label_weight_y == Some(plotato_style::FontWeight::Bold);
    let rot_x = al.tick_rotation_x.rem_euclid(180.0).abs() > 1e-6;
    let rot_y = al.tick_rotation_y.rem_euclid(180.0).abs() > 1e-6;

    let (xt_bot, xt_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let (xl_bot, xl_top) = resolve_x_tick_label_sides(
        al.show_x_ticklabels,
        al.x_tick_loc,
        al.xtick_loc,
        al.xtick_label_loc,
    );
    let (yt_left, yt_right) = resolve_y_tick_sides(al.y_tick_loc, al.ytick_loc);
    let (yl_left, yl_right) = resolve_y_tick_label_sides(
        al.show_y_ticklabels,
        al.y_tick_loc,
        al.ytick_loc,
        al.ytick_label_loc,
    );

    // Label boxes per tick, measured once per axis.
    let x_items: Vec<(f64, f64, f64)> = al
        .x_ticks
        .major
        .iter()
        .filter(|t| !t.label.is_empty())
        .filter_map(|t| {
            let px = mapper.map_x(t.value);
            (px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5).then(|| {
                let (w, h) = text_box(&t.label, size_x, bold_x);
                if rot_x {
                    let r = w.max(h);
                    (px, r, r)
                } else {
                    (px, 0.5 * w, h)
                }
            })
        })
        .collect();
    let y_items: Vec<(f64, f64, f64)> = al
        .y_ticks
        .major
        .iter()
        .filter(|t| !t.label.is_empty())
        .filter_map(|t| {
            let py = mapper.map_y(t.value);
            (py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5).then(|| {
                let (w, h) = text_box(&t.label, size_y, bold_y);
                if rot_y {
                    let r = w.max(h);
                    (py, r, r)
                } else {
                    (py, w, 0.5 * h)
                }
            })
        })
        .collect();

    let mut boxes = Vec::new();
    let mut push = |side: Side, exterior: bool, x0: f64, y0: f64, x1: f64, y1: f64| {
        if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
            let (lx, hx) = (x0.min(x1), x0.max(x1));
            let (ly, hy) = (y0.min(y1), y0.max(y1));
            boxes.push((
                side,
                exterior,
                plotato_layout::Rect::new(lx, ly, hx - lx, hy - ly),
            ));
        }
    };
    for (side, ticks_on, labels_on, s, exterior, sign) in [
        (Side::Bottom, xt_bot, xl_bot, a.x_bottom_y, ext.bottom, 1.0),
        (Side::Top, xt_top, xl_top, a.x_top_y, ext.top, -1.0),
    ] {
        if ticks_on && len_x > 0.0 {
            push(side, exterior, pb.x, s - len_x, pb.right(), s + len_x);
        }
        if labels_on {
            let off = if ticks_on { len_x } else { 0.0 };
            for &(px, hw, th) in &x_items {
                let near = s + sign * pad;
                let far = s + sign * (off + pad + th);
                push(side, exterior, px - hw, near, px + hw, far);
            }
        }
    }
    for (side, ticks_on, labels_on, s, exterior, sign) in [
        (Side::Left, yt_left, yl_left, a.y_left_x, ext.left, -1.0),
        (Side::Right, yt_right, yl_right, a.y_right_x, ext.right, 1.0),
    ] {
        if ticks_on && len_y > 0.0 {
            push(side, exterior, s - len_y, pb.y, s + len_y, pb.bottom());
        }
        if labels_on {
            let off = if ticks_on { len_y } else { 0.0 };
            for &(py, tw, hh) in &y_items {
                let near = s + sign * pad;
                let far = s + sign * (off + pad + tw);
                push(side, exterior, near, py - hh, far, py + hh);
            }
        }
    }
    boxes
}

/// `true` when any *active* tick or tick-label side is anchored strictly inside the plot box
/// (centered / interior `zero` spine, or an active side moved onto the face with
/// `set_position(("axes", f))`). Zoom and pan regenerate such interior labels anywhere along
/// that spine, including endpoint labels whose boxes cross the face edge onto the host page,
/// so adaptive embeds fall back to the opaque embed. Boundary-clamped `zero` and moved
/// *inactive* spines stay exterior and keep adapting.
pub fn has_interior_active_side(ax: &AxesSpec, al: &AxesLayout, theme: &Theme) -> bool {
    side_chrome_boxes(ax, al, theme)
        .iter()
        .any(|(_, exterior, _)| !exterior)
}
