//! Direct CPU rasterization of Cartesian host axes spines and spine geometry resolution.

use plotato_core::{AxesSpec, Side};
use plotato_layout::{AxesLayout, resolve_spine_coord};
use plotato_style::{SpineVisibility, Theme};
use resvg::tiny_skia::{LineCap, Pixmap, Stroke};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::primitives::{DirectMapper, stroke_segment};

pub(super) struct SpineGeometry {
    pub(super) spines: SpineVisibility,
    pub(super) draw_right: bool,
    pub(super) draw_top: bool,
    pub(super) sx0: f64,
    pub(super) sx1: f64,
    pub(super) sy0: f64,
    pub(super) sy1: f64,
    pub(super) x_spine_centered: bool,
    pub(super) y_spine_centered: bool,
    pub(super) x_spine_y: f64,
    pub(super) y_spine_x: f64,
    pub(super) has_left_offset: bool,
    pub(super) has_bottom_offset: bool,
    pub(super) left_spine_x: f64,
    pub(super) right_spine_x: f64,
    pub(super) bottom_spine_y: f64,
    pub(super) top_spine_y: f64,
}

pub(super) fn resolve_spine_geometry(
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DirectMapper<'_>,
    theme: &Theme,
) -> SpineGeometry {
    let pb = al.plot_box;
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();

    let spines = if ax.config.axis_on && ax.config.frame_on {
        ax.config.spines.unwrap_or(theme.axes_spines)
    } else {
        SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        }
    };
    let twin_x_on_default_right = has_twin_x
        && al.twin_x.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Right) == Side::Right
                && tl
                    .spine_pos_pt
                    .is_none_or(|p| (p - pb.right()).abs() <= 1e-6)
        });
    let twin_y_on_default_top = has_twin_y
        && al.twin_y.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Top) == Side::Top
                && tl.spine_pos_pt.is_none_or(|p| (p - pb.y).abs() <= 1e-6)
        });
    let draw_right = spines.right
        || (twin_x_on_default_right
            && ax
                .twin_x
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.right)
                .unwrap_or(true));
    let draw_top = spines.top
        || (twin_y_on_default_top
            && ax
                .twin_y
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.top)
                .unwrap_or(true));

    let x_sb = al.spine_x_bounds.or(ax.config.x_bounds);
    let y_sb = al.spine_y_bounds.or(ax.config.y_bounds);
    let (sx0, sx1) = if let Some((bx0, bx1)) = x_sb {
        let mx0 = mapper.map_x_pt(bx0);
        let mx1 = mapper.map_x_pt(bx1);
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
        let my0 = mapper.map_y_pt(by0);
        let my1 = mapper.map_y_pt(by1);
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

    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = mapper.map_y_pt(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = mapper.map_x_pt(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let left_spine_x = if has_left_offset {
        resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
    } else if y_spine_centered {
        y_spine_x
    } else {
        pb.x
    };
    let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);
    let bottom_spine_y = if has_bottom_offset {
        resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
    } else if x_spine_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);

    SpineGeometry {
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
    }
}

pub(super) fn render_host_spines(
    pixmap: &mut Pixmap,
    ax: &AxesSpec,
    al: &AxesLayout,
    geom: &SpineGeometry,
    ctx: &RenderCtx<'_>,
) {
    let pb = al.plot_box;
    let theme = ctx.theme;
    let edge_col = theme.axes_edgecolor;
    let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
    let raw_spine_lw = al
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
    let lw_left = resolve_side_lw(al.spine_lw_left.or(ax.config.spine_lw_left));
    let lw_right = resolve_side_lw(al.spine_lw_right.or(ax.config.spine_lw_right));
    let lw_bottom = resolve_side_lw(al.spine_lw_bottom.or(ax.config.spine_lw_bottom));
    let lw_top = resolve_side_lw(al.spine_lw_top.or(ax.config.spine_lw_top));

    let all_spines_col = if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
        ax.config.x_color
    } else {
        None
    };
    let x_edge_col = ax.config.x_color.unwrap_or(edge_col);
    let y_edge_col = ax.config.y_color.unwrap_or(edge_col);
    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let y_on_right = al.y_tick_loc == Some(Side::Right);

    let make_spine_stroke = |w: f64| Stroke {
        width: (w as f32) * ctx.scale,
        line_cap: LineCap::Square,
        ..Stroke::default()
    };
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

    if geom.sy1 > geom.sy0 && lw_left > 0.0 {
        let st = make_spine_stroke(lw_left);
        if geom.y_spine_centered && !geom.has_left_offset {
            let c = ax.config.spine_color_left.unwrap_or(y_edge_col);
            if geom.spines.left && c.a > 0.0 {
                stroke_segment(
                    pixmap,
                    ((geom.y_spine_x * ctx.sx) as f32, (geom.sy0 * ctx.sy) as f32),
                    ((geom.y_spine_x * ctx.sx) as f32, (geom.sy1 * ctx.sy) as f32),
                    c,
                    1.0,
                    &st,
                    None,
                );
            }
        } else if geom.spines.left && left_c.a > 0.0 {
            stroke_segment(
                pixmap,
                (
                    (geom.left_spine_x * ctx.sx) as f32,
                    (geom.sy0 * ctx.sy) as f32,
                ),
                (
                    (geom.left_spine_x * ctx.sx) as f32,
                    (geom.sy1 * ctx.sy) as f32,
                ),
                left_c,
                1.0,
                &st,
                None,
            );
        }
    }
    if geom.sx1 > geom.sx0 {
        if lw_bottom > 0.0 {
            let st = make_spine_stroke(lw_bottom);
            if geom.x_spine_centered && !geom.has_bottom_offset {
                let c = ax.config.spine_color_bottom.unwrap_or(x_edge_col);
                if geom.spines.bottom && c.a > 0.0 {
                    stroke_segment(
                        pixmap,
                        ((geom.sx0 * ctx.sx) as f32, (geom.x_spine_y * ctx.sy) as f32),
                        ((geom.sx1 * ctx.sx) as f32, (geom.x_spine_y * ctx.sy) as f32),
                        c,
                        1.0,
                        &st,
                        None,
                    );
                }
            } else if geom.spines.bottom && bottom_c.a > 0.0 {
                stroke_segment(
                    pixmap,
                    (
                        (geom.sx0 * ctx.sx) as f32,
                        (geom.bottom_spine_y * ctx.sy) as f32,
                    ),
                    (
                        (geom.sx1 * ctx.sx) as f32,
                        (geom.bottom_spine_y * ctx.sy) as f32,
                    ),
                    bottom_c,
                    1.0,
                    &st,
                    None,
                );
            }
        }
        if geom.draw_top && lw_top > 0.0 && top_c.a > 0.0 {
            let st = make_spine_stroke(lw_top);
            stroke_segment(
                pixmap,
                (
                    (geom.sx0 * ctx.sx) as f32,
                    (geom.top_spine_y * ctx.sy) as f32,
                ),
                (
                    (geom.sx1 * ctx.sx) as f32,
                    (geom.top_spine_y * ctx.sy) as f32,
                ),
                top_c,
                1.0,
                &st,
                None,
            );
        }
    }
    if geom.sy1 > geom.sy0 && geom.draw_right && lw_right > 0.0 && right_c.a > 0.0 {
        let st = make_spine_stroke(lw_right);
        stroke_segment(
            pixmap,
            (
                (geom.right_spine_x * ctx.sx) as f32,
                (geom.sy0 * ctx.sy) as f32,
            ),
            (
                (geom.right_spine_x * ctx.sx) as f32,
                (geom.sy1 * ctx.sy) as f32,
            ),
            right_c,
            1.0,
            &st,
            None,
        );
    }
}
