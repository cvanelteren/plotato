//! Direct CPU rasterization of colorbars (matching `plotato-export-svg/src/guides.rs`).

use plotato_core::{
    ColorNorm, ColorbarBodyGeom, FigureSpec, Side, colorbar_continuous_stop_pairs,
    colorbar_discrete_bins, colorbar_outward_len, colorbar_tick_side, colorbar_value_to_frac,
    sample_cmap_clamped,
};
use plotato_layout::render_geometry::adjust_colorbar_rect_and_label;
use plotato_layout::{ColorbarLayout, Rect};
use plotato_style::{Color, Colormap, FontWeight, TextAlign, TickDirection, estimate_text_size};
use resvg::tiny_skia::{
    BlendMode, FillRule, GradientStop, LineJoin, LinearGradient, Paint, PathBuilder, Pixmap, Point,
    Rect as SkiaRect, SpreadMode, Stroke, Transform,
};

use crate::WgpuError;
use crate::cpu_direct::axes::tick_endpoints;
use crate::cpu_direct::primitives::{
    RectPaint, build_rounded_rect_path, fill_and_stroke_rect_px, push_positioned_label,
    solid_paint, stroke_segment, to_skia_color,
};
use crate::cpu_direct::{COLORBAR_STOPS, RenderCtx};
use crate::text::TextLabel;

fn build_colorbar_stops(
    cmap: &Colormap,
    reverse: bool,
    norm: &ColorNorm,
    lo: f64,
    hi: f64,
) -> Vec<GradientStop> {
    colorbar_continuous_stop_pairs(norm, lo, hi, COLORBAR_STOPS)
        .into_iter()
        .map(|(t, sample_t)| {
            GradientStop::new(
                t.clamp(0.0, 1.0) as f32,
                to_skia_color(sample_cmap_clamped(cmap, sample_t, reverse), 1.0),
            )
        })
        .collect()
}

struct ColorbarDraw<'a> {
    cb: &'a ColorbarLayout,
    r: Rect,
    full: [f64; 4],
    geom: ColorbarBodyGeom,
    body: Rect,
    cmap: &'a Colormap,
    lo_v: f64,
    hi_v: f64,
}

fn render_colorbar_frame(pixmap: &mut Pixmap, cb: &ColorbarLayout, ctx: &RenderCtx<'_>) {
    let theme = ctx.theme;
    if let Some(fr) = cb.frame_rect
        && let Some(path) = build_rounded_rect_path(
            (fr.x * ctx.sx) as f32,
            (fr.y * ctx.sy) as f32,
            (fr.width * ctx.sx) as f32,
            (fr.height * ctx.sy) as f32,
            1.5 * ctx.scale,
        )
    {
        let paint = solid_paint(theme.axes_facecolor, cb.frame_alpha, true);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        if theme.axes_linewidth > 0.0 && theme.axes_edgecolor.a > 0.0 {
            let stroke_paint = solid_paint(theme.axes_edgecolor, 1.0, true);
            let stroke = Stroke {
                width: (theme.axes_linewidth as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);
        }
    }
}

fn fill_solid_rect(pixmap: &mut Pixmap, rect: [f32; 4], col: Color) {
    fill_and_stroke_rect_px(
        pixmap,
        rect,
        RectPaint {
            fill: col,
            fill_alpha: col.a,
            edgecolor: None,
            edgewidth_px: 0.0,
            alpha: 1.0,
            anti_alias: false,
        },
        None,
    );
}

fn render_colorbar_body_and_caps(
    pixmap: &mut Pixmap,
    draw: &ColorbarDraw<'_>,
    discrete_bins: Option<&[(f64, f64, Color)]>,
    ctx: &RenderCtx<'_>,
) {
    let cb = draw.cb;
    let body = draw.body;
    let r = draw.r;
    let theme = ctx.theme;
    let has_min = draw.geom.has_min;
    let has_max = draw.geom.has_max;

    let bx_px = (body.x * ctx.sx) as f32;
    let by_px = (body.y * ctx.sy) as f32;
    let bw_px = (body.width * ctx.sx) as f32;
    let bh_px = (body.height * ctx.sy) as f32;

    if let Some(bins) = discrete_bins {
        for &(lo_u, hi_u, col) in bins {
            let rect = if cb.horizontal {
                [
                    ((body.x + lo_u * body.width) * ctx.sx) as f32,
                    by_px,
                    (((hi_u - lo_u) * body.width) * ctx.sx) as f32,
                    bh_px,
                ]
            } else {
                [
                    bx_px,
                    ((body.bottom() - hi_u * body.height) * ctx.sy) as f32,
                    bw_px,
                    (((hi_u - lo_u) * body.height) * ctx.sy) as f32,
                ]
            };
            fill_solid_rect(pixmap, rect, col);
        }
    } else if let Some(rect) = SkiaRect::from_xywh(bx_px, by_px, bw_px, bh_px) {
        let stops = build_colorbar_stops(draw.cmap, cb.reverse, &cb.norm, draw.lo_v, draw.hi_v);
        let (start, end) = if cb.horizontal {
            (
                Point::from_xy(bx_px, by_px),
                Point::from_xy(bx_px + bw_px, by_px),
            )
        } else {
            (
                Point::from_xy(bx_px, by_px + bh_px),
                Point::from_xy(bx_px, by_px),
            )
        };
        if let Some(grad) =
            LinearGradient::new(start, end, stops, SpreadMode::Pad, Transform::identity())
        {
            let paint = Paint {
                shader: grad,
                blend_mode: BlendMode::SourceOver,
                anti_alias: false,
                force_hq_pipeline: false,
                ..Paint::default()
            };
            pixmap.fill_rect(rect, &paint, Transform::identity(), None);
        }
    }

    if !has_min && !has_max && theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
        if let Some(rect) = SkiaRect::from_xywh(bx_px, by_px, bw_px, bh_px) {
            let path = PathBuilder::from_rect(rect);
            let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
            let stroke = Stroke {
                width: (theme.axes_linewidth as f32) * ctx.scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    } else if has_min || has_max {
        let cap_reverse = cb.reverse ^ cb.norm.is_descending();
        let min_col = sample_cmap_clamped(draw.cmap, 0.0, cap_reverse);
        let max_col = sample_cmap_clamped(draw.cmap, 1.0, cap_reverse);
        if cb.extend_rect {
            if cb.horizontal {
                if has_min {
                    fill_solid_rect(
                        pixmap,
                        [
                            (r.x * ctx.sx) as f32,
                            by_px,
                            ((body.x - r.x).max(0.0) * ctx.sx) as f32,
                            bh_px,
                        ],
                        min_col,
                    );
                }
                if has_max {
                    fill_solid_rect(
                        pixmap,
                        [
                            (body.right() * ctx.sx) as f32,
                            by_px,
                            ((r.right() - body.right()).max(0.0) * ctx.sx) as f32,
                            bh_px,
                        ],
                        max_col,
                    );
                }
            } else {
                if has_min {
                    fill_solid_rect(
                        pixmap,
                        [
                            bx_px,
                            (body.bottom() * ctx.sy) as f32,
                            bw_px,
                            ((r.bottom() - body.bottom()).max(0.0) * ctx.sy) as f32,
                        ],
                        min_col,
                    );
                }
                if has_max {
                    fill_solid_rect(
                        pixmap,
                        [
                            bx_px,
                            (r.y * ctx.sy) as f32,
                            bw_px,
                            ((body.y - r.y).max(0.0) * ctx.sy) as f32,
                        ],
                        max_col,
                    );
                }
            }
            if theme.colorbar_frameon
                && theme.axes_linewidth > 0.0
                && let Some(rect) = SkiaRect::from_xywh(
                    (r.x * ctx.sx) as f32,
                    (r.y * ctx.sy) as f32,
                    (r.width * ctx.sx) as f32,
                    (r.height * ctx.sy) as f32,
                )
            {
                let path = PathBuilder::from_rect(rect);
                let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                let stroke = Stroke {
                    width: (theme.axes_linewidth as f32) * ctx.scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
            }
        } else {
            let fill_tri = |pixmap: &mut Pixmap, pts: [(f64, f64); 3], fill: Color| {
                let mut pb = PathBuilder::new();
                pb.move_to((pts[0].0 * ctx.sx) as f32, (pts[0].1 * ctx.sy) as f32);
                pb.line_to((pts[1].0 * ctx.sx) as f32, (pts[1].1 * ctx.sy) as f32);
                pb.line_to((pts[2].0 * ctx.sx) as f32, (pts[2].1 * ctx.sy) as f32);
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(fill, 1.0, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            };
            if has_min {
                fill_tri(
                    pixmap,
                    draw.geom.min_cap_tri(draw.full, cb.horizontal),
                    min_col,
                );
            }
            if has_max {
                fill_tri(
                    pixmap,
                    draw.geom.max_cap_tri(draw.full, cb.horizontal),
                    max_col,
                );
            }
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
                let perim = draw.geom.perimeter_points(draw.full, cb.horizontal);
                let mut pb = PathBuilder::new();
                for (k, &(px, py)) in perim.iter().enumerate() {
                    if k == 0 {
                        pb.move_to((px * ctx.sx) as f32, (py * ctx.sy) as f32);
                    } else {
                        pb.line_to((px * ctx.sx) as f32, (py * ctx.sy) as f32);
                    }
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                    let stroke = Stroke {
                        width: (theme.axes_linewidth as f32) * ctx.scale,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        }
    }
}

fn render_colorbar_dividers(
    pixmap: &mut Pixmap,
    draw: &ColorbarDraw<'_>,
    n_bins: usize,
    ctx: &RenderCtx<'_>,
) {
    let cb = draw.cb;
    let body = draw.body;
    let bx_px = (body.x * ctx.sx) as f32;
    let by_px = (body.y * ctx.sy) as f32;
    let bw_px = (body.width * ctx.sx) as f32;
    let bh_px = (body.height * ctx.sy) as f32;
    let edge_stroke = Stroke {
        width: (ctx.theme.axes_linewidth.max(0.5) as f32) * ctx.scale,
        ..Stroke::default()
    };
    let mut draw_divider = |u: f64| {
        if cb.horizontal {
            let tx = ((body.x + u * body.width) * ctx.sx) as f32;
            stroke_segment(
                pixmap,
                (tx, by_px),
                (tx, by_px + bh_px),
                ctx.theme.axes_edgecolor,
                1.0,
                &edge_stroke,
                None,
            );
        } else {
            let ty = ((body.bottom() - u * body.height) * ctx.sy) as f32;
            stroke_segment(
                pixmap,
                (bx_px, ty),
                (bx_px + bw_px, ty),
                ctx.theme.axes_edgecolor,
                1.0,
                &edge_stroke,
                None,
            );
        }
    };
    for i in 1..n_bins {
        draw_divider(i as f64 / n_bins as f64);
    }
    if draw.geom.has_min {
        draw_divider(0.0);
    }
    if draw.geom.has_max {
        draw_divider(1.0);
    }
}

fn render_colorbar_ticks(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    body: Rect,
    ctx: &RenderCtx<'_>,
) {
    let theme = ctx.theme;
    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = colorbar_outward_len(tick_len, tick_dir);
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let tick_side = colorbar_tick_side(cb.horizontal, cb.tick_loc, cb.side);
    let tick_stroke = Stroke {
        width: (tick_w as f32) * ctx.scale,
        ..Stroke::default()
    };

    let mut mapped_ticks: Vec<(f64, &str)> = cb
        .ticks
        .major
        .iter()
        .filter_map(|t| {
            colorbar_value_to_frac(t.value, cb.vmin, cb.vmax, &cb.norm)
                .map(|u| (u, t.label.as_str()))
        })
        .collect();
    mapped_ticks.sort_by(|a, b| a.0.total_cmp(&b.0));

    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let push_tick_label =
        |labels: &mut Vec<TextLabel>, text: &str, x_pt: f64, y_pt: f64, align: TextAlign| {
            labels.push(TextLabel {
                text: text.to_string(),
                x_pt,
                y_pt,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_col,
                align,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            });
        };

    let mut last_horiz_right = f64::NEG_INFINITY;
    let mut last_vert_top = f64::INFINITY;
    for (u, lbl_text) in mapped_ticks {
        let (tw, th) = estimate_text_size(lbl_text, tick_fs, false);
        match tick_side {
            Side::Right | Side::Left => {
                let is_right = tick_side == Side::Right;
                let ty = body.bottom() - u * body.height;
                if tick_len > 0.0 {
                    let base_x = if is_right { body.right() } else { body.x };
                    let (x1, x2) = tick_endpoints(base_x, tick_len, tick_dir, is_right);
                    stroke_segment(
                        pixmap,
                        ((x1 * ctx.sx) as f32, (ty * ctx.sy) as f32),
                        ((x2 * ctx.sx) as f32, (ty * ctx.sy) as f32),
                        tick_col,
                        1.0,
                        &tick_stroke,
                        None,
                    );
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    let (x_pt, align) = if is_right {
                        (body.right() + outward_len + tick_pad, TextAlign::Left)
                    } else {
                        (body.x - outward_len - tick_pad, TextAlign::Right)
                    };
                    push_tick_label(labels, lbl_text, x_pt, ty, align);
                }
            }
            Side::Bottom | Side::Top => {
                let is_bottom = tick_side == Side::Bottom;
                let tx = body.x + u * body.width;
                if tick_len > 0.0 {
                    let base_y = if is_bottom { body.bottom() } else { body.y };
                    let (y1, y2) = tick_endpoints(base_y, tick_len, tick_dir, is_bottom);
                    stroke_segment(
                        pixmap,
                        ((tx * ctx.sx) as f32, (y1 * ctx.sy) as f32),
                        ((tx * ctx.sx) as f32, (y2 * ctx.sy) as f32),
                        tick_col,
                        1.0,
                        &tick_stroke,
                        None,
                    );
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    let y_pt = if is_bottom {
                        body.bottom() + outward_len + tick_pad + 0.5 * th
                    } else {
                        body.y - outward_len - tick_pad - 0.5 * th
                    };
                    push_tick_label(labels, lbl_text, tx, y_pt, TextAlign::Center);
                }
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        let minor_stroke = Stroke {
            width: (theme.tick_minor_width as f32) * ctx.scale,
            ..Stroke::default()
        };
        for &mv in &cb.ticks.minor {
            let Some(u) = colorbar_value_to_frac(mv, cb.vmin, cb.vmax, &cb.norm) else {
                continue;
            };
            let (p0, p1) = match tick_side {
                Side::Right => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = tick_endpoints(body.right(), minor_len, tick_dir, true);
                    (
                        ((x1 * ctx.sx) as f32, (ty * ctx.sy) as f32),
                        ((x2 * ctx.sx) as f32, (ty * ctx.sy) as f32),
                    )
                }
                Side::Left => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = tick_endpoints(body.x, minor_len, tick_dir, false);
                    (
                        ((x1 * ctx.sx) as f32, (ty * ctx.sy) as f32),
                        ((x2 * ctx.sx) as f32, (ty * ctx.sy) as f32),
                    )
                }
                Side::Bottom => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = tick_endpoints(body.bottom(), minor_len, tick_dir, true);
                    (
                        ((tx * ctx.sx) as f32, (y1 * ctx.sy) as f32),
                        ((tx * ctx.sx) as f32, (y2 * ctx.sy) as f32),
                    )
                }
                Side::Top => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = tick_endpoints(body.y, minor_len, tick_dir, false);
                    (
                        ((tx * ctx.sx) as f32, (y1 * ctx.sy) as f32),
                        ((tx * ctx.sx) as f32, (y2 * ctx.sy) as f32),
                    )
                }
            };
            stroke_segment(pixmap, p0, p1, tick_col, 1.0, &minor_stroke, None);
        }
    }
}

pub(in crate::cpu_direct) fn render_colorbar_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
    fig_size: (f64, f64),
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let cmap = spec
        .resolve_colormap(&cb.colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;

    render_colorbar_frame(pixmap, cb, ctx);

    let (fig_w, fig_h) = fig_size;
    let (r, adjusted_label) = if cb.frame_rect.is_some() {
        (cb.bar_rect, cb.label.clone())
    } else {
        adjust_colorbar_rect_and_label(cb.bar_rect, cb.horizontal, cb.label.as_ref(), fig_w, fig_h)
    };

    let full = [r.x, r.y, r.width, r.height];
    let geom = ColorbarBodyGeom::compute(full, cb.horizontal, cb.extend, cb.extend_size_pt);
    let body = Rect::new(geom.body[0], geom.body[1], geom.body[2], geom.body[3]);
    let (lo_v, hi_v) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    let discrete_bins = colorbar_discrete_bins(&cb.norm, &cmap, cb.reverse, lo_v, hi_v);

    let draw = ColorbarDraw {
        cb,
        r,
        full,
        geom,
        body,
        cmap: &cmap,
        lo_v,
        hi_v,
    };

    render_colorbar_body_and_caps(pixmap, &draw, discrete_bins.as_deref(), ctx);
    if cb.draw_edges
        && let Some(bins) = &discrete_bins
    {
        render_colorbar_dividers(pixmap, &draw, bins.len(), ctx);
    }
    render_colorbar_ticks(pixmap, labels, cb, body, ctx);

    if let Some(lbl) = &adjusted_label {
        push_positioned_label(labels, lbl);
    }
    Ok(())
}
