//! Direct CPU rasterization of legends and legend swatches (matching `plotato-export-svg`).

use plotato_core::{LegendEntry, LegendSwatchKind, legend_tuple_is_homogeneous};
use plotato_layout::{LegendLayout, Rect};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign};
use resvg::tiny_skia::{FillRule, LineCap, LineJoin, Pixmap, Stroke, Transform};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::hatch::{fill_rect_with_hatch, resolve_hatch_color};
use crate::cpu_direct::primitives::{
    MarkerStyle, RectPaint, build_rounded_rect_path, draw_marker_px, fill_and_stroke_rect_px,
    make_stroke, push_positioned_label, solid_paint, stroke_segment,
};
use crate::text::TextLabel;

#[derive(Clone, Copy)]
struct SwatchOverrides {
    edge: Option<Color>,
    ms: Option<f64>,
    hatch: HatchPattern,
}

fn render_legend_swatch_direct(
    pixmap: &mut Pixmap,
    sr: Rect,
    entry: &LegendEntry,
    ov: SwatchOverrides,
    ctx: &RenderCtx<'_>,
) {
    let theme = ctx.theme;
    let cy_px = (sr.center_y() * ctx.sy) as f32;
    let col = entry.color;
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 && col.a > 0.0 {
                let stroke = make_stroke(
                    (*linewidth as f32) * ctx.scale,
                    LineCap::Round,
                    LineJoin::Round,
                    *linestyle,
                    *linewidth,
                    ctx.scale,
                );
                stroke_segment(
                    pixmap,
                    ((sr.x * ctx.sx) as f32, cy_px),
                    ((sr.right() * ctx.sx) as f32, cy_px),
                    col,
                    1.0,
                    &stroke,
                    None,
                );
            }
            if *marker != MarkerShape::None {
                let msize = ov
                    .ms
                    .unwrap_or(theme.marker_size)
                    .min((sr.height * 1.15).max(3.5));
                let mfc = entry.markerfacecolor.unwrap_or(col);
                let edge_w = entry
                    .markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if ov.edge.is_some() {
                        theme.patch_linewidth.max(0.5)
                    } else {
                        0.0
                    });
                let style = MarkerStyle {
                    size_px: (msize as f32) * ctx.scale,
                    fill: mfc,
                    edgecolor: ov.edge,
                    edgewidth_px: (edge_w as f32) * ctx.scale,
                    alpha: 1.0,
                };
                draw_marker_px(
                    pixmap,
                    *marker,
                    ((sr.center_x() * ctx.sx) as f32, cy_px),
                    style,
                    None,
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = ov
                .ms
                .unwrap_or(theme.marker_size)
                .min((sr.height * 1.1).max(3.5));
            let mfc = entry.markerfacecolor.unwrap_or(col);
            let edge_w = entry
                .markeredgewidth
                .filter(|w| w.is_finite() && *w >= 0.0)
                .unwrap_or(if ov.edge.is_some() {
                    theme.patch_linewidth.max(0.5)
                } else {
                    0.0
                });
            let style = MarkerStyle {
                size_px: (msize as f32) * ctx.scale,
                fill: mfc,
                edgecolor: ov.edge,
                edgewidth_px: (edge_w as f32) * ctx.scale,
                alpha: 1.0,
            };
            draw_marker_px(
                pixmap,
                *marker,
                ((sr.center_x() * ctx.sx) as f32, cy_px),
                style,
                None,
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = ov.edge.unwrap_or(theme.patch_edgecolor);
            let ec_opt = if edge_col.a > 0.0 && theme.patch_linewidth > 0.0 {
                Some(edge_col)
            } else {
                None
            };
            let rect = [
                (sr.x * ctx.sx) as f32,
                (sr.y * ctx.sy) as f32,
                (sr.width * ctx.sx) as f32,
                (sr.height * ctx.sy) as f32,
            ];
            let ew_px = (theme.patch_linewidth as f32) * ctx.scale;
            fill_and_stroke_rect_px(
                pixmap,
                rect,
                RectPaint {
                    fill: col,
                    fill_alpha: col.a,
                    edgecolor: if ov.hatch.is_none() { ec_opt } else { None },
                    edgewidth_px: ew_px,
                    alpha: 1.0,
                    anti_alias: true,
                },
                None,
            );
            if !ov.hatch.is_none() {
                let hc = resolve_hatch_color(col, col.a, ec_opt, theme);
                fill_rect_with_hatch(pixmap, rect, ov.hatch, hc, 1.0, ctx.scale, None);
                fill_and_stroke_rect_px(
                    pixmap,
                    rect,
                    RectPaint {
                        fill: Color::TRANSPARENT,
                        fill_alpha: 0.0,
                        edgecolor: ec_opt,
                        edgewidth_px: ew_px,
                        alpha: 1.0,
                        anti_alias: true,
                    },
                    None,
                );
            }
        }
        LegendSwatchKind::Tuple(sub_entries) => {
            let n = sub_entries.len();
            if n == 0 {
                return;
            }
            let homogeneous = legend_tuple_is_homogeneous(sub_entries);
            for (k, sub) in sub_entries.iter().enumerate() {
                let sub_rect = if homogeneous {
                    let sub_w = sr.width / (n as f64);
                    Rect::new(sr.x + (k as f64) * sub_w, sr.y, sub_w, sr.height)
                } else {
                    sr
                };
                let sub_ov = SwatchOverrides {
                    edge: sub.edgecolor,
                    ms: sub.markersize.filter(|s| s.is_finite() && *s > 0.0),
                    hatch: sub.hatch.unwrap_or(HatchPattern::None),
                };
                render_legend_swatch_direct(pixmap, sub_rect, sub, sub_ov, ctx);
            }
        }
    }
}

pub(in crate::cpu_direct) fn render_legend_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    legend: &LegendLayout,
    ctx: &RenderCtx<'_>,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }
    let theme = ctx.theme;

    if legend.frameon {
        let r = legend.box_rect;
        let rx_pt = if legend.fancybox {
            3.5_f64.min(0.5 * r.width.min(r.height))
        } else {
            0.0
        };
        let rx_px = (rx_pt as f32) * ctx.scale;
        if legend.shadow
            && let Some(shadow_path) = build_rounded_rect_path(
                ((r.x + 2.0) * ctx.sx) as f32,
                ((r.y + 2.0) * ctx.sy) as f32,
                (r.width * ctx.sx) as f32,
                (r.height * ctx.sy) as f32,
                rx_px,
            )
        {
            let paint = solid_paint(Color::rgba(0.0, 0.0, 0.0, 0.18), 1.0, true);
            pixmap.fill_path(
                &shadow_path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
        if let Some(frame_path) = build_rounded_rect_path(
            (r.x * ctx.sx) as f32,
            (r.y * ctx.sy) as f32,
            (r.width * ctx.sx) as f32,
            (r.height * ctx.sy) as f32,
            rx_px,
        ) {
            let fill_alpha = (legend.facecolor.a * legend.framealpha).clamp(0.0, 1.0);
            if fill_alpha > 0.0 {
                let mut fc = legend.facecolor;
                fc.a = fill_alpha;
                let paint = solid_paint(fc, 1.0, true);
                pixmap.fill_path(
                    &frame_path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            if legend.edgecolor.a > 0.0 && theme.axes_linewidth > 0.0 {
                let paint = solid_paint(legend.edgecolor, 1.0, true);
                let stroke = Stroke {
                    width: (theme.axes_linewidth as f32) * ctx.scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&frame_path, &paint, &stroke, Transform::identity(), None);
            }
        }
    }

    if let Some(title) = &legend.title {
        push_positioned_label(labels, title);
    }

    for item in &legend.items {
        let ov = SwatchOverrides {
            edge: item.edgecolor.or(item.entry.edgecolor),
            ms: item
                .markersize
                .or(item.entry.markersize)
                .filter(|s| s.is_finite() && *s > 0.0),
            hatch: item
                .hatch
                .or(item.entry.hatch)
                .unwrap_or(HatchPattern::None),
        };
        render_legend_swatch_direct(pixmap, item.swatch_rect, &item.entry, ov, ctx);
        if !item.entry.label.is_empty() {
            labels.push(TextLabel {
                text: item.entry.label.clone(),
                x_pt: item.label_x,
                y_pt: item.label_y,
                font_size_pt: legend.fontsize,
                weight: FontWeight::Normal,
                color: legend.item_text_color(item, theme),
                align: TextAlign::Left,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            });
        }
    }
}
