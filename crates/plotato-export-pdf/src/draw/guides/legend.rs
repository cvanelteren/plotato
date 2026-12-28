//! Legend box, swatches, and item labels for PDF output.

use super::super::axes_2d::rounded_rect_points;
use super::super::prelude::*;
use super::super::primitives::{
    draw_hatch_in_rect, draw_marker, fill_rect, fill_stroke_polygon, fill_stroke_rect,
    hatch_stroke_color, stroke_line,
};

fn pdf_swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

fn render_legend_swatch_pdf(
    surface: &mut Surface<'_>,
    sr: Rect,
    entry: &plotato_core::LegendEntry,
    item_edge: Option<Color>,
    item_ms: Option<f64>,
    item_hatch: Option<HatchPattern>,
    theme: &Theme,
) {
    let col = entry.color;
    let m_fill = entry.markerfacecolor.unwrap_or(col);
    let m_ew = entry
        .markeredgewidth
        .filter(|w| w.is_finite() && *w >= 0.0)
        .unwrap_or_else(|| theme.patch_linewidth.max(0.4));
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 {
                let dash = linestyle.dash_array(*linewidth);
                stroke_line(
                    surface,
                    [sr.x, sr.center_y()],
                    [sr.right(), sr.center_y()],
                    col,
                    *linewidth,
                    &dash,
                    LineCap::Butt,
                );
            }
            if *marker != MarkerShape::None {
                let r = item_ms
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(|s| 0.5 * s)
                    .unwrap_or_else(|| (0.38 * sr.height).min(3.0));
                let edge = item_edge
                    .filter(|ec| ec.a > 0.0 && m_ew > 0.0)
                    .map(|ec| (ec, m_ew));
                draw_marker(
                    surface,
                    sr.center_x(),
                    sr.center_y(),
                    r,
                    *marker,
                    m_fill,
                    edge,
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let shape = if *marker == MarkerShape::None {
                MarkerShape::Circle
            } else {
                *marker
            };
            let r = item_ms
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| 0.5 * s)
                .unwrap_or_else(|| (0.42 * sr.height).min(3.4));
            let edge = item_edge
                .filter(|ec| ec.a > 0.0 && m_ew > 0.0)
                .map(|ec| (ec, m_ew));
            draw_marker(
                surface,
                sr.center_x(),
                sr.center_y(),
                r,
                shape,
                m_fill,
                edge,
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = item_edge.unwrap_or(theme.patch_edgecolor);
            fill_stroke_rect(surface, sr, Some(col), None);
            if let Some(h) = item_hatch
                && !h.is_none()
            {
                let _ = draw_hatch_in_rect(
                    surface,
                    sr,
                    sr,
                    h,
                    hatch_stroke_color(Some(edge_col), col.a, theme),
                );
            }
            if edge_col.a > 0.0 && theme.patch_linewidth > 0.0 {
                fill_stroke_rect(surface, sr, None, Some((edge_col, theme.patch_linewidth)));
            }
        }
        LegendSwatchKind::Tuple(sub_entries) => {
            let n = sub_entries.len();
            if n == 0 {
                return;
            }
            let first_tag = pdf_swatch_kind_tag(&sub_entries[0].kind);
            let homogeneous = n > 1
                && sub_entries
                    .iter()
                    .all(|s| pdf_swatch_kind_tag(&s.kind) == first_tag);
            for (k, sub) in sub_entries.iter().enumerate() {
                let sub_rect = if homogeneous {
                    let sub_w = sr.width / (n as f64);
                    Rect::new(sr.x + (k as f64) * sub_w, sr.y, sub_w, sr.height)
                } else {
                    sr
                };
                render_legend_swatch_pdf(
                    surface,
                    sub_rect,
                    sub,
                    sub.edgecolor,
                    sub.markersize,
                    sub.hatch,
                    theme,
                );
            }
        }
    }
}

pub(in super::super) fn render_legend(
    surface: &mut Surface<'_>,
    leg: &LegendLayout,
    theme: &Theme,
    fonts: &FontPack,
) {
    if leg.frameon {
        let r = leg.box_rect;
        let rx = if leg.fancybox { 3.5 } else { 0.0 };
        if leg.shadow {
            let sh = Rect::new(r.x + 2.0, r.y + 2.0, r.width, r.height);
            let shadow_col = Color::BLACK.with_alpha(0.18);
            if rx > 0.0 {
                let pts = rounded_rect_points(sh, rx);
                fill_stroke_polygon(surface, &pts, Some(shadow_col), None);
            } else {
                fill_rect(surface, sh, shadow_col);
            }
        }
        let fill = leg.facecolor.with_alpha(leg.facecolor.a * leg.framealpha);
        if rx > 0.0 {
            let pts = rounded_rect_points(r, rx);
            fill_stroke_polygon(
                surface,
                &pts,
                Some(fill),
                Some((leg.edgecolor, theme.axes_linewidth)),
            );
        } else {
            fill_stroke_rect(
                surface,
                r,
                Some(fill),
                Some((leg.edgecolor, theme.axes_linewidth)),
            );
        }
    }

    if let Some(ref title) = leg.title {
        draw_positioned_text(surface, fonts, title);
    }

    for item in &leg.items {
        let sr = item.swatch_rect;
        let item_edge = item.edgecolor.or(item.entry.edgecolor);
        let item_ms = item.markersize.or(item.entry.markersize);
        let item_hatch = item.hatch.or(item.entry.hatch);
        render_legend_swatch_pdf(
            surface,
            sr,
            &item.entry,
            item_edge,
            item_ms,
            item_hatch,
            theme,
        );

        draw_text_anchored(
            surface,
            fonts,
            &item.entry.label,
            [item.label_x, item.label_y],
            AnchoredTextStyle {
                font_size: leg.fontsize,
                weight: FontWeight::Normal,
                color: leg.item_text_color(item, theme),
                align: TextAlign::Left,
                rotation_deg: 0.0,
            },
        );
    }
}
