use crate::hatch::HatchRegistry;
use crate::markers::{MarkerStyle, push_marker};
use crate::util::{
    ChromeKind, SvgTextStyle, adaptive_chrome_ctx, emit_chrome, push_chunk_isolated_text,
    push_dash_attr, push_opacity_attr, push_positioned_text, push_rich_mathtext_svg,
    svg_baseline_y, svg_has_rich_mathtext, svg_text_needs_chunk_isolation, write_svg_text_body,
};
use plotato_core::{LegendEntry, LegendSwatchKind, legend_tuple_is_homogeneous};
use plotato_layout::{LegendLayout, Rect};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme};
use std::fmt::Write as _;

#[derive(Clone, Copy)]
struct SwatchOverrides {
    edgecolor: Option<Color>,
    markersize: Option<f64>,
    hatch: Option<HatchPattern>,
}

fn render_legend_swatch(
    out: &mut String,
    sr: Rect,
    entry: &LegendEntry,
    ov: SwatchOverrides,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let cy = sr.center_y();
    let col = entry.color;
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 && col.a > 0.0 {
                let _ = write!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{cy:.2}\" x2=\"{:.2}\" y2=\"{cy:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\"",
                    sr.x,
                    sr.right(),
                    col.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", col.a);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
            if *marker != MarkerShape::None {
                let msize = ov
                    .markersize
                    .unwrap_or(theme.marker_size)
                    .min((sr.height * 1.15).max(3.5));
                let mfc = entry.markerfacecolor.unwrap_or(col);
                let edge_w = entry
                    .markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if ov.edgecolor.is_some() {
                        theme.patch_linewidth.max(0.5)
                    } else {
                        0.0
                    });
                push_marker(
                    out,
                    *marker,
                    (sr.center_x(), cy),
                    MarkerStyle {
                        size_pt: msize,
                        fill: mfc,
                        edgecolor: ov.edgecolor,
                        edgewidth: edge_w,
                        alpha: 1.0,
                    },
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = ov
                .markersize
                .unwrap_or(theme.marker_size)
                .min((sr.height * 1.1).max(3.5));
            let mfc = entry.markerfacecolor.unwrap_or(col);
            let edge_w = entry
                .markeredgewidth
                .filter(|w| w.is_finite() && *w >= 0.0)
                .unwrap_or(if ov.edgecolor.is_some() {
                    theme.patch_linewidth.max(0.5)
                } else {
                    0.0
                });
            push_marker(
                out,
                *marker,
                (sr.center_x(), cy),
                MarkerStyle {
                    size_pt: msize,
                    fill: mfc,
                    edgecolor: ov.edgecolor,
                    edgewidth: edge_w,
                    alpha: 1.0,
                },
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = ov.edgecolor.unwrap_or(theme.patch_edgecolor);
            let _ = write!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
                sr.x,
                sr.y,
                sr.width,
                sr.height,
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", col.a);
            if edge_col.a > 0.0 && theme.patch_linewidth > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{:.2}\"",
                    edge_col.to_svg_rgb(),
                    theme.patch_linewidth
                );
                push_opacity_attr(out, "stroke-opacity", edge_col.a);
            } else {
                out.push_str(" stroke=\"none\"");
            }
            out.push_str("/>\n");
            if let Some(h) = ov.hatch
                && !h.is_none()
            {
                let h_col = crate::hatch::resolve_hatch_color(col, col.a, ov.edgecolor, theme);
                if let Some(hid) = hatches.register(h, h_col, 1.0) {
                    let _ = writeln!(
                        out,
                        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"url(#{hid})\" stroke=\"none\"/>",
                        sr.x, sr.y, sr.width, sr.height
                    );
                }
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
                render_legend_swatch(
                    out,
                    sub_rect,
                    sub,
                    SwatchOverrides {
                        edgecolor: sub.edgecolor,
                        markersize: sub.markersize.filter(|s| s.is_finite() && *s > 0.0),
                        hatch: sub.hatch,
                    },
                    theme,
                    hatches,
                );
            }
        }
    }
}

/// Render a legend; when `outer` (legend sits on the host background) and an adaptive
/// embed render is active, tag only the default frame and the default-ink text labels at
/// their emission sites. Series samples (markers, lines, bars, patches) are never tagged.
pub(crate) fn render_legend(
    out: &mut String,
    legend: &LegendLayout,
    theme: &Theme,
    hatches: &mut HatchRegistry,
    outer: bool,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }
    // An explicit user face or edge is a deliberate frame: keep it painted as requested. Text
    // adapts only when it sits on the host (no painted frame) or on the adaptive default frame;
    // on a user-painted frame it keeps its original ink for contrast against that frame.
    let painted = legend.frameon && legend.facecolor.a * legend.framealpha > 0.0;
    let frame_ok = outer && !legend.explicit_facecolor && !legend.explicit_edgecolor;
    // Explicit label ink (rc `label_color` override, legend `label_color`/`title_color`, or a
    // per-entry `text_color`) is deliberate: it is never adapted.
    let label_adaptive =
        adaptive_chrome_ctx().is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));
    let text_ok = outer && label_adaptive && (!painted || frame_ok);

    if legend.frameon {
        let r = legend.box_rect;
        let rx = if legend.fancybox {
            3.5_f64.min(0.5 * r.width.min(r.height))
        } else {
            0.0
        };
        if legend.shadow {
            let _ = write!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                r.x + 2.0,
                r.y + 2.0,
                r.width,
                r.height,
            );
            if rx > 0.0 {
                let _ = write!(out, " rx=\"{rx:.2}\" ry=\"{rx:.2}\"");
            }
            out.push_str(" fill=\"rgb(0,0,0)\" fill-opacity=\"0.18\" stroke=\"none\"/>\n");
        }
        let fill_alpha = (legend.facecolor.a * legend.framealpha).clamp(0.0, 1.0);
        emit_chrome(out, ChromeKind::Frame, frame_ok, |out| {
            let _ = write!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                r.x, r.y, r.width, r.height,
            );
            if rx > 0.0 {
                let _ = write!(out, " rx=\"{rx:.2}\" ry=\"{rx:.2}\"");
            }
            let _ = write!(out, " fill=\"{}\"", legend.facecolor.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{:.2}\"",
                legend.edgecolor.to_svg_rgb(),
                theme.axes_linewidth
            );
            push_opacity_attr(out, "stroke-opacity", legend.edgecolor.a);
            out.push_str("/>\n");
        });
    }

    if let Some(title) = &legend.title {
        let title_text_ok = text_ok && legend.title_color.is_none() && legend.label_color.is_none();
        emit_chrome(out, ChromeKind::Text, title_text_ok, |out| {
            push_positioned_text(out, title);
        });
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let ov = SwatchOverrides {
            edgecolor: item.edgecolor.or(item.entry.edgecolor),
            markersize: item
                .markersize
                .or(item.entry.markersize)
                .filter(|s| s.is_finite() && *s > 0.0),
            hatch: item.hatch.or(item.entry.hatch),
        };
        render_legend_swatch(out, sr, &item.entry, ov, theme, hatches);

        let text_color = legend.item_text_color(item, theme);
        let item_text_ok = text_ok
            && item.text_color.is_none()
            && item.entry.text_color.is_none()
            && legend.label_color.is_none();
        emit_chrome(out, ChromeKind::Text, item_text_ok, |out| {
            let pos = (item.label_x, item.label_y);
            if svg_has_rich_mathtext(&item.entry.label) {
                let font_stack = theme.font_family_stack();
                let style = SvgTextStyle::plain(
                    legend.fontsize,
                    FontWeight::Normal,
                    text_color,
                    TextAlign::Left,
                    0.0,
                )
                .with_font_family(font_stack.as_ref());
                push_rich_mathtext_svg(out, &item.entry.label, pos, pos, style);
            } else if svg_text_needs_chunk_isolation(&item.entry.label) {
                let font_stack = theme.font_family_stack();
                let style = SvgTextStyle::plain(
                    legend.fontsize,
                    FontWeight::Normal,
                    text_color,
                    TextAlign::Left,
                    0.0,
                )
                .with_font_family(font_stack.as_ref());
                push_chunk_isolated_text(out, &item.entry.label, pos, pos, style);
            } else {
                let baseline_y = svg_baseline_y(item.label_y, legend.fontsize);
                let _ = write!(
                    out,
                    "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{:.2}\" fill=\"{}\"",
                    item.label_x,
                    baseline_y,
                    legend.fontsize,
                    text_color.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", text_color.a);
                out.push_str(" text-anchor=\"start\">");
                write_svg_text_body(out, &item.entry.label, item.label_x, legend.fontsize);
                out.push_str("</text>\n");
            }
        });
    }
}
