use crate::SvgError;
use crate::markers::push_marker;
use crate::util::{
    normalize_scalar, push_dash_attr, push_opacity_attr, push_positioned_text, push_text,
    write_escaped_xml,
};
use megaplot_core::{ColorNorm, LegendSwatchKind, Side};
use megaplot_layout::{ColorbarLayout, LegendLayout};
use megaplot_style::{
    Color, Colormap, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, estimate_text_size,
    format_mathtext,
};
use std::fmt::Write as _;

const COLORBAR_STOPS: usize = 32;

fn emit_gradient_stop(out: &mut String, t: f64, col: Color) {
    let pct = (t.clamp(0.0, 1.0)) * 100.0;
    let _ = write!(
        out,
        "  <stop offset=\"{pct:.2}%\" stop-color=\"{}\"",
        col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", col.a);
    out.push_str("/>\n");
}

fn emit_uniform_gradient_stops(out: &mut String, cmap: &Colormap) {
    for s in 0..COLORBAR_STOPS {
        let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
        emit_gradient_stop(out, t, cmap.sample(t));
    }
}

pub fn write_colorbar_gradient_def(
    out: &mut String,
    idx: usize,
    cb: &ColorbarLayout,
) -> Result<(), SvgError> {
    let cmap = Colormap::by_name(&cb.colormap)?;
    let (x1, y1, x2, y2) = if cb.horizontal {
        ("0%", "0%", "100%", "0%")
    } else {
        ("0%", "100%", "0%", "0%")
    };
    let _ = writeln!(
        out,
        "<linearGradient id=\"cb-grad-{idx}\" x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\">"
    );

    let span = cb.vmax - cb.vmin;
    let valid_span = cb.vmin.is_finite() && cb.vmax.is_finite() && span.abs() >= 1e-30;

    match &cb.norm {
        ColorNorm::Boundary(boundaries) if valid_span && boundaries.len() >= 2 => {
            let clean: Vec<f64> = boundaries
                .iter()
                .copied()
                .filter(|b| b.is_finite())
                .collect();
            if clean.len() >= 2 {
                let n_bins = clean.len() - 1;
                for i in 0..n_bins {
                    let t0 = ((clean[i] - cb.vmin) / span).clamp(0.0, 1.0);
                    let t1 = ((clean[i + 1] - cb.vmin) / span).clamp(0.0, 1.0);
                    let (lo_t, hi_t) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                    let col = cmap.sample((i as f64 + 0.5) / n_bins as f64);
                    emit_gradient_stop(out, lo_t, col);
                    emit_gradient_stop(out, hi_t, col);
                }
            } else {
                emit_uniform_gradient_stops(out, &cmap);
            }
        }
        ColorNorm::TwoSlope { vcenter } if valid_span && vcenter.is_finite() => {
            let mut ts: Vec<f64> = (0..COLORBAR_STOPS)
                .map(|s| s as f64 / (COLORBAR_STOPS - 1) as f64)
                .collect();
            let tc = ((vcenter - cb.vmin) / span).clamp(0.0, 1.0);
            if tc > 0.0 && tc < 1.0 {
                ts.push(tc);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
            for t in ts {
                let val = cb.vmin + t * span;
                let norm_t = cb.norm.normalize(val, cb.vmin, cb.vmax);
                emit_gradient_stop(out, t, cmap.sample(norm_t));
            }
        }
        ColorNorm::Linear | ColorNorm::Log => {
            emit_uniform_gradient_stops(out, &cmap);
        }
        _ => {
            emit_uniform_gradient_stops(out, &cmap);
        }
    }

    out.push_str("</linearGradient>\n");
    Ok(())
}

pub fn render_colorbar(out: &mut String, idx: usize, cb: &ColorbarLayout, theme: &Theme) {
    let r = cb.bar_rect;
    let _ = write!(
        out,
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"url(#cb-grad-{idx})\"",
        r.x, r.y, r.width, r.height
    );
    if theme.colorbar_frameon {
        let _ = write!(
            out,
            " stroke=\"{}\" stroke-width=\"{:.2}\"",
            theme.axes_edgecolor.to_svg_rgb(),
            theme.axes_linewidth
        );
    } else {
        out.push_str(" stroke=\"none\"");
    }
    out.push_str("/>\n");

    let tick_len = theme.tick_major_size;
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;

    for t in &cb.ticks.major {
        let span = cb.vmax - cb.vmin;
        if !t.value.is_finite() || !span.is_finite() || span.abs() < 1e-30 {
            continue;
        }
        let raw_u = (t.value - cb.vmin) / span;
        if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
            continue;
        }
        let u = match &cb.norm {
            ColorNorm::Log => cb.norm.normalize(t.value, cb.vmin, cb.vmax),
            _ => normalize_scalar(t.value, cb.vmin, cb.vmax),
        };
        let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);

        match cb.side {
            Side::Right => {
                let ty = r.bottom() - u * r.height;
                let _ = writeln!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{ty:.2}\" x2=\"{:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                    r.right(),
                    r.right() + tick_len,
                    tick_col.to_svg_rgb()
                );
                push_text(
                    out,
                    &t.label,
                    r.right() + tick_len + tick_pad,
                    ty,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    TextAlign::Left,
                    0.0,
                );
            }
            Side::Left => {
                let ty = r.bottom() - u * r.height;
                let _ = writeln!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{ty:.2}\" x2=\"{:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                    r.x - tick_len,
                    r.x,
                    tick_col.to_svg_rgb()
                );
                push_text(
                    out,
                    &t.label,
                    r.x - tick_len - tick_pad,
                    ty,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    TextAlign::Right,
                    0.0,
                );
            }
            Side::Bottom => {
                let tx = r.x + u * r.width;
                let _ = writeln!(
                    out,
                    "<line x1=\"{tx:.2}\" y1=\"{:.2}\" x2=\"{tx:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                    r.bottom(),
                    r.bottom() + tick_len,
                    tick_col.to_svg_rgb()
                );
                push_text(
                    out,
                    &t.label,
                    tx,
                    r.bottom() + tick_len + tick_pad + 0.5 * th,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    TextAlign::Center,
                    0.0,
                );
            }
            Side::Top => {
                let tx = r.x + u * r.width;
                let _ = writeln!(
                    out,
                    "<line x1=\"{tx:.2}\" y1=\"{:.2}\" x2=\"{tx:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                    r.y - tick_len,
                    r.y,
                    tick_col.to_svg_rgb()
                );
                push_text(
                    out,
                    &t.label,
                    tx,
                    r.y - tick_len - tick_pad - 0.5 * th,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    TextAlign::Center,
                    0.0,
                );
            }
        }
    }

    if let Some(label) = &cb.label {
        push_positioned_text(out, label);
    }
}

pub fn render_legend(out: &mut String, legend: &LegendLayout, theme: &Theme) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }

    if legend.frameon {
        let r = legend.box_rect;
        let fill_alpha = (legend.facecolor.a * legend.framealpha).clamp(0.0, 1.0);
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
            r.x,
            r.y,
            r.width,
            r.height,
            legend.facecolor.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", fill_alpha);
        let _ = write!(
            out,
            " stroke=\"{}\" stroke-width=\"{:.2}\"",
            legend.edgecolor.to_svg_rgb(),
            theme.axes_linewidth
        );
        push_opacity_attr(out, "stroke-opacity", legend.edgecolor.a);
        out.push_str("/>\n");
    }

    if let Some(title) = &legend.title {
        push_positioned_text(out, title);
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let cy = sr.center_y();
        let col = item.entry.color;
        match item.entry.kind {
            LegendSwatchKind::Line {
                linewidth,
                linestyle,
                marker,
            } => {
                if linestyle != LineStyle::None && linewidth > 0.0 && col.a > 0.0 {
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{cy:.2}\" x2=\"{:.2}\" y2=\"{cy:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\"",
                        sr.x,
                        sr.right(),
                        col.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", col.a);
                    push_dash_attr(out, linestyle, linewidth);
                    out.push_str("/>\n");
                }
                if marker != MarkerShape::None {
                    let msize = theme.marker_size.min(sr.height.max(3.5));
                    push_marker(out, marker, sr.center_x(), cy, msize, col, None, 0.0, 1.0);
                }
            }
            LegendSwatchKind::Marker { marker } => {
                let msize = theme.marker_size.min((sr.height * 0.95).max(3.5));
                push_marker(out, marker, sr.center_x(), cy, msize, col, None, 0.0, 1.0);
            }
            LegendSwatchKind::Patch => {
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
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{:.2}\"",
                    theme.patch_edgecolor.to_svg_rgb(),
                    theme.patch_linewidth
                );
                out.push_str("/>\n");
            }
        }

        let _ = write!(
            out,
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{:.2}\" fill=\"{}\"",
            item.label_x,
            item.label_y,
            legend.fontsize,
            theme.label_color.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", theme.label_color.a);
        out.push_str(" text-anchor=\"start\" dominant-baseline=\"central\">");
        let formatted_label = format_mathtext(&item.entry.label);
        write_escaped_xml(out, &formatted_label);
        out.push_str("</text>\n");
    }
}
