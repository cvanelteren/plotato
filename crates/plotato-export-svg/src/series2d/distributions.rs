use crate::util::{DataMapper2D, push_opacity_attr, push_text};
use plotato_style::{Color, FontWeight, TextAlign, Theme};
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    color: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    emit_hatched_rect(
        out, rx, ry, rw, rh, color, fill_alpha, edgecolor, edgewidth, alpha, None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_hatched_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    color: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch_id: Option<&str>,
) {
    if let Some(pat_id) = hatch_id {
        if fill_alpha > 0.0 {
            let _ = write!(
                out,
                "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{}\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(
            out,
            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"url(#{pat_id})\""
        );
        if let Some(ec) = edgecolor
            && edgewidth > 0.0
        {
            let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                    ec.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            }
        }
        out.push_str("/>\n");
        return;
    }

    let _ = write!(
        out,
        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\""
    );
    if fill_alpha > 0.0 {
        let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", fill_alpha);
    } else {
        out.push_str(" fill=\"none\"");
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
        if stroke_alpha > 0.0 {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
        }
    }
    out.push_str("/>\n");
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_pie(
    out: &mut String,
    values: &[f64],
    labels: &[String],
    colors: &[Color],
    explode: &[f64],
    start_angle_deg: f64,
    show_pct: bool,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let total: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if total <= 0.0 || !total.is_finite() {
        return;
    }

    let pb = mapper.plot_box;
    let cx = pb.center_x();
    let cy = pb.center_y();
    let min_dim = pb.width.min(pb.height);
    if min_dim <= 2.0 {
        return;
    }

    let has_labels = labels.iter().any(|l| !l.trim().is_empty());
    let max_explode = explode
        .iter()
        .copied()
        .filter(|e| e.is_finite() && *e > 0.0)
        .fold(0.0_f64, f64::max);
    let base_r = (if has_labels {
        min_dim * 0.34
    } else {
        min_dim * 0.42
    }) / (1.0 + max_explode * 0.5).max(1.0);

    let sep_col = theme.axes_facecolor;
    let mut cur_deg = if start_angle_deg.is_finite() {
        start_angle_deg
    } else {
        0.0
    };

    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let sweep_deg = frac * 360.0;
        let a0 = cur_deg.to_radians();
        let a1 = (cur_deg + sweep_deg).to_radians();
        let amid = (cur_deg + 0.5 * sweep_deg).to_radians();
        let exp_dist = explode
            .get(i)
            .copied()
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or(0.0)
            * base_r;
        let wcx = cx + exp_dist * amid.cos();
        let wcy = cy - exp_dist * amid.sin();

        let col = colors
            .get(i)
            .copied()
            .unwrap_or_else(|| theme.cycle.color_at(i));
        let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);

        if sweep_deg >= 359.999 {
            let _ = write!(
                out,
                "<circle cx=\"{wcx:.2}\" cy=\"{wcy:.2}\" r=\"{base_r:.2}\" fill=\"{}\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            let _ = writeln!(
                out,
                " stroke=\"{}\" stroke-width=\"0.80\"/>",
                sep_col.to_svg_rgb()
            );
        } else {
            let x0 = wcx + base_r * a0.cos();
            let y0 = wcy - base_r * a0.sin();
            let x1 = wcx + base_r * a1.cos();
            let y1 = wcy - base_r * a1.sin();
            let large_arc = if sweep_deg > 180.0 { 1 } else { 0 };
            let _ = write!(
                out,
                "<path d=\"M {wcx:.2} {wcy:.2} L {x0:.2} {y0:.2} A {base_r:.2} {base_r:.2} 0 {large_arc} 0 {x1:.2} {y1:.2} Z\" fill=\"{}\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            let _ = writeln!(
                out,
                " stroke=\"{}\" stroke-width=\"0.80\" stroke-linejoin=\"round\"/>",
                sep_col.to_svg_rgb()
            );
        }

        if show_pct && frac >= 0.02 {
            let pct_str = format!("{:.1}%", frac * 100.0);
            let px = wcx + 0.62 * base_r * amid.cos();
            let py = wcy - 0.62 * base_r * amid.sin();
            push_text(
                out,
                &pct_str,
                px,
                py,
                theme.tick_label_size,
                FontWeight::Medium,
                col.contrasting_text_color(),
                TextAlign::Center,
                0.0,
            );
        }

        if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let lx = wcx + 1.14 * base_r * amid.cos();
            let ly = wcy - 1.14 * base_r * amid.sin();
            let cos_m = amid.cos();
            let align = if cos_m > 0.2 {
                TextAlign::Left
            } else if cos_m < -0.2 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            push_text(
                out,
                lbl,
                lx,
                ly,
                theme.tick_label_size,
                FontWeight::Normal,
                theme.label_color,
                align,
                0.0,
            );
        }

        cur_deg += sweep_deg;
    }
}
