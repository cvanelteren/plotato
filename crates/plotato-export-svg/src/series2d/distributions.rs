use super::push_simple_line;
use crate::hatch::{HatchRegistry, resolve_hatch_color};
use crate::markers::push_marker;
use crate::util::{DataMapper2D, push_opacity_attr, push_text};
use plotato_core::{compute_box_stats, compute_histogram, compute_violin_stats};
use plotato_style::{Color, FontWeight, HatchPattern, MarkerShape, TextAlign, Theme};
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_bar(
    out: &mut String,
    positions: &[f64],
    heights: &[f64],
    bottoms: Option<&[f64]>,
    width: f64,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }

        let rect = if !horizontal {
            let x0 = mapper.map_x(pos - half_w);
            let x1 = mapper.map_x(pos + half_w);
            let y0 = map_val_with_log_base_fallback(b, mapper, false);
            let y1 = mapper.map_y(b + h);
            (x0, y0, x1, y1)
        } else {
            let x0 = map_val_with_log_base_fallback(b, mapper, true);
            let x1 = mapper.map_x(b + h);
            let y0 = mapper.map_y(pos - half_w);
            let y1 = mapper.map_y(pos + half_w);
            (x0, y0, x1, y1)
        };

        let (cx0, cy0, cx1, cy1) = rect;
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();

        emit_hatched_rect(
            out,
            rx,
            ry,
            rw,
            rh,
            color,
            fill_alpha,
            edgecolor,
            edgewidth,
            alpha,
            hatch_id.as_deref(),
        );
    }
}

fn map_val_with_log_base_fallback(v: f64, mapper: &DataMapper2D<'_>, is_x: bool) -> f64 {
    let mapped = if is_x {
        mapper.map_x(v)
    } else {
        mapper.map_y(v)
    };
    if mapped.is_finite() {
        return mapped;
    }
    if v == 0.0 {
        if is_x {
            if mapper.invert_x {
                mapper.plot_box.right()
            } else {
                mapper.plot_box.x
            }
        } else if mapper.invert_y {
            mapper.plot_box.y
        } else {
            mapper.plot_box.bottom()
        }
    } else {
        f64::NAN
    }
}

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
fn emit_hatched_rect(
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
pub(super) fn render_histogram(
    out: &mut String,
    values: &[f64],
    bins: usize,
    range: Option<(f64, f64)>,
    density: bool,
    cumulative: bool,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth = theme.patch_linewidth;
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    for (i, &c) in hist.counts.iter().enumerate() {
        let e0 = hist.edges[i];
        let e1 = hist.edges[i + 1];
        if !e0.is_finite() || !e1.is_finite() || !c.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x(e0),
                map_val_with_log_base_fallback(0.0, mapper, false),
                mapper.map_x(e1),
                mapper.map_y(c),
            )
        } else {
            (
                map_val_with_log_base_fallback(0.0, mapper, true),
                mapper.map_y(e0),
                mapper.map_x(c),
                mapper.map_y(e1),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        emit_hatched_rect(
            out,
            rx,
            ry,
            rw,
            rh,
            color,
            fill_alpha,
            edgecolor,
            edgewidth,
            alpha,
            hatch_id.as_deref(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_boxplot(
    out: &mut String,
    groups: &[plotato_core::BoxGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    show_fliers: bool,
    show_means: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let hw = 0.5 * width.abs();
    let cw = 0.25 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let median_w = (stroke_w * 1.8).max(1.3);
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edge_alpha = (edgecolor.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, Some(edgecolor), theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_box_stats(&group.values);

        let map_pv = |p: f64, v: f64| -> Option<(f64, f64)> {
            if horizontal {
                mapper.map_point(v, p)
            } else {
                mapper.map_point(p, v)
            }
        };

        // Whiskers
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.min_whisker), map_pv(pos, stats.q1))
        {
            push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.q3), map_pv(pos, stats.max_whisker))
        {
            push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
        }

        // End caps
        for &wval in &[stats.min_whisker, stats.max_whisker] {
            if let (Some((x0, y0)), Some((x1, y1))) =
                (map_pv(pos - cw, wval), map_pv(pos + cw, wval))
            {
                push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
            }
        }

        // IQR Box
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos - hw, stats.q1), map_pv(pos + hw, stats.q3))
        {
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs();
            let rh = (y1 - y0).abs();
            emit_hatched_rect(
                out,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                Some(edgecolor),
                stroke_w,
                alpha,
                hatch_id.as_deref(),
            );
        }

        // Median line
        if let (Some((x0, y0)), Some((x1, y1))) = (
            map_pv(pos - hw, stats.median),
            map_pv(pos + hw, stats.median),
        ) {
            push_simple_line(out, x0, y0, x1, y1, edgecolor, median_w, edge_alpha);
        }

        // Mean diamond
        if show_means && let Some((mx, my)) = map_pv(pos, stats.mean) {
            push_marker(
                out,
                MarkerShape::Diamond,
                mx,
                my,
                (theme.marker_size * 1.15).max(4.5),
                Color::WHITE,
                Some(edgecolor),
                stroke_w,
                alpha,
            );
        }

        // Fliers
        if show_fliers {
            for &flier in &stats.fliers {
                if let Some((fx, fy)) = map_pv(pos, flier) {
                    push_marker(
                        out,
                        MarkerShape::Circle,
                        fx,
                        fy,
                        3.5,
                        Color::TRANSPARENT,
                        Some(edgecolor),
                        stroke_w,
                        alpha,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_violinplot(
    out: &mut String,
    groups: &[plotato_core::ViolinGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    side: plotato_core::ViolinSide,
    show_box: bool,
    show_median: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let hw = 0.5 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edge_alpha = (edgecolor.a * alpha).clamp(0.0, 1.0);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_violin_stats(&group.values, 64);
        if stats.grid.is_empty() || stats.grid.len() != stats.density.len() {
            continue;
        }
        let max_d = stats.density.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 0.0 || !max_d.is_finite() {
            continue;
        }

        let map_pv = |p: f64, v: f64| -> Option<(f64, f64)> {
            if horizontal {
                mapper.map_point(v, p)
            } else {
                mapper.map_point(p, v)
            }
        };

        let mut pts = Vec::with_capacity(stats.grid.len() * 2);
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()) {
            let off_hi = match side {
                plotato_core::ViolinSide::Low => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::High => (d / max_d) * hw,
            };
            if let Some(pt) = map_pv(pos + off_hi, g) {
                pts.push(pt);
            }
        }
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()).rev() {
            let off_lo = match side {
                plotato_core::ViolinSide::High => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::Low => (d / max_d) * hw,
            };
            if let Some(pt) = map_pv(pos - off_lo, g) {
                pts.push(pt);
            }
        }

        if pts.len() >= 3 {
            out.push_str("<polygon points=\"");
            for (idx, &(px, py)) in pts.iter().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if edge_alpha > 0.0 && stroke_w > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{stroke_w:.2}\"",
                    edgecolor.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", edge_alpha);
            }
            out.push_str("/>\n");
        }

        let bs = &stats.box_stats;
        let inner_hw = hw * 0.14;
        let (box_lo, box_hi, center_pos) = match side {
            plotato_core::ViolinSide::Both => (pos - inner_hw, pos + inner_hw, pos),
            plotato_core::ViolinSide::Low => (pos - inner_hw, pos, pos - 0.5 * inner_hw),
            plotato_core::ViolinSide::High => (pos, pos + inner_hw, pos + 0.5 * inner_hw),
        };
        if show_box {
            if let (Some((x0, y0)), Some((x1, y1))) = (
                map_pv(center_pos, bs.min_whisker),
                map_pv(center_pos, bs.max_whisker),
            ) {
                push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(box_lo, bs.q1), map_pv(box_hi, bs.q3))
            {
                let (rx, ry, mut rw, mut rh) =
                    (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                // Ensure miniature IQR bar remains clearly visible even at narrow widths.
                let min_bar_px = 2.6;
                let (adj_rx, adj_ry) = if !horizontal && rw < min_bar_px {
                    let cx = rx + 0.5 * rw;
                    rw = min_bar_px;
                    (cx - 0.5 * rw, ry)
                } else if horizontal && rh < min_bar_px {
                    let cy = ry + 0.5 * rh;
                    rh = min_bar_px;
                    (rx, cy - 0.5 * rh)
                } else {
                    (rx, ry)
                };
                emit_rect(
                    out, adj_rx, adj_ry, rw, rh, edgecolor, edge_alpha, None, 0.0, alpha,
                );
            }
        }

        if show_median && let Some((mx, my)) = map_pv(center_pos, bs.median) {
            push_marker(
                out,
                MarkerShape::Circle,
                mx,
                my,
                3.6,
                Color::WHITE,
                Some(edgecolor),
                stroke_w,
                alpha,
            );
        }
    }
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
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"0.80\"/>\n",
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
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"0.80\" stroke-linejoin=\"round\"/>\n",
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
