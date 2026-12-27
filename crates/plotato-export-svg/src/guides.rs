use crate::SvgError;
use crate::hatch::HatchRegistry;
use crate::markers::push_marker;
use crate::util::{
    push_dash_attr, push_opacity_attr, push_positioned_text, push_text, write_svg_text_body,
};
use plotato_core::{ColorNorm, ColorbarExtend, FigureSpec, LegendEntry, LegendSwatchKind, Side};
use plotato_layout::{ColorbarLayout, LegendLayout, PositionedText, Rect};
use plotato_style::{
    Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme,
    TickDirection, estimate_text_size,
};
use std::fmt::Write as _;

const COLORBAR_STOPS: usize = 32;

#[inline]
fn sample_cmap(cmap: &Colormap, t: f64, reverse: bool) -> Color {
    let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
    cmap.sample(if reverse { 1.0 - clamped } else { clamped })
}

fn clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
    let mut clean: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|b| b.is_finite())
        .collect();
    if clean.len() < 2 {
        return None;
    }
    if !clean.windows(2).all(|w| w[0] <= w[1]) {
        clean.sort_by(|a, b| a.total_cmp(b));
    }
    clean.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0));
    if clean.len() < 2 {
        return None;
    }
    Some(clean)
}

fn colorbar_value_to_frac(v: f64, vmin: f64, vmax: f64, norm: &ColorNorm) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match norm {
        ColorNorm::Boundary(edges) | ColorNorm::Segmented(edges) => {
            if let Some(clean) = clean_sorted_boundaries(edges) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
        }
        ColorNorm::Discrete { boundaries, inner } => {
            if let Some(clean) = clean_sorted_boundaries(boundaries) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
            // Degenerate boundaries fall back to the inner norm, matching write_colorbar_gradient_def.
            return colorbar_value_to_frac(v, vmin, vmax, inner);
        }
        _ => {}
    }

    if !vmin.is_finite() || !vmax.is_finite() {
        return None;
    }
    let (lo, hi) = if vmin <= vmax {
        (vmin, vmax)
    } else {
        (vmax, vmin)
    };
    let span = hi - lo;
    if span.abs() < 1e-30 {
        return ((v - lo).abs() <= 1e-12 * lo.abs().max(1.0)).then_some(0.5);
    }
    let raw_u = (v - lo) / span;
    if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
        return None;
    }
    // Keep tick positions strictly synced with `write_colorbar_gradient_def`:
    // - TwoSlope / Diverging (finite vcenter) and Power warp the gradient stops over
    //   linear bar coordinates `t = (v - lo) / span`, so tick `v` aligns with `raw_u`.
    // - All other norms (Linear, Log, SymLog, Segmented, etc.) use uniform gradient stops
    //   and place ticks at `norm.normalize(v, lo, hi)`.
    let u = match norm {
        ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. }
            if vcenter.is_finite() =>
        {
            raw_u
        }
        ColorNorm::SeaLevel { sea_level } if sea_level.is_finite() => raw_u,
        ColorNorm::Power { .. } => raw_u,
        _ => norm.normalize(v, lo, hi),
    };
    Some(u.clamp(0.0, 1.0))
}

fn adjust_colorbar_rect_and_label(
    mut bar_rect: Rect,
    horizontal: bool,
    label: Option<&PositionedText>,
    fig_w: f64,
    fig_h: f64,
) -> (Rect, Option<PositionedText>) {
    let Some(orig_lbl) = label else {
        return (bar_rect, None);
    };
    let mut lbl = orig_lbl.clone();
    if !fig_w.is_finite() || !fig_h.is_finite() || fig_w <= 8.0 || fig_h <= 8.0 {
        return (bar_rect, Some(lbl));
    }
    let margin = 2.0;
    let (tw, th) = estimate_text_size(&lbl.text, lbl.font_size, lbl.weight == FontWeight::Bold);
    let (sin_r, cos_r) = lbl.rotation_deg.to_radians().sin_cos();
    let box_w = tw * cos_r.abs() + th * sin_r.abs();
    let box_h = tw * sin_r.abs() + th * cos_r.abs();
    let (left_ext, right_ext) = match lbl.align {
        TextAlign::Left => (0.5 * th * sin_r.abs(), box_w - 0.5 * th * sin_r.abs()),
        TextAlign::Right => (box_w - 0.5 * th * sin_r.abs(), 0.5 * th * sin_r.abs()),
        TextAlign::Center => (0.5 * box_w, 0.5 * box_w),
    };
    let half_h = 0.5 * box_h;

    if horizontal {
        if lbl.x > bar_rect.right() && lbl.x + right_ext > fig_w - margin {
            let overflow = (lbl.x + right_ext) - (fig_w - margin);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.width -= shrink;
            lbl.x -= shrink;
        } else if lbl.x < bar_rect.x && lbl.x - left_ext < margin {
            let overflow = margin - (lbl.x - left_ext);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.x += shrink;
            bar_rect.width -= shrink;
            lbl.x += shrink;
        }
    } else if lbl.y < bar_rect.y && lbl.y - half_h < margin {
        let overflow = margin - (lbl.y - half_h);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.y += shrink;
        bar_rect.height -= shrink;
        lbl.y += shrink;
    } else if lbl.y > bar_rect.bottom() && lbl.y + half_h > fig_h - margin {
        let overflow = (lbl.y + half_h) - (fig_h - margin);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.height -= shrink;
        lbl.y -= shrink;
    }

    let min_x = margin + left_ext;
    let max_x = fig_w - margin - right_ext;
    if min_x <= max_x {
        lbl.x = lbl.x.clamp(min_x, max_x);
    }
    let min_y = margin + half_h;
    let max_y = fig_h - margin - half_h;
    if min_y <= max_y {
        lbl.y = lbl.y.clamp(min_y, max_y);
    }
    (bar_rect, Some(lbl))
}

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

fn emit_uniform_gradient_stops(out: &mut String, cmap: &Colormap, reverse: bool) {
    for s in 0..COLORBAR_STOPS {
        let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
        emit_gradient_stop(out, t, sample_cmap(cmap, t, reverse));
    }
}

fn emit_norm_gradient_stops(
    out: &mut String,
    cmap: &Colormap,
    reverse: bool,
    norm: &ColorNorm,
    lo: f64,
    hi: f64,
) {
    let span = hi - lo;
    let valid_span = lo.is_finite() && hi.is_finite() && span.abs() >= 1e-30;

    match norm {
        ColorNorm::Boundary(boundaries) if boundaries.len() >= 2 => {
            if let Some(clean) = clean_sorted_boundaries(boundaries) {
                let n_bins = clean.len() - 1;
                for i in 0..n_bins {
                    let lo_t = i as f64 / n_bins as f64;
                    let hi_t = (i + 1) as f64 / n_bins as f64;
                    let col = cmap.sample_discrete_bin(i, n_bins, reverse);
                    emit_gradient_stop(out, lo_t, col);
                    emit_gradient_stop(out, hi_t, col);
                }
            } else {
                emit_uniform_gradient_stops(out, cmap, reverse);
            }
        }
        ColorNorm::Discrete { boundaries, inner } => {
            if let Some(clean) = clean_sorted_boundaries(boundaries) {
                let n_bins = clean.len() - 1;
                let lo_b = clean[0];
                let hi_b = clean[n_bins];
                for i in 0..n_bins {
                    let lo_t = i as f64 / n_bins as f64;
                    let hi_t = (i + 1) as f64 / n_bins as f64;
                    let center = 0.5 * (clean[i] + clean[i + 1]);
                    let raw_t = if (hi_b - lo_b).abs() < 1e-30 {
                        inner.normalize(center, lo, hi)
                    } else {
                        inner.normalize(center, lo_b, hi_b)
                    };
                    let col = sample_cmap(cmap, raw_t, reverse);
                    emit_gradient_stop(out, lo_t, col);
                    emit_gradient_stop(out, hi_t, col);
                }
            } else {
                emit_norm_gradient_stops(out, cmap, reverse, inner, lo, hi);
            }
        }
        ColorNorm::SeaLevel { sea_level } if valid_span && sea_level.is_finite() => {
            const OCEAN_TOP: f64 = 127.0 / 255.0;
            const LAND_BASE: f64 = 128.0 / 255.0;
            let tc = ((sea_level - lo) / span).clamp(0.0, 1.0);
            if tc > 1e-6 && tc < 1.0 - 1e-6 {
                let half = (COLORBAR_STOPS / 2).max(2);
                for s in 0..half {
                    let frac = s as f64 / half as f64;
                    let t = frac * tc;
                    let norm_t = frac * OCEAN_TOP;
                    emit_gradient_stop(out, t, sample_cmap(cmap, norm_t, reverse));
                }
                emit_gradient_stop(out, tc, sample_cmap(cmap, OCEAN_TOP, reverse));
                emit_gradient_stop(out, tc, sample_cmap(cmap, LAND_BASE, reverse));
                for s in 1..=half {
                    let frac = s as f64 / half as f64;
                    let t = tc + frac * (1.0 - tc);
                    let norm_t = LAND_BASE + frac * (1.0 - LAND_BASE);
                    emit_gradient_stop(out, t, sample_cmap(cmap, norm_t, reverse));
                }
            } else {
                for s in 0..COLORBAR_STOPS {
                    let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                    let val = lo + t * span;
                    let norm_t = norm.normalize(val, lo, hi);
                    emit_gradient_stop(out, t, sample_cmap(cmap, norm_t, reverse));
                }
            }
        }
        ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. }
            if valid_span && vcenter.is_finite() =>
        {
            let mut ts: Vec<f64> = (0..COLORBAR_STOPS)
                .map(|s| s as f64 / (COLORBAR_STOPS - 1) as f64)
                .collect();
            let tc = ((vcenter - lo) / span).clamp(0.0, 1.0);
            if tc > 0.0 && tc < 1.0 {
                ts.push(tc);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
            for t in ts {
                let val = lo + t * span;
                let norm_t = norm.normalize(val, lo, hi);
                emit_gradient_stop(out, t, sample_cmap(cmap, norm_t, reverse));
            }
        }
        ColorNorm::Power { .. } if valid_span => {
            for s in 0..COLORBAR_STOPS {
                let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                let val = lo + t * span;
                let norm_t = norm.normalize(val, lo, hi);
                emit_gradient_stop(out, t, sample_cmap(cmap, norm_t, reverse));
            }
        }
        ColorNorm::Linear | ColorNorm::Log | ColorNorm::SymLog { .. } | ColorNorm::Segmented(_) => {
            emit_uniform_gradient_stops(out, cmap, reverse);
        }
        _ => {
            emit_uniform_gradient_stops(out, cmap, reverse);
        }
    }
}

pub fn write_colorbar_gradient_def(
    out: &mut String,
    idx: usize,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
) -> Result<(), SvgError> {
    let cmap = spec.resolve_colormap(&cb.colormap)?;
    let (x1, y1, x2, y2) = if cb.horizontal {
        ("0%", "0%", "100%", "0%")
    } else {
        ("0%", "100%", "0%", "0%")
    };
    let _ = writeln!(
        out,
        "<linearGradient id=\"cb-grad-{idx}\" x1=\"{x1}\" y1=\"{y1}\" x2=\"{x2}\" y2=\"{y2}\">"
    );

    let (lo, hi) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    emit_norm_gradient_stops(out, &cmap, cb.reverse, &cb.norm, lo, hi);

    out.push_str("</linearGradient>\n");
    Ok(())
}

/// Per-role adaptive tagging for an outer colorbar (each role is gated independently).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColorbarChrome {
    /// Outline / frame stroke (`axes.edgecolor` role).
    pub edge: bool,
    /// Major and minor tick marks (tick ink role, outward ticks only).
    pub ticks: bool,
    /// Tick labels (tick ink role).
    pub tick_labels: bool,
    /// Colorbar title (label ink role).
    pub label: bool,
}

pub fn render_colorbar(
    out: &mut String,
    idx: usize,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
    theme: &Theme,
    fig_w: f64,
    fig_h: f64,
    roles: ColorbarChrome,
) {
    use crate::util::{ChromeKind, chrome_mark, chrome_tag_since};
    if let Some(fr) = cb.frame_rect {
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" rx=\"1.5\" fill=\"{}\" fill-opacity=\"{:.2}\" stroke=\"{}\" stroke-width=\"{:.2}\"/>\n",
            fr.x,
            fr.y,
            fr.width,
            fr.height,
            theme.axes_facecolor.to_svg_rgb(),
            cb.frame_alpha,
            theme.axes_edgecolor.to_svg_rgb(),
            theme.axes_linewidth
        );
    }
    let (r, adjusted_label) = if cb.frame_rect.is_some() {
        (cb.bar_rect, cb.label.clone())
    } else {
        adjust_colorbar_rect_and_label(cb.bar_rect, cb.horizontal, cb.label.as_ref(), fig_w, fig_h)
    };
    let has_min = matches!(cb.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let has_max = matches!(cb.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let (thickness, length) = if cb.horizontal {
        (r.height, r.width)
    } else {
        (r.width, r.height)
    };
    let cap_len = if has_min || has_max {
        if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
            custom_cap.min(length * 0.35)
        } else {
            (thickness * 0.7).min(length * 0.18).max(0.0)
        }
    } else {
        0.0
    };
    let body = if cb.horizontal {
        let bx = r.x + if has_min { cap_len } else { 0.0 };
        let br = r.right() - if has_max { cap_len } else { 0.0 };
        Rect::new(bx, r.y, (br - bx).max(1.0), r.height)
    } else {
        let by = r.y + if has_max { cap_len } else { 0.0 };
        let bb = r.bottom() - if has_min { cap_len } else { 0.0 };
        Rect::new(r.x, by, r.width, (bb - by).max(1.0))
    };

    let (lo_v, hi_v) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    let resolved_cmap = spec.resolve_colormap(&cb.colormap).ok();
    let discrete_bands: Option<(Vec<f64>, Option<&ColorNorm>)> = match &cb.norm {
        ColorNorm::Discrete { boundaries, inner } => {
            clean_sorted_boundaries(boundaries).map(|clean| (clean, Some(inner.as_ref())))
        }
        ColorNorm::Boundary(boundaries) => {
            clean_sorted_boundaries(boundaries).map(|clean| (clean, None))
        }
        _ => None,
    };

    if let (Some((clean, inner_opt)), Some(cmap)) = (&discrete_bands, &resolved_cmap) {
        let _ = writeln!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"url(#cb-grad-{idx})\" stroke=\"none\"/>",
            body.x, body.y, body.width, body.height
        );
        let n_bins = clean.len() - 1;
        let lo_b = clean[0];
        let hi_b = clean[n_bins];
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
        for i in 0..n_bins {
            let lo_u = i as f64 / n_bins as f64;
            let hi_u = (i + 1) as f64 / n_bins as f64;
            let col = if let Some(inner) = inner_opt {
                let center = 0.5 * (clean[i] + clean[i + 1]);
                let raw_t = if (hi_b - lo_b).abs() < 1e-30 {
                    inner.normalize(center, lo_v, hi_v)
                } else {
                    inner.normalize(center, lo_b, hi_b)
                };
                sample_cmap(cmap, raw_t, cb.reverse)
            } else {
                cmap.sample_discrete_bin(i, n_bins, cb.reverse)
            };
            let (bx, by, bw, bh) = if cb.horizontal {
                (
                    body.x + lo_u * body.width,
                    body.y,
                    (hi_u - lo_u) * body.width,
                    body.height,
                )
            } else {
                (
                    body.x,
                    body.bottom() - hi_u * body.height,
                    body.width,
                    (hi_u - lo_u) * body.height,
                )
            };
            let _ = write!(
                out,
                "<rect x=\"{bx:.2}\" y=\"{by:.2}\" width=\"{bw:.2}\" height=\"{bh:.2}\" fill=\"{}\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", col.a);
            out.push_str(" stroke=\"none\"/>\n");
        }
        out.push_str("</g>\n");
        let om = chrome_mark(out, roles.edge);
        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 && !has_min && !has_max {
            let _ = writeln!(
                out,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\"/>",
                body.x,
                body.y,
                body.width,
                body.height,
                theme.axes_edgecolor.to_svg_rgb(),
                theme.axes_linewidth
            );
        }
        chrome_tag_since(out, om, ChromeKind::Stroke);
    } else {
        let om = chrome_mark(out, roles.edge);
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"url(#cb-grad-{idx})\"",
            body.x, body.y, body.width, body.height
        );
        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 && !has_min && !has_max {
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
        chrome_tag_since(out, om, ChromeKind::Stroke);
    }

    if (has_min || has_max)
        && let Some(cmap) = &resolved_cmap
    {
        let min_col = sample_cmap(cmap, 0.0, cb.reverse);
        let max_col = sample_cmap(cmap, 1.0, cb.reverse);
        if cb.extend_rect {
            let push_rect_cap = |out: &mut String, x: f64, y: f64, w: f64, h: f64, fill: Color| {
                let _ = write!(
                    out,
                    "<rect x=\"{x:.2}\" y=\"{y:.2}\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"{}\"",
                    fill.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", fill.a);
                out.push_str(" stroke=\"none\"/>\n");
            };
            if cb.horizontal {
                if has_min {
                    push_rect_cap(
                        out,
                        r.x,
                        body.y,
                        (body.x - r.x).max(0.0),
                        body.height,
                        min_col,
                    );
                }
                if has_max {
                    push_rect_cap(
                        out,
                        body.right(),
                        body.y,
                        (r.right() - body.right()).max(0.0),
                        body.height,
                        max_col,
                    );
                }
            } else {
                if has_min {
                    push_rect_cap(
                        out,
                        body.x,
                        body.bottom(),
                        body.width,
                        (r.bottom() - body.bottom()).max(0.0),
                        min_col,
                    );
                }
                if has_max {
                    push_rect_cap(
                        out,
                        body.x,
                        r.y,
                        body.width,
                        (body.y - r.y).max(0.0),
                        max_col,
                    );
                }
            }
            let om = chrome_mark(out, roles.edge);
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
                let _ = writeln!(
                    out,
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\"/>",
                    r.x,
                    r.y,
                    r.width,
                    r.height,
                    theme.axes_edgecolor.to_svg_rgb(),
                    theme.axes_linewidth
                );
            }
            chrome_tag_since(out, om, ChromeKind::Stroke);
        } else {
            let push_fill_cap = |out: &mut String, pts: [(f64, f64); 3], fill: Color| {
                let _ = write!(
                    out,
                    "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
                    pts[0].0,
                    pts[0].1,
                    pts[1].0,
                    pts[1].1,
                    pts[2].0,
                    pts[2].1,
                    fill.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", fill.a);
                out.push_str(" stroke=\"none\"/>\n");
            };
            if cb.horizontal {
                if has_min {
                    push_fill_cap(
                        out,
                        [
                            (r.x, body.center_y()),
                            (body.x, body.y),
                            (body.x, body.bottom()),
                        ],
                        min_col,
                    );
                }
                if has_max {
                    push_fill_cap(
                        out,
                        [
                            (r.right(), body.center_y()),
                            (body.right(), body.y),
                            (body.right(), body.bottom()),
                        ],
                        max_col,
                    );
                }
            } else {
                if has_min {
                    push_fill_cap(
                        out,
                        [
                            (body.center_x(), r.bottom()),
                            (body.x, body.bottom()),
                            (body.right(), body.bottom()),
                        ],
                        min_col,
                    );
                }
                if has_max {
                    push_fill_cap(
                        out,
                        [
                            (body.center_x(), r.y),
                            (body.x, body.y),
                            (body.right(), body.y),
                        ],
                        max_col,
                    );
                }
            }
            let om = chrome_mark(out, roles.edge);
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
                // Single seamless outer perimeter polygon (no internal seam across cap bases)
                let mut perim: Vec<(f64, f64)> = Vec::with_capacity(6);
                if cb.horizontal {
                    perim.push((body.x, body.y));
                    perim.push((body.right(), body.y));
                    if has_max {
                        perim.push((r.right(), body.center_y()));
                    }
                    perim.push((body.right(), body.bottom()));
                    perim.push((body.x, body.bottom()));
                    if has_min {
                        perim.push((r.x, body.center_y()));
                    }
                } else {
                    perim.push((body.x, body.y));
                    if has_max {
                        perim.push((body.center_x(), r.y));
                    }
                    perim.push((body.right(), body.y));
                    perim.push((body.right(), body.bottom()));
                    if has_min {
                        perim.push((body.center_x(), r.bottom()));
                    }
                    perim.push((body.x, body.bottom()));
                }
                out.push_str("<polygon points=\"");
                for (k, (px, py)) in perim.iter().enumerate() {
                    if k > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{px:.2},{py:.2}");
                }
                let _ = writeln!(
                    out,
                    "\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linejoin=\"round\"/>",
                    theme.axes_edgecolor.to_svg_rgb(),
                    theme.axes_linewidth
                );
            }
            chrome_tag_since(out, om, ChromeKind::Stroke);
        }
    }

    if cb.draw_edges
        && let Some((clean, _)) = &discrete_bands
    {
        let n_bins = clean.len() - 1;
        let edge_lw = theme.axes_linewidth.max(0.5);
        let edge_col = theme.axes_edgecolor;
        let mut draw_divider = |u: f64| {
            if cb.horizontal {
                let tx = body.x + u * body.width;
                let _ = write!(
                    out,
                    "<line x1=\"{tx:.2}\" y1=\"{:.2}\" x2=\"{tx:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
                    body.y,
                    body.bottom(),
                    edge_col.to_svg_rgb()
                );
            } else {
                let ty = body.bottom() - u * body.height;
                let _ = write!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{ty:.2}\" x2=\"{:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
                    body.x,
                    body.right(),
                    edge_col.to_svg_rgb()
                );
            }
            push_opacity_attr(out, "stroke-opacity", edge_col.a);
            out.push_str("/>\n");
        };
        for i in 1..n_bins {
            draw_divider(i as f64 / n_bins as f64);
        }
        if has_min {
            draw_divider(0.0);
        }
        if has_max {
            draw_divider(1.0);
        }
    }

    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    };
    let cb_tick_endpoints = |pos: f64, len: f64, positive_outward: bool| -> (f64, f64) {
        let sign = if positive_outward { 1.0 } else { -1.0 };
        match tick_dir {
            TickDirection::Out => (pos, pos + sign * len),
            TickDirection::In => (pos - sign * len, pos),
            TickDirection::InOut => (pos - 0.5 * sign * len, pos + 0.5 * sign * len),
        }
    };
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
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

    let mut last_horiz_right = f64::NEG_INFINITY;
    let mut last_vert_top = f64::INFINITY;
    for (u, lbl_text) in mapped_ticks {
        let tick_fs = cb
            .tick_label_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.tick_label_size);
        let (tw, th) = estimate_text_size(lbl_text, tick_fs, false);

        match tick_side {
            Side::Right => {
                let ty = body.bottom() - u * body.height;
                let tm = chrome_mark(out, roles.ticks);
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(body.right(), tick_len, true);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{x1:.2}\" y1=\"{ty:.2}\" x2=\"{x2:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                }
                chrome_tag_since(out, tm, ChromeKind::Stroke);
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    let lm = chrome_mark(out, roles.tick_labels);
                    push_text(
                        out,
                        lbl_text,
                        body.right() + outward_len + tick_pad,
                        ty,
                        tick_fs,
                        FontWeight::Normal,
                        tick_col,
                        TextAlign::Left,
                        0.0,
                    );
                    chrome_tag_since(out, lm, ChromeKind::Text);
                }
            }
            Side::Left => {
                let ty = body.bottom() - u * body.height;
                let tm = chrome_mark(out, roles.ticks);
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(body.x, tick_len, false);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{x1:.2}\" y1=\"{ty:.2}\" x2=\"{x2:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                }
                chrome_tag_since(out, tm, ChromeKind::Stroke);
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    let lm = chrome_mark(out, roles.tick_labels);
                    push_text(
                        out,
                        lbl_text,
                        body.x - outward_len - tick_pad,
                        ty,
                        tick_fs,
                        FontWeight::Normal,
                        tick_col,
                        TextAlign::Right,
                        0.0,
                    );
                    chrome_tag_since(out, lm, ChromeKind::Text);
                }
            }
            Side::Bottom => {
                let tx = body.x + u * body.width;
                let tm = chrome_mark(out, roles.ticks);
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(body.bottom(), tick_len, true);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{tx:.2}\" y1=\"{y1:.2}\" x2=\"{tx:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                }
                chrome_tag_since(out, tm, ChromeKind::Stroke);
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    let lm = chrome_mark(out, roles.tick_labels);
                    push_text(
                        out,
                        lbl_text,
                        tx,
                        body.bottom() + outward_len + tick_pad + 0.5 * th,
                        tick_fs,
                        FontWeight::Normal,
                        tick_col,
                        TextAlign::Center,
                        0.0,
                    );
                    chrome_tag_since(out, lm, ChromeKind::Text);
                }
            }
            Side::Top => {
                let tx = body.x + u * body.width;
                let tm = chrome_mark(out, roles.ticks);
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(body.y, tick_len, false);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{tx:.2}\" y1=\"{y1:.2}\" x2=\"{tx:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{tick_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                }
                chrome_tag_since(out, tm, ChromeKind::Stroke);
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    let lm = chrome_mark(out, roles.tick_labels);
                    push_text(
                        out,
                        lbl_text,
                        tx,
                        body.y - outward_len - tick_pad - 0.5 * th,
                        tick_fs,
                        FontWeight::Normal,
                        tick_col,
                        TextAlign::Center,
                        0.0,
                    );
                    chrome_tag_since(out, lm, ChromeKind::Text);
                }
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        let minor_w = theme.tick_minor_width;
        for &mv in &cb.ticks.minor {
            let Some(u) = colorbar_value_to_frac(mv, cb.vmin, cb.vmax, &cb.norm) else {
                continue;
            };
            match tick_side {
                Side::Right => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = cb_tick_endpoints(body.right(), minor_len, true);
                    let tm = chrome_mark(out, roles.ticks);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{x1:.2}\" y1=\"{ty:.2}\" x2=\"{x2:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{minor_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                    chrome_tag_since(out, tm, ChromeKind::Stroke);
                }
                Side::Left => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = cb_tick_endpoints(body.x, minor_len, false);
                    let tm = chrome_mark(out, roles.ticks);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{x1:.2}\" y1=\"{ty:.2}\" x2=\"{x2:.2}\" y2=\"{ty:.2}\" stroke=\"{}\" stroke-width=\"{minor_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                    chrome_tag_since(out, tm, ChromeKind::Stroke);
                }
                Side::Bottom => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = cb_tick_endpoints(body.bottom(), minor_len, true);
                    let tm = chrome_mark(out, roles.ticks);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{tx:.2}\" y1=\"{y1:.2}\" x2=\"{tx:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{minor_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                    chrome_tag_since(out, tm, ChromeKind::Stroke);
                }
                Side::Top => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = cb_tick_endpoints(body.y, minor_len, false);
                    let tm = chrome_mark(out, roles.ticks);
                    let _ = writeln!(
                        out,
                        "<line x1=\"{tx:.2}\" y1=\"{y1:.2}\" x2=\"{tx:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{minor_w:.2}\"/>",
                        tick_col.to_svg_rgb()
                    );
                    chrome_tag_since(out, tm, ChromeKind::Stroke);
                }
            }
        }
    }

    if let Some(label) = &adjusted_label {
        let lm = chrome_mark(out, roles.label);
        push_positioned_text(out, label);
        chrome_tag_since(out, lm, ChromeKind::Text);
    }
}

fn swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_legend_swatch(
    out: &mut String,
    sr: Rect,
    entry: &LegendEntry,
    item_edge: Option<Color>,
    item_ms: Option<f64>,
    item_hatch: Option<HatchPattern>,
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
                let msize = item_ms
                    .unwrap_or(theme.marker_size)
                    .min((sr.height * 1.15).max(3.5));
                let mfc = entry.markerfacecolor.unwrap_or(col);
                let edge_w = entry
                    .markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if item_edge.is_some() {
                        theme.patch_linewidth.max(0.5)
                    } else {
                        0.0
                    });
                push_marker(
                    out,
                    *marker,
                    sr.center_x(),
                    cy,
                    msize,
                    mfc,
                    item_edge,
                    edge_w,
                    1.0,
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = item_ms
                .unwrap_or(theme.marker_size)
                .min((sr.height * 1.1).max(3.5));
            let mfc = entry.markerfacecolor.unwrap_or(col);
            let edge_w = entry
                .markeredgewidth
                .filter(|w| w.is_finite() && *w >= 0.0)
                .unwrap_or(if item_edge.is_some() {
                    theme.patch_linewidth.max(0.5)
                } else {
                    0.0
                });
            push_marker(
                out,
                *marker,
                sr.center_x(),
                cy,
                msize,
                mfc,
                item_edge,
                edge_w,
                1.0,
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = item_edge.unwrap_or(theme.patch_edgecolor);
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
            if let Some(h) = item_hatch
                && !h.is_none()
            {
                let h_col = crate::hatch::resolve_hatch_color(col, col.a, item_edge, theme);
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
            let first_tag = swatch_kind_tag(&sub_entries[0].kind);
            let homogeneous = n > 1
                && sub_entries
                    .iter()
                    .all(|s| swatch_kind_tag(&s.kind) == first_tag);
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
                    sub.edgecolor,
                    sub.markersize.filter(|s| s.is_finite() && *s > 0.0),
                    sub.hatch,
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
pub fn render_legend(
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
    let label_adaptive = crate::util::adaptive_chrome_ctx()
        .is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));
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
        crate::util::emit_chrome(out, crate::util::ChromeKind::Frame, frame_ok, |out| {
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
        crate::util::emit_chrome(out, crate::util::ChromeKind::Text, title_text_ok, |out| {
            push_positioned_text(out, title);
        });
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let item_edge = item.edgecolor.or(item.entry.edgecolor);
        let item_ms = item
            .markersize
            .or(item.entry.markersize)
            .filter(|s| s.is_finite() && *s > 0.0);
        let item_hatch = item.hatch.or(item.entry.hatch);

        render_legend_swatch(
            out,
            sr,
            &item.entry,
            item_edge,
            item_ms,
            item_hatch,
            theme,
            hatches,
        );

        let text_color = legend.item_text_color(item, theme);
        let item_text_ok = text_ok
            && item.text_color.is_none()
            && item.entry.text_color.is_none()
            && legend.label_color.is_none();
        crate::util::emit_chrome(out, crate::util::ChromeKind::Text, item_text_ok, |out| {
            if crate::util::svg_has_rich_mathtext(&item.entry.label) {
                let font_stack = theme.font_family_stack();
                crate::util::push_rich_mathtext_svg(
                    out,
                    &item.entry.label,
                    item.label_x,
                    item.label_y,
                    legend.fontsize,
                    FontWeight::Normal,
                    text_color,
                    TextAlign::Left,
                    0.0,
                    None,
                    None,
                    font_stack.as_ref(),
                );
            } else if crate::util::svg_text_needs_chunk_isolation(&item.entry.label) {
                let font_stack = theme.font_family_stack();
                crate::util::push_chunk_isolated_text_with_pivot_styled(
                    out,
                    &item.entry.label,
                    item.label_x,
                    item.label_y,
                    item.label_x,
                    item.label_y,
                    legend.fontsize,
                    FontWeight::Normal,
                    false,
                    text_color,
                    TextAlign::Left,
                    0.0,
                    None,
                    None,
                    font_stack.as_ref(),
                );
            } else {
                let baseline_y = crate::util::svg_baseline_y(item.label_y, legend.fontsize);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorbar_value_to_frac_matches_gradient_for_all_norms() {
        // Linear
        assert!(
            (colorbar_value_to_frac(5.0, 0.0, 10.0, &ColorNorm::Linear).unwrap() - 0.5).abs()
                < 1e-12
        );

        // Log
        assert!(
            (colorbar_value_to_frac(10.0, 1.0, 100.0, &ColorNorm::Log).unwrap() - 0.5).abs()
                < 1e-12
        );

        // SymLog
        let symlog = ColorNorm::SymLog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        assert!((colorbar_value_to_frac(0.0, -100.0, 100.0, &symlog).unwrap() - 0.5).abs() < 1e-12);
        assert!(
            (colorbar_value_to_frac(10.0, -100.0, 100.0, &symlog).unwrap()
                - symlog.normalize(10.0, -100.0, 100.0))
            .abs()
                < 1e-12
        );

        // Segmented
        let seg = ColorNorm::Segmented(vec![0.0, 10.0, 100.0]);
        assert!((colorbar_value_to_frac(10.0, 0.0, 100.0, &seg).unwrap() - 0.5).abs() < 1e-12);

        // Boundary & Discrete (valid boundaries)
        let bnd = ColorNorm::Boundary(vec![0.0, 5.0, 10.0, 20.0]);
        assert!(
            (colorbar_value_to_frac(5.0, 0.0, 20.0, &bnd).unwrap() - (1.0 / 3.0)).abs() < 1e-12
        );

        // Discrete with degenerate boundaries delegates to inner norm (both ticks & gradient)
        let deg_log = ColorNorm::Discrete {
            boundaries: vec![],
            inner: Box::new(ColorNorm::Log),
        };
        assert!((colorbar_value_to_frac(10.0, 1.0, 100.0, &deg_log).unwrap() - 0.5).abs() < 1e-12);

        let deg_twoslope = ColorNorm::Discrete {
            boundaries: vec![],
            inner: Box::new(ColorNorm::TwoSlope { vcenter: 0.0 }),
        };
        let cmap = Colormap::by_name("BuRd").unwrap();
        let mut grad_out = String::new();
        emit_norm_gradient_stops(&mut grad_out, &cmap, false, &deg_twoslope, -2.0, 10.0);
        assert!(grad_out.contains("offset=\"16.67%\""));
        assert!(
            (colorbar_value_to_frac(0.0, -2.0, 10.0, &deg_twoslope).unwrap() - (1.0 / 6.0)).abs()
                < 1e-12
        );

        // Power / TwoSlope / Diverging keep ticks synced with warped gradient stops
        let pow = ColorNorm::Power { gamma: 2.0 };
        assert!((colorbar_value_to_frac(5.0, 0.0, 10.0, &pow).unwrap() - 0.5).abs() < 1e-12);

        let div = ColorNorm::Diverging {
            vcenter: 0.0,
            fair: true,
        };
        assert!((colorbar_value_to_frac(-2.0, -2.0, 10.0, &div).unwrap() - 0.0).abs() < 1e-12);
        assert!(
            (colorbar_value_to_frac(0.0, -2.0, 10.0, &div).unwrap() - (1.0 / 6.0)).abs() < 1e-12
        );
    }
}
