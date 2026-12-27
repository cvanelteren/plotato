//! Direct CPU rasterization of colorbars and legends (matching `plotato-export-svg`).

use plotato_core::{ColorNorm, ColorbarExtend, FigureSpec, LegendEntry, LegendSwatchKind, Side};
use plotato_layout::{ColorbarLayout, LegendLayout, PositionedText, Rect};
use plotato_style::{
    Color, Colormap, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, TickDirection,
    estimate_text_size,
};
use resvg::tiny_skia::{
    BlendMode, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Paint, PathBuilder,
    Pixmap, Point, Rect as SkiaRect, SpreadMode, Stroke, Transform,
};

use crate::WgpuError;
use crate::text::TextLabel;

use super::COLORBAR_STOPS;
use super::axes::tick_endpoints;
use super::hatch::{fill_rect_with_hatch, resolve_hatch_color};
use super::primitives::{
    build_rounded_rect_path, draw_marker_px, fill_and_stroke_rect_px, make_stroke,
    push_positioned_label, solid_paint, stroke_segment, to_skia_color,
};

// ---------------------------------------------------------------------------
// Colorbar & Legend rendering (matching plotato-export-svg/src/guides.rs)
// ---------------------------------------------------------------------------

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

fn build_colorbar_stops(
    cmap: &Colormap,
    reverse: bool,
    norm: &ColorNorm,
    lo: f64,
    hi: f64,
) -> Vec<GradientStop> {
    let span = hi - lo;
    let valid_span = lo.is_finite() && hi.is_finite() && span.abs() >= 1e-30;
    let mut stops = Vec::with_capacity(COLORBAR_STOPS + 2);
    let push_stop = |stops: &mut Vec<GradientStop>, t: f64, col: Color| {
        stops.push(GradientStop::new(
            t.clamp(0.0, 1.0) as f32,
            to_skia_color(col, 1.0),
        ));
    };

    match norm {
        ColorNorm::SeaLevel { sea_level } if valid_span && sea_level.is_finite() => {
            const OCEAN_TOP: f64 = 127.0 / 255.0;
            const LAND_BASE: f64 = 128.0 / 255.0;
            let tc = ((sea_level - lo) / span).clamp(0.0, 1.0);
            if tc > 1e-6 && tc < 1.0 - 1e-6 {
                let half = (COLORBAR_STOPS / 2).max(2);
                for s in 0..half {
                    let frac = s as f64 / half as f64;
                    push_stop(
                        &mut stops,
                        frac * tc,
                        sample_cmap(cmap, frac * OCEAN_TOP, reverse),
                    );
                }
                push_stop(&mut stops, tc, sample_cmap(cmap, OCEAN_TOP, reverse));
                push_stop(&mut stops, tc, sample_cmap(cmap, LAND_BASE, reverse));
                for s in 1..=half {
                    let frac = s as f64 / half as f64;
                    push_stop(
                        &mut stops,
                        tc + frac * (1.0 - tc),
                        sample_cmap(cmap, LAND_BASE + frac * (1.0 - LAND_BASE), reverse),
                    );
                }
            } else {
                for s in 0..COLORBAR_STOPS {
                    let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                    let val = lo + t * span;
                    let norm_t = norm.normalize(val, lo, hi);
                    push_stop(&mut stops, t, sample_cmap(cmap, norm_t, reverse));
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
                push_stop(&mut stops, t, sample_cmap(cmap, norm_t, reverse));
            }
        }
        ColorNorm::Power { .. } if valid_span => {
            for s in 0..COLORBAR_STOPS {
                let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                let val = lo + t * span;
                let norm_t = norm.normalize(val, lo, hi);
                push_stop(&mut stops, t, sample_cmap(cmap, norm_t, reverse));
            }
        }
        _ => {
            for s in 0..COLORBAR_STOPS {
                let t = s as f64 / (COLORBAR_STOPS - 1) as f64;
                push_stop(&mut stops, t, sample_cmap(cmap, t, reverse));
            }
        }
    }
    stops
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_colorbar_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
    theme: &Theme,
    fig_w: f64,
    fig_h: f64,
    sx: f64,
    sy: f64,
    scale: f32,
) -> Result<(), WgpuError> {
    let cmap = spec
        .resolve_colormap(&cb.colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;

    if let Some(fr) = cb.frame_rect
        && let Some(path) = build_rounded_rect_path(
            (fr.x * sx) as f32,
            (fr.y * sy) as f32,
            (fr.width * sx) as f32,
            (fr.height * sy) as f32,
            1.5 * scale,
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
                width: (theme.axes_linewidth as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);
        }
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
    let discrete_bands: Option<(Vec<f64>, Option<&ColorNorm>)> = match &cb.norm {
        ColorNorm::Discrete { boundaries, inner } => {
            clean_sorted_boundaries(boundaries).map(|clean| (clean, Some(inner.as_ref())))
        }
        ColorNorm::Boundary(boundaries) => {
            clean_sorted_boundaries(boundaries).map(|clean| (clean, None))
        }
        _ => None,
    };

    let bx_px = (body.x * sx) as f32;
    let by_px = (body.y * sy) as f32;
    let bw_px = (body.width * sx) as f32;
    let bh_px = (body.height * sy) as f32;

    if let Some((clean, inner_opt)) = &discrete_bands {
        let n_bins = clean.len() - 1;
        let lo_b = clean[0];
        let hi_b = clean[n_bins];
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
                sample_cmap(&cmap, raw_t, cb.reverse)
            } else {
                cmap.sample_discrete_bin(i, n_bins, cb.reverse)
            };
            let (rx, ry, rw, rh) = if cb.horizontal {
                (
                    ((body.x + lo_u * body.width) * sx) as f32,
                    by_px,
                    (((hi_u - lo_u) * body.width) * sx) as f32,
                    bh_px,
                )
            } else {
                (
                    bx_px,
                    ((body.bottom() - hi_u * body.height) * sy) as f32,
                    bw_px,
                    (((hi_u - lo_u) * body.height) * sy) as f32,
                )
            };
            fill_and_stroke_rect_px(
                pixmap, rx, ry, rw, rh, col, col.a, None, 0.0, 1.0, false, None,
            );
        }
    } else if let Some(rect) = SkiaRect::from_xywh(bx_px, by_px, bw_px, bh_px) {
        let stops = build_colorbar_stops(&cmap, cb.reverse, &cb.norm, lo_v, hi_v);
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
                width: (theme.axes_linewidth as f32) * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    } else if has_min || has_max {
        let min_col = sample_cmap(&cmap, 0.0, cb.reverse);
        let max_col = sample_cmap(&cmap, 1.0, cb.reverse);
        if cb.extend_rect {
            if cb.horizontal {
                if has_min {
                    fill_and_stroke_rect_px(
                        pixmap,
                        (r.x * sx) as f32,
                        by_px,
                        ((body.x - r.x).max(0.0) * sx) as f32,
                        bh_px,
                        min_col,
                        min_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
                if has_max {
                    fill_and_stroke_rect_px(
                        pixmap,
                        (body.right() * sx) as f32,
                        by_px,
                        ((r.right() - body.right()).max(0.0) * sx) as f32,
                        bh_px,
                        max_col,
                        max_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
            } else {
                if has_min {
                    fill_and_stroke_rect_px(
                        pixmap,
                        bx_px,
                        (body.bottom() * sy) as f32,
                        bw_px,
                        ((r.bottom() - body.bottom()).max(0.0) * sy) as f32,
                        min_col,
                        min_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
                if has_max {
                    fill_and_stroke_rect_px(
                        pixmap,
                        bx_px,
                        (r.y * sy) as f32,
                        bw_px,
                        ((body.y - r.y).max(0.0) * sy) as f32,
                        max_col,
                        max_col.a,
                        None,
                        0.0,
                        1.0,
                        false,
                        None,
                    );
                }
            }
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
                if let Some(rect) = SkiaRect::from_xywh(
                    (r.x * sx) as f32,
                    (r.y * sy) as f32,
                    (r.width * sx) as f32,
                    (r.height * sy) as f32,
                ) {
                    let path = PathBuilder::from_rect(rect);
                    let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                    let stroke = Stroke {
                        width: (theme.axes_linewidth as f32) * scale,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        } else {
            let fill_tri = |pixmap: &mut Pixmap, pts: [(f64, f64); 3], fill: Color| {
                let mut pb = PathBuilder::new();
                pb.move_to((pts[0].0 * sx) as f32, (pts[0].1 * sy) as f32);
                pb.line_to((pts[1].0 * sx) as f32, (pts[1].1 * sy) as f32);
                pb.line_to((pts[2].0 * sx) as f32, (pts[2].1 * sy) as f32);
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
            if cb.horizontal {
                if has_min {
                    fill_tri(
                        pixmap,
                        [
                            (r.x, body.center_y()),
                            (body.x, body.y),
                            (body.x, body.bottom()),
                        ],
                        min_col,
                    );
                }
                if has_max {
                    fill_tri(
                        pixmap,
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
                    fill_tri(
                        pixmap,
                        [
                            (body.center_x(), r.bottom()),
                            (body.x, body.bottom()),
                            (body.right(), body.bottom()),
                        ],
                        min_col,
                    );
                }
                if has_max {
                    fill_tri(
                        pixmap,
                        [
                            (body.center_x(), r.y),
                            (body.x, body.y),
                            (body.right(), body.y),
                        ],
                        max_col,
                    );
                }
            }
            if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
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
                let mut pb = PathBuilder::new();
                for (k, &(px, py)) in perim.iter().enumerate() {
                    if k == 0 {
                        pb.move_to((px * sx) as f32, (py * sy) as f32);
                    } else {
                        pb.line_to((px * sx) as f32, (py * sy) as f32);
                    }
                }
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                    let stroke = Stroke {
                        width: (theme.axes_linewidth as f32) * scale,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        }
    }

    if cb.draw_edges
        && let Some((clean, _)) = &discrete_bands
    {
        let n_bins = clean.len() - 1;
        let edge_stroke = Stroke {
            width: (theme.axes_linewidth.max(0.5) as f32) * scale,
            ..Stroke::default()
        };
        let mut draw_divider = |u: f64| {
            if cb.horizontal {
                let tx = ((body.x + u * body.width) * sx) as f32;
                stroke_segment(
                    pixmap,
                    tx,
                    by_px,
                    tx,
                    by_px + bh_px,
                    theme.axes_edgecolor,
                    1.0,
                    &edge_stroke,
                    None,
                );
            } else {
                let ty = ((body.bottom() - u * body.height) * sy) as f32;
                stroke_segment(
                    pixmap,
                    bx_px,
                    ty,
                    bx_px + bw_px,
                    ty,
                    theme.axes_edgecolor,
                    1.0,
                    &edge_stroke,
                    None,
                );
            }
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

    // Colorbar ticks & tick labels
    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    };
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };
    let tick_stroke = Stroke {
        width: (tick_w as f32) * scale,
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
    let mut last_horiz_right = f64::NEG_INFINITY;
    let mut last_vert_top = f64::INFINITY;
    for (u, lbl_text) in mapped_ticks {
        let (tw, th) = estimate_text_size(lbl_text, tick_fs, false);
        match tick_side {
            Side::Right => {
                let ty = body.bottom() - u * body.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(body.right(), tick_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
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
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: body.right() + outward_len + tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Left => {
                let ty = body.bottom() - u * body.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(body.x, tick_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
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
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: body.x - outward_len - tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Bottom => {
                let tx = body.x + u * body.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(body.bottom(), tick_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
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
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: body.bottom() + outward_len + tick_pad + 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Top => {
                let tx = body.x + u * body.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(body.y, tick_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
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
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: body.y - outward_len - tick_pad - 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: tick_col,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        let minor_stroke = Stroke {
            width: (theme.tick_minor_width as f32) * scale,
            ..Stroke::default()
        };
        for &mv in &cb.ticks.minor {
            let Some(u) = colorbar_value_to_frac(mv, cb.vmin, cb.vmax, &cb.norm) else {
                continue;
            };
            match tick_side {
                Side::Right => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = tick_endpoints(body.right(), minor_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
                Side::Left => {
                    let ty = body.bottom() - u * body.height;
                    let (x1, x2) = tick_endpoints(body.x, minor_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (x1 * sx) as f32,
                        (ty * sy) as f32,
                        (x2 * sx) as f32,
                        (ty * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
                Side::Bottom => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = tick_endpoints(body.bottom(), minor_len, tick_dir, true);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
                Side::Top => {
                    let tx = body.x + u * body.width;
                    let (y1, y2) = tick_endpoints(body.y, minor_len, tick_dir, false);
                    stroke_segment(
                        pixmap,
                        (tx * sx) as f32,
                        (y1 * sy) as f32,
                        (tx * sx) as f32,
                        (y2 * sy) as f32,
                        tick_col,
                        1.0,
                        &minor_stroke,
                        None,
                    );
                }
            }
        }
    }

    if let Some(lbl) = &adjusted_label {
        push_positioned_label(labels, lbl);
    }
    Ok(())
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
fn render_legend_swatch_direct(
    pixmap: &mut Pixmap,
    sr: Rect,
    entry: &LegendEntry,
    item_edge: Option<Color>,
    item_ms: Option<f64>,
    item_hatch: plotato_style::HatchPattern,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
) {
    let cy_px = (sr.center_y() * sy) as f32;
    let col = entry.color;
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 && col.a > 0.0 {
                let stroke = make_stroke(
                    (*linewidth as f32) * scale,
                    LineCap::Round,
                    LineJoin::Round,
                    *linestyle,
                    *linewidth,
                    scale,
                );
                stroke_segment(
                    pixmap,
                    (sr.x * sx) as f32,
                    cy_px,
                    (sr.right() * sx) as f32,
                    cy_px,
                    col,
                    1.0,
                    &stroke,
                    None,
                );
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
                draw_marker_px(
                    pixmap,
                    *marker,
                    (sr.center_x() * sx) as f32,
                    cy_px,
                    (msize as f32) * scale,
                    mfc,
                    item_edge,
                    (edge_w as f32) * scale,
                    1.0,
                    None,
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
            draw_marker_px(
                pixmap,
                *marker,
                (sr.center_x() * sx) as f32,
                cy_px,
                (msize as f32) * scale,
                mfc,
                item_edge,
                (edge_w as f32) * scale,
                1.0,
                None,
            );
        }
        LegendSwatchKind::Patch => {
            let edge_col = item_edge.unwrap_or(theme.patch_edgecolor);
            let ec_opt = if edge_col.a > 0.0 && theme.patch_linewidth > 0.0 {
                Some(edge_col)
            } else {
                None
            };
            let rx = (sr.x * sx) as f32;
            let ry = (sr.y * sy) as f32;
            let rw = (sr.width * sx) as f32;
            let rh = (sr.height * sy) as f32;
            fill_and_stroke_rect_px(
                pixmap,
                rx,
                ry,
                rw,
                rh,
                col,
                col.a,
                if item_hatch.is_none() { ec_opt } else { None },
                (theme.patch_linewidth as f32) * scale,
                1.0,
                true,
                None,
            );
            if !item_hatch.is_none() {
                let hc = resolve_hatch_color(col, col.a, ec_opt, theme);
                fill_rect_with_hatch(pixmap, rx, ry, rw, rh, item_hatch, hc, 1.0, scale, None);
                fill_and_stroke_rect_px(
                    pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    Color::TRANSPARENT,
                    0.0,
                    ec_opt,
                    (theme.patch_linewidth as f32) * scale,
                    1.0,
                    true,
                    None,
                );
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
                render_legend_swatch_direct(
                    pixmap,
                    sub_rect,
                    sub,
                    sub.edgecolor,
                    sub.markersize.filter(|s| s.is_finite() && *s > 0.0),
                    sub.hatch.unwrap_or(plotato_style::HatchPattern::None),
                    theme,
                    sx,
                    sy,
                    scale,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_legend_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    legend: &LegendLayout,
    theme: &Theme,
    sx: f64,
    sy: f64,
    scale: f32,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }

    if legend.frameon {
        let r = legend.box_rect;
        let rx_pt = if legend.fancybox {
            3.5_f64.min(0.5 * r.width.min(r.height))
        } else {
            0.0
        };
        let rx_px = (rx_pt as f32) * scale;
        if legend.shadow
            && let Some(shadow_path) = build_rounded_rect_path(
                ((r.x + 2.0) * sx) as f32,
                ((r.y + 2.0) * sy) as f32,
                (r.width * sx) as f32,
                (r.height * sy) as f32,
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
            (r.x * sx) as f32,
            (r.y * sy) as f32,
            (r.width * sx) as f32,
            (r.height * sy) as f32,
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
                    width: (theme.axes_linewidth as f32) * scale,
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
        let sr = item.swatch_rect;
        let item_edge = item.edgecolor.or(item.entry.edgecolor);
        let item_ms = item
            .markersize
            .or(item.entry.markersize)
            .filter(|s| s.is_finite() && *s > 0.0);
        let item_hatch = item
            .hatch
            .or(item.entry.hatch)
            .unwrap_or(plotato_style::HatchPattern::None);
        render_legend_swatch_direct(
            pixmap,
            sr,
            &item.entry,
            item_edge,
            item_ms,
            item_hatch,
            theme,
            sx,
            sy,
            scale,
        );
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
            });
        }
    }
}
