//! Colorbar and legend tessellation for `wgpu` scenes.

use plotato_core::{ColorNorm, ColorbarExtend, FigureSpec, LegendSwatchKind, Side};
use plotato_layout::{ColorbarLayout, LegendLayout, PositionedText, Rect};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, TickDirection,
    estimate_text_size,
};

use crate::WgpuError;
use crate::tessellate_v3;
use crate::text::TextLabel;

use super::{MeshBuilder2D, color_to_arr, push_positioned_label, resolve_cmap, tick_endpoints};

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
        ColorNorm::Boundary(edges)
        | ColorNorm::Discrete {
            boundaries: edges, ..
        }
        | ColorNorm::Segmented(edges) => {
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
        ColorNorm::Log | ColorNorm::SymLog { .. } => norm.normalize(v, lo, hi),
        _ => raw_u,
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

#[allow(clippy::too_many_arguments)]
pub(super) fn tessellate_colorbar(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
    theme: &Theme,
    fig_w: f64,
    fig_h: f64,
) -> Result<(), WgpuError> {
    if let Some(fr) = cb.frame_rect {
        let bg = color_to_arr(theme.axes_facecolor, cb.frame_alpha);
        let edge = color_to_arr(theme.axes_edgecolor, 1.0);
        b2.push_rect(fr.x, fr.y, fr.width, fr.height, bg);
        b2.push_rect_outline(fr.x, fr.y, fr.width, fr.height, theme.axes_linewidth, edge);
    }
    let (full, adjusted_label) = if cb.frame_rect.is_some() {
        (cb.bar_rect, cb.label.clone())
    } else {
        adjust_colorbar_rect_and_label(cb.bar_rect, cb.horizontal, cb.label.as_ref(), fig_w, fig_h)
    };
    if !full.x.is_finite()
        || !full.y.is_finite()
        || !full.width.is_finite()
        || !full.height.is_finite()
        || full.width <= 0.0
        || full.height <= 0.0
    {
        return Ok(());
    }
    let has_min = matches!(cb.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let has_max = matches!(cb.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let thickness = if cb.horizontal {
        full.height
    } else {
        full.width
    };
    let full_len = if cb.horizontal {
        full.width
    } else {
        full.height
    };
    let cap_len = if has_min || has_max {
        if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
            custom_cap.min(0.35 * full_len)
        } else {
            (0.7 * thickness).min(0.18 * full_len).max(0.0)
        }
    } else {
        0.0
    };
    let min_in = if has_min { cap_len } else { 0.0 };
    let max_in = if has_max { cap_len } else { 0.0 };
    let r = if cb.horizontal {
        Rect::new(
            full.x + min_in,
            full.y,
            (full.width - min_in - max_in).max(1.0),
            full.height,
        )
    } else {
        Rect::new(
            full.x,
            full.y + max_in,
            full.width,
            (full.height - min_in - max_in).max(1.0),
        )
    };
    let cmap = resolve_cmap(spec, &cb.colormap);
    let sample_col = |t: f64| -> [f32; 4] {
        let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        let u = if cb.reverse { 1.0 - clamped } else { clamped };
        color_to_arr(cmap.sample(u), 1.0)
    };
    let stops = 64usize;

    let (lo_v, hi_v) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    let span = hi_v - lo_v;
    let valid_span = lo_v.is_finite() && hi_v.is_finite() && span.abs() >= 1e-30;

    let discrete_edges: Option<(Vec<f64>, Option<&ColorNorm>)> = match &cb.norm {
        ColorNorm::Boundary(edges) => clean_sorted_boundaries(edges).map(|c| (c, None)),
        ColorNorm::Discrete { boundaries, inner } => {
            clean_sorted_boundaries(boundaries).map(|c| (c, Some(inner.as_ref())))
        }
        _ => None,
    };

    if let Some((clean, inner_norm)) = &discrete_edges {
        let n_bins = clean.len() - 1;
        let lo_b = clean[0];
        let hi_b = clean[n_bins];

        for b in 0..n_bins {
            let col = if let Some(inner) = inner_norm {
                let center = 0.5 * (clean[b] + clean[b + 1]);
                let t = if (hi_b - lo_b).abs() < 1e-30 {
                    inner.normalize(center, lo_v, hi_v)
                } else {
                    inner.normalize(center, lo_b, hi_b)
                };
                sample_col(t)
            } else {
                color_to_arr(cmap.sample_discrete_bin(b, n_bins, cb.reverse), 1.0)
            };
            let f0 = b as f64 / n_bins as f64;
            let f1 = (b + 1) as f64 / n_bins as f64;
            if cb.horizontal {
                let x0 = r.x + f0 * r.width;
                let x1 = r.x + f1 * r.width;
                b2.push_rect(x0, r.y, (x1 - x0).max(0.0), r.height, col);
            } else {
                let y1 = r.bottom() - f0 * r.height;
                let y0 = r.bottom() - f1 * r.height;
                b2.push_rect(r.x, y0, r.width, (y1 - y0).abs(), col);
            }
        }
    } else {
        let mut sample_pairs: Vec<(f64, f64)> = Vec::new();
        if let ColorNorm::SeaLevel { sea_level } = cb.norm
            && valid_span
            && sea_level.is_finite()
        {
            const OCEAN_TOP: f64 = 127.0 / 255.0;
            const LAND_BASE: f64 = 128.0 / 255.0;
            let tc = ((sea_level - lo_v) / span).clamp(0.0, 1.0);
            if tc > 1e-6 && tc < 1.0 - 1e-6 {
                let half = (stops / 2).max(2);
                for s in 0..half {
                    let frac = s as f64 / half as f64;
                    sample_pairs.push((frac * tc, frac * OCEAN_TOP));
                }
                sample_pairs.push((tc, OCEAN_TOP));
                sample_pairs.push((tc, LAND_BASE));
                for s in 1..=half {
                    let frac = s as f64 / half as f64;
                    sample_pairs
                        .push((tc + frac * (1.0 - tc), LAND_BASE + frac * (1.0 - LAND_BASE)));
                }
            }
        }
        if sample_pairs.is_empty() {
            let mut ts: Vec<f64> = (0..stops).map(|s| s as f64 / (stops - 1) as f64).collect();
            if let ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. } = cb.norm
                && valid_span
                && vcenter.is_finite()
            {
                let tc = ((vcenter - lo_v) / span).clamp(0.0, 1.0);
                if tc > 0.0 && tc < 1.0 {
                    ts.push(tc);
                    ts.sort_by(f64::total_cmp);
                    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
                }
            }
            for t in ts {
                let sample_t = match &cb.norm {
                    ColorNorm::TwoSlope { .. }
                    | ColorNorm::SeaLevel { .. }
                    | ColorNorm::Diverging { .. }
                    | ColorNorm::Power { .. }
                        if valid_span =>
                    {
                        cb.norm.normalize(lo_v + t * span, lo_v, hi_v)
                    }
                    _ => t,
                };
                sample_pairs.push((t, sample_t));
            }
        }
        let n_ts = sample_pairs.len();
        let base = b2.verts.len() as u32;
        for &(t, sample_t) in &sample_pairs {
            let col = sample_col(sample_t);
            if cb.horizontal {
                let x = r.x + t * r.width;
                b2.push_vert(x, r.y, col);
                b2.push_vert(x, r.bottom(), col);
            } else {
                let y = r.bottom() - t * r.height;
                b2.push_vert(r.x, y, col);
                b2.push_vert(r.right(), y, col);
            }
        }
        for s in 0..(n_ts - 1) as u32 {
            let i0 = base + s * 2;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            b2.push_tri(i0, i2, i3);
            b2.push_tri(i0, i3, i1);
        }
    }

    if cb.extend_rect {
        if has_min {
            let col = sample_col(0.0);
            if cb.horizontal {
                b2.push_rect(full.x, r.y, (r.x - full.x).max(0.0), r.height, col);
            } else {
                b2.push_rect(
                    r.x,
                    r.bottom(),
                    r.width,
                    (full.bottom() - r.bottom()).max(0.0),
                    col,
                );
            }
        }
        if has_max {
            let col = sample_col(1.0);
            if cb.horizontal {
                b2.push_rect(
                    r.right(),
                    r.y,
                    (full.right() - r.right()).max(0.0),
                    r.height,
                    col,
                );
            } else {
                b2.push_rect(r.x, full.y, r.width, (r.y - full.y).max(0.0), col);
            }
        }
        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
            let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
            b2.push_rect_outline(
                full.x,
                full.y,
                full.width,
                full.height,
                theme.axes_linewidth,
                edge_col,
            );
        }
    } else {
        if has_min {
            let col = sample_col(0.0);
            let pts = if cb.horizontal {
                [(r.x, r.y), (full.x, r.center_y()), (r.x, r.bottom())]
            } else {
                [
                    (r.x, r.bottom()),
                    (r.center_x(), full.bottom()),
                    (r.right(), r.bottom()),
                ]
            };
            b2.push_convex_poly(&pts, col);
        }

        if has_max {
            let col = sample_col(1.0);
            let pts = if cb.horizontal {
                [
                    (r.right(), r.y),
                    (full.right(), r.center_y()),
                    (r.right(), r.bottom()),
                ]
            } else {
                [(r.x, r.y), (r.center_x(), full.y), (r.right(), r.y)]
            };
            b2.push_convex_poly(&pts, col);
        }

        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
            let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
            let lw = theme.axes_linewidth;
            if !has_min && !has_max {
                b2.push_rect_outline(r.x, r.y, r.width, r.height, lw, edge_col);
            } else {
                // Trace one seamless outer perimeter polygon (no internal seam line across cap bases)
                let mut perim: Vec<(f64, f64)> = Vec::with_capacity(7);
                if cb.horizontal {
                    perim.push((r.x, r.y));
                    perim.push((r.right(), r.y));
                    if has_max {
                        perim.push((full.right(), r.center_y()));
                    }
                    perim.push((r.right(), r.bottom()));
                    perim.push((r.x, r.bottom()));
                    if has_min {
                        perim.push((full.x, r.center_y()));
                    }
                } else {
                    perim.push((r.x, r.y));
                    if has_max {
                        perim.push((r.center_x(), full.y));
                    }
                    perim.push((r.right(), r.y));
                    perim.push((r.right(), r.bottom()));
                    if has_min {
                        perim.push((r.center_x(), full.bottom()));
                    }
                    perim.push((r.x, r.bottom()));
                }
                if let Some(&first) = perim.first() {
                    perim.push(first);
                }
                b2.push_solid_polyline(&perim, lw, edge_col);
            }
        }
    }

    if cb.draw_edges
        && let Some((clean, _)) = &discrete_edges
    {
        let n_bins = clean.len() - 1;
        let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
        let edge_lw = theme.axes_linewidth.max(0.5);
        let mut draw_divider = |f: f64| {
            if cb.horizontal {
                let ex = r.x + f * r.width;
                b2.push_line_segment(ex, r.y, ex, r.bottom(), edge_lw, edge_col);
            } else {
                let ey = r.bottom() - f * r.height;
                b2.push_line_segment(r.x, ey, r.right(), ey, edge_lw, edge_col);
            }
        };
        for b in 1..n_bins {
            draw_divider(b as f64 / n_bins as f64);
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
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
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
                let ty = r.bottom() - u * r.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(r.right(), tick_len, tick_dir, true);
                    b2.push_line_segment(x1, ty, x2, ty, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: r.right() + outward_len + tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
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
                let ty = r.bottom() - u * r.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(r.x, tick_len, tick_dir, false);
                    b2.push_line_segment(x1, ty, x2, ty, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: r.x - outward_len - tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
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
                let tx = r.x + u * r.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(r.bottom(), tick_len, tick_dir, true);
                    b2.push_line_segment(tx, y1, tx, y2, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: r.bottom() + outward_len + tick_pad + 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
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
                let tx = r.x + u * r.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(r.y, tick_len, tick_dir, false);
                    b2.push_line_segment(tx, y1, tx, y2, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: r.y - outward_len - tick_pad - 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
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
        let minor_w = theme.tick_minor_width;
        for &mv in &cb.ticks.minor {
            let Some(u) = colorbar_value_to_frac(mv, cb.vmin, cb.vmax, &cb.norm) else {
                continue;
            };
            match tick_side {
                Side::Right => {
                    let ty = r.bottom() - u * r.height;
                    let (x1, x2) = tick_endpoints(r.right(), minor_len, tick_dir, true);
                    b2.push_line_segment(x1, ty, x2, ty, minor_w, tick_col);
                }
                Side::Left => {
                    let ty = r.bottom() - u * r.height;
                    let (x1, x2) = tick_endpoints(r.x, minor_len, tick_dir, false);
                    b2.push_line_segment(x1, ty, x2, ty, minor_w, tick_col);
                }
                Side::Bottom => {
                    let tx = r.x + u * r.width;
                    let (y1, y2) = tick_endpoints(r.bottom(), minor_len, tick_dir, true);
                    b2.push_line_segment(tx, y1, tx, y2, minor_w, tick_col);
                }
                Side::Top => {
                    let tx = r.x + u * r.width;
                    let (y1, y2) = tick_endpoints(r.y, minor_len, tick_dir, false);
                    b2.push_line_segment(tx, y1, tx, y2, minor_w, tick_col);
                }
            }
        }
    }

    if let Some(lbl) = &adjusted_label {
        push_positioned_label(labels, lbl);
    }

    Ok(())
}

pub(super) fn rounded_rect_pts_2d(r: Rect, radius: f64) -> Vec<(f64, f64)> {
    let rx = radius.clamp(0.0, 0.5 * r.width.min(r.height));
    if rx <= 1e-4 {
        return vec![
            (r.x, r.y),
            (r.right(), r.y),
            (r.right(), r.bottom()),
            (r.x, r.bottom()),
        ];
    }
    let segs = 6usize;
    let mut pts = Vec::with_capacity(4 * (segs + 1));
    let corners = [
        (r.right() - rx, r.y + rx, -std::f64::consts::FRAC_PI_2, 0.0),
        (
            r.right() - rx,
            r.bottom() - rx,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ),
        (
            r.x + rx,
            r.bottom() - rx,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ),
        (
            r.x + rx,
            r.y + rx,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
    ];
    for (cx, cy, a0, a1) in corners {
        for k in 0..=segs {
            let a = a0 + (a1 - a0) * (k as f64) / (segs as f64);
            pts.push((cx + rx * a.cos(), cy + rx * a.sin()));
        }
    }
    pts
}

fn wgpu_swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

fn tessellate_legend_swatch(
    b2: &mut MeshBuilder2D,
    sr: Rect,
    entry: &plotato_core::LegendEntry,
    item_msize: Option<f64>,
    item_ec: Option<Color>,
    item_hatch: Option<HatchPattern>,
    theme: &Theme,
) {
    let cy = sr.center_y();
    let col = entry.color;
    let m_fill = entry.markerfacecolor.unwrap_or(col);
    let m_edge = item_ec.filter(|ec| ec.a > 0.0);
    let ew = match (m_edge, entry.markeredgewidth) {
        (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
        (Some(_), _) => 0.7,
        (None, _) => 0.0,
    };
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 && col.a > 0.0 {
                b2.push_polyline(
                    &[(sr.x, cy), (sr.right(), cy)],
                    *linewidth,
                    *linestyle,
                    color_to_arr(col, 1.0),
                );
            }
            if *marker != MarkerShape::None {
                let msize = item_msize
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(|s| s.min((sr.height * 1.4).max(3.5)))
                    .unwrap_or_else(|| theme.marker_size.min(sr.height.max(3.5)));
                b2.push_marker(*marker, sr.center_x(), cy, msize, m_fill, m_edge, ew, 1.0);
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = item_msize
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| s.min((sr.height * 1.4).max(3.5)))
                .unwrap_or_else(|| theme.marker_size.min((sr.height * 0.95).max(3.5)));
            b2.push_marker(*marker, sr.center_x(), cy, msize, m_fill, m_edge, ew, 1.0);
        }
        LegendSwatchKind::Patch => {
            b2.push_rect(sr.x, sr.y, sr.width, sr.height, color_to_arr(col, 1.0));
            if let Some(hatch) = item_hatch.filter(|h| !h.is_none()) {
                let hcol = tessellate_v3::resolve_hatch_color(col, item_ec, theme, 1.0);
                tessellate_v3::push_hatch_rect(b2, sr.x, sr.y, sr.width, sr.height, hatch, hcol);
            }
            let ec = item_ec.unwrap_or(theme.patch_edgecolor);
            if ec.a > 0.0 && theme.patch_linewidth > 0.0 {
                b2.push_rect_outline(
                    sr.x,
                    sr.y,
                    sr.width,
                    sr.height,
                    theme.patch_linewidth,
                    color_to_arr(ec, 1.0),
                );
            }
        }
        LegendSwatchKind::Tuple(sub_entries) => {
            let n = sub_entries.len();
            if n == 0 {
                return;
            }
            let first_tag = wgpu_swatch_kind_tag(&sub_entries[0].kind);
            let homogeneous = n > 1
                && sub_entries
                    .iter()
                    .all(|s| wgpu_swatch_kind_tag(&s.kind) == first_tag);
            for (k, sub) in sub_entries.iter().enumerate() {
                let sub_rect = if homogeneous {
                    let sub_w = sr.width / (n as f64);
                    Rect::new(sr.x + (k as f64) * sub_w, sr.y, sub_w, sr.height)
                } else {
                    sr
                };
                tessellate_legend_swatch(
                    b2,
                    sub_rect,
                    sub,
                    sub.markersize,
                    sub.edgecolor,
                    sub.hatch,
                    theme,
                );
            }
        }
    }
}

pub(super) fn tessellate_legend(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    legend: &LegendLayout,
    theme: &Theme,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }

    if legend.frameon {
        let r = legend.box_rect;
        let rx = if legend.fancybox { 3.5 } else { 0.0 };
        if legend.shadow {
            let sh = Rect::new(r.x + 2.0, r.y + 2.0, r.width, r.height);
            let shadow_col = color_to_arr(Color::BLACK, 0.18);
            if rx > 0.0 {
                let pts = rounded_rect_pts_2d(sh, rx);
                b2.push_convex_poly(&pts, shadow_col);
            } else {
                b2.push_rect(sh.x, sh.y, sh.width, sh.height, shadow_col);
            }
        }
        let fill_col = color_to_arr(legend.facecolor, legend.framealpha);
        let edge_col = color_to_arr(legend.edgecolor, 1.0);
        if rx > 0.0 {
            let pts = rounded_rect_pts_2d(r, rx);
            b2.push_convex_poly(&pts, fill_col);
            let mut closed = pts;
            if let Some(&first) = closed.first() {
                closed.push(first);
            }
            b2.push_solid_polyline(&closed, theme.axes_linewidth, edge_col);
        } else {
            b2.push_rect(r.x, r.y, r.width, r.height, fill_col);
            b2.push_rect_outline(r.x, r.y, r.width, r.height, theme.axes_linewidth, edge_col);
        }
    }

    if let Some(title) = &legend.title {
        push_positioned_label(labels, title);
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let item_msize = item.markersize.or(item.entry.markersize);
        let item_ec = item.edgecolor.or(item.entry.edgecolor);
        let item_hatch = item.hatch.or(item.entry.hatch);
        tessellate_legend_swatch(b2, sr, &item.entry, item_msize, item_ec, item_hatch, theme);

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
