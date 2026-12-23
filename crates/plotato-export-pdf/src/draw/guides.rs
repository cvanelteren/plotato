//! Colorbar and legend rendering for PDF output.

use super::axes_2d::*;
use super::prelude::*;
use super::primitives::*;

// ---------------------------------------------------------------------------
// Colorbars & Legends
// ---------------------------------------------------------------------------

pub(super) fn render_colorbar(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    cb: &ColorbarLayout,
    theme: &Theme,
    fonts: &FontPack,
) {
    if let Some(fr) = cb.frame_rect {
        let mut bg = theme.axes_facecolor;
        bg.a = cb.frame_alpha;
        fill_stroke_rect(
            surface,
            fr,
            Some(bg),
            Some((theme.axes_edgecolor, theme.axes_linewidth)),
        );
    }
    let full = cb.bar_rect;
    if full.width <= 0.0 || full.height <= 0.0 {
        return;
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
    let cap_len = if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0)
    {
        custom_cap.min(0.35 * full_len)
    } else {
        (0.65 * thickness).min(0.18 * full_len)
    };
    let min_in = if has_min { cap_len } else { 0.0 };
    let max_in = if has_max { cap_len } else { 0.0 };
    let rect = if cb.horizontal {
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
    let cmap = resolve_colormap(spec, &cb.colormap, &theme.cmap_sequential);
    let tick_scale = match &cb.norm {
        ColorNorm::Log if cb.vmin > 0.0 && cb.vmax > 0.0 => ScaleKind::Log { base: 10.0 },
        ColorNorm::SymLog {
            linthresh,
            linscale,
            base,
        } => ScaleKind::Symlog {
            linthresh: *linthresh,
            linscale: *linscale,
            base: *base,
        },
        _ => ScaleKind::Linear,
    };
    const SLICES: usize = 128;

    let fwd_min = scale_forward(cb.vmin, &tick_scale);
    let fwd_max = scale_forward(cb.vmax, &tick_scale);
    let pos_of_value = |v: f64| -> Option<f64> {
        let f = scale_normalize(v, cb.vmin, cb.vmax, &tick_scale);
        f.is_finite().then_some(f)
    };

    let sample_at_pos = |pos_frac: f64| -> Color {
        let val = if !matches!(tick_scale, ScaleKind::Linear)
            && fwd_min.is_finite()
            && fwd_max.is_finite()
            && (fwd_max - fwd_min).abs() >= 1e-30
        {
            scale_inverse(fwd_min + pos_frac * (fwd_max - fwd_min), &tick_scale)
        } else {
            cb.vmin + pos_frac * (cb.vmax - cb.vmin)
        };
        let t = cb.norm.normalize(val, cb.vmin, cb.vmax);
        let t = if cb.reverse { 1.0 - t } else { t };
        cmap.sample(t)
    };

    let _ = with_rect_clip(surface, rect, |surface| {
        let discrete_spec = match &cb.norm {
            ColorNorm::Boundary(edges) => Some((edges.as_slice(), None)),
            ColorNorm::Discrete { boundaries, inner } => {
                Some((boundaries.as_slice(), Some(inner.as_ref())))
            }
            _ => None,
        };
        if let Some((edges, inner_opt)) = discrete_spec
            && edges.len() >= 2
        {
            let mut clean: Vec<f64> = edges.iter().copied().filter(|v| v.is_finite()).collect();
            if !clean.windows(2).all(|w| w[0] <= w[1]) {
                clean.sort_by(|a, b| a.total_cmp(b));
            }
            let span = cb.vmax - cb.vmin;
            let valid_span = span.is_finite() && span.abs() >= 1e-30;
            if clean.len() >= 2 {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                for b in 0..n_bins {
                    let col = if let Some(inner) = inner_opt {
                        let center = 0.5 * (clean[b] + clean[b + 1]);
                        let raw_t = if (hi - lo).abs() < 1e-30 {
                            inner.normalize(center, cb.vmin, cb.vmax)
                        } else {
                            inner.normalize(center, lo, hi)
                        };
                        let t = if cb.reverse { 1.0 - raw_t } else { raw_t };
                        cmap.sample(t)
                    } else {
                        cmap.sample_discrete_bin(b, n_bins, cb.reverse)
                    };
                    let (f0, f1) = if valid_span
                        && let (Some(a), Some(c)) =
                            (pos_of_value(clean[b]), pos_of_value(clean[b + 1]))
                    {
                        let a = a.clamp(0.0, 1.0);
                        let c = c.clamp(0.0, 1.0);
                        if a <= c { (a, c) } else { (c, a) }
                    } else {
                        (b as f64 / n_bins as f64, (b + 1) as f64 / n_bins as f64)
                    };
                    if (f1 - f0) <= 1e-9 {
                        continue;
                    }
                    if cb.horizontal {
                        let x0 = rect.x + f0 * rect.width;
                        fill_rect(
                            surface,
                            Rect::new(x0, rect.y, (f1 - f0) * rect.width + 0.2, rect.height),
                            col,
                        );
                    } else {
                        let y1 = rect.bottom() - f0 * rect.height;
                        let y0 = rect.bottom() - f1 * rect.height;
                        fill_rect(
                            surface,
                            Rect::new(rect.x, y0, rect.width, (y1 - y0).abs() + 0.2),
                            col,
                        );
                    }
                }
                if cb.draw_edges {
                    let edge_lw = theme.axes_linewidth.max(0.5);
                    for (idx, &edge_v) in clean.iter().enumerate() {
                        let is_outer_lo = idx == 0;
                        let is_outer_hi = idx == n_bins;
                        if (is_outer_lo && !has_min) || (is_outer_hi && !has_max) {
                            continue;
                        }
                        let f = if valid_span && let Some(p) = pos_of_value(edge_v) {
                            p.clamp(0.0, 1.0)
                        } else {
                            idx as f64 / n_bins as f64
                        };
                        if cb.horizontal {
                            let ex = rect.x + f * rect.width;
                            stroke_line(
                                surface,
                                ex,
                                rect.y,
                                ex,
                                rect.bottom(),
                                theme.axes_edgecolor,
                                edge_lw,
                                &[],
                                LineCap::Butt,
                            );
                        } else {
                            let ey = rect.bottom() - f * rect.height;
                            stroke_line(
                                surface,
                                rect.x,
                                ey,
                                rect.right(),
                                ey,
                                theme.axes_edgecolor,
                                edge_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                return Ok(());
            }
        }
        if cb.horizontal {
            let sw = rect.width / SLICES as f64;
            for i in 0..SLICES {
                let p = (i as f64 + 0.5) / SLICES as f64;
                let x = rect.x + i as f64 * sw;
                fill_rect(
                    surface,
                    Rect::new(x, rect.y, sw + 0.35, rect.height),
                    sample_at_pos(p),
                );
            }
        } else {
            let sh = rect.height / SLICES as f64;
            for i in 0..SLICES {
                // Top of vertical bar is vmax (p -> 1), bottom is vmin (p -> 0)
                let p = 1.0 - (i as f64 + 0.5) / SLICES as f64;
                let y = rect.y + i as f64 * sh;
                fill_rect(
                    surface,
                    Rect::new(rect.x, y, rect.width, sh + 0.35),
                    sample_at_pos(p),
                );
            }
        }
        Ok(())
    });

    if cb.extend_rect {
        if has_min {
            let min_rect = if cb.horizontal {
                Rect::new(full.x, rect.y, (rect.x - full.x).max(0.0), rect.height)
            } else {
                Rect::new(
                    rect.x,
                    rect.bottom(),
                    rect.width,
                    (full.bottom() - rect.bottom()).max(0.0),
                )
            };
            fill_rect(surface, min_rect, sample_at_pos(0.0));
        }
        if has_max {
            let max_rect = if cb.horizontal {
                Rect::new(
                    rect.right(),
                    rect.y,
                    (full.right() - rect.right()).max(0.0),
                    rect.height,
                )
            } else {
                Rect::new(rect.x, full.y, rect.width, (rect.y - full.y).max(0.0))
            };
            fill_rect(surface, max_rect, sample_at_pos(1.0));
        }
        if theme.colorbar_frameon {
            fill_stroke_rect(
                surface,
                full,
                None,
                Some((theme.axes_edgecolor, theme.axes_linewidth)),
            );
        }
    } else {
        if has_min {
            let min_pts: [[f64; 2]; 3] = if cb.horizontal {
                [
                    [rect.x, rect.y],
                    [rect.x, rect.bottom()],
                    [full.x, rect.center_y()],
                ]
            } else {
                [
                    [rect.x, rect.bottom()],
                    [rect.right(), rect.bottom()],
                    [rect.center_x(), full.bottom()],
                ]
            };
            fill_stroke_polygon(surface, &min_pts, Some(sample_at_pos(0.0)), None);
        }
        if has_max {
            let max_pts: [[f64; 2]; 3] = if cb.horizontal {
                [
                    [rect.right(), rect.y],
                    [rect.right(), rect.bottom()],
                    [full.right(), rect.center_y()],
                ]
            } else {
                [
                    [rect.x, rect.y],
                    [rect.right(), rect.y],
                    [rect.center_x(), full.y],
                ]
            };
            fill_stroke_polygon(surface, &max_pts, Some(sample_at_pos(1.0)), None);
        }

        if theme.colorbar_frameon {
            if cb.extend == ColorbarExtend::Neither {
                fill_stroke_rect(
                    surface,
                    rect,
                    None,
                    Some((theme.axes_edgecolor, theme.axes_linewidth)),
                );
            } else {
                let mut outline: Vec<[f64; 2]> = Vec::with_capacity(6);
                if cb.horizontal {
                    outline.push([rect.x, rect.y]);
                    outline.push([rect.right(), rect.y]);
                    if has_max {
                        outline.push([full.right(), rect.center_y()]);
                    }
                    outline.push([rect.right(), rect.bottom()]);
                    outline.push([rect.x, rect.bottom()]);
                    if has_min {
                        outline.push([full.x, rect.center_y()]);
                    }
                } else {
                    outline.push([rect.x, rect.y]);
                    if has_max {
                        outline.push([rect.center_x(), full.y]);
                    }
                    outline.push([rect.right(), rect.y]);
                    outline.push([rect.right(), rect.bottom()]);
                    if has_min {
                        outline.push([rect.center_x(), full.bottom()]);
                    }
                    outline.push([rect.x, rect.bottom()]);
                }
                stroke_polyline(
                    surface,
                    &outline,
                    theme.axes_edgecolor,
                    theme.axes_linewidth,
                    &[],
                    true,
                );
            }
        }
    }

    let span = cb.vmax - cb.vmin;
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
    let pad = theme.tick_major_pad;
    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };

    for tick in &cb.ticks.major {
        if !tick.value.is_finite() || !span.is_finite() {
            continue;
        }
        let raw_frac = if span.abs() < 1e-30 {
            if (tick.value - cb.vmin).abs() <= 1e-12 * cb.vmin.abs().max(1.0) {
                0.5
            } else {
                continue;
            }
        } else {
            let Some(f) = pos_of_value(tick.value) else {
                continue;
            };
            f
        };
        if !(-1e-6..=1.0 + 1e-6).contains(&raw_frac) {
            continue;
        }
        let frac = raw_frac.clamp(0.0, 1.0);

        match tick_side {
            Side::Right => {
                let ty = rect.bottom() - frac * rect.height;
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(rect.right(), tick_len, true);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    rect.right() + outward_len + pad,
                    ty,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Left,
                    0.0,
                );
            }
            Side::Left => {
                let ty = rect.bottom() - frac * rect.height;
                if tick_len > 0.0 {
                    let (x1, x2) = cb_tick_endpoints(rect.x, tick_len, false);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    rect.x - outward_len - pad,
                    ty,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Right,
                    0.0,
                );
            }
            Side::Bottom => {
                let tx = rect.x + frac * rect.width;
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(rect.bottom(), tick_len, true);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                let th = tick_fs * 1.22;
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    tx,
                    rect.bottom() + outward_len + pad + 0.5 * th,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            }
            Side::Top => {
                let tx = rect.x + frac * rect.width;
                if tick_len > 0.0 {
                    let (y1, y2) = cb_tick_endpoints(rect.y, tick_len, false);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                let th = tick_fs * 1.22;
                draw_text_anchored(
                    surface,
                    fonts,
                    &tick.label,
                    tx,
                    rect.y - outward_len - pad - 0.5 * th,
                    tick_fs,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 && span.is_finite() && span.abs() >= 1e-30 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        for &mv in &cb.ticks.minor {
            if !mv.is_finite() {
                continue;
            }
            let Some(raw_frac) = pos_of_value(mv) else {
                continue;
            };
            if !(-1e-6..=1.0 + 1e-6).contains(&raw_frac) {
                continue;
            }
            let frac = raw_frac.clamp(0.0, 1.0);
            match tick_side {
                Side::Right => {
                    let ty = rect.bottom() - frac * rect.height;
                    let (x1, x2) = cb_tick_endpoints(rect.right(), minor_len, true);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Left => {
                    let ty = rect.bottom() - frac * rect.height;
                    let (x1, x2) = cb_tick_endpoints(rect.x, minor_len, false);
                    stroke_line(
                        surface,
                        x1,
                        ty,
                        x2,
                        ty,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Bottom => {
                    let tx = rect.x + frac * rect.width;
                    let (y1, y2) = cb_tick_endpoints(rect.bottom(), minor_len, true);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
                Side::Top => {
                    let tx = rect.x + frac * rect.width;
                    let (y1, y2) = cb_tick_endpoints(rect.y, minor_len, false);
                    stroke_line(
                        surface,
                        tx,
                        y1,
                        tx,
                        y2,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }

    if let Some(ref lbl) = cb.label {
        draw_positioned_text(surface, fonts, lbl);
    }
}

pub(super) fn pdf_swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

pub(super) fn render_legend_swatch_pdf(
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
                    sr.x,
                    sr.center_y(),
                    sr.right(),
                    sr.center_y(),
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

pub(super) fn render_legend(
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
            item.label_x,
            item.label_y,
            leg.fontsize,
            FontWeight::Normal,
            leg.item_text_color(item, theme),
            TextAlign::Left,
            0.0,
        );
    }
}
