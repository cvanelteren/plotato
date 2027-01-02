//! Colorbar and legend tessellation for `wgpu` scenes.

use plotato_core::{
    ColorbarBodyGeom, FigureSpec, LegendSwatchKind, Side, colorbar_continuous_stop_pairs,
    colorbar_discrete_bins, colorbar_outward_len, colorbar_tick_side, colorbar_value_to_frac,
    legend_tuple_is_homogeneous, sample_cmap_clamped,
};
use plotato_layout::render_geometry::adjust_colorbar_rect_and_label;
use plotato_layout::{ColorbarLayout, LegendLayout, Rect};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, TickDirection,
    estimate_text_size,
};

use crate::WgpuError;
use crate::tessellate_v3;
use crate::text::TextLabel;

use super::{MeshBuilder2D, color_to_arr, push_positioned_label, resolve_cmap, tick_endpoints};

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
    let full_arr = [full.x, full.y, full.width, full.height];
    let geom = ColorbarBodyGeom::compute(full_arr, cb.horizontal, cb.extend, cb.extend_size_pt);
    let has_min = geom.has_min;
    let has_max = geom.has_max;
    let r = Rect::new(geom.body[0], geom.body[1], geom.body[2], geom.body[3]);
    let cmap = resolve_cmap(spec, &cb.colormap);
    let sample_col =
        |t: f64| -> [f32; 4] { color_to_arr(sample_cmap_clamped(&cmap, t, cb.reverse), 1.0) };
    let cap_reverse = cb.reverse ^ cb.norm.is_descending();
    let sample_cap_col =
        |t: f64| -> [f32; 4] { color_to_arr(sample_cmap_clamped(&cmap, t, cap_reverse), 1.0) };
    let stops = 64usize;

    let (lo_v, hi_v) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    let discrete_bins = colorbar_discrete_bins(&cb.norm, &cmap, cb.reverse, lo_v, hi_v);

    if let Some(bins) = &discrete_bins {
        for &(f0, f1, color) in bins {
            let col = color_to_arr(color, 1.0);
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
        let sample_pairs = colorbar_continuous_stop_pairs(&cb.norm, lo_v, hi_v, stops);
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
            let col = sample_cap_col(0.0);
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
            let col = sample_cap_col(1.0);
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
            let col = sample_cap_col(0.0);
            b2.push_convex_poly(&geom.min_cap_tri(full_arr, cb.horizontal), col);
        }

        if has_max {
            let col = sample_cap_col(1.0);
            b2.push_convex_poly(&geom.max_cap_tri(full_arr, cb.horizontal), col);
        }

        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
            let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
            let lw = theme.axes_linewidth;
            if !has_min && !has_max {
                b2.push_rect_outline(r.x, r.y, r.width, r.height, lw, edge_col);
            } else {
                let mut perim = geom.perimeter_points(full_arr, cb.horizontal);
                if let Some(&first) = perim.first() {
                    perim.push(first);
                }
                b2.push_solid_polyline(&perim, lw, edge_col);
            }
        }
    }

    if cb.draw_edges
        && let Some(bins) = &discrete_bins
    {
        let n_bins = bins.len();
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
    let outward_len = colorbar_outward_len(tick_len, tick_dir);
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_side = colorbar_tick_side(cb.horizontal, cb.tick_loc, cb.side);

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
                        font_family: None,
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
                        font_family: None,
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
                        font_family: None,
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
                        font_family: None,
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
                b2.push_marker(
                    *marker,
                    (sr.center_x(), cy),
                    msize,
                    m_fill,
                    (m_edge, ew),
                    1.0,
                );
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = item_msize
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| s.min((sr.height * 1.4).max(3.5)))
                .unwrap_or_else(|| theme.marker_size.min((sr.height * 0.95).max(3.5)));
            b2.push_marker(
                *marker,
                (sr.center_x(), cy),
                msize,
                m_fill,
                (m_edge, ew),
                1.0,
            );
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
            let homogeneous = legend_tuple_is_homogeneous(sub_entries);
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
                font_family: None,
            });
        }
    }
}
